"""Exercise the live focus bridge with timestamped digital-only observations."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock

from data_fusion.focus_decision import FusionConfig, TaskProfile, UNKNOWN, UNRELATED, WORK
from data_fusion.focus_evidence import Evidence
from data_fusion.focus_live import LiveFocus
from data_fusion.loopy_bridge import InteractionEvidence


START = datetime(2026, 12, 12, 10, tzinfo=timezone.utc)
CONFIG = FusionConfig(window_seconds=2, recent_input_seconds=15, phone_receipt_max_age=16,
                      hold_phone_while_corroborated=True, allow_device_activity_without_camera=True)
TASK = TaskProfile.from_dict({
    "task_id": "report",
    "work_pc": [{"process": "editor.exe"}],
    "unrelated_pc": [{"process": "games.exe"}],
    "unrelated_browser": [{"domain": "video.example"}],
    "unrelated_phone": [{"app": "Games"}],
})


def at(seconds):
    return START + timedelta(seconds=seconds)


def event(source, t, *, status="ok", **values):
    return Evidence(f"{source}-{t}", source, at(t), at(t), source, {"status": status, **values})


def pc(t, process="games.exe", *, idle=0):
    return event("pc", t, idle_seconds=idle, process=process,
                 surface="browser_window" if process == "chrome.exe" else "application")


def tab(t, process="chrome.exe"):
    return event("browser", t, domain="video.example", surface="main_tab", process=process)


def mobile(t, name="Games", *, status="active", kind="opened"):
    return event("phone", t, status=status, app=name, event=kind, receipt_basis="receipt_only")


class DigitalFallbackTests(TestCase):
    def setUp(self):
        self.live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        self.bridge = InteractionEvidence(focus_demo=True)
        self.memory = Mock()
        self.memory.match.return_value = UNKNOWN

    def window(self, end, *observations):
        self.live.ingest(observations, received_utc=at(end - .1))
        self.bridge.ingest(observations, at(end))
        row = self.live.advance(at(end))[-1]
        presence = self.bridge.focus_presence(at(end), CONFIG)
        value, _, _ = self.bridge.classify(row, now=at(end), memory=self.memory, task=TASK.goal,
                                           firmware_warns=True, presence=presence[0])
        return row, presence, value

    def test_desktop_is_opt_in_and_does_not_change_daily_presence(self):
        row, presence, value = self.window(2, pc(1))
        self.assertEqual((row["relation"], presence, value), (UNRELATED, ("present", "recent_pc_input"), "unrelated"))
        self.assertEqual(self.bridge.presence(at(2)), "unknown")
        disabled = replace(CONFIG, allow_device_activity_without_camera=False)
        self.assertEqual(self.bridge.focus_presence(at(2), disabled)[0], "unknown")
        legacy = LiveFocus(TASK, start_utc=START, config=disabled)
        legacy.ingest([pc(1)], received_utc=at(1))
        self.assertEqual(legacy.advance(at(2))[0]["unrelated_streak_windows"], 0)

    def test_disconnected_camera_is_not_required_for_correlated_chrome(self):
        for t in (1, 3, 5):
            row, presence, value = self.window(t + 1, pc(t, "chrome.exe"), tab(t),
                                                event("camera", t, status="disconnected"))
            self.assertEqual((presence, value), (("present", "recent_pc_input"), "unrelated"))
            self.assertEqual({item["source"] for item in row["evidence"]}, {"pc", "browser"})
        self.assertTrue(row["alert"])
        resumed, _, value = self.window(8, pc(7, "editor.exe"))
        self.assertEqual((resumed["relation"], resumed["unrelated_streak_windows"], value), (WORK, 0, "related"))
        returned, _, value = self.window(10, pc(9, "chrome.exe"))
        self.assertEqual(returned["relation"], UNKNOWN)
        self.assertNotEqual(value, "unrelated")

    def test_mismatched_browser_and_conflicting_pc_never_start_warning(self):
        row, _, value = self.window(2, pc(1, "chrome.exe"), tab(1, "other.exe"))
        self.assertEqual(row["relation"], UNKNOWN)
        self.assertNotEqual(value, "unrelated")
        contested = replace(pc(3, "editor.exe"), evidence_id="other-pc-3")
        row, presence, value = self.window(4, pc(3), contested)
        self.assertEqual(row["source_health"]["pc"]["signal_status"], "contested")
        self.assertEqual(presence[0], "unknown")
        self.assertNotEqual(value, "unrelated")

    def test_confirmed_absence_overrides_digital_presence_and_streak(self):
        for t in (1, 3, 5):
            row, presence, value = self.window(t + 1, pc(t, "chrome.exe"), tab(t),
                                               event("camera", t - .5, present=False),
                                               event("camera", t, present=False))
            self.assertEqual(presence, ("absent", "camera"))
            self.assertNotEqual(value, "unrelated")
            self.assertEqual(row["unrelated_streak_windows"], 0)
        self.assertFalse(row["alert"])

    def test_idle_pc_after_switch_supports_phone_until_close_or_expiry(self):
        row, presence, value = self.window(2, mobile(.5), pc(1, "editor.exe", idle=90))
        self.assertEqual((presence, value), (("present", "phone_switch_and_idle_pc"), "unrelated"))
        self.assertEqual({item["source"] for item in row["evidence"]}, {"phone", "pc"})
        self.assertEqual(row["activity"], "phone_activity")
        row, presence, value = self.window(4, mobile(2.5, None, status="inactive", kind="closed"),
                                           pc(3, "editor.exe", idle=92))
        self.assertEqual((presence[0], row["unrelated_streak_windows"]), ("unknown", 0))
        self.assertNotEqual(value, "unrelated")
        self.window(6, mobile(4.5, kind="foreground_observed"), pc(5, "editor.exe", idle=94))
        expired, presence, value = self.window(22, pc(21, "editor.exe", idle=110))
        self.assertEqual((expired["source_health"]["phone"]["status"], presence[0]), ("stale", "unknown"))
        self.assertNotEqual(value, "unrelated")

    def test_multi_purpose_app_requires_clarification_and_pc_input_ends_handoff(self):
        self.window(2, mobile(.5, "Messenger"), pc(1, "editor.exe", idle=90))
        self.window(4, pc(3, "editor.exe", idle=92))
        row, _, value = self.window(6, pc(5, "editor.exe", idle=94))
        self.assertEqual((row["relation"], row["alert"], value), (UNKNOWN, False, "uncertain"))
        row, presence, value = self.window(8, pc(7, "editor.exe"))
        self.assertEqual((row["relation"], presence, value), (WORK, ("present", "recent_pc_input"), "related"))

    def test_delayed_or_simultaneous_conflicting_phone_events_cannot_start_an_episode(self):
        old = replace(mobile(-8), available_at=at(.5),
                      values=dict(mobile(-8).values, receipt_basis="device_event_time", delay_seconds=8.5))
        row, presence, value = self.window(2, old, pc(1, idle=90))
        self.assertEqual(row["source_health"]["phone"]["reason"], "delayed_phone_event")
        self.assertEqual(presence[0], "unknown")
        self.assertNotEqual(value, "unrelated")
        other = replace(mobile(2.5, "Messenger"), evidence_id="conflicting-mobile")
        row, presence, value = self.window(4, mobile(2.5), other, pc(3, idle=92))
        self.assertEqual(row["source_health"]["phone"]["signal_status"], "contested")
        self.assertEqual(presence[0], "unknown")
        self.assertNotEqual(value, "unrelated")

    def test_unlock_idle_screen_and_missing_phone_authority_are_not_activity(self):
        for sample in (mobile(.5, None, status="unknown", kind="device_unlocked"),
                       mobile(.5, None, status="locked", kind="device_locked"),
                       mobile(.5, None, status="disconnected", kind="disconnected")):
            bridge = InteractionEvidence(focus_demo=True)
            bridge.ingest([sample, pc(1, idle=90)], at(2))
            self.assertEqual(bridge.focus_presence(at(2), CONFIG)[0], "unknown")
        self.bridge.ingest([mobile(.5), pc(1, idle=90)], at(2))
        no_handoff = replace(CONFIG, hold_phone_while_corroborated=False)
        self.assertEqual(self.bridge.focus_presence(at(2), no_handoff)[0], "unknown")
        self.assertEqual(self.bridge.focus_presence(at(8), CONFIG)[0], "unknown")

    def test_unavailable_and_nonfinite_pc_samples_cannot_establish_presence(self):
        for obs in (pc(1, idle=float("inf")), pc(1, idle=None), event("pc", 1, status="unknown"),
                    replace(pc(1), available_at=at(4))):
            with self.subTest(sample=obs):
                bridge = InteractionEvidence(focus_demo=True)
                bridge.ingest([mobile(.5), obs], at(2))
                self.assertEqual(bridge.focus_presence(at(2), CONFIG)[0], "unknown")
