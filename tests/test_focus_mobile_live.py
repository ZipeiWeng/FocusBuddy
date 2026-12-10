"""Live phone handoff and corroboration using synthetic, timestamped inputs."""

from datetime import datetime, timedelta, timezone
import unittest

from data_fusion.focus_decision import FusionConfig, TaskProfile, UNKNOWN, UNRELATED, WORK, infer_focus
from data_fusion.focus_evidence import Evidence


START = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
LIVE = FusionConfig(window_seconds=2, recent_input_seconds=15, phone_receipt_max_age=16,
                    hold_phone_while_corroborated=True)
TASK = TaskProfile.from_dict({
    "task_id": "write",
    "work_pc": [{"process": "editor.exe"}],
    "work_browser": [{"domain": "notes.example"}],
    "work_phone": [{"app": "Course Notes"}],
    "unrelated_phone": [{"app": "Videos"}, {"app": "Games"}],
})


def sample(source, second, **values):
    stamp = START + timedelta(seconds=second)
    return Evidence(f"{source}-{second}", source, stamp, stamp, source + "_sample", values)


def camera(second, *, hand=False, present=True):
    return sample("camera", second, status="ok", present=present,
                  interaction="phone_near_hand" if hand else "unknown",
                  interaction_source="local" if hand else None)


def pc(second, *, last_input=-5, browser=False):
    return sample("pc", second, status="ok", idle_seconds=second - last_input,
                  process="chrome.exe" if browser else "editor.exe",
                  surface="browser_window" if browser else "application")


def phone(second, app="Videos", *, event="opened", status="active"):
    return sample("phone", second, status=status, app=app, event=event, receipt_basis="receipt_only")


def decide(*items, duration=6, config=LIVE):
    return infer_focus(items, start_utc=START.isoformat(), end_utc=(START + timedelta(seconds=duration)).isoformat(),
                       profile=TASK, config=config)


class LivePhoneTests(unittest.TestCase):
    def test_hand_only_needs_fresh_corroboration_in_each_window(self):
        result = decide(phone(.5), camera(1, hand=True), camera(3, hand=True), camera(5, hand=True),
                        duration=8)
        self.assertEqual([r["unrelated_streak_windows"] for r in result], [1, 2, 3, 0])
        self.assertEqual([r["alert"] for r in result], [False, False, True, False])
        self.assertEqual(result[3]["source_health"]["camera"]["status"], "fresh")

    def test_no_wrist_needs_recent_foreground_switch_then_idle_pc_and_presence(self):
        context = [item for t in range(1, 18, 2) for item in (pc(t), camera(t))]
        result = decide(phone(.5), *context, duration=18)
        self.assertEqual([r["unrelated_streak_windows"] for r in result], [1, 2, 3, 4, 5, 6, 7, 8, 0])
        self.assertEqual(result[0]["relation"], UNRELATED)
        self.assertEqual({r["reason"] for r in result[0]["evidence"]},
                         {"fresh_app_event", "person_present", "idle_pc"})
        self.assertEqual(result[-1]["source_health"]["phone"]["status"], "stale")
        self.assertEqual(result[-1]["relation"], WORK)
        self.assertEqual(sum(r["alert"] for r in result), 1)

    def test_no_idle_estimate_missing_presence_or_unknown_app_cannot_alert(self):
        for app, others in [
            (phone(.5), [camera(t) for t in (1, 3, 5)]),
            (phone(.5), [pc(t) for t in (1, 3, 5)]),
            (phone(.5), [pc(1), camera(1), camera(3), camera(5)]),
            (phone(.5), [pc(1), pc(3), pc(5), camera(1)]),
            (phone(.5), [pc(1), pc(3), pc(5), camera(1), camera(3, present=False), camera(5)]),
            (phone(.5, app="Messenger"), [item for t in (1, 3, 5) for item in (pc(t), camera(t))]),
        ]:
            with self.subTest(app=app.values["app"], samples=len(others)):
                self.assertFalse(any(r["alert"] for r in decide(app, *others)))

    def test_later_pc_input_cancels_phone_and_active_work_conflict_stays_unknown(self):
        desktop = [pc(1), camera(1), pc(3), camera(3), pc(5, last_input=4.5)]
        resumed = decide(phone(.5), *desktop, camera(5))[-1]
        self.assertEqual((resumed["relation"], resumed["unrelated_streak_windows"]), (WORK, 0))
        contested = decide(phone(.5), *desktop, camera(5, hand=True))[-1]
        self.assertEqual((contested["relation"], contested["activity"]), (UNKNOWN, "mixed_device_activity"))
        self.assertFalse(contested["alert"])

    def test_browser_resume_and_foreground_switch_use_fresh_context(self):
        notes = sample("browser", 1, status="ok", surface="main_tab", process="chrome.exe", domain="notes.example")
        rows = decide(notes, pc(1, browser=True, last_input=.75), camera(1), phone(2.5),
                      pc(3, browser=True, last_input=.75), camera(3), pc(5, browser=True, last_input=.75),
                      camera(5), pc(7, browser=True, last_input=6.75), camera(7), duration=8)
        self.assertEqual([row["relation"] for row in rows], [WORK, WORK, UNRELATED, WORK])
        self.assertEqual(rows[3]["unrelated_streak_windows"], 0)

    def test_lock_close_disconnect_unlock_and_new_app_end_the_episode(self):
        context = [item for t in (1, 3, 5) for item in (pc(t), camera(t))]
        for status, event in (("inactive", "closed"), ("locked", "device_locked"),
                              ("disconnected", "disconnected"), ("unknown", "device_unlocked")):
            with self.subTest(event=event):
                rows = decide(phone(.5), *context, phone(4.5, app=None, event=event, status=status))
                self.assertEqual(rows[-1]["unrelated_streak_windows"], 0)
        switched = decide(phone(.5), *context, phone(4.5, app="Games"))
        self.assertEqual(switched[-1]["unrelated_streak_windows"], 1)
        self.assertFalse(switched[-1]["alert"])
        resumed = decide(phone(.5), *context, phone(4.5, app="Course%20Notes", event="foreground_observed"))
        self.assertEqual(resumed[-1]["relation"], WORK)
        self.assertEqual(resumed[-1]["unrelated_streak_windows"], 0)

    def test_receipt_only_hold_is_opt_in_and_requires_an_actual_foreground_event(self):
        context = [item for t in (1, 3, 5) for item in (pc(t), camera(t))]
        for event in ("device_unlocked", "device_locked", "closed"):
            rows = decide(phone(.5, event=event), *context)
            self.assertTrue(all(row["relation"] != UNRELATED for row in rows))
        offline = decide(phone(.5), *context, config=FusionConfig(window_seconds=2))
        self.assertTrue(all(row["relation"] != UNRELATED for row in offline))
