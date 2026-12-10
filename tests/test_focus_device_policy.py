"""Synthetic live and replay checks, with no phone, camera or desktop access."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest import TestCase
from unittest.mock import Mock

from data_fusion.focus_decision import BREAK, UNKNOWN, UNRELATED, WORK, FusionConfig, TaskProfile, infer_focus
from data_fusion.focus_evidence import Evidence
from data_fusion.focus_live import LiveFocus


START = datetime(2026, 12, 12, tzinfo=timezone.utc)
LIVE = FusionConfig(window_seconds=2, recent_input_seconds=15, adaptive_devices=True,
                    hold_phone_while_corroborated=True, allow_device_activity_without_camera=True)
TASK = TaskProfile.from_dict({
    "task_id": "report", "goal": "Write lab report",
    "work_pc": [{"process": "word.exe"}],
    "work_browser": [{"domain": "video.example", "title_contains": "Lab tutorial"}],
    "unrelated_browser": [{"domain": "video.example"}],
    "work_phone": [{"app": "Word"}], "unrelated_phone": [{"app": "小红书"}],
})


def at(t):
    return START + timedelta(seconds=t)


def event(source, t, **values):
    return Evidence(f"{source}-{t}", source, at(t), at(t), source, {"status": "ok", **values})


def camera(t, hand=True, present=True):
    return event("camera", t, present=present, interaction="phone_near_hand" if hand else "unknown",
                 interaction_source="local" if hand else None)


def pc(t, last_input=-10, process="word.exe"):
    return event("pc", t, process=process, surface="browser_window" if process == "chrome.exe" else "application",
                 idle_seconds=t - last_input)


def phone(t, app="WeChat", status="active", action="opened"):
    return event("phone", t, app=app, status=status, event=action, receipt_basis="receipt_only")


def replay(*samples, end=2, profile=TASK, config=LIVE):
    return infer_focus(samples, start_utc=START.isoformat(), end_utc=at(end).isoformat(),
                       config=config, profile=profile)


def session(*, app="微信", gap=None, progress=None, hand=True, refresh=False):
    samples = [phone(0, app)]
    for t in range(0, 306, 2):
        if t != gap:
            samples.append(camera(t, hand))
        samples.append(pc(t, progress if progress is not None and progress <= t else -10))
        if refresh and t and t % 8 == 0:
            samples.append(phone(t, app, action="foreground_observed"))
    return samples


class DevicePolicyTests(TestCase):
    def test_camera_selects_phone_over_desktop_then_new_input_selects_desktop(self):
        for app in ("TikTok", "哔哩哔哩", "王者荣耀", "Instagram", "Reddit", "抖音"):
            with self.subTest(app=app):
                rows = replay(pc(.1, 0), phone(.2, app), camera(.5), pc(3, 3), end=4)
                self.assertEqual((rows[0]["relation"], rows[0]["device_reason"]), (UNRELATED, "phone_in_hand"))
                self.assertEqual((rows[1]["relation"], rows[1]["device_reason"]), (WORK, "desktop_input"))
                self.assertNotIn(app, repr(rows))
        self.assertEqual(replay(camera(1), phone(0, "Word"))[0]["relation"], WORK)
        self.assertEqual(replay(camera(1), phone(0, "unknown game app"))[0]["relation"], UNKNOWN)

    def test_fresh_phone_alone_or_absence_does_not_start_a_warning(self):
        for other in ([], [pc(1, 1), camera(1, False)], [pc(1), camera(1, False, False)]):
            self.assertNotEqual(replay(phone(.2, "TikTok"), *other)[0]["relation"], UNRELATED)
        row = replay(phone(.2, "TikTok"), pc(1), camera(1, False))[0]
        self.assertEqual((row["relation"], row["device_reason"]), (UNRELATED, "phone_switch_after_input"))

    def test_only_three_apps_get_two_minutes_and_need_a_stationary_pc(self):
        for app in ("微信", "WeChat", "小红书", "WhatsApp", "RedNote", "WhatsApp Messenger"):
            with self.subTest(app=app):
                rows = replay(*session(app=app), end=306)
                before, after = rows[58:60]
                self.assertTrue(all(r["relation"] == UNKNOWN and not r["alert"] for r in rows[:59]))
                self.assertEqual((before["device_reason"], before["chat_seconds"]), ("phone_chat_grace", 118))
                self.assertEqual((after["device_reason"], after["chat_seconds"]), ("phone_chat_timeout", 120))
                self.assertEqual(after["relation"], UNRELATED)
                self.assertEqual(after["source_health"]["phone"]["status"], "stale")
                self.assertEqual(rows[0]["phone_context"], after["phone_context"])
                self.assertTrue(rows[61]["alert"])
                self.assertEqual(sum(row["alert"] for row in rows), 1)
        missing = [item for item in session() if item.source != "pc"]
        self.assertNotEqual(replay(*missing, end=306)[-1]["relation"], UNRELATED)

    def test_no_other_app_can_get_chat_grace_from_local_model(self):
        for app, result in (("QQ", UNRELATED), ("Telegram", UNRELATED), ("Other", "chat"),
                            ("Food delivery", UNRELATED), ("Development Tool", WORK)):
            with self.subTest(app=app):
                resolver = Mock()
                resolver.phone_category.return_value = result
                row = replay(phone(0, app), pc(1), camera(1), profile=replace(TASK, content_resolver=resolver))[0]
                self.assertEqual(row["relation"], UNKNOWN if result == "chat" else result)
                self.assertNotEqual(row["device_reason"], "phone_chat_grace")
                self.assertEqual(row["chat_seconds"], 0)

    def test_entertainment_continues_when_wrist_is_hidden_but_phone_visible(self):
        samples = [phone(0, "TikTok")]
        for t in range(0, 80, 2):
            sighting = camera(t, hand=t == 46)
            if t % 10 == 2:
                sighting = replace(sighting, values={**sighting.values, "adopted_labels": ("cell phone",)})
            samples += [sighting, pc(t, 50 if t >= 50 else -10)]
        rows = replay(*samples, end=80, config=replace(LIVE, phone_receipt_max_age=16))
        self.assertTrue(all(r["relation"] == UNRELATED and r["unrelated_streak_windows"] > 0 for r in rows[:25]))
        self.assertEqual(rows[24]["unrelated_streak_windows"], 25)
        self.assertEqual(rows[24]["source_health"]["phone"]["status"], "stale")
        self.assertTrue(all(r["relation"] != UNRELATED for r in rows[25:]))

    def test_unsupported_old_open_cannot_restart_and_held_app_obeys_phone_edges(self):
        for status, action in (("locked", "device_locked"), ("inactive", "closed"),
                               ("disconnected", "disconnected"), ("unknown", "device_unlocked")):
            rows = replay(*session(app="TikTok"), phone(30, None, status, action), end=50)
            self.assertEqual(rows[14]["relation"], UNRELATED)
            self.assertNotIn(UNRELATED, [r["relation"] for r in rows[15:]])
        samples = session(app="TikTok", hand=False)
        samples.extend([camera(2.1), camera(40.1)])
        rows = replay(*samples, end=48)
        self.assertEqual(rows[8]["relation"], UNRELATED)
        self.assertNotIn(UNRELATED, [r["relation"] for r in rows[12:]])

    def test_chat_time_is_not_pooled_across_apps_or_work_progress(self):
        for change in ([phone(72, "WhatsApp")], [phone(71.2, None, "inactive", "closed"), phone(72, "微信")],
                       [phone(71.2, None, "locked", "device_locked"), phone(72, "微信")]):
            rows = replay(*session(), *change, end=192)
            self.assertEqual(rows[94]["chat_seconds"], 118)
            self.assertNotIn(UNRELATED, [r["relation"] for r in rows[:95]])
            self.assertEqual(rows[95]["relation"], UNRELATED)
        rows = replay(*session(progress=72), end=192)
        self.assertEqual(rows[94]["chat_seconds"], 118)
        self.assertEqual(rows[95]["relation"], UNRELATED)

    def test_fresh_reports_and_idle_desktop_support_chat_without_wrist_but_not_an_old_open(self):
        without = replay(*session(hand=False), end=306)
        self.assertEqual(without[-1]["chat_seconds"], 0)
        self.assertFalse(any(row["alert"] for row in without))
        with_reports = replay(*session(hand=False, refresh=True), end=124)
        self.assertTrue(with_reports[-1]["alert"])

    def test_two_minutes_with_sparse_visual_support_require_unbroken_evidence(self):
        samples = session(hand=False)
        for t in range(4, 124, 10):
            sighting = camera(t + .1, hand=False)
            samples.append(replace(sighting, values={**sighting.values, "adopted_labels": ("cell phone",)}))
        rows = replay(*samples, end=124)
        self.assertEqual(rows[58]["relation"], UNKNOWN)
        self.assertEqual(rows[59]["relation"], UNRELATED)
        self.assertTrue(rows[-1]["alert"])
        for source in ("pc", "camera"):
            gap = [s for s in samples if s.source != source or not at(60) <= s.observed_at < at(70)]
            self.assertNotIn(UNRELATED, [r["relation"] for r in replay(*gap, end=124)])
        # An idle PC and phone on the desk, with no app report, cannot start a session.
        no_app = [s for s in samples if s.source != "phone"]
        self.assertFalse(any(r.get("phone_context") or r["relation"] == UNRELATED
                             for r in replay(*no_app, end=124)))

    def test_explicit_unlock_with_app_keeps_continuous_idle_visit_during_occlusion(self):
        for app in ("小红书", "TikTok"):
            samples = session(app=app, hand=False)
            samples[0] = replace(samples[0], values={**samples[0].values, "unlocked_at_report": True})
            rows = replay(*samples, end=124)
            self.assertTrue(rows[-1]["alert"] if app == "小红书" else rows[-1]["unrelated_streak_windows"] == 62)
            self.assertEqual(rows[-1]["chat_seconds"], 124 if app == "小红书" else 0)
            self.assertEqual(rows[-1]["source_health"]["phone"]["status"], "stale")
            for event in (phone(40, None, "locked", "device_locked"), phone(40, None, "inactive", "closed"),
                          phone(40, None, "disconnected", "disconnected"), camera(40.1, False, False),
                          pc(40.1, 40.1), phone(40, "Word")):
                stopped = replay(*samples, event, end=124)
                self.assertNotIn(UNRELATED, [r["relation"] for r in stopped[20:]])
                self.assertEqual(stopped[-1]["chat_seconds"], 0)

    def test_progress_or_loss_of_authority_breaks_continuity(self):
        for status, action in [("inactive", "closed"), ("locked", "device_locked"),
                               ("disconnected", "disconnected"), ("unknown", "device_unlocked")]:
            samples = [*session(), phone(110, None, status, action)]
            rows = replay(*samples, end=124)
            self.assertEqual(rows[-1]["chat_seconds"], 0)
            self.assertFalse(any(r["alert"] for r in rows))
        for samples in (session(progress=100), session(gap=90), [*session(), phone(101, "小红书")],
                        session(progress=99.8),
                        [*session(), phone(100.1, None, "inactive", "closed"), phone(100.3, "微信")]):
            rows = replay(*samples, end=124)
            self.assertLess(rows[-1]["chat_seconds"], 60)
            self.assertFalse(any(r["alert"] for r in rows))

    def test_sparse_hand_detections_need_present_frames_and_never_bridge_camera_motion(self):
        rows = replay(phone(0, "TikTok"), camera(0), camera(2, False), camera(4), end=6)
        self.assertTrue(rows[-1]["alert"])
        sparse = [camera(t, hand=t % 4 == 0) for t in range(0, 306, 2)]
        samples = [s for s in session() if s.source != "camera"] + sparse
        self.assertTrue(replay(*samples, end=124)[-1]["alert"])
        moved = replace(camera(100.2), values={**camera(100.2).values, "camera_motion_status": "CAMERA_MOTION_SUSPECTED"})
        for interruption in (moved, camera(100.2, False, False), event("camera", 100.2, status="disconnected")):
            self.assertFalse(replay(*samples, interruption, end=124)[-1]["alert"])

    def test_work_page_interaction_counts_but_heartbeat_and_unrelated_mouse_input_do_not(self):
        for kind, expected in (("page_interaction", False), ("heartbeat", True)):
            samples = [s for s in session() if s.evidence_id != "pc-100"]
            samples.extend([pc(100, process="chrome.exe"), event("browser", 100, process="chrome.exe",
                            surface="main_tab", domain="video.example", title="Lab tutorial", event=kind)])
            self.assertEqual(replay(*samples, end=124)[-1]["alert"], expected)
        profile = replace(TASK, content_resolver=lambda item, baseline:
                          UNRELATED if item.values.get("process") == "video.exe" else baseline)
        samples = [s for s in session(progress=100) if s.evidence_id != "pc-100"]
        self.assertTrue(replay(*samples, pc(100, 100, "video.exe"), end=124, profile=profile)[-1]["alert"])

    def test_idle_pc_arriving_before_next_hand_frame_does_not_clear_live_warning(self):
        monitor = LiveFocus(TASK, start_utc=START, config=LIVE, incremental=True)
        for t in range(0, 316, 2):
            monitor.ingest([pc(t)], received_utc=at(t))
            monitor.advance(at(t))
            if t >= 304:
                self.assertEqual(monitor.preview(at(t))["device_reason"], "phone_chat_timeout")
            items = [camera(t + .25)] + ([phone(.25, "小红书")] if not t else [])
            monitor.ingest(items, received_utc=at(t + .25))
            if t >= 304:
                self.assertEqual(monitor.preview(at(t + .25))["relation"], UNRELATED)
        monitor.ingest([pc(316, 316)], received_utc=at(316))
        monitor.advance(at(316))
        self.assertEqual(monitor.preview(at(316))["relation"], WORK)

    def test_preview_does_not_advance_chat_and_task_switch_does_not_inherit_it(self):
        old = LiveFocus(TASK, start_utc=START, config=LIVE, incremental=True)
        samples = session(refresh=True)
        for t in range(0, 120, 2):
            old.ingest([s for s in samples if s.observed_at == at(t)], received_utc=at(t))
            if t == 118:
                self.assertEqual(old.preview(at(119.99))["relation"], UNKNOWN)
            old.advance(at(t + 2))
        old.ingest([camera(120), pc(120)], received_utc=at(120))
        self.assertEqual(old.preview(at(120))["relation"], UNRELATED)
        new = LiveFocus(TASK, start_utc=at(121), config=LIVE, incremental=True)
        new.seed_recent(old, received_utc=at(121))
        row = new.preview(at(121))
        self.assertEqual((row["chat_seconds"], row["device_reason"]), (0, "phone_chat_grace"))
        self.assertEqual(old.advance(at(122))[0]["chat_seconds"], 122)

    def test_foreground_resolver_respects_specific_rules_and_partial_breaks(self):
        resolver = Mock(return_value=UNRELATED)
        profile = replace(TASK, content_resolver=resolver)
        self.assertEqual(TASK, profile)
        self.assertNotIn("content_resolver", repr(profile))
        tab = event("browser", 1, process="chrome.exe", surface="main_tab", domain="video.example",
                    title="Lab tutorial")
        row = replay(pc(1, 1, "chrome.exe"), tab, profile=profile)[0]
        self.assertEqual(row["relation"], WORK)
        resolver.assert_not_called()
        row = replay(tab, pc(1, 1), profile=profile)[0]
        self.assertEqual(row["unrelated_streak_windows"], 1)
        self.assertTrue(all(call.args[0].source == "pc" and call.args[1] == WORK
                            for call in resolver.call_args_list))
        generic = replace(tab, values={**tab.values, "domain": "other.example"})
        row = replay(pc(1, 1, "chrome.exe"), generic, profile=profile)[0]
        self.assertEqual((row["relation"], row["unrelated_streak_windows"]), (UNRELATED, 1))
        resolver.assert_called_with(generic, UNKNOWN)
        paused = replace(profile, breaks=((at(.25), at(10)),))
        row = replay(camera(1), phone(1, "Netflix"), profile=paused)[0]
        self.assertEqual((row["relation"], row["device_reason"]), (BREAK, "scheduled_break"))

    def test_new_policy_is_opt_in(self):
        plain = replace(LIVE, adaptive_devices=False)
        row = replay(phone(0, "小红书"), camera(1), config=plain)[0]
        self.assertEqual(row["relation"], UNRELATED)
        self.assertNotIn("device_reason", row)
        with self.assertRaises(ValueError):
            replace(LIVE, adaptive_devices=1)
