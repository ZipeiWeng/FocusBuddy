"""A phone may stay in one foreground app during a brief return to the PC."""
from dataclasses import replace
from unittest import TestCase

from data_fusion.focus_decision import UNRELATED, WORK
from data_fusion.focus_live import LiveFocus
from tests.test_focus_device_policy import LIVE, START, TASK, at, camera, pc, phone, replay


CONFIG = replace(LIVE, phone_receipt_max_age=16)
PC_START, LAST_INPUT, PICKUP = 24, 30, 36


def visit(app="TikTok", *, end=60, pickup=PICKUP, paired=False, verified=True, on_desk=False):
    """One iPhone report only. The PC receives real input from 24 to 30 seconds."""
    report = phone(0, app)
    if paired:
        report = replace(report, values={**report.values, "unlocked_at_report": True})
    samples = [report]
    for t in range(0 if verified else PC_START, end, 2):
        samples.append(pc(t, min(t, LAST_INPUT) if t >= PC_START else -10))
        frame = camera(t, hand=t < PC_START or t >= pickup)
        if on_desk and t >= PC_START:
            frame = replace(frame, values={**camera(t, False).values, "adopted_labels": ("cell phone",)})
        samples.append(frame)
    return samples


class PhoneResumeTests(TestCase):
    def test_short_detection_dropout_does_not_cancel_a_second_pickup(self):
        samples = visit(end=36, paired=True)
        samples.extend((pc(36, 30), camera(36), pc(38, 30), pc(40, 30), camera(40)))
        for t in (37, 37.5, 38, 38.6):
            missing = camera(t, False)
            samples.append(replace(missing, values={**missing.values, "phone_view": "not_seen"}))
        rows = replay(*samples, end=42, config=CONFIG)
        self.assertEqual([r["unrelated_streak_windows"] for r in rows[-3:]], [1, 2, 3])
        for reset in (pc(38.8, 38.8), phone(38.8, None, "locked", "device_locked"),
                      replace(missing, values={**missing.values, "phone_view": "apart"})):
            extra = [r for r in samples if r.evidence_id != reset.evidence_id]
            self.assertEqual(replay(*extra, reset, end=40, config=CONFIG)[-1]["relation"], WORK)

    def test_live_newly_delivered_contact_votes_once_at_window_boundary(self):
        monitor = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        for t in range(0, 36, 2):
            items = [item for item in visit(end=36) if item.observed_at == at(t)]
            monitor.ingest(items, received_utc=at(t))
            monitor.advance(at(t + 2))
        for count, t in enumerate((36, 38, 40), 1):
            monitor.ingest([camera(t - .2), pc(t, 30)], received_utc=at(t + 1))
            self.assertEqual(monitor.preview(at(t + 1))["relation"], UNRELATED)
            row = monitor.advance(at(t + 2))[0]
            self.assertEqual(row["unrelated_streak_windows"], count)
        monitor.ingest([pc(42, 30)], received_utc=at(42))
        self.assertEqual(monitor.advance(at(44))[0]["unrelated_streak_windows"], 0)

    def test_put_down_switches_to_reading_without_keyboard_and_allows_second_pickup(self):
        report = phone(0, "抖音")
        samples = [replace(report, values={**report.values, "unlocked_at_report": True})]
        for t in range(0, 44, 2):
            frame = camera(t, hand=t < 8 or t >= 34)
            if 8 <= t < 34:
                frame = replace(frame, values={**frame.values, "phone_view": "apart",
                                               "adopted_labels": ("cell phone",)})
            samples.extend((pc(t), frame))
        samples.append(phone(22, "抖音", action="foreground_observed"))
        rows = replay(*samples, end=44, config=CONFIG)
        self.assertTrue(all(r["relation"] == UNRELATED for r in rows[:4]))
        self.assertTrue(all(r["relation"] == WORK and "phone_context" not in r for r in rows[4:17]))
        self.assertTrue(all(r["relation"] == UNRELATED for r in rows[17:]))

    def test_true_phone_switch_wins_over_camera_until_new_desktop_input_or_lock(self):
        samples = [phone(0, "TikTok"), pc(0), camera(0), pc(2, 2), pc(4, 2), pc(6, 2)]
        for t in (2, 4, 6):
            frame = camera(t, False)
            samples.append(replace(frame, values={**frame.values, "phone_view": "apart"}))
        for change in (phone(3, "抖音"), phone(3, "TikTok"),
                       replace(phone(3), values={**phone(3, "TikTok", action="foreground_observed").values,
                                                 "unlocked_at_report": True})):
            with self.subTest(report=change.values):
                rows = replay(*samples, change, end=8, config=CONFIG)
                self.assertEqual([r["relation"] for r in rows], [UNRELATED, WORK, UNRELATED, UNRELATED])
                for stop in (pc(6.5, 6.5), phone(6.5, None, "locked", "device_locked"),
                             phone(6.5, None, "inactive", "closed")):
                    self.assertEqual(replay(*samples, change, stop, end=8, config=CONFIG)[-1]["relation"], WORK)

    def test_partial_separation_tolerates_one_miss_then_pauses_and_restarts_chat_grace(self):
        for view in ("not_seen", "one_far"):
            samples = [phone(0, "微信"), pc(0), camera(0)]
            for t in range(2, 16, 2):
                frame = camera(t, hand=t == 4 or t >= 12)
                if not frame.values["interaction"] == "phone_near_hand":
                    frame = replace(frame, values={**frame.values, "phone_view": view})
                samples.extend([pc(t), frame])
            rows = replay(*samples, end=16, config=CONFIG)
            self.assertEqual([r["chat_seconds"] for r in rows], [2, 4, 6, 8, 0, 0, 2, 4])

    def test_preview_stops_on_put_down_and_ignores_earlier_contact_in_the_same_window(self):
        monitor = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        monitor.ingest([phone(0, "TikTok"), pc(0), camera(0)], received_utc=at(0))
        monitor.advance(at(2))
        frame = camera(2.1, False)
        away = replace(frame, values={**frame.values, "phone_view": "apart"})
        monitor.ingest([camera(2), away, pc(2)], received_utc=at(2.2))
        self.assertEqual(monitor.preview(at(2.2))["relation"], WORK)
        self.assertEqual(monitor.advance(at(4))[0]["relation"], WORK)
        monitor.ingest([camera(4)], received_utc=at(4))
        self.assertEqual(monitor.preview(at(4))["relation"], UNRELATED)
        # A brief pickup while paused can end before the window closes.
        frame = camera(4.2, False)
        away = replace(frame, values={**frame.values, "phone_view": "apart"})
        monitor.ingest([away, camera(4.4, False), pc(4.4)], received_utc=at(4.5))
        self.assertEqual(monitor.preview(at(4.5))["relation"], WORK)
        self.assertEqual(monitor.advance(at(6))[0]["relation"], WORK)

    def test_missing_pose_does_not_undo_release_or_let_lit_phone_vote_forever(self):
        away = camera(2, False)
        away = replace(away, values={**away.values, "phone_view": "apart"})
        rows = replay(phone(0, "TikTok"), camera(0), pc(0), away, camera(2.2, False),
                      pc(2), camera(4, False), pc(4), end=6, config=CONFIG)
        self.assertEqual([r["relation"] for r in rows], [UNRELATED, WORK, WORK])
        for held_first in (True, False):
            samples = [phone(0, "TikTok")]
            for t in range(0, 16, 2):
                frame = camera(t, held_first and t == 0)
                frame = replace(frame, values={**frame.values, "adopted_labels": ("cell phone",),
                                               "person_boxes": ((0, 0, .8, 1),)})
                samples.extend([pc(t), frame])
            rows = replay(*samples, end=16, config=CONFIG)
            self.assertEqual(rows[0]["relation"], UNRELATED)
            self.assertTrue(all(r["relation"] == WORK for r in rows[3:]))

    def test_foreground_refresh_and_presence_gap_cannot_revive_a_released_phone(self):
        away = camera(2.5, False)
        away = replace(away, values={**away.values, "phone_view": "apart"})
        rows = replay(phone(0, "TikTok"), camera(0), pc(0), pc(2), pc(4), pc(6), pc(8),
                      phone(2, "TikTok", action="foreground_observed"), away, camera(4, False, False),
                      camera(6, False), camera(8, True), end=10, config=CONFIG)
        self.assertEqual(rows[0]["relation"], UNRELATED)
        self.assertEqual(rows[1]["relation"], WORK)
        self.assertNotIn("phone_context", rows[2])
        self.assertEqual(rows[3]["relation"], WORK)
        self.assertEqual(rows[4]["relation"], UNRELATED)

    def test_hidden_elbow_needs_matching_hand_and_phone_on_two_new_exposures(self):
        def candidate(t, side="right", x=.6, digest="a"):
            frame = camera(t, False)
            return replace(frame, values={**frame.values, "adopted_labels": ("cell phone",),
                                          "phone_grip_candidate": (side, x, .4, digest)})
        initial = [phone(0, "TikTok"), pc(0), camera(0), pc(2, 2), camera(2, False),
                   pc(4, 2), candidate(4)]
        for more in ([], [candidate(5)], [candidate(5, "left", digest="b")],
                     [candidate(5, x=.9, digest="b")], [pc(4.5, 4.5), candidate(5, digest="b")]):
            self.assertEqual(replay(*initial, *more, end=6, config=CONFIG)[-1]["relation"], WORK)
        rows = replay(*initial, candidate(5, digest="b"), end=6, config=CONFIG)
        self.assertEqual(rows[-1]["device_reason"], "phone_grip_confirmed")
        self.assertEqual(rows[-1]["relation"], UNRELATED)

    def test_same_tiktok_visit_rearms_after_work_without_another_open_event(self):
        for paired in (False, True):
            with self.subTest(paired=paired):
                rows = replay(*visit(paired=paired), end=60, config=CONFIG)
                self.assertTrue(any(r["alert"] for r in rows[:PC_START // 2]))
                self.assertTrue(all(r["relation"] == WORK for r in rows[PC_START // 2:PICKUP // 2]))
                resumed = rows[PICKUP // 2:]
                self.assertEqual(resumed[0]["source_health"]["phone"]["status"], "stale")
                self.assertTrue(all(r["relation"] == UNRELATED for r in resumed))
                self.assertEqual(resumed[0].get("phone_context"), rows[0]["phone_context"])
                self.assertEqual(resumed[0]["unrelated_streak_windows"], 1)
                self.assertEqual(sum(r["alert"] for r in resumed), 1)

    def test_lock_close_disconnect_or_app_change_revokes_old_tiktok_context(self):
        for change in (phone(33, None, "locked", "device_locked"), phone(33, None, "inactive", "closed"),
                       phone(33, None, "disconnected", "disconnected"), phone(33, "Word")):
            with self.subTest(change=change.values):
                rows = replay(*visit(), change, end=60, config=CONFIG)
                self.assertTrue(any(r["alert"] for r in rows[:PC_START // 2]))
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PICKUP // 2:]))

    def test_no_revival_from_desk_phone_unverified_old_report_or_late_pickup(self):
        for scenario in (dict(on_desk=True), dict(paired=True, on_desk=True),
                         dict(verified=False), dict(pickup=104)):
            with self.subTest(**scenario):
                rows = replay(*visit(end=120, **scenario), end=120, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED or r["alert"] for r in rows[PC_START // 2:]))

    def test_motion_or_absence_during_pc_use_breaks_the_visit(self):
        moved = camera(33)
        moved = replace(moved, values={**moved.values, "camera_motion_status": "CAMERA_MOTION_SUSPECTED"})
        for interruption in (moved, camera(33, hand=False, present=False)):
            with self.subTest(interruption=interruption.values):
                rows = replay(*visit(), interruption, end=60, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PICKUP // 2:]))

    def test_chat_grace_restarts_at_new_pickup_not_original_open_or_last_pc_input(self):
        for app in ("微信", "小红书", "WhatsApp"):
            with self.subTest(app=app):
                end = PICKUP + 128
                rows = replay(*visit(app, end=end), end=end, config=CONFIG)
                self.assertEqual(rows[PC_START // 2 - 1]["chat_seconds"], PC_START)
                self.assertEqual(rows[PICKUP // 2 - 1]["chat_seconds"], 0)
                resumed = rows[PICKUP // 2:]
                self.assertFalse(any(r["relation"] == UNRELATED for r in resumed[:59]))
                self.assertEqual(resumed[58]["chat_seconds"], 118)
                self.assertEqual((resumed[59]["chat_seconds"], resumed[59]["relation"]), (120, UNRELATED))
                self.assertTrue(any(r["alert"] for r in resumed[59:]))

    def test_live_preview_and_closed_windows_agree_on_second_pickup(self):
        monitor = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        samples = visit(end=80, pickup=62)
        closed = []
        for t in range(0, 80, 2):
            monitor.ingest([s for s in samples if s.observed_at == at(t)], received_utc=at(t))
            preview = monitor.preview(at(t + 1))
            if t >= 62:
                self.assertEqual(preview["relation"], UNRELATED)
            closed.extend(monitor.advance(at(t + 2)))
        self.assertEqual(sum(r["alert"] for r in closed), 2)
        self.assertEqual([r["relation"] for r in closed],
                         [r["relation"] for r in replay(*samples, end=80, config=CONFIG)])


def long_pc_visit(*contacts, paired=True, desk=False, renewed_input=False):
    """Work from 24s through 96s without another iOS app transition."""
    samples = visit(end=PC_START, paired=paired)
    for t in range(PC_START, 128, 2):
        last_input = 106 if renewed_input and t >= 106 else min(t, 96)
        frame = camera(t, hand=t in contacts)
        if desk and t not in contacts:
            frame = replace(frame, values={**frame.values, "adopted_labels": ("cell phone",)})
        samples.extend([pc(t, last_input), frame])
    return samples


class PairedPhoneReacquisitionTests(TestCase):
    def test_two_new_contacts_rearm_a_paired_visit_after_over_a_minute_of_pc_work(self):
        rows = replay(*long_pc_visit(104, 110), end=128, config=CONFIG)
        self.assertTrue(any(r["alert"] for r in rows[:PC_START // 2]))
        self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PC_START // 2:110 // 2]))
        resumed = rows[110 // 2:]
        self.assertEqual(resumed[0]["relation"], UNRELATED)
        self.assertEqual(resumed[0]["unrelated_streak_windows"], 1)
        self.assertEqual(resumed[0]["source_health"]["phone"]["status"], "stale")
        self.assertEqual(resumed[0].get("phone_context"), rows[0]["phone_context"])
        self.assertTrue(any(r["alert"] for r in resumed))

    def test_old_or_single_contact_cannot_restart_a_long_pause(self):
        for contacts, options in (((104,), {}), ((104,), {"desk": True}),
                                  ((104, 114), {}),  # More than 8s apart.
                                  ((104, 110), {"renewed_input": True}),
                                  ((104, 110, 112, 114), {"paired": False})):
            with self.subTest(contacts=contacts, **options):
                rows = replay(*long_pc_visit(*contacts, **options), end=128, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED or r["alert"] for r in rows[PC_START // 2:]))

    def test_loss_of_person_or_app_invalidates_even_repeated_hand_contacts(self):
        for change in (camera(107, hand=False, present=False), phone(107, None, "locked", "device_locked"),
                       phone(107, None, "inactive", "closed"), phone(107, "Word")):
            with self.subTest(change=change.values):
                rows = replay(*long_pc_visit(104, 110, 112, 114), change, end=128, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PC_START // 2:]))

    def test_one_missing_window_during_short_pc_pause_preserves_paired_visit(self):
        samples = [s for s in visit(end=60, paired=True, pickup=60)
                   if s.source != "camera" or s.observed_at not in (at(28), at(PICKUP))]
        # [28, 30) has no new frame, but the last healthy one is only 2.1s old.
        samples.extend((camera(27.9, hand=False), camera(PICKUP)))
        rows = replay(*samples, end=60, config=CONFIG)
        self.assertEqual(rows[28 // 2]["source_health"]["camera"]["status"], "fresh")
        self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PC_START // 2:PICKUP // 2]))
        self.assertEqual(rows[PICKUP // 2]["relation"], UNRELATED)
        self.assertTrue(any(r["alert"] for r in rows[PICKUP // 2:]))
