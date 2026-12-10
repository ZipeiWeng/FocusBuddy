"""A lit phone is put down and picked up without a new iOS app event or wrist pose."""
from dataclasses import replace
from hashlib import sha256
from unittest import TestCase

from data_fusion.focus_decision import UNRELATED, WORK
from data_fusion.focus_evidence import _camera_sample
from data_fusion.focus_live import LiveFocus
from tests.test_focus_device_policy import START, TASK, at, pc, phone, replay
from tests.test_focus_phone_resume import CONFIG, LAST_INPUT, PICKUP, visit


PERSON = (110, 57, 308, 238)
RAISED = (128, 115, 150, 149)
FLAT = (111, 205, 153, 218)
LIFT = ((111, 125, 133, 159), (117, 121, 139, 155), (123, 118, 145, 152), RAISED)


def sample(t, box, *, people=(PERSON,), pixels=None, motion="STABLE", body_motion=None, score=.62):
    frame = dict(timestamp_utc=at(t).isoformat(), session_id="synthetic", sample_id=str(t),
                 frame_id=int(t * 2), frame_width=320, frame_height=240,
                 source_frame_sha256=sha256(str(t if pixels is None else pixels).encode()).hexdigest())
    detections = [dict(class_name="person", bbox_xyxy=p, confidence=.78) for p in people]
    if box:
        detections.append(dict(class_name="cell phone", bbox_xyxy=box, confidence=score))
    return _camera_sample(frame, status="ok", pose={"status": "NO_POSE"},
                          motion={"camera_motion_status": motion, "person_motion_score": body_motion,
                                  "person_motion_status": "OK" if body_motion is not None else "UNKNOWN"},
                          full={"inference_status": "OK", "raw_detections": detections},
                          predictions=[dict(d, source="local", accepted=True) for d in detections])


def pickup(*, paired=True, people=(PERSON,), path=LIFT, repeated=False, app="TikTok",
           before=None, missed=()):
    samples = visit(app, end=PICKUP - 2, paired=paired)
    for t in (PICKUP - 3, PICKUP - 2.5):
        samples.append(sample(t, before, people=() if t in missed else people))
    for t in range(PICKUP - 2, PICKUP + 10, 2):
        samples.append(pc(t, LAST_INPUT))
        for quarter in range(4):
            stamp = t + quarter / 2
            i = int(2 * (stamp - PICKUP))
            box = before if i < 0 else path[min(i, len(path) - 1)]
            samples.append(sample(stamp, box, people=() if stamp in missed else people,
                                  pixels="frozen" if repeated else None))
    return samples


class PhoneLiftTests(TestCase):
    def test_preview_pickup_survives_commit_box_growth_and_sparse_detections(self):
        # The phone appears, is partially covered, then comes back at a new
        # position. The first part of the trajectory expires before commit.
        samples = visit(end=36, paired=True) + [pc(t, LAST_INPUT) for t in range(36, 48, 2)]
        part, whole = (108, 132, 133, 160), (106, 133, 128, 182)
        for stamp, box, score in (
                (36, None, 0), (36.4, None, 0), (36.8, (140, 132, 163, 161), .45),
                (37.4, (133, 134, 159, 164), .63), (38, None, 0), (38.5, None, 0),
                (39.1, (118, 131, 138, 156), .39), (39.5, part, .82), (39.8, part, .68),
                (40.3, part, .71), (40.7, whole, .33), (41.1, None, 0),
                (41.5, (222, 65, 288, 161), .27), (41.9, whole, .34),
                (42.4, None, 0), (43, None, 0), (43.6, None, 0), (44.1, whole, .38),
                (44.8, whole, .34), (45.6, FLAT, .70), (46.1, None, 0)):
            # Offset by 1s so the first detection precedes the 36s boundary.
            samples.append(sample(stamp - 1, box, score=score))
        live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        samples.sort(key=lambda s: s.observed_at)
        for i in range(1, 193):
            now = at(i / 4)
            while samples and samples[0].observed_at < now:
                item = samples.pop(0)
                live.ingest([item], received_utc=item.observed_at)
            live.advance(now)
            row = live.preview(now)
            if 38.75 <= i / 4 <= 44.5:
                self.assertEqual(row["relation"], UNRELATED, i / 4)
            if i / 4 >= 44.75:
                self.assertEqual(row["relation"], WORK, i / 4)

    def test_fast_lift_after_an_app_open_while_typing_needs_new_body_evidence(self):
        report = phone(0, "TikTok")
        paired = replace(report, values={**report.values, "unlocked_at_report": True})
        for motion, expect in ((None, False), (.004, False), (.04, True)):
            samples = [paired]
            for t in range(0, 34, 2):
                samples.extend([pc(t, min(t, 18)), sample(t, None)] if t < 22 else [pc(t, 18)])
            for i in range(24):
                samples.append(sample(22 + i / 2, (116, 138, 142, 163),
                                      body_motion=motion if i == 0 else .007))
            rows = replay(*samples, end=34, config=CONFIG)
            self.assertFalse(any(r["alert"] for r in rows[:11]))
            self.assertEqual(any(r["alert"] for r in rows[11:]), expect)

    def test_paired_visit_follows_tilted_box_through_short_low_score_gap(self):
        report = phone(0, "TikTok")
        samples = [replace(report, values={**report.values, "unlocked_at_report": True})]
        samples.extend(pc(t) for t in range(0, 22, 2))
        for i in range(44):
            samples.append(sample(i/2, (115, 139, 141, 164) if i < 34 else FLAT,
                                  score=.26 if i in (12, 13) else .63))
        rows = replay(*samples, end=22, config=CONFIG)
        self.assertTrue(all(r["relation"] == UNRELATED for r in rows[:8]))
        self.assertTrue(all(r["relation"] == WORK for r in rows[-2:]))

    def test_late_body_motion_does_not_revive_a_static_desk_phone(self):
        samples = pickup(path=(FLAT,))
        samples.append(sample(39.2, FLAT, body_motion=.12))
        rows = replay(*samples, end=46, config=CONFIG)
        self.assertFalse(any(r["alert"] for r in rows[18:]))

    def test_a_visible_flat_to_raised_transition_can_span_missing_motion_frames(self):
        # A slow camera can see both positions without a picture of the transit.
        for path, expected in (((RAISED,), UNRELATED), (((116, 178, 138, 212),), WORK)):
            rows = replay(*pickup(before=FLAT, path=path), end=PICKUP + 10, config=CONFIG)
            self.assertEqual(rows[-1]["relation"], expected)

    def test_motion_does_not_bypass_the_chat_grace_period(self):
        for app in ("WeChat", "WhatsApp", "小红书"):
            rows = replay(*pickup(app=app), end=PICKUP + 10, config=CONFIG)
            self.assertEqual(rows[-1]["device_reason"], "phone_chat_grace")
            self.assertLessEqual(rows[-1]["chat_seconds"], 10)
            self.assertFalse(any(r["alert"] for r in rows))

    def test_same_app_resumes_after_pc_with_no_wrist_or_second_open(self):
        for before in (None, FLAT):
            with self.subTest(before=before):
                rows = replay(*pickup(before=before), end=PICKUP + 10, config=CONFIG)
                self.assertEqual(rows[PICKUP // 2 - 1]["relation"], WORK)
                self.assertTrue(all(r["relation"] == UNRELATED for r in rows[-4:]))
                self.assertEqual(rows[-1].get("phone_context"), rows[0]["phone_context"])
                self.assertEqual(rows[-1]["source_health"]["phone"]["status"], "stale")
                self.assertTrue(any(r["alert"] for r in rows[PICKUP // 2:]))

    def test_last_keystroke_after_flat_frame_keeps_desk_baseline_only(self):
        # Last desk exposure at 35.5, last keystroke at 35.9, first raised frame at 36.
        for path, expected in ((LIFT, True), ((RAISED,), True), ((FLAT,), False)):
            with self.subTest(path=path):
                samples = [s for s in pickup(before=FLAT, path=path)
                           if s.source != "pc" or s.observed_at < at(PICKUP)]
                samples.extend(pc(t, PICKUP - .1) for t in range(PICKUP, PICKUP + 10, 2))
                rows = replay(*samples, end=PICKUP + 10, config=CONFIG)[PICKUP // 2:]
                self.assertEqual(any(r["alert"] for r in rows), expected)
                if not expected:
                    self.assertTrue(all(r["relation"] == WORK for r in rows))

    def test_passive_same_app_refresh_preserves_pairing_but_cannot_resume_by_itself(self):
        refresh = phone(PICKUP - .2, "TikTok", action="foreground_observed")
        for path, expected in ((LIFT, True), ((FLAT,), False)):
            with self.subTest(path=path):
                rows = replay(*pickup(path=path), refresh, end=PICKUP + 10, config=CONFIG)
                self.assertEqual(rows[PICKUP // 2 - 1]["relation"], WORK)
                self.assertEqual(any(r["alert"] for r in rows[PICKUP // 2:]), expected)
                if expected:
                    self.assertEqual(rows[-1].get("phone_context"), rows[0]["phone_context"])
        for edge in (phone(PICKUP + 4.1, None, "locked", "device_locked"),
                     phone(PICKUP + 4.1, "Word")):
            with self.subTest(edge=edge.values):
                rows = replay(*pickup(), refresh, edge, end=PICKUP + 10, config=CONFIG)
                self.assertEqual(rows[-4]["relation"], UNRELATED)
                self.assertTrue(all(r["relation"] != UNRELATED for r in rows[-3:]))

    def test_one_unknown_motion_frame_does_not_erase_a_confirmed_lift(self):
        # Presence is still confirmed. Neither a scene shift nor a release was observed.
        samples = pickup() + [sample(PICKUP + 2.4, None, motion="UNKNOWN")]
        rows = replay(*samples, end=PICKUP + 10, config=CONFIG)[PICKUP // 2:]
        self.assertTrue(all(r["relation"] == UNRELATED for r in rows))
        self.assertTrue(any(r["alert"] for r in rows))

    def test_unknown_motion_cannot_renew_a_lift_indefinitely(self):
        samples = [s for s in pickup() if s.source != "camera" or s.observed_at < at(PICKUP + 2)]
        samples.extend(sample(PICKUP + i / 2, RAISED, motion="UNKNOWN") for i in range(4, 20))
        rows = replay(*samples, end=PICKUP + 10, config=CONFIG)[PICKUP // 2:]
        self.assertEqual(rows[0]["relation"], UNRELATED)
        self.assertTrue(all(r["relation"] == WORK and r["unrelated_streak_windows"] == 0
                            for r in rows[2:]))
        self.assertFalse(any(r["alert"] for r in rows))

    def test_one_missing_person_frame_preserves_only_the_paused_app_identity(self):
        # Misses may fall within a window or straddle a 2s boundary.
        for missed in ((33.5,), (34.5,), (33.5, 34), (34.5, 35)):
            with self.subTest(missed=missed):
                rows = replay(*pickup(missed=missed), end=PICKUP + 10, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[16:PICKUP // 2]))
                resumed = rows[PICKUP // 2:]
                if len(missed) == 1:
                    self.assertTrue(any(r["alert"] for r in resumed))
                else:
                    self.assertFalse(any(r["relation"] == UNRELATED for r in resumed))

    def test_live_previews_do_not_create_extra_votes(self):
        live = LiveFocus(TASK, start_utc=START, config=CONFIG, incremental=True)
        samples = pickup()
        closed = []
        for t in range(0, PICKUP + 10, 2):
            for offset in (0, .5, 1, 1.5):
                now = at(t + offset)
                live.ingest([s for s in samples if s.observed_at == now], received_utc=now)
                preview = live.preview(at(t + offset + .1))
                if t >= PICKUP + 2:
                    self.assertEqual(preview["relation"], UNRELATED)
            closed.extend(live.advance(at(t + 2)))
        expected = replay(*samples, end=PICKUP + 10, config=CONFIG)
        self.assertEqual([r["unrelated_streak_windows"] for r in closed],
                         [r["unrelated_streak_windows"] for r in expected])

    def test_flat_phone_and_renewed_pc_use_stop_the_warning(self):
        for box, last_input in ((FLAT, LAST_INPUT), (RAISED, PICKUP + 10)):
            with self.subTest(box=box):
                samples = pickup() + [pc(PICKUP + 10, last_input)]
                samples.extend(sample(PICKUP + 10 + dt, box) for dt in (0, .5, 1, 1.5))
                rows = replay(*samples, end=PICKUP + 12, config=CONFIG)
                self.assertEqual(rows[-2]["relation"], UNRELATED)
                self.assertEqual(rows[-1]["relation"], WORK)
                self.assertEqual(rows[-1]["unrelated_streak_windows"], 0)

    def test_another_lift_after_reading_without_new_pc_input(self):
        samples = pickup()
        for t in range(46, 60, 2):
            samples.append(pc(t, LAST_INPUT))
            for dt in (0, .5, 1, 1.5):
                box = FLAT if t < 50 else LIFT[int(2 * dt)] if t == 50 else RAISED
                samples.append(sample(t + dt, box))
        rows = replay(*samples, end=60, config=CONFIG)
        self.assertTrue(all(r["relation"] == WORK for r in rows[23:25]))
        self.assertTrue(any(r["alert"] for r in rows[25:]))
        self.assertEqual(rows[-1].get("phone_context"), rows[0]["phone_context"])

    def test_ambiguous_or_unchanged_scene_cannot_reactivate_old_app(self):
        for options in (dict(path=(RAISED,)), dict(path=(FLAT,)), dict(repeated=True),
                        dict(paired=False), dict(people=(PERSON, (1, 53, 94, 218)))):
            with self.subTest(**options):
                rows = replay(*pickup(**options), end=PICKUP + 10, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PICKUP // 2:]))

    def test_lock_switch_and_camera_movement_cancel_recovery(self):
        for interruption in (phone(35.25, None, "locked", "device_locked"), phone(35.25, "Word"),
                             sample(35.25, None, motion="CAMERA_MOTION_SUSPECTED")):
            with self.subTest(source=interruption.source):
                rows = replay(*pickup(), interruption, end=PICKUP + 10, config=CONFIG)
                self.assertFalse(any(r["relation"] == UNRELATED for r in rows[PICKUP // 2:]))
