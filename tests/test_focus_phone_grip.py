"""Synthetic grip geometry. No camera, user data or network needed."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from unittest import TestCase

from data_fusion.focus_decision import _confirmed_grips, UNRELATED, WORK
from data_fusion.focus_evidence import _camera_sample
from tests.test_focus_device_policy import camera, pc, phone, replay


START = datetime(2026, 12, 12, tzinfo=timezone.utc)


def grip(index=1, *, score=.47, side="left", partial=False, wrist_visibility=.85,
         finger_visibility=.92, digest=None, motion="STABLE", pose="OK", accepted=True,
         shifted=False, edit=None, box=(125, 100, 153, 143)):
    identity = dict(session_id="trial", sample_id=f"s{index}", frame_id=index,
                    timestamp_utc=(START + timedelta(seconds=index)).isoformat(),
                    source_frame_sha256=digest or f"{index:064x}")
    points = []
    for name, x, y in [("wrist", 168, 150), ("index", 142, 130), ("pinky", 147, 133)]:
        reasons = (["arm_chain_incomplete", "same_side_arm_support_unreliable" if name == "wrist"
                    else "same_side_wrist_unreliable"] if partial else [])
        points.append(dict(pose_index=0, landmark_name=f"{side}_{name}", x=x/320, y=y/240,
                           visibility=wrist_visibility if name == "wrist" else finger_visibility,
                           presence=.98, score_qualified=True, reliable=not partial,
                           reliability_status="UNKNOWN" if partial else "RELIABLE",
                           reliability_reasons=reasons))
    if edit:
        edit(points)
    frame = dict(identity, frame_width=320, frame_height=240, pose_landmarks_json=json.dumps(points))
    hand = dict(identity, hand_status={side: dict(status="RELIABLE", reasons=[])},
                rois=[dict(hand=side, wrist_xy=[168, 150])])
    if shifted:
        hand["source_frame_sha256"] = "e" * 64
    prediction = dict(class_name="cell phone", source="local", accepted=accepted,
                      confidence=score, bbox_xyxy=list(box))
    return _camera_sample(frame, predictions=[prediction], status="ok", hand=hand,
                          pose={"status": pose}, motion={"camera_motion_status": motion})


class ModeratePhoneGripTests(TestCase):
    def test_committed_contact_survives_expiry_of_its_partner_but_never_an_input(self):
        last = grip(1)
        seed = last.observed_at, last.values["phone_grip_candidate"]
        next_frame = grip(3)
        self.assertEqual(_confirmed_grips([next_frame], START, previous=seed), {next_frame.evidence_id})
        self.assertFalse(_confirmed_grips([next_frame], seed[0], previous=seed))
        self.assertFalse(_confirmed_grips([grip(4)], START, previous=seed))
        self.assertFalse(_confirmed_grips([grip(3, side="right")], START, previous=seed))
        self.assertFalse(_confirmed_grips([camera(2, False, False), next_frame], START, previous=seed))

    def test_high_fps_and_short_object_dropouts(self):
        def sample(n):
            stamp = START + timedelta(seconds=n / 10)
            return replace(grip(n), observed_at=stamp, available_at=stamp)
        rapid = [sample(i) for i in range(1, 11)]
        self.assertEqual(_confirmed_grips(rapid, START), {f.evidence_id for f in rapid[2:]})
        first, second = grip(), grip(3)
        missed = camera(2, False)
        for view in ("not_seen", "one_far", "apart"):
            frame = replace(missed, values={**missed.values, "phone_view": view})
            self.assertEqual(bool(_confirmed_grips([first, frame, second], START)), view == "not_seen")
        moved = replace(second, values={**second.values, "phone_grip_candidate": ("left", .72, .5, "x")})
        missed = replace(missed, values={**missed.values, "phone_view": "not_seen"})
        self.assertFalse(_confirmed_grips([first, missed, moved], START))

    def test_low_scoring_pair_can_only_sustain_a_recent_matching_grip(self):
        def trace(t, side="left"):
            f = grip(t, score=.35, side=side)
            self.assertIn("phone_grip_support", f.values)
            self.assertNotIn("phone_grip_candidate", f.values)
            return f
        def quiet(t):
            f = camera(t, False)
            return replace(f, values={**f.values, "person_boxes": ((.1, .1, .9, .9),)})
        start = [phone(0, "TikTok"), pc(0), camera(0), pc(2, 2), quiet(2)]
        pair = [grip(4), grip(5)]
        rest = [pc(t, 2) for t in (4, 6, 8, 10, 12)] + [quiet(6), quiet(8), quiet(11), quiet(13)]
        supported = [trace(9), trace(10)]
        self.assertNotIn("phone_grip_support", grip(9, score=.29).values)
        self.assertFalse(_confirmed_grips(supported, START))
        rows = replay(*start, *pair, *rest, *supported, end=14)
        self.assertEqual([r["relation"] for r in rows[2:]], [UNRELATED]*4+[WORK])
        for bad in [[trace(9)], [trace(9, "right"), trace(10, "right")],
                    [trace(9), trace(10), pc(10.5, 10.5)]]:
            self.assertEqual(replay(*start, *pair, *rest, *bad, end=12)[-1]["relation"], WORK)
        self.assertTrue(all(r["relation"] == WORK for r in replay(*start, *rest, *supported, end=14)[1:]))

    def test_weak_observations_need_two_different_exposures_on_the_same_side(self):
        for side in ("left", "right"):
            first, second = grip(side=side), grip(2, side=side)
            self.assertIn("cell phone", first.values["adopted_labels"])
            self.assertEqual(first.values["interaction"], "unknown")
            self.assertEqual(first.values["phone_grip_candidate"][0], side)
            self.assertFalse(_confirmed_grips([first], START))
            self.assertEqual(_confirmed_grips([first, second], START), {second.evidence_id})
        for invalid in [grip(2, side="right"), grip(2, digest=f"{1:064x}"), grip(5)]:
            self.assertFalse(_confirmed_grips([grip(), invalid], START))

    def test_supported_fingers_can_corroborate_a_visible_wrist_with_an_occluded_elbow(self):
        pair = [grip(i, score=.4, partial=True, wrist_visibility=.73) for i in (1, 2)]
        self.assertEqual(_confirmed_grips(pair, START), {pair[-1].evidence_id})
        self.assertFalse(any(p.values["interaction"] == "phone_near_hand" for p in pair))
        for kwargs in [dict(wrist_visibility=.69), dict(wrist_visibility=.73, finger_visibility=.89),
                       dict(finger_visibility=.79), dict(shifted=True), dict(pose="NO_POSE"),
                       dict(motion="CAMERA_MOTION_SUSPECTED"), dict(motion="ERROR")]:
            with self.subTest(kwargs=kwargs):
                self.assertNotIn("phone_grip_candidate", grip(partial=True, **kwargs).values)

    def test_phone_alone_or_weak_or_misaligned_geometry_cannot_establish_contact(self):
        for kwargs in [dict(score=.399), dict(score=None), dict(accepted=False),
                       dict(box=(5, 10, 44, 65)), dict(box=(137, 125, 148, 135)),
                       dict(edit=lambda p: p.clear()), dict(edit=lambda p: p.pop()),
                       dict(edit=lambda p: p[1].update(landmark_name="right_index")),
                       dict(edit=lambda p: p[0].update(x=None)),
                       dict(edit=lambda p: p[0].update(visibility=.2)),
                       dict(edit=lambda p: p[0].update(crop_boundary_suspected=True)),
                       dict(edit=lambda p: p[0].update(reliability_reasons=["jump"])),
                       dict(edit=lambda p: p[2].update(presence=.5)),
                       dict(edit=lambda p: p[1].update(pose_index=1))]:
            with self.subTest(kwargs=kwargs):
                sample = grip(**kwargs)
                self.assertNotIn("phone_grip_candidate", sample.values)
                self.assertEqual(sample.values["interaction"], "unknown")
