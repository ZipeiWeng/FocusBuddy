"""Synthetic phone-contact geometry, independent of the camera and personal logs."""
import json
from unittest import TestCase

from data_fusion.focus_evidence import _camera_sample, _hand_phone


class PhoneContactTests(TestCase):
    def setUp(self):
        identity = {"session_id": "synthetic", "sample_id": "s1", "frame_id": 1,
                    "timestamp_utc": "2026-12-12T00:00:00Z", "source_frame_sha256": "a" * 64}
        self.index = {"pose_index": 0, "landmark_name": "left_index", "reliable": True,
                      "reliability_status": "RELIABLE", "x": 230 / 320, "y": 182 / 240}
        self.frame = {**identity, "frame_width": 320, "frame_height": 240,
                      "pose_landmarks_json": json.dumps([self.index])}
        self.roi = {"hand": "left", "wrist_xy": [247, 199]}
        self.hand = {**identity, "rois": [self.roi],
                     "hand_status": {"left": {"status": "RELIABLE", "reasons": []}}}
        self.phone = {"class_name": "cell phone", "accepted": True, "source": "local",
                      "bbox_xyxy": [199, 155, 227, 174], "confidence": .70}

    def test_reliable_index_contacts_phone_beyond_wrist_threshold_on_either_side(self):
        self.assertTrue(_hand_phone(self.hand, self.phone, self.frame))
        self.roi["hand"] = "right"
        self.hand["hand_status"]["right"] = self.hand["hand_status"].pop("left")
        self.assertFalse(_hand_phone(self.hand, self.phone, self.frame))
        self.index["landmark_name"] = "right_index"
        self.frame["pose_landmarks_json"] = json.dumps([self.index])
        self.assertTrue(_hand_phone(self.hand, self.phone, self.frame))

    def test_close_wrist_still_works_without_index(self):
        del self.frame["pose_landmarks_json"]
        self.assertFalse(_hand_phone(self.hand, self.phone, self.frame))
        self.roi["wrist_xy"] = [230, 182]
        self.assertTrue(_hand_phone(self.hand, self.phone, self.frame))

    def test_weak_or_invalid_local_detection_does_not_use_index(self):
        for score in (.59, None, 1.1):
            with self.subTest(confidence=score):
                self.assertFalse(_hand_phone(self.hand, dict(self.phone, confidence=score), self.frame))
        for box in ([199, 155, 321, 174], [199, 155, 227, 241], [227, 174, 199, 155], [0, 0, 10, 10]):
            with self.subTest(box=box):
                self.assertFalse(_hand_phone(self.hand, dict(self.phone, bbox_xyxy=box), self.frame))

    def test_mismatched_or_missing_frame_evidence_is_rejected(self):
        for change in ({"frame_id": 2}, {"sample_id": "s2"}, {"session_id": "another"},
                       {"source_frame_sha256": "b" * 64}, {"source_frame_sha256": None}):
            with self.subTest(**change):
                self.assertFalse(_hand_phone({**self.hand, **change}, self.phone, self.frame))
        self.roi.update(session_id="synthetic", sample_id="s1", frame_id=2)
        self.assertFalse(_hand_phone(self.hand, self.phone, self.frame))

    def test_unreliable_or_missing_wrist_cannot_be_replaced_by_index_alone(self):
        for status in ({}, {"status": "OCCLUDED"}, {"status": "RELIABLE", "reasons": ["jump"]}):
            with self.subTest(status=status):
                hand = dict(self.hand, hand_status={"left": status})
                self.assertFalse(_hand_phone(hand, self.phone, self.frame))
        for roi in ({"wrist_xy": [247, 199]}, {"hand": "left"},
                    dict(self.roi, wrist_xy=[320, 199]), dict(self.roi, wrist_xy=[20, 60])):
            with self.subTest(roi=roi):
                self.assertFalse(_hand_phone(dict(self.hand, rois=[roi]), self.phone, self.frame))

    def test_index_must_be_reliable_in_frame_and_near_phone_and_wrist(self):
        for change in ({"pose_index": 1}, {"landmark_name": "left_elbow"}, {"reliable": False},
                       {"reliability_status": "OCCLUDED"}, {"x": None}, {"y": 1.1}, {"x": -.01},
                       {"x": 245 / 320}, {"x": 200 / 320, "y": 156 / 240}):
            with self.subTest(**change):
                frame = dict(self.frame, pose_landmarks_json=json.dumps([{**self.index, **change}]))
                self.assertFalse(_hand_phone(self.hand, self.phone, frame))
        for missing in ("", "[]", "{}", "[null]", "broken JSON"):
            with self.subTest(missing=missing):
                frame = dict(self.frame, pose_landmarks_json=missing)
                self.assertFalse(_hand_phone(self.hand, self.phone, frame))

    def test_camera_adapter_checks_pose_and_motion_before_adopting_contact(self):
        for pose, motion, interaction in (("OK", "STABLE", "phone_near_hand"),
                                          ("OK", "CAMERA_MOTION_SUSPECTED", "unknown"),
                                          ("NO_POSE", "STABLE", "unknown")):
            with self.subTest(pose=pose, motion=motion):
                sample = _camera_sample(self.frame, predictions=[self.phone], status="ok", hand=self.hand,
                                        pose={"status": pose}, motion={"camera_motion_status": motion})
                self.assertEqual(sample.values["interaction"], interaction)
                self.assertIn("cell phone", sample.values["adopted_labels"])

    def test_clear_separation_requires_two_reliable_distant_wrists_and_no_other_contact(self):
        def view(*predictions):
            return _camera_sample(self.frame, predictions=list(predictions), status="ok", hand=self.hand,
                                  pose={"status": "OK"}, motion={"camera_motion_status": "STABLE"},
                                  full={"inference_status": "OK", "raw_detections": []}).values

        desk = dict(self.phone, bbox_xyxy=[5, 10, 30, 40])
        self.assertEqual(view(desk)["phone_view"], "one_far")
        self.hand["hand_status"]["right"] = {"status": "RELIABLE", "reasons": []}
        self.hand["rois"].append({"hand": "right", "wrist_xy": [145, 91]})
        self.assertEqual(view(desk)["phone_view"], "apart")
        self.assertNotIn("phone_view", view(desk, self.phone))
        self.assertNotIn("phone_view", view(dict(desk, confidence=.42)))
        self.assertEqual(view()["phone_view"], "not_seen")
        self.hand["source_frame_sha256"] = "0" * 64
        self.assertNotIn("phone_view", view(desk))

    def test_occluded_elbow_is_a_candidate_only_with_independent_visible_hand_geometry(self):
        wrist = dict(self.index, landmark_name="right_wrist", x=235/320, y=182/240,
                     reliable=False, score_qualified=True, visibility=.94, presence=.99,
                     reliability_status="UNKNOWN", reliability_reasons=["arm_chain_incomplete",
                                                                      "same_side_arm_support_unreliable"])
        index = dict(wrist, landmark_name="right_index", x=217/320, y=165/240)
        thumb = dict(index, landmark_name="right_thumb", x=222/320)
        self.roi["wrist_xy"] = [33, 100]
        def view(*points):
            frame = dict(self.frame, pose_landmarks_json=json.dumps(points))
            return _camera_sample(frame, predictions=[self.phone], status="ok", hand=self.hand,
                                  pose={"status": "OK"}, motion={"camera_motion_status": "STABLE"}).values
        candidate = view(wrist, index, thumb)
        self.assertEqual(candidate["phone_grip_candidate"][0], "right")
        self.assertEqual(candidate["interaction"], "unknown")
        self.assertNotIn("phone_view", candidate)
        self.assertNotIn("phone_grip_candidate", view(wrist, index))
        for change in ({"x": .1}, {"visibility": .2}, {"presence": .1}, {"reliability_status": "OCCLUDED"},
                       {"reliability_reasons": ["arm_chain_incomplete", "jump"]}, {"score_qualified": False},
                       {"crop_boundary_suspected": True}, {"landmark_name": "left_index"}):
            self.assertNotIn("phone_grip_candidate", view(wrist, dict(index, **change), thumb))
        self.hand["source_frame_sha256"] = "1" * 64
        self.assertNotIn("phone_grip_candidate", view(wrist, index, thumb))
