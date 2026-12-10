"""Motion-feature checks on synthetic pixels/landmarks; no physical camera."""
from __future__ import annotations

from copy import deepcopy
import math
import unittest

import cv2
import numpy as np

from data_collection.Camera.motion_features import MotionFeatureExtractor


def frame(value=0, shape=(240, 320, 3)):
    return np.full(shape, value, dtype=np.uint8)


def yolo(*, box=(80, 30, 240, 220), status="OK"):
    return {"inference_status": status, "raw_detections":
            None if status != "OK" else [] if box is None else
            [{"class_name": "person", "class_id": 0, "bbox_xyxy": list(box), "confidence": 0.9}]}


def landmark(index, x, y, *, visibility=0.9, presence=0.9, reliable=True):
    return {"pose_index": 0, "landmark_id": index, "landmark_name": str(index),
            "x": x, "y": y, "z": 0.0, "visibility": visibility,
            "presence": presence, "reliable": reliable}


def pose(dx=0, *, status="OK", hidden=()):
    points = [landmark(0, 0.5 + dx, 0.2), landmark(2, 0.47 + dx, 0.19),
              landmark(11, 0.4 + dx, 0.4), landmark(12, 0.6 + dx, 0.4),
              landmark(15, 0.3 + dx, 0.6), landmark(16, 0.7 + dx, 0.6)]
    for point in points:
        if point["landmark_id"] in hidden:
            point.update(visibility=0.1, reliable=False)
    return {"status": status, "landmarks": points if status == "OK" else []}


class MotionFeatureTests(unittest.TestCase):
    def sample(self, extractor, stamp, pixels=None, object_result=None, pose_result=None):
        return extractor.observe(frame() if pixels is None else pixels, timestamp_seconds=stamp,
                                 yolo=yolo() if object_result is None else object_result,
                                 pose=pose() if pose_result is None else pose_result)

    def test_first_frame_is_unknown_while_static_valid_second_frame_is_zero(self):
        extractor = MotionFeatureExtractor()
        first = self.sample(extractor, 10)
        self.assertIsNone(first["overall_motion_score"])
        self.assertEqual(first["overall_motion_status"], "WARMUP")
        self.assertIsNone(first["left_wrist_movement"])
        second = self.sample(extractor, 10.5)
        for key in ("overall_motion_score", "person_motion_score", "left_wrist_movement",
                    "right_wrist_movement", "head_movement", "upper_body_movement"):
            self.assertEqual(second[key], 0, key)
        self.assertEqual(second["overall_motion_status"], "OK")
        self.assertEqual(second["left_wrist_status"], "OK")
        self.assertEqual(second["motion_dt_seconds"], 0.5)
        self.assertEqual(second["pose_dt_seconds"], 0.5)

    def test_overall_absdiff_preserves_existing_normalized_intensity_method(self):
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1, frame(0))
        result = self.sample(extractor, 2, frame(255))
        self.assertEqual(result["overall_motion_score"], 1.0)
        self.assertEqual(result["person_motion_score"], 1.0)
        self.assertEqual(result["camera_motion_status"], "UNDETERMINED")

    def test_normalized_joint_speeds_use_actual_time_not_frame_counts(self):
        for interval, expected in ((0.5, 0.2), (1.0, 0.1)):
            with self.subTest(interval=interval):
                extractor = MotionFeatureExtractor()
                self.sample(extractor, 1, pose_result=pose())
                result = self.sample(extractor, 1 + interval, pose_result=pose(0.1))
                for name in ("left_wrist", "right_wrist", "head", "upper_body"):
                    self.assertAlmostEqual(result[name + "_movement"], expected)
                    self.assertEqual(result[name + "_status"], "OK")

    def test_occluded_wrist_is_missing_and_reappearance_starts_fresh_baseline(self):
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1)
        hidden = self.sample(extractor, 1.5, pose_result=pose(0.1, hidden=(15,)))
        self.assertIsNone(hidden["left_wrist_movement"])
        self.assertEqual(hidden["left_wrist_status"], "OCCLUDED")
        self.assertEqual(hidden["right_wrist_status"], "OK")
        reappeared = self.sample(extractor, 2, pose_result=pose(0.2))
        self.assertIsNone(reappeared["left_wrist_movement"])
        self.assertEqual(reappeared["left_wrist_status"], "WARMUP")
        result = self.sample(extractor, 2.5, pose_result=pose(0.2))
        self.assertEqual(result["left_wrist_movement"], 0)

    def test_skipped_pose_preserves_last_actual_time_but_never_emits_fake_measurements(self):
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1)
        skipped = self.sample(extractor, 1.25, pose_result=pose(status="SKIPPED"))
        self.assertIsNone(skipped["left_wrist_movement"])
        self.assertEqual(skipped["left_wrist_status"], "SKIPPED")
        self.assertIsNone(skipped["pose_dt_seconds"])
        result = self.sample(extractor, 1.5, pose_result=pose(0.1))
        self.assertEqual(result["pose_dt_seconds"], 0.5)
        self.assertEqual(result["left_wrist_movement"], 0.2)

    def test_no_pose_and_pose_failure_clear_landmark_baselines(self):
        for status in ("NO_POSE", "ERROR", "UNAVAILABLE", "DISABLED"):
            with self.subTest(status=status):
                extractor = MotionFeatureExtractor()
                self.sample(extractor, 1)
                absent = self.sample(extractor, 1.25, pose_result=pose(status=status))
                self.assertEqual(absent["head_status"], status)
                self.assertIsNone(absent["head_movement"])
                result = self.sample(extractor, 1.5, pose_result=pose(0.1))
                self.assertEqual(result["head_status"], "WARMUP")

    def test_yolo_skipped_does_not_reuse_old_person_as_current_and_retains_actual_dt(self):
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1)
        skipped = self.sample(extractor, 1.25, frame(50), object_result=yolo(status="SKIPPED"))
        self.assertEqual(skipped["person_motion_status"], "SKIPPED")
        self.assertIsNone(skipped["person_motion_score"])
        result = self.sample(extractor, 1.5, frame(100))
        self.assertEqual(result["person_dt_seconds"], 0.5)
        self.assertAlmostEqual(result["person_motion_score"], round(100 / 255, 5))

    def test_person_leaves_or_yolo_fails_motion_is_not_zero(self):
        for status, objects in (("NO_PERSON", yolo(box=None)), ("ERROR", yolo(status="ERROR"))):
            with self.subTest(status=status):
                extractor = MotionFeatureExtractor()
                self.sample(extractor, 1)
                result = self.sample(extractor, 1.5, object_result=objects, pose_result=pose(status="NO_POSE"))
                self.assertIsNone(result["person_motion_score"])
                self.assertEqual(result["person_motion_status"], status)
                result = self.sample(extractor, 2)
                self.assertEqual(result["person_motion_status"], "WARMUP")

    def test_multiple_people_are_ambiguous_and_disjoint_region_is_not_tracked(self):
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1, object_result=yolo(box=(0, 0, 120, 200)))
        changed = self.sample(extractor, 1.5, object_result=yolo(box=(200, 0, 320, 200)))
        self.assertEqual(changed["person_motion_status"], "PERSON_REGION_CHANGED")
        self.assertIsNone(changed["person_motion_score"])
        multiple = yolo()
        multiple["raw_detections"] += yolo(box=(0, 0, 80, 200))["raw_detections"]
        ambiguous = self.sample(extractor, 2, object_result=multiple)
        self.assertEqual(ambiguous["person_motion_status"], "AMBIGUOUS")
        multi_pose = pose()
        multi_pose["landmarks"] += [{**landmark(15, 0.2, 0.2), "pose_index": 1}]
        ambiguous = self.sample(extractor, 2.5, pose_result=multi_pose)
        self.assertEqual(ambiguous["left_wrist_status"], "AMBIGUOUS")

    def test_head_uses_same_common_points_when_visibility_set_changes(self):
        extractor = MotionFeatureExtractor()
        first = pose()
        self.sample(extractor, 1, pose_result=first)
        second = pose(hidden=(2,))
        result = self.sample(extractor, 1.5, pose_result=second)
        self.assertEqual(result["head_status"], "OK")
        self.assertEqual(result["head_movement"], 0)
        self.assertIsNone(self.sample(extractor, 2, pose_result=pose(hidden=(11,)))["upper_body_movement"])

    def test_multiple_yolo_people_block_single_pose_identity_switch_motion(self):
        extractor = MotionFeatureExtractor()
        objects = yolo()
        objects["raw_detections"] += yolo(box=(0, 0, 75, 200))["raw_detections"]
        before = deepcopy(objects)
        for stamp, shift in ((1, 0), (1.5, 0.1)):
            skeleton = pose(shift)
            raw_skeleton = deepcopy(skeleton)
            result = self.sample(extractor, stamp, object_result=objects, pose_result=skeleton)
            self.assertEqual(result["person_motion_status"], "AMBIGUOUS")
            self.assertIsNone(result["person_motion_score"])
            for feature in ("left_wrist", "right_wrist", "head", "upper_body"):
                self.assertEqual(result[feature + "_status"], "AMBIGUOUS")
                self.assertIsNone(result[feature + "_movement"])
            self.assertEqual(skeleton, raw_skeleton)
        self.assertEqual(objects, before)
        self.assertEqual(result["overall_motion_status"], "OK")
        self.assertEqual(result["overall_motion_score"], 0)
        recovered = self.sample(extractor, 2, pose_result=pose(0.2))
        self.assertEqual(recovered["left_wrist_status"], "WARMUP")
        self.assertIsNone(recovered["left_wrist_movement"])
        measured = self.sample(extractor, 2.5, pose_result=pose(0.2))
        self.assertEqual(measured["left_wrist_status"], "OK")
        self.assertEqual(measured["left_wrist_movement"], 0)

    def test_yolo_skipped_does_not_reuse_earlier_person_count_as_current_ambiguity(self):
        extractor = MotionFeatureExtractor()
        objects = yolo()
        objects["raw_detections"] += yolo(box=(0, 0, 75, 200))["raw_detections"]
        self.sample(extractor, 1, object_result=objects)
        first_skipped = self.sample(extractor, 1.5, object_result=yolo(status="SKIPPED"), pose_result=pose(0.1))
        self.assertEqual(first_skipped["person_motion_status"], "SKIPPED")
        self.assertEqual(first_skipped["left_wrist_status"], "WARMUP")
        second_skipped = self.sample(extractor, 2, object_result=yolo(status="SKIPPED"), pose_result=pose(0.2))
        self.assertEqual(second_skipped["person_motion_status"], "SKIPPED")
        self.assertEqual(second_skipped["left_wrist_status"], "OK")
        self.assertEqual(second_skipped["left_wrist_movement"], 0.2)

    def test_gap_frame_size_change_and_explicit_disconnect_reset_baselines(self):
        extractor = MotionFeatureExtractor(max_gap_seconds=1)
        self.sample(extractor, 1)
        gap = self.sample(extractor, 3)
        self.assertEqual(gap["overall_motion_status"], "GAP")
        self.assertIsNone(gap["overall_motion_score"])
        self.assertIsNone(gap["left_wrist_movement"])
        resized = self.sample(extractor, 3.5, frame(shape=(120, 160, 3)))
        self.assertEqual(resized["overall_motion_status"], "FRAME_SIZE_CHANGED")
        self.assertIsNone(resized["person_motion_score"])
        extractor.reset("CAMERA_DISCONNECTED")
        after = self.sample(extractor, 4)
        self.assertEqual(after["overall_motion_status"], "WARMUP")
        self.assertEqual(after["config"]["reset_reason"], "CAMERA_DISCONNECTED")

    def test_non_monotonic_and_invalid_times_do_not_divide_by_zero(self):
        for stamp in (1, 0.5, float("nan"), float("inf")):
            with self.subTest(stamp=stamp):
                extractor = MotionFeatureExtractor()
                self.sample(extractor, 1)
                result = self.sample(extractor, stamp)
                self.assertIsNone(result["overall_motion_score"])
                self.assertIsNone(result["left_wrist_movement"])
                self.assertIn(result["overall_motion_status"], ("NON_MONOTONIC_TIMESTAMP", "ERROR"))

    def test_global_textured_image_shift_marks_camera_motion_and_invalidates_body(self):
        extractor = MotionFeatureExtractor()
        rng = np.random.default_rng(33)
        pixels = rng.integers(0, 256, size=(240, 320), dtype=np.uint8)
        pixels = cv2.GaussianBlur(pixels, (5, 5), 0)
        pixels = cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
        self.sample(extractor, 1, pixels, object_result=yolo(box=None))
        moved = np.roll(pixels, 16, axis=1)
        result = self.sample(extractor, 1.5, moved, object_result=yolo(box=None), pose_result=pose(0.1))
        self.assertGreater(result["overall_motion_score"], 0)
        self.assertEqual(result["camera_motion_status"], "CAMERA_MOTION_SUSPECTED")
        self.assertEqual(result["left_wrist_status"], "CAMERA_MOTION_SUSPECTED")
        self.assertIsNone(result["left_wrist_movement"])
        self.assertIsNone(result["person_motion_score"])
        after = self.sample(extractor, 2, moved, object_result=yolo(box=None), pose_result=pose(0.1))
        self.assertEqual(after["left_wrist_status"], "WARMUP")

    def test_small_person_patch_motion_is_not_automatically_camera_motion(self):
        rng = np.random.default_rng(44)
        pixels = rng.integers(20, 230, size=(240, 320, 3), dtype=np.uint8)
        extractor = MotionFeatureExtractor()
        self.sample(extractor, 1, pixels, object_result=yolo(box=(120, 60, 200, 180)))
        moved = pixels.copy()
        moved[70:160, 130:180] = 0
        result = self.sample(extractor, 1.5, moved, object_result=yolo(box=(120, 60, 200, 180)))
        self.assertNotEqual(result["camera_motion_status"], "CAMERA_MOTION_SUSPECTED")
        self.assertGreater(result["person_motion_score"], 0)

    def test_invalid_coordinates_scores_and_missing_frame_do_not_make_fake_motion(self):
        for field, invalid in (("x", float("nan")), ("y", 1.2), ("visibility", 1.2), ("presence", None)):
            extractor = MotionFeatureExtractor()
            self.sample(extractor, 1)
            points = pose()
            wrist = next(item for item in points["landmarks"] if item["landmark_id"] == 15)
            wrist[field] = invalid
            if field == "presence":
                wrist.update(visibility=None, reliable=False)
            result = self.sample(extractor, 1.5, pose_result=points)
            self.assertIsNone(result["left_wrist_movement"])
        bad = MotionFeatureExtractor().observe(None, timestamp_seconds=1, yolo=yolo(), pose=pose())
        self.assertEqual(bad["overall_motion_status"], "ERROR")
        self.assertIsNone(bad["overall_motion_score"])

    def test_input_arrays_and_raw_observations_are_never_modified(self):
        extractor = MotionFeatureExtractor()
        pixels, objects, skeleton = frame(15), yolo(), pose()
        before_pixels, before_objects, before_skeleton = pixels.copy(), deepcopy(objects), deepcopy(skeleton)
        self.sample(extractor, 1, pixels, objects, skeleton)
        self.sample(extractor, 1.5, pixels, objects, skeleton)
        self.assertTrue(np.array_equal(pixels, before_pixels))
        self.assertEqual(objects, before_objects)
        self.assertEqual(skeleton, before_skeleton)
        self.assertNotIn("activity_type", extractor._empty())


if __name__ == "__main__":
    unittest.main()
