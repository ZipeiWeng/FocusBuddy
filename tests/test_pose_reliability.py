"""Synthetic per-joint checks test usability logic, not localization accuracy."""
from copy import deepcopy
import unittest

from data_collection.Camera.pose_reliability import PoseReliabilityEvaluator, STATUSES


POSITIONS = {0: (0.5, 0.18), 11: (0.35, 0.35), 12: (0.65, 0.35),
             13: (0.25, 0.52), 14: (0.75, 0.52), 15: (0.25, 0.75), 16: (0.75, 0.75),
             23: (0.38, 0.8), 24: (0.62, 0.8)}


def observation(**changes):
    points = [{"pose_index": 0, "landmark_id": identifier, "landmark_name": str(identifier),
               "x": xy[0], "y": xy[1], "z": -0.12, "visibility": 0.99, "presence": 0.99,
               "score_qualified": True, "reliable": True, "missing_reason": "",
               "world_x": 1.0, "model_x": xy[0]}
              for identifier, xy in POSITIONS.items()]
    return {"status": "OK", "pose_count": 1, "model_name": "synthetic.task",
            "landmarks": points, "config": {"raw_setting": True}, **changes}


def point(result, identifier):
    return next(item for item in result["landmarks"] if item["landmark_id"] == identifier)


class PoseReliabilityTests(unittest.TestCase):
    def evaluate(self, evaluator, data=None, time=1.0, size=(320, 240)):
        return evaluator.evaluate(data if data is not None else observation(), timestamp_seconds=time, frame_size=size)

    def test_raw_observation_and_model_scores_remain_unchanged(self):
        source = observation()
        before = deepcopy(source)
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        self.assertEqual(source, before)
        for raw in source["landmarks"]:
            actual = point(result, raw["landmark_id"])
            for key in ("x", "y", "z", "visibility", "presence", "model_x", "world_x", "score_qualified"):
                self.assertEqual(actual[key], raw[key])
            self.assertEqual(actual["analysis_x"], raw["x"])
            self.assertEqual(actual["reliability_status"], "RELIABLE")
        self.assertEqual(result["config"]["raw_setting"], True)
        self.assertFalse(result["config"]["reliability"]["accuracy_guarantee"])

    def test_low_visibility_presence_missing_and_outside_states_are_distinct(self):
        source = observation()
        point(source, 13)["visibility"] = 0.1
        point(source, 14)["presence"] = 0.1
        point(source, 15)["x"] = None
        point(source, 16)["x"] = 1.2
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        for identifier, expected in ((13, "OCCLUDED"), (14, "LOW_CONFIDENCE"), (15, "NOT_DETECTED"), (16, "UNKNOWN")):
            self.assertEqual(point(result, identifier)["reliability_status"], expected)
            self.assertIsNone(point(result, identifier)["analysis_x"])
            self.assertFalse(point(result, identifier)["reliable"])
        self.assertEqual(point(result, 16)["x"], 1.2)

    def test_unavailable_scores_are_unknown_even_with_high_other_score(self):
        source = observation()
        point(source, 0)["visibility"] = None
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        self.assertEqual(point(result, 0)["reliability_status"], "UNKNOWN")

    def test_wrist_depends_on_same_side_shoulder_and_elbow(self):
        source = observation()
        point(source, 13)["visibility"] = 0.1
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        self.assertFalse(point(result, 15)["reliable"])
        self.assertTrue(point(result, 16)["reliable"])
        self.assertIn("same_side_arm_support_unreliable", point(result, 15)["reliability_reasons"])

    def test_crop_boundary_is_unknown_and_original_coordinates_are_retained(self):
        source = observation()
        point(source, 15)["crop_boundary_suspected"] = True
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        actual = point(result, 15)
        self.assertEqual(actual["reliability_status"], "UNKNOWN")
        self.assertIn("crop_boundary_suspected", actual["reliability_reasons"])
        self.assertEqual(actual["x"], point(source, 15)["x"])

    def test_large_jump_rejected_and_stable_fresh_position_can_recover(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        changed = observation()
        point(changed, 0)["x"] = 0.95
        rejected = self.evaluate(evaluator, changed, time=1.05)
        self.assertEqual(point(rejected, 0)["reliability_status"], "UNKNOWN")
        self.assertIn("temporal_position_jump", point(rejected, 0)["reliability_reasons"])
        self.assertIsNone(point(rejected, 0)["analysis_x"])
        recovered = self.evaluate(evaluator, changed, time=1.1)
        self.assertTrue(point(recovered, 0)["reliable"])
        self.assertEqual(point(recovered, 0)["analysis_x"], 0.95)

    def test_bone_length_change_flags_suspicious_wrist_without_correction(self):
        evaluator = PoseReliabilityEvaluator()
        source = observation()
        point(source, 15).update(x=0.25, y=0.54)
        self.evaluate(evaluator, source)
        changed = observation()
        point(changed, 15).update(x=0.25, y=0.99)
        result = self.evaluate(evaluator, changed, time=1.2)
        self.assertIn("projected_bone_length_changed", point(result, 15)["reliability_reasons"])
        self.assertEqual(point(result, 15)["y"], 0.99)
        self.assertIsNone(point(result, 15)["analysis_y"])

    def test_possible_left_right_swap_marked_unknown_without_changing_identity(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        source = observation()
        for left, right in ((13, 14), (15, 16)):
            a, b = point(source, left), point(source, right)
            a["x"], b["x"] = b["x"], a["x"]
        result = self.evaluate(evaluator, source, time=1.2)
        for identifier in (13, 14, 15, 16):
            self.assertIn("possible_left_right_identity_swap", point(result, identifier)["reliability_reasons"])
            self.assertEqual(point(result, identifier)["reliability_status"], "UNKNOWN")
            self.assertEqual(point(result, identifier)["x"], point(source, identifier)["x"])

    def test_overlapped_wrists_mark_identity_ambiguous(self):
        source = observation()
        point(source, 15).update(x=0.5, y=0.7)
        point(source, 16).update(x=0.502, y=0.7)
        result = self.evaluate(PoseReliabilityEvaluator(), source)
        self.assertIn("left_right_overlap_ambiguous", point(result, 15)["reliability_reasons"])
        self.assertIn("left_right_overlap_ambiguous", point(result, 16)["reliability_reasons"])

    def test_suspected_identity_swap_stays_unknown_while_static_until_reset(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        swapped = observation()
        for left, right in ((13, 14), (15, 16)):
            a, b = point(swapped, left), point(swapped, right)
            a["x"], b["x"] = b["x"], a["x"]
        self.evaluate(evaluator, swapped, time=1.2)
        for stamp in (1.4, 1.6, 1.8):
            result = self.evaluate(evaluator, swapped, time=stamp)
            for identifier in (13, 14, 15, 16):
                self.assertEqual(point(result, identifier)["reliability_status"], "UNKNOWN")
                self.assertIn("left_right_identity_unresolved", point(result, identifier)["reliability_reasons"])
                self.assertIsNone(point(result, identifier)["analysis_x"])
            self.assertEqual(len(result["config"]["reliability"]["unresolved_identity_pairs"]), 2)
        evaluator.reset("PERSON_REENTERED")
        fresh = self.evaluate(evaluator, observation(), time=2.0)
        self.assertTrue(point(fresh, 15)["reliable"])
        self.assertEqual(fresh["config"]["reliability"]["unresolved_identity_pairs"], [])

    def test_identity_ambiguity_is_not_resolved_by_one_pair_point_being_occluded(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        swapped = observation()
        point(swapped, 15)["x"], point(swapped, 16)["x"] = point(swapped, 16)["x"], point(swapped, 15)["x"]
        self.evaluate(evaluator, swapped, time=1.2)
        hidden = deepcopy(swapped)
        point(hidden, 15)["visibility"] = 0.1
        result = self.evaluate(evaluator, hidden, time=1.4)
        self.assertEqual(point(result, 15)["reliability_status"], "OCCLUDED")
        self.assertFalse(point(result, 16)["reliable"])
        self.assertIn("left_right_identity_unresolved", point(result, 16)["reliability_reasons"])
        result = self.evaluate(evaluator, swapped, time=1.6)
        self.assertFalse(point(result, 15)["reliable"])
        self.assertFalse(point(result, 16)["reliable"])

    def test_identity_ambiguity_clears_on_no_pose_or_long_gap(self):
        for clear in ("no_pose", "gap"):
            evaluator = PoseReliabilityEvaluator()
            self.evaluate(evaluator)
            swapped = observation()
            point(swapped, 15)["x"], point(swapped, 16)["x"] = point(swapped, 16)["x"], point(swapped, 15)["x"]
            self.evaluate(evaluator, swapped, time=1.2)
            if clear == "no_pose":
                self.evaluate(evaluator, observation(status="NO_POSE", landmarks=[], pose_count=0), time=1.4)
            result = self.evaluate(evaluator, observation(), time=3.0 if clear == "gap" else 1.6)
            with self.subTest(clear=clear):
                self.assertTrue(point(result, 15)["reliable"])
                self.assertEqual(result["config"]["reliability"]["unresolved_identity_pairs"], [])

    def test_no_pose_clears_history_without_synthetic_zero_points(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        result = self.evaluate(evaluator, observation(status="NO_POSE", landmarks=[], pose_count=0), time=1.1)
        self.assertEqual(result["landmarks"], [])
        self.assertEqual(result["reliability_status"], "NOT_DETECTED")
        moved = observation()
        point(moved, 0)["x"] = 0.95
        result = self.evaluate(evaluator, moved, time=1.15)
        self.assertTrue(point(result, 0)["reliable"])
        self.assertFalse(result["config"]["reliability"]["temporal_checked"])

    def test_gap_reconnect_and_frame_size_change_reset_temporal_baseline(self):
        for mode in ("gap", "reset", "resize", "reverse"):
            evaluator = PoseReliabilityEvaluator()
            self.evaluate(evaluator)
            moved = observation()
            point(moved, 0)["x"] = 0.95
            if mode == "reset":
                evaluator.reset("CAMERA_RECONNECTED")
            stamp = 3.0 if mode == "gap" else 0.9 if mode == "reverse" else 1.05
            result = self.evaluate(evaluator, moved, time=stamp, size=(640, 480) if mode == "resize" else (320, 240))
            with self.subTest(mode=mode):
                self.assertTrue(point(result, 0)["reliable"])
                self.assertFalse(result["config"]["reliability"]["temporal_checked"])

    def test_skipped_frame_does_not_reuse_coordinates_or_discard_short_baseline(self):
        evaluator = PoseReliabilityEvaluator()
        self.evaluate(evaluator)
        skipped = self.evaluate(evaluator, observation(status="SKIPPED", landmarks=[]), time=1.05)
        self.assertEqual(skipped["landmarks"], [])
        self.assertEqual(skipped["reliability_status"], "SKIPPED")
        moved = observation()
        point(moved, 0)["x"] = 0.95
        result = self.evaluate(evaluator, moved, time=1.1)
        self.assertFalse(point(result, 0)["reliable"])

    def test_multiple_poses_duplicate_ids_and_invalid_metadata_are_unknown(self):
        for case in ("multiple", "duplicate", "timestamp", "size"):
            data = observation()
            if case == "multiple":
                data["pose_count"] = 2
            elif case == "duplicate":
                data["landmarks"].append(deepcopy(data["landmarks"][0]))
            result = self.evaluate(PoseReliabilityEvaluator(), data,
                                   time=float("nan") if case == "timestamp" else 1.0,
                                   size=(0, 240) if case == "size" else (320, 240))
            with self.subTest(case=case):
                self.assertTrue(all(not item["reliable"] for item in result["landmarks"]))
                self.assertTrue(all(item["reliability_status"] in STATUSES for item in result["landmarks"]))

    def test_caller_scene_ambiguity_preserves_raw_pose_count_and_clears_history(self):
        evaluator = PoseReliabilityEvaluator()
        source = observation()
        self.evaluate(evaluator, source)
        result = evaluator.evaluate(source, timestamp_seconds=1.05, frame_size=(320, 240),
                                    scene_ambiguity="MULTIPLE_PERSONS")
        self.assertEqual(result["pose_count"], source["pose_count"])
        self.assertTrue(all(not item["reliable"] for item in result["landmarks"]))
        self.assertTrue(all(item["reliability_status"] == "UNKNOWN" for item in result["landmarks"]))
        self.assertEqual(result["config"]["reliability"]["scene_ambiguity"], "MULTIPLE_PERSONS")
        moved = observation()
        point(moved, 0)["x"] = 0.95
        restored = self.evaluate(evaluator, moved, time=1.1)
        self.assertTrue(point(restored, 0)["reliable"])
        self.assertFalse(restored["config"]["reliability"]["temporal_checked"])

    def test_rejected_high_score_wrist_is_not_used_by_existing_motion(self):
        import numpy as np
        from data_collection.Camera.motion_features import MotionFeatureExtractor
        evaluator, motion = PoseReliabilityEvaluator(), MotionFeatureExtractor()
        source = observation()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        yolo = {"inference_status": "OK", "raw_detections": [{"class_name": "person", "bbox_xyxy": [10, 10, 310, 235]}]}
        first = self.evaluate(evaluator, source)
        motion.observe(frame, timestamp_seconds=1.0, yolo=yolo, pose=first)
        point(source, 15)["crop_boundary_suspected"] = True
        point(source, 15)["x"] += 0.1
        rejected = self.evaluate(evaluator, source, time=1.2)
        result = motion.observe(frame, timestamp_seconds=1.2, yolo=yolo, pose=rejected)
        self.assertIsNone(result["left_wrist_movement"])
        self.assertEqual(result["left_wrist_status"], "OCCLUDED")

    def test_constructor_rejects_invalid_settings(self):
        for kwargs in ({"min_visibility": -0.1}, {"min_presence": float("nan")},
                       {"max_gap_seconds": 0}, {"bone_length_ratio_limit": 1},
                       {"identity_swap_cost_ratio": 2}, {"arm_speed_body_lengths_per_second": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PoseReliabilityEvaluator(**kwargs)


if __name__ == "__main__":
    unittest.main()
