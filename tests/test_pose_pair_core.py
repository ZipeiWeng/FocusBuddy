"""Matched Full/Heavy crop tests use only synthetic pixels and fake models."""
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import pose_pair_core as CORE


def yolo(*boxes):
    return {"inference_status": "OK", "raw_detections": [
        {"class_name": "person", "class_id": 0, "confidence": .9, "bbox_xyxy": list(box)} for box in
        (boxes or ((100, 80, 220, 180),))]}


def points(wrist_x=.6):
    coordinates = {11: (.4, .3), 13: (.4, .5), 15: (wrist_x, .5),
                   12: (.6, .3), 14: (.7, .45), 16: (.8, .6)}
    return [{"landmark_id": key, "pose_index": 0, "x": x, "y": y, "z": -.1,
             "visibility": .95, "presence": .96, "score_qualified": True,
             "reliable": True, "missing_reason": ""} for key, (x, y) in coordinates.items()]


class Observer:
    def __init__(self, name, *, wrist_x=.6, mutate=False, fail=False, mode="IMAGE", threshold=.5):
        self.model_name, self.running_mode = name, mode
        self.config = {"running_mode": mode, "num_poses": 1, "delegate": "CPU",
                       "min_pose_detection_confidence": .5, "min_pose_presence_confidence": threshold,
                       "min_landmark_visibility": threshold, "min_landmark_presence": threshold,
                       "min_tracking_confidence": .5, "output_segmentation_masks": False}
        self.wrist_x, self.mutate, self.fail = wrist_x, mutate, fail
        self.calls, self.closed = [], False

    def observe(self, image, timestamp_ms):
        self.calls.append((image.copy(), timestamp_ms))
        if self.mutate:
            image[:] = 255
        if self.fail:
            raise RuntimeError("synthetic model failure")
        return {"status": "OK", "model_name": self.model_name, "pose_count": 1,
                "timestamp_ms": timestamp_ms, "inference_ms": 2., "error": "",
                "landmarks": points(self.wrist_x), "config": deepcopy(self.config)}

    def close(self):
        self.closed = True


class PairedPoseCoreTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.arange(240 * 320 * 3, dtype=np.uint32).reshape(240, 320, 3).astype(np.uint8)

    def processor(self, **kwargs):
        observers = kwargs.pop("observers", {"full": Observer("synthetic_full.task"),
                                            "heavy": Observer("synthetic_heavy.task", wrist_x=.65)})
        return CORE.PairedPoseProcessor(observers, crop_padding=.25, **kwargs), observers

    def process(self, processor, *, output=None, frame_id=1, seconds=.123, timestamp_ms=123, frame=None):
        return processor.process(self.frame if frame is None else frame, yolo=yolo() if output is None else output,
                                 timestamp_seconds=seconds, timestamp_ms=timestamp_ms, frame_id=frame_id)

    def test_one_roi_preparation_identical_pixels_mapping_and_frame_timestamp(self):
        processor, observers = self.processor()
        with patch.object(CORE, "prepare_pose_input", wraps=CORE.prepare_pose_input) as prepare:
            result = self.process(processor)
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(result["shared_crop"]["roi_xyxy"], [70, 55, 250, 205])
        self.assertTrue(result["comparison_eligible"])
        self.assertTrue(result["both_pose_ok"])
        for name, observer in observers.items():
            image, timestamp = observer.calls[0]
            np.testing.assert_array_equal(image, self.frame[55:205, 70:250])
            self.assertEqual(timestamp, 123)
            branch = result["branches"][name]
            self.assertEqual(branch["raw"]["timestamp_ms"], 123)
            shared = branch["raw"]["config"]["shared_input"]
            self.assertEqual(shared["source_frame_id"], 1)
            self.assertEqual(shared["source_frame_sha256"], hashlib.sha256(self.frame.tobytes()).hexdigest())
            self.assertEqual(shared["roi_sha256"], hashlib.sha256(image.tobytes()).hexdigest())
            point = next(point for point in branch["raw"]["landmarks"] if point["landmark_id"] == 15)
            self.assertEqual(point["model_x"], observer.wrist_x)
            self.assertAlmostEqual(point["x"] * 320, 70 + observer.wrist_x * 180)
            self.assertEqual(branch["filtered"]["config"]["shared_input"], shared)
        self.assertNotEqual(result["branches"]["full"]["raw"]["landmarks"],
                            result["branches"]["heavy"]["raw"]["landmarks"])

    def test_model_mutation_cannot_change_other_input_or_source(self):
        before = self.frame.copy()
        processor, observers = self.processor(observers={"full": Observer("full", mutate=True), "heavy": Observer("heavy")})
        self.process(processor)
        np.testing.assert_array_equal(self.frame, before)
        np.testing.assert_array_equal(observers["full"].calls[0][0], observers["heavy"].calls[0][0])

    def test_same_reliability_rules_but_independent_history_and_raw_objects(self):
        processor, _ = self.processor(reliability_config={"min_presence": .97})
        result = self.process(processor)
        self.assertIsNot(processor.evaluators["full"], processor.evaluators["heavy"])
        self.assertEqual(processor.evaluators["full"].config, processor.evaluators["heavy"].config)
        for branch in result["branches"].values():
            self.assertTrue(all(point["reliable"] for point in branch["raw"]["landmarks"]))
            self.assertTrue(all(not point["reliable"] for point in branch["filtered"]["landmarks"]))
            self.assertTrue(all(point["reliability_status"] == "LOW_CONFIDENCE" for point in branch["filtered"]["landmarks"]))
            for original, filtered in zip(branch["raw"]["landmarks"], branch["filtered"]["landmarks"]):
                self.assertEqual(original["x"], filtered["x"])
                self.assertNotIn("analysis_x", original)
                self.assertIsNone(filtered["analysis_x"])

    def test_model_order_alternates_without_order_dependent_outputs(self):
        processor, _ = self.processor()
        first = self.process(processor)
        second = self.process(processor, frame_id=2, seconds=.223, timestamp_ms=223)
        self.assertEqual(first["execution_order"], ["full", "heavy"])
        self.assertEqual(second["execution_order"], ["heavy", "full"])
        self.assertEqual(first["branches"]["full"]["raw"]["landmarks"], second["branches"]["full"]["raw"]["landmarks"])

    def test_invalid_or_missing_roi_skips_both_without_full_frame_fallback(self):
        for output, reason in (({"inference_status": "OK", "raw_detections": []}, "no_person"),
                               (yolo((20, 10, 100, 210), (130, 10, 300, 230)), "multiple_people"),
                               ({"inference_status": "ERROR", "raw_detections": None}, "current_yolo_unavailable")):
            with self.subTest(reason=reason):
                processor, observers = self.processor()
                result = self.process(processor, output=output)
                self.assertFalse(result["comparison_eligible"])
                self.assertEqual(result["shared_crop"]["fallback_reason"], reason)
                self.assertTrue(all(not observer.calls for observer in observers.values()))
                self.assertTrue(all(branch["raw"]["status"] == "NOT_RUN" for branch in result["branches"].values()))

    def test_valid_person_expanding_to_full_image_is_explicit_and_shared(self):
        processor, observers = self.processor()
        result = self.process(processor, output=yolo((0, 0, 320, 240)))
        self.assertTrue(result["comparison_eligible"])
        self.assertEqual(result["shared_crop"]["fallback_reason"], "expanded_box_covers_full_frame")
        self.assertEqual(result["shared_crop"]["roi_xyxy"], [0, 0, 320, 240])
        for observer in observers.values():
            np.testing.assert_array_equal(observer.calls[0][0], self.frame)

    def test_one_model_failure_preserves_the_other_model(self):
        processor, _ = self.processor(observers={"full": Observer("full", fail=True), "heavy": Observer("heavy")})
        result = self.process(processor)
        self.assertEqual(result["branches"]["full"]["raw"]["status"], "ERROR")
        self.assertIn("synthetic model failure", result["branches"]["full"]["error"])
        self.assertEqual(result["branches"]["heavy"]["raw"]["status"], "OK")
        self.assertFalse(result["both_pose_ok"])

    def test_mismatched_inference_thresholds_or_video_mode_are_rejected(self):
        for heavy in (Observer("heavy", mode="VIDEO"), Observer("heavy", threshold=.6)):
            with self.subTest(config=heavy.config), self.assertRaises(ValueError):
                self.processor(observers={"full": Observer("full"), "heavy": heavy})

    def test_cannot_accidentally_compare_one_instance_or_identical_model_assets(self):
        observer = Observer("same")
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.processor(observers={"full": observer, "heavy": observer})
        first, second = Observer("full"), Observer("heavy")
        first.config["model_asset_sha256"] = second.config["model_asset_sha256"] = "synthetic_same_asset"
        with self.assertRaisesRegex(ValueError, "same model asset"):
            self.processor(observers={"full": first, "heavy": second})

    def test_constant_controls_hash_does_not_change_due_to_reset_reason(self):
        processor, _ = self.processor()
        first = self.process(processor)
        processor.reset("CAMERA_DISCONNECTED")
        second = self.process(processor, frame_id=2, seconds=.223, timestamp_ms=223)
        self.assertNotEqual(first["controls"]["reset_reason"], second["controls"]["reset_reason"])
        self.assertEqual(first["branches"]["full"]["raw"]["config"]["shared_input"]["controls_sha256"],
                         second["branches"]["full"]["raw"]["config"]["shared_input"]["controls_sha256"])

    def test_explicit_disconnect_and_person_region_change_reset_both_histories(self):
        processor, _ = self.processor()
        self.process(processor)
        processor.reset("CAMERA_DISCONNECTED")
        result = self.process(processor, frame_id=2, seconds=.223, timestamp_ms=223)
        for branch in result["branches"].values():
            self.assertEqual(branch["filtered"]["config"]["reliability"]["reset_reason"], "CAMERA_DISCONNECTED")
        result = self.process(processor, output=yolo((0, 0, 60, 70)), frame_id=3, seconds=.323, timestamp_ms=323)
        self.assertEqual(result["controls"]["reset_reason"], "PERSON_REGION_CHANGED")
        for branch in result["branches"].values():
            self.assertFalse(branch["filtered"]["config"]["reliability"]["temporal_checked"])

    def test_quality_failure_preserves_raw_model_output_and_marks_unknown(self):
        processor, _ = self.processor()
        with patch.object(processor.evaluators["full"], "evaluate", side_effect=RuntimeError("synthetic quality failure")):
            result = self.process(processor)
        branch = result["branches"]["full"]
        self.assertEqual(branch["raw"]["status"], "OK")
        self.assertNotIn("reliability_error", branch["raw"]["config"])
        self.assertTrue(all(point["reliability_status"] == "UNKNOWN" for point in branch["filtered"]["landmarks"]))
        self.assertEqual(result["branches"]["heavy"]["raw"]["status"], "OK")

    def test_invalid_identity_and_wrong_model_timestamp_are_not_silently_accepted(self):
        processor, observers = self.processor()
        for kwargs in ({"frame_id": True}, {"timestamp_ms": -1}, {"seconds": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.process(processor, **kwargs)
        original = observers["full"].observe
        def wrong_timestamp(image, timestamp):
            output = original(image, timestamp)
            output["timestamp_ms"] += 1
            return output
        observers["full"].observe = wrong_timestamp
        result = self.process(processor)
        self.assertEqual(result["branches"]["full"]["raw"]["status"], "ERROR")
        self.assertIn("different source frame", result["branches"]["full"]["error"])

    def test_close_releases_both_observers(self):
        processor, observers = self.processor()
        processor.close()
        self.assertTrue(all(observer.closed for observer in observers.values()))


if __name__ == "__main__":
    unittest.main()
