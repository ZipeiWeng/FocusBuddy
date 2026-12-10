"""Pose wrapper tests use synthetic pixels/results, never a real camera."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.pose_observation import (
    LANDMARK_NAMES, LEFT_ARM_COLOR, RIGHT_ARM_COLOR, PoseObserver, draw_pose_overlay, normalized_to_pixel,
)


def landmarks():
    return [SimpleNamespace(x=0.2 + index * 0.01, y=0.3, z=-0.1,
                            visibility=0.95, presence=0.97) for index in range(33)]


class Detector:
    def __init__(self, results=None):
        self.results = iter(results or [SimpleNamespace(pose_landmarks=[landmarks()], pose_world_landmarks=[])])
        self.calls = []
        self.closed = 0

    def detect_for_video(self, image, timestamp):
        self.calls.append((image, timestamp))
        result = next(self.results)
        if isinstance(result, Exception):
            raise result
        return result

    def close(self):
        self.closed += 1


class Drawing:
    LINE_AA = 16
    FONT_HERSHEY_SIMPLEX = 0

    def __init__(self):
        self.lines, self.circles, self.texts = [], [], []
        self.line_colors, self.circle_colors = [], []

    def line(self, image, first, second, *args):
        self.lines.append((first, second))
        self.line_colors.append(args[0])

    def circle(self, image, center, *args):
        self.circles.append(center)
        self.circle_colors.append(args[1])

    def putText(self, image, text, *args):
        self.texts.append(text)


class PoseObserverTests(unittest.TestCase):
    def test_image_mode_is_stateless_for_dynamic_crop_and_keeps_sample_timestamp(self):
        calls = []
        detector = SimpleNamespace(detect=lambda image: calls.append(image.copy()) or
                                   SimpleNamespace(pose_landmarks=[landmarks()]), close=lambda: None)
        configs = []
        observer = PoseObserver("synthetic.task", running_mode="IMAGE",
                                landmarker_factory=lambda _, config: configs.append(config) or detector)
        self.addCleanup(observer.close)
        frame = np.full((240, 160, 3), 7, np.uint8)
        result = observer.observe(frame, 123)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(configs[0]["running_mode"], "IMAGE")
        self.assertEqual(result["timestamp_ms"], 123)
        self.assertEqual(calls[0].shape, frame.shape)

    def observer(self, detector=None, **kwargs):
        detector = detector or Detector()
        observer = PoseObserver("synthetic.task", landmarker_factory=lambda *_: detector, **kwargs)
        self.addCleanup(observer.close)
        return observer, detector

    def test_same_bgr_pixels_become_contiguous_rgb_without_mutating_input(self):
        observer, detector = self.observer()
        frame = np.full((240, 320, 3), (11, 22, 33), dtype=np.uint8)
        before = frame.copy()
        result = observer.observe(frame, 100)
        rgb, timestamp = detector.calls[0]
        self.assertEqual(result["status"], "OK")
        self.assertEqual(rgb.shape, frame.shape)
        self.assertTrue(rgb.flags.c_contiguous)
        self.assertTrue(np.all(rgb == (33, 22, 11)))
        self.assertTrue(np.array_equal(frame, before))
        self.assertFalse(np.shares_memory(rgb, frame))
        self.assertEqual(timestamp, 100)

    def test_all_returned_coordinates_names_and_optional_world_coordinates_are_preserved(self):
        points = landmarks()
        world = [SimpleNamespace(x=1.1, y=-0.2, z=0.4) for _ in points]
        observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[points], pose_world_landmarks=[world])]))
        result = observer.observe(np.zeros((240, 320, 3), dtype=np.uint8), 1)
        self.assertEqual(len(result["landmarks"]), 33)
        self.assertEqual(result["pose_count"], 1)
        self.assertEqual([point["landmark_name"] for point in result["landmarks"]], list(LANDMARK_NAMES))
        wrist = result["landmarks"][15]
        self.assertEqual(wrist["x"], points[15].x)
        self.assertEqual(wrist["z"], -0.1)
        self.assertEqual(wrist["world_x"], 1.1)
        self.assertTrue(wrist["reliable"])
        self.assertEqual(result["config"]["coordinate_space"], "normalized_image")

    def test_occluded_points_keep_model_estimates_but_are_not_reliable_measurements(self):
        points = landmarks()
        points[15].visibility = 0.1
        points[16].presence = 0.2
        observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[points])]))
        result = observer.observe(np.zeros((24, 32, 3), dtype=np.uint8), 1)
        for identifier, reason in ((15, "low_visibility"), (16, "low_presence")):
            point = result["landmarks"][identifier]
            self.assertEqual(point["x"], points[identifier].x)
            self.assertFalse(point["reliable"])
            self.assertIn(reason, point["missing_reason"])

    def test_isolated_qualified_wrist_and_coarse_hand_are_not_usable_without_arm_support(self):
        points = landmarks()
        points[14].visibility = 0.35
        points[16].visibility = 0.62
        raw_before = deepcopy([vars(point) for point in points])
        observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[points])]))
        result = observer.observe(np.zeros((240, 320, 3), dtype=np.uint8), 1)
        self.assertEqual(result["status"], "OK")
        self.assertEqual(len(result["landmarks"]), 33)
        for identifier in (16, 18, 20, 22):
            point = result["landmarks"][identifier]
            self.assertTrue(point["score_qualified"])
            self.assertFalse(point["reliable"])
            self.assertIn("arm_chain_incomplete", point["missing_reason"])
            self.assertEqual(point["x"], points[identifier].x)
            self.assertEqual(point["visibility"], points[identifier].visibility)
        self.assertFalse(result["landmarks"][14]["score_qualified"])
        self.assertTrue(result["landmarks"][15]["reliable"])
        self.assertEqual([vars(point) for point in points], raw_before)
        self.assertEqual(result["config"]["quality_policy_version"], "pose_quality_arm_chain_v1")
        cv2 = Drawing()
        draw_pose_overlay(np.zeros((240, 320, 3), dtype=np.uint8), result, cv2)
        self.assertNotIn("R wrist", cv2.texts)
        self.assertIn("L wrist", cv2.texts)

    def test_either_same_side_shoulder_or_elbow_missing_invalidates_only_its_wrist(self):
        for parent, wrist, other in ((11, 15, 16), (13, 15, 16), (12, 16, 15), (14, 16, 15)):
            points = landmarks()
            points[parent].presence = 0.1
            observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[points])]))
            result = observer.observe(np.zeros((24, 32, 3), dtype=np.uint8), 1)
            with self.subTest(parent=parent):
                self.assertTrue(result["landmarks"][wrist]["score_qualified"])
                self.assertFalse(result["landmarks"][wrist]["reliable"])
                self.assertTrue(result["landmarks"][other]["reliable"])

    def test_unsupported_wrist_is_not_used_by_motion_even_if_its_prediction_moves(self):
        from data_collection.Camera.motion_features import MotionFeatureExtractor
        first, second = landmarks(), landmarks()
        for points in (first, second):
            points[14].visibility = 0.35
            points[16].visibility = 0.62
        second[16].x += 0.2
        observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[first]),
                                             SimpleNamespace(pose_landmarks=[second])]))
        extractor = MotionFeatureExtractor()
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        yolo = {"inference_status": "OK", "raw_detections": [
            {"class_name": "person", "bbox_xyxy": [20, 10, 300, 235]}]}
        for timestamp in (1.0, 1.2):
            pose = observer.observe(frame, int(timestamp * 1000))
            result = extractor.observe(frame, timestamp_seconds=timestamp, yolo=yolo, pose=pose)
        self.assertIsNone(result["right_wrist_movement"])
        self.assertEqual(result["right_wrist_status"], "OCCLUDED")
        self.assertEqual(result["left_wrist_status"], "OK")

    def test_missing_nonfinite_outside_or_unknown_confidence_points_are_not_invented(self):
        points = landmarks()
        points[0].x = float("nan")
        points[1].z = None
        points[2].x = 1.2
        points[3].visibility = None
        points[4].presence = float("inf")
        points[5].presence = -0.1
        observer, _ = self.observer(Detector([SimpleNamespace(pose_landmarks=[points])]))
        result = observer.observe(np.zeros((24, 32, 3), dtype=np.uint8), 1)
        self.assertIsNone(result["landmarks"][0]["x"])
        self.assertIsNone(result["landmarks"][1]["z"])
        self.assertEqual(result["landmarks"][2]["x"], 1.2)
        self.assertTrue(all(not point["reliable"] for point in result["landmarks"][:6]))
        self.assertTrue(all(point["reliable"] for point in result["landmarks"][6:]))

    def test_no_pose_is_distinct_from_runtime_failure_and_does_not_reuse_last_pose(self):
        detector = Detector([SimpleNamespace(pose_landmarks=[landmarks()]),
                             SimpleNamespace(pose_landmarks=[]), RuntimeError("synthetic inference failure")])
        observer, _ = self.observer(detector)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        first, absent, failed = [observer.observe(frame, timestamp) for timestamp in (1, 2, 3)]
        self.assertEqual([first["status"], absent["status"], failed["status"]], ["OK", "NO_POSE", "ERROR"])
        self.assertTrue(first["landmarks"])
        self.assertEqual(absent["landmarks"], [])
        self.assertEqual(failed["landmarks"], [])
        self.assertIn("synthetic inference failure", failed["error"])
        self.assertIsNotNone(failed["inference_ms"])

    def test_initialization_failure_is_unavailable_and_disabled_does_no_initialization(self):
        def broken(*args):
            raise OSError("synthetic missing model")
        observer = PoseObserver("missing.task", landmarker_factory=broken)
        result = observer.observe(None, 1)
        self.assertEqual(result["status"], "UNAVAILABLE")
        self.assertEqual(result["landmarks"], [])
        self.assertIn("synthetic missing model", result["error"])
        observer.close()
        disabled = PoseObserver("missing.task", enabled=False,
                                landmarker_factory=lambda *_: self.fail("disabled initialized"))
        self.assertEqual(disabled.observe(None, 1)["status"], "DISABLED")
        disabled.close()

    def test_video_timestamps_are_strictly_increasing_and_adjustment_is_recorded(self):
        detector = Detector([SimpleNamespace(pose_landmarks=[])] * 4)
        observer, _ = self.observer(detector)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        results = [observer.observe(frame, timestamp) for timestamp in (100, 100, 99, 200)]
        self.assertEqual([call[1] for call in detector.calls], [100, 101, 102, 200])
        self.assertEqual([result["requested_timestamp_ms"] for result in results], [100, 100, 99, 200])
        self.assertEqual([result["timestamp_adjusted"] for result in results], [False, True, True, False])

    def test_runtime_failure_consumes_timestamp_and_next_call_can_recover(self):
        detector = Detector([RuntimeError("synthetic failure"), SimpleNamespace(pose_landmarks=[])])
        observer, _ = self.observer(detector)
        frame = np.zeros((24, 32, 3), dtype=np.uint8)
        self.assertEqual(observer.observe(frame, 7)["status"], "ERROR")
        self.assertEqual(observer.observe(frame, 7)["status"], "NO_POSE")
        self.assertEqual([call[1] for call in detector.calls], [7, 8])

    def test_invalid_timestamp_or_image_is_error_without_calling_sdk(self):
        observer, detector = self.observer()
        valid = np.zeros((24, 32, 3), dtype=np.uint8)
        for timestamp in (-1, 1.5, True, "1"):
            with self.subTest(timestamp=timestamp):
                self.assertEqual(observer.observe(valid, timestamp)["status"], "ERROR")
        for image in (None, np.zeros((24, 32), dtype=np.uint8), np.zeros((24, 32, 3)),
                      np.zeros((0, 32, 3), dtype=np.uint8)):
            self.assertEqual(observer.observe(image, 2)["status"], "ERROR")
        self.assertEqual(detector.calls, [])

    def test_detector_is_created_once_and_closed_once_even_if_close_raises(self):
        calls = []
        detector = Detector([SimpleNamespace(pose_landmarks=[])] * 2)
        observer = PoseObserver("synthetic.task", landmarker_factory=lambda *_: calls.append(1) or detector)
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        observer.observe(image, 1)
        observer.observe(image, 2)
        observer.close()
        observer.close()
        self.assertEqual(calls, [1])
        self.assertEqual(detector.closed, 1)
        self.assertEqual(observer.observe(image, 3)["status"], "DISABLED")
        broken = SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("synthetic close error")))
        observer = PoseObserver("synthetic.task", landmarker_factory=lambda *_: broken)
        observer.close()
        self.assertIn("synthetic close error", observer.close_error)

    def test_default_tasks_factory_uses_video_cpu_and_model_bytes_not_native_path(self):
        created = {}
        class BaseOptions:
            Delegate = SimpleNamespace(CPU="cpu")
            def __init__(self, **kwargs):
                created["base"] = kwargs
        class Options:
            def __init__(self, **kwargs):
                created["options"] = kwargs
        detector = Detector([SimpleNamespace(pose_landmarks=[])])
        fake_mp = SimpleNamespace(__version__="synthetic-sdk",
            tasks=SimpleNamespace(BaseOptions=BaseOptions, vision=SimpleNamespace(
                PoseLandmarkerOptions=Options, RunningMode=SimpleNamespace(VIDEO="video"),
                PoseLandmarker=SimpleNamespace(create_from_options=lambda options: detector))),
            Image=lambda **kwargs: kwargs, ImageFormat=SimpleNamespace(SRGB="srgb"))
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "synthetic.task"
            model.write_bytes(b"synthetic_model_bytes")
            with patch.dict(sys.modules, {"mediapipe": fake_mp}):
                observer = PoseObserver(model, min_visibility=0.7, min_presence=0.6)
                result = observer.observe(np.zeros((24, 32, 3), dtype=np.uint8), 1)
                observer.close()
        self.assertEqual(result["status"], "NO_POSE")
        self.assertEqual(created["base"], {"model_asset_buffer": b"synthetic_model_bytes", "delegate": "cpu"})
        self.assertEqual(created["options"]["running_mode"], "video")
        self.assertFalse(created["options"]["output_segmentation_masks"])
        self.assertEqual(detector.calls[0][0]["image_format"], "srgb")
        self.assertEqual(result["config"]["mediapipe_version"], "synthetic-sdk")


class OverlayTests(unittest.TestCase):
    def test_coordinate_conversion_non_square_boundaries_and_anatomical_sides(self):
        self.assertEqual(normalized_to_pixel(0.25, 0.75, 320, 240), (80, 180))
        self.assertEqual(normalized_to_pixel(1.0, 1.0, 320, 240), (319, 239))
        self.assertEqual(normalized_to_pixel(0, 0, 320, 240), (0, 0))
        self.assertEqual(LANDMARK_NAMES[15], "left_wrist")
        self.assertEqual(LANDMARK_NAMES[16], "right_wrist")
        cv2 = Drawing()
        # Left body joint may be on the right of the image; never relabel by screen x.
        draw_pose_overlay(np.zeros((240, 320, 3), np.uint8), {"status": "OK", "landmarks": [
            self.point(15, x=0.8, y=0.25), self.point(16, x=0.2, y=0.75)]}, cv2)
        self.assertEqual(cv2.circles, [(256, 60), (64, 180)])
        self.assertEqual(cv2.texts, ["L wrist", "R wrist"])

    def test_unreliable_preview_marks_estimate_but_never_connects_it(self):
        cv2 = Drawing()
        draw_pose_overlay(np.zeros((240, 320, 3), np.uint8), {"status": "OK", "landmarks": [
            self.point(11), self.point(13, reliable=False), self.point(15, reliable=False)]},
            cv2, show_unreliable=True)
        self.assertEqual(len(cv2.circles), 3)
        self.assertEqual(cv2.lines, [])
        self.assertIn("L elbow?", cv2.texts)
        self.assertIn("L wrist?", cv2.texts)

    def point(self, identifier, *, pose=0, reliable=True, x=0.5, y=0.5):
        return {"landmark_id": identifier, "pose_index": pose, "reliable": reliable, "x": x, "y": y}

    def test_overlay_excludes_unreliable_endpoints_and_does_not_cross_people(self):
        cv2 = Drawing()
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        observation = {"status": "OK", "landmarks": [self.point(11), self.point(13, reliable=False),
                                                         self.point(15), self.point(13, pose=1)]}
        before = deepcopy(observation)
        rendered = draw_pose_overlay(image, observation, cv2)
        self.assertIsNot(rendered, image)
        self.assertEqual(len(cv2.circles), 3)
        self.assertEqual(cv2.lines, [])
        self.assertEqual(observation, before)
        self.assertNotIn("L elbow", cv2.texts[:2])

    def test_default_overlay_hides_coarse_hands_and_lower_body_but_observation_retains_all_points(self):
        observer = PoseObserver("synthetic.task", landmarker_factory=lambda *_: Detector())
        self.addCleanup(observer.close)
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        observation = observer.observe(image, 1)
        before = deepcopy(observation)
        cv2 = Drawing()
        draw_pose_overlay(image, observation, cv2, labels=False)
        self.assertEqual(len(cv2.circles), 11)
        diagnostic = Drawing()
        draw_pose_overlay(image, observation, diagnostic, labels=False, upper_body_only=False)
        self.assertEqual(len(diagnostic.circles), 33)
        self.assertEqual(observation, before)

    def test_arm_colors_and_short_labels_distinguish_left_from_right(self):
        cv2 = Drawing()
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        observation = {"status": "OK", "landmarks": [self.point(identifier, x=0.2 + index * 0.1)
            for index, identifier in enumerate((11, 13, 15, 12, 14, 16))]}
        draw_pose_overlay(image, observation, cv2)
        self.assertEqual(set(cv2.circle_colors), {LEFT_ARM_COLOR, RIGHT_ARM_COLOR})
        self.assertIn("L wrist", cv2.texts)
        self.assertIn("R wrist", cv2.texts)
        self.assertNotIn("left_wrist", cv2.texts)

    def test_overlay_draws_only_reliable_finite_current_points_and_connections(self):
        cv2 = Drawing()
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        observation = {"status": "OK", "landmarks": [self.point(11), self.point(13),
            self.point(15, x=float("nan")), self.point(16, y=2), self.point(0, reliable=False)]}
        draw_pose_overlay(image, observation, cv2, labels=False)
        self.assertEqual(len(cv2.lines), 1)
        self.assertEqual(len(cv2.circles), 2)
        self.assertEqual(cv2.texts, [])
        for status in ("NO_POSE", "ERROR", "NOT_RUN", "SKIPPED", "UNAVAILABLE"):
            cv2 = Drawing()
            draw_pose_overlay(image, {**observation, "status": status}, cv2)
            self.assertEqual(cv2.circles, [])

    def test_actual_opencv_overlay_smoke_is_synthetic_and_memory_only(self):
        import cv2
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        observation = {"status": "OK", "landmarks": [self.point(11, x=0.3, y=0.3),
            self.point(13, x=0.4, y=0.4), self.point(15, x=0.5, y=0.5)]}
        rendered = draw_pose_overlay(image, observation, cv2)
        self.assertEqual(rendered.shape, image.shape)
        self.assertTrue(np.any(rendered))
        self.assertFalse(np.any(image))


if __name__ == "__main__":
    unittest.main()
