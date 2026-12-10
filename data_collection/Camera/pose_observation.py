"""MediaPipe Tasks VIDEO pose observations, without camera or media storage I/O.

Coordinates are model estimates in normalized image space. ``score_qualified``
records the independent point/score check; ``reliable`` additionally requires
same-frame shoulder/elbow support for a wrist and wrist support for coarse hand
points. Unsupported estimates remain available but are not overlay/motion input.
This does not correct coordinates or establish model localization accuracy.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral
from pathlib import Path
import time
from typing import Any, Callable


LANDMARK_NAMES = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer", "right_eye_inner",
    "right_eye", "right_eye_outer", "left_ear", "right_ear", "mouth_left",
    "mouth_right", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky", "left_index",
    "right_index", "left_thumb", "right_thumb", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_heel",
    "right_heel", "left_foot_index", "right_foot_index",
)
POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27), (27, 29), (29, 31),
    (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32),
)
UPPER_BODY_POINT_IDS = frozenset((0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16))
UPPER_BODY_CONNECTIONS = ((0, 2), (2, 7), (0, 5), (5, 8),
                          (11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
KEY_POINT_IDS = frozenset((0, 11, 12, 13, 14, 15, 16))
SHORT_LABELS = {0: "Nose", 11: "L shoulder", 12: "R shoulder", 13: "L elbow",
                14: "R elbow", 15: "L wrist", 16: "R wrist"}
LEFT_ARM_IDS = frozenset((11, 13, 15, 17, 19, 21))
RIGHT_ARM_IDS = frozenset((12, 14, 16, 18, 20, 22))
LEFT_ARM_COLOR, RIGHT_ARM_COLOR = (0, 210, 255), (255, 180, 70)


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _error_text(error: Exception) -> str:
    return (type(error).__name__ + ": " + str(error)).replace("\n", " ").replace("\r", " ")[:400]


class PoseObserver:
    """Load one Tasks Pose Landmarker and synchronously process selected frames.

    ``landmarker_factory(path, config)`` and ``image_factory(rgb)`` may be
    injected for tests. Injected factories are never used to open a camera.
    A missing dependency/model produces UNAVAILABLE observations, rather than
    stopping the caller's independent YOLO pipeline.
    """

    def __init__(self, model_path: str | Path, *, min_visibility: float = 0.5,
                 min_presence: float = 0.5, num_poses: int = 1, enabled: bool = True,
                 running_mode: str = "VIDEO",
                 landmarker_factory: Callable[[Path, dict[str, Any]], Any] | None = None,
                 image_factory: Callable[[Any], Any] | None = None):
        for name, value in (("min_visibility", min_visibility), ("min_presence", min_presence)):
            if isinstance(value, bool) or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(name + " must be between 0 and 1")
        if isinstance(num_poses, bool) or not isinstance(num_poses, Integral) or num_poses < 1:
            raise ValueError("num_poses must be a positive integer")
        if running_mode not in ("VIDEO", "IMAGE"):
            raise ValueError("running_mode must be VIDEO or IMAGE")
        self.running_mode = running_mode
        self.model_path = Path(model_path).expanduser()
        self.model_name = self.model_path.name
        self.min_visibility, self.min_presence = float(min_visibility), float(min_presence)
        self.num_poses, self.enabled = int(num_poses), bool(enabled)
        self._last_timestamp = -1
        self._landmarker = None
        self._image_factory = image_factory
        self._closed = False
        self._initialization_error = ""
        self.close_error = ""
        self.config = {
            "running_mode": self.running_mode, "delegate": "CPU", "num_poses": self.num_poses,
            "min_pose_detection_confidence": 0.5, "min_pose_presence_confidence": self.min_presence,
            "min_tracking_confidence": 0.5, "min_landmark_visibility": self.min_visibility,
            "min_landmark_presence": self.min_presence, "output_segmentation_masks": False,
            "coordinate_space": "normalized_image", "expected_landmark_count": 33,
            "coordinate_convention": "x_times_input_width_y_times_input_height",
            "left_right_definition": "anatomical_subject_not_screen",
            "input_mirrored": False, "model_asset_sha256": "",
            "quality_policy_version": "pose_quality_arm_chain_v1",
            "arm_support_rule": "wrist_requires_same_frame_shoulder_and_elbow;coarse_hand_requires_wrist",
            "timing_scope": "rgb_conversion_image_and_detect_for_video", "mediapipe_version": "",
        }
        if not self.enabled:
            return
        try:
            if landmarker_factory is not None:
                self._landmarker = landmarker_factory(self.model_path, dict(self.config))
                self._image_factory = image_factory or (lambda rgb: rgb)
            else:
                self._create_landmarker()
            if self._landmarker is None:
                raise RuntimeError("Pose landmarker factory returned no detector")
        except Exception as error:
            self._initialization_error = _error_text(error)
            self._landmarker = None

    def _create_landmarker(self) -> None:
        import mediapipe as mp

        # Read the asset once in Python, avoiding native Windows path handling
        # issues for long/Unicode OneDrive paths. No input image is persisted.
        model_bytes = self.model_path.read_bytes()
        self.config["model_asset_sha256"] = hashlib.sha256(model_bytes).hexdigest()
        base_options = mp.tasks.BaseOptions(
            model_asset_buffer=model_bytes, delegate=mp.tasks.BaseOptions.Delegate.CPU)
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=base_options, running_mode=getattr(mp.tasks.vision.RunningMode, self.running_mode),
            num_poses=self.num_poses, min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=self.min_presence, min_tracking_confidence=0.5,
            output_segmentation_masks=False,
        )
        self._landmarker = mp.tasks.vision.PoseLandmarker.create_from_options(options)
        self._image_factory = lambda rgb: mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.config["mediapipe_version"] = str(getattr(mp, "__version__", "unknown"))

    def _observation(self, requested: Any) -> dict[str, Any]:
        return {
            "status": "DISABLED" if not self.enabled or self._closed else "UNAVAILABLE",
            "model_name": self.model_name, "inference_ms": None,
            "requested_timestamp_ms": int(requested) if isinstance(requested, Integral) else None,
            "timestamp_ms": None, "timestamp_adjusted": False,
            "pose_count": 0, "landmarks": [], "config": dict(self.config),
            "error": self._initialization_error,
        }

    def _landmark(self, point: Any, index: int, pose_index: int, world: Any = None) -> dict[str, Any]:
        coords = {axis: _finite(getattr(point, axis, None)) for axis in ("x", "y", "z")}
        visibility = _finite(getattr(point, "visibility", None))
        presence = _finite(getattr(point, "presence", None))
        reasons = []
        if any(value is None for value in coords.values()):
            reasons.append("coordinate_missing_or_nonfinite")
        if coords["x"] is not None and coords["y"] is not None and not (
                0 <= coords["x"] <= 1 and 0 <= coords["y"] <= 1):
            reasons.append("outside_frame")
        for name, value, threshold in (("visibility", visibility, self.min_visibility),
                                       ("presence", presence, self.min_presence)):
            if value is None or not 0 <= value <= 1:
                reasons.append(name + "_unavailable_or_invalid")
            elif value < threshold:
                reasons.append("low_" + name)
        return {
            "pose_index": pose_index, "landmark_id": index,
            "landmark_name": LANDMARK_NAMES[index] if index < len(LANDMARK_NAMES) else f"landmark_{index}",
            **coords, "visibility": visibility, "presence": presence,
            "score_qualified": not reasons, "reliable": not reasons, "missing_reason": ";".join(reasons),
            "world_x": _finite(getattr(world, "x", None)),
            "world_y": _finite(getattr(world, "y", None)),
            "world_z": _finite(getattr(world, "z", None)),
        }

    @staticmethod
    def _apply_arm_support(landmarks: list[dict[str, Any]]) -> None:
        """Conservative same-frame usability, without changing raw predictions."""
        poses: dict[int, dict[int, dict[str, Any]]] = {}
        for point in landmarks:
            poses.setdefault(point["pose_index"], {})[point["landmark_id"]] = point

        def unsupported(point: dict[str, Any]) -> None:
            point["reliable"] = False
            reasons = point["missing_reason"].split(";") if point["missing_reason"] else []
            if "arm_chain_incomplete" not in reasons:
                reasons.append("arm_chain_incomplete")
            point["missing_reason"] = ";".join(reasons)

        for points in poses.values():
            for shoulder, elbow, wrist, hand in ((11, 13, 15, (17, 19, 21)),
                                                (12, 14, 16, (18, 20, 22))):
                support = all(identifier in points and points[identifier]["reliable"]
                              for identifier in (shoulder, elbow))
                if wrist in points and not support:
                    unsupported(points[wrist])
                if wrist not in points or not points[wrist]["reliable"]:
                    for identifier in hand:
                        if identifier in points:
                            unsupported(points[identifier])

    def observe(self, frame_bgr: Any, timestamp_ms: int) -> dict[str, Any]:
        observation = self._observation(timestamp_ms)
        if not self.enabled or self._closed or self._landmarker is None:
            return observation
        started = None
        try:
            if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, Integral) or timestamp_ms < 0:
                raise ValueError("Pose VIDEO timestamp must be a nonnegative integer in milliseconds")
            actual_timestamp = max(int(timestamp_ms), self._last_timestamp + 1)
            self._last_timestamp = actual_timestamp
            observation.update(timestamp_ms=actual_timestamp, timestamp_adjusted=actual_timestamp != int(timestamp_ms))
            import numpy as np
            pixels = np.asarray(frame_bgr)
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or 0 in pixels.shape[:2]:
                raise ValueError("Pose input must be a nonempty uint8 BGR frame with three channels")
            started = time.perf_counter()
            rgb = np.ascontiguousarray(pixels[:, :, ::-1])
            mp_image = self._image_factory(rgb)
            result = (self._landmarker.detect_for_video(mp_image, actual_timestamp)
                      if self.running_mode == "VIDEO" else self._landmarker.detect(mp_image))
            observation["inference_ms"] = round((time.perf_counter() - started) * 1000, 3)
            poses = getattr(result, "pose_landmarks", None)
            if poses is None:
                raise ValueError("Pose result did not provide pose_landmarks")
            worlds = getattr(result, "pose_world_landmarks", None) or []
            landmarks = []
            for pose_index, points in enumerate(poses):
                world_points = worlds[pose_index] if pose_index < len(worlds) else []
                for index, point in enumerate(points):
                    world = world_points[index] if index < len(world_points) else None
                    landmarks.append(self._landmark(point, index, pose_index, world))
            if poses and not landmarks:
                raise ValueError("Pose result returned a pose without any landmarks")
            self._apply_arm_support(landmarks)
            observation.update(status="OK" if poses else "NO_POSE", pose_count=len(poses),
                               landmarks=landmarks, error="")
        except Exception as error:
            observation.update(status="ERROR", landmarks=[], pose_count=0, error=_error_text(error))
            if started is not None and observation["inference_ms"] is None:
                observation["inference_ms"] = round((time.perf_counter() - started) * 1000, 3)
        return observation

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        detector, self._landmarker = self._landmarker, None
        if detector is not None:
            try:
                detector.close()
            except Exception as error:
                self.close_error = _error_text(error)


def normalized_to_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int]:
    """Image-normalized coordinates; clamp the inclusive 1.0 image boundary."""
    if width < 1 or height < 1 or not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Finite coordinates and positive image dimensions are required")
    if not (0 <= x <= 1 and 0 <= y <= 1):
        raise ValueError("Out-of-frame coordinates cannot be drawn")
    return min(width - 1, int(round(x * width))), min(height - 1, int(round(y * height)))


def draw_pose_overlay(image: Any, observation: dict[str, Any], cv2: Any, *, labels: bool = True,
                      upper_body_only: bool = True, show_unreliable: bool = False) -> Any:
    """Draw current usable upper-body estimates, with distinct arm colors.

    All 33 points remain in the observation. ``upper_body_only=False`` is an
    explicit diagnostic view, still excluding points with unreliable support.
    """
    output = image.copy()
    if observation.get("status") != "OK":
        return output
    height, width = output.shape[:2]
    if not width or not height:
        return output
    poses: dict[int, dict[int, tuple[int, int]]] = {}
    uncertain = []
    for point in observation.get("landmarks", ()):
        identifier = int(point["landmark_id"])
        if upper_body_only and identifier not in UPPER_BODY_POINT_IDS:
            continue
        x, y = _finite(point.get("x")), _finite(point.get("y"))
        if x is None or y is None or not 0 <= x <= 1 or not 0 <= y <= 1:
            continue
        xy = normalized_to_pixel(x, y, width, height)
        if not point.get("reliable"):
            if show_unreliable:
                uncertain.append((identifier, xy))
            continue
        poses.setdefault(int(point.get("pose_index", 0)), {})[identifier] = xy

    def color(identifier):
        return LEFT_ARM_COLOR if identifier in LEFT_ARM_IDS else (
            RIGHT_ARM_COLOR if identifier in RIGHT_ARM_IDS else (100, 240, 100))

    for points in poses.values():
        for first, second in UPPER_BODY_CONNECTIONS if upper_body_only else POSE_CONNECTIONS:
            if first in points and second in points:
                line_color = (200, 200, 200) if (first, second) == (11, 12) else color(first)
                cv2.line(output, points[first], points[second], line_color, 1, cv2.LINE_AA)
        for identifier, xy in points.items():
            point_color = color(identifier)
            cv2.circle(output, xy, 3, point_color, -1, cv2.LINE_AA)
            if labels and identifier in KEY_POINT_IDS:
                label = SHORT_LABELS[identifier]
                # Opposite sides keep left/right arm labels legible in a side
                # view; this only positions text, never modifies model points.
                text_x = xy[0] - 58 if identifier in LEFT_ARM_IDS else xy[0] + 4
                text_x = min(max(1, text_x), max(1, width - len(label) * 6))
                cv2.putText(output, label, (text_x, max(10, xy[1] - 3)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, point_color, 1, cv2.LINE_AA)
    for identifier, xy in uncertain:
        cv2.circle(output, xy, 4, (140, 140, 255), 1, cv2.LINE_AA)
        if labels and identifier in KEY_POINT_IDS:
            cv2.putText(output, SHORT_LABELS[identifier] + "?", (max(0, xy[0] - 35), max(10, xy[1] - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (140, 140, 255), 1, cv2.LINE_AA)
    return output
