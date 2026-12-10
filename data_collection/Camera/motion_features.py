"""Image-change and reliable 2D landmark motion; no activity classification.

This module owns only a few previous in-memory observations. It never opens a
camera, assigns object/person tracking IDs, or writes pixels/history to disk.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

if __package__:
    from .camera_motion_logger import mean_motion
else:
    from camera_motion_logger import mean_motion


_FEATURES = {
    "left_wrist": (15,), "right_wrist": (16,),
    "head": tuple(range(9)), "upper_body": (11, 12),
}


def _iou(first, second):
    x1, y1 = max(first[0], second[0]), max(first[1], second[1])
    x2, y2 = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = ((first[2] - first[0]) * (first[3] - first[1]) +
             (second[2] - second[0]) * (second[3] - second[1]) - overlap)
    return overlap / union if union else 0.0


class MotionFeatureExtractor:
    """Compute measurable motion, retaining missing/failed/skipped states.

    Pixel scores are the existing 160x120 grayscale absdiff mean / 255. Joint
    speeds are Euclidean normalized-image x/y displacement per actual second,
    not physical m/s. One visible person/pose is required for body measures.
    """

    def __init__(self, *, max_gap_seconds: float = 2.0,
                 landmark_min_visibility: float = 0.5, landmark_min_presence: float = 0.5):
        if not math.isfinite(max_gap_seconds) or max_gap_seconds <= 0:
            raise ValueError("max_gap_seconds must be positive and finite")
        for value in (landmark_min_visibility, landmark_min_presence):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Landmark thresholds must be in [0,1]")
        self.max_gap_seconds = max_gap_seconds
        self.min_visibility, self.min_presence = landmark_min_visibility, landmark_min_presence
        self.reset("INITIAL")

    def reset(self, reason: str = "CAMERA_DISCONNECTED") -> None:
        self._gray = self._frame_time = self._shape = None
        self._frame_person_boxes = []
        self._person = self._person_gray = self._person_time = None
        self._pose_points = {}
        self._pose_time = None
        self._reset_reason = reason

    def _empty(self) -> dict[str, Any]:
        result = {
            "overall_motion_score": None, "overall_motion_status": "WARMUP",
            "person_motion_score": None, "person_motion_status": "WARMUP",
            "motion_dt_seconds": None, "person_dt_seconds": None, "pose_dt_seconds": None,
            "camera_motion_status": "WARMUP", "error": "",
            "config": {
                "processing_version": "camera_motion_features_v1",
                "pixel_score_method": "160x120_gray_absdiff_mean_div_255",
                "pixel_score_units": "normalized_intensity_change_0_to_1",
                "person_region_method": "single_person_pair_iou_ge_0.3_intersection_same_pixel_roi",
                "landmark_speed_units": "normalized_xy_distance_per_second",
                "head_landmarks": list(_FEATURES["head"]),
                "upper_body_landmarks": list(_FEATURES["upper_body"]),
                "landmark_min_visibility": self.min_visibility,
                "landmark_min_presence": self.min_presence,
                "max_gap_seconds": self.max_gap_seconds,
                "camera_motion_method": "background_masked_phase_correlation_and_alignment_check",
                "camera_min_response": 0.4, "camera_min_shift_pixels_at_160x120": 2.5,
                "camera_min_background_fraction": 0.3,
                "reset_reason": self._reset_reason,
            },
        }
        for feature in _FEATURES:
            result[feature + "_movement"] = None
            result[feature + "_status"] = "WARMUP"
        return result

    def _clear_person(self):
        self._person = self._person_gray = self._person_time = None

    def _clear_pose(self):
        self._pose_points, self._pose_time = {}, None

    def _person_boxes(self, yolo: Mapping[str, Any], width: int, height: int):
        status = yolo.get("inference_status", "ERROR")
        if status != "OK":
            return [], "SKIPPED" if status in ("SKIPPED", "NOT_RUN") else status
        detections = yolo.get("raw_detections")
        if not isinstance(detections, list):
            return [], "ERROR"
        boxes = []
        for item in detections:
            if str(item.get("class_name", "")).casefold() != "person":
                continue
            coordinates = item.get("bbox_xyxy")
            if coordinates is None:
                coordinates = [item.get("bbox_" + key) for key in ("x1", "y1", "x2", "y2")]
            try:
                x1, y1, x2, y2 = map(float, coordinates)
            except (TypeError, ValueError):
                return [], "ERROR"
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                return [], "ERROR"
            box = (max(0, min(1, x1 / width)), max(0, min(1, y1 / height)),
                   max(0, min(1, x2 / width)), max(0, min(1, y2 / height)))
            if box[2] <= box[0] or box[3] <= box[1]:
                return [], "ERROR"
            boxes.append(box)
        return boxes, "NO_PERSON" if not boxes else "AMBIGUOUS" if len(boxes) != 1 else "OK"

    def _camera_motion(self, previous, current, boxes, result):
        import cv2
        import numpy as np
        mask = np.ones(current.shape, dtype=np.float32)
        height, width = current.shape
        for x1, y1, x2, y2 in boxes:
            # Padding follows observed boxes, never a fixed scene location.
            xa, xb = max(0, int(x1 * width) - 3), min(width, int(math.ceil(x2 * width)) + 3)
            ya, yb = max(0, int(y1 * height) - 3), min(height, int(math.ceil(y2 * height)) + 3)
            mask[ya:yb, xa:xb] = 0
        usable = mask > 0
        if float(mask.mean()) < 0.3:
            return "UNDETERMINED"
        if min(float(previous[usable].std()), float(current[usable].std())) < 3:
            return "UNDETERMINED"
        first, second = previous.astype(np.float32), current.astype(np.float32)
        first = (first - first[usable].mean()) * mask
        second = (second - second[usable].mean()) * mask
        window = cv2.createHanningWindow((width, height), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(first, second, window)
        if not all(math.isfinite(value) for value in (dx, dy, response)):
            return "UNDETERMINED"
        result["config"].update(camera_shift_x_pixels=round(dx, 4), camera_shift_y_pixels=round(dy, 4),
                                 camera_phase_response=round(response, 4))
        if response < 0.4:
            return "UNDETERMINED"
        if math.hypot(dx, dy) < 2.5:
            return "STABLE"
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(previous.astype(np.float32), matrix, (width, height))
        valid = (cv2.warpAffine(mask, matrix, (width, height)) > 0.99) & usable
        if float(valid.mean()) < 0.2:
            return "UNDETERMINED"
        before = float(np.abs(previous.astype(np.float32)[valid] - current[valid]).mean())
        after = float(np.abs(shifted[valid] - current[valid]).mean())
        result["config"].update(camera_alignment_error_before=round(before, 4),
                                 camera_alignment_error_after=round(after, 4))
        return "CAMERA_MOTION_SUSPECTED" if before > 2 and after < before * 0.65 else "UNDETERMINED"

    def _person_motion(self, gray, stamp, boxes, status, result):
        import cv2
        if status == "SKIPPED":
            result["person_motion_status"] = "SKIPPED"
            return
        if status != "OK":
            self._clear_person()
            result["person_motion_status"] = status
            return
        box = boxes[0]
        if self._person is None:
            result["person_motion_status"] = "WARMUP"
        else:
            dt = stamp - self._person_time
            result["person_dt_seconds"] = dt
            if not 0 < dt <= self.max_gap_seconds:
                result["person_motion_status"] = "GAP"
            elif _iou(self._person, box) < 0.3:
                result["person_motion_status"] = "PERSON_REGION_CHANGED"
            else:
                x1, y1 = max(self._person[0], box[0]), max(self._person[1], box[1])
                x2, y2 = min(self._person[2], box[2]), min(self._person[3], box[3])
                height, width = gray.shape
                xa, xb, ya, yb = int(x1 * width), int(x2 * width), int(y1 * height), int(y2 * height)
                if xb - xa < 8 or yb - ya < 8:
                    result["person_motion_status"] = "REGION_TOO_SMALL"
                else:
                    result["person_motion_score"] = round(float(cv2.absdiff(
                        self._person_gray[ya:yb, xa:xb], gray[ya:yb, xa:xb]).mean()) / 255.0, 5)
                    result["person_motion_status"] = "OK"
        self._person, self._person_gray, self._person_time = box, gray.copy(), stamp

    def _reliable_points(self, landmarks):
        points = {}
        poses = {item.get("pose_index", 0) for item in landmarks}
        if len(poses) > 1:
            return {}, "AMBIGUOUS"
        for item in landmarks:
            if item.get("reliable") is False:
                continue
            try:
                index = int(item["landmark_id"])
                x, y = float(item["x"]), float(item["y"])
                if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
                    continue
                visibility, presence = item.get("visibility"), item.get("presence")
                if visibility is None and presence is None and item.get("reliable") is not True:
                    continue
                if visibility is not None and (not math.isfinite(float(visibility)) or not self.min_visibility <= float(visibility) <= 1):
                    continue
                if presence is not None and (not math.isfinite(float(presence)) or not self.min_presence <= float(presence) <= 1):
                    continue
            except (KeyError, TypeError, ValueError, OverflowError):
                continue
            if index in points:
                return {}, "AMBIGUOUS"
            points[index] = (x, y)
        return points, "OK"

    def _landmark_motion(self, pose, stamp, result):
        status = pose.get("status", pose.get("pose_status", "ERROR"))
        if status == "SKIPPED":
            for feature in _FEATURES:
                result[feature + "_status"] = "SKIPPED"
            return
        if status != "OK":
            self._clear_pose()
            for feature in _FEATURES:
                result[feature + "_status"] = status
            return
        landmarks = pose.get("landmarks")
        if not isinstance(landmarks, list):
            points, status = {}, "ERROR"
        else:
            points, status = self._reliable_points(landmarks)
        if status != "OK":
            self._clear_pose()
            for feature in _FEATURES:
                result[feature + "_status"] = status
            return
        dt = stamp - self._pose_time if self._pose_time is not None else None
        result["pose_dt_seconds"] = dt
        for feature, indices in _FEATURES.items():
            current = set(indices) & points.keys()
            common = current & self._pose_points.keys()
            minimum = 2 if feature == "upper_body" else 1
            if len(current) < minimum:
                validity = "OCCLUDED"
            elif dt is None or len(common) < minimum:
                validity = "WARMUP"
            elif not 0 < dt <= self.max_gap_seconds:
                validity = "GAP"
            else:
                dx = sum(points[index][0] - self._pose_points[index][0] for index in common) / len(common)
                dy = sum(points[index][1] - self._pose_points[index][1] for index in common) / len(common)
                result[feature + "_movement"] = round(math.hypot(dx, dy) / dt, 6)
                validity = "OK"
            result[feature + "_status"] = validity
        self._pose_points, self._pose_time = points, stamp

    def observe(self, frame_bgr: Any, *, timestamp_seconds: float,
                yolo: Mapping[str, Any], pose: Mapping[str, Any]) -> dict[str, Any]:
        import cv2
        result = self._empty()
        try:
            stamp = float(timestamp_seconds)
            if not math.isfinite(stamp):
                raise ValueError("timestamp_seconds must be finite")
            if frame_bgr is None or len(frame_bgr.shape) != 3 or frame_bgr.shape[2] != 3 or min(frame_bgr.shape[:2]) <= 0:
                raise ValueError("A nonempty BGR frame is required")
            shape = tuple(frame_bgr.shape)
            gray = cv2.cvtColor(cv2.resize(frame_bgr, (160, 120)), cv2.COLOR_BGR2GRAY)
            reason = None
            if self._shape is not None and shape != self._shape:
                reason = "FRAME_SIZE_CHANGED"
            elif self._frame_time is not None:
                dt = stamp - self._frame_time
                result["motion_dt_seconds"] = dt
                if dt <= 0:
                    reason = "NON_MONOTONIC_TIMESTAMP"
                elif dt > self.max_gap_seconds:
                    reason = "GAP"
            if reason:
                self.reset(reason)
                result["config"]["reset_reason"] = reason
            boxes, person_status = self._person_boxes(yolo, shape[1], shape[0])
            if self._gray is not None:
                result["overall_motion_score"] = mean_motion(self._gray, gray)
                result["overall_motion_status"] = "OK"
                mask_boxes = boxes + self._frame_person_boxes
                result["camera_motion_status"] = self._camera_motion(self._gray, gray, mask_boxes, result)
            elif reason:
                result["overall_motion_status"] = reason
                result["camera_motion_status"] = reason
            if result["camera_motion_status"] == "CAMERA_MOTION_SUSPECTED":
                self._clear_person()
                self._clear_pose()
                result["person_motion_status"] = "CAMERA_MOTION_SUSPECTED"
                for feature in _FEATURES:
                    result[feature + "_status"] = "CAMERA_MOTION_SUSPECTED"
            else:
                self._person_motion(gray, stamp, boxes, person_status, result)
                if person_status != "AMBIGUOUS":
                    self._landmark_motion(pose, stamp, result)
            if person_status == "AMBIGUOUS":
                # A single-pose model can silently select a different person
                # while multiple actual YOLO person boxes are present. Keep
                # raw observations, but never call that switch joint motion.
                self._clear_pose()
                result["person_motion_score"] = None
                result["person_motion_status"] = "AMBIGUOUS"
                for feature in _FEATURES:
                    result[feature + "_movement"] = None
                    result[feature + "_status"] = "AMBIGUOUS"
            self._gray, self._frame_time, self._shape = gray.copy(), stamp, shape
            if person_status != "SKIPPED":
                self._frame_person_boxes = boxes
            self._reset_reason = ""
        except Exception as error:
            self.reset("ERROR")
            result["error"] = f"{type(error).__name__}: {str(error)[:160]}"
            result["overall_motion_status"] = result["person_motion_status"] = "ERROR"
            result["camera_motion_status"] = "ERROR"
            result["overall_motion_score"] = result["person_motion_score"] = None
            for feature in _FEATURES:
                result[feature + "_movement"] = None
                result[feature + "_status"] = "ERROR"
        return result
