"""Conservative per-landmark usability checks, without correcting predictions.

This is an outlier detector, not a second pose model or an accuracy guarantee.
Original coordinates/scores are copied verbatim. Only derived reliability and
analysis coordinates are changed. A high-score, consistently misplaced point
can still pass; ground-truth evaluation remains necessary.

Temporal comparisons use the previous score-qualified observation, including a
rejected outlier. Thus a stable fresh observation can be reacquired rather than
being rejected forever against an old coordinate. Rejected positions are never
returned as analysis coordinates, propagated, interpolated or smoothed.
Possible anatomical left/right swaps are the exception: they latch ambiguity
until a reset/lost pose/long gap, because a static swapped pair is not evidence
that anatomical identity was recovered.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
from numbers import Integral
from statistics import median
import time
from typing import Any, Mapping


STATUSES = frozenset(("RELIABLE", "LOW_CONFIDENCE", "OCCLUDED", "UNKNOWN", "NOT_DETECTED"))
ARM_SEGMENTS = ((11, 13), (13, 15), (12, 14), (14, 16))
_ARMS = ((11, 13, 15, (17, 19, 21)), (12, 14, 16, (18, 20, 22)))


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _distance(first: tuple[float, float], second: tuple[float, float]) -> float:
    return math.hypot(first[0] - second[0], first[1] - second[1])


def _reject(point: dict[str, Any], reason: str, status: str = "UNKNOWN") -> None:
    reasons = point["reliability_reasons"]
    if reason not in reasons:
        reasons.append(reason)
    # Preserve an explicit low-visibility/low-presence/missing-coordinate cause;
    # later support/geometry checks only turn otherwise usable points unknown.
    if point["reliability_status"] in ("RELIABLE", "UNKNOWN"):
        point["reliability_status"] = status


class PoseReliabilityEvaluator:
    """Evaluate original-image normalized x/y points using pixel geometry.

    Reliability states: RELIABLE means checks passed, not known accurate;
    LOW_CONFIDENCE means presence is below threshold; OCCLUDED means the model's
    visibility is below threshold (an occlusion indication, not ground truth);
    NOT_DETECTED means x/y is absent, or the whole pose was not detected;
    UNKNOWN means invalid metadata, out-of-frame coordinates, unsupported arm,
    crop truncation, or a geometric/temporal/left-right ambiguity.

    ``reset`` must also be called by the owner on camera/person changes. No
    object identity or anatomical left/right is reassigned by this evaluator.
    """

    def __init__(self, *, min_visibility: float = 0.5, min_presence: float = 0.5,
                 max_gap_seconds: float = 1.0, temporal_max_interval_seconds: float = 0.5,
                 arm_speed_body_lengths_per_second: float = 8.0,
                 head_speed_body_lengths_per_second: float = 4.0,
                 position_slack_body_lengths: float = 0.15,
                 bone_length_ratio_limit: float = 2.5,
                 bone_length_delta_body_lengths: float = 0.6,
                 identity_swap_cost_ratio: float = 0.55,
                 overlap_body_ratio: float = 0.08):
        for name, value in (("min_visibility", min_visibility), ("min_presence", min_presence),
                            ("identity_swap_cost_ratio", identity_swap_cost_ratio),
                            ("overlap_body_ratio", overlap_body_ratio)):
            if isinstance(value, bool) or _number(value) is None or not 0 <= value <= 1:
                raise ValueError(name + " must be finite and in [0,1]")
        for name, value in (("max_gap_seconds", max_gap_seconds),
                            ("temporal_max_interval_seconds", temporal_max_interval_seconds),
                            ("arm_speed_body_lengths_per_second", arm_speed_body_lengths_per_second),
                            ("head_speed_body_lengths_per_second", head_speed_body_lengths_per_second),
                            ("position_slack_body_lengths", position_slack_body_lengths),
                            ("bone_length_delta_body_lengths", bone_length_delta_body_lengths)):
            if isinstance(value, bool) or _number(value) is None or value <= 0:
                raise ValueError(name + " must be positive and finite")
        if isinstance(bone_length_ratio_limit, bool) or _number(bone_length_ratio_limit) is None or bone_length_ratio_limit <= 1:
            raise ValueError("bone_length_ratio_limit must be finite and greater than 1")
        self.config = {
            "version": "pose_reliability_v2", "min_visibility": float(min_visibility),
            "min_presence": float(min_presence), "max_gap_seconds": float(max_gap_seconds),
            "temporal_max_interval_seconds": float(temporal_max_interval_seconds),
            "arm_speed_body_lengths_per_second": float(arm_speed_body_lengths_per_second),
            "head_speed_body_lengths_per_second": float(head_speed_body_lengths_per_second),
            "position_slack_body_lengths": float(position_slack_body_lengths),
            "bone_length_ratio_limit": float(bone_length_ratio_limit),
            "bone_length_delta_body_lengths": float(bone_length_delta_body_lengths),
            "identity_swap_cost_ratio": float(identity_swap_cost_ratio),
            "overlap_body_ratio": float(overlap_body_ratio),
            "geometry_space": "original_image_pixels",
            "body_scale_method": "median_qualified_shoulder_span_and_torso_lengths_floor_0.1_image_diagonal",
            "temporal_reference": "previous_score_qualified_candidate_not_propagated_position",
            "identity_ambiguity_recovery": "reset_no_pose_failure_gap_or_frame_size_change_not_stationarity",
            "smoothing": False, "left_right_definition": "subject_anatomical_not_screen_side",
            "accuracy_guarantee": False,
        }
        self.reset("INITIAL")

    def reset(self, reason: str = "CAMERA_DISCONNECTED") -> None:
        self._previous: dict[int, dict[int, tuple[float, float]]] = {}
        self._previous_scales: dict[int, float] = {}
        self._previous_time: float | None = None
        self._frame_size: tuple[int, int] | None = None
        self._ambiguous_pairs: set[tuple[int, int, int]] = set()
        self._reset_reason = str(reason)

    def _classify(self, point: dict[str, Any]) -> None:
        point["reliability_reasons"] = []
        point["reliability_status"] = "RELIABLE"
        point["analysis_x"] = point["analysis_y"] = None
        x, y, z = (_number(point.get(axis)) for axis in ("x", "y", "z"))
        if x is None or y is None:
            _reject(point, "coordinate_missing_or_nonfinite", "NOT_DETECTED")
            return
        if z is None:
            _reject(point, "depth_coordinate_missing_or_nonfinite")
        if not (0 <= x <= 1 and 0 <= y <= 1):
            _reject(point, "outside_frame")
        presence, visibility = _number(point.get("presence")), _number(point.get("visibility"))
        for name, value in (("visibility", visibility), ("presence", presence)):
            if value is None or not 0 <= value <= 1:
                _reject(point, name + "_unavailable_or_invalid")
        if visibility is not None and 0 <= visibility < self.config["min_visibility"]:
            _reject(point, "low_visibility", "OCCLUDED")
        if presence is not None and 0 <= presence < self.config["min_presence"]:
            _reject(point, "low_presence", "LOW_CONFIDENCE")
        if point.get("crop_boundary_suspected"):
            _reject(point, "crop_boundary_suspected")
        if point.get("score_qualified") is False and not point["reliability_reasons"]:
            _reject(point, "upstream_score_not_qualified")
        if point.get("reliable") is False and not point["reliability_reasons"]:
            _reject(point, point.get("missing_reason") or "upstream_not_usable")

    @staticmethod
    def _body_scale(points: dict[int, tuple[float, float]], diagonal: float) -> float:
        lengths = [_distance(points[first], points[second]) for first, second in
                   ((11, 12), (11, 23), (12, 24)) if first in points and second in points]
        usable = [value for value in lengths if value >= diagonal * 0.025]
        return max(diagonal * 0.1, median(usable) if usable else diagonal * 0.2)

    @staticmethod
    def _arm_support(points: dict[int, dict[str, Any]]) -> None:
        for shoulder, elbow, wrist, hand in _ARMS:
            if elbow in points and (shoulder not in points or points[shoulder]["reliability_status"] != "RELIABLE"):
                _reject(points[elbow], "same_side_shoulder_unreliable")
            if wrist in points and any(identifier not in points or points[identifier]["reliability_status"] != "RELIABLE"
                                       for identifier in (shoulder, elbow)):
                _reject(points[wrist], "same_side_arm_support_unreliable")
            if wrist not in points or points[wrist]["reliability_status"] != "RELIABLE":
                for identifier in hand:
                    if identifier in points:
                        _reject(points[identifier], "same_side_wrist_unreliable")

    def _geometry(self, points, candidates, previous, scale, previous_scale, diagonal, dt):
        for first, second in ARM_SEGMENTS:
            if first not in candidates or second not in candidates:
                continue
            length = _distance(candidates[first], candidates[second])
            # Broad projected-image sanity bounds; no fixed arm length, camera
            # coordinates or upper/lower-arm ratio is assumed.
            if length < 1.0:
                _reject(points[second], "projected_segment_collapsed")
            elif length > max(diagonal * 0.7, scale * 3.5):
                _reject(points[second], "projected_segment_extreme")
            if dt is None or first not in previous or second not in previous:
                continue
            old_length = _distance(previous[first], previous[second])
            if min(length, old_length) < 1.0:
                continue
            current_relative, previous_relative = length / scale, old_length / previous_scale
            ratio = max(current_relative, previous_relative) / min(current_relative, previous_relative)
            if (ratio > self.config["bone_length_ratio_limit"] and
                    abs(current_relative - previous_relative) > self.config["bone_length_delta_body_lengths"]):
                _reject(points[second], "projected_bone_length_changed")

    def _temporal(self, points, candidates, previous, scale, diagonal, dt):
        if dt is None:
            return
        for identifier, position in candidates.items():
            if identifier not in previous:
                continue
            speed_limit = self.config["head_speed_body_lengths_per_second"] if identifier <= 12 else self.config["arm_speed_body_lengths_per_second"]
            allowed = scale * (self.config["position_slack_body_lengths"] + speed_limit * dt)
            if _distance(position, previous[identifier]) > max(3.0, diagonal * 0.04, allowed):
                _reject(points[identifier], "temporal_position_jump")

    def _identities(self, pose, points, candidates, previous, scale, dt):
        for left, right in ((13, 14), (15, 16)):
            pair = (pose, left, right)
            if pair in self._ambiguous_pairs:
                for identifier in (left, right):
                    if identifier in points:
                        _reject(points[identifier], "left_right_identity_unresolved")
                continue
            if left not in candidates or right not in candidates:
                continue
            if _distance(candidates[left], candidates[right]) < max(1.0, scale * self.config["overlap_body_ratio"]):
                _reject(points[left], "left_right_overlap_ambiguous")
                _reject(points[right], "left_right_overlap_ambiguous")
            if dt is None or left not in previous or right not in previous:
                continue
            direct = _distance(candidates[left], previous[left]) + _distance(candidates[right], previous[right])
            swapped = _distance(candidates[left], previous[right]) + _distance(candidates[right], previous[left])
            if direct > max(8.0, scale * 0.15) and swapped < direct * self.config["identity_swap_cost_ratio"]:
                self._ambiguous_pairs.add(pair)
                _reject(points[left], "possible_left_right_identity_swap")
                _reject(points[right], "possible_left_right_identity_swap")

    def evaluate(self, observation: Mapping[str, Any], *, timestamp_seconds: float,
                 frame_size: tuple[int, int], scene_ambiguity: str | None = None) -> dict[str, Any]:
        """Return derived usability; optional caller ambiguity never edits pose_count.

        For example a caller that observes several YOLO person boxes can pass
        ``scene_ambiguity='MULTIPLE_PERSONS'``. This invalidates measurements and
        clears identity history without falsely changing the pose model output.
        """
        started = time.perf_counter()
        output = deepcopy(dict(observation))
        settings = deepcopy(self.config)
        output.setdefault("config", {})
        if not isinstance(output["config"], dict):
            output["config"] = {"upstream_config": output["config"]}
        settings["reset_reason"] = self._reset_reason
        settings["temporal_checked"] = False
        settings["scene_ambiguity"] = str(scene_ambiguity) if scene_ambiguity else ""
        status = output.get("status", "ERROR")
        landmarks = output.get("landmarks", [])
        if not isinstance(landmarks, list):
            landmarks = []
            output["landmarks"] = landmarks
        for point in landmarks:
            self._classify(point)

        stamp = _number(timestamp_seconds)
        size_valid = (isinstance(frame_size, (tuple, list)) and len(frame_size) == 2 and
                      all(isinstance(value, Integral) and not isinstance(value, bool) and value > 0 for value in frame_size))
        metadata_valid = stamp is not None and size_valid
        grouped: dict[int, dict[int, dict[str, Any]]] = {}
        duplicate = False
        for point in landmarks:
            identifier, pose = point.get("landmark_id"), point.get("pose_index", 0)
            if (not isinstance(identifier, Integral) or isinstance(identifier, bool) or not 0 <= identifier < 33 or
                    not isinstance(pose, Integral) or isinstance(pose, bool) or pose < 0):
                _reject(point, "invalid_landmark_identity")
                continue
            group = grouped.setdefault(int(pose), {})
            if identifier in group:
                _reject(group[identifier], "duplicate_landmark_identity")
                _reject(point, "duplicate_landmark_identity")
                duplicate = True
            group[int(identifier)] = point
        ambiguous_pose = len(grouped) > 1 or (_number(output.get("pose_count")) or 0) > 1
        if status != "OK" or not metadata_valid or ambiguous_pose or duplicate or scene_ambiguity:
            if status != "SKIPPED" or not metadata_valid or scene_ambiguity:
                self.reset(str(scene_ambiguity) if scene_ambiguity else
                           status if status != "OK" else "INVALID_OR_AMBIGUOUS_OBSERVATION")
                settings["reset_reason"] = self._reset_reason
            for point in landmarks:
                reason = "scene_ambiguity:" + str(scene_ambiguity) if scene_ambiguity else "pose_not_detected" if status == "NO_POSE" else (
                    "invalid_frame_or_timestamp" if not metadata_valid else
                    "multiple_poses_ambiguous" if ambiguous_pose else
                    "duplicate_landmark_identity" if duplicate else "pose_" + str(status).lower())
                _reject(point, reason, "NOT_DETECTED" if status == "NO_POSE" else "UNKNOWN")
        else:
            width, height = map(int, frame_size)
            size = (width, height)
            diagonal = math.hypot(width, height)
            dt = stamp - self._previous_time if self._previous_time is not None else None
            if self._frame_size is not None and self._frame_size != size:
                self.reset("FRAME_SIZE_CHANGED")
                dt = None
            elif dt is not None and not 0 < dt <= self.config["max_gap_seconds"]:
                self.reset("NON_MONOTONIC_TIMESTAMP" if dt <= 0 else "GAP")
                dt = None
            settings["reset_reason"] = self._reset_reason
            settings["comparison_dt_seconds"] = dt
            # Comparing a very long projected-pose interval is ambiguous; it
            # becomes a fresh baseline rather than evidence of a bad movement.
            compare_dt = dt if dt is not None and dt <= self.config["temporal_max_interval_seconds"] else None
            settings["temporal_checked"] = compare_dt is not None
            candidates_by_pose, scales = {}, {}
            for pose, points in grouped.items():
                self._arm_support(points)
                candidates = {identifier: (float(point["x"]) * width, float(point["y"]) * height)
                              for identifier, point in points.items() if point["reliability_status"] == "RELIABLE"}
                scale = self._body_scale(candidates, diagonal)
                previous = self._previous.get(pose, {})
                previous_scale = self._previous_scales.get(pose, scale)
                self._geometry(points, candidates, previous, scale, previous_scale, diagonal, compare_dt)
                self._temporal(points, candidates, previous, max(scale, previous_scale), diagonal, compare_dt)
                self._identities(pose, points, candidates, previous, scale, compare_dt)
                self._arm_support(points)
                candidates_by_pose[pose], scales[pose] = candidates, scale
            self._previous, self._previous_scales = candidates_by_pose, scales
            self._previous_time, self._frame_size = stamp, size
            self._reset_reason = ""

        for point in landmarks:
            point["reliable"] = point["reliability_status"] == "RELIABLE"
            if point["reliable"]:
                point["analysis_x"], point["analysis_y"] = point["x"], point["y"]
        counts = dict(Counter(point["reliability_status"] for point in landmarks))
        settings["status_counts"] = counts
        settings["unresolved_identity_pairs"] = [list(pair) for pair in sorted(self._ambiguous_pairs)]
        settings["processing_ms"] = round((time.perf_counter() - started) * 1000, 4)
        output["config"]["reliability"] = settings
        output["reliability_status"] = ("NOT_DETECTED" if status == "NO_POSE" else
                                        "SKIPPED" if status == "SKIPPED" else
                                        "RELIABLE" if landmarks and counts.get("RELIABLE") == len(landmarks) else
                                        "PARTIAL" if counts.get("RELIABLE", 0) else "UNKNOWN")
        return output
