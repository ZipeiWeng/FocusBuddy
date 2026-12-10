"""Strict matched-input Full/Heavy Pose experiment; no camera or disk I/O.

One person region is prepared once per source frame. Both model inputs own
identical copies of those pixels, use IMAGE inference, and are mapped with the
same transform. Reliability parameters are identical but their histories are
independent; model-specific failure cannot contaminate the other history.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from numbers import Integral
import time
from typing import Any

if __package__:
    from .pose_input import prepare_pose_input, map_pose_to_frame
    from .pose_reliability import PoseReliabilityEvaluator
else:
    from pose_input import prepare_pose_input, map_pose_to_frame
    from pose_reliability import PoseReliabilityEvaluator


MODEL_KEYS = ("full", "heavy")
_POSE_CONTROL_KEYS = (
    "running_mode", "delegate", "num_poses", "min_pose_detection_confidence",
    "min_pose_presence_confidence", "min_tracking_confidence",
    "min_landmark_visibility", "min_landmark_presence", "output_segmentation_masks",
)


def _error_text(error: Exception) -> str:
    return (type(error).__name__ + ": " + str(error)).replace("\n", " ")[:300]


def _iou(first, second) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    overlap = max(0., right - left) * max(0., bottom - top)
    union = ((first[2] - first[0]) * (first[3] - first[1]) +
             (second[2] - second[0]) * (second[3] - second[1]) - overlap)
    return overlap / union if union > 0 else 0.


class PairedPoseProcessor:
    """One shared dynamic person crop, two independent matched model branches.

    ``comparison_eligible`` describes input eligibility, not model success or
    accuracy. A valid padded person ROI may cover the complete image; its exact
    extent and ``expanded_box_covers_full_frame`` reason remain explicit. Other
    crop fallbacks skip BOTH models rather than mixing full-frame observations
    into a crop experiment. ``both_pose_ok`` separately describes model status.
    """

    def __init__(self, observers: dict[str, Any], *, reliability_config=None,
                 crop_padding: float = .35, person_confidence: float = .5):
        if set(observers) != set(MODEL_KEYS):
            raise ValueError("Exactly full and heavy observers are required")
        if observers["full"] is observers["heavy"]:
            raise ValueError("Full and Heavy need distinct model instances")
        for name, value in (("crop_padding", crop_padding), ("person_confidence", person_confidence)):
            if (isinstance(value, bool) or not math.isfinite(value) or value < 0 or
                    (name == "person_confidence" and value > 1)):
                raise ValueError(name + " is outside its finite range")
        self.observers = dict(observers)
        controls = {}
        for key, observer in self.observers.items():
            configuration = dict(getattr(observer, "config", {}) or {})
            configuration.setdefault("running_mode", getattr(observer, "running_mode", None))
            if configuration["running_mode"] != "IMAGE":
                raise ValueError("Both Pose models must use stateless IMAGE mode")
            controls[key] = {name: deepcopy(configuration.get(name)) for name in _POSE_CONTROL_KEYS}
        if controls["full"] != controls["heavy"]:
            raise ValueError("Full and Heavy inference controls must be identical")
        asset_hashes = [str(getattr(observers[key], "config", {}).get("model_asset_sha256", ""))
                        for key in MODEL_KEYS]
        if all(asset_hashes) and asset_hashes[0] == asset_hashes[1]:
            raise ValueError("Full and Heavy must not load the same model asset")
        self.pose_controls = controls["full"]
        settings = dict(reliability_config or {})
        settings.setdefault("min_visibility", self.pose_controls["min_landmark_visibility"]
                            if self.pose_controls["min_landmark_visibility"] is not None else .5)
        settings.setdefault("min_presence", self.pose_controls["min_landmark_presence"]
                            if self.pose_controls["min_landmark_presence"] is not None else .5)
        self.evaluators = {key: PoseReliabilityEvaluator(**deepcopy(settings)) for key in MODEL_KEYS}
        self.reliability_config = deepcopy(self.evaluators["full"].config)
        if self.reliability_config != self.evaluators["heavy"].config:
            raise ValueError("Reliability rules must be identical")
        self.crop_padding, self.person_confidence = float(crop_padding), float(person_confidence)
        self._processed = 0
        self.reset("INITIAL")

    def reset(self, reason: str = "CAMERA_DISCONNECTED") -> None:
        for evaluator in self.evaluators.values():
            evaluator.reset(reason)
        self._previous_person_box = self._previous_size = self._previous_timestamp = None
        self._reset_reason = str(reason)

    def _placeholder(self, key, timestamp_ms, reason, *, status="NOT_RUN"):
        return {"status": status, "model_name": str(getattr(self.observers[key], "model_name", key)),
                "timestamp_ms": int(timestamp_ms), "requested_timestamp_ms": int(timestamp_ms),
                "timestamp_adjusted": False, "pose_count": 0, "landmarks": [],
                "inference_ms": None, "config": deepcopy(getattr(self.observers[key], "config", {})),
                "error": reason}

    def process(self, frame, *, yolo, timestamp_seconds, timestamp_ms, frame_id) -> dict[str, Any]:
        if isinstance(frame_id, bool) or not isinstance(frame_id, Integral) or frame_id < 0:
            raise ValueError("frame_id must be a nonnegative integer")
        if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, Integral) or timestamp_ms < 0:
            raise ValueError("timestamp_ms must be a nonnegative integer")
        if isinstance(timestamp_seconds, bool) or not math.isfinite(timestamp_seconds):
            raise ValueError("timestamp_seconds must be finite")
        started = time.perf_counter()
        # Own the source before any injected/native model can mutate its input.
        original = frame.copy()
        source_hash = hashlib.sha256(original.tobytes()).hexdigest()
        pixels, transform = prepare_pose_input(original, yolo, mode="person_crop",
                                               padding=self.crop_padding,
                                               min_person_confidence=self.person_confidence)
        crop_ms = round((time.perf_counter() - started) * 1000, 4)
        roi_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        eligible = (transform["actual_mode"] == "person_crop" or
                    transform["fallback_reason"] == "expanded_box_covers_full_frame")
        size = (original.shape[1], original.shape[0])
        current_box = transform.get("person_box_xyxy")
        if not eligible:
            self.reset("SHARED_PERSON_ROI_UNAVAILABLE:" + str(transform.get("fallback_reason", "unknown")))
        elif self._previous_size is not None and self._previous_size != size:
            self.reset("FRAME_SIZE_CHANGED")
        elif self._previous_timestamp is not None and timestamp_seconds <= self._previous_timestamp:
            self.reset("NON_MONOTONIC_TIMESTAMP")
        elif (self._previous_timestamp is not None and
              timestamp_seconds - self._previous_timestamp > self.reliability_config["max_gap_seconds"]):
            self.reset("GAP")
        elif self._previous_person_box is not None and current_box is not None and _iou(self._previous_person_box, current_box) < .2:
            # This is a reset guard, not an object identity tracker.
            self.reset("PERSON_REGION_CHANGED")
        reset_reason = self._reset_reason
        controls = {"version": "pose_pair_core_v1", "pose_controls": deepcopy(self.pose_controls),
                    "reliability_controls": deepcopy(self.reliability_config),
                    "crop_padding": self.crop_padding, "person_confidence": self.person_confidence,
                    "mapping": transform["mapping"], "reset_reason": reset_reason,
                    "order_policy": "alternate_full_heavy_per_input_frame",
                    "pose_mode": "IMAGE", "smoothing_enabled": False}
        # A reset is runtime history metadata, not a changed experimental rule.
        parameter_controls = {key: value for key, value in controls.items() if key != "reset_reason"}
        controls_hash = hashlib.sha256(json.dumps(parameter_controls, sort_keys=True).encode("utf-8")).hexdigest()
        shared = {"source_frame_id": int(frame_id), "source_frame_sha256": source_hash,
                  "roi_sha256": roi_hash, "roi_xyxy": list(transform["roi_xyxy"]),
                  "input_size": list(transform["input_size"]), "source_size": list(size),
                  "controls_sha256": controls_hash}
        order = list(MODEL_KEYS if self._processed % 2 == 0 else reversed(MODEL_KEYS))
        shared_processing_ms = round((time.perf_counter() - started) * 1000, 4)
        self._processed += 1
        branches = {}
        for key in order:
            branch_started = time.perf_counter()
            if not eligible:
                raw = self._placeholder(key, timestamp_ms, "shared_person_roi_unavailable:" + transform["fallback_reason"])
            else:
                try:
                    raw = deepcopy(self.observers[key].observe(pixels.copy(), int(timestamp_ms)))
                    if raw.get("timestamp_ms") not in (None, int(timestamp_ms)):
                        raise ValueError("Pose model returned a timestamp for a different source frame")
                    raw = map_pose_to_frame(raw, transform)
                except Exception as error:
                    raw = self._placeholder(key, timestamp_ms, _error_text(error), status="ERROR")
            raw.setdefault("config", {})["shared_input"] = deepcopy(shared)
            raw["config"]["pair_controls"] = deepcopy(controls)
            try:
                filtered = self.evaluators[key].evaluate(raw, timestamp_seconds=timestamp_seconds, frame_size=size)
            except Exception as error:
                self.evaluators[key].reset("RELIABILITY_ERROR")
                filtered = deepcopy(raw)
                filtered["reliability_status"] = "UNKNOWN"
                filtered.setdefault("config", {})["reliability_error"] = _error_text(error)
                for point in filtered.get("landmarks") or ():
                    point.update(reliable=False, reliability_status="UNKNOWN",
                                 reliability_reasons=["reliability_processing_failed"], analysis_x=None, analysis_y=None)
            branch_ms = round((time.perf_counter() - branch_started) * 1000, 4)
            branches[key] = {"raw": raw, "filtered": filtered,
                             "inference_ms": raw.get("inference_ms"), "processing_ms": branch_ms,
                             "error": raw.get("error", "") or filtered.get("config", {}).get("reliability_error", "")}
        if eligible:
            self._previous_size, self._previous_person_box = size, deepcopy(current_box)
            self._previous_timestamp = float(timestamp_seconds)
            self._reset_reason = ""
        return {"shared_crop": deepcopy(transform), "crop_ms": crop_ms,
                "shared_processing_ms": shared_processing_ms,
                "source_frame_sha256": source_hash, "roi_sha256": roi_hash,
                "execution_order": order, "branches": {key: branches[key] for key in MODEL_KEYS},
                "comparison_eligible": eligible,
                "both_pose_ok": all(branches[key]["raw"].get("status") == "OK" for key in MODEL_KEYS),
                "controls": controls, "processing_ms": round((time.perf_counter() - started) * 1000, 4)}

    def close(self) -> None:
        for observer in self.observers.values():
            observer.close()
