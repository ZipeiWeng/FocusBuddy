"""One append-only Phase 3 CSV: full-frame and hand-crop evidence stay distinct.

No pixels, media writers, cameras or AI clients are accepted here. Raw native
crop boxes and separately mapped source-frame boxes are both retained. These
are detection outputs, not independently counted objects or activity labels.
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any, Mapping

if __package__:
    from .ai_pose_paths import local_path
    from .camera_observation_logging import (
        CameraObservationLogger, OBSERVATION_FIELDS, META_FIELDS, MOTION_FIELDS,
        MODES, _identity, _assert_linked, _yolo, _pose,
    )
    from .yolo_benchmark_logging import append_tables
else:
    from ai_pose_paths import local_path
    from camera_observation_logging import (
        CameraObservationLogger, OBSERVATION_FIELDS, META_FIELDS, MOTION_FIELDS,
        MODES, _identity, _assert_linked, _yolo, _pose,
    )
    from yolo_benchmark_logging import append_tables


SCHEMA_VERSION = "camera_observations_v4"
HAND_ROI_FIELDS = [
    "hand_roi_status", "hand_roi_fallback_reason", "hand_roi_count",
    "hand_roi_detection_count", "hand_roi_additional_inference_ms",
    "hand_roi_processing_ms", "hand_roi_json", "hand_roi_comparison_json",
]
FIELDS = list(OBSERVATION_FIELDS) + HAND_ROI_FIELDS
_DETAIL_FIELDS = (
    "capture_config_json", "yolo_config_json", "pose_config_json", "motion_config_json",
    "yolo_detections_json", "pose_landmarks_json", "hand_roi_json",
)


def _boxes(detections, identity, *, source, model_name, coordinate_space, roi_id=None,
           allow_invalid_box=False):
    """Copy model evidence and attach log provenance without relabeling objects."""
    if detections is None:
        return None
    result = []
    for index, item in enumerate(detections):
        if not isinstance(item, Mapping):
            raise ValueError("Each detection must be an object")
        _assert_linked(item, identity)
        box = item.get("bbox_xyxy")
        if box is None:
            box = [item.get("bbox_" + axis) for axis in ("x1", "y1", "x2", "y2")]
        if (not isinstance(box, (list, tuple)) or len(box) != 4) and not allow_invalid_box:
            raise ValueError("Detection bbox must contain four xyxy coordinates")
        copied = deepcopy(item)
        # A native inference helper may call every model input "full_frame";
        # preserve that label separately while recording the actual log source.
        if copied.get("detection_stage") not in (None, source):
            copied["raw_detection_stage"] = copied["detection_stage"]
        if copied.get("schema_version") not in (None, SCHEMA_VERSION):
            copied["raw_schema_version"] = copied["schema_version"]
        copied.update(identity, source=source, detection_stage=source,
                      coordinate_space=coordinate_space, model_name=model_name)
        copied.setdefault("detection_index", index)
        if roi_id is not None:
            copied["roi_id"] = roi_id
        result.append(copied)
    return result


def _encode_nonfinite_evidence(value):
    """Losslessly tag invalid numeric evidence that JSON cannot natively carry.

    This is used only for explicitly failed ROI mapping, never to pass a bad
    coordinate as a valid point. Exact finite coordinates remain untouched.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return {"raw_nonfinite_number": repr(value)}
    if isinstance(value, Mapping):
        return {key: _encode_nonfinite_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_nonfinite_evidence(item) for item in value]
    return value


def _roi_evidence(hand_roi, identity):
    if not isinstance(hand_roi, Mapping):
        raise ValueError("hand_roi must be a structured observation")
    _assert_linked(hand_roi, identity)
    result = deepcopy(hand_roi)
    if result.get("schema_version") not in (None, SCHEMA_VERSION):
        result["processing_schema_version"] = result["schema_version"]
    rois = result.get("rois", [])
    if not isinstance(rois, list):
        raise ValueError("Hand ROI observations must provide a ROI list")
    seen = set()
    for roi in rois:
        if not isinstance(roi, dict) or roi.get("hand") not in ("left", "right"):
            raise ValueError("Each ROI must identify its anatomical hand")
        _assert_linked(roi, identity)
        identifier = roi.get("roi_id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Each ROI requires a unique nonempty roi_id")
        seen.add(identifier)
        bounds = roi.get("roi_xyxy")
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 4:
            raise ValueError("Each ROI requires source-frame xyxy bounds")
        mapping_failed = roi.get("mapping_status") == "ERROR"
        if mapping_failed:
            raw_before = roi.get("raw_detections")
            roi["raw_detections"] = _encode_nonfinite_evidence(raw_before)
            roi["raw_evidence_encoding"] = "JSON_with_explicit_raw_nonfinite_number_tags"
        _yolo(roi)  # Preserve OK=[] versus not-run/error=None semantics.
        mapped = roi.get("mapped_detections")
        if roi.get("inference_status") == "OK":
            if not isinstance(mapped, list) and not (mapping_failed and mapped is None):
                raise ValueError("Successful ROI requires mapped_detections, including []")
        elif mapped is not None:
            raise ValueError("Failed/skipped ROI must use mapped_detections=None")
        source = roi["hand"] + "_hand_roi"
        roi["raw_detections"] = _boxes(roi.get("raw_detections"), identity,
            source=source, model_name=roi.get("model_name"),
            coordinate_space="roi_pixels", roi_id=identifier, allow_invalid_box=mapping_failed)
        roi["mapped_detections"] = _boxes(mapped, identity,
            source=source, model_name=roi.get("model_name"),
            coordinate_space="source_pixels", roi_id=identifier)
        roi.update(identity, source=source)
    result.update(identity, rois=rois)
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def _minimal_comparison(comparison):
    """Counts and status only: never persist candidate boxes under minimal."""
    if not isinstance(comparison, Mapping):
        return {}
    result = {name: deepcopy(comparison[name]) for name in (
        "status", "eligible", "full_frame_phone_count", "roi_phone_count",
        "roi_only_phone_candidate_count", "full_frame_status",
    ) if name in comparison}
    candidates = comparison.get("roi_only_phone_candidates")
    if isinstance(candidates, list):
        result["roi_only_phone_candidate_count"] = len(candidates)
    # Only scalar summaries cross the minimal persistence boundary.
    return {key: value for key, value in result.items()
            if value is None or isinstance(value, (str, int, float, bool))}


class HandROIObservationLogger:
    """Development retains structured evidence; minimal has no raw history.

    ``latest_sample`` is one in-memory observation for all modes. Construction
    never creates a directory. Ephemeral writes no lock, CSV, image or video.
    Split export remains available in the old logger with Hand ROI disabled.
    """

    def __init__(self, directory: str | Path, recording_mode: str = "development",
                 csv_layout: str = "single") -> None:
        if recording_mode not in MODES:
            raise ValueError("Unknown recording mode")
        if csv_layout != "single":
            raise ValueError("Hand ROI uses one v4 CSV; use --no-hand-roi for legacy split export")
        self.directory = local_path(directory)
        self.recording_mode, self.csv_layout = recording_mode, csv_layout
        # Reuse all v3 raw validation, including optional linked IDs, JSON
        # serializability, unknown states, box shape and raw Pose preservation.
        self._validator = CameraObservationLogger(self.directory, "ephemeral")
        self.latest_sample: dict[str, Any] | None = None

    def write_sample(self, meta: Mapping[str, Any], yolo: Mapping[str, Any],
                     pose: Mapping[str, Any], motion: Mapping[str, Any],
                     hand_roi: Mapping[str, Any]) -> dict[str, Path]:
        identity = _identity(meta)
        identity["schema_version"] = SCHEMA_VERSION
        for linked in (yolo, pose, motion):
            _assert_linked(linked, identity)
        _yolo(yolo)
        _pose(pose)
        self._validator.write_sample(meta, yolo, pose, motion)
        current = deepcopy(self._validator.latest_sample)
        current["meta"].update(identity)
        roi = _roi_evidence(hand_roi, identity)
        full = current["yolo"]
        full["raw_detections"] = _boxes(full["raw_detections"], identity,
            source="full_frame", model_name=full["model_name"], coordinate_space="source_pixels")
        current["hand_roi"] = roi
        json.dumps(current, ensure_ascii=False, allow_nan=False)
        if self.recording_mode == "ephemeral":
            self.latest_sample = current
            return {}
        pose_data, motion_data, metadata = current["pose"], current["motion"], current["meta"]
        row = {name: None for name in FIELDS}
        row.update(identity, **{name: metadata.get(name) for name in META_FIELDS})
        row.update(recording_mode=self.recording_mode, capture_config_json=metadata["capture_config"],
            yolo_model_name=full["model_name"], yolo_inference_status=full["inference_status"],
            yolo_inference_ms=full["inference_ms"],
            yolo_detection_count=None if full["raw_detections"] is None else len(full["raw_detections"]),
            yolo_config_json=full["config"], yolo_error=full["error"],
            yolo_detections_json=full["raw_detections"],
            pose_model_name=pose_data["model_name"], pose_status=pose_data["status"],
            pose_inference_ms=pose_data["inference_ms"], pose_timestamp_ms=pose_data["timestamp_ms"],
            pose_landmark_count=None if pose_data["landmarks"] is None else len(pose_data["landmarks"]),
            pose_config_json=pose_data["config"], pose_error=pose_data["error"],
            pose_landmarks_json=pose_data["landmarks"],
            **{name: motion_data.get(name) for name in MOTION_FIELDS},
            motion_config_json=motion_data["config"], motion_error=motion_data["error"],
            error=metadata.get("error", ""), hand_roi_status=roi.get("status", "NOT_RUN"),
            hand_roi_fallback_reason=roi.get("fallback_reason", ""), hand_roi_count=len(roi["rois"]),
            hand_roi_detection_count=(None if not roi["rois"] or any(r["inference_status"] != "OK" for r in roi["rois"])
                                      else sum(len(r["raw_detections"]) for r in roi["rois"])),
            hand_roi_additional_inference_ms=roi.get("additional_inference_ms"),
            hand_roi_processing_ms=roi.get("total_ms"), hand_roi_json=roi,
            hand_roi_comparison_json=roi.get("comparison", {}))
        timings = [value for value in (full["inference_ms"], pose_data["inference_ms"],
                   roi.get("additional_inference_ms")) if value is not None]
        row["inference_ms"] = meta.get("inference_ms", sum(timings) if timings else None)
        if self.recording_mode == "minimal":
            for name in _DETAIL_FIELDS:
                row[name] = None
            for name in ("yolo_error", "pose_error", "motion_error", "error"):
                row[name] = ""
            row["hand_roi_comparison_json"] = _minimal_comparison(roi.get("comparison", {}))
        json.dumps(row, ensure_ascii=False, allow_nan=False)
        path = self.directory / f"camera_observations_v4_{identity['timestamp_utc'][:10]}.csv"
        append_tables(self.directory, [(path, FIELDS, [row])])
        self.latest_sample = current
        return {"observations": path}
