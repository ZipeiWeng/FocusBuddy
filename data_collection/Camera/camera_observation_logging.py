"""Append-only Phase 2 visual observations, without pixels or activity labels.

The default single CSV embeds every returned YOLO box and Pose landmark as JSON.
Optional split development tables share session_id + sample_id + timestamp_utc.
The v3 filenames and unchanged header preserve historical Camera CSVs.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any, Mapping

if __package__:
    from .camera_data_logging import _timestamp
    from .yolo_benchmark_logging import append_tables
else:
    from camera_data_logging import _timestamp
    from yolo_benchmark_logging import append_tables


SCHEMA_VERSION = "camera_observations_v3"
MODES = ("development", "minimal", "ephemeral")
CSV_LAYOUTS = ("single", "split")
YOLO_STATUSES = ("OK", "ERROR", "SKIPPED", "NOT_RUN", "UNAVAILABLE", "DISABLED")
POSE_STATUSES = ("OK", "NO_POSE", "ERROR", "UNAVAILABLE", "SKIPPED", "DISABLED", "NOT_RUN")
IDENTITY_FIELDS = ["schema_version", "session_id", "sample_id", "frame_id", "timestamp_utc"]
META_FIELDS = ["camera_status", "frame_width", "frame_height", "actual_fps", "sample_dt_seconds"]
MOTION_FIELDS = [
    "overall_motion_score", "overall_motion_status", "person_motion_score", "person_motion_status",
    "left_wrist_movement", "left_wrist_status", "right_wrist_movement", "right_wrist_status",
    "head_movement", "head_status", "upper_body_movement", "upper_body_status",
    "motion_dt_seconds", "person_dt_seconds", "pose_dt_seconds", "camera_motion_status",
]
OBSERVATION_FIELDS = IDENTITY_FIELDS + META_FIELDS + [
    "recording_mode", "inference_ms", "capture_config_json",
    "yolo_model_name", "yolo_inference_status", "yolo_inference_ms", "yolo_detection_count",
    "yolo_config_json", "yolo_error", "pose_model_name", "pose_status", "pose_inference_ms",
    "pose_timestamp_ms", "pose_landmark_count", "pose_config_json", "pose_error",
] + MOTION_FIELDS + [
    "motion_config_json", "motion_error", "error", "yolo_detections_json", "pose_landmarks_json",
]
DETECTION_FIELDS = IDENTITY_FIELDS + [
    "model_name", "detection_index", "class_id", "class_name", "confidence",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_xyxy", "tracking_id",
    "detection_stage", "inference_ms", "inference_config_json",
]
POSE_FIELDS = IDENTITY_FIELDS + [
    "model_name", "pose_status", "pose_timestamp_ms", "pose_index",
    "landmark_id", "landmark_name", "x", "y", "z", "world_x", "world_y", "world_z", "visibility", "presence",
    "reliable", "missing_reason", "inference_ms", "inference_config_json",
]


def _identity(meta: Mapping[str, Any]) -> dict[str, Any]:
    for key in ("session_id", "sample_id"):
        if not isinstance(meta.get(key), str) or not meta[key].strip():
            raise ValueError(key + " is required")
    frame_id = meta.get("frame_id")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("frame_id must be a nonnegative integer")
    _, stamp = _timestamp(meta.get("timestamp_utc"))
    return {"schema_version": SCHEMA_VERSION, "session_id": meta["session_id"],
            "sample_id": meta["sample_id"], "frame_id": frame_id, "timestamp_utc": stamp}


def _assert_linked(item: Mapping[str, Any], identity: Mapping[str, Any]) -> None:
    for key in ("session_id", "sample_id", "frame_id"):
        if key in item and item[key] != identity[key]:
            raise ValueError("Conflicting " + key + " in linked visual observation")
    if "timestamp_utc" in item and _timestamp(item["timestamp_utc"])[1] != identity["timestamp_utc"]:
        raise ValueError("Conflicting timestamp_utc in linked visual observation")


def _yolo(output: Mapping[str, Any]) -> dict[str, Any]:
    status = output.get("inference_status", "NOT_RUN")
    if status not in YOLO_STATUSES:
        raise ValueError("Invalid YOLO inference_status")
    detections = output.get("raw_detections")
    if status == "OK" and not isinstance(detections, list):
        raise ValueError("YOLO OK requires a list, including [] for successful zero detections")
    if status != "OK" and detections is not None:
        raise ValueError("YOLO skipped or failed results must use raw_detections=None")
    return {"model_name": output.get("model_name"), "inference_status": status,
            "raw_detections": deepcopy(detections), "inference_ms": output.get("inference_ms"),
            "config": deepcopy(output.get("config") or {}), "error": output.get("error", "")}


def _pose(output: Mapping[str, Any]) -> dict[str, Any]:
    status = output.get("status", "NOT_RUN")
    if status not in POSE_STATUSES:
        raise ValueError("Invalid pose status")
    landmarks = output.get("landmarks")
    if status in ("OK", "NO_POSE"):
        if not isinstance(landmarks, list):
            raise ValueError("Pose OK/NO_POSE requires a landmark list")
        if status == "NO_POSE" and landmarks:
            raise ValueError("NO_POSE cannot provide landmarks")
    elif landmarks not in (None, []):
        raise ValueError("Skipped/failed pose cannot reuse previous landmarks")
    else:
        # Blank means unknown/not run, whereas NO_POSE's [] is a measured zero.
        landmarks = None
    return {"status": status, "model_name": output.get("model_name"),
            "timestamp_ms": output.get("timestamp_ms"), "landmarks": deepcopy(landmarks),
            "inference_ms": output.get("inference_ms"), "config": deepcopy(output.get("config") or {}),
            "error": output.get("error", "")}


class CameraObservationLogger:
    """One lossless JSON row by default; optional development splits; ephemeral RAM.

    Construction never creates a directory. No input frame or media writer is
    accepted. Unknown measurements remain None/blank, never fabricated zeros.
    """

    def __init__(self, directory: str | Path, recording_mode: str = "development",
                 csv_layout: str = "single") -> None:
        if recording_mode not in MODES:
            raise ValueError("recording_mode must be development, minimal, or ephemeral")
        if csv_layout not in CSV_LAYOUTS:
            raise ValueError("csv_layout must be single or split")
        if csv_layout == "split" and recording_mode != "development":
            raise ValueError("split CSV layout is only available in development mode")
        self.directory = Path(directory)
        self.recording_mode = recording_mode
        self.csv_layout = csv_layout
        self.latest_sample: dict[str, Any] | None = None

    def write_sample(self, meta: Mapping[str, Any], yolo: Mapping[str, Any],
                     pose: Mapping[str, Any], motion: Mapping[str, Any]) -> dict[str, Path]:
        identity = _identity(meta)
        for linked in (yolo, pose, motion):
            _assert_linked(linked, identity)
        yolo_data, pose_data = _yolo(yolo), _pose(pose)
        motion_data = {field: deepcopy(motion.get(field)) for field in MOTION_FIELDS}
        motion_data.update(config=deepcopy(motion.get("config") or {}), error=motion.get("error", ""))
        meta_data = {**identity, **{field: meta.get(field) for field in META_FIELDS},
                     "capture_config": deepcopy(meta.get("capture_config", meta.get("config")) or {}),
                     "error": meta.get("error", "")}
        meta_data["capture_config"]["csv_layout"] = self.csv_layout
        current = {"meta": meta_data, "yolo": yolo_data, "pose": pose_data, "motion": motion_data}
        # Validate before touching any file, and reject NaN/Inf or accidental
        # ndarray/frame payloads instead of writing an unreadable repr to CSV.
        json.dumps(current, ensure_ascii=False, allow_nan=False)
        observation = {**identity, **{field: meta_data[field] for field in META_FIELDS},
                       "recording_mode": self.recording_mode,
                       "capture_config_json": meta_data["capture_config"],
                       "yolo_model_name": yolo_data["model_name"],
                       "yolo_inference_status": yolo_data["inference_status"],
                       "yolo_inference_ms": yolo_data["inference_ms"],
                       "yolo_detection_count": None if yolo_data["raw_detections"] is None else len(yolo_data["raw_detections"]),
                       "yolo_config_json": yolo_data["config"], "yolo_error": yolo_data["error"],
                       "pose_model_name": pose_data["model_name"], "pose_status": pose_data["status"],
                       "pose_inference_ms": pose_data["inference_ms"], "pose_timestamp_ms": pose_data["timestamp_ms"],
                       "pose_landmark_count": None if pose_data["landmarks"] is None else len(pose_data["landmarks"]),
                       "pose_config_json": pose_data["config"], "pose_error": pose_data["error"],
                       **{field: motion_data[field] for field in MOTION_FIELDS},
                       "motion_config_json": motion_data["config"], "motion_error": motion_data["error"],
                       "error": meta_data["error"], "yolo_detections_json": None,
                       # Keep extended raw input-space coordinates and quality
                       # annotations even when the legacy split export is used.
                       "pose_landmarks_json": pose_data["landmarks"]}
        timings = [value for value in (yolo_data["inference_ms"], pose_data["inference_ms"]) if value is not None]
        observation["inference_ms"] = meta.get("inference_ms", sum(timings) if timings else None)
        detection_rows = []
        for index, detection in enumerate(yolo_data["raw_detections"] or []):
            _assert_linked(detection, identity)
            box = detection.get("bbox_xyxy")
            if box is None:
                box = [detection.get("bbox_" + axis) for axis in ("x1", "y1", "x2", "y2")]
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                raise ValueError("YOLO box must contain four xyxy coordinates")
            row = {field: detection.get(field) for field in DETECTION_FIELDS}
            row.update(identity, model_name=yolo_data["model_name"],
                       detection_index=detection.get("detection_index", index),
                       bbox_x1=box[0], bbox_y1=box[1], bbox_x2=box[2], bbox_y2=box[3], bbox_xyxy=list(box),
                       inference_ms=yolo_data["inference_ms"], inference_config_json=yolo_data["config"])
            detection_rows.append(row)
        pose_rows = []
        for landmark in pose_data["landmarks"] or []:
            _assert_linked(landmark, identity)
            if landmark.get("reliable") and any(landmark.get(axis) is None for axis in ("x", "y", "z")):
                raise ValueError("A reliable landmark requires actual x/y/z coordinates")
            row = {field: landmark.get(field) for field in POSE_FIELDS}
            row.update(identity, model_name=pose_data["model_name"], pose_status=pose_data["status"],
                       pose_timestamp_ms=pose_data["timestamp_ms"], inference_ms=pose_data["inference_ms"],
                       inference_config_json=pose_data["config"])
            pose_rows.append(row)
        json.dumps(observation, ensure_ascii=False, allow_nan=False)
        if self.recording_mode == "ephemeral":
            self.latest_sample = deepcopy(current)
            return {}
        if self.csv_layout == "single":
            observation.update(yolo_detections_json=yolo_data["raw_detections"],
                               pose_landmarks_json=pose_data["landmarks"])
        day = identity["timestamp_utc"][:10]
        observation_path = self.directory / f"camera_observations_v3_{day}.csv"
        tables = [(observation_path, OBSERVATION_FIELDS, [observation])]
        paths = {"observations": observation_path}
        if self.csv_layout == "split":
            detection_path = self.directory / f"camera_detections_v3_{day}.csv"
            pose_path = self.directory / f"camera_pose_v3_{day}.csv"
            paths.update(detections=detection_path, pose=pose_path)
            tables.extend([(detection_path, DETECTION_FIELDS, detection_rows), (pose_path, POSE_FIELDS, pose_rows)])
        append_tables(self.directory, tables)
        self.latest_sample = deepcopy(current)
        return paths
