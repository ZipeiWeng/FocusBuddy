"""Append-only live YOLO records; no camera/model/media I/O in this module.

Frame-level wide results are authoritative. The long table expands returned
boxes and is never a replacement for zero-detection/error frame records.
"""
from __future__ import annotations

from copy import deepcopy
import csv
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__:
    from .camera_data_logging import _directory_lock, _row_text, _timestamp
else:
    from camera_data_logging import _directory_lock, _row_text, _timestamp


SCHEMA_VERSION = "yolo_live_v1"
MODEL_KEYS = ("n", "s", "m")
MODES = ("development", "minimal", "ephemeral")
FRAME_FIELDS = [
    "schema_version", "session_id", "frame_id", "timestamp_utc", "camera_status",
    "frame_width", "frame_height", "overall_fps", "inference_total_ms",
    "confidence_threshold", "iou_threshold", "imgsz", "max_det", "device",
    "source_frame_sha256", "frame_config_json", "recording_mode", "error",
]
OUTPUT_FIELDS = ["model_name", "raw_detections", "inference_ms", "inference_status", "error", "config_json"]
WIDE_FIELDS = FRAME_FIELDS + [f"{key}_{field}" for key in MODEL_KEYS for field in OUTPUT_FIELDS]
LONG_FIELDS = [
    "schema_version", "session_id", "frame_id", "timestamp_utc", "model_key",
    "model_name", "detection_index", "class_id", "class_name", "confidence",
    "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2", "bbox_xyxy", "tracking_id",
    "detection_stage", "confidence_threshold", "iou_threshold", "imgsz", "max_det",
]
SINGLE_FIELDS = FRAME_FIELDS + [field for field in OUTPUT_FIELDS if field not in FRAME_FIELDS]


def append_tables(directory: str | Path,
                  tables: Iterable[tuple[Path, list[str], Iterable[Mapping[str, Any]]]]) -> None:
    """Check all headers before append, serialize local writers, never replace.

    File-system failure can interrupt a multi-file append. Frame IDs permit
    completeness checks; this is not a database transaction.
    """
    directory = Path(directory)
    with _directory_lock(directory):
        pending = []
        for path, fields, rows in tables:
            path = Path(path)
            header = not path.exists() or path.stat().st_size == 0
            if not header:
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    if next(csv.reader(stream), None) != fields:
                        raise ValueError(f"Incompatible YOLO CSV header: {path.name}; no rows appended")
            pending.append((path, _row_text(fields, rows, header)))
        for path, payload in pending:
            if not payload:
                continue
            with path.open("a", encoding="utf-8", newline="") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())


def _config_value(config: Mapping[str, Any], name: str) -> Any:
    aliases = {"confidence_threshold": "conf", "iou_threshold": "iou"}
    value = config.get(name)
    return value if value is not None else config.get(aliases.get(name, name))


def _frame(metadata: Mapping[str, Any], recording_mode: str) -> dict[str, Any]:
    session_id = metadata.get("session_id")
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required")
    frame_id = metadata.get("frame_id")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("frame_id must be a nonnegative integer within its session")
    _, timestamp = _timestamp(metadata.get("timestamp_utc"))
    row = {field: metadata.get(field) for field in FRAME_FIELDS}
    config = metadata.get("config") or {}
    for field in ("confidence_threshold", "iou_threshold", "imgsz", "max_det", "device"):
        if row[field] is None:
            row[field] = _config_value(config, field)
    row.update(schema_version=SCHEMA_VERSION, session_id=session_id, frame_config_json=deepcopy(config),
               frame_id=frame_id, timestamp_utc=timestamp, recording_mode=recording_mode)
    return row


def _output(output: Mapping[str, Any]) -> dict[str, Any]:
    model_name = output.get("model_name")
    if not isinstance(model_name, str) or not model_name:
        raise ValueError("Every model output needs its model_name")
    status = output.get("inference_status", output.get("status", "NOT_RUN"))
    detections = output.get("raw_detections")
    if status == "OK" and not isinstance(detections, list):
        raise ValueError("An OK inference must provide a detection list, including [] for zero boxes")
    if status != "OK" and detections is not None:
        raise ValueError("Failed/not-run inference must use raw_detections=None, not an empty list")
    if detections is not None:
        # Validate serializability without changing labels, coordinates or scores.
        json.dumps(detections, ensure_ascii=False, allow_nan=False)
    return {
        "model_name": model_name, "raw_detections": deepcopy(detections),
        "inference_ms": output.get("inference_ms"), "inference_status": status,
        "error": output.get("error", ""), "config_json": deepcopy(output.get("config") or {}),
    }


class BenchmarkDataLogger:
    """Development writes wide+long; minimal wide only; ephemeral keeps RAM only."""

    def __init__(self, directory: str | Path, recording_mode: str = "development") -> None:
        if recording_mode not in MODES:
            raise ValueError("Unknown recording mode")
        self.directory, self.recording_mode = Path(directory), recording_mode
        self.latest_frame: dict[str, Any] | None = None

    def write_frame(self, frame_meta: Mapping[str, Any],
                    outputs: Mapping[str, Mapping[str, Any]]) -> dict[str, Path]:
        if set(outputs) != set(MODEL_KEYS):
            raise ValueError("Benchmark outputs must contain exactly n, s, and m")
        frame = _frame(frame_meta, self.recording_mode)
        normalized = {key: _output(outputs[key]) for key in MODEL_KEYS}
        wide = dict(frame)
        long_rows = []
        for key, output in normalized.items():
            wide.update({f"{key}_{field}": output[field] for field in OUTPUT_FIELDS})
            config = output["config_json"]
            for index, detection in enumerate(output["raw_detections"] or []):
                box = detection.get("bbox_xyxy")
                if box is None:
                    box = [detection.get("bbox_" + coordinate) for coordinate in ("x1", "y1", "x2", "y2")]
                if len(box) != 4:
                    raise ValueError("bbox_xyxy must contain four coordinates")
                row = {field: frame.get(field) for field in LONG_FIELDS}
                row.update({field: detection.get(field) for field in LONG_FIELDS if field in detection})
                # Identifiers always come from the common frame, not detector data.
                row.update(schema_version=SCHEMA_VERSION, session_id=frame["session_id"],
                           frame_id=frame["frame_id"], timestamp_utc=frame["timestamp_utc"],
                           model_key=key, model_name=output["model_name"],
                           detection_index=detection.get("detection_index", index), bbox_xyxy=box,
                           bbox_x1=box[0], bbox_y1=box[1], bbox_x2=box[2], bbox_y2=box[3])
                for field in ("confidence_threshold", "iou_threshold", "imgsz", "max_det"):
                    value = _config_value(config, field)
                    row[field] = value if value is not None else frame.get(field)
                long_rows.append(row)
        current = {"frame": frame, "outputs": normalized}
        if self.recording_mode == "ephemeral":
            self.latest_frame = deepcopy(current)
            return {}
        day = frame["timestamp_utc"][:10]
        wide_path = self.directory / f"yolo_comparison_{day}.csv"
        paths = {"comparison": wide_path}
        tables = [(wide_path, WIDE_FIELDS, [wide])]
        if self.recording_mode == "development":
            long_path = self.directory / f"yolo_benchmark_detections_{day}.csv"
            paths["detections"] = long_path
            tables.append((long_path, LONG_FIELDS, long_rows))
        append_tables(self.directory, tables)
        self.latest_frame = deepcopy(current)
        return paths

class SingleModelDataLogger:
    """Independent raw-only single-model file; no activity or relevance labels."""

    def __init__(self, directory: str | Path, recording_mode: str = "development") -> None:
        if recording_mode not in MODES:
            raise ValueError("Unknown recording mode")
        self.directory, self.recording_mode = Path(directory), recording_mode
        self.latest_frame: dict[str, Any] | None = None

    def write_frame(self, frame_meta: Mapping[str, Any], output: Mapping[str, Any]) -> dict[str, Path]:
        frame, normalized = _frame(frame_meta, self.recording_mode), _output(output)
        current = {**frame, **normalized}
        current["error"] = normalized["error"] or frame.get("error", "")
        if self.recording_mode == "ephemeral":
            self.latest_frame = deepcopy(current)
            return {}
        path = self.directory / f"camera_yolo_samples_{frame['timestamp_utc'][:10]}.csv"
        append_tables(self.directory, [(path, SINGLE_FIELDS, [current])])
        self.latest_frame = deepcopy(current)
        return {"samples": path}
