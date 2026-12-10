"""Structured Camera CSV storage; no camera, model, image, or video I/O.

Raw observations here are framework-returned detections after configured model
postprocessing, not network tensors or pixels. All application processing belongs
to the caller. Existing CSV headers are checked before any sample is appended.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import threading
from typing import Any, Iterable, Mapping
from uuid import uuid4


SCHEMA_VERSION = "camera_v2"
MODES = ("development", "minimal", "ephemeral")
OBSERVATION_FIELDS = [
    "schema_version", "timestamp_utc", "sample_id", "source", "camera_status",
    "sampling_status", "inference_status", "person_detected", "phone_detected",
    "motion_score", "person_motion_score", "frame_width", "frame_height",
    "model_name", "inference_ms", "capture_fps_observed", "detection_count", "interval_seconds", "motion_threshold",
    "confidence_threshold", "iou_threshold", "imgsz", "max_det",
    "postprocess_mode", "detection_stage", "frames_skipped", "ultralytics_version", "error",
]
DETECTION_FIELDS = [
    "schema_version", "timestamp_utc", "sample_id", "detection_index", "class_id",
    "class_name", "confidence", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "model_name", "tracking_id", "detection_stage",
]
ACTIVITY_FIELDS = [
    "schema_version", "timestamp_utc", "sample_id", "activity_type", "motion_state",
    "evidence_source", "confidence_status", "processing_version", "uncertainty_reason",
    "camera_status", "person_detected", "phone_detected", "person_motion_score",
]
SAMPLE_FIELDS = [
    "schema_version", "timestamp_utc", "sample_id", "recording_mode",
    "camera_status", "sampling_status", "inference_status",
    "activity_type", "motion_state", "evidence_source", "confidence_status",
    "processing_version", "uncertainty_reason", "person_detected", "phone_detected",
    "person_motion_score", "raw_person_detected", "raw_phone_detected", "motion_score",
    "frame_width", "frame_height", "model_name", "inference_ms", "capture_fps_observed",
    "detection_count", "interval_seconds", "motion_threshold", "confidence_threshold",
    "iou_threshold", "imgsz", "max_det", "postprocess_mode", "detection_stage",
    "frames_skipped", "ultralytics_version", "error", "detections_json",
]

_WRITE_LOCK = threading.RLock()


def _timestamp(value: Any) -> tuple[datetime, str]:
    if isinstance(value, datetime):
        stamp = value
    elif isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as error:
            raise ValueError("timestamp_utc must be an ISO timestamp with a timezone") from error
    else:
        raise ValueError("timestamp_utc must be an ISO timestamp or datetime with a timezone")
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("timestamp_utc must include a timezone")
    utc = stamp.astimezone(timezone.utc)
    return utc, utc.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def _row_text(fields: list[str], rows: Iterable[Mapping[str, Any]], header: bool) -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    if header:
        writer.writeheader()
    for row in rows:
        writer.writerow({field: _cell(row.get(field)) for field in fields})
    return stream.getvalue()


@contextmanager
def _directory_lock(directory: Path):
    """Serialize this module's writers across threads and local processes."""
    with _WRITE_LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".camera_logging.lock").open("a+b") as lock:
            if lock.seek(0, os.SEEK_END) == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                lock.seek(0)
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class CameraDataLogger:
    """Append one sample per row to one UTC-dated CSV.

    ``latest_sample`` contains only the current sample for in-memory consumers.
    No filesystem operation is performed by construction or ephemeral writes.
    Development embeds every returned detection in ``detections_json``. Minimal
    uses the same header but retains only activity and basic sample status.
    """

    def __init__(self, data_dir: str | Path, mode: str = "development") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {', '.join(MODES)}")
        self.data_dir = Path(data_dir)
        self.mode = mode
        self.latest_sample: dict[str, Any] | None = None

    @staticmethod
    def new_sample_id() -> str:
        return uuid4().hex

    @staticmethod
    def _linked_row(data: Mapping[str, Any], fields: list[str], sample_id: str,
                    stamp: datetime, timestamp_utc: str) -> dict[str, Any]:
        if "sample_id" in data and data["sample_id"] != sample_id:
            raise ValueError("Conflicting sample_id in linked Camera row")
        if "timestamp_utc" in data and _timestamp(data["timestamp_utc"])[0] != stamp:
            raise ValueError("Conflicting timestamp_utc in linked Camera row")
        if data.get("schema_version") not in (None, "", SCHEMA_VERSION):
            raise ValueError("Unsupported Camera row schema_version")
        row = {field: data.get(field) for field in fields}
        row.update(schema_version=SCHEMA_VERSION, sample_id=sample_id, timestamp_utc=timestamp_utc)
        return row

    def write_sample(self, observation: Mapping[str, Any],
                     detections: Iterable[Mapping[str, Any]],
                     activity: Mapping[str, Any]) -> dict[str, Path]:
        sample_id = observation.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or any(
                ord(char) < 32 for char in sample_id):
            raise ValueError("sample_id must be a nonempty identifier")
        stamp, timestamp_utc = _timestamp(observation.get("timestamp_utc"))
        obs = self._linked_row(observation, OBSERVATION_FIELDS, sample_id, stamp, timestamp_utc)
        activity_row = self._linked_row(activity, ACTIVITY_FIELDS, sample_id, stamp, timestamp_utc)
        detection_rows = []
        for index, detection in enumerate(detections):
            row = self._linked_row(detection, DETECTION_FIELDS, sample_id, stamp, timestamp_utc)
            if row["detection_index"] is None:
                row["detection_index"] = index
            if row["model_name"] is None:
                row["model_name"] = obs["model_name"]
            if row["detection_stage"] is None:
                row["detection_stage"] = obs["detection_stage"]
            detection_rows.append(row)

        current = {"observation": obs, "detections": detection_rows, "activity": activity_row}
        if self.mode == "ephemeral":
            self.latest_sample = deepcopy(current)
            return {}

        combined = {field: None for field in SAMPLE_FIELDS}
        combined.update(activity_row)
        combined.update(recording_mode=self.mode, sampling_status=obs["sampling_status"],
                        inference_status=obs["inference_status"])
        if self.mode == "development":
            # The normal person/phone columns belong to the processed activity;
            # keep the model-observation flags separate, including when activity
            # processing failed after the detections were successfully obtained.
            for field, value in obs.items():
                if field in ("person_detected", "phone_detected"):
                    combined["raw_" + field] = value
                else:
                    combined[field] = value
            # [] means a known zero-detection result. An empty cell means the
            # model output was unavailable; it must not be read as zero boxes.
            if detection_rows or obs["detection_count"] is not None:
                combined["detections_json"] = detection_rows

        path = self.data_dir / f"camera_samples_{timestamp_utc[:10]}.csv"

        with _directory_lock(self.data_dir):
            header = not path.exists() or path.stat().st_size == 0
            if not header:
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    actual = next(csv.reader(stream), None)
                if actual != SAMPLE_FIELDS:
                    raise ValueError(f"Incompatible Camera CSV header: {path.name}; file was not changed")
            payload = _row_text(SAMPLE_FIELDS, [combined], header)
            with path.open("a", encoding="utf-8", newline="") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())

        self.latest_sample = deepcopy(current)
        return {"samples": path}
