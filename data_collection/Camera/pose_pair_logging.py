"""Independent paired-Pose records and original-frame GT bridge.

All history is append-only or exclusively created. Construction and ephemeral
methods never create directories. Pixels are accepted only by an explicit
snapshot call; no video writer is used anywhere in this module.
"""
from __future__ import annotations

from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

if __package__:
    from .camera_data_logging import _timestamp
    from .yolo_benchmark_logging import append_tables
else:
    from camera_data_logging import _timestamp
    from yolo_benchmark_logging import append_tables


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / "data/Camera/cameraActivityDataCollection/pose_accuracy/full_heavy_crop_reliability"
SCHEMA_VERSION = "pose_pair_frames_v1"
MODEL_KEYS = ("full", "heavy")
VARIANT_NAMES = {key: key + "_crop_reliability" for key in MODEL_KEYS}
JSON_FIELDS = ["shared_crop", "execution_order", "disagreement", "config"]
SCALAR_FIELDS = ["session_id", "frame_id", "timestamp_utc", "camera_status", "frame_width", "frame_height",
                 "comparison_eligible", "source_frame_sha256", "roi_sha256", "shared_preprocess_ms", "crop_ms",
                 "pair_processing_ms", "processing_fps", "frame_age_ms", "error"]
BRANCH_FIELDS = ["model_name", "inference_ms", "processing_ms", "complete_ms", "error", "raw_json", "filtered_json", "extra_json"]
FRAME_FIELDS = ["schema_version"] + SCALAR_FIELDS + [name + "_json" for name in JSON_FIELDS] + [
    key + "_" + field for key in MODEL_KEYS for field in BRANCH_FIELDS] + ["extra_json"]
SNAPSHOT_FIELDS = ["schema_version", "snapshot_id", "session_id", "frame_id", "timestamp_utc", "saved_at_utc",
                   "trigger", "reason_json", "original_path", "comparison_path", "metadata_path",
                   "original_sha256", "comparison_sha256", "source_frame_sha256", "roi_sha256"]


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _integer(value, name, *, minimum=0, optional=False):
    if value is None and optional:
        return None
    if isinstance(value, bool):
        raise ValueError(name + " must be an integer")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(name + " must be an integer") from error
    if not math.isfinite(number) or int(number) != number or number < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))
    return int(number)


def _validate_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(frame))
    if not isinstance(result.get("session_id"), str) or not result["session_id"].strip():
        raise ValueError("session_id is required")
    _, result["timestamp_utc"] = _timestamp(result.get("timestamp_utc"))
    result["frame_id"] = _integer(result.get("frame_id"), "frame_id", optional=True)
    connected = result.get("camera_status") == "CONNECTED"
    if connected and result["frame_id"] is None:
        raise ValueError("Connected image requires frame_id")
    for name in ("frame_width", "frame_height"):
        result[name] = _integer(result.get(name), name, minimum=1 if connected else 0, optional=not connected)
    if "comparison_eligible" in result and not isinstance(result["comparison_eligible"], bool):
        raise ValueError("comparison_eligible must be a boolean")
    if not isinstance(result.get("branches", {}), dict):
        raise ValueError("branches must be a dictionary")
    if any(key not in MODEL_KEYS for key in result.get("branches", {})):
        raise ValueError("Paired experiment permits only Full and Heavy")
    for branch in result.get("branches", {}).values():
        if not isinstance(branch, dict):
            raise ValueError("Each model branch must be a dictionary")
        for output in ("raw", "filtered"):
            if output in branch and not isinstance(branch[output], dict):
                raise ValueError("Raw and filtered observations must be dictionaries")
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def to_gt_frame(frame: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt paired output to existing original-image annotation/evaluation.

    Filtered observations retain raw x/y and model_x/y/z; therefore the existing
    evaluator can measure raw versus accepted policy without losing predictions.
    The full pair is retained separately for provenance and audit.
    """
    source = _validate_frame(frame)
    variants = {}
    for key in MODEL_KEYS:
        branch = source.get("branches", {}).get(key, {})
        observation = deepcopy(branch.get("filtered") or {
            "status": "NOT_RUN", "model_name": branch.get("model_name", key), "landmarks": [],
            "config": {}, "error": branch.get("error", "missing_branch")})
        variants[VARIANT_NAMES[key]] = observation
    configuration = deepcopy(source.get("config") or {})
    configuration["expected_variants"] = list(VARIANT_NAMES.values())
    configuration["paired_experiment"] = SCHEMA_VERSION
    configuration["comparison_eligible"] = source.get("comparison_eligible", False)
    return {
        "schema_version": "pose_accuracy_frames_v1", "session_id": source["session_id"],
        "frame_id": source["frame_id"], "timestamp_utc": source["timestamp_utc"],
        "camera_status": source.get("camera_status"), "frame_width": source["frame_width"],
        "frame_height": source["frame_height"], "processing_fps": source.get("processing_fps"),
        "frame_age_ms": source.get("frame_age_ms"), "processing_ms": source.get("pair_processing_ms"),
        "variants_json": variants, "config_json": configuration,
        "pair_frame": source, "error": source.get("error", ""),
    }


def _row(frame):
    row = {name: frame.get(name) for name in SCALAR_FIELDS}
    row["schema_version"] = SCHEMA_VERSION
    for name in JSON_FIELDS:
        row[name + "_json"] = deepcopy(frame.get(name))
    for key in MODEL_KEYS:
        branch = frame.get("branches", {}).get(key, {})
        raw, filtered = deepcopy(branch.get("raw")), deepcopy(branch.get("filtered"))
        model_name = branch.get("model_name") or (raw or {}).get("model_name") or (filtered or {}).get("model_name")
        for name in ("inference_ms", "processing_ms", "complete_ms", "error"):
            row[key + "_" + name] = branch.get(name)
        row[key + "_model_name"] = model_name
        row[key + "_raw_json"], row[key + "_filtered_json"] = raw, filtered
        row[key + "_extra_json"] = {name: deepcopy(value) for name, value in branch.items()
                                      if name not in ("raw", "filtered", "model_name", "inference_ms", "processing_ms", "complete_ms", "error")}
    known = set(SCALAR_FIELDS + JSON_FIELDS + ["branches", "schema_version"])
    row["extra_json"] = {name: deepcopy(value) for name, value in frame.items() if name not in known}
    return row


def _read_json(value, default=None):
    return json.loads(value) if value not in (None, "") else default


def read_pair_frames(path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FRAME_FIELDS:
            raise ValueError("Incompatible paired-Pose CSV header: " + path.name)
        result = []
        for row in reader:
            if row["schema_version"] != SCHEMA_VERSION:
                raise ValueError("Unsupported paired-Pose schema")
            frame = _read_json(row["extra_json"], {})
            for name in SCALAR_FIELDS:
                value = row[name]
                if name in ("frame_id", "frame_width", "frame_height"):
                    value = _integer(value, name, optional=True) if value else None
                elif name == "comparison_eligible":
                    if value not in ("", "0", "1"):
                        raise ValueError("Invalid paired comparison_eligible value")
                    value = value == "1"
                elif name.endswith("_ms") or name == "processing_fps":
                    value = float(value) if value else None
                frame[name] = value
            for name in JSON_FIELDS:
                frame[name] = _read_json(row[name + "_json"])
            frame["branches"] = {}
            for key in MODEL_KEYS:
                branch = _read_json(row[key + "_extra_json"], {})
                branch["model_name"] = row[key + "_model_name"] or None
                for name in ("inference_ms", "processing_ms", "complete_ms"):
                    branch[name] = float(row[key + "_" + name]) if row[key + "_" + name] else None
                branch["error"] = row[key + "_error"] or ""
                branch["raw"] = _read_json(row[key + "_raw_json"])
                branch["filtered"] = _read_json(row[key + "_filtered_json"])
                if branch["raw"] is not None or branch["filtered"] is not None or branch["model_name"]:
                    frame["branches"][key] = branch
            result.append(_validate_frame(frame))
        return result


class PairLogger:
    def __init__(self, directory=DEFAULT_DIRECTORY, recording_mode="development"):
        if recording_mode not in ("development", "ephemeral"):
            raise ValueError("Paired experiment mode must be development or ephemeral")
        self.directory, self.recording_mode = Path(directory), recording_mode
        self.latest_frame = None

    def write_frame(self, frame):
        normalized = _validate_frame(frame)
        self.latest_frame = deepcopy(normalized)
        if self.recording_mode == "ephemeral":
            return None
        path = self.directory / ("pose_pair_frames_v1_" + normalized["timestamp_utc"][:10] + ".csv")
        append_tables(self.directory, [(path, FRAME_FIELDS, [_row(normalized)])])
        return path

    def write_snapshot(self, original, comparison, frame, *, trigger, reason):
        if self.recording_mode == "ephemeral":
            return {}
        source = _validate_frame(frame)
        if source.get("camera_status") != "CONNECTED":
            raise ValueError("A snapshot requires a connected source frame")
        if not isinstance(trigger, str) or not trigger:
            raise ValueError("A snapshot trigger is required")
        import cv2
        import numpy as np
        pixels = np.asarray(original)
        if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape != (source["frame_height"], source["frame_width"], 3):
            raise ValueError("Snapshot original dimensions must match its source frame")
        raw_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        if source.get("source_frame_sha256") and source["source_frame_sha256"] != raw_hash:
            raise ValueError("Snapshot pixels do not match source_frame_sha256")
        source["source_frame_sha256"] = raw_hash
        ok, original_bytes = cv2.imencode(".png", pixels)
        comparison_pixels = np.asarray(comparison)
        if comparison_pixels.dtype != np.uint8 or comparison_pixels.ndim != 3 or comparison_pixels.shape[2] != 3:
            raise ValueError("Comparison must be a uint8 BGR image")
        comparison_ok, comparison_bytes = cv2.imencode(".png", comparison_pixels)
        if not ok or not comparison_ok:
            raise RuntimeError("Paired snapshot PNG encoding failed")
        identifier = uuid4().hex[:12]
        directory = self.directory / "selected_frames"
        paths = {"original": directory / ("pair_" + identifier + "_original.png"),
                 "comparison": directory / ("pair_" + identifier + "_comparison.png"),
                 "metadata": directory / ("pair_" + identifier + ".json")}
        metadata = to_gt_frame(source)
        metadata.update(image_path=paths["original"].name,
                        image_sha256=hashlib.sha256(original_bytes.tobytes()).hexdigest(),
                        comparison_image_path=paths["comparison"].name,
                        comparison_sha256=hashlib.sha256(comparison_bytes.tobytes()).hexdigest(),
                        source="explicit_paired_benchmark_original_frame_not_ai_edited",
                        snapshot_trigger=trigger, snapshot_reason=deepcopy(reason))
        payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2)
        record = {"schema_version": "pose_pair_snapshots_v1", "snapshot_id": identifier,
                  "session_id": source["session_id"], "frame_id": source["frame_id"],
                  "timestamp_utc": source["timestamp_utc"], "saved_at_utc": _now(),
                  "trigger": trigger, "reason_json": deepcopy(reason),
                  "original_path": str(paths["original"].relative_to(self.directory)),
                  "comparison_path": str(paths["comparison"].relative_to(self.directory)),
                  "metadata_path": str(paths["metadata"].relative_to(self.directory)),
                  "original_sha256": metadata["image_sha256"], "comparison_sha256": metadata["comparison_sha256"],
                  "source_frame_sha256": raw_hash, "roi_sha256": source.get("roi_sha256", "")}
        manifest = self.directory / ("pose_pair_snapshots_v1_" + source["timestamp_utc"][:10] + ".csv")
        # Preflight a historical manifest before saving pixels. append_tables
        # repeats this check under its shared writer lock to protect races.
        if manifest.exists() and manifest.stat().st_size:
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                if next(csv.reader(stream), None) != SNAPSHOT_FIELDS:
                    raise ValueError("Incompatible paired snapshot header; no image saved")
        directory.mkdir(parents=True, exist_ok=True)
        for name, data in (("original", original_bytes.tobytes()), ("comparison", comparison_bytes.tobytes())):
            with paths[name].open("xb") as stream:
                stream.write(data)
        with paths["metadata"].open("x", encoding="utf-8") as stream:
            stream.write(payload)
        append_tables(self.directory, [(manifest, SNAPSHOT_FIELDS, [record])])
        return {**paths, "records": manifest}

    def write_report(self, summary, text):
        if self.recording_mode == "ephemeral":
            return {}
        if not isinstance(text, str):
            raise ValueError("Report text must be a string")
        now = _now()
        payload = json.dumps({"schema_version": "pose_pair_report_v1", "generated_at_utc": now,
                              "summary": deepcopy(summary)}, ensure_ascii=False, allow_nan=False, indent=2)
        stem = "pose_pair_report_" + now[:10] + "_" + uuid4().hex[:10]
        paths = {"json": self.directory / (stem + ".json"), "markdown": self.directory / (stem + ".md")}
        self.directory.mkdir(parents=True, exist_ok=True)
        with paths["json"].open("x", encoding="utf-8") as stream:
            stream.write(payload)
        with paths["markdown"].open("x", encoding="utf-8") as stream:
            stream.write(text)
        return paths
