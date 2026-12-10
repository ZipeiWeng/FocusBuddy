"""Append human phone-presence labels and analyze live YOLO results.

Metrics are frame-level phone presence, not bounding-box AP/mAP. Unlabelled,
conflicting, explicitly uncertain, and failed-inference frames are not negatives.
No image is read, generated, or uploaded by this module.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping
from uuid import uuid4

if __package__:
    from .camera_data_logging import _directory_lock, _row_text, _timestamp
    from .yolo_benchmark_logging import MODEL_KEYS, append_tables
else:
    from camera_data_logging import _directory_lock, _row_text, _timestamp
    from yolo_benchmark_logging import MODEL_KEYS, append_tables


ANNOTATION_FIELDS = [
    "schema_version", "annotation_id", "revision", "annotated_at_utc", "session_id",
    "start_frame", "end_frame", "start_time_utc", "end_time_utc", "phone_present",
    "source", "note",
]
ANALYSIS_FIELDS = [
    "schema_version", "analysis_id", "computed_at_utc", "session_id", "model_key", "model_name",
    "metric_scope", "has_ground_truth", "total_frames", "valid_inference_frames",
    "labelled_frames", "evaluated_frames", "unlabelled_frames", "uncertain_gt_frames",
    "conflicting_gt_frames", "inference_error_frames", "tp", "fp", "fn", "tn",
    "precision", "recall", "error_rate", "annotation_snapshot_sha256",
]
METRIC_SCOPE = "frame_phone_presence_not_bbox_map"
DEFAULT_DIRECTORY = str(Path(__file__).resolve().parents[2] / "data" / "Camera" /
                        "cameraActivityDataCollection" / "benchmarks")


def _read_rows(path: Path, expected_fields: list[str] | None = None) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if expected_fields is not None and reader.fieldnames != expected_fields:
            raise ValueError(f"Incompatible annotation CSV header: {path.name}")
        return list(reader)


def _bound(value: Any, name: str) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError(name + " must be a nonnegative integer")
    try:
        bound = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(name + " must be a nonnegative integer") from error
    if bound < 0 or str(value).strip() not in (str(bound), str(float(bound))):
        raise ValueError(name + " must be a nonnegative integer")
    return bound


def _label(value: Any) -> str:
    if value is True or value == "yes" or value == "true":
        return "true"
    if value is False or value == "no" or value == "false":
        return "false"
    if value is None or value == "unknown":
        return "unknown"
    raise ValueError("phone_present must be yes/no/unknown or True/False/None")


def append_annotation(directory: str | Path, *, session_id: str, phone_present: Any,
                      start_frame: int | None = None, end_frame: int | None = None,
                      start_time: str | None = None, end_time: str | None = None,
                      annotation_id: str | None = None, note: str = "",
                      annotated_at_utc: str | datetime | None = None) -> dict[str, Any]:
    """Append a label revision; revising a label replaces its old covered range.

    Supply the complete desired scope again when revising. Bounds are inclusive;
    when both frame and time bounds are supplied, both must match a frame.
    """
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id is required")
    first, last = _bound(start_frame, "start_frame"), _bound(end_frame, "end_frame")
    first_time = _timestamp(start_time)[1] if start_time else ""
    last_time = _timestamp(end_time)[1] if end_time else ""
    if first is None and last is None and not first_time and not last_time:
        raise ValueError("Provide at least one frame or UTC time bound")
    if first is not None and last is not None and first > last:
        raise ValueError("start_frame must not exceed end_frame")
    if first_time and last_time and first_time > last_time:
        raise ValueError("start_time must not exceed end_time")
    label = _label(phone_present)
    _, now = _timestamp(annotated_at_utc or datetime.now(timezone.utc))
    directory = Path(directory)
    path = directory / "yolo_ground_truth.csv"
    # Reading the revision and appending it occur under the same local lock.
    with _directory_lock(directory):
        existing = _read_rows(path, ANNOTATION_FIELDS)
        if annotation_id:
            prior = [row for row in existing if row["annotation_id"] == annotation_id]
            if not prior:
                raise ValueError("annotation_id does not exist; omit it to create a new label")
            if any(row["session_id"] != session_id for row in prior):
                raise ValueError("A revision cannot move an annotation to another session")
            revision = max(int(row["revision"]) for row in prior) + 1
        else:
            annotation_id, revision = uuid4().hex, 1
        row = {
            "schema_version": "yolo_ground_truth_v1", "annotation_id": annotation_id,
            "revision": revision, "annotated_at_utc": now, "session_id": session_id,
            "start_frame": first, "end_frame": last, "start_time_utc": first_time,
            "end_time_utc": last_time, "phone_present": label, "source": "human",
            "note": note,
        }
        with path.open("a", encoding="utf-8", newline="") as stream:
            stream.write(_row_text(ANNOTATION_FIELDS, [row], not existing and path.stat().st_size == 0))
            stream.flush()
            os.fsync(stream.fileno())
    return {**row, "path": str(path)}


def latest_annotations(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for item in rows:
        row = dict(item)
        identifier = str(row["annotation_id"])
        revision = int(row["revision"])
        previous = latest.get(identifier)
        if previous is None or revision > int(previous["revision"]):
            latest[identifier] = row
        elif revision == int(previous["revision"]) and row != previous:
            raise ValueError("Conflicting duplicate annotation revision")
    return list(latest.values())


def resolve_ground_truth(frame: Mapping[str, Any], annotations: Iterable[Mapping[str, Any]]) -> tuple[bool | None, str]:
    frame_number = _bound(frame.get("frame_id"), "frame_id")
    _, stamp = _timestamp(frame["timestamp_utc"])
    labels = []
    for row in annotations:
        if row["session_id"] != frame["session_id"]:
            continue
        start, end = _bound(row.get("start_frame"), "start_frame"), _bound(row.get("end_frame"), "end_frame")
        if start is not None and (frame_number is None or frame_number < start):
            continue
        if end is not None and (frame_number is None or frame_number > end):
            continue
        if row.get("start_time_utc") and stamp < _timestamp(row["start_time_utc"])[1]:
            continue
        if row.get("end_time_utc") and stamp > _timestamp(row["end_time_utc"])[1]:
            continue
        labels.append(_label(row.get("phone_present")))
    if not labels:
        return None, "unlabelled"
    if "true" in labels and "false" in labels:
        return None, "conflicting"
    if "unknown" in labels:
        return None, "uncertain"
    return labels[0] == "true", "labelled"


def analyze_comparison(comparison: str | Path, directory: str | Path, *,
                       annotations_path: str | Path | None = None,
                       computed_at_utc: str | datetime | None = None) -> tuple[Path, list[dict[str, Any]]]:
    """Append metrics only for valid inference frames with explicit human GT."""
    directory = Path(directory)
    comparison = Path(comparison)
    if not comparison.exists():
        raise FileNotFoundError(comparison)
    frames = _read_rows(comparison)
    annotations_file = Path(annotations_path) if annotations_path else directory / "yolo_ground_truth.csv"
    annotations = latest_annotations(_read_rows(annotations_file, ANNOTATION_FIELDS))
    snapshot = hashlib.sha256(json.dumps(annotations, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    _, stamp = _timestamp(computed_at_utc or datetime.now(timezone.utc))
    analysis_id = uuid4().hex
    groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    seen_frames = set()
    for frame in frames:
        identity = (frame["session_id"], str(frame["frame_id"]))
        if identity in seen_frames:
            raise ValueError("Duplicate session/frame in comparison input")
        seen_frames.add(identity)
        truth, gt_status = resolve_ground_truth(frame, annotations)
        for model_key in MODEL_KEYS:
            model_name = frame.get(model_key + "_model_name", "")
            key = (frame["session_id"], model_key, model_name)
            if key not in groups:
                groups[key] = {
                    "schema_version": "yolo_analysis_v1", "analysis_id": analysis_id,
                    "computed_at_utc": stamp, "session_id": key[0], "model_key": model_key,
                    "model_name": model_name, "metric_scope": METRIC_SCOPE,
                    "has_ground_truth": 0, "annotation_snapshot_sha256": snapshot,
                    **{name: 0 for name in ("total_frames", "valid_inference_frames", "labelled_frames",
                                           "evaluated_frames", "unlabelled_frames", "uncertain_gt_frames",
                                           "conflicting_gt_frames", "inference_error_frames", "tp", "fp", "fn", "tn")},
                }
            group = groups[key]
            group["total_frames"] += 1
            if gt_status == "labelled":
                group["labelled_frames"] += 1
                group["has_ground_truth"] = 1
            else:
                group[{"unlabelled": "unlabelled_frames", "uncertain": "uncertain_gt_frames",
                       "conflicting": "conflicting_gt_frames"}[gt_status]] += 1
            if frame.get("camera_status") != "CONNECTED" or frame.get(model_key + "_inference_status") != "OK":
                group["inference_error_frames"] += 1
                continue
            raw = frame.get(model_key + "_raw_detections", "")
            if not raw:
                raise ValueError("OK comparison output is missing raw detections")
            detections = json.loads(raw)
            if not isinstance(detections, list):
                raise ValueError("Raw detection JSON must be a list")
            group["valid_inference_frames"] += 1
            if truth is None:
                continue
            prediction = any(item.get("class_name") == "cell phone" for item in detections)
            group["evaluated_frames"] += 1
            group["tp" if prediction and truth else "fp" if prediction else "fn" if truth else "tn"] += 1
    rows = []
    for group in groups.values():
        tp, fp, fn, count = group["tp"], group["fp"], group["fn"], group["evaluated_frames"]
        group.update(precision=tp / (tp + fp) if tp + fp else None,
                     recall=tp / (tp + fn) if tp + fn else None,
                     error_rate=(fp + fn) / count if count else None)
        rows.append(group)
    path = directory / f"yolo_benchmark_analysis_{stamp[:10]}.csv"
    append_tables(directory, [(path, ANALYSIS_FIELDS, rows)])
    return path, rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    annotate = commands.add_parser("annotate", help="Append a human label or corrected range revision")
    annotate.add_argument("--directory", default=DEFAULT_DIRECTORY)
    annotate.add_argument("--session-id", required=True)
    annotate.add_argument("--phone-present", choices=("yes", "no", "unknown"), required=True)
    annotate.add_argument("--start-frame", type=int)
    annotate.add_argument("--end-frame", type=int)
    annotate.add_argument("--start-time")
    annotate.add_argument("--end-time")
    annotate.add_argument("--annotation-id")
    annotate.add_argument("--note", default="")
    analyze = commands.add_parser("analyze", help="Append frame-level metrics using human annotations")
    analyze.add_argument("--comparison", required=True)
    analyze.add_argument("--directory", default=DEFAULT_DIRECTORY)
    analyze.add_argument("--annotations")
    args = parser.parse_args(argv)
    if args.command == "annotate":
        result = append_annotation(args.directory, session_id=args.session_id,
                                   phone_present=args.phone_present, start_frame=args.start_frame,
                                   end_frame=args.end_frame, start_time=args.start_time, end_time=args.end_time,
                                   annotation_id=args.annotation_id, note=args.note)
        print(json.dumps(result, ensure_ascii=False))
    else:
        path, rows = analyze_comparison(args.comparison, args.directory, annotations_path=args.annotations)
        print(json.dumps({"output": str(path), "groups": len(rows), "metric_scope": METRIC_SCOPE}))


if __name__ == "__main__":
    main()
