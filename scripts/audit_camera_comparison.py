"""Audit existing local comparison artifacts; never opens camera or network."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from data_collection.Camera.ai_pose_paths import local_path


def audit(root):
    import cv2
    import numpy as np
    root = local_path(root)
    manifests = list((root / "verification" / "live_trials").glob("*/manifest.json"))
    if len(manifests) != 1:
        raise ValueError("Expected exactly one trial in this experiment")
    trial_path = manifests[0]
    trial = json.loads(trial_path.read_text(encoding="utf-8"))
    events = []
    for path in (root / "verification").rglob("camera_verification_v1_*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["event_type"] == "verification_result":
                    events.append(json.loads(row["evidence_json"]))
    source_checks, frames, detections = [], [], []
    event_by_id = {event["request_id"]: event for event in events}
    for record in trial["records"]:
        source = record.get("source")
        if not source:
            source_checks.append({"request_id": record["request_id"], "valid": False, "reason": "source_missing"})
            continue
        path = trial_path.parent / source["image_path"]
        data = path.read_bytes()
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        event = event_by_id[record["request_id"]]
        result = event.get("result") or {}
        valid = (pixels is not None and hashlib.sha256(data).hexdigest() == source["image_sha256"] and
                 hashlib.sha256(pixels.tobytes()).hexdigest() == source["source_frame_sha256"] and
                 event["source_frame_sha256"] == source["source_frame_sha256"] and
                 event["frame_id"] == source["frame_id"] and event["sample_id"] == source["sample_id"])
        source_checks.append({"request_id": record["request_id"], "frame_id": source["frame_id"], "valid": valid})
        slot = event.get("event_id", "")
        stage = (int(slot.rsplit("-", 1)[-1])-1)//2+1 if slot.startswith("controlled-slot-") else None
        local = source.get("all_local_detections") or (source.get("raw_yolo") or {}).get("raw_detections") or []
        ai = result.get("observed_objects") or []
        common = {"session_id": source["session_id"], "frame_id": source["frame_id"],
                  "sample_id": source["sample_id"], "timestamp_utc": source["timestamp_utc"],
                  "request_id": event["request_id"], "slot_id": slot, "action_stage": stage}
        frames.append({**common, "source_frame_sha256": source["source_frame_sha256"],
            "local_detections_json": json.dumps(local, ensure_ascii=False),
            "ai_scene_status": result.get("status"), "ai_model": result.get("model"),
            "ai_observed_objects_json": json.dumps(ai, ensure_ascii=False),
            "recorded_live_targets_json": json.dumps(event.get("target_results") or [], ensure_ascii=False),
            "ai_latency_ms": result.get("latency_ms"), "estimated_cost_usd": result.get("estimated_cost_usd"),
            "usage_json": json.dumps(result.get("usage")), "source_image_path": str(path)})
        for item in local:
            detections.append({**common, "source": "local", "model_name": item.get("model_name") or source.get("original_yolo_model"),
                "class_name": item.get("class_name"), "candidate_class": None, "confidence": item.get("confidence"),
                "uncertainty": None, "bbox_xyxy_json": json.dumps(item.get("bbox_xyxy")),
                "detection_stage": item.get("detection_stage", item.get("source", "full_frame_or_roi")),
                "is_ground_truth": False})
        for item in ai:
            detections.append({**common, "source": "ai_source_frame", "model_name": result.get("model"),
                "class_name": item.get("object_class"), "candidate_class": item.get("candidate_class"),
                "confidence": None, "uncertainty": item.get("uncertainty"),
                "bbox_xyxy_json": json.dumps(item.get("source_bbox_xyxy")),
                "detection_stage": "whole_frame_annotation", "is_ground_truth": False})

    media_checks = []
    for path in (root / "camera_test_media").glob("*/manifest.json"):
        media = json.loads(path.read_text(encoding="utf-8"))
        video = path.parent / media["video_path"]
        # Windows OpenCV codecs may reject extended-length paths, so decode an
        # exact temporary copy and discard it after inspection.
        with tempfile.TemporaryDirectory(prefix="FocusBuddyAudit_") as temporary:
            short = Path(temporary) / "preview.avi"
            shutil.copyfile(video, short)
            capture = cv2.VideoCapture(str(short))
            fps = capture.get(cv2.CAP_PROP_FPS)
            count, dimensions = 0, set()
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                count += 1
                dimensions.add((int(image.shape[1]), int(image.shape[0])))
            capture.release()
        snapshots = []
        for pair in media.get("snapshots", []):
            valid = pair.get("status") == "OK"
            for kind in ("original", "comparison"):
                item = pair.get(kind) or {}
                image_path = path.parent / item.get("path", "MISSING")
                valid = valid and image_path.is_file() and hashlib.sha256(image_path.read_bytes()).hexdigest() == item.get("png_sha256")
            snapshots.append({"frame_id": pair.get("frame_id"), "valid": valid})
        media_checks.append({"video_path": str(video), "decoded_frames": count,
            "manifest_frames": media["video_frame_count"], "fps": fps, "duration_seconds": count/fps if fps else None,
            "dimensions": sorted(dimensions), "fully_decoded": count == media["video_frame_count"],
            "snapshot_checks": snapshots, "errors": media.get("errors", [])})

    def write_csv(name, values):
        if not values:
            return
        with (root / name).open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write_csv("comparison_frames.csv", frames)
    write_csv("comparison_detections.csv", detections)
    summary = {"session_id": trial["session_id"], "source_frame_checks": source_checks,
        "api_requests": len(events), "source_screenshots": trial["source_frames_saved"],
        "stage_request_counts": {str(stage): sum(frame["action_stage"] == stage for frame in frames) for stage in range(1, 5)},
        "input_tokens": sum((event.get("result", {}).get("usage") or {}).get("input_tokens", 0) for event in events),
        "output_tokens": sum((event.get("result", {}).get("usage") or {}).get("output_tokens", 0) for event in events),
        "estimated_cost_usd": sum(event.get("result", {}).get("estimated_cost_usd") or 0 for event in events),
        "pricing_source": "https://developers.openai.com/api/docs/models/gpt-5.4",
        "input_usd_per_million": 2.5, "output_usd_per_million": 15,
        "media_checks": media_checks, "human_review_required_for_accuracy": True,
        "all_sources_valid": all(item["valid"] for item in source_checks)}
    with (root / "artifact_audit.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(audit(parser.parse_args().directory), ensure_ascii=False))
