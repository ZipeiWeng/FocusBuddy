"""Local playback exports from an already recorded experiment; no API calls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import render_source_comparison


def export(root):
    import cv2
    root = local_path(root)
    review = next((root / "verification" / "live_trials").glob("*/scene_review/review_*"))
    manifest = json.loads((review / "review_manifest.json").read_text(encoding="utf-8"))
    media_manifest = next((root / "camera_test_media").glob("*/manifest.json"))
    media = json.loads(media_manifest.read_text(encoding="utf-8"))
    project = Path(__file__).resolve().parents[1]
    destination = local_path(project / "data" / "Camera" / "comparison_exports" /
        (datetime.now(timezone.utc).strftime("comparison_%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / ".gitignore").write_text("*\n", encoding="utf-8")
    live_source = media_manifest.parent / media["video_path"]
    live_copy = destination / "live_comparison.avi"
    shutil.copyfile(live_source, live_copy)
    images = []
    source_records = []
    for source in manifest["sources"]:
        image = render_source_comparison(review, source["source_id"])
        name = "source_" + source["source_id"] + "_offline_comparison.png"
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Could not encode source comparison")
        (destination / name).write_bytes(png.tobytes())
        images.append(image)
        source_records.append({"source_id": source["source_id"], "session_id": source["session_id"],
            "frame_id": source["frame_id"], "timestamp_utc": source["timestamp_utc"],
            "source_frame_sha256": source["source_frame_sha256"], "image_path": name,
            "policy": "SOURCE_FRAME_OFFLINE_AI_CORRECTION", "not_original_realtime_application": True})
    if not images:
        raise ValueError("No recorded source images available")
    with tempfile.TemporaryDirectory(prefix="FocusBuddySourceVideo_") as temporary:
        short = Path(temporary) / "source_review.avi"
        height, width = images[0].shape[:2]
        writer = cv2.VideoWriter(str(short), cv2.VideoWriter_fourcc(*"MJPG"), 2., (width, height))
        if not writer.isOpened():
            raise RuntimeError("Could not create local source-review playback")
        try:
            for image in images:
                if image.shape != images[0].shape:
                    raise ValueError("Comparison dimensions changed")
                # Four-second still per inference; explicitly a source-frame
                # slideshow, never represented as continuous camera footage.
                for _ in range(8):
                    writer.write(image)
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(short))
        decoded = 0
        while capture.read()[0]:
            decoded += 1
        capture.release()
        if decoded != len(images)*8:
            raise ValueError("Source-review playback did not fully decode")
        shutil.copyfile(short, destination / "ai_source_review.avi")
    for name in ("comparison_frames.csv", "comparison_detections.csv", "artifact_audit.json"):
        shutil.copyfile(root / name, destination / name)
    result = {"directory": str(destination), "original_experiment": str(root), "human_review_directory": str(review),
        "live_video": "live_comparison.avi", "live_video_seconds": media["encoded_duration_seconds"],
        "live_video_copy_sha256_matches": hashlib.sha256(live_source.read_bytes()).digest() == hashlib.sha256(live_copy.read_bytes()).digest(),
        "ai_source_review_video": "ai_source_review.avi", "source_review_seconds": len(images)*4,
        "source_review_is_still_slideshow": True, "source_review_is_not_continuous_footage": True,
        "original_live_video_unchanged": True, "additional_api_requests": 0,
        "source_records": source_records, "human_labels_required_for_accuracy": True}
    (destination / "export_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    result = export(parser.parse_args().directory)
    print(json.dumps({key: result[key] for key in ("directory", "live_video_seconds", "source_review_seconds", "additional_api_requests")}, ensure_ascii=False))
