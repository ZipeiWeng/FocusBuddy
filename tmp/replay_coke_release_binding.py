"""Local replay of saved C can evidence with separately bound decoded pixels.

No capture, requests, writes, or model calls. Uses the historical delivery order
and existing detections. The original AVI uses MJPG, so remap SHA identities to
the actual replay pixels before feeding the registry. Nearest encoded images
are at most two capture packets from the indicated original frame.
"""

from concurrent.futures import Future
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_discovery_attachment import merge_discovery_objects
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
from data_collection.Camera.verification_comparison import current_effective_predictions
from data_collection.Camera.verification_engine import box_iou


class InlineExecutor:
    """Keep worker output deterministic for this offline contract test."""

    def submit(self, caller, *args):
        result = Future()
        result.set_result(caller(*args))
        return result

    def shutdown(self, **kwargs):
        pass


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def replay_data(run):
    media = run / "media" / "capture_video"
    raw_path = run / "raw_observations.jsonl"
    avi = next(media.rglob("original.avi"))
    manifest = next(media.rglob("frames.jsonl"))
    print("Input SHA-256", {p.name: file_sha(p) for p in (avi, manifest, raw_path)})
    raw = {row["frame_id"]: row for row in read_jsonl(raw_path)}
    encoded = {
        row["frame_id"]: emission["first_video_frame_index"]
        for row in read_jsonl(manifest)
        for emission in row["video_emissions"]
        if not emission.get("repeated_preview")
    }
    nearest = {fid: min(encoded, key=lambda match: abs(match - fid)) for fid in raw}
    assert max(abs(source - fid) for fid, source in nearest.items()) <= 2
    wanted = set(encoded[matched] for matched in nearest.values())
    pixels = {}
    path = str(avi).removeprefix(chr(92) * 2 + "?" + chr(92))
    capture = cv2.VideoCapture(path)
    assert capture.isOpened()
    try:
        for index in range(max(wanted) + 1):
            okay, frame = capture.read()
            assert okay, index
            if index in wanted:
                pixels[index] = frame
    finally:
        capture.release()
    images = {fid: pixels[encoded[nearest[fid]]] for fid in raw}
    hashes = {
        row["source_frame_sha256"]: hashlib.sha256(images[fid].tobytes()).hexdigest()
        for fid, row in raw.items()
    }
    return raw, nearest, images, hashes


def replace_hashes(data, hashes):
    if isinstance(data, dict):
        return {key: replace_hashes(value, hashes) for key, value in data.items()}
    if isinstance(data, list):
        return [replace_hashes(value, hashes) for value in data]
    return hashes.get(data, data) if isinstance(data, str) else data


def is_can(obj):
    label = (obj.get("object_identity") or {}).get("object_class") or obj.get("candidate_class")
    return isinstance(label, str) and "can" in label.casefold().split()


def replay_snapshot(registry, image, row, events, hashes):
    observation = row["observation"]
    meta = replace_hashes({key: row[key] for key in (
        "session_id", "frame_id", "sample_id", "timestamp_utc", "received_monotonic",
        "source_frame_sha256", "frame_width", "frame_height", "camera_status",
    )}, hashes)
    meta["camera_motion_status"] = observation["common_motion"].get("camera_motion_status")
    local = list(observation["full_frame"]["A"]["raw_detections"])
    for roi in observation["hand_roi"]["A"]["rois"]:
        local.extend(roi.get("mapped_detections") or [])
    snapshot = replace_hashes({"objects": row["verification"]["C"]["objects"], "events": events}, hashes)
    first = registry.observe(image, meta, snapshot, local)
    return first, meta, snapshot, local


def current_predictions(image, row, meta, snapshot, current, hashes):
    observation = row["observation"]
    merged = merge_discovery_objects(snapshot["objects"], current, meta)
    verification = {**meta, "objects": merged, "operational_policy": "local_then_ai",
                    "taxonomy_version": row["verification"]["C"]["taxonomy_version"]}
    predictions = current_effective_predictions(image, observation["full_frame"]["A"], {
        **meta, "visual_observation": {"verification": verification,
            "hand_roi": replace_hashes(observation["hand_roi"]["A"], hashes)},
    })
    shown = [item for item in predictions["effective_predictions"]
             if item.get("accepted") and "can" in (item.get("class_name") or "").split()]
    return merged, shown, predictions["local_predictions"]


def replay(raw, images, hashes, source, delivery):
    registry = AiSceneDiscoveryRegistry(executor=InlineExecutor(), track_question_candidates=True)
    started = time.perf_counter()
    try:
        for fid in sorted(fid for fid in raw if source <= fid <= delivery):
            row = raw[fid]
            events = [
                event for event in row["verification"]["C"]["events"]
                if event.get("event_type") == "verification_result"
                and fid == delivery and event.get("frame_id") == source
            ]
            first, meta, snapshot, local = replay_snapshot(registry, images[fid], row, events, hashes)
        event = events[0]
        cloud_can = next(item for item in event["scene_annotation"]["observed_objects"]
                         if "can" in (item.get("object_class") or "").split())
        current = registry.observe(images[fid], meta, snapshot, local)
        merged, shown, local_predictions = current_predictions(images[fid], row, meta, snapshot, current, hashes)
        adopted = [item for item in merged if is_can(item)]
        proposal = next((item for item in first["source_proposals"]
                         if item.get("candidate_class") == cloud_can["object_class"]), {})
        print(source, delivery, json.dumps({
            "request_id": event["request_id"],
            "proposal": {key: proposal.get(key) for key in ("live_eligible", "eligibility_reason")},
            "adopted": [{"label": item["object_identity"]["object_class"], "track_id": item.get("track_id"),
                         "iouraw": max(box_iou(item["bbox_xyxy"], match["bbox_xyxy"]) for match in local),
                         "ioupropagated": (item.get("discovery_attachment") or {}).get("iou")}
                        for item in adopted],
            "effective_predictions": [{key: item.get(key) for key in (
                "class_name", "raw_class_name", "source", "accepted", "track_id", "provisional",
            )} for item in shown],
            "worker_processing_ms": current["stats"]["worker_processing_ms"],
            "whole_replay_ms": round((time.perf_counter() - started) * 1000, 2),
            "before_completion_reasons": dict.fromkeys(item["reason"] for item in first["events"]),
            "after_completion_reasons": dict.fromkeys(item["reason"] for item in current["events"]),
        }))
        if source == 1376:
            assert len(shown) == 1 and shown[0]["class_name"] == "aluminum drink can"
            baseline = next(item for item in local_predictions if item["entity_id"] == shown[0]["entity_id"])
            assert baseline["class_name"] == "cell phone" and shown[0]["source"] == "ai"
            assert shown[0]["provisional"] is False
        else:
            assert not shown and not adopted
    finally:
        registry.close()


def replay_chronology(raw, images, hashes, *, flush_before_next):
    registry = AiSceneDiscoveryRegistry(executor=InlineExecutor(), track_question_candidates=True)
    counts = {"frames": 0, "cloud_deliveries": 0, "frames_with_can": 0, "can_outputs": 0}
    can_rows = {}
    started = time.perf_counter()
    try:
        for fid, row in sorted(raw.items()):
            events = [e for e in row["verification"]["C"]["events"]
                      if e.get("event_type") in ("verification_result", "reset")]
            first, meta, snapshot, local = replay_snapshot(registry, images[fid], row, events, hashes)
            # Simulate the completed worker being consumed on the same decoded
            # sample, making the admission/attachment test deterministic.
            if (flush_before_next and first["stats"]["in_flight"]
                    and not any(e.get("event_type") == "reset" for e in events)):
                current = registry.observe(images[fid], meta, {**snapshot, "events": []}, local)
            else:
                current = first
            _, shown, _ = current_predictions(images[fid], row, meta, snapshot, current, hashes)
            counts["frames"] += 1
            counts["cloud_deliveries"] += sum(e.get("event_type") == "verification_result" for e in events)
            counts["frames_with_can"] += bool(shown)
            counts["can_outputs"] += len(shown)
            if shown:
                can_rows[fid] = [(item.get("class_name"), item.get("source"), item.get("source_frame_id"))
                                 for item in shown]
            if events or shown or fid >= 1499:
                print("Chronology", fid, json.dumps({
                    "proposals": [(p.get("candidate_class"), p.get("eligibility_reason"))
                                  for p in first["source_proposals"] if is_can(p)],
                    "published_can": [(p.get("class_name"), p.get("source"), p.get("source_frame_id")) for p in shown],
                    "first_events": sorted({e["reason"] for e in first["events"]}),
                    "last_events": sorted({e["reason"] for e in current["events"]}),
                }))
        print("Chronology totals", {**counts, "reconsume_same_sample": flush_before_next},
              round(time.perf_counter() - started, 4), "seconds")
        if not flush_before_next:
            assert ("aluminum drink can", "ai", 1376) in can_rows.get(1534, [])
            assert 1567 not in can_rows and 1645 not in can_rows
    finally:
        registry.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Also replay all 36 inference samples chronologically")
    parser.add_argument("--next-sample", action="store_true", help="Consume chronological worker results on the next sample")
    options = parser.parse_args()
    run = local_path(Path("data/Camera/cameraActivityDataCollection/c_release_acceptance/studies/"
                          "ai_value_f6c6449198464b90/captures/run_efad3a9ba82c"))
    raw, nearest, images, hashes = replay_data(run)
    for source, delivery in ((622, 874), (1376, 1499), (1534, 1645)):
        print("Original source/delivery frames and decoded sample IDs", source, delivery,
              nearest[source], nearest[delivery])
        replay(raw, images, hashes, source, delivery)
    if options.all:
        replay_chronology(raw, images, hashes, flush_before_next=not options.next_sample)
