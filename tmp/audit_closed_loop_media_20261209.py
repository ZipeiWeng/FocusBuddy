"""Read-only audit of CLOSED round media; outputs metadata only, never frames.

Reuses the existing closed-loop raw/CSV and PNG integrity validators, and the
short-path AVI decoding approach from audit_retake_runtime_20261209.py.
No camera, microphone, model, provider, annotations or training are instantiated.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_review import _image, _operational


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""): value.update(part)
    return value.hexdigest()


def identity(value):
    return (value.get("session_id"), value.get("frame_id"), value.get("sample_id"),
        datetime.fromisoformat(value["timestamp_utc"].replace("Z", "+00:00")).astimezone(timezone.utc).isoformat())


def audit(experiment, only_round=None):
    import cv2
    cv2.setNumThreads(1)
    experiment = local_path(experiment); inputs = {}; output = []; pending = []
    def track(path):
        inputs[path] = digest(path)
        return path
    def read(path): return json.loads(track(path).read_bytes())
    def lines(path):
        track(path)
        with path.open(encoding="utf-8-sig") as stream: return [json.loads(line) for line in stream if line.strip()]
    for directory in sorted(experiment.glob("round_*")):
        if not directory.is_dir() or only_round and directory.name != only_round: continue
        manifests = [(path, json.loads(path.read_bytes())) for path in sorted((directory / "media").rglob("manifest.json"))]
        if not (directory / "round_finished.json").is_file() or not manifests or any(v.get("closed") is not True for _, v in manifests):
            pending.append(directory.name); continue  # Never open a writing AVI.
        header = read(directory / "round_started.json"); finished = read(directory / "round_finished.json")
        operational, conflicts, operational_files = _operational(directory, header)
        for item in operational_files: track(local_path(item["path"]))
        raw = lines(directory / "raw_closed_loop_observations.jsonl")
        round_result = {"round": directory.name, "raw_csv_conflicts": len(conflicts), "operational_observations": len(operational),
            "camera_failures_recorded": finished.get("caller_summary", {}).get("camera_failures"), "media": [], "capture": []}
        media_sources = {}
        for path, manifest in manifests:
            # Hash only already closed immutable media files.
            manifest = read(path); records = lines(path.parent / "frames.jsonl")
            sources = {r["record_index"]: r for r in records if "record_index" in r and "original_pixels_sha256" in r}
            emissions = [e for r in records for e in r.get("video_emissions", [])]
            ordered = sorted(emissions, key=lambda e: e["first_video_frame_index"])
            next_index = 0; emission_valid = True; source_video_counts = Counter()
            for emission in ordered:
                first, last = emission["first_video_frame_index"], emission["last_video_frame_index"]
                emission_valid &= first == next_index and last >= first and emission["source_record_index"] in sources
                next_index = last + 1
                source_video_counts[emission["source_record_index"]] += last-first+1
            emission_valid &= next_index == manifest["video_frame_count"]
            role = "capture" if "capture_video" in path.parts else manifest["video_source"]
            media_sources[role] = sources
            video_name = manifest.get("video_path"); video = path.parent / video_name if video_name else None
            decoded = 0; dimensions = set(); fps = 0.; header_count = 0; opened = False
            if video is not None and video.is_file():
                track(video)
                # This temporary exact file copy handles Windows long-path
                # codec limits. It is discarded, with no new captured pixels.
                with tempfile.TemporaryDirectory(prefix="FocusBuddyClosedMediaAudit_") as temporary:
                    short = Path(temporary) / "existing.avi"; shutil.copyfile(video, short)
                    if digest(short) != inputs[video]: raise ValueError("Temporary AVI copy hash differs")
                    reader = cv2.VideoCapture(str(short)); opened = reader.isOpened()
                    fps = reader.get(cv2.CAP_PROP_FPS); header_count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
                    while True:
                        ok, frame = reader.read()
                        if not ok: break
                        decoded += 1; dimensions.add((int(frame.shape[1]), int(frame.shape[0])))
                    reader.release()
            snapshots = []
            for snapshot in manifest.get("snapshots", []):
                source = sources.get(snapshot.get("source_record_index")); checks = []
                for kind in ("original", "comparison"):
                    item = snapshot.get(kind) or {}; ok = False
                    try:
                        target = local_path(path.parent / item["path"]); track(target)
                        _image(path, item)  # Existing PNG encoded + decoded hash validator.
                        field = "original_pixels_sha256" if kind == "original" else "comparison_pixels_sha256"
                        ok = bool(source and item["pixels_sha256"] == source[field])
                    except (OSError, ValueError, KeyError): pass
                    checks.append({"kind": kind, "valid": ok})
                snapshots.append({"frame_id": snapshot.get("frame_id"), "valid": snapshot.get("status") == "OK" and all(c["valid"] for c in checks), "images": checks})
            times = [r["timestamp_seconds"] for r in sources.values()]
            gaps = [b-a for a, b in zip(times, times[1:])]
            holds = max(source_video_counts.values(), default=0)
            round_result["media"].append({"role": role, "manifest": str(path.relative_to(experiment)),
                "closed": True, "video_failed": manifest.get("video_failed"), "error_count": manifest.get("error_count"),
                "errors": manifest.get("errors"), "video_path": str(video.relative_to(experiment)) if video else None,
                "fully_decoded": opened and decoded == header_count == manifest["video_frame_count"],
                "decoded_frames": decoded, "manifest_frames": manifest["video_frame_count"], "header_frames": header_count,
                "fps": fps, "dimensions": sorted(dimensions), "duration_seconds": decoded/fps if fps else None,
                "source_observations": len(sources), "manifest_source_observations": manifest.get("observed_source_frame_count"),
                "source_count_matches": len(sources) == manifest.get("observed_source_frame_count"),
                "video_emissions_contiguous_and_source_linked": emission_valid,
                "repeated_video_frames": manifest.get("repeated_video_frame_count"),
                "maximum_single_source_encoded_hold_seconds": holds/fps if fps else None,
                "maximum_source_observation_interval_seconds": max(gaps, default=None),
                "snapshots": snapshots, "source_status_counts": dict(Counter(r.get("camera_status") for r in sources.values()))})
        original = {identity(r): r for r in media_sources.get("original", {}).values()}
        comparison = {identity(r): r for r in media_sources.get("comparison", {}).values()}
        bad = [key for key in set(original) | set(comparison) if key not in original or key not in comparison or
            original[key]["original_pixels_sha256"] != comparison[key]["original_pixels_sha256"]]
        raw_by_key = {identity(r): r for r in raw}
        operational_bad = [key for key, r in original.items() if key not in raw_by_key or
            r["original_pixels_sha256"] != raw_by_key[key]["source_frame_sha256"]]
        round_result.update(comparison_original_source_mismatches=len(bad), original_operational_source_mismatches=len(operational_bad))
        for path in sorted((directory / "media").rglob("capture_manifest.json")):
            value = read(path)
            if value.get("status") != "CLOSED": raise ValueError("Capture metadata is still writing")
            records = lines(path.parent / "capture_frames.jsonl")
            capture_by_source = {(r.get("camera_source_frame_id"), r.get("timestamp_utc"), r.get("pixels_sha256")) for r in records if r.get("status") == "OBSERVED"}
            missing = [r for r in original.values() if (r["frame_id"], r["timestamp_utc"], r["original_pixels_sha256"]) not in capture_by_source]
            stats = {k: value.get(k) for k in ("received_packets", "received_frames", "processed_source_frames", "encoded_source_frames",
                "queue_dropped_frames", "resampled_out_frames", "unencoded_source_frames", "encoded_video_frames", "held_repeats",
                "camera_failure_packets", "gap_events", "sequence_gap_packets", "duplicate_or_reordered_packets", "close_timeouts", "error_count", "last_error")}
            round_result["capture"].append({"manifest": str(path.relative_to(experiment)), "stats": stats,
                "capture_event_count": len(records), "event_status_counts": dict(Counter(r.get("status") for r in records)),
                "operational_sources_missing_in_capture_sidecar": len(missing),
                "maximum_packet_interval_seconds": max((r.get("previous_packet_interval_seconds") or 0 for r in records), default=0)})
        ages = [r["source_frame_age_ms"] for r in raw if isinstance(r.get("source_frame_age_ms"), (int, float))]
        round_result["maximum_processed_frame_age_ms"] = max(ages, default=None)
        output.append(round_result)
    unchanged = all(digest(path) == old for path, old in inputs.items())
    if not unchanged: raise ValueError("An audited input changed; no finalized audit can be published")
    result = {"schema_version": "closed_loop_media_source_readonly_audit_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": str(experiment), "rounds": output, "pending_rounds_not_opened": pending,
        "original_inputs_unchanged": unchanged, "checked_input_sha256": {str(p.relative_to(experiment)): h for p, h in inputs.items()},
        "new_camera_connections": 0, "new_microphone_captures": 0, "new_api_calls": 0, "new_images_saved": 0,
        "limitations": ["Only closed saved artifacts are inspected; no physical-action completeness or recognition accuracy is inferred.",
            "MJPG AVI is lossy; exact pixel hashes are checked on lossless PNGs and source sidecars, not decoded AVI pixels.",
            "Held video frames are not new captures or inferences. A source interval can indicate slow inference rather than camera failure.",
            "A temporary exact existing-AVI copy is used only for codec path compatibility and discarded after decoding."]}
    parent = experiment / "audits"; parent.mkdir(exist_ok=True)
    target = parent / ("media_source_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8] + ".json")
    with target.open("x", encoding="utf-8") as stream: json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps({"audit": str(target), "rounds": [{"round": r["round"], "media": [{k:m[k] for k in
        ("role", "fully_decoded", "decoded_frames", "source_observations", "repeated_video_frames", "maximum_single_source_encoded_hold_seconds", "maximum_source_observation_interval_seconds")} for m in r["media"]],
        "comparison_original_source_mismatches": r["comparison_original_source_mismatches"], "original_operational_source_mismatches": r["original_operational_source_mismatches"], "capture": r["capture"]} for r in output],
        "pending_rounds_not_opened": pending, "original_inputs_unchanged": unchanged}, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("experiment"); parser.add_argument("--round-name")
    args = parser.parse_args(); audit(args.experiment, args.round_name)
