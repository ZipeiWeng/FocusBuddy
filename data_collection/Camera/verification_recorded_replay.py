"""Bounded, local-only counterfactual replay of an already recorded experiment.

This is NOT a live experiment. Recorded model outputs and AI completion events
are replayed; no model, provider or camera is instantiated. Native source PNGs
are preferred. Other frames may use an explicitly identified lossy AVI proxy.
Native and decoded hashes are kept separately: the registry always receives the
hash of the pixels it actually sees. Historical predictions are never rewritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np

if __package__:
    from .ai_pose_paths import local_path
    from .ai_scene_discovery import AiSceneDiscoveryRegistry
    from .ai_discovery_attachment import merge_discovery_objects
    from .verification_comparison import current_effective_predictions
    from .evaluate_live_pipeline import evaluate_manifest
else:
    from ai_pose_paths import local_path
    from ai_scene_discovery import AiSceneDiscoveryRegistry
    from ai_discovery_attachment import merge_discovery_objects
    from verification_comparison import current_effective_predictions
    from evaluate_live_pipeline import evaluate_manifest


VERSION = "recorded_discovery_replay_v1"
MAX_MODEL_FRAMES = 260
IDENTITY = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")


class ProvenanceError(ValueError):
    """Do not reconstruct pixels/identity when recorded provenance is missing."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    digest = hashlib.sha256()
    with local_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path):
    return json.loads(local_path(path).read_text(encoding="utf-8-sig"))


def _jsonl(path):
    with local_path(path).open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _utc(value):
    stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ProvenanceError("Timezone-aware source timestamps are required")
    return stamp.astimezone(timezone.utc).isoformat()


def _key(value):
    try:
        key = (value["session_id"], int(value["frame_id"]), value["sample_id"],
               _utc(value["timestamp_utc"]), value["source_frame_sha256"])
    except (KeyError, TypeError, ValueError) as error:
        raise ProvenanceError("Incomplete source identity") from error
    if (not all(isinstance(key[i], str) and key[i] for i in (0, 2, 4)) or len(key[4]) != 64):
        raise ProvenanceError("Incomplete source identity/hash")
    return key


@contextmanager
def _csv_limit():
    old = csv.field_size_limit()
    csv.field_size_limit(16 * 1024 * 1024)
    try:
        yield
    finally:
        csv.field_size_limit(old)


def _csv_rows(path):
    with _csv_limit(), local_path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_observations(evidence_path):
    """Arrival is the first current observation containing a completion.

    A standalone verification_result CSV row has the SOURCE timestamp, and must
    never be mistaken for its arrival. Persisted scene_annotation is not polled
    as a new result. Reset and other engine events retain their recorded order.
    """
    observations = []
    seen = set()
    arrivals = []
    previous = None
    identities = set()
    for row in _csv_rows(evidence_path):
        if row.get("event_type") != "observation":
            continue
        value = json.loads(row["evidence_json"])
        current = value.get("current_predictions")
        if not isinstance(current, dict) or current.get("contract") != "local_then_ai_current_frame_v1":
            raise ProvenanceError("Recorded current_predictions are required; do not reconstruct missing history")
        identity = _key(current)
        if identity in identities:
            raise ProvenanceError("Duplicate model observation identity")
        if (str(current["frame_id"]) != row["frame_id"] or current["session_id"] != row["session_id"] or
                current["sample_id"] != row["sample_id"] or _utc(current["timestamp_utc"]) != _utc(row["timestamp_utc"])):
            raise ProvenanceError("Current predictions and evidence row identity disagree")
        ordering = (identity[0], identity[1], identity[3])
        if previous and (ordering[0] != previous[0] or ordering[1] <= previous[1] or ordering[2] <= previous[2]):
            raise ProvenanceError("Replay requires one strictly chronological model session")
        previous = ordering
        identities.add(identity)
        events = []
        for event in value.get("events") or []:
            if not isinstance(event, dict):
                raise ProvenanceError("Invalid recorded event")
            if event.get("event_type") != "verification_result":
                events.append(deepcopy(event))
                continue
            request = event.get("request_id")
            if not isinstance(request, str) or not request:
                raise ProvenanceError("Completed event lacks a request ID")
            if request in seen:
                continue
            source = event.get("scene_annotation") or event
            if _key(source)[0] != identity[0] or _key(source)[1] > identity[1]:
                raise ProvenanceError("A completion claims a future/different-session source")
            seen.add(request)
            events.append(deepcopy(event))
            arrivals.append({"request_id": request, "source_identity": dict(zip(IDENTITY, _key(source))),
                             "arrival_frame_id": identity[1], "arrival_timestamp_utc": identity[3]})
        observations.append({"identity": dict(zip(IDENTITY, identity)), "snapshot": value,
                             "recorded_predictions": deepcopy(current), "arrived_events": events})
    if not observations or len(observations) > MAX_MODEL_FRAMES:
        raise ProvenanceError("Replay must contain 1..260 model observations")
    by_key = {_key(item["identity"]) for item in observations}
    if any(_key(item["source_identity"]) not in by_key for item in arrivals):
        raise ProvenanceError("An AI source frame is absent from the model observations")
    return observations, arrivals


def map_capture_provenance(observations, captures, media_records):
    """Join native identity to capture records, then explicit video emissions.

    Emissions can live on the NEXT JSONL row and refer to the previous record.
    The containing row number is never treated as a video/source frame index.
    """
    capture_index = {}
    media_index = {}
    for record in media_records:
        index = record.get("record_index")
        if type(index) is not int or index in media_index:
            raise ProvenanceError("Duplicate/malformed media record index")
        media_index[index] = record
    for record in captures:
        key = (record.get("session_id"), _utc(record.get("timestamp_utc")), record.get("pixels_sha256"))
        capture_index.setdefault(key, []).append(record)
    emitted = {}
    occupied = {}
    for record in media_records:
        for emission in record.get("video_emissions") or []:
            source = emission.get("source_record_index")
            first, last = emission.get("first_video_frame_index"), emission.get("last_video_frame_index")
            if (source not in media_index or type(first) is not int or type(last) is not int or
                    not 0 <= first <= last or last - first > 10000):
                raise ProvenanceError("Invalid video emission provenance")
            for index in range(first, last + 1):
                if index in occupied and occupied[index] != source:
                    raise ProvenanceError("One encoded video frame claims two source records")
                occupied[index] = source
            emitted[source] = min(first, emitted.get(source, first))
    output = []
    for observation in observations:
        identity = observation["identity"]
        candidates = capture_index.get((identity["session_id"], identity["timestamp_utc"], identity["source_frame_sha256"]), [])
        if len(candidates) != 1:
            raise ProvenanceError("Model observation lacks exactly one native capture association")
        capture = candidates[0]
        index = capture.get("media_source_record_index")
        media = media_index.get(index)
        if (media is None or media.get("session_id") != identity["session_id"] or
                _utc(media.get("timestamp_utc")) != identity["timestamp_utc"] or
                media.get("original_pixels_sha256") != identity["source_frame_sha256"] or
                media.get("video_source") != "original" or
                media.get("video_input_pixels_sha256") != identity["source_frame_sha256"]):
            raise ProvenanceError("Native capture/media/hash/video emission association is incomplete")
        output.append({"capture_id": capture["capture_id"], "camera_source_frame_id": capture.get("camera_source_frame_id"),
                       "capture_record_index": index, "video_frame_index": emitted.get(index),
                       "received_monotonic": capture.get("received_monotonic"),
                       "native_source_frame_sha256": identity["source_frame_sha256"],
                       "frame_width": capture.get("frame_width"), "frame_height": capture.get("frame_height")})
    available = [item for item in output if item["video_frame_index"] is not None]
    if any(b["video_frame_index"] <= a["video_frame_index"] for a, b in zip(available, available[1:])):
        raise ProvenanceError("Model observations do not map to distinct increasing encoded source frames")
    return output


def _one(paths, label):
    paths = list(paths)
    if len(paths) != 1:
        raise ProvenanceError("Expected exactly one " + label)
    return paths[0]


def _read_png(path, encoded_hash, pixel_hash):
    data = local_path(path).read_bytes()
    if not encoded_hash or _sha(data) != encoded_hash:
        raise ProvenanceError("Exact PNG encoded hash mismatch")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or _sha(image.tobytes()) != pixel_hash:
        raise ProvenanceError("Exact PNG decoded pixel hash mismatch")
    return image


def load_recording(run_dir, reference_path=None):
    """Read/validate original files; never write beneath the source recording."""
    root = local_path(run_dir)
    evidence = _one(root.glob("verification/controlled_trials/*/camera_verification_v1_*.csv"), "controlled evidence CSV")
    camera = _one(root.glob("camera_observations_v4_*.csv"), "camera v4 CSV")
    capture_path = _one(root.glob("capture_video/*/capture_frames.jsonl"), "raw capture sidecar")
    media_manifest = _one(root.glob("capture_video/*/media/*/manifest.json"), "original media manifest")
    media_path = media_manifest.parent / "frames.jsonl"
    manifest = _read_json(media_manifest)
    if (manifest.get("video_source") != "original" or manifest.get("video_content") != "unannotated_sampled_source_frames" or
            manifest.get("video_failed") or manifest.get("video_size") is None):
        raise ProvenanceError("Replay requires unannotated original video, never comparison preview pixels")
    video_name = manifest.get("video_path")
    if not isinstance(video_name, str) or Path(video_name).name != video_name:
        raise ProvenanceError("Original AVI must be a local sibling of its manifest")
    video_path = media_manifest.parent / video_name
    observations, arrivals = load_observations(evidence)
    mapping = map_capture_provenance(observations, _jsonl(capture_path), _jsonl(media_path))
    paths = {evidence, camera, capture_path, media_path, media_manifest, video_path}
    camera_rows = {}
    for row in _csv_rows(camera):
        key = (row["session_id"], int(row["frame_id"]), row["sample_id"], _utc(row["timestamp_utc"]))
        if key in camera_rows:
            raise ProvenanceError("Duplicate camera model row")
        camera_rows[key] = row
    exact = {}
    def add_exact(identity, path, png_hash, kind):
        key = _key(identity)
        image = _read_png(path, png_hash, key[4])
        paths.add(local_path(path))
        if key in exact and not np.array_equal(exact[key]["image"], image):
            raise ProvenanceError("Exact source PNGs disagree")
        exact.setdefault(key, {"image": image, "sources": []})["sources"].append({"kind": kind, "path": str(local_path(path)), "png_sha256": png_hash})
    for preview_manifest in root.glob("camera_test_media/*/manifest.json"):
        paths.add(preview_manifest)
        for snapshot in _read_json(preview_manifest).get("snapshots") or []:
            if snapshot.get("status") == "OK" and isinstance(snapshot.get("original"), dict):
                original = snapshot["original"]
                add_exact({**snapshot, "source_frame_sha256": original["pixels_sha256"]},
                          preview_manifest.parent / original["path"], original["png_sha256"], "original_snapshot_png")
    api_source_keys = set()
    for event_path in root.glob("verification/live_trials/*/events.jsonl"):
        paths.add(event_path)
        for entry in _jsonl(event_path):
            if entry.get("source_status") != "AVAILABLE":
                continue
            source = entry["source"]
            key = _key(source)
            api_source_keys.add(key)
            add_exact(source, event_path.parent / source["image_path"], source["image_sha256"], "original_api_source_png")
    references = None
    if reference_path:
        reference_path = local_path(reference_path)
        paths.add(reference_path)
        references = _read_json(reference_path)
        for source in references.get("sources") or []:
            add_exact(source, reference_path.parent / source["image_path"], source["image_sha256"], "human_reference_original_png")
    if any(_key(arrival["source_identity"]) not in api_source_keys for arrival in arrivals):
        raise ProvenanceError("Every replayed AI source requires its exact native PNG, not a codec substitute")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ProvenanceError("Saved original AVI could not be opened")
    packets = []
    next_index = 0
    try:
        for observation, source_map in zip(observations, mapping):
            key = _key(observation["identity"])
            row = camera_rows.get(key[:4])
            if row is None:
                raise ProvenanceError("Model observation has no matching raw YOLO/ROI CSV row")
            target = source_map["video_frame_index"]
            image = None
            while target is not None and next_index <= target:
                ok, decoded = capture.read()
                if not ok:
                    raise ProvenanceError("AVI ended before the mapped source emission")
                if next_index == target:
                    image = decoded
                next_index += 1
            pixel_source = "codec_proxy_mjpg" if target is not None else "pixels_unavailable"
            png_sources = []
            if key in exact:
                image = exact[key]["image"].copy()
                pixel_source = "native_exact_png"
                png_sources = exact[key]["sources"]
            if image is not None and [image.shape[1], image.shape[0]] != [int(row["frame_width"]), int(row["frame_height"])]:
                raise ProvenanceError("Decoded/source PNG dimensions differ from model observations")
            packets.append({**observation, "image": image, "camera": row,
                            "provenance": {**source_map, "pixel_source": pixel_source, "exact_png_sources": png_sources,
                                           "replay_pixels_sha256": _sha(image.tobytes()) if image is not None else None,
                                           "unavailable_reason": "native_record_not_emitted_to_avi_and_no_exact_png" if image is None else None,
                                           "video_path": str(video_path), "is_native_original_pixels": pixel_source == "native_exact_png"}})
    finally:
        capture.release()
    inputs = [{"path": str(path), "sha256_before": _file_sha(path)} for path in sorted(paths, key=str)]
    return packets, arrivals, references, inputs


class ReplayExecutor:
    """Execute local tracking once, deliver only after its measured duration.

    This avoids racing hundreds of unpaced offline observations against a real
    background worker. It models availability on the original frame clock, not
    historical live CPU contention. It neither waits/sleeps nor alters guards.
    """
    def __init__(self):
        self.now = 0.
        self.jobs = []
        self.closed = False
        self.timings_ms = []

    def advance(self, timestamp):
        if timestamp < self.now:
            raise ProvenanceError("Replay worker clock cannot move backwards")
        self.now = timestamp
        remaining = []
        for ready, future, result, error in self.jobs:
            if ready <= self.now:
                if not future.cancelled():
                    future.set_exception(error) if error else future.set_result(result)
            else:
                remaining.append((ready, future, result, error))
        self.jobs = remaining

    def submit(self, function, *args):
        if self.closed:
            raise RuntimeError("Replay executor is closed")
        future = Future()
        started = time.perf_counter()
        result = error = None
        try:
            result = function(*args)
        except Exception as exc:
            error = exc
        elapsed = max(0., time.perf_counter() - started)
        self.timings_ms.append(elapsed * 1000.)
        self.jobs.append((self.now + elapsed, future, result, error))
        return future

    def shutdown(self, wait=True, cancel_futures=False):
        self.closed = True
        for _, future, _, _ in self.jobs:
            future.cancel()
        self.jobs.clear()


def _working_inputs(packet):
    """Copy metadata for decoded pixels; keep historical/native inputs intact.

    Only CURRENT frame hash fields are projected to the proxy image. Historical
    AI source events remain byte-for-byte equal: their exact PNG was inserted
    at its source time. No optical-flow/appearance/attachment threshold changes.
    """
    image, identity, camera = packet["image"], packet["identity"], packet["camera"]
    digest = _sha(image.tobytes())
    meta = {**identity, "source_frame_sha256": digest, "frame_width": image.shape[1], "frame_height": image.shape[0],
            "received_monotonic": packet["provenance"]["received_monotonic"],
            "camera_status": camera["camera_status"], "camera_motion_status": camera.get("camera_motion_status")}
    snapshot = deepcopy(packet["snapshot"])
    snapshot.update({key: meta[key] for key in IDENTITY})
    snapshot["scene_annotation"] = None
    snapshot["events"] = deepcopy(packet["arrived_events"])
    # Reject already-stale explicit current metadata, then project its hash.
    for obj in snapshot.get("objects") or []:
        if obj.get("source_frame_sha256") == identity["source_frame_sha256"]:
            obj["source_frame_sha256"] = digest
    hand = json.loads(camera.get("hand_roi_json") or "null")
    if isinstance(hand, dict) and all(hand.get(k) == identity[k] for k in ("session_id", "frame_id", "sample_id", "source_frame_sha256")):
        hand["source_frame_sha256"] = digest
    else:
        hand = None
    yolo = {"model_name": camera.get("yolo_model_name"), "inference_status": camera.get("yolo_inference_status"),
            "raw_detections": json.loads(camera.get("yolo_detections_json") or "[]")}
    detections = list(yolo["raw_detections"]) if yolo["inference_status"] == "OK" else []
    for roi in (hand or {}).get("rois") or []:
        if roi.get("inference_status") == "OK":
            detections.extend(roi.get("mapped_detections") or [])
    return meta, snapshot, yolo, hand, detections


def replay_packets(packets, *, registry_factory=AiSceneDiscoveryRegistry):
    if not 1 <= len(packets) <= MAX_MODEL_FRAMES:
        raise ProvenanceError("Replay is bounded to 260 model observations")
    executor = ReplayExecutor()
    taxonomy = packets[0]["snapshot"].get("taxonomy_version")
    registry = registry_factory(executor=executor, taxonomy_version=taxonomy)
    rows = []
    reasons = Counter()
    try:
        for packet in packets:
            if packet["image"] is None:
                # No adjacent-frame substitution: it would invent native
                # source identity and allow continuity across an unobserved gap.
                registry.reset("recorded_pixels_unavailable")
                discovery = {"status": "PIXELS_UNAVAILABLE", "objects": [], "attachment_candidates": [],
                             "events": [{"event_type": "replay_gap", "reason": "recorded_pixels_unavailable"}],
                             "new_api_requests": 0, "is_ground_truth": False}
                effective = deepcopy(packet["recorded_predictions"])
                effective.update(replay_discovery_available=False, replay_fallback="recorded_operational_predictions_only")
                reasons.update(["recorded_pixels_unavailable"])
                rows.append({**packet["identity"], "pixel_provenance": deepcopy(packet["provenance"]),
                             "arrived_request_ids": [event["request_id"] for event in packet["arrived_events"]
                                                     if event.get("event_type") == "verification_result"],
                             "recorded_local_predictions": deepcopy(packet["recorded_predictions"]["local_predictions"]),
                             "recorded_effective_predictions": deepcopy(packet["recorded_predictions"]["effective_predictions"]),
                             "replay_current_predictions": effective, "discovery": discovery})
                # A completion arriving at a missing frame is not moved earlier
                # or blindly applied later. Source-only import is explicit.
                if packet["arrived_events"]:
                    registry.record_completed(packet["arrived_events"])
                continue
            meta, snapshot, yolo, hand, detections = _working_inputs(packet)
            clock = float(meta["received_monotonic"])
            executor.advance(clock)
            discovery = registry.observe(packet["image"], meta, snapshot, local_detections=detections)
            merged = merge_discovery_objects(snapshot.get("objects") or [], discovery, meta)
            updated = {**snapshot, "objects": merged, "ai_scene_discovery": discovery}
            effective = current_effective_predictions(packet["image"], yolo,
                {**meta, "visual_observation": {"verification": updated, "hand_roi": hand}})
            reasons.update(event.get("reason", "unspecified") for event in discovery.get("events") or [])
            rows.append({**packet["identity"], "pixel_provenance": deepcopy(packet["provenance"]),
                         "arrived_request_ids": [event["request_id"] for event in packet["arrived_events"]
                                                 if event.get("event_type") == "verification_result"],
                         "recorded_local_predictions": deepcopy(packet["recorded_predictions"]["local_predictions"]),
                         "recorded_effective_predictions": deepcopy(packet["recorded_predictions"]["effective_predictions"]),
                         "replay_current_predictions": effective,
                         "discovery": discovery})
        remaining = len(executor.jobs)
    finally:
        registry.close()
    return rows, {"discovery_event_reasons": dict(reasons), "worker_processing_ms": executor.timings_ms,
                  "remaining_worker_jobs_cancelled_at_end": remaining,
                  "worker_clock_policy": "original_frame_clock_with_measured_local_worker_duration; no sleep; not historical live timing"}


def _human_references(value):
    if not isinstance(value, dict) or value.get("schema_version") != "independent_object_ground_truth_v1":
        raise ProvenanceError("A separate independent human ground-truth file is required")
    references = []
    for source in value.get("sources") or []:
        references.append({**{key: source[key] for key in IDENTITY},
            "annotation_id": source["source_id"], "source": "human", "label_status": "HUMAN_VERIFIED",
            "reviewer": source.get("completeness_reviewer") or "human_independent_gui",
            "frame_complete": source.get("complete") is True, "objects": deepcopy(source["objects"])})
    return {"references": references}


def score_replay(rows, references):
    """Pair by native recorded identity while disclosing proxy-derived output."""
    def policy(which):
        observations = [{**{key: row[key] for key in IDENTITY}, "operational_policy": "local_then_ai",
                         "local_predictions": row["recorded_local_predictions"],
                         "effective_predictions": row["recorded_effective_predictions"] if which == "historical" else
                             row["replay_current_predictions"]["effective_predictions"],
                         "raw_local_predictions": [], "pixel_provenance": row["pixel_provenance"]} for row in rows]
        return evaluate_manifest({"schema_version": "live_pipeline_evaluation_v1", "observations": observations},
                                 _human_references(references))
    historical, counterfactual = policy("historical"), policy("replay")
    return {"evaluation_scope": "sparse exposed development frames; native identity pairing; preceding tracking may use lossy proxies; NOT held-out/live accuracy",
            "historical_recorded": historical, "counterfactual_proxy_replay": counterfactual}


def write_replay(run_dir, output_parent=None, reference_path=None):
    output_parent = local_path(output_parent or "data/Camera/cameraActivityDataCollection/verification/improvement_runs")
    identifier = datetime.now(timezone.utc).strftime("recorded_replay_%Y%m%dT%H%M%SZ_") + uuid4().hex[:8]
    directory = output_parent / identifier
    directory.mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    report = {"schema_version": VERSION, "run_id": identifier, "source_run": str(local_path(run_dir)),
              "status": "STARTED", "new_api_calls": 0, "new_model_inferences": 0, "camera_connections": 0,
              "images_written": False, "training_started": False, "is_live_experiment": False,
              "is_heldout_evaluation": False, "historical_outputs_rewritten": False}
    try:
        packets, arrivals, references, inputs = load_recording(run_dir, reference_path)
        rows, stats = replay_packets(packets)
        for item in inputs:
            item["sha256_after"] = _file_sha(item["path"])
            item["unchanged"] = item["sha256_before"] == item["sha256_after"]
        if not all(item["unchanged"] for item in inputs):
            raise ProvenanceError("An input changed during replay; results are not valid")
        report.update(status="COMPLETE", model_observation_count=len(rows), arrival_events=arrivals,
            pixel_sources=dict(Counter(row["pixel_provenance"]["pixel_source"] for row in rows)), inputs=inputs,
            dense_pixel_provenance_complete=all(row["pixel_provenance"]["pixel_source"] != "pixels_unavailable" for row in rows),
            missing_pixel_frame_ids=[row["frame_id"] for row in rows if row["pixel_provenance"]["pixel_source"] == "pixels_unavailable"],
            input_files_unchanged=True, tracking=stats,
            frames_with_discovered_objects=sum(bool(row["discovery"].get("objects")) for row in rows),
            frames_with_attachment_candidates=sum(bool(row["discovery"].get("attachment_candidates")) for row in rows),
            frames_with_operational_discovery=sum(any(item.get("detection_source") == "ai_scene_discovery" for item in
                row["replay_current_predictions"]["effective_predictions"]) for row in rows),
            source_code_sha256={name: _file_sha(Path(__file__).parent / name) for name in
                ("ai_scene_discovery.py", "ai_discovery_attachment.py", "verification_comparison.py", "verification_recorded_replay.py")},
            limitations=["No new AI/model inference. Baseline and historical hybrid are the exact recorded current_predictions.",
                "MJPG decoded pixels are explicitly codec proxies, not original native frames. Exact PNGs are inserted at their recorded source time.",
                "Original model frame IDs differ from capture IDs and encoded repeated video-frame indices; explicit sidecar associations are mandatory.",
                "Capture sidecars can describe native frames never emitted into AVI; without an exact PNG these frames remain PIXELS_UNAVAILABLE and reset tracking, never use an adjacent substitute.",
                "AI completion availability follows its first recorded current observation, never its older source timestamp.",
                "Tracking worker availability is simulated on the original frame clock from measured local compute, not historical live CPU contention.",
                "Only sparse already-exposed human development labels can be scored. No unseen/new-environment or full-video accuracy claim.",
                "The final frame cannot display discovery work completing after capture; it remains pending/cancelled, not retrofilled."])
        if references is not None:
            report["evaluation"] = score_replay(rows, references)
        fields = [*IDENTITY, "pixel_source", "replay_pixels_sha256", "capture_id", "video_frame_index",
                  "arrived_request_ids_json", "recorded_local_predictions_json", "recorded_effective_predictions_json",
                  "replay_current_predictions_json", "discovery_json", "pixel_provenance_json"]
        with (directory / "replay_frames.csv").open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                provenance = row["pixel_provenance"]
                writer.writerow({**{key: row[key] for key in IDENTITY},
                    **{key: provenance[key] for key in ("pixel_source", "replay_pixels_sha256", "capture_id", "video_frame_index")},
                    **{key + "_json": json.dumps(row[key], ensure_ascii=False, allow_nan=False) for key in
                        ("arrived_request_ids", "recorded_local_predictions", "recorded_effective_predictions", "replay_current_predictions", "discovery", "pixel_provenance")}})
        report["output_csv"] = "replay_frames.csv"
    except (ProvenanceError, OSError, KeyError, ValueError, cv2.error) as error:
        report.update(status="PROVENANCE_OR_REPLAY_FAILED", error_type=type(error).__name__, error=str(error))
    with (directory / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    lines = ["# 已保存 Camera 实验的本地离线重放", "", "这是一项带显式有损像素代理的开发集反事实重放，不是新的实时或独立测试集实验。", "",
             f"状态：{report['status']}；API 调用 0；模型推理 0；摄像头连接 0；没有保存新图片或视频。"]
    if report["status"] == "COMPLETE":
        lines += [f"模型观测 {report['model_observation_count']}；像素来源 {report['pixel_sources']}。",
                  f"有可用 discovery 对象的帧 {report['frames_with_discovered_objects']}；附件候选帧 {report['frames_with_attachment_candidates']}；实际采用 discovery 的帧 {report['frames_with_operational_discovery']}。",
                  "", "原始 baseline 与历史 hybrid 原样保留；AI 事件只在原观测首次收到后可用，绝不回填到源帧。",
                  "worker 按原帧时钟与本次实测计算耗时调度，不代表历史实时延迟；追踪阈值没有放宽。", "",
                  "## 限制", *["- " + value for value in report["limitations"]]]
        if report.get("evaluation"):
            evaluation = report["evaluation"]
            historical = evaluation["historical_recorded"]["metrics"]
            replayed = evaluation["counterfactual_proxy_replay"]["metrics"]
            lines += ["", "## 已暴露开发标注帧的稀疏配对评价", "",
                      "以下为同一批人工框上的定位 IoU≥0.5 与固定类别映射；不是全视频准确率，也不是新环境验收。", "",
                      "|方案|TP|FP|FN|Precision|Recall|", "|---|---:|---:|---:|---:|---:|"]
            for label, metrics in (("原记录 local-only", historical["local_only"]),
                                   ("原记录 hybrid", historical["hybrid_actual"]),
                                   ("带缺口/有损代理的 discovery 重放", replayed["hybrid_actual"])):
                lines.append("|" + label + "|" + "|".join(str(metrics.get(key)) for key in
                    ("true_positive", "false_positive", "false_negative", "precision", "recall")) + "|")
    else:
        lines += ["", "来源验证失败时不猜测帧身份，也不补造检测结果。", report.get("error", "")]
    (directory / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory, report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--ground-truth", type=Path, help="Separate independently human-labelled development references")
    parser.add_argument("--output-parent", type=Path)
    args = parser.parse_args(argv)
    directory, report = write_replay(args.run_dir, args.output_parent, args.ground_truth)
    print(json.dumps({"status": report["status"], "output_directory": str(directory),
                      "model_observation_count": report.get("model_observation_count"), "new_api_calls": 0}, ensure_ascii=False))
    return 0 if report["status"] == "COMPLETE" else 2


if __name__ == "__main__":
    raise SystemExit(main())
