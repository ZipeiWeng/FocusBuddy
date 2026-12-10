"""Offline object-evidence evaluation with independent references and Mock AI only.

This module never creates an API client. The replay uses the actual adaptive
engine and generated pixels only for an explicitly synthetic demo. Real-data
evaluation requires independently human-verified reference labels and original
local image hashes. Reference object identities never enter the decision engine.
The unit is one nominated object/region observation per input row, not all COCO
objects in a scene. No result here measures final activity/task relevance.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


SCHEMA_VERSION = "object_verification_evaluation_v1"
POLICIES = ("local_only", "always_per_event", "adaptive")
PREDICTION_STATES = ("identified", "unknown", "no_object")
METRIC_FIELDS = [
    "policy", "sample_origin", "observation_count", "event_count", "true_positive",
    "false_positive", "false_negative", "true_negative", "precision", "recall",
    "unknown_count", "unknown_rate", "local_detection_missing_count",
    "api_calls", "api_calls_per_event", "api_calls_per_hour", "estimated_cost_usd",
    "cost_is_mock", "mean_latency_ms", "p95_latency_ms", "cache_reuse_count",
    "false_cache_reuse_count", "cache_reuse_unverifiable_count",
]
ROW_FIELDS = [
    "policy", "observation_id", "event_id", "session_id", "frame_id",
    "reference_class", "prediction_state", "predicted_class", "prediction_source",
    "local_detection_missing", "track_id", "cache_reused", "cache_origin_observation_id",
    "false_cache_reuse", "cache_reuse_unverifiable", "latency_ms", "api_calls",
    "estimated_cost_usd", "reference_annotation_id", "sample_origin",
]


def _finite(value, name, *, minimum=0):
    if isinstance(value, bool):
        raise ValueError(name + " must be a finite number")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(value) or value < minimum:
        raise ValueError(name + " must be finite and >= " + str(minimum))
    return value


def _class(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value.upper() in ("UNKNOWN", "NONE", "NULL"):
        raise ValueError("Object class must be a nonempty explicit class name or null")
    return value.strip().casefold()


def _p95(values):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * .95
    left = int(position)
    return ordered[left] + (ordered[min(left + 1, len(ordered)-1)] - ordered[left]) * (position-left)


def _reference(record, *, synthetic):
    if not isinstance(record, dict):
        raise ValueError("Each observation must be an object")
    for key in ("observation_id", "event_id", "session_id"):
        if not isinstance(record.get(key), str) or not record[key]:
            raise ValueError("Missing " + key)
    ground_truth = record.get("ground_truth")
    if not isinstance(ground_truth, dict):
        raise ValueError("Independent ground_truth is required")
    expected_status = "SYNTHETIC" if synthetic else "HUMAN_VERIFIED"
    if ground_truth.get("label_status") != expected_status:
        raise ValueError("Reference label_status must be " + expected_status)
    if not synthetic:
        if ground_truth.get("source") not in ("human", "user"):
            raise ValueError("AI pseudo-labels are not independent human Ground Truth")
        for key in ("reviewer", "annotation_id"):
            if not isinstance(ground_truth.get(key), str) or not ground_truth[key].strip():
                raise ValueError("Human reference requires " + key)
    label = _class(ground_truth.get("object_class"))
    # Null means an explicitly annotated empty region, not an uncertain label.
    if label is None and ground_truth.get("no_object") is not True:
        raise ValueError("Null reference requires explicit no_object=true; uncertainty is not absence")
    if label is not None and not ground_truth.get("object_instance_id"):
        raise ValueError("Reference objects need an instance ID for false-cache-reuse evaluation")
    return label


def evaluate_predictions(references, predictions, *, duration_seconds, synthetic=False,
                         policy="adaptive", api_summary=None, cache_reference_pool=None):
    """Score one prediction per nominated observation without mutating inputs.

    Wrong class counts both FP and FN. Abstaining on a present object is an FN
    and UNKNOWN; UNKNOWN on an empty region is neither a TN nor a positive.
    A no_object prediction must be explicit, never manufactured from a null AI
    response or from missing local detection. False reuse requires an origin
    reference; unavailable origins are reported as unverifiable, not as safe.
    """
    if policy not in POLICIES:
        raise ValueError("Unknown evaluation policy")
    duration = _finite(duration_seconds, "duration_seconds", minimum=1e-9)
    references, predictions = list(references), list(predictions)
    if not references:
        raise ValueError("At least one independent reference is required")
    reference_by_id = {}
    labels = {}
    for record in references:
        identifier = record.get("observation_id")
        label = _reference(record, synthetic=synthetic)
        if identifier in reference_by_id:
            raise ValueError("Duplicate reference observation_id")
        reference_by_id[identifier] = record
        labels[identifier] = label
    prediction_by_id = {}
    for prediction in predictions:
        identifier = prediction.get("observation_id")
        if identifier in prediction_by_id or identifier not in reference_by_id:
            raise ValueError("Duplicate or unreferenced prediction observation_id")
        prediction_by_id[identifier] = prediction
    if set(reference_by_id) != set(prediction_by_id):
        raise ValueError("Every reference needs a prediction, including UNKNOWN")
    cache_references = dict(reference_by_id)
    for record in cache_reference_pool or ():
        _reference(record, synthetic=synthetic)
        cache_references[record["observation_id"]] = record

    counts = Counter()
    latencies, rows = [], []
    for identifier, reference in reference_by_id.items():
        prediction, truth = prediction_by_id[identifier], labels[identifier]
        state = prediction.get("prediction_state", "unknown")
        if state not in PREDICTION_STATES:
            raise ValueError("Invalid prediction_state")
        label = _class(prediction.get("predicted_class"))
        if (state == "identified") != (label is not None):
            raise ValueError("Only identified predictions may have a class")
        if state == "unknown":
            counts["unknown_count"] += 1
        if label is not None:
            if label == truth:
                counts["true_positive"] += 1
            else:
                counts["false_positive"] += 1
                if truth is not None:
                    counts["false_negative"] += 1
        elif truth is not None:
            counts["false_negative"] += 1
        elif state == "no_object":
            counts["true_negative"] += 1
        missing = bool(prediction.get("local_detection_missing", False))
        counts["local_detection_missing_count"] += missing
        reuse = prediction.get("cache_reused") is True
        false_reuse, unverifiable = False, False
        origin = prediction.get("cache_origin_observation_id")
        if reuse:
            counts["cache_reuse_count"] += 1
            if origin not in cache_references:
                unverifiable = True
                counts["cache_reuse_unverifiable_count"] += 1
            else:
                previous = cache_references[origin]["ground_truth"]
                current = reference["ground_truth"]
                # Matching class alone is insufficient: a different physical
                # instance is still a wrong cache association.
                false_reuse = previous.get("object_instance_id") != current.get("object_instance_id")
                counts["false_cache_reuse_count"] += false_reuse
        latency = prediction.get("latency_ms")
        if latency is not None:
            latency = _finite(latency, "latency_ms")
            latencies.append(latency)
        calls = _finite(prediction.get("api_calls", 0), "api_calls")
        if int(calls) != calls:
            raise ValueError("api_calls must be an integer")
        cost = _finite(prediction.get("estimated_cost_usd", 0), "estimated_cost_usd")
        counts["api_calls"] += int(calls)
        rows.append({"policy": policy, "observation_id": identifier,
            "event_id": reference["event_id"], "session_id": reference["session_id"],
            "frame_id": reference.get("frame_id"), "reference_class": truth,
            "prediction_state": state, "predicted_class": label,
            "prediction_source": prediction.get("prediction_source", "unknown"),
            "local_detection_missing": missing, "track_id": prediction.get("track_id"),
            "cache_reused": reuse, "cache_origin_observation_id": origin,
            "false_cache_reuse": false_reuse, "cache_reuse_unverifiable": unverifiable,
            "latency_ms": latency, "api_calls": int(calls), "estimated_cost_usd": cost,
            "reference_annotation_id": reference["ground_truth"].get("annotation_id"),
            "sample_origin": "synthetic_mock" if synthetic else "human_verified_mock_replay"})
    summary = deepcopy(api_summary or {})
    api_calls_value = _finite(summary.get("api_calls", counts["api_calls"]), "api_calls")
    if int(api_calls_value) != api_calls_value:
        raise ValueError("api_calls must be an integer")
    api_calls = int(api_calls_value)
    cost = _finite(summary.get("estimated_cost_usd", sum(row["estimated_cost_usd"] for row in rows)), "cost")
    events = len({reference["event_id"] for reference in references})
    tp, fp, fn = (counts[key] for key in ("true_positive", "false_positive", "false_negative"))
    metrics = {"policy": policy, "sample_origin": "synthetic_mock" if synthetic else "human_verified_mock_replay",
        "observation_count": len(references), "event_count": events,
        **{key: counts[key] for key in ("true_positive", "false_positive", "false_negative", "true_negative",
            "unknown_count", "local_detection_missing_count", "cache_reuse_count", "false_cache_reuse_count",
            "cache_reuse_unverifiable_count")},
        "precision": tp/(tp+fp) if tp+fp else None,
        "recall": tp/(tp+fn) if tp+fn else None,
        "unknown_rate": counts["unknown_count"]/len(references),
        "api_calls": api_calls, "api_calls_per_event": api_calls/events,
        "api_calls_per_hour": api_calls/(duration/3600), "estimated_cost_usd": cost,
        "cost_is_mock": True, "mean_latency_ms": mean(latencies) if latencies else None,
        "p95_latency_ms": _p95(latencies)}
    return {"schema_version": SCHEMA_VERSION, "metrics": metrics, "predictions": rows,
            "duration_seconds": duration, "unit": "nominated_object_region_observation",
            "cloud_requests": 0, "real_api_performance_measured": False}


def event_final_evaluation(references, predictions, *, duration_seconds, synthetic, policy):
    """Report final outcomes AND detection delay; does not replace frame scoring."""
    prediction_map={row["observation_id"]:row for row in predictions}
    groups={}
    for reference in references:
        groups.setdefault((reference["session_id"],reference["event_id"]),[]).append(reference)
    selected_refs,selected_predictions=[],[]
    for group in groups.values():
        last=group[-1]
        prediction=deepcopy(prediction_map[last["observation_id"]])
        prediction["api_calls"]=sum(prediction_map[row["observation_id"]].get("api_calls",0) for row in group)
        prediction["estimated_cost_usd"]=sum(prediction_map[row["observation_id"]].get("estimated_cost_usd",0.) for row in group)
        first_identified=next((row for row in group if prediction_map[row["observation_id"]]["prediction_state"]=="identified"),None)
        prediction["latency_ms"]=(1000*(first_identified["timestamp_seconds"]-group[0]["timestamp_seconds"])+
            (prediction_map[first_identified["observation_id"]].get("latency_ms") or 0.)) if first_identified else None
        selected_refs.append(last)
        selected_predictions.append(prediction)
    result=evaluate_predictions(selected_refs,selected_predictions,duration_seconds=duration_seconds,
        synthetic=synthetic,policy=policy,cache_reference_pool=references)
    result["unit"]="final_observation_of_each_nominated_event"
    result["latency_definition"]="event_start_to_first_non_UNKNOWN_identification_plus_Mock_provider_time"
    return result


def compare_policies(results):
    by_policy = {result["metrics"]["policy"]: result["metrics"] for result in results}
    if set(by_policy) != set(POLICIES):
        raise ValueError("All three distinct policies are required")
    baseline, adaptive = by_policy["always_per_event"], by_policy["adaptive"]
    saved = baseline["api_calls"] - adaptive["api_calls"]
    quality_decline = (adaptive["true_positive"] < baseline["true_positive"] or
                       adaptive["false_positive"] > baseline["false_positive"] or
                       adaptive["false_negative"] > baseline["false_negative"])
    return {"baseline": "always_per_event", "api_calls_saved": saved,
        "api_call_reduction_fraction": saved/baseline["api_calls"] if baseline["api_calls"] else None,
        "precision_delta": None if adaptive["precision"] is None or baseline["precision"] is None else adaptive["precision"]-baseline["precision"],
        "recall_delta": None if adaptive["recall"] is None or baseline["recall"] is None else adaptive["recall"]-baseline["recall"],
        "unknown_rate_delta": adaptive["unknown_rate"]-baseline["unknown_rate"],
        "quality_decline_in_this_replay": quality_decline,
        "not_evidence_of_real_api_savings_or_accuracy": True}


def load_manifest(path, *, allow_synthetic=False):
    path = local_path(path)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported evaluation manifest")
    synthetic = value.get("sample_origin") == "synthetic"
    if synthetic and not allow_synthetic:
        raise ValueError("Synthetic data requires --allow-synthetic; it is not human Ground Truth")
    if not synthetic and value.get("sample_origin") != "human_verified":
        raise ValueError("sample_origin must be human_verified or explicitly synthetic")
    value["duration_seconds"] = _finite(value.get("duration_seconds"), "duration_seconds", minimum=1e-9)
    rows = value.get("observations")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Manifest observations are required")
    previous = -math.inf
    seen_ids,seen_frames=set(),set()
    for row in rows:
        _reference(row, synthetic=synthetic)
        frame_key=(row["session_id"],row.get("frame_id"))
        if row["observation_id"] in seen_ids or frame_key in seen_frames:
            raise ValueError("Observation IDs and session/frame IDs must be unique")
        if isinstance(row.get("frame_id"),bool) or not isinstance(row.get("frame_id"),int) or row["frame_id"]<0:
            raise ValueError("frame_id must be a nonnegative integer")
        seen_ids.add(row["observation_id"])
        seen_frames.add(frame_key)
        timestamp = _finite(row.get("timestamp_seconds"), "timestamp_seconds")
        if timestamp < previous:
            raise ValueError("Observations must be chronological; do not reorder using Ground Truth")
        previous = row["timestamp_seconds"] = timestamp
        if not synthetic:
            image_path = row.get("image_path")
            image_sha256 = row.get("image_sha256")
            if not image_path or not isinstance(image_sha256, str) or len(image_sha256) != 64:
                raise ValueError("Real replay requires original image_path and image_sha256")
            candidate = local_path(path.parent / image_path)
            if hashlib.sha256(candidate.read_bytes()).hexdigest() != image_sha256.lower():
                raise ValueError("Original image hash does not match manifest")
            row["image_path"] = str(candidate)
    if rows[-1]["timestamp_seconds"]-rows[0]["timestamp_seconds"] > value["duration_seconds"]+1e-9:
        raise ValueError("duration_seconds is shorter than observed time span")
    value["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return value


def write_results(results, destination, *, manifest_digest=""):
    """Create an independent run directory; never append to historic CSVs."""
    root = local_path(destination)
    root.mkdir(parents=True, exist_ok=True)
    run = root / ("verification_eval_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:12])
    run.mkdir(exist_ok=False)
    (run/".gitignore").write_text("*\n", encoding="utf-8")
    metrics = [result["metrics"] for result in results]
    comparison = compare_policies(results)
    document = {"schema_version": SCHEMA_VERSION, "manifest_sha256": manifest_digest,
        "cloud_requests": 0, "api_provider": "mock_only", "metrics": metrics,
        "comparison": comparison, "real_api_performance_measured": False,
        "metric_unit": "nominated_object_region_observation", "results": results}
    final_results=[result["event_final_evaluation"] for result in results if "event_final_evaluation" in result]
    if len(final_results)==3:
        document["event_final_metrics"]=[result["metrics"] for result in final_results]
        document["event_final_comparison"]=compare_policies(final_results)
    for name, fields, rows in (("metrics.csv", METRIC_FIELDS, metrics),
                              ("predictions.csv", ROW_FIELDS, [row for result in results for row in result["predictions"]])):
        with (run/name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    if len(final_results)==3:
        with (run/"event_final_metrics.csv").open("x",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(result["metrics"] for result in final_results)
    with (run/"evaluation.json").open("x", encoding="utf-8") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
    synthetic = any(row["sample_origin"] == "synthetic_mock" for row in metrics)
    report = ["# Offline Object Verification Evaluation", "",
        "**SYNTHETIC PIXELS + MOCK RESPONSES. This is a plumbing test, not measured real-world accuracy or paid API savings.**" if synthetic else
        "**Human-reference, offline Mock replay. No real API requests were made; provider accuracy, latency and billing are not measured.**", "",
        "Unit: one nominated object/region observation. Wrong class contributes both FP and FN; UNKNOWN on a present object contributes FN and abstention. Empty regions need explicit human no-object labels.", "",
        "| Policy | TP / FP / FN | Precision | Recall | UNKNOWN | Calls | Cost (Mock USD) | False cache reuse |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in metrics:
        report.append("| {} | {} / {} / {} | {} | {} | {} | {} | {:.6f} | {} ({} unverifiable) |".format(
            row["policy"], row["true_positive"], row["false_positive"], row["false_negative"], row["precision"],
            row["recall"], row["unknown_count"], row["api_calls"], row["estimated_cost_usd"],
            row["false_cache_reuse_count"], row["cache_reuse_unverifiable_count"]))
    report += ["", "Calls saved relative to always-per-event in this replay: " + str(comparison["api_calls_saved"]),
        "Call reduction fraction: " + str(comparison["api_call_reduction_fraction"]),
        "Quality decline in this replay: " + str(comparison["quality_decline_in_this_replay"]), "",
        "Cache physical-instance IDs are used only by the scorer, never by the recognition policy. An untraceable cache origin is unverifiable, not evidence of safe reuse.", "",
        "Real-world claims require independently human-reviewed labels, representative negatives/occlusions/changes, held-out capture sessions/users/environments, and separately authorized real API evaluation. AI–YOLO agreement is not Ground Truth."]
    if len(final_results)==3:
        report += ["", "## Complementary final-per-event outcomes", "",
            "This additional view scores the last observation of each event and measures time from event start to first identification. It does not replace the frame-level UNKNOWN/FN counts above: waiting for evidence has a real responsiveness cost.", "",
            "| Policy | TP / FP / FN | Recall | UNKNOWN events | Mean time to first identification (ms, Mock) |",
            "| --- | --- | --- | --- | --- |"]
        for result in final_results:
            row=result["metrics"]
            report.append(f"| {row['policy']} | {row['true_positive']} / {row['false_positive']} / {row['false_negative']} | {row['recall']} | {row['unknown_count']} | {row['mean_latency_ms']} |")
        report += ["", "Final-event quality decline in this replay: "+str(document["event_final_comparison"]["quality_decline_in_this_replay"]),
            "Do not choose this aggregation alone to hide early abstentions or delayed recognition."]
    (run/"report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    return run


class _ReplayMockProvider:
    """Independent predeclared responses; no Ground Truth and no transport."""
    is_mock = True
    model = "offline_predeclared_mock"

    def __init__(self, observations):
        self.responses = {(str(row["session_id"]), row["frame_id"]): deepcopy(row.get("mock_response") or
            {"status": "unknown", "object_class": None, "uncertainty": 1.}) for row in observations}
        self.calls = []

    def verify(self, request):
        if any(key in request for key in ("ground_truth", "object_instance_id", "reference_class", "annotation_id")):
            raise ValueError("Reference labels must never be passed to a provider")
        self.calls.append({key: request.get(key) for key in ("request_id", "track_id", "session_id", "frame_id", "event_id")})
        response = deepcopy(self.responses.get((str(request.get("session_id")), request.get("frame_id"))) or
                            {"status": "unknown", "object_class": None, "uncertainty": 1.})
        response.setdefault("usage", {"input_tokens": 0, "output_tokens": 0})
        response.setdefault("model", self.model)
        response["estimated_cost_usd"] = 0.
        return response


class _ReplayClock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now


def _pixels(row, synthetic):
    import cv2
    import numpy as np
    if synthetic:
        # Seed and geometric appearance are explicit policy inputs. They are
        # not derived from the reference class or physical instance identifier.
        seed = int(row.get("image_seed", 1))
        rng = np.random.default_rng(seed)
        frame = np.full((240, 320, 3), 70, dtype=np.uint8)
        patch = rng.integers(25, 235, size=(85, 55, 3), dtype=np.uint8)
        frame[70:155, 95:150] = patch
        return frame
    data = local_path(row["image_path"]).read_bytes()
    if hashlib.sha256(data).hexdigest()!=row.get("image_sha256","").lower():
        raise ValueError("Original image hash does not match manifest")
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Original image could not be decoded")
    return frame


def _policy_inputs(row, frame):
    """Whitelist inputs: no reference labels or physical-instance identifiers."""
    height, width = frame.shape[:2]
    detection = deepcopy(row.get("local_detection"))
    detections = [] if detection is None else [detection]
    if detection is not None:
        if not isinstance(detection, dict) or "bbox_xyxy" not in detection:
            raise ValueError("local_detection must contain a source-pixel bbox_xyxy")
    region = deepcopy(row.get("candidate_region"))
    if region is None:
        region = [max(0, int(width*.2)), max(0, int(height*.15)), min(width, int(width*.65)), min(height, int(height*.9))]
    if len(region) != 4 or any(not isinstance(v, (int,float)) or isinstance(v,bool) or not math.isfinite(v) for v in region):
        raise ValueError("candidate_region must be a finite pixel bbox")
    timestamp = datetime.fromtimestamp(float(row["timestamp_seconds"]), tz=timezone.utc).isoformat()
    meta = {"frame_id": row["frame_id"], "sample_id": row["observation_id"],
        "session_id": row["session_id"], "scene_id": str(row.get("scene_id", row["session_id"])),
        "event_id": row["event_id"], "timestamp_utc": timestamp,
        "camera_status": row.get("camera_status", "CONNECTED"),
        "source_frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}
    yolo = {"model_name": "offline_recorded_yolo26m", "inference_status": row.get("inference_status", "OK"),
        "raw_detections": detections, "inference_ms": row.get("local_inference_ms", 0.), "config": {}}
    pose = {"status": "OK" if row.get("roi_reliable", True) else "UNKNOWN", "landmarks": [],
        "config": {"source_frame_id": row["frame_id"], "source_session_id": row["session_id"],
            "source_frame_sha256": meta["source_frame_sha256"], "reliability_enabled": True}}
    motion = {"camera_motion_status": row.get("camera_motion_status", "STABLE")}
    hand = {"status": "ROI_OK", "rois": [{"hand": "left", "roi_xyxy": region,
        "wrist_xy": row.get("wrist_xy", [(region[0]+region[2])/2, region[3]-10]),
        "inference_status": "OK", "mapping_status": "OK", "mapped_detections": deepcopy(detections)}]} if row.get("roi_reliable", True) else {
            "status": "FULL_FRAME_FALLBACK", "rois": []}
    hand.update(frame_id=row["frame_id"],session_id=row["session_id"],
                source_frame_sha256=meta["source_frame_sha256"])
    return meta, yolo, pose, motion, hand


def _iou(a, b):
    intersection = max(0., min(a[2],b[2])-max(a[0],b[0])) * max(0., min(a[3],b[3])-max(a[1],b[1]))
    union = max(0.,a[2]-a[0])*max(0.,a[3]-a[1])+max(0.,b[2]-b[0])*max(0.,b[3]-b[1])-intersection
    return intersection/union if union else 0.


def _select_object(snapshot, row):
    # The nominated region originates from local candidate selection, never GT.
    target = (row.get("local_detection") or {}).get("bbox_xyxy") or row.get("candidate_region")
    objects = snapshot.get("objects") or []
    if not objects:
        return None
    if target:
        item = max(objects, key=lambda value: _iou(target,value["bbox_xyxy"]))
        return item if _iou(target,item["bbox_xyxy"]) > 0 else None
    return objects[0]


def replay_manifest(manifest, *, policies=POLICIES):
    """Drive the production engine, including its tracker and asynchronous work.

    Waiting for a Mock completion is an offline reproducibility aid only; the
    live camera loop never waits. This replay does not simulate real network
    latency and must not be used to claim real recognition latency.
    """
    if __package__:
        from .verification_engine import AdaptiveVerificationEngine, VerificationConfig
    else:
        from verification_engine import AdaptiveVerificationEngine, VerificationConfig
    synthetic = manifest.get("sample_origin") == "synthetic"
    observations = manifest["observations"]
    frame_to_id = {(str(row["session_id"]), row["frame_id"]): row["observation_id"] for row in observations}
    outputs = []
    for policy in policies:
        provider = _ReplayMockProvider(observations)
        clock = _ReplayClock()
        # This existing replay dataset nominates one object per request; retain
        # its historical evaluation unit. Live verification uses full_frame.
        config = VerificationConfig(enabled=True, image_scope="crop", policy=policy, phone_absence_check=False, hand_key_items_check=False, hourly_call_limit=10000,
            daily_call_limit=10000, max_concurrent=1, max_pending=4)
        engine = AdaptiveVerificationEngine(config, provider=provider, clock=clock)
        predictions, request_origins, completed_responses = [], {}, {}
        previous_calls = 0
        try:
            for row in observations:
                _reference(row, synthetic=synthetic)
                clock.now = _finite(row["timestamp_seconds"], "timestamp_seconds")
                frame = _pixels(row, synthetic)
                meta, yolo, pose, motion, hand = _policy_inputs(row, frame)
                snapshot = engine.process(frame, meta, yolo, pose, motion, hand)
                completed = list(snapshot.get("events") or []) + engine.wait_until_idle(timeout=5.)
                snapshot = engine.snapshot()
                for event in completed:
                    if event.get("event_type") != "verification_result":
                        continue
                    request_id = event["request_id"]
                    request_origins[request_id] = frame_to_id.get((str(event.get("session_id")), event.get("frame_id")))
                    completed_responses[request_id] = event
                item = _select_object(snapshot, row)
                identity = deepcopy((item or {}).get("object_identity") or {})
                # Snapshot objects were copied before a worker could complete.
                # Apply only a result explicitly accepted by the actual engine
                # for that SAME current track/generation, never to another one.
                for event in completed:
                    if (item and event.get("event_type") == "verification_result" and
                        event.get("applied_to_current_track") is True and event.get("track_id") == item.get("track_id") and
                        event.get("generation") == item.get("generation")):
                        result = event.get("result") or {}
                        identity.update(status=event.get("identity_status", "unknown"),
                            object_class=result.get("object_class") if event.get("identity_status") == "confirmed_candidate" else None,
                            source="ai_result", request_id=event["request_id"])
                request_id = identity.get("request_id")
                response = completed_responses.get(request_id, {}).get("result") or {}
                identified = identity.get("status") == "confirmed_candidate" and bool(identity.get("object_class"))
                current_calls = len(provider.calls)
                predictions.append({"observation_id": row["observation_id"],
                    "prediction_state": "identified" if identified else "unknown",
                    "predicted_class": identity.get("object_class") if identified else None,
                    "prediction_source": identity.get("source", "no_local_candidate"),
                    "local_detection_missing": row.get("local_detection") is None,
                    "track_id": (item or {}).get("track_id"),
                    "cache_reused": identity.get("source") == "ai_track_cache",
                    "cache_origin_observation_id": request_origins.get(request_id),
                    "latency_ms": response.get("latency_ms", row.get("local_inference_ms", 0.)),
                    "api_calls": current_calls-previous_calls, "estimated_cost_usd": 0.})
                previous_calls = current_calls
            evaluation=evaluate_predictions(observations,predictions,
                duration_seconds=manifest["duration_seconds"], synthetic=synthetic, policy=policy,
                api_summary={"api_calls": len(provider.calls), "estimated_cost_usd": 0.})
            evaluation["event_final_evaluation"]=event_final_evaluation(observations,predictions,
                duration_seconds=manifest["duration_seconds"],synthetic=synthetic,policy=policy)
            outputs.append(evaluation)
        finally:
            engine.close()
    return outputs


def demo_manifest():
    """Predeclared synthetic references and Mock responses, never human GT."""
    rows = []
    # Repeated events 1/2 show a continuous physical object across event IDs.
    # A conflicting high-confidence class and a differently textured replaced
    # object test invalidation; a blank/missing-local interval tests abstention.
    scenarios = [
        ("event-1", "cell phone", .62, 11, "cell phone", "cell phone", "instance-a", 7),
        ("event-2", "cell phone", .62, 11, "cell phone", "cell phone", "instance-a", 7),
        ("event-3", "bottle", .96, 11, "cell phone", "cell phone", "instance-a", 5),
        ("event-4", "camera", .55, 83, "camera", "camera", "instance-b", 7),
        ("event-5", None, None, 2, None, None, None, 5),
        ("event-6", "cell phone", .63, 11, "cell phone", "cell phone", "instance-c", 7),
    ]
    for event, local_class, confidence, seed, response_class, truth_class, instance, count in scenarios:
        for _ in range(count):
            index = len(rows)+1
            rows.append({"observation_id": "synthetic-"+str(index), "event_id": event,
                "session_id": "synthetic-session", "scene_id": "synthetic-scene", "frame_id": index,
                "timestamp_seconds": (index-1)*.25, "image_seed": seed,
                "candidate_region": [70,45,185,195], "roi_reliable": local_class is not None,
                "local_detection": None if local_class is None else {"class_name":local_class,
                    "class_id":67 if local_class=="cell phone" else 39 if local_class=="bottle" else 80,
                    "confidence":confidence,"bbox_xyxy":[95,70,150,155]},
                "mock_response": {"status":"confirmed_candidate" if response_class else "unknown",
                    "object_class":response_class,"uncertainty":.05 if response_class else 1.},
                "ground_truth":{"object_class":truth_class,"object_instance_id":instance,
                    "no_object":truth_class is None,"label_status":"SYNTHETIC","source":"synthetic",
                    "annotation_id":"synthetic-reference-"+str(index)}})
    return {"schema_version":SCHEMA_VERSION,"sample_origin":"synthetic",
        "duration_seconds":len(rows)*.25,"observations":rows}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest",type=Path)
    group.add_argument("--demo",action="store_true",help="Generated synthetic pixels + predeclared Mock responses only")
    parser.add_argument("--allow-synthetic",action="store_true")
    parser.add_argument("--output-dir",type=Path,default=Path("data/Camera/cameraActivityDataCollection/verification/evaluations"))
    args=parser.parse_args(argv)
    manifest=demo_manifest() if args.demo else load_manifest(args.manifest,allow_synthetic=args.allow_synthetic)
    outputs=replay_manifest(manifest)
    run=write_results(outputs,args.output_dir,manifest_digest=manifest.get("manifest_sha256","synthetic_demo"))
    print("Offline Mock evaluation saved: "+str(run))
    print("Synthetic/demo metrics are not real-world accuracy or paid API savings. Cloud requests: 0.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
