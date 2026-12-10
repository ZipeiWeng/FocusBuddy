"""Selected same-frame AI comparison evidence and independent human review.

No camera, model, network, key access or training. Pixels are held in a bounded
RAM ring; only explicitly enabled experiment result-source frames are saved.
These local experiment samples are not an authorised training dataset.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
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


VERSION = "verification_trial_v1"
LABELS = {"1": "cell phone", "2": "camera", "3": "bottle", "4": "other", "0": "no_object", "u": "uncertain"}
POLICIES = ("local_only", "ai_candidate_only", "adaptive_live")


def _utc():
    return datetime.now(timezone.utc).isoformat()


def _write(path, value):
    path = local_path(path)
    temporary = path.with_name(path.name + ".tmp_" + uuid4().hex)
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def canonical_label(label):
    if not isinstance(label, str) or not label.strip():
        return None
    normalized = label.strip().casefold().replace("_", " ")
    if normalized in ("cell phone", "phone", "mobile phone", "smartphone", "mobile", "telephone"):
        return "cell phone"
    if normalized in ("camera", "action camera", "digital camera", "dji camera", "dji action camera"):
        return "camera"
    if normalized in ("bottle", "water bottle", "drink bottle"):
        return "bottle"
    return "other"


def _box(value):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
        return None
    return list(value) if value[2] > value[0] and value[3] > value[1] else None


def _iou(a, b):
    area = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    total = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-area
    return area/total if total else 0.


def _local_prediction(source, target):
    if target is None:
        return {"status": "unknown", "raw_class": None, "class": None, "reason": "target_box_missing"}
    matching = []
    for detection in source.get("detections", []):
        box = _box(detection.get("bbox_xyxy"))
        confidence = detection.get("confidence")
        if (box is not None and _iou(box, target) >= .3 and isinstance(confidence, (float, int))
                and not isinstance(confidence, bool) and math.isfinite(confidence)):
            matching.append(detection)
    item = max(matching, key=lambda d: d["confidence"], default=None)
    return {"status": "identified" if item else "unknown", "raw_class": item.get("class_name") if item else None,
            "class": canonical_label(item.get("class_name")) if item else None,
            "confidence": item.get("confidence") if item else None,
            "bbox_xyxy": item.get("bbox_xyxy") if item else None,
            "reason": "strongest_same_source_overlap" if item else "no_overlapping_local_detection"}


class VerificationTrialRecorder:
    def __init__(self, root, session_id, *, enabled=True, max_samples=12, buffer_frames=300,
                 max_buffer_bytes=64*1024*1024, comparison_renderer=None):
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("A trial session is required")
        for value in (max_samples, buffer_frames, max_buffer_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Trial limits must be positive integers")
        self.root, self.session_id, self.enabled = local_path(root), session_id, enabled is True
        self.max_samples, self.buffer_frames, self.max_buffer_bytes = max_samples, buffer_frames, max_buffer_bytes
        if comparison_renderer is not None and not callable(comparison_renderer):
            raise ValueError("Comparison renderer must be callable")
        self.comparison_renderer = comparison_renderer
        self.directory = None
        self._frames, self._bytes = OrderedDict(), 0
        self._records, self._seen = [], set()
        self._observations, self._saved = 0, 0
        self._closed, self._errors, self._last_stats = False, [], {}
        self._generated = _utc()

    def _ensure(self):
        if self.directory is None:
            self.root.mkdir(parents=True, exist_ok=True)
            self.directory = self.root / ("verification_trial_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:10])
            self.directory.mkdir(exist_ok=False)
            (self.directory / ".gitignore").write_text("*\n", encoding="utf-8")

    @staticmethod
    def _key(meta):
        return str(meta.get("session_id", "")), meta.get("frame_id"), meta.get("sample_id")

    def observe(self, original, meta, raw_yolo, visual):
        if not self.enabled or self._closed:
            return self.state()
        import numpy as np
        if not isinstance(original, np.ndarray) or original.dtype != np.uint8 or original.ndim != 3 or original.shape[2] != 3:
            raise ValueError("Trial source must be unannotated uint8 BGR pixels")
        identity = {**meta, "sample_id": meta.get("sample_id") or (visual or {}).get("sample_id")}
        if identity.get("session_id") != self.session_id:
            raise ValueError("Trial source session does not match")
        digest = hashlib.sha256(original.tobytes()).hexdigest()
        if meta.get("source_frame_sha256", digest) != digest:
            raise ValueError("Trial pixels do not match source SHA256")
        key = self._key(identity)
        detections = deepcopy(raw_yolo.get("raw_detections") or [])
        for roi in ((visual or {}).get("hand_roi") or {}).get("rois", []):
            detections.extend(deepcopy(roi.get("mapped_detections") or []))
        source = {"image": original.copy(), "meta": {k: identity.get(k) for k in
                  ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}, "pixel_sha256": digest,
                  "detections": detections, "yolo_status": raw_yolo.get("inference_status"),
                  "model_name": raw_yolo.get("model_name"),
                  "raw_yolo": deepcopy({k: v for k, v in raw_yolo.items() if k != "annotated_frame"}),
                  "visual": deepcopy({k: (visual or {}).get(k) for k in ("pose", "motion", "hand_roi", "screen_roi", "yolo_fps", "pose_fps")})}
        if key in self._frames:
            self._bytes -= self._frames.pop(key)["image"].nbytes
        self._frames[key] = source
        self._bytes += source["image"].nbytes
        while self._frames and (len(self._frames) > self.buffer_frames or self._bytes > self.max_buffer_bytes):
            self._bytes -= self._frames.popitem(last=False)[1]["image"].nbytes
        self._observations += 1
        verification = (visual or {}).get("verification") or {}
        self._last_stats = deepcopy(verification.get("stats") or self._last_stats)
        return self.record_events(verification.get("events", []))

    def record_events(self, events):
        if not self.enabled:
            return self.state()
        for event in events or []:
            if event.get("event_type") != "verification_result":
                continue
            identifier = event.get("request_id")
            if not isinstance(identifier, str) or not identifier or identifier in self._seen:
                continue
            self._seen.add(identifier)
            # IDs, not the arrival frame or nearest timestamp, select pixels.
            source = self._frames.get(self._key(event))
            target = _box(event.get("target_bbox_xyxy"))
            result = deepcopy(event.get("result") or {})
            # Scene-level scalar labels are intentionally null. Keep the full
            # scene in the original event, but score only this nominated target
            # using its own spatially matched evidence and application state.
            primary = next((item for item in event.get("target_results", [])
                            if item.get("track_id") == event.get("track_id") and
                            item.get("generation") == event.get("generation")), None)
            if primary is not None:
                result = deepcopy(primary.get("result") or {})
            candidate = result.get("object_class") if result.get("status") == "confirmed_candidate" else None
            localized = event.get("scope", "object") == "object"
            application = primary if primary is not None else event
            recorded_identity = deepcopy(application.get("object_identity") or {})
            final_label = (recorded_identity.get("object_class") if recorded_identity else candidate)
            accepted = (localized and application.get("identity_status") == "confirmed_candidate"
                        and application.get("applied_to_current_track") is True and final_label is not None)
            record = {"request_id": identifier, "event": deepcopy(event), "target_bbox_xyxy": target,
                "source_status": "AVAILABLE" if source else "SOURCE_EVICTED_OR_MISSING",
                "source": None, "local_prediction": _local_prediction(source or {}, target),
                "ai_candidate_prediction": {"status": "identified" if candidate and localized else "unknown",
                    "raw_class": candidate, "class": canonical_label(candidate) if candidate and localized else None},
                "adaptive_prediction": {"status": "identified" if accepted else "unknown",
                    "raw_class": final_label if accepted else None, "class": canonical_label(final_label) if accepted else None},
                "scope_is_localized_object": localized, "human_label": None}
            self._ensure()
            if source and self._saved < self.max_samples:
                import cv2
                name = f"source_{len(self._records):04d}_frame_{event.get('frame_id')}.png"
                ok, encoded = cv2.imencode(".png", source["image"])
                if not ok:
                    record["source_status"] = "PNG_ENCODING_ERROR"
                else:
                    data = encoded.tobytes()
                    with (self.directory / name).open("xb") as stream:
                        stream.write(data)
                    record["source"] = {**source["meta"], "image_path": name,
                        "image_sha256": hashlib.sha256(data).hexdigest(), "source_frame_sha256": source["pixel_sha256"],
                        "frame_width": int(source["image"].shape[1]), "frame_height": int(source["image"].shape[0]),
                        "original_yolo_model": source["model_name"], "original_yolo_status": source["yolo_status"],
                        "raw_yolo": source["raw_yolo"], "all_local_detections": source["detections"]}
                    self._saved += 1
                    if self.comparison_renderer is not None:
                        try:
                            identity = {"status": "confirmed_candidate" if accepted else "unknown",
                                "object_class": final_label if accepted else None, "ai_candidate": candidate,
                                "source": "ai_result", "ai_status": result.get("status"),
                                "uncertainty": result.get("uncertainty"), "label_verification": "PSEUDO_LABEL",
                                "identity_authority": "ai" if accepted else None,
                                "ai_adopted": accepted, "is_ground_truth": False}
                            if recorded_identity:
                                identity.update(recorded_identity)
                            updated_visual = deepcopy(source["visual"])
                            updated_visual["verification"] = {"status": "source_frame_result",
                                "session_id": event.get("session_id"), "frame_id": event.get("frame_id"),
                                "sample_id": event.get("sample_id"), "timestamp_utc": event.get("timestamp_utc"),
                                "backend": "mock" if (event.get("result") or {}).get("is_mock") else "openai", "objects": [{
                                "track_id": event.get("track_id"), "bbox_xyxy": target,
                                "session_id": event.get("session_id"),
                                "status": identity["status"], "object_class": identity["object_class"],
                                "object_identity": identity, "last_ai_result": {**result, "frame_id": event.get("frame_id")},
                                "cache_frame_id": event.get("frame_id")}], "events": [deepcopy(event)],
                                "stats": deepcopy(self._last_stats)}
                            if isinstance(event.get("scene_annotation"), dict):
                                updated_visual["verification"]["scene_annotation"] = deepcopy(event["scene_annotation"])
                                updated_visual["verification"]["image_scope"] = "full_frame"
                            comparison = self.comparison_renderer(source["image"].copy(), source["raw_yolo"],
                                                                  source["meta"], updated_visual)
                            comparison_ok, comparison_png = cv2.imencode(".png", comparison)
                            if not comparison_ok:
                                raise ValueError("Comparison PNG encoding failed")
                            comparison_data = comparison_png.tobytes()
                            comparison_name = name.replace(".png", "_comparison.png")
                            with (self.directory / comparison_name).open("xb") as stream:
                                stream.write(comparison_data)
                            record["comparison"] = {"image_path": comparison_name,
                                "image_sha256": hashlib.sha256(comparison_data).hexdigest(),
                                "source_frame_id": event.get("frame_id"), "ai_request_source_frame_id": event.get("frame_id")}
                        except Exception as error:
                            record["comparison_error"] = type(error).__name__
                            self._errors.append({"request_id": identifier, "code": "comparison_render_failed", "type": type(error).__name__})
            elif source:
                record["source_status"] = "SAMPLE_LIMIT_REACHED"
            self._records.append(record)
            with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        if self.directory:
            self._manifest()
        return self.state()

    def _manifest(self):
        labels_path = self.directory / "human_labels.json"
        labels = json.loads(labels_path.read_text(encoding="utf-8")).get("labels", {}) if labels_path.exists() else {}
        _write(self.directory / "manifest.json", {"schema_version": VERSION, "session_id": self.session_id,
            "created_at_utc": self._generated, "updated_at_utc": _utc(), "closed": self._closed,
            "experiment_samples_not_training_authorization": True,
            "human_ground_truth_available": any(value.get("label_status") == "HUMAN_VERIFIED" for value in labels.values()),
            "continuous_raw_video_saved": False, "source_frames_saved": self._saved,
            "source_observations": self._observations, "request_results": len(self._records),
            "max_samples": self.max_samples, "buffer_frames": self.buffer_frames,
            "max_buffer_bytes": self.max_buffer_bytes, "records": self._records,
            "verification_stats": self._last_stats, "errors": self._errors,
            "taxonomy": list(LABELS.values()), "scoring_unit": "selected_request_origin_nominated_object_region"})

    def state(self):
        return {"enabled": self.enabled, "directory": str(self.directory) if self.directory else None,
                "manifest_path": str(self.directory / "manifest.json") if self.directory else None,
                "report_path": str(self.directory / "report.md") if self.directory else None,
                "source_frames_saved": self._saved, "request_results": len(self._records),
                "buffered_frames": len(self._frames), "buffer_bytes": self._bytes,
                "closed": self._closed, "errors": deepcopy(self._errors)}

    def close(self, events=()):
        if self._closed:
            return self.state()
        self.record_events(events)
        self._closed = True
        if self.directory:
            self._manifest()
            write_trial_report(self.directory)
        self._frames.clear()
        self._bytes = 0
        return self.state()


def _manifest(directory):
    directory = local_path(directory)
    value = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if value.get("schema_version") != VERSION:
        raise ValueError("Unsupported comparison trial manifest")
    return directory, value


def record_human_label(directory, request_id, label, *, reviewer="local-user", object_name=None):
    if label not in LABELS.values() or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("An explicit benchmark label and reviewer are required")
    directory, manifest = _manifest(directory)
    record = next((r for r in manifest["records"] if r["request_id"] == request_id), None)
    if record is None or record.get("source_status") != "AVAILABLE" or not record.get("source"):
        raise ValueError("Only an available original source frame can receive a human label")
    path = directory / record["source"]["image_path"]
    if path.resolve().parent != directory.resolve():
        raise ValueError("Invalid trial image path")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["source"]["image_sha256"]:
        raise ValueError("Human review source image hash mismatch")
    labels_path = directory / "human_labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8")) if labels_path.exists() else {"schema_version": VERSION, "labels": {}, "audit": []}
    labels["audit"].append({"request_id": request_id, "previous": deepcopy(labels["labels"].get(request_id)),
                            "updated_at_utc": _utc(), "reviewer": reviewer})
    labels["labels"][request_id] = {"label": label, "reviewer": reviewer, "source": "human",
        "label_status": "UNASSESSABLE" if label == "uncertain" else "HUMAN_VERIFIED",
        "reviewed_at_utc": _utc(), "image_sha256": record["source"]["image_sha256"]}
    if object_name is not None:
        if not isinstance(object_name, str) or not object_name.strip() or len(object_name) > 100:
            raise ValueError("Human object name must be a bounded nonempty string")
        labels["labels"][request_id]["object_name"] = object_name.strip()
    _write(labels_path, labels)
    manifest["human_ground_truth_available"] = any(value.get("label_status") == "HUMAN_VERIFIED" for value in labels["labels"].values())
    manifest["human_label_count"] = len(labels["labels"])
    _write(directory / "manifest.json", manifest)
    return labels["labels"][request_id]


def score_trial(directory):
    directory, manifest = _manifest(directory)
    label_path = directory / "human_labels.json"
    labels = json.loads(label_path.read_text(encoding="utf-8"))["labels"] if label_path.exists() else {}
    metrics = {p: {"reviewed_count": 0, "correct": 0, "true_positive": 0, "false_positive": 0,
                   "false_negative": 0, "unknown_count": 0} for p in POLICIES}
    rows, unavailable, uncertain, unreviewed, unlocalized = [], 0, 0, 0, 0
    calls, costs, latencies = 0, [], []
    for record in manifest["records"]:
        result = record["event"].get("result") or {}
        calls += 1
        cost, latency = result.get("estimated_cost_usd"), result.get("latency_ms")
        if isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0:
            costs.append(cost)
        if isinstance(latency, (int, float)) and math.isfinite(latency) and latency >= 0:
            latencies.append(latency)
        if record.get("source_status") != "AVAILABLE":
            unavailable += 1
            continue
        if not record.get("scope_is_localized_object"):
            unlocalized += 1
            continue
        label = labels.get(record["request_id"])
        if not label:
            unreviewed += 1
            continue
        if label.get("label_status") != "HUMAN_VERIFIED" or label.get("label") == "uncertain":
            uncertain += 1
            continue
        if label.get("image_sha256") != record["source"]["image_sha256"]:
            raise ValueError("Human label no longer matches the reviewed source")
        image_path = directory / record["source"]["image_path"]
        if image_path.resolve().parent != directory.resolve() or hashlib.sha256(image_path.read_bytes()).hexdigest() != label["image_sha256"]:
            raise ValueError("Reviewed source image was changed or moved")
        truth = label["label"]
        if truth not in set(LABELS.values())-{"uncertain"}:
            raise ValueError("Invalid reviewed class")
        for policy, field in zip(POLICIES, ("local_prediction", "ai_candidate_prediction", "adaptive_prediction")):
            prediction = record[field]
            predicted = prediction.get("class") if prediction.get("status") == "identified" else None
            m = metrics[policy]
            m["reviewed_count"] += 1
            m["correct"] += predicted == truth
            if predicted is None:
                m["unknown_count"] += 1
                m["false_negative"] += truth != "no_object"
            elif predicted == truth:
                m["true_positive"] += 1
            else:
                m["false_positive"] += 1
                m["false_negative"] += truth != "no_object"
            rows.append({"request_id": record["request_id"], "frame_id": record["event"].get("frame_id"),
                "policy": policy, "human_class": truth, "predicted_class": predicted,
                "raw_class": prediction.get("raw_class"), "unknown": predicted is None,
                "correct": predicted == truth, "reviewer": label["reviewer"]})
    for value in metrics.values():
        count, tp, fp, fn = value["reviewed_count"], value["true_positive"], value["false_positive"], value["false_negative"]
        value.update(accuracy=value["correct"]/count if count else None,
                     precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                     unknown_rate=value["unknown_count"]/count if count else None)
    before, after = metrics["local_only"]["accuracy"], metrics["adaptive_live"]["accuracy"]
    return {"schema_version": VERSION, "metrics": metrics, "rows": rows,
        "accuracy_change_percentage_points": 100*(after-before) if before is not None and after is not None else None,
        "completed_provider_results": calls, "network_attempts_reported": sum(r["event"].get("result", {}).get("network_request_attempted") is True for r in manifest["records"]),
        "available_cost_total_usd": sum(costs), "cost_unknown_result_count": calls-len(costs),
        "mean_api_latency_ms": mean(latencies) if latencies else None,
        "source_unavailable_count": unavailable, "unlocalized_region_count": unlocalized,
        "human_uncertain_count": uncertain, "human_unreviewed_count": unreviewed,
        "failed_or_unavailable_result_count": sum(r["event"].get("result", {}).get("status") in ("error", "unavailable") for r in manifest["records"]),
        "stale_result_count": sum(r["event"].get("applied_to_current_track") is not True for r in manifest["records"]),
        "not_full_frame_detection_map": True, "selected_reviewed_events_only": True,
        "ai_candidates_are_ground_truth": False}


def _specific_class(value):
    if not isinstance(value, str):
        return None
    name = " ".join(value.strip().casefold().replace("_", " ").split())
    if name in ("", "other", "others", "unknown", "uncertain", "no object", "no_object"):
        return None
    aliases = {"phone": "cell phone", "mobile phone": "cell phone", "smartphone": "cell phone",
               "water bottle": "bottle", "drink bottle": "bottle", "laptop computer": "laptop",
               "notebook computer": "laptop", "computer monitor": "monitor", "television": "tv"}
    return aliases.get(name, name)


def score_specific_classes(directory, *, validated_coarse=None):
    """Exact user-named classes; never merge laptop/TV into an 'other' success.

    Reuse the existing hash/provenance validation and eligibility, but evaluate
    raw model names. UNKNOWN counts as non-correct in overall accuracy, while
    conditional precision and output coverage remain separately visible.
    """
    directory, manifest = _manifest(directory)
    coarse = validated_coarse if validated_coarse is not None else score_trial(directory)
    label_file = directory / "human_labels.json"
    labels = json.loads(label_file.read_text(encoding="utf-8")).get("labels", {}) if label_file.exists() else {}
    eligible = {row["request_id"] for row in coarse["rows"]}
    metrics = {policy: {"evaluated_count": 0, "correct": 0, "wrong_class": 0, "unknown_count": 0}
               for policy in POLICIES}
    rows, excluded = [], []
    for record in manifest["records"]:
        request_id = record["request_id"]
        if request_id not in eligible:
            continue
        label = labels[request_id]
        truth = _specific_class(label.get("object_name"))
        if truth is None:
            excluded.append(request_id)
            continue
        for policy, field in zip(POLICIES, ("local_prediction", "ai_candidate_prediction", "adaptive_prediction")):
            prediction = record[field]
            predicted = _specific_class(prediction.get("raw_class")) if prediction.get("status") == "identified" else None
            correct = predicted is not None and predicted == truth
            values = metrics[policy]
            values["evaluated_count"] += 1
            values["correct"] += correct
            values["unknown_count"] += predicted is None
            values["wrong_class"] += predicted is not None and not correct
            rows.append({"request_id": request_id, "frame_id": record["event"].get("frame_id"),
                         "policy": policy, "human_object_name": label["object_name"], "human_class": truth,
                         "predicted_class": predicted, "raw_class": prediction.get("raw_class"),
                         "correct": correct, "unknown": predicted is None, "reviewer": label["reviewer"]})
    for values in metrics.values():
        count, correct, wrong = values["evaluated_count"], values["correct"], values["wrong_class"]
        values.update(accuracy=correct/count if count else None,
                      precision=correct/(correct+wrong) if correct+wrong else None,
                      recall=correct/count if count else None,
                      output_coverage=(count-values["unknown_count"])/count if count else None,
                      false_positive=wrong, false_negative=count-correct,
                      unknown_rate=values["unknown_count"]/count if count else None)
    before = metrics["local_only"]["accuracy"]
    after = metrics["adaptive_live"]["accuracy"]
    return {"schema_version": "verification_specific_class_evaluation_v1", "metrics": metrics, "rows": rows,
            "accuracy_change_percentage_points": 100*(after-before) if before is not None and after is not None else None,
            "unspecified_human_class_excluded": len(excluded), "excluded_request_ids": excluded,
            "duplicate_frames_are_not_independent_objects": True, "selected_reviewed_samples_only": True}


def write_trial_report(directory):
    directory = local_path(directory)
    score = score_trial(directory)
    specific = score_specific_classes(directory, validated_coarse=score)
    _write(directory / "specific_class_evaluation.json", specific)
    specific_fields = ["request_id", "frame_id", "policy", "human_object_name", "human_class",
                       "predicted_class", "raw_class", "correct", "unknown", "reviewer"]
    with (directory / "specific_class_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=specific_fields)
        writer.writeheader(); writer.writerows(specific["rows"])
    _write(directory / "evaluation.json", score)
    fields = ["request_id", "frame_id", "policy", "human_class", "predicted_class", "raw_class", "unknown", "correct", "reviewer"]
    with (directory / "reviewed_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(score["rows"])
    report = ["# Same-frame Local / AI Comparison", "", "AI suggestions are not Ground Truth. Only independently human-reviewed original frames enter scoring.", "",
        "Scope: selected request-origin nominated objects; coarse classes: cell phone / camera / bottle / other / no object. This is not all-object detection accuracy or mAP, and uncertain-trigger selection can bias this small sample.", "",
        "| Policy | Reviewed | Correct | Accuracy | Precision | Recall | UNKNOWN |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if specific["metrics"]["local_only"]["evaluated_count"]:
        detail = ["## Primary: specific human-named object classes", "",
            "TV, monitor and laptop are distinct here. Generic 'other' is excluded from this exact-name comparison; near-duplicate frames remain correlated observations, not independent objects.", "",
            "| Policy | Evaluated | Correct | Wrong class | UNKNOWN | Overall accuracy |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for policy, values in specific["metrics"].items():
            detail.append(f"| {policy} | {values['evaluated_count']} | {values['correct']} | {values['wrong_class']} | {values['unknown_count']} | {100*values['accuracy']:.2f}% |")
        detail += ["", f"Adaptive minus local: {specific['accuracy_change_percentage_points']:+.2f} percentage points on these selected observations only.", "",
                   "UNKNOWN counts as non-correct in overall accuracy. Perfect precision among a single accepted answer is not perfect overall accuracy.", "",
                   "## Secondary: coarse phone / camera / bottle / other classification", "",
                   "These coarse results merge laptop/TV/keyboard/bowl into 'other' and cannot be read as fine-grained object identification accuracy.", ""]
        report[4:4] = detail
    for policy, values in score["metrics"].items():
        number = lambda key: "Not evaluated" if values[key] is None else f"{values[key]:.3f}"
        report.append(f"| {policy} | {values['reviewed_count']} | {values['correct']} | {number('accuracy')} | {number('precision')} | {number('recall')} | {values['unknown_count']} |")
    delta = score["accuracy_change_percentage_points"]
    report += ["", "Accuracy change (adaptive live minus local): " + ("NOT EVALUATED: independent human labels required." if delta is None else f"{delta:+.2f} percentage points on this selected reviewed sample only."), "",
        "ai_candidate_only scores the AI suggestion separately; adaptive_live scores the application/identity status recorded at capture time. The current AI-preferred policy adopts a clear, spatially matched, valid AI answer even when YOLO disagrees; uncertain, stale/unapplied or unlocalized results remain UNKNOWN. Older recordings may use the previous conservative conflict policy and are not retroactively relabeled. AI adoption is an operational decision, not human ground truth.", "",
        f"Completed provider results: {score['completed_provider_results']}; reported network attempts: {score['network_attempts_reported']}; available estimated cost: ${score['available_cost_total_usd']:.6f}; results with unknown cost: {score['cost_unknown_result_count']}.",
        f"Unavailable source frames: {score['source_unavailable_count']}; unlocalized regions excluded: {score['unlocalized_region_count']}; uncertain human labels excluded: {score['human_uncertain_count']}; not reviewed: {score['human_unreviewed_count']}.",
        f"Error/unavailable responses retained: {score['failed_or_unavailable_result_count']}; stale/unapplied responses: {score['stale_result_count']}.", "",
        "Images are local experiment evidence, not consent for training or cross-user sharing. No model training is performed."]
    (directory / "report.md").write_text("\n".join(report)+"\n", encoding="utf-8")
    return score


def _already_reviewed(directory, record):
    path = directory / "human_labels.json"
    try:
        label = json.loads(path.read_text(encoding="utf-8")).get("labels", {}).get(record["request_id"], {})
        return (label.get("source") == "human" and label.get("label_status") in ("HUMAN_VERIFIED", "UNASSESSABLE")
                and label.get("image_sha256") == record.get("source", {}).get("image_sha256"))
    except (OSError, ValueError, TypeError):
        return False


def review_trial(directory, *, reviewer="local-user", resume=False):
    """Blind review: only original pixels, neutral target box and key legend."""
    import cv2
    import numpy as np
    directory, manifest = _manifest(directory)
    window = "FocusBuddy independent original-frame review"
    try:
        for index, record in enumerate(manifest["records"]):
            if record.get("source_status") != "AVAILABLE" or not record.get("source") or not record.get("scope_is_localized_object"):
                continue
            if resume and _already_reviewed(directory, record):
                continue
            source = record["source"]
            data = (directory/source["image_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != source["image_sha256"]:
                raise ValueError("Review image SHA mismatch")
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Review image cannot be decoded")
            shown = image.copy()
            target = _box(record.get("target_bbox_xyxy"))
            if target:
                cv2.rectangle(shown, tuple(round(x) for x in target[:2]), tuple(round(x) for x in target[2:]), (255, 255, 255), 1)
            width = max(820, shown.shape[1]*2)
            scaled = cv2.resize(shown, (width, round(shown.shape[0]*width/shown.shape[1])))
            title = np.zeros((76, width, 3), np.uint8)
            for i, text in enumerate((f"Review original {index+1}/{len(manifest['records'])} | source frame {record['event'].get('frame_id')}",
                "Target box only: 1 phone | 2 camera | 3 bottle | 4 other | 0 no object", "U uncertain/occluded | Q stop | No AI/YOLO label is shown")):
                cv2.putText(title, text, (8, 20+i*23), cv2.FONT_HERSHEY_SIMPLEX, .48, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.imshow(window, np.vstack((title, scaled)))
            while True:
                key = cv2.waitKey(100) & 0xff
                if resume and _already_reviewed(directory, record):
                    break
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    return write_trial_report(directory)
                value = chr(key).lower() if key < 128 else ""
                if value in LABELS:
                    record_human_label(directory, record["request_id"], LABELS[value], reviewer=reviewer)
                    break
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass
    return write_trial_report(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", required=True, type=Path)
    parser.add_argument("--reviewer", default="local-user")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Skip reviewed samples and accept explicit labels saved from chat review")
    args = parser.parse_args(argv)
    result = write_trial_report(args.review) if args.report_only else review_trial(args.review, reviewer=args.reviewer, resume=args.resume)
    specific = score_specific_classes(args.review)
    primary = specific if specific["metrics"]["local_only"]["evaluated_count"] else result
    print(json.dumps({"metric_scope": "specific_human_named_classes" if primary is specific else "coarse_categories",
                      "accuracy_change_percentage_points": primary["accuracy_change_percentage_points"],
                      "metrics": primary["metrics"], "report": str(local_path(args.review)/"report.md")}, indent=2))


if __name__ == "__main__":
    main()
