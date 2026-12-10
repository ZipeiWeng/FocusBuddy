"""Offline, class-blind human review of whole-frame Local / AI experiments.

This module never opens a camera or API. Candidate-union classification metrics
are explicitly distinct from detection recall over complete manual ground truth.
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
import re
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import BOX_ALIASES
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import BOX_ALIASES


VERSION = "verification_scene_review_v1"
EVALUATION_VERSION = "verification_scene_evaluation_v2"
MATCHING_RULE = "highest_iou_then_confidence_class_independent_v2"
CLASS_ALIASES_VERSION = "camera_object_aliases_v4"
CLASS_ALIASES = {"phone": "cell phone", "mobile phone": "cell phone", "smartphone": "cell phone",
    "water bottle": "bottle", "drink bottle": "bottle", "dji camera": "camera",
    "action camera": "camera", "digital camera": "camera", "computer monitor": "monitor",
    "computer mouse": "mouse", "mug": "cup", "laptop computer": "laptop",
    "notebook computer": "laptop", "television": "tv", "television set": "tv",
    "computer keyboard": "keyboard", "plastic water bottle": "bottle", "plastic bottle": "bottle", "person hand": "hand",
    "office chair": "chair", "desk lamp": "lamp", **dict.fromkeys(BOX_ALIASES, "box")}


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp_" + uuid4().hex)
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


def _box(value, size=None):
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    values = [_number(v) for v in value]
    if any(v is None for v in values) or values[2] <= values[0] or values[3] <= values[1]:
        return None
    if size and not (0 <= values[0] < values[2] <= size[0] and 0 <= values[1] < values[3] <= size[1]):
        return None
    return values


def _iou(a, b):
    area = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    total = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-area
    return area/total if total else 0.


def normalize_class(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 100 or any(ord(c) < 32 for c in value):
        raise ValueError("Use a nonempty, bounded object name")
    value = " ".join(value.strip().casefold().replace("_", " ").split())
    synonyms = {**CLASS_ALIASES, "no object": "no_object", "none": "no_object",
                "uncertain": "uncertain", "unknown": "uncertain"}
    return synonyms.get(value, value)


def _letter(index):
    value = ""
    while True:
        index, remainder = divmod(index, 26)
        value = chr(65+remainder) + value
        if index == 0:
            return value
        index -= 1


def _structured_scene_usable(result, observed):
    """Global object uncertainty differs from a failed/incomplete API response.

    The provider emits observations only after a completed, parsed structured
    response. Retain this derivation explicitly; do not infer success from a
    root UNKNOWN or from a non-null candidate name alone.
    """
    failure_reasons = {"incomplete_response", "model_refusal", "invalid_structured_response",
        "request_cancelled", "provider_worker_error", "provider_or_result_error", "network_or_provider_error"}
    return bool(result.get("status") in ("confirmed_candidate", "ambiguous", "unknown") and
                result.get("response_status", "completed") == "completed" and
                not result.get("error_code") and result.get("reason") not in failure_reasons and
                isinstance(observed, list) and observed and all(isinstance(item, dict) for item in observed))


def _stage(event):
    explicit = event.get("stage_id", event.get("test_action_stage"))
    if explicit is not None:
        return explicit
    match = re.fullmatch(r"controlled-slot-([1-9][0-9]*)", str(event.get("event_id", "")))
    return (int(match[1])-1)//2+1 if match else None


def _read_review(directory):
    directory = local_path(directory)
    return directory, json.loads((directory / "review_manifest.json").read_text(encoding="utf-8"))


def _source_pixels(directory, source):
    import cv2
    import numpy as np
    path = (directory / source["image_path"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Source image must stay inside the review directory")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source["image_sha256"]:
        raise ValueError("Source PNG hash mismatch")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or hashlib.sha256(image.tobytes()).hexdigest() != source["source_frame_sha256"]:
        raise ValueError("Source pixels do not match source frame")
    return image


def _validated_trial_source(trial, record):
    import cv2
    import numpy as np
    source = record.get("source") or {}
    path = (trial / str(source.get("image_path", ""))).resolve()
    if not path.is_relative_to(trial.resolve()) or not path.is_file():
        raise ValueError("Trial source must be an existing file inside the trial")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source.get("image_sha256"):
        raise ValueError("Trial source PNG hash mismatch")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    pixel_hash = hashlib.sha256(image.tobytes()).hexdigest() if image is not None else None
    if not pixel_hash or pixel_hash != source.get("source_frame_sha256"):
        raise ValueError("Trial source pixel hash mismatch")
    event = record.get("event") or {}
    annotation = event.get("scene_annotation") or {}
    if annotation and (annotation.get("source_frame_sha256") != pixel_hash or
                       any(annotation.get(key) != source.get(key) for key in ("session_id", "frame_id", "sample_id"))):
        raise ValueError("AI scene annotation does not belong to the source image")
    return source, data, image, annotation


def export_review(trial_directory, *, dedup_iou=.65):
    """Create a unique review, preserving original images and every prediction."""
    if _number(dedup_iou) is None or not 0 < dedup_iou <= 1:
        raise ValueError("dedup_iou must be in (0,1]")
    trial = local_path(trial_directory)
    manifest = json.loads((trial / "manifest.json").read_text(encoding="utf-8"))
    prepared, seen = [], set()
    for record in manifest.get("records", []):
        if record.get("source_status") != "AVAILABLE" or not record.get("source"):
            continue
        source, data, image, annotation = _validated_trial_source(trial, record)
        key = tuple(source.get(k) for k in ("session_id", "frame_id", "sample_id", "source_frame_sha256"))
        if key in seen:
            continue
        seen.add(key)
        height, width = image.shape[:2]
        local = deepcopy(source.get("all_local_detections") or (source.get("raw_yolo") or {}).get("raw_detections") or [])
        result = deepcopy(annotation.get("result") or record.get("event", {}).get("result") or {})
        observed = deepcopy(annotation.get("observed_objects", result.get("observed_objects", [])))
        # Only localized source-space predictions enter the union. A null box
        # stays in the source predictions but never becomes a made-up target.
        boxes = [_box(item.get("bbox_xyxy"), (width, height)) for item in local if isinstance(item, dict)]
        boxes += [_box(item.get("source_bbox_xyxy"), (width, height)) for item in observed if isinstance(item, dict)]
        anchors = []
        for box in sorted((b for b in boxes if b is not None), key=lambda b: tuple(b)):
            if not any(_iou(box, existing) >= dedup_iou for existing in anchors):
                anchors.append(box)
        prepared.append((source, data, (width, height), local, observed, result, anchors, record.get("event", {})))
    if not prepared:
        raise ValueError("Trial has no hash-validated source frames to review")
    directory = trial / "scene_review" / ("review_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    (directory / "originals").mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    sources, candidates = [], []
    for index, (source, data, size, local, observed, result, anchors, event) in enumerate(prepared):
        identifier = _letter(index)
        name = f"originals/source_{identifier}.png"
        with (directory / name).open("xb") as stream:
            stream.write(data)
        sources.append({"source_id": identifier, **{k: source.get(k) for k in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256", "image_sha256")},
            "image_path": name, "frame_width": size[0], "frame_height": size[1],
            "request_id": event.get("request_id"), "stage_id": _stage(event),
            "local_detections": local, "ai_observed_objects": observed, "ai_status": result.get("status", "unknown"),
            "ai_response_reason": result.get("reason"), "ai_error_code": result.get("error_code"),
            "ai_model": result.get("model"), "ai_reasoning_effort": result.get("reasoning_effort"),
            "ai_max_output_tokens": result.get("max_output_tokens"), "ai_latency_ms": result.get("latency_ms"),
            "ai_structured_response_usable": _structured_scene_usable(result, observed),
            "ai_completion_evidence": "Provider observations follow completed JSON parsing; failure/refusal/incomplete markers are excluded",
            "recorded_live_applications": deepcopy(event.get("target_results") or [event]),
            "ground_truth_objects": [], "manual_ground_truth_complete": False})
        candidates.extend({"candidate_id": f"{identifier}{i+1}", "source_id": identifier,
                           "bbox_xyxy": box, "origin": "local_ai_union"} for i, box in enumerate(anchors))
    review = {"schema_version": VERSION, "created_at_utc": _stamp(), "trial_directory": str(trial),
              "dedup_iou": dedup_iou, "sources": sources, "candidates": candidates,
              "labels_are_not_propagated_between_candidates": True,
              "metric_scope": "independently_human_reviewed_union_candidates_not_complete_scene"}
    _write(directory / "review_manifest.json", review)
    _write(directory / "human_labels.json", {"schema_version": VERSION, "labels": {}, "audit": []})
    render_contact_sheets(directory)
    comparison_paths = []
    import cv2
    for source in sources:
        shown = render_source_comparison(directory, source["source_id"])
        ok, encoded = cv2.imencode(".png", shown)
        if not ok:
            raise ValueError("Cannot encode source comparison")
        path = directory / f"source_{source['source_id']}_offline_comparison.png"
        path.write_bytes(encoded.tobytes())
        comparison_paths.append(str(path))
    return {"directory": str(directory), "sources": len(sources), "candidates": len(candidates),
            "contact_sheets": [str(p) for p in sorted(directory.glob("contact_sheet_*.png"))],
            "offline_comparisons": comparison_paths}


def reuse_review_targets(reference_review, new_trial, output_parent=None, *, allow_source_subset=False, source_ids=None):
    """Evaluate a new model on frozen, previously human-reviewed source targets.

    Images must have identical original pixels AND session/frame/sample identity.
    Each PNG's own byte hash is checked. Reference PNG bytes are copied so the
    human-label file can be copied byte-for-byte with unchanged provenance even
    when a new trial losslessly re-encoded the same pixels. New model detections
    never enlarge or relabel the frozen target universe. An explicit source
    subset retains every original image/target/label but scores only the named
    available sources, including any error or uncertain responses among them.
    """
    reference, old = _read_review(reference_review)
    reference_label_bytes = (reference / "human_labels.json").read_bytes()
    label_payload = json.loads(reference_label_bytes.decode("utf-8"))
    label_hash = hashlib.sha256(reference_label_bytes).hexdigest()
    original_sources = {source["source_id"]: source for source in old["sources"]}
    if len(original_sources) != len(old["sources"]):
        raise ValueError("Reference source IDs must be unique")
    candidate_map = {candidate["candidate_id"]: candidate for candidate in old["candidates"]}
    if len(candidate_map) != len(old["candidates"]):
        raise ValueError("Reference candidate IDs must be unique")
    source_keys, reference_data = {}, {}
    identity_fields = ("session_id", "frame_id", "sample_id", "source_frame_sha256")
    for identifier, source in original_sources.items():
        _source_pixels(reference, source)
        key = tuple(source.get(k) for k in identity_fields)
        if any(value is None for value in key) or key in source_keys:
            raise ValueError("Reference sources require unique original identities")
        source_keys[key] = identifier
        reference_data[identifier] = (reference / source["image_path"]).read_bytes()
    for candidate in old["candidates"]:
        source = original_sources.get(candidate["source_id"])
        if source is None or _box(candidate["bbox_xyxy"], (source["frame_width"], source["frame_height"])) is None:
            raise ValueError("Reference target geometry is invalid")
    for identifier, label in label_payload.get("labels", {}).items():
        candidate = candidate_map.get(identifier)
        source = original_sources[candidate["source_id"]] if candidate else None
        if (source is None or label.get("source") != "human" or
                label.get("source_image_sha256") != source["image_sha256"] or
                label.get("source_frame_sha256") != source["source_frame_sha256"] or
                label.get("bbox_xyxy") != candidate["bbox_xyxy"]):
            raise ValueError("Reference human label provenance mismatch")
    trial = local_path(new_trial)
    trial_manifest_bytes = (trial / "manifest.json").read_bytes()
    trial_manifest = json.loads(trial_manifest_bytes.decode("utf-8"))
    replacements = {}
    for record in trial_manifest.get("records", []):
        if record.get("source_status") != "AVAILABLE" or not record.get("source"):
            continue
        source, data, image, annotation = _validated_trial_source(trial, record)
        key = tuple(source.get(k) for k in identity_fields)
        if key not in source_keys or any(source.get(k) != (record.get("event") or {}).get(k)
                                         for k in ("session_id", "frame_id", "sample_id")):
            raise ValueError("New trial does not match a frozen original source identity")
        identifier = source_keys[key]
        if identifier in replacements:
            raise ValueError("Multiple new results for one frozen source are ambiguous")
        old_source = original_sources[identifier]
        if image.shape[:2] != (old_source["frame_height"], old_source["frame_width"]):
            raise ValueError("New source dimensions differ from the frozen original")
        result = deepcopy(annotation.get("result") or (record.get("event") or {}).get("result") or {})
        observed = deepcopy(annotation.get("observed_objects", result.get("observed_objects", [])))
        replacements[identifier] = (source, result, observed, deepcopy(record.get("event") or {}))
    if source_ids is not None and (not isinstance(source_ids, (list, tuple)) or not source_ids or
            len(set(source_ids)) != len(source_ids) or not set(source_ids).issubset(original_sources)):
        raise ValueError("source_ids must name distinct original source IDs")
    eligible = set(replacements) if source_ids is None else set(source_ids)
    if not eligible or not eligible.issubset(replacements):
        raise ValueError("Every selected source must have a validated new result")
    if not allow_source_subset and (set(replacements) != set(original_sources) or eligible != set(original_sources)):
        raise ValueError("A new result is required for every frozen source frame")
    comparison_ids = [source["source_id"] for source in old["sources"] if source["source_id"] in eligible]
    excluded_ids = [source["source_id"] for source in old["sources"] if source["source_id"] not in eligible]
    sources, audit, outside = [], [], []
    for source in old["sources"]:
        identifier = source["source_id"]
        if identifier not in eligible:
            updated = deepcopy(source)
            updated.update(image_path=f"originals/source_{identifier}.png", request_id=None, ai_observed_objects=[],
                ai_status="not_evaluated", ai_response_reason="source_explicitly_excluded_from_comparison",
                ai_error_code=None, ai_structured_response_usable=False, ai_model=None, ai_prompt_version=None,
                ai_reasoning_effort=None, ai_max_output_tokens=None, ai_latency_ms=None,
                recorded_live_applications=[], excluded_from_model_comparison=True)
            sources.append(updated)
            new_source = replacements[identifier][0] if identifier in replacements else None
            audit.append({"source_id": identifier, **{k: source[k] for k in identity_fields},
                "reference_png_sha256": source["image_sha256"],
                "new_trial_png_sha256": new_source["image_sha256"] if new_source else None,
                "copied_reference_png_bytes": True, "included_in_comparison": False,
                "exclusion_reason": "explicit_source_subset" if source_ids is not None else "no_new_result_in_this_trial"})
            continue
        new_source, result, observed, event = replacements[identifier]
        updated = deepcopy(source)
        updated.update(image_path=f"originals/source_{identifier}.png", request_id=event.get("request_id"),
            ai_observed_objects=observed, ai_status=result.get("status", "unknown"), ai_response_reason=result.get("reason"),
            ai_error_code=result.get("error_code"), ai_structured_response_usable=_structured_scene_usable(result, observed),
            ai_model=result.get("model"), ai_prompt_version=result.get("prompt_version"),
            ai_reasoning_effort=result.get("reasoning_effort"), ai_max_output_tokens=result.get("max_output_tokens"),
            ai_latency_ms=result.get("latency_ms"),
            recorded_live_applications=deepcopy(event.get("target_results") or [event]), excluded_from_model_comparison=False)
        # Local predictions, human GT, IDs, timestamps and target boxes come
        # exclusively from the reference, never from the new model's choices.
        sources.append(updated)
        audit.append({"source_id": identifier, **{k: source[k] for k in identity_fields},
            "reference_png_sha256": source["image_sha256"], "new_trial_png_sha256": new_source["image_sha256"],
            "same_png_encoding": source["image_sha256"] == new_source["image_sha256"],
            "copied_reference_png_bytes": True, "pixel_and_identity_match": True, "included_in_comparison": True})
        frozen_boxes = [candidate["bbox_xyxy"] for candidate in old["candidates"] if candidate["source_id"] == identifier]
        for item in observed:
            box = _box(item.get("source_bbox_xyxy"), (source["frame_width"], source["frame_height"]))
            if box is not None and not any(_iou(box, target) >= .3 for target in frozen_boxes):
                outside.append({"source_id": identifier, "source_bbox_xyxy": box, "object_class": item.get("object_class"),
                    "candidate_class": item.get("candidate_class"), "not_evaluated_as_false_positive": True})
    parent = local_path(output_parent) if output_parent is not None else trial / "scene_review"
    directory = parent / ("reuse_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    (directory / "originals").mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    for source in sources:
        with (directory / source["image_path"]).open("xb") as stream:
            stream.write(reference_data[source["source_id"]])
    with (directory / "human_labels.json").open("xb") as stream:
        stream.write(reference_label_bytes)
    transfer = {"reference_review_directory": str(reference), "reference_human_labels_sha256": label_hash,
        "new_trial_directory": str(trial), "new_trial_manifest_sha256": hashlib.sha256(trial_manifest_bytes).hexdigest(),
        "source_identity_audit": audit, "labels_copied_byte_identically": True,
        "human_labels_are_original_pixel_annotations_not_a_review_of_the_new_model": True,
        "frozen_candidate_count": len(old["candidates"]), "copied_label_count": len(label_payload.get("labels", {})),
        "allow_source_subset": bool(allow_source_subset), "comparison_source_ids": comparison_ids,
        "excluded_source_ids": excluded_ids, "selection_rule": "explicit source identities only; no filtering by AI outcome/status/confidence",
        "local_baseline_frozen_from_reference": True, "new_ai_predictions_outside_frozen_targets": outside,
        "new_ai_predictions_outside_frozen_target_count": len(outside),
        "scope": "same_frozen_original_candidate_universe; additional new AI boxes are not automatically labelled or scored as false positives"}
    review = deepcopy(old)
    review.update(created_at_utc=_stamp(), trial_directory=str(trial), sources=sources,
                  target_reuse=transfer, comparison_source_ids=comparison_ids,
                  metric_scope="same_frozen_reference_targets_and_human_labels")
    _write(directory / "review_manifest.json", review)
    _write(directory / "label_transfer_audit.json", transfer)
    render_contact_sheets(directory)
    import cv2
    comparisons = []
    for source in sources:
        if source["source_id"] not in eligible:
            continue
        ok, encoded = cv2.imencode(".png", render_source_comparison(directory, source["source_id"]))
        if not ok:
            raise ValueError("Cannot encode new model comparison")
        path = directory / f"source_{source['source_id']}_offline_comparison.png"
        path.write_bytes(encoded.tobytes()); comparisons.append(str(path))
    score = score_review(directory)
    return {"directory": str(directory), "sources": len(sources), "candidates": len(old["candidates"]),
        "comparison_source_ids": comparison_ids, "comparison_source_count": len(comparison_ids),
        "excluded_source_ids": excluded_ids,
        "copied_labels": len(label_payload.get("labels", {})), "human_labels_sha256": label_hash,
        "new_ai_predictions_outside_frozen_target_count": len(outside), "offline_comparisons": comparisons,
        "metrics": score["metrics"], "accuracy_change_percentage_points": score["accuracy_change_percentage_points"]}


def render_contact_sheets(directory):
    """Six neutral targets per page: whole-frame context and enlarged target."""
    import cv2
    import numpy as np
    directory, review = _read_review(directory)
    sources = {source["source_id"]: source for source in review["sources"]}
    cache = {key: _source_pixels(directory, value) for key, value in sources.items()}
    candidates = review["candidates"]
    pages = []
    for start in range(0, len(candidates), 6):
        page = np.full((3*380, 2*800, 3), 24, np.uint8)
        for slot, candidate in enumerate(candidates[start:start+6]):
            source = sources[candidate["source_id"]]
            original = cache[candidate["source_id"]]
            x1, y1, x2, y2 = [round(v) for v in candidate["bbox_xyxy"]]
            context = original.copy()
            cv2.rectangle(context, (x1, y1), (x2, y2), (255, 255, 255), 1)
            margin = max(8, round(.15*max(x2-x1, y2-y1)))
            crop = original[max(0, y1-margin):min(original.shape[0], y2+margin),
                            max(0, x1-margin):min(original.shape[1], x2+margin)].copy()
            top, left = (slot//2)*380, (slot%2)*800
            stage_text = f" | stage {source['stage_id']}" if source.get("stage_id") is not None else ""
            cv2.putText(page, f"{candidate['candidate_id']} | source frame {source['frame_id']}" + stage_text, (left+10, top+25),
                        cv2.FONT_HERSHEY_SIMPLEX, .58, (245, 245, 245), 1, cv2.LINE_AA)
            for pixels, offset, max_width in ((context, 10, 380), (crop, 405, 385)):
                scale = min(max_width/pixels.shape[1], 310/pixels.shape[0])
                shown = cv2.resize(pixels, (max(1, round(pixels.shape[1]*scale)), max(1, round(pixels.shape[0]*scale))))
                page[top+45:top+45+shown.shape[0], left+offset:left+offset+shown.shape[1]] = shown
            cv2.putText(page, "White box = target. Name it, no_object, or uncertain.", (left+10, top+368),
                        cv2.FONT_HERSHEY_SIMPLEX, .42, (210, 210, 210), 1, cv2.LINE_AA)
        path = directory / f"contact_sheet_{start//6+1:02d}.png"
        # Updating review pages is permitted; original trial images are immutable.
        ok, encoded = cv2.imencode(".png", page)
        if not ok:
            raise ValueError("Cannot encode contact sheet")
        path.write_bytes(encoded.tobytes())
        pages.append(str(path))
    return pages


def apply_labels(directory, labels, *, reviewer="local-user"):
    """Apply only explicitly named IDs; never infer labels for similar frames."""
    directory, review = _read_review(directory)
    if not isinstance(labels, dict) or not labels or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Explicit candidate IDs, labels and reviewer are required")
    candidates = {item["candidate_id"]: item for item in review["candidates"]}
    sources = {source["source_id"]: source for source in review["sources"]}
    clean = {}
    for identifier, name in labels.items():
        if identifier not in candidates:
            raise ValueError("Unknown candidate ID: " + str(identifier))
        source = sources[candidates[identifier]["source_id"]]
        _source_pixels(directory, source)
        clean[identifier] = {"label": normalize_class(name), "object_name": name, "reviewer": reviewer,
            "source_image_sha256": source["image_sha256"], "source_frame_sha256": source["source_frame_sha256"],
            "bbox_xyxy": candidates[identifier]["bbox_xyxy"], "source": "human", "reviewed_at_utc": _stamp()}
    path = directory / "human_labels.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    for identifier, label in clean.items():
        payload["audit"].append({"candidate_id": identifier, "previous": payload["labels"].get(identifier), "updated": label})
        payload["labels"][identifier] = label
    _write(path, payload)
    return {"applied_ids": list(clean), "label_count": len(payload["labels"])}


def add_object(directory, source_id, bbox_xyxy, object_name, *, reviewer="local-user"):
    """Add a manually drawn true box, including an object missed by both models."""
    directory, review = _read_review(directory)
    source = next((item for item in review["sources"] if item["source_id"] == source_id), None)
    if source is None:
        raise ValueError("Unknown source ID")
    _source_pixels(directory, source)
    box = _box(bbox_xyxy, (source["frame_width"], source["frame_height"]))
    name = normalize_class(object_name)
    if box is None or name in ("no_object", "uncertain") or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("A real, manually visible object requires an in-frame box, class and reviewer")
    if any(_iou(box, item["bbox_xyxy"]) >= .8 and item["class_name"] == name for item in source["ground_truth_objects"]):
        raise ValueError("Duplicate manual object")
    source["ground_truth_objects"].append({"bbox_xyxy": box, "class_name": name, "reviewer": reviewer,
        "source": "human_drawn", "created_at_utc": _stamp()})
    source["manual_ground_truth_complete"] = False
    identifier = source_id + str(1+max((int(item["candidate_id"][len(source_id):])
        for item in review["candidates"] if item["source_id"] == source_id), default=0))
    review["candidates"].append({"candidate_id": identifier, "source_id": source_id, "bbox_xyxy": box,
                                 "origin": "human_added_object"})
    _write(directory / "review_manifest.json", review)
    apply_labels(directory, {identifier: object_name}, reviewer=reviewer)
    render_contact_sheets(directory)
    return {"candidate_id": identifier, "manual_ground_truth_complete": False}


def mark_complete(directory, source_id, *, confirmed=False, reviewer="local-user"):
    """Explicit human assertion that manual boxes cover ALL visible objects."""
    if confirmed is not True or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Complete manual ground truth requires explicit confirmation")
    directory, review = _read_review(directory)
    source = next((item for item in review["sources"] if item["source_id"] == source_id), None)
    if source is None:
        raise ValueError("Unknown source ID")
    _source_pixels(directory, source)
    source.update(manual_ground_truth_complete=True, completeness_reviewer=reviewer, completeness_confirmed_at_utc=_stamp())
    _write(directory / "review_manifest.json", review)


def _predictions(source, policy):
    if policy == "local_only":
        return [{"bbox_xyxy": box, "class_name": item.get("class_name"), "score": _number(item.get("confidence")) or 0.,
                 "candidate_class": None, "accepted": True}
                for item in source["local_detections"] if isinstance(item, dict) and
                (box := _box(item.get("bbox_xyxy"), (source["frame_width"], source["frame_height"]))) is not None]
    if policy == "recorded_live":
        output = []
        for application in source.get("recorded_live_applications", []):
            if application.get("scope", "object") != "object":
                continue
            box = _box(application.get("target_bbox_xyxy"), (source["frame_width"], source["frame_height"]))
            if box is None:
                continue
            identity = application.get("object_identity") or {}
            result = application.get("result") or {}
            name = identity.get("object_class") if identity else result.get("object_class")
            accepted = (application.get("applied_to_current_track") is True and
                        application.get("identity_status") == "confirmed_candidate" and bool(name))
            uncertainty = _number(result.get("uncertainty"))
            output.append({"bbox_xyxy": box, "class_name": name if accepted else None,
                "candidate_class": result.get("candidate_class") or result.get("object_class"),
                "score": 1.-uncertainty if uncertainty is not None else 0., "accepted": accepted,
                "applied_to_current_track": application.get("applied_to_current_track")})
        return output
    output = []
    for item in source["ai_observed_objects"]:
        box = _box(item.get("source_bbox_xyxy"), (source["frame_width"], source["frame_height"]))
        if box is None:
            continue
        uncertainty = _number(item.get("uncertainty"))
        accepted = (source.get("ai_structured_response_usable", source["ai_status"] in ("confirmed_candidate", "ambiguous")) and item.get("object_class") and
                    item.get("visibility") == "visible" and uncertainty is not None and 0 <= uncertainty <= .3)
        output.append({"bbox_xyxy": box, "class_name": item.get("object_class") if accepted else None,
            "candidate_class": item.get("candidate_class") or item.get("object_class"),
            "score": 1.-uncertainty if uncertainty is not None else 0., "accepted": bool(accepted)})
    return output


def render_source_comparison(directory, source_id):
    """Render a SOURCE-FRAME offline correction, never a fake live adoption.

    Uses only the copied original pixels and recorded model outputs. No model,
    network, new identity inference, or historical-media rewrite occurs here.
    """
    import cv2
    import numpy as np
    directory, review = _read_review(directory)
    source = next((item for item in review["sources"] if item["source_id"] == source_id), None)
    if source is None:
        raise ValueError("Unknown source ID")
    original = _source_pixels(directory, source)
    height, width = original.shape[:2]
    panel_width = max(640, width)
    panel_height = round(height*panel_width/width)
    header, footer, gap = 96, 112, 8
    result = np.full((header+panel_height+footer, panel_width*2+gap, 3), 18, np.uint8)
    text = lambda canvas, message, xy, color=(230, 230, 230), scale=.43: cv2.putText(
        canvas, str(message).replace("\n", " ").encode("ascii", "replace").decode("ascii")[:180], xy,
        cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    for index, policy in enumerate(("local_only", "ai_corrected")):
        panel = original.copy()
        for pred in _predictions(source, policy):
            x1, y1, x2, y2 = [round(v) for v in pred["bbox_xyxy"]]
            name = pred.get("class_name") or pred.get("candidate_class") or "UNKNOWN"
            label = ("LOCAL " if index == 0 else "AI adopted: " if pred["accepted"] else "AI? ") + str(name)
            color = (80, 230, 110) if index == 0 else (255, 210, 100) if pred["accepted"] else (0, 190, 255)
            cv2.rectangle(panel, (x1, y1), (min(width-1, x2), min(height-1, y2)), color, 1)
            text(panel, label, (max(0, min(x1, width-130)), max(12, y1-3)), color, .3)
        offset = index*(panel_width+gap)
        result[header:header+panel_height, offset:offset+panel_width] = cv2.resize(panel, (panel_width, panel_height))
        title = "LOCAL YOLO + Hand ROI (recorded raw labels)" if index == 0 else "SOURCE-FRAME OFFLINE AI CORRECTION"
        if index == 1 and source.get("ai_model"):
            title = "OFFLINE AI | " + source["ai_model"]
            if source.get("ai_reasoning_effort"):
                title += " | " + source["ai_reasoning_effort"]
        text(result, title, (offset+10, 25), scale=.5)
        text(result, f"{source_id} | source frame {source['frame_id']} | stage {source.get('stage_id')}", (offset+10, 49))
        text(result, source.get("timestamp_utc"), (offset+10, 71), scale=.38)
        text(result, "Identical original camera pixels" if index == 0 else
             f"Root response: {source['ai_status']} | individual certainty evaluated", (offset+10, 89), scale=.36)
    y = header+panel_height
    text(result, "OFFLINE SOURCE FRAME: this is not the original real-time adoption state or a new AI request.", (10, y+23), scale=.48)
    text(result, "AI labels remain PSEUDO_LABELS; human review is required for accuracy. Original trial/video stays unchanged.", (10, y+47), scale=.43)
    applications = source.get("recorded_live_applications", [])
    adopted = sum(item.get("applied_to_current_track") is True and item.get("identity_status") == "confirmed_candidate" for item in applications)
    text(result, f"Recorded live accepted targets: {adopted}/{len(applications)} | Source SHA256 {source['source_frame_sha256'][:24]}", (10, y+71), scale=.43)
    text(result, "AI failed/refused/incomplete/unavailable => UNKNOWN; clear objects cannot establish the identity of an occluded phone.", (10, y+95), scale=.41)
    return result


def score_review(directory, *, match_iou=.3):
    """Classify the SAME human-labelled targets; UNKNOWN is not correctness."""
    if _number(match_iou) is None or not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in (0,1]")
    directory, review = _read_review(directory)
    label_bytes = (directory / "human_labels.json").read_bytes()
    labels = json.loads(label_bytes.decode("utf-8"))["labels"]
    reuse = review.get("target_reuse")
    if reuse and hashlib.sha256(label_bytes).hexdigest() != reuse["reference_human_labels_sha256"]:
        raise ValueError("Frozen comparison human labels changed; create a new explicitly reviewed comparison")
    sources = {source["source_id"]: source for source in review["sources"]}
    for source in sources.values():
        _source_pixels(directory, source)
    selected_ids = review.get("comparison_source_ids", list(sources))
    if (not isinstance(selected_ids, list) or not selected_ids or len(set(selected_ids)) != len(selected_ids) or
            not set(selected_ids).issubset(sources)):
        raise ValueError("Comparison source IDs must be a nonempty explicit original subset")
    eligible_sources = {identifier: sources[identifier] for identifier in selected_ids}
    metrics = {policy: {"reviewed_count": 0, "correct": 0, "wrong_class": 0, "unknown_count": 0,
                       "true_positive": 0, "false_positive": 0, "false_negative": 0}
               for policy in ("local_only", "ai_corrected", "recorded_live")}
    rows, excluded = [], {"not_reviewed": 0, "uncertain_human": 0, "source_outside_comparison_subset": 0}
    for candidate in review["candidates"]:
        identifier, source = candidate["candidate_id"], sources[candidate["source_id"]]
        if source["source_id"] not in eligible_sources:
            excluded["source_outside_comparison_subset"] += 1
            continue
        label = labels.get(identifier)
        if label is None:
            excluded["not_reviewed"] += 1
            continue
        if (label.get("source") != "human" or label.get("source_image_sha256") != source["image_sha256"] or
                label.get("source_frame_sha256") != source["source_frame_sha256"] or
                label.get("bbox_xyxy") != candidate["bbox_xyxy"]):
            raise ValueError("Human label provenance mismatch")
        # Normalize both sides using the same declared aliases at scoring time.
        # Never rewrite the original human label, audit trail or model output.
        truth = normalize_class(label["label"])
        if truth == "uncertain":
            excluded["uncertain_human"] += 1
            continue
        for policy, values in metrics.items():
            overlaps = [(pred, _iou(pred["bbox_xyxy"], candidate["bbox_xyxy"])) for pred in _predictions(source, policy)]
            overlaps = [(pred, overlap) for pred, overlap in overlaps if overlap >= match_iou]
            # Target geometry identifies which object is being reviewed. A
            # high-confidence enclosing laptop/person must not steal an exact
            # keyboard/handheld-object match. Confidence breaks only IoU ties;
            # the human class never participates in prediction selection.
            matched = max(overlaps, key=lambda item: (item[1], item[0]["score"]), default=None)
            pred = matched[0] if matched else {}
            predicted = normalize_class(pred["class_name"]) if pred.get("accepted") and pred.get("class_name") else None
            correct = predicted is not None and predicted == truth
            unknown = predicted is None
            tp = truth != "no_object" and correct
            fp = predicted is not None and predicted != truth
            fn = truth != "no_object" and not correct
            values["reviewed_count"] += 1
            values["correct"] += correct
            values["wrong_class"] += not unknown and not correct
            values["unknown_count"] += unknown
            values["true_positive"] += tp
            values["false_positive"] += fp
            values["false_negative"] += fn
            interpretation = {"local_only": "raw_local_classification", "ai_corrected": "SOURCE_FRAME_OFFLINE_AI_CORRECTION",
                              "recorded_live": "RECORDED_REALTIME_APPLICATION"}[policy]
            rows.append({"candidate_id": identifier, "source_id": source["source_id"], "frame_id": source["frame_id"],
                "stage_id": source.get("stage_id"), "evaluation_interpretation": interpretation,
                "policy": policy, "human_class": truth, "predicted_class": predicted, "ai_candidate_class": pred.get("candidate_class"),
                "correct": correct, "unknown": unknown, "true_positive": tp, "false_positive": fp, "false_negative": fn,
                "matched_iou": matched[1] if matched else None, "target_bbox_json": json.dumps(candidate["bbox_xyxy"]),
                "source_frame_sha256": source["source_frame_sha256"], "reviewer": label["reviewer"],
                "recorded_applied_to_current_track": pred.get("applied_to_current_track"),
                "recorded_live_target_found": matched is not None if policy == "recorded_live" else None})
    for values in metrics.values():
        total, tp, fp, fn = (values[k] for k in ("reviewed_count", "true_positive", "false_positive", "false_negative"))
        values.update(accuracy=values["correct"]/total if total else None,
            output_coverage=(total-values["unknown_count"])/total if total else None,
            unknown_rate=values["unknown_count"]/total if total else None,
            reviewed_candidate_precision=tp/(tp+fp) if tp+fp else None,
            reviewed_candidate_recall=tp/(tp+fn) if tp+fn else None)
    before, after = metrics["local_only"]["accuracy"], metrics["ai_corrected"]["accuracy"]
    complete = [source for source in eligible_sources.values() if source.get("manual_ground_truth_complete") is True]
    full_scene = {"scope": "complete_human_drawn_frames_only", "frame_count": len(complete), "mAP": None,
                  "duplicate_rule": "identical-class predictions with IoU >= 0.95 collapse for scoring only; raw outputs remain unchanged",
                  "mAP_reason": "not computed; requires a separately specified confidence-threshold evaluation"}
    if complete:
        for policy in metrics:
            tp = fp = fn = 0
            for source in complete:
                predictions = []
                for pred in sorted(_predictions(source, policy), key=lambda item: item["score"], reverse=True):
                    if not pred["accepted"] or not pred["class_name"]:
                        continue
                    if any(normalize_class(pred["class_name"]) == normalize_class(existing["class_name"]) and
                           _iou(pred["bbox_xyxy"], existing["bbox_xyxy"]) >= .95 for existing in predictions):
                        continue
                    predictions.append(pred)
                # Full-scene mode uses human-DRAWN boxes, not union target boxes.
                truth = source["ground_truth_objects"]
                matches = sorted(((_iou(pred["bbox_xyxy"], gt["bbox_xyxy"]), pi, gi)
                    for pi, pred in enumerate(predictions) for gi, gt in enumerate(truth)
                    if normalize_class(pred["class_name"]) == normalize_class(gt["class_name"])), reverse=True)
                used_predictions, used_truth = set(), set()
                for overlap, pi, gi in matches:
                    if overlap >= match_iou and pi not in used_predictions and gi not in used_truth:
                        used_predictions.add(pi); used_truth.add(gi)
                tp += len(used_truth); fp += len(predictions)-len(used_predictions); fn += len(truth)-len(used_truth)
            full_scene[policy] = {"true_positive": tp, "false_positive": fp, "false_negative": fn,
                "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None}
    else:
        full_scene["reason"] = "No explicitly complete, manually drawn ground truth. Objects missed by both models are not represented by the union."
    result = {"schema_version": EVALUATION_VERSION, "generated_at_utc": _stamp(), "match_iou": match_iou,
        "classification_matching_rule": MATCHING_RULE, "declared_class_aliases": deepcopy(CLASS_ALIASES),
        "class_aliases_version": CLASS_ALIASES_VERSION,
        "metric_scope": "reviewed_union_candidate_classification", "metrics": metrics, "excluded": excluded,
        "accuracy_change_percentage_points": 100*(after-before) if before is not None and after is not None else None,
        "full_scene_detection_metrics": full_scene, "AI_labels_are_human_ground_truth": False,
        "source_frame_correction_is_not_recorded_live_application": True,
        "recorded_live_scope": "Only application evidence actually recorded for a matching target. Unrecorded targets are unavailable/UNKNOWN here; this does not prove the live pipeline abstained or reconstruct unrecorded local fallback.",
        "comparison_source_ids": selected_ids, "excluded_source_ids": [identifier for identifier in sources if identifier not in eligible_sources],
        "retained_source_count": len(sources), "retained_candidate_count": len(review["candidates"]),
        "stage_source_counts": dict(Counter(str(source.get("stage_id", "unknown")) for source in eligible_sources.values())),
        "root_ai_status_counts": dict(Counter(source["ai_status"] for source in eligible_sources.values())),
        "source_outcome_counts": dict(Counter("api_unavailable_or_failed" if source["ai_status"] in ("error", "unavailable") or
            source.get("ai_error_code") or source.get("ai_response_reason") in
            ("incomplete_response", "model_refusal", "invalid_structured_response", "request_cancelled") else
            "image_or_object_uncertainty" if source["ai_status"] in ("unknown", "ambiguous") else "completed"
            for source in eligible_sources.values())),
        "recorded_live_summary": {"applied_targets": sum(application.get("applied_to_current_track") is True
            for source in eligible_sources.values() for application in source.get("recorded_live_applications", [])),
            "accepted_object_targets": sum(application.get("scope", "object") == "object" and
                application.get("applied_to_current_track") is True and application.get("identity_status") == "confirmed_candidate"
                for source in eligible_sources.values() for application in source.get("recorded_live_applications", []))}, "rows": rows}
    if reuse:
        result["frozen_reference_comparison"] = deepcopy(reuse)
    _write(directory / "scene_evaluation.json", result)
    fields = ["candidate_id", "source_id", "frame_id", "stage_id", "evaluation_interpretation", "policy", "human_class", "predicted_class", "ai_candidate_class",
              "correct", "unknown", "true_positive", "false_positive", "false_negative", "matched_iou",
              "target_bbox_json", "source_frame_sha256", "reviewer", "recorded_applied_to_current_track", "recorded_live_target_found"]
    with (directory / "scene_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    lines = ["# Whole-scene Local / AI human comparison", "",
        "Scope: classification of the same independently human-reviewed Local+AI union targets. This is not full-scene detection accuracy or mAP.",
        "Matching rule v2: highest target-box IoU first, confidence only for ties, independently of the human class. Full-scene manual-GT detection matching remains class-aware, one-to-one, highest-IoU matching.",
        "Declared class aliases (" + CLASS_ALIASES_VERSION + ") applied equally to human labels and predictions: " + json.dumps(CLASS_ALIASES, ensure_ascii=False) + ". Monitor/TV/laptop and desk/dining-table are not merged; human labels and raw predictions are not rewritten.",
        "Normalization v3 adds only plastic bottle -> bottle to the v2 mapping. This is an explicit lexical scoring correction applied equally to every policy/model, not a model accuracy or detection change. Earlier v2 derived reports remain separate.",
        "Objects missed by BOTH models cannot be measured without added manual boxes and an explicit complete-frame confirmation. AI labels are not ground truth.",
        "ai_corrected = SOURCE_FRAME_OFFLINE_AI_CORRECTION: clear individual object labels from valid completed structured responses, even if the overall scene was UNKNOWN. It is NOT a claim that the original real-time application adopted those labels.",
        "recorded_live = RECORDED_REALTIME_APPLICATION: only the target application/identity status actually recorded in the original experiment. Root UNKNOWN may have prevented the live pipeline from adopting otherwise clear individual objects; these recordings are preserved unchanged.",
        "An unmatched recorded_live target is unavailable in these recordings; its UNKNOWN score does not prove that the full live pipeline abstained. Unrecorded local fallback cannot be reconstructed from the target application events.",
        "Failed, refused, incomplete or unavailable responses cannot supply adopted labels in the offline correction.",
        "UNKNOWN is an abstention and counts as non-correct for classification accuracy. A wrong class counts as both a scoped FP and FN for a real object.",
        "Candidate precision/recall are restricted to reviewed targets. No_object targets with an abstention are not asserted to be a correct absence.", "",
        "| Policy | Reviewed | Correct | Wrong | UNKNOWN | Accuracy | Candidate precision | Candidate recall |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if reuse:
        lines[2:2] = ["FROZEN REFERENCE COMPARISON: identical original pixels, candidate IDs/boxes, local baseline and byte-identical previous human labels are reused. This does not mean the user reviewed the new model's answers.",
            "Only the original frozen target universe is scored. Additional new AI boxes are listed separately and are NOT claimed to be false positives without independent human labels. Neither objects missed by both original models nor new-model-only objects can establish full-scene recall here.",
            f"Reference human-label SHA256: {reuse['reference_human_labels_sha256']}; frozen targets: {reuse['frozen_candidate_count']}; additional unmatched new AI boxes: {reuse['new_ai_predictions_outside_frozen_target_count']}.", ""]
    if len(eligible_sources) != len(sources):
        lines[2:2] = [f"SOURCE SUBSET ONLY: score {len(eligible_sources)}/{len(sources)} retained original frames: {', '.join(selected_ids)}. Excluded source IDs: {', '.join(result['excluded_source_ids'])}. All original target IDs and human-label bytes remain retained.",
            "Excluded sources do not enter any policy denominator. Included uncertain, failed or unavailable responses remain in the denominator and produce UNKNOWN where no reliable answer exists; selection never filters them by status.", ""]
    percentage = lambda value: "not evaluated" if value is None else f"{100*value:.2f}%"
    for policy, values in metrics.items():
        lines.append(f"| {policy} | {values['reviewed_count']} | {values['correct']} | {values['wrong_class']} | {values['unknown_count']} | {percentage(values['accuracy'])} | {percentage(values['reviewed_candidate_precision'])} | {percentage(values['reviewed_candidate_recall'])} |")
    delta = result["accuracy_change_percentage_points"]
    lines += ["", "AI corrected minus local: " + ("not evaluated; independent human labels required." if delta is None else f"{delta:+.2f} percentage points on these reviewed targets only."),
              "", "Source frames per stage: " + json.dumps(result["stage_source_counts"]),
              "Root AI status counts: " + json.dumps(result["root_ai_status_counts"]),
              "API failure versus image/object uncertainty counts: " + json.dumps(result["source_outcome_counts"]),
              "Recorded application counts: " + json.dumps(result["recorded_live_summary"]),
              "", f"Complete manually drawn frames: {len(complete)}. mAP is not computed.",
              "Near-duplicate frames remain correlated observations. Labels never propagate automatically between frames."]
    (directory / "scene_report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export"); export.add_argument("trial", type=Path)
    reuse = commands.add_parser("reuse-targets"); reuse.add_argument("reference_review", type=Path)
    reuse.add_argument("new_trial", type=Path); reuse.add_argument("--output-parent", type=Path)
    reuse.add_argument("--allow-source-subset", action="store_true")
    reuse.add_argument("--source-id", action="append", dest="source_ids", help="Repeat explicit original IDs for the same subset across models")
    label = commands.add_parser("label"); label.add_argument("review", type=Path)
    label.add_argument("--labels-json", required=True, help='Explicit JSON object, e.g. {"A1":"keyboard","A2":"bottle"}')
    label.add_argument("--reviewer", default="local-user")
    score = commands.add_parser("score"); score.add_argument("review", type=Path); score.add_argument("--match-iou", type=float, default=.3)
    add = commands.add_parser("add-object"); add.add_argument("review", type=Path); add.add_argument("source_id")
    add.add_argument("--bbox", required=True, nargs=4, type=float); add.add_argument("--name", required=True); add.add_argument("--reviewer", default="local-user")
    complete = commands.add_parser("mark-complete"); complete.add_argument("review", type=Path); complete.add_argument("source_id")
    complete.add_argument("--confirm-complete", action="store_true"); complete.add_argument("--reviewer", default="local-user")
    args = parser.parse_args(argv)
    if args.command == "export": result = export_review(args.trial)
    elif args.command == "reuse-targets": result = reuse_review_targets(args.reference_review, args.new_trial, args.output_parent,
        allow_source_subset=args.allow_source_subset, source_ids=args.source_ids)
    elif args.command == "label": result = apply_labels(args.review, json.loads(args.labels_json), reviewer=args.reviewer)
    elif args.command == "score":
        result = score_review(args.review, match_iou=args.match_iou)
        result = {key: value for key, value in result.items() if key != "rows"}
    elif args.command == "add-object": result = add_object(args.review, args.source_id, args.bbox, args.name, reviewer=args.reviewer)
    else:
        mark_complete(args.review, args.source_id, confirmed=args.confirm_complete, reviewer=args.reviewer)
        result = {"source_id": args.source_id, "manual_ground_truth_complete": True}
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
