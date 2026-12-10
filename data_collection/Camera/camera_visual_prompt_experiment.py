"""Isolated, local YOLOE visual-reference development experiment.

Human-reviewed boxes from one older session condition frozen model features.
This is USER_REFERENCE prompting, not weight training, cloud AI evidence or an
independent held-out accuracy result. Formal Camera configuration is untouched.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_object_taxonomy import canonical_class, TAXONOMY_VERSION
from .verification_box_audit import audit_box_review
from .verification_scene_review import _box, _source_pixels

VERSION = "local_visual_reference_development_v1"
ORIGIN = "local_yoloe_visual_reference"
CHECKPOINT_NAME = "yoloe-26s-seg.pt"
CHECKPOINT_NAMES = (CHECKPOINT_NAME, "yoloe-26m-seg.pt")
RAW_CONFIDENCE = .001
IDENTITY = ("source_id", "session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256", "image_sha256", "frame_width", "frame_height")


def _read(directory):
    root = local_path(directory)
    path = root / "independent_ground_truth.json"
    if path.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Human review exceeds experiment bound")
    encoded = path.read_bytes()
    value = json.loads(encoded)
    if value.get("schema_version") != "independent_object_ground_truth_v1" or not isinstance(value.get("sources"), list):
        raise ValueError("Expected a versioned human review")
    sources = value["sources"]
    if not 1 <= len(sources) <= 128 or len({source["source_id"] for source in sources}) != len(sources):
        raise ValueError("Expected bounded distinct source identities")
    for source in sources:
        if source.get("complete") is not True or not source.get("completeness_reviewer"):
            raise ValueError("Every experiment frame needs explicit human completeness confirmation")
        pixels = _source_pixels(root, source)
        if pixels.shape[:2] != (source["frame_height"], source["frame_width"]):
            raise ValueError("Human review dimensions differ from original pixels")
    return root, value, hashlib.sha256(encoded).hexdigest()


def select_references(directory):
    """Largest verified visible source-pixel box per class, stable tie breaks.

    Occluded/uncertain regions are never reference positives or background
    training labels. Other verified visible boxes in those images remain usable
    because the visual prompt API receives only the explicitly selected box.
    """
    root, value, digest = _read(directory)
    if value.get("purpose") != "training_box_review" or value.get("taxonomy_version") != TAXONOMY_VERSION:
        raise ValueError("Visual references require the fixed-taxonomy human training box review")
    audit = audit_box_review(root)
    eligible = {source["source_id"] for source in audit["sources"] if source["metadata_import_eligible"]}
    candidates = {}
    for source in value["sources"]:
        if source["source_id"] not in eligible:
            continue
        for obj in source["objects"]:
            if obj.get("visibility") != "visible" or obj.get("bbox_reviewed") is not True:
                continue
            name = canonical_class(obj.get("class_name"))
            box = _box(obj.get("bbox_xyxy"), (source["frame_width"], source["frame_height"]))
            if not name or box is None:
                continue
            area = (box[2] - box[0]) * (box[3] - box[1])
            record = {**{key: deepcopy(source.get(key)) for key in IDENTITY},
                "image_path": source["image_path"], "object_id": obj["object_id"],
                "class_name": name, "raw_human_class": obj["class_name"], "bbox_xyxy": box,
                "reference_area_pixels": area, "bbox_reviewer": obj["reviewer"],
                "bbox_reviewed_at_utc": obj["bbox_reviewed_at_utc"], "label_source": "USER_REFERENCE",
                "is_ground_truth_for_model_predictions": False}
            order = (-area, source["source_id"], obj["object_id"])
            if name not in candidates or order < candidates[name][0]:
                candidates[name] = (order, record)
    if not candidates:
        raise ValueError("No verified visible old-session visual references are available")
    return root, value, digest, [candidates[name][1] for name in sorted(candidates)]


def _assert_separate_sources(reference_review, development_review):
    old, new = reference_review["sources"], development_review["sources"]
    old_sessions = {source.get("session_id") for source in old}
    new_sessions = {source.get("session_id") for source in new}
    if None in old_sessions | new_sessions or not old_sessions.isdisjoint(new_sessions):
        raise ValueError("Reference and development capture sessions must be disjoint")
    for field in ("source_frame_sha256", "image_sha256"):
        if not {source[field] for source in old}.isdisjoint({source[field] for source in new}):
            raise ValueError("Reference and development images must not reuse the same pixels")


class UltralyticsVisualBackend:
    def __init__(self, checkpoint, *, image_size=640, threads=4, runtime_directory=None):
        # These settings affect only this isolated process, not OS/global env.
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        if runtime_directory is not None:
            os.environ["YOLO_CONFIG_DIR"] = str(runtime_directory)
        import numpy as np
        import torch
        from ultralytics import YOLOE, __version__
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor
        torch.set_num_threads(threads)
        self.np, self.torch = np, torch
        self.version, self.image_size = __version__, image_size
        self.checkpoint_name = Path(checkpoint).name
        self.model = YOLOE(str(checkpoint))
        self.predictor = YOLOEVPSegPredictor(overrides={"imgsz": image_size, "device": "cpu",
            "verbose": False, "save": False, "quantize": None, "rect": False})
        self.predictor.setup_model(model=self.model.model, verbose=False)

    def extract_reference(self, pixels, box):
        self.predictor.set_prompts({"bboxes": self.np.asarray([box], dtype=self.np.float32),
                                    "cls": self.np.asarray([0], dtype=self.np.int64)})
        with self.torch.inference_mode():
            embedding = self.predictor.get_vpe(pixels)
        value = embedding.detach().cpu().float().numpy().copy()
        if value.ndim != 3 or value.shape[:2] != (1, 1) or not self.np.isfinite(value).all():
            raise ValueError("Visual reference returned an invalid embedding")
        return value

    def set_reference_classes(self, names, embeddings):
        # Explicit embeddings bypass get_text_pe/CLIP completely. No training,
        # text encoder installation, checkpoint rewrite or model export occurs.
        self.model.set_classes(list(names), embeddings=self.torch.from_numpy(embeddings).float())

    def predict(self, pixels):
        with self.torch.inference_mode():
            results = self.model.predict(source=pixels, imgsz=self.image_size, device="cpu", quantize=None,
                conf=RAW_CONFIDENCE, iou=.7, max_det=300, agnostic_nms=True, verbose=False,
                save=False, save_txt=False, save_crop=False, augment=False)
        result = results[0]
        if result.boxes is None:
            return [], dict(result.speed or {})
        data = result.boxes.data.detach().cpu().tolist()
        records = []
        for row in data:
            if len(row) != 6:
                raise ValueError("Unexpected untracked raw YOLOE detection schema")
            x1, y1, x2, y2, confidence, identifier = row
            records.append({"bbox_xyxy": [x1, y1, x2, y2], "confidence": confidence,
                "class_id": int(identifier), "class_name": result.names[int(identifier)],
                "model_name": getattr(self, "checkpoint_name", CHECKPOINT_NAME),
                "provider_origin": getattr(self, "provider_origin", ORIGIN),
                "label_source": getattr(self, "model_label_source", "USER_REFERENCE_CONDITIONED_MODEL"),
                "is_ground_truth": False})
        return records, dict(result.speed or {})


def _prediction(record, *, model_name=CHECKPOINT_NAME):
    return {"bbox_xyxy": deepcopy(record["bbox_xyxy"]), "class_name": record["class_name"],
        "confidence": record["confidence"], "source": ORIGIN, "accepted": True,
        "provider_origin": ORIGIN, "model_name": model_name,
        "label_verification": "UNVERIFIED_MODEL_WITH_USER_REFERENCE"}


def _identity_key(source):
    from .evaluate_live_pipeline import _identity
    return _identity(source, legacy=source.get("legacy_missing_operational_predictions") is True)


def _common_predictions(pixels, metadata, records):
    """Use the existing class-independent .65 entity rule for every backend."""
    from .verification_comparison import current_effective_predictions
    selected = [record for record in records if record.get("accepted") is not False and record.get("class_name")]
    packet = current_effective_predictions(pixels, {"inference_status": "OK", "raw_detections": deepcopy(selected)},
        {**metadata, "visual_observation": {"verification": {"taxonomy_version": TAXONOMY_VERSION}}})
    result = []
    for prediction in packet["local_predictions"]:
        representative = selected[prediction["local_detection_indices"][0]]
        item = deepcopy(prediction)
        # The common geometry helper calls all local inputs "local"; restore
        # the actual representative's origin rather than manufacturing cloud AI.
        item.update(source=representative.get("source", "local"),
            provider_origin=representative.get("provider_origin", "frozen_recorded_local_yolo"),
            model_name=representative.get("model_name"),
            label_verification=representative.get("label_verification", "UNVERIFIED_LOCAL_MODEL"))
        for key in ("detection_source", "inference_view_id", "tile_origin", "tile_border_contact", "raw_model_bbox_xyxy"):
            if key in representative:
                item[key] = deepcopy(representative[key])
        result.append(item)
    return result, packet["deduplication"]


def derive_common_policy_manifests(directory):
    """Derive standalone and confidence-union experiments without model reruns.

    Both policies receive the identical existing entity deduplication rule.
    Union selection compares original model confidence, with stable baseline
    precedence on ties. Those cross-model confidences are not calibrated.
    """
    directory = local_path(directory)
    original = (directory / "raw_predictions.json").read_bytes()
    saved = json.loads(original)
    if saved.get("schema_version") not in (VERSION, "local_taxonomy_text_development_v1"):
        raise ValueError("Expected an isolated local YOLOE development experiment")
    origin = saved.get("provider_origin", ORIGIN)
    text_mode = origin == "local_yoloe_taxonomy_text"
    backend_label = "taxonomy_text" if text_mode else "visual_reference"
    checkpoint_name = Path(saved["checkpoint"]["path"]).name
    if checkpoint_name not in CHECKPOINT_NAMES:
        raise ValueError("Unrecognized authorized candidate checkpoint")
    root, review, digest = _read(saved["development"]["directory"])
    if digest != saved["development"]["annotation_sha256"]:
        raise ValueError("Development annotation changed after inference")
    sources = {source["source_id"]: source for source in review["sources"]}
    standalone, fusion, idempotent = [], [], []
    for row in saved["sources"]:
        source = sources[row["source_id"]]
        if _identity_key(source) != _identity_key(row):
            raise ValueError("Prediction and development source identities differ")
        prior = row.get("frozen_recorded_current_predictions")
        if not prior or _identity_key(prior) != _identity_key(source):
            raise ValueError("A matching frozen recorded local baseline is required")
        pixels = _source_pixels(root, source)
        metadata = {key: deepcopy(source.get(key)) for key in IDENTITY}
        candidates = [{**deepcopy(record), "model_name": record.get("model_name") or checkpoint_name,
            "checkpoint_sha256": saved["checkpoint"]["sha256"]} for record in row["candidate_predictions"]]
        base, rule = _common_predictions(pixels, metadata, prior["local_predictions"])
        candidate, _ = _common_predictions(pixels, metadata, candidates)
        joined, _ = _common_predictions(pixels, metadata, [*prior["local_predictions"], *candidates])
        signature = lambda items: sorted((canonical_class(item["class_name"]), tuple(item["bbox_xyxy"]))
            for item in items if item.get("accepted") is not False and item.get("class_name"))
        idempotent.append(signature(base) == signature(prior["local_predictions"]))
        shared = {**metadata, "local_predictions": base, "raw_local_predictions": deepcopy(prior.get("raw_local_predictions", prior["local_predictions"])),
            "deduplication": {**rule, "same_rule_for_both_backends": True,
                "raw_frozen_baseline_and_model_outputs_preserved_in": "raw_predictions.json"}}
        standalone.append({**deepcopy(shared), "effective_predictions": candidate})
        fusion.append({**deepcopy(shared), "effective_predictions": joined})
    artifacts = []
    for name, observations, label in (("candidate_vs_frozen_yolo_common_dedup.json", standalone, "standalone_yoloe_" + backend_label),
            ("fusion_vs_frozen_yolo_common_dedup.json", fusion, "frozen_yolo_plus_" + backend_label + "_confidence_union")):
        value = {"schema_version": "live_pipeline_evaluation_v1", "observations": observations,
            "comparison_role": "offline_new_backend_development_not_recorded_cloud_correction",
            "policy_labels": {"local_predictions": "frozen_recorded_yolo_common_dedup", "effective_predictions": label},
            "common_deduplication": "existing_current_effective_predictions_class_independent_iou_.65_highest_confidence",
            "source_experiment_sha256": hashlib.sha256(original).hexdigest(),
            "candidate_checkpoint": deepcopy(saved["checkpoint"]), "candidate_provider_origin": origin,
            "candidate_confidence": saved["configuration"]["candidate_confidence"],
            "reference_annotation_sha256": digest, "baseline_dedup_idempotent_every_frame": all(idempotent),
            "fusion_policy": "stable_baseline_then_candidate_union_with_existing_highest_confidence_entity_rule",
            "cross_backend_confidences_calibrated": False, "api_calls": 0, "training_started": False}
        (directory / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        artifacts.append(name)
    return {"directory": str(directory), "derived_manifests": artifacts,
        "baseline_dedup_idempotent_every_frame": all(idempotent), "model_rerun": False, "api_calls": 0}


def run_experiment(references, development, checkpoint, output_parent, *, confidence=.25,
                   image_size=640, threads=4, baseline_evidence_csv=None, backend_factory=None):
    if type(confidence) not in (int, float) or not math.isfinite(confidence) or not RAW_CONFIDENCE <= confidence <= 1:
        raise ValueError("Candidate confidence must be a finite declared threshold")
    if type(image_size) is not int or image_size not in (320, 640, 960) or type(threads) is not int or not 1 <= threads <= 4:
        raise ValueError("Choose a bounded image size and 1..4 CPU threads")
    old_root, old_review, old_hash, selected = select_references(references)
    new_root, new_review, new_hash = _read(development)
    _assert_separate_sources(old_review, new_review)
    checkpoint = local_path(checkpoint)
    if checkpoint.name not in CHECKPOINT_NAMES or not checkpoint.is_file() or not 1024 <= checkpoint.stat().st_size <= 100 * 1024 * 1024:
        raise ValueError("Supply an existing authorized YOLOE-26s/m checkpoint; no automatic downloads")
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    baseline = {}
    baseline_files = []
    if baseline_evidence_csv:
        from .evaluate_live_pipeline import manifest_from_evidence_csv
        saved = manifest_from_evidence_csv(baseline_evidence_csv)
        baseline_files = saved["input_evidence_files"]
        for item in saved["observations"]:
            identity = _identity_key(item)
            if identity in baseline:
                raise ValueError("Duplicate baseline source identity")
            baseline[identity] = item
    parent = local_path(output_parent)
    directory = parent / ("visual_reference_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    started = time.monotonic()
    backend = (backend_factory or UltralyticsVisualBackend)(checkpoint, image_size=image_size, threads=threads,
        runtime_directory=directory / "runtime_config")
    loaded = time.monotonic()
    import numpy as np
    embeddings, embedding_timings = [], []
    for reference in selected:
        source = next(source for source in old_review["sources"] if source["source_id"] == reference["source_id"])
        began = time.monotonic()
        value = np.asarray(backend.extract_reference(_source_pixels(old_root, source), reference["bbox_xyxy"]), dtype=np.float32)
        if value.ndim != 3 or value.shape[:2] != (1, 1) or not np.isfinite(value).all():
            raise ValueError("Each old reference must produce one finite embedding")
        embeddings.append(value)
        embedding_timings.append(round(time.monotonic() - began, 4))
    embeddings = np.concatenate(embeddings, axis=1)
    classes = [item["class_name"] for item in selected]
    backend.set_reference_classes(classes, embeddings)
    np.savez_compressed(directory / "user_reference_embeddings.npz", embeddings=embeddings)
    embedding_hash = hashlib.sha256((directory / "user_reference_embeddings.npz").read_bytes()).hexdigest()
    raw_sources, comparison_sources = [], []
    for source in new_review["sources"]:
        pixels = _source_pixels(new_root, source)
        began = time.monotonic()
        raw, model_timing = backend.predict(pixels)
        elapsed = time.monotonic() - began
        # Never modify or spatially/class-wise merge raw model detections. The
        # candidate list is a separate declared confidence-filtered view.
        accepted = [record for record in raw if record["confidence"] >= confidence]
        metadata = {key: deepcopy(source.get(key)) for key in IDENTITY}
        row = {**metadata, "raw_model_detections": deepcopy(raw), "candidate_predictions": [_prediction(record, model_name=checkpoint.name) for record in accepted],
            "elapsed_seconds": round(elapsed, 4), "model_speed_ms": deepcopy(model_timing)}
        identity = _identity_key(source)
        prior = baseline.get(identity)
        if baseline_evidence_csv and (prior is None or prior.get("legacy_missing_operational_predictions") or prior.get("local_predictions") is None):
            raise ValueError("Every development image must match an available frozen recorded baseline")
        if prior is not None:
            row["frozen_recorded_current_predictions"] = deepcopy(prior)
            comparison_sources.append({**metadata, "local_predictions": deepcopy(prior["local_predictions"]),
                "raw_local_predictions": deepcopy(prior.get("raw_local_predictions", prior["local_predictions"])),
                "effective_predictions": deepcopy(row["candidate_predictions"])})
        raw_sources.append(row)
        print(json.dumps({"status": "development_frame_ready", "source_id": source["source_id"],
            "raw_detections": len(raw), "candidate_detections": len(accepted), "elapsed_seconds": round(elapsed, 3)}), flush=True)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != checkpoint_hash:
        raise RuntimeError("The experiment must not rewrite source checkpoint weights")
    manifest = {"schema_version": VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_hash, "bytes": checkpoint.stat().st_size},
        "references": {"directory": str(old_root), "annotation_sha256": old_hash, "selection_rule": "largest_verified_visible_source_pixel_box_per_class_then_source_and_object_id",
            "label_source": "USER_REFERENCE", "sources": selected, "class_names": classes,
            "embeddings_file": "user_reference_embeddings.npz", "embeddings_sha256": embedding_hash,
            "embeddings_shape": list(embeddings.shape), "extraction_seconds": embedding_timings},
        "development": {"directory": str(new_root), "annotation_sha256": new_hash, "source_ids": [source["source_id"] for source in new_review["sources"]],
            "role": "already_exposed_cross_session_development_not_final_holdout", "physical_environment_independence_established": False},
        "configuration": {"ultralytics_version": getattr(backend, "version", "injected_test_backend"), "device": "cpu", "threads": threads,
            "image_size": image_size, "raw_confidence": RAW_CONFIDENCE, "candidate_confidence": confidence,
            "iou": .7, "max_det": 300, "agnostic_nms": True, "weight_training": False,
            "text_encoder_used": False, "reference_preprocessing": "official_YOLOEVPSegPredictor_get_vpe"},
        "timing": {"model_load_seconds": round(loaded - started, 4), "total_seconds": round(time.monotonic() - started, 4)},
        "provider_origin": ORIGIN, "sources": raw_sources, "baseline_evidence_files": baseline_files,
        "api_calls": 0, "private_uploads": False, "camera_connections": 0, "formal_camera_configuration_modified": False,
        "limitations": ["Human references condition frozen features; this is not weight training.",
            "Development labels and boxes never enter reference embedding extraction or model inference.",
            "Reference-unsupported development classes remain misses, never relabeled or removed.",
            "Occluded/uncertain regions are neither reference positives nor false background training labels.",
            "These exposed sessions cannot establish independent held-out or cross-environment 80% precision/recall."]}
    (directory / "raw_predictions.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    if comparison_sources:
        comparison = {"schema_version": "live_pipeline_evaluation_v1", "observations": comparison_sources,
            "comparison_role": "offline_new_backend_candidate_vs_frozen_recorded_yolo_not_recorded_cloud_correction",
            "policy_labels": {"local_predictions": "frozen_recorded_yolo", "effective_predictions": "yoloe_visual_reference_candidate"},
            "candidate_provider_origin": ORIGIN, "input_evidence_files": baseline_files,
            "reference_annotation_sha256": new_hash, "source_experiment": "raw_predictions.json",
            "api_calls": 0, "training_started": False}
        (directory / "candidate_vs_frozen_yolo.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        derive_common_policy_manifests(directory)
    return {"directory": str(directory), "classes": classes, "development_frames": len(raw_sources),
        "timing": manifest["timing"], "checkpoint_sha256": checkpoint_hash, "api_calls": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--derive-only", type=Path, help="Derive common-dedup policies from saved raw outputs; no model")
    parser.add_argument("--baseline-evidence-csv", type=Path)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--imgsz", type=int, default=640, choices=(320, 640, 960))
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    args = parser.parse_args(argv)
    if args.derive_only:
        print(json.dumps(derive_common_policy_manifests(args.derive_only), ensure_ascii=True), flush=True)
        return 0
    if any(getattr(args, key) is None for key in ("references", "development", "checkpoint", "output_parent")):
        parser.error("Specify references, development, checkpoint and output-parent, or use derive-only")
    result = run_experiment(args.references, args.development, args.checkpoint, args.output_parent,
        confidence=args.confidence, image_size=args.imgsz, threads=args.threads, baseline_evidence_csv=args.baseline_evidence_csv)
    print(json.dumps({"status": "complete", **result}, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
