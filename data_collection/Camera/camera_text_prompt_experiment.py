"""Local frozen-taxonomy YOLOE development experiment, never a live default.

Run only in the explicitly prepared Temp environment. The official CLIP
tokenizer and MobileCLIP2 encoder are supplied locally; no automatic package or
model downloads are permitted. Image labels never choose the prompt vocabulary.
"""
from __future__ import annotations

import os
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["YOLO_OFFLINE"] = "true"

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from . import camera_object_taxonomy
from .camera_visual_prompt_experiment import (
    CHECKPOINT_NAME, CHECKPOINT_NAMES, RAW_CONFIDENCE, IDENTITY, UltralyticsVisualBackend,
    _read, _identity_key, derive_common_policy_manifests,
)
from .verification_scene_review import _source_pixels, _box

VERSION = "local_taxonomy_text_development_v1"
ORIGIN = "local_yoloe_taxonomy_text"
FROZEN_CLASSES = tuple(name for name in camera_object_taxonomy.CLASSES
    if name not in ("other", "uncertain", "no_object"))
PHYSICAL_ALIASES = {"monitor": ("computer monitor", "laptop computer", "television", "desktop computer"),
    "camera": ("camera", "action camera"), "mouse": ("computer mouse",), "cell phone": ("mobile phone",)}
PRIOR_REQUEST_ENTITIES = ("speaker", "circuit board", "electronic components")
TILE_BORDER_MARGIN = 1.


def fixed_tile_boxes(width, height):
    """Four equal 2/3-frame tiles anchored at image corners, with overlap."""
    if type(width) is not int or type(height) is not int or min(width, height) < 3:
        raise ValueError("Fixed tiles require an actual source image size")
    tile_width, tile_height = math.ceil(width * 2 / 3), math.ceil(height * 2 / 3)
    return [[left, top, left + tile_width, top + tile_height]
        for top in (0, height - tile_height) for left in (0, width - tile_width)]


def mapped_view_records(records, view_box, *, view_id, is_tile):
    """Keep original view-pixel boxes and add an explicit source mapping."""
    left, top, right, bottom = view_box
    width, height = right - left, bottom - top
    mapped = []
    for record in records:
        box = _box(record.get("bbox_xyxy"), (width, height))
        if box is None:
            raise ValueError("Model detection falls outside its own inference view")
        touches = bool(is_tile and (box[0] <= TILE_BORDER_MARGIN or box[1] <= TILE_BORDER_MARGIN
            or box[2] >= width - TILE_BORDER_MARGIN or box[3] >= height - TILE_BORDER_MARGIN))
        mapped.append({**deepcopy(record), "raw_model_bbox_xyxy": deepcopy(record["bbox_xyxy"]),
            "coordinate_space": "view_image_pixels", "source_bbox_xyxy": [box[0] + left, box[1] + top, box[2] + left, box[3] + top],
            "source_coordinate_space": "source_image_pixels", "inference_view_id": view_id,
            "tile_origin": {"source_bbox_xyxy": list(view_box), "offset_xy": [left, top]},
            "detection_source": "yoloe_taxonomy_text_tile" if is_tile else "yoloe_taxonomy_text_whole_frame",
            "tile_border_contact": touches, "candidate_view_eligible": not touches})
    return mapped


def frozen_vocabulary(mode="canonical"):
    """All pre-existing canonical entity classes, never the development labels."""
    if mode not in ("canonical", "physical-aliases", "prior-request-extension"):
        raise ValueError("Unsupported predeclared vocabulary policy")
    classes = list(FROZEN_CLASSES) if mode == "canonical" else [prompt
        for name in FROZEN_CLASSES for prompt in PHYSICAL_ALIASES.get(name, (name,))]
    if mode == "prior-request-extension":
        classes.extend(PRIOR_REQUEST_ENTITIES)
    encoded = json.dumps(classes, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return {"classes": classes, "sha256": hashlib.sha256(encoded).hexdigest(), "mode": mode,
        "raw_prompt_to_canonical": {name: camera_object_taxonomy.canonical_class(name) for name in classes},
        "taxonomy_version": camera_object_taxonomy.TAXONOMY_VERSION,
        "source_module": str(Path(camera_object_taxonomy.__file__).resolve()),
        "source_module_sha256": hashlib.sha256(Path(camera_object_taxonomy.__file__).read_bytes()).hexdigest(),
        "selection_rule": "all_existing_project_entity_classes_with_predeclared_physical_aliases_and_optional_prior_user_requests",
        "prior_request_entities": list(PRIOR_REQUEST_ENTITIES) if mode == "prior-request-extension" else [],
        "development_labels_used": False}


class UltralyticsTextBackend(UltralyticsVisualBackend):
    def __init__(self, checkpoint, encoder, classes, *, image_size=640, threads=4, runtime_directory=None):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        os.environ["YOLO_OFFLINE"] = "true"
        if runtime_directory is not None:
            os.environ["YOLO_CONFIG_DIR"] = str(runtime_directory)
        import numpy as np
        import torch
        import clip
        if not Path(clip.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
            raise RuntimeError("The CLIP tokenizer must come from the explicit isolated environment")
        from ultralytics import YOLOE, __version__, settings
        torch.set_num_threads(threads)
        self.np, self.torch = np, torch
        self.version, self.image_size = __version__, image_size
        self.checkpoint_name = Path(checkpoint).name
        self.provider_origin, self.model_label_source = ORIGIN, "PROJECT_TAXONOMY_TEXT_CONDITIONED_MODEL"
        # YOLO_CONFIG_DIR was set before importing Ultralytics, so this writes
        # only the new experiment's own settings file, not global settings.
        settings.update({"weights_dir": str(encoder.parent)})
        self.model = YOLOE(str(checkpoint))
        if not str(getattr(self.model.model, "text_model", "")).startswith("mobileclip2:"):
            raise RuntimeError("This checkpoint must use the explicitly supplied MobileCLIP2 encoder")
        began = time.monotonic()
        with torch.inference_mode():
            self.model.set_classes(list(classes))
        self.text_preparation_seconds = round(time.monotonic() - began, 4)
        self.embeddings = self.model.model.pe.detach().cpu().float().numpy().copy()
        if self.embeddings.ndim != 3 or self.embeddings.shape[1] != len(classes) or not np.isfinite(self.embeddings).all():
            raise ValueError("Invalid official text prompt embeddings")
        self.dependency_provenance = {name: {"version": importlib.metadata.version(name)}
            for name in ("clip", "ftfy", "regex", "tqdm", "torch", "torchvision", "ultralytics")}
        self.dependency_provenance["clip"]["module_path"] = str(Path(clip.__file__).resolve())


def run_experiment(development, checkpoint, encoder, output_parent, *, baseline_evidence_csv=None,
                   confidence=.25, image_size=640, threads=4, vocabulary_mode="canonical", tiling="whole-frame", backend_factory=None):
    if (type(confidence) not in (int, float) or not math.isfinite(confidence) or not RAW_CONFIDENCE <= confidence <= 1
            or image_size not in (320, 640, 960) or type(threads) is not int or not 1 <= threads <= 4):
        raise ValueError("Use bounded fixed inference parameters")
    vocabulary = frozen_vocabulary(vocabulary_mode)
    root, review, annotation_hash = _read(development)
    if tiling not in ("whole-frame", "fixed") or (tiling == "fixed" and len(review["sources"]) > 8):
        raise ValueError("Use whole-frame or the bounded eight-frame fixed tiling experiment")
    checkpoint, encoder = local_path(checkpoint), local_path(encoder)
    if checkpoint.name not in CHECKPOINT_NAMES or not checkpoint.is_file() or not 1024 <= checkpoint.stat().st_size <= 100 * 1024 * 1024:
        raise ValueError("An existing authorized YOLOE checkpoint is required; no automatic download")
    if encoder.name != "mobileclip2_b.ts" or not encoder.is_file() or not 1024 <= encoder.stat().st_size <= 300 * 1024 * 1024:
        raise ValueError("An existing official MobileCLIP2 text encoder is required; no automatic download")
    weight_hash, encoder_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest(), hashlib.sha256(encoder.read_bytes()).hexdigest()
    baseline, baseline_files = {}, []
    if baseline_evidence_csv:
        from .evaluate_live_pipeline import manifest_from_evidence_csv
        saved = manifest_from_evidence_csv(baseline_evidence_csv)
        baseline_files = saved["input_evidence_files"]
        for item in saved["observations"]:
            identity = _identity_key(item)
            if identity in baseline:
                raise ValueError("Duplicate frozen baseline source identity")
            baseline[identity] = item
    directory = local_path(output_parent) / ("taxonomy_text_" + vocabulary_mode.replace("-", "_") + ("_tiles_" if tiling == "fixed" else "_") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    (directory / "frozen_vocabulary.json").write_text(json.dumps(vocabulary, indent=2), encoding="utf-8")
    started = time.monotonic()
    backend = (backend_factory or UltralyticsTextBackend)(checkpoint, encoder, vocabulary["classes"],
        image_size=image_size, threads=threads, runtime_directory=directory / "runtime_config")
    loaded = time.monotonic()
    import numpy as np
    np.savez_compressed(directory / "project_text_embeddings.npz", embeddings=backend.embeddings)
    sources = []
    for source in review["sources"]:
        pixels = _source_pixels(root, source)
        began = time.monotonic()
        height, width = pixels.shape[:2]
        views = [("whole_frame", [0, 0, width, height], False)]
        if tiling == "fixed":
            views.extend(("tile_" + str(index + 1), box, True) for index, box in enumerate(fixed_tile_boxes(width, height)))
        raw, view_results, candidates = [], [], []
        for view_id, box, is_tile in views:
            left, top, right, bottom = box
            view_started = time.monotonic()
            records, speed = backend.predict(pixels[top:bottom, left:right])
            view_results.append({"view_id": view_id, "source_bbox_xyxy": box, "is_tile": is_tile,
                "elapsed_seconds": round(time.monotonic() - view_started, 4), "model_speed_ms": deepcopy(speed),
                "raw_model_detections": deepcopy(records)})
            mapped = mapped_view_records(records, box, view_id=view_id, is_tile=is_tile)
            # Whole-frame default keeps its previous raw serialization exactly;
            # fixed-view experiments retain raw local boxes plus source maps.
            raw.extend(deepcopy(records) if tiling == "whole-frame" else mapped)
            candidates.extend(record for record in mapped if record["confidence"] >= confidence and record["candidate_view_eligible"])
        elapsed = time.monotonic() - began
        predictions = [{"bbox_xyxy": deepcopy(item["source_bbox_xyxy"]), "class_name": item["class_name"],
            "confidence": item["confidence"], "source": ORIGIN, "accepted": True,
            "provider_origin": ORIGIN, "model_name": checkpoint.name,
            "label_verification": "UNVERIFIED_MODEL_WITH_PROJECT_TEXT_PROMPTS",
            **({key: deepcopy(item[key]) for key in ("raw_model_bbox_xyxy", "inference_view_id", "tile_origin", "detection_source", "tile_border_contact")}
               if tiling == "fixed" else {})} for item in candidates]
        row = {**{key: deepcopy(source.get(key)) for key in IDENTITY}, "raw_model_detections": deepcopy(raw),
            "candidate_predictions": predictions, "elapsed_seconds": round(elapsed, 4), "model_speed_ms": deepcopy(speed),
            "inference_views": view_results,
            "candidate_tile_border_exclusions": sum(record["confidence"] >= confidence and record.get("tile_border_contact", False) for record in raw)}
        prior = baseline.get(_identity_key(source))
        if baseline_evidence_csv and (prior is None or prior.get("legacy_missing_operational_predictions") or prior.get("local_predictions") is None):
            raise ValueError("Each development frame needs the exact available frozen baseline")
        if prior is not None:
            row["frozen_recorded_current_predictions"] = deepcopy(prior)
        sources.append(row)
        print(json.dumps({"status": "development_frame_ready", "source_id": source["source_id"],
            "raw_detections": len(raw), "candidate_detections": len(predictions), "inference_views": len(views),
            "candidate_tile_border_exclusions": row["candidate_tile_border_exclusions"], "elapsed_seconds": round(elapsed, 3)}), flush=True)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != weight_hash or hashlib.sha256(encoder.read_bytes()).hexdigest() != encoder_hash:
        raise RuntimeError("Source checkpoint and encoder must remain unchanged")
    manifest = {"schema_version": VERSION, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider_origin": ORIGIN, "vocabulary": vocabulary,
        "checkpoint": {"path": str(checkpoint), "sha256": weight_hash, "bytes": checkpoint.stat().st_size},
        "encoder": {"path": str(encoder), "sha256": encoder_hash, "bytes": encoder.stat().st_size,
            "official_release_url": "https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip2_b.ts"},
        "dependencies": getattr(backend, "dependency_provenance", {}), "python_executable": sys.executable,
        "configuration": {"ultralytics_version": getattr(backend, "version", "injected_test_backend"), "device": "cpu",
            "threads": threads, "image_size": image_size, "raw_confidence": RAW_CONFIDENCE,
            "candidate_confidence": confidence, "iou": .7, "max_det": 300, "agnostic_nms": True,
            "weight_training": False, "text_encoder_used": True, "automatic_installation": False,
            "vocabulary_origin": "pre_existing_project_taxonomy_not_development_labels",
            "tiling": {"mode": tiling, "views_per_frame": 5 if tiling == "fixed" else 1,
                "tile_geometry": "four_corners_each_ceil_two_thirds_source_width_and_height" if tiling == "fixed" else None,
                "tile_border_candidate_rule": "exclude_any_tile_box_within_one_source_pixel_of_any_tile_edge_keep_all_raw_whole_frame_eligible",
                "border_margin_view_pixels": TILE_BORDER_MARGIN,
                "border_contact_is_visibility_proof": False, "fixed_desktop_coordinates": False}},
        "development": {"directory": str(root), "annotation_sha256": annotation_hash,
            "source_ids": [source["source_id"] for source in review["sources"]],
            "role": "already_exposed_development_not_final_holdout", "physical_environment_independence_established": False},
        "timing": {"model_and_text_load_seconds": round(loaded - started, 4),
            "text_preparation_seconds": getattr(backend, "text_preparation_seconds", None),
            "total_seconds": round(time.monotonic() - started, 4)},
        "sources": sources, "baseline_evidence_files": baseline_files,
        "api_calls": 0, "private_uploads": False, "camera_connections": 0,
        "formal_camera_configuration_modified": False, "global_package_changes": False,
        "limitations": ["Project text prompts condition frozen model features; there is no weight training or cloud correction.",
            "All pre-existing project entity classes are frozen before inference; development labels never select words or thresholds.",
            "Raw detections remain unchanged; candidate and fusion comparisons use the same existing entity deduplication rule.",
            "These exposed frames cannot establish independent held-out or cross-environment precision/recall."]}
    (directory / "raw_predictions.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    derived = derive_common_policy_manifests(directory) if baseline_evidence_csv else None
    return {"directory": str(directory), "classes": vocabulary["classes"], "vocabulary_sha256": vocabulary["sha256"],
        "development_frames": len(sources), "timing": manifest["timing"], "derived": derived, "api_calls": 0}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--output-parent", type=Path, required=True)
    parser.add_argument("--baseline-evidence-csv", type=Path)
    parser.add_argument("--confidence", type=float, default=.25)
    parser.add_argument("--imgsz", type=int, choices=(320, 640, 960), default=640)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--vocabulary-mode", choices=("canonical", "physical-aliases", "prior-request-extension"), default="canonical")
    parser.add_argument("--tiling", choices=("whole-frame", "fixed"), default="whole-frame")
    args = parser.parse_args(argv)
    result = run_experiment(args.development, args.checkpoint, args.encoder, args.output_parent,
        baseline_evidence_csv=args.baseline_evidence_csv, confidence=args.confidence, image_size=args.imgsz, threads=args.threads,
        vocabulary_mode=args.vocabulary_mode, tiling=args.tiling)
    print(json.dumps({"status": "complete", **result}, ensure_ascii=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
