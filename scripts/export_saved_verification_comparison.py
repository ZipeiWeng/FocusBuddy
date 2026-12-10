"""Export already-scored, same-source model comparisons locally. Never call AI.

The AVI is a labelled source-frame STILL SLIDESHOW, not continuous/live video.
Input trials/reviews and their historical live video are never modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import _source_pixels, render_source_comparison


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy(source, destination):
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        shutil.copyfileobj(incoming, outgoing)
    return {"path": destination.name, "sha256": _sha(destination), "copied_from": str(source)}


def _comparison_identity(model_label=None, model_slug=None):
    """A model's display role must be explicit; never label Sol as Terra."""
    if model_label is None and model_slug is None:
        return "Terra Max", "terra_max", "terra"
    if model_label is None:
        model_label = {"terra_max": "Terra Max", "sol_max": "Sol Max"}.get(model_slug)
        if model_label is None:
            raise ValueError("A custom comparison slug requires an explicit model label")
    if (not isinstance(model_label, str) or not model_label.strip() or len(model_label) > 100 or
            any(ord(c) < 32 for c in model_label)):
        raise ValueError("Use a bounded, nonempty comparison model label")
    if model_slug is None:
        model_slug = re.sub(r"[^a-z0-9]+", "_", model_label.casefold()).strip("_")
    if not isinstance(model_slug, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,40}", model_slug):
        raise ValueError("Comparison slug must be a safe local filename component")
    families = [family for family in ("terra", "sol") if re.search(r"\b"+family+r"\b", model_label.casefold())]
    if len(families) != 1 or not re.search(r"(?:^|[_-])"+families[0]+r"(?:[_-]|$)", model_slug):
        raise ValueError("Explicit comparison label and slug must identify the same Terra or Sol family")
    return model_label.strip(), model_slug, families[0]


def _read_validated(reference_directory, comparison_directory, *, comparison_model_label=None, comparison_model_slug=None):
    _, _, comparison_family = _comparison_identity(comparison_model_label, comparison_model_slug)
    directories = [local_path(reference_directory), local_path(comparison_directory)]
    reviews = [_json(directory / "review_manifest.json") for directory in directories]
    scores = [_json(directory / "scene_evaluation.json") for directory in directories]
    labels_hashes = [_sha(directory / "human_labels.json") for directory in directories]
    if labels_hashes[0] != labels_hashes[1]:
        raise ValueError("Both models must use the byte-identical independent human labels")
    source_ids = scores[0].get("comparison_source_ids")
    if not isinstance(source_ids, list) or not source_ids or source_ids != scores[1].get("comparison_source_ids"):
        raise ValueError("Reference and comparison evaluations must use exactly the same ordered source IDs")
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("Source IDs must be unique")
    for field in ("schema_version", "match_iou", "classification_matching_rule", "class_aliases_version", "declared_class_aliases"):
        if scores[0].get(field) != scores[1].get(field):
            raise ValueError("Evaluation rule mismatch: " + field)
    if scores[0]["metrics"]["local_only"] != scores[1]["metrics"]["local_only"]:
        raise ValueError("Frozen local baseline metrics differ")
    sources = [{source["source_id"]: source for source in review["sources"]} for review in reviews]
    identities = []
    for identifier in source_ids:
        pair = [values.get(identifier) for values in sources]
        if any(source is None for source in pair):
            raise ValueError("An evaluated source is missing from a review")
        for field in ("session_id", "frame_id", "sample_id", "source_frame_sha256", "image_sha256", "local_detections"):
            if pair[0].get(field) != pair[1].get(field):
                raise ValueError("Frozen source/baseline mismatch: " + identifier + " / " + field)
        for directory, source in zip(directories, pair):
            _source_pixels(directory, source)
        if pair[0].get("ai_model") and "5.4" not in str(pair[0]["ai_model"]).casefold():
            raise ValueError("Reference model metadata does not identify GPT-5.4")
        if pair[1].get("ai_model") and not re.search(r"(?:^|[-_])"+comparison_family+r"(?:[-_]|$)", str(pair[1]["ai_model"]).casefold()):
            raise ValueError("Comparison model metadata does not identify the explicitly selected " + comparison_family)
        identities.append({"source_id": identifier, **{key: pair[0].get(key) for key in
            ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256", "image_sha256")},
            "reference_request_id": pair[0].get("request_id"), "comparison_request_id": pair[1].get("request_id"),
            "reference_model": pair[0].get("ai_model"), "comparison_model": pair[1].get("ai_model")})
    candidates = [[(item["candidate_id"], item["source_id"], item["bbox_xyxy"]) for item in review["candidates"]]
                  for review in reviews]
    if candidates[0] != candidates[1]:
        raise ValueError("Frozen candidate IDs/boxes differ between reviews")
    for review, score in zip(reviews, scores):
        if review.get("comparison_source_ids", source_ids) != source_ids:
            raise ValueError("Evaluation source subset does not match its review manifest")
        transfer = review.get("target_reuse") or {}
        if transfer.get("reference_human_labels_sha256", labels_hashes[0]) != labels_hashes[0]:
            raise ValueError("Frozen-label transfer audit does not match human-label bytes")
        if score["metrics"]["ai_corrected"]["reviewed_count"] != scores[0]["metrics"]["local_only"]["reviewed_count"]:
            raise ValueError("Models do not share the same assessable target denominator")
    return directories, reviews, scores, labels_hashes[0], identities


def _slideshow(images, destination, *, fps, seconds_per_source):
    import cv2
    expected_shape = images[0].shape
    if any(image.shape != expected_shape for image in images):
        raise ValueError("Saved comparison dimensions differ; refusing to distort source images")
    height, width = expected_shape[:2]
    if width % 2 or height % 2:
        raise ValueError("Comparison dimensions must be even for the slideshow codec")
    repeats = max(1, round(fps*seconds_per_source))
    # OpenCV may not accept long Win32 paths. Encode to a short private temp
    # path, then copy exclusively into the new export directory.
    with tempfile.TemporaryDirectory(prefix="fb_comparison_export_") as temporary:
        short_path = Path(temporary) / "slideshow.avi"
        writer = cv2.VideoWriter(str(short_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("MJPG video writer is unavailable; no live video was changed")
        try:
            for image in images:
                for _ in range(repeats):
                    writer.write(image)
        finally:
            writer.release()
        reader = cv2.VideoCapture(str(short_path))
        decoded = 0
        try:
            while True:
                ok, image = reader.read()
                if not ok:
                    break
                if image.shape[:2] != (height, width):
                    raise RuntimeError("Slideshow decoding changed frame dimensions")
                decoded += 1
        finally:
            reader.release()
        if decoded != len(images)*repeats:
            raise RuntimeError("Slideshow did not decode to the expected number of still frames")
        file = _copy(short_path, destination)
    return {**file, "source_still_count": len(images), "encoded_frames": decoded, "fps": fps,
            "seconds_per_source": repeats/fps, "duration_seconds": decoded/fps,
            "kind": "SOURCE_FRAME_STILL_SLIDESHOW", "continuous_video": False, "live_video": False,
            "note": "Repeated encoded frames allow reading still annotations; they are not new camera frames or inferences."}


def export_comparison(reference_directory, comparison_directory, output_parent=None, *, seconds_per_source=4., fps=10.,
                      comparison_model_label=None, comparison_model_slug=None):
    """Package existing local comparison evidence into a short unique folder."""
    if (isinstance(seconds_per_source, bool) or not isinstance(seconds_per_source, (int, float)) or
            not math.isfinite(seconds_per_source) or not 0 < seconds_per_source <= 30 or
            isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 30):
        raise ValueError("Use finite seconds_per_source in (0,30] and fps in (0,30]")
    model_label, model_slug, family = _comparison_identity(comparison_model_label, comparison_model_slug)
    directories, reviews, scores, labels_hash, sources = _read_validated(reference_directory, comparison_directory,
        comparison_model_label=model_label, comparison_model_slug=model_slug)
    parent = local_path(output_parent if output_parent is not None else ROOT / "data/Camera/comparison_exports")
    output = parent / (model_slug+"_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    copied = []
    for name, directory in zip(("gpt54_reference", model_slug+"_comparison"), directories):
        target = output / name; target.mkdir()
        for filename in ("scene_predictions.csv", "scene_report.md", "scene_evaluation.json", "label_transfer_audit.json"):
            path = directory / filename
            if path.is_file():
                copied.append({"relative_path": f"{name}/{filename}", **_copy(path, target / filename)})
    # Reuse exact stored annotated PNGs when available. The fallback calls the
    # existing deterministic OFFLINE renderer on the same recorded predictions.
    import cv2
    import numpy as np
    images, screenshots = [], []
    for source in sources:
        identifier = source["source_id"]
        source_png = directories[1] / f"source_{identifier}_offline_comparison.png"
        destination = output / f"local_vs_{family}_source_{identifier}.png"
        if source_png.is_file():
            file = _copy(source_png, destination)
            pixels = cv2.imdecode(np.frombuffer(destination.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        else:
            pixels = render_source_comparison(directories[1], identifier)
            ok, encoded = cv2.imencode(".png", pixels)
            if not ok:
                raise ValueError("Cannot encode offline comparison screenshot")
            with destination.open("xb") as stream: stream.write(encoded.tobytes())
            file = {"path": destination.name, "sha256": _sha(destination), "rendered_from_recorded_evidence": True}
        if pixels is None:
            raise ValueError("Saved comparison PNG cannot be decoded")
        screenshots.append({**source, **file, "scope": "SOURCE_FRAME_OFFLINE_AI_CORRECTION_NOT_REALTIME"})
        images.append(pixels)
    slideshow = _slideshow(images, output / f"local_vs_{family}_source_stills_NOT_LIVE.avi", fps=float(fps), seconds_per_source=float(seconds_per_source))
    import csv
    local_accuracy = scores[0]["metrics"]["local_only"]["accuracy"]
    rows = []
    for label, metric in (("Local YOLO + Hand ROI", scores[0]["metrics"]["local_only"]),
                          ("GPT-5.4 source-frame offline AI correction", scores[0]["metrics"]["ai_corrected"]),
                          (model_label+" source-frame offline AI correction", scores[1]["metrics"]["ai_corrected"])):
        accuracy = metric["accuracy"]
        rows.append({"scheme": label, "source_count": len(sources), "assessable_targets": metric["reviewed_count"],
            "correct": metric["correct"], "wrong_class": metric["wrong_class"], "unknown": metric["unknown_count"],
            "accuracy_percent": 100*accuracy if accuracy is not None else None,
            "improvement_vs_local_percentage_points": 100*(accuracy-local_accuracy) if accuracy is not None and local_accuracy is not None else None,
            "scope": "same_human_reviewed_frozen_source_subset_not_full_scene_detection_accuracy"})
    with (output / "comparison_metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    manifest = {"schema_version": "saved_verification_comparison_export_v2", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_model_label": model_label, "comparison_model_slug": model_slug, "comparison_model_family": family,
        "reference_review": str(directories[0]), "comparison_review": str(directories[1]),
        "human_labels_sha256": labels_hash, "comparison_source_ids": [source["source_id"] for source in sources],
        "human_target_universe_and_local_baseline_equal": True,
        "classification_matching_rule": scores[0].get("classification_matching_rule"),
        "class_aliases_version": scores[0].get("class_aliases_version"), "match_iou": scores[0].get("match_iou"),
        "images": screenshots, "copied_reports": copied, "slideshow": slideshow, "metrics": rows,
        "network_or_api_used": False, "camera_opened": False, "new_model_inference_performed": False,
        "original_trials_and_live_videos_modified": False, "human_labels_are_independent_reference": True,
        "scope_note": "Selected frozen human-reviewed candidate classification on identical original frames. Excluded sources are outside all denominators; no claim of full-scene recall or mAP. This export does not reconstruct real-time AI adoption.",
        "input_file_hashes": [{"directory": str(directory), "files": {name: _sha(directory / name) for name in
            ("review_manifest.json", "human_labels.json", "scene_evaluation.json")}} for directory in directories]}
    (output / "export_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output / "README.txt").write_text(
        f"Local / GPT-5.4 / {model_label}: SAME original source frames and human targets.\n"
        "The AVI is a source-frame STILL SLIDESHOW, NOT continuous or live footage.\n"
        "Its repeated frames are for reading annotations, not additional inferences.\n"
        "PNG/AVI right panels show recorded source-frame offline AI correction; AI labels are not ground truth.\n"
        "Original live video, trial files and human labels were not changed. No API or camera was used for this export.\n"
        "See comparison_metrics.csv, copied reports and export_manifest.json for exact scope and hashes.\n", encoding="utf-8")
    return {"directory": str(output), "source_ids": manifest["comparison_source_ids"],
            "metrics_csv": str(output / "comparison_metrics.csv"), "slideshow": str(output / slideshow["path"]),
            "screenshots": len(screenshots), "manifest": str(output / "export_manifest.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-review", required=True, type=Path, help="Previous model review scored on the SAME explicit source subset")
    parser.add_argument("--comparison-review", required=True, type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--comparison-model-label", default=None, help="Default Terra Max; explicitly choose Sol Max for a Sol review")
    parser.add_argument("--comparison-model-slug", default=None, help="Safe output prefix; default terra_max, or sol_max when Sol Max is selected")
    parser.add_argument("--seconds-per-source", type=float, default=4.)
    parser.add_argument("--fps", type=float, default=10.)
    args = parser.parse_args(argv)
    result = export_comparison(args.reference_review, args.comparison_review, args.output_parent,
        seconds_per_source=args.seconds_per_source, fps=args.fps,
        comparison_model_label=args.comparison_model_label, comparison_model_slug=args.comparison_model_slug)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
