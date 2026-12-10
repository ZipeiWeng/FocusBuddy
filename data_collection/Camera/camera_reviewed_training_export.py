"""Export explicitly reviewed local boxes for a development-only training pilot.

No model, camera, API, automatic labels or training is used here. Human class
checkmarks alone are deliberately insufficient. Source pixels and reviews stay
unchanged; every successful export gets a new UUID directory.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

from .ai_pose_paths import local_path
from .verification_scene_review import _box, _source_pixels, _stamp


VERSION = "recognition_training_export_v1"
SPLITS = ("train", "val", "test")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _name(value):
    if (not isinstance(value, str) or not value.strip() or value != value.strip()
            or len(value) > 120 or any(ord(char) < 32 for char in value)
            or value.casefold() in {"unknown", "uncertain", "no_object", "none"}):
        raise ValueError("A specific, explicitly reviewed class name is required")
    return value


def _human(value):
    return isinstance(value, str) and bool(value.strip()) and not value.startswith("pending_")


def _time(value):
    if not isinstance(value, str):
        raise ValueError("Human confirmation requires an explicit timestamp")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("Invalid human confirmation timestamp") from error
    if result.tzinfo is None:
        raise ValueError("Human confirmation timestamp must include its timezone")
    return result


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _write_new(path, data):
    with path.open("xb") as stream:
        stream.write(data)


def _aliases(values):
    if values is None:
        return {}
    if not isinstance(values, dict) or len(values) > 200:
        raise ValueError("Class aliases must be an explicit bounded mapping")
    result = {_name(old): _name(new) for old, new in values.items()}
    if any(new in result and result[new] != new for new in result.values()):
        raise ValueError("Chained class aliases are not supported")
    return result


def _unresolved_free_training_crop(pixels, annotations, unresolved, target_class, source):
    """Largest exact-pixel rectangle containing a target and no unresolved box.

    Pixel footprints conservatively round blocked boxes outwards. Other visible
    boxes are clipped by the same deterministic image crop, never relabelled.
    """
    import cv2
    height, width = pixels.shape[:2]
    targets = [a for a in annotations if a["class_name"] == target_class]
    if not targets:
        raise ValueError("Training crop requires a fully visible human-confirmed target class")
    blocked = [(max(0, math.floor(b["bbox_xyxy"][0])), max(0, math.floor(b["bbox_xyxy"][1])),
                min(width, math.ceil(b["bbox_xyxy"][2])), min(height, math.ceil(b["bbox_xyxy"][3]))) for b in unresolved]
    best = None
    for target in targets:
        tx1, ty1, tx2, ty2 = target["bbox_xyxy"]
        lefts = {0, *(b[2] for b in blocked if b[2] <= tx1)}
        rights = {width, *(b[0] for b in blocked if b[0] >= tx2)}
        for x1 in sorted(lefts):
            for x2 in sorted(rights):
                y1, y2 = 0, height
                possible = True
                for bx1, by1, bx2, by2 in blocked:
                    if x1 >= bx2 or x2 <= bx1:
                        continue
                    if by2 <= ty1:
                        y1 = max(y1, by2)
                    elif by1 >= ty2:
                        y2 = min(y2, by1)
                    else:
                        possible = False
                        break
                if possible and y1 <= ty1 < ty2 <= y2 and x1 <= tx1 < tx2 <= x2:
                    rank = ((x2-x1)*(y2-y1), -x1, -y1, x2, y2)
                    if best is None or rank > best[0]:
                        best = (rank, (x1, y1, x2, y2))
    if best is None:
        raise ValueError("No unresolved-free exact-original crop contains the fully visible target")
    x1, y1, x2, y2 = best[1]
    cropped = pixels[y1:y2, x1:x2].copy()
    kept = []
    for annotation in annotations:
        ax1, ay1, ax2, ay2 = annotation["bbox_xyxy"]
        clipped = (max(ax1, x1), max(ay1, y1), min(ax2, x2), min(ay2, y2))
        if clipped[0] < clipped[2] and clipped[1] < clipped[3]:
            kept.append({**annotation, "source_bbox_xyxy": list(annotation["bbox_xyxy"]),
                "bbox_xyxy": [clipped[0]-x1, clipped[1]-y1, clipped[2]-x1, clipped[3]-y1],
                "bbox_transformation": "intersection_with_training_crop"})
    ok, encoded = cv2.imencode(".png", cropped)
    if not ok:
        raise ValueError("Training crop encoding failed")
    digest = _sha(cropped.tobytes())
    evidence = {"policy": "human_unresolved_free_training_crop_v1", "applied": (x1,y1,x2,y2)!=(0,0,width,height),
        "bbox_xyxy": [x1,y1,x2,y2], "target_class": target_class,
        "source_frame_sha256": source["source_frame_sha256"], "training_frame_sha256": digest,
        "source_width": width, "source_height": height, "training_width": x2-x1, "training_height": y2-y1,
        "excluded_unresolved_source_object_ids": [b["source_object_id"] for b in unresolved],
        "label_policy": "Only human-visible boxes intersecting the exact crop; unresolved boxes are excluded entirely",
        "evaluation_eligible": False}
    return encoded.tobytes(), kept, evidence


def _load_selected(selection, aliases):
    if not isinstance(selection, dict) or selection.get("split") not in SPLITS:
        raise ValueError("Each selection needs an explicit train/val/test split")
    directory = local_path(selection["review_directory"])
    path = directory / "independent_ground_truth.json"
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8-sig"))
    if value.get("schema_version") != "independent_object_ground_truth_v1":
        raise ValueError("Class-only reviews and model pseudo-labels are not training boxes")
    if value.get("class_scope") is not None:
        raise ValueError("Partial class-scoped reviews cannot certify complete training images")
    training_review = value.get("purpose") == "training_box_review"
    if not training_review and value.get("annotation_method") != "human_drawn_on_original_pixels_without_model_predictions":
        raise ValueError("Ordinary reviews require actual human-drawn original-image boxes")
    crop_class = selection.get("exclude_unresolved_around_class")
    if crop_class is not None:
        crop_class = _name(crop_class)
        if (selection["split"] != "train" or value.get("purpose") != "user_initiated_training_review" or
                value.get("annotation_method") != "human_drawn_on_original_pixels_without_model_predictions" or
                value.get("user_initiated") is not True or value.get("training_image_consent") is not True):
            raise ValueError("Unresolved-free cropping is opt-in manual development TRAIN only")
    quality = None
    if training_review:
        from .verification_box_audit import audit_box_review
        audited = audit_box_review(directory)
        if audited["review_sha256"] != _sha(raw):
            raise ValueError("Training-box review changed while being audited")
        quality = {source["source_id"]: source for source in audited["sources"]}
    sources = value.get("sources")
    if not isinstance(sources, list) or any(not isinstance(source, dict) for source in sources):
        raise ValueError("Human source images must be annotation objects")
    indexed = {source.get("source_id"): source for source in sources}
    if len(indexed) != len(sources):
        raise ValueError("Source IDs must be unique")
    selected = selection.get("source_ids")
    if (not isinstance(selected, list) or not selected or len(set(selected)) != len(selected)
            or any(identifier not in indexed for identifier in selected)):
        raise ValueError("Select explicit distinct existing source IDs")
    environment = selection.get("environment_id")
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("Supply an environment identifier, or an explicitly unverified one")
    prepared = []
    for identifier in selected:
        source = indexed[identifier]
        if crop_class is not None and (source.get("used_for_training") is not True or source.get("final_acceptance_eligible") is not False):
            raise ValueError("A held-out or unconsented source cannot enter training crop preparation")
        if source.get("complete") is not True or not _human(source.get("completeness_reviewer")):
            raise ValueError("Every selected source needs explicit human whole-image confirmation")
        completed = _time(source.get("completeness_at_utc"))
        if quality is not None and quality[identifier].get("training_export_eligible") is not True:
            raise ValueError("Pending, invalid or uncertain training boxes cannot be exported")
        if source.get("unlocalized_pending"):
            raise ValueError("Unlocalized pending objects require human boxes")
        session = source.get("session_id")
        if not isinstance(session, str) or not session.strip() or source.get("frame_id") is None or not source.get("sample_id"):
            raise ValueError("Original session/frame/sample identity is required")
        pixels = _source_pixels(directory, source)
        height, width = pixels.shape[:2]
        if (width, height) != (source.get("frame_width"), source.get("frame_height")):
            raise ValueError("Original dimensions changed")
        objects = source.get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError("This pilot requires nonempty fully reviewed object annotations")
        annotations = []; unresolved = []
        for obj in objects:
            if not isinstance(obj, dict) or not _human(obj.get("reviewer")):
                raise ValueError("Each box requires its own human reviewer")
            if (obj.get("verification_status") == "PSEUDO_LABEL" or obj.get("label_source") == "AI"
                    or obj.get("source") == "AI"):
                raise ValueError("Unverified AI pseudo-labels cannot enter training")
            updated = _time(obj.get("updated_at_utc"))
            if updated > completed:
                raise ValueError("An annotation changed after whole-image confirmation")
            box = _box(obj.get("bbox_xyxy"), (width, height))
            if box is None or obj.get("unlocalized_pending"):
                raise ValueError("Each reviewed object requires a real valid source-image box")
            visibility = obj.get("visibility")
            if visibility == "no_object":
                continue
            if visibility != "visible":
                if crop_class is not None and visibility in ("occluded", "uncertain"):
                    unresolved.append({"bbox_xyxy": list(box), "source_object_id": obj.get("object_id")})
                    continue
                raise ValueError("Unresolved occluded/uncertain regions need a supported ignore policy")
            original_name = _name(obj.get("class_name"))
            annotations.append({"class_name": aliases.get(original_name, original_name),
                "original_class_name": original_name, "bbox_xyxy": list(box),
                "human_verified": True, "reviewer": obj["reviewer"],
                "reviewed_at_utc": obj.get("bbox_reviewed_at_utc") or obj["updated_at_utc"],
                "source_object_id": obj.get("object_id")})
        if not annotations:
            raise ValueError("Empty/background-only images are outside this minimal pilot")
        encoded = (directory / source["image_path"]).read_bytes()
        if _sha(encoded) != source["image_sha256"]:
            raise ValueError("Original image changed during export preparation")
        training_crop = None
        training_width, training_height = width, height
        training_frame_sha256 = _sha(pixels.tobytes())
        if crop_class is not None:
            encoded, annotations, training_crop = _unresolved_free_training_crop(
                pixels, annotations, unresolved, aliases.get(crop_class,crop_class), source)
            training_width, training_height = training_crop["training_width"], training_crop["training_height"]
            training_frame_sha256 = training_crop["training_frame_sha256"]
        prepared.append({"source": deepcopy(source), "image": encoded,
            "training_width": training_width, "training_height": training_height,
            "training_frame_sha256": training_frame_sha256, "training_crop": training_crop,
            "annotations": annotations, "split": selection["split"],
            "environment_id": environment.strip(), "group_id": str(selection.get("group_id") or session),
            "review_directory": str(directory), "review_path": path, "review_sha256": _sha(raw),
            "annotation_method": value.get("annotation_method"), "purpose": value.get("purpose")})
    return prepared, (path, raw)


def export_reviewed_dataset(selections, baseline_names, *, output_parent, consent=False, class_aliases=None,evaluation_only=False):
    """Copy verified originals into a new, session-separated pilot dataset.

    ``selections`` explicitly assign source IDs, split and environment ID; this
    function never infers a training/test role from observed model performance.
    Existing reviewed development samples remain exposed development data.
    """
    if consent is not True:
        raise PermissionError("Local training-image copies require explicit authorization")
    if type(evaluation_only)is not bool:raise ValueError("Evaluation-only export must be explicit boolean")
    if (not isinstance(baseline_names, (list, tuple)) or len(baseline_names) < 80
            or any(not isinstance(name, str) for name in baseline_names)
            or len(set(baseline_names)) != len(baseline_names)):
        raise ValueError("Supply the parent's complete ordered names, preserving all original COCO IDs")
    base = [_name(name) for name in baseline_names]
    from .camera_candidate_training import COCO_NAMES
    if base[:80] != list(COCO_NAMES):
        raise ValueError("The parent's first 80 COCO names/IDs must remain unchanged")
    aliases = _aliases(class_aliases)
    if any(name in base and aliases.get(name, name) != name for name in aliases):
        raise ValueError("Aliases cannot rename existing COCO classes or their IDs")
    if not isinstance(selections, list) or not selections:
        raise ValueError("Explicit reviewed source selections are required")
    prepared = []; snapshots = []
    for selection in selections:
        items, snapshot = _load_selected(selection, aliases)
        prepared.extend(items); snapshots.append(snapshot)
    # Either a session or an explicitly connected group binds all its frames.
    owners = {}; image_owners = {}; unique = []; duplicates = []
    for item in prepared:
        source = item["source"]; split = item["split"]
        for key in (("session", source["session_id"]), ("group", item["group_id"])):
            if key in owners and owners[key] != split:
                raise ValueError("Source session/group leakage across dataset splits")
            owners[key] = split
        for digest in (source["source_frame_sha256"], source["image_sha256"], item["training_frame_sha256"], _sha(item["image"])):
            if digest in image_owners and image_owners[digest] != split:
                raise ValueError("Identical original images cannot cross dataset splits")
            image_owners[digest] = split
        existing = next((old for old in unique if old["source"]["source_frame_sha256"] == source["source_frame_sha256"]), None)
        if existing is not None:
            labels = lambda row: sorted((a["class_name"], tuple(a["bbox_xyxy"])) for a in row["annotations"])
            if (labels(existing) != labels(item) or existing["training_frame_sha256"] != item["training_frame_sha256"]):
                raise ValueError("Duplicate original pixels have conflicting human annotations")
            duplicates.append({"source_id": source["source_id"], "review_directory": item["review_directory"],
                               "reason": "identical pixels and same annotations in same split"})
            continue
        unique.append(item)
    counts = {split: sum(item["split"] == split for item in unique) for split in SPLITS}
    if evaluation_only and(counts['train']or not counts['val']or not counts['test']):
        raise ValueError("Evaluation-only seed export requires val/test only, with no manual train frames")
    if not evaluation_only and not all(counts.values()):
        raise ValueError("This export requires nonempty session-separated train/val/test splits")
    names = base + sorted({a["class_name"] for item in unique for a in item["annotations"]} - set(base))
    class_map = {name: index for index, name in enumerate(names)}
    parent = local_path(output_parent)
    for item in unique:
        review = local_path(item["review_directory"])
        if parent == review or parent.is_relative_to(review):
            raise ValueError("Export outside source review directories; never alter the original dataset")
    for path, raw in snapshots:
        if path.read_bytes() != raw:
            raise ValueError("Human review changed before export; review the new revision")
    output = parent / ("reviewed_dataset_" + uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    _write_new(output / ".gitignore", b"*\n")
    for split in SPLITS:
        (output / "images" / split).mkdir(parents=True)
        (output / "labels" / split).mkdir(parents=True)
    samples = []
    for item in unique:
        source = item["source"]; split = item["split"]; sample_id = uuid4().hex
        image_rel = f"images/{split}/{sample_id}.png"; label_rel = f"labels/{split}/{sample_id}.txt"
        width, height = item["training_width"], item["training_height"]
        lines = []
        for annotation in item["annotations"]:
            x1, y1, x2, y2 = annotation["bbox_xyxy"]
            lines.append(f"{class_map[annotation['class_name']]} {(x1+x2)/2/width:.8f} "
                         f"{(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
        labels = ("\n".join(lines) + "\n").encode("utf-8")
        _write_new(output / image_rel, item["image"]); _write_new(output / label_rel, labels)
        samples.append({"schema_version": "recognition_training_sample_v1", "sample_id": sample_id,
            "split": split, "user_id": "local", "session_id": source["session_id"],
            "group_id": item["group_id"], "environment_id": item["environment_id"], "environment_verified": False,
            "frame_id": source["frame_id"], "source_sample_id": source["sample_id"], "timestamp_utc": source.get("timestamp_utc"),
            "image_path": image_rel, "label_path": label_rel, "image_sha256": _sha(item["image"]),
            "label_sha256": _sha(labels), "source_frame_sha256": source["source_frame_sha256"],
            "training_frame_sha256": item["training_frame_sha256"], "training_crop": item["training_crop"],
            "width": width, "height": height, "annotations": item["annotations"],
            "label_source": "User", "verification_status": "HUMAN_VERIFIED", "bbox_verified": True,
            "annotation_complete": True, "sample_consent": True, "valid": True, "export_eligible": True,
            "source_review_directory": item["review_directory"], "source_review_sha256": item["review_sha256"],
            "source_id": source["source_id"], "source_image_path": source["image_path"],
            "source_annotation_method": item["annotation_method"], "source_review_purpose": item["purpose"],
            "whole_frame_reviewer": source["completeness_reviewer"], "whole_frame_confirmed_at_utc": source["completeness_at_utc"],
            "development_exposed": True, "final_acceptance_eligible": False})
    dataset = {"path": str(output), "train": "images/train", "val": "images/val", "test": "images/test",
               "names": {index: name for index, name in enumerate(names)}}
    dataset_bytes = _json_bytes(dataset)
    _write_new(output / "dataset.yaml", dataset_bytes)
    manifest = {"schema_version": VERSION, "created_at": _stamp(), "user_id": "local",
        "class_map": class_map, "base_class_names": base, "class_aliases": aliases,
        "alias_policy": "Only explicitly supplied mappings; source labels preserved in original_class_name",
        "samples": samples, "split_counts": counts, "grouping": "Explicit source sessions and connected group IDs",
        "duplicate_sources_skipped": duplicates, "dataset_yaml_sha256": _sha(dataset_bytes),
        "training_started": False, "model_weights_modified": False, "ready_for_training": not evaluation_only,
        "training_image_consent": True, "cross_user_sharing_authorized": False,
        "pilot": True, "evaluation_role": "exposed_development_pilot", "final_acceptance_eligible": False,
        "physical_environment_independence_verified": False,
        "warnings": ["Small, previously exposed development images do not establish accuracy or cross-environment generalisation.",
                     "Nonempty splits and valid boxes do not imply enough data to preserve old COCO capabilities or learn new classes."]}
    # The manifest is the commit marker and is written last. A concurrent edit
    # leaves only an incomplete directory, never a ready-to-train manifest.
    for path, raw in snapshots:
        if path.read_bytes() != raw:
            raise ValueError("Human review changed during export; do not train this incomplete export")
    _write_new(output / "manifest.json", _json_bytes(manifest))
    return {"directory": str(output), "dataset_yaml": str(output / "dataset.yaml"),
        "manifest": str(output / "manifest.json"), "manifest_sha256": _sha((output / "manifest.json").read_bytes()),
        "split_counts": counts, "classes": len(class_map), "images": len(samples),
        "training_started": False, "api_calls": 0, "final_acceptance_eligible": False}
