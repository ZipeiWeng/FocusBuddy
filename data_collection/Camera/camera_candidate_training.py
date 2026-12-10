"""Explicit local candidate training from a frozen baseline and reviewed export.

Importing or preparing a plan never loads YOLO, trains, opens a camera or uses an
API. A completed candidate is an experimental checkpoint, never a deployment or
an accuracy claim. Inputs and frozen V0 are retained unchanged.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from io import BytesIO
import json
import math
import os
from pathlib import Path
import socket
from uuid import uuid4
from unittest.mock import patch

from .ai_pose_paths import local_path
from .camera_model_versions import file_hash, verify_baseline

VERSION = "camera_candidate_training_plan_v1"
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _read(path):
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Training metadata exceeds its size bound")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _artifact(path, root=None):
    return {"path": str(path if root is None else path.relative_to(root)),
            "bytes": path.stat().st_size, "sha256": file_hash(path)}


def _inside(path, root):
    value = local_path(path)
    if not value.is_relative_to(root) or value == root or value.is_symlink():
        raise ValueError("Training input escaped its reviewed export")
    return value


def _identity(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " is required")
    return value


def _box(item, width, height):
    value = item.get("bbox_xyxy")
    if (not isinstance(value, list) or len(value) != 4 or
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value)):
        raise ValueError("Verified annotations require finite xyxy coordinates")
    x1, y1, x2, y2 = value
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height:
        raise ValueError("Verified annotation lies outside its original image")
    return x1, y1, x2, y2


def _labels(sample, classes):
    width, height = sample["width"], sample["height"]
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (width, height)):
        raise ValueError("Original integer image dimensions are required")
    annotations = sample.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError("Complete explicit annotations are required")
    lines = []
    for item in annotations:
        if not isinstance(item, dict) or item.get("class_name") not in classes:
            raise ValueError("An annotation has no declared training class")
        x1, y1, x2, y2 = _box(item, width, height)
        lines.append(f"{classes[item['class_name']]} {(x1+x2)/2/width:.8f} "
                     f"{(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _check_pixels(data, sample, *, pixel_identity_field="source_frame_sha256"):
    # Exported PNG pixels are BGR source identities; no model import is needed.
    from PIL import Image
    with Image.open(BytesIO(data)) as image:
        if image.mode != "RGB" or image.size != (sample["width"], sample["height"]):
            raise ValueError("Training PNG dimensions/channels do not match its source")
        rgb = image.tobytes()
    bgr = bytearray(len(rgb))
    bgr[0::3], bgr[1::3], bgr[2::3] = rgb[2::3], rgb[1::3], rgb[0::3]
    if hashlib.sha256(bgr).hexdigest() != sample.get(pixel_identity_field):
        raise ValueError("Training pixels do not match the human-reviewed original")


def _verify_manual_training_crop(sample, aliases):
    """Reproduce the train-only crop from its unchanged human-reviewed source."""
    from .camera_reviewed_training_export import _load_selected

    crop = sample["training_crop"]
    if (sample.get("split") != "train" or not isinstance(crop, dict)
            or crop.get("policy") != "human_unresolved_free_training_crop_v1"
            or sample.get("verification_status") != "HUMAN_VERIFIED"):
        raise ValueError("A cropped training image requires a human-reviewed train-only source")
    selection = {
        "review_directory": sample.get("source_review_directory"),
        "source_ids": [sample.get("source_id")],
        "environment_id": sample.get("environment_id"),
        "split": "train",
        "exclude_unresolved_around_class": crop.get("target_class"),
    }
    items, _ = _load_selected(selection, aliases)
    expected = items[0]
    original = expected["source"]
    if (original["source_frame_sha256"] != sample.get("source_frame_sha256")
            or original["session_id"] != sample.get("session_id")
            or original["frame_id"] != sample.get("frame_id")
            or original["sample_id"] != sample.get("source_sample_id")
            or expected["review_sha256"] != sample.get("source_review_sha256")
            or expected["annotations"] != sample.get("annotations")
            or expected.get("training_crop") != crop
            or expected.get("training_frame_sha256") != sample.get("training_frame_sha256")
            or hashlib.sha256(expected["image"]).hexdigest() != sample.get("image_sha256")):
        raise ValueError("Training crop no longer matches its exact reviewed source and labels")


def resolve_training_parent(baseline_manifest, parent_candidate_manifest=None):
    """Read-only lineage verification, keeping immutable V0 separate from parent.

    Older V1 manifests used parent_model_sha256=V0 and did not contain the new
    baseline_sha256/parent_candidate_manifest fields; those remain supported.
    """
    baseline_path = local_path(baseline_manifest)
    baseline = verify_baseline(baseline_path)
    root_sha = baseline["sha256"]
    if parent_candidate_manifest is None:
        return {"baseline_sha256": root_sha, "baseline_manifest": str(baseline_path),
            "parent_model_path": baseline["model_path"], "parent_model_sha256": root_sha,
            "parent_candidate_manifest": None, "parent_candidate_manifest_sha256": None,
            "parent_class_names": list(COCO_NAMES)}
    visited = set()
    def inspect(path, depth):
        path = local_path(path)
        if depth > 64 or str(path) in visited:
            raise ValueError("Candidate ancestry is cyclic or exceeds its bound")
        visited.add(str(path))
        value = _read(path)
        if (value.get("schema_version") != "camera_trained_candidate_v1" or
                value.get("training_started") is not True or value.get("training_completed") is not True or
                value.get("baseline_weights_modified") is not False):
            raise ValueError("Training parent must be a genuinely completed local candidate")
        ancestor = verify_baseline(value["baseline_manifest"])
        if ancestor["sha256"] != root_sha or value.get("baseline_sha256", root_sha) != root_sha:
            raise ValueError("Training parent belongs to a different immutable V0")
        weights = local_path(value["candidate_model_path"])
        if (not weights.is_file() or weights.suffix.lower() != ".pt" or
                file_hash(weights) != value.get("candidate_model_sha256") or
                value.get("candidate_model_sha256") == root_sha or weights.is_relative_to(baseline_path.parent)):
            raise ValueError("Parent candidate checkpoint is missing or changed")
        classes = (value.get("dataset") or {}).get("classes")
        if (not isinstance(classes, dict) or sorted(classes.values()) != list(range(len(classes)))
                or any(classes.get(name) != i for i, name in enumerate(COCO_NAMES))):
            raise ValueError("Parent candidate has an invalid or reordered class map")
        prior = value.get("parent_candidate_manifest")
        if prior:
            prior_path = local_path(prior)
            prior_value = inspect(prior_path, depth + 1)
            if (prior_value["candidate_model_sha256"] != value.get("parent_model_sha256") or
                    (value.get("parent_candidate_manifest_sha256") is not None and
                     file_hash(prior_path) != value["parent_candidate_manifest_sha256"])):
                raise ValueError("Candidate parent chain identity changed")
            prior_classes = prior_value["dataset"]["classes"]
            if any(classes.get(name) != class_id for name, class_id in prior_classes.items()):
                raise ValueError("Candidate ancestry reordered an existing class ID")
        elif value.get("parent_model_sha256") != root_sha:
            raise ValueError("Candidate ancestry does not lead to immutable V0")
        return value
    path = local_path(parent_candidate_manifest)
    parent = inspect(path, 1)
    classes = parent["dataset"]["classes"]
    return {"baseline_sha256": root_sha, "baseline_manifest": str(baseline_path),
        "parent_model_path": parent["candidate_model_path"],
        "parent_model_sha256": parent["candidate_model_sha256"],
        "parent_candidate_manifest": str(path), "parent_candidate_manifest_sha256": file_hash(path),
        "parent_class_names": [name for name, _ in sorted(classes.items(), key=lambda item: item[1])]}


def validate_dataset(dataset_yaml, *, pilot=False):
    """Verify every exported file, label, class ID and group before model load."""
    dataset_path = local_path(dataset_yaml)
    root = dataset_path.parent
    if dataset_path.name != "dataset.yaml" or not dataset_path.is_file():
        raise ValueError("Supply an existing reviewed export dataset.yaml")
    # Existing FocusBuddy exporter intentionally writes JSON-compatible YAML.
    # Rejecting arbitrary YAML also rejects embedded download instructions.
    config, manifest = _read(dataset_path), _read(root / "manifest.json")
    mixed=manifest.get("schema_version")=="recognition_training_export_v2_mixed"
    if manifest.get("schema_version") != "recognition_training_export_v1" and not mixed:
        raise ValueError("A verified FocusBuddy training export is required")
    if mixed and manifest.get("training_label_policy")!="user_authorised_pseudo_train_only":
        raise ValueError("Mixed training requires explicit pseudo-label policy")
    if set(config) != {"path", "train", "val", "test", "names"} or local_path(config["path"]) != root:
        raise ValueError("Use only the local reviewed export; downloads/extra dataset directives are prohibited")
    classes = manifest.get("class_map")
    if (not isinstance(classes, dict) or not classes or
            any(not isinstance(k, str) or not k.strip() or isinstance(v, bool) or not isinstance(v, int) for k, v in classes.items()) or
            sorted(classes.values()) != list(range(len(classes)))):
        raise ValueError("Explicit unique contiguous training class IDs are required")
    if any(classes.get(name) != index for index, name in enumerate(COCO_NAMES)):
        raise ValueError("Original COCO 80 class IDs/names must remain unchanged")
    names = {str(value): name for name, value in classes.items()}
    if config.get("names") != names:
        raise ValueError("Dataset names differ from the reviewed class map")
    for split in ("train", "val", "test"):
        if config[split] != "images/" + split:
            raise ValueError("Dataset split paths must remain inside the exported images directory")
    samples = manifest.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("No human-reviewed training images were exported")
    counts = {split: 0 for split in ("train", "val", "test")}
    seen_ids, seen_pixels, owner_splits, artifacts = set(), {}, {}, []
    seen_crop_pixels=set();pixel_roles={}
    for sample in samples:
        adaptive=(mixed and isinstance(sample,dict) and sample.get("supervision_scope")=="exact_object_crop")
        if not isinstance(sample, dict) or any(sample.get(k) is not True for k in
                (("valid","export_eligible","sample_consent") if adaptive else
                 ("valid", "export_eligible", "annotation_complete", "bbox_verified", "sample_consent"))):
            raise ValueError("Incomplete, unverified or unconsented samples cannot train a model")
        if adaptive:
            if (sample.get("split")!="train" or sample.get("pseudo_label_training_authorized") is not True or
                    sample.get("bbox_verified") is not False or sample.get("human_bbox_verified") is not False or
                    sample.get("annotation_complete") is not False or sample.get("full_image_complete") is not False or
                    sample.get("verification_status") not in ("PSEUDO_LABEL","AI_PSEUDO_LABEL","USER_CLASS_CONFIRMED") or
                    sample.get("is_ground_truth") is not False or len(sample.get("annotations",[]))!=1 or
                    not isinstance(sample.get("admission_manifest_path"),str) or not sample.get("admission_manifest_sha256")):
                raise ValueError("Automatic object crops must remain train-only non-ground-truth evidence")
            admission_path=local_path(sample["admission_manifest_path"])
            if file_hash(admission_path)!=sample["admission_manifest_sha256"]:
                raise ValueError("Automatic admission provenance changed")
            admission=_read(admission_path)
            if (admission.get("schema_version")!="object_training_admission_v1" or admission.get("status")!="ADMITTED" or
                    admission.get("sample_consent") is not True or admission.get("image_sha256")!=sample.get("image_sha256") or
                    admission.get("exact_crop_pixel_hash")!=sample.get("crop_pixel_hash") or
                    admission.get("source_identity",{}).get("source_frame_sha256")!=sample.get("source_frame_sha256") or
                    admission.get("class_name")!=sample["annotations"][0].get("class_name") or
                    admission.get("target_bbox_in_crop")!=sample["annotations"][0].get("bbox_xyxy")):
                raise ValueError("Automatic crop must match its admitted image, class, box and source")
            crop_hash=sample.get("crop_pixel_hash")
            if not isinstance(crop_hash,str) or len(crop_hash)!=64 or crop_hash in seen_crop_pixels:
                raise ValueError("Automatic crop pixels must be unique and identified")
            seen_crop_pixels.add(crop_hash)
        elif sample.get("verification_status") not in ("USER_CONFIRMED", "HUMAN_VERIFIED"):
            raise ValueError("AI pseudo-labels are not training ground truth")
        identifier = _identity(sample.get("sample_id"), "Sample ID")
        if identifier in seen_ids or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identifier):
            raise ValueError("Sample IDs must be unique safe filenames")
        seen_ids.add(identifier)
        split = sample.get("split")
        if split not in counts:
            raise ValueError("An explicit train/val/test assignment is required")
        counts[split] += 1
        user = _identity(sample.get("user_id") or manifest.get("user_id"), "User identity")
        session = _identity(sample.get("session_id"), "Source session")
        group = _identity(sample.get("group_id"), "Source group")
        for kind, token in (("session", session), ("group", group)):
            key = (user, kind, token)
            if key in owner_splits and owner_splits[key] != split:
                raise ValueError("Source session/group leaked across train/val/test")
            owner_splits[key] = split
        pixel_hash = _identity(sample.get("source_frame_sha256"), "Original pixel identity")
        if pixel_hash in seen_pixels and not (adaptive and pixel_roles.get(pixel_hash) is True and seen_pixels[pixel_hash]=="train"):
            raise ValueError("Duplicate original pixels cannot be independent training/evaluation samples")
        seen_pixels[pixel_hash] = split
        pixel_roles[pixel_hash]=adaptive
        image = _inside(root / "images" / split / (identifier + ".png"), root)
        label = _inside(root / "labels" / split / (identifier + ".txt"), root)
        if not image.is_file() or not label.is_file() or file_hash(image) != sample.get("image_sha256"):
            raise ValueError("Exported training image/label is missing or changed")
        raw_label = label.read_bytes()
        if raw_label.decode("utf-8-sig").splitlines() != _labels(sample, classes).decode("utf-8").splitlines():
            raise ValueError("Exported YOLO label differs from the verified human annotations")
        if sample.get("label_sha256") is not None and file_hash(label) != sample["label_sha256"]:
            raise ValueError("Exported YOLO label hash changed")
        pixel_identity_field = "crop_pixel_hash" if adaptive else "source_frame_sha256"
        if sample.get("training_crop") is not None:
            if adaptive:
                raise ValueError("Automatic object evidence cannot use the manual training crop protocol")
            _verify_manual_training_crop(sample, manifest.get("class_aliases") or {})
            pixel_identity_field = "training_frame_sha256"
        _check_pixels(image.read_bytes(), sample, pixel_identity_field=pixel_identity_field)
        artifacts.extend((_artifact(image, root), _artifact(label, root)))
    if not counts["train"] or not counts["val"]:
        raise ValueError("Nonempty session-separated train and validation splits are required")
    if manifest.get("split_counts") != counts:
        raise ValueError("Exported split counts disagree")
    if not pilot and (not manifest.get("ready_for_training") or not counts["test"] or len(samples) < 50):
        raise ValueError("Small/development or incomplete holdout datasets require explicit --pilot")
    # No unexpected images or labels may enter through directory scanning.
    expected = {item["path"] for item in artifacts}
    actual = {str(path.relative_to(root)) for folder in (root / "images", root / "labels")
              for path in folder.rglob("*") if path.is_file()}
    if actual != expected:
        raise ValueError("Unexpected image/label files would change the reviewed dataset")
    return {"dataset_root": str(root), "dataset_yaml": str(dataset_path),
            "manifest_sha256": file_hash(root / "manifest.json"), "dataset_yaml_sha256": file_hash(dataset_path),
            "classes": classes, "split_counts": counts, "sample_count": len(samples),
            "files": artifacts, "source_sessions": len({s["session_id"] for s in samples}),
            "pilot": bool(pilot), "test_scope": "development_only_not_unseen_generalisation",
            "physical_environment_independence_verified": False}


def prepare_training(baseline_manifest, dataset_yaml, output_root="data/Camera/model_versions/candidates", *,
                     pilot=False, epochs=3, imgsz=320, batch=1, threads=4, parent_candidate_manifest=None):
    for value, name in ((epochs, "epochs"), (imgsz, "imgsz"), (batch, "batch"), (threads, "threads")):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(name + " must be a positive integer")
    if imgsz % 32:
        raise ValueError("Training image size must be a multiple of 32")
    baseline_path = local_path(baseline_manifest)
    baseline = verify_baseline(baseline_path)
    parent_info = resolve_training_parent(baseline_path, parent_candidate_manifest)
    data = validate_dataset(dataset_yaml, pilot=pilot)
    if any(data["classes"].get(name) != index for index, name in enumerate(parent_info["parent_class_names"])):
        raise ValueError("Training dataset must preserve all parent class IDs, adding new classes only at the end")
    parent = local_path(output_root)
    protected = baseline_path.parent.parent if baseline_path.parent.parent.name == "baseline" else baseline_path.parent
    if parent.is_relative_to(protected) or parent.is_relative_to(local_path(data["dataset_root"])):
        raise ValueError("Candidate output cannot be inside frozen weights or the reviewed dataset")
    if parent_info["parent_candidate_manifest"] and parent.is_relative_to(local_path(parent_info["parent_candidate_manifest"]).parent):
        raise ValueError("Candidate output cannot overwrite its trained parent directory")
    directory = parent / ("candidate_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:10])
    directory.mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    parameters = {"epochs": epochs, "imgsz": imgsz, "batch": batch, "device": "cpu", "workers": 0,
                  "amp": False, "plots": False, "val": True, "save": True, "resume": False,
                  "pretrained": True, "seed": 17, "deterministic": True, "optimizer": "SGD",
                  "lr0": .001, "mosaic": 0., "mixup": 0., "copy_paste": 0., "cache": False,
                  "patience": 0, "verbose": True}
    plan = {"schema_version": VERSION, "created_at_utc": _stamp(), "directory": str(directory),
            "candidate_version": directory.name,
            **parent_info, "parent_model_name": Path(parent_info["parent_model_path"]).name,
            "dataset": data, "parameters": parameters,
            "cpu_threads": threads, "training_started": False, "candidate_model_path": None,
            "automatic_deployment": False, "network_allowed": False, "api_calls": 0,
            "evaluation_required": True, "accuracy_improvement_established": False,
            "class_expansion": len(data["classes"]) > len(parent_info["parent_class_names"]),
            "limitations": ["A few development images can overfit and cannot establish generalisation.",
                "Preserving COCO class IDs does not prove retention of COCO recognition quality.",
                "Class expansion may reinitialize the classification head; original ability is not guaranteed without replay data and validation.",
                "Compare V0 and the candidate on the same untouched independent test frames before deployment."]}
    _write_new(directory / "training_plan.json", plan)
    return {"directory": str(directory), "plan": str(directory / "training_plan.json"),
            "training_started": False, "sample_count": data["sample_count"], "split_counts": data["split_counts"],
            "pilot": bool(pilot), "api_calls": 0}


@contextmanager
def _offline_runtime(directory):
    """Dedicated local training process: no remote metrics, downloads or API."""
    def denied(*args, **kwargs):
        raise RuntimeError("Network access is disabled for local candidate training")
    settings = directory / "runtime_settings"
    settings.mkdir(exist_ok=False)
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"YOLO_CONFIG_DIR": str(settings), "YOLO_AUTOINSTALL": "false",
            "YOLO_OFFLINE": "true", "WANDB_MODE": "disabled", "COMET_MODE": "DISABLED", "CLEARML_OFFLINE_MODE": "1"}))
        for function in ("connect", "connect_ex"):
            stack.enter_context(patch.object(socket.socket, function, denied))
        stack.enter_context(patch.object(socket, "getaddrinfo", denied))
        stack.enter_context(patch.object(socket, "create_connection", denied))
        yield


def _load_yolo(path):
    from ultralytics import YOLO, settings
    for name in ("sync", "wandb", "mlflow", "comet", "clearml", "neptune", "dvc", "hub", "tensorboard"):
        if name in settings:
            settings[name] = False
    return YOLO(path)


def execute_training(plan_directory, *, yolo_factory=None):
    """Only this explicit entry point trains; tests may inject a local fake."""
    directory = local_path(plan_directory)
    plan = _read(directory / "training_plan.json")
    if plan.get("schema_version") != VERSION or local_path(plan.get("directory", "")) != directory:
        raise ValueError("A matching prepared training plan is required")
    baseline = verify_baseline(plan["baseline_manifest"])
    parent_info = resolve_training_parent(plan["baseline_manifest"], plan.get("parent_candidate_manifest"))
    if baseline["sha256"] != plan.get("baseline_sha256", plan.get("parent_model_sha256")):
        raise ValueError("Immutable training baseline identity changed")
    for key in ("parent_model_sha256", "parent_model_path"):
        if parent_info[key] != plan.get(key):
            raise ValueError("Training parent identity changed")
    if plan.get("parent_candidate_manifest_sha256") != parent_info["parent_candidate_manifest_sha256"]:
        raise ValueError("Training parent manifest changed after preparation")
    actual = validate_dataset(plan["dataset"]["dataset_yaml"], pilot=plan["dataset"]["pilot"])
    if actual != plan["dataset"]:
        raise ValueError("Reviewed data/configuration changed after training preparation")
    if directory.is_relative_to(local_path(plan["baseline_manifest"]).parent):
        raise ValueError("Training cannot write into the baseline directory")
    # Irreversible per-plan execution claim: a failed run gets a new plan, not a
    # silent second training or overwritten checkpoint/history.
    _write_new(directory / "execution_claim.json", {"started_at_utc": _stamp(), "plan_sha256": file_hash(directory / "training_plan.json")})
    started = _stamp()
    try:
        snapshot = directory / "training_dataset"
        snapshot.mkdir(exist_ok=False)
        source = local_path(actual["dataset_root"])
        for entry in actual["files"]:
            original = _inside(source / entry["path"], source)
            data = original.read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError("Dataset changed while making the isolated training snapshot")
            target = _inside(snapshot / entry["path"], snapshot)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(data)
        config = {"path": str(snapshot), "train": "images/train", "val": "images/val", "test": "images/test",
                  "names": {v: k for k, v in actual["classes"].items()}}
        _write_new(snapshot / "dataset.yaml", config)
        with _offline_runtime(directory):
            factory = yolo_factory or _load_yolo
            # Torch settings are scoped to this dedicated invocation and restored.
            import torch
            previous_threads = torch.get_num_threads()
            torch.set_num_threads(plan["cpu_threads"])
            try:
                model = factory(str(local_path(parent_info["parent_model_path"])))
                model.train(**plan["parameters"], data=str(snapshot / "dataset.yaml"),
                            project=str(directory), name="fit", exist_ok=False)
                checkpoint = directory / "fit" / "weights" / "best.pt"
                checkpoint = _inside(checkpoint, directory)
                if not checkpoint.is_file() or not checkpoint.stat().st_size:
                    raise ValueError("Training did not produce a local best.pt checkpoint")
                digest = file_hash(checkpoint)
                if digest == parent_info["parent_model_sha256"]:
                    raise ValueError("Training checkpoint is identical to its unmodified parent")
                loaded = factory(str(checkpoint))
                names = getattr(loaded, "names", None)
                expected = {v: k for k, v in actual["classes"].items()}
                if names != expected:
                    raise ValueError("Trained checkpoint class IDs/names do not match the reviewed dataset")
            finally:
                torch.set_num_threads(previous_threads)
        verify_baseline(plan["baseline_manifest"])
        if resolve_training_parent(plan["baseline_manifest"], plan.get("parent_candidate_manifest")) != parent_info:
            raise ValueError("Training parent changed during child training")
        if validate_dataset(actual["dataset_yaml"], pilot=actual["pilot"]) != actual:
            raise ValueError("Original reviewed dataset changed during training")
        packages = {}
        for name in ("ultralytics", "torch"):
            try:
                packages[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                packages[name] = "not_installed"
        result = {"schema_version": "camera_trained_candidate_v1", "started_at_utc": started, "completed_at_utc": _stamp(),
            "status": "TRAINING_COMPLETED_NOT_DEPLOYED", "training_started": True, "training_completed": True,
            "candidate_version": plan["candidate_version"], "parent_model_name": plan["parent_model_name"],
            "class_expansion": plan["class_expansion"],
            "training_plan_sha256": file_hash(directory / "training_plan.json"),
            "baseline_sha256": baseline["sha256"], "parent_model_sha256": parent_info["parent_model_sha256"],
            "parent_candidate_manifest": parent_info["parent_candidate_manifest"],
            "parent_candidate_manifest_sha256": parent_info["parent_candidate_manifest_sha256"],
            "baseline_manifest": plan["baseline_manifest"], "baseline_weights_modified": False, "parent_weights_modified": False,
            "candidate_model_path": str(checkpoint), "candidate_model_sha256": digest,
            "dataset": actual, "parameters": plan["parameters"], "packages": packages,
            "automatically_deployed": False, "accuracy_improvement_established": False,
            "independent_validation_required": True, "api_calls": 0, "network_allowed": False,
            "limitations": plan["limitations"]}
        _write_new(directory / "candidate_manifest.json", result)
        return result
    except BaseException as error:
        baseline_changed = file_hash(baseline["model_path"]) != baseline["sha256"]
        _write_new(directory / "failure.json", {"schema_version": "camera_candidate_training_failure_v1",
            "failed_at_utc": _stamp(), "training_completed": False, "candidate_model_path": None,
            "candidate_registered": False, "baseline_weights_modified": baseline_changed,
            "error_type": type(error).__name__, "error": str(error)[:600], "api_calls": 0})
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-manifest", required=True)
    parser.add_argument("--dataset", required=True, help="Existing reviewed export dataset.yaml")
    parser.add_argument("--parent-candidate-manifest", help="Explicit completed, accepted parent candidate; immutable V0 stays separate")
    parser.add_argument("--output-root", default="data/Camera/model_versions/candidates")
    parser.add_argument("--pilot", action="store_true", help="Explicit tiny development trial, never a generalisation claim")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--execute-training", action="store_true", help="Actually train locally; omitted means prepare only")
    args = parser.parse_args(argv)
    prepared = prepare_training(args.baseline_manifest, args.dataset, args.output_root, pilot=args.pilot,
                                epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, threads=args.threads,
                                parent_candidate_manifest=args.parent_candidate_manifest)
    print(json.dumps(prepared, ensure_ascii=False, indent=2), flush=True)
    if args.execute_training:
        print(json.dumps(execute_training(prepared["directory"]), ensure_ascii=False, indent=2), flush=True)
    return prepared


if __name__ == "__main__":
    main()
