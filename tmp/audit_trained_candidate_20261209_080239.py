"""Read-only local checkpoint audit. Never infer, train, download or call APIs."""
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_model_versions import file_hash, verify_baseline
from data_collection.Camera.camera_candidate_training import COCO_NAMES

directory = local_path(ROOT / "data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823")
manifest_path = directory / "candidate_manifest.json"
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
baseline = verify_baseline(manifest["baseline_manifest"])
paths = {
    "original": local_path(ROOT / "yolo26m.pt"),
    "frozen_baseline": local_path(baseline["model_path"]),
    "best": local_path(manifest["candidate_model_path"]),
    "last": directory / "fit/weights/last.pt",
}
for name, path in paths.items():
    if not path.is_file() or path.suffix.lower() != ".pt":
        raise ValueError("Expected existing local checkpoint: " + name)
before = {name: file_hash(path) for name, path in paths.items()}
if before["best"] != manifest["candidate_model_sha256"]:
    raise ValueError("Candidate checkpoint hash mismatch")
if before["original"] != before["frozen_baseline"] or before["original"] != baseline["sha256"]:
    raise ValueError("Original/frozen baseline identity changed")


def deny(*args, **kwargs):
    raise RuntimeError("Network is disabled for the read-only checkpoint audit")


def clean(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def checkpoint_metadata(model):
    checkpoint = model.ckpt or {}
    history = checkpoint.get("train_results") or {}
    epochs = history.get("epoch") if isinstance(history, dict) else None
    return {"stored_epoch": clean(checkpoint.get("epoch")),
            "history_epochs": [clean(v) for v in epochs] if isinstance(epochs, list) else None,
            "latest_history_epoch": clean(epochs[-1]) if isinstance(epochs, list) and epochs else None,
            "best_fitness": clean(checkpoint.get("best_fitness")),
            "ultralytics_version": clean(checkpoint.get("version")),
            "date": clean(checkpoint.get("date")),
            "epoch_note": "Optimizer stripping can set stored_epoch=-1; history epochs are reported separately."}


with patch.dict(os.environ, {"YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false", "WANDB_MODE": "disabled"}), \
        patch.object(socket, "getaddrinfo", deny), patch.object(socket, "create_connection", deny), \
        patch.object(socket.socket, "connect", deny), patch.object(socket.socket, "connect_ex", deny):
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(2)
    base = YOLO(str(paths["frozen_baseline"]))
    candidate = YOLO(str(paths["best"]))
    last = YOLO(str(paths["last"]))
    expected = {v: k for k, v in manifest["dataset"]["classes"].items()}
    if candidate.names != expected or any(base.names.get(i) != name or candidate.names.get(i) != name
                                         for i, name in enumerate(COCO_NAMES)):
        raise ValueError("Loaded checkpoint class mapping changed")
    base_parameters = dict(base.model.named_parameters())
    candidate_parameters = dict(candidate.model.named_parameters())
    base_state, candidate_state = base.model.state_dict(), candidate.model.state_dict()
    rows, expanded_rows, totals = [], [], Counter()
    totals.update(common_parameter_tensor_count=0, changed_parameter_tensor_count=0,
                  common_parameter_elements=0, changed_parameter_elements=0,
                  common_buffer_tensor_count=0, changed_buffer_tensor_count=0)
    absolute_sum = 0.0
    maximum_delta = 0.0
    for name in sorted(set(base_state).intersection(candidate_state)):
        first, second = base_state[name].detach().cpu(), candidate_state[name].detach().cpu()
        kind = "parameter" if name in base_parameters else "buffer"
        if first.shape != second.shape:
            if (kind == "parameter" and first.ndim >= 1 and first.shape[0] == 80 and
                    second.shape[0] == len(expected) and first.shape[1:] == second.shape[1:]):
                delta = (first.float() - second[:80].float()).abs()
                expanded_rows.append({"name": name, "baseline_shape": list(first.shape),
                    "candidate_shape": list(second.shape), "aligned_original_rows": 80,
                    "changed_elements": int(torch.count_nonzero(delta).item()),
                    "compared_elements": delta.numel(), "max_abs_delta": float(delta.max().item()),
                    "mean_abs_delta": float(delta.mean().item())})
            continue
        delta = (first.double() - second.double()).abs()
        changed = int(torch.count_nonzero(delta).item())
        row = {"name": name, "kind": kind, "shape": list(first.shape), "elements": delta.numel(),
               "changed_elements": changed, "max_abs_delta": float(delta.max().item()) if delta.numel() else 0.,
               "mean_abs_delta": float(delta.mean().item()) if delta.numel() else 0.}
        rows.append(row)
        totals["common_" + kind + "_tensor_count"] += 1
        totals["changed_" + kind + "_tensor_count"] += int(changed > 0)
        if kind == "parameter":
            totals["common_parameter_elements"] += delta.numel()
            totals["changed_parameter_elements"] += changed
            absolute_sum += float(delta.sum().item())
            maximum_delta = max(maximum_delta, row["max_abs_delta"])
    if not totals["changed_parameter_elements"]:
        raise ValueError("No numerical parameter changes found; file hash alone does not establish training")
    best_metadata, last_metadata = checkpoint_metadata(candidate), checkpoint_metadata(last)
    with (directory / "fit/results.csv").open(encoding="utf-8-sig", newline="") as stream:
        history = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(stream)]

after = {name: file_hash(path) for name, path in paths.items()}
if before != after:
    raise ValueError("A checkpoint changed during the read-only audit")
result = {
    "schema_version": "camera_candidate_training_numeric_audit_v1",
    "audited_at_utc": datetime.now(timezone.utc).isoformat(),
    "candidate_manifest_sha256": file_hash(manifest_path), "checkpoint_hashes_before": before,
    "checkpoint_hashes_after": after, "checkpoint_files_unchanged": True,
    "original_and_frozen_baseline_sha256": baseline["sha256"],
    "local_checkpoint_loads_succeeded": True,
    "baseline_class_count": len(base.names), "candidate_class_count": len(expected),
    "original_80_class_ids_preserved": True,
    "numeric_parameter_comparison": {
        **dict(totals),
        "overall_common_parameter_max_abs_delta": maximum_delta,
        "overall_common_parameter_mean_abs_delta": absolute_sum / totals["common_parameter_elements"],
        "largest_parameter_changes": sorted([r for r in rows if r["kind"] == "parameter"],
                                            key=lambda r: r["max_abs_delta"], reverse=True)[:12],
        "expanded_classification_original_rows": expanded_rows,
        "interpretation": "Numerical weights changed, beyond checkpoint serialization; this does not establish recognition improvement.",
    },
    "best_checkpoint_metadata": best_metadata, "last_checkpoint_metadata": last_metadata,
    "training_results_epochs": [row.get("epoch") for row in history],
    "training_results_rows": len(history), "training_results_csv_sha256": file_hash(directory / "fit/results.csv"),
    "training_started_by_this_audit": False, "inference_calls": 0, "api_calls": 0,
    "network_allowed": False, "candidate_deployed": False,
}
with (directory / "training_audit.json").open("x", encoding="utf-8") as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    stream.write("\n")
print(json.dumps({"audit": str(directory / "training_audit.json"),
    "hashes_unchanged": before == after, "parameter_delta": result["numeric_parameter_comparison"],
    "best_checkpoint": best_metadata, "last_checkpoint": last_metadata,
    "actual_training_epochs": result["training_results_epochs"]}, ensure_ascii=False, indent=2))
