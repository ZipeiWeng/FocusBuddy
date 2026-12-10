"""Initial same-image FULL-FRAME V0/V1 diagnostic, not the Hand-ROI/AI test."""
import os
os.environ["YOLO_OFFLINE"] = "true"
os.environ["YOLO_AUTOINSTALL"] = "false"
from pathlib import Path
from datetime import datetime, timezone
import json
import hashlib
from uuid import uuid4
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_candidate_training import _offline_runtime, validate_dataset
from data_collection.Camera.camera_model_versions import verify_baseline, file_hash
from data_collection.Camera.camera_object_taxonomy import canonical_class

directory = local_path(ROOT / "data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823")
candidate = json.loads((directory / "candidate_manifest.json").read_text(encoding="utf-8"))
baseline = verify_baseline(candidate["baseline_manifest"])
if file_hash(candidate["candidate_model_path"]) != candidate["candidate_model_sha256"]:
    raise ValueError("Candidate changed")
data = validate_dataset(candidate["dataset"]["dataset_yaml"], pilot=True)
root = local_path(data["dataset_root"])
export = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
output = directory / ("fullframe_precheck_" + uuid4().hex[:10])
output.mkdir(exist_ok=False)
counts = {role: {"tp": 0, "fp": 0, "fn": 0} for role in ("v0", "v1")}
rows = []
with _offline_runtime(output):
    import cv2
    import numpy as np
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    models = {"v0": YOLO(baseline["model_path"]), "v1": YOLO(candidate["candidate_model_path"])}
    for sample in export["samples"]:
        if sample["split"] != "test":
            continue
        raw = (root / sample["image_path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sample["image_sha256"]:
            raise ValueError("Test image changed")
        frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        truth = {canonical_class(a["class_name"]) for a in sample["annotations"]}
        row = {"source_id": sample["source_id"], "source_frame_sha256": sample["source_frame_sha256"],
               "truth": sorted(truth), "policies": {}}
        for role, model in models.items():
            result = model.predict(source=frame.copy(), imgsz=640, conf=.25, iou=.5, device="cpu", verbose=False)[0]
            detections = [{"class_id": int(box.cls[0]), "class_name": model.names[int(box.cls[0])],
                           "confidence": float(box.conf[0]), "bbox_xyxy": box.xyxy[0].tolist()}
                          for box in result.boxes]
            recognized = {canonical_class(d["class_name"]) for d in detections}
            tp, fp, fn = recognized & truth, recognized - truth, truth - recognized
            for key, values in (("tp", tp), ("fp", fp), ("fn", fn)):
                counts[role][key] += len(values)
            row["policies"][role] = {"raw_detections": detections, "recognized_classes": sorted(recognized),
                                      "correct": sorted(tp), "wrong": sorted(fp), "missed": sorted(fn)}
        rows.append(row)
summary = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "FULL_FRAME_ONLY_CATEGORY_PRESENCE_DEVELOPMENT_PRECHECK",
           "hand_roi_used": False, "ai_used": False, "api_calls": 0, "test_frames": len(rows),
           "metrics": counts, "rows": rows, "baseline_sha256": baseline["sha256"],
           "candidate_sha256": candidate["candidate_model_sha256"], "not_cross_environment_acceptance": True}
with (output / "summary.json").open("x", encoding="utf-8") as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
verify_baseline(candidate["baseline_manifest"])
print(json.dumps({"output": str(output), "test_frames": len(rows), "metrics": counts,
                  "scope": summary["scope"], "api_calls": 0}, ensure_ascii=False, indent=2))
