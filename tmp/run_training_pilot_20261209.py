"""Offline stages for the explicitly requested, tiny V0/V1 development test.

Never opens a camera or calls an API. Export/training are separate stages and
cannot begin before the four new source images pass human training-box audit.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_candidate_training import COCO_NAMES, prepare_training, execute_training
from data_collection.Camera.camera_reviewed_training_export import export_reviewed_dataset
from data_collection.Camera.verification_box_audit import audit_box_review

REVIEW = ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/training_pilots/quick_training_20261209T074928Z_0cd8171c"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-and-prepare", action="store_true")
    parser.add_argument("--execute-prepared", type=Path)
    args = parser.parse_args()
    review = local_path(REVIEW)
    quality = audit_box_review(review)
    if not args.export_and_prepare and args.execute_prepared is None:
        print(json.dumps(quality["summary"], ensure_ascii=False, indent=2))
        return
    if not all(source["training_export_eligible"] for source in quality["sources"]):
        raise ValueError("The four new training frames still require human box review; nothing was exported or trained")
    if args.execute_prepared is not None:
        print(json.dumps(execute_training(args.execute_prepared), ensure_ascii=False, indent=2))
        return
    plan = json.loads((review / "pilot_plan.json").read_text(encoding="utf-8"))
    alias_path = review / "class_alias_confirmation.json"
    alias = json.loads(alias_path.read_text(encoding="utf-8"))
    if alias.get("source") != "explicit_user_reply" or alias.get("class_aliases") != {"mirro": "mirror"}:
        raise ValueError("The class-name clarification must match the user's explicit answer")
    exported = export_reviewed_dataset(
        plan["selections"], list(COCO_NAMES),
        output_parent=ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/training_exports",
        consent=True, class_aliases=alias["class_aliases"],
    )
    prepared = prepare_training(
        plan["baseline_manifest"], local_path(exported["directory"]) / "dataset.yaml",
        ROOT / "data/Camera/model_versions/candidates", pilot=True,
        epochs=3, imgsz=320, batch=1, threads=4,
    )
    result = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "dataset": exported, "training_plan": prepared,
              "user_scope": "User explicitly requested testing annotation-trained V1 against frozen V0; local existing images only",
              "api_calls": 0, "training_started": False,
              "class_alias_confirmation": str(alias_path)}
    target = local_path(prepared["directory"]) / "pilot_preparation.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
