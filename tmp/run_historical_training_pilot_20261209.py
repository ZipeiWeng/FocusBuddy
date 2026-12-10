"""First real LOCAL training pilot using eligible historical human boxes.

Unresolved annotations in the newer review are retained and excluded as entire
frames. All selected historical images were exposed development data, never a
claim of unseen generalisation. No camera/API/automatic model deployment.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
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
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--execute-prepared", type=Path)
    args = parser.parse_args()
    review = local_path(REVIEW)
    plan = json.loads((review / "pilot_plan.json").read_text(encoding="utf-8"))
    alias = json.loads((review / "class_alias_confirmation.json").read_text(encoding="utf-8"))
    if alias.get("source") != "explicit_user_reply" or alias.get("class_aliases") != {"mirro": "mirror"}:
        raise ValueError("The new export must use the user's explicit class-name clarification")
    if args.execute_prepared is not None:
        print(json.dumps(execute_training(args.execute_prepared), ensure_ascii=False, indent=2), flush=True)
        return
    # Entire capture sessions are kept together. Existing source labels are
    # untouched, including pending/occluded regions not eligible for export.
    prior = plan["selections"]
    selections = [dict(prior[2], split="train"), dict(prior[0], split="val"), dict(prior[3], split="test")]
    status = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "selections": selections, "user_scope": "User requested actual training test and explicitly included prior manual annotation data",
              "new_training_review_quality": audit_box_review(review)["summary"],
              "new_unresolved_frames_not_used_as_background": True,
              "class_aliases": alias["class_aliases"], "development_only": True,
              "training_started": False, "api_calls": 0}
    if not args.prepare:
        print(json.dumps(status, ensure_ascii=False, indent=2))
        return
    exported = export_reviewed_dataset(
        selections, list(COCO_NAMES),
        output_parent=ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/training_exports",
        consent=True, class_aliases=alias["class_aliases"],
    )
    prepared = prepare_training(plan["baseline_manifest"], local_path(exported["directory"]) / "dataset.yaml",
        ROOT / "data/Camera/model_versions/candidates", pilot=True, epochs=3, imgsz=320, batch=1, threads=4)
    result = {**status, "dataset": exported, "training_plan": prepared,
              "limitations": ["Only six historical human-box images; not enough evidence to claim improved recognition",
                              "No camera or speaker training example in this qualified subset",
                              "Old validation/test frames were previously exposed; development diagnostics only"]}
    target = local_path(prepared["directory"]) / "pilot_preparation.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
