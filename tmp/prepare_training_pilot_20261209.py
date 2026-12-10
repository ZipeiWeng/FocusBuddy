"""Prepare four existing-source training-box checks, never train or call AI."""
from pathlib import Path
from datetime import datetime, timezone
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_training_from_quick import prepare_training_review

quick = ROOT / "data/Camera/comparison_exports/retake_20261209T071309Z_0d8d2f13c7/quick_reviews/quick_review_20261209T071548Z_bfbcc639"
prepared = prepare_training_review(
    quick, source_ids=["F01", "F03", "F05", "F07"],
    output_parent=ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/training_pilots",
)
directory = local_path(prepared["directory"])
old_box = ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/box_reviews/manual_2026-12-08T070413.556687_0000_07194198"
old_esp = ROOT / "data/Camera/comparison_exports/live_review_20261208T144602Z_69570d48/confirmed_reviews/chat_20261208T222806Z_9c23e19e"
old_phone = ROOT / "data/Camera/comparison_exports/live_review_completed_20261209T060430Z_ae84e0df"
plan = {
    "schema_version": "camera_local_training_pilot_plan_v1",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "baseline_manifest": str(ROOT / "data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json"),
    "baseline_sha256": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "training_review": str(directory),
    "selections": [
        {"review_directory": str(old_box), "source_ids": ["A"], "split": "train", "environment_id": "physical_environment_unverified_esp32_A"},
        {"review_directory": str(directory), "source_ids": ["F01", "F03", "F05", "F07"], "split": "train", "environment_id": "physical_environment_unverified_droidcam_latest"},
        {"review_directory": str(old_esp), "source_ids": ["F01", "F02", "F03"], "split": "val", "environment_id": "physical_environment_unverified_esp32_B"},
        {"review_directory": str(old_phone), "source_ids": ["F01", "F02"], "split": "test", "environment_id": "physical_environment_unverified_droidcam_previous"},
    ],
    "split_policy": "Entire capture sessions remain in one split; no adjacent-frame random splitting",
    "data_exposure": "All selected originals have previously been displayed or evaluated; development pilot only",
    "final_acceptance_eligible": False,
    "class_aliases": {},
    "pending_class_question": "Does the old user label mirro mean mirror? Do not silently alter it.",
    "suggested_training_parameters": {"epochs": 3, "imgsz": 320, "batch": 1, "workers": 0, "device": "cpu"},
    "requires_complete_human_box_review": True,
    "training_started": False,
    "candidate_checkpoint": None,
    "api_calls": 0,
    "camera_connections": 0,
    "original_weights_modified": False,
}
with (directory / "pilot_plan.json").open("x", encoding="utf-8") as stream:
    json.dump(plan, stream, ensure_ascii=False, indent=2)
print(json.dumps({**prepared, "pilot_plan": str(directory / "pilot_plan.json")}, ensure_ascii=False, indent=2))
