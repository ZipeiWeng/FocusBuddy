"""One consented iPhone experiment using the existing controlled comparison."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera import verification_trial_live as controlled
from data_collection.Camera.ai_pose_paths import local_path
from scripts import start_camera_learning_comparison as launcher

PROMPTS = (
    "DESK / NORMAL USE: hands and several objects visible",
    "OBJECT A: hold a phone, camera OR bottle; change angle",
    "OBJECT B: hold a DIFFERENT item, e.g. bottle or speaker",
    "EMPTY HANDS: put items down, briefly cover/cross one wrist",
)
original_run = controlled.run


def audited_run(args):
    assert args.camera_url == "msmf:1" and args.ai_verification == "openai"
    assert args.verification_daily_calls <= 4 and args.verification_hourly_calls <= 4
    assert args.verification_daily_usd <= 1 and args.verification_hourly_usd <= 1
    assert args.verification_max_request_usd <= .25
    assert args.verification_operational_policy == "local_then_ai"
    assert args.record_source_video and args.record_test_video and not args.recognition_memory
    assert hashlib.sha256(local_path(args.model).read_bytes()).hexdigest() == "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7"
    args.display_scale = .75
    directory = local_path(args.output_dir)
    artifacts = {}
    paths = list((ROOT/"data_collection/Camera").glob("*.py"))
    paths += [Path(__file__), ROOT/"scripts/start_camera_learning_comparison.py", ROOT/"yolo26m.pt", Path(args.pose_model)]
    for path in paths:
        artifacts[str(path.relative_to(ROOT))] = hashlib.sha256(local_path(path).read_bytes()).hexdigest()
    configuration = vars(args).copy()
    plan = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "capture_setup_id": "iphone_droidcam_setup_20261209_A",
        "physical_environment_independence_human_verified": False,
        "evaluation_role": "new_environment_development_not_final_acceptance",
        "cloud_consent": "User explicitly authorized 4 complete-frame OpenAI requests, estimated USD 1 maximum in this turn",
        "api_key": "existing previously authorized credential; never recorded",
        "model": args.ai_model, "reasoning": args.ai_reasoning_effort,
        "maximum_requests": 4, "estimated_cost_cap_usd": 1,
        "actions_seconds": 120, "stage_seconds": 30, "action_prompts": PROMPTS,
        "ground_truth": "Independent human boxes required; action prompts and AI are not ground truth",
        "selection_plan": {
            "target_elapsed_seconds": [10,20,40,50,70,80,100,110],
            "sampling_rule": "nearest distinct saved PNG in the same 30-second stage; never inspect AI success or object predictions",
            "outcome_independent": True,
        },
        "configuration": configuration, "artifacts_sha256": artifacts,
        "training_started": False, "baseline_reads_ai_or_recognition_memory": False,
        "normal_logger_modified": False,
    }
    with (directory/"new_environment_plan.json").open("x", encoding="utf-8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2, default=str)
    print("New iPhone setup: independent human review required; no accuracy claim yet.", flush=True)
    return original_run(args)


if __name__ == "__main__":
    with patch.object(controlled, "SINGLE_SAMPLE_PROMPTS", PROMPTS), patch.object(controlled, "run", audited_run):
        launcher.main(["--allow-cloud-vision", "--camera-url", "msmf:1", "--profile", "live", "--cost-cap-usd", "1",
                       "--baseline-manifest", str(ROOT/"data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json")])
