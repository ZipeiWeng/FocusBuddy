"""Chinese retake. Execute only after renewed cloud request consent."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tmp import run_droidcam_comparison_20261209 as previous
from data_collection.Camera import verification_trial_live as controlled
from scripts import start_camera_learning_comparison as launcher
from data_collection.Camera.ai_pose_paths import local_path

actual_run = controlled.run


def record_retake_and_run(args):
    assert args.controlled_prompt_language == "zh"
    context = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "previous_run": "learning_comparison_20261209T053122Z_5ca0a3859f",
        "reason": "Participant requested a retake with clear Chinese action instructions",
        "new_cloud_consent": "User separately authorized up to 4 additional complete-frame OpenAI requests, estimated USD 1 cap",
        "prompt_language": "zh", "camera": args.camera_url,
        "entry_script": str(Path(__file__).relative_to(ROOT)),
        "entry_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (local_path(args.output_dir)/"retake_context.json").open("x", encoding="utf-8") as stream:
        json.dump(context, stream, ensure_ascii=False, indent=2)
    return actual_run(args)


if __name__ == "__main__":
    previous.PROMPTS = controlled.CHINESE_PROMPTS
    with patch.object(controlled, "run", previous.audited_run), patch.object(previous, "original_run", record_retake_and_run):
        launcher.main(["--allow-cloud-vision", "--camera-url", "msmf:1", "--profile", "live",
                       "--cost-cap-usd", "1", "--prompt-language", "zh",
                       "--baseline-manifest", str(ROOT/"data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json")])
