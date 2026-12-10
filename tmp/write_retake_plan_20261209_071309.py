"""Local audit metadata only; no device or API access."""
from datetime import datetime, timezone
import json
from data_collection.Camera.ai_pose_paths import local_path

directory = local_path("data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261209T071309Z_0d8d2f13c7")
record = {
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "reason": "User requested a fresh recording, followed by yes/no category review and whole-frame missed-class review",
    "authorization": {
        "user_reply": "\u5f00\u59cb",
        "scope": "New recording; at most four complete camera frames sent to OpenAI; estimated USD 1 cap; local videos and screenshots; no auto recharge",
        "max_requests": 4,
        "estimated_cost_cap_usd": 1,
        "credential": "Previously authorized existing credential; not recorded",
    },
    "sampling_plan": {
        "target_elapsed_seconds": [10, 20, 40, 50, 70, 80, 100, 110],
        "selection": "Nearest distinct saved source in the same 30-second stage; no selection by model success or class",
    },
    "human_review": "Correct / wrong / uncertain per candidate; whole-frame missed-class check; same-frame same-class counted once",
    "evaluation_role": "development_sample_not_final_acceptance",
    "environment_independence_human_verified": False,
    "training_started": False,
}
with (directory / "retake_context.json").open("x", encoding="utf-8") as stream:
    json.dump(record, stream, ensure_ascii=False, indent=2)
print("Retake authorization and fixed sampling plan saved locally.")
