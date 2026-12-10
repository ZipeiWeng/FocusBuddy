"""Save only the participant's explicit feedback; no inference or API access."""
from datetime import datetime, timezone
import json
from data_collection.Camera.ai_pose_paths import local_path

directory = local_path("data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261209T071309Z_0d8d2f13c7")
feedback = {
    "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    "source": "explicit_user_reply",
    "question": "After the window closes, was the picture normal and were all four Chinese-guided action stages completed?",
    "user_reply": "\u753b\u9762\u6b63\u5e38\uff0c\u56db\u7ec4\u5168\u90e8\u5b8c\u6210",
    "picture_reported_normal": True,
    "all_four_action_stages_completed": True,
    "not_ground_truth": True,
    "physical_environment_independence_verified": False,
}
with (directory / "participant_feedback.json").open("x", encoding="utf-8") as stream:
    json.dump(feedback, stream, ensure_ascii=False, indent=2)
print("Participant feedback saved; no object labels inferred from action prompts.")
