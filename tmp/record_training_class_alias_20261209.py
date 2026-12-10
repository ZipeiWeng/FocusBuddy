"""Record the user's one class-name clarification, leaving old labels intact."""
from datetime import datetime, timezone
import json
from data_collection.Camera.ai_pose_paths import local_path

directory = local_path("data/Camera/cameraActivityDataCollection/verification/learning/training_pilots/quick_training_20261209T074928Z_0cd8171c")
value = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
         "source": "explicit_user_reply", "class_aliases": {"mirro": "mirror"},
         "user_reply": "\u662f\uff0c\u6307\u955c\u5b50 mirror",
         "scope": "New training export only; original annotations are retained"}
with (directory / "class_alias_confirmation.json").open("x", encoding="utf-8") as stream:
    json.dump(value, stream, ensure_ascii=False, indent=2)
print("Confirmed class alias stored for the new export only.")
