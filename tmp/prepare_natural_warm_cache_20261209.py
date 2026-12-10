"""Offline cache preparation for the already selected Warm B recipe.

No playback, microphone, cloud API, download or production-code changes.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
for flag in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
    os.environ[flag] = "1"
from scripts import prepare_cosyvoice_warm as prepare
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_profiles import configured_cached_speaker

PHRASES = (
    "What is that?",
    "What are you doing?",
    "What's that in your hand?",
    "Is that a phone by your hand?",
    "Is that a camera by your hand?",
    "Is that a bottle by your hand?",
    "Is that a speaker by your hand?",
    "Is that a phone in your hand?",
    "Is that a camera in your hand?",
    "I mean the one beside your hand. What is it?",
    "I mean the one in your hand. What is it?",
    "Sorry?",
)

def main():
    profile_path = local_path(prepare.NATIVE_ROOT) / "profile.json"
    before = profile_path.read_bytes()
    profile = json.loads(before)
    if profile.get("profile_version") != prepare.PROFILE_VERSION:
        raise ValueError("Active profile is not the selected warm-v2 version")
    speaker = configured_cached_speaker(enable=True, language="en-US")
    before_rows = [speaker.resolve(text, language="en-US", enable=True, max_duration_seconds=7.5) for text in PHRASES]
    print(json.dumps({"active_profile_version": profile["profile_version"], "phrases": len(PHRASES),
        "ready_before": sum(row.get("status") == "ready" for row in before_rows), "api_calls": 0}), flush=True)
    sys.argv = [str(Path(prepare.__file__))] + [value for text in PHRASES for value in ("--text", text)]
    code = prepare.main()
    if code:
        return code
    if profile_path.read_bytes() != before:
        raise ValueError("Active voice profile changed unexpectedly")
    rows = []
    for text in PHRASES:
        result = speaker.resolve(text, language="en-US", enable=True, max_duration_seconds=7.5)
        rows.append({"text": text, **{key: value for key, value in result.items() if key != "wav_bytes"}})
    report = {"status": "complete" if all(row.get("status") == "ready" for row in rows) else "incomplete",
        "active_profile_version": profile["profile_version"], "active_profile_sha256": hashlib.sha256(before).hexdigest(),
        "active_profile_changed": False, "api_calls": 0, "played": False, "microphone_used": False,
        "network_used": False, "results": rows}
    destination = PROJECT / "tmp/natural_warm_cache_20261209_result.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "ready": sum(row.get("status") == "ready" for row in rows),
        "report": str(destination), "api_calls": 0}), flush=True)
    return 0 if report["status"] == "complete" else 1

if __name__ == "__main__":
    raise SystemExit(main())
