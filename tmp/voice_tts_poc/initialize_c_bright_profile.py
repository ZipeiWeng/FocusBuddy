"""Preserve the chosen synthetic reference; configure local inference only."""
import hashlib
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

root = local_path(Path(__file__).resolve().parents[2])
source = root / "data/Camera/voice_demos/local_monster/20261208T184120Z_eef45ca0/c_bright_playful_zh.wav"
destination = root / "data/Camera/voice_profiles/c_bright"
destination.mkdir(parents=True, exist_ok=True)
audio = source.read_bytes()
digest = hashlib.sha256(audio).hexdigest()
with wave.open(str(source), "rb") as wav:
    assert wav.getnchannels() == 1 and wav.getsampwidth() == 2 and wav.getframerate() == 24000
reference = destination / "reference.wav"
if reference.exists():
    assert hashlib.sha256(reference.read_bytes()).hexdigest() == digest
else:
    reference.write_bytes(audio)
profile = {"profile_id": "c-bright", "profile_version": "c_bright_v1",
           "display_name": "C Bright", "reference_sha256": digest,
           "reference_audio": "reference.wav", "reference_text": "唔？那是扬声器吗？我有点好奇。",
           "reference_source": "locally_generated_original_C_audition",
           "supported_languages": ["zh-CN"], "cache_directory": "cache",
           "generation_model": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
           "english_accent_verified": False, "creature_calls_enabled": False}
path = destination / "profile.json"
if path.exists():
    assert json.loads(path.read_text(encoding="utf-8")) == profile
else:
    path.write_text(json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"profile": str(path), "reference_sha256": digest,
                  "reference_preserved": True, "audio_played": False, "api_calls": 0}))
