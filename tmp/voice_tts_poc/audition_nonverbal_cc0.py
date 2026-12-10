"""Decode three CC0 creature recordings for audition; never generate speech."""
import hashlib
import io
import json
from pathlib import Path
import sys
import wave
import winsound

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

root = local_path(Path(__file__).resolve().parents[2] / "data/Camera/voice_demos")
source = root / "nonverbal_cc0/rubberduck_80cc0_0d7fa15e"
destination = source / "audition_pcm16"
destination.mkdir(exist_ok=False)
selected = ["cute_03.ogg", "cute_05.ogg", "cute_09.ogg"]
records, parts = [], []
rate = 48000


def wav_bytes(audio):
    buffer = io.BytesIO()
    sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


for index, name in enumerate(selected, 1):
    original = source / name
    audio, actual_rate = sf.read(str(original), dtype="float32", always_2d=True)
    assert actual_rate == rate and audio.shape[1] == 2 and len(audio)
    assert np.isfinite(audio).all() and np.abs(audio).max() > 0
    decoded = wav_bytes(audio)
    filename = "sample_" + str(index) + ".wav"
    (destination / filename).write_bytes(decoded)
    records.append({"number": index, "source_file": name, "decoded_file": filename,
                    "source_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
                    "duration_seconds": round(len(audio) / rate, 4)})
    parts.extend([audio, np.zeros((int(rate * 0.35), 2)), audio])
    if index < len(selected):
        parts.append(np.zeros((rate, 2)))
combined = wav_bytes(np.concatenate(parts, axis=0))
with wave.open(io.BytesIO(combined), "rb") as check:
    assert check.getnchannels() == 2 and check.getsampwidth() == 2
    assert check.getnframes() > 0 and check.getframerate() == rate
(destination / "three_calls_audition.wav").write_bytes(combined)
manifest = {"author": "rubberduck", "license": "CC0",
            "source_page": "https://opengameart.org/content/80-cc0-creature-sfx",
            "source_manifest": "../source_manifest.json",
            "method": "OGG decoded to PCM16 WAV; original pitch, speed and sample rate preserved",
            "combined_order": "1 twice, 2 twice, 3 twice; 0.35s within pairs, 1s between pairs",
            "clips": records, "tts_used": False, "api_calls": 0,
            "microphone_used": False, "production_voice_replaced": False,
            "review_status": "pending_user_audition", "audibly_reviewed_by_agent": False}
(destination / "audition_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"validated_clips": records, "playing": "1 twice, then 2 twice, then 3 twice"}), flush=True)
winsound.PlaySound(combined, winsound.SND_MEMORY)
print("Nonverbal source audition finished.", flush=True)
