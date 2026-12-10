"""Original, procedural non-verbal reaction auditions. No API or microphone."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4
import wave

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

ROOT = local_path(Path(__file__).resolve().parents[2] / "data/Camera/voice_demos")
speech_path = ROOT / "local_monster/20261208T183604Z_90b8a1ff/monster_round_zh.wav"
destination = ROOT / "creature_reactions" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
)
destination.mkdir(parents=True, exist_ok=False)
rate = 24000


def voice_bubble(duration, pitch_points, formant_points, bubbling=False):
    t = np.arange(round(duration * rate)) / rate
    u = t / duration
    pitch = np.interp(u, np.linspace(0, 1, len(pitch_points)), pitch_points)
    pitch += 2.1 * np.sin(2 * np.pi * 4.1 * t)
    if bubbling:
        pitch += 7 * np.sin(2 * np.pi * (7.2 * t + 0.4 * t * t))
    phase = 2 * np.pi * np.cumsum(pitch) / rate
    formant = np.interp(u, np.linspace(0, 1, len(formant_points)), formant_points)
    sound = np.zeros_like(t)
    # Rounded vowel-like resonances; no speech recording or existing character sample.
    for harmonic in range(1, 24):
        frequency = pitch * harmonic
        resonance = (
            1.5 * np.exp(-0.5 * ((frequency - formant) / 145) ** 2)
            + 0.55 * np.exp(-0.5 * ((frequency - 790) / 220) ** 2)
            + 0.12 * np.exp(-0.5 * ((frequency - 1850) / 300) ** 2)
        )
        amplitude = (0.22 + resonance) / harmonic ** 1.35
        sound += amplitude * np.sin(harmonic * phase + 0.13 * harmonic)
    envelope = np.sin(np.pi * u) ** 1.7
    if bubbling:
        envelope *= 0.53 + 0.47 * (0.5 + 0.5 * np.sin(2 * np.pi * (5.2 * t + t * t)))
    sound = sosfilt(butter(3, 2400, fs=rate, output="sos"), sound * envelope)
    peak = np.max(np.abs(sound))
    return sound / max(peak, 1e-9) * 0.48


def save(name, sound):
    path = destination / (name + ".wav")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
    return {"name": name, "file": str(path), "duration_seconds": round(len(sound) / rate, 3)}


hum = voice_bubble(0.76, [185, 178, 218, 204, 174], [290, 320, 380, 290])
gurgle = voice_bubble(0.67, [155, 172, 147, 180, 150], [340, 430, 290, 370], True)
curious = voice_bubble(0.54, [184, 176, 194, 232], [300, 280, 390])
records = [save("soft_hum", hum), save("little_gurgle", gurgle), save("curious_hum", curious)]
with wave.open(str(speech_path), "rb") as source:
    assert source.getnchannels() == 1 and source.getsampwidth() == 2
    assert source.getframerate() == rate
    speech = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(float) / 32768
# Reactions are separate layers, quieter than speech; no pitch/tempo change to speech.
speech = speech * (0.8 / max(np.max(np.abs(speech)), 1e-9))
gap = np.zeros(round(rate * 0.14))
combined = np.concatenate([gurgle * 0.67, gap, speech, gap, hum * 0.53])
records.append(save("rounded_speech_with_reactions", combined))
manifest = {"source": "original_procedural_sound_design", "sample_rate": rate,
            "speech_source": str(speech_path), "speech_pitch_or_tempo_changed": False,
            "reference_audio_accessed": False, "voice_cloning_used": False,
            "microphone_used": False, "paid_api_calls": 0,
            "production_voice_replaced": False, "review_status": "pending_user_audition",
            "clips": records}
(destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(manifest, ensure_ascii=True))
