"""Prepare one subtle tempo preview and a synthetic signal smoke; no playback."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
from uuid import uuid4
import wave

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_rhythm import prepare_question_rhythm


def main():
    import imageio_ffmpeg
    import numpy as np
    binary = imageio_ffmpeg.get_ffmpeg_exe()
    source = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice_british/experiments/20261208T205309Z_reference_clone_a02359fd/original_reference_speaker_question.wav")
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "49987886a6296e958fa8b87bf0c097751fd2c168fe35d2d98569979d53df137e":
        raise ValueError("The accepted baseline differs")
    time_axis = np.arange(24000) / 24000
    signal = .35 * np.sin(2 * np.pi * 440 * time_axis) + .08 * np.sin(2 * np.pi * 880 * time_axis)
    synthetic = io.BytesIO()
    with wave.open(synthetic, "wb") as target:
        target.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        target.writeframes((signal * 32767).astype("<i2").tobytes())
    checked = prepare_question_rhythm(synthetic.getvalue(), ffmpeg_path=binary)
    if checked["status"] != "prepared":
        raise RuntimeError(str(checked))
    with wave.open(io.BytesIO(checked["wav_bytes"]), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(float)
    frequencies = np.fft.rfftfreq(len(samples), 1 / 24000)
    peak = float(frequencies[np.argmax(np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) )])
    if abs(peak - 440) > 2. or abs(len(samples) / 24000 - 1 / 1.04) > .05:
        raise ValueError("Unexpected signal tempo/pitch behavior")
    processed = prepare_question_rhythm(raw, ffmpeg_path=binary)
    if processed["status"] != "prepared":
        raise RuntimeError(str(processed))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    destination = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice_rhythm" / stamp)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "accepted_original.wav").write_bytes(raw)
    (destination / "tempo_104.wav").write_bytes(processed["wav_bytes"])
    report = {"text": "Is that a speaker?", "source": str(source),
        "source_accepted_by_user": True, "tempo": 1.04, "pitch_shift_semitones": 0,
        "voice_or_accent_conversion": False, "perceived_emotion_verified": False,
        "signal_smoke": {"status": "passed", "expected_peak_hz": 440,
            "measured_peak_hz": peak, "output_seconds": len(samples) / 24000},
        "voice_processing": processed["metadata"], "ffmpeg": binary,
        "api_calls": 0, "microphone_used": False, "played": False}
    (destination / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "prepared", "directory": str(destination), **report}, ensure_ascii=True))


if __name__ == "__main__":
    main()
