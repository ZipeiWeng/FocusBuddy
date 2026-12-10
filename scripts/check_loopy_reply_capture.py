"""Replay synthetic Loopy speech locally against its script and the direct decode."""

import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_audio_capture import BLOCK_FRAMES, SAMPLE_RATE, _capture_inline
from data_fusion.loopy_reply_capture import (
    _END_SILENCE, _GatedSource, _MAX_AUDIO, _VAD_ENERGY_THRESHOLD, configured_pc_reply_vad, suppress_mic_noise,
)
from data_fusion.loopy_sensevoice import LoopySenseVoiceTranscriber, detect_final_voice

PROFILES = local_path(ROOT / "data/Camera/voice_profiles")


def pcm16(pcm):
    return np.rint(pcm * 32768).clip(-32768, 32767).astype("<i2")


def normalized(text):
    # Compare words and characters without case, spaces or punctuation.
    return "".join(c for c in text.casefold() if c.isalnum())


def wav(pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm16(pcm).tobytes())
    return buffer.getvalue()


def fixture(path):
    with wave.open(str(path), "rb") as stream:
        rate, count = stream.getframerate(), stream.getnframes()
        if (stream.getnchannels(), stream.getsampwidth()) != (1, 2) or not 0 < count <= rate * _MAX_AUDIO:
            raise ValueError("Expected bounded, mono PCM16 synthetic speech")
        pcm = np.frombuffer(stream.readframes(count), dtype="<i2").astype(np.float32) / 32768.
    return np.interp(np.arange(0, count, rate / SAMPLE_RATE), np.arange(count), pcm).astype(np.float32)


class Replay:
    def __init__(self, pcm):
        self.data = np.pad(pcm16(pcm), (0, SAMPLE_RATE))
        self.offset = 0

    def read(self, timeout):
        start = self.offset
        self.offset += BLOCK_FRAMES
        return self.data[start:self.offset] if start < len(self.data) else None


def replay(pcm, vad, asr):
    source = Replay(pcm)
    gated = _GatedSource(source, lambda: True, lambda *_: None, vad)
    config = dict(max_seconds=_MAX_AUDIO, start_wait_seconds=10., silence_after_seconds=_END_SILENCE,
                  energy_threshold=_VAD_ENERGY_THRESHOLD, local_only=True)
    clip = _capture_inline(config, prepared_source=gated, clock=lambda: source.offset / SAMPLE_RATE,
                           precalibrated_noise=0., last_speech_frame=gated.capture_boundary)
    if clip["status"] == "capture_error":
        raise RuntimeError("Offline capture simulation failed")
    if clip["status"] != "captured" or clip["quality"]["stop_reason"] != "ending_silence":
        return ""
    cleaned = suppress_mic_noise(clip["wav_bytes"], quiet_tail_seconds=.15)
    samples = np.frombuffer(cleaned, dtype="<i2", offset=44).astype(np.float32) / 32768.
    voiced, _ = detect_final_voice(vad, samples)
    return asr.transcribe(cleaned)["text"] if voiced else ""


def noise_controls(vad, asr):
    rng = np.random.default_rng(20261212)
    t = np.arange(2 * SAMPLE_RATE) / SAMPLE_RATE
    fan = np.sin(2*np.pi*60*t) + np.sin(2*np.pi*120*t) + rng.normal(0, .14, len(t))
    walk = np.cumsum(rng.normal(0, .14, len(t)))
    keys = np.zeros_like(t)
    keys[rng.integers(0, len(t)-1, 16)] = 1
    hits = dict(cases=0, streaming_voice=0, final_voice=0, decoder_voice=0)
    for signal in (np.zeros_like(t), fan, np.sin(2*np.pi*160*t), walk, keys, rng.normal(size=len(t))):
        for rms in (.0018, .0054, .03):
            pcm = pcm16(signal * rms / max(1e-6, np.std(signal))).astype(np.float32) / 32768.
            gated = _GatedSource(None, lambda: True, lambda *_: None, vad)
            for start in range(0, len(pcm), BLOCK_FRAMES):
                gated._observe(pcm[start:start + BLOCK_FRAMES])
            hits["cases"] += 1
            hits["streaming_voice"] += bool(gated.capture_boundary())
            hits["final_voice"] += bool(detect_final_voice(vad, pcm)[0])
            hits["decoder_voice"] += asr.transcribe(wav(pcm))["speech_detected"]
    return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensevoice-model", type=Path, required=True)
    parser.add_argument("--wake-word-runtime", type=Path, required=True)
    args = parser.parse_args()
    sys.path.append(str(PROFILES / "local_asr/packages"))
    asr = LoopySenseVoiceTranscriber(args.sensevoice_model, args.wake_word_runtime)
    vad = configured_pc_reply_vad()
    levels = {level: dict(transcribed=0, matched_script=0, matched_clean=0)
              for level in (.0018, .0054, "original")}
    fingerprint = sha256()
    for cache in ("cosyvoice_english/cache/cosyvoice-english", "c_bright/cache/c-bright"):
        files = sorted((PROFILES / cache).glob("*/audio.wav"))[:6]
        if len(files) != 6:
            parser.error("Six generated English and six generated Mandarin cache clips are required")
        for path in files:
            metadata = json.loads(path.with_name("metadata.json").read_text(encoding="utf-8-sig"))
            expected = normalized(metadata["text"])
            if not expected or sha256(path.read_bytes()).hexdigest() != metadata.get("audio_sha256"):
                raise ValueError("Synthetic clip is missing its verified script or has changed")
            pcm = fixture(path)
            fingerprint.update(pcm16(pcm).tobytes())
            reference = asr.transcribe(wav(pcm))["text"]
            if not reference:
                raise RuntimeError("No clean transcript for a generated fixture")
            peak = max(np.std(pcm[i:i + BLOCK_FRAMES]) for i in range(0, len(pcm), BLOCK_FRAMES))
            for level, scores in levels.items():
                text = replay(pcm if level == "original" else pcm * (level / peak), vad, asr)
                scores["transcribed"] += bool(text)
                scores["matched_script"] += normalized(text) == expected
                scores["matched_clean"] += text == reference
    print(json.dumps(dict(clips=12, fixture_sha256=fingerprint.hexdigest(), peak_block_rms=levels,
                          noise=noise_controls(vad, asr)), indent=2))


if __name__ == "__main__":
    main()
