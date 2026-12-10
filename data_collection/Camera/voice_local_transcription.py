"""Offline Whisper decoding for bounded, in-memory microphone answers."""

from __future__ import annotations

import math
import os
from pathlib import Path
import struct
import sys
import threading
import time
import unicodedata

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path

LOCAL_WHISPER_CONTRACT = "bounded_local_whisper_v1"
LOCAL_WHISPER_SOURCE = "local_whisper_transcription"
MAX_LOCAL_AUDIO_SECONDS = 12.
SAMPLE_RATE = 16000
_LANGUAGES = {"en-US": "en", "zh-CN": "zh"}
_LOCALES = {code: locale for locale, code in _LANGUAGES.items()}
_MIN_AUTO_LANGUAGE_PROBABILITY = .55
_MIN_VAD_SECONDS = .12
_MAX_SEGMENTS = 12
_MAX_TEXT_LENGTH = 240
_MIN_AVG_LOGPROB = -.85
_MAX_NO_SPEECH_PROB = .45
_MAX_COMPRESSION_RATIO = 2.


def configured_local_transcriber(model_path=None):
    """Load the workspace-local installation or a user-provided model directory."""
    root = local_path(Path(__file__).resolve().parents[2] / "data/Camera/voice_profiles/local_asr")
    packages = root / "packages"
    if packages.is_dir() and str(packages) not in sys.path:
        sys.path.append(str(packages))
    return LocalWhisperTranscriber(local_path(model_path) if model_path else root / "faster-whisper-base")


def _number(value, minimum, maximum):
    return type(value) in (int, float) and math.isfinite(value) and minimum <= value <= maximum


def _canonical_duration(data):
    """Validate the exact 16 kHz mono PCM16 payload our recorder emits."""
    if not isinstance(data, bytes) or not 46 <= len(data) <= 44 + int(MAX_LOCAL_AUDIO_SECONDS * SAMPLE_RATE * 2):
        raise ValueError("Invalid local audio length")
    if (data[:4] != b"RIFF" or data[8:16] != b"WAVEfmt " or data[36:40] != b"data"
            or struct.unpack_from("<I", data, 4)[0] != len(data) - 8
            or struct.unpack_from("<IHHIIHH", data, 16) != (16, 1, 1, SAMPLE_RATE, SAMPLE_RATE * 2, 2, 16)):
        raise ValueError("Canonical PCM WAV required")
    pcm_bytes = struct.unpack_from("<I", data, 40)[0]
    if pcm_bytes != len(data) - 44 or pcm_bytes % 2:
        raise ValueError("Invalid PCM sample length")
    return pcm_bytes / (2 * SAMPLE_RATE)


def _load_backend(model_path):
    model_directory = Path(model_path).resolve(strict=True)
    # Faster-Whisper falls back to a network tokenizer lookup if this file is
    # absent, including for a model opened with local_files_only=True.
    artifacts = ("model.bin", "config.json", "tokenizer.json")
    if not model_directory.is_dir() or not all((model_directory / name).is_file() for name in artifacts):
        raise ValueError("A complete local faster-whisper model directory is required")
    from faster_whisper import WhisperModel

    native_path = str(model_directory)
    options = {}
    if os.name == "nt" and native_path.startswith("\\\\?\\"):
        unc = native_path.startswith("\\\\?\\UNC\\")
        plain_path = ("\\\\" + native_path[8:]) if unc else native_path[4:]
        if len(plain_path) < 230:
            native_path = plain_path
        else:
            files = (*artifacts, "vocabulary.txt", "vocabulary.json", "preprocessor_config.json")
            options["files"] = {name: (model_directory / name).read_bytes()
                                for name in files if (model_directory / name).is_file()}
            native_path = model_directory.name
    return WhisperModel(native_path, device="cpu", compute_type="int8", local_files_only=True,
                        cpu_threads=2, num_workers=1, **options)


def _segment_text(text):
    if not isinstance(text, str) or not 1 <= len(text) <= _MAX_TEXT_LENGTH:
        raise ValueError("Invalid transcription segment")
    if any(unicodedata.category(char).startswith("C") and not char.isspace() for char in text):
        raise ValueError("Invalid transcription character")
    return " ".join(text.split())


class LocalWhisperTranscriber:
    """Eagerly load an existing model before opening the camera or microphone.

    `backend` may inject the faster-whisper transcribe interface in tests.
    One instance can be shared between experiment arms. Model scores are raw
    decoder heuristics. They do not establish a correct transcript or label.
    """

    def __init__(self, model_path=None, *, backend=None):
        self._backend = _load_backend(model_path) if backend is None else backend
        if not callable(getattr(self._backend, "transcribe", None)):
            raise TypeError("Whisper backend must provide transcribe")
        self._decode_lock = threading.Lock()

    def transcribe(self, wav_bytes, *, speech_detected=False, language="en-US", fast=False):
        base = {
            "status": "unheard", "text": "", "source": LOCAL_WHISPER_SOURCE,
            "provider_contract": LOCAL_WHISPER_CONTRACT, "model": "faster-whisper", "confidence": None,
            "speech_detected": False, "capture_activity_detected": speech_detected is True,
            "network_request_attempted": False, "audio_saved": False, "transcript_saved": False,
            "languages": [],
        }
        if speech_detected is not True:
            return {**base, "capture_status": "no_speech", "reason": "no_capture_activity"}
        auto_language = isinstance(language, str) and language == "auto"
        language_code = _LANGUAGES.get(language) if isinstance(language, str) else None
        if language_code is None and not auto_language:
            return {**base, "status": "unavailable", "error_code": "unsupported_local_language"}
        if auto_language and getattr(getattr(self._backend, "model", None), "is_multilingual", True) is False:
            return {**base, "status": "unavailable", "error_code": "local_model_not_multilingual"}
        try:
            duration = _canonical_duration(wav_bytes)
        except (ValueError, struct.error):
            return {**base, "status": "unavailable", "error_code": "invalid_local_audio"}
        if not self._decode_lock.acquire(blocking=False):
            return {**base, "status": "unavailable", "error_code": "local_decoder_busy"}
        started = time.monotonic()
        quality = {"audio_duration_seconds": duration}
        try:
            import numpy as np
            pcm = np.frombuffer(wav_bytes, dtype="<i2", offset=44).astype(np.float32)
            pcm /= 32768.
            result = self._decode(pcm, language_code, duration, base, quality, fast=fast)
        except Exception:
            result = {**base, "status": "unavailable", "error_code": "local_decode_unavailable",
                      "speech_detected": quality.get("vad_duration_seconds", 0.) > 0.}
        finally:
            self._decode_lock.release()
        return {**result, "quality": quality, "latency_ms": (time.monotonic() - started) * 1000.}

    def _decode(self, audio, language, duration, base, quality, *, fast=False):
        segments, info = self._backend.transcribe(
            audio, language=language, task="transcribe", temperature=0., beam_size=1 if fast else 3,
            condition_on_previous_text=False, vad_filter=True,
            vad_parameters={"min_speech_duration_ms": 100}, max_new_tokens=32 if fast else 96,
            no_speech_threshold=None,
        )
        vad_duration = getattr(info, "duration_after_vad", None)
        if not _number(vad_duration, 0., duration):
            raise ValueError("Invalid voice activity duration")
        quality["vad_duration_seconds"] = vad_duration
        if vad_duration == 0:
            return {**base, "capture_status": "no_speech", "reason": "local_vad_no_speech"}
        heard = {**base, "speech_detected": True}
        if vad_duration < _MIN_VAD_SECONDS:
            return {**heard, "capture_status": "too_short", "reason": "local_vad_too_short"}
        detected = getattr(info, "language", None)
        if language is None:
            probability = getattr(info, "language_probability", None)
            if not isinstance(detected, str) or detected not in _LOCALES:
                return {**heard, "capture_status": "unreliable_transcript", "reason": "local_language_unsupported"}
            if not _number(probability, _MIN_AUTO_LANGUAGE_PROBABILITY, 1.):
                return {**heard, "capture_status": "unreliable_transcript", "reason": "local_language_uncertain"}
            heard = {**heard, "detected_language": _LOCALES[detected], "language_confidence": probability}
        elif detected != language:
            return {**heard, "status": "unavailable", "error_code": "local_model_language_mismatch"}
        return self._read_segments(segments, detected, heard, quality)

    @staticmethod
    def _read_segments(segments, language, heard, quality):
        unclear = {**heard, "capture_status": "unreliable_transcript", "reason": "local_decode_unclear"}
        phrases = []
        minimum_logprob = 0.
        maximum_no_speech = 0.
        maximum_compression = 0.
        for segment_count, segment in enumerate(segments, start=1):
            if segment_count > _MAX_SEGMENTS:
                return unclear
            logprob = getattr(segment, "avg_logprob", None)
            no_speech = getattr(segment, "no_speech_prob", None)
            compression = getattr(segment, "compression_ratio", None)
            if not (_number(logprob, -100., 0.) and _number(no_speech, 0., 1.) and _number(compression, 0., 100.)):
                return unclear
            minimum_logprob = min(minimum_logprob, logprob)
            maximum_no_speech = max(maximum_no_speech, no_speech)
            maximum_compression = max(maximum_compression, compression)
            try:
                phrase = _segment_text(getattr(segment, "text", None))
            except ValueError:
                return unclear
            if phrase:
                phrases.append(phrase)
        quality["segment_count"] = len(phrases)
        if phrases:
            quality.update(min_avg_logprob=minimum_logprob, max_no_speech_prob=maximum_no_speech,
                           max_compression_ratio=maximum_compression)
        text = " ".join(phrases)
        passed = (1 <= len(text) <= _MAX_TEXT_LENGTH and any(char.isalnum() for char in text)
                  and not text.startswith(("[", "(", "{", "<", "【", "（", "♪", "♫"))
                  and minimum_logprob >= _MIN_AVG_LOGPROB and maximum_no_speech <= _MAX_NO_SPEECH_PROB
                  and maximum_compression <= _MAX_COMPRESSION_RATIO)
        quality["passed"] = passed
        if not passed:
            return unclear
        return {**heard, "status": "local_ai_transcribed", "text": text, "languages": [{"code": language}]}
