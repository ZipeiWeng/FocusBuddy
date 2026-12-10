"""Local bilingual recognition for Loopy's explicitly captured replies.

SenseVoiceSmall is from QwenAudio/FunAudioLLM and runs through Sherpa-ONNX.
Its weights use the FunASR model license and are provided separately.
"""

from pathlib import Path
import struct
import sys
from threading import Lock
import time

from data_collection.Camera.voice_local_transcription import (
    MAX_LOCAL_AUDIO_SECONDS, SAMPLE_RATE, _LOCALES, _MIN_VAD_SECONDS, _canonical_duration, _segment_text,
)


def boost_quiet_pcm(pcm):
    """Use one bounded gain for quiet float audio without reshaping syllables."""
    import numpy as np

    peak = float(np.max(np.abs(pcm)))
    if not 0. < peak < .08:
        return pcm
    return pcm * min(8., .08 / peak)


def detect_final_voice(detector, pcm):
    """Return a final VAD decision and the audio its sample indexes refer to."""
    import numpy as np

    detected = detector(pcm)
    # Trimming a recording can split a short word across different Silero
    # frames than during capture. Retry once, shifted by half a 512-sample
    # frame, without relaxing the speech threshold or extending listening.
    shift = 256
    if detected or not pcm.any() or len(pcm) + shift > MAX_LOCAL_AUDIO_SECONDS * SAMPLE_RATE:
        return detected, pcm
    shifted = np.pad(pcm, (shift, 0))
    return detector(shifted), shifted


class LoopySenseVoiceTranscriber:
    def __init__(self, model_directory, runtime_directory, *, recognizer=None, speech_spans=None):
        if recognizer is None:
            packages = Path(runtime_directory).resolve(strict=True) / "packages"
            model_directory = Path(model_directory).resolve(strict=True)
            model = model_directory / "model.int8.onnx"
            tokens = model_directory / "tokens.txt"
            if not packages.is_dir() or not model.is_file() or not tokens.is_file():
                raise ValueError("Incomplete local SenseVoice model or Sherpa-ONNX runtime")
            if str(packages) not in sys.path:
                sys.path.insert(0, str(packages))
            import sherpa_onnx

            if not Path(sherpa_onnx.__file__).resolve().is_relative_to(packages):
                raise RuntimeError("The selected local Sherpa-ONNX package was not loaded")
            recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model), tokens=str(tokens), language="auto", use_itn=False,
                num_threads=4, provider="cpu",
            )
        if speech_spans is None:
            import numpy as np
            from faster_whisper.vad import VadOptions, get_speech_timestamps

            options = VadOptions(min_speech_duration_ms=100)

            def speech_spans(pcm):
                return get_speech_timestamps(pcm, options, sampling_rate=SAMPLE_RATE)

            # The bundled Silero model initializes lazily. Pay that cost
            # before Loopy starts listening for a real reply.
            speech_spans(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))

        self._recognizer = recognizer
        self._speech_spans = speech_spans
        self._lock = Lock()

    def transcribe(self, wav_bytes, *, language="auto"):
        import numpy as np

        base = {
            "status": "unheard", "text": "", "source": "local_sensevoice_transcription",
            "provider_contract": "bounded_local_sensevoice_v1", "model": "sensevoice-small-int8",
            "confidence": None, "speech_detected": False, "capture_activity_detected": True,
            "network_request_attempted": False, "audio_saved": False, "transcript_saved": False,
            "languages": [],
        }
        try:
            duration = _canonical_duration(wav_bytes)
        except (ValueError, struct.error):
            return {**base, "status": "unavailable", "error_code": "invalid_local_audio"}
        if not self._lock.acquire(blocking=False):
            return {**base, "status": "unavailable", "error_code": "local_decoder_busy"}
        started = time.monotonic()
        quality = {"audio_duration_seconds": duration}
        try:
            pcm = boost_quiet_pcm(np.frombuffer(wav_bytes, dtype="<i2", offset=44).astype(np.float32) / 32768.)
            spans, pcm = detect_final_voice(self._speech_spans, pcm)
            vad_duration = sum(span["end"] - span["start"] for span in spans) / SAMPLE_RATE
            quality["vad_duration_seconds"] = vad_duration
            if vad_duration < _MIN_VAD_SECONDS:
                reason = "local_vad_too_short" if spans else "local_vad_no_speech"
                result = {**base, "capture_status": "no_speech", "reason": reason}
            else:
                active_audio = pcm[spans[0]["start"]:spans[-1]["end"]]
                result = self._decode(active_audio, language, {**base, "speech_detected": True}, quality)
        except Exception:
            result = {**base, "status": "unavailable", "error_code": "local_decode_unavailable",
                      "speech_detected": quality.get("vad_duration_seconds", 0.) >= _MIN_VAD_SECONDS}
        finally:
            self._lock.release()
        return {**result, "quality": quality, "latency_ms": (time.monotonic() - started) * 1000.}

    def _decode(self, audio, requested_language, heard, quality):
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self._recognizer.decode_stream(stream)
        prediction = stream.result
        code = prediction.lang.strip("<>|").casefold()
        locale = _LOCALES.get(code)
        unclear = {**heard, "capture_status": "unreliable_transcript"}
        if locale is None or requested_language not in ("auto", locale):
            return {**unclear, "reason": "local_language_unsupported"}
        if prediction.event.strip("<>|").casefold() != "speech":
            return {**unclear, "reason": "local_decode_unclear"}
        try:
            words = _segment_text(prediction.text)
        except ValueError:
            return {**unclear, "reason": "local_decode_unclear"}
        if ("<|" in words or not any(char.isalnum() for char in words)
                or words.startswith(("[", "(", "{", "<", "【", "（", "♪", "♫"))):
            return {**unclear, "reason": "local_decode_unclear"}
        quality["passed"] = True
        return {**heard, "status": "local_ai_transcribed", "text": words, "detected_language": locale,
                "languages": [{"code": code}]}
