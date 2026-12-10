"""Offline, bounded speech-tempo preparation; never speaks or opens a mic.

Uses FFmpeg's pitch-preserving atempo filter. No synthesis, pitch shift,
accent conversion, network access, file writes or executable download occurs.
Raw input remains untouched; callers publish a new versioned cache separately.
"""
import hashlib
import io
import math
from pathlib import Path
import subprocess
import wave

if __package__:
    from .voice_audio_capture import validate_question_wav
else:
    from voice_audio_capture import validate_question_wav


def _unavailable(reason):
    return {"status": "unavailable", "reason": reason, "api_calls": 0}


def _canonical_output(payload):
    if not isinstance(payload, bytes) or not 44 <= len(payload) <= 512 * 1024:
        raise ValueError("Invalid bounded FFmpeg output")
    with wave.open(io.BytesIO(payload), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (1, 2, 24000, "NONE"):
            raise ValueError("Unexpected processed PCM format")
        declared = source.getnframes()
        samples = source.readframes(24000 * 8 + 1)
        if not samples or len(samples) % 2 or len(samples) > 24000 * 8 * 2:
            raise ValueError("Invalid processed PCM duration")
        # A pipe cannot seek back to finalize its WAV length. FFmpeg writes
        # 0xffffffff in the data length; accept only that documented sentinel
        # or an exact normal length, never a normally declared truncated WAV.
        if declared != len(samples) // 2 and declared != 0x7fffffff:
            raise ValueError("Truncated processed PCM")
    output = io.BytesIO()
    with wave.open(output, "wb") as target:
        target.setnchannels(1)
        target.setsampwidth(2)
        target.setframerate(24000)
        target.writeframes(samples)
    result = output.getvalue()
    return result, validate_question_wav(result)


def prepare_question_rhythm(wav_bytes, *, tempo=1.04, ffmpeg_path=None,
                            timeout_seconds=10., runner=None):
    """Return a new PCM WAV + provenance, or fail without altering the input.

    This is an offline preparation step. Runtime playback reads only the
    already prepared exact-text cache. A faster rate alone does not prove
    that a voice sounds friendly or playful; those remain listening judgments.
    """
    if type(tempo) not in (int, float) or not math.isfinite(tempo) or not 1. <= tempo <= 1.08:
        return _unavailable("invalid_tempo")
    if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= 10.):
        return _unavailable("invalid_rhythm_timeout")
    try:
        duration = validate_question_wav(wav_bytes)
    except (ValueError, TypeError, EOFError, wave.Error):
        return _unavailable("invalid_input_wav")
    if not isinstance(ffmpeg_path, (str, Path)) or not str(ffmpeg_path):
        return _unavailable("ffmpeg_not_configured")
    try:
        if not Path(ffmpeg_path).is_file():
            return _unavailable("ffmpeg_unavailable")
    except OSError:
        return _unavailable("ffmpeg_unavailable")
    argv = [str(ffmpeg_path), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "wav", "-i", "pipe:0", "-af", f"atempo={float(tempo):g}",
            "-t", "8", "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le",
            "-f", "wav", "pipe:1"]
    execute = subprocess.run if runner is None else runner
    try:
        completed = execute(argv, input=wav_bytes, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, timeout=float(timeout_seconds),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except subprocess.TimeoutExpired:
        return _unavailable("tempo_processing_timeout")
    except OSError:
        return _unavailable("ffmpeg_unavailable")
    if completed.returncode != 0:
        return _unavailable("tempo_processing_failed")
    try:
        prepared, output_duration = _canonical_output(completed.stdout)
        # Refuse unexpected near-empty output or a substantial duration change
        # outside the requested small adjustment (codec frame boundaries vary).
        if abs(output_duration - duration / tempo) > max(.12, duration * .05):
            raise ValueError("Unexpected processed speech length")
    except (ValueError, TypeError, EOFError, wave.Error):
        return _unavailable("invalid_rhythm_output")
    return {"status": "prepared", "wav_bytes": prepared, "metadata": {
        "method": "ffmpeg_atempo", "tempo": float(tempo), "pitch_shift_semitones": 0,
        "input_duration_seconds": duration, "output_duration_seconds": output_duration,
        "input_sha256": hashlib.sha256(wav_bytes).hexdigest(),
        "output_sha256": hashlib.sha256(prepared).hexdigest(),
        "raw_input_preserved": True, "perceived_style_requires_listening": True}, "api_calls": 0}
