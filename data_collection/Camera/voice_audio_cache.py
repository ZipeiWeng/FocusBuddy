"""Exact-text, immutable local speech cache; no synthesis, capture or API.

Construction is lazy. Disabled resolution/playback never opens a profile or
audio file. Offline publishers write a complete temporary directory and rename
it into place while holding a per-key exclusive lock. Readers only accept the
exact current profile/text identity plus matching PCM audio and SHA-256.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import wave

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


SCHEMA_VERSION = "voice_audio_cache_v1"
SAMPLE_RATE = 24000
MAX_DURATION_SECONDS = 8.
MAX_WAV_BYTES = 512 * 1024
MAX_METADATA_BYTES = 64 * 1024
LOCK_TIMEOUT_SECONDS = 2.


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def _unavailable(reason, **extra):
    return {"status": "unavailable", "reason": reason, "api_calls": 0, **extra}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _audio_info(value):
    if not isinstance(value, bytes) or not 44 <= len(value) <= MAX_WAV_BYTES:
        raise ValueError("A bounded PCM WAV is required")
    with wave.open(io.BytesIO(value), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate(), audio.getcomptype()) != (
                1, 2, SAMPLE_RATE, "NONE"):
            raise ValueError("Cache audio must be PCM16 mono 24 kHz")
        frames = audio.getnframes()
        if not 0 < frames <= SAMPLE_RATE * MAX_DURATION_SECONDS:
            raise ValueError("Cache audio must last at most eight seconds")
        if len(audio.readframes(frames + 1)) != frames * 2:
            raise ValueError("Truncated PCM audio")
    return {"duration_seconds": frames / SAMPLE_RATE,
            "audio_sha256": hashlib.sha256(value).hexdigest(),
            "sample_rate": SAMPLE_RATE, "channels": 1, "sample_width_bytes": 2}


def _read_limited(path, maximum):
    with path.open("rb") as source:
        value = source.read(maximum + 1)
    if len(value) > maximum:
        raise ValueError("Cache file exceeds its bound")
    return value


class CachedVoiceSpeaker:
    """Local audio selected by exact text, language and profile identity.

    ``profile_root`` and ``profile`` are optional injection points for isolated
    tests/offline tooling. The default profile is the repository-owned
    data/Camera/voice_profiles/c_bright/profile.json; audio lives in its cache/.
    No existing recording is replayed for a different question.
    """
    def __init__(self, cache_root=None, profile_id="c-bright", *, profile_root=None, profile=None):
        if not isinstance(profile_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile_id):
            raise ValueError("A safe profile ID is required")
        self.profile_id = profile_id
        self.profile_root = (Path(profile_root) if profile_root is not None else
            Path(__file__).resolve().parents[2] / "data/Camera/voice_profiles" / profile_id.replace("-", "_"))
        self.cache_root = Path(cache_root) if cache_root is not None else self.profile_root / "cache"
        self._injected_profile = deepcopy(profile) if profile is not None else None

    def _profile(self, language="zh-CN"):
        try:
            value = (deepcopy(self._injected_profile) if self._injected_profile is not None else
                json.loads(_read_limited(local_path(self.profile_root) / "profile.json", MAX_METADATA_BYTES)))
            if not isinstance(value, dict) or value.get("profile_id", self.profile_id) != self.profile_id:
                raise ValueError("Profile identity differs")
            version, reference = value.get("profile_version"), value.get("reference_sha256")
            if (not isinstance(version, str) or not 1 <= len(version) <= 80
                    or any(ord(char) < 32 for char in version)
                    or not isinstance(reference, str) or not re.fullmatch(r"[0-9a-f]{64}", reference)):
                raise ValueError("Profile version/reference hash unavailable")
            languages = value.get("supported_languages", ["zh-CN"])
            if (not isinstance(languages, list) or language not in languages
                    or any(item not in ("zh-CN", "en-US") for item in languages)):
                raise ValueError("Requested language is not supported by this voice profile")
            if value.get("cache_directory", "cache") != "cache":
                raise ValueError("Profile cache directory must be cache")
            return {"profile_id": self.profile_id, "profile_version": version,
                    "reference_sha256": reference}
        except (OSError, ValueError, TypeError, RuntimeError):
            return None

    def _identity(self, question, language):
        if self.profile_id == "c-bright" and isinstance(language, str) and language.startswith("en-"):
            return None, _unavailable("c_bright_english_not_verified")
        if language not in ("zh-CN", "en-US"):
            return None, _unavailable("unsupported_language")
        if not isinstance(question, str) or not 1 <= len(question) <= 240 or not question.strip():
            return None, _unavailable("invalid_question")
        profile = self._profile(language)
        if profile is None:
            return None, _unavailable("voice_profile_unavailable")
        identity = {**profile, "language": language, "text": question}
        try:
            _canonical(identity)
        except (ValueError, TypeError):
            return None, _unavailable("invalid_question")
        return identity, None

    def _entry(self, cache_key):
        selected_root = local_path(self.cache_root)
        base = selected_root / self.profile_id
        entry = base / cache_key
        # A replaced/symlinked key directory cannot redirect a read outside the
        # selected cache. No file path comes from the metadata or question text.
        base.resolve().relative_to(selected_root.resolve())
        entry.resolve().relative_to(base.resolve())
        for name in ("audio.wav", "metadata.json"):
            (entry / name).resolve().relative_to(entry.resolve())
        return base, entry

    def _resolve_identity(self, identity, maximum):
        cache_key = hashlib.sha256(_canonical(identity)).hexdigest()
        try:
            _, entry = self._entry(cache_key)
            if not entry.exists():
                return _unavailable("cache_missing", cache_key=cache_key)
            if not (entry / "metadata.json").is_file() or not (entry / "audio.wav").is_file():
                return _unavailable("cache_incomplete", cache_key=cache_key)
            metadata = json.loads(_read_limited(entry / "metadata.json", MAX_METADATA_BYTES))
            if (not isinstance(metadata, dict) or metadata.get("schema_version") != SCHEMA_VERSION
                    or metadata.get("cache_key") != cache_key
                    or any(metadata.get(key) != value for key, value in identity.items())):
                return _unavailable("cache_profile_mismatch", cache_key=cache_key)
            audio = _read_limited(entry / "audio.wav", MAX_WAV_BYTES)
            if hashlib.sha256(audio).hexdigest() != metadata.get("audio_sha256"):
                return _unavailable("cache_hash_mismatch", cache_key=cache_key)
            info = _audio_info(audio)
            if (any(metadata.get(key) != info[key] for key in ("sample_rate", "channels", "sample_width_bytes"))
                    or not _finite(metadata.get("duration_seconds"))
                    or not math.isclose(metadata["duration_seconds"], info["duration_seconds"], abs_tol=1e-8)):
                return _unavailable("cache_audio_metadata_mismatch", cache_key=cache_key)
            if info["duration_seconds"] > maximum:
                return _unavailable("cached_audio_too_long", cache_key=cache_key)
            return {"status": "ready", "wav_bytes": audio, "cache_key": cache_key,
                    **identity, **info, "audio_path": str(entry / "audio.wav"),
                    "metadata_path": str(entry / "metadata.json"), "api_calls": 0}
        except (OSError, ValueError, TypeError, RuntimeError, wave.Error, EOFError):
            return _unavailable("cache_corrupt", cache_key=cache_key)

    def resolve(self, question, language="zh-CN", *, enable=True, max_duration_seconds=8.):
        if enable is not True:
            return {"status": "disabled", "reason": "voice_not_enabled", "api_calls": 0}
        if not _finite(max_duration_seconds) or not 0 < max_duration_seconds <= MAX_DURATION_SECONDS:
            return _unavailable("invalid_duration_limit")
        identity, error = self._identity(question, language)
        return error if error is not None else self._resolve_identity(identity, float(max_duration_seconds))

    def speak(self, question, language="zh-CN", *, enable=False, timeout_seconds=8.):
        if enable is not True:
            return {"status": "disabled", "reason": "voice_not_enabled", "api_calls": 0}
        if not _finite(timeout_seconds) or not 0 < timeout_seconds <= 15:
            return _unavailable("invalid_speech_timeout")
        if timeout_seconds <= .5:
            return _unavailable("cached_audio_too_long")
        result = self.resolve(question, language, enable=True,
                              max_duration_seconds=min(MAX_DURATION_SECONDS, float(timeout_seconds) - .5))
        if result["status"] != "ready":
            return result
        # Imported only after a valid enabled hit. Never synthesize/fallback to
        # a different voice or open a microphone on a missing cache entry.
        if __package__:
            from .voice_audio_capture import speak_local
        else:
            from voice_audio_capture import speak_local
        try:
            played = speak_local(question, language=language, enable=True,
                                 timeout_seconds=float(timeout_seconds), wav_bytes=result["wav_bytes"])
        except (OSError, ValueError, TypeError):
            played = _unavailable("cached_playback_unavailable")
        return {**played, "cache_key": result["cache_key"], "profile_id": self.profile_id,
                "duration_seconds": result["duration_seconds"], "audio_sha256": result["audio_sha256"],
                "audio_source": "exact_text_cache", "cached_audio_persisted": True}

    def publish(self, question, language, wav_bytes, provenance=None):
        """Offline-only immutable publication. Does not generate or play audio."""
        identity, error = self._identity(question, language)
        if error is not None:
            return error
        try:
            info = _audio_info(wav_bytes)
            if provenance is not None and not isinstance(provenance, dict):
                raise ValueError("Provenance must be an object")
            provenance = json.loads(_canonical(provenance or {}))
            cache_key = hashlib.sha256(_canonical(identity)).hexdigest()
            metadata = {"schema_version": SCHEMA_VERSION, "cache_key": cache_key, **identity, **info,
                        "provenance": provenance,
                        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
            encoded = _canonical(metadata)
            if len(encoded) > MAX_METADATA_BYTES:
                raise ValueError("Provenance too large")
            base, entry = self._entry(cache_key)
        except (OSError, ValueError, TypeError, RuntimeError, wave.Error, EOFError):
            return _unavailable("invalid_cache_publication")
        lock_fd, temporary = None, None
        lock_path = base / ("." + cache_key + ".lock")
        try:
            base.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
            while lock_fd is None:
                try:
                    lock_fd = os.open(str(lock_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                except FileExistsError:
                    if time.monotonic() >= deadline:
                        return _unavailable("cache_write_busy", cache_key=cache_key)
                    time.sleep(.01)
            if entry.exists():
                existing = self._resolve_identity(identity, MAX_DURATION_SECONDS)
                if existing["status"] != "ready" or existing.get("audio_sha256") != info["audio_sha256"]:
                    return _unavailable("immutable_cache_conflict", cache_key=cache_key)
                return {key: value for key, value in {**existing, "status": "already_published"}.items()
                        if key != "wav_bytes"}
            temporary = Path(tempfile.mkdtemp(prefix="." + cache_key[:12] + ".", suffix=".tmp", dir=str(base)))
            for name, payload in (("audio.wav", wav_bytes), ("metadata.json", encoded)):
                with (temporary / name).open("xb") as output:
                    output.write(payload)
                    output.flush()
                    os.fsync(output.fileno())
            # Complete directory only becomes visible after both files close.
            os.rename(str(temporary), str(entry))
            temporary = None
            return {"status": "published", "cache_key": cache_key, **identity, **info,
                    "audio_path": str(entry / "audio.wav"),
                    "metadata_path": str(entry / "metadata.json"), "api_calls": 0}
        except OSError:
            return _unavailable("cache_write_unavailable", cache_key=cache_key)
        finally:
            if temporary is not None:
                # Only our two known temporary files, never recursive deletion.
                for name in ("audio.wav", "metadata.json"):
                    try:
                        (temporary / name).unlink(missing_ok=True)
                    except OSError:
                        pass
                try:
                    temporary.rmdir()
                except OSError:
                    pass
            if lock_fd is not None:
                os.close(lock_fd)
                try:
                    lock_path.unlink()
                except OSError:
                    pass
