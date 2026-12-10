"""Bounded, asynchronous local speech for arbitrary assistant text.

Dynamic text and generated PCM live in RAM only. Construction and disabled calls
do no IO. Each language owns one lazy subprocess and one inference queue; model
libraries from the two isolated environments are never imported into Camera.
Question resolution is a ready-only lookup, so ASR never waits for synthesis.
"""
from __future__ import annotations

import base64
from collections import OrderedDict, deque
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Mapping
from uuid import uuid4
import wave

LANGUAGES = ("zh-CN", "en-US")
MAX_TEXT_CHARACTERS = 2400
MAX_CHUNKS = 16
MAX_CHUNK_SECONDS = 25.
MAX_TOTAL_SECONDS = 120.
MAX_WAV_BYTES = 44 + 24000 * 2 * 25 + 4096
MAX_IPC_BYTES = 2 * 1024 * 1024
MAX_PENDING = 8
MAX_RECORDS = 32
MAX_RAM_AUDIO_BYTES = 24 * 1024 * 1024
QUESTION_MAX_CHARACTERS = 240
QUESTION_MAX_SECONDS = 7.5
_PROJECT = Path(__file__).resolve().parents[2]


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def wav_duration(data, maximum=MAX_CHUNK_SECONDS):
    """Validate PCM, including truncation, before playback or ready adoption."""
    if (not _finite(maximum) or not 0 < maximum <= MAX_CHUNK_SECONDS
            or not isinstance(data, bytes) or not 44 <= len(data) <= MAX_WAV_BYTES):
        raise ValueError("Invalid bounded speech audio")
    with wave.open(io.BytesIO(data), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getcomptype()) != (1, 2, 24000, "NONE"):
            raise ValueError("Speech requires mono 24 kHz PCM16")
        frames = source.getnframes()
        if not 0 < frames / 24000 <= maximum or len(source.readframes(frames + 1)) != frames * 2:
            raise ValueError("Speech exceeds duration or contains truncated PCM")
    return frames / 24000


def segment_text(text, language, *, purpose="answer"):
    """Keep the question budget separate from bounded multi-chunk answers."""
    if language not in LANGUAGES or purpose not in ("answer", "question"):
        raise ValueError("Unsupported speech language or purpose")
    bound = QUESTION_MAX_CHARACTERS if purpose == "question" else MAX_TEXT_CHARACTERS
    if (not isinstance(text, str) or not 1 <= len(text) <= bound or not text.strip()
            or any(ord(char) < 32 and char not in "\n\r\t" for char in text)):
        raise ValueError("Speech text exceeds its bound or is invalid")
    if purpose == "question":
        if any(ord(char) < 32 for char in text):
            raise ValueError("Questions must be one printable phrase")
        return (text,)
    # Conservative phrase sizes leave room for pauses within the 25s audio cap.
    # No wording is substituted; concatenated chunks preserve the input exactly.
    limit = 90 if language == "zh-CN" else 220
    chunks, remaining = [], text
    while remaining:
        if len(remaining) <= limit:
            chunks.append(remaining)
            break
        prefix = remaining[:limit]
        candidates = [match.end() for match in re.finditer(r"[。！？!?;；\n]|[.]\s|,\s|，|\s", prefix)]
        split = next((index for index in reversed(candidates) if index >= limit // 3), limit)
        chunks.append(remaining[:split])
        remaining = remaining[split:]
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Speech answer has too many chunks")
    return tuple(chunks)


def _profile_identity(profile):
    keys = ("profile_id", "profile_version", "reference_sha256")
    if (not isinstance(profile, dict) or any(not isinstance(profile.get(key), str) for key in keys)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", profile["profile_id"])
            or not 1 <= len(profile["profile_version"]) <= 80
            or not re.fullmatch(r"[0-9a-f]{64}", profile["reference_sha256"])):
        raise ValueError("Voice profile identity is unavailable")
    # Recipe differences also invalidate RAM audio, even if a publisher forgot
    # to change the version. Text itself appears only in the final keyed hash.
    recipe = {key: profile.get(key) for key in (*keys, "system_prefix", "prompt_text", "reference_text", "generation_model", "rhythm_postprocess")}
    return hashlib.sha256(json.dumps(recipe, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def default_profile_resolver(language):
    """Read only the selected local profile; never install or fetch a model."""
    if __package__:
        from . import voice_profiles
        from .ai_pose_paths import local_path
    else:
        import voice_profiles
        from ai_pose_paths import local_path
    resolver = getattr(voice_profiles, "dynamic_voice_profile", None)
    if resolver is not None:
        return resolver(language)
    selected = voice_profiles.selected_voice_profile(language=language)
    expected = {"zh-CN": "c-bright", "en-US": "cosyvoice-native"}[language]
    if selected != expected:
        raise ValueError("Selected voice does not support local dynamic synthesis")
    root = local_path(_PROJECT / "data/Camera/voice_profiles" / selected.replace("-", "_"))
    path = root / "profile.json"
    if path.stat().st_size > 65536:
        raise ValueError("Voice profile exceeds its bound")
    profile = json.loads(path.read_text(encoding="utf-8-sig"))
    reference = Path(profile["reference_audio"])
    if reference.is_absolute() or ".." in reference.parts:
        raise ValueError("Voice reference must be in its profile")
    return {**profile, "profile_root": str(root), "reference_audio": str(root / reference)}


def default_static_resolver(text, language, profile, max_duration_seconds):
    if len(text) > QUESTION_MAX_CHARACTERS:
        return {"status": "unavailable"}
    if __package__:
        from .voice_audio_cache import CachedVoiceSpeaker
    else:
        from voice_audio_cache import CachedVoiceSpeaker
    root = profile.get("profile_root")
    if root is None:
        return {"status": "unavailable"}
    return CachedVoiceSpeaker(profile_id=profile["profile_id"], profile_root=root, profile=profile).resolve(
        text, language, enable=True, max_duration_seconds=min(8., max_duration_seconds))


@dataclass(frozen=True)
class SpeechResult:
    request_id: str
    state: str
    audio_chunks: tuple[bytes, ...] = ()
    metadata: Mapping = field(default_factory=dict)
    error: str | None = None

    @property
    def status(self):
        return self.state


@dataclass
class _Job:
    request_id: str
    key: str
    text: str
    language: str
    purpose: str
    chunks: tuple[str, ...]
    profile: dict
    identity: str
    maximum: float
    created: float
    result: SpeechResult


class DynamicSpeechService:
    """One owned lazy worker per language, exact deduplication and bounded RAM.

    A supplied worker factory returns an object with
    synthesize(text, language, max_duration_seconds=..., timeout_seconds=...)
    and close(). Injection does not require any model or audio hardware.
    """
    def __init__(self, *, enabled=False, profile_resolver=None, static_resolver=None,
                 worker_factory=None, player=None, ttl_seconds=300., max_pending=MAX_PENDING,
                 worker_timeout_seconds=300., clock=time.monotonic):
        if not _finite(ttl_seconds) or not 1 <= ttl_seconds <= 3600:
            raise ValueError("Speech TTL must be 1..3600 seconds")
        if type(max_pending) is not int or not 1 <= max_pending <= MAX_PENDING:
            raise ValueError("Speech queue must be 1..8 requests")
        if not _finite(worker_timeout_seconds) or not 1 <= worker_timeout_seconds <= 300:
            raise ValueError("Local synthesis deadline must be 1..300 seconds")
        self.enabled = enabled is True
        self._profile_resolver = profile_resolver or default_profile_resolver
        self._static_resolver = static_resolver or default_static_resolver
        self._worker_factory = worker_factory or JsonLineSpeechWorker
        self._player = player
        self._ttl, self._max_pending = float(ttl_seconds), max_pending
        self._worker_timeout, self._clock = float(worker_timeout_seconds), clock
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._jobs, self._keys = OrderedDict(), {}
        self._queues = {language: deque() for language in LANGUAGES}
        self._threads, self._workers, self._identities = {}, {}, {}
        self._cleanup_threads = set()
        self._closed = False

    def _retire_worker(self, worker):
        """An old owned child must not block the UI request path on shutdown."""
        def retire():
            try:
                worker.close()
            except Exception:
                pass
            finally:
                with self._lock:
                    self._cleanup_threads.discard(threading.current_thread())
        thread = threading.Thread(target=retire, daemon=True, name="local-speech-cleanup")
        self._cleanup_threads.add(thread)
        thread.start()

    def _finish(self, job, state, *, audio=(), error=None, metadata=None):
        job.result = SpeechResult(job.request_id, state, tuple(audio), dict(metadata or {}), error)
        if state in ("failed", "cancelled"):
            job.text, job.chunks = "", ()
        self._changed.notify_all()

    def _forget(self, job):
        self._jobs.pop(job.request_id, None)
        if self._keys.get(job.key) == job.request_id:
            self._keys.pop(job.key, None)

    def _prune(self):
        now = self._clock()
        for request_id, job in list(self._jobs.items()):
            if now - job.created > self._ttl:
                if job.result.state == "preparing":
                    worker = self._workers.pop(job.language, None)
                    if worker is not None:
                        self._retire_worker(worker)
                self._finish(job, "cancelled", error="request_expired")
                self._forget(job)
        total = sum(sum(map(len, job.result.audio_chunks)) for job in self._jobs.values())
        for request_id, job in list(self._jobs.items()):
            if len(self._jobs) < MAX_RECORDS and total <= MAX_RAM_AUDIO_BYTES:
                break
            if job.result.state in ("queued", "preparing"):
                continue
            total -= sum(map(len, job.result.audio_chunks))
            self._forget(job)

    def _current(self, job):
        try:
            return _profile_identity(self._profile_resolver(job.language)) == job.identity
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return False

    def request(self, text, language, *, purpose="answer", max_duration_seconds=None):
        request_id = uuid4().hex
        if not self.enabled:
            return self._terminal(request_id, "disabled", "voice_not_enabled")
        try:
            chunks = segment_text(text, language, purpose=purpose)
            maximum = (QUESTION_MAX_SECONDS if purpose == "question" else MAX_CHUNK_SECONDS) if max_duration_seconds is None else max_duration_seconds
            limit = QUESTION_MAX_SECONDS if purpose == "question" else MAX_CHUNK_SECONDS
            if not _finite(maximum) or not 0 < maximum <= limit:
                raise ValueError("Invalid duration limit")
            profile = dict(self._profile_resolver(language))
            identity = _profile_identity(profile)
            if language not in profile.get("supported_languages", [language]):
                raise ValueError("Voice does not support this language")
            key = hashlib.sha256(json.dumps([identity, text, language, purpose, maximum], ensure_ascii=False).encode("utf-8")).hexdigest()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return self._terminal(request_id, "failed", "speech_request_unavailable")
        with self._changed:
            self._prune()
            if self._closed:
                return self._terminal(request_id, "failed", "service_closed")
            if self._identities.get(language) not in (None, identity):
                for old in self._jobs.values():
                    if old.language == language and old.identity != identity:
                        self._finish(old, "cancelled", error="voice_profile_changed")
                previous = self._workers.pop(language, None)
                if previous is not None:
                    self._retire_worker(previous)
            self._identities[language] = identity
            existing = self._keys.get(key)
            if existing in self._jobs and self._jobs[existing].result.state not in ("failed", "cancelled"):
                return existing
            pending = sum(job.result.state in ("queued", "preparing") for job in self._jobs.values())
            if pending >= self._max_pending or len(self._jobs) >= MAX_RECORDS:
                return self._terminal(request_id, "failed", "speech_queue_full")
            job = _Job(request_id, key, text, language, purpose, chunks, profile, identity,
                       float(maximum), self._clock(), SpeechResult(request_id, "queued"))
            self._jobs[request_id], self._keys[key] = job, request_id
            self._queues[language].append(request_id)
            if language not in self._threads:
                thread = threading.Thread(target=self._run, args=(language,), daemon=True, name="local-speech-" + language)
                self._threads[language] = thread
                thread.start()
            self._changed.notify_all()
        return request_id

    def _terminal(self, request_id, state, error):
        with self._changed:
            self._prune()
            # Disabled/invalid calls have no input text, audio or profile IO.
            self._jobs[request_id] = _Job(request_id, request_id, "", "", "", (), {}, "", 0.,
                self._clock(), SpeechResult(request_id, state, error=error))
            while len(self._jobs) > MAX_RECORDS:
                oldest = next(key for key, value in self._jobs.items()
                    if value.result.state not in ("queued", "preparing"))
                self._forget(self._jobs[oldest])
        return request_id

    def request_question(self, text, language="zh-CN", *, max_duration_seconds=QUESTION_MAX_SECONDS):
        return self.request(text, language, purpose="question", max_duration_seconds=max_duration_seconds)

    def _run(self, language):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._closed or self._queues[language])
                if self._closed:
                    return
                self._prune()
                job = self._jobs.get(self._queues[language].popleft())
                if job is None or job.result.state != "queued":
                    continue
                self._finish(job, "preparing")
            try:
                static = self._static_resolver(job.text, language, job.profile, job.maximum)
                if isinstance(static, dict) and static.get("status") == "ready" and isinstance(static.get("wav_bytes"), bytes):
                    audio = (static["wav_bytes"],)
                    source = "exact_text_cache"
                else:
                    with self._changed:
                        if job.result.state != "preparing" or self._closed:
                            continue
                        worker = self._workers.get(language)
                        if worker is None:
                            worker = self._worker_factory(language, job.profile)
                            self._workers[language] = worker
                    audio, source = [], "local_dynamic_ram"
                    deadline = time.monotonic() + self._worker_timeout
                    for chunk in job.chunks:
                        with self._lock:
                            if job.result.state != "preparing" or self._closed:
                                break
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise TimeoutError("Local synthesis deadline")
                        data = worker.synthesize(chunk, language, max_duration_seconds=job.maximum, timeout_seconds=remaining)
                        wav_duration(data, job.maximum)
                        audio.append(data)
                durations = tuple(wav_duration(data, job.maximum) for data in audio)
                if (not audio or len(audio) > MAX_CHUNKS or sum(durations) > MAX_TOTAL_SECONDS
                        or (job.purpose == "question" and len(audio) != 1)):
                    raise ValueError("Speech audio exceeds its request budget")
                current = self._current(job)
                with self._changed:
                    if job.result.state != "preparing" or self._closed:
                        continue
                    if not current:
                        self._finish(job, "cancelled", error="voice_profile_changed")
                        continue
                    self._finish(job, "ready", audio=audio, metadata={
                        "profile_id": job.profile["profile_id"], "profile_version": job.profile["profile_version"],
                        "reference_sha256": job.profile["reference_sha256"], "language": language,
                        "purpose": job.purpose, "durations_seconds": durations, "duration_seconds": sum(durations),
                        "audio_sha256": tuple(hashlib.sha256(data).hexdigest() for data in audio),
                        "audio_source": source, "preparation_seconds": round(max(0., self._clock() - job.created), 3),
                        "no_audio_saved": True, "api_calls": 0})
                    self._prune()
            except Exception as error:
                with self._changed:
                    if job.result.state == "preparing":
                        self._finish(job, "failed", error="speech_preparation_timeout" if isinstance(error, TimeoutError) else "speech_preparation_unavailable")
                    broken = self._workers.pop(language, None)
                if broken is not None:
                    broken.close()

    def poll(self, request_id):
        with self._changed:
            self._prune()
            job = self._jobs.get(request_id)
            if job is None:
                return SpeechResult(request_id, "unavailable", error="unknown_or_expired_request")
            if job.result.state == "ready" and not self._current(job):
                self._finish(job, "cancelled", error="voice_profile_changed")
            result = job.result
            return SpeechResult(result.request_id, result.state, result.audio_chunks, dict(result.metadata), result.error)

    def wait(self, request_id, timeout=180.):
        if not _finite(timeout) or not 0 <= timeout <= 300:
            raise ValueError("Wait deadline must be 0..300 seconds")
        deadline = time.monotonic() + timeout
        with self._changed:
            while True:
                result = self.poll(request_id)
                if result.state not in ("queued", "preparing") or time.monotonic() >= deadline:
                    return result
                self._changed.wait(min(.1, deadline - time.monotonic()))

    def resolve_question(self, text, language="zh-CN", *, max_duration_seconds=QUESTION_MAX_SECONDS):
        if not self.enabled or language not in LANGUAGES or not _finite(max_duration_seconds) or not 0 < max_duration_seconds <= QUESTION_MAX_SECONDS:
            return None
        with self._changed:
            self._prune()
            for job in reversed(tuple(self._jobs.values())):
                if (job.text == text and job.language == language and job.purpose == "question"
                        and job.result.state == "ready" and self._current(job)):
                    data = job.result.audio_chunks
                    if len(data) == 1 and wav_duration(data[0], QUESTION_MAX_SECONDS) <= max_duration_seconds:
                        return data[0]
        return None

    def resolve(self, text, language="zh-CN", *, enable=True, max_duration_seconds=QUESTION_MAX_SECONDS):
        """Adapter for existing question WAV resolvers; it never queues work."""
        if enable is not True or not self.enabled:
            return {"status": "disabled", "api_calls": 0}
        if not _finite(max_duration_seconds) or max_duration_seconds <= 0:
            return {"status": "unavailable", "reason": "invalid_duration_limit", "api_calls": 0}
        audio = self.resolve_question(text, language, max_duration_seconds=min(QUESTION_MAX_SECONDS, max_duration_seconds))
        if audio is None:
            return {"status": "unavailable", "reason": "dynamic_speech_not_ready", "api_calls": 0}
        with self._lock:
            selected = next((job for job in reversed(tuple(self._jobs.values()))
                if job.text == text and job.language == language and job.purpose == "question"
                and job.result.state == "ready" and job.result.audio_chunks == (audio,)), None)
            identity = {key: selected.profile[key] for key in ("profile_id", "profile_version", "reference_sha256")} if selected else {}
        return {"status": "ready", "wav_bytes": audio, "duration_seconds": wav_duration(audio, QUESTION_MAX_SECONDS),
                "audio_source": "local_dynamic_ram", "voice_audio_source": "dynamic_ram", "dynamic_speech": True,
                "no_audio_saved": True, "api_calls": 0, **identity}

    def speak(self, request_id, *, enable=False):
        if enable is not True or not self.enabled:
            return {"status": "disabled", "no_audio_saved": True, "api_calls": 0}
        result = self.poll(request_id)
        if result.state != "ready":
            return {"status": "unavailable", "reason": result.error or "dynamic_speech_not_ready", "api_calls": 0}
        return (self._player or play_wav_chunks)(result.audio_chunks, enable=True)

    def cancel(self, request_id):
        worker = None
        with self._changed:
            job = self._jobs.get(request_id)
            if job is not None:
                if job.result.state == "preparing":
                    worker = self._workers.pop(job.language, None)
                self._finish(job, "cancelled", error="request_cancelled")
        if worker is not None:
            worker.close()

    def close(self):
        with self._changed:
            self._closed = True
            workers = list(self._workers.values())
            self._workers.clear()
            for job in self._jobs.values():
                self._finish(job, "cancelled", error="service_closed")
            self._jobs.clear()
            self._keys.clear()
            for pending in self._queues.values():
                pending.clear()
            self._changed.notify_all()
        for worker in workers:
            worker.close()
        for thread in self._threads.values():
            if thread is not threading.current_thread():
                thread.join(timeout=1.)
        cleanup_deadline = time.monotonic() + 4.
        for thread in tuple(self._cleanup_threads):
            thread.join(timeout=max(0., cleanup_deadline - time.monotonic()))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _qwen_graph_paths(profile, language, device):
    graph_path = profile.get("qwen_graph_package_dir")
    english_enabled = profile.get("fast_english_qwen", False)
    english_model_path = profile.get("fast_english_qwen_model_path")
    if type(english_enabled) is not bool:
        raise ValueError("Fast English Qwen must be explicitly enabled with a boolean")
    if english_enabled and (language != "en-US" or device != "cuda" or
            not isinstance(graph_path, str) or not Path(graph_path).is_absolute() or
            not isinstance(english_model_path, str) or not Path(english_model_path).is_absolute()):
        raise ValueError("Fast English Qwen requires English CUDA speech and absolute graph and model paths")
    english_python = profile.get("fast_english_qwen_python_executable")
    if english_enabled and english_python is not None and (
            not isinstance(english_python, str) or not Path(english_python).is_absolute()):
        raise ValueError("Fast English Qwen interpreter must have an absolute path")
    if graph_path is not None and not english_enabled and (language != "zh-CN" or device != "cuda" or
            not isinstance(graph_path, str) or not Path(graph_path).is_absolute()):
        raise ValueError("Qwen graph package directory requires Mandarin CUDA speech and an absolute path")
    return (Path(graph_path) if graph_path is not None else None,
            Path(english_model_path) if english_enabled else None)


class _FastEnglishUnavailable(RuntimeError):
    def __init__(self, error_type):
        super().__init__("Fast local English graph unavailable")
        self.error_type = error_type if isinstance(error_type, str) and error_type.isidentifier() and len(error_type) <= 80 else "RuntimeError"


class JsonLineSpeechWorker:
    """Persistent owned child; bounded stdout and drained bounded stderr in RAM."""
    def __init__(self, language, profile, *, popen_factory=None):
        self.language, self.profile = language, dict(profile)
        self.device = self.profile.get("device", "cpu")
        if self.device not in ("cpu", "cuda") or (
                self.profile.get("torch_package_dir") is not None and self.device != "cuda"):
            raise ValueError("Invalid local speech device configuration")
        _qwen_graph_paths(self.profile, self.language, self.device)
        self.runtime_info = {}
        self._process, self._closed = None, False
        self._messages = queue.Queue(maxsize=2)
        self._stderr = deque(maxlen=8)
        self._popen = popen_factory or subprocess.Popen
        self._busy = False
        self._owned_aliases = set()
        self._reader_thread = None

    def _record_aliases(self, paths):
        if not isinstance(paths, list) or not 1 <= len(paths) <= 3:
            raise ValueError("Invalid owned runtime aliases")
        temporary = Path(tempfile.gettempdir()).resolve()
        for value in paths:
            if not isinstance(value, str) or len(value) > 4096:
                raise ValueError("Invalid owned runtime alias path")
            selected = Path(value).resolve()
            if (selected.parent != temporary or not selected.name.startswith(
                    ("fb_cosy3_british_", "fb_dynamic_cosy_config_", "fb_dynamic_cbright_model_"))):
                raise ValueError("Runtime alias is outside the owned temporary roots")
            self._owned_aliases.add(selected)
            if len(self._owned_aliases) > 3:
                self._owned_aliases.discard(selected)
                raise ValueError("Worker reported too many runtime aliases")

    def _read(self, stream):
        try:
            while not self._closed:
                line = stream.readline(MAX_IPC_BYTES + 1)
                if not line:
                    break
                if len(line) > MAX_IPC_BYTES or not line.endswith(b"\n"):
                    raise ValueError("Worker output exceeds protocol bound")
                value = json.loads(line)
                if isinstance(value, dict) and value.get("event") == "owned_aliases":
                    self._record_aliases(value.get("paths"))
                    continue
                self._messages.put_nowait(value)
        except Exception:
            pass
        try:
            self._messages.put_nowait({"event": "closed"})
        except queue.Full:
            pass

    def _drain(self, stream):
        while not self._closed:
            value = stream.read(1024)
            if not value:
                return
            self._stderr.append(value)  # never printed or persisted

    def _send(self, value):
        encoded = json.dumps(value, ensure_ascii=True, allow_nan=False).encode("utf-8") + b"\n"
        if len(encoded) > 65536:
            raise ValueError("Worker command exceeds bound")
        self._process.stdin.write(encoded)
        self._process.stdin.flush()

    def _receive(self, deadline):
        try:
            value = self._messages.get(timeout=max(.001, deadline - time.monotonic()))
        except queue.Empty:
            raise TimeoutError("Local speech worker timed out") from None
        if isinstance(value, dict) and value.get("event") == "error":
            if value.get("reason") == "local_synthesis_device_unavailable":
                raise RuntimeError("Requested local speech device is unavailable")
            if value.get("reason") == "local_fast_english_unavailable":
                raise _FastEnglishUnavailable(value.get("error_type"))
        if not isinstance(value, dict) or value.get("event") in ("closed", "error"):
            raise RuntimeError("Local speech worker is unavailable")
        return value

    def _start(self, deadline):
        if self._closed:
            raise RuntimeError("Worker closed")
        if self._process is not None:
            return
        temp_root = Path(os.environ.get("TEMP", tempfile.gettempdir()))
        default_env = "focusbuddy_monster_tts_20261208" if self.language == "zh-CN" else "focusbuddy_cosyvoice3_british_20261208"
        if self.profile.get("fast_english_qwen"):
            default_qwen = temp_root / "focusbuddy_monster_tts_20261208" / "Scripts/python.exe"
            python = Path(self.profile.get("fast_english_qwen_python_executable") or default_qwen)
        else:
            python = Path(self.profile.get("python_executable", temp_root / default_env / "Scripts/python.exe"))
        if not python.is_file():
            raise RuntimeError("Existing isolated local speech environment unavailable")
        environment = dict(os.environ)
        environment.update({name: "1" for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE")})
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if self.device == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        elif environment.get("CUDA_VISIBLE_DEVICES") == "":
            environment.pop("CUDA_VISIBLE_DEVICES")
        self._process = self._popen([str(python), "-X", "utf8", "-u", "-B", str(_PROJECT / "scripts/local_tts_worker.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(_PROJECT), env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._reader_thread = threading.Thread(target=self._read, args=(self._process.stdout,), daemon=True)
        self._reader_thread.start()
        threading.Thread(target=self._drain, args=(self._process.stderr,), daemon=True).start()
        self._send({"command": "initialize", "language": self.language, "profile": self.profile})
        ready = self._receive(deadline)
        if ready.get("event") != "ready":
            raise RuntimeError("Unexpected speech worker initialization")
        self._set_runtime_info(ready)

    def _set_runtime_info(self, runtime):
        if not isinstance(runtime, dict):
            raise ValueError("Invalid local speech runtime metadata")
        if self.device == "cuda" and (runtime.get("device") != "cuda" or runtime.get("model_device") != "cuda:0" or
                                      not runtime.get("cuda_version")):
            raise RuntimeError("Speech worker did not verify CUDA model placement")
        self.runtime_info = {key: runtime[key] for key in ("device", "model_device", "torch_version", "cuda_version",
                             "precision", "backend", "accelerator", "accelerator_error_type") if key in runtime}

    def prewarm(self, *, timeout_seconds=120.):
        """Prepare the selected local model before the first speech request."""
        if not _finite(timeout_seconds) or not 0 < timeout_seconds <= 180:
            raise ValueError("Invalid local speech warm-up deadline")
        try:
            self._start(time.monotonic() + timeout_seconds)
        except Exception:
            self.close()
            raise

    def synthesize(self, text, language, *, max_duration_seconds, timeout_seconds):
        if language != self.language:
            raise ValueError("Worker language differs")
        deadline, token = time.monotonic() + timeout_seconds, uuid4().hex
        self._busy = True
        try:
            self._start(deadline)
            self._send({"command": "synthesize", "request_id": token, "text": text, "maximum_seconds": max_duration_seconds})
            value = self._receive(deadline)
            if value.get("event") != "audio" or value.get("request_id") != token:
                raise ValueError("Mismatched speech worker response")
            audio = value.get("wav_base64")
            if not isinstance(audio, str) or len(audio) > MAX_IPC_BYTES:
                raise ValueError("Invalid speech worker audio")
            data = base64.b64decode(audio, validate=True)
            wav_duration(data, max_duration_seconds)
            if "runtime" in value:
                self._set_runtime_info(value["runtime"])
            return data
        except Exception:
            self.close()
            raise
        finally:
            self._busy = False

    def close(self):
        self._closed = True
        process, self._process = self._process, None
        if process is not None:
            if not self._busy and process.poll() is None:
                try:
                    process.stdin.write(b'{"command":"close"}\n')
                    process.stdin.flush()
                    process.stdin.close()
                    process.wait(timeout=2.)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2.)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.)
            for stream in (process.stdin, process.stdout, process.stderr):
                try:
                    stream.close()
                except (OSError, AttributeError):
                    pass
        if self._reader_thread is not None and self._reader_thread is not threading.current_thread():
            self._reader_thread.join(timeout=.5)
        for selected in tuple(self._owned_aliases):
            try:
                # Recheck containment immediately before recursive removal.
                resolved = selected.resolve()
                if resolved.parent == Path(tempfile.gettempdir()).resolve() and resolved.name.startswith(
                        ("fb_cosy3_british_", "fb_dynamic_cosy_config_", "fb_dynamic_cbright_model_")):
                    shutil.rmtree(resolved)
            except OSError:
                pass
        self._owned_aliases.clear()
        self._stderr.clear()
        while not self._messages.empty():
            try:
                self._messages.get_nowait()
            except queue.Empty:
                break


class FastEnglishSpeechWorker:
    """Use Qwen's isolated interpreter, then switch once to original Warm B."""

    def __init__(self, profile, *, popen_factory=None):
        if profile.get("fast_english_qwen") is not True:
            raise ValueError("Fast English must be explicitly enabled")
        self._popen = popen_factory
        self._worker = JsonLineSpeechWorker("en-US", profile, popen_factory=self._popen)
        self._native_profile = {key: value for key, value in profile.items()
                                if not key.startswith("fast_english_qwen") and key != "qwen_graph_package_dir"}
        self._native_profile["cuda_mixed_precision"] = False
        self._fallback_error = None
        self._closed = False
        self._lock = threading.Lock()

    @property
    def runtime_info(self):
        runtime = dict(self._worker.runtime_info)
        if self._fallback_error is not None:
            runtime["accelerator_error_type"] = self._fallback_error
        return runtime

    def _call(self, method, args, timeout_seconds, **options):
        if not _finite(timeout_seconds) or not 0 < timeout_seconds <= 180:
            raise ValueError("Invalid fast English speech deadline")
        deadline = time.monotonic() + timeout_seconds
        with self._lock:
            worker = self._worker
        try:
            return getattr(worker, method)(*args, timeout_seconds=timeout_seconds, **options)
        except Exception as error:
            with self._lock:
                if self._closed or self._fallback_error is not None:
                    raise
                worker.close()
                self._fallback_error = getattr(error, "error_type", type(error).__name__)
                self._worker = JsonLineSpeechWorker("en-US", self._native_profile, popen_factory=self._popen)
                worker = self._worker
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            return getattr(worker, method)(*args, timeout_seconds=remaining, **options)

    def prewarm(self, *, timeout_seconds=120.):
        return self._call("prewarm", (), timeout_seconds)

    def synthesize(self, text, language, *, max_duration_seconds, timeout_seconds):
        if language != "en-US":
            raise ValueError("Worker language differs")
        return self._call("synthesize", (text, language), timeout_seconds, max_duration_seconds=max_duration_seconds)

    def close(self):
        with self._lock:
            self._closed = True
            self._worker.close()


_RAM_PLAYER_SCRIPT = r'''
$ErrorActionPreference='Stop'
$player=$null;$stream=$null
try {
    $request=[Console]::In.ReadToEnd() | ConvertFrom-Json
    $bytes=[Convert]::FromBase64String([string]$request.audio_base64)
    $stream=[System.IO.MemoryStream]::new($bytes)
    $player=[System.Media.SoundPlayer]::new($stream)
    $player.Load();$player.PlaySync()
    [Console]::Out.Write('{"status":"completed"}')
} catch {[Console]::Out.Write('{"status":"unavailable"}')}
finally {
    if($null -ne $player){$player.Stop();$player.Dispose()}
    if($null -ne $stream){$stream.Dispose()}
}
'''


def play_wav_chunks(chunks, *, enable=False, runner=None):
    """Explicit RAM-only SoundPlayer; each chunk <=25s and total <=120s."""
    if enable is not True:
        return {"status": "disabled", "no_audio_saved": True, "api_calls": 0}
    try:
        if not isinstance(chunks, (tuple, list)) or not 1 <= len(chunks) <= MAX_CHUNKS:
            raise ValueError("Invalid speech chunks")
        durations = [wav_duration(data) for data in chunks]
        if sum(durations) > MAX_TOTAL_SECONDS:
            raise ValueError("Speech playback exceeds total bound")
        run = runner or subprocess.run
        for data, duration in zip(chunks, durations):
            response = run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _RAM_PLAYER_SCRIPT],
                input=json.dumps({"audio_base64": base64.b64encode(data).decode("ascii")}), encoding="utf-8",
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=duration + 2.,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if response.returncode != 0 or len(response.stdout) > 512 or json.loads(response.stdout).get("status") != "completed":
                raise ValueError("Speech playback unavailable")
        return {"status": "completed", "duration_seconds": sum(durations), "chunks_played": len(chunks),
                "no_audio_saved": True, "api_calls": 0}
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "no_audio_saved": True, "api_calls": 0}
    except (OSError, ValueError, TypeError, wave.Error, EOFError):
        return {"status": "unavailable", "reason": "bounded_playback_unavailable", "no_audio_saved": True, "api_calls": 0}
