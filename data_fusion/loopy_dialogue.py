"""Optional text-only daily chat and existing local voice output."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from io import BytesIO
import audioop
import time
import wave

from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker


CHAT_MODEL = "gpt-6-luna"
_INPUT_COST = Decimal("0.10") / 1_000_000
_OUTPUT_COST = Decimal("0.50") / 1_000_000
_MAX_OUTPUT = 96
_MAX_INPUT = 2048
_VOICE_PROFILES = {"en-US": "cosyvoice-native", "zh-CN": "c-bright"}
_TURN_TEXT_LIMIT = 300


@dataclass(frozen=True)
class ChatSpeech:
    text: str
    audio: bytes
    timing_ms: dict


class ChatTurnBuffer:
    """Keep unfinished user speech until its corresponding reply is played."""

    def __init__(self, quiet_seconds=2.0):
        self.quiet_seconds = quiet_seconds
        self.revision = 0
        self.clear()

    def clear(self):
        self.revision += 1
        self.text = ''
        self.language = None
        self.speech_ended = None
        self.waiting_for_transcript = False
        self.ready_at = 0.
        self.submitted = None

    def begin_speech(self):
        self.revision += 1
        self.waiting_for_transcript = True
        self.speech_ended = None

    def end_speech(self, now):
        self.speech_ended = now

    def finish_input(self, now, *, keep_speech_end=False):
        self.waiting_for_transcript = False
        self.ready_at = (self.speech_ended if self.speech_ended is not None else now) + self.quiet_seconds
        if not keep_speech_end:
            self.speech_ended = None

    def append(self, text, language, now):
        self.revision += 1
        self.text = ' '.join((self.text, text.strip())).lstrip()[-_TURN_TEXT_LIMIT:]
        self.language = language
        self.finish_input(now)

    def take_ready(self, now, *, prepare_seconds=0.):
        prepare_at = self.ready_at - min(prepare_seconds, self.quiet_seconds)
        if not self.text or self.waiting_for_transcript or now < prepare_at or self.submitted == self.revision:
            return None
        self.submitted = self.revision
        return self.revision, self.text, self.language

    def committed(self, revision):
        if revision == self.revision:
            self.clear()


def robot_wav(audio):
    """Repack local PCM speech to the device's canonical WAV format."""
    with wave.open(BytesIO(audio), "rb") as source:
        channels, width, rate = source.getnchannels(), source.getsampwidth(), source.getframerate()
        if channels not in (1, 2) or width not in (1, 2, 3, 4) or not 8000 <= rate <= 96000:
            raise ValueError("unsupported_local_voice_format")
        samples = source.readframes(min(source.getnframes(), rate * 12))
    if width == 1:
        samples = audioop.bias(samples, 1, -128)
    if channels == 2:
        samples = audioop.tomono(samples, width, .5, .5)
    pcm = audioop.lin2lin(samples, width, 2)
    pcm, _ = audioop.ratecv(pcm, 2, 1, rate, 16000, None)
    buffer = BytesIO()
    with wave.open(buffer, "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(pcm)
    return buffer.getvalue()


class DailyDialogue:
    def __init__(self, *, language, transport=None, max_usd="0", voice_factory=None, keep_bilingual_voices=False):
        self.language = language
        self.transport = transport
        self.voice_factory = voice_factory
        self.worker = None
        self.worker_language = None
        self._bilingual_requested = bool(keep_bilingual_voices)
        self._keep_bilingual_voices = self._bilingual_requested
        self._workers = {}
        self._verified_languages = set()
        self._audio_cache = OrderedDict()
        try:
            self.max_usd = Decimal(max_usd)
        except InvalidOperation as exc:
            raise ValueError("invalid daily chat budget") from exc
        if not self.max_usd.is_finite() or self.max_usd < 0:
            raise ValueError("invalid daily chat budget")
        self.reserved = Decimal(0)
        self.calls = 0
        self.history = []
        self.last_timing_ms = {}
        self.last_render_voice = {}
        self.last_text_source = None

    def response(self, utterance, language=None, *, remember=True):
        zh = (language or self.language) == "zh-CN"
        local = "我在呢。你想聊点什么？" if zh else "I'm here. What shall we chat about?"
        if self.transport is None:
            self.last_text_source = 'local'
            return local
        reserve = _MAX_INPUT * _INPUT_COST + _MAX_OUTPUT * _OUTPUT_COST
        if self.reserved + reserve > self.max_usd:
            self.last_text_source = 'budget_exhausted'
            return "今天的云端聊天额度用完啦。" if zh else "I've reached my chat budget for now."
        messages = [*self.history[-4:], {"role": "user", "content": utterance[:_TURN_TEXT_LIMIT]}]
        wire = {"model": CHAT_MODEL, "store": False, "max_output_tokens": _MAX_OUTPUT,
                "instructions": ("You are Loopy, a warm little desk robot. Answer the question immediately, "
                                 "in one short, complete sentence. Omit greetings, filler, and repeated questions. "
                                 + ("Aim for 10–14 Chinese characters. " if zh else "Aim for 7–10 English words. ")
                                 + "If the user explicitly asks for explanation or detail, use up to two short sentences. "
                                 "If asked what Loopy does, users can say Loopy, then ask a question, start focus mode, or set a timer. "
                                 "Do not claim an action was carried out just because you discussed it. Reply in "
                                 + ("Mandarin Chinese." if zh else "British English.")),
                "input": messages, "reasoning": {"effort": "none"}}
        self.reserved += reserve
        self.calls += 1
        try:
            result = self.transport(wire)
            usage = result.get("usage", {})
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
            if type(input_tokens) is int and type(output_tokens) is int and min(input_tokens, output_tokens) >= 0:
                actual = input_tokens * _INPUT_COST + output_tokens * _OUTPUT_COST
                self.reserved += actual - reserve
            text = next((content.get("text", "").strip() for item in result.get("output", ())
                         for content in item.get("content", ()) if content.get("type") == "output_text"), "")
        except Exception:
            text = ""
        if not text:
            self.last_text_source = 'unavailable'
            return "我刚刚没接上。我们等一下再聊吧。" if zh else "I didn't quite connect. Let's try again in a moment."
        self.last_text_source = 'cloud'
        answer = text[:70 if zh else 160]
        if remember:
            self.remember_turn(utterance, answer)
        return answer

    def remember_turn(self, utterance, answer):
        self.history = [*self.history[-2:], {"role": "user", "content": utterance[:_TURN_TEXT_LIMIT]},
                        {"role": "assistant", "content": answer}]

    def remember_opening(self, opening):
        self.history = [*self.history[-3:], {"role": "assistant", "content": opening}]

    def prepare(self, language):
        if language not in _VOICE_PROFILES:
            raise ValueError("unsupported local speech language")
        if language in self._workers:
            self.worker, self.worker_language = self._workers[language], language
            return
        if not self._keep_bilingual_voices:
            self._close_workers()
        try:
            worker = self._load_worker(language)
        except (RuntimeError, OSError):
            if not self._workers:
                raise
            self._keep_bilingual_voices = False
            self._close_workers()
            worker = self._load_worker(language)
        self._workers[language] = worker
        self.worker, self.worker_language = worker, language

    def prepare_voices(self, preferred_language):
        """Warm the selected voice, optionally retaining the other language too."""
        self.prepare(preferred_language)
        status = {preferred_language: 'ready'}
        if self._keep_bilingual_voices:
            other = next(language for language in _VOICE_PROFILES if language != preferred_language)
            try:
                if other not in self._workers:
                    self._workers[other] = self._load_worker(other)
                status[other] = 'ready'
            except (RuntimeError, OSError):
                self._keep_bilingual_voices = False
                status[other] = 'single_worker_fallback'
        return status

    def voice_runtime_info(self):
        return {language: dict(getattr(worker, 'runtime_info', {}))
                for language, worker in self._workers.items()}

    def _load_worker(self, language):
        worker = self.voice_factory(language)
        try:
            if hasattr(type(worker), "prewarm"):
                worker.prewarm()
            else:
                greeting = '你好呀。' if language == 'zh-CN' else 'Hello there.'
                greeting_wav = worker.synthesize(greeting, language, max_duration_seconds=8., timeout_seconds=180.)
                self._remember_audio(language, greeting, greeting_wav)
        except Exception:
            self._verified_languages.discard(language)
            worker.close()
            raise
        self._verified_languages.add(language)
        return worker

    def _remember_audio(self, language, text, wav):
        key = (language, text)
        self._audio_cache[key] = robot_wav(wav)
        self._audio_cache.move_to_end(key)
        if len(self._audio_cache) > 4:
            self._audio_cache.popitem(last=False)
        return self._audio_cache[key]

    def generate_turn(self, utterance, language=None, *, cancelled=None, remember=False, progress=None):
        language = language or self.language
        started = time.monotonic()
        if cancelled is not None and cancelled.is_set():
            return None
        if language not in self._verified_languages and (not self._bilingual_requested or not self._workers):
            self.prepare(language)
        if cancelled is not None and cancelled.is_set():
            return None
        text_started = time.monotonic()
        text = self.response(utterance, language, remember=remember)
        if cancelled is not None and cancelled.is_set():
            return None
        speech_started = time.monotonic()
        if progress:
            progress({'language': language, 'characters': len(text),
                      'text_source': self.last_text_source,
                      'text_response_ms': round((speech_started - text_started) * 1000)})
        audio = self.speak(text, language)
        if cancelled is not None and cancelled.is_set():
            return None
        return ChatSpeech(text, audio, {
            "voice_prepare_ms": round((text_started - started) * 1000),
            "text_response_ms": round((speech_started - text_started) * 1000),
            "speech_render_ms": round((time.monotonic() - speech_started) * 1000),
        })

    def audio(self, utterance, language=None):
        turn = self.generate_turn(utterance, language, remember=True)
        self.last_timing_ms = turn.timing_ms
        return turn.audio

    def cached_audio(self, text, language=None):
        language = language or self.language
        key = (language, text)
        if key in self._audio_cache:
            self._audio_cache.move_to_end(key)
            return self._audio_cache[key]
        cached = CachedVoiceSpeaker(profile_id=_VOICE_PROFILES[language]).resolve(text, language)
        if cached.get('status') == 'ready':
            return self._remember_audio(language, text, cached['wav_bytes'])
        return None

    def speak(self, text, language=None):
        """Return board-formatted local audio without requesting cloud chat."""
        language = language or self.language
        try:
            cached = self.cached_audio(text, language)
            if cached is not None:
                self.last_render_voice = {'backend': 'approved_cache', 'profile': _VOICE_PROFILES[language]}
                return cached
            self.prepare(language)
            cached = self.cached_audio(text, language)
            if cached is not None:
                self.last_render_voice = {'backend': 'approved_cache', 'profile': _VOICE_PROFILES[language]}
                return cached
            try:
                wav = self.worker.synthesize(text, language, max_duration_seconds=11.5, timeout_seconds=180.)
            except RuntimeError:
                if len(self._workers) < 2:
                    raise
                self._keep_bilingual_voices = False
                self._close_workers()
                self.prepare(language)
                wav = self.worker.synthesize(text, language, max_duration_seconds=11.5, timeout_seconds=180.)
            self.last_render_voice = {'backend': 'approved_model', 'profile': _VOICE_PROFILES[language]}
            return self._remember_audio(language, text, wav)
        except Exception:
            self._verified_languages.discard(language)
            worker = self._workers.pop(language, None)
            if worker is not None:
                if self.worker is worker:
                    self.worker, self.worker_language = None, None
                worker.close()
            raise

    def _close_workers(self):
        workers, self._workers = self._workers, {}
        self.worker, self.worker_language = None, None
        for worker in workers.values():
            worker.close()

    def close(self):
        self._close_workers()
        self._verified_languages.clear()
        self._audio_cache.clear()
