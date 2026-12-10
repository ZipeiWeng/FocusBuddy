"""Local, playback-bound listening for interruptions to Loopy's daily replies."""

from __future__ import annotations

from difflib import SequenceMatcher
import math
import re
from threading import Event, Lock, Thread
import time
import unicodedata

import numpy as np

from data_collection.Camera.voice_audio_capture import _SoundDeviceFrames, capture_bounded
from .loopy_reply_capture import _audio_apartment, suppress_mic_noise
from .loopy_voice import is_conversation_end


_TOKEN = re.compile(r"[\u3400-\u9fff]|[a-z0-9]+")
_SHORT_INTERRUPTIONS = {
    ("wait",), ("stop",), ("no",), ("wait", "a", "second"), ("hold", "on"),
    ("等", "等"), ("停", "一", "下"), ("不", "是"), ("等", "一", "下"), ("等", "一", "等"),
}
_QUOTATION_MARKS = "\"'‘’“”「」『』《》"
_COMMON_FALSE_SEGMENTS = {("thank", "you"), ("thanks", "for", "watching"), ("谢", "谢", "观", "看")}


def _tokens(text):
    return tuple(_TOKEN.findall(unicodedata.normalize("NFKC", text).casefold()))


def interruption_text(decoded, reply_text):
    """Require a clear utterance distinguishable from the current reply."""
    if decoded.get("status") != "local_ai_transcribed" or decoded.get("speech_detected") is not True:
        return None
    language = decoded.get("detected_language")
    quality = decoded.get("quality") or {}
    logprob, silence = quality.get("min_avg_logprob"), quality.get("max_no_speech_prob")
    vad_seconds = quality.get("vad_duration_seconds")
    if (language not in ("en-US", "zh-CN") or type(logprob) not in (float, int) or
            type(silence) not in (float, int) or type(vad_seconds) not in (float, int) or
            not -.65 <= logprob <= 0 or not 0 <= silence <= .3 or not .18 <= vad_seconds <= 4.5):
        return None
    text = decoded.get("text", "").strip()
    if not 1 <= len(text.encode("utf-8")) <= 383:
        return None
    candidate, reply = _tokens(text), _tokens(reply_text)
    if not candidate or not reply or candidate in _COMMON_FALSE_SEGMENTS:
        return None
    # Replayed speech is often transcribed from the middle of a sentence.
    length = len(candidate)
    if any(candidate == reply[i:i + length] for i in range(len(reply))):
        return None
    # Even an approximate contiguous match can be the board's speaker at a
    # distance. A near-exact match is unsuitable as a new conversational turn.
    if length >= 3:
        matcher = SequenceMatcher(None, candidate, reply, autojunk=False)
        block = matcher.find_longest_match()
        if block.size / length >= .75 or matcher.ratio() >= .8:
            return None
    command = unicodedata.normalize("NFKC", text)
    unquoted = command.strip(_QUOTATION_MARKS + " ,.:!?;，。！？，：；、")
    if is_conversation_end(command):
        # Apostrophes inside contractions such as "I wasn't talking to you"
        # belong to the command. The intent matcher rejects quoted commands.
        return text if logprob >= -.45 else None
    if is_conversation_end(unquoted):
        return None
    if candidate in _SHORT_INTERRUPTIONS:
        return text if logprob >= -.45 else None
    novel = sum(part not in reply for part in candidate)
    minimum = 3 if language == "en-US" else 4
    return text if length >= minimum and novel >= 2 else None


def _pcm(wav):
    if (not isinstance(wav, bytes) or not 46 <= len(wav) <= 384044 or len(wav) % 2 or
            wav[:4] != b"RIFF" or wav[8:16] != b"WAVEfmt " or wav[24:28] != b"\x80\x3e\x00\x00" or
            wav[36:40] != b"data"):
        return None
    samples = np.frombuffer(wav, dtype="<i2", offset=44).astype(np.float32)
    # Average blocks before comparing the 4 kHz reference. Absolute gain and
    # placement vary between the board's speaker and the computer's microphone.
    size = (len(samples) // 4) * 4
    return samples[:size].reshape(-1, 4).mean(axis=1)


def _is_clean_replay(wav, reference):
    """Reject positive waveform matches. Unmatched audio still needs ASR."""
    captured = _pcm(wav)
    window = 1000
    if captured is None or reference is None or min(len(captured), len(reference)) < 2 * window:
        return False
    count = min(6, len(captured) // window)
    starts = np.linspace(0, len(captured) - window, count).astype(int)
    fft_size = 1 << (len(reference) + window - 1).bit_length()
    signal = np.fft.rfft(reference, fft_size)
    power = np.r_[0., np.cumsum(reference ** 2, dtype=np.float64)]
    rms = np.sqrt(np.maximum(power[window:] - power[:-window], 1.))
    matches = []
    for start in starts:
        part = captured[start:start + window]
        norm = float(np.linalg.norm(part))
        if norm < 250:
            continue
        scores = np.fft.irfft(signal * np.fft.rfft(part[::-1], fft_size), fft_size)
        aligned = scores[window - 1:len(reference)]
        matches.append(float(np.max(np.abs(aligned / (rms * norm)))))
    return len(matches) >= 2 and sum(match >= .74 for match in matches) / len(matches) >= .8


def capture_local_pc(keep_listening, **options):
    """Release the live mic promptly when the host changes voice mode."""
    class _InterruptibleFrames(_SoundDeviceFrames):
        def read(self, timeout):
            if not keep_listening():
                raise InterruptedError("The computer microphone changed voice modes")
            return super().read(timeout)

    with _audio_apartment():
        return capture_bounded(**options, recorder=_InterruptibleFrames)


class PCBargeInListener:
    """Use one bounded laptop mic clip while a known board reply is playing.

    Capture and recognition run locally in a worker. The host owns the active
    playback token and must stop the speaker only for a current detection.
    """

    def __init__(self, transcriber, *, device=None, capture=None, microphone_lock=None):
        self._transcriber = transcriber
        self._capture = capture
        self._device = device
        self._microphone_lock = microphone_lock if microphone_lock is not None else Lock()
        self._lock = Lock()
        self._armed = Event()
        self._finished = Event()
        self._context = None
        self._pending = None
        self._tail_until = None
        self._worker = None

    def start(self):
        if self._worker is None and not self._finished.is_set():
            self._worker = Thread(target=self._run, name="loopy-pc-barge-in", daemon=True)
            self._worker.start()

    def arm(self, token, reply_text, reply_wav=None):
        if token is None or not isinstance(reply_text, str) or not reply_text.strip():
            self.disarm()
            return
        with self._lock:
            if self._finished.is_set() or (self._context is not None and self._context[0] == token):
                return
            self._context = (token, reply_text, _pcm(reply_wav))
            self._pending = None
            self._tail_until = None
            self._armed.set()

    def playback_finished(self):
        """Release the mic now, but let an already captured exit finish decoding."""
        with self._lock:
            self._armed.clear()
            if self._context is not None and self._tail_until is None:
                self._tail_until = time.monotonic() + 1.5

    def disarm(self):
        with self._lock:
            self._context = None
            self._pending = None
            self._tail_until = None
            self._armed.clear()

    def poll(self):
        with self._lock:
            pending, self._pending = self._pending, None
            if pending is None or time.monotonic() - pending["decoded_at"] >= 3:
                return None
            if self._tail_until is not None:
                if time.monotonic() > self._tail_until or not is_conversation_end(pending["text"]):
                    return None
                return dict(pending, after_playback=True)
            return pending

    def close(self):
        self._finished.set()
        self.disarm()
        self._armed.set()
        if self._worker is not None:
            self._worker.join(timeout=.2)

    def _current(self, context):
        with self._lock:
            return context is self._context and not self._finished.is_set()

    def _run(self):
        while not self._finished.is_set():
            if not self._armed.wait(.2):
                continue
            with self._lock:
                context = self._context
            if context is None or not self._microphone_lock.acquire(timeout=.15):
                continue
            try:
                if not self._armed.is_set() or not self._current(context):
                    continue
                # Bound the first listening clip so a long interruption may
                # stop playback before the user reaches the end of a sentence.
                options = dict(enable=True, max_seconds=2.4, start_wait_seconds=1.8,
                               silence_after_seconds=.36, energy_threshold=.015, ready_tone=False,
                               device=self._device, local_only=True)
                if self._capture is None:
                    sample = capture_local_pc(lambda: self._armed.is_set() and self._current(context), **options)
                else:
                    sample = self._capture(**options)
            except (OSError, ValueError, TypeError):
                self._finished.wait(.3)
                continue
            finally:
                self._microphone_lock.release()
            captured_at = time.monotonic()
            if not self._current(context):
                continue
            if sample.get("status") != "captured":
                self._finished.wait(.12)
                continue
            token, reply, reference = context
            stop_reason = (sample.get("quality") or {}).get("stop_reason")
            try:
                wav = sample["wav_bytes"]
                if _is_clean_replay(wav, reference):
                    continue
                if _pcm(wav) is not None:
                    quiet_tail = .15 if stop_reason == "ending_silence" else 0.
                    wav = suppress_mic_noise(wav, quiet_tail_seconds=quiet_tail)
                decoded = self._transcriber.transcribe_interruption(wav)
                text = interruption_text(decoded, reply)
            except (ValueError, TypeError, OSError, KeyError):
                continue
            if text is None:
                continue
            latency = decoded.get("latency_ms")
            with self._lock:
                if context is self._context and not self._finished.is_set():
                    self._pending = {
                        "token": token, "text": text, "language": decoded["detected_language"],
                        "latency_ms": round(latency) if type(latency) in (float, int) and math.isfinite(latency) else None,
                        "might_continue": stop_reason == "max_audio_duration",
                        "captured_at": captured_at, "decoded_at": time.monotonic(),
                    }
                    self._armed.clear()
