"""Capture one intentional Loopy reply on the shared computer microphone."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import math
import sys
from threading import Condition, Thread
import time

import numpy as np

from data_collection.Camera.voice_audio_capture import (
    BLOCK_FRAMES, SAMPLE_RATE, _SoundDeviceFrames, _capture_inline,
)
from data_collection.Camera.voice_local_transcription import MAX_LOCAL_AUDIO_SECONDS, _canonical_duration
from data_fusion.loopy_sensevoice import boost_quiet_pcm, detect_final_voice


_PREPARE_LIMIT = 25.
_MAX_AUDIO = MAX_LOCAL_AUDIO_SECONDS
_END_SILENCE = .5
_FOCUS_END_SILENCE = 1.4
_PHRASE_SPAN = round(.52 * SAMPLE_RATE)
_PHRASE_PADDING = round(.34 * SAMPLE_RATE)
# Leave room for the recorder's 550 ms pre-roll, final silence and one block.
_PADDING_CUTOFF = round((_MAX_AUDIO - .55 - _END_SILENCE) * SAMPLE_RATE) - BLOCK_FRAMES
_ENERGY_THRESHOLD = .003
# Energy only schedules the neural detector. Keep the stricter threshold
# for capture without a detector, where energy alone can open the gate.
_VAD_ENERGY_THRESHOLD = .001
# Silero starts fresh on each call. Give it enough history to follow weak
# syllables but only accept a new onset within the recorder's pre-roll.
_VAD_WINDOW_SAMPLES = round(1.28 * SAMPLE_RATE)
_VAD_ONSET_SAMPLES = round(.4 * SAMPLE_RATE)
_VAD_MIN_SAMPLES = round(.128 * SAMPLE_RATE)
_VAD_STEP_SAMPLES = round(.08 * SAMPLE_RATE)
_RESUME_GRACE = 2 * _VAD_STEP_SAMPLES


@contextmanager
def _audio_apartment():
    if sys.platform != "win32":
        yield
        return

    import ctypes

    ole = ctypes.WinDLL("ole32")
    ole.CoInitializeEx.argtypes = (ctypes.c_void_p, ctypes.c_ulong)
    ole.CoInitializeEx.restype = ctypes.c_long
    ole.CoUninitialize.argtypes = ()
    ole.CoUninitialize.restype = None
    result = ole.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    if result == -2147417850:  # RPC_E_CHANGED_MODE means COM is already present in another mode.
        yield
        return
    if result not in (0, 1):
        raise OSError(result, "Microphone worker COM initialization failed")
    try:
        yield
    finally:
        ole.CoUninitialize()


@dataclass
class _ReplyWindow:
    token: object
    armed_at: float
    start_wait: float
    focus_reply: bool = False
    onset_deadline: float | None = None
    complete: bool = False
    prepared_source: object | None = None
    gate_open: bool = False
    gate_error: dict | None = None
    last_activity: float | None = None
    endpoint_padding: float = 0.
    decoding: bool = False

    @property
    def end_silence(self):
        return _FOCUS_END_SILENCE if self.focus_reply else _END_SILENCE


def _capture_error(error, stage):
    code = next((arg for arg in error.args if type(arg) is int and -2**31 <= arg < 2**31), None)
    return {"status": "capture_error", "error_type": type(error).__name__,
            "failure_stage": stage, "numeric_error_code": code}


def _open_reply_gate(window):
    """Make the first authorized ADC sample available before returning."""
    if window.prepared_source is None or window.gate_open or window.gate_error is not None:
        return
    try:
        # The host or capture worker may own this call. Set up COM on the
        # calling thread before reading the PortAudio stream clock.
        with _audio_apartment():
            window.prepared_source.resume_capture()
    except Exception as error:
        window.gate_error = _capture_error(error, "resume_capture")
    else:
        window.gate_open = True


def configured_pc_reply_vad():
    """Load the existing local Silero ONNX voice detector for reply gating."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions(min_speech_duration_ms=100, min_silence_duration_ms=112, speech_pad_ms=0)

    def last_speech_end(pcm):
        spans = get_speech_timestamps(boost_quiet_pcm(pcm), options, sampling_rate=SAMPLE_RATE)
        return int(spans[-1]["end"]) if spans else None

    last_speech_end(np.zeros(_VAD_WINDOW_SAMPLES, dtype=np.float32))
    return last_speech_end


def _voice_end(detector, pcm):
    end = detector(pcm)
    return end if type(end) is int and 0 < end <= len(pcm) else None


def suppress_mic_noise(wav_bytes, *, quiet_tail_seconds=0.):
    """Remove rumble and bounded stationary noise from a canonical 16 kHz WAV."""
    _canonical_duration(wav_bytes)
    if (type(quiet_tail_seconds) not in (int, float) or not math.isfinite(quiet_tail_seconds) or
            not 0. <= quiet_tail_seconds <= .25):
        raise ValueError("Noise estimation requires at most a quarter second of confirmed quiet")
    samples = np.frombuffer(wav_bytes, dtype="<i2", offset=44).astype(np.float32)
    size, hop = 512, 256
    padded = np.pad(samples, (hop, hop + (-len(samples)) % hop))
    frames = np.lib.stride_tricks.sliding_window_view(padded, size)[::hop]
    window = np.sqrt(np.hanning(size))
    spectra = np.fft.rfft(frames * window, axis=1)
    frequencies = np.fft.rfftfreq(size, 1. / SAMPLE_RATE)
    rumble_gain = np.clip((frequencies - 35.) / 45., 0., 1.)
    starts = np.arange(len(frames)) * hop - hop
    quiet = (starts >= len(samples) - quiet_tail_seconds * SAMPLE_RATE) & (starts + size <= len(samples))
    if np.count_nonzero(quiet) >= 3:
        magnitude = np.abs(spectra)
        noise_floor = np.median(magnitude[quiet], axis=0)
        spectra *= np.maximum(.55, 1. - .9 * noise_floor / np.maximum(magnitude, 1e-8))
    filtered = np.fft.irfft(spectra * rumble_gain, n=size, axis=1) * window
    restored = np.zeros(len(padded))
    weight = np.zeros(len(padded))
    window_weight = np.square(window)
    for index, frame in enumerate(filtered):
        offset = index * hop
        restored[offset:offset + size] += frame
        weight[offset:offset + size] += window_weight
    selected = slice(hop, hop + len(samples))
    pcm = np.rint(restored[selected] / weight[selected]).clip(-32768, 32767).astype("<i2")
    return wav_bytes[:44] + pcm.tobytes()


class _GatedSource:
    """Keep cancellable PCM capture and report recent Silero-confirmed voice."""

    def __init__(self, source, current, on_activity, speech_detector=None, *, focus_reply=False, on_grace=None):
        self._source, self._current, self._on_activity = source, current, on_activity
        self._speech_detector = speech_detector
        self._focus_reply = focus_reply
        self._on_grace = on_grace
        self._grace_end = 0
        self._pcm = np.empty(0, dtype=np.float32)
        self._samples_seen = self._last_check = self._last_voice_end = 0
        self._first_voice_end = None
        self._padding = 0
        self._last_energy = -_VAD_WINDOW_SAMPLES

    def __getattr__(self, attribute):
        return getattr(self._source, attribute)

    def capture_boundary(self):
        # Retain weak trailing syllables and leave time for the next onset
        # check during a phrase. Only real VAD detections update last_activity.
        elapsed = self._samples_seen - self._last_voice_end
        limit = round(_END_SILENCE * SAMPLE_RATE)
        if elapsed < limit:
            return self._last_voice_end
        # A short first word can be followed by a pause and a new onset
        # just before the deadline. Give Silero at most two more checks.
        # Never open a turn or move the speech timestamp on energy alone.
        if (self._last_voice_end and not self._focus_reply and not self._padding
                and self._speech_detector is not None and elapsed < limit + _RESUME_GRACE):
            if not self._grace_end and self._late_onset(elapsed, limit):
                self._grace_end = self._last_voice_end + limit + _RESUME_GRACE
                if self._on_grace:
                    self._on_grace(_RESUME_GRACE / SAMPLE_RATE)
            if self._samples_seen < self._grace_end:
                return self._last_voice_end + _RESUME_GRACE
        return self._last_voice_end + self._padding

    def _late_onset(self, elapsed, limit):
        # Use the same interval on every check, so background noise cannot
        # renew the grace. Reject isolated taps and steady fan noise.
        tail = self._pcm[-elapsed:][:limit]
        if len(tail) < limit:
            return False
        baseline = float(np.std(tail[limit // 5:limit // 2]))
        blocks = tail[-4 * BLOCK_FRAMES:].reshape(4, BLOCK_FRAMES)
        active = blocks.std(axis=1) > max(_VAD_ENERGY_THRESHOLD, 3. * baseline)
        return np.count_nonzero(active) >= 3

    def read(self, timeout):
        if not self._current():
            raise InterruptedError("Loopy reply window ended")
        block = self._source.read(timeout)
        if self._speech_detector is not None and isinstance(block, np.ndarray) and block.size:
            self._observe(block.reshape(-1).astype(np.float32) / 32768.)
        return block

    def _observe(self, pcm):
        self._samples_seen += len(pcm)
        self._pcm = np.concatenate((self._pcm, pcm))[-_VAD_WINDOW_SAMPLES:]
        if float(np.std(pcm)) >= _VAD_ENERGY_THRESHOLD:
            self._last_energy = self._samples_seen
        if (len(self._pcm) < _VAD_MIN_SAMPLES or self._samples_seen - self._last_check < _VAD_STEP_SAMPLES or
                (not self._last_voice_end and self._samples_seen - self._last_energy >= _VAD_ONSET_SAMPLES)):
            return
        self._last_check = self._samples_seen
        try:
            end = _voice_end(self._speech_detector, self._pcm)
        except Exception:
            # A failed optional decision must not hold playback based on noise.
            self._speech_detector = None
            return
        if end is None:
            return
        age_samples = len(self._pcm) - end
        if not self._last_voice_end and age_samples >= _VAD_ONSET_SAMPLES:
            return
        voice_end = self._samples_seen - age_samples
        if voice_end > self._last_voice_end:
            self._last_voice_end = voice_end
            self._grace_end = 0
            if self._first_voice_end is None:
                self._first_voice_end = voice_end
            span = voice_end - self._first_voice_end
            # A focus question already allows a longer pause, including
            # after a single-word opening such as "yes, ... because ...".
            if not self._focus_reply and span >= _PHRASE_SPAN:
                self._padding = min(_PHRASE_PADDING, max(0, _PADDING_CUTOFF - span))
            self._on_activity(age_samples / SAMPLE_RATE, self._padding / SAMPLE_RATE)


class PCReplyCapture:
    """One armed reply window, returning one terminal result via ``poll``.

    Arm before the acknowledgement plays to prepare the shared microphone.
    The caller authorizes the matching listening token after playback. PCM is
    discarded until then and remains in RAM. A captured clip goes through the
    same bilingual local transcriber as a recording from Loopy's own mic.
    """

    def __init__(self, transcriber, *, microphone_lock, device=None, source_factory=None, capture=None,
                 speech_detector=None):
        if speech_detector is not None and not callable(speech_detector):
            raise TypeError("The local human-voice detector must be callable")
        self._transcriber = transcriber
        self._speech_detector = speech_detector
        self._microphone_lock = microphone_lock
        self._device = device
        self._source_factory = _SoundDeviceFrames if source_factory is None else source_factory
        self._capture = _capture_inline if capture is None else capture
        self._condition = Condition()
        self._window = None
        self._pending = None
        self._worker = None
        self._closed = False

    def arm(self, token, *, start_wait_seconds=10., focus_reply=False):
        if type(focus_reply) is not bool:
            raise ValueError("focus_reply must be a boolean")
        if (token is None or type(start_wait_seconds) not in (int, float) or
                not math.isfinite(start_wait_seconds) or not 0 < start_wait_seconds <= 10.):
            raise ValueError("A reply needs a token and at most ten seconds to speak")
        with self._condition:
            if self._closed or (self._window and self._window.token == token):
                return False
            self._window = _ReplyWindow(token, time.monotonic(), start_wait_seconds, focus_reply=focus_reply)
            self._pending = None
            if self._worker is None:
                self._worker = Thread(target=self._run, name="loopy-pc-reply", daemon=True)
                self._worker.start()
            self._condition.notify_all()
            return True

    def listen(self, token, *, remaining_seconds=None):
        if remaining_seconds is not None and (type(remaining_seconds) not in (int, float) or
                not math.isfinite(remaining_seconds) or remaining_seconds <= 0):
            return False
        with self._condition:
            window = self._window
            if (self._closed or window is None or window.token != token or window.complete or
                    window.onset_deadline is not None or time.monotonic() >= window.armed_at + _PREPARE_LIMIT):
                return False
            wait = window.start_wait if remaining_seconds is None else min(window.start_wait, remaining_seconds)
            window.onset_deadline = time.monotonic() + wait
            _open_reply_gate(window)
            self._condition.notify_all()
            return True

    @property
    def speech_in_progress(self):
        """Keep playback clear of recent locally confirmed human speech."""
        with self._condition:
            if self._pending is not None:
                decoded = self._pending.get("transcription") or {}
                return bool(decoded.get("speech_detected") or
                            (decoded.get("status") == "local_ai_transcribed" and decoded.get("text")))
            window = self._window
            return bool(window and not window.complete and (window.decoding or
                (window.last_activity is not None and
                 time.monotonic() - window.last_activity <
                 window.end_silence + window.endpoint_padding + BLOCK_FRAMES / SAMPLE_RATE)))

    @property
    def decoding_reply(self):
        """Complete, VAD-verified utterance awaiting local transcription."""
        with self._condition:
            return bool(self._window and self._window.decoding)

    def poll(self):
        with self._condition:
            result, self._pending = self._pending, None
            return result

    def disarm(self):
        with self._condition:
            self._window = self._pending = None
            self._condition.notify_all()

    def close(self):
        with self._condition:
            self._closed = True
            self._window = self._pending = None
            self._condition.notify_all()
        if self._worker is not None:
            self._worker.join(timeout=.25)

    def _current(self, window):
        with self._condition:
            return self._window is window and not self._closed

    def _mark_activity(self, window, age_seconds, padding_seconds):
        with self._condition:
            if self._window is window:
                window.last_activity = time.monotonic() - age_seconds
                window.endpoint_padding = padding_seconds

    def _hold_endpoint(self, window, padding_seconds):
        with self._condition:
            if self._window is window and window.last_activity is not None:
                window.endpoint_padding = padding_seconds

    def _record(self, window):
        """Prepare under the shared mic lock; release it before recognition."""
        while self._current(window):
            deadline = window.onset_deadline or window.armed_at + _PREPARE_LIMIT
            remaining = deadline - time.monotonic()
            if remaining <= 0.:
                return {"status": "timeout"}
            if self._microphone_lock.acquire(timeout=min(remaining, .1)):
                break
        else:
            return {"status": "cancelled"}
        stage = "com_initialize"
        source = None
        try:
            if not self._current(window):
                return {"status": "cancelled"}
            with _audio_apartment(), ExitStack() as stream:
                stage = "recorder_construct"
                source = self._source_factory(sample_rate=SAMPLE_RATE, block_frames=BLOCK_FRAMES, device=self._device)
                source.pause_capture()
                stage = "stream_open"
                # Register close before opening: WASAPI may allocate a stream
                # and then fail to start it. Release it before unloading COM.
                stream.push(source)
                source.__enter__()
                stage = "wait_for_reply_gate"
                with self._condition:
                    window.prepared_source = source
                    try:
                        self._condition.wait_for(lambda: window.onset_deadline is not None or not self._current(window),
                            timeout=max(0., window.armed_at + _PREPARE_LIMIT - time.monotonic()))
                        if not self._current(window):
                            return {"status": "cancelled"}
                        if window.onset_deadline is None:
                            return {"status": "timeout"}
                        remaining = window.onset_deadline - time.monotonic()
                        if remaining <= 0.:
                            return {"status": "no_speech"}
                        _open_reply_gate(window)
                        if window.gate_error is not None:
                            return window.gate_error
                    finally:
                        window.prepared_source = None
                gated = _GatedSource(source, lambda: self._current(window),
                    lambda age, padding: self._mark_activity(window, age, padding), self._speech_detector,
                    focus_reply=window.focus_reply, on_grace=lambda seconds: self._hold_endpoint(window, seconds))
                options = dict(max_seconds=_MAX_AUDIO, start_wait_seconds=remaining,
                    silence_after_seconds=window.end_silence,
                    energy_threshold=_VAD_ENERGY_THRESHOLD if self._speech_detector is not None else _ENERGY_THRESHOLD,
                    ready_tone=False, device=self._device, local_only=True)
                # Start with a low threshold, then let normal VAD adapt during
                # quiet input. Calibrating after opening would clip early words.
                stage = "capture"
                return self._capture(options, prepared_source=gated, precalibrated_noise=0.,
                    last_speech_frame=gated.capture_boundary if self._speech_detector is not None else None)
        except Exception as error:
            if stage == "stream_open" and source is not None:
                stage = getattr(source, "failure_stage", stage)
            return _capture_error(error, stage)
        finally:
            self._microphone_lock.release()

    def _process(self, window):
        sample = self._record(window)
        captured_at = time.monotonic()
        speech_ended_at = window.last_activity
        status, transcription = sample["status"], None
        quality = sample.get("quality") or {}
        if status == "captured" and self._current(window):
            wav = None
            if quality.get("stop_reason") != "ending_silence":
                status = "truncated"
            else:
                try:
                    # The recorder leaves 150 ms of quiet after the padded endpoint.
                    wav = suppress_mic_noise(sample["wav_bytes"], quiet_tail_seconds=.15)
                except Exception as error:
                    sample = _capture_error(error, "noise_filter")
                    status = sample["status"]
            if status == "captured" and self._speech_detector is not None:
                try:
                    pcm = np.frombuffer(wav, dtype="<i2", offset=44).astype(np.float32) / 32768.
                    end, _ = detect_final_voice(lambda audio: _voice_end(self._speech_detector, audio), pcm)
                    if end is None:
                        status = "no_speech"
                except Exception as error:
                    sample = _capture_error(error, "local_voice_activity")
                    status = sample["status"]
            if status == "captured" and self._current(window):
                with self._condition:
                    window.decoding = self._speech_detector is not None
                try:
                    transcription = self._transcriber.transcribe(wav, language="auto")
                except Exception as error:
                    transcription = {"status": "unavailable", "error_code": type(error).__name__}
                finally:
                    with self._condition:
                        window.decoding = False
                        window.last_activity = None
        return {"token": window.token, "capture_status": status, "transcription": transcription,
            "speech_ended_at": speech_ended_at, "captured_at": captured_at, "decoded_at": time.monotonic(),
            "error_type": sample.get("error_type") or quality.get("error_type"),
            "failure_stage": sample.get("failure_stage") or quality.get("failure_stage"),
            "numeric_error_code": sample.get("numeric_error_code", quality.get("numeric_error_code"))}

    def _run(self):
        previous = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or
                    (self._window is not None and self._window is not previous))
                if self._closed:
                    return
                previous = self._window
            result = self._process(previous)
            with self._condition:
                if self._window is previous and not self._closed:
                    previous.complete = True
                    self._pending = result
