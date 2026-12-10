from __future__ import annotations

import io
from threading import Event, Lock, current_thread
import time
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from data_collection.Camera.voice_audio_capture import BLOCK_FRAMES, SAMPLE_RATE
from data_fusion.loopy_reply_capture import PCReplyCapture, _audio_apartment, suppress_mic_noise


def _wav_pcm(samples):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return output.getvalue()


class _MemoryMicrophone:
    def __init__(self):
        self.entered, self.opened, self.exited = Event(), Event(), Event()
        self.paused = False
        self.blocks_read = 0
        self.opened_by = None
        voiced = np.tile(np.array([1100, -1100], dtype=np.int16), BLOCK_FRAMES // 2).reshape(-1, 1)
        quiet = np.zeros((BLOCK_FRAMES, 1), dtype=np.int16)
        self.blocks = iter([voiced] * 10 + [quiet] * 28)

    def pause_capture(self):
        self.paused = True

    def resume_capture(self):
        if not self.paused:
            raise AssertionError("Must gate input before enabling it")
        self.opened_by = current_thread()
        self.opened.set()

    def __enter__(self):
        if not self.paused:
            raise AssertionError("Stream must open with PCM gated")
        self.entered.set()
        return self

    def __exit__(self, *_errors):
        self.exited.set()

    def read(self, timeout):
        if not self.opened.is_set():
            raise AssertionError("PCM captured before the reply window opened")
        self.blocks_read += 1
        return next(self.blocks, None)


class PCReplyCaptureTests(unittest.TestCase):
    def _new(self, transcriber, microphone, *, lock=None, capture=None, speech_detector=None):
        capture = PCReplyCapture(transcriber, microphone_lock=Lock() if lock is None else lock,
            source_factory=Mock(side_effect=microphone) if callable(microphone) else Mock(return_value=microphone),
            capture=capture, speech_detector=speech_detector)
        self.addCleanup(capture.close)
        return capture

    def _result(self, listener):
        deadline = time.monotonic() + 1.
        while time.monotonic() < deadline:
            result = listener.poll()
            if result is not None:
                return result
            time.sleep(.005)
        self.fail("The reply worker did not deliver a result")

    def test_one_window_starts_after_matching_ack_and_preserves_first_block(self):
        microphone, shared = _MemoryMicrophone(), Lock()
        decoding, finish = Event(), Event()
        decoded = {"status": "local_ai_transcribed", "text": "开始专注", "detected_language": "zh-CN"}

        def transcribe(wav_bytes, *, language):
            self.assertEqual(language, "auto")
            self.assertTrue(shared.acquire(blocking=False))
            shared.release()
            with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
                self.assertEqual((wav.getframerate(), wav.getnchannels(), wav.getsampwidth()), (SAMPLE_RATE, 1, 2))
                # The first accepted PCM block came from actual immediate voice.
                first = np.frombuffer(wav.readframes(2), dtype="<i2")
                self.assertGreater(first[0], 900)
                self.assertLess(first[1], -900)
            decoding.set()
            if not finish.wait(1.):
                self.fail("Test did not release the transcriber")
            return decoded

        asr = Mock(transcribe=Mock(side_effect=transcribe))
        def last_voice(pcm):
            voiced = np.flatnonzero(np.abs(pcm) > .02)
            return int(voiced[-1]) + 1 if voiced.size else None

        listener = self._new(asr, microphone, lock=shared, speech_detector=last_voice)
        self.addCleanup(finish.set)
        self.assertTrue(listener.arm("turn-1"))
        self.assertTrue(microphone.entered.wait(1.))
        self.assertFalse(listener.listen("stale"))
        self.assertFalse(listener.listen("turn-1", remaining_seconds=0.))
        self.assertFalse(microphone.opened.is_set())
        self.assertEqual(microphone.blocks_read, 0)
        self.assertIsNone(listener.poll())
        # The board's confirmed-open event reaches listen() after this prepared
        # source is available. Opening in the calling thread eliminates the
        # extra scheduling delay before the first authorized input samples.
        until = time.monotonic() + 1.
        while listener._window.prepared_source is None and time.monotonic() < until:
            time.sleep(.005)
        self.assertIs(listener._window.prepared_source, microphone)
        self.assertTrue(listener.listen("turn-1", remaining_seconds=6.))
        self.assertTrue(microphone.opened.is_set())
        self.assertIs(microphone.opened_by, current_thread())
        self.assertFalse(listener.listen("turn-1"))
        self.assertTrue(decoding.wait(1.))
        self.assertTrue(listener.speech_in_progress)
        finish.set()
        result = self._result(listener)
        self.assertEqual((result["token"], result["capture_status"], result["transcription"]),
                         ("turn-1", "captured", decoded))
        self.assertFalse(listener.speech_in_progress)
        self.assertNotIn("wav_bytes", result)
        self.assertFalse(listener.arm("turn-1"))
        self.assertIsNone(listener.poll())
        asr.transcribe.assert_called_once()

    def test_prepared_gate_error_returns_to_host_without_escaping_listen(self):
        class GateFailure(_MemoryMicrophone):
            def resume_capture(self):
                raise OSError("private details", -42)

        microphone = GateFailure()
        asr = Mock()
        listener = self._new(asr, microphone)
        listener.arm("turn-1")
        self.assertTrue(microphone.entered.wait(1.))
        self.assertTrue(listener.listen("turn-1"))
        result = self._result(listener)
        self.assertEqual((result["capture_status"], result["failure_stage"], result["numeric_error_code"]),
                         ("capture_error", "resume_capture", -42))
        self.assertTrue(microphone.exited.is_set())
        self.assertNotIn("private details", str(result))
        asr.transcribe.assert_not_called()

    def test_loud_non_speech_does_not_trigger_transcript_or_hold_playback(self):
        microphone, asr = _MemoryMicrophone(), Mock()
        detector = Mock(return_value=None)
        listener = self._new(asr, microphone, speech_detector=detector)
        self.assertTrue(listener.arm("turn-1", start_wait_seconds=.15))
        self.assertTrue(listener.listen("turn-1"))
        outcome = self._result(listener)
        self.assertEqual(outcome["capture_status"], "no_speech")
        self.assertGreater(detector.call_count, 1)
        self.assertFalse(listener.speech_in_progress)
        asr.transcribe.assert_not_called()

    def test_fan_noise_after_speech_does_not_extend_the_endpoint(self):
        microphone = _MemoryMicrophone()
        fan = np.resize(np.array([280, -280], dtype=np.int16), (BLOCK_FRAMES, 1))
        voice = np.resize(np.array([1700, -1700], dtype=np.int16), (BLOCK_FRAMES, 1))
        microphone.blocks = iter([voice + fan] * 10 + [fan] * 90)

        def last_voice(pcm):
            voiced = np.flatnonzero(np.abs(pcm) > .03)
            return int(voiced[-1]) + 1 if voiced.size else None

        listener = self._new(Mock(), microphone, speech_detector=last_voice)
        listener.arm("turn-1")
        listener.listen("turn-1")
        self.assertEqual(self._result(listener)["capture_status"], "captured")
        self.assertLess(microphone.blocks_read, 42)

    def test_noise_filter_preserves_speech_band_and_removes_rumble(self):
        seconds = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        speech = np.sin(2. * np.pi * 280. * seconds)
        hum = np.sin(2. * np.pi * 25. * seconds)
        fan = np.sin(2. * np.pi * 960. * seconds)
        recording = _wav_pcm(3000 * speech * (seconds < .6) + 1000 * hum + 600 * fan)
        cleaned = suppress_mic_noise(recording, quiet_tail_seconds=.15)
        self.assertEqual(cleaned[:44], recording[:44])
        self.assertEqual(len(cleaned), len(recording))
        original = np.frombuffer(recording, dtype="<i2", offset=44)
        filtered = np.frombuffer(cleaned, dtype="<i2", offset=44)
        interval = (seconds >= .1) & (seconds < .5)

        def ratio(tone):
            return abs(np.dot(filtered[interval], tone[interval]) / np.dot(original[interval], tone[interval]))

        self.assertLess(ratio(hum), .3)
        self.assertLess(ratio(fan), .8)
        self.assertGreater(ratio(speech), .95)

    def test_noise_filter_requires_a_canonical_clip_and_bounded_quiet_tail(self):
        with self.assertRaises(ValueError):
            suppress_mic_noise(b"not pcm")
        with self.assertRaisesRegex(ValueError, "confirmed quiet"):
            suppress_mic_noise(_wav_pcm(np.zeros(SAMPLE_RATE // 10)), quiet_tail_seconds=1.)

    def test_confirmed_activity_expires_if_input_frames_stop(self):
        microphone, asr = _MemoryMicrophone(), Mock()
        checked, release = Event(), Event()

        def capture(_config, *, prepared_source, **_options):
            for _ in range(8):
                prepared_source.read(.1)
            checked.set()
            release.wait(1.)
            return {"status": "no_speech"}

        listener = self._new(asr, microphone, capture=capture, speech_detector=lambda pcm: len(pcm))
        self.addCleanup(release.set)
        listener.arm("turn-1")
        listener.listen("turn-1")
        self.assertTrue(checked.wait(1.))
        self.assertTrue(listener.speech_in_progress)
        ended = listener._window.last_activity
        with patch("data_fusion.loopy_reply_capture.time.monotonic", return_value=ended + .8):
            self.assertFalse(listener.speech_in_progress)
        listener.disarm()
        self.assertFalse(listener.speech_in_progress)
        release.set()
        asr.transcribe.assert_not_called()

    def test_capture_timeout_does_not_transcribe_or_reset_board_deadline(self):
        microphone = _MemoryMicrophone()
        captured = Mock(return_value={"status": "no_speech"})
        asr = Mock()
        listener = self._new(asr, microphone, capture=captured)
        self.assertTrue(listener.arm("turn-1"))
        self.assertTrue(microphone.entered.wait(1.))
        self.assertTrue(listener.listen("turn-1", remaining_seconds=.25))
        result = self._result(listener)
        self.assertEqual(result["capture_status"], "no_speech")
        self.assertIsNone(result["transcription"])
        self.assertTrue(microphone.exited.is_set())
        self.assertGreater(captured.call_args.args[0]["start_wait_seconds"], 0.)
        self.assertLessEqual(captured.call_args.args[0]["start_wait_seconds"], .25)
        self.assertEqual(captured.call_args.kwargs["precalibrated_noise"], 0.)
        asr.transcribe.assert_not_called()

    def test_disarm_never_opens_prepared_microphone(self):
        microphone, shared = _MemoryMicrophone(), Lock()
        asr = Mock()
        listener = self._new(asr, microphone, lock=shared)
        self.assertTrue(listener.arm("turn-1"))
        self.assertTrue(microphone.entered.wait(1.))
        listener.disarm()
        self.assertTrue(microphone.exited.wait(1.))
        self.assertTrue(shared.acquire(timeout=.5))
        shared.release()
        self.assertFalse(listener.listen("turn-1"))
        self.assertFalse(microphone.opened.is_set())
        self.assertIsNone(listener.poll())
        asr.transcribe.assert_not_called()

    def test_failed_stream_start_releases_microphone_and_reports_safe_diagnostics(self):
        class StreamStartFailure(_MemoryMicrophone):
            failure_stage = "stream_start"

            def __enter__(self):
                raise OSError("private driver details", -9999)

        microphone, shared = StreamStartFailure(), Lock()
        asr = Mock()
        listener = self._new(asr, microphone, lock=shared)
        self.assertTrue(listener.arm("turn-1"))
        result = self._result(listener)
        self.assertEqual(result["capture_status"], "capture_error")
        self.assertEqual(result["failure_stage"], "stream_start")
        self.assertEqual(result["numeric_error_code"], -9999)
        self.assertEqual(result["error_type"], "OSError")
        self.assertNotIn("private driver", str(result))
        self.assertTrue(microphone.exited.is_set())
        self.assertTrue(shared.acquire(timeout=.5))
        shared.release()
        asr.transcribe.assert_not_called()

    def test_windows_apartment_balances_only_successful_com_initialization(self):
        ole = Mock()
        with patch("data_fusion.loopy_reply_capture.sys.platform", "win32"), \
                patch("ctypes.WinDLL", return_value=ole, create=True):
            ole.CoInitializeEx.return_value = 1
            with _audio_apartment():
                ole.CoInitializeEx.assert_called_once_with(None, 0)
                ole.CoUninitialize.assert_not_called()
            ole.CoUninitialize.assert_called_once_with()

            ole.reset_mock()
            ole.CoInitializeEx.return_value = -2147417850
            with _audio_apartment():
                pass
            ole.CoUninitialize.assert_not_called()

    def test_truncated_reply_cannot_be_adopted(self):
        microphone = _MemoryMicrophone()
        capture = Mock(return_value={"status": "captured", "wav_bytes": b"partial", "quality": {
            "stop_reason": "max_audio_duration"}})
        asr = Mock()
        listener = self._new(asr, microphone, capture=capture)
        self.assertTrue(listener.arm("turn-1"))
        self.assertTrue(listener.listen("turn-1"))
        outcome = self._result(listener)
        self.assertEqual(outcome["capture_status"], "truncated")
        self.assertIsNone(outcome["transcription"])
        asr.transcribe.assert_not_called()

    def test_superseded_transcript_cannot_be_published_for_new_window(self):
        first, second = _MemoryMicrophone(), _MemoryMicrophone()
        sources = iter((first, second))
        old_started, finish_old = Event(), Event()

        def decode(_wav, *, language):
            old_started.set()
            if not finish_old.wait(1.):
                self.fail("Test did not release previous ASR")
            return {"status": "local_ai_transcribed", "text": "stale"}

        wave_bytes = _wav_pcm(np.zeros(SAMPLE_RATE // 10))
        capture = Mock(side_effect=[{"status": "captured", "wav_bytes": wave_bytes, "quality": {
            "stop_reason": "ending_silence"}}, {"status": "no_speech"}])
        listener = self._new(Mock(transcribe=Mock(side_effect=decode)), lambda **_options: next(sources), capture=capture)
        self.addCleanup(finish_old.set)
        listener.arm("old")
        listener.listen("old")
        self.assertTrue(old_started.wait(1.))
        listener.arm("new")
        self.assertFalse(listener.speech_in_progress)
        self.assertIsNone(listener.poll())
        finish_old.set()
        self.assertTrue(second.entered.wait(1.))
        self.assertTrue(listener.listen("new"))
        result = self._result(listener)
        self.assertEqual((result["token"], result["capture_status"], result["transcription"]), ("new", "no_speech", None))


if __name__ == "__main__":
    unittest.main()
