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
from data_fusion.loopy_sensevoice import LoopySenseVoiceTranscriber, boost_quiet_pcm, detect_final_voice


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
        self.assertTrue(listener.decoding_reply)
        finish.set()
        result = self._result(listener)
        self.assertEqual((result["token"], result["capture_status"], result["transcription"]),
                         ("turn-1", "captured", decoded))
        self.assertFalse(listener.speech_in_progress)
        self.assertFalse(listener.decoding_reply)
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

    def test_pending_transcript_prevents_playback_until_polled(self):
        microphone = _MemoryMicrophone()
        decoded = {"status": "local_ai_transcribed", "text": "我还没说完", "speech_detected": True}
        listener = self._new(Mock(transcribe=Mock(return_value=decoded)), microphone)
        listener.arm("turn-1")
        listener.listen("turn-1")
        deadline = time.monotonic() + 1.
        while not listener._window.complete and time.monotonic() < deadline:
            time.sleep(.005)
        self.assertTrue(listener._window.complete)
        self.assertTrue(listener.speech_in_progress)
        self.assertEqual(listener.poll()["transcription"], decoded)
        self.assertFalse(listener.speech_in_progress)

    def test_quiet_onset_still_needs_voice_confirmation(self):
        soft = np.resize(np.array([60, -60], dtype=np.int16), (BLOCK_FRAMES, 1))
        quiet = np.zeros_like(soft)
        for is_voice in (True, False):
            with self.subTest(is_voice=is_voice):
                microphone, asr = _MemoryMicrophone(), Mock()
                microphone.blocks = iter([soft] * 10 + [quiet] * 30)

                def detector(pcm):
                    voiced = np.flatnonzero(np.abs(pcm) > .001)
                    return int(voiced[-1]) + 1 if voiced.size and is_voice else None

                listener = self._new(asr, microphone, speech_detector=detector)
                listener.arm("turn", start_wait_seconds=.25)
                listener.listen("turn")
                result = self._result(listener)
                self.assertEqual(result["capture_status"], "captured" if is_voice else "no_speech")
                if is_voice:
                    self.assertEqual(microphone.blocks_read, 10 + 25)
                    asr.transcribe.assert_called_once()
                else:
                    asr.transcribe.assert_not_called()
                    self.assertFalse(listener.speech_in_progress)

    def test_soft_ending_keeps_the_earlier_voice_context(self):
        microphone, asr = _MemoryMicrophone(), Mock()
        voice = np.resize(np.array([1700, -1700], dtype=np.int16), (BLOCK_FRAMES, 1))
        soft = np.resize(np.array([60, -60], dtype=np.int16), (BLOCK_FRAMES, 1))
        microphone.blocks = iter([voice] * 10 + [soft] * 40 + [np.zeros_like(voice)] * 60)

        def detector(pcm):
            # The quiet ending is only identifiable alongside the stronger onset.
            voiced = np.flatnonzero(np.abs(pcm) > .001)
            return int(voiced[-1]) + 1 if np.max(np.abs(pcm)) > .02 else None

        listener = self._new(asr, microphone, speech_detector=detector)
        listener.arm("turn")
        listener.listen("turn")
        self.assertEqual(self._result(listener)["capture_status"], "captured")
        pcm = np.frombuffer(asr.transcribe.call_args.args[0], dtype="<i2", offset=44)
        self.assertGreater(np.std(pcm[45 * BLOCK_FRAMES:50 * BLOCK_FRAMES]), 30.)
        self.assertEqual(microphone.blocks_read, 50 + 42)

    def test_old_voice_outside_onset_history_cannot_open_a_turn(self):
        microphone, asr = _MemoryMicrophone(), Mock()
        block = np.resize(np.array([1100, -1100], dtype=np.int16), (BLOCK_FRAMES, 1))
        microphone.blocks = iter([block] * 65)
        listener = self._new(asr, microphone, speech_detector=lambda pcm:
            BLOCK_FRAMES if len(pcm) >= SAMPLE_RATE // 2 else None)
        listener.arm("turn", start_wait_seconds=.25)
        listener.listen("turn")
        self.assertEqual(self._result(listener)["capture_status"], "no_speech")
        asr.transcribe.assert_not_called()

    def test_quiet_gain_is_uniform_bounded_and_leaves_normal_audio_unchanged(self):
        weak = np.array([0., -.001, .002], dtype=np.float32)
        np.testing.assert_allclose(boost_quiet_pcm(weak), weak * 8.)
        np.testing.assert_allclose(boost_quiet_pcm(weak * 10.), weak * 40.)
        for pcm in (np.zeros_like(weak), weak * 100.):
            self.assertIs(boost_quiet_pcm(pcm), pcm)

    def test_short_word_retry_uses_same_alignment_for_vad_and_decoder(self):
        samples = np.resize(np.array([60, -60], dtype=np.int16), SAMPLE_RATE // 4)
        spans = Mock(side_effect=[[], [{"start": 256, "end": 256 + len(samples)}]])
        recognizer = Mock()
        stream = recognizer.create_stream.return_value
        stream.result.lang, stream.result.text, stream.result.event = "<|zh|>", "好的", "<|Speech|>"
        transcriber = LoopySenseVoiceTranscriber(None, None, recognizer=recognizer, speech_spans=spans)
        result = transcriber.transcribe(_wav_pcm(samples))
        self.assertEqual((result["text"], result["detected_language"]), ("好的", "zh-CN"))
        self.assertEqual(spans.call_count, 2)
        np.testing.assert_array_equal(spans.call_args.args[0][:256], 0.)
        np.testing.assert_array_equal(stream.accept_waveform.call_args.args[1], spans.call_args_list[0].args[0])
        recognizer.decode_stream.assert_called_once()

    def test_final_voice_retry_stays_bounded_and_does_not_bypass_vad(self):
        for pcm, calls in ((np.zeros(4000), 1), (np.ones(4000), 2), (np.ones(12 * SAMPLE_RATE), 1)):
            detector = Mock(return_value=None)
            self.assertIsNone(detect_final_voice(detector, pcm)[0])
            self.assertEqual(detector.call_count, calls)

    def test_natural_pause_then_soft_continuation_is_a_single_reply(self):
        microphone = _MemoryMicrophone()
        voice = np.resize(np.array([1700, -1700], dtype=np.int16), (BLOCK_FRAMES, 1))
        quiet = np.zeros_like(voice)
        # The second phrase is quieter than the energy onset threshold.
        soft = np.resize(np.array([60, -60], dtype=np.int16), (BLOCK_FRAMES, 1))
        microphone.blocks = iter([voice] * 45 + [quiet] * 30 + [soft] * 20 + [quiet] * 65)

        def detector(pcm):
            voiced = np.flatnonzero(np.abs(pcm) > .001)
            return int(voiced[-1]) + 1 if voiced.size else None

        asr = Mock()
        listener = self._new(asr, microphone, speech_detector=detector)
        listener.arm("turn-1")
        listener.listen("turn-1")
        result = self._result(listener)
        self.assertEqual(result["capture_status"], "captured")
        self.assertLessEqual(result["speech_ended_at"], result["captured_at"])
        self.assertLessEqual(result["captured_at"], result["decoded_at"])
        asr.transcribe.assert_called_once()
        pcm = np.frombuffer(asr.transcribe.call_args.args[0], dtype="<i2", offset=44)
        self.assertGreater(np.std(pcm[80 * BLOCK_FRAMES:90 * BLOCK_FRAMES]), 30.)
        self.assertEqual(microphone.blocks_read, 95 + 42)

    def test_focus_reply_keeps_short_yes_and_explanation_after_900ms_pause(self):
        microphone = _MemoryMicrophone()
        yes = np.resize(np.array([1200, -1200], dtype=np.int16), (BLOCK_FRAMES, 1))
        explanation = np.resize(np.array([700, -700], dtype=np.int16), (BLOCK_FRAMES, 1))
        key = np.zeros_like(yes)
        key[0] = 11000
        microphone.blocks = iter([yes] * 10 + [key] * 45 + [explanation] * 50 + [key] * 90)

        def detector(pcm):
            voiced = np.flatnonzero((np.abs(pcm) > .015) & (np.abs(pcm) < .08))
            return int(voiced[-1]) + 1 if voiced.size else None

        asr = Mock()
        listener = self._new(asr, microphone, speech_detector=detector)
        listener.arm("relation", focus_reply=True)
        listener.listen("relation")
        result = self._result(listener)
        self.assertEqual(result["capture_status"], "captured")
        self.assertLessEqual(result["speech_ended_at"], result["captured_at"])
        asr.transcribe.assert_called_once()
        pcm = np.frombuffer(asr.transcribe.call_args.args[0], dtype="<i2", offset=44)
        self.assertGreater(np.std(pcm[:10 * BLOCK_FRAMES]), 700.)
        self.assertGreater(np.std(pcm[60 * BLOCK_FRAMES:100 * BLOCK_FRAMES]), 300.)
        self.assertEqual(microphone.blocks_read, 105 + 70)
        # The 1.4-second listening grace is not added to the ASR audio.
        self.assertEqual(len(pcm), 105 * BLOCK_FRAMES + round(.15 * SAMPLE_RATE))

    def test_focus_reply_holds_playback_during_pause_without_changing_speech_timestamp(self):
        microphone = _MemoryMicrophone()
        checked, release = Event(), Event()

        def capture(config, *, prepared_source, **_options):
            self.assertEqual(config["silence_after_seconds"], 1.4)
            for _ in range(8):
                prepared_source.read(.1)
            checked.set()
            release.wait(1.)
            return {"status": "no_speech"}

        listener = self._new(Mock(), microphone, capture=capture, speech_detector=lambda pcm: len(pcm))
        self.addCleanup(release.set)
        listener.arm("relation", focus_reply=True)
        listener.listen("relation")
        self.assertTrue(checked.wait(1.))
        ended = listener._window.last_activity
        with patch("data_fusion.loopy_reply_capture.time.monotonic", return_value=ended + 1.2):
            self.assertTrue(listener.speech_in_progress)
        with patch("data_fusion.loopy_reply_capture.time.monotonic", return_value=ended + 1.5):
            self.assertFalse(listener.speech_in_progress)
        self.assertEqual(ended, listener._window.last_activity)
        release.set()

    def test_late_syllable_can_be_verified_after_a_short_first_word(self):
        from data_fusion.loopy_reply_capture import _GatedSource
        for resumed in (True, False):
            with self.subTest(resumed=resumed):
                activity, grace = Mock(), Mock()
                # 200 ms word, 380 ms quiet, then another sound. Only VAD
                # may accept the second word, here 140 ms past the endpoint.
                def detector(pcm):
                    if resumed and len(pcm) >= 42 * BLOCK_FRAMES:
                        return len(pcm)
                    return 10 * BLOCK_FRAMES if len(pcm) >= 10 * BLOCK_FRAMES else None

                gated = _GatedSource(None, lambda: True, activity, detector, on_grace=grace)
                block = np.resize(np.array([.03, -.03], dtype=np.float32), BLOCK_FRAMES)
                stop_at = None
                for i in range(48):
                    gated._observe(block if i < 10 or i >= 29 else np.zeros_like(block))
                    end = gated.capture_boundary()
                    if end and (i + 1) * BLOCK_FRAMES - end >= 25 * BLOCK_FRAMES:
                        stop_at = i + 1
                        break
                grace.assert_called_once_with(.16)
                if resumed:
                    self.assertIsNone(stop_at)
                    self.assertGreater(activity.call_count, 1)
                else:
                    self.assertEqual(stop_at, 43)
                    self.assertEqual(activity.call_count, 1)
                    self.assertEqual(end, 10 * BLOCK_FRAMES)

    def test_typing_after_short_reply_does_not_hold_the_turn(self):
        microphone = _MemoryMicrophone()
        voice = np.resize(np.array([1200, -1200], dtype=np.int16), (BLOCK_FRAMES, 1))
        key = np.zeros_like(voice)
        key[0] = 11000
        microphone.blocks = iter([voice] * 10 + [key] * 60)

        def detector(pcm):
            voiced = np.flatnonzero((np.abs(pcm) > .02) & (np.abs(pcm) < .08))
            return int(voiced[-1]) + 1 if voiced.size else None

        listener = self._new(Mock(), microphone, speech_detector=detector)
        listener.arm("turn-1")
        listener.listen("turn-1")
        self.assertEqual(self._result(listener)["capture_status"], "captured")
        self.assertEqual(microphone.blocks_read, 10 + 25)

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
        self.assertFalse(listener.decoding_reply)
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
