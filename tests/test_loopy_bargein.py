from contextlib import contextmanager
from io import BytesIO
from threading import Event, Lock
import time
import unittest
from unittest.mock import Mock, patch
import wave

import numpy as np

from data_fusion.loopy_bargein import (
    PCBargeInListener, _is_clean_replay, _pcm, capture_local_pc, interruption_text,
)


def heard(text, language="en-US", **quality):
    return {"status": "local_ai_transcribed", "speech_detected": True, "detected_language": language,
            "text": text, "quality": {"min_avg_logprob": -.35, "max_no_speech_prob": .02,
                                      "vad_duration_seconds": .7, **quality}}


def wav(samples):
    out = BytesIO()
    with wave.open(out, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


class LoopyBargeInTest(unittest.TestCase):
    def test_only_novel_clearly_spoken_interruptions_become_followups(self):
        reply = "Try reading the report, then take a short break."
        self.assertIsNone(interruption_text(heard("Then take a short break."), reply))
        self.assertIsNone(interruption_text(heard("Then take a shorter break."), reply))
        self.assertIsNone(interruption_text(heard("Short break"), reply))
        self.assertEqual(interruption_text(heard("Wait, I need to finish the slides."), reply),
                         "Wait, I need to finish the slides.")
        self.assertIsNone(interruption_text(heard("先写报告", "zh-CN"), "先写报告再休息。"))
        self.assertEqual(interruption_text(heard("等等，我要准备答辩", "zh-CN"), reply), "等等，我要准备答辩")

    def test_room_noise_and_uncertain_or_unclear_words_are_ignored(self):
        reply = "Have a quick rest."
        self.assertIsNone(interruption_text({"status": "unheard"}, reply))
        self.assertIsNone(interruption_text({**heard("I want to say something"), "speech_detected": False}, reply))
        self.assertIsNone(interruption_text(heard("I want to say something", vad_duration_seconds=.1), reply))
        self.assertIsNone(interruption_text(heard("I want to say something", max_no_speech_prob=.8), reply))
        self.assertIsNone(interruption_text(heard("wait", min_avg_logprob=-.5), reply))
        self.assertIsNone(interruption_text(heard("Thank you"), reply))
        self.assertEqual(interruption_text(heard("wait"), reply), "wait")

    def test_standalone_goodbyes_need_reliable_speech_and_must_not_match_the_reply(self):
        cases = (
            ("en-US", "Bye!", "I'll be here if you need me.", "Bye, see you later."),
            ("en-US", "Goodbye.", "Talk to me whenever you're ready.", "I said goodbye already."),
            ("en-US", "Bye bye.", "I'll be here if you need me.", "Bye bye for now."),
            ("zh-CN", "拜拜！", "我在这儿。", "拜拜，下次聊。"),
            ("zh-CN", "不和你聊了。", "我在这儿。", "他说不和你聊了。"),
            ("zh-CN", "不聊了。", "我在这儿。", "好，那不聊了。"),
        )
        for language, phrase, unrelated_reply, echo_reply in cases:
            with self.subTest(phrase=phrase):
                self.assertEqual(interruption_text(heard(phrase, language), unrelated_reply), phrase)
                self.assertIsNone(interruption_text(heard(phrase, language), echo_reply))
                self.assertIsNone(interruption_text(heard(f"“{phrase}”", language), unrelated_reply))
                self.assertIsNone(interruption_text(heard(phrase, language, min_avg_logprob=-.51), unrelated_reply))

    def test_local_device_capture_enters_and_leaves_the_audio_apartment(self):
        calls = []

        @contextmanager
        def apartment():
            calls.append("enter")
            try:
                yield
            finally:
                calls.append("leave")

        def fail_to_open(**kwargs):
            calls.append("open")
            self.assertTrue(kwargs["local_only"])
            raise OSError("test microphone failure")

        with patch("data_fusion.loopy_bargein._audio_apartment", apartment), \
                patch("data_fusion.loopy_bargein.capture_bounded", fail_to_open):
            with self.assertRaisesRegex(OSError, "test microphone failure"):
                capture_local_pc(lambda: True, local_only=True)
        self.assertEqual(calls, ["enter", "open", "leave"])

    def test_scaled_and_shifted_reference_audio_is_ignored(self):
        random = np.random.default_rng(761)
        reference = random.integers(-4000, 4000, 32000)
        replay = reference[4800:22560] // 2
        different = random.integers(-4000, 4000, len(replay))
        self.assertTrue(_is_clean_replay(wav(replay), _pcm(wav(reference))))
        self.assertFalse(_is_clean_replay(wav(different), _pcm(wav(reference))))

    def test_listener_is_model_gated_and_tied_to_playback_token(self):
        decoder = Mock()
        decoder.transcribe_interruption.side_effect = [heard("Take a short break."),
                                                        heard("Can we do this tomorrow?")]
        capture = Mock(return_value={"status": "captured", "wav_bytes": b"voice"})
        microphone = Lock()
        listener = PCBargeInListener(decoder, capture=capture, microphone_lock=microphone)
        listener.start()
        try:
            capture.assert_not_called()
            with microphone:
                listener.arm(12, "Take a short break.")
                capture.assert_not_called()
            end = time.monotonic() + 2
            accepted = None
            while accepted is None and time.monotonic() < end:
                accepted = listener.poll()
                time.sleep(.01)
            self.assertIsNotNone(accepted)
            self.assertEqual(accepted["token"], 12)
            self.assertEqual(accepted["text"], "Can we do this tomorrow?")
            self.assertEqual(capture.call_count, 2)
            self.assertTrue(capture.call_args.kwargs["local_only"])
        finally:
            listener.close()

    def test_superseded_capture_cannot_send_a_transcript(self):
        start, complete = Event(), Event()
        decoder = Mock()

        def capture(**kwargs):
            start.set()
            complete.wait(1)
            return {"status": "captured", "wav_bytes": b"voice"}

        listener = PCBargeInListener(decoder, capture=capture)
        listener.start()
        try:
            listener.arm(7, "One active reply.")
            self.assertTrue(start.wait(1))
            listener.disarm()
        finally:
            complete.set()
            listener.close()
        decoder.transcribe_interruption.assert_not_called()
        self.assertIsNone(listener.poll())
