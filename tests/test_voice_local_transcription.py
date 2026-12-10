import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave
import numpy as np

from data_collection.Camera.voice_local_transcription import (
    LOCAL_WHISPER_CONTRACT, MAX_LOCAL_AUDIO_SECONDS, LocalWhisperTranscriber,
)


def _audio(seconds=1.):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(b"\x01\x10" * int(16000 * seconds))
    return stream.getvalue()


def _segment(text, logprob=-.30, no_speech=.1, compression=1.2):
    return SimpleNamespace(text=text, avg_logprob=logprob, no_speech_prob=no_speech, compression_ratio=compression)


class WhisperAdapterTests(unittest.TestCase):
    def test_auto_language_returns_the_locale_of_a_supported_transcript(self):
        for locale, code, answer in (("en-US", "en", "It's a camera."), ("zh-CN", "zh", "那是相机。")):
            with self.subTest(language=locale):
                backend = Mock()
                backend.transcribe.return_value = iter((_segment(answer),)), SimpleNamespace(
                    language=code, language_probability=.93, duration_after_vad=.7)
                response = LocalWhisperTranscriber(backend=backend).transcribe(
                    _audio(), language="auto", speech_detected=True)
                self.assertIsNone(backend.transcribe.call_args.kwargs["language"])
                self.assertEqual(response["status"], "local_ai_transcribed")
                self.assertEqual(response["detected_language"], locale)
                self.assertEqual(response["language_confidence"], .93)
                self.assertEqual(response["languages"], [{"code": code}])
                self.assertEqual(response["text"], answer)

    def test_auto_language_abstains_on_unsupported_and_uncertain_clips(self):
        for code, probability, reason in (("fr", .98, "local_language_unsupported"),
                                          ("zh", .48, "local_language_uncertain"),
                                          ("en", float("nan"), "local_language_uncertain")):
            with self.subTest(language=code, probability=probability):
                def decoded_segments():
                    self.fail("Rejected language must not decode or submit a transcript")
                    yield

                backend = Mock()
                backend.transcribe.return_value = decoded_segments(), SimpleNamespace(
                    language=code, language_probability=probability, duration_after_vad=.7)
                response = LocalWhisperTranscriber(backend=backend).transcribe(
                    _audio(), language="auto", speech_detected=True)
                self.assertEqual(response["status"], "unheard")
                self.assertEqual(response["reason"], reason)
                self.assertEqual(response["text"], "")
                self.assertNotIn("detected_language", response)

    def test_auto_mode_requires_multilingual_model(self):
        backend = Mock()
        backend.model.is_multilingual = False
        response = LocalWhisperTranscriber(backend=backend).transcribe(_audio(), language="auto", speech_detected=True)
        self.assertEqual(response["error_code"], "local_model_not_multilingual")
        backend.transcribe.assert_not_called()

    def test_english_and_chinese_decode_in_memory_without_hints(self):
        for language, code, answer in (("en-US", "en", " It's a camera. "), ("zh-CN", "zh", " 那是相机。 ")):
            with self.subTest(language=language):
                wav = _audio()

                def decode(audio, **options):
                    self.assertIsInstance(audio, np.ndarray)
                    self.assertEqual(audio.dtype, np.float32)
                    self.assertEqual(len(audio), 16000)
                    self.assertTrue(np.all(audio == 4097 / 32768))
                    self.assertEqual(options["language"], code)
                    self.assertEqual(options["task"], "transcribe")
                    self.assertTrue(options["vad_filter"])
                    self.assertFalse(options["condition_on_previous_text"])
                    self.assertIsNone(options["no_speech_threshold"])
                    self.assertNotIn("hotwords", options)
                    self.assertNotIn("initial_prompt", options)
                    return iter((_segment(answer),)), SimpleNamespace(language=code, duration_after_vad=.7)

                adapter = LocalWhisperTranscriber(backend=SimpleNamespace(transcribe=decode))
                response = adapter.transcribe(wav, language=language, speech_detected=True)
                self.assertEqual(response["status"], "local_ai_transcribed")
                self.assertEqual(response["provider_contract"], LOCAL_WHISPER_CONTRACT)
                self.assertEqual(response["text"], answer.strip())
                self.assertIsNone(response["confidence"])
                self.assertEqual(response["languages"], [{"code": code}])
                for field in ("network_request_attempted", "audio_saved", "transcript_saved"):
                    self.assertIs(response[field], False)
                self.assertTrue(response["quality"]["passed"])
                self.assertEqual(response["quality"]["min_avg_logprob"], -.30)

    def test_missing_activity_or_invalid_wav_never_decodes(self):
        backend = Mock()
        adapter = LocalWhisperTranscriber(backend=backend)
        silence = adapter.transcribe(_audio())
        self.assertEqual(silence["capture_status"], "no_speech")
        self.assertFalse(silence["speech_detected"])
        for invalid in (b"invalid", _audio()[:-2], _audio(MAX_LOCAL_AUDIO_SECONDS + .25), "audio.wav"):
            with self.subTest(length=len(invalid)):
                answer = adapter.transcribe(invalid, speech_detected=True)
                self.assertEqual(answer["error_code"], "invalid_local_audio")
                self.assertEqual(answer["text"], "")
        backend.transcribe.assert_not_called()

    def test_separates_no_speech_short_speech_and_rejected_words(self):
        for duration, segments, expected_status, heard in (
                (0., [_segment("Fabricated words")], "no_speech", False),
                (.08, [_segment("camera")], "too_short", True),
                (.9, [], "unreliable_transcript", True),
                (.9, [_segment("no", logprob=-1.3), _segment("camera")], "unreliable_transcript", True),
                (.9, [_segment("camera", no_speech=.80)], "unreliable_transcript", True),
                (.9, [_segment("camera", compression=2.3)], "unreliable_transcript", True),
                (.9, [_segment("camera", logprob=float("nan"))], "unreliable_transcript", True),
                (.9, [_segment("[Background noise]")], "unreliable_transcript", True)):
            with self.subTest(duration=duration, status=expected_status):
                backend = Mock()
                backend.transcribe.return_value = iter(segments), SimpleNamespace(language="en", duration_after_vad=duration)
                response = LocalWhisperTranscriber(backend=backend).transcribe(_audio(), speech_detected=True)
                self.assertEqual(response["status"], "unheard")
                self.assertEqual(response["capture_status"], expected_status)
                self.assertEqual(response["text"], "")
                self.assertIs(response["speech_detected"], heard)

    def test_decoder_error_omits_private_exception_and_keeps_known_speech_state(self):
        def failed_stream():
            raise RuntimeError("private model path and utterance")
            yield

        backend = Mock()
        backend.transcribe.return_value = failed_stream(), SimpleNamespace(language="en", duration_after_vad=.9)
        response = LocalWhisperTranscriber(backend=backend).transcribe(_audio(), speech_detected=True)
        self.assertEqual(response["error_code"], "local_decode_unavailable")
        self.assertTrue(response["speech_detected"])
        self.assertNotIn("private", str(response))

    def test_english_only_model_cannot_confirm_a_chinese_answer(self):
        backend = Mock()
        backend.transcribe.return_value = iter((_segment("camera"),)), SimpleNamespace(language="en", duration_after_vad=.7)
        response = LocalWhisperTranscriber(backend=backend).transcribe(
            _audio(MAX_LOCAL_AUDIO_SECONDS), speech_detected=True, language="zh-CN")
        self.assertEqual(response["error_code"], "local_model_language_mismatch")
        self.assertTrue(response["speech_detected"])
        self.assertEqual(response["text"], "")

    def test_existing_complete_model_is_required_and_loaded_cpu_only_once(self):
        factory = Mock()
        backend = factory.return_value
        backend.transcribe.side_effect = lambda *args, **kwargs: (
            iter((_segment("camera"),)), SimpleNamespace(language="en", duration_after_vad=.8))
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=factory)}):
            directory = Path(temporary)
            for name in ("model.bin", "config.json"):
                (directory / name).touch()
            with self.assertRaises(ValueError):
                LocalWhisperTranscriber(directory)
            factory.assert_not_called()
            (directory / "tokenizer.json").touch()
            adapter = LocalWhisperTranscriber(directory)
            for _ in range(2):
                self.assertEqual(adapter.transcribe(_audio(), speech_detected=True)["text"], "camera")
            factory.assert_called_once_with(str(directory.resolve()), device="cpu", compute_type="int8", local_files_only=True,
                                            cpu_threads=2, num_workers=1)


if __name__ == "__main__":
    unittest.main()
