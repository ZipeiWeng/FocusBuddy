"""Offline question-tempo preparation, using synthetic WAVs and no audio I/O."""
import hashlib
import io
import math
from pathlib import Path
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import wave

from data_collection.Camera.voice_rhythm import prepare_question_rhythm


def pcm_wav(duration=1., *, channels=1, rate=24000, sample_width=2):
    target = io.BytesIO()
    with wave.open(target, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(sample_width)
        audio.setframerate(rate)
        frames = int(duration * rate)
        if sample_width == 2:
            samples = [int(7000 * math.sin(2 * math.pi * 440 * index / rate))
                       for index in range(frames)]
            payload = b"".join(struct.pack("<h", sample) * channels for sample in samples)
        else:
            payload = b"\x00" * frames * channels * sample_width
        audio.writeframes(payload)
    return target.getvalue()


class VoiceRhythmTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.executable = Path(directory.name) / "ffmpeg.exe"
        self.executable.write_bytes(b"synthetic-runner-fixture")
        self.original = pcm_wav()
        self.processed = pcm_wav(1. / 1.04)

    def call(self, *, output=None, returncode=0, **kwargs):
        runner = Mock(return_value=SimpleNamespace(returncode=returncode,
            stdout=self.processed if output is None else output, stderr=b""))
        result = prepare_question_rhythm(self.original, ffmpeg_path=self.executable,
                                         runner=runner, **kwargs)
        return result, runner

    def test_prepares_bounded_pcm_and_records_provenance_without_mutating_raw(self):
        before = self.original[:]
        result, runner = self.call()
        self.assertEqual(result["status"], "prepared")
        self.assertEqual(result["api_calls"], 0)
        self.assertEqual(self.original, before)
        metadata = result["metadata"]
        self.assertEqual(metadata["method"], "ffmpeg_atempo")
        self.assertEqual(metadata["tempo"], 1.04)
        self.assertEqual(metadata["pitch_shift_semitones"], 0)
        self.assertEqual(metadata["input_sha256"], hashlib.sha256(before).hexdigest())
        self.assertEqual(metadata["output_sha256"], hashlib.sha256(result["wav_bytes"]).hexdigest())
        self.assertAlmostEqual(metadata["input_duration_seconds"], 1., places=6)
        self.assertAlmostEqual(metadata["output_duration_seconds"], 1. / 1.04, places=4)
        with wave.open(io.BytesIO(result["wav_bytes"]), "rb") as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 24000))
            self.assertEqual(len(audio.readframes(audio.getnframes())), audio.getnframes() * 2)
        runner.assert_called_once()

    def test_process_arguments_use_pipe_input_fixed_atempo_and_no_shell(self):
        result, runner = self.call(timeout_seconds=3.)
        self.assertEqual(result["status"], "prepared")
        argv = runner.call_args.args[0]
        options = runner.call_args.kwargs
        self.assertEqual(str(argv[0]), str(self.executable))
        self.assertIn("-nostdin", argv)
        self.assertIn("pipe:0", argv)
        self.assertIn("pipe:1", argv)
        self.assertIn("atempo=1.04", argv)
        self.assertFalse(options.get("shell", False))
        self.assertEqual(options["input"], self.original)
        self.assertEqual(options["timeout"], 3.)
        self.assertEqual(options["stdout"], subprocess.PIPE)
        self.assertEqual(options["stderr"], subprocess.PIPE)
        self.assertFalse(any("asetrate" in str(value) or "rubberband" in str(value) for value in argv))

    def test_invalid_input_never_starts_process(self):
        invalid = (b"not-a-wave", self.original[:-1], pcm_wav(channels=2),
                   pcm_wav(rate=16000), pcm_wav(sample_width=1), pcm_wav(8.01))
        for audio in invalid:
            with self.subTest(size=len(audio)):
                runner = Mock()
                result = prepare_question_rhythm(audio, ffmpeg_path=self.executable, runner=runner)
                self.assertEqual((result["status"], result["reason"]), ("unavailable", "invalid_input_wav"))
                runner.assert_not_called()

    def test_invalid_tempo_never_starts_process(self):
        for tempo in (True, False, "1.04", None, 0, .99, 1.081, math.nan, math.inf):
            with self.subTest(tempo=tempo):
                runner = Mock()
                result = prepare_question_rhythm(self.original, tempo=tempo,
                    ffmpeg_path=self.executable, runner=runner)
                self.assertEqual((result["status"], result["reason"]), ("unavailable", "invalid_tempo"))
                runner.assert_not_called()

    def test_allowed_tempo_endpoints_are_explicitly_recorded(self):
        for tempo in (1., 1.08):
            with self.subTest(tempo=tempo):
                result, _ = self.call(tempo=tempo, output=pcm_wav(1. / tempo))
                self.assertEqual(result["status"], "prepared")
                self.assertEqual(result["metadata"]["tempo"], tempo)

    def test_invalid_or_unbounded_timeout_never_starts_process(self):
        for timeout in (True, False, "10", None, 0, -1, 10.01, math.nan, math.inf):
            with self.subTest(timeout=timeout):
                runner = Mock()
                result = prepare_question_rhythm(self.original, timeout_seconds=timeout,
                    ffmpeg_path=self.executable, runner=runner)
                self.assertEqual((result["status"], result["reason"]),
                                 ("unavailable", "invalid_rhythm_timeout"))
                runner.assert_not_called()

    def test_missing_configuration_does_not_download_or_run_anything(self):
        runner = Mock()
        result = prepare_question_rhythm(self.original, ffmpeg_path=None, runner=runner)
        self.assertEqual((result["status"], result["reason"]), ("unavailable", "ffmpeg_not_configured"))
        runner.assert_not_called()

    def test_missing_executable_is_unavailable_without_starting_process(self):
        runner = Mock()
        result = prepare_question_rhythm(self.original, ffmpeg_path=self.executable.with_name("missing.exe"), runner=runner)
        self.assertEqual((result["status"], result["reason"]), ("unavailable", "ffmpeg_unavailable"))
        runner.assert_not_called()

    def test_timeout_and_os_failure_never_return_raw_audio_as_transformed(self):
        for failure, reason in ((subprocess.TimeoutExpired("ffmpeg", 1), "tempo_processing_timeout"),
                                (OSError("unavailable"), "ffmpeg_unavailable")):
            with self.subTest(reason=reason):
                runner = Mock(side_effect=failure)
                result = prepare_question_rhythm(self.original, ffmpeg_path=self.executable, runner=runner)
                self.assertEqual((result["status"], result["reason"]), ("unavailable", reason))
                self.assertNotIn("wav_bytes", result)

    def test_nonzero_exit_does_not_publish_even_valid_stdout(self):
        result, _ = self.call(returncode=1)
        self.assertEqual((result["status"], result["reason"]), ("unavailable", "tempo_processing_failed"))
        self.assertNotIn("wav_bytes", result)

    def test_invalid_output_never_becomes_prepared_audio(self):
        for output in (b"invalid", b"", self.processed[:-1], self.processed[:-2],
                       pcm_wav(channels=2), pcm_wav(rate=16000), pcm_wav(2.), pcm_wav(8.01)):
            with self.subTest(size=len(output)):
                result, _ = self.call(output=output)
                self.assertEqual((result["status"], result["reason"]), ("unavailable", "invalid_rhythm_output"))
                self.assertNotIn("wav_bytes", result)

    def test_ffmpeg_streaming_wav_header_is_repacked_to_finite_valid_pcm(self):
        streamed = bytearray(self.processed)
        streamed[4:8] = b"\xff" * 4
        data = streamed.index(b"data")
        streamed[data + 4:data + 8] = b"\xff" * 4
        result, _ = self.call(output=bytes(streamed))
        self.assertEqual(result["status"], "prepared")
        with wave.open(io.BytesIO(result["wav_bytes"]), "rb") as audio:
            self.assertEqual(audio.getnframes(), int(24000 / 1.04))
            self.assertEqual(len(audio.readframes(audio.getnframes())), audio.getnframes() * 2)


if __name__ == "__main__":
    unittest.main()
