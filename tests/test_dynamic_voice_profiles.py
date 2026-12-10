"""Selected bilingual dynamic speech routing; fake engines, no audio hardware."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, call, patch
import wave

from data_collection.Camera import voice_profiles as voices


def wav(*, rate=24000, channels=1, width=2, frames=2400, sample=1):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        output.writeframes(sample.to_bytes(width, "little") * channels * frames)
    return buffer.getvalue()


class DynamicVoiceProfileTests(unittest.TestCase):
    def test_production_is_bilingual_dynamic_and_has_no_voice_switch_on_cache_miss(self):
        config = json.loads(voices.CONFIG_PATH.read_text(encoding="utf-8-sig"))
        self.assertTrue(config["dynamic_speech_enabled"])
        self.assertEqual(config["cache_miss"], "unavailable_keep_text_card")
        self.assertEqual(config["selected_profiles_by_language"],
            {"zh-CN": "c-bright", "en-US": "cosyvoice-native"})

    def test_disabled_dynamic_service_does_not_resolve_profile_or_spawn(self):
        with patch.object(voices, "dynamic_voice_profile", side_effect=AssertionError), \
                patch("subprocess.Popen", side_effect=AssertionError):
            with voices.configured_dynamic_speech(enable=False) as speech:
                result = speech.poll(speech.request("hello", "en-US"))
                self.assertEqual(result.state, "disabled")

    def test_profile_resolves_local_recipe_reference_and_separate_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile_root = root / "cosyvoice_native"
            profile_root.mkdir()
            data = wav()
            (profile_root / "reference.wav").write_bytes(data)
            profile = {"profile_id": "cosyvoice-native", "profile_version": "test-v2",
                "reference_audio": "reference.wav", "reference_sha256": hashlib.sha256(data).hexdigest(),
                "reference_text": "Reference text.", "supported_languages": ["en-US"]}
            (profile_root / "profile.json").write_text(json.dumps(profile))
            (profile_root / "local_voice_runtime.json").write_text(json.dumps({
                "backend": "cosyvoice3", "python_executable": "local-english-python"}))
            selected = voices.SelectedVoiceSpeaker(Mock(profile_id="cosyvoice-native"))
            with patch.object(voices, "PROFILE_ROOT", root), \
                    patch.object(voices, "configured_cached_speaker", return_value=selected):
                resolved = voices.dynamic_voice_profile("en-US")
                self.assertEqual(resolved["backend"], "cosyvoice3")
                self.assertEqual(resolved["python_executable"], "local-english-python")
                self.assertTrue(Path(resolved["reference_audio"]).is_absolute())
                (profile_root / "reference.wav").write_bytes(b"changed")
                with self.assertRaises(ValueError): voices.dynamic_voice_profile("en-US")

    def test_ready_dynamic_question_plays_exact_ram_bytes_with_selected_voice(self):
        cached = Mock()
        cached.resolve.return_value = {"status": "unavailable", "reason": "cache_missing"}
        service = Mock()
        service.request_question.return_value = "request-1"
        service.resolve.return_value = {"status": "ready", "wav_bytes": wav(),
            "voice_audio_source": "dynamic_ram", "profile_id": "cosyvoice-native"}
        factory = Mock(return_value=service)
        selected = voices.SelectedVoiceSpeaker(cached, dynamic_factory=factory)
        self.assertEqual(selected.resolve("New exact sentence", "en-US")["status"], "unavailable")
        factory.assert_not_called()
        self.assertEqual(selected.prepare_question("New exact sentence", "en-US"), "request-1")
        with patch("data_collection.Camera.voice_audio_capture.speak_local",
                   return_value={"status": "completed"}) as playback:
            result = selected.speak("New exact sentence", "en-US", enable=True)
        self.assertEqual(playback.call_args.kwargs["wav_bytes"], service.resolve.return_value["wav_bytes"])
        self.assertEqual(result["profile_id"], "cosyvoice-native")
        cached.speak.assert_not_called()
        selected.cancel("request-1")
        service.cancel.assert_called_once_with("request-1")
        selected.close()
        service.close.assert_called_once()

    def test_static_cache_hit_does_not_use_dynamic_result(self):
        cached = Mock()
        cached.resolve.return_value = {"status": "ready", "wav_bytes": wav()}
        selected = voices.SelectedVoiceSpeaker(cached, dynamic_factory=Mock(side_effect=AssertionError))
        self.assertEqual(selected.resolve("Known phrase")["status"], "ready")

    def test_cached_retry_combines_exact_selected_voice_pcm_in_ram(self):
        examples = (
            ("en-US", "cosyvoice-native", "Did you say something?", "What's the item in the yellow box?"),
            ("zh-CN", "c-bright", "你说话了吗？", "你手边那个是什么呀？"),
        )
        for language, profile, prefix, question in examples:
            with self.subTest(profile=profile):
                full_retry = f"{prefix} {question}"
                clips = {
                    prefix: {"status":"ready","wav_bytes":wav(frames=1200, sample=3),
                             "profile_id":profile,"profile_version":"test-v1"},
                    question: {"status":"ready","wav_bytes":wav(frames=2400, sample=9),
                               "profile_id":profile,"profile_version":"test-v1"},
                }
                cached = Mock()
                cached.resolve.side_effect = lambda text, **_: clips.get(text, {"status":"unavailable","reason":"cache_missing"})
                factory = Mock(side_effect=AssertionError("No dynamic engine on an exact composite retry"))
                selected = voices.SelectedVoiceSpeaker(cached, dynamic_factory=factory)
                with patch("socket.create_connection", side_effect=AssertionError("No network on a composite retry")), \
                        patch("data_collection.Camera.voice_audio_capture.speak_local", side_effect=AssertionError("Resolve must not play")):
                    result = selected.resolve(full_retry, language, max_duration_seconds=1.)
                self.assertEqual(result["status"], "ready")
                self.assertEqual(result["voice_audio_source"], "composed_cached_ram")
                self.assertEqual((result["profile_id"], result["profile_version"]), (profile, "test-v1"))
                self.assertEqual(result["api_calls"], 0)
                with wave.open(io.BytesIO(result["wav_bytes"])) as audio:
                    self.assertEqual((audio.getframerate(), audio.getnchannels(), audio.getsampwidth()), (24000, 1, 2))
                    self.assertEqual(audio.readframes(audio.getnframes()), b"\x03\x00"*1200 + bytes(5760) + b"\x09\x00"*2400)
                self.assertEqual(cached.resolve.call_args_list, [
                    call(text, language=language, enable=True, max_duration_seconds=1.)
                    for text in (full_retry, prefix, question)])
                factory.assert_not_called()
                cached.speak.assert_not_called()

    def test_cached_retry_rejects_incompatible_pcm_and_duration_without_switching_voice(self):
        prefix, body = "Sorry?", "What's the item by your hand?"
        miss = {"status":"unavailable","reason":"cache_missing"}
        cases = (
            ("sample rate", wav(rate=22050), 1.),
            ("channel count", wav(channels=2), 1.),
            ("sample width", wav(width=1), 1.),
            ("invalid WAV", b"not-a-wave", 1.),
            ("combined duration", wav(), .25),
        )
        for defect, wav_bytes, maximum in cases:
            with self.subTest(defect=defect):
                cached = Mock()
                clips = {prefix:{"status":"ready","wav_bytes":wav()}, body:{"status":"ready","wav_bytes":wav_bytes}}
                cached.resolve.side_effect = lambda text, **_: clips.get(text, miss)
                factory = Mock(side_effect=AssertionError("A resolve must not start an alternate engine"))
                selected = voices.SelectedVoiceSpeaker(cached, dynamic_factory=factory)
                result = selected.resolve(f"{prefix} {body}", "en-US", max_duration_seconds=maximum)
                self.assertEqual(result, miss)
                factory.assert_not_called()
                cached.speak.assert_not_called()

    def test_failed_dynamic_preparation_never_uses_a_system_voice(self):
        cached, service = Mock(), Mock()
        cached.resolve.return_value = {"status": "unavailable", "reason": "cache_missing"}
        service.resolve.return_value = {"status": "unavailable", "reason": "dynamic_speech_not_ready"}
        selected = voices.SelectedVoiceSpeaker(cached, dynamic_factory=lambda: service)
        selected.prepare_question("新的句子", "zh-CN")
        with patch("data_collection.Camera.voice_audio_capture.speak_local") as playback:
            self.assertEqual(selected.speak("新的句子", "zh-CN", enable=True)["status"], "unavailable")
        playback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
