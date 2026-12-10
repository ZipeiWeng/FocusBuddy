import base64
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from data_collection.Camera.voice_audio_capture import speak_local, validate_question_wav
from data_collection.Camera.recognition_voice_feedback import SapiLocalVoice, SAPI_SCRIPT
from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
from data_collection.Camera import voice_profiles


def question_wav(seconds=.2):
    buffer=io.BytesIO()
    with wave.open(buffer,"wb") as output:
        output.setnchannels(1);output.setsampwidth(2);output.setframerate(24000)
        output.writeframes(b"\x01\x00"*int(24000*seconds))
    return buffer.getvalue()


class CachedQuestionPlaybackTests(unittest.TestCase):
    def test_cached_playback_uses_wav_and_exact_question_without_tts_generation(self):
        audio=question_wav()
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout='{"status":"completed","stage":"complete"}'))
        result=speak_local("那是扬声器吗？",enable=True,wav_bytes=audio,tts_runner=runner)
        payload=json.loads(runner.call_args.kwargs["input"])
        self.assertEqual(payload["question"],"那是扬声器吗？")
        self.assertEqual(base64.b64decode(payload["audio_base64"]),audio)
        self.assertEqual(result["voice_audio_source"],"cached_wav")
        self.assertEqual(result["status"],"completed")
        self.assertNotIn("SetInputToDefaultAudioDevice",runner.call_args.args[0][-1])

    def test_invalid_or_over_deadline_audio_never_starts_a_process(self):
        for audio,timeout in ((b"not wav",8.),(question_wav(2),1.),(question_wav(8.1),10.)):
            runner=Mock()
            self.assertEqual(speak_local("问题",enable=True,wav_bytes=audio,timeout_seconds=timeout,
                tts_runner=runner)["status"],"unavailable")
            runner.assert_not_called()

    def test_disabled_playback_never_validates_audio_or_runs_process(self):
        runner=Mock()
        with patch("data_collection.Camera.voice_audio_capture.validate_question_wav",side_effect=AssertionError):
            self.assertEqual(speak_local("问题",wav_bytes=b"bad",tts_runner=runner)["status"],"disabled")
        runner.assert_not_called()

    def test_truncated_pcm_is_rejected(self):
        with self.assertRaises(ValueError):
            validate_question_wav(question_wav()[:-2])


class CachedSapiRecognitionTests(unittest.TestCase):
    def test_cache_miss_never_opens_speech_or_microphone_process(self):
        resolver=Mock(return_value={"status":"unavailable","reason":"cache_miss"})
        runner=Mock()
        voice=SapiLocalVoice(enable_local_voice=True,runner=runner,wav_resolver=resolver)
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            result=voice.ask("那是相机吗？")
        self.assertEqual(result["reason"],"cache_miss")
        runner.assert_not_called()

    def test_cached_question_is_played_before_existing_local_asr(self):
        audio=question_wav()
        resolver=Mock(return_value={"status":"ready","wav_bytes":audio})
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout='{"status":"recognized","text":"是","confidence":0.9}'))
        voice=SapiLocalVoice(enable_local_voice=True,runner=runner,wav_resolver=resolver)
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            result=voice.ask("那是手机吗？")
        payload=json.loads(runner.call_args.kwargs["input"])
        self.assertEqual(payload["question"],"那是手机吗？")
        self.assertEqual(base64.b64decode(payload["audio_base64"]),audio)
        self.assertEqual(result["text"],"是")
        self.assertLess(SAPI_SCRIPT.index("$recognizer.SetInputToDefaultAudioDevice()"),SAPI_SCRIPT.index("$player.PlaySync()"))
        self.assertLess(SAPI_SCRIPT.index("$player.PlaySync()"),SAPI_SCRIPT.index("$recognizer.RecognizeAsync("))

    def test_disabled_local_voice_does_not_read_cache(self):
        resolver=Mock()
        voice=SapiLocalVoice(wav_resolver=resolver)
        with self.assertRaises(PermissionError):voice.ask("问题")
        resolver.assert_not_called()


class CachedCloudVoiceTests(unittest.TestCase):
    def test_cache_miss_prevents_capture_and_api_call(self):
        preparer=Mock();client=Mock();speaker=Mock()
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,client=client,speaker=speaker,
            speaker_preflight=Mock(return_value={"status":"unavailable","reason":"cache_miss"}),
            capture_preparer=preparer)
        result=voice.ask("那是扬声器吗？")
        self.assertEqual(result["reason"],"cache_miss")
        self.assertFalse(result["network_request_attempted"])
        preparer.assert_not_called();client.transcribe.assert_not_called();speaker.assert_not_called()


class VoiceProfileSelectionTests(unittest.TestCase):
    def test_announced_chinese_fallback_preserves_the_exact_question(self):
        cached=Mock()
        cached.resolve.return_value={"status":"unavailable","reason":"cache_missing"}
        voice=voice_profiles.SelectedVoiceSpeaker(cached,system_fallback=True)
        with patch("builtins.print") as notice, patch("data_collection.Camera.voice_audio_capture.speak_local",
                return_value={"status":"completed"}) as system:
            result=voice.speak("那是新物品吗？",enable=True)
        system.assert_called_once_with("那是新物品吗？",language="zh-CN",enable=True,timeout_seconds=8.)
        notice.assert_called_once()
        self.assertEqual(result["profile_id"],"system")
        self.assertEqual(result["requested_profile"],"c-bright")

    def test_english_never_silently_falls_back(self):
        cached=Mock()
        cached.resolve.return_value={"status":"unavailable","reason":"c_bright_english_not_verified"}
        voice=voice_profiles.SelectedVoiceSpeaker(cached,system_fallback=True)
        with patch("data_collection.Camera.voice_audio_capture.speak_local") as system:
            result=voice.speak("Is that a speaker?",language="en-GB",enable=True)
        system.assert_not_called()
        self.assertEqual(result["reason"],"c_bright_english_not_verified")

    def test_disabled_factory_does_not_read_configuration(self):
        with patch.object(voice_profiles,"selected_voice_profile",side_effect=AssertionError):
            self.assertIsNone(voice_profiles.configured_cached_speaker(enable=False))

    def test_system_override_and_unknown_profile(self):
        self.assertIsNone(voice_profiles.configured_cached_speaker(enable=True,profile="system"))
        with self.assertRaises(ValueError):voice_profiles.selected_voice_profile("not-a-profile")

    def test_configured_selection_and_invalid_config_never_silently_falls_back(self):
        with tempfile.TemporaryDirectory() as folder:
            config=Path(folder)/"voice.json"
            config.write_text('{"selected_profile":"c-bright"}',encoding="utf-8")
            with patch.object(voice_profiles,"CONFIG_PATH",config):
                self.assertEqual(voice_profiles.selected_voice_profile(),"c-bright")
                config.write_text('{"selected_profile":"bad"}',encoding="utf-8")
                with self.assertRaises(ValueError):voice_profiles.selected_voice_profile()


if __name__=="__main__":unittest.main()
