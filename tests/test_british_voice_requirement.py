"""British speaking-voice requirement; no playback, microphone or API."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera import voice_profiles


CONFIG = {
    "selected_profile": "c-bright",
    "selected_profiles_by_language": {"zh-CN": "c-bright", "en-US": "cosyvoice-english"},
    "cache_miss": "system_with_notice",
}
PENDING = {**CONFIG, "english_voice_pending_reason": "british_english_required"}
APPROVED = {**CONFIG,
    "selected_profiles_by_language": {"zh-CN": "c-bright", "en-US": "cosyvoice-native"},
    "approved_english_profiles": ["cosyvoice-native"]}


class BritishVoiceRequirementTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.config = Path(temporary.name) / "voice.json"
        self.config.write_text(json.dumps(PENDING), encoding="utf-8-sig")

    def test_production_selects_only_the_user_accepted_native_english_profile(self):
        production = json.loads(voice_profiles.CONFIG_PATH.read_text(encoding="utf-8-sig"))
        self.assertNotIn("english_voice_pending_reason", production)
        self.assertEqual(production["approved_english_profiles"], ["cosyvoice-native"])
        self.assertEqual(production["selected_profiles_by_language"]["zh-CN"], "c-bright")
        self.assertEqual(production["selected_profiles_by_language"]["en-US"], "cosyvoice-native")

    def test_approved_native_profile_is_allowed_without_an_accent_locale_relabel(self):
        self.config.write_text(json.dumps(APPROVED), encoding="utf-8-sig")
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="en-US")
            self.assertIsInstance(selected, voice_profiles.SelectedVoiceSpeaker)
            self.assertFalse(selected.system_fallback)
            cached.assert_called_once_with(profile_id="cosyvoice-native")
            selected.resolve("Is that a speaker?", language="en-US")
            self.assertEqual(cached.return_value.resolve.call_args.kwargs["language"], "en-US")

    def test_approved_list_still_blocks_old_cosy_and_explicit_system_overrides(self):
        self.config.write_text(json.dumps(APPROVED), encoding="utf-8-sig")
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            for profile in ("system", "cosyvoice-english", "c-bright"):
                with self.subTest(profile=profile):
                    selected = voice_profiles.configured_cached_speaker(
                        enable=True, profile=profile, language="en-US")
                    result = selected.resolve("Is that a speaker?", language="en-US")
                    self.assertEqual((result["status"], result["reason"]),
                        ("unavailable", "british_english_profile_not_approved"))
                    self.assertNotIn("use_system_voice", result)
            cached.assert_not_called()

    def test_pending_reason_takes_precedence_even_if_an_allowlist_is_present(self):
        self.config.write_text(json.dumps({**APPROVED,
            "english_voice_pending_reason": "british_english_required"}), encoding="utf-8-sig")
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="en-US")
            result = selected.resolve("Is that a speaker?", language="en-US")
            self.assertEqual(result["reason"], "british_english_required")
            cached.assert_not_called()

    def test_all_english_profiles_including_explicit_system_stop_before_cache(self):
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            for profile in (None, "system", "cosyvoice-english", "c-bright"):
                for language in ("en-US", "en-GB"):
                    with self.subTest(profile=profile, language=language):
                        selected = voice_profiles.configured_cached_speaker(
                            enable=True, profile=profile, language=language)
                        result = selected.resolve("Is that a speaker?", language=language)
                        self.assertEqual(result["status"], "unavailable")
                        self.assertEqual(result["reason"], "british_english_required")
                        self.assertNotIn("use_system_voice", result)
            cached.assert_not_called()

    def test_pending_speaker_cannot_play_or_fall_back_to_system(self):
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_capture.speak_local") as playback:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="en-US")
            self.assertEqual(selected.speak("Is that a speaker?", language="en-US")["status"], "disabled")
            result = selected.speak("Is that a speaker?", language="en-US", enable=True)
            self.assertEqual(result["reason"], "british_english_required")
            playback.assert_not_called()

    def test_disabled_factory_does_not_read_configuration_or_audio(self):
        with patch.object(voice_profiles, "selected_voice_profile", side_effect=AssertionError("no reads")), \
                patch.object(Path, "stat", side_effect=AssertionError("no reads")), \
                patch.object(Path, "read_text", side_effect=AssertionError("no reads")), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            self.assertIsNone(voice_profiles.configured_cached_speaker(
                enable=False, profile="system", language="en-US"))
            cached.assert_not_called()

    def test_chinese_selection_and_announced_fallback_are_unchanged(self):
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="zh-CN")
            self.assertIsInstance(selected, voice_profiles.SelectedVoiceSpeaker)
            self.assertTrue(selected.system_fallback)
            cached.assert_called_once_with(profile_id="c-bright")
            self.assertIsNone(voice_profiles.configured_cached_speaker(
                enable=True, profile="system", language="zh-CN"))

    def test_fixture_without_pending_flag_keeps_existing_english_selection(self):
        self.config.write_text(json.dumps(CONFIG), encoding="utf-8")
        with patch.object(voice_profiles, "CONFIG_PATH", self.config), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cached:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="en-US")
            self.assertIsInstance(selected, voice_profiles.SelectedVoiceSpeaker)
            self.assertFalse(selected.system_fallback)
            cached.assert_called_once_with(profile_id="cosyvoice-english")
            self.assertIsNone(voice_profiles.configured_cached_speaker(
                enable=True, profile="system", language="en-US"))

    def test_local_recognizer_gets_unavailable_before_any_audio_process(self):
        from data_collection.Camera import recognition_voice_feedback
        with patch.object(voice_profiles, "CONFIG_PATH", self.config):
            recognizer = voice_profiles.configured_local_recognizer(
                enable=True, profile="system", language="en-US")
        runner = Mock(side_effect=AssertionError("no audio process"))
        recognizer.runner = runner
        with patch.object(recognition_voice_feedback.os, "name", "nt"):
            result = recognizer.ask("Is that a speaker?", timeout_seconds=12.)
        self.assertEqual(result["reason"], "british_english_required")
        runner.assert_not_called()

    def test_cloud_preflight_stops_before_capture_speech_or_api(self):
        from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
        with patch.object(voice_profiles, "CONFIG_PATH", self.config):
            selected = voice_profiles.configured_cached_speaker(
                enable=True, profile="system", language="en-US")
        capture = Mock(side_effect=AssertionError("no microphone"))
        preparer = Mock(side_effect=AssertionError("no microphone preparation"))
        speaker = Mock(side_effect=AssertionError("no playback"))
        client = Mock()
        recognizer = CloudVoiceFeedback(enable=True, allow_cloud_audio=True,
            language="en-US", speaker=speaker, speaker_preflight=selected.resolve,
            capture=capture, capture_preparer=preparer, client=client)
        result = recognizer.ask("Is that a speaker?", timeout_seconds=35.)
        self.assertEqual(result["reason"], "british_english_required")
        self.assertFalse(result["network_request_attempted"])
        for operation in (capture, preparer, speaker, client.transcribe):
            operation.assert_not_called()


if __name__ == "__main__":
    unittest.main()
