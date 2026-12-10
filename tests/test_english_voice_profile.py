"""Synthetic bilingual voice dispatch; no models, audio devices or API."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import wave

from data_collection.Camera import voice_profiles
from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker


ENGLISH_PROFILE = {
    "profile_id": "cosyvoice-english", "profile_version": "cosyvoice_english_v1",
    "reference_sha256": "b" * 64, "supported_languages": ["en-US"],
    "cache_directory": "cache", "english_accent_verified": False,
}
C_PROFILE = {
    "profile_id": "c-bright", "profile_version": "c_bright_v1",
    "reference_sha256": "a" * 64, "supported_languages": ["zh-CN"],
    "cache_directory": "cache", "english_accent_verified": False,
}
CONFIG = {
    "selected_profile": "c-bright",
    "selected_profiles_by_language": {"zh-CN": "c-bright", "en-US": "cosyvoice-english"},
    "cache_miss": "system_with_notice",
}
ENGLISH_QUESTION = "Is that a speaker?"


def pcm_question():
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(24000)
        audio.writeframes(b"\x10\x00" * 2400)
    return output.getvalue()


class EnglishVoiceDispatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = self.root / "voice.json"
        self.config.write_text(json.dumps(CONFIG), encoding="utf-8-sig")
        configuration = patch.object(voice_profiles, "CONFIG_PATH", self.config)
        configuration.start()
        self.addCleanup(configuration.stop)

    def test_per_language_selection_and_legacy_default_are_distinct(self):
        self.assertEqual(voice_profiles.selected_voice_profile(language="zh-CN"), "c-bright")
        self.assertEqual(voice_profiles.selected_voice_profile(language="en-US"), "cosyvoice-english")
        self.assertEqual(voice_profiles.selected_voice_profile(), "c-bright")

    def test_explicit_profile_override_wins_over_language_mapping(self):
        self.assertEqual(voice_profiles.selected_voice_profile("system", language="en-US"), "system")
        self.assertEqual(voice_profiles.selected_voice_profile("c-bright", language="en-US"), "c-bright")
        self.assertEqual(voice_profiles.selected_voice_profile("cosyvoice-english", language="zh-CN"), "cosyvoice-english")

    def test_legacy_config_without_language_map_keeps_its_explicit_profile(self):
        self.config.write_text('{"selected_profile":"c-bright"}', encoding="utf-8")
        self.assertEqual(voice_profiles.selected_voice_profile(language="en-US"), "c-bright")

    def test_invalid_mapped_profile_is_not_silently_changed_to_system(self):
        self.config.write_text(json.dumps({**CONFIG, "selected_profiles_by_language": {"en-US": "not-a-profile"}}), encoding="utf-8")
        with self.assertRaises(ValueError):
            voice_profiles.selected_voice_profile(language="en-US")

    def test_disabled_factory_never_reads_config_or_constructs_cache(self):
        with patch.object(voice_profiles, "selected_voice_profile", side_effect=AssertionError("No configuration")), \
                patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker", side_effect=AssertionError("No cache")):
            self.assertIsNone(voice_profiles.configured_cached_speaker(enable=False, language="en-US"))

    def test_factory_selects_the_english_cache_and_preserves_requested_language(self):
        cached = Mock()
        cached.resolve.return_value = {"status": "unavailable", "reason": "cache_missing"}
        with patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker", return_value=cached) as construct:
            selected = voice_profiles.configured_cached_speaker(enable=True, language="en-US")
            self.assertEqual(construct.call_args.kwargs["profile_id"], "cosyvoice-english")
            result = selected.resolve(ENGLISH_QUESTION, language="en-US")
        cached.resolve.assert_called_once_with(ENGLISH_QUESTION, language="en-US", enable=True, max_duration_seconds=8.)
        self.assertEqual(result["status"], "unavailable")
        self.assertNotIn("use_system_voice", result)

    def test_english_missing_cache_never_calls_system_voice_even_with_chinese_fallback_enabled(self):
        cached = Mock()
        cached.profile_id = "cosyvoice-english"
        cached.resolve.return_value = {"status": "unavailable", "reason": "cache_missing"}
        selected = voice_profiles.SelectedVoiceSpeaker(cached, system_fallback=True)
        with patch("data_collection.Camera.voice_audio_capture.speak_local") as system:
            result = selected.speak(ENGLISH_QUESTION, language="en-US", enable=True)
        self.assertEqual(result["status"], "unavailable")
        system.assert_not_called()
        cached.speak.assert_not_called()

    def test_local_recognizer_factory_forwards_english_to_voice_selection(self):
        speaker = Mock()
        with patch.object(voice_profiles, "configured_cached_speaker", return_value=speaker) as choose, \
                patch("data_collection.Camera.recognition_voice_feedback.SapiLocalVoice") as recognizer:
            voice_profiles.configured_local_recognizer(enable=True, language="en-US")
        choose.assert_called_once_with(enable=True, profile=None, language="en-US")
        recognizer.assert_called_once_with(enable_local_voice=True, language="en-US", wav_resolver=speaker.resolve,
            question_preparer=speaker.prepare_question,question_ready=speaker.resolve,question_poller=speaker.poll)
        speaker.resolve.assert_not_called()

    def test_cloud_preview_factory_forwards_english_without_starting_capture_or_api(self):
        from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
        cached = Mock()
        recognizer = Mock()
        with patch.object(voice_profiles, "configured_cached_speaker", return_value=cached) as choose, \
                patch("data_collection.Camera.recognition_cloud_voice.CloudVoiceFeedback", return_value=recognizer) as cloud, \
                patch("data_collection.Camera.recognition_voice_preview.VoiceFeedbackWorker"):
            LocalVoicePreviewFeedback(Mock(), enabled=True, voice_language="en-US",
                                      voice_backend="openai", allow_cloud_audio=True)
        choose.assert_called_once_with(enable=True, profile=None, language="en-US")
        self.assertEqual(cloud.call_args.kwargs["language"], "en-US")
        self.assertEqual(cloud.call_args.kwargs["speaker"], cached.speak)
        self.assertEqual(cloud.call_args.kwargs["speaker_preflight"], cached.resolve)
        recognizer.ask.assert_not_called()


class EnglishExactCacheTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.cache = Path(temporary.name) / "cache"
        self.english = CachedVoiceSpeaker(self.cache, profile_id="cosyvoice-english", profile=ENGLISH_PROFILE)

    def test_english_exact_text_round_trip_has_separate_profile_and_reference_identity(self):
        published = self.english.publish(ENGLISH_QUESTION, "en-US", pcm_question(),
            provenance={"fixture": "synthetic", "source_reference_sha256": "b" * 64})
        self.assertEqual(published["status"], "published")
        result = self.english.resolve(ENGLISH_QUESTION, language="en-US")
        self.assertEqual(result["status"], "ready")
        self.assertEqual(result["profile_id"], "cosyvoice-english")
        self.assertEqual(result["reference_sha256"], "b" * 64)
        self.assertEqual(result["wav_bytes"], pcm_question())
        identity = {"profile_id": "cosyvoice-english", "profile_version": "cosyvoice_english_v1",
                    "reference_sha256": "b" * 64, "language": "en-US", "text": ENGLISH_QUESTION}
        expected = hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False,
                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        self.assertEqual(result["cache_key"], expected)
        self.assertEqual(self.english.resolve(ENGLISH_QUESTION + " ", language="en-US")["status"], "unavailable")

    def test_changing_english_reference_or_version_never_adopts_the_previous_entry(self):
        self.assertEqual(self.english.publish(ENGLISH_QUESTION, "en-US", pcm_question())["status"], "published")
        for updates in ({"profile_version": "v2"}, {"reference_sha256": "c" * 64}):
            changed = CachedVoiceSpeaker(self.cache, profile_id="cosyvoice-english", profile={**ENGLISH_PROFILE, **updates})
            self.assertEqual(changed.resolve(ENGLISH_QUESTION, language="en-US")["reason"], "cache_missing")

    def test_c_bright_keeps_hard_english_denial_even_if_profile_claims_english(self):
        c = CachedVoiceSpeaker(self.cache, profile_id="c-bright",
            profile={**C_PROFILE, "supported_languages": ["zh-CN", "en-US", "en-GB"]})
        with patch.object(Path, "open", side_effect=AssertionError("C English may not read audio")):
            self.assertEqual(c.resolve(ENGLISH_QUESTION, language="en-US")["reason"], "c_bright_english_not_verified")
            self.assertEqual(c.resolve(ENGLISH_QUESTION, language="en-GB")["reason"], "c_bright_english_not_verified")
        self.assertFalse(self.cache.exists())

    def test_english_profile_cannot_claim_an_undeclared_language(self):
        for language in ("zh-CN", "en-GB"):
            self.assertEqual(self.english.resolve(ENGLISH_QUESTION, language=language)["status"], "unavailable")
        self.assertFalse(self.cache.exists())

    def test_disabled_english_resolution_never_reads_profile_or_audio(self):
        with patch.object(Path, "open", side_effect=AssertionError("Disabled means no reads")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("Disabled means no writes")):
            speaker = CachedVoiceSpeaker(self.cache, profile_id="cosyvoice-english",
                                         profile_root=Path("missing-profile"))
            self.assertEqual(speaker.resolve(ENGLISH_QUESTION, language="en-US", enable=False)["status"], "disabled")
            self.assertEqual(speaker.speak(ENGLISH_QUESTION, language="en-US")["status"], "disabled")


if __name__ == "__main__":
    unittest.main()
