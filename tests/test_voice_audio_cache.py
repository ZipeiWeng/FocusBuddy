"""Synthetic PCM only; no models, actual speaker, microphone or API."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
from data_collection.Camera.ai_pose_paths import local_path


PROFILE = {"profile_id": "c-bright", "profile_version": "c_bright_v1",
           "reference_sha256": "a" * 64, "supported_languages": ["zh-CN"],
           "cache_directory": "cache", "english_accent_verified": False}
QUESTION = "那是扬声器吗？"


def wav_bytes(seconds=.2, rate=24000, channels=1, width=2, sample=1200):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(width)
        audio.setframerate(rate)
        value = struct.pack("<h", sample) if width == 2 else bytes(width)
        audio.writeframes(value * round(seconds * rate) * channels)
    return buffer.getvalue()


class VoiceAudioCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.cache = self.root / "cache_not_created"
        self.speaker = CachedVoiceSpeaker(self.cache, profile=PROFILE)

    def test_constructor_and_disabled_calls_do_not_touch_profile_or_audio_or_create_dirs(self):
        absent = self.root / "absent_profile"
        with patch.object(Path, "open", side_effect=AssertionError("No profile/audio reads")), \
                patch.object(Path, "mkdir", side_effect=AssertionError("No directories")):
            speaker = CachedVoiceSpeaker(self.cache, profile_root=absent)
            self.assertEqual(speaker.resolve(QUESTION, enable=False)["status"], "disabled")
            self.assertEqual(speaker.speak(QUESTION)["status"], "disabled")
        self.assertFalse(self.cache.exists())

    def test_default_relative_cache_and_profile_load_are_lazy(self):
        profile_root = self.root / "profile"
        speaker = CachedVoiceSpeaker(profile_root=profile_root)
        self.assertFalse(profile_root.exists())
        self.assertEqual(speaker.resolve(QUESTION)["reason"], "voice_profile_unavailable")
        profile_root.mkdir()
        (profile_root / "profile.json").write_text(json.dumps(PROFILE), encoding="utf-8")
        result = speaker.publish(QUESTION, "zh-CN", wav_bytes())
        self.assertEqual(result["status"], "published")
        self.assertTrue(Path(result["audio_path"]).is_relative_to(local_path(profile_root / "cache")))
        self.assertEqual(speaker.resolve(QUESTION)["status"], "ready")

    def test_exact_canonical_identity_and_validated_audio_round_trip(self):
        payload = wav_bytes()
        published = self.speaker.publish(QUESTION, "zh-CN", payload, {"fixture": "synthetic"})
        identity = {"profile_id": "c-bright", "profile_version": "c_bright_v1",
                    "reference_sha256": "a" * 64, "language": "zh-CN", "text": QUESTION}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
        self.assertEqual(published["cache_key"], key)
        resolved = self.speaker.resolve(QUESTION)
        self.assertEqual(resolved["status"], "ready")
        self.assertEqual(resolved["wav_bytes"], payload)
        self.assertEqual(resolved["duration_seconds"], .2)
        self.assertEqual(resolved["audio_sha256"], hashlib.sha256(payload).hexdigest())
        for different in ("那是水瓶吗？", QUESTION + " ", QUESTION.replace("？", "?")):
            self.assertEqual(self.speaker.resolve(different)["reason"], "cache_missing")

    def test_utf8_bom_profiles_and_metadata_are_accepted(self):
        profile_root = self.root / "bom_profile"
        profile_root.mkdir()
        (profile_root / "profile.json").write_text(json.dumps(PROFILE), encoding="utf-8-sig")
        speaker = CachedVoiceSpeaker(profile_root=profile_root)
        published = speaker.publish(QUESTION, "zh-CN", wav_bytes())
        self.assertEqual(published["status"], "published")
        metadata_path = Path(published["metadata_path"])
        metadata_path.write_bytes(b"\xef\xbb\xbf" + metadata_path.read_bytes())
        self.assertEqual(speaker.resolve(QUESTION)["status"], "ready")

    def test_profile_version_and_reference_changes_cannot_reuse_old_audio(self):
        published = self.speaker.publish(QUESTION, "zh-CN", wav_bytes())
        original = Path(published["audio_path"]).read_bytes()
        for updates in ({"profile_version": "v2"}, {"reference_sha256": "b" * 64}):
            changed = CachedVoiceSpeaker(self.cache, profile={**PROFILE, **updates})
            result = changed.resolve(QUESTION)
            self.assertEqual(result["reason"], "cache_missing")
            self.assertNotEqual(result["cache_key"], published["cache_key"])
        self.assertEqual(Path(published["audio_path"]).read_bytes(), original)

    def test_english_is_not_verified_even_if_profile_lists_it(self):
        speaker = CachedVoiceSpeaker(self.cache, profile={**PROFILE, "supported_languages": ["zh-CN", "en-US", "en-GB"]})
        with patch.object(Path, "open", side_effect=AssertionError("English must not read audio")):
            for language in ("en-US", "en-GB"):
                self.assertEqual(speaker.resolve("Is that a speaker?", language)["reason"], "c_bright_english_not_verified")
        self.assertEqual(speaker.publish("hello", "en-US", wav_bytes())["reason"], "c_bright_english_not_verified")
        self.assertFalse(self.cache.exists())

    def test_invalid_audio_never_creates_cache(self):
        bad_audio = [b"not audio", wav_bytes(rate=16000), wav_bytes(channels=2),
                     wav_bytes(width=1), wav_bytes(seconds=8.01), wav_bytes()[:-20]]
        for payload in bad_audio:
            self.assertEqual(self.speaker.publish(QUESTION, "zh-CN", payload)["reason"], "invalid_cache_publication")
        self.assertFalse(self.cache.exists())

    def test_shorter_call_deadline_does_not_play_longer_cached_audio(self):
        self.speaker.publish(QUESTION, "zh-CN", wav_bytes(seconds=.3))
        self.assertEqual(self.speaker.resolve(QUESTION, max_duration_seconds=.2)["reason"], "cached_audio_too_long")
        with patch("data_collection.Camera.voice_audio_capture.speak_local") as player:
            self.assertEqual(self.speaker.speak(QUESTION, enable=True, timeout_seconds=.2)["reason"], "cached_audio_too_long")
            player.assert_not_called()

    def test_playback_reserves_startup_margin_before_starting_sound(self):
        self.speaker.publish(QUESTION, "zh-CN", wav_bytes(seconds=7.8))
        self.assertEqual(self.speaker.resolve(QUESTION)["status"], "ready")
        with patch("data_collection.Camera.voice_audio_capture.speak_local",
                   return_value={"status": "completed"}) as player:
            self.assertEqual(self.speaker.speak(QUESTION, enable=True)["reason"], "cached_audio_too_long")
            player.assert_not_called()
            self.assertEqual(self.speaker.speak(QUESTION, enable=True, timeout_seconds=8.5)["status"], "completed")
            player.assert_called_once()

    def test_long_cache_is_rejected_before_cloud_microphone_preparation(self):
        from unittest.mock import Mock
        from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
        self.speaker.publish(QUESTION, "zh-CN", wav_bytes(seconds=7.8))
        preparer, client = Mock(), Mock()
        voice = CloudVoiceFeedback(enable=True, allow_cloud_audio=True, client=client, language="zh-CN",
            speaker=self.speaker.speak, speaker_preflight=self.speaker.resolve,
            capture_preparer=preparer)
        result = voice.ask(QUESTION)
        self.assertEqual(result["reason"], "cached_audio_too_long")
        self.assertFalse(result["network_request_attempted"])
        preparer.assert_not_called()
        client.transcribe.assert_not_called()

    def test_long_cache_can_use_only_the_announced_configured_system_fallback(self):
        from data_collection.Camera.voice_profiles import SelectedVoiceSpeaker
        self.speaker.publish(QUESTION, "zh-CN", wav_bytes(seconds=7.8))
        voice = SelectedVoiceSpeaker(self.speaker, system_fallback=True)
        with patch("builtins.print") as notice, patch("data_collection.Camera.voice_audio_capture.speak_local",
                return_value={"status": "completed"}) as player:
            result = voice.speak(QUESTION, enable=True)
        self.assertEqual(result["profile_id"], "system")
        self.assertEqual(result["fallback_reason"], "cached_audio_too_long")
        notice.assert_called_once()
        player.assert_called_once_with(QUESTION, language="zh-CN", enable=True, timeout_seconds=8.)

    def test_audio_hash_and_metadata_tampering_fail_closed(self):
        published = self.speaker.publish(QUESTION, "zh-CN", wav_bytes())
        audio_path, metadata_path = Path(published["audio_path"]), Path(published["metadata_path"])
        original = audio_path.read_bytes()
        audio_path.write_bytes(wav_bytes(sample=1300))
        self.assertEqual(self.speaker.resolve(QUESTION)["reason"], "cache_hash_mismatch")
        audio_path.write_bytes(original)
        metadata = json.loads(metadata_path.read_text())
        metadata["text"] = "另一句话"
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        self.assertEqual(self.speaker.resolve(QUESTION)["reason"], "cache_profile_mismatch")

    def test_publish_never_overwrites_an_existing_entry(self):
        first = self.speaker.publish(QUESTION, "zh-CN", wav_bytes(), {"source": "first"})
        metadata_path = Path(first["metadata_path"])
        original = metadata_path.read_bytes()
        again = self.speaker.publish(QUESTION, "zh-CN", wav_bytes(), {"source": "second"})
        self.assertEqual(again["status"], "already_published")
        self.assertEqual(metadata_path.read_bytes(), original)
        conflict = self.speaker.publish(QUESTION, "zh-CN", wav_bytes(sample=1300))
        self.assertEqual(conflict["reason"], "immutable_cache_conflict")
        self.assertEqual(metadata_path.read_bytes(), original)
        self.assertEqual(self.speaker.resolve(QUESTION)["wav_bytes"], wav_bytes())

    def test_atomic_directory_commit_hides_half_written_publication(self):
        import os
        original_rename = os.rename
        observations = []
        def inspect_commit(source, target):
            observations.append(self.speaker.resolve(QUESTION)["reason"])
            self.assertTrue((Path(source) / "audio.wav").is_file())
            self.assertTrue((Path(source) / "metadata.json").is_file())
            return original_rename(source, target)
        with patch("data_collection.Camera.voice_audio_cache.os.rename", side_effect=inspect_commit):
            result = self.speaker.publish(QUESTION, "zh-CN", wav_bytes())
        self.assertEqual(result["status"], "published")
        self.assertEqual(observations, ["cache_missing"])
        self.assertEqual(self.speaker.resolve(QUESTION)["status"], "ready")

    def test_concurrent_same_key_publishes_once_without_partial_files(self):
        with ThreadPoolExecutor(max_workers=5) as pool:
            results = list(pool.map(lambda _: self.speaker.publish(QUESTION, "zh-CN", wav_bytes()), range(5)))
        statuses = [result["status"] for result in results]
        self.assertEqual(statuses.count("published"), 1)
        self.assertEqual(statuses.count("already_published"), 4)
        self.assertEqual(self.speaker.resolve(QUESTION)["status"], "ready")
        self.assertFalse(list(self.cache.rglob("*.tmp")))
        self.assertFalse(list(self.cache.rglob("*.lock")))

    def test_incomplete_existing_entry_is_not_adopted_or_replaced(self):
        missing = self.speaker.resolve(QUESTION)
        entry = self.cache / "c-bright" / missing["cache_key"]
        entry.mkdir(parents=True)
        (entry / "audio.wav").write_bytes(wav_bytes())
        self.assertEqual(self.speaker.resolve(QUESTION)["reason"], "cache_incomplete")
        self.assertEqual(self.speaker.publish(QUESTION, "zh-CN", wav_bytes())["reason"], "immutable_cache_conflict")
        self.assertFalse((entry / "metadata.json").exists())

    def test_speak_only_passes_the_exact_validated_audio_and_never_synthesizes_a_miss(self):
        self.speaker.publish(QUESTION, "zh-CN", wav_bytes())
        with patch("data_collection.Camera.voice_audio_capture.speak_local", return_value={"status": "completed", "api_calls": 0}) as player:
            result = self.speaker.speak(QUESTION, enable=True)
            player.assert_called_once_with(QUESTION, language="zh-CN", enable=True, timeout_seconds=8., wav_bytes=wav_bytes())
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["audio_source"], "exact_text_cache")
            self.assertNotIn("wav_bytes", result)
            player.reset_mock()
            self.assertEqual(self.speaker.speak("那是手机吗？", enable=True)["reason"], "cache_missing")
            self.assertEqual(self.speaker.speak(QUESTION)["status"], "disabled")
            player.assert_not_called()

    def test_invalid_arguments_are_unavailable_and_do_not_create_files(self):
        for question in (None, "", " " * 3, "x" * 241, "\ud800"):
            self.assertEqual(self.speaker.resolve(question)["status"], "unavailable")
        for duration in (0, -1, float("nan"), 9, True):
            self.assertEqual(self.speaker.resolve(QUESTION, max_duration_seconds=duration)["reason"], "invalid_duration_limit")
        with self.assertRaises(ValueError):
            CachedVoiceSpeaker(self.cache, profile_id="../escape")
        self.assertFalse(self.cache.exists())


if __name__ == "__main__":
    unittest.main()
