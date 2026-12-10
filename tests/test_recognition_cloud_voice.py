"""No real audio/API: event-level glue and opt-in budget contracts."""
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
from data_collection.Camera.live_yolo import get_args


class Clock:
    def __init__(self):self.now=0.
    def __call__(self):return self.now


class CloudVoiceGlueTests(unittest.TestCase):
    def test_default_or_missing_cloud_consent_never_speaks_records_or_calls(self):
        for options in ({},{"enable":True},{"allow_cloud_audio":True}):
            speaker,capture,client=Mock(),Mock(),Mock()
            voice=CloudVoiceFeedback(speaker=speaker,capture=capture,client=client,**options)
            self.assertEqual(voice.ask("question")["status"],"unavailable")
            speaker.assert_not_called();capture.assert_not_called();client.transcribe.assert_not_called()

    def test_single_question_uses_local_speech_then_one_ram_capture_and_one_call(self):
        order=[]
        def speak(*args,**kwargs):order.append("speak");return {"status":"completed"}
        recorded={"status":"captured","speech_detected":True,"upload_eligible":True,"wav_bytes":b"synthetic bytes"}
        def capture(**kwargs):
            order.append("capture");self.assertLessEqual(kwargs["max_seconds"],5)
            self.assertTrue(kwargs["ready_tone"]);return recorded
        client=Mock()
        def transcribe(*args,**kwargs):order.append("api");return {"status":"transcribed","confidence":None,"text":"是的"}
        client.transcribe.side_effect=transcribe
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speak,capture=capture,client=client)
        self.assertIsNone(voice.ask("问题")["confidence"])
        self.assertEqual(order,["speak","capture","api"])
        client.transcribe.assert_called_once_with(b"synthetic bytes",speech_detected=True)
        self.assertIsNone(recorded["wav_bytes"])

    def test_silence_capture_failure_and_question_failure_never_upload(self):
        client=Mock()
        for captured in ({"status":"no_speech"},{"status":"timeout"},
                {"status":"captured","speech_detected":True,"upload_eligible":False,"wav_bytes":b"not used"}):
            voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,client=client,
                speaker=Mock(return_value={"status":"completed"}),capture=Mock(return_value=captured))
            self.assertEqual(voice.ask("question")["status"],"unheard")
        capture=Mock()
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,client=client,
            speaker=Mock(return_value={"status":"timeout"}),capture=capture)
        self.assertEqual(voice.ask("question")["status"],"unavailable")
        capture.assert_not_called();client.transcribe.assert_not_called()

    def test_configuration_cannot_silently_raise_speech_budget(self):
        for options in ({"daily_usd":.02},{"hourly_calls":11},{"daily_calls":21},{"capture_seconds":6}):
            with self.assertRaises(ValueError):CloudVoiceFeedback(**options)

    def test_short_second_turn_deadline_never_speaks_captures_or_uploads(self):
        speaker,capture,client=Mock(),Mock(),Mock();clock=Clock()
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=capture,client=client,clock=clock)
        for remaining in (1.,6.,20.,29.9):
            with self.subTest(remaining=remaining):
                result=voice.ask("Which-one clarification",timeout_seconds=remaining)
                self.assertEqual(result["status"],"timeout")
                self.assertEqual(result["reason"],"insufficient_turn_deadline")
                self.assertFalse(result["network_request_attempted"])
        speaker.assert_not_called();capture.assert_not_called();client.transcribe.assert_not_called()

    def test_tts_overrun_stops_before_capture_and_api_without_changing_caps(self):
        clock=Clock();capture=Mock();client=Mock()
        def speaker(*args,**options):
            self.assertEqual(options["timeout_seconds"],8.)
            clock.now+=16.;return {"status":"completed"}
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=capture,client=client,clock=clock)
        result=voice.ask("question")
        self.assertEqual(result["reason"],"insufficient_capture_deadline")
        capture.assert_not_called();client.transcribe.assert_not_called()
        self.assertEqual((voice.daily_usd,voice.hourly_calls,voice.daily_calls),(.01,10,20))

    def test_capture_overrun_clears_audio_and_never_starts_http(self):
        clock=Clock();recorded={"status":"captured","speech_detected":True,"upload_eligible":True,"wav_bytes":b"synthetic"}
        def speaker(*args,**options):clock.now+=2.;return {"status":"completed"}
        def capture(**options):
            self.assertEqual(options["max_seconds"],5.)
            self.assertEqual(options["start_wait_seconds"],6.)
            clock.now+=27.;return recorded
        client=Mock();voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=capture,client=client,clock=clock)
        result=voice.ask("question")
        self.assertEqual(result["reason"],"insufficient_http_deadline")
        self.assertIsNone(recorded["wav_bytes"]);client.transcribe.assert_not_called()

    def test_default_turn_can_complete_full_bounds_and_transport_overrun_is_not_adopted(self):
        for http_seconds,expected in ((12.,"transcribed"),(21.,"timeout")):
            clock=Clock();recorded={"status":"captured","speech_detected":True,"upload_eligible":True,"wav_bytes":b"synthetic"}
            def speaker(*args,**options):clock.now+=8.;return {"status":"completed"}
            def capture(**options):clock.now+=12.;return recorded
            client=Mock()
            def transcribe(*args,**options):
                clock.now+=http_seconds
                return {"status":"transcribed","confidence":None,"text":"yes","network_request_attempted":True,
                    "model":"mock-transcriber","request_id":"request","usage":{"seconds":1},"estimated_cost_usd":.00015}
            client.transcribe.side_effect=transcribe
            voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=capture,client=client,clock=clock)
            result=voice.ask("question")
            with self.subTest(http_seconds=http_seconds):
                self.assertEqual(result["status"],expected)
                self.assertEqual(client.transcribe.call_count,1)
                self.assertIsNone(recorded["wav_bytes"])
                if expected=="timeout":
                    self.assertNotIn("text",result)
                    self.assertTrue(result["network_request_attempted"])
                    self.assertEqual(result["estimated_cost_usd"],.00015)

    def test_camera_cli_requires_audio_consent_separate_from_image_consent(self):
        base=["--ai-verification","mock","--verification-comparison","--verification-operational-policy","local_then_ai",
            "--ai-scene-discovery","--local-voice-feedback","--voice-backend","openai"]
        import contextlib,io
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):get_args(base)
        args=get_args([*base,"--allow-cloud-audio"])
        self.assertTrue(args.allow_cloud_audio)
        self.assertFalse(args.allow_cloud_vision)
        self.assertEqual(args.voice_daily_usd,.01)


if __name__=="__main__":unittest.main()
