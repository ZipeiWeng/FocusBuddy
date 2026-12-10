"""Prepared microphone handoff using mocks only; no audio, process or API."""
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback


def captured():
    return {"status":"captured","speech_detected":True,"upload_eligible":True,
            "wav_bytes":b"mock ram-only wav","quality":{"speech_seconds":.8}}


class CloudVoicePreparationTests(unittest.TestCase):
    def test_remaining_turn_budget_includes_preparation_before_any_audio(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice()
        result=voice.ask("question",timeout_seconds=32.)
        self.assertEqual(result["status"],"timeout")
        preparer.assert_not_called();speaker.assert_not_called();client.transcribe.assert_not_called()

    def setup_voice(self,*,ready=None,recorded=None,spoken=None):
        handle=Mock(spec=["wait_ready","capture","close"])
        handle.wait_ready.return_value={"status":"ready"} if ready is None else ready
        handle.capture.return_value=captured() if recorded is None else recorded
        preparer=Mock(return_value=handle)
        speaker=Mock(return_value={"status":"completed"} if spoken is None else spoken)
        legacy_capture=Mock(side_effect=AssertionError("Prepared answers must not use legacy cold capture"))
        client=Mock()
        client.transcribe.return_value={"status":"transcribed","text":"yes","confidence":None}
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,
            capture=legacy_capture,capture_preparer=preparer,client=client)
        return voice,preparer,handle,speaker,legacy_capture,client

    def test_ready_before_tts_then_immediate_capture_uses_same_handle_without_second_startup_or_tone(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice()
        order=[]
        recorded=captured()
        preparer.side_effect=lambda **options:(order.append("prepare") or handle)
        handle.wait_ready.side_effect=lambda **options:(order.append("ready") or {"status":"ready"})
        def say(*args,**options):
            self.assertEqual(order,["prepare","ready"])
            order.extend(("tts_start","tts_completed"))
            return {"status":"completed"}
        speaker.side_effect=say
        def capture_now():
            self.assertEqual(order[-1],"tts_completed")
            order.append("capture")
            return recorded
        handle.capture.side_effect=capture_now
        handle.close.side_effect=lambda:order.append("close")
        def transcribe(*args,**options):
            self.assertEqual(order[-1],"close")
            order.append("api")
            return {"status":"transcribed","text":"yes","confidence":None}
        client.transcribe.side_effect=transcribe
        self.assertEqual(voice.ask("question")["status"],"transcribed")
        self.assertEqual(order,["prepare","ready","tts_start","tts_completed","capture","close","api"])
        preparer.assert_called_once_with(enable=True,max_seconds=5.,start_wait_seconds=6.,ready_tone=False,
                                         energy_threshold=.012)
        handle.wait_ready.assert_called_once()
        self.assertGreater(handle.wait_ready.call_args.kwargs["timeout_seconds"],0)
        self.assertLessEqual(handle.wait_ready.call_args.kwargs["timeout_seconds"],3.)
        handle.capture.assert_called_once_with()
        handle.close.assert_called_once_with()
        legacy.assert_not_called()
        client.transcribe.assert_called_once_with(b"mock ram-only wav",speech_detected=True)
        self.assertIsNone(recorded["wav_bytes"])

    def test_not_ready_closes_handle_without_speaking_or_uploading(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice(ready={"status":"unavailable"})
        result=voice.ask("question")
        self.assertEqual(result["reason"],"capture_preparation_unavailable")
        self.assertFalse(result["network_request_attempted"])
        handle.close.assert_called_once_with()
        speaker.assert_not_called();handle.capture.assert_not_called();legacy.assert_not_called()
        client.transcribe.assert_not_called()

    def test_preparation_wait_exception_still_closes_existing_handle(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice()
        handle.wait_ready.side_effect=RuntimeError("mock preparation failed")
        with self.assertRaises(RuntimeError):voice.ask("question")
        handle.close.assert_called_once_with()
        speaker.assert_not_called();handle.capture.assert_not_called();client.transcribe.assert_not_called()

    def test_tts_failure_or_exception_closes_without_capture_or_request(self):
        for raises in (False,True):
            with self.subTest(raises=raises):
                voice,preparer,handle,speaker,legacy,client=self.setup_voice(spoken={"status":"timeout"})
                if raises:
                    speaker.side_effect=RuntimeError("mock tts failed")
                    with self.assertRaises(RuntimeError):voice.ask("question")
                else:
                    self.assertEqual(voice.ask("question")["reason"],"local_question_unavailable")
                handle.close.assert_called_once_with()
                handle.capture.assert_not_called();legacy.assert_not_called();client.transcribe.assert_not_called()

    def test_silent_prepared_capture_closes_and_never_starts_transcription(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice(recorded={
            "status":"no_speech","speech_detected":False,"upload_eligible":False})
        result=voice.ask("question")
        self.assertEqual(result["status"],"unheard")
        self.assertFalse(result["network_request_attempted"])
        handle.capture.assert_called_once_with();handle.close.assert_called_once_with()
        client.transcribe.assert_not_called();legacy.assert_not_called()

    def test_capture_exception_closes_without_request_or_retry(self):
        voice,preparer,handle,speaker,legacy,client=self.setup_voice()
        handle.capture.side_effect=RuntimeError("mock capture failed")
        with self.assertRaises(RuntimeError):voice.ask("question")
        preparer.assert_called_once();handle.capture.assert_called_once_with();handle.close.assert_called_once_with()
        client.transcribe.assert_not_called();legacy.assert_not_called()

    def test_api_exception_has_already_closed_handle_and_clears_audio_without_retry(self):
        recorded=captured()
        voice,preparer,handle,speaker,legacy,client=self.setup_voice(recorded=recorded)
        def fail(*args,**options):
            handle.close.assert_called_once_with()
            raise RuntimeError("mock request failed")
        client.transcribe.side_effect=fail
        with self.assertRaises(RuntimeError):voice.ask("question")
        preparer.assert_called_once();handle.capture.assert_called_once_with();handle.close.assert_called_once_with()
        client.transcribe.assert_called_once_with(b"mock ram-only wav",speech_detected=True)
        self.assertIsNone(recorded["wav_bytes"])
        legacy.assert_not_called()


if __name__=="__main__":unittest.main()
