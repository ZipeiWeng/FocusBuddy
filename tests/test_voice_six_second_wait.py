"""Six-second initial-answer wait: synthetic RAM PCM and injected stages."""
import unittest
from unittest.mock import Mock

import numpy as np

from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback, PreparedVoiceFeedback
from data_collection.Camera.voice_audio_capture import capture_bounded, prepare_capture_bounded, SAMPLE_RATE, MAX_TOTAL_SECONDS
from tests.test_voice_audio_capture import Clock, Frames, chunks, tone


def capture(values, **options):
    clock=Clock();source=Frames(chunks(values),clock)
    result=capture_bounded(enable=True,recorder=lambda **unused:source,clock=clock,**options)
    return result,clock,source


class SixSecondWaitTests(unittest.TestCase):
    def test_silence_waits_six_seconds_with_bounded_thirteen_second_worker(self):
        result,clock,source=capture(np.zeros(round(8*SAMPLE_RATE),np.int16))
        self.assertEqual(result['status'],'no_speech');self.assertIsNone(result['wav_bytes'])
        self.assertGreaterEqual(clock.now,6.);self.assertLessEqual(clock.now,6.1)
        self.assertEqual(result['quality']['answer_start_wait_seconds'],6.)
        self.assertEqual(result['quality']['total_deadline_seconds'],13.)
        self.assertEqual(MAX_TOTAL_SECONDS,13.);self.assertTrue(source.closed)

    def test_answer_near_end_of_wait_finishes_onset_check_without_chopping_start(self):
        values=np.concatenate([np.zeros(round(5.96*SAMPLE_RATE),np.int16),tone(.4),
                               np.zeros(round(1*SAMPLE_RATE),np.int16)])
        result,clock,source=capture(values)
        self.assertEqual(result['status'],'captured')
        self.assertTrue(result['speech_detected']);self.assertTrue(result['upload_eligible'])
        self.assertGreaterEqual(result['quality']['voiced_activity_seconds'],.38)
        self.assertLess(clock.now,8.);self.assertTrue(source.closed)
        self.assertLessEqual(result['duration_seconds'],5.)
        self.assertEqual(result['quality']['stop_reason'],'ending_silence')

    def test_wait_configuration_is_finite_bounded_and_disabled_opens_nothing(self):
        recorder=Mock();process=Mock()
        self.assertEqual(capture_bounded(start_wait_seconds=6.,recorder=recorder,process_runner=process)['status'],'disabled')
        self.assertEqual(prepare_capture_bounded(start_wait_seconds=6.,popen_factory=process).prepare_status()['status'],'disabled')
        recorder.assert_not_called();process.assert_not_called()
        for invalid in (True,.11,6.001,float('nan'),float('inf')):
            with self.subTest(value=invalid),self.assertRaises(ValueError):capture_bounded(start_wait_seconds=invalid)
            with self.subTest(cloud=invalid),self.assertRaises(ValueError):CloudVoiceFeedback(answer_start_wait_seconds=invalid)

    def test_offline_reply_stays_open_across_a_pause_in_a_long_answer(self):
        values = np.concatenate([np.zeros(round(5.6*SAMPLE_RATE),np.int16), tone(2.),
            np.zeros(SAMPLE_RATE,np.int16), tone(4.), np.zeros(2*SAMPLE_RATE,np.int16)])
        result, clock, source = capture(values, local_only=True, max_seconds=12., silence_after_seconds=1.5)
        self.assertEqual(result["status"], "captured")
        self.assertEqual(result["quality"]["stop_reason"], "ending_silence")
        self.assertEqual(result["quality"]["answer_start_wait_seconds"], 6.)
        self.assertGreater(result["duration_seconds"], 6.)
        self.assertGreater(clock.now, 12.)
        self.assertTrue(source.closed)

    def test_offline_truncated_turn_does_not_decode_incomplete_answer(self):
        decoder = Mock()
        speaker = Mock(return_value={"status":"completed"})
        audio = {"status":"captured", "speech_detected":True, "upload_eligible":True,
                 "wav_bytes":b"test", "quality":{"stop_reason":"max_audio_duration"}}
        recorder = Mock(return_value=audio)
        voice = PreparedVoiceFeedback(enable=True, capture_seconds=12., local_transcriber=decoder,
                                      speaker=speaker, capture=recorder)
        outcome = voice.ask("What is it?")
        self.assertEqual(outcome["capture_status"], "incomplete_utterance")
        self.assertFalse(outcome["network_request_attempted"])
        self.assertFalse(recorder.call_args.kwargs["ready_tone"])
        self.assertIsNone(audio["wav_bytes"])
        decoder.transcribe.assert_not_called()

    def test_cloud_default_english_and_six_second_wait_are_passed_to_capture(self):
        recorded=Mock(return_value={'status':'no_speech'});speaker=Mock(return_value={'status':'completed'});client=Mock()
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=recorded,client=client)
        result=voice.ask('Is that a speaker?')
        self.assertEqual(result['status'],'unheard');client.transcribe.assert_not_called()
        self.assertEqual(speaker.call_args.kwargs['language'],'en-US')
        self.assertEqual(recorded.call_args.kwargs['start_wait_seconds'],6.)
        self.assertEqual(recorded.call_args.kwargs['max_seconds'],5.)
        override=CloudVoiceFeedback(speaker=speaker,capture=recorded,answer_start_wait_seconds=4.)
        self.assertEqual(override.answer_start_wait_seconds,4.)

    def test_entire_prepared_stage_budget_is_reserved_before_any_audio(self):
        handle=Mock();handle.wait_ready.return_value={'status':'ready'};handle.capture.return_value={'status':'no_speech'}
        preparer=Mock(return_value=handle);speaker=Mock(return_value={'status':'completed'});client=Mock()
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture=Mock(),
                                 capture_preparer=preparer,client=client)
        for too_short in (35.,36.):
            result=voice.ask('question',timeout_seconds=too_short)
            self.assertEqual(result['reason'],'insufficient_turn_deadline')
        preparer.assert_not_called();speaker.assert_not_called();client.transcribe.assert_not_called()
        self.assertEqual(voice.ask('question')['status'],'unheard')
        self.assertEqual(preparer.call_args.kwargs['start_wait_seconds'],6.)
        self.assertFalse(preparer.call_args.kwargs['ready_tone'])

    def test_default_forty_second_turn_can_complete_all_full_stage_bounds(self):
        clock=Clock();handle=Mock();recorded={'status':'captured','upload_eligible':True,
                'speech_detected':True,'wav_bytes':b'synthetic no real audio'}
        def ready(**unused):clock.now+=3.;return {'status':'ready'}
        def say(*unused,**options):clock.now+=8.;return {'status':'completed'}
        def listen():clock.now+=13.;return recorded
        def transcribe(*unused,**options):clock.now+=12.;return {'status':'transcribed','text':'yes','confidence':None}
        handle.wait_ready.side_effect=ready;handle.capture.side_effect=listen
        client=Mock();client.transcribe.side_effect=transcribe
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=say,capture=Mock(),
                                 capture_preparer=Mock(return_value=handle),client=client,clock=clock)
        result=voice.ask('question')
        self.assertEqual(result['status'],'transcribed');self.assertEqual(clock.now,36.)
        self.assertIsNone(recorded['wav_bytes']);client.transcribe.assert_called_once()


if __name__=='__main__':unittest.main()
