"""Calibrated capture-floor plumbing using RAM audio and mocks only."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from data_collection.Camera.verification_runtime import VerificationRuntime
from data_collection.Camera.voice_audio_capture import capture_bounded, SAMPLE_RATE
from tests.test_voice_audio_capture import Clock, Frames, chunks, tone


def synthetic_capture(values, **options):
    clock=Clock();source=Frames(chunks(values),clock)
    return capture_bounded(recorder=lambda **unused:source,clock=clock,**options)


class VoiceEnergyThresholdTests(unittest.TestCase):
    def test_unchanged_default_and_explicit_cli_floor_without_side_effects(self):
        self.assertEqual(get_args([]).voice_energy_threshold,.012)
        self.assertEqual(get_args(['--voice-energy-threshold','.002']).voice_energy_threshold,.002)
        self.assertEqual(get_args(['--voice-energy-threshold','.0005']).voice_energy_threshold,.0005)
        for invalid in ('nan','inf','0','.00049','.05001'):
            with self.subTest(invalid=invalid),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                get_args(['--voice-energy-threshold',invalid])

    def test_high_level_config_rejects_invalid_values_even_when_disabled(self):
        for value in (True,None,float('nan'),float('inf'),.00049,.05001):
            with self.subTest(value=value),self.assertRaises(ValueError):
                CloudVoiceFeedback(voice_energy_threshold=value)
            with self.subTest(preview=value),self.assertRaises(ValueError):
                LocalVoicePreviewFeedback(Mock(),voice_energy_threshold=value,recognizer=Mock())
        speaker,capture,client=Mock(),Mock(),Mock()
        voice=CloudVoiceFeedback(voice_energy_threshold=.002,speaker=speaker,capture=capture,client=client)
        self.assertEqual(voice.ask('question')['status'],'unavailable')
        speaker.assert_not_called();capture.assert_not_called();client.transcribe.assert_not_called()

    def test_default_and_override_reach_direct_capture_without_changing_turn_bounds(self):
        for supplied,expected in (({},.012),({'voice_energy_threshold':.002},.002)):
            capture=Mock(return_value={'status':'no_speech'});client=Mock()
            voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=Mock(return_value={'status':'completed'}),
                                     capture=capture,client=client,**supplied)
            result=voice.ask('question')
            self.assertEqual(result['status'],'unheard');client.transcribe.assert_not_called()
            self.assertEqual(capture.call_args.kwargs,{'enable':True,'max_seconds':5.,'start_wait_seconds':6.,
                                                     'ready_tone':True,'energy_threshold':expected})
            self.assertEqual((voice.daily_usd,voice.hourly_calls,voice.daily_calls),(.01,10,20))

    def test_prepared_capture_receives_override_before_tts_and_remains_without_cue(self):
        handle=Mock();handle.wait_ready.return_value={'status':'ready'};handle.capture.return_value={'status':'no_speech'}
        preparer=Mock(return_value=handle);client=Mock();order=[]
        handle.wait_ready.side_effect=lambda **unused:order.append('ready') or {'status':'ready'}
        speaker=Mock(side_effect=lambda *args,**unused:order.append('speak') or {'status':'completed'})
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,speaker=speaker,capture_preparer=preparer,
                                capture=Mock(),client=client,voice_energy_threshold=.002)
        self.assertEqual(voice.ask('question')['status'],'unheard')
        self.assertEqual(order,['ready','speak'])
        self.assertEqual(preparer.call_args.kwargs,{'enable':True,'max_seconds':5.,'start_wait_seconds':6.,
                                                  'ready_tone':False,'energy_threshold':.002})
        handle.capture.assert_called_once_with();handle.close.assert_called_once();client.transcribe.assert_not_called()

    def test_preview_passes_override_to_cloud_factory(self):
        with patch('data_collection.Camera.voice_profiles.configured_cached_speaker',return_value=None), \
             patch('data_collection.Camera.recognition_cloud_voice.CloudVoiceFeedback') as cloud, \
             patch('data_collection.Camera.recognition_voice_preview.VoiceFeedbackWorker'):
            preview=LocalVoicePreviewFeedback(Mock(),enabled=False,voice_backend='openai',allow_cloud_audio=True,
                                              voice_energy_threshold=.002)
            self.assertEqual(preview.voice_energy_threshold,.002)
            self.assertEqual(cloud.call_args.kwargs['voice_energy_threshold'],.002)
            self.assertFalse(cloud.call_args.kwargs['enable'])

    def test_runtime_passes_actual_cli_value_to_preview_factory(self):
        args=get_args(['--ai-verification','mock','--verification-comparison','--verification-operational-policy','local_then_ai',
            '--ai-scene-discovery','--local-voice-feedback','--voice-backend','openai','--allow-cloud-audio',
            '--voice-energy-threshold','.002'])
        with tempfile.TemporaryDirectory() as temp, \
             patch('data_collection.Camera.ai_scene_discovery.AiSceneDiscoveryRegistry'), \
             patch('data_collection.Camera.recognition_memory.RecognitionMemory'), \
             patch('data_collection.Camera.ai_discovery_memory.AiDiscoveryMemoryAdapter'), \
             patch('data_collection.Camera.verified_feedback_bridge.VerifiedFeedbackBridge'), \
             patch('data_collection.Camera.voice_interaction_gate.InteractionQuestionGate'), \
             patch('data_collection.Camera.recognition_voice_preview.LocalVoicePreviewFeedback') as preview:
            VerificationRuntime(args,Path(temp),engine=Mock())
            self.assertEqual(preview.call_args.kwargs['voice_energy_threshold'],.002)

    def test_quiet_activity_requires_explicit_override_and_stays_not_ground_truth(self):
        # A short synthetic tone is an acoustic proxy, not proof of human speech.
        noise=np.random.default_rng(4).normal(0,.0003*32768,round(.2*SAMPLE_RATE)).astype(np.int16)
        values=np.concatenate([noise,tone(.4,.006),np.zeros(round(1.*SAMPLE_RATE),np.int16)])
        default=synthetic_capture(values,enable=True)
        self.assertEqual(default['status'],'no_speech');self.assertIsNone(default['wav_bytes'])
        calibrated=synthetic_capture(values,enable=True,energy_threshold=.002)
        self.assertEqual(calibrated['status'],'captured');self.assertTrue(calibrated['upload_eligible'])
        self.assertTrue(calibrated['quality']['audio_activity_is_not_proof_of_speech'])
        self.assertTrue(calibrated['quality']['non_speech_noise_possible'])
        self.assertEqual(calibrated['quality']['activity_rms_threshold'],.002)
        self.assertEqual(calibrated['api_calls'],0);self.assertTrue(calibrated['no_audio_saved'])

    def test_lower_floor_still_rejects_stable_room_noise_and_never_uploads(self):
        # Adaptive initial noise floor, minimum duration, clipping and stream
        # safeguards are unchanged; this fixture exercises stable background.
        values=tone(3.,.003)
        client=Mock()
        def capture(**options):return synthetic_capture(values,**options)
        voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,voice_energy_threshold=.002,
            speaker=Mock(return_value={'status':'completed'}),capture=capture,client=client)
        result=voice.ask('question')
        self.assertEqual(result['status'],'unheard');self.assertEqual(result['capture_status'],'no_speech')
        self.assertFalse(result['network_request_attempted']);client.transcribe.assert_not_called()

    def test_low_level_keeps_historical_upper_bound_and_allows_calibration_lower_bound(self):
        self.assertEqual(capture_bounded(energy_threshold=.0005)['status'],'disabled')
        self.assertEqual(capture_bounded(energy_threshold=.5)['status'],'disabled')
        with self.assertRaises(ValueError):capture_bounded(energy_threshold=.00049)


if __name__=='__main__':unittest.main()
