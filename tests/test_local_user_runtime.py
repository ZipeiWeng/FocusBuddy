"""Real local-only tracker/runtime with synthetic pixels, no cloud or devices."""
from contextlib import redirect_stderr,redirect_stdout
from copy import deepcopy
import hashlib,io,json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime,_provider
from tests.test_voice_interaction_feedback import frame_values


class LocalUserRuntimeTests(unittest.TestCase):
    def options(self,*extra):
        return get_args(['--ai-verification','local','--verification-operational-policy','local_then_ai',
            '--verification-comparison','--local-voice-feedback','--voice-ai-wait-seconds','0',*extra])

    def test_local_arguments_do_not_need_visual_api_or_model_prices(self):
        args=self.options()
        self.assertFalse(args.allow_cloud_vision);self.assertFalse(args.ai_scene_discovery)
        with patch('data_collection.Camera.verification_provider.OpenAIVisionProvider',side_effect=AssertionError('No visual provider')):
            self.assertIsNone(_provider(args))

    def test_local_rejects_cloud_discovery_context_views_and_provider_injection(self):
        for flags in (['--allow-cloud-vision'],['--ai-scene-discovery'],['--ai-context-crops']):
            with self.subTest(flags=flags),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):self.options(*flags)
        with TemporaryDirectory()as temporary,self.assertRaises(ValueError):
            VerificationRuntime(self.options(),temporary,provider=object())

    def test_mock_still_cannot_start_real_training(self):
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            get_args(['--ai-verification','mock','--execute-adaptive-training','--allow-training-images',
                '--learning-baseline-manifest','not-opened.json','--learning-seed-selections','not-opened-seeds.json'])

    def test_real_local_tracker_can_offer_user_question_without_workers_or_ai_completion(self):
        self._assert_real_local_question('yolo26m.pt')

    def test_long_frozen_windows_weight_path_still_generates_question_and_persists_provenance(self):
        model='C:\\Users\\'+('OneDrive approved project directory\\'*7)+'baseline\\yolo26m.pt'
        self.assertGreater(len(model),200)
        self._assert_real_local_question(model)

    def _assert_real_local_question(self,model_name):
        with TemporaryDirectory()as temporary:
            voice=SimpleNamespace(close=lambda:None)
            with patch('data_collection.Camera.recognition_voice_preview.LocalVoicePreviewFeedback',return_value=voice),\
                    patch('data_collection.Camera.verification_provider.OpenAIVisionProvider',side_effect=AssertionError('No visual provider')),\
                    patch('data_collection.Camera.verification_engine.BudgetLedger',side_effect=AssertionError('No visual budget ledger')):
                runtime=VerificationRuntime(self.options(),temporary)
                try:
                    for number in range(1,5):
                        image,meta,pose,hand,_=frame_values(number)
                        # A persistent textured object, rather than unrelated
                        # random pixels on every frame. Only a remote pixel
                        # changes so source IDs remain distinct.
                        image=frame_values(1)[0];image[0,0,0]=number
                        digest=hashlib.sha256(image.tobytes()).hexdigest()
                        meta['source_frame_sha256']=digest
                        pose['config']['source_frame_sha256']=digest
                        hand['source_frame_sha256']=digest
                        for region in hand['rois']:region['source_frame_sha256']=digest
                        yolo={'inference_status':'OK','model_name':model_name,'raw_detections':[
                            {'class_id':39,'class_name':'bottle','confidence':.45,'bbox_xyxy':[125.,140.,145.,166.]}]}
                        before=deepcopy(yolo)
                        result=runtime.process(image,meta,yolo,pose,{},hand)
                        self.assertEqual(yolo,before)
                    self.assertEqual(result['backend'],'local');self.assertFalse(result['is_mock'])
                    self.assertFalse(result['real_cloud_enabled']);self.assertFalse(result['visual_verifier_enabled'])
                    self.assertIsNone(result['api_configuration']['model'])
                    self.assertEqual(result['ai_scene_discovery']['status'],'DISABLED')
                    self.assertEqual(result['stats'].get('api_calls',0),0)
                    self.assertEqual(len(result['question_targets']),1,result)
                    self.assertEqual(result['question_targets'][0]['waiting_reason'],'local_user_evidence_wait')
                    self.assertTrue(result['question_interaction']['decisions'][0]['eligible'])
                    self.assertIsNone(runtime.engine.provider);self.assertIsNone(runtime.engine._executor)
                    self.assertIsNone(runtime.engine._ledger);self.assertIsNone(runtime.discovery)
                    self.assertIsNone(runtime.discovery_memory)
                    self.assertTrue(runtime.local_question_memory.flush(2.))
                    record_id=runtime.local_question_memory.stats()['recent_record_ids'][0]
                    record=runtime.discovery_memory_store.get(record_id)
                    self.assertEqual(record['status'],'LOCAL_CANDIDATE');self.assertIsNone(record['ai_result'])
                    self.assertEqual(record['local_result']['model_name'],model_name)
                finally:runtime.close()
            self.assertFalse(list(Path(temporary).rglob('budget*.sqlite3')))
            self.assertFalse(list(Path(temporary).rglob('*.png')))

    def test_actual_launcher_prepare_is_local_and_cannot_load_keys_or_camera(self):
        from scripts.start_camera_live import main
        with patch('data_collection.Camera.live_yolo.run',side_effect=AssertionError('No camera')),\
                redirect_stdout(io.StringIO())as output:
            main(['--ai-verification','local','--local-voice-feedback','--prepare-only'])
        value=json.loads(output.getvalue())
        self.assertEqual(value['backend'],'local');self.assertEqual(value['policy'],'local_only')
        self.assertFalse(value['visual_api_enabled']);self.assertFalse(value['ai_scene_discovery'])
        self.assertFalse(value['key_loaded']);self.assertFalse(value['camera_opened'])
        self.assertTrue(value['local_question_fallback_enabled'])


if __name__=='__main__':unittest.main()
