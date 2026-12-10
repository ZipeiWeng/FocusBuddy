"""Candidate launcher wiring with fake binders; no camera/model/API/credentials."""
from argparse import Namespace
from contextlib import ExitStack,redirect_stdout,redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from scripts.camera_candidate_options import handle_candidate_options
from scripts import start_camera_live,start_camera_learning_comparison
from data_collection.Camera.camera_model_versions import freeze_baseline


MODULE='data_collection.Camera.candidate_runtime_binding'
PLAN={'environment_ids':['room_b','room_c'],'frames_per_environment':8,
      'sampling_rule':'predeclared fixed times','outcome_independent':True}


def options(**changes):
    return Namespace(**{'verification_candidate_freeze':None,'test_environment_id':None,
        'export_candidate_config':None,'selection_plan':None,**changes})


class CandidateLauncherTests(unittest.TestCase):
    def test_no_options_does_not_import_or_read_candidate_inputs(self):
        with patch.dict(sys.modules,{MODULE:None}):
            self.assertEqual(handle_candidate_options(options(),Namespace()),{'binding':None,'export':None})

    def test_export_is_explicit_non_overwriting_and_does_not_verify_or_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan=root/'plan.json';plan.write_text(json.dumps(PLAN),encoding='utf-8')
            destination=root/'config.json'
            resolved={'selection_plan':PLAN,'runtime_arguments':{'conf':.25}}
            binder=SimpleNamespace(resolved_runtime_configuration=Mock(return_value=resolved),
                                   verify_runtime_binding=Mock(side_effect=AssertionError('not needed to export')))
            with patch.dict(sys.modules,{MODULE:binder}):
                result=handle_candidate_options(options(export_candidate_config=str(destination),selection_plan=str(plan)),Namespace())
                self.assertEqual(json.loads(destination.read_text(encoding='utf-8')),resolved)
                self.assertFalse(result['export']['camera_opened'])
                self.assertFalse(result['export']['models_loaded'])
                self.assertEqual(result['export']['api_calls'],0)
                before=destination.read_bytes()
                with self.assertRaises(FileExistsError):
                    handle_candidate_options(options(export_candidate_config=str(destination),selection_plan=str(plan)),Namespace())
                self.assertEqual(destination.read_bytes(),before)

    def test_incomplete_option_pairs_are_rejected_before_candidate_file_work(self):
        for value in (options(test_environment_id='room_b'),options(selection_plan='not-read.json'),
                      options(export_candidate_config='not-written.json'),
                      options(export_candidate_config='not-written.json',selection_plan='not-read.json',verification_candidate_freeze='not-read.json')):
            with patch.dict(sys.modules,{MODULE:None}),self.assertRaises(ValueError):
                handle_candidate_options(value,Namespace())

    def test_normal_export_exits_before_model_camera_key_or_cloud(self):
        with tempfile.TemporaryDirectory() as temp,ExitStack() as stack:
            plan=Path(temp)/'plan.json';plan.write_text(json.dumps(PLAN),encoding='utf-8')
            target=Path(temp)/'resolved.json'
            binder=SimpleNamespace(resolved_runtime_configuration=Mock(return_value={'selection_plan':PLAN}),
                                   verify_runtime_binding=Mock(side_effect=AssertionError('export only')))
            stack.enter_context(patch.dict(sys.modules,{MODULE:binder}))
            run=stack.enter_context(patch('data_collection.Camera.live_yolo.run',side_effect=AssertionError('no camera')))
            key=stack.enter_context(patch('data_collection.Camera.ai_pose_client.load_api_key',side_effect=AssertionError('no key')))
            output=stack.enter_context(redirect_stdout(io.StringIO()))
            start_camera_live.main(['--ai-verification','openai','--allow-cloud-vision',
                '--export-candidate-config',str(target),'--selection-plan',str(plan)])
            value=json.loads(output.getvalue());self.assertTrue(value['prepared_only'])
            self.assertEqual(value['api_calls'],0);run.assert_not_called();key.assert_not_called()

    def test_normal_export_preserves_explicit_memory_policy_in_resolved_args(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);plan=root/'plan.json';plan.write_text(json.dumps(PLAN),encoding='utf-8')
            target=root/'config.json'
            binder=SimpleNamespace(resolved_runtime_configuration=lambda args,selection:{
                'selection_plan':selection,'recognition_memory':args.recognition_memory},verify_runtime_binding=Mock())
            with patch.dict(sys.modules,{MODULE:binder}),redirect_stdout(io.StringIO()):
                start_camera_live.main(['--ai-verification','mock','--no-recognition-memory',
                    '--export-candidate-config',str(target),'--selection-plan',str(plan)])
            self.assertFalse(json.loads(target.read_text(encoding='utf-8'))['recognition_memory'])

    def test_signed_mismatch_stops_normal_launcher_before_key_or_camera(self):
        binder=SimpleNamespace(verify_runtime_binding=Mock(side_effect=ValueError('frozen configuration mismatch')),
                               resolved_runtime_configuration=Mock())
        with patch.dict(sys.modules,{MODULE:binder}), \
             patch('data_collection.Camera.live_yolo.run') as run, \
             patch('data_collection.Camera.ai_pose_client.load_api_key') as key, \
             redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            start_camera_live.main(['--ai-verification','openai','--allow-cloud-vision',
                '--verification-candidate-freeze','not-read.json','--test-environment-id','room_b'])
        run.assert_not_called();key.assert_not_called()

    def test_learning_signature_requires_existing_baseline_without_creating_weights(self):
        with patch('data_collection.Camera.camera_model_versions.freeze_baseline',side_effect=AssertionError('no copy')), \
             patch('data_collection.Camera.verification_trial_live.run') as run, \
             redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            start_camera_learning_comparison.main(['--allow-cloud-vision','--verification-candidate-freeze','not-read.json',
                '--test-environment-id','room_b'])
        run.assert_not_called()

    def test_learning_signed_prepare_validates_final_frozen_weight_alias_before_run(self):
        with tempfile.TemporaryDirectory() as temp,ExitStack() as stack:
            root=Path(temp);weights=root/'original.pt';weights.write_bytes(b'fake weights')
            frozen=freeze_baseline(weights,root/'versions')
            observed=[]
            def validate(args):
                observed.append(args.model)
                self.assertEqual(args.camera_url,'http://127.0.0.1:9999/synthetic-not-requested')
                return {'candidate_freeze_sha256':'a'*64}
            binder=SimpleNamespace(verify_runtime_binding=validate,resolved_runtime_configuration=Mock())
            stack.enter_context(patch.dict(sys.modules,{MODULE:binder}))
            run=stack.enter_context(patch('data_collection.Camera.verification_trial_live.run',side_effect=AssertionError('no camera')))
            output=stack.enter_context(redirect_stdout(io.StringIO()))
            start_camera_learning_comparison.main(['--allow-cloud-vision','--prepare-only','--baseline-manifest',frozen['manifest_path'],
                '--verification-candidate-freeze','not-read.json','--test-environment-id','room_b',
                '--camera-url','http://127.0.0.1:9999/synthetic-not-requested'])
            self.assertEqual(observed,[frozen['model_path']])
            self.assertEqual(json.loads(output.getvalue())['candidate_freeze_sha256'],'a'*64)
            run.assert_not_called()

    def test_actual_export_freeze_and_signed_prepare_without_loading_fake_models(self):
        from copy import deepcopy
        from scripts.register_camera_final_test import freeze_candidate
        from data_collection.Camera.recognition_improvement_protocol import DEFAULT_PROTOCOL
        with tempfile.TemporaryDirectory() as temp,ExitStack() as stack:
            root=Path(temp);model=root/'yolo26m.pt';pose=root/'pose_landmarker_heavy.task'
            model.write_bytes(b'synthetic YOLO bytes, never loaded')
            pose.write_bytes(b'synthetic Pose bytes, never loaded')
            code=root/'candidate.py';code.write_text('# synthetic declared artifact\n',encoding='utf-8')
            plan=root/'plan.json';plan.write_text(json.dumps(PLAN),encoding='utf-8')
            config=root/'resolved.json';protocol=root/'protocol.json'
            protocol.write_text(json.dumps(deepcopy(DEFAULT_PROTOCOL)),encoding='utf-8')
            raw=['--mode','single','--model',str(model),'--pose-model',str(pose),
                 '--ai-verification','mock','--verification-operational-policy','local_then_ai',
                 '--no-recognition-memory','--output-dir',str(root/'outputs')]
            stack.enter_context(patch.object(start_camera_live,'configured_args',return_value=raw))
            run=stack.enter_context(patch('data_collection.Camera.live_yolo.run',side_effect=AssertionError('no fake model loading or camera')))
            stack.enter_context(patch('data_collection.Camera.ai_pose_client.load_api_key',side_effect=AssertionError('no credential access')))
            with redirect_stdout(io.StringIO()):
                start_camera_live.main(['--ai-verification','mock','--export-candidate-config',str(config),'--selection-plan',str(plan)])
            frozen=freeze_candidate(config,[('code',code),('model',model),('model',pose)],
                protocol_path=protocol,output_root=root/'freezes')
            with redirect_stdout(io.StringIO()) as output:
                start_camera_live.main(['--ai-verification','mock','--prepare-only',
                    '--verification-candidate-freeze',frozen['candidate_freeze'],'--test-environment-id','room_b'])
            result=json.loads(output.getvalue())
            self.assertEqual(result['candidate_freeze_sha256'],frozen['candidate_freeze_sha256'])
            self.assertEqual(result['api_calls'],0);self.assertFalse(result['camera_opened'])
            run.assert_not_called();self.assertFalse((root/'outputs').exists())


if __name__=='__main__':unittest.main()
