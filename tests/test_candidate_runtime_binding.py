"""Pre-capture attribution using synthetic weights/mocks, never real inference."""
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import candidate_runtime_binding as binding
from data_collection.Camera.live_yolo import get_args, run
from data_collection.Camera.recognition_improvement_protocol import DEFAULT_PROTOCOL
from data_collection.Camera.verification_runtime import VerificationRuntime
from data_collection.Camera.verification_trial_live import get_args as controlled_args, run as controlled_run
from scripts.register_camera_final_test import freeze_candidate
from tests.test_ai_discovery_runtime import SceneEngine


PLAN={'environment_ids':['test_room_a','test_room_b'],'frames_per_environment':8,
      'sampling_rule':'fixed times independent of model outcome','outcome_independent':True}


class CandidateBindingTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.model=self.root/'yolo26m.pt';self.model.write_bytes(b'synthetic checkpoint, never loaded')
        self.pose=self.root/'pose.task';self.pose.write_bytes(b'synthetic pose, never loaded')
        self.protocol=self.root/'protocol.json';self.write(self.protocol,DEFAULT_PROTOCOL)
        self.count=0

    def write(self,path,value):path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')

    def args(self,extra=(),*,controlled=False):
        options=['--model',str(self.model),'--pose-model',str(self.pose),'--output-dir',str(self.root/'output'),
            '--ai-verification','mock','--verification-operational-policy','local_then_ai',
            '--ai-scene-discovery','--no-recognition-memory',*extra]
        return (controlled_args if controlled else get_args)(options)

    def freeze(self,args,*,include_pose=True):
        self.count+=1;configuration=self.root/f'config{self.count}.json'
        value=binding.resolved_runtime_configuration(args,PLAN);self.write(configuration,value)
        artifacts=[('code',Path(binding.__file__)),('model',self.model)]
        if include_pose:artifacts.append(('model',self.pose))
        frozen=freeze_candidate(configuration,artifacts,protocol_path=self.protocol,output_root=self.root/'freezes')
        args.verification_candidate_freeze=frozen['candidate_freeze'];args.test_environment_id='test_room_a'
        return value,frozen

    def test_final_real_parser_values_are_bound_with_explicit_exclusion_inventory(self):
        args=self.args();configuration,frozen=self.freeze(args)
        result=binding.verify_runtime_binding(args)
        self.assertEqual(result['candidate_freeze_sha256'],frozen['candidate_freeze_sha256'])
        self.assertEqual(result['test_environment_id'],'test_room_a')
        values=configuration['runtime_arguments']
        for name in ('conf','pose_input','hand_roi_size_multiplier','ai_model','ai_scene_discovery',
                     'verification_daily_usd','capture_mode','device','warmup'):
            self.assertIn(name,values)
        self.assertIn('output_dir',configuration['excluded_runtime_arguments'])
        self.assertNotIn('output_dir',values)
        self.assertIn('candidate_runtime_binding.py',configuration['runtime_code'])
        self.assertTrue(Path(args.model).samefile(self.model))

    def test_each_recognition_change_after_get_args_is_rejected(self):
        for name,value in (('conf',.35),('pose_input','full_frame'),('hand_roi_size_multiplier',3.),
                           ('ai_context_view_policy','target_and_scene'),('ai_scene_discovery',False),
                           ('verification_threshold',.7),('pose_min_visibility',.7),('max_det',123)):
            with self.subTest(name=name):
                args=self.args();self.freeze(args);setattr(args,name,value)
                with self.assertRaises(ValueError):binding.verify_runtime_binding(args)

    def test_controlled_values_are_taken_after_controlled_parser_overrides(self):
        args=self.args(controlled=True);configuration,_=self.freeze(args)
        values=configuration['runtime_arguments']
        self.assertFalse(values['recognition_memory'])
        self.assertEqual(values['controlled_selection'],args.controlled_selection)
        self.assertEqual(values['verification_daily_calls'],args.verification_daily_calls)
        self.assertIsNotNone(binding.verify_runtime_binding(args))
        args.controlled_selection='best' if args.controlled_selection!='best' else 'first'
        with self.assertRaises(ValueError):binding.verify_runtime_binding(args)

    def test_same_model_and_pose_bytes_allow_path_alias_but_not_changed_content(self):
        args=self.args();self.freeze(args)
        alias=self.root/'aliases';alias.mkdir()
        yolo=alias/'a-different-yoloe-name.pt';yolo.write_bytes(self.model.read_bytes())
        pose=alias/'other.task';pose.write_bytes(self.pose.read_bytes())
        args.model=str(yolo);args.pose_model=str(pose)
        self.assertIsNotNone(binding.verify_runtime_binding(args))
        yolo.write_bytes(b'different bytes with the same filename')
        with self.assertRaises(ValueError):binding.verify_runtime_binding(args)

    def test_architecture_yaml_and_other_unhandled_backends_are_not_frozen_weights(self):
        for suffix in ('.yaml','.onnx'):
            model=self.root/('yoloe'+suffix);model.write_bytes(self.model.read_bytes())
            args=self.args();args.model=str(model)
            with self.subTest(suffix=suffix),self.assertRaises(ValueError):
                binding.resolved_runtime_configuration(args,PLAN)

    def test_inactive_pose_and_unused_benchmark_models_are_not_read(self):
        args=self.args(['--no-pose','--no-hand-roi']);args.pose_model=str(self.root/'missing.task')
        args.n_model=args.s_model=args.m_model=str(self.root/'unused.pt')
        configuration,_=self.freeze(args,include_pose=False)
        self.assertEqual(configuration['runtime_arguments']['pose_model'],{'status':'inactive'})
        self.assertIsNotNone(binding.verify_runtime_binding(args))

    def test_active_pose_must_be_listed_in_model_artifacts(self):
        args=self.args();self.freeze(args,include_pose=False)
        with self.assertRaisesRegex(ValueError,'Every active'):binding.verify_runtime_binding(args)

    def test_unknown_new_arguments_bind_and_bool_integer_types_are_distinct(self):
        args=self.args();args.new_recognition_option=True;self.freeze(args)
        args.new_recognition_option=1
        with self.assertRaises(ValueError):binding.verify_runtime_binding(args)
        args=self.args();args.unserializable=lambda:None
        with self.assertRaises(ValueError):binding.resolved_runtime_configuration(args,PLAN)

    def test_environment_is_mandatory_known_and_predeclared(self):
        args=self.args();self.freeze(args)
        for environment in (None,'unknown','a_third_room'):
            args.test_environment_id=environment
            with self.subTest(environment=environment),self.assertRaises(ValueError):binding.verify_runtime_binding(args)
        args.test_environment_id='test_room_b'
        self.assertEqual(binding.verify_runtime_binding(args)['test_environment_id'],'test_room_b')

    def test_disabled_guard_returns_before_file_hash_stat_metadata_or_reads(self):
        args=self.args()
        with patch.object(binding,'file_hash',side_effect=AssertionError('hash')), \
             patch.object(Path,'stat',side_effect=AssertionError('stat')), \
             patch.object(Path,'read_text',side_effect=AssertionError('read')), \
             patch.object(binding.importlib.metadata,'version',side_effect=AssertionError('metadata')):
            self.assertIsNone(binding.verify_runtime_binding(args))

    def test_existing_memory_or_online_feedback_is_explicitly_unsupported_signed_path(self):
        args=self.args();args.recognition_memory=True
        database=self.root/'output/verification/recognition_memory/users/local/recognition_memory.sqlite3'
        database.parent.mkdir(parents=True);database.write_bytes(b'synthetic existing knowledge')
        self.freeze(args)
        with self.assertRaisesRegex(ValueError,'does not yet support'):binding.verify_runtime_binding(args)
        args=self.args(['--local-voice-feedback','--verification-comparison']);self.freeze(args)
        with self.assertRaisesRegex(ValueError,'does not yet support'):binding.verify_runtime_binding(args)

    def test_output_paths_and_live_budget_usage_do_not_reset_or_change_candidate(self):
        args=self.args();self.freeze(args)
        ledger=self.root/'ledger.sqlite3';ledger.write_bytes(b'actual usage must remain untouched')
        before=ledger.read_bytes();args.verification_dir=str(self.root/'another-output')
        args.output_dir=str(self.root/'new-output')
        self.assertIsNotNone(binding.verify_runtime_binding(args))
        self.assertEqual(ledger.read_bytes(),before)

    def test_bad_binding_fails_before_visual_imports_providers_and_controlled_output(self):
        args=self.args();self.freeze(args);args.conf=.41
        original_import=__import__
        def guarded(name,*pos,**kw):
            if name in ('ultralytics','cv2'):raise AssertionError('visual model/camera import before check')
            return original_import(name,*pos,**kw)
        with patch('builtins.__import__',side_effect=guarded):
            with self.assertRaises(ValueError):run(args)
        with patch('data_collection.Camera.verification_runtime._provider',side_effect=AssertionError('provider')):
            with self.assertRaises(ValueError):VerificationRuntime(args,self.root/'not-created')
        controlled=self.args(controlled=True);self.freeze(controlled);controlled.conf=.41
        with self.assertRaises(ValueError):controlled_run(controlled)
        self.assertFalse((self.root/'output').exists())
        self.assertFalse((self.root/'not-created').exists())

    def test_unbound_entry_does_not_even_import_the_new_binding_module(self):
        args=self.args()
        attempted=[]
        original_import=__import__
        def stop_original_visual_import(name,*pos,**kw):
            attempted.append(name)
            if name=='cv2':raise ImportError('stop before original optional visual dependency')
            if name.endswith('candidate_runtime_binding'):raise AssertionError('unbound binding import')
            return original_import(name,*pos,**kw)
        with patch.dict(sys.modules,{'data_collection.Camera.candidate_runtime_binding':None}), \
             patch('builtins.__import__',side_effect=stop_original_visual_import):
            # The first original import is cv2, not the candidate module.
            with self.assertRaises(ImportError):run(args)
        self.assertEqual(attempted[0],'cv2')
        with patch.dict(sys.modules,{'data_collection.Camera.candidate_runtime_binding':None}):
            runtime=VerificationRuntime(args,self.root/'unbound',engine=SceneEngine())
            self.assertIsNone(runtime.candidate_binding);runtime.close()

    def test_runtime_stamps_actual_current_predictions_and_all_evidence_rows(self):
        args=self.args();_,frozen=self.freeze(args)
        runtime=VerificationRuntime(args,self.root/'capture');self.addCleanup(runtime.close)
        frame=np.zeros((24,32,3),dtype=np.uint8)
        meta={'session_id':'synthetic','frame_id':1,'sample_id':'sample1',
            'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest(),
            'frame_width':32,'frame_height':24,'camera_status':'CONNECTED'}
        result=runtime.process(frame,meta,{'inference_status':'OK','raw_detections':[]},{},{},None)
        for value in (result,result['current_predictions']):
            self.assertEqual(value['candidate_freeze_sha256'],frozen['candidate_freeze_sha256'])
            self.assertEqual(value['test_environment_id'],'test_room_a')
            self.assertIn('candidate_freeze_frozen_at_utc',value)
        path=next((self.root/'capture').rglob('camera_verification_v1_*.csv'))
        with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(json.loads(row['evidence_json'])['candidate_freeze_sha256'],frozen['candidate_freeze_sha256'])

    def test_signed_runtime_rejects_custom_engine_and_provider_injections(self):
        args=self.args();self.freeze(args)
        with self.assertRaisesRegex(ValueError,'custom engine'):
            VerificationRuntime(args,self.root/'injected-engine',engine=SceneEngine())
        with self.assertRaisesRegex(ValueError,'injected provider'):
            VerificationRuntime(args,self.root/'injected-provider',provider=object())
        self.assertFalse((self.root/'injected-engine').exists())
        self.assertFalse((self.root/'injected-provider').exists())


if __name__=='__main__':unittest.main()
