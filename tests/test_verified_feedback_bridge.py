"""Synthetic current-track feedback tests; no camera, speech, API or training."""
from concurrent.futures import Future
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.verified_feedback_bridge import (
    VerifiedFeedbackBridge, project_verified_feedback, read_verified_records)
from data_collection.Camera.verification_comparison import current_effective_predictions


class ManualExecutor:
    def __init__(self): self.jobs=[]
    def submit(self,function,*args):
        future=Future();self.jobs.append((future,function,args));return future
    def complete(self):
        for future,function,args in self.jobs:
            if not future.cancelled():future.set_result(function(*args))
        self.jobs=[]


def fixture(memory):
    now=datetime.now(timezone.utc)
    frame=np.zeros((90,120,3),dtype=np.uint8)
    original={'session_id':'session','frame_id':1,'sample_id':'sample1',
        'timestamp_utc':(now-timedelta(seconds=4)).isoformat(),'source_frame_sha256':'a'*64,
        'request_id':'request1','model':'mock-ai'}
    question_source={**original,'bbox_xyxy':[20.,20.,60.,60.]}
    observed={**original,'frame_id':3,'sample_id':'sample3',
        'timestamp_utc':(now-timedelta(seconds=2)).isoformat(),'source_frame_sha256':'b'*64}
    context={'kind':'local_voice_class_feedback_v1','question_id':'question1',
        'source_identity':question_source,'answer_status':'corrected',
        'interaction_context':{'trusted':True,'eligible':True,'target_id':'question_geometry_1',
            'target_generation':'question-generation','subject_source':question_source,'current_identity':observed}}
    record={'origin':'ai_scene_discovery','scope':'object','source':original,
        **{key:original[key] for key in ('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')},
        'source_bbox_xyxy':[20.,20.,60.,60.],'target_bbox_xyxy':[20.,20.,60.,60.],
        'ai_result':{'status':'ambiguous','candidate_class':'speaker','uncertainty':.7,'visibility':'visible'}}
    identifier=memory.add_candidate(record)
    context['record_id']=identifier
    memory.correct(identifier,'speaker',confirmation_context=context)
    meta={'session_id':'session','frame_id':5,'sample_id':'sample5',
        'timestamp_utc':(now+timedelta(seconds=5)).isoformat(),
        'source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest(),
        'frame_width':120,'frame_height':90,'camera_status':'CONNECTED'}
    existing={**meta,'track_id':'local-track','generation':'local-generation','scope':'object',
        'bbox_xyxy':[20.,20.,60.,60.],'object_class':'bottle','status':'confirmed_candidate',
        'object_identity':{'status':'confirmed_candidate','object_class':'bottle','source':'local'}}
    target={**meta,'track_id':'question_geometry_1','generation':'question-generation',
        'scope':'question_only','question_only':True,'identity_status':'UNRESOLVED','adopted':False,
        'origin_source':original,'source_box_kind':'source','source_bbox_xyxy':[20.,20.,60.,60.],
        'bbox_xyxy':[20.,20.,60.,60.],'tracking_validation':{'status':'VALIDATED',
            'algorithm':'sparse_lk_fb_ransac_anchor_v1','current_session_id':'session','current_frame_id':5,
            'current_sample_id':'sample5','current_source_frame_sha256':meta['source_frame_sha256']}}
    raw=[{'class_name':'bottle','confidence':.9,'bbox_xyxy':[20.,20.,60.,60.]}]
    return identifier,frame,meta,existing,target,raw


class VerifiedFeedbackTests(unittest.TestCase):
    def case(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        memory=RecognitionMemory(Path(temporary.name)/'enhanced')
        values=fixture(memory)
        return memory,values

    def project(self,memory,values,*,record=None,objects=None,targets=None,raw=None,detector_objects=None):
        identifier,_,meta,existing,target,detections=values
        records=read_verified_records(memory,[identifier]) if record is None else record
        return project_verified_feedback([existing] if objects is None else objects,
            [target] if targets is None else targets,meta,detections if raw is None else raw,records,
            detector_objects=[existing] if detector_objects is None else detector_objects)

    def test_confirmed_class_is_adopted_only_in_enhanced_predictions(self):
        memory,values=self.case();identifier,frame,meta,existing,target,raw=values
        before=deepcopy((existing,target,raw));db=memory.database_path.read_bytes()
        result=self.project(memory,values)
        self.assertEqual(result['applied'],1)
        identity=result['objects'][0]['object_identity']
        self.assertEqual(identity['object_class'],'speaker')
        self.assertEqual(identity['label_verification'],'USER_CONFIRMED')
        self.assertTrue(identity['local_conflict']);self.assertIsNone(identity['uncertainty'])
        self.assertIsNone(identity['confidence']);self.assertFalse(identity['ai_adopted'])
        verification={**meta,'operational_policy':'local_then_ai','objects':result['objects']}
        predictions=current_effective_predictions(frame,{'inference_status':'OK','raw_detections':raw},
            {**meta,'visual_observation':{'verification':verification}})
        self.assertEqual(predictions['local_predictions'][0]['class_name'],'bottle')
        self.assertEqual(predictions['effective_predictions'][0]['class_name'],'speaker')
        self.assertEqual(predictions['effective_predictions'][0]['source'],'user')
        self.assertEqual((existing,target,raw),before)
        self.assertEqual(memory.database_path.read_bytes(),db)

    def test_user_label_carries_own_authority_not_previous_ai_model_name(self):
        memory,values=self.case();identifier,frame,meta,existing,_,raw=values
        existing['object_identity'].update(source='ai_result',identity_authority='ai',ai_adopted=True)
        existing['last_ai_result']={'frame_id':2,'model':'prior-ai-proposal'}
        result=self.project(memory,values)
        verification={**meta,'operational_policy':'local_then_ai','objects':result['objects']}
        predictions=current_effective_predictions(frame,{'inference_status':'OK','model_name':'yolo26m.pt',
            'raw_detections':raw},{**meta,'visual_observation':{'verification':verification}})
        adopted=predictions['effective_predictions'][0]
        self.assertEqual(adopted['source'],'user')
        self.assertIsNone(adopted['model_name']);self.assertIsNone(adopted['ai_model_name'])
        self.assertEqual(adopted['preceding_ai_model_name'],'prior-ai-proposal')
        self.assertEqual(adopted['label_verification'],'USER_CONFIRMED')
        self.assertEqual(adopted['memory_record_id'],identifier)
        self.assertEqual(adopted['memory_revision'],2)
        self.assertIsNotNone(adopted['confirmed_at_utc'])
        self.assertEqual(adopted['local_model_name'],'yolo26m.pt')

    def test_strict_source_target_and_current_geometry_guards(self):
        for change in ('source_hash','request','source_box','generation','target_id','current_hash',
                       'current_frame','algorithm','session','missing_raw','missing_engine','ambiguous_engine'):
            with self.subTest(change=change):
                memory,values=self.case();identifier,_,meta,existing,target,raw=values
                objects=[existing];detectors=[existing]
                if change=='source_hash':target['origin_source']['source_frame_sha256']='c'*64
                elif change=='request':target['origin_source']['request_id']='other'
                elif change=='source_box':target['source_bbox_xyxy']=[21.,20.,61.,60.]
                elif change=='generation':target['generation']='replacement'
                elif change=='target_id':target['track_id']='new-similar-object'
                elif change=='current_hash':target['source_frame_sha256']='c'*64
                elif change=='current_frame':target['tracking_validation']['current_frame_id']=4
                elif change=='algorithm':target['tracking_validation']['algorithm']='unverified_guess'
                elif change=='session':meta['session_id']='next-session'
                elif change=='missing_raw':raw=[]
                elif change=='missing_engine':detectors=[]
                elif change=='ambiguous_engine':objects=[existing,{**existing,'track_id':'other'}]
                self.assertEqual(self.project(memory,values,objects=objects,targets=[target],raw=raw,
                    detector_objects=detectors)['applied'],0)

    def test_unknown_invisible_unlocalized_and_pseudo_labels_never_apply(self):
        for change in ('unknown','invisible','unlocalized','pseudo','no_audit','wrong_revision'):
            with self.subTest(change=change):
                memory,values=self.case();identifier=values[0];records=read_verified_records(memory,[identifier])
                record=records[identifier]['record'];audit=records[identifier]['audit']
                if change=='unknown':record['object_class']=audit['object_class']='unknown'
                elif change=='invisible':record['ai_result']['visibility']='occluded'
                elif change=='unlocalized':record['source_bbox_xyxy']=None
                elif change=='pseudo':record['verification_status']='PSEUDO_LABEL'
                elif change=='no_audit':records[identifier]['audit']={}
                elif change=='wrong_revision':record['revision']+=1
                self.assertEqual(self.project(memory,values,record=records)['applied'],0)

    def test_newer_or_unordered_human_and_newer_ai_evidence_are_preserved(self):
        for identity,last_ai in (({'identity_authority':'user_or_human'},None),
                ({'identity_authority':'user_or_human','confirmed_at_utc':values_time()},None),
                ({'identity_authority':'ai','source':'ai_result'},{'frame_id':4})):
            with self.subTest(identity=identity):
                memory,values=self.case();values[3]['object_identity'].update(identity)
                if last_ai:values[3]['last_ai_result']=last_ai
                self.assertEqual(self.project(memory,values)['applied'],0)

    def test_disabled_bridge_has_no_reader_executor_or_filesystem_effect(self):
        def fail(*args):raise AssertionError('Disabled bridge touched storage')
        bridge=VerifiedFeedbackBridge(object(),reader=fail)
        self.assertFalse(bridge.submit('record'))
        self.assertEqual(bridge.observe([],[],{},[])['status'],'disabled')
        self.assertIsNone(bridge._executor);bridge.close()

    def test_async_old_revision_deleted_or_invalid_record_is_not_applied(self):
        for action in ('delete','invalidate','revise'):
            with self.subTest(action=action):
                memory,values=self.case();identifier=values[0];executor=ManualExecutor()
                bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor)
                self.addCleanup(bridge.close);self.assertTrue(bridge.submit(identifier));executor.complete()
                if action=='delete':memory.delete(identifier)
                elif action=='invalidate':memory.invalidate(identifier)
                else:memory.correct(identifier,'camera')
                self.assertEqual(bridge.observe([values[3]],[values[4]],values[2],values[5],
                    detector_objects=[values[3]])['applied'],0)
                executor.complete()
                self.assertEqual(bridge.observe([values[3]],[values[4]],values[2],values[5],
                    detector_objects=[values[3]])['applied'],0)
                self.assertEqual(len(bridge._records),0)

    def test_current_confirmed_record_reuses_until_reset_or_continuity_loss(self):
        memory,values=self.case();executor=ManualExecutor()
        bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor);self.addCleanup(bridge.close)
        bridge.submit(values[0]);executor.complete()
        def observe(targets):return bridge.observe([values[3]],targets,values[2],values[5],detector_objects=[values[3]])
        self.assertEqual(observe([values[4]])['applied'],0)
        executor.complete()
        self.assertEqual(observe([values[4]])['applied'],1)
        executor.complete()
        self.assertEqual(observe([values[4]])['applied'],1)
        self.assertEqual(observe([])['applied'],0)
        bridge.reset();self.assertEqual(observe([values[4]])['applied'],0)

    def test_missing_database_is_not_created_by_reader(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)/'missing';memory=RecognitionMemory(root)
            self.assertEqual(read_verified_records(memory,['not-created']),{})
            self.assertFalse(root.exists())

    def test_runtime_projects_before_operational_selector_and_keeps_engine_unchanged(self):
        from data_collection.Camera.live_yolo import get_args
        from data_collection.Camera.verification_runtime import VerificationRuntime
        from tests.test_ai_discovery_runtime import SceneEngine
        memory,values=self.case();identifier,frame,meta,existing,target,raw=values
        with tempfile.TemporaryDirectory() as temporary:
            args=get_args(['--ai-verification','mock','--verification-operational-policy','local_then_ai',
                '--ai-scene-discovery','--recording-mode','ephemeral','--enhanced-memory-dir',str(Path(temporary)/'memory')])
            self.assertEqual(args.ai_discovery_memory_dir,str(Path(temporary)/'memory'))
            engine=SceneEngine();engine.result={'objects':[deepcopy(existing)]}
            runtime=VerificationRuntime(args,temporary,engine=engine);self.addCleanup(runtime.close)
            executor=ManualExecutor()
            runtime.verified_feedback=VerifiedFeedbackBridge(memory,enabled=True,executor=executor)
            runtime.verified_feedback.submit(identifier);executor.complete()
            runtime.verified_feedback.observe([existing],[target],meta,raw,detector_objects=[existing])
            executor.complete()
            discovery={'question_targets':[target],'objects':[],'attachment_candidates':[],
                'events':[],'source_proposals':[]}
            before=deepcopy(engine.result)
            with patch.object(runtime.discovery,'observe',return_value=discovery):
                result=runtime.process(frame,meta,{'inference_status':'OK','raw_detections':raw},{},{},None)
            self.assertEqual(result['verified_feedback']['applied'],1)
            predictions=result['current_predictions']
            self.assertEqual(predictions['local_predictions'][0]['class_name'],'bottle')
            self.assertEqual(predictions['effective_predictions'][0]['class_name'],'speaker')
            self.assertEqual(predictions['effective_predictions'][0]['source'],'user')
            self.assertEqual(engine.result,before)

    def test_successful_voice_poll_admits_record_without_database_work_in_ui(self):
        from data_collection.Camera.live_yolo import get_args
        from data_collection.Camera.verification_runtime import VerificationRuntime
        from tests.test_ai_discovery_runtime import SceneEngine
        with tempfile.TemporaryDirectory() as temporary:
            args=get_args(['--ai-verification','mock','--verification-operational-policy','local_then_ai',
                '--ai-scene-discovery','--recording-mode','ephemeral'])
            runtime=VerificationRuntime(args,temporary,engine=SceneEngine());self.addCleanup(runtime.close)
            admitted=[]
            runtime.discovery_memory=SimpleNamespace(stats=lambda:{},close=lambda **kw:{})
            runtime.voice_feedback=SimpleNamespace(present=lambda *args,**kw:None,
                poll=lambda:[{'applied':True,'record_id':'confirmed-record'},{'applied':False,'record_id':'ignored'}],
                close=lambda:None)
            runtime.verified_feedback=SimpleNamespace(submit=lambda identifier:admitted.append(identifier),
                close=lambda:None)
            runtime.present_feedback({'meta':{},'original':None},object())
            self.assertEqual(admitted,['confirmed-record'])

    def test_busy_read_abstains_and_retries_without_reusing_stale_snapshot(self):
        memory,values=self.case();executor=ManualExecutor();identifier=values[0]
        allow=[True]
        def reader(store,identifiers):return read_verified_records(store,identifiers) if allow[0] else None
        bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor,reader=reader)
        self.addCleanup(bridge.close);bridge.submit(identifier);executor.complete()
        def observe():return bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
        allow[0]=False;self.assertEqual(observe()['applied'],0)
        executor.complete();self.assertEqual(observe()['applied'],0)
        allow[0]=True;executor.complete();self.assertEqual(observe()['applied'],1)

    def test_slow_fresh_reader_never_runs_in_observe(self):
        memory,values=self.case();identifier=values[0];executor=ManualExecutor()
        calls=[]
        def slow_reader(store,identifiers):
            calls.append(True);time.sleep(.2);return read_verified_records(store,identifiers)
        bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor,reader=slow_reader)
        self.addCleanup(bridge.close);bridge.submit(identifier);executor.complete()
        began=time.perf_counter()
        result=bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
        self.assertLess(time.perf_counter()-began,.1)
        self.assertEqual(len(calls),1);self.assertEqual(result['applied'],0)
        executor.complete()
        result=bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
        self.assertEqual(len(calls),2);self.assertEqual(result['applied'],1)

    def test_close_is_atomic_and_old_inflight_epoch_never_publishes(self):
        memory,values=self.case();executor=ManualExecutor()
        bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor)
        bridge.submit(values[0]);executor.complete()
        bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
        old=executor.jobs[0][0];old.set_running_or_notify_cancel()
        bridge.close();executor.complete()
        self.assertFalse(bridge.submit(values[0]))
        self.assertTrue(old.done())
        result=bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
        self.assertEqual(result['status'],'closed');self.assertEqual(result['applied'],0)

    def test_validation_cannot_publish_after_reset_or_long_pause(self):
        for action in ('reset','pause'):
            with self.subTest(action=action):
                memory,values=self.case();executor=ManualExecutor();clock=[0.]
                bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor,clock=lambda:clock[0])
                self.addCleanup(bridge.close);bridge.submit(values[0]);executor.complete()
                bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
                executor.complete()
                if action=='reset':bridge.reset()
                else:clock[0]=10.
                result=bridge.observe([values[3]],[values[4]],values[2],values[5],detector_objects=[values[3]])
                self.assertEqual(result['applied'],0)

    def test_ambiguous_raw_geometry_and_two_equal_time_conflicting_confirmations_abstain(self):
        memory,values=self.case();identifier=values[0]
        extra={'class_name':'phone','confidence':.9,'bbox_xyxy':[27.,20.,67.,60.]}
        # Both candidates overlap the question target, but not each other enough
        # to establish that they represent one detector entity.
        shifted=[{'class_name':'bottle','bbox_xyxy':[13.,20.,53.,60.]},extra]
        self.assertEqual(self.project(memory,values,raw=shifted)['applied'],0)
        records=read_verified_records(memory,[identifier]);second=deepcopy(records[identifier])
        second['record']['record_id']='other';second['record']['object_class']='camera'
        second['audit']['object_class']='camera';second['audit']['confirmation_context']['record_id']='other'
        records['other']=second
        self.assertEqual(self.project(memory,values,record=records)['applied'],0)

    def test_launchers_pass_explicit_memory_path_without_starting_devices_or_storage(self):
        from scripts.start_camera_live import main as live_main
        from scripts.start_camera_learning_comparison import main as comparison_main
        with tempfile.TemporaryDirectory() as temporary:
            stable=Path(temporary)/'persistent-enhanced'
            for main,options in ((live_main,['--ai-verification','mock']),
                                 (comparison_main,['--allow-cloud-vision'])):
                with self.subTest(main=main.__module__), contextlib.ExitStack() as stack:
                    stack.enter_context(patch('data_collection.Camera.live_yolo.run',side_effect=AssertionError('camera')))
                    stack.enter_context(patch('data_collection.Camera.verification_trial_live.run',side_effect=AssertionError('camera')))
                    stack.enter_context(patch('data_collection.Camera.ai_pose_client.load_api_key',side_effect=AssertionError('key')))
                    output=stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    main([*options,'--prepare-only','--local-voice-feedback','--enhanced-memory-dir',str(stable)])
                    result=json.loads(output.getvalue())
                    self.assertEqual(result['enhanced_memory_dir'],str(stable))
                    self.assertEqual(result['api_calls'],0)
                    self.assertFalse(result['camera_opened'])
                    self.assertFalse(stable.exists())

    def test_launcher_memory_defaults_are_not_changed_to_shared_storage(self):
        from scripts.start_camera_live import main as live_main
        from scripts.start_camera_learning_comparison import main as comparison_main
        for main,options in ((live_main,['--ai-verification','mock']),
                             (comparison_main,['--allow-cloud-vision'])):
            with self.subTest(main=main.__module__),contextlib.redirect_stdout(io.StringIO()) as output:
                main([*options,'--prepare-only'])
                self.assertIsNone(json.loads(output.getvalue())['enhanced_memory_dir'])


def values_time():
    return (datetime.now(timezone.utc)+timedelta(seconds=10)).isoformat()


if __name__=='__main__':unittest.main()
