"""Synthetic live integration: no real camera, microphone, API or training."""
from copy import deepcopy
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.Camera.camera_ai_value_experiment import ABCStudyRecorder, read_records
from data_collection.Camera.camera_ai_value_live import _select_voice_owner
from data_collection.Camera.camera_ai_value_live import _voice_ui_policy, _voice_worker_busy
from data_collection.Camera.camera_ai_value_live import AskAuditProxy, NativeTrialWindow, ParticipantStartGate, SharedStudyVision, SourceMonitor, _guard_cloud_runtime, _print_start_message, _question_diagnostic, _record_voice_ui_admission, _recent_question_history, add_live_arguments, run_live, runtime_args
from tests.test_camera_ai_value_experiment import append, fixture, rejected_checkpoint
from tests.test_camera_candidate_evaluation import FakePose, Detector, args


def options(plan, **updates):
    import argparse
    parser=argparse.ArgumentParser();add_live_arguments(parser)
    value=parser.parse_args(['--plan',plan['plan'],'--environment','desk_dev','--capture-group','synthetic-group'])
    for key,item in updates.items():setattr(value,key,item)
    return value


class Reader:
    def __init__(self):self.number=0;self.closed=False;self.sink=None
    def set_publication_sink(self,sink):self.sink=sink
    def read(self,timeout=.05):
        time.sleep(.012);self.number+=1
        frame=np.arange(120*160*3,dtype=np.uint8).reshape(120,160,3).copy();frame[0,0,0]=self.number%255
        packet={'frame':frame,'sequence':self.number,'source_frame_id':self.number,
            'received_monotonic':time.monotonic(),'timestamp_utc':'2026-12-09T16:00:00.000Z'}
        if self.sink:self.sink(packet)
        return packet
    def close(self):self.closed=True


class Runtime:
    def __init__(self,options,directory):
        self.options=options;self.closed=False;self.engine=SimpleNamespace(_futures={});self.voice_feedback=None;self.process_calls=0
    def process(self,frame,meta,full,pose,motion,hand):
        self.process_calls+=1
        return {**deepcopy(meta),'backend':'local','operational_policy':'local_then_ai','objects':[],
            'events':[],'real_cloud_enabled':False,'is_mock':True}
    def reset(self,reason):pass
    def close(self):self.closed=True


class StudyLiveTests(unittest.TestCase):
    def setUp(self):self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def plan(self):return fixture(self.root)[0]
    def owner_fixture(self):
        runtimes={arm:SimpleNamespace(voice_feedback=SimpleNamespace(worker=SimpleNamespace(
            active_question=lambda:None,pending_status=lambda:{'pending_questions':0})))for arm in ('B','C')}
        verification={arm:{'question_targets':[{'object_key':arm+'-target'}],
            'question_interaction':{'decisions':[{'object_key':arm+'-target','eligible':True,'context_trusted':True}]}}
            for arm in ('B','C')}
        return runtimes,verification

    def test_exhausted_exact_offer_cannot_starve_other_arm(self):
        runtimes,verification=self.owner_fixture()
        runtimes['B'].voice_feedback.offerable_target_count=lambda *args,**kwargs:0
        runtimes['C'].voice_feedback.offerable_target_count=lambda *args,**kwargs:1
        values=(runtimes,verification,{'received_monotonic':10.},{},{'B':[],'C':[]},12)
        self.assertEqual(_select_voice_owner(*values,active_owner='B',now=11.,wall_now=100.),'C')
        runtimes['B'].voice_feedback.offerable_target_count=lambda *args,**kwargs:1
        runtimes['C'].voice_feedback.offerable_target_count=lambda *args,**kwargs:0
        self.assertEqual(_select_voice_owner(*values,active_owner='C',now=11.,wall_now=100.),'B')
        runtimes['B'].voice_feedback.offerable_target_count=lambda *args,**kwargs:0
        self.assertIsNone(_select_voice_owner(*values,now=11.,wall_now=100.))

    def test_queued_context_keeps_original_three_second_ttl_without_new_offers(self):
        runtimes,verification=self.owner_fixture();voice=runtimes['B'].voice_feedback
        voice.worker.pending_status=lambda:{'pending_questions':1}
        def policy(age=2.5,state=None):return _voice_ui_policy(voice,verification['B'],
            {'received_monotonic':10.,'camera_status':'CONNECTED'},state or{},is_owner=True,
            now=10.+age,budget_available=True)
        self.assertEqual(policy(),(True,False))
        self.assertEqual(policy(3.001),(False,False))
        self.assertEqual(policy(state={'camera_status':'STALE'}),(False,False))
        self.assertEqual(policy(state={'actions_clock_paused_content':True}),(False,False))
        verification['B']['question_interaction']['decisions'][0]['eligible']=False
        self.assertEqual(policy(),(False,False))
        verification['B']['question_interaction']['decisions'][0]['eligible']=True
        voice.worker.pending_status=lambda:{'pending_questions':0}
        self.assertEqual(policy(),(False,False))

    def test_voice_owner_uses_actual_gate_eligibility_not_nonempty_target_lists(self):
        runtimes,verification=self.owner_fixture()
        def choose():return _select_voice_owner(runtimes,verification,{'received_monotonic':10.},{},
            {'B':[],'C':[]},12,now=11.,wall_now=100.)
        verification['B']['question_interaction']['decisions'][0]['eligible']=False
        self.assertEqual(choose(),'C')
        verification['B']['question_interaction']['decisions'][0]['eligible']=True
        verification['C']['question_interaction']['decisions'][0]['eligible']=False
        self.assertEqual(choose(),'B')
        verification['B']['question_interaction']['decisions'][0]['context_trusted']=False
        self.assertIsNone(choose())

    def test_voice_owner_retains_pending_or_active_dialogue_exclusively(self):
        runtimes,verification=self.owner_fixture()
        worker=runtimes['B'].voice_feedback.worker
        worker.pending_status=lambda:{'pending_questions':1}
        self.assertEqual(_select_voice_owner(runtimes,verification,{'received_monotonic':0.},{},
            {'B':[99.],'C':[]},1,active_owner='B',now=10.,wall_now=100.),'B')
        worker.pending_status=lambda:{'pending_questions':0}
        worker.active_question=lambda:{'question_id':'actual-dialogue'}
        self.assertEqual(_select_voice_owner(runtimes,verification,{'received_monotonic':10.},{},
            {'B':[],'C':[]},12,active_owner='B',now=11.,wall_now=100.),'B')

    def test_anchored_dialogue_spacing_applies_across_arms_without_interrupting_active_turn(self):
        runtimes, verification = self.owner_fixture()
        values = (runtimes, verification, {'received_monotonic':10.}, {}, {'B':[100.],'C':[]}, 12)
        self.assertEqual(_select_voice_owner(*values, now=11., wall_now=117.), 'C')
        self.assertIsNone(_select_voice_owner(*values, now=11., wall_now=117., minimum_interval=18.))
        self.assertEqual(_select_voice_owner(*values, now=11., wall_now=118., minimum_interval=18.), 'C')
        worker = runtimes['B'].voice_feedback.worker
        worker.pending_status = lambda: {'pending_questions':1}
        self.assertEqual(_select_voice_owner(*values, active_owner='B', now=11., wall_now=117.,
            minimum_interval=18.), 'B')

    def test_voice_owner_new_dialogues_require_fresh_source_budget_and_matching_target(self):
        runtimes,verification=self.owner_fixture()
        def choose(**updates):
            params={'now':11.,'wall_now':100.};params.update(updates)
            return _select_voice_owner(runtimes,verification,{'received_monotonic':10.},{},
                {'B':[99.],'C':[]},1,**params)
        self.assertEqual(choose(),'C')
        self.assertIsNone(choose(now=12.001))
        verification['C']['question_interaction']['decisions'][0]['object_key']='unrelated'
        self.assertIsNone(choose())
        verification['B']['question_targets']=[];verification['C']['question_targets']=[]
        self.assertIsNone(choose())
    def admission(self, **updates):
        values={'arm':'B','meta':{'session_id':'test-session','frame_id':1,'sample_id':'sample-1',
            'timestamp_utc':'2026-12-09T18:00:00Z','source_frame_sha256':'1'*64,'received_monotonic':10.},
            'original_verification':{'question_targets':[{'object_key':'target'}],
                'question_interaction':{'decisions':[{'eligible':True}]}},
            'remaining_verification':{'question_targets':[{'object_key':'target'}]},
            'active_owner':'B','now':11.,'content_paused':False,'frame_displayed':True,
            'present_result':None,'phase':'runtime','round_number':1}
        values.update(updates)
        return values

    def test_post_display_audit_records_stale_source_without_claiming_speech(self):
        recorder=Mock();seen=set()
        before=self.admission(now=12.001,remaining_verification={'question_targets':[]})
        original=deepcopy(before)
        diagnostic=_record_voice_ui_admission(recorder,seen,**before)
        self.assertEqual(before,original)
        self.assertEqual(diagnostic['original_target_count'],1)
        self.assertEqual(diagnostic['remaining_target_count'],0)
        self.assertEqual(diagnostic['gate_eligible_count'],1)
        self.assertEqual(diagnostic['suppression_reasons'],['source_age_exceeds_2_seconds'])
        self.assertAlmostEqual(diagnostic['source_age_seconds'],2.001)
        self.assertIsNone(diagnostic['actual_question_started'])
        self.assertFalse(diagnostic['participant_hearing_verified'])
        self.assertEqual(recorder.record_event.call_args.args,('B','note'))
        self.assertEqual(recorder.record_event.call_args.kwargs['note_type'],'voice_ui_admission')

    def test_ui_admission_is_once_per_source_arm_and_preserves_two_second_boundary(self):
        recorder=Mock();seen=set()
        ready=_record_voice_ui_admission(recorder,seen,**self.admission(now=12.))
        self.assertEqual(ready['status'],'UI_READY_NOT_PROOF_OF_SPEECH')
        self.assertIsNone(ready['actual_question_started'])
        self.assertIsNone(_record_voice_ui_admission(recorder,seen,**self.admission(now=30.)))
        self.assertEqual(recorder.record_event.call_count,1)
        _record_voice_ui_admission(recorder,seen,**self.admission(arm='C'))
        new=self.admission();new['meta'].update(frame_id=2,sample_id='sample-2')
        _record_voice_ui_admission(recorder,seen,**new)
        self.assertEqual(recorder.record_event.call_count,3)

    def test_ui_admission_records_independent_blockers_and_safe_pipeline_fields(self):
        recorder=Mock();seen=set()
        returned={'status':'unavailable','error_code':'ValueError','message':'PRIVATE DO NOT STORE',
            'voice_pipeline':{'binding_count':2,'eligible_binding_count':0,'pending_questions':0,
                'worker_running':False,'last_worker_result_status':'unknown',
                'last_offer':{'status':'rejected','reason':'encoded_item_too_large','encoded_chars':12000,
                    'text':'PRIVATE DO NOT STORE'},'audio':'PRIVATE DO NOT STORE'}}
        result=_record_voice_ui_admission(recorder,seen,**self.admission(active_owner='C',content_paused=True,
            original_verification={'question_targets':[],'question_interaction':{'decisions':[]}},
            remaining_verification={'question_targets':[]},present_result=returned))
        self.assertEqual(result['suppression_reasons'],['present_feedback_error','not_audio_owner',
            'static_or_frozen_content','no_question_targets','no_interaction_eligible_target'])
        self.assertEqual(result['present_feedback_error_code'],'ValueError')
        self.assertEqual(result['voice_pipeline']['last_offer']['encoded_chars'],12000)
        self.assertNotIn('PRIVATE',json.dumps(recorder.record_event.call_args.kwargs))
        redacted=_record_voice_ui_admission(Mock(),set(),**self.admission(
            present_result={'status':'unavailable','error_code':'secret contents / private path'}))
        self.assertEqual(redacted['present_feedback_error_code'],'REDACTED_ERROR_CODE')

    def test_synthetic_voice_trial_persists_ui_admission_without_audio_or_per_render_spam(self):
        plan=self.plan();reader=Reader();instances=[]
        class VoiceRuntime(Runtime):
            def __init__(self,settings,directory):
                super().__init__(settings,directory)
                self.present_calls=0
                self.voice_feedback=SimpleNamespace(worker=SimpleNamespace(active_question=lambda:None,recognizer=Mock()),
                    annotate_live=lambda frame,*args:frame,live_question_overlay=lambda:None)
            def present_feedback(self,packet,*args,**kwargs):
                self.present_calls+=1
                return {'status':'unavailable','error_code':'ValueError','voice_pipeline':{'binding_count':0}}
            def drain_user_feedback(self):return []
        def create(context,settings,session):
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),
                pipeline=FakePose(reliable=False),warmup=lambda models,*args:{key:True for key in models})
        def runtime(settings,directory):
            value=VoiceRuntime(settings,directory);instances.append(value);return value
        with patch('cv2.destroyWindow'):
            result=run_live(options(plan,execute=True,local_voice_feedback=True,round_seconds=.18,max_wall_seconds=2),
                reader=reader,vision_factory=create,runtime_factory=runtime,ui=lambda image,meta:{'start':True})
        self.assertEqual(result['status'],'CAPTURE_COMPLETED',result)
        records=read_records(plan['plan'])
        notes=[row for row in records if row.get('note_type')=='voice_ui_admission']
        self.assertTrue(notes)
        identities=[(row['arm'],json.dumps(row['source_identity'],sort_keys=True))for row in notes]
        self.assertEqual(len(identities),len(set(identities)))
        self.assertTrue(all(row['present_feedback_error_code']=='ValueError'for row in notes))
        self.assertTrue(all(row['actual_question_started']is None for row in notes))
        self.assertFalse(any(row.get('event_type')=='question_asked'for row in records))
        self.assertGreater(instances[0].present_calls,len(notes))

    def test_question_diagnostic_distinguishes_missing_pose_from_ready_not_spoken(self):
        empty=_question_diagnostic({}, {'status':'NO_POSE'}, {})
        self.assertEqual(empty['reason'],'POSE_NO_POSE')
        self.assertIsNone(empty['actual_question_started'])
        waiting=_question_diagnostic({'local_question_fallback':{'candidate_decisions':[{'reason':'collecting_track_evidence'}]}},
            {'status':'OK'},{'hand_status':{'left':{'status':'RELIABLE'}}})
        self.assertEqual(waiting['reason'],'COLLECTING_STABLE_TRACK_EVIDENCE')
        ready=_question_diagnostic({'question_targets':[{}],'question_interaction':{'decisions':[{'eligible':True}]}},
            {'status':'OK'},{'hand_status':{'left':{'status':'RELIABLE'}}})
        self.assertEqual(ready['interaction_ready_count'],1)
        self.assertEqual(ready['reason'],'READY_FOR_VOICE_WORKER_NOT_YET_SPOKEN')
        self.assertIsNone(ready['actual_question_started'])
    def test_prepare_and_local_arguments_load_no_devices_keys_or_provider(self):
        plan=self.plan();settings=options(plan)
        original=os.environ.get
        def environment(name,*args):
            if 'KEY' in name.upper() or 'TOKEN' in name.upper():raise AssertionError('No key inspection')
            return original(name,*args)
        with patch('os.environ.get',side_effect=environment):
            result=run_live(settings)
            built=runtime_args(settings,plan,'B')
        self.assertEqual(result['status'],'PREPARED');self.assertFalse(result['camera_opened'])
        self.assertEqual(built.ai_verification,'local');self.assertFalse(built.allow_cloud_vision)
        self.assertEqual(built.voice_ai_wait_seconds,1.)
        for arm in ('B','C'):
            configured=runtime_args(options(plan,question_evidence_seconds=2.5),plan,arm)
            self.assertEqual(configured.voice_ai_wait_seconds,2.5)
        self.assertFalse(built.ai_scene_discovery);self.assertFalse(built.execute_adaptive_training)
        self.assertEqual(list(Path(plan['directory']).rglob('*.png')),[])

    def test_approved_cloud_cost_only_removes_both_runtime_count_caps(self):
        from data_collection.Camera.verification_profiles import get_profile

        plan = self.plan()
        for cap in (None, 3):
            with self.subTest(cap=cap):
                plan['cloud_proposal'] = {
                    'profile': get_profile('live-luna'), 'max_calls': cap, 'max_usd': .06,
                }
                with patch('data_collection.Camera.verification_runtime._provider',
                           return_value=SimpleNamespace(required_reservation_usd=.02)):
                    built = runtime_args(options(plan), plan, 'C', cloud_allowed=True)
                self.assertEqual(built.verification_hourly_calls, cap)
                self.assertEqual(built.verification_daily_calls, cap)
                self.assertEqual(built.verification_hourly_usd, .06)
                self.assertEqual(built.verification_daily_usd, .06)
        self.assertEqual(runtime_args(options(plan), plan, 'C').ai_verification, 'local')

    def test_c_acceptance_does_not_give_b_the_microphone(self):
        plan = self.plan()
        settings = options(plan, local_voice_feedback=True, voice_arm='C',
                           voice_backend='whisper', voice_profile='cosyvoice-native',
                           voice_require_hand_motion=True)
        baseline_runtime = runtime_args(settings, plan, 'B')
        c_runtime = runtime_args(settings, plan, 'C')
        self.assertFalse(baseline_runtime.local_voice_feedback)
        self.assertEqual(baseline_runtime.voice_backend, 'local')
        self.assertFalse(baseline_runtime.voice_require_hand_motion)
        self.assertTrue(c_runtime.local_voice_feedback)
        self.assertEqual(c_runtime.voice_backend, 'whisper')
        self.assertEqual(c_runtime.voice_profile, 'cosyvoice-native')
        self.assertTrue(c_runtime.voice_require_hand_motion)

    def test_finish_waits_for_a_completed_answer_to_be_polled(self):
        status = {'pending_questions': 0, 'unpolled_results': 1}
        voice = SimpleNamespace(worker=SimpleNamespace(
            active_question=lambda: None, pending_status=lambda: status))
        self.assertTrue(_voice_worker_busy(voice))
        status['unpolled_results'] = 0
        self.assertFalse(_voice_worker_busy(voice))

    def test_question_window_cannot_remove_stability_requirement(self):
        plan=self.plan()
        for seconds in (0.,.49,float('inf'),float('nan'),31.):
            with self.subTest(seconds=seconds),self.assertRaises(ValueError):
                run_live(options(plan,question_evidence_seconds=seconds))

    def test_heldout_and_post_training_cannot_learn(self):
        plan=self.plan()
        with self.assertRaises(ValueError):run_live(options(plan,environment='desk_new',allow_training_images=True))
        with self.assertRaises(ValueError):run_live(options(plan,phase='post_training_local_only',local_voice_feedback=True))
        with self.assertRaises(ValueError):run_live(options(plan,no_preview=True,local_voice_feedback=True))
        final_args=runtime_args(options(plan,environment='desk_new'),plan,'B')
        self.assertFalse(final_args.recognition_memory);self.assertFalse(final_args.ai_discovery_memory)
        self.assertEqual(final_args.recording_mode,'development') # Accounting remains available, learning stores disabled.

    def test_ask_audit_observes_actual_recognizer_call_not_ui_candidate(self):
        recognizer=Mock();recognizer.ask.return_value={'status':'recognized','text':'camera','confidence':.92,
            'diagnostics':{'stage':'complete','playback_completed':True,'listening_started':True,
                           'speech_detected':True,'asr_ms':1600.,'private_value':'camera'}}
        worker=Mock();worker.active_question.return_value={'question_id':'q1'}
        starts=[];finishes=[];outcomes=[]
        proxy=AskAuditProxy(recognizer,worker,starts.append,lambda question,duration:finishes.append((question,duration)),
                            on_outcome=lambda question,result:outcomes.append((question,result)))
        self.assertEqual(starts,[])
        answer=proxy.ask('What is that?',timeout_seconds=6)
        self.assertEqual(answer['text'],'camera');self.assertEqual(starts,[{'question_id':'q1'}])
        self.assertGreaterEqual(finishes[0][1],0.)
        self.assertEqual(outcomes[0][0]['question_id'],'q1')
        self.assertTrue(outcomes[0][1]['speech_detected'])
        self.assertTrue(outcomes[0][1]['playback_completed'])
        self.assertEqual(outcomes[0][1]['recognizer_status'],'recognized')
        self.assertNotIn('camera',str(outcomes))

    def test_paid_budget_install_error_disables_provider_and_keeps_local_policy(self):
        runtime=SimpleNamespace(engine=SimpleNamespace(provider=object(),config=SimpleNamespace(policy='adaptive')))
        recorder=Mock()
        with patch('data_collection.Camera.camera_ai_value_budget.install_study_budget',side_effect=ValueError('simulated integrity failure')):
            reason=_guard_cloud_runtime(runtime,recorder,phase='runtime',round_number=1)
        self.assertIn('ValueError',reason);self.assertIsNone(runtime.engine.provider)
        self.assertEqual(runtime.engine.config.policy,'local_only');self.assertEqual(recorder.record_event.call_count,1)

    def test_hourly_question_budget_survives_rounds_and_ignores_preparation_only_notes(self):
        from datetime import datetime,timezone
        def event(arm,qid,seconds,kind='question_asked'):
            return {'kind':'event','arm':arm,'question_id':qid,'event_type':kind,
                'recorded_at_utc':datetime.fromtimestamp(seconds,timezone.utc).isoformat()}
        rows=[event('B','old',100),event('B','new',4000),event('B','new',4001),event('C','c',4100),
            event('B','preparing',4200,'note')]
        result=_recent_question_history(rows,wall_seconds=5000)
        self.assertEqual(result,{'B':[4000.],'C':[4100.]})

    def test_one_pose_and_identical_checkpoints_reuse_all_exact_source_and_crop_pixels(self):
        context={arm:{'current_model_path':'V0','current_model_sha256':'a'*64}for arm in ('A','B','C')}
        loader=Mock(return_value='V0');pose=FakePose();detector=Detector();warmup=Mock(return_value={'a'*64:True})
        pipeline=SharedStudyVision(context,args(),'session',loader=loader,inference=detector,pipeline=pose,warmup=warmup)
        pixels=np.arange(120*160*3,dtype=np.uint8).reshape(120,160,3)
        meta={'session_id':'session','frame_id':1,'sample_id':'one','source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()}
        result=pipeline.infer(pixels,meta)
        self.assertEqual(loader.call_count,1);self.assertEqual(warmup.call_count,1);self.assertEqual(len(pose.calls),1)
        self.assertEqual(len(detector.calls),3) # Full frame and the two shared hand crops, once each.
        self.assertEqual(result['unique_inference_calls'],3);self.assertEqual(len(result['roi_signature']),2)
        self.assertEqual(result['full_frame']['A'],result['full_frame']['C'])
        for arm in ('A','B','C'):
            self.assertEqual(result['hand_roi'][arm]['sample_id'],'one')
        pipeline.close();self.assertTrue(pose.closed)

    def test_different_models_still_share_baseline_pose_geometry(self):
        context={arm:{'current_model_path':name,'current_model_sha256':name*64}for arm,name in zip(('A','B','C'),('a','b','c'))}
        detector=Detector();pose=FakePose()
        pipeline=SharedStudyVision(context,args(),'s',loader=lambda name:name,inference=detector,pipeline=pose,warmup=lambda *a:{})
        frame=np.arange(120*160*3,dtype=np.uint8).reshape(120,160,3)
        result=pipeline.infer(frame,{'session_id':'s','frame_id':1,'sample_id':'one','source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()})
        self.assertEqual(len(detector.calls),9);self.assertEqual(len(pose.calls),1)
        self.assertEqual(pose.calls[0][2]['model_name'],'a');self.assertEqual(result['unique_model_count'],3)
        pipeline.close()

    def test_wrong_hash_rejected_before_inference_and_zero_wrists_are_fallback(self):
        context={arm:{'current_model_path':'V0','current_model_sha256':'a'*64}for arm in ('A','B','C')}
        detector=Detector();pose=FakePose(reliable=False)
        pipeline=SharedStudyVision(context,args(),'s',loader=lambda p:p,inference=detector,pipeline=pose,warmup=lambda *a:{})
        frame=np.zeros((24,32,3),np.uint8)
        with self.assertRaises(ValueError):pipeline.infer(frame,{'source_frame_sha256':'wrong'})
        self.assertEqual(detector.calls,[])
        result=pipeline.infer(frame,{'session_id':'s','sample_id':'one','frame_id':1,'source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()})
        self.assertEqual(len(detector.calls),1);self.assertEqual(result['roi_signature'],[])
        self.assertTrue(all(value['status']=='FULL_FRAME_FALLBACK'for value in result['hand_roi'].values()))
        pipeline.close()

    def test_reconnection_resets_motion_reliability_and_cached_timing(self):
        context={arm:{'current_model_path':'V0','current_model_sha256':'a'*64}for arm in ('A','B','C')}
        pose=FakePose();pose.motion=Mock();pose.reliability=Mock()
        pose._last_yolo=1;pose._last_pose=2;pose._previous_sample=3
        pipeline=SharedStudyVision(context,args(),'s',loader=lambda p:p,inference=Detector(),pipeline=pose,warmup=lambda *a:{})
        pipeline.cache[('old',)]=None;pipeline.reset('CAMERA_DISCONNECTED')
        pose.motion.reset.assert_called_once_with('CAMERA_DISCONNECTED')
        pose.reliability.reset.assert_called_once_with('CAMERA_DISCONNECTED')
        self.assertIsNone(pose._previous_sample);self.assertIsNone(pose._last_pose)
        self.assertEqual(pipeline.cache,{});self.assertEqual(pose.resets,['CAMERA_DISCONNECTED'])
        pipeline.close()

    def test_camera_staleness_and_warmup_do_not_count_as_action_time(self):
        now=[0.];monitor=SourceMonitor(clock=lambda:now[0])
        for value in (0.,1.,2.):
            now[0]=value;monitor.submit({'frame':np.zeros((1,1,3),np.uint8)})
        self.assertEqual(monitor.state()['fresh_capture_seconds'],2.)
        monitor.begin_actions();self.assertEqual(monitor.state()['fresh_capture_seconds'],0.)
        now[0]=10.;self.assertEqual(monitor.state()['camera_status'],'STALE_OR_DISCONNECTED')
        monitor.submit({'frame':None});now[0]=12.;monitor.submit({'frame':np.zeros((1,1,3),np.uint8)})
        self.assertEqual(monitor.state()['fresh_capture_seconds'],0.);self.assertEqual(monitor.failures,1)

    def test_start_gate_requires_ready_display_and_explicit_enter_or_space_not_just_ui_true(self):
        identity={'session_id':'run_'+('a'*12),'frame_id':123,'sample_id':'b'*32,
            'timestamp_utc':'2026-12-09T19:00:00Z','source_frame_sha256':'c'*64}
        for key in(13,10,32):
            with self.subTest(key=key):
                gate=ParticipantStartGate(clock=lambda:12.)
                self.assertFalse(gate.acknowledge(key));self.assertFalse(gate.snapshot()['confirmed'])
                gate.mark_displayed(identity);self.assertFalse(gate.acknowledge(key))
                gate.mark_ready();self.assertFalse(gate.acknowledge(key))
                gate.mark_displayed(identity)
                self.assertEqual(gate.snapshot()['state'],'READY_NOT_STARTED')
                for invalid in(True,False,-1,ord('s'),ord('q')):self.assertFalse(gate.acknowledge(invalid))
                self.assertTrue(gate.acknowledge(key,synthetic=True));self.assertFalse(gate.acknowledge(key))
                state=gate.snapshot();self.assertEqual(state['state'],'STARTED')
                self.assertEqual(state['confirmation']['source_identity'],identity)
                self.assertTrue(state['confirmation']['is_simulated'])

    def test_native_start_click_requires_ready_and_displayed_identity(self):
        gate = ParticipantStartGate(clock=lambda: 12.)
        identity = {'session_id':'test-session','frame_id':1,'sample_id':'sample-1',
            'timestamp_utc':'2026-12-09T18:00:00Z','source_frame_sha256':'1'*64}
        gate.mark_displayed(identity)
        self.assertFalse(gate.acknowledge(-1, clicked=True))
        gate.mark_ready()
        self.assertFalse(gate.acknowledge(-1, clicked=True))
        gate.mark_displayed(identity)
        self.assertFalse(gate.acknowledge(-1, clicked=True, synthetic=True))
        self.assertTrue(gate.acknowledge(-1, clicked=True))
        self.assertEqual(gate.snapshot()['confirmation']['acknowledgement_source'], 'native_window_start_click')
        self.assertEqual(gate.snapshot()['confirmation']['source_identity'], identity)
        self.assertIsNone(gate.snapshot()['confirmation']['key'])

    def test_native_ready_preview_ignores_stray_quit_and_accepts_clicked_controls(self):
        cv2 = Mock(EVENT_LBUTTONDOWN=1, EVENT_LBUTTONUP=4, WND_PROP_VISIBLE=0,
                   FONT_HERSHEY_SIMPLEX=0, LINE_AA=0, error=RuntimeError)
        cv2.getWindowProperty.return_value = 1.
        frame = np.zeros((80, 360, 3), np.uint8)
        window = NativeTrialWindow(cv2, np)
        with patch('data_collection.Camera.verification_comparison._chinese_prompt_font', return_value=None):
            for key in (27, ord('q'), 27, ord('q')):
                cv2.waitKey.return_value = key
                self.assertEqual(window.show(frame, started=False, ready=True), (key, False, None))
            click = cv2.setMouseCallback.call_args.args[1]
            click(cv2.EVENT_LBUTTONUP, 14, 90, 0, None)  # no same-control down event
            self.assertEqual(window.show(frame, started=False, ready=True), (ord('q'), False, None))
            click(cv2.EVENT_LBUTTONDOWN, 14, 90, 0, None)
            click(cv2.EVENT_LBUTTONUP, 14, 90, 0, None)
            self.assertEqual(window.show(frame, started=False, ready=True), (ord('q'), True, None))
            click(cv2.EVENT_LBUTTONDOWN, 195, 90, 0, None)
            click(cv2.EVENT_LBUTTONUP, 195, 90, 0, None)
            self.assertEqual(window.show(frame, started=False, ready=True),
                             (ord('q'), False, 'native_window_cancel_click'))
            previous_displays = cv2.imshow.call_count
            cv2.getWindowProperty.return_value = 0.
            self.assertEqual(window.show(frame, started=False, ready=True), (-1, False, 'native_window_close'))
            self.assertEqual(cv2.imshow.call_count, previous_displays)

    def test_start_console_notice_falls_back_safely_on_non_utf8_windows_stdout(self):
        for acknowledged in(True,False):
            with self.subTest(acknowledged=acknowledged):
                output=io.BytesIO();stream=io.TextIOWrapper(output,encoding='cp1252')
                with patch('sys.stdout',stream):_print_start_message(acknowledged)
                stream.flush();message=output.getvalue().decode('cp1252')
                self.assertIn('Explicit start confirmed'if acknowledged else 'Unattended engineering started',message)
                self.assertTrue(message.isascii());stream.detach()

    def test_capture_subscriber_does_not_record_warmup_or_preconfirmation_packets(self):
        now=[0.];sink=Mock();monitor=SourceMonitor(sink,clock=lambda:now[0],wait_for_participant_start=True)
        packet={'frame':np.zeros((2,2,3),np.uint8),'received_monotonic':0.}
        monitor.submit(packet);now[0]=1.;monitor.submit(packet)
        self.assertEqual(monitor.state()['fresh_capture_seconds'],0.);sink.submit.assert_not_called()
        now[0]=5.;monitor.begin_actions()
        monitor.submit({**packet,'received_monotonic':4.99});sink.submit.assert_not_called()
        now[0]=5.1;monitor.submit({**packet,'received_monotonic':5.1})
        sink.submit.assert_called_once()

    def test_live_development_trial_loads_and_audits_prior_candidate(self):
        plan = self.plan()
        with ABCStudyRecorder(plan["plan"]) as recorder:
            append(recorder)
            _, receipt = rejected_checkpoint(recorder)
        loaded = []
        def create(context, settings, session):
            def load(path):
                loaded.append(path)
                return path
            return SharedStudyVision(context,settings,session,loader=load,inference=Detector(),
                pipeline=FakePose(reliable=False),warmup=lambda models,*a:{key:True for key in models})
        result = run_live(options(plan,execute=True,no_preview=True,round_number=2,
            development_prior_round_checkpoints=True,round_seconds=.16,max_wall_seconds=2),
            reader=Reader(),vision_factory=create,runtime_factory=Runtime,ui=lambda image,meta:{"start":True})
        self.assertEqual(result["status"],"CAPTURE_COMPLETED",result)
        proof = receipt["development_checkpoint_proof"]
        self.assertIn(proof["model_path"],loaded)
        self.assertEqual(len(loaded),2)
        run_dir = Path(result["directory"])
        configuration = json.loads((run_dir/"run_configuration.json").read_text(encoding="utf-8"))
        observed = json.loads((run_dir/"raw_observations.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(observed["configuration"]["model_provenance"],configuration["model_provenance"])
        self.assertEqual(configuration["model_provenance"]["B"]["model_sha256"],proof["model_sha256"])
        rows = read_records(plan["plan"])
        frames = [row for row in rows if row["kind"]=="frame" and row["round_number"]==2]
        self.assertTrue(frames)
        self.assertTrue(all(row["arms"]["B"]["development_checkpoint"]["production_adopted"] is False and
            row["arms"]["A"]["model_sha256"]==plan["baseline_sha256"] for row in frames))
        self.assertFalse(any(row["kind"]=="model_adopted" for row in rows))

    def _start_gate_trial(self,ui,*,max_wall_seconds=2.,**overrides):
        plan=self.plan();instances=[]
        class NoPrestartVoiceRuntime(Runtime):
            def __init__(self,settings,directory):
                super().__init__(settings,directory);instances.append(self);self.present_calls=0
                self.voice_feedback=SimpleNamespace(worker=SimpleNamespace(active_question=lambda:None,recognizer=Mock()),
                    annotate_live=lambda frame,*args:frame,live_question_overlay=lambda:None)
            def present_feedback(self,packet,*args,**kwargs):
                self.present_calls+=1
            def drain_user_feedback(self):return []
        def create(context,settings,session):
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),
                pipeline=FakePose(reliable=False),warmup=lambda models,*a:{key:True for key in models})
        settings=options(plan,execute=True,round_seconds=.12,max_wall_seconds=max_wall_seconds,
            local_voice_feedback=True,**overrides)
        result=run_live(settings,reader=Reader(),vision_factory=create,runtime_factory=NoPrestartVoiceRuntime,
            ui=lambda image,meta:ui(image,meta,instances))
        return plan,result,instances

    def test_visible_preview_alone_times_out_without_voice_actions_frames_or_opted_in_video(self):
        seen=[]
        def no_ack(image,meta,instances):
            seen.append(meta['participant_start'])
            self.assertTrue(meta['preview_only']);self.assertEqual(meta['elapsed'],0.)
            self.assertEqual(meta['capture_state']['fresh_capture_seconds'],0.)
            self.assertTrue(all(value.process_calls==value.present_calls==0 for value in instances))
            return True # Keeping a window alive is deliberately NOT a start.
        with patch('data_collection.Camera.camera_capture_video.CaptureVideoRecorder',
                side_effect=AssertionError('Video owner must not exist before start')):
            plan,result,instances=self._start_gate_trial(no_ack,max_wall_seconds=.25,
                record_video=True,save_review_frames=True)
        self.assertTrue(seen);self.assertEqual(result['status'],'NOT_STARTED')
        self.assertEqual(result['stop_reason'],'MAX_WALL_TIME_REACHED')
        self.assertFalse(result['participant_start_confirmed']);self.assertEqual(result['frames'],0)
        self.assertFalse(result['fresh_capture_duration_goal_met'])
        self.assertEqual(sum(result['model_processed_action_counts'].values()),0)
        self.assertTrue(all(value.process_calls==value.present_calls==0 for value in instances))
        self.assertFalse(any(row['kind']=='frame' or row.get('event_type')=='question_asked'
            for row in read_records(plan['plan'])))
        for pattern in('*.avi','*.mp4','*.png','*.jpg'):
            self.assertFalse(list(Path(plan['directory']).rglob(pattern)),pattern)
        self.assertFalse(Path(result['resource_samples']).exists())
        configuration=json.loads((Path(result['directory'])/'run_configuration.json').read_text(encoding='utf-8'))
        self.assertEqual(configuration['participant_start_gate']['initial_state'],'NOT_STARTED')

    def test_preview_can_cancel_before_explicit_start_without_formal_evidence(self):
        plan,result,instances=self._start_gate_trial(lambda *a:False)
        self.assertEqual(result['status'],'NOT_STARTED');self.assertEqual(result['stop_reason'],'USER_STOPPED')
        self.assertEqual(result['frames'],0);self.assertFalse(result['participant_start_confirmed'])
        self.assertFalse(any(row['kind']=='frame'for row in read_records(plan['plan'])))
        self.assertTrue(all(value.closed for value in instances))

    def test_explicit_simulation_ack_starts_only_after_ready_preview_and_records_one_confirmation(self):
        calls=[]
        def delayed_ack(image,meta,instances):
            calls.append(meta['participant_start'])
            if not meta['participant_start']['confirmed']:
                self.assertEqual(meta['elapsed'],0.)
                self.assertTrue(all(value.process_calls==value.present_calls==0 for value in instances))
            return {'start':True}if len(calls)>=3 else True
        plan,result,instances=self._start_gate_trial(delayed_ack)
        self.assertEqual(result['status'],'CAPTURE_COMPLETED',result)
        self.assertTrue(result['participant_start_confirmed']);self.assertGreater(result['frames'],0)
        self.assertEqual(calls[0]['state'],'READY_NOT_STARTED')
        self.assertTrue(any(value.process_calls>0 for value in instances))
        notes=[row for row in read_records(plan['plan'])if row.get('note_type')=='participant_start_confirmed']
        self.assertEqual(len(notes),1);self.assertTrue(notes[0]['participant_start']['confirmation']['is_simulated'])
        self.assertTrue((Path(result['directory'])/'participant_start.json').is_file())
        self.assertGreaterEqual(result['first_formal_source_received_monotonic'],
            result['participant_start']['confirmation']['confirmed_monotonic'])

    def test_preconfirmation_received_packets_cannot_become_formal_after_ack(self):
        plan=self.plan();selected=threading.Event();replayed=[]
        class DelayedPacketReader(Reader):
            def __init__(self):super().__init__();self.first_receive=None
            def read(self,timeout=.05):
                sink=self.sink;self.sink=None
                try:packet=super().read(timeout)
                finally:self.sink=sink
                if self.first_receive is None:self.first_receive=packet['received_monotonic']
                if selected.is_set()and len(replayed)<2:
                    packet['received_monotonic']=self.first_receive;replayed.append(packet['source_frame_id'])
                if sink:sink(packet)
                return packet
        def create(context,settings,session):
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),
                pipeline=FakePose(reliable=False),warmup=lambda models,*a:{key:True for key in models})
        def acknowledge(image,meta):
            selected.set();return {'start':True}
        result=run_live(options(plan,execute=True,no_preview=True,round_seconds=.16,max_wall_seconds=2),
            reader=DelayedPacketReader(),vision_factory=create,runtime_factory=Runtime,ui=acknowledge)
        self.assertEqual(result['status'],'CAPTURE_COMPLETED');self.assertEqual(len(replayed),2)
        rows=[row for row in read_records(plan['plan'])if row['kind']=='frame']
        self.assertTrue(rows)
        self.assertTrue(all(row['source_identity']['frame_id']not in replayed for row in rows),
            {'formal':[row['source_identity']['frame_id']for row in rows],'replayed':replayed,
                'confirmation':result['participant_start']['confirmation']})
        ack=result['participant_start']['confirmation']['confirmed_monotonic']
        observations=[json.loads(line)for line in(Path(result['directory'])/'raw_observations.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertTrue(all(row['received_monotonic']>=ack for row in observations))

    def test_headless_engineering_requires_explicit_opt_out_and_cannot_enable_voice_or_learning(self):
        plan=self.plan()
        with self.assertRaises(ValueError):
            run_live(options(plan,execute=True,no_preview=True),reader=Reader(),vision_factory=lambda *a:None)
        for updates in({'no_preview':False},{'local_voice_feedback':True},{'allow_training_images':True},
                {'action_profile':'local-question-object'}):
            values={'no_preview':True,'participant_start_confirmation':False,**updates}
            with self.subTest(updates=updates),self.assertRaises(ValueError):run_live(options(plan,**values))
        def create(context,settings,session):
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),
                pipeline=FakePose(reliable=False),warmup=lambda models,*a:{key:True for key in models})
        result=run_live(options(plan,execute=True,no_preview=True,participant_start_confirmation=False,
            round_seconds=.10,max_wall_seconds=2),reader=Reader(),vision_factory=create,runtime_factory=Runtime)
        self.assertEqual(result['status'],'CAPTURE_COMPLETED')
        self.assertFalse(result['participant_start_confirmed']);self.assertFalse(result['participant_actions_verified'])
        self.assertTrue(result['unattended_engineering_no_participant_validation'])
        self.assertEqual(result['participant_start']['state'],'UNATTENDED_ENGINEERING_STARTED')
        self.assertFalse(any(row.get('note_type')=='participant_start_confirmed'for row in read_records(plan['plan'])))

    def test_exact_repeated_source_pixels_pause_actions_without_claiming_outage(self):
        now=[0.];monitor=SourceMonitor(clock=lambda:now[0]);frame=np.zeros((2,2,3),np.uint8)
        for number in range(13):
            now[0]=number*.5;monitor.submit({'frame':frame.copy()})
        state=monitor.state();self.assertTrue(state['actions_clock_paused_content'])
        self.assertEqual(state['camera_status'],'CONNECTED');self.assertEqual(state['fresh_capture_seconds'],4.)
        changed=frame.copy();changed[0,0,0]=1;now[0]=6.5;monitor.submit({'frame':changed})
        self.assertFalse(monitor.state()['actions_clock_paused_content'])
        now[0]=7.;monitor.submit({'frame':changed})
        self.assertEqual(monitor.state()['fresh_capture_seconds'],4.5)

    def test_synthetic_single_reader_full_trial_records_failures_as_unavailable_not_empty_success(self):
        plan=self.plan();reader=Reader();instances=[];poses=[]
        def create(context,settings,session):
            pose=FakePose(reliable=False);poses.append(pose)
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),pipeline=pose,
                warmup=lambda models,*a:{key:True for key in models})
        def runtime(settings,directory):
            result=Runtime(settings,directory);instances.append(result);return result
        result=run_live(options(plan,execute=True,no_preview=True,round_seconds=.12,max_wall_seconds=2),reader=reader,
            vision_factory=create,runtime_factory=runtime,ui=lambda image,meta:{'start':True})
        self.assertEqual(result['status'],'CAPTURE_COMPLETED',result);self.assertGreater(result['frames'],1)
        self.assertTrue(reader.closed);self.assertEqual(len(instances),1);self.assertTrue(instances[0].closed)
        self.assertTrue(poses[0].closed);self.assertFalse(result['c_executed']);self.assertFalse(result['training_started'])
        rows=[r for r in read_records(plan['plan'])if r['kind']=='frame']
        self.assertTrue(rows)
        for row in rows:
            self.assertEqual(row['arms']['C']['status'],'UNAVAILABLE');self.assertEqual(row['arms']['C']['predictions'],[])
            self.assertTrue(all(row['arms'][arm]['source_identity']==row['source_identity']for arm in ('A','B','C')))
        self.assertEqual(list(Path(plan['directory']).rglob('*.png')),[])
        self.assertEqual(list(Path(plan['directory']).rglob('*.avi')),[])

    def test_opted_in_review_saves_exact_original_and_manifest_without_video(self):
        plan=self.plan();reader=Reader()
        def create(context,settings,session):
            return SharedStudyVision(context,settings,session,loader=lambda p:'V0',inference=Detector(),pipeline=FakePose(reliable=False),
                warmup=lambda models,*a:{key:True for key in models})
        result=run_live(options(plan,execute=True,no_preview=True,round_seconds=.32,max_wall_seconds=2,save_review_frames=True),
            reader=reader,vision_factory=create,runtime_factory=Runtime,ui=lambda image,meta:{'start':True})
        value=json.loads(Path(result['saved_sources']).read_text(encoding='utf-8'));self.assertTrue(value['sources'])
        import cv2
        for item in value['sources']:
            path=Path(result['saved_sources']).parent/item['image_path'];self.assertTrue(path.is_file())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),item['image_sha256'])
            pixels=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            self.assertEqual(hashlib.sha256(pixels.tobytes()).hexdigest(),item['source_frame_sha256'])
        self.assertEqual(list(Path(plan['directory']).rglob('*.avi')),[])


if __name__=='__main__':unittest.main()
