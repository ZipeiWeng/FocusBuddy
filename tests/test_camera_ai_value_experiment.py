"""A/B/C protocol tests with synthetic pixels/checkpoint bytes, never a model."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import numpy as np

from data_collection.Camera import camera_ai_value_experiment as study
from data_collection.Camera.camera_model_versions import freeze_baseline
from scripts.run_camera_ai_value_study import main


class StudyAppendTests(unittest.TestCase):
    def test_transient_windows_sharing_conflict_retries_only_the_open(self):
        stream = Mock()
        path = Mock()
        path.open.side_effect = [PermissionError("sharing"), PermissionError("sharing"), stream]
        with patch.object(study, "local_path", return_value=path), \
                patch.object(study, "os", SimpleNamespace(name="nt")), patch.object(study.time, "sleep") as pause:
            self.assertIs(study._open_append("observations.jsonl"), stream)
        self.assertEqual(path.open.call_args_list, [call("ab")] * 3)
        self.assertEqual(pause.call_args_list, [call(.02), call(.04)])
        stream.write.assert_not_called()


def fixture(root,*,simulation=True,cloud=False):
    source=root/'fixture.pt';source.write_bytes(b'SYNTHETIC_CHECKPOINT_NOT_A_MODEL')
    baseline=freeze_baseline(source,root/'versions')
    plan=study.prepare_study(root/'study',baseline['manifest_path'],classes=['cell phone','bottle','camera','speaker'],
        environments={'desk_dev':'development','desk_new':'final_test'},simulation=simulation,
        cloud_profile={'model':'fake-cloud-test-only'}if cloud else None,cloud_calls=6 if cloud else 0,cloud_usd=1.2 if cloud else 0)
    return plan,baseline


def source(number=1,*,session='session',pixels=None):
    pixels=np.full((24,32,3),number,np.uint8)if pixels is None else pixels
    return pixels,{'session_id':session,'frame_id':number,'sample_id':f'sample-{number}',
        'timestamp_utc':f'2026-12-09T12:00:{number:02d}Z','source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()}


def outputs(plan,meta,*,predictions=None,simulation=None):
    names=predictions or {'A':['bottle'],'B':['camera'],'C':['camera']}
    return {arm:{'source_identity':deepcopy(meta),'predictions':[{'class_name':name,'source':'local','accepted':True}for name in names[arm]],
        'model_sha256':plan['baseline_sha256'],'status':'OK','is_mock':plan['simulation']if simulation is None else simulation,
        'cloud_vision_enabled':False,'decision_latency_ms':50.,'unknown':False,
        'memory_enabled':False,'voice_feedback_enabled':False}for arm in study.ARMS}


def append(recorder,number=1,*,arms=None,environment='desk_dev',group='capture',event='event',elapsed=None,phase='runtime',round_number=1):
    pixels,meta=source(number)
    row=recorder.append_frame(meta,outputs(recorder.plan,meta)if arms is None else arms,environment_id=environment,
        capture_group=group,event_id=event,elapsed_seconds=number-1 if elapsed is None else elapsed,phase=phase,round_number=round_number)
    return pixels,meta,row


def rejected_checkpoint(recorder, arm="B", round_number=1):
    plan = recorder.plan
    batch = Path(plan["arms"][arm]["training_root"]) / "study_batches" / f"test_round_{round_number}"
    manifest = batch / "models" / "test_candidate" / "candidate_manifest.json"
    manifest.parent.mkdir(parents=True)
    weights = manifest.parent / "best.pt"
    weights.write_bytes(f"synthetic checkpoint {arm} round {round_number}".encode())
    model_hash = study.file_hash(weights)
    manifest.write_text(json.dumps({"schema_version":"camera_simulated_candidate_v1","training_started":True,
        "training_completed":True,"baseline_weights_modified":False,"baseline_manifest":plan["baseline_manifest"],
        "baseline_sha256":plan["baseline_sha256"],"parent_model_sha256":plan["baseline_sha256"],
        "candidate_model_path":str(weights),"candidate_model_sha256":model_hash}), encoding="utf-8")
    audit = batch / "outcome.json"
    audit.write_text(json.dumps({"training_started":True,"training_completed":True,"status":"REJECTED",
        "candidate_manifest":str(manifest),"candidate_sha256":model_hash,"parent_sha256":plan["baseline_sha256"],
        "round_record":{"study_id":plan["study_id"],"study_plan_sha256":plan["plan_sha256"],"study_arm":arm,
            "data_role":"development","session_ids":["session"],"enhanced_sha256":plan["baseline_sha256"]}}),
        encoding="utf-8")
    receipt = recorder.record_event(arm, "training_result", round_number=round_number, status="REJECTED",
        candidate_registered=False, training_started=True, training_completed=True, execute_requested=True,
        candidate_manifest=str(manifest), audit_path=str(audit))
    return weights, receipt


def references(plan,sources,*,environment='desk_dev',group='capture',classes=('camera',)):
    return {'schema_version':study.REFERENCE_VERSION,'plan_sha256':plan['plan_sha256'],'independent_human_reference':True,
        'sources':[{**deepcopy(meta),'classes':list(classes),'label_source':'User','reviewer':'synthetic human fixture',
            'annotation_id':'annotation-'+str(meta['frame_id']),'frame_complete':True,'used_for_training':False,
            'environment_id':environment,'capture_group':group}for meta in sources]}


class ABCStudyTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)

    def case(self,**options):return fixture(self.root,**options)

    def recorder(self,plan,**options):
        value=study.ABCStudyRecorder(plan['plan'],**options);self.addCleanup(value.close);return value

    def test_prepare_no_devices_api_key_training_or_shared_branch_state(self):
        with patch('os.environ.get',side_effect=AssertionError('No key lookup')):
            plan,baseline=self.case()
        self.assertFalse(plan['camera_opened']);self.assertEqual(plan['api_calls'],0);self.assertFalse(plan['key_loaded'])
        self.assertEqual(plan['arms']['B']['initial_model_sha256'],plan['arms']['C']['initial_model_sha256'])
        self.assertNotEqual(plan['arms']['B']['memory_root'],plan['arms']['C']['memory_root'])
        self.assertIsNone(plan['arms']['A']['memory_root']);self.assertFalse(plan['cloud_proposal']['authorized'])
        self.assertEqual(list(Path(plan['directory']).rglob('*.png')),[])
        self.assertEqual(study.load_plan(plan['plan'])['baseline_sha256'],baseline['sha256'])

    def test_plan_copy_edit_baseline_change_and_cross_branch_roots_rejected(self):
        plan,_=self.case();path=Path(plan['plan']);raw=path.read_bytes()
        copied=self.root/'copied';copied.mkdir();(copied/'plan.json').write_bytes(raw)
        with self.assertRaises(ValueError):study.load_plan(copied/'plan.json')
        changed=json.loads(raw);changed['response_deadline_seconds']=1
        path.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):study.load_plan(path)
        path.write_bytes(raw);changed=json.loads(raw);changed['arms']['B']['memory_root']=changed['arms']['C']['memory_root']
        changed['plan_sha256']=study._sha({k:v for k,v in changed.items()if k!='plan_sha256'});path.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):study.load_plan(path)
        path.write_bytes(raw);Path(plan['arms']['A']['initial_model_path']).write_bytes(b'CHANGED')
        with self.assertRaises(ValueError):study.load_plan(path)

    def test_exact_frame_alignment_all_arms_and_append_only_chain(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        with self.assertRaises(ValueError):append(recorder)
        with self.assertRaises(ValueError):
            changed=outputs(plan,source(2)[1]);changed['C']['source_identity']['source_frame_sha256']='f'*64
            append(recorder,2,arms=changed)
        append(recorder,2);rows=study.read_records(plan['plan']);self.assertEqual(len(rows),2)
        self.assertEqual(rows[1]['previous_record_sha256'],rows[0]['record_sha256'])
        for arm in study.ARMS:self.assertEqual(rows[0]['arms'][arm]['source_identity'],study._source(meta))
        path=Path(plan['directory'])/'observations.jsonl';data=path.read_text();path.write_text(data.replace('"bottle"','"speaker"',1))
        with self.assertRaises(ValueError):study.read_records(plan['plan'])

    def test_second_writer_and_reopening_cannot_recount_old_frames(self):
        plan,_=self.case();first=self.recorder(plan);append(first)
        with self.assertRaises(ValueError):study.ABCStudyRecorder(plan['plan'])
        first.close();second=self.recorder(plan)
        with self.assertRaises(ValueError):append(second)

    def test_a_b_cloud_ai_or_enhanced_state_leak_is_rejected(self):
        plan,_=self.case();recorder=self.recorder(plan)
        for change in ('cloudB','aiB','aiLabelB','userA','sharedRoot','wrongModel','missingArm','mockAsReal'):
            with self.subTest(change=change):
                meta=source()[1];arms=outputs(plan,meta)
                if change=='cloudB':arms['B']['cloud_vision_enabled']=True
                elif change=='aiB':arms['B']['predictions'][0]['source']='ai_cache'
                elif change=='aiLabelB':arms['B']['predictions'][0].update(source='cache',label_source='AI')
                elif change=='userA':arms['A']['predictions'][0]['source']='user'
                elif change=='sharedRoot':arms['B']['memory_root']=plan['arms']['C']['memory_root']
                elif change=='wrongModel':arms['B']['model_sha256']='d'*64
                elif change=='missingArm':del arms['C']
                elif change=='mockAsReal':arms['B']['is_mock']=False
                with self.assertRaises((ValueError,PermissionError)):append(recorder,arms=arms)

    def test_cloud_plan_is_not_approval_and_simulation_cannot_enable_cloud(self):
        with self.assertRaises(ValueError):self.case(cloud=True)
        # Use another output fixture root; the first preparation failed before creating a study.
        plan,_=self.case(simulation=False,cloud=True);recorder=self.recorder(plan)
        self.assertFalse(recorder.cloud_allowed)
        with self.assertRaises(PermissionError):recorder.record_event('C','api_request',request_id='r')
        for change in ('none','noUpload','wrongPlan','noReference'):
            approval={'explicit_user_approval':True,'source_upload_approved':True,'plan_sha256':plan['plan_sha256'],
                'approved_calls':6,'approved_usd':1.2,'approval_verbatim':'SYNTHETIC TEST ONLY'}
            if change=='none':approval['explicit_user_approval']=False
            elif change=='noUpload':approval['source_upload_approved']=False
            elif change=='wrongPlan':approval['plan_sha256']='f'*64
            else:approval.pop('approval_verbatim')
            with self.assertRaises(PermissionError):recorder._authorize(approval)

    def test_cost_only_plan_requires_explicit_positive_money_and_exact_null_approval(self):
        numbered,baseline=self.case(simulation=False,cloud=True)
        old_bytes=Path(numbered['plan']).read_bytes()
        plan=study.prepare_study(self.root/'cost_only',baseline['manifest_path'],classes=['camera'],
            environments={'dev':'development'},cloud_profile={'model':'fake-test-only'},cloud_calls=None,cloud_usd=1.2)
        self.assertIsNone(plan['cloud_proposal']['max_calls'])
        self.assertEqual(plan['cloud_proposal']['call_limit_policy'],'cost_only_explicit_null_v1')
        self.assertEqual(Path(numbered['plan']).read_bytes(),old_bytes)
        self.assertNotIn('call_limit_policy',numbered['cloud_proposal'])
        recorder=self.recorder(plan);self.assertFalse(recorder.cloud_allowed)
        approval={'explicit_user_approval':True,'source_upload_approved':True,'plan_sha256':plan['plan_sha256'],
            'approved_calls':None,'approved_usd':1.2,'approval_verbatim':'SYNTHETIC UNIT TEST ONLY'}
        for mutation in('missing_calls','numeric_calls','wrong_usd','missing_usd','bool_usd','wrong_plan'):
            changed=deepcopy(approval)
            if mutation=='missing_calls':changed.pop('approved_calls')
            elif mutation=='numeric_calls':changed['approved_calls']=1000000
            elif mutation=='wrong_usd':changed['approved_usd']=1.2000001
            elif mutation=='missing_usd':changed.pop('approved_usd')
            elif mutation=='bool_usd':changed['approved_usd']=True
            else:changed['plan_sha256']='f'*64
            with self.subTest(mutation=mutation),self.assertRaises(PermissionError):recorder._authorize(changed)
        recorder._authorize(approval);self.assertTrue(recorder.cloud_allowed)
        for number in range(9):
            recorder.record_event('C','api_request',request_id='synthetic_cost_only_'+str(number),reserved_usd=.02)
            recorder.record_event('C','api_result',request_id='synthetic_cost_only_'+str(number),estimated_cost_usd=.01,status='confirmed_candidate')
        result=study.evaluate_study(plan['plan'])
        self.assertIsNone(result['declared_cloud_budget']['max_calls'])
        self.assertFalse(result['declared_cloud_budget']['overrun_observed'])
        self.assertIsNone(result['comparisons']['C_minus_B']['precision'])
        for usd in(0.,-1.,float('inf'),float('nan'),True):
            with self.subTest(usd=usd),self.assertRaises(ValueError):
                study.prepare_study(self.root/'bad_cost',baseline['manifest_path'],classes=['camera'],
                    environments={'dev':'development'},cloud_profile={'model':'fake-test-only'},cloud_calls=None,cloud_usd=usd)
        with self.assertRaises(ValueError):study.prepare_study(self.root/'bad_simulation',baseline['manifest_path'],classes=['camera'],
            environments={'dev':'development'},simulation=True,cloud_profile={'model':'fake-test-only'},cloud_calls=None,cloud_usd=1.)

    def test_failing_arm_is_recorded_as_failure_not_normal_empty_scene(self):
        plan,_=self.case();recorder=self.recorder(plan);meta=source()[1];arms=outputs(plan,meta)
        arms['B'].update(status='ERROR',predictions=[],unknown=True)
        append(recorder,arms=arms);result=study.evaluate_study(plan['plan'],references(plan,[meta]))
        self.assertEqual(result['arms']['B']['inference_failure_frames'],1)
        self.assertEqual(result['arms']['B']['classification']['fn'],1)
        self.assertEqual(result['arms']['B']['unknown_frame_rate'],1.)
        self.assertEqual(result['arms']['B']['timely_class_event_success_rate'],0.)
        self.assertIsNone(result['arms']['B']['first_correct_class_latency_seconds']['p50'])

    def test_class_presence_deduplicates_same_class_and_has_no_iou_gate(self):
        plan,_=self.case();recorder=self.recorder(plan);meta=source()[1];arms=outputs(plan,meta)
        arms['A']['predictions']=[{'class_name':'camera','source':'local','bbox_xyxy':[0,0,2,2]},
            {'class_name':'camera','source':'local','bbox_xyxy':[20,20,31,23]}]
        append(recorder,arms=arms);result=study.evaluate_study(plan['plan'],references(plan,[meta]))
        self.assertEqual(result['arms']['A']['classification']['tp'],1)
        self.assertEqual(result['arms']['A']['classification']['f1'],1.)
        self.assertEqual(result['arms']['A']['per_class']['camera']['fp'],0)

    def test_whole_frame_coco_universe_keeps_chair_and_canonical_display_group(self):
        _,baseline=self.case()
        plan=study.prepare_study(self.root/'whole-frame',baseline['manifest_path'],classes=['camera','speaker','laptop','tv'],
            environments={'desk_dev':'development'},simulation=True,include_coco_classes=True)
        self.assertEqual(plan['coco_source_class_count'],80)
        self.assertIn('chair',plan['classes']);self.assertIn('camera',plan['classes']);self.assertIn('speaker',plan['classes'])
        self.assertEqual(plan['classes'].count('monitor'),1)
        self.assertNotIn('laptop',plan['classes']);self.assertNotIn('tv',plan['classes'])
        recorder=self.recorder(plan);meta=source()[1]
        arms=outputs(plan,meta,predictions={arm:['chair']for arm in study.ARMS});append(recorder,arms=arms)
        result=study.evaluate_study(plan['plan'],references(plan,[meta],classes=('chair',)))
        for arm in study.ARMS:
            self.assertEqual(result['arms'][arm]['classification']['tp'],1)
            self.assertEqual(result['arms'][arm]['classification']['fp'],0)
            self.assertEqual(result['arms'][arm]['classification']['f1'],1.)

    def test_universe_violations_preserve_raw_capture_and_require_protocol_revision_only_at_scoring(self):
        plan,_=self.case();recorder=self.recorder(plan);meta=source()[1]
        arms=outputs(plan,meta);arms['A']['predictions']=[{'class_name':'chair','source':'local'}]
        append(recorder,arms=arms)
        stored=study.read_records(plan['plan'])[0]
        self.assertEqual(stored['arms']['A']['predictions'][0]['class_name'],'chair')
        self.assertTrue(stored['arms']['A']['predictions'][0]['accepted'])
        pending=study.evaluate_study(plan['plan']);self.assertEqual(pending['undeclared_predicted_classes'],['chair'])
        with self.assertRaisesRegex(ValueError,'Accepted predictions contain undeclared classes: chair'):
            study.evaluate_study(plan['plan'],references(plan,[meta]))
        with self.assertRaisesRegex(ValueError,'Ground truth contains undeclared classes: chair'):
            study.evaluate_study(plan['plan'],references(plan,[meta],classes=('chair',)))

    def test_no_gt_means_no_scores_and_simulation_never_establishes_real_accuracy(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        missing=study.evaluate_study(plan['plan']);self.assertIsNone(missing['arms']['B']['classification'])
        self.assertEqual(missing['unscored_frames'],1);self.assertIsNone(missing['comparisons']['C_minus_B']['f1'])
        scored=study.evaluate_study(plan['plan'],references(plan,[meta]))
        self.assertEqual(scored['status'],'SIMULATED_NOT_ACCURACY_EVIDENCE');self.assertFalse(scored['independent_cross_environment_acceptance'])

    def test_independent_human_complete_and_nontraining_references_are_required(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        for change in ('ai','incomplete','trained','assisted','wrongPlan','unknownClass','wrongGroup','duplicate'):
            value=references(plan,[meta]);item=value['sources'][0]
            if change=='ai':item['label_source']='AI'
            elif change=='incomplete':item['frame_complete']=False
            elif change=='trained':item['used_for_training']=True
            elif change=='assisted':value['label_assistance_source_sha256']=[meta['source_frame_sha256']]
            elif change=='wrongPlan':value['plan_sha256']='e'*64
            elif change=='unknownClass':item['classes']=['new undeclared object']
            elif change=='wrongGroup':item['capture_group']='other'
            else:value['sources'].append(deepcopy(item))
            with self.subTest(change=change),self.assertRaises(ValueError):study.evaluate_study(plan['plan'],value)
        for malformed in(None,'camera'):
            value=references(plan,[meta]);value['sources'][0]['classes']=malformed
            with self.assertRaises(ValueError):study.evaluate_study(plan['plan'],value)

    def test_dataset_groups_cannot_be_relabeled_to_final_test(self):
        plan,_=self.case();recorder=self.recorder(plan);_,first,_=append(recorder)
        _,second,_=append(recorder,2,environment='desk_new')
        ref=references(plan,[first]);item=references(plan,[second],environment='desk_new')['sources'][0]
        ref['sources'].append(item)
        with self.assertRaises(ValueError):study.evaluate_study(plan['plan'],ref)

    def test_timeliness_counts_unresolved_events_and_latency_percentiles(self):
        plan,_=self.case();recorder=self.recorder(plan);sources=[]
        for n,elapsed in((1,0.),(2,2.),(3,6.)):
            meta=source(n)[1];sources.append(meta)
            pred={'A':['bottle'],'B':[]if n==1 else['camera'],'C':['camera']}
            arms=outputs(plan,meta,predictions=pred);arms['B']['unknown']=n==1
            append(recorder,n,arms=arms,elapsed=elapsed)
        result=study.evaluate_study(plan['plan'],references(plan,sources))
        self.assertEqual(result['arms']['B']['first_correct_class_latency_seconds']['p50'],2.05)
        self.assertEqual(result['arms']['A']['timely_class_event_success_rate'],0.)
        self.assertEqual(result['arms']['C']['timely_class_event_success_rate'],1.)
        self.assertEqual(result['independent_event_groups'],1)
        self.assertAlmostEqual(result['arms']['B']['unknown_frame_rate'],1/3)
        self.assertEqual(result['comparisons']['B_minus_A']['f1'],.8)

    def test_post_training_phase_requires_only_local_predictions_and_disabled_memory(self):
        plan,_=self.case();recorder=self.recorder(plan);meta=source()[1]
        for change in ('memory','voice','userLabel','cacheLabel','missingProvenance','localButUserAuthority'):
            arms=outputs(plan,meta)
            if change=='memory':arms['B']['memory_enabled']=True
            elif change=='voice':arms['C']['voice_feedback_enabled']=True
            elif change=='userLabel':arms['C']['predictions'][0]['source']='user'
            elif change=='cacheLabel':arms['B']['predictions'][0]['source']='cache'
            elif change=='missingProvenance':arms['B']['predictions'][0].pop('source')
            else:arms['B']['predictions'][0]['identity_authority']='user'
            with self.subTest(change=change),self.assertRaises(ValueError):append(recorder,arms=arms,phase='post_training_local_only')
        append(recorder,phase='post_training_local_only')
        self.assertEqual(study.evaluate_study(plan['plan'],phase='runtime')['arms']['A']['frames'],0)

    def test_shared_source_runner_uses_exact_pixels_once_and_isolates_processor_mutation(self):
        plan,_=self.case();recorder=self.recorder(plan);pixels,meta=source();before=pixels.copy();seen=[]
        def process(arm):
            def call(frame,source_meta,context):
                seen.append((arm,hashlib.sha256(frame.tobytes()).hexdigest(),context['shared']))
                if arm=='A':frame[:]=255;source_meta['frame_id']=999
                return outputs(plan,meta)[arm]
            return call
        result=study.run_shared_source(recorder,[{'frame':pixels,'meta':meta,'environment_id':'desk_dev','capture_group':'capture',
            'event_id':'event','elapsed_seconds':0.,'shared':{'pose':'synthetic shared pose'}}],{arm:process(arm)for arm in study.ARMS})
        self.assertEqual(result['frames'],1);self.assertEqual({v[1]for v in seen},{meta['source_frame_sha256']})
        np.testing.assert_array_equal(pixels,before);self.assertFalse(result['this_function_opens_camera'])

    def test_shared_source_processor_exception_and_capture_failure_remain_traceable(self):
        plan,_=self.case();recorder=self.recorder(plan);pixels,meta=source()
        def fail(*args):raise RuntimeError('synthetic failure')
        processors={arm:(fail if arm=='B'else lambda *args,a=arm:outputs(plan,meta)[a])for arm in study.ARMS}
        packets=[{'frame':None,'meta':{'camera_status':'DISCONNECTED'}},
            {'frame':pixels,'meta':meta,'environment_id':'desk_dev','capture_group':'capture','event_id':'event','elapsed_seconds':0.}]
        result=study.run_shared_source(recorder,packets,processors)
        self.assertEqual(result['capture_failures'],1)
        rows=study.read_records(plan['plan']);self.assertEqual(rows[0]['event_type'],'capture_unavailable')
        self.assertEqual(rows[1]['arms']['B']['status'],'ERROR');self.assertEqual(rows[1]['arms']['B']['predictions'],[])

    def test_questions_and_user_time_are_distinct_from_api_usage(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        recorder.record_event('B','question_asked',source_identity=meta,question_id='q1')
        recorder.record_event('B','question_asked',source_identity=meta,question_id='q1')
        recorder.record_event('B','user_answer',source_identity=meta,question_id='q1',user_seconds=3.2,answer_status='corrected')
        recorder.record_event('C','question_asked',source_identity=meta,question_id='q2')
        recorder.record_event('C','user_answer',source_identity=meta,question_id='q2',user_seconds=6.,answer_status='timeout')
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['arms']['B']['user_questions'],1);self.assertEqual(result['arms']['B']['user_answer_seconds'],3.2)
        self.assertEqual(result['arms']['C']['unanswered_or_unusable_answers'],1)
        self.assertEqual(result['arms']['B']['api_requests'],0);self.assertFalse(result['cloud_component_exercised'])
        self.assertIn('distinct_dialogue_question_id',result['arms']['B']['user_question_measurement_scope'])
        self.assertEqual(result['arms']['B']['user_time_measurement_scope'],'recognizer_ask_wall_time_only; manual annotation time unmeasured')

    def test_manual_annotation_burden_is_counted_without_changing_recognition_scores(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        truth=references(plan,[meta]);before=study.evaluate_study(plan['plan'],truth)
        for _ in range(2):
            recorder.record_event('B','note',source_identity=meta,note_type='user_initiated_box_review_saved',
                review_directory='synthetic-review-1',round_number=1)
            recorder.record_event('B','note',source_identity=meta,note_type='user_manual_box_review_admitted',round_number=1)
        after=study.evaluate_study(plan['plan'],truth)
        self.assertEqual(after['arms']['B']['manual_review_requests'],1)
        self.assertEqual(after['arms']['B']['manual_review_admitted_frames'],1)
        self.assertEqual(after['arms']['B']['admitted_frames'],1)
        self.assertEqual(after['arms']['B']['manual_review_admission_events'],2)
        self.assertIsNone(after['arms']['B']['manual_annotation_time_seconds'])
        self.assertIn('manual_annotation_burden_unmeasured',after['missing_evidence'])
        self.assertIn('manual_annotation_burden_unmeasured',after['comparisons']['C_minus_B']['missing_evidence'])
        self.assertFalse(after['comparisons']['C_minus_B']['equal_human_effort_gain_established'])
        for arm in study.ARMS:self.assertEqual(before['arms'][arm]['classification'],after['arms'][arm]['classification'])
        self.assertEqual(before['comparisons']['C_minus_B']['f1'],after['comparisons']['C_minus_B']['f1'])
        post=study.evaluate_study(plan['plan'],phase='post_training_local_only')
        self.assertEqual(post['arms']['B']['manual_review_requests'],0)
        self.assertTrue(post['arms']['B']['manual_annotation_burden_unmeasured_in_study_history'])
        self.assertIn('manual_annotation_burden_unmeasured',post['comparisons']['C_minus_B']['missing_evidence'])

    def test_manual_admission_without_source_is_not_invented_as_an_admitted_frame(self):
        plan,_=self.case();recorder=self.recorder(plan)
        recorder.record_event('C','note',note_type='user_manual_box_review_admitted')
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['arms']['C']['manual_review_admitted_frames'],0)
        self.assertEqual(result['arms']['C']['manual_admission_events_without_source_identity'],1)
        self.assertIn('manual_annotation_burden_unmeasured',result['comparisons']['C_minus_B']['missing_evidence'])

    def test_event_phase_round_and_audit_identity_cannot_leak(self):
        plan,_=self.case();recorder=self.recorder(plan)
        recorder.record_event('B','question_asked',question_id='r1',round_number=1)
        recorder.record_event('B','question_asked',question_id='r2',round_number=2)
        recorder.record_event('B','question_asked',question_id='unassigned')
        self.assertEqual(study.evaluate_study(plan['plan'],round_number=1)['arms']['B']['user_questions'],1)
        self.assertEqual(study.evaluate_study(plan['plan'],round_number=1)['arms']['B']['events_without_round_assignment'],1)
        self.assertEqual(study.evaluate_study(plan['plan'],phase='post_training_local_only')['arms']['B']['user_questions'],0)
        with self.assertRaises(ValueError):recorder.record_event('B','question_asked',question_id='post',phase='post_training_local_only')
        with self.assertRaises(ValueError):recorder.record_event('B','note',event_type='question_asked')
        with self.assertRaises(ValueError):recorder.record_event('B','note',schema_version='overwritten')

    def test_candidate_adoption_keeps_baseline_frozen_and_independent_lineage(self):
        plan,baseline=self.case();recorder=self.recorder(plan)
        root=Path(plan['arms']['B']['candidate_root']);root.mkdir(parents=True)
        weights=root/'candidate.pt';weights.write_bytes(b'SYNTHETIC_RETRAINED_CHECKPOINT')
        candidate={'schema_version':'camera_simulated_candidate_v1','training_started':True,'training_completed':True,
            'baseline_weights_modified':False,'baseline_manifest':baseline['manifest_path'],'parent_model_sha256':plan['baseline_sha256'],
            'candidate_model_path':str(weights),'candidate_model_sha256':study.file_hash(weights)}
        path=root/'candidate.json';path.write_text(json.dumps(candidate))
        with self.assertRaises(ValueError):recorder.register_candidate('A',path,{'accepted':True})
        with self.assertRaises(ValueError):recorder.register_candidate('C',path,{'accepted':True})
        with self.assertRaises(ValueError):recorder.register_candidate('B',path,{'accepted':False})
        recorder.register_candidate('B',path,{'accepted':True,'simulated':True})
        self.assertEqual(recorder.context('B')['current_model_sha256'],study.file_hash(weights))
        self.assertEqual(recorder.context('C')['current_model_sha256'],plan['baseline_sha256'])
        self.assertEqual(study.verify_baseline(baseline['manifest_path'])['sha256'],plan['baseline_sha256'])
        recorder.close();reopened=self.recorder(plan)
        self.assertEqual(reopened.context('B')['current_model_sha256'],study.file_hash(weights))

    def test_development_checkpoint_is_exact_prior_round_and_never_adopted(self):
        plan, _ = self.case()
        recorder = self.recorder(plan)
        append(recorder)
        weights, receipt = rejected_checkpoint(recorder)
        proof = receipt["development_checkpoint_proof"]
        self.assertEqual(proof["model_sha256"], study.file_hash(weights))
        for scope in ({"environment_id":"desk_new","round_number":2}, {"environment_id":"desk_dev","round_number":1},
                      {"environment_id":"desk_dev","round_number":2,"phase":"post_training_local_only"}):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                recorder.use_development_checkpoints(**scope)
        self.assertEqual(recorder.use_development_checkpoints(environment_id="desk_dev", round_number=3), {})
        selected = recorder.use_development_checkpoints(environment_id="desk_dev",round_number=2)
        self.assertEqual(set(selected), {"B"})
        self.assertEqual(selected["B"]["training_record_sha256"], receipt["record_sha256"])
        self.assertFalse(selected["B"]["production_adopted"])
        self.assertEqual(recorder.context("A",development_checkpoints=True)["current_model_sha256"],plan["baseline_sha256"])
        self.assertEqual(recorder.context("B")["current_model_sha256"],plan["baseline_sha256"])
        self.assertEqual(recorder.context("B",development_checkpoints=True)["current_model_sha256"],proof["model_sha256"])
        weights.write_bytes(b"replacement checkpoint")
        with self.assertRaises(ValueError):
            recorder.use_development_checkpoints(environment_id="desk_dev",round_number=2)
        self.assertFalse(any(row["kind"] == "model_adopted" for row in study.read_records(plan["plan"])))

    def test_existing_quick_review_human_actions_export_exact_class_references(self):
        import cv2
        from data_collection.Camera.verification_quick_review import record_answer,save_frame_review,load_review
        plan,_=self.case();recorder=self.recorder(plan);pixels,meta,_=append(recorder)
        saved=self.root/'saved';saved.mkdir();ok,png=cv2.imencode('.png',pixels);self.assertTrue(ok)
        image=saved/'source.png';image.write_bytes(png.tobytes())
        source_manifest=saved/'saved_sources.json';source_manifest.write_text(json.dumps({'schema_version':'camera_ai_value_saved_sources_v1',
            'plan_sha256':plan['plan_sha256'],'sources':[{**meta,'image_path':'source.png','image_sha256':study.file_hash(image),
                'used_for_training':False,'label_assistance':False}]}))
        ready=study.prepare_human_review(plan['plan'],source_manifest);review=Path(ready['directory'])
        empty=study.export_human_review(plan['plan'],review);self.assertEqual(empty['complete_frames'],0)
        _,manifest,state=load_review(review)
        for candidate in manifest['candidates']:
            if candidate['proposed_class_name']=='camera':record_answer(review,candidate['candidate_id'],'correct',reviewer='synthetic human')
            else:record_answer(review,candidate['candidate_id'],'wrong',corrected_class='camera',reviewer='synthetic human')
        save_frame_review(review,'F0001',missing_classes=[],uncertain_classes=[],confirmed_complete=True,reviewer='synthetic human')
        exported=study.export_human_review(plan['plan'],review);self.assertEqual(exported['complete_frames'],1)
        result=study.evaluate_study(plan['plan'],exported['references'])
        self.assertEqual(result['arms']['B']['classification']['f1'],1.)
        self.assertEqual(result['arms']['A']['classification']['f1'],0.)
        self.assertEqual(json.loads(Path(exported['references']).read_text())['sources'][0]['classes'],['camera'])
        self.assertEqual(ready['new_camera_images'],0)
        recorder.record_event('B','training_result',training_source_sha256=[meta['source_frame_sha256']],round_number=1)
        excluded=study.export_human_review(plan['plan'],review);self.assertEqual(excluded['complete_frames'],0)
        self.assertEqual(excluded['excluded_frames'],1)
        with self.assertRaises(ValueError):study.evaluate_study(plan['plan'],exported['references'])

    def test_real_cloud_disabled_c_is_not_reported_as_ai_value_evidence(self):
        plan,_=self.case(simulation=False);recorder=self.recorder(plan);append(recorder)
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['visual_ai_increment_status'],'NOT_EXERCISED')
        self.assertIn('independent_human_class_references',result['missing_evidence'])
        self.assertIn('visual_ai_exercised',result['missing_evidence'])
        self.assertIsNone(result['confidence_intervals'])

    def test_combined_choice_review_scores_accepted_wording_and_skips_unexecuted_or_learned_frames(self):
        import cv2
        from data_collection.Camera.verification_quick_review import evaluate_review, load_review, record_answer, save_frame_review

        plan,_=self.case();recorder=self.recorder(plan);manifests=[];source_identities=[]
        for number in (1,2):
            pixels,meta=source(number);source_identities.append(meta)
            arms=outputs(plan,meta,predictions={'A':['cardboard'],'B':['box'],'C':['box']})
            for arm in study.ARMS:
                arms[arm]['predictions'][0]['bbox_xyxy']=[3.,4.,10.,12.]
            if number==2:
                arms['C'].update(status='UNAVAILABLE',execution_status='NOT_EXECUTED',predictions=[])
            append(recorder,number,arms=arms,round_number=number)
            saved=self.root/f'saved-{number}';saved.mkdir()
            ok,png=cv2.imencode('.png',pixels);self.assertTrue(ok)
            image=saved/'source.png';image.write_bytes(png.tobytes())
            path=saved/'saved_sources.json'
            path.write_text(json.dumps({'schema_version':'camera_ai_value_saved_sources_v1',
                'plan_sha256':plan['plan_sha256'],'sources':[{**meta,'image_path':'source.png',
                    'image_sha256':study.file_hash(image),'used_for_training':False,'label_assistance':False}]}))
            manifests.append(path)
        history=Path(plan['directory'])/'observations.jsonl';original=history.read_bytes()
        review=Path(study.prepare_human_review(plan['plan'],manifests)['directory'])
        _,manifest,_=load_review(review)
        self.assertEqual(manifest['review_policies'],['A','B','C'])
        self.assertEqual([item['round_number'] for item in manifest['sources']],[1,2])
        for candidate in manifest['candidates']:
            equivalent='box' if candidate['proposed_class_name']=='cardboard' else None
            record_answer(review,candidate['candidate_id'],'correct',equivalent_class=equivalent,reviewer='fixture')
        for item in manifest['sources']:
            save_frame_review(review,item['source_id'],missing_classes=['speaker'],uncertain_classes=[],
                              confirmed_complete=True,reviewer='fixture')
        result=evaluate_review(review)
        payload=json.loads(Path(result['summary']).read_text(encoding='utf-8'))
        self.assertEqual(payload['frame_rows'][0]['human_review']['confirmed_classes'],['box','speaker'])
        self.assertEqual(payload['candidate_verdict_metrics']['A']['correctness'],1.)
        self.assertEqual(payload['metrics_by_round']['1']['A']['micro']['recall'],.5)
        self.assertIsNone(payload['metrics_by_round']['2']['C']['micro'])
        self.assertEqual(payload['metrics']['C']['scored_frames'],1)
        self.assertEqual(history.read_bytes(),original)
        recorder.record_event('B','training_result',training_source_sha256=[source_identities[0]['source_frame_sha256']],round_number=1)
        excluded=json.loads(Path(evaluate_review(review)['summary']).read_text(encoding='utf-8'))
        self.assertEqual(excluded['frame_rows'][0]['policies']['A']['score_status'],'excluded_from_scoring')
        self.assertIsNone(excluded['metrics']['C']['micro'])

    def test_evaluation_only_exposure_is_not_training_but_still_blocks_independent_reference(self):
        plan,_=self.case();recorder=self.recorder(plan);_,meta,_=append(recorder)
        recorder.record_event('B','training_result',status='SKIPPED',training_started=False,training_source_sha256=[],
            prepared_training_source_sha256=[],evaluation_source_sha256=[meta['source_frame_sha256']],
            exposed_source_sha256=[meta['source_frame_sha256']])
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['known_training_sources_excluded'],0)
        self.assertEqual(result['known_development_exposure_sources_excluded'],1)
        self.assertEqual(study._used_learning_hashes(study.read_records(plan['plan'])),(set(),set()))
        with self.assertRaisesRegex(ValueError,'training references'):
            study.evaluate_study(plan['plan'],references(plan,[meta]))

    def test_unexecuted_arm_is_missing_not_zero_accuracy_but_executed_failure_counts(self):
        plan,_=self.case();recorder=self.recorder(plan);meta=source()[1];arms=outputs(plan,meta)
        arms['C'].update(status='UNAVAILABLE',execution_status='NOT_EXECUTED',predictions=[])
        arms['B'].update(status='ERROR',execution_status='EXECUTED',predictions=[])
        append(recorder,arms=arms)
        result=study.evaluate_study(plan['plan'],references(plan,[meta]))
        self.assertIsNone(result['arms']['C']['classification'])
        self.assertIsNone(result['comparisons']['C_minus_B']['f1'])
        self.assertIsNone(result['arms']['C']['unknown_frame_rate'])
        self.assertEqual(result['arms']['C']['not_executed_frames'],1)
        self.assertEqual(result['arms']['C']['inference_failure_frames'],0)
        self.assertEqual(result['arms']['B']['classification']['fn'],1)
        self.assertEqual(result['arms']['B']['inference_failure_frames'],1)

    def test_cloud_accounting_keeps_unknown_reservation_and_deduplicates_request_id(self):
        plan,_=self.case(simulation=False,cloud=True)
        approval={'explicit_user_approval':True,'source_upload_approved':True,'plan_sha256':plan['plan_sha256'],
            'approved_calls':6,'approved_usd':1.2,'approval_verbatim':'SYNTHETIC TEST APPROVAL NOT LIVE AUTHORIZATION'}
        recorder=self.recorder(plan,cloud_authorization=approval);_,meta,_=append(recorder)
        recorder.record_event('C','api_request',source_identity=meta,request_id='r1',reserved_usd=.2)
        recorder.record_event('C','api_result',source_identity=meta,request_id='r1',status='unavailable')
        recorder.record_event('C','api_result',source_identity=meta,request_id='r2',estimated_cost_usd=.03,status='confirmed_candidate',latency_ms=125.,usage={'input_tokens':10})
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['arms']['C']['api_requests'],2);self.assertEqual(result['arms']['C']['api_failures'],1)
        self.assertEqual(result['arms']['C']['api_known_estimated_usd'],.03)
        self.assertEqual(result['arms']['C']['api_unknown_usage_reserved_usd'],.2)
        self.assertEqual(result['arms']['C']['api_latency_ms'],{'p50':125.,'p95':125.,'measured_results':1})
        self.assertTrue(result['cloud_component_exercised'])

    def test_participant_invalidated_session_is_excluded_without_rewriting_history(self):
        plan,_=self.case(simulation=False);recorder=self.recorder(plan)
        _,valid=source(1,session='valid-session');_,invalid=source(2,session='invalid-session')
        for meta in (valid,invalid):
            arms=outputs(plan,meta)
            if meta is invalid:arms['B'].update(status='ERROR',predictions=[],unknown=True,decision_latency_ms=10000.)
            recorder.append_frame(meta,arms,environment_id='desk_dev',capture_group='capture',event_id='event',
                elapsed_seconds=0.,phase='runtime',round_number=1)
        truth=references(plan,[valid,invalid]);before_truth=deepcopy(truth)
        path=Path(plan['directory'])/'observations.jsonl';before=path.read_bytes()
        plan_bytes=Path(plan['plan']).read_bytes()
        recorder.record_event('A','note',note_type='participant_trial_invalidated',invalidated_session_id='invalid-session',
            capture_group='capture',reason_codes=['participant_not_ready','actions_not_performed'])
        self.assertTrue(path.read_bytes().startswith(before))
        records=study.read_records(plan['plan'])
        self.assertEqual(records[-1]['previous_record_sha256'],records[-2]['record_sha256'])
        self.assertEqual(len(records),3)
        result=study.evaluate_study(plan['plan'],truth)
        self.assertEqual(result['excluded_invalid_sessions'],['invalid-session'])
        self.assertEqual(result['excluded_invalid_frames'],1)
        self.assertEqual(result['excluded_invalid_reference_sources'],1)
        self.assertEqual(result['recorded_frames_before_participant_exclusions'],2)
        self.assertEqual(result['participant_invalidations'][0]['reason_codes'],['actions_not_performed','participant_not_ready'])
        self.assertEqual(result['participant_invalidations'][0]['excluded_frames_in_evaluation'],1)
        value=result['arms']['B']
        self.assertEqual(value['frames'],1);self.assertEqual(value['scored_frames'],1)
        self.assertEqual(value['inference_failure_frames'],0);self.assertEqual(value['unknown_frame_rate'],0.)
        self.assertEqual(value['decision_latency_ms'],{'p50':50.,'p95':50.})
        self.assertEqual(value['classification']['f1'],1.)
        self.assertEqual(result['unscored_frames'],0)
        self.assertTrue(all(row['source_identity']['session_id']=='valid-session'for row in result['per_source']))
        self.assertEqual(Path(plan['plan']).read_bytes(),plan_bytes)
        self.assertEqual(truth,before_truth)

    def test_invalidated_only_references_cannot_establish_accuracy_or_empty_scene_truth(self):
        plan,_=self.case(simulation=False);recorder=self.recorder(plan);_,meta,_=append(recorder)
        recorder.record_event('A','note',note_type='participant_trial_invalidated',invalidated_session_id=meta['session_id'],
            capture_group='capture',reason_codes=['did_not_see_window'])
        result=study.evaluate_study(plan['plan'],references(plan,[meta],classes=()))
        self.assertEqual(result['status'],'NOT_EVALUATED');self.assertIsNone(result['accuracy'])
        self.assertEqual(result['scored_sources'],0);self.assertEqual(result['per_source'],[])
        for value in result['arms'].values():
            self.assertEqual(value['frames'],0);self.assertIsNone(value['classification'])
            self.assertIsNone(value['unknown_frame_rate'])
            self.assertEqual(value['decision_latency_ms'],{'p50':None,'p95':None})
        self.assertTrue(result['participant_invalidation_is_not_empty_scene_ground_truth'])

    def test_invalidated_trial_retains_actual_api_cost_reservations_and_dialogue_events(self):
        plan,_=self.case(simulation=False,cloud=True)
        approval={'explicit_user_approval':True,'source_upload_approved':True,'plan_sha256':plan['plan_sha256'],
            'approved_calls':6,'approved_usd':1.2,'approval_verbatim':'SYNTHETIC UNIT TEST NOT API AUTHORIZATION'}
        recorder=self.recorder(plan,cloud_authorization=approval);_,meta,_=append(recorder)
        recorder.record_event('C','api_request',source_identity=meta,request_id='unresolved',reserved_usd=.2)
        recorder.record_event('C','api_result',source_identity=meta,request_id='complete',estimated_cost_usd=.03,
            status='confirmed_candidate',latency_ms=125.)
        recorder.record_event('B','question_asked',source_identity=meta,question_id='actual-dialogue')
        recorder.record_event('B','user_answer',source_identity=meta,question_id='actual-dialogue',user_seconds=9.,answer_status='unheard')
        before=study.evaluate_study(plan['plan'])
        recorder.record_event('A','note',note_type='participant_trial_invalidated',invalidated_session_id=meta['session_id'],
            reason_codes=['participant_invalidated'])
        result=study.evaluate_study(plan['plan'])
        self.assertEqual(result['arms']['C']['frames'],0)
        for field in ('api_requests','api_known_estimated_usd','api_unknown_usage_reserved_usd','api_latency_ms'):
            self.assertEqual(result['arms']['C'][field],before['arms']['C'][field])
        self.assertEqual(result['arms']['C']['api_requests'],2)
        self.assertEqual(result['arms']['C']['api_known_estimated_usd'],.03)
        self.assertEqual(result['arms']['C']['api_unknown_usage_reserved_usd'],.2)
        self.assertEqual(result['arms']['B']['user_questions'],1)
        self.assertEqual(result['arms']['B']['user_answer_seconds'],9.)
        self.assertTrue(result['actual_event_accounting_includes_invalidated_sessions'])
        self.assertTrue(result['cloud_component_exercised'])
        self.assertFalse(result['cloud_component_exercised_in_valid_trials'])
        self.assertEqual(result['visual_ai_increment_status'],'NOT_EXERCISED_IN_VALID_TRIALS')
        self.assertEqual(len(study.read_records(plan['plan'])),6)

    def test_reports_are_new_files_and_absent_truth_stays_not_evaluated(self):
        plan,_=self.case(simulation=False);recorder=self.recorder(plan);append(recorder)
        result=study.write_evaluation(plan['plan']);second=study.write_evaluation(plan['plan'])
        self.assertNotEqual(result['directory'],second['directory']);self.assertEqual(result['status'],'NOT_EVALUATED')
        self.assertIn('not evaluated',Path(result['report']).read_text())
        self.assertEqual(result['new_api_calls'],0);self.assertEqual(result['new_training_calls'],0)

    def test_cli_default_preparation_has_no_execution_switch_or_api(self):
        root=self.root/'cli';root.mkdir();path=root/'fake.pt';path.write_bytes(b'FAKE_MODEL_NOT_LOADED')
        baseline=freeze_baseline(path,root/'baseline')
        result=main(['prepare','--baseline-manifest',baseline['manifest_path'],'--output-root',str(root/'out'),
            '--class-name','camera','--environment','desk:development'])
        self.assertEqual(result['api_calls'],0);self.assertFalse(result['camera_opened']);self.assertFalse(result['key_loaded'])

    def test_cli_coco_flag_adds_whole_frame_classes_without_model_or_device_execution(self):
        _,baseline=self.case()
        result=main(['prepare','--baseline-manifest',baseline['manifest_path'],'--output-root',str(self.root/'all-class'),
            '--include-coco-classes','--class-name','camera','--class-name','speaker','--environment','desk:development'])
        plan=study.load_plan(result['plan'])
        self.assertIn('chair',plan['classes']);self.assertIn('speaker',plan['classes'])
        self.assertTrue(plan['include_coco_classes']);self.assertEqual(plan['coco_source_class_count'],80)
        self.assertFalse(plan['camera_opened']);self.assertFalse(plan['key_loaded']);self.assertFalse(plan['training_started'])

    def test_cli_automatic_feedback_only_is_frozen_and_not_retrofitted_to_old_plans(self):
        old,baseline=self.case();self.assertNotIn('automatic_feedback_only',study.load_plan(old['plan']))
        result=main(['prepare','--baseline-manifest',baseline['manifest_path'],'--output-root',str(self.root/'auto'),
            '--class-name','camera','--environment','desk:development','--automatic-feedback-only'])
        plan=study.load_plan(result['plan']);self.assertIs(plan['automatic_feedback_only'],True)
        self.assertEqual(plan['api_calls'],0);self.assertFalse(plan['training_started'])
        altered=deepcopy(plan);altered['automatic_feedback_only']=False
        Path(result['plan']).write_text(json.dumps(altered),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'Study plan changed'):study.load_plan(result['plan'])

    def test_cli_branch_training_default_is_prepare_only_and_explicit_execution_is_forwarded(self):
        target='data_collection.Camera.camera_ai_value_training.train_study_branch'
        with patch(target,return_value={'status':'PREPARED','training_started':False})as trainer:
            result=main(['train','--plan','synthetic-plan.json','--arm','B','--seed-selections','reviewed-selections.json'])
            trainer.assert_called_once_with('synthetic-plan.json','B','reviewed-selections.json',execute=False,epochs=3,min_new_frames=1)
            self.assertFalse(result['training_started'])
        with patch(target,return_value={'status':'SYNTHETIC_MOCK_CALL_ONLY','training_started':False})as trainer:
            main(['train','--plan','synthetic-plan.json','--arm','C','--seed-selections','reviewed-selections.json','--epochs','4','--min-new-frames','3','--execute'])
            trainer.assert_called_once_with('synthetic-plan.json','C','reviewed-selections.json',execute=True,epochs=4,min_new_frames=3)
        with self.assertRaises(SystemExit):main(['train','--plan','synthetic-plan.json','--arm','A','--seed-selections','reviewed-selections.json'])


if __name__=='__main__':unittest.main()
