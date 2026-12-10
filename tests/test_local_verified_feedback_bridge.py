"""Synthetic local-question→real memory→current label projection; no devices/API."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera.local_question_fallback import LocalQuestionFallback,CONTRACT,SOURCE_FIELDS
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.verified_feedback_bridge import VerifiedFeedbackBridge,project_verified_feedback,read_verified_records
from data_collection.Camera.verification_comparison import current_effective_predictions
from data_collection.Camera.verification_engine import extract_visual_features,appearance_similarity
from tests.test_local_question_fallback import fixture as local_fixture
from tests.test_verified_feedback_bridge import ManualExecutor


def fixture(memory, *, confirm=True, context_change=None):
    """Generate the real local record contract; all pixels/answers are synthetic."""
    now=datetime.now(timezone.utc);frame=np.zeros((90,120,3),np.uint8)
    yy,xx=np.indices((40,40));frame[20:60,20:60]=np.stack((xx*5,yy*5,(xx+yy)*2),axis=-1).astype(np.uint8)
    features=extract_visual_features(frame[20:60,20:60])
    fallback=LocalQuestionFallback(wait_seconds=0.)
    for number in (1,2):
        meta,verification,raw=local_fixture(number,box=[20.,20.,60.,60.])
        meta.update(timestamp_utc=(now-timedelta(seconds=6-number)).isoformat(),
            source_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),frame_width=120,frame_height=90)
        verification.update({key:meta[key] for key in SOURCE_FIELDS})
        verification['objects'][0].update({key:meta[key] for key in SOURCE_FIELDS})
        verification['objects'][0]['local_track_features']=deepcopy(features)
        result=fallback.observe(meta,verification,local_detections=raw)
    proposal=result['source_proposals'][0];identifier=memory.add_local_candidate(proposal)
    source=deepcopy(proposal['source']);question_source={**source,'bbox_xyxy':deepcopy(proposal['source_bbox_xyxy'])}
    context={'kind':'local_voice_class_feedback_v1','question_id':'synthetic-local-question',
        'record_id':identifier,'answer_status':'corrected','evidence_source':'local_detection',
        'source_identity':question_source,'interaction_context':{'trusted':True,'eligible':True,
            'source_kind':'local_detection','local_question_contract':CONTRACT,
            'target_id':proposal['track_id'],'target_generation':proposal['generation'],
            'subject_source':deepcopy(question_source),'current_identity':{key:proposal[key] for key in SOURCE_FIELDS},
            'current_bbox_xyxy':deepcopy(proposal['source_bbox_xyxy']),'current_target_reliable':True,
            'gate_version':'voice_interaction_gate_v1','interaction_reason':'repeated_contact_projection','relation':'near_hand'},
        'current_target_presentation':{'presentation_kind':'live_current_target',
            'current_identity':{key:proposal[key] for key in SOURCE_FIELDS},
            'bbox_xyxy':deepcopy(proposal['source_bbox_xyxy']),
            'target_id':proposal['track_id'],'target_generation':proposal['generation']}}
    if context_change:context_change(context)
    if confirm:memory.correct(identifier,'speaker',confirmation_context=context)
    meta={**{key:proposal[key] for key in SOURCE_FIELDS},'frame_id':7,'sample_id':'current-seven',
        'timestamp_utc':(now+timedelta(seconds=10)).isoformat(),'frame_width':120,'frame_height':90,'camera_status':'CONNECTED'}
    existing={**meta,'scope':'object','track_id':proposal['track_id'],'generation':proposal['generation'],
        'bbox_xyxy':deepcopy(proposal['source_bbox_xyxy']),'object_class':'bottle','status':'confirmed_candidate',
        'local_track_features':deepcopy(features),'last_ai_result':None,
        'object_identity':{'status':'confirmed_candidate','object_class':'bottle','source':'local'},
        'decision':{'factors':{'object_track_status':'CONTINUOUS'}}}
    return {'id':identifier,'frame':frame,'meta':meta,'existing':existing,'raw':raw,'proposal':proposal,'context':context}


class LocalVerifiedFeedbackBridgeTests(unittest.TestCase):
    def case(self,**options):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        memory=RecognitionMemory(Path(temporary.name)/'synthetic_memory')
        return memory,fixture(memory,**options)

    def project(self,memory,case,*,records=None,objects=None,detector_objects=None,raw=None):
        existing=case['existing']
        return project_verified_feedback([existing] if objects is None else objects,[],case['meta'],
            case['raw'] if raw is None else raw,read_verified_records(memory,[case['id']]) if records is None else records,
            detector_objects=[existing] if detector_objects is None else detector_objects)

    def test_actual_local_candidate_correction_and_empty_question_targets_project(self):
        memory,case=self.case();stored=memory.get(case['id'])
        self.assertEqual(stored['verification_status'],'USER_CONFIRMED');self.assertEqual(stored['label_source'],'User')
        self.assertEqual(stored['original_evidence'],case['proposal']);self.assertIsNone(stored['ai_result'])
        self.assertFalse(stored['bbox_verified']);self.assertFalse(stored['training_eligible'])
        self.assertEqual(stored['original_evidence']['verification_status'],'LOCAL_CANDIDATE')
        self.assertEqual(stored['original_evidence']['label_source'],'Local')
        self.assertEqual(stored['original_evidence']['local_result']['class_name'],'bottle')
        records=read_verified_records(memory,[case['id']]);self.assertIn(case['id'],records)
        outcome=self.project(memory,case,records=records)
        self.assertEqual(outcome['applied'],1)
        projected=outcome['objects'][0]
        self.assertEqual(projected['object_class'],'speaker')
        self.assertEqual(projected['object_identity']['source'],'verified_memory')
        self.assertFalse(projected['object_identity']['is_ground_truth'])
        self.assertFalse(projected['verified_feedback']['bbox_verified'])
        self.assertEqual(projected['verified_feedback']['continuous_target_generation'],case['proposal']['generation'])
        self.assertGreaterEqual(projected['verified_feedback']['tracking_validation']['anchor_appearance_similarity'],.94)

    def test_confirmed_coarse_context_uses_exact_same_side_geometry_contract_without_box_truth(self):
        for identifiers in([17],[17,19,21],[18,20,22]):
            def context_change(context):
                context['interaction_context'].update(interaction_reason='repeated_coarse_hand_landmark_projection',
                    geometry_version='wrist_and_reliable_pose_hand_points_v2',supporting_coarse_hand_landmark_ids=identifiers)
            with self.subTest(identifiers=identifiers):
                memory,case=self.case(context_change=context_change);before=deepcopy(case['raw'])
                outcome=self.project(memory,case)
                self.assertEqual(outcome['applied'],1)
                self.assertEqual(outcome['objects'][0]['object_class'],'speaker')
                self.assertFalse(outcome['objects'][0]['object_identity']['is_ground_truth'])
                self.assertFalse(memory.get(case['id'])['bbox_verified']);self.assertFalse(memory.get(case['id'])['training_eligible'])
                self.assertEqual(case['raw'],before)

    def test_wrong_geometry_mixed_hands_missing_duplicate_or_unbounded_ids_are_not_reusable(self):
        for change in('version','missing_version','missing_ids','empty','mixed_hands','duplicate','string','bool','wrist_id','too_many'):
            def context_change(context):
                interaction=context['interaction_context'];interaction.update(interaction_reason='repeated_coarse_hand_landmark_projection',
                    geometry_version='wrist_and_reliable_pose_hand_points_v2',supporting_coarse_hand_landmark_ids=[17])
                if change=='version':interaction['geometry_version']='untrusted_geometry'
                elif change=='missing_version':interaction.pop('geometry_version')
                elif change=='missing_ids':interaction.pop('supporting_coarse_hand_landmark_ids')
                else:interaction['supporting_coarse_hand_landmark_ids']={'empty':[],'mixed_hands':[17,18],
                    'duplicate':[17,17],'string':['17'],'bool':[True],'wrist_id':[15],
                    'too_many':[17,19,21,17]}[change]
            with self.subTest(change=change):
                memory,case=self.case(context_change=context_change);outcome=self.project(memory,case)
                self.assertEqual(outcome['applied'],0)
                self.assertEqual(outcome['objects'][0]['object_class'],'bottle')

    def test_hand_cluster_confirmation_requires_two_distinct_same_side_points(self):
        for identifiers, expected in (([17, 19], 1), ([18, 22], 1), ([17], 0), ([17, 18], 0), ([19, 19], 0)):
            def context_change(context):
                context["interaction_context"].update(interaction_reason="repeated_hand_cluster_projection",
                    geometry_version="score_qualified_hand_cluster_v1", supporting_coarse_hand_landmark_ids=identifiers)
            with self.subTest(identifiers=identifiers):
                memory, case = self.case(context_change=context_change)
                outcome = self.project(memory, case)
                self.assertEqual(outcome["applied"], expected)
                self.assertFalse(memory.get(case["id"])["bbox_verified"])
                self.assertFalse(memory.get(case["id"])["training_eligible"])

    def test_user_label_changes_enhanced_operational_output_only_preserving_raw_and_store(self):
        memory,case=self.case();before=deepcopy(case);database=memory.database_path.read_bytes()
        projected=self.project(memory,case)
        verification={**case['meta'],'operational_policy':'local_then_ai','objects':projected['objects']}
        result=current_effective_predictions(case['frame'],{'inference_status':'OK','model_name':'yolo26m.pt','raw_detections':case['raw']},
            {**case['meta'],'visual_observation':{'verification':verification}})
        self.assertEqual(result['local_predictions'][0]['class_name'],'bottle')
        self.assertEqual(result['effective_predictions'][0]['class_name'],'speaker')
        self.assertEqual(result['effective_predictions'][0]['source'],'user')
        self.assertFalse(result['effective_predictions'][0]['is_ground_truth'])
        self.assertEqual(case['existing'],before['existing']);self.assertEqual(case['raw'],before['raw'])
        np.testing.assert_array_equal(case['frame'],before['frame'])
        self.assertEqual(memory.database_path.read_bytes(),database)

    def test_label_survives_late_ai_but_never_replaces_newer_human_confirmation(self):
        memory,case=self.case();existing=case['existing']
        existing['last_ai_result']={'frame_id':6,'model':'synthetic-late-ai','object_class':'camera'}
        existing['object_identity']={'status':'confirmed_candidate','object_class':'camera','source':'ai_result',
            'identity_authority':'ai','source_frame_id':6,'uncertainty':.01,'ai_adopted':True}
        result=self.project(memory,case)
        self.assertEqual(result['applied'],1);self.assertEqual(result['objects'][0]['object_class'],'speaker')
        self.assertEqual(result['objects'][0]['last_ai_result'],existing['last_ai_result'])
        existing['object_identity']={'status':'confirmed_candidate','object_class':'camera','source':'verified_memory',
            'identity_authority':'user_or_human','label_verification':'USER_CONFIRMED',
            'confirmed_at_utc':case['meta']['timestamp_utc']}
        self.assertEqual(self.project(memory,case)['applied'],0)

    def test_no_explicit_confirmation_means_no_current_label(self):
        memory,case=self.case(confirm=False)
        self.assertEqual(memory.get(case['id'])['status'],'LOCAL_CANDIDATE')
        self.assertEqual(read_verified_records(memory,[case['id']]),{})
        self.assertEqual(self.project(memory,case)['applied'],0)

    def test_continuity_identity_current_source_and_raw_guards(self):
        for change in ('generation','track_id','not_continuous','session','current_hash','current_sample',
                'camera_lost','scene_motion','missing_raw','missing_engine','duplicate_current','duplicate_engine','unmatched_raw'):
            with self.subTest(change=change):
                memory,case=self.case();obj=case['existing'];objects=[obj];detectors=[obj];raw=case['raw']
                if change=='generation':obj['generation']='new-generation'
                elif change=='track_id':obj['track_id']='new-track'
                elif change=='not_continuous':obj['decision']['factors']['object_track_status']='NEW'
                elif change=='session':case['meta']['session_id']='new-session'
                elif change=='current_hash':obj['source_frame_sha256']='f'*64
                elif change=='current_sample':obj['sample_id']='stale-sample'
                elif change=='camera_lost':case['meta']['camera_status']='DISCONNECTED'
                elif change=='scene_motion':case['meta']['camera_motion_status']='CAMERA_MOTION_SUSPECTED'
                elif change=='missing_raw':raw=[]
                elif change=='missing_engine':detectors=[]
                elif change=='duplicate_current':objects.append({**deepcopy(obj),'track_id':'second-current'})
                elif change=='duplicate_engine':detectors.append(deepcopy(obj))
                elif change=='unmatched_raw':raw=[{**raw[0],'bbox_xyxy':[70.,10.,100.,30.]}]
                self.assertEqual(self.project(memory,case,objects=objects,detector_objects=detectors,raw=raw)['applied'],0)

    def test_only_actual_valid_appearance_at_threshold_can_reuse(self):
        memory,case=self.case();anchor=case['proposal']['visual_features']
        self.assertGreaterEqual(appearance_similarity(anchor,case['existing']['local_track_features']),.94)
        self.assertEqual(self.project(memory,case)['applied'],1)
        changed=extract_visual_features(np.full((40,40,3),(255,0,0),np.uint8))
        self.assertLess(appearance_similarity(anchor,changed),.94)
        invalid=({'version':'fake','histogram':[0.]*24,'thumbnail':[0.]*64},
            {'version':'appearance_v1','histogram':[float('nan')]*24,'thumbnail':[0.]*64},
            {'version':'appearance_v1','histogram':[0.]*23,'thumbnail':[0.]*64},None,{},changed)
        for descriptor in invalid:
            with self.subTest(descriptor=descriptor):
                case['existing']['local_track_features']=descriptor
                self.assertEqual(self.project(memory,case)['applied'],0)

    def test_overlapping_different_engine_identity_cannot_receive_confirmed_local_label(self):
        memory,case=self.case();original=case['existing']
        different={**deepcopy(original),'track_id':'different-current-track','generation':'different-generation'}
        # A merged public view must not transfer the confirmed track's label to
        # a different, co-located engine entity, even with identical appearance.
        result=self.project(memory,case,objects=[different],detector_objects=[original,different])
        self.assertEqual(result['applied'],0)

    def test_local_confirmation_requires_exact_evidence_and_interaction_contract(self):
        changes=(('evidence_source',lambda c:c.update(evidence_source='AI')),
            ('kind',lambda c:c.update(kind='whole_image_confirmation')),
            ('untrusted',lambda c:c['interaction_context'].update(trusted=False)),
            ('not_eligible',lambda c:c['interaction_context'].update(eligible=False)),
            ('source_kind',lambda c:c['interaction_context'].update(source_kind='AI')),
            ('contract',lambda c:c['interaction_context'].update(local_question_contract='unrelated')),
            ('target_id',lambda c:c['interaction_context'].update(target_id='another')),
            ('generation',lambda c:c['interaction_context'].update(target_generation='another')),
            ('source_hash',lambda c:c['source_identity'].update(source_frame_sha256='f'*64)),
            ('source_request',lambda c:c['interaction_context']['subject_source'].update(request_id='other')))
        for name,change in changes:
            with self.subTest(change=name):
                memory,case=self.case(context_change=change)
                self.assertEqual(self.project(memory,case)['applied'],0)

    def test_missing_or_wrong_display_receipt_and_interaction_gate_never_apply(self):
        changes=(('no_receipt',lambda c:c.pop('current_target_presentation')),
            ('wrong_kind',lambda c:c['current_target_presentation'].update(presentation_kind='source_review')),
            ('wrong_target',lambda c:c['current_target_presentation'].update(target_id='different-current-track')),
            ('wrong_generation',lambda c:c['current_target_presentation'].update(target_generation='different-generation')),
            ('wrong_receipt_hash',lambda c:c['current_target_presentation']['current_identity'].update(source_frame_sha256='f'*64)),
            ('wrong_receipt_sample',lambda c:c['current_target_presentation']['current_identity'].update(sample_id='unshown-sample')),
            ('wrong_receipt_session',lambda c:c['current_target_presentation']['current_identity'].update(session_id='different-session')),
            ('wrong_receipt_frame',lambda c:c['current_target_presentation']['current_identity'].update(frame_id=1)),
            ('wrong_receipt_box',lambda c:c['current_target_presentation'].update(bbox_xyxy=[21.,20.,61.,60.])),
            ('missing_current_bbox',lambda c:c['interaction_context'].pop('current_bbox_xyxy')),
            ('unreliable',lambda c:c['interaction_context'].update(current_target_reliable=False)),
            ('missing_gate',lambda c:c['interaction_context'].pop('gate_version')),
            ('wrong_gate',lambda c:c['interaction_context'].update(gate_version='untrusted_gate')),
            ('wrong_reason',lambda c:c['interaction_context'].update(interaction_reason='nearby_once')),
            ('wrong_relation',lambda c:c['interaction_context'].update(relation='unrelated')))
        for name,change in changes:
            with self.subTest(change=name):
                memory,case=self.case(context_change=change)
                self.assertEqual(self.project(memory,case)['applied'],0)

    def test_original_local_evidence_is_immutable_across_corrections_and_tampering_rejected(self):
        memory,case=self.case();original=deepcopy(memory.get(case['id'])['original_evidence'])
        context=deepcopy(case['context']);context['question_id']='second-synthetic-question'
        memory.correct(case['id'],'camera',confirmation_context=context)
        self.assertEqual(memory.get(case['id'])['original_evidence'],original)
        self.assertEqual(self.project(memory,case)['objects'][0]['object_class'],'camera')
        changes=(lambda r:r['source'].update(request_id='tampered'),
            lambda r:r.update(generation='tampered'),
            lambda r:r['local_result'].update(class_name='camera'),
            lambda r:r.update(visual_features={'version':'changed'}),
            lambda r:r['original_evidence'].update(source_kind='AI'),
            lambda r:r.update(ai_result={'status':'confirmed_candidate','object_class':'camera'}))
        for change in changes:
            records=read_verified_records(memory,[case['id']]);change(records[case['id']]['record'])
            self.assertEqual(self.project(memory,case,records=records)['applied'],0)
        self.assertEqual(memory.get(case['id'])['original_evidence'],original)

    def test_background_bridge_requires_fresh_read_and_resets_without_question_target(self):
        memory,case=self.case();executor=ManualExecutor()
        bridge=VerifiedFeedbackBridge(memory,enabled=True,executor=executor);self.addCleanup(bridge.close)
        self.assertTrue(bridge.submit(case['id']));executor.complete()
        def observe():return bridge.observe([case['existing']],[],case['meta'],case['raw'],detector_objects=[case['existing']])
        self.assertEqual(observe()['applied'],0)
        executor.complete();self.assertEqual(observe()['applied'],1)
        executor.complete();self.assertEqual(observe()['applied'],1)
        bridge.reset();self.assertEqual(observe()['applied'],0)


if __name__=='__main__':unittest.main()
