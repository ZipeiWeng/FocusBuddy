"""Conservative measured Pose-hand context tests: metadata only, no devices/API.

Every identity uses a production-size UUID. Coarse points are the supplied
Pose pinky/index/thumb observations, never a constructed palm or hand model.
"""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib
import json
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from data_collection.Camera.voice_interaction_gate import InteractionQuestionGate
from tests.test_voice_interaction_gate import fixture as wrist_fixture


GEOMETRY="wrist_and_reliable_pose_hand_points_v2"


def point(pose,identifier):return next(value for value in pose['landmarks']if value['landmark_id']==identifier)


def move(pose,identifier,x,y):
    value=point(pose,identifier);value.update(x=x/320,y=y/240,analysis_x=x/320,analysis_y=y/240)


class CoarseHandContextTests(unittest.TestCase):
    def setUp(self):
        self.session='run_'+uuid4().hex;self.track=uuid4().hex;self.generation=uuid4().hex

    def frame(self,step=1,*,hand='left',seconds=None,box=None,generation=None):
        meta,pose,roi,items=wrist_fixture(1)
        stamp=(step-1)*.5 if seconds is None else seconds
        meta.update(session_id=self.session,frame_id=1000+step,sample_id=uuid4().hex,
            timestamp_utc=(datetime(2026,12,9,12,tzinfo=timezone.utc)+timedelta(seconds=stamp)).isoformat(timespec='microseconds'),
            received_monotonic=100.+stamp)
        meta['source_frame_sha256']=hashlib.sha256((meta['session_id']+meta['sample_id']).encode()).hexdigest()
        identity={key:meta[key]for key in('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')}
        pose['config'].update(source_session_id=self.session,source_frame_id=meta['frame_id'],
            source_sample_id=meta['sample_id'],source_frame_sha256=meta['source_frame_sha256'],
            pose_input={'source_size':[320,240]},reliability={'min_visibility':.5,'min_presence':.5})
        pose['sample_id']=meta['sample_id'];roi.update(identity)
        for region in roi['rois']:region.update(identity)
        for value in pose['landmarks']:value['score_qualified']=True
        coordinates={11:(128,72),12:(192,72),17:(144,144),19:(146,147),21:(143,148),
            18:(176,144),20:(174,147),22:(177,148)}
        for identifier,(x,y)in coordinates.items():
            pose['landmarks'].append({'landmark_id':identifier,'pose_index':0,'x':x/320,'y':y/240,'z':0.,
                'analysis_x':x/320,'analysis_y':y/240,'visibility':.9,'presence':.9,'score_qualified':True,
                'reliable':True,'reliability_status':'RELIABLE','reliability_reasons':[]})
        item=items[0];item.update(identity,track_id=self.track,generation=generation or self.generation,
            scope='question_only',adopted=False,identity_status='UNRESOLVED',source_kind='local_detection',
            local_question_contract='local_question_fallback_v1',ai_result=None,local_confidence=.45,
            local_result={'status':'detected','class_name':'bottle','confidence':.45},
            bbox_xyxy=box or([142.,142.,145.,146.]if hand=='left'else[175.,142.,178.,146.]),
            tracking_validation={'status':'VALIDATED','algorithm':'local_engine_track_continuity_v1',
                'current_frame_id':meta['frame_id'],'current_session_id':meta['session_id'],
                'current_sample_id':meta['sample_id'],'current_source_frame_sha256':meta['source_frame_sha256']},
            object_identity={'status':'unknown','object_class':None})
        item['object_key']=item['track_id']+':'+item['generation']
        return meta,pose,roi,items

    def sequence(self,mutate=lambda values:None,*,gate=None,hand='left',box=None):
        gate=gate or InteractionQuestionGate(use_coarse_hand_points=True)
        result=None
        for step in(1,2):
            values=self.frame(step,hand=hand,box=box);mutate(values);before=deepcopy(values)
            result=gate.observe(*values);self.assertEqual(values,before)
        return result,result['decisions'][0]

    def test_same_measured_coarse_point_repeats_inside_box_while_wrist_is_outside_old_near_range(self):
        for hand,support in(('left',17),('right',18)):
            with self.subTest(hand=hand):
                result,decision=self.sequence(hand=hand)
                self.assertTrue(decision['eligible']);self.assertEqual(decision['reason'],'repeated_coarse_hand_landmark_projection')
                self.assertEqual(result['geometry_version'],GEOMETRY);self.assertEqual(decision['evidence']['geometry_version'],GEOMETRY)
                self.assertEqual(decision['evidence']['supporting_coarse_hand_landmark_ids'],[support])
                details=decision['evidence']['hands'][hand]
                self.assertGreater(details['wrist_object_distance_px'],details['near_limit_px'])
                self.assertFalse(details['contact_projection']);self.assertEqual(decision['evidence']['hand'],hand)
                self.assertTrue(decision['not_proof_of_holding']);self.assertIsNone(decision['activity_classification'])
                self.assertFalse(decision.get('holding_confirmed',False));self.assertFalse(decision.get('training_eligible',False))
                self.assertFalse(result['pixels_read']);self.assertFalse(result['gaze_inferred']);json.dumps(result,allow_nan=False)

    def test_all_three_points_need_raw_scores_qualification_and_unique_landmarks(self):
        for change in('visibility','presence','missing','duplicate','unqualified','qualification_missing','unreliable','reasons','nan'):
            def mutate(values):
                pose=values[1];value=point(pose,19) # Not the projected point: all three must corroborate.
                if change=='visibility':value['visibility']=.49
                elif change=='presence':value['presence']=.49
                elif change=='missing':pose['landmarks'].remove(value)
                elif change=='duplicate':pose['landmarks'].append(deepcopy(value))
                elif change=='unqualified':value['score_qualified']=False
                elif change=='qualification_missing':value.pop('score_qualified')
                elif change=='unreliable':value['reliable']=False
                elif change=='reasons':value['reliability_reasons']=['occluded']
                else:value['visibility']=float('nan')
            with self.subTest(change=change):self.assertFalse(self.sequence(mutate)[1]['eligible'])

    def test_raw_score_thresholds_come_from_current_pose_config_and_default_to_half(self):
        def default_threshold(values):values[1]['config'].pop('reliability')
        self.assertTrue(self.sequence(default_threshold)[1]['eligible'])
        def configured(values):
            values[1]['config']['reliability'].update(min_visibility=.95,min_presence=.95)
        self.assertFalse(self.sequence(configured)[1]['eligible'])

    def test_same_side_arm_chain_and_current_roi_remain_mandatory(self):
        for change in('wrist','elbow','missing_elbow','roi_missing','roi_unreliable','roi_wrong_source'):
            def mutate(values):
                _,pose,roi,_=values
                if change=='wrist':point(pose,15)['reliable']=False
                elif change=='elbow':point(pose,13)['reliable']=False
                elif change=='missing_elbow':pose['landmarks'].remove(point(pose,13))
                elif change=='roi_missing':roi['rois']=[r for r in roi['rois']if r['hand']!='left']
                elif change=='roi_unreliable':roi['hand_status']['left']['status']='OCCLUDED'
                else:roi['sample_id']=uuid4().hex
            with self.subTest(change=change):self.assertFalse(self.sequence(mutate)[1]['eligible'])

    def test_each_point_distance_cluster_diameter_and_roi_bounds_are_independent_checks(self):
        for change in('far','cluster_wide','outside_roi'):
            def mutate(values):
                pose,roi=values[1:3]
                if change=='far':move(pose,19,160,144) # ROI-contained, but > .6 * forearm from wrist.
                elif change=='cluster_wide':move(pose,19,112,144) # Each wrist distance passes; cluster does not.
                else:
                    region=next(r for r in roi['rois']if r['hand']=='left');region['roi_xyxy']=[100.,125.,145.,200.]
            with self.subTest(change=change):self.assertFalse(self.sequence(mutate)[1]['eligible'])

    def test_diagonal_cap_prevents_an_implausible_long_forearm_expanding_hand_context(self):
        def mutate(values):
            pose,roi=values[1:3];move(pose,13,128,1)
            region=next(r for r in roi['rois']if r['hand']=='left')
            region.update(reliable_elbow_xy=[128.,1.],roi_xyxy=[100.,125.,220.,200.])
            roi['hand_status']['right']['status']='OCCLUDED'
            for identifier,x,y in((17,189,144),(19,190,147),(21,191,145)):move(pose,identifier,x,y)
        self.assertFalse(self.sequence(mutate,box=[188.,142.,191.,146.])[1]['eligible'])

    def test_one_unreliable_opposite_hand_does_not_disable_valid_same_side_context(self):
        def mutate(values):
            point(values[1],16)['reliable']=False;values[2]['hand_status']['right']['status']='OCCLUDED'
        self.assertTrue(self.sequence(mutate)[1]['eligible'])

    def test_roi_coverage_half_boundary_and_less_than_half(self):
        self.assertTrue(self.sequence(box=[140.,100.,170.,150.])[1]['eligible'])
        self.assertFalse(self.sequence(box=[140.,100.,170.,148.])[1]['eligible'])

    def test_broad_roi_overlap_and_stationary_near_wrist_without_projection_remain_negative(self):
        for box in([153.,175.,170.,195.],[133.,138.,139.,146.]):
            with self.subTest(box=box):self.assertFalse(self.sequence(box=box)[1]['eligible'])

    def test_a_different_coarse_point_in_the_second_frame_cannot_fake_repeated_projection(self):
        gate=InteractionQuestionGate();gate.observe(*self.frame(1));second=self.frame(2)
        move(second[1],17,141,148);move(second[1],19,144,144)
        self.assertFalse(gate.observe(*second)['decisions'][0]['eligible'])

    def test_single_frame_duplicates_and_too_short_interval_do_not_satisfy_temporal_evidence(self):
        gate=InteractionQuestionGate();values=self.frame(1)
        for _ in range(4):self.assertFalse(gate.observe(*values)['decisions'][0]['eligible'])
        gate=InteractionQuestionGate();gate.observe(*self.frame(1))
        self.assertFalse(gate.observe(*self.frame(2,seconds=.2))['decisions'][0]['eligible'])

    def test_switching_hand_track_or_generation_does_not_carry_over_projection(self):
        for change in('hand','track','generation'):
            gate=InteractionQuestionGate();first=self.frame(1);gate.observe(*first)
            second=self.frame(2,hand='right'if change=='hand'else'left',generation=uuid4().hex if change=='generation'else None)
            if change=='track':second[3][0]['track_id']=uuid4().hex
            # Even a stale alias key must not bypass the track/generation test.
            second[3][0]['object_key']=first[3][0]['object_key']
            with self.subTest(change=change):self.assertFalse(gate.observe(*second)['decisions'][0]['eligible'])

    def test_disconnect_resets_history_and_stale_sources_never_add_support(self):
        gate=InteractionQuestionGate();gate.observe(*self.frame(1));lost=self.frame(2);lost[0]['camera_status']='DISCONNECTED'
        self.assertFalse(gate.observe(*lost)['decisions'][0]['eligible'])
        self.assertFalse(gate.observe(*self.frame(3))['decisions'][0]['eligible'])
        for change in('pose','object','roi'):
            gate=InteractionQuestionGate();first=self.frame(1);gate.observe(*first);second=self.frame(2)
            if change=='pose':second[1]['config']['source_frame_id']=first[0]['frame_id']
            elif change=='object':second[3][0]['sample_id']=first[0]['sample_id']
            else:second[2]['source_frame_sha256']=first[0]['source_frame_sha256']
            with self.subTest(change=change):self.assertFalse(gate.observe(*second)['decisions'][0]['eligible'])

    def test_opt_out_restores_wrist_only_and_existing_wrist_contact_is_unchanged(self):
        self.assertFalse(self.sequence(gate=InteractionQuestionGate(use_coarse_hand_points=False))[1]['eligible'])
        for enabled in(True,False):
            result,decision=self.sequence(gate=InteractionQuestionGate(use_coarse_hand_points=enabled),box=[125.,140.,145.,166.])
            self.assertTrue(decision['eligible']);self.assertEqual(decision['reason'],'repeated_contact_projection')

    def test_coarse_context_can_prepare_local_question_but_not_bypass_display_or_train(self):
        from data_collection.Camera.local_question_fallback import LocalQuestionFallback
        from data_collection.Camera.local_question_memory import LocalQuestionMemoryAdapter
        from data_collection.Camera.recognition_memory import RecognitionMemory
        from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController
        from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
        from tests.test_local_question_fallback import descriptor
        fallback=LocalQuestionFallback(wait_seconds=0.);gate=InteractionQuestionGate();proposals=[]
        for step in(1,2,3):
            meta,pose,roi,_=self.frame(step)
            obj={**meta,'scope':'object','track_id':self.track,'generation':self.generation,'model_name':'synthetic-yolo26m.pt',
                'bbox_xyxy':[142.,142.,145.,146.],'object_identity':{'status':'unknown','object_class':None},
                'local_track_features':descriptor(),'decision':{'action':'local_only','factors':{'object_track_status':'CONTINUOUS',
                    'local_detection_confidence':.45,'raw_local_class':'bottle','current_image_quality':{'status':'OK','score':.9}}}}
            raw=[{'class_name':'bottle','confidence':.45,'bbox_xyxy':obj['bbox_xyxy'],'model_name':'synthetic-yolo26m.pt'}]
            verification={**meta,'backend':'local','objects':[obj]}
            candidate=fallback.observe(meta,verification,pose,roi,raw);proposals.extend(candidate['source_proposals'])
            assessment=gate.observe(meta,pose,roi,candidate['question_targets'])
        self.assertTrue(assessment['decisions'][0]['eligible']);self.assertTrue(proposals)
        with TemporaryDirectory()as temporary:
            memory=RecognitionMemory(temporary)
            try:
                record=proposals[0];identifier=memory.add_local_candidate(record)
                ref=LocalQuestionMemoryAdapter._record_reference(record,identifier)
                context=LocalVoicePreviewFeedback.interaction_bindings([ref],candidate['question_targets'],assessment,meta)[identifier]
                self.assertEqual(context['geometry_version'],GEOMETRY)
                self.assertEqual(context['supporting_coarse_hand_landmark_ids'],[17])
                controller=VoiceFeedbackController(memory)
                wrong=deepcopy(context);wrong['supporting_coarse_hand_landmark_ids']=[17,18]
                with self.assertRaises(ValueError):controller.preview_question(identifier,live_context_verified=True,interaction_context=wrong)
                cluster_assessment = deepcopy(assessment)
                cluster_decision = cluster_assessment["by_object_key"][candidate["question_targets"][0]["object_key"]]
                cluster_decision["reason"] = "repeated_hand_cluster_projection"
                cluster_decision["evidence"].update(geometry_version="score_qualified_hand_cluster_v1",
                    supporting_coarse_hand_landmark_ids=[17, 19])
                cluster_context = LocalVoicePreviewFeedback.interaction_bindings(
                    [ref], candidate["question_targets"], cluster_assessment, meta)[identifier]
                self.assertEqual(cluster_context["geometry_version"], "score_qualified_hand_cluster_v1")
                self.assertEqual(cluster_context["supporting_coarse_hand_landmark_ids"], [17, 19])
                preview = controller.preview_question(identifier, live_context_verified=True,
                    interaction_context=cluster_context)
                self.assertEqual(preview["question_text"], "What's the item by your hand?")
                for identifiers in ([17], [17, 18], [17, 17]):
                    wrong = {**cluster_context, "supporting_coarse_hand_landmark_ids": identifiers}
                    with self.subTest(identifiers=identifiers), self.assertRaises(ValueError):
                        controller.preview_question(identifier, live_context_verified=True, interaction_context=wrong)
                question=controller.prepare_question(identifier,live_context_verified=True,interaction_context=context)
                self.assertEqual(question['question_intent'],'object_identity');self.assertEqual(question['evidence_source'],'local_detection')
                self.assertEqual(question['question_text'],"What's the item by your hand?")
                self.assertFalse(controller.apply_response(question['question_id'],'speaker')['applied'])
                stored=memory.get(identifier)
                self.assertEqual(stored['verification_status'],'LOCAL_CANDIDATE');self.assertIsNone(stored['ai_result'])
                self.assertFalse(stored['bbox_verified']);self.assertFalse(stored['training_eligible'])
            finally:
                close=getattr(memory,'close',None)
                if callable(close):close()


if __name__=='__main__':unittest.main()
