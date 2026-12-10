"""Local pending-cloud question candidates, with no API, pixels, storage or audio."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data_collection.Camera.local_question_fallback import LocalQuestionFallback,CONTRACT


def descriptor(value=.2,*,color=0):
    hist=[0.]*24;hist[color]=1.
    return {"version":"appearance_v1","histogram":hist,"thumbnail":[value]*64,"mean_bgr":[value]*3}


def fixture(number,*,seconds=None,generation="generation",confidence=.45,conflict=False,box=None):
    seconds=number-1 if seconds is None else seconds
    stamp=datetime(2026,12,9,tzinfo=timezone.utc)+timedelta(seconds=seconds)
    meta={"session_id":"session","frame_id":number,"sample_id":"sample-"+str(number),
        "timestamp_utc":stamp.isoformat(),"source_frame_sha256":f"{number:064x}","received_monotonic":seconds,
        "camera_status":"CONNECTED","frame_width":320,"frame_height":240}
    source={key:meta[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
    box=box or [120.,130.,145.,160.]
    obj={"scope":"object","session_id":"session","track_id":"track","generation":generation,
        "bbox_xyxy":list(box),"object_identity":{"status":"unknown","source":"local"},"last_ai_result":None,
        "decision":{"action":"pending","reason":"sustained_low_confidence","factors":{
            "local_detection_confidence":confidence,"raw_local_class":"bottle","local_class":"bottle",
            "class_conflict":conflict,"current_image_quality":{"score":.8,"status":"OK"}}}}
    verification={**source,"objects":[obj],"events":[],"status":"enabled"}
    detections=[{"class_name":"bottle","confidence":confidence,"bbox_xyxy":list(box),"model_name":"yolo26m.pt"}]
    return meta,verification,detections


class LocalQuestionFallbackTests(unittest.TestCase):
    def mature(self,fallback=None,*,change=None,confidence=.45,conflict=False):
        fallback=fallback or LocalQuestionFallback()
        for number in range(1,7):
            meta,verification,detections=fixture(number,confidence=confidence,conflict=conflict)
            if change:change(verification)
            result=fallback.observe(meta,verification,local_detections=detections)
            if number<6:self.assertEqual(result['question_targets'],[])
        return fallback,result,meta,verification,detections

    def test_pending_cloud_waits_five_seconds_and_creates_truthful_local_anchor(self):
        fallback,result,meta,verification,detections=self.mature()
        self.assertEqual(result['status'],'AWAITING_INTERACTION_VALIDATION')
        target=result['question_targets'][0];record=result['source_proposals'][0]
        self.assertEqual(target['wait_seconds'],5.)
        self.assertEqual(record['source']['frame_id'],6)
        self.assertEqual(record['source_bbox_xyxy'],target['source_bbox_xyxy'])
        self.assertEqual(target['local_question_contract'],CONTRACT)
        self.assertEqual(record['local_question_contract'],CONTRACT)
        self.assertEqual(record['verification_status'],'LOCAL_CANDIDATE')
        self.assertEqual(record['label_source'],'Local')
        self.assertEqual(record['source_kind'],'local_detection')
        self.assertIsNone(record['object_class']);self.assertIsNone(record['ai_result'])
        self.assertEqual(record['local_result']['confidence'],.45)
        self.assertEqual(record['local_result']['model_name'],'yolo26m.pt')
        self.assertEqual(record['local_result']['bbox_xyxy'],record['source_bbox_xyxy'])
        self.assertEqual(target['tracking_validation']['algorithm'],'local_engine_track_continuity_v1')
        self.assertFalse(target['adopted']);self.assertFalse(target['is_ground_truth'])
        self.assertFalse(record['training_eligible']);self.assertFalse(record['bbox_verified'])
        self.assertIsNone(target['uncertainty'],'Local confidence is not fabricated AI uncertainty')
        self.assertEqual(record['waiting_reason'],'cloud_pending')

    def test_one_old_ui_frame_does_not_accumulate_waiting_time_or_observations(self):
        fallback=LocalQuestionFallback();meta,verification,detections=fixture(1)
        for _ in range(15):
            result=fallback.observe(meta,verification,local_detections=detections)
            self.assertEqual(result['question_targets'],[])
        self.assertEqual(next(iter(fallback._states.values()))['observations'],1)

    def test_current_low_confidence_hand_candidate_can_be_offered_on_first_detection(self):
        fallback = LocalQuestionFallback(wait_seconds=5.)
        meta, verification, detections = fixture(1, confidence=.89)
        result = fallback.observe(meta, verification, local_detections=detections,
                                  immediate_hand_proximity=lambda box: box == detections[0]['bbox_xyxy'])
        target, = result['question_targets']
        proposal, = result['source_proposals']
        self.assertTrue(target['immediate_hand_question'])
        self.assertEqual(target['tracking_validation']['observed_frame_steps'], 1)
        self.assertFalse(proposal['training_eligible'])
        self.assertFalse(proposal['bbox_verified'])
        fallback.mark_asked(target['track_id'], target['generation'])
        meta, verification, detections = fixture(2, confidence=.89)
        current = fallback.observe(meta, verification, local_detections=detections,
                                   immediate_hand_proximity=lambda _: False)
        self.assertTrue(current['question_targets'][0]['already_asked'])
        self.assertFalse(current['source_proposals'])
        for confidence, supported, near in ((.9, True, True), (.89, False, True), (.89, True, False)):
            with self.subTest(confidence=confidence, supported=supported, near=near):
                meta, verification, detections = fixture(1, confidence=confidence)
                missed = LocalQuestionFallback().observe(meta, verification,
                    local_detections=detections if supported else None, immediate_hand_proximity=lambda _: near)
                self.assertEqual(missed['question_targets'], [])

    def test_successful_confident_ai_and_user_confirmation_suppress_fallback(self):
        for kind in ('ai_result','ai_track_cache','verified_memory'):
            with self.subTest(kind=kind):
                def change(verification):
                    verification['objects'][0]['object_identity']={'status':'confirmed_candidate','source':kind,
                        'object_class':'camera','uncertainty':.05}
                _,result,*_=self.mature(change=change)
                self.assertEqual(result['question_targets'],[])
        fallback,result,meta,verification,detections=self.mature()
        self.assertTrue(fallback.mark_confirmed('track','generation'))
        meta,verification,detections=fixture(7)
        self.assertEqual(fallback.observe(meta,verification,local_detections=detections)['question_targets'],[])

    def test_cloud_timeout_is_still_local_not_ai_evidence(self):
        def change(verification):verification['objects'][0]['last_ai_result']={'status':'unavailable','error_code':'request_timeout'}
        _,result,*_=self.mature(change=change)
        record=result['source_proposals'][0]
        self.assertEqual(record['waiting_reason'],'cloud_unavailable')
        self.assertIsNone(record['ai_result'])

    def test_asked_target_remains_bound_for_answer_but_is_not_reoffered(self):
        fallback,result,*_=self.mature();request_id=result['source_proposals'][0]['request_id']
        fallback.mark_asked('track','generation')
        meta,verification,detections=fixture(7)
        result=fallback.observe(meta,verification,local_detections=detections)
        self.assertEqual(result['source_proposals'],[])
        self.assertEqual(len(result['question_targets']),1)
        target=result['question_targets'][0]
        self.assertTrue(target['already_asked'])
        self.assertEqual(target['origin_source']['request_id'],request_id)
        self.assertEqual(target['origin_source']['frame_id'],6)
        self.assertEqual(target['frame_id'],7)

    def test_high_confidence_local_needs_conflict_or_no_question(self):
        _,result,*_=self.mature(confidence=.91)
        self.assertEqual(result['question_targets'],[])
        _,result,*_=self.mature(confidence=.91,conflict=True)
        self.assertEqual(len(result['question_targets']),1)
        self.assertTrue(result['question_targets'][0]['class_conflict'])

    def test_confidence_crossing_does_not_remove_already_asked_same_current_target(self):
        fallback,result,*_=self.mature()
        anchor=result['question_targets'][0]['origin_source']
        fallback.mark_asked('track','generation')
        for number,confidence in ((7,.91),(8,.84),(9,.97)):
            meta,verification,detections=fixture(number,confidence=confidence)
            result=fallback.observe(meta,verification,local_detections=detections)
            self.assertEqual(len(result['question_targets']),1)
            target=result['question_targets'][0]
            self.assertTrue(target['already_asked'])
            self.assertEqual(target['origin_source'],anchor)
            self.assertEqual(target['local_confidence'],confidence)
            self.assertEqual(result['source_proposals'],[])
        # A different generation does not inherit the existing question.
        meta,verification,detections=fixture(10,generation='replacement',confidence=.97)
        self.assertEqual(fallback.observe(meta,verification,local_detections=detections)['question_targets'],[])

    def test_already_asked_id_cannot_resurrect_lost_or_invalid_source(self):
        for kind in ('missing','quality','appearance','source'):
            with self.subTest(kind=kind):
                def change(value):value['objects'][0]['local_track_features']=descriptor(.2)
                fallback,_,*_=self.mature(change=change)
                fallback.mark_asked('track','generation')
                meta,verification,detections=fixture(7,confidence=.97)
                verification['objects'][0]['local_track_features']=descriptor(.2)
                if kind=='missing':detections=[]
                elif kind=='quality':verification['objects'][0]['decision']['factors']['current_image_quality']['score']=.01
                elif kind=='appearance':verification['objects'][0]['local_track_features']=descriptor(.2,color=1)
                else:verification['frame_id']=1
                self.assertEqual(fallback.observe(meta,verification,local_detections=detections)['question_targets'],[])

    def test_replacement_generation_gap_and_disappearance_restart_waiting(self):
        for kind in ('generation','gap','session','missing','scene_motion'):
            with self.subTest(kind=kind):
                fallback,_,*_=self.mature()
                meta,verification,detections=fixture(7)
                if kind=='generation':verification['objects'][0]['generation']='replacement'
                elif kind=='gap':meta['received_monotonic']=12
                elif kind=='session':
                    meta['session_id']=verification['session_id']='another'
                    verification['objects'][0]['session_id']='another'
                elif kind=='missing':detections=[]
                elif kind=='scene_motion':meta['camera_motion_status']='CAMERA_MOTION_SUSPECTED'
                result=fallback.observe(meta,verification,local_detections=detections)
                self.assertEqual(result['question_targets'],[])

    def test_old_source_ambiguous_objects_and_low_quality_do_not_release_geometry(self):
        for kind in ('old_source','old_object','duplicate','overlapping_tracks','poor','region','invalid_ids'):
            with self.subTest(kind=kind):
                fallback=LocalQuestionFallback(wait_seconds=0)
                for number in (1,2):
                    meta,verification,detections=fixture(number)
                    obj=verification['objects'][0]
                    if kind=='old_source':verification['frame_id']=0
                    elif kind=='old_object':obj['source_frame_sha256']='f'*64
                    elif kind=='duplicate':verification['objects'].append(deepcopy(obj))
                    elif kind=='overlapping_tracks':
                        other=deepcopy(obj);other['track_id']='another';verification['objects'].append(other)
                    elif kind=='poor':obj['decision']['factors']['current_image_quality']['score']=.01
                    elif kind=='region':obj['scope']='phone_presence_check'
                    elif kind=='invalid_ids':obj['track_id']=[]
                    result=fallback.observe(meta,verification,local_detections=detections)
                    self.assertEqual(result['question_targets'],[])

    def test_background_candidate_never_claims_interaction_or_holding(self):
        fallback=LocalQuestionFallback(wait_seconds=0)
        for number in (1,2):
            meta,verification,detections=fixture(number,box=[1,1,20,20])
            result=fallback.observe(meta,verification,local_detections=detections)
        self.assertTrue(result['requires_interaction_gate']);self.assertFalse(result['interaction_validated'])
        self.assertTrue(result['question_targets'][0]['not_proof_of_holding'])
        self.assertNotIn('holding_confirmed',result['question_targets'][0])
        self.assertNotIn('eligible',result['question_targets'][0])

    def test_partial_nms_overlap_with_independent_raw_support_can_be_question_candidates(self):
        # Geometry from the metadata-only bottle diagnostic, not labelled
        # physical objects or evidence that a participant was asked anything.
        boxes=([144,84,175,144],[137,84,175,190])
        fallback=LocalQuestionFallback(wait_seconds=0)
        for number in (1,2):
            meta,verification,detections=fixture(number,box=boxes[0])
            other=deepcopy(verification['objects'][0]);other.update(track_id='second',bbox_xyxy=boxes[1])
            verification['objects'].append(other)
            detections.append({**deepcopy(detections[0]),'bbox_xyxy':boxes[1]})
            before=deepcopy((verification,detections))
            result=fallback.observe(meta,verification,local_detections=detections)
            self.assertEqual((verification,detections),before)
        self.assertEqual(len(result['question_targets']),2)
        self.assertTrue(all(item['question_only'] and not item['adopted']
                            for item in result['question_targets']))
        self.assertTrue(all(not item['eligible_to_ask'] for item in result['candidate_decisions']))
        self.assertTrue(all(item['reason']=='awaiting_current_interaction_validation'
                            for item in result['candidate_decisions']))
        # Without raw correspondence, preserve the conservative ambiguity gate.
        fallback=LocalQuestionFallback(wait_seconds=0)
        for number in (1,2):
            meta,verification,_=fixture(number,box=boxes[0])
            other=deepcopy(verification['objects'][0]);other.update(track_id='second',bbox_xyxy=boxes[1])
            verification['objects'].append(other)
            result=fallback.observe(meta,verification)
        self.assertEqual(result['question_targets'],[])

    def test_two_tracks_claiming_one_raw_box_remain_ambiguous_below_overlap_cutoff(self):
        fallback=LocalQuestionFallback(wait_seconds=0)
        # Track IoU=.6, but both claim the same raw detector support.
        for number in (1,2):
            meta,verification,detections=fixture(number,box=[100,100,120,120])
            other=deepcopy(verification['objects'][0]);other.update(track_id='second',bbox_xyxy=[105,100,125,120])
            verification['objects'].append(other)
            detections[0]['bbox_xyxy']=[102,100,122,120]
            result=fallback.observe(meta,verification,local_detections=detections)
        self.assertEqual(result['question_targets'],[])
        self.assertTrue(all(item['reason']=='raw_support_or_track_geometry_ambiguous'
                            for item in result['candidate_decisions']))

    def test_cross_source_label_conflict_is_preserved_as_unresolved_question_evidence(self):
        fallback=LocalQuestionFallback(wait_seconds=0)
        for number in (1,2):
            meta,verification,detections=fixture(number,confidence=.95)
            detections.append({**deepcopy(detections[0]),'class_name':'cell phone','confidence':.92})
            result=fallback.observe(meta,verification,local_detections=detections)
        self.assertEqual(len(result['question_targets']),1)
        self.assertTrue(result['question_targets'][0]['class_conflict'])
        self.assertTrue(result['candidate_decisions'][0]['raw_label_disagreement'])
        self.assertFalse(result['source_proposals'][0]['training_eligible'])
        self.assertIsNone(result['source_proposals'][0]['ai_result'])

    def test_module_does_no_files_network_audio_and_never_mutates_input(self):
        with TemporaryDirectory()as temporary:
            fallback=LocalQuestionFallback(wait_seconds=0)
            for number in (1,2):
                values=fixture(number);before=deepcopy(values)
                with patch('builtins.open',side_effect=AssertionError('No disk IO')):
                    result=fallback.observe(values[0],values[1],local_detections=values[2])
                self.assertEqual(values,before)
            json.dumps(result,allow_nan=False)
            self.assertFalse(list(Path(temporary).iterdir()))

    def test_configuration_is_bounded(self):
        for options in ({'wait_seconds':-1},{'max_gap_seconds':0},{'low_confidence':2},{'min_observations':1}):
            with self.subTest(options=options),self.assertRaises(ValueError):LocalQuestionFallback(**options)

    def test_actual_anchor_and_adjacent_descriptors_are_preserved_and_measured(self):
        def change(verification):verification['objects'][0]['local_track_features']=descriptor(.2)
        fallback,result,*_=self.mature(change=change)
        self.assertEqual(result['source_proposals'][0]['visual_features'],descriptor(.2))
        current=fixture(7);current[1]['objects'][0]['local_track_features']=descriptor(.23)
        target=fallback.observe(current[0],current[1],local_detections=current[2])['question_targets'][0]
        self.assertAlmostEqual(target['tracking_validation']['anchor_appearance_similarity'],.976)
        self.assertAlmostEqual(target['tracking_validation']['adjacent_appearance_similarity'],.976)
        # Re-rendering the same captured frame must not invent a new perfect
        # adjacent-frame measurement.
        repeated=fallback.observe(current[0],current[1],local_detections=current[2])['question_targets'][0]
        self.assertEqual(repeated['tracking_validation'],target['tracking_validation'])

    def test_missing_or_invalid_features_do_not_claim_perfect_appearance(self):
        for features in (None,{}, {'version':'appearance_v1','histogram':[float('nan')]*24,'thumbnail':[.2]*64}):
            with self.subTest(features=features):
                def change(verification):verification['objects'][0]['local_track_features']=features
                _,result,*_=self.mature(change=change)
                validation=result['question_targets'][0]['tracking_validation']
                self.assertIsNone(validation['anchor_appearance_similarity'])
                self.assertIsNone(validation['adjacent_appearance_similarity'])
                self.assertEqual(result['source_proposals'][0]['visual_features'],{})

    def test_slow_appearance_drift_cannot_inherit_the_mature_anchor(self):
        def change(verification):verification['objects'][0]['local_track_features']=descriptor(.2)
        fallback,result,*_=self.mature(change=change)
        anchor_id=result['source_proposals'][0]['request_id']
        for number,value in ((7,.25),(8,.30),(9,.35)):
            values=fixture(number);values[1]['objects'][0]['local_track_features']=descriptor(value)
            result=fallback.observe(values[0],values[1],local_detections=values[2])
        self.assertEqual(len(result['question_targets']),1)
        values=fixture(10);values[1]['objects'][0]['local_track_features']=descriptor(.40)
        result=fallback.observe(values[0],values[1],local_detections=values[2])
        self.assertEqual(result['question_targets'],[])
        self.assertEqual(result['source_proposals'],[])
        self.assertEqual(result['events'][0]['event_type'],'local_question_appearance_reset')
        for number in range(11,16):
            values=fixture(number);values[1]['objects'][0]['local_track_features']=descriptor(.40)
            result=fallback.observe(values[0],values[1],local_detections=values[2])
        self.assertNotEqual(result['source_proposals'][0]['request_id'],anchor_id)
        self.assertEqual(result['source_proposals'][0]['source']['frame_id'],15)

    def test_sudden_appearance_replacement_resets_even_before_anchor_matures(self):
        fallback=LocalQuestionFallback()
        for number in range(1,7):
            values=fixture(number)
            values[1]['objects'][0]['local_track_features']=descriptor(.2,color=0 if number<4 else 1)
            result=fallback.observe(values[0],values[1],local_detections=values[2])
        self.assertEqual(result['question_targets'],[])
        self.assertEqual(next(iter(fallback._states.values()))['first_time'],3)


if __name__=='__main__':unittest.main()
