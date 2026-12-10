"""Production local runtime/SQLite/gate/controller/worker with synthetic pixels.

Only the bottom recognizer and native display are substitutes. No images are
read, audio synthesized, microphone/camera opened, API called or model loaded.
UUID identities and floating-point geometry retain production-size metadata.
"""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackWorker
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from data_collection.Camera.verification_runtime import VerificationRuntime
from data_collection.Camera.verification_engine import appearance_similarity,extract_visual_features
from tests.test_recognition_voice_preview import Display
from tests.test_voice_interaction_feedback import frame_values


class TextOnlyRecognizer:
    """The sole speech replacement: text result, no audio at all."""
    def __init__(self):self.calls=[];self.runtime=None;self.called=threading.Event()
    def ask(self,text,**kwargs):
        question=self.runtime.voice_feedback.worker.active_question()or{}
        self.calls.append({'text':text,'question':deepcopy(question)})
        self.called.set()
        return {'status':'recognized','text':'It is a speaker.','confidence':.99,'source':'synthetic_local_recognizer'}


class DeferredTextOnlyRecognizer(TextOnlyRecognizer):
    """Hold only the synthetic ASR return while real runtime frames advance."""
    def __init__(self):
        super().__init__();self.release=threading.Event()

    def ask(self,text,**kwargs):
        answer=super().ask(text,**kwargs)
        if not self.release.wait(5.):
            return {'status':'timeout','text':'','confidence':0.}
        return answer


class AnchoredDeferredRecognizer(DeferredTextOnlyRecognizer):
    supports_question_preparation = True

    def question_audio_ready(self, text, *, max_duration_seconds):
        question = self.runtime.voice_feedback.worker.active_question() or {}
        if (question.get('current_target_presentation') or {}).get('answer_scope') != 'presented_source_only':
            raise AssertionError('Initial speech preparation must follow the displayed reference acknowledgement')
        return {'status': 'ready'}


class LocalUserVoiceEndToEndTests(unittest.TestCase):
    def test_uuid_metadata_local_runtime_reaches_actual_worker_ask_and_applies_feedback(self):
        self._exercise('run_'+uuid4().hex)

    def test_actual_study_session_format_and_full_uuid_sample_ids_complete_the_same_chain(self):
        self._exercise('run_'+uuid4().hex[:12])

    def test_normal_camera_full_uuid_session_format_completes_the_same_chain(self):
        self._exercise(uuid4().hex)

    def test_reliable_coarse_hand_context_question_confirmation_is_adopted_on_next_runtime_frame(self):
        self._exercise('run_'+uuid4().hex,coarse=True)

    def test_hand_cluster_without_reliable_elbow_still_asks_and_binds_the_reply(self):
        self._exercise('run_'+uuid4().hex, cluster=True)

    def test_single_current_hand_detection_can_ask_and_bind_the_reply(self):
        self._exercise('run_'+uuid4().hex, immediate=True)

    def test_actual_ask_survives_same_track_confidence_crossing_threshold_before_answer_returns(self):
        self._exercise('run_'+uuid4().hex[:12],deferred=True)

    def test_reference_keeps_answer_on_original_object_when_detector_loses_it(self):
        self._exercise('run_'+uuid4().hex[:12], immediate=True, deferred=True, disruption='missing', anchored=True)

    def test_reference_cannot_confirm_a_question_across_sessions(self):
        self._exercise('run_'+uuid4().hex[:12], immediate=True, deferred=True, disruption='source', anchored=True)

    def test_actual_ask_still_cancels_on_generation_appearance_gap_or_source_loss(self):
        for disruption in('generation','appearance','gap','source'):
            with self.subTest(disruption=disruption):
                self._exercise('run_'+uuid4().hex[:12],deferred=True,disruption=disruption)

    def _exercise(self,session,*,coarse=False,cluster=False,deferred=False,disruption=None,immediate=False,anchored=False):
        model=('C:\\Users\\Synthetic Student\\OneDrive - Example University\\Department of Engineering\\'
            'Year 3\\Term 1\\Sensing and IoT\\Assignment\\FocusBuddy\\data\\Camera\\model_versions\\baseline\\'
            +('d'*64)+'\\yolo26m.pt')
        self.assertGreater(len(model),200)
        self.assertIn(len(session),(16,32,36))
        # Values shaped like actual float32 YOLO boxes, without rounding the
        # source geometry just to fit a serialization limit.
        geometry=[140.13721,138.77515,153.66110,154.12428]if coarse or cluster else[125.13721,140.77515,145.66110,166.12428]
        target_box=[float(v)for v in np.array(geometry,dtype=np.float32)]
        raw=[{'class_id':39,'class_name':'bottle','confidence':.89 if deferred else .45,'bbox_xyxy':target_box,'model_name':model},
            {'class_id':0,'class_name':'person','confidence':.95,'bbox_xyxy':[85.,35.,270.,235.],'model_name':model},
            {'class_id':63,'class_name':'laptop','confidence':.97,'bbox_xyxy':[3.,15.,100.,115.],'model_name':model},
            {'class_id':66,'class_name':'keyboard','confidence':.93,'bbox_xyxy':[5.,155.,105.,220.],'model_name':model},
            {'class_id':41,'class_name':'cup','confidence':.55,'bbox_xyxy':[40.,120.,63.,149.],'model_name':model},
            {'class_id':45,'class_name':'bowl','confidence':.76,'bbox_xyxy':[170.,180.,210.,220.],'model_name':model},
            {'class_id':39,'class_name':'bottle','confidence':.46,'bbox_xyxy':[240.,160.,260.,205.],'model_name':model}]
        if anchored:
            raw = raw[:4]
        recognizer = AnchoredDeferredRecognizer() if anchored else DeferredTextOnlyRecognizer() if deferred else TextOnlyRecognizer()
        display=Display();frames={};feedback=[]
        with TemporaryDirectory()as temporary:
            options=get_args(['--ai-verification','local','--verification-operational-policy','local_then_ai',
                '--verification-comparison','--local-voice-feedback','--voice-ai-wait-seconds','5' if immediate else '0',
                '--verification-threshold','.90','--voice-backend','local','--recording-mode','development',
                *(['--immediate-hand-question'] if immediate else []),
                *(['--anchored-question-feedback'] if anchored else [])])
            with patch('data_collection.Camera.voice_profiles.configured_local_recognizer',return_value=recognizer),\
                    patch('data_collection.Camera.verification_provider.OpenAIVisionProvider',side_effect=AssertionError('No API'))as provider,\
                    patch('data_collection.Camera.verification_engine.BudgetLedger',side_effect=AssertionError('No paid ledger'))as ledger:
                runtime=VerificationRuntime(options,temporary);recognizer.runtime=runtime
                try:
                    self.assertIsInstance(runtime.voice_feedback,LocalVoicePreviewFeedback)
                    self.assertIsInstance(runtime.voice_feedback.worker,VoiceFeedbackWorker)
                    start=time.monotonic()-1.6;utc=datetime.now(timezone.utc)-timedelta(seconds=1.6)
                    pixels=frame_values(1)[0]
                    for offset in range(4):
                        number=10801+offset
                        image,meta,pose,hand,_=frame_values(number)
                        image=pixels.copy();image[0,0,0]=offset+1
                        meta.update(session_id=session,sample_id=uuid4().hex,
                            timestamp_utc=(utc+timedelta(seconds=.5*offset)).isoformat(timespec='microseconds'),
                            received_monotonic=start+.5*offset,source_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                        identity={k:meta[k]for k in('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')}
                        pose['config'].update(source_session_id=session,source_frame_id=number,
                            source_sample_id=meta['sample_id'],source_frame_sha256=meta['source_frame_sha256'])
                        pose['sample_id']=meta['sample_id'];hand.update(identity)
                        for region in hand['rois']:region.update(identity)
                        if coarse or cluster:
                            for value in pose['landmarks']:value['score_qualified']=True
                            for identifier,x,y in((17,144.,144.),(19,146.,147.),(21,143.,148.)):
                                pose['landmarks'].append({'landmark_id':identifier,'pose_index':0,'x':x/320,'y':y/240,'z':0.,
                                    'analysis_x':x/320,'analysis_y':y/240,'reliable':True,'reliability_status':'RELIABLE',
                                    'reliability_reasons':[],'score_qualified':True,'visibility':.9,'presence':.9})
                        if cluster:
                            pose["reliability_status"] = "PARTIAL"
                            for value in pose["landmarks"]:
                                if value["landmark_id"] in (15, 17, 19, 21):
                                    reason = "same_side_arm_support_unreliable" if value["landmark_id"] == 15 else "same_side_wrist_unreliable"
                                    value.update(reliable=False, reliability_status="UNKNOWN",
                                        analysis_x=None, analysis_y=None, reliability_reasons=[reason])
                            hand.update(status="FULL_FRAME_FALLBACK", fallback_reason="no_current_reliable_wrists", rois=[])
                            hand["hand_status"]["left"] = {"status":"UNKNOWN", "landmark_id":15,
                                "reasons":["same_side_arm_support_unreliable", "current_reliable_wrist_unavailable"]}
                            hand["hand_status"]["right"] = {"status":"OCCLUDED", "landmark_id":16,
                                "reasons":["low_visibility"]}
                        yolo={'inference_status':'OK','model_name':model,'raw_detections':deepcopy(raw)}
                        before=deepcopy(yolo);result=runtime.process(image,meta,yolo,pose,{},hand)
                        self.assertEqual(yolo,before)
                        if immediate and offset == 0:
                            self.assertTrue(any(decision['eligible'] and
                                decision['reason'] == 'current_uncertain_hand_roi_object'
                                for decision in result['question_interaction']['decisions']))
                        meta['visual_observation']={'sample_id':meta['sample_id'],'pose':pose,'hand_roi':hand,'verification':result}
                        frames[number]={'original':image,'outputs':{'single':yolo},'meta':meta}
                    self.assertTrue(runtime.local_question_memory.flush(2.))
                    stats=runtime.local_question_memory.stats();refs=stats['recent_record_refs']
                    self.assertGreaterEqual(len(refs),1 if immediate else 2)
                    self.assertTrue(any(d['eligible']for d in result['question_interaction']['decisions']),result['question_interaction'])
                    if coarse:
                        decisions=[d for d in result['question_interaction']['decisions']if d['eligible']]
                        self.assertTrue(all(d['reason']=='repeated_coarse_hand_landmark_projection'for d in decisions))
                        for decision in decisions:
                            detail=decision['evidence']['hands']['left']
                            self.assertGreater(detail['wrist_object_distance_px'],detail['near_limit_px'])
                    current=frames[10804];meta=current['meta'];image=current['original']
                    source=frames[result['question_targets'][0]['origin_source']['frame_id']]
                    bindings=runtime.voice_feedback.interaction_bindings(refs,result['question_targets'],result['question_interaction'],meta,
                        source_meta=source['meta'],source_detections=source['outputs']['single']['raw_detections'],
                        current_detections=current['outputs']['single']['raw_detections'])
                    eligible={key:value for key,value in bindings.items()if value.get('eligible')is True}
                    self.assertTrue(eligible,'Exact UUID source/record bindings must exist before voice offer')
                    for record_id,context in eligible.items():
                        self.assertEqual(len(record_id),32)
                        self.assertEqual(len(context['target_id']),32);self.assertEqual(len(context['target_generation']),32)
                    payloads={key:len(json.dumps({'review_context_verified':False,'reviewed_source_identity':None,'current_target':None,
                        'interaction_context':context,'live_context_verified':True},sort_keys=True,allow_nan=False))for key,context in eligible.items()}
                    diagnostic={'session_id_length':len(session),'sample_id_length':len(meta['sample_id']),
                        'model_path_length':len(model),'raw_detection_count':len(raw),'memory_records':len(refs),
                        'eligible_bindings':len(eligible),'offer_option_character_counts':sorted(payloads.values())}
                    self.last_diagnostic=deepcopy(diagnostic)
                    deadline=time.monotonic()+2.
                    while time.monotonic()<deadline and not any(event.get('applied')is True for event in feedback):
                        # This fake native display is the only UI replacement;
                        # production present_feedback must issue the live ACK.
                        display.imshow('MAIN LIVE',image)
                        runtime.present_feedback(source,display,current_packet=current,current_frame_displayed=True)
                        feedback.extend(runtime.drain_user_feedback())
                        if deferred and recognizer.called.is_set():break
                        recognizer.called.wait(.003)
                    self.assertTrue(recognizer.calls,'Production voice worker never called recognizer.ask: '+json.dumps(diagnostic))
                    asked_meta=deepcopy(meta)
                    if deferred:
                        question=recognizer.calls[0]['question'];context=question['interaction_context']
                        original_source=deepcopy(question['source_identity'])
                        original_key=(context['target_id'],context['target_generation'])
                        self.assertIn(original_key,runtime.local_question_fallback._asked)
                        number=meta['frame_id']+1;new_image=pixels.copy();new_image[0,0,0]=number%255
                        new_meta={key:deepcopy(value)for key,value in meta.items()if key!='visual_observation'}
                        new_meta.update(frame_id=number,sample_id=uuid4().hex,received_monotonic=time.monotonic(),
                            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec='microseconds'))
                        if disruption in('generation','appearance'):
                            x1,y1=[int(v)for v in target_box[:2]]
                            x2,y2=[int(np.ceil(v))for v in target_box[2:]]
                            original_crop=pixels[y1:y2,x1:x2]
                            anchor=extract_visual_features(original_crop)
                            if disruption=='generation':
                                # Real image evidence, not an injected track ID:
                                # a moderate appearance change preserves the
                                # engine track but invalidates its generation.
                                for blend in np.linspace(.04,.8,80):
                                    changed=(original_crop.astype(float)*(1-blend)).astype(np.uint8)
                                    similarity=appearance_similarity(anchor,extract_visual_features(changed))
                                    if .89<similarity<.93:
                                        new_image[y1:y2,x1:x2]=changed;break
                                else:self.fail('Synthetic generation change could not be constructed')
                            else:
                                new_image[y1:y2,x1:x2]=0
                                self.assertLess(appearance_similarity(anchor,extract_visual_features(
                                    new_image[y1:y2,x1:x2])),runtime.engine.config.appearance_threshold)
                        elif disruption=='gap':
                            new_meta['received_monotonic']=meta['received_monotonic']+runtime.local_question_fallback.max_gap+1.
                        elif disruption=='source':new_meta['session_id']='run_'+uuid4().hex[:12]
                        new_meta['source_frame_sha256']=hashlib.sha256(new_image.tobytes()).hexdigest()
                        identity={key:new_meta[key]for key in('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')}
                        new_pose=deepcopy(pose);new_hand=deepcopy(hand)
                        new_pose['config'].update(source_session_id=identity['session_id'],source_frame_id=number,
                            source_sample_id=identity['sample_id'],source_frame_sha256=identity['source_frame_sha256'])
                        new_pose['sample_id']=identity['sample_id'];new_hand.update(identity)
                        for region in new_hand['rois']:region.update(identity)
                        new_raw=deepcopy(raw);new_raw[0]['confidence']=.96
                        if disruption == 'missing':
                            new_raw = new_raw[1:]
                        new_yolo={'inference_status':'OK','model_name':model,'raw_detections':deepcopy(new_raw)}
                        advanced=runtime.process(new_image,new_meta,new_yolo,new_pose,{},new_hand)
                        self.assertEqual(new_yolo['raw_detections'],new_raw)
                        new_meta['visual_observation']={'sample_id':new_meta['sample_id'],'pose':new_pose,
                            'hand_roi':new_hand,'verification':advanced}
                        current={'original':new_image,'outputs':{'single':new_yolo},'meta':new_meta}
                        display.imshow('MAIN LIVE',new_image)
                        runtime.present_feedback(source,display,current_packet=current,current_frame_displayed=True)
                        active=runtime.voice_feedback.controller.get_question(question['question_id'])
                        if disruption:
                            preserve_answer = anchored and disruption != 'source'
                            self.assertEqual(active['status'], 'pending' if preserve_answer else 'cancelled', disruption)
                            if disruption=='generation':
                                same_track=[obj for obj in advanced['objects']if obj.get('track_id')==original_key[0]]
                                self.assertEqual(len(same_track),1)
                                self.assertNotEqual(same_track[0]['generation'],original_key[1])
                            if disruption in ('appearance', 'missing'):
                                self.assertFalse(any((obj.get('track_id'),obj.get('generation'))==original_key
                                    for obj in advanced['objects']))
                        else:
                            self.assertEqual(active['status'],'pending')
                            self.assertEqual(active['source_identity'],original_source)
                            maintained=[target for target in advanced['question_targets']if
                                (target['track_id'],target['generation'])==original_key]
                            self.assertEqual(len(maintained),1)
                            for field in('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256'):
                                if field=='timestamp_utc':
                                    self.assertEqual(datetime.fromisoformat(maintained[0]['origin_source'][field].replace('Z','+00:00')),
                                        datetime.fromisoformat(original_source[field].replace('Z','+00:00')))
                                else:self.assertEqual(maintained[0]['origin_source'][field],original_source[field])
                            self.assertEqual(maintained[0]['local_confidence'],.96)
                            self.assertTrue(maintained[0]['already_asked'])
                            self.assertFalse(any((proposal['track_id'],proposal['generation'])==original_key
                                for proposal in advanced['local_question_fallback']['source_proposals']))
                            binding=runtime.voice_feedback._bindings.get(question['record_id'])or{}
                            self.assertTrue(binding.get('current_target_reliable'))
                            self.assertEqual(binding['current_identity']['frame_id'],number)
                            self.assertFalse(binding['eligible'],'Higher confidence must not start a new question')
                        recognizer.release.set()
                        deadline=time.monotonic()+2.
                        while time.monotonic()<deadline:
                            runtime.present_feedback(source,display,current_packet=current,current_frame_displayed=True)
                            feedback.extend(runtime.drain_user_feedback())
                            if any(event.get('question_id')==question['question_id']for event in feedback):break
                            threading.Event().wait(.003)
                        self.assertTrue(any(event.get('question_id')==question['question_id']for event in feedback))
                        self.assertEqual(len(recognizer.calls),1)
                        if disruption and not preserve_answer:
                            self.assertFalse(any(event.get('applied')is True for event in feedback))
                            stored=runtime.discovery_memory_store.get(question['record_id'])
                            self.assertEqual(stored['verification_status'],'LOCAL_CANDIDATE')
                            self.assertIsNone(stored['object_class']);self.assertFalse(stored['bbox_verified'])
                            provider.assert_not_called();ledger.assert_not_called()
                            for pattern in('*.png','*.jpg','*.wav','*.mp4','*.avi','budget*.sqlite3'):
                                self.assertFalse(list(Path(temporary).rglob(pattern)),pattern)
                            return
                        meta,image,pose,hand,raw=new_meta,new_image,new_pose,new_hand,new_raw
                    applied=[event for event in feedback if event.get('applied')is True]
                    self.assertTrue(applied,'Worker/controller feedback not applied: '+json.dumps({'diagnostic':diagnostic,'feedback':feedback},default=str))
                    question=recognizer.calls[0]['question'];receipt=question.get('current_target_presentation')or{}
                    self.assertEqual(receipt.get('presentation_kind'),'live_current_target')
                    self.assertEqual(receipt['current_identity']['session_id'],session)
                    self.assertEqual(receipt['current_identity']['sample_id'],asked_meta['sample_id'])
                    stored=runtime.discovery_memory_store.get(applied[0]['record_id'])
                    self.assertEqual(stored['verification_status'],'USER_CONFIRMED')
                    self.assertEqual(stored['object_class'],'speaker');self.assertIsNone(stored['ai_result'])
                    self.assertFalse(stored['bbox_verified']);self.assertEqual(stored['local_result']['model_name'],model)
                    self.assertEqual(stored['source']['session_id'],session)
                    if anchored:
                        self.assertEqual(applied[0]['answer_scope'], 'presented_source_only')
                        self.assertEqual(applied[0]['current_target_presentation'], receipt)
                        self.assertTrue(all(item.get('source') != 'user' for item in
                            (advanced.get('current_predictions') or {}).get('effective_predictions', [])))
                        return
                    if coarse or cluster:
                        context=question['interaction_context']
                        self.assertEqual(context["interaction_reason"], "repeated_hand_cluster_projection" if cluster
                            else "repeated_coarse_hand_landmark_projection")
                        self.assertEqual(context["geometry_version"], "score_qualified_hand_cluster_v1" if cluster
                            else "wrist_and_reliable_pose_hand_points_v2")
                        self.assertEqual(context['supporting_coarse_hand_landmark_ids'],[17,19,21])
                        self.assertFalse(stored['training_eligible'])
                    # The feedback bridge must affect a subsequent real
                    # runtime decision, not merely the saved label card.
                    projected=None;projection_deadline=time.monotonic()+1.
                    frame_number=meta['frame_id']
                    while time.monotonic()<projection_deadline:
                        frame_number+=1;new_image=pixels.copy();new_image[0,0,0]=frame_number%255
                        new_meta={key:deepcopy(value)for key,value in meta.items()if key!='visual_observation'}
                        new_meta.update(frame_id=frame_number,sample_id=uuid4().hex,received_monotonic=time.monotonic(),
                            timestamp_utc=datetime.now(timezone.utc).isoformat(timespec='microseconds'),
                            source_frame_sha256=hashlib.sha256(new_image.tobytes()).hexdigest())
                        identity={key:new_meta[key]for key in('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')}
                        new_pose=deepcopy(pose);new_hand=deepcopy(hand)
                        new_pose['config'].update(source_frame_id=frame_number,source_sample_id=new_meta['sample_id'],
                            source_frame_sha256=new_meta['source_frame_sha256'])
                        new_pose['sample_id']=new_meta['sample_id'];new_hand.update(identity)
                        for region in new_hand['rois']:region.update(identity)
                        new_yolo={'inference_status':'OK','model_name':model,'raw_detections':deepcopy(raw)}
                        projected=runtime.process(new_image,new_meta,new_yolo,new_pose,{},new_hand)
                        self.assertEqual(new_yolo['raw_detections'],raw)
                        effective=(projected.get('current_predictions')or{}).get('effective_predictions')or[]
                        if any(item.get('class_name')=='speaker'and item.get('source')=='user'for item in effective):break
                        threading.Event().wait(.005)
                    effective=(projected.get('current_predictions')or{}).get('effective_predictions')or[]
                    self.assertTrue(any(item.get('class_name')=='speaker'and item.get('source')=='user'for item in effective),
                        'Confirmed UUID feedback did not reach subsequent operational output: '+json.dumps({
                            'diagnostic':diagnostic,'bridge':(projected or{}).get('verified_feedback'),
                            'effective_classes_and_sources':[(item.get('class_name'),item.get('source'))for item in effective]}))
                    local=(projected.get('current_predictions')or{}).get('local_predictions')or[]
                    self.assertTrue(any(item.get('class_name')=='bottle'for item in local))
                    self.last_diagnostic['subsequent_user_label_adopted']=True
                    self.assertEqual(result['stats'].get('api_calls',0),0)
                    self.assertIsNone(runtime.engine.provider);self.assertIsNone(runtime.engine._ledger)
                    provider.assert_not_called();ledger.assert_not_called()
                finally:
                    if deferred:recognizer.release.set()
                    runtime.close()
            for pattern in('*.png','*.jpg','*.wav','*.mp4','*.avi','budget*.sqlite3'):
                self.assertFalse(list(Path(temporary).rglob(pattern)),pattern)


if __name__=='__main__':unittest.main()
