"""Returned local speech metadata only; no devices, transcripts or labels saved."""
from copy import deepcopy
import json
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_voice_feedback import conduct_voice_dialogue
from data_collection.Camera.camera_live_learning import LiveLearningCollector


class Controller:
    min_speech_confidence=.6
    def __init__(self):
        origin={'session_id':'session','frame_id':10,'sample_id':'sample-10',
            'timestamp_utc':'2026-12-09T22:00:10Z','source_frame_sha256':'a'*64,'bbox_xyxy':[10.,10.,20.,20.]}
        current={**origin,'frame_id':11,'sample_id':'sample-11','timestamp_utc':'2026-12-09T22:00:11Z',
            'source_frame_sha256':'b'*64}
        self.question={'question_id':'question','record_id':'record','record_revision':1,'record_fingerprint':'c'*64,
            'source_identity':origin,'status':'pending','deadline_monotonic':15.,'question_text':'What is that?',
            'question_intent':'object_identity','candidate_class':None,'evidence_source':'local_detection',
            'live_context_verified':True,'current_target_presentation':{'presentation_kind':'live_current_target',
                'current_identity':current,'bbox_xyxy':[11.,10.,21.,20.],'target_id':'old-track','target_generation':'old-generation'},
            'interaction_context':{'trusted':True,'eligible':True,'current_target_reliable':True,
                'subject_source':origin,'current_identity':current,'target_id':'old-track','target_generation':'old-generation'}}
        self.source_valid=True;self.memory=Mock();self.apply_response=Mock()
    def get_question(self,identifier):return deepcopy(self.question)
    def question_source_current(self,identifier):return self.source_valid
    def clock(self):return 0.
    def cancel(self,identifier):
        self.question['status']='cancelled';return {'question_id':identifier,'status':'cancelled','applied':False}


class PostAskSourceAuditTests(unittest.TestCase):
    def run_turn(self,*,answer=None,change=None,start_current=True,stop=False):
        controller=Controller();live=[start_current];stopped=threading.Event()
        response=answer or {'status':'recognized','text':'It is a camera.','confidence':.99,'source':'local_voice'}
        def ask(*args,**kwargs):
            live[0]=False
            if change:change(controller)
            if stop:stopped.set()
            return response
        recognizer=SimpleNamespace(ask=Mock(side_effect=ask))
        result=conduct_voice_dialogue(controller,'question',recognizer,timeout_seconds=15.,
            context_current=lambda question:live[0],stop_event=stopped)
        return result,controller,recognizer

    def test_actual_return_keeps_only_unaccepted_original_source_candidate(self):
        result,controller,recognizer=self.run_turn()
        self.assertEqual(recognizer.ask.call_count,1)
        self.assertEqual(result['status'],'context_unavailable');self.assertFalse(result['applied'])
        candidate=result['source_answer_candidate']
        self.assertEqual(candidate['object_class_candidate'],'camera')
        self.assertEqual(candidate['source_identity']['frame_id'],10)
        self.assertEqual(candidate['record_id'],'record')
        for key in ('accepted','applied','live_reuse_authorized','training_eligible','training_authorization','training_sample_saved'):
            self.assertFalse(candidate[key])
        self.assertNotIn('It is a camera',json.dumps(result))
        self.assertFalse(result['post_ask_asr_outcome']['transcript_saved'])
        controller.memory.correct.assert_not_called();controller.apply_response.assert_not_called()
        # The production collector must reject this at its applied=False guard.
        collector=LiveLearningCollector.__new__(LiveLearningCollector);collector.enabled=True
        collector.record_feedback(result)

    def test_revision_source_or_presentation_failure_retains_no_class_candidate(self):
        for change in (lambda c:setattr(c,'source_valid',False),
                lambda c:c.question.update(record_revision=2),
                lambda c:c.question['current_target_presentation'].update(target_id='replacement'),
                lambda c:c.question['interaction_context'].update(trusted=False)):
            # Changes to the immutable snapshot after ask are never used as the
            # reference for an answer to the old question.
            result,_,_=self.run_turn(change=change)
            self.assertNotIn('source_answer_candidate',result)

    def test_low_confidence_skip_and_cloud_never_become_source_label_candidates(self):
        for answer in ({'status':'recognized','text':'camera','confidence':.03},
                {'status':'recognized','text':'skip','confidence':.99},
                {'status':'recognized','text':'maybe camera','confidence':.99},
                {'status':'transcribed','text':'camera','source':'openai_transcription','confidence':.99}):
            result,controller,_=self.run_turn(answer=answer)
            self.assertNotIn('source_answer_candidate',result)
            controller.apply_response.assert_not_called()

    def test_pre_ask_rejection_and_explicit_stop_do_not_create_post_ask_audit(self):
        result,_,recognizer=self.run_turn(start_current=False)
        recognizer.ask.assert_not_called();self.assertNotIn('post_ask_asr_outcome',result)
        result,_,_=self.run_turn(stop=True)
        self.assertEqual(result['status'],'cancelled');self.assertNotIn('post_ask_asr_outcome',result)


if __name__=='__main__':unittest.main()
