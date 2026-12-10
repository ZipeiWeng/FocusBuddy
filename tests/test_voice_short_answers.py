"""Natural short answers and live receipts, with temporary SQLite/mock audio."""
from copy import deepcopy
import threading
import unittest
from unittest.mock import Mock

from data_collection.Camera.voice_short_answers import parse_short_answer
from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController, VoiceFeedbackWorker, conduct_voice_dialogue
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from tests import test_voice_interaction_feedback as fixtures


class ShortAnswerParserTests(unittest.TestCase):
    def test_bilingual_explicit_names_and_identity_statements_extract_one_canonical_class(self):
        for text,label in (("camera","camera"),("a water bottle","bottle"),("扬声器","speaker"),
                ("circuit board","circuit board"),("I'm holding a camera.","camera"),
                ("I am using my laptop.","monitor"),("I have a camera in my hand.","camera"),
                ("这是水杯。","cup"),("是扬声器","speaker"),("我拿着相机","camera"),
                ("我在使用手机","cell phone"),("No, it's a camera.","camera"),("不是，是电路板","circuit board")):
            with self.subTest(text=text):
                value=parse_short_answer(text,candidate_class="speaker")
                self.assertEqual(value['object_class'],label);self.assertTrue(value['label_eligible'])
                self.assertFalse(value['bbox_verified']);self.assertFalse(value['annotation_complete'])
                self.assertFalse(value['training_authorization']);self.assertEqual(value['api_calls'],0)

    def test_open_identity_requires_a_noun_and_does_not_confirm_unknown_from_yes(self):
        for text in ('yes','是的','no','typing','吃饭','好吃'):
            with self.subTest(text=text):
                value=parse_short_answer(text,candidate_class=None,question_intent='object_identity')
                self.assertIsNone(value['object_class']);self.assertFalse(value['label_eligible'])
        self.assertEqual(parse_short_answer('camera',question_intent='object_identity')['object_class'],'camera')
        self.assertEqual(parse_short_answer('yes',candidate_class='speaker')['object_class'],'speaker')

    def test_user_can_name_jelly_when_vision_only_proposed_an_unspecified_item(self):
        for text in ("jelly", "It's a jelly.", "Jell-O", "是果冻"):
            with self.subTest(text=text):
                answer = parse_short_answer(text, candidate_class="packaged item", question_intent="object_identity")
                self.assertEqual(answer["object_class"], "jelly")
                self.assertTrue(answer["label_eligible"])
                self.assertFalse(answer["bbox_verified"])
                self.assertFalse(answer["training_authorization"])

    def test_actions_and_casual_comments_are_context_not_object_or_training_labels(self):
        for intent in ('identity_confirmation','object_identity','activity_context'):
            for text in ('typing',"I'm typing on a keyboard",'吃饭','我在吃饭','好吃','delicious'):
                with self.subTest(intent=intent,text=text):
                    value=parse_short_answer(text,candidate_class='speaker',question_intent=intent)
                    self.assertEqual(value['status'],'context_recorded');self.assertIsNone(value['object_class'])
                    self.assertFalse(value['label_eligible']);self.assertTrue(value['context_evidence'])
                    self.assertEqual(value['context_evidence'][0]['reported_text'],text)
        value=parse_short_answer("I'm holding a camera",candidate_class='speaker',question_intent='activity_context')
        self.assertEqual(value['object_class'],'camera');self.assertTrue(value['context_evidence'])

    def test_activity_question_extracts_only_explicit_named_single_objects_not_action_guesses(self):
        examples=(("I'm using a camera",'camera'),("I'm fixing a circuit board",'circuit board'),
            ("I'm taking photos with a camera",'camera'),('我在用手机','cell phone'),
            ('我在修理电路板','circuit board'),('我在焊接电路板','circuit board'),('我正在调试电路板','circuit board'))
        for text,label in examples:
            with self.subTest(text=text):
                value=parse_short_answer(text,candidate_class='speaker',question_intent='activity_context')
                self.assertEqual(value['object_class'],label);self.assertTrue(value['label_eligible'])
                self.assertEqual(value['answer_intent'],'object_identity_with_activity')
                self.assertEqual(value['context_evidence'][0]['reported_text'],text)
                self.assertFalse(value['bbox_verified']);self.assertFalse(value['training_authorization'])
        for text in ("I'm taking photos",'我在拍照','我在焊接','typing','好吃','yes',
                "I'm using a camera and a phone","I'm probably using a camera"):
            with self.subTest(no_guessed_object=text):
                value=parse_short_answer(text,question_intent='activity_context')
                self.assertIsNone(value['object_class']);self.assertFalse(value['label_eligible'])

    def test_uncertain_multiple_negated_and_unrelated_speech_never_becomes_a_class(self):
        for text in ('maybe a camera','I think it is a camera','camera or bottle','手机和水杯',
                "No, that's not a speaker",'不是那个','garbled reply','Yes, I did',
                'This is beautiful','那是个东西','an unrecognized novel item','是可能的相机'):
            with self.subTest(text=text):
                value=parse_short_answer(text,candidate_class='speaker')
                self.assertFalse(value['label_eligible']);self.assertIsNone(value['object_class'])
        self.assertEqual(parse_short_answer('cancel')['status'],'cancelled')
        self.assertEqual(parse_short_answer('which one?')['status'],'needs_clarification')

    def test_parser_is_bounded_and_does_not_upgrade_new_words_or_action_candidates(self):
        for text in (None,'',b'camera','x'*161,'This is $(Start-Process calc)'):
            self.assertFalse(parse_short_answer(text,candidate_class='speaker')['label_eligible'])
        self.assertEqual(parse_short_answer('oscilloscope',candidate_class='oscilloscope')['object_class'],'oscilloscope')
        for text in ('typing','this is typing','yes'):
            self.assertIsNone(parse_short_answer(text,candidate_class='typing')['object_class'])
        with self.assertRaises(ValueError):parse_short_answer('camera',question_intent='guess_activity')


class NaturalFeedbackTests(unittest.TestCase):
    setUp=fixtures.VoiceInteractionFeedbackTests.setUp
    bundle=fixtures.VoiceInteractionFeedbackTests.bundle

    def question(self,*,unknown=False,intent=None):
        bundle=self.bundle(uncertainty=.7)
        context=LocalVoicePreviewFeedback.interaction_bindings(bundle['refs'],bundle['targets'],
            bundle['assessment'],bundle['current_meta'])[bundle['record_id']]
        context['current_target_reliable']=True
        if intent:context['question_intent']=intent
        if intent=='activity_context':context.update(relation='using',strong_use_evidence=True)
        identifier=bundle['record_id']
        if unknown:
            original=self.memory.get(identifier)
            identifier=self.memory.add_candidate({**bundle['origin'],'scope':'object','source':deepcopy(bundle['origin']),
                'target_bbox_xyxy':original['target_bbox_xyxy'],
                'ai_result':{'status':'unknown','object_class':None,'candidate_class':None,'uncertainty':.8}})
        controller=VoiceFeedbackController(self.memory,voice_language='en-US')
        question=controller.prepare_question(identifier,live_context_verified=True,interaction_context=context)
        return bundle,context,controller,question,identifier

    def test_natural_identity_updates_only_source_bound_class_memory_and_keeps_semantics(self):
        for reply,label in (("I'm holding a camera",'camera'),('扬声器','speaker'),('这是水杯','cup')):
            with self.subTest(reply=reply):
                bundle,context,controller,question,identifier=self.question()
                before=self.memory.get(identifier)
                result=controller.apply_response(question['question_id'],reply)
                self.assertTrue(result['applied']);self.assertEqual(result['object_class'],label)
                saved=self.memory.get(identifier)
                self.assertEqual(saved['verification_status'],'USER_CONFIRMED')
                self.assertEqual(saved['original_evidence'],before['original_evidence'])
                proof=saved['corrections'][-1]['confirmation_context']
                self.assertEqual(proof['question_intent'],'object_identity')
                self.assertEqual(proof['answer_semantics']['parser_source'],'local_conservative_literal')
                self.assertFalse(proof['bbox_verified']);self.assertFalse(proof['training_authorization'])
                self.assertEqual(self.memory.list_training_samples(),[])

    def test_activity_and_comment_return_context_without_changing_memory(self):
        for reply in ('typing','吃饭','好吃'):
            bundle,context,controller,question,identifier=self.question(intent='activity_context')
            self.assertEqual(question['question_text'],'What are you doing?')
            self.assertEqual(question['question_intent'],'activity_context')
            before=self.memory.get(identifier);result=controller.apply_response(question['question_id'],reply)
            self.assertEqual(result['status'],'context_recorded');self.assertFalse(result['applied'])
            self.assertIsNone(result['object_class']);self.assertEqual(self.memory.get(identifier),before)
            self.assertEqual(result['source_identity'],question['source_identity'])
            self.assertEqual(self.memory.list_training_samples(),[])

    def test_unknown_current_object_can_be_named_but_yes_never_guesses_its_class(self):
        bundle,context,controller,question,identifier=self.question(unknown=True)
        self.assertEqual(question['question_intent'],'object_identity');self.assertEqual(question['question_text'],'What is that?')
        self.assertIsNone(question['candidate_class']);before=self.memory.get(identifier)
        result=controller.apply_response(question['question_id'],'yes')
        self.assertFalse(result['applied']);self.assertEqual(self.memory.get(identifier),before)
        bundle,context,controller,question,identifier=self.question(unknown=True)
        result=controller.apply_response(question['question_id'],'camera')
        self.assertTrue(result['applied']);self.assertEqual(result['object_class'],'camera')

    def test_explicit_object_in_activity_reply_records_class_and_context_separately(self):
        bundle,context,controller,question,identifier=self.question(intent='activity_context')
        result=controller.apply_response(question['question_id'],"I'm fixing a circuit board")
        self.assertTrue(result['applied']);self.assertEqual(result['object_class'],'circuit board')
        self.assertEqual(result['context_evidence'][0]['kind'],'activity_report')
        proof=self.memory.get(identifier)['corrections'][-1]['confirmation_context']
        self.assertEqual(proof['question_intent'],'activity_context')
        self.assertFalse(proof['bbox_verified']);self.assertFalse(proof['training_authorization'])

    def test_live_unknown_does_not_bypass_interaction_or_origin_provenance(self):
        bundle,context,controller,question,identifier=self.question(unknown=True)
        for field,value in (('eligible',False),('current_target_reliable',False),('target_generation',None),('trusted',False)):
            wrong=deepcopy(context);wrong[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                VoiceFeedbackController(self.memory,require_interaction=False).prepare_question(identifier,
                    live_context_verified=True,interaction_context=wrong)
        wrong=deepcopy(context);wrong['subject_source']['source_frame_sha256']='f'*64
        with self.assertRaises(ValueError):controller.preview_question(identifier,live_context_verified=True,interaction_context=wrong)

    def test_current_display_ack_keeps_original_source_separate_and_rejects_other_target(self):
        bundle,context,controller,question,identifier=self.question();seen=[]
        current=deepcopy(context['current_identity']);current.update(frame_id=current['frame_id']+1,sample_id='new-current',source_frame_sha256='c'*64)
        box=[125.,140.,145.,166.]
        def validate(value):
            seen.append(value)
            return value.get('live_ack_in_progress') is True and value['current_target_presentation']['current_identity']==current
        worker=VoiceFeedbackWorker(controller,recognizer=Mock(),context_validator=validate,voice_language='en-US')
        worker._awaiting_ack=question['question_id'];worker._presentation_event=threading.Event()
        self.assertFalse(worker.acknowledge_presented(question['question_id'],question['source_identity'],question['source_identity']['bbox_xyxy']))
        self.assertFalse(worker.acknowledge_current_target(question['question_id'],current,box,context['target_id'],'replacement'))
        self.assertFalse(worker._presentation_event.is_set())
        self.assertTrue(worker.acknowledge_current_target(question['question_id'],current,box,context['target_id'],context['target_generation']))
        stored=controller.get_question(question['question_id'])
        self.assertEqual(stored['source_identity'],question['source_identity'])
        self.assertEqual(stored['current_target_presentation']['current_identity'],current)
        self.assertNotIn('source_card_visible',stored['interaction_context'])
        self.assertNotIn('live_ack_in_progress',stored)
        self.assertTrue(worker._presentation_event.is_set());self.assertTrue(seen)
        worker.close()

    def test_source_revision_change_prevents_context_or_identity_adoption_before_microphone(self):
        bundle,context,controller,question,identifier=self.question()
        self.memory.correct(identifier,'camera',reviewer='another_explicit_user')
        recognizer=Mock()
        result=conduct_voice_dialogue(controller,question['question_id'],recognizer,timeout_seconds=12,
                                      context_current=lambda value:True)
        self.assertEqual(result['status'],'context_unavailable');recognizer.ask.assert_not_called()


if __name__=='__main__':unittest.main()
