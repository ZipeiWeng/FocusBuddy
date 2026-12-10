"""Bounded unclear-answer reminders, with injected clocks and mock speech."""
from copy import deepcopy
import threading
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_voice_feedback import conduct_voice_dialogue,VoiceFeedbackController
from tests import test_voice_clarification_feedback as fixtures
from tests import test_voice_interaction_feedback as interactions
from tests.test_voice_silence_feedback import sapi_silence,cloud_silence


class VoiceUnclearFeedbackTests(unittest.TestCase):
    setUp=interactions.VoiceInteractionFeedbackTests.setUp
    bundle=interactions.VoiceInteractionFeedbackTests.bundle
    prepare=fixtures.VoiceClarificationFeedbackTests.prepare

    def dialogue(self,answers,*,language="en-US",cloud=False,context=None,wait=None,stop=None):
        clock=fixtures.Clock();bundle,controller,question=self.prepare(language,cloud=cloud,clock=clock)
        before=self.memory.get(bundle["record_id"]);delays=[]
        def advance(seconds):
            delays.append(seconds);clock.now+=seconds
            if wait is not None:wait(controller,question,clock)
        recognizer=Mock();recognizer.ask.side_effect=answers
        result=conduct_voice_dialogue(controller,question["question_id"],recognizer,
            timeout_seconds=35 if cloud else 12,context_current=context or (lambda value:True),
            wait_for=advance,stop_event=stop)
        return result,recognizer,controller,question,bundle,before,delays,clock

    def test_bilingual_unclear_transcript_waits_six_seconds_then_restates_object_and_confirms_class_only(self):
        for language,cloud,unclear,yes,prefix in (
                ("en-US",False,fixtures.heard("the thing over there"),fixtures.heard("yes"),"Sorry? "),
                ("zh-CN",True,fixtures.transcribed("呃，那个什么", "zh"),fixtures.transcribed("是扬声器", "zh"),"你说什么？")):
            with self.subTest(language=language):
                values=self.dialogue([unclear,yes],language=language,cloud=cloud)
                result,recognizer,controller,question,bundle,before,delays,clock=values
                self.assertTrue(result["applied"]);self.assertEqual(recognizer.ask.call_count,2)
                self.assertAlmostEqual(sum(delays),6.0);self.assertTrue(all(0<delay<=.05 for delay in delays))
                self.assertEqual(recognizer.ask.call_args_list[1].args[0],prefix+question["initial_question_text"])
                self.assertLess(len(recognizer.ask.call_args_list[1].args[0]),65)
                saved=self.memory.get(bundle["record_id"]);audit=saved["corrections"][-1]["confirmation_context"]
                self.assertEqual(audit["invalid_answer_retry_count"],1)
                self.assertEqual(audit["unclear_retry_count"],1);self.assertEqual(audit["silence_retry_count"],0)
                self.assertEqual([turn["answer_status"] for turn in audit["dialogue_history"]],["unheard","confirmed"])
                self.assertFalse(saved["bbox_verified"]);self.assertFalse(audit["training_authorization"])
                self.assertEqual(self.memory.list_training_samples(),[])
                self.assertEqual(saved["original_evidence"],before["original_evidence"])

    def test_low_speech_confidence_or_short_recording_gets_one_retry_but_never_confirms_first_answer(self):
        for first in ({**fixtures.heard("yes"),"confidence":.74},
                {"status":"unheard","capture_status":"too_short","reason":"no_uploadable_short_answer"}):
            with self.subTest(first=first):
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue([first,fixtures.heard("garbled reply")])
                self.assertEqual(recognizer.ask.call_count,2);self.assertEqual(result["status"],"unheard")
                self.assertFalse(result["applied"]);self.assertAlmostEqual(sum(delays),6.0)
                self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_silence_and_unclear_share_one_reminder_while_which_one_can_still_clarify(self):
        scenarios=(
            ([fixtures.heard("garbled reply"),sapi_silence()],"no_response",2,6.0),
            ([sapi_silence(),fixtures.heard("garbled reply")],"unheard",2,0.),
            ([fixtures.heard("Which one?"),fixtures.heard("garbled reply"),fixtures.heard("yes")],"confirmed",3,6.0),
            ([fixtures.heard("garbled reply"),fixtures.heard("Which one?"),fixtures.heard("yes")],"confirmed",3,6.0))
        for answers,status,count,delay in scenarios:
            with self.subTest(status=status,count=count,first=answers[0]):
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue(answers)
                self.assertEqual(recognizer.ask.call_count,count);self.assertEqual(result["status"],status)
                self.assertAlmostEqual(sum(delays),delay)
                active=controller.get_question(question["question_id"])
                self.assertEqual(active["invalid_answer_retry_count"],1)
                self.assertLessEqual(active["clarification_count"],1)
                if not result["applied"]:self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_errors_budget_permission_invalid_cloud_and_low_confidence_optout_do_not_reask(self):
        responses=[{"status":"unavailable","reason":"budget_exhausted"},
            {"status":"error","reason":"permission_denied"},
            {"status":"unheard","capture_status":"capture_error"},
            {**fixtures.heard("yes"),"error_code":"quota_exhausted"},
            {**fixtures.transcribed("maybe yes"),"provider_contract":"invalid"},
            *[fixtures.heard(text) for text in ("No, that's not a speaker.","不是那个。",
                "Please don't ask me again.","I'd rather not answer.","I'm not sure about that.",
                "Maybe a speaker.","不想回答这个。","可能不是扬声器。","这个我看不清。")],
            *[fixtures.transcribed(text) for text in ("No, that's not a speaker.","Please skip this one.","I'm not sure.")],
            fixtures.transcribed("不是那个。","zh"),
            *[{**fixtures.heard(text),"confidence":.20} for text in ("skip","cancel","no","不知道","不是")]]
        for response in responses:
            with self.subTest(response=response):
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue([response,fixtures.heard("yes")],cloud=True)
                self.assertEqual(recognizer.ask.call_count,1);self.assertFalse(delays);self.assertFalse(result["applied"])
                self.assertEqual(self.memory.get(bundle["record_id"]),before)
                self.assertEqual(controller.get_question(question["question_id"])["invalid_answer_retry_count"],0)
        for response in (fixtures.heard("No, it's a camera."),fixtures.transcribed("不是，是相机。","zh")):
            with self.subTest(valid_explicit_correction=response):
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue([response],cloud=True)
                self.assertTrue(result["applied"]);self.assertEqual(result["object_class"],"camera")
                self.assertEqual(recognizer.ask.call_count,1);self.assertFalse(delays)

    def test_target_invalidation_or_cancellation_during_wait_prevents_next_mic_turn(self):
        for mode in ("context","revision","cancel"):
            with self.subTest(mode=mode):
                state={"current":True};stop=threading.Event()
                def invalidate(controller,question,clock):
                    if mode=="context":state["current"]=False
                    elif mode=="revision":self.memory.correct(question["record_id"],"camera",reviewer="independent_user")
                    else:stop.set()
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue(
                    [fixtures.heard("garbled reply"),fixtures.heard("yes")],context=lambda q:state["current"],wait=invalidate,stop=stop)
                self.assertEqual(recognizer.ask.call_count,1);self.assertFalse(result["applied"])
                self.assertIn(result["status"],("cancelled","context_unavailable"))
                self.assertLessEqual(sum(delays),.05)
                if mode!="revision":self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_meta_only_yes_never_confirms_after_the_object_question_is_repeated(self):
        for language,text in (("en-US","Yes, I did"),("zh-CN","我说了")):
            with self.subTest(language=language):
                result,recognizer,controller,question,bundle,before,delays,clock=self.dialogue(
                    [fixtures.heard("garbled reply"),fixtures.heard(text)],language=language)
                self.assertEqual(result["status"],"unheard");self.assertFalse(result["applied"])
                self.assertEqual(recognizer.ask.call_count,2)
                self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_unclear_wait_does_not_extend_absolute_conversation_deadline(self):
        clock=fixtures.Clock();bundle,controller,question=self.prepare(clock=clock)
        before=self.memory.get(bundle["record_id"]);responses=iter([fixtures.heard("garbled reply"),fixtures.heard("yes")])
        def ask(text,**kwargs):
            clock.now+=(14.8 if "Sorry?" not in text else 13.)
            return next(responses)
        recognizer=Mock();recognizer.ask.side_effect=ask
        result=conduct_voice_dialogue(controller,question["question_id"],recognizer,timeout_seconds=12,
            context_current=lambda q:True,wait_for=lambda duration:setattr(clock,"now",clock.now+duration))
        self.assertFalse(result["applied"]);self.assertEqual(result["status"],"timeout")
        self.assertLessEqual(controller.get_question(question["question_id"])["conversation_deadline_monotonic"],130.)
        self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_cloud_six_second_retry_has_time_for_a_real_bounded_turn_but_never_exceeds_120_total(self):
        for expired in (False,True):
            with self.subTest(expired=expired):
                clock=fixtures.Clock();bundle,_,_=self.prepare(cloud=True,clock=clock)
                controller=VoiceFeedbackController(self.memory,clock=clock,voice_language="en-US",
                    allow_cloud_transcription=True,question_timeout_seconds=45.,require_interaction=False)
                question=controller.prepare_question(bundle["record_id"],user_selected_record=True)
                before=self.memory.get(bundle["record_id"]);calls=[]
                answers=iter([fixtures.transcribed("garbled words"),fixtures.transcribed("Which one?"),fixtures.transcribed("yes")]
                    if expired else [fixtures.transcribed("garbled words"),fixtures.transcribed("yes")])
                def ask(text,timeout_seconds):
                    calls.append((text,timeout_seconds,clock.now))
                    clock.now+=(30. if len(calls)==1 else 30. if expired and len(calls)==2 else 55. if expired else 30.)
                    return next(answers)
                recognizer=Mock();recognizer.ask.side_effect=ask
                result=conduct_voice_dialogue(controller,question["question_id"],recognizer,timeout_seconds=40.,
                    context_current=lambda q:True,wait_for=lambda amount:setattr(clock,"now",clock.now+amount))
                self.assertEqual(controller.get_question(question["question_id"])["conversation_deadline_monotonic"],220.)
                self.assertEqual(calls[1][2],136.)
                self.assertGreaterEqual(calls[1][1],36.1)
                self.assertTrue(all(call[1]<=40. for call in calls))
                if expired:
                    self.assertFalse(result["applied"]);self.assertEqual(result["status"],"timeout")
                    self.assertEqual(self.memory.get(bundle["record_id"]),before)
                else:self.assertTrue(result["applied"])


if __name__=="__main__":unittest.main()
