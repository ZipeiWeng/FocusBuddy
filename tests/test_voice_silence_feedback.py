"""Bounded silence reminders with mock speech; no audio, network or training."""
from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera.recognition_voice_feedback import conduct_voice_dialogue
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from tests import test_voice_clarification_feedback as clarification_fixtures
from tests import test_voice_interaction_feedback as interaction_fixtures


def sapi_silence():
    return {"status": "timeout", "text": "", "confidence": 0.,
        "diagnostics": {"stage": "recognize", "asr_ms": 3000.}}


def cloud_silence():
    return {"status": "unheard", "capture_status": "no_speech", "text": "", "confidence": None,
        "source": "openai_transcription", "provider_contract": "bounded_openai_audio_v1"}


class VoiceSilenceFeedbackTests(unittest.TestCase):
    setUp = interaction_fixtures.VoiceInteractionFeedbackTests.setUp
    bundle = interaction_fixtures.VoiceInteractionFeedbackTests.bundle
    present = interaction_fixtures.VoiceInteractionFeedbackTests.present
    wait = interaction_fixtures.VoiceInteractionFeedbackTests.wait
    prepare = clarification_fixtures.VoiceClarificationFeedbackTests.prepare

    def test_bilingual_worker_silence_then_yes_asks_one_reminder_and_confirms_only_class(self):
        for language, cloud, silence, yes, reminder in (
                ("en-US", False, sapi_silence(), clarification_fixtures.heard("yes"), "Did you say something?"),
                ("zh-CN", True, cloud_silence(), clarification_fixtures.transcribed("是的", "zh"), "你说话了吗？")):
            with self.subTest(language=language, cloud=cloud):
                bundle = self.bundle()
                before = self.memory.get(bundle["record_id"])
                recognizer = Mock()
                recognizer.ask.side_effect = [silence, yes]
                preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,
                    voice_language=language, voice_backend="openai" if cloud else "local", allow_cloud_audio=cloud,presentation_mode="source_review")
                self.addCleanup(preview.close, self.display)
                self.wait(lambda: self.memory.get(bundle["record_id"])["verification_status"] == "USER_CONFIRMED",
                    lambda: self.present(preview, bundle))
                self.assertEqual(recognizer.ask.call_count, 2)
                repeated_question = recognizer.ask.call_args_list[1].args[0]
                self.assertTrue(repeated_question.startswith(reminder))
                self.assertTrue(repeated_question.endswith(recognizer.ask.call_args_list[0].args[0]))
                saved = self.memory.get(bundle["record_id"])
                self.assertEqual(saved["object_class"], "speaker")
                self.assertFalse(saved["bbox_verified"])
                self.assertEqual(saved["original_evidence"], before["original_evidence"])
                context = saved["corrections"][-1]["confirmation_context"]
                self.assertEqual(context["silence_retry_count"], 1)
                self.assertEqual([turn["answer_status"] for turn in context["dialogue_history"]], ["no_response", "confirmed"])
                self.assertFalse(context["training_authorization"])
                self.assertEqual(self.memory.list_training_samples(), [])
                preview.close(self.display)

    def test_two_silences_stop_after_two_asks_without_database_update(self):
        for cloud, silence in ((False, sapi_silence()), (True, cloud_silence())):
            with self.subTest(cloud=cloud):
                bundle, controller, question = self.prepare(cloud=cloud)
                before = self.memory.get(bundle["record_id"])
                recognizer = Mock()
                recognizer.ask.side_effect = [deepcopy(silence), deepcopy(silence), clarification_fixtures.heard("yes")]
                result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                    timeout_seconds=35 if cloud else 12, context_current=lambda value: True)
                self.assertEqual(recognizer.ask.call_count, 2)
                self.assertEqual(result["status"], "no_response")
                self.assertFalse(result["applied"])
                self.assertEqual(controller.get_question(question["question_id"])["silence_retry_count"], 1)
                self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_silence_which_yes_has_three_turns_with_one_source_question_and_revision(self):
        for language, cloud, silence, which, yes, reminder, relation in (
                ("en-US", False, sapi_silence(), clarification_fixtures.heard("Which one?"),
                 clarification_fixtures.heard("yes"), "Did you say something?", "beside your hand"),
                ("zh-CN", True, cloud_silence(), clarification_fixtures.transcribed("哪个？", "zh"),
                 clarification_fixtures.transcribed("是的", "zh"), "你说话了吗？", "手边")):
            with self.subTest(language=language):
                bundle, controller, question = self.prepare(language, cloud=cloud)
                before = self.memory.get(bundle["record_id"])
                answers = iter([silence, which, yes])
                snapshots, prompts = [], []
                def answer(text, **kwargs):
                    snapshots.append(controller.get_question(question["question_id"]))
                    prompts.append(text)
                    self.assertEqual(self.memory.get(bundle["record_id"]), before)
                    return next(answers)
                recognizer = Mock()
                recognizer.ask.side_effect = answer
                result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                    timeout_seconds=35 if cloud else 12, context_current=lambda value: True)
                self.assertTrue(result["applied"])
                self.assertEqual(recognizer.ask.call_count, 3)
                self.assertTrue(prompts[1].startswith(reminder))
                self.assertTrue(prompts[1].endswith(prompts[0]))
                self.assertIn(relation, prompts[2])
                self.assertTrue(all(value["question_id"] == question["question_id"] for value in snapshots))
                self.assertTrue(all(value["source_identity"] == question["source_identity"] for value in snapshots))
                self.assertTrue(all(value["record_revision"] == question["record_revision"] for value in snapshots))
                saved = self.memory.get(bundle["record_id"])
                self.assertEqual(saved["verification_status"], "USER_CONFIRMED")
                self.assertFalse(saved["bbox_verified"])
                context = saved["corrections"][-1]["confirmation_context"]
                self.assertEqual((context["silence_retry_count"], context["clarification_count"]), (1, 1))
                self.assertEqual([turn["answer_status"] for turn in context["dialogue_history"]],
                    ["no_response", "needs_clarification", "confirmed"])
                if cloud:
                    self.assertIsNone(context["answer_confidence"])

    def test_affirming_only_that_user_spoke_never_confirms_the_object_class(self):
        for language, text in (("en-US", "Yes, I did"), ("zh-CN", "我说了")):
            for cloud in (False, True):
                with self.subTest(language=language, cloud=cloud):
                    bundle, controller, question = self.prepare(language, cloud=cloud)
                    before = self.memory.get(bundle["record_id"])
                    answer = (clarification_fixtures.transcribed(text, "zh" if language == "zh-CN" else "en")
                              if cloud else clarification_fixtures.heard(text))
                    recognizer = Mock()
                    recognizer.ask.side_effect = [cloud_silence() if cloud else sapi_silence(), answer]
                    result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                        timeout_seconds=35 if cloud else 12, context_current=lambda value: True)
                    self.assertEqual(recognizer.ask.call_count, 2)
                    repeated_question = recognizer.ask.call_args_list[1].args[0]
                    self.assertTrue(repeated_question.endswith(question["initial_question_text"]))
                    self.assertFalse(result["applied"])
                    self.assertEqual(result["status"], "unheard")
                    self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_errors_budgets_or_unavailable_asr_never_trigger_a_retry(self):
        responses = [
            {"status": "error", "error_code": "api_unavailable"},
            {"status": "unavailable", "error_code": "daily_budget_limit"},
            {"status": "unavailable", "capture_status": "no_speech", "error_code": "budget_exhausted"},
            {"status": "timeout"}, {"status": "timeout", "diagnostics": {"stage": "asr_init"}},
            {"status":"unheard","capture_status":"capture_error"},
            {**clarification_fixtures.transcribed("yes"),"provider_contract":"invalid_contract"},
            {**clarification_fixtures.heard("yes"),"error_code":"budget_exhausted"},
        ]
        for response in responses:
            with self.subTest(response=response):
                bundle, controller, question = self.prepare(cloud=True)
                before = self.memory.get(bundle["record_id"])
                recognizer = Mock()
                recognizer.ask.side_effect = [response, clarification_fixtures.transcribed("yes")]
                result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                    timeout_seconds=35, context_current=lambda value: True)
                self.assertFalse(result["applied"])
                self.assertEqual(recognizer.ask.call_count, 1)
                self.assertEqual(controller.get_question(question["question_id"])["silence_retry_count"], 0)
                self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_each_repeat_budget_is_one_and_total_never_exceeds_three_turns(self):
        scenarios = (([sapi_silence(), clarification_fixtures.heard("Which one?"), sapi_silence()], "no_response"),
                     ([clarification_fixtures.heard("Which one?"), sapi_silence(),
                       clarification_fixtures.heard("Which one?")], "clarification_limit"))
        for answers, expected in scenarios:
            with self.subTest(expected=expected):
                bundle, controller, question = self.prepare()
                before = self.memory.get(bundle["record_id"])
                recognizer = Mock()
                recognizer.ask.side_effect = [*answers, clarification_fixtures.heard("yes")]
                result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                    timeout_seconds=12, context_current=lambda value: True)
                self.assertEqual(recognizer.ask.call_count, 3)
                self.assertEqual(result["status"], expected)
                self.assertFalse(result["applied"])
                self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_target_changes_after_silence_cancel_before_reminder_listening(self):
        bundle, controller, question = self.prepare()
        before = self.memory.get(bundle["record_id"])
        generation = {"current": question["interaction_context"]["target_generation"]}
        original_retry = controller.prepare_silence_retry
        def retry_and_change_target(*args, **kwargs):
            result = original_retry(*args, **kwargs)
            generation["current"] = "replacement-generation"
            return result
        recognizer = Mock()
        recognizer.ask.side_effect = [sapi_silence(), clarification_fixtures.heard("yes")]
        with patch.object(controller, "prepare_silence_retry", side_effect=retry_and_change_target):
            result = conduct_voice_dialogue(controller, question["question_id"], recognizer, timeout_seconds=12,
                context_current=lambda value: value["interaction_context"]["target_generation"] == generation["current"])
        self.assertFalse(result["applied"])
        self.assertEqual(result["status"], "context_unavailable")
        self.assertEqual(recognizer.ask.call_count, 1)
        self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_silence_and_clarification_do_not_extend_absolute_local_30_or_cloud_120_deadline(self):
        for cloud, cap, initial_timeout in ((False, 30., 15.), (True, 120., 40.)):
            with self.subTest(cloud=cloud):
                clock = clarification_fixtures.Clock()
                bundle, controller, question = self.prepare(cloud=cloud, clock=clock)
                before = self.memory.get(bundle["record_id"])
                start = clock.now
                responses = iter([cloud_silence() if cloud else sapi_silence(),
                    clarification_fixtures.transcribed("Which one?") if cloud else clarification_fixtures.heard("Which one?"),
                    clarification_fixtures.transcribed("yes") if cloud else clarification_fixtures.heard("yes")])
                instants = iter([start+initial_timeout-1, start+2*initial_timeout-2, start+cap+.001])
                requested = []
                def answer(text, timeout_seconds):
                    active = controller.get_question(question["question_id"])
                    self.assertLessEqual(active["deadline_monotonic"], start+cap)
                    self.assertLessEqual(timeout_seconds, active["deadline_monotonic"]-clock.now)
                    requested.append(timeout_seconds)
                    clock.now = next(instants)
                    return next(responses)
                recognizer = Mock()
                recognizer.ask.side_effect = answer
                result = conduct_voice_dialogue(controller, question["question_id"], recognizer,
                    timeout_seconds=40 if cloud else 15, context_current=lambda value: True)
                self.assertEqual(result["status"], "timeout")
                self.assertFalse(result["applied"])
                self.assertEqual(len(requested), 3)
                self.assertLessEqual(controller.get_question(question["question_id"])["conversation_deadline_monotonic"], start+cap)
                self.assertEqual(self.memory.get(bundle["record_id"]), before)


if __name__ == "__main__":
    unittest.main()
