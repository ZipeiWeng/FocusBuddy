"""Two-turn grounded clarification with synthetic speech, never real audio/API."""
from copy import deepcopy
import threading
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera.recognition_voice_feedback import (
    LOCAL_COMMAND_PHRASES_BY_LANGUAGE, VoiceFeedbackController, interpret_response,
)
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from tests import test_voice_interaction_feedback as interaction_fixtures


def heard(text):
    return {"status": "recognized", "text": text, "confidence": .99, "source": "local_voice"}


def transcribed(text, code="en"):
    return {"status": "transcribed", "text": text, "confidence": None,
        "source": "openai_transcription", "provider_contract": "bounded_openai_audio_v1",
        "speech_detected": True, "languages": [{"code": code}]}


class Clock:
    def __init__(self): self.now = 100.
    def __call__(self): return self.now


class VoiceClarificationFeedbackTests(unittest.TestCase):
    # Reuse actual interaction-gate/source-card fixture construction, without
    # inheriting or changing its existing tests.
    setUp = interaction_fixtures.VoiceInteractionFeedbackTests.setUp
    bundle = interaction_fixtures.VoiceInteractionFeedbackTests.bundle
    present = interaction_fixtures.VoiceInteractionFeedbackTests.present
    wait = interaction_fixtures.VoiceInteractionFeedbackTests.wait

    def prepare(self, language="en-US", *, cloud=False, clock=None):
        bundle = self.bundle()
        options = {} if clock is None else {"clock": clock}
        controller = VoiceFeedbackController(self.memory, voice_language=language,
            allow_cloud_transcription=cloud, question_timeout_seconds=40 if cloud else 15, **options)
        bindings = LocalVoicePreviewFeedback.interaction_bindings(bundle["refs"], bundle["targets"],
            bundle["assessment"], bundle["current_meta"])
        question = controller.prepare_question(bundle["record_id"], review_context_verified=True,
            reviewed_source_identity=bundle["source_meta"], interaction_context=bindings[bundle["record_id"]])
        return bundle, controller, question

    def test_clarification_is_a_distinct_bilingual_intent_not_an_object_correction(self):
        for response in ("哪个", "哪个？", "哪个啊？", "你指哪个呢？", "你指哪个？",
                         "Which one?", "which one", "Which object?", "What are you referring to?"):
            with self.subTest(response=response):
                self.assertEqual(interpret_response(response, "speaker"), ("needs_clarification", None))

    def test_natural_fillers_and_intent_commas_preserve_literal_bilingual_meaning(self):
        examples = (
            ("Oh yes, it is.", ("confirmed", "speaker")),
            ("Well, yes,it is!", ("confirmed", "speaker")),
            ("Oh, um, which one?", ("needs_clarification", None)),
            ("Uh, which one?", ("needs_clarification", None)),
            ("呃，哪个？", ("needs_clarification", None)),
            ("嗯，呃，你指哪个？", ("needs_clarification", None)),
            ("哦，是的。", ("confirmed", "speaker")),
            ("嗯呃是的", ("confirmed", "speaker")),
            ("Uh, no, it is a circuit board.", ("corrected", "circuit board")),
            ("哦，不是，是电路板。", ("corrected", "circuit board")),
            ("Well, it is a camera.", ("corrected", "camera")),
            ("Oh, no.", ("needs_correction", None)),
            ("嗯，不是。", ("needs_correction", None)),
            ("Oh, no, it is not.", ("needs_correction", None)),
        )
        for text, expected in examples:
            with self.subTest(text=text):
                self.assertEqual(interpret_response(text, "speaker"), expected)

    def test_filler_normalization_never_accepts_third_prefix_hedging_negation_or_multiple_classes(self):
        for text in ("oh um uh yes", "嗯呃啊是的", "ohyes", "wellness yes", "y,e,s",
                     "Oh yes, but it is a camera", "Oh, yes, it is not", "Well, maybe yes", "呃，可能是吧",
                     "Oh, no, it is maybe a speaker", "Oh, it is a speaker but not a camera",
                     "Oh, no, it is a speaker or a camera", "哦，不是，是扬声器或者相机",
                     "嗯，是的，但是不确定", "Oh yes,it is, maybe"):
            with self.subTest(text=text):
                self.assertEqual(interpret_response(text, "speaker"), ("unheard", None))

    def test_real_transcription_fillers_do_not_confirm_clarification_and_raw_audit_is_unchanged(self):
        for language, first_text, second_text, code in (
                ("en-US", "Which one?", "Oh yes, it is.", "en"),
                ("zh-CN", "呃，哪个？", "嗯，是的。", "zh")):
            with self.subTest(language=language):
                bundle, controller, question = self.prepare(language, cloud=True)
                before = self.memory.get(bundle["record_id"])
                first = transcribed(first_text, code)
                first_raw = deepcopy(first)
                outcome = controller.apply_response(question["question_id"], first)
                self.assertEqual(outcome["status"], "needs_clarification")
                self.assertFalse(outcome["applied"])
                self.assertEqual(self.memory.get(bundle["record_id"]), before)
                second = transcribed(second_text, code)
                second_raw = deepcopy(second)
                outcome = controller.apply_response(question["question_id"], second)
                self.assertTrue(outcome["applied"])
                saved = self.memory.get(bundle["record_id"])
                context = saved["corrections"][-1]["confirmation_context"]
                self.assertEqual(context["answer_text"], second_text)
                self.assertEqual([turn["answer_text"] for turn in context["dialogue_history"]], [first_text, second_text])
                self.assertIsNone(context["answer_confidence"])
                self.assertEqual((first, second), (first_raw, second_raw))
                self.assertFalse(saved["bbox_verified"])

    def test_simple_first_question_then_grounded_followup_then_yes_changes_only_class(self):
        cases = (("en-US", "Which one?", "yes", "Is that a speaker by your hand?", "beside your hand"),
                 ("zh-CN", "你指哪个？", "是的", "你手边那个是扬声器吗？", "手边"))
        for language, which, yes, initial, relation in cases:
            with self.subTest(language=language):
                bundle, controller, question = self.prepare(language)
                before = self.memory.get(bundle["record_id"])
                self.assertEqual(question["question_text"], initial)
                outcome = controller.apply_response(question["question_id"], heard(which))
                self.assertEqual(outcome["status"], "needs_clarification")
                self.assertFalse(outcome["applied"])
                followup = outcome["followup_question_text"]
                self.assertIn(relation, followup)
                self.assertNotEqual(followup, initial)
                self.assertEqual(self.memory.get(bundle["record_id"]), before)
                active = controller.get_question(question["question_id"])
                self.assertIn(active["status"], ("pending", "needs_clarification"))
                self.assertEqual(active["question_id"], question["question_id"])
                self.assertEqual(active["source_identity"], question["source_identity"])
                self.assertEqual(active["record_fingerprint"], question["record_fingerprint"])
                result = controller.apply_response(question["question_id"], heard(yes))
                self.assertTrue(result["applied"])
                saved = self.memory.get(bundle["record_id"])
                self.assertEqual(saved["verification_status"], "USER_CONFIRMED")
                self.assertEqual(saved["object_class"], "speaker")
                self.assertFalse(saved["bbox_verified"])
                self.assertEqual(saved["original_evidence"], before["original_evidence"])
                self.assertEqual(len(saved["corrections"]), 1)
                context = saved["corrections"][-1]["confirmation_context"]
                self.assertEqual(context["question_id"], question["question_id"])
                self.assertEqual(context["source_identity"], question["source_identity"])
                self.assertFalse(context["training_authorization"])
                self.assertEqual(self.memory.list_training_samples(), [])

    def test_second_clarification_stops_without_updating_record_or_accepting_late_yes(self):
        bundle, controller, question = self.prepare()
        before = self.memory.get(bundle["record_id"])
        first = controller.apply_response(question["question_id"], heard("Which one?"))
        self.assertEqual(first["status"], "needs_clarification")
        second = controller.apply_response(question["question_id"], heard("Which one?"))
        self.assertEqual(second["status"], "clarification_limit")
        self.assertFalse(second["applied"])
        self.assertFalse(controller.apply_response(question["question_id"], heard("yes"))["applied"])
        self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_mock_worker_automatically_asks_at_most_two_grounded_turns_in_both_languages(self):
        for language, which, answer_text, expected, relation, expected_class in (
                ("en-US", "Which one?", "yes", "Is that a speaker by your hand?", "beside your hand", "speaker"),
                ("zh-CN", "哪个？", "是的", "你手边那个是扬声器吗？", "手边", "speaker"),
                ("en-US", "Which one?", "No, it's a circuit board", "Is that a speaker by your hand?", "beside your hand", "circuit board"),
                ("zh-CN", "你指哪个？", "不是，是电路板", "你手边那个是扬声器吗？", "手边", "circuit board")):
            with self.subTest(language=language, answer_text=answer_text):
                bundle = self.bundle()
                calls, question_ids, source_ids = [], [], []
                recognizer = Mock()
                preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer, voice_language=language,presentation_mode="source_review")
                self.addCleanup(preview.close, self.display)
                def answer(text, **kwargs):
                    self.assertTrue(self.display.shown)
                    question = preview.worker.active_question()
                    self.assertIsNotNone(question)
                    calls.append(text)
                    question_ids.append(question["question_id"])
                    source_ids.append(deepcopy(question["source_identity"]))
                    return heard(which if len(calls) == 1 else answer_text)
                recognizer.ask.side_effect = answer
                self.wait(lambda: self.memory.get(bundle["record_id"])["verification_status"] == "USER_CONFIRMED",
                    lambda: self.present(preview, bundle))
                self.assertEqual(len(calls), 2)
                self.assertEqual(calls[0], expected)
                self.assertIn(relation, calls[1])
                # A short grounded hint may now be in the first live question;
                # the explicit disambiguating response remains a separate turn.
                self.assertFalse(calls[0].startswith(("I mean", "我指")))
                self.assertEqual(question_ids[0], question_ids[1])
                self.assertEqual(source_ids[0], source_ids[1])
                saved = self.memory.get(bundle["record_id"])
                self.assertEqual(saved["object_class"], expected_class)
                self.assertEqual(len(saved["corrections"]), 1)
                self.assertFalse(saved["bbox_verified"])
                preview.close(self.display)

    def test_worker_repeated_which_ends_after_one_followup_without_database_update(self):
        bundle = self.bundle()
        before = self.memory.get(bundle["record_id"])
        recognizer = Mock()
        recognizer.ask.return_value = heard("Which one?")
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer, voice_language="en-US",presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        outcomes = []
        def finished():
            outcomes.extend(preview.poll())
            return any(value.get("status") == "clarification_limit" for value in outcomes)
        self.wait(finished, lambda: self.present(preview, bundle))
        self.assertEqual(recognizer.ask.call_count, 2)
        self.assertTrue(all(value.get("applied") is not True for value in outcomes))
        self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_clarification_extends_once_with_local_30_and_cloud_120_second_absolute_caps(self):
        for cloud, maximum in ((False, 30.), (True, 120.)):
            with self.subTest(cloud=cloud):
                clock = Clock()
                bundle, controller, question = self.prepare(cloud=cloud, clock=clock)
                before = self.memory.get(bundle["record_id"])
                initial_deadline = question["deadline_monotonic"]
                clock.now = initial_deadline-.1
                response = transcribed("Which one?") if cloud else heard("Which one?")
                outcome = controller.apply_response(question["question_id"], response)
                self.assertEqual(outcome["status"], "needs_clarification")
                active = controller.get_question(question["question_id"])
                self.assertGreater(active["deadline_monotonic"], initial_deadline)
                self.assertLessEqual(active["deadline_monotonic"], question["created_monotonic"]+maximum)
                self.assertLessEqual(active["conversation_deadline_monotonic"], question["created_monotonic"]+maximum)
                clock.now = active["deadline_monotonic"]+.001
                late = controller.apply_response(question["question_id"], transcribed("yes") if cloud else heard("yes"))
                self.assertEqual(late["status"], "timeout")
                self.assertFalse(late["applied"])
                self.assertEqual(self.memory.get(bundle["record_id"]), before)
                # The second clarification cannot repeatedly move the deadline.
                clock.now = 200.
                bundle, controller, question = self.prepare(cloud=cloud, clock=clock)
                clock.now = question["deadline_monotonic"]-.1
                controller.apply_response(question["question_id"], response)
                extended = controller.get_question(question["question_id"])["deadline_monotonic"]
                clock.now = extended-.01
                second = controller.apply_response(question["question_id"], response)
                self.assertEqual(second["status"], "clarification_limit")
                self.assertEqual(controller.get_question(question["question_id"])["deadline_monotonic"], extended)

    def test_low_confidence_which_only_gets_neutral_retry_and_never_fabricates_a_clear_answer(self):
        bundle = self.bundle()
        before = self.memory.get(bundle["record_id"])
        recognizer = Mock()
        recognizer.ask.side_effect = [{**heard("Which one?"), "confidence": .74}, heard("maybe")]
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer, voice_language="en-US",presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        outcomes = []
        def finished():
            outcomes.extend(preview.poll())
            return bool(outcomes)
        self.wait(finished, lambda: self.present(preview, bundle))
        self.assertEqual(recognizer.ask.call_count, 2)
        self.assertEqual(recognizer.ask.call_args_list[1].args[0], "What did you say?")
        self.assertNotIn("beside your hand",recognizer.ask.call_args_list[1].args[0])
        self.assertEqual(outcomes[-1]["status"], "unheard")
        self.assertFalse(outcomes[-1]["applied"])
        self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_cloud_mock_worker_audits_both_turns_without_inventing_confidence(self):
        bundle = self.bundle()
        recognizer = Mock()
        recognizer.ask.side_effect = [transcribed("Which one?"), transcribed("yes")]
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,
            voice_language="en-US", voice_backend="openai", allow_cloud_audio=True,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.wait(lambda: self.memory.get(bundle["record_id"])["verification_status"] == "USER_CONFIRMED",
            lambda: self.present(preview, bundle))
        self.assertEqual(recognizer.ask.call_count, 2)
        saved = self.memory.get(bundle["record_id"])
        context = saved["corrections"][-1]["confirmation_context"]
        self.assertIsNone(context["answer_confidence"])
        self.assertEqual(context["answer_source"], "openai_transcription")
        turns = context["dialogue_history"]
        self.assertEqual(len(turns), 2)
        self.assertEqual([turn["answer_status"] for turn in turns], ["needs_clarification", "confirmed"])
        self.assertEqual([turn["answer_text"] for turn in turns], ["Which one?", "yes"])
        self.assertTrue(all(turn["answer_source"] == "openai_transcription" for turn in turns))
        self.assertTrue(all(turn.get("answer_confidence", turn.get("confidence")) is None for turn in turns))
        self.assertFalse(saved["bbox_verified"])
        self.assertEqual(len(saved["corrections"]), 1)
        self.assertEqual(self.memory.list_training_samples(), [])

    def test_local_command_grammar_contains_bilingual_clarification_phrases(self):
        chinese = set(LOCAL_COMMAND_PHRASES_BY_LANGUAGE["zh-CN"])
        english = {value.casefold() for value in LOCAL_COMMAND_PHRASES_BY_LANGUAGE["en-US"]}
        self.assertTrue({"哪个", "哪一个", "你指哪个", "你说哪个"}.issubset(chinese))
        self.assertTrue({"which one", "which object", "which one do you mean"}.issubset(english))

    def test_current_target_changes_after_which_cancels_before_followup_audio(self):
        bundle = self.bundle()
        before = self.memory.get(bundle["record_id"])
        recognizer = Mock()
        recognizer.ask.return_value = heard("Which one?")
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer, voice_language="en-US",presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        clarified, release = threading.Event(), threading.Event()
        original_apply = preview.controller.apply_response
        def apply_and_pause(*args, **kwargs):
            outcome = original_apply(*args, **kwargs)
            if outcome.get("status") == "needs_clarification":
                clarified.set()
                release.wait(1.)
            return outcome
        with patch.object(preview.controller, "apply_response", side_effect=apply_and_pause):
            self.wait(clarified.is_set, lambda: self.present(preview, bundle))
            changed = deepcopy(bundle)
            changed["targets"][0]["generation"] = "replacement-generation"
            self.present(preview, changed)
            release.set()
            outcomes = []
            def finished():
                outcomes.extend(preview.poll())
                return any(value.get("status") not in ("needs_clarification", "pending") for value in outcomes)
            self.wait(finished)
        self.assertEqual(recognizer.ask.call_count, 1)
        self.assertTrue(all(value.get("applied") is not True for value in outcomes))
        self.assertEqual(self.memory.get(bundle["record_id"]), before)

    def test_cloud_clarification_keeps_unknown_asr_confidence_and_one_class_only_confirmation(self):
        bundle, controller, question = self.prepare(cloud=True)
        before = self.memory.get(bundle["record_id"])
        outcome = controller.apply_response(question["question_id"], transcribed("Which one?"))
        self.assertEqual(outcome["status"], "needs_clarification")
        self.assertEqual(self.memory.get(bundle["record_id"]), before)
        result = controller.apply_response(question["question_id"], transcribed("yes"))
        self.assertTrue(result["applied"])
        saved = self.memory.get(bundle["record_id"])
        context = saved["corrections"][-1]["confirmation_context"]
        self.assertIsNone(context["answer_confidence"])
        self.assertEqual(context["answer_source"], "openai_transcription")
        self.assertFalse(saved["bbox_verified"])
        self.assertEqual(self.memory.list_training_samples(), [])
        self.assertFalse(any(path.suffix.lower() in (".wav", ".png", ".jpg", ".avi", ".pt") for path in self.root.rglob("*")))


if __name__ == "__main__":
    unittest.main()
