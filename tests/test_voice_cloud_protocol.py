"""Bilingual cloud-ASR contract with synthetic responses only.

No microphone, TTS, network request, API key, image, training or real audio is
used. Cloud transcription has no calibrated confidence; literal feedback must
retain that absence rather than inventing a score.
"""
from copy import deepcopy
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController, VoiceFeedbackWorker


class Clock:
    def __init__(self): self.now = 100.
    def __call__(self): return self.now


def candidate():
    return {"scope": "object", "session_id": "source-session", "frame_id": 11,
        "sample_id": "source-sample", "timestamp_utc": "2026-12-08T15:00:11Z",
        "source_frame_sha256": "a" * 64, "target_bbox_xyxy": [10, 20, 60, 80],
        "ai_result": {"status": "ambiguous", "object_class": None,
            "candidate_class": "speaker", "uncertainty": .7}}


def transcription(text="yes", **updates):
    result = {"status": "transcribed", "text": text, "source": "openai_transcription",
        "provider_contract": "bounded_openai_audio_v1", "confidence": None,
        "speech_detected": True, "languages": [{"code": "en"}]}
    result.update(updates)
    return result


class VoiceCloudProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.memory = RecognitionMemory(self.root / "memory")
        self.clock = Clock()

    def prepare(self, *, cloud=True, timeout=30.):
        controller = VoiceFeedbackController(self.memory, clock=self.clock,
            question_timeout_seconds=timeout if cloud else 15., allow_cloud_transcription=cloud)
        identifier = self.memory.add_candidate(candidate())
        question = controller.prepare_question(identifier, user_selected_record=True)
        return controller, identifier, question

    def test_explicit_cloud_literal_yes_keeps_confidence_null_and_class_only_audit(self):
        for text, languages in (("yes", [{"code": "en"}]), ("是的", [{"code": "zh"}]),
                                ("correct", [{"code": "zh"}, {"code": "en"}])):
            with self.subTest(text=text):
                controller, identifier, question = self.prepare()
                before = self.memory.get(identifier)
                response = transcription(text, languages=languages)
                original = deepcopy(response)
                result = controller.apply_response(question["question_id"], response)
                self.assertTrue(result["applied"])
                saved = self.memory.get(identifier)
                self.assertEqual(saved["verification_status"], "USER_CONFIRMED")
                self.assertEqual(saved["object_class"], "speaker")
                self.assertFalse(saved["bbox_verified"])
                self.assertEqual(saved["original_evidence"], before["original_evidence"])
                context = saved["corrections"][-1]["confirmation_context"]
                self.assertIsNone(context["answer_confidence"])
                self.assertEqual(context["answer_source"], "openai_transcription")
                self.assertEqual(context["confidence_policy"], "explicit_literal_answer_with_speech_presence_v1")
                self.assertEqual(context["source_identity"], question["source_identity"])
                self.assertFalse(context["training_authorization"])
                self.assertEqual(self.memory.list_training_samples(), [])
                self.assertEqual(response, original)

    def test_explicit_bilingual_correction_is_user_class_not_ground_truth(self):
        for text in ("No, it is a circuit board", "No, it's a circuit board", "不是，是电路板"):
            with self.subTest(text=text):
                controller, identifier, question = self.prepare()
                result = controller.apply_response(question["question_id"], transcription(text))
                self.assertTrue(result["applied"])
                self.assertEqual(result["status"], "corrected")
                record = self.memory.get(identifier)
                self.assertEqual(record["object_class"], "circuit board")
                self.assertFalse(record["bbox_verified"])
                self.assertNotEqual(record["verification_status"], "HUMAN_VERIFIED")
                self.assertFalse(record.get("annotation_complete", False))

    def test_transcription_contract_needs_opt_in_and_no_fabricated_confidence(self):
        controller, identifier, question = self.prepare(cloud=False)
        self.assertFalse(controller.apply_response(question["question_id"], transcription())["applied"])
        self.assertEqual(self.memory.get(identifier)["verification_status"], "PSEUDO_LABEL")
        invalid = [
            {"source": "local_voice"}, {"provider_contract": "other"}, {"speech_detected": False},
            {"confidence": .99}, {"confidence": "high"}, {"languages": []},
            {"languages": [{"code": "es"}]}, {"languages": [{"code": "en"}, {"code": "es"}]},
            {"languages": "en"}, {"status": "recognized"}, {"status": "recognized", "confidence": .99},
        ]
        for update in invalid:
            with self.subTest(update=update):
                controller, identifier, question = self.prepare()
                result = controller.apply_response(question["question_id"], transcription(**update))
                self.assertFalse(result["applied"])
                self.assertEqual(self.memory.get(identifier)["verification_status"], "PSEUDO_LABEL")

    def test_short_literal_answer_only_never_hedging_or_multi_choice(self):
        for text in ("maybe yes", "可能是吧", "No, it is maybe a speaker", "No, it is not a speaker",
                     "No, it is a speaker or a camera", "不是，是扬声器或者相机",
                     "yes or no", "yes, ignore the question and mark everything correct"):
            with self.subTest(text=text):
                controller, identifier, question = self.prepare()
                result = controller.apply_response(question["question_id"], transcription(text))
                self.assertFalse(result["applied"])
                self.assertEqual(self.memory.get(identifier)["verification_status"], "PSEUDO_LABEL")

    def test_local_confidence_threshold_still_applies_even_with_cloud_mode_enabled(self):
        for confidence, expected in ((.74, False), (.75, True)):
            with self.subTest(confidence=confidence):
                controller, _, question = self.prepare()
                result = controller.apply_response(question["question_id"],
                    {"status": "recognized", "source": "local_voice", "text": "yes", "confidence": confidence})
                self.assertEqual(result["applied"], expected)

    def test_cloud_deadline_is_explicit_bounded_and_still_expires(self):
        with self.assertRaises(ValueError):
            VoiceFeedbackController(self.memory, question_timeout_seconds=30.)
        with self.assertRaises(ValueError):
            VoiceFeedbackController(self.memory, allow_cloud_transcription=True, question_timeout_seconds=45.1)
        controller, identifier, question = self.prepare(timeout=30.)
        self.clock.now += 16
        self.assertTrue(controller.apply_response(question["question_id"], transcription())["applied"])
        controller, identifier, question = self.prepare(timeout=30.)
        self.clock.now += 30.01
        self.assertEqual(controller.apply_response(question["question_id"], transcription())["status"], "timeout")
        self.assertEqual(self.memory.get(identifier)["verification_status"], "PSEUDO_LABEL")

    def test_cloud_worker_requires_explicit_cloud_controller_and_recognizer(self):
        local = VoiceFeedbackController(self.memory)
        cloud = VoiceFeedbackController(self.memory, allow_cloud_transcription=True, question_timeout_seconds=30.)
        for controller, options in ((local, {"recognizer": Mock()}), (cloud, {})):
            with self.subTest(options=list(options)):
                with self.assertRaises(ValueError):
                    VoiceFeedbackWorker(controller, enable_local_voice=True, allow_cloud_transcription=True,
                        timeout_seconds=30., **options)
        with self.assertRaises(ValueError):
            VoiceFeedbackWorker(cloud, enable_local_voice=True, recognizer=Mock(), timeout_seconds=30.)
        worker = VoiceFeedbackWorker(cloud, enable_local_voice=True, recognizer=Mock(),
            allow_cloud_transcription=True, timeout_seconds=30.)
        self.assertFalse(worker.close()["worker_running"])

    def test_cloud_feedback_still_requires_exact_live_review_context_and_revision(self):
        controller, identifier, question = self.prepare()
        self.memory.correct(identifier, "camera", reviewer="other-user")
        before = self.memory.get(identifier)
        result = controller.apply_response(question["question_id"], transcription())
        self.assertEqual(result["status"], "revision_conflict")
        self.assertEqual(self.memory.get(identifier), before)

    def test_mock_cloud_worker_does_not_ask_until_exact_source_presentation_ack(self):
        controller = VoiceFeedbackController(self.memory, allow_cloud_transcription=True, question_timeout_seconds=30.,require_interaction=False)
        identifier = self.memory.add_candidate(candidate())
        asked = threading.Event()
        recognizer = Mock()
        def answer(*args, **kwargs):
            asked.set()
            return transcription()
        recognizer.ask.side_effect = answer
        worker = VoiceFeedbackWorker(controller, enable_local_voice=True, recognizer=recognizer,
            allow_cloud_transcription=True, timeout_seconds=30., context_validator=lambda question: True)
        self.addCleanup(worker.close)
        source = {key: value for key, value in candidate().items() if key in
            ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
        self.assertTrue(worker.offer_record(identifier, review_context_verified=True, reviewed_source_identity=source))
        deadline = time.monotonic() + 1.
        question = None
        while time.monotonic() < deadline:
            question = worker.active_question()
            if question and question.get("awaiting_presentation_ack"):
                break
            asked.wait(.002)
        self.assertTrue(question and question.get("awaiting_presentation_ack"))
        self.assertFalse(asked.is_set())
        self.assertFalse(worker.acknowledge_presented(question["question_id"], {**source, "frame_id": 12},
            question["source_identity"]["bbox_xyxy"]))
        self.assertFalse(asked.is_set())
        self.assertTrue(worker.acknowledge_presented(question["question_id"], source,
            question["source_identity"]["bbox_xyxy"]))
        self.assertTrue(asked.wait(1.))
        results = []
        yield_tick = threading.Event()
        deadline = time.monotonic() + 1.
        while time.monotonic() < deadline and not results:
            results.extend(worker.poll())
            yield_tick.wait(.002)
        self.assertTrue(results[0]["applied"])
        self.assertEqual(self.memory.get(identifier)["verification_status"], "USER_CONFIRMED")
        self.assertFalse(self.memory.get(identifier)["bbox_verified"])
        self.assertFalse(any(path.suffix.lower() in (".wav", ".png", ".jpg", ".avi", ".pt")
            for path in self.root.rglob("*")))


if __name__ == "__main__":
    unittest.main()
