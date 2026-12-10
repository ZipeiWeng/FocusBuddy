"""Synthetic frames/answers only: no camera, models, microphone or network."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import threading

import numpy as np

from data_collection.Camera.camera_learning_feedback import (
    LearningFeedbackBroker, _explicit_yes, conduct_training_review_dialogue)
from data_collection.Camera.verification_box_audit import audit_box_review
from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController, VoiceFeedbackWorker
from data_collection.Camera.recognition_memory import RecognitionMemory


class LearningFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory(); self.root = Path(self.temp.name)
        self.frame = np.zeros((60, 100, 3), np.uint8)
        self.meta = dict(session_id="synthetic", frame_id=1, sample_id="sample-1",
            timestamp_utc="2026-12-09T10:00:00Z",
            source_frame_sha256=hashlib.sha256(self.frame.tobytes()).hexdigest())
        self.proposals = [dict(class_name="cell phone", bbox_xyxy=[10., 12., 25., 40.])]
        self.brokers = []

    def tearDown(self):
        for broker in self.brokers: broker.close()
        self.temp.cleanup()

    def broker(self, **kwargs):
        broker = LearningFeedbackBroker(self.root / "reviews", **kwargs)
        self.brokers.append(broker); return broker

    def legacy_broker(self, **kwargs):
        # Only the existing historical whole-image UI tests opt into it.
        args = deepcopy(kwargs.pop("args", None)) or SimpleNamespace()
        args.legacy_whole_image_review = True
        return self.broker(args=args, **kwargs)

    def question(self, broker, proposals=None):
        stage = broker.stage_frame(self.frame, self.meta, proposals or self.proposals)
        question = broker.create_training_question(stage, language="zh-CN")
        self.assertIsNotNone(question)
        return question

    @staticmethod
    def yes(text="yes"):
        return dict(status="recognized", confidence=.99, text=text, source="text")

    def presented(self, broker, question):
        return broker.acknowledge_training_presentation(question["question_id"],
            question["source_identity"], question["annotation_digest"])

    def assert_no_training_pixels_or_labels(self):
        # Explicit presentation now persists metadata only, before audio.
        directory = self.root / "reviews"
        self.assertEqual(list(directory.glob("voice_training_*")), [])
        self.assertEqual(list(directory.rglob("*.png")), [])
        self.assertEqual(list(directory.rglob("independent_ground_truth.json")), [])

    def test_no_image_consent_means_no_disk_even_after_staging(self):
        broker = self.broker()
        stage = broker.stage_frame(self.frame, self.meta, self.proposals)
        self.assertIsNone(broker.create_training_question(stage))
        self.assertFalse((self.root / "reviews").exists())

    def test_default_direct_and_scheduled_questions_are_short_complete_english(self):
        broker = self.broker(allow_training_images=True)
        stage = broker.stage_frame(self.frame, self.meta, self.proposals)
        question = broker.create_training_question(stage)
        self.assertEqual(question["language"], "en-US")
        self.assertEqual(question["question_text"], "Are all labels and boxes correct, with nothing missing?")
        self.assertLessEqual(len(question["question_text"].split()), 12)
        self.assertEqual(question["scope"], "whole_training_image")
        scheduled = self.broker(allow_training_images=True,
            round_context={"round_id": "synthetic-default-language"},
            args=SimpleNamespace(local_voice_feedback=True, no_preview=False, legacy_whole_image_review=True),
            runtime=SimpleNamespace(voice_feedback=SimpleNamespace(worker=object())))
        scheduled.stage_frame(self.frame, self.meta, self.proposals)
        offer = scheduled.offer_round_review()
        self.assertTrue(offer["offered"])
        card = scheduled._questions[offer["question_id"]]
        self.assertEqual(card["language"], "en-US")
        self.assertEqual(card["question_text"], question["question_text"])
        self.assertTrue(card["historical_source"])
        self.assertEqual(scheduled.export_ready_reviews(), [])
        self.assertFalse((self.root / "reviews").exists())

    def test_class_yes_is_not_a_whole_frame_confirmation(self):
        broker = self.broker(allow_training_images=True)
        question = self.question(broker)
        result = broker.submit_training_response(question["question_id"], self.yes())
        self.assertFalse(result["applied"])
        self.assertFalse((self.root / "reviews").exists())

    def test_wrong_source_or_annotation_digest_cannot_release_confirmation(self):
        broker = self.broker(allow_training_images=True); question = self.question(broker)
        self.assertFalse(broker.acknowledge_training_presentation(question["question_id"],
            {**question["source_identity"], "frame_id": 2}, question["annotation_digest"]))
        self.assertFalse(broker.acknowledge_training_presentation(question["question_id"],
            question["source_identity"], "wrong"))

    def test_explicit_approved_source_passes_real_training_export_audit(self):
        broker = self.broker(allow_training_images=True); question = self.question(broker)
        self.assertTrue(self.presented(broker, question))
        result = broker.submit_training_response(question["question_id"], self.yes("都对"))
        self.assertTrue(result["applied"]); self.assertFalse(result["training_started"])
        audit = audit_box_review(result["review_directory"])
        self.assertEqual(audit["summary"]["training_export_eligible_frames"], 1)
        value = json.loads((Path(result["review_directory"]) / "independent_ground_truth.json").read_text(encoding="utf-8"))
        self.assertFalse(value["eligible_for_independent_test_evaluation"])
        self.assertFalse(value["human_confirmation"]["class_only_confirmation"])
        self.assertEqual(value["sources"][0]["source_frame_sha256"], self.meta["source_frame_sha256"])
        self.assertEqual(broker.export_ready_reviews(), [result["review_directory"]])
        # An old confirmation cannot create another training sample.
        self.assertFalse(broker.submit_training_response(question["question_id"], self.yes())["applied"])

    def test_uncertainty_and_unlocalized_objects_never_promote(self):
        for pending in ([dict(class_name="unknown", bbox_xyxy=[1, 2, 3, 4])],
                        [dict(class_name="other", bbox_xyxy=[1, 2, 3, 4])],
                        [dict(class_name="speaker", bbox_xyxy=None)],
                        [dict(class_name="bottle", bbox_xyxy=[1, 2, 5, 8], visibility="occluded")]):
            broker = self.broker(allow_training_images=True)
            stage = broker.stage_frame(self.frame, self.meta, pending)
            self.assertIsNone(broker.create_training_question(stage))
        self.assertFalse((self.root / "reviews").exists())

    def test_no_uncertain_or_corrective_response_is_accepted(self):
        for text in ("maybe", "no", "yes but one is missing", "是手机", "可能对", "which one?"):
            broker = self.broker(allow_training_images=True); question = self.question(broker)
            self.presented(broker, question)
            self.assertFalse(broker.submit_training_response(question["question_id"], self.yes(text))["applied"])
        self.assert_no_training_pixels_or_labels()

    def test_source_bytes_checked_and_eviction_invalidates_old_question(self):
        broker = self.broker(allow_training_images=True)
        with self.assertRaises(ValueError):
            broker.stage_frame(np.ones_like(self.frame), self.meta, self.proposals)
        question = self.question(broker); self.presented(broker, question)
        for i in range(65):
            broker.stage_frame(self.frame, {**self.meta, "frame_id": i+10, "sample_id": str(i)}, self.proposals)
        self.assertEqual(broker.submit_training_response(question["question_id"], self.yes())["status"], "source_changed")
        self.assert_no_training_pixels_or_labels()

    def test_annotations_cannot_change_after_question(self):
        broker = self.broker(allow_training_images=True); question = self.question(broker)
        self.presented(broker, question)
        broker._stage(question["stage_id"])["annotations"][0]["class_name"] = "bottle"
        self.assertFalse(broker.submit_training_response(question["question_id"], self.yes())["applied"])

    def test_cloud_audio_requires_optin_and_bounded_provider_contract(self):
        answer = dict(status="transcribed", confidence=None, speech_detected=True,
            source="openai_transcription", provider_contract="bounded_openai_audio_v1",
            languages=[dict(code="en")], text="yes")
        self.assertFalse(_explicit_yes(answer))
        self.assertTrue(_explicit_yes(answer, allow_cloud=True))
        self.assertFalse(_explicit_yes({**answer, "speech_detected": False}, allow_cloud=True))
        self.assertFalse(_explicit_yes({**answer, "provider_contract": "other"}, allow_cloud=True))

    def test_class_feedback_updates_only_its_old_source_not_current_frame(self):
        record = dict(source=self.meta, source_bbox_xyxy=[10., 12., 25., 40.],
            object_class="camera", revision=2)
        runtime = SimpleNamespace(discovery_memory_store=SimpleNamespace(get=lambda identifier: record))
        broker = self.broker(runtime=runtime, allow_training_images=True)
        old = broker.stage_frame(self.frame, self.meta, self.proposals)
        new = broker.stage_frame(self.frame, {**self.meta, "frame_id": 2, "sample_id": "new"}, self.proposals)
        broker._class_feedback(dict(record_id="a", applied=True, record_revision=2))
        self.assertEqual(broker._stage(old)["annotations"][0]["class_name"], "camera")
        self.assertEqual(broker._stage(new)["annotations"][0]["class_name"], "cell phone")
        self.assertEqual(broker.export_ready_reviews(), [])
        self.assertFalse((self.root / "reviews").exists())

    def test_audio_lease_does_not_interrupt_or_overlap_object_questions(self):
        controller = VoiceFeedbackController(Mock(), voice_language="zh-CN")
        worker = VoiceFeedbackWorker(controller, enable_local_voice=False, recognizer=Mock(), voice_language="zh-CN")
        token = worker.acquire_audio_lease()
        self.assertIsNotNone(token); self.assertIsNone(worker.acquire_audio_lease())
        self.assertFalse(worker.release_audio_lease("wrong"))
        self.assertTrue(worker.release_audio_lease(token))
        worker._pending.add("a")
        self.assertIsNone(worker.acquire_audio_lease())
        worker._pending.clear(); worker.close()

    def test_queue_rejection_releases_audio_lease(self):
        from unittest.mock import patch
        controller = VoiceFeedbackController(Mock(), voice_language="zh-CN")
        worker = VoiceFeedbackWorker(controller, enable_local_voice=False, recognizer=Mock(), voice_language="zh-CN")
        runtime = SimpleNamespace(voice_feedback=SimpleNamespace(worker=worker))
        broker = self.legacy_broker(runtime=runtime, allow_training_images=True)
        question = self.question(broker); broker._active = question
        cv2 = Mock()
        broker._submit = Mock(return_value=False)
        with patch("data_collection.Camera.verification_comparison._chinese_action_prompt_block",
                   return_value=(np.zeros((20, 100, 3), np.uint8), {})):
            self.assertTrue(broker.present(cv2))
        self.assertFalse(broker.pending_status()["audio_reserved"])
        token = worker.acquire_audio_lease()
        self.assertIsNotNone(token); worker.release_audio_lease(token); worker.close()

    def test_pending_status_includes_existing_object_voice_question(self):
        controller = VoiceFeedbackController(Mock(), voice_language="zh-CN")
        worker = VoiceFeedbackWorker(controller, enable_local_voice=False, recognizer=Mock(), voice_language="zh-CN")
        broker = self.broker(runtime=SimpleNamespace(voice_feedback=SimpleNamespace(worker=worker)))
        worker._pending.add("class-question")
        self.assertTrue(broker.pending_status()["question_pending"])
        self.assertEqual(broker.pending_status()["object_voice_pending_questions"], 1)
        self.assertFalse(broker.wait_for_idle(timeout=0)["quiescent"])
        worker._pending.clear()
        self.assertTrue(broker.wait_for_idle(timeout=0)["quiescent"])
        worker.close()

    def test_displayed_training_source_is_pinned_but_buffer_is_still_bounded(self):
        broker = self.broker(allow_training_images=True)
        question = self.question(broker); broker._active = question
        self.presented(broker, question)
        for i in range(70):
            broker.stage_frame(self.frame, {**self.meta, "frame_id": i+10, "sample_id": str(i)}, self.proposals)
        self.assertTrue(broker._question_current(question["question_id"]))
        self.assertLessEqual(len(broker._frames), 64)

    def test_repeated_old_ai_proposal_cannot_undo_user_correction(self):
        record = dict(source=self.meta, source_bbox_xyxy=[10., 12., 25., 40.],
            object_class="camera", revision=2)
        runtime = SimpleNamespace(discovery_memory_store=SimpleNamespace(get=lambda identifier: record))
        broker = self.legacy_broker(runtime=runtime, allow_training_images=True)
        proposal = dict(origin_source=self.meta, source_bbox_xyxy=[10., 12., 25., 40.],
            object_class="bottle", visibility="visible", uncertainty=.5)
        verification = dict(ai_scene_discovery=dict(source_proposals=[proposal]))
        output = dict(raw_detections=self.proposals)
        broker.observe(self.frame, self.meta, output, verification=verification)
        broker._class_feedback(dict(record_id="a", applied=True, record_revision=2))
        broker.observe(self.frame, self.meta, output, verification=verification)
        self.assertEqual([obj["class_name"] for obj in next(iter(broker._frames.values()))["annotations"]], ["camera"])
        self.assertTrue(broker._active is not None)
        self.assertEqual(broker.export_ready_reviews(), [])

    def round_broker(self, *, consent=True, voice=True, memory=None, **kwargs):
        # A voice worker is configured, but these tests never call its audio
        # methods. Presentation acknowledgements are explicit synthetic input.
        runtime = SimpleNamespace(voice_feedback=SimpleNamespace(worker=object()),
            discovery_memory_store=memory)
        return self.legacy_broker(runtime=runtime, round_context={"round_id": "synthetic-round-1"},
            args=SimpleNamespace(local_voice_feedback=voice, voice_language="zh-CN", no_preview=False),
            allow_training_images=consent, **kwargs)

    def test_explicit_round_review_works_without_live_target_and_keeps_exact_source(self):
        broker = self.round_broker()
        raw_log = self.root / "historical_observations.csv"
        raw_log.write_bytes(b"synthetic,unchanged,raw-history\n")
        original_log = raw_log.read_bytes()
        stage = broker.stage_frame(self.frame, self.meta, self.proposals)
        before = deepcopy(broker._stage(stage)["annotations"])
        outcome = broker.offer_round_review()
        self.assertTrue(outcome["offered"])
        self.assertFalse(outcome["training_started"])
        self.assertTrue(outcome["historical_source"])
        self.assertEqual(outcome["source_identity"], self.meta)
        self.assertEqual(outcome["scope"], "whole_training_image")
        question = broker._questions[outcome["question_id"]]
        self.assertEqual(question["review_origin"], "scheduled_experiment_round_boundary")
        self.assertEqual(question["status"], "awaiting_presentation")
        self.assertEqual(question["question_text"], "名称和框都对，也没遗漏吗？")
        self.assertFalse((self.root / "reviews").exists())
        self.assertEqual(broker._stage(stage)["annotations"], before)
        self.assertEqual(broker._stage(stage)["source_identity"], self.meta)
        self.assertTrue(np.array_equal(broker._stage(stage)["image"], self.frame))
        self.assertEqual(broker.offer_round_review()["status"], "already_offered")
        self.assertEqual(len(broker._questions), 1)
        # Scheduling or a prior object-only "yes" cannot confirm the image.
        self.assertFalse(broker.submit_training_response(question["question_id"], self.yes())["applied"])
        self.assertTrue(self.presented(broker, question))
        self.assertFalse(broker.submit_training_response(question["question_id"], self.yes("是手机"))["applied"])
        self.assertEqual(broker.export_ready_reviews(), [])
        self.assertEqual(raw_log.read_bytes(), original_log)

    def test_round_review_needs_both_consents_and_explicit_experiment_scope(self):
        for options, reason in (({"consent": False}, "training_image_consent_missing"),
                                ({"voice": False}, "explicit_voice_configuration_required")):
            broker = self.round_broker(**options)
            broker.stage_frame(self.frame, self.meta, self.proposals)
            result = broker.offer_round_review()
            self.assertFalse(result["offered"]); self.assertEqual(result["reason"], reason)
            self.assertEqual(broker._questions, {})
        ordinary = self.legacy_broker(allow_training_images=True)
        ordinary.stage_frame(self.frame, self.meta, self.proposals)
        self.assertEqual(ordinary.offer_round_review()["reason"], "experiment_round_required")
        broker = self.round_broker(); broker.args.no_preview = True
        broker.stage_frame(self.frame, self.meta, self.proposals)
        self.assertEqual(broker.offer_round_review()["reason"], "source_preview_required")
        self.assertFalse((self.root / "reviews").exists())

    def test_round_review_selects_oldest_qualifying_source_not_outcome_or_confidence(self):
        broker = self.round_broker()
        unresolved = [dict(class_name="unknown", bbox_xyxy=[1, 2, 5, 8])]
        first = broker.stage_frame(self.frame, self.meta, unresolved)
        second_meta = {**self.meta, "frame_id": 2, "sample_id": "earlier-eligible"}
        second = broker.stage_frame(self.frame, second_meta,
            [dict(class_name="cell phone", confidence=.01, bbox_xyxy=[10, 12, 25, 40])])
        broker.stage_frame(self.frame, {**self.meta, "frame_id": 3, "sample_id": "later-high-confidence"},
            [dict(class_name="bottle", confidence=.99, bbox_xyxy=[30, 12, 40, 40])])
        first_annotations = deepcopy(broker._stage(first)["annotations"])
        result = broker.offer_round_review()
        self.assertEqual(result["source_identity"], second_meta)
        self.assertEqual(result["candidates_considered"], 2)
        self.assertEqual(result["pending_sources"][0]["reason"], "unresolved_or_unlocalized_proposals")
        self.assertEqual(broker._active["stage_id"], second)
        self.assertEqual(broker._stage(first)["annotations"], first_annotations)

    def test_pending_round_card_does_not_ask_after_its_source_revision_changes(self):
        broker = self.round_broker()
        stage = broker.stage_frame(self.frame, self.meta, self.proposals)
        offer = broker.offer_round_review()
        broker._stage(stage)["revision"] += 1
        cv2 = Mock()
        self.assertFalse(broker.present(cv2))
        cv2.imshow.assert_not_called()
        self.assertEqual(broker._questions[offer["question_id"]]["status"], "source_changed")
        self.assertFalse((self.root / "reviews").exists())

    def test_no_eligible_source_returns_pending_without_dropping_unknown_or_overlaps(self):
        broker = self.round_broker()
        unknown = broker.stage_frame(self.frame, self.meta,
            [dict(class_name="unknown", bbox_xyxy=[1, 2, 5, 8])])
        overlap = broker.stage_frame(self.frame, {**self.meta, "frame_id": 2, "sample_id": "overlap"},
            [dict(class_name="bottle", bbox_xyxy=[1, 2, 50, 55]),
             dict(class_name="bottle", bbox_xyxy=[4, 5, 12, 13])])
        before = {stage: deepcopy(broker._stage(stage)["annotations"]) for stage in (unknown, overlap)}
        result = broker.offer_round_review()
        self.assertFalse(result["offered"]); self.assertEqual(result["status"], "pending")
        self.assertEqual(result["reason"], "no_eligible_retained_source")
        self.assertEqual({item["reason"] for item in result["pending_sources"]},
            {"unresolved_or_unlocalized_proposals", "overlapping_proposals_need_box_review"})
        self.assertEqual(broker._questions, {})
        for stage, annotations in before.items(): self.assertEqual(broker._stage(stage)["annotations"], annotations)
        empty = self.round_broker()
        self.assertEqual(empty.offer_round_review()["reason"], "no_retained_source")
        self.assertFalse((self.root / "reviews").exists())

    def test_whole_image_confirmation_imports_audited_memory_in_background(self):
        memory = RecognitionMemory(self.root / "memory", user_id="synthetic")
        caller_thread = threading.get_ident(); import_threads = []
        original_import = memory.import_box_review
        def checked_import(directory):
            import_threads.append(threading.get_ident())
            return original_import(directory)
        memory.import_box_review = checked_import
        broker = self.round_broker(memory=memory)
        broker.stage_frame(self.frame, self.meta, self.proposals)
        offer = broker.offer_round_review(); question = broker._questions[offer["question_id"]]
        self.assertEqual(memory.list_records(), [])
        self.assertTrue(self.presented(broker, question))
        outcome = broker.submit_training_response(question["question_id"], self.yes())
        self.assertEqual(outcome["memory_import_status"], "queued")
        self.assertFalse(outcome["memory_persisted"])
        self.assertTrue(broker.wait_for_idle(timeout=5)["quiescent"])
        self.assertEqual(len(import_threads), 1); self.assertNotEqual(import_threads[0], caller_thread)
        records = memory.list_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source_frame_sha256"], self.meta["source_frame_sha256"])
        self.assertTrue(records[0]["bbox_verified"]); self.assertTrue(records[0]["annotation_complete"])
        self.assertEqual(records[0]["track_identity_source"], "review_box_not_live_physical_track")
        receipt = json.loads((Path(outcome["review_directory"]) / "recognition_memory_import.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "imported"); self.assertTrue(receipt["memory_persisted"])
        self.assertFalse(receipt["training_started"]); self.assertFalse(receipt["model_weights_modified"])
        audit = audit_box_review(outcome["review_directory"])
        self.assertEqual(audit["summary"]["training_export_eligible_frames"], 1)

    def test_memory_import_failure_is_not_claimed_and_preserves_human_review(self):
        def failed_import(directory): raise OSError("synthetic persistence failure")
        broker = self.round_broker(memory=SimpleNamespace(import_box_review=failed_import))
        broker.stage_frame(self.frame, self.meta, self.proposals)
        offer = broker.offer_round_review(); question = broker._questions[offer["question_id"]]
        self.presented(broker, question)
        result = broker.submit_training_response(question["question_id"], self.yes())
        review_path = Path(result["review_directory"]) / "independent_ground_truth.json"
        original = review_path.read_bytes()
        self.assertTrue(broker.wait_for_idle(timeout=5)["quiescent"])
        receipt = json.loads((review_path.parent / "recognition_memory_import.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "failed"); self.assertEqual(receipt["error_code"], "OSError")
        self.assertFalse(receipt["memory_persisted"])
        self.assertEqual(review_path.read_bytes(), original)
        self.assertEqual(broker.export_ready_reviews(), [result["review_directory"]])
        events = broker.drain_events()
        self.assertTrue(any(event["event_type"] == "training_review_memory_import_failed" for event in events))
        self.assertFalse(any(event["event_type"] == "training_review_memory_import_imported" for event in events))

    def test_rejected_import_queue_does_not_pretend_memory_was_saved(self):
        importer = Mock()
        broker = self.round_broker(memory=SimpleNamespace(import_box_review=importer))
        broker.stage_frame(self.frame, self.meta, self.proposals)
        offer = broker.offer_round_review(); question = broker._questions[offer["question_id"]]
        self.presented(broker, question); broker._submit = Mock(return_value=False)
        result = broker.submit_training_response(question["question_id"], self.yes())
        self.assertTrue(result["applied"]); self.assertEqual(result["memory_import_status"], "queue_rejected")
        self.assertFalse(result["memory_persisted"]); importer.assert_not_called()
        self.assertFalse((Path(result["review_directory"]) / "recognition_memory_import.json").exists())

    def test_training_worker_keeps_failed_attempts_then_applies_explicit_whole_image_answer(self):
        broker = self.round_broker()
        question = self.question(broker); self.presented(broker, question)
        no_speech = dict(status="unheard", capture_status="no_speech", confidence=None,
            capture_quality={"stop_reason": "start_wait"}, network_request_attempted=False)
        worker = SimpleNamespace(timeout=35., release_audio_lease=Mock(),
            recognizer=SimpleNamespace(ask=Mock(side_effect=[no_speech, self.yes("标记都对")])))
        broker._voice_token = "synthetic-lease"
        with patch("data_collection.Camera.recognition_voice_feedback.prepare_question_audio", return_value={"status": "ready"}):
            broker._ask_training(question, worker, "synthetic-lease")
        worker.release_audio_lease.assert_called_once_with("synthetic-lease")
        self.assertIsNone(broker._voice_token)
        self.assertEqual(len(broker.export_ready_reviews()), 1)
        value = json.loads((Path(broker.export_ready_reviews()[0]) / "independent_ground_truth.json").read_text(encoding="utf-8"))
        dialogue = value["human_confirmation"]["voice_dialogue"]
        self.assertEqual(dialogue["retry_count"], 1)
        self.assertEqual(dialogue["attempts"][0]["response"], no_speech)
        self.assertEqual(dialogue["attempts"][1]["response"]["text"], "标记都对")
        self.assertFalse(value["human_confirmation"]["training_started"])

    def test_training_worker_does_not_accept_bare_yes_to_silence_reminder(self):
        broker = self.round_broker()
        question = self.question(broker); self.presented(broker, question)
        worker = SimpleNamespace(timeout=35., release_audio_lease=Mock(), recognizer=SimpleNamespace(
            ask=Mock(side_effect=[dict(status="unheard", capture_status="no_speech"), self.yes()])))
        with patch("data_collection.Camera.recognition_voice_feedback.prepare_question_audio", return_value={"status": "ready"}):
            broker._ask_training(question, worker, "synthetic-lease")
        self.assertEqual(broker.export_ready_reviews(), [])
        self.assertEqual(broker._questions[question["question_id"]]["status"], "not_confirmed")
        self.assert_no_training_pixels_or_labels()

    def test_presentation_metadata_is_immutable_and_cannot_masquerade_as_human_labels(self):
        broker = self.round_broker()
        question = self.question(broker)
        self.assertTrue(self.presented(broker, question))
        current = broker._questions[question["question_id"]]
        path = Path(current["presentation_receipt_path"])
        raw = path.read_bytes(); receipt = json.loads(raw)
        self.assertEqual(hashlib.sha256(raw).hexdigest(), current["presentation_receipt_sha256"])
        self.assertEqual(receipt["schema_version"], "training_review_presentation_v1")
        self.assertEqual(receipt["source_identity"], self.meta)
        self.assertEqual(receipt["annotation_digest"], question["annotation_digest"])
        self.assertEqual(receipt["annotations"], broker._stage(question["stage_id"])["annotations"])
        self.assertTrue(receipt["presentation_acknowledged"])
        for field in ("pixel_data_saved", "human_answer_received", "is_ground_truth", "training_export_eligible", "training_started"):
            self.assertFalse(receipt[field])
        self.assert_no_training_pixels_or_labels()
        broker._stage(question["stage_id"])["annotations"][0]["class_name"] = "camera"
        self.assertFalse(self.presented(broker, question))
        self.assertEqual(path.read_bytes(), raw)
        with self.assertRaises(FileExistsError):
            broker._save_presentation_receipt(broker._stage(question["stage_id"]), question, "2026-12-09T10:00:01Z")
        self.assertEqual(path.read_bytes(), raw)

    def test_no_receipt_or_audio_when_training_image_consent_is_revoked(self):
        broker = self.round_broker(); question = self.question(broker)
        broker.allow_training_images = False
        self.assertFalse(self.presented(broker, question))
        self.assertFalse((self.root / "reviews").exists())

    def test_receipt_failure_blocks_audio_and_releases_reserved_lease(self):
        worker = SimpleNamespace(acquire_audio_lease=Mock(return_value="synthetic-lease"),
            release_audio_lease=Mock(), recognizer=Mock(), timeout=35.)
        broker = self.legacy_broker(runtime=SimpleNamespace(voice_feedback=SimpleNamespace(worker=worker)), allow_training_images=True)
        question = self.question(broker); broker._active = question; broker._submit = Mock()
        cv2 = Mock()
        with patch.object(broker, "_save_presentation_receipt", side_effect=OSError("synthetic write failure")), \
                patch("data_collection.Camera.verification_comparison._chinese_action_prompt_block",
                    return_value=(np.zeros((20, 100, 3), np.uint8), {})):
            self.assertTrue(broker.present(cv2))
        broker._submit.assert_not_called(); worker.recognizer.ask.assert_not_called()
        worker.release_audio_lease.assert_called_once_with("synthetic-lease")
        self.assertIsNone(broker._voice_token)
        self.assertEqual(broker._questions[question["question_id"]]["status"], "presentation_unavailable")
        self.assertFalse(broker.present(cv2))
        self.assert_no_training_pixels_or_labels()

    def test_default_natural_mode_disables_historical_offer_and_never_opens_old_card(self):
        worker = Mock()
        broker = self.broker(allow_training_images=True,
            runtime=SimpleNamespace(voice_feedback=SimpleNamespace(worker=worker)),
            round_context={"round_id": "natural-default"},
            args=SimpleNamespace(local_voice_feedback=True, no_preview=False))
        self.assertTrue(broker.natural_learning)
        question = self.question(broker)
        offer = broker.offer_round_review()
        self.assertFalse(offer["offered"])
        self.assertEqual(offer["reason"], "natural_live_dialogue_no_historical_image_question")
        # Even an explicitly created old manual proposal cannot make the
        # production present() path open a historical window by default.
        broker._active = question
        cv2 = Mock()
        self.assertFalse(broker.present(cv2))
        cv2.imshow.assert_not_called(); worker.acquire_audio_lease.assert_not_called()
        self.assertEqual(broker.export_ready_reviews(), [])
        self.assertFalse(broker._offered)

    def test_natural_class_feedback_does_not_schedule_whole_image_confirmation(self):
        record = dict(source=self.meta, source_bbox_xyxy=[10., 12., 25., 40.],
            object_class="camera", revision=2, verification_status="USER_CONFIRMED")
        worker = Mock()
        runtime = SimpleNamespace(discovery_memory_store=SimpleNamespace(get=lambda identifier: record),
            voice_feedback=SimpleNamespace(worker=worker))
        broker = self.broker(runtime=runtime, allow_training_images=True)
        stage = broker.stage_frame(self.frame, self.meta, self.proposals)
        broker._class_feedback(dict(record_id="class-only", applied=True, record_revision=2))
        self.assertTrue(broker.natural_learning)
        self.assertEqual(broker._stage(stage)["annotations"][0]["class_name"], "camera")
        self.assertFalse(broker._stage(stage)["annotations"][0]["bbox_reviewed"])
        self.assertIsNone(broker._active); self.assertFalse(broker._offered)
        self.assertEqual(broker._questions, {})
        cv2 = Mock()
        self.assertFalse(broker.present(cv2)); cv2.imshow.assert_not_called()
        worker.acquire_audio_lease.assert_not_called()
        self.assertEqual(broker.export_ready_reviews(), [])


class TrainingReviewDialogueTests(unittest.TestCase):
    """Synthetic clocks, text replies and cache readiness; never opens audio."""
    def setUp(self):
        self.now = 0.; self.waited = []; self.prepared = []; self.current = True
        self.question = dict(question_id="synthetic", question_text="看这张刚才的图，名称和框都对，也没漏东西吗？", language="zh-CN")
        self.recognizer = SimpleNamespace(ask=Mock())
        self.worker = SimpleNamespace(recognizer=self.recognizer, timeout=35.)

    def wait(self, seconds):
        self.waited.append(seconds); self.now += seconds

    def prepare(self, recognizer, text, **options):
        self.prepared.append((recognizer, text, options))
        return {"status": "ready"}

    def run_dialogue(self, responses, **options):
        self.recognizer.ask.side_effect = responses
        kwargs = dict(context_current=lambda: self.current, prepare_audio=self.prepare,
            clock=lambda: self.now, wait_for=self.wait)
        kwargs.update(options)
        return conduct_training_review_dialogue(self.question, self.worker, **kwargs)

    def test_silence_uses_existing_capture_wait_then_one_cached_reminder(self):
        silence = dict(status="unheard", confidence=None, capture_status="no_speech",
            capture_quality={"stop_reason": "start_wait"}, network_request_attempted=False)
        result = self.run_dialogue([silence, LearningFeedbackTests.yes("标记都对")])
        self.assertTrue(result["answer_applicable"]); self.assertEqual(result["status"], "answered")
        self.assertEqual([call.args[0] for call in self.recognizer.ask.call_args_list],
            [self.question["question_text"], "你说话了吗？"])
        self.assertEqual(self.waited, [])
        self.assertEqual(result["attempts"][0]["response"], silence)
        self.assertTrue(all(item[0] is self.recognizer for item in self.prepared))
        self.assertEqual(result["retry_count"], 1)

    def test_unclear_waits_six_seconds_then_repeats_once(self):
        bad = dict(status="recognized", confidence=.1, text="嗯？", capture_quality={"peak": .05})
        result = self.run_dialogue([bad, LearningFeedbackTests.yes("框和名称都对")])
        self.assertTrue(result["answer_applicable"])
        self.assertAlmostEqual(sum(self.waited), 6.)
        self.assertEqual(self.recognizer.ask.call_args_list[1].args[0], "可以再说一遍吗？")
        self.assertEqual(result["attempts"][0]["response"], bad)

    def test_english_unclear_retry_is_short_and_keeps_six_second_default(self):
        self.question.update(language="en-US", question_text="Are all labels and boxes correct, with nothing missing?")
        result = self.run_dialogue([dict(status="recognized", confidence=.1, text="huh"),
            LearningFeedbackTests.yes("all correct")])
        self.assertTrue(result["answer_applicable"])
        self.assertAlmostEqual(sum(self.waited), 6.)
        self.assertEqual(self.recognizer.ask.call_args_list[1].args[0], "Sorry, could you repeat that?")
        self.assertEqual(result["retry_count"], 1)

    def test_retry_wait_is_configurable_bounded_and_cancelled_before_followup(self):
        bad = dict(status="recognized", confidence=.1, text="huh")
        for duration in (2., 10.):
            self.waited.clear(); self.now = 0.
            result = self.run_dialogue([bad, LearningFeedbackTests.yes("全部正确")], retry_wait_seconds=duration)
            self.assertTrue(result["answer_applicable"])
            self.assertAlmostEqual(sum(self.waited), duration)
        for invalid in (True, 1.99, 10.01, float("nan")):
            with self.assertRaises(ValueError): self.run_dialogue([bad], retry_wait_seconds=invalid)
        self.recognizer.ask.reset_mock(); self.prepared.clear()
        stop = threading.Event()
        def cancelled_wait(seconds): self.now += seconds; stop.set()
        result = self.run_dialogue([bad], stop_event=stop, wait_for=cancelled_wait)
        self.assertEqual(result["status"], "context_unavailable")
        self.assertFalse(result["answer_applicable"])
        self.assertEqual(self.recognizer.ask.call_count, 1)
        self.assertEqual(len(self.prepared), 1)

    def test_bare_yes_after_meta_question_does_not_certify_image(self):
        for text in ("是", "是的", "对", "正确", "yes", "correct"):
            self.recognizer.ask.reset_mock()
            result = self.run_dialogue([dict(status="unheard", capture_status="no_speech"), LearningFeedbackTests.yes(text)])
            self.assertFalse(result["answer_applicable"])
            self.assertEqual(result["reason"], "bare_yes_to_meta_question_is_not_image_confirmation")
            self.assertEqual(result["response"]["text"], text)

    def test_positive_negative_uncertain_skip_and_service_errors_never_loop(self):
        for answer, applicable in ((LearningFeedbackTests.yes("都对"), True),
                (LearningFeedbackTests.yes("没有遗漏"), True),
                (LearningFeedbackTests.yes("标记不对"), False),
                (LearningFeedbackTests.yes("看不清"), False),
                (LearningFeedbackTests.yes("不确定"), False),
                (LearningFeedbackTests.yes("skip"), False),
                (LearningFeedbackTests.yes("no, a box is missing"), False),
                (dict(status="error", reason="budget_exceeded", network_request_attempted=False), False)):
            self.recognizer.ask.reset_mock(); result = self.run_dialogue([answer])
            self.assertEqual(result["answer_applicable"], applicable)
            self.assertEqual(self.recognizer.ask.call_count, 1)
            self.assertEqual(result["response"], answer)

    def test_silence_or_unclear_second_response_exhausts_exactly_one_retry(self):
        silence = dict(status="unheard", capture_status="no_speech")
        for second in (silence, dict(status="recognized", confidence=.1, text="what")):
            self.recognizer.ask.reset_mock(); result = self.run_dialogue([silence, second])
            self.assertFalse(result["answer_applicable"]); self.assertEqual(result["retry_count"], 1)
            self.assertEqual(self.recognizer.ask.call_count, 2)

    def test_stale_before_after_preparation_or_after_capture_never_applies(self):
        self.current = False
        result = self.run_dialogue([LearningFeedbackTests.yes()])
        self.assertEqual(result["status"], "context_unavailable"); self.recognizer.ask.assert_not_called()
        self.current = True
        def changed_during_preparation(*args, **kwargs):
            self.current = False; return {"status": "ready"}
        result = self.run_dialogue([LearningFeedbackTests.yes()], prepare_audio=changed_during_preparation)
        self.assertFalse(result["answer_applicable"]); self.recognizer.ask.assert_not_called()
        self.current = True
        def changed_during_capture(*args, **kwargs):
            self.current = False; return LearningFeedbackTests.yes("都对")
        result = self.run_dialogue(changed_during_capture)
        self.assertFalse(result["answer_applicable"]); self.assertEqual(result["status"], "context_unavailable")
        self.assertEqual(result["response"]["text"], "都对")

    def test_stale_during_pause_cancels_before_followup_preparation(self):
        def invalidate(seconds): self.now += seconds; self.current = False
        result = self.run_dialogue([dict(status="recognized", confidence=.1, text="huh")], wait_for=invalidate)
        self.assertEqual(result["status"], "context_unavailable")
        self.assertEqual(self.recognizer.ask.call_count, 1); self.assertEqual(len(self.prepared), 1)

    def test_stop_event_and_bad_followup_cache_cannot_apply_old_response(self):
        stop = threading.Event(); stop.set()
        result = self.run_dialogue([LearningFeedbackTests.yes()], stop_event=stop)
        self.assertFalse(result["answer_applicable"]); self.recognizer.ask.assert_not_called()
        count = 0
        def fail_followup(*args, **kwargs):
            nonlocal count
            count += 1
            return {"status": "ready"} if count == 1 else {"status": "unavailable", "reason": "cache_missing"}
        result = self.run_dialogue([dict(status="unheard", capture_status="no_speech")], prepare_audio=fail_followup)
        self.assertEqual(result["status"], "voice_unavailable"); self.assertFalse(result["answer_applicable"])
        self.assertEqual(self.recognizer.ask.call_count, 1)
        self.assertEqual(result["attempts"][1]["preparation"]["reason"], "cache_missing")

    def test_english_and_opted_in_cloud_transcripts_use_same_bounded_worker(self):
        self.question.update(language="en-GB", question_text="Are the labels and boxes correct?")
        cloud = dict(status="transcribed", confidence=None, speech_detected=True,
            source="openai_transcription", provider_contract="bounded_openai_audio_v1",
            languages=[dict(code="en")], text="all correct", usage={"input_tokens": 10}, estimated_cost_usd=.001)
        result = self.run_dialogue([dict(status="unheard", capture_status="no_speech"), cloud], allow_cloud=True)
        self.assertTrue(result["answer_applicable"])
        self.assertEqual(self.recognizer.ask.call_args_list[1].args[0], "Did you say something?")
        self.assertTrue(all(call.kwargs["timeout_seconds"] == 35. for call in self.recognizer.ask.call_args_list))
        self.assertEqual(result["response"]["estimated_cost_usd"], .001)

    def test_no_raw_audio_or_credentials_are_retained_in_diagnostics(self):
        response = {**LearningFeedbackTests.yes("都对"), "wav_bytes": b"private", "audio_base64": "private",
            "authorization": "secret", "capture_quality": {"peak": .2, "pcm_bytes": b"private", "api_key": "private",
                "openai_api_key": "private", "PCMBytes": b"private"}}
        result = self.run_dialogue([response])
        serialized = json.dumps(result)
        self.assertNotIn("private", serialized); self.assertNotIn("secret", serialized)
        self.assertEqual(result["response"]["capture_quality"], {"peak": .2})

    def test_late_capture_result_is_preserved_but_not_applied(self):
        def late(*args, **kwargs): self.now += 121.; return LearningFeedbackTests.yes("全部正确")
        result = self.run_dialogue(late)
        self.assertEqual(result["status"], "deadline_exceeded"); self.assertFalse(result["answer_applicable"])
        self.assertEqual(result["response"]["text"], "全部正确")

    def test_real_filled_repeated_phrase_is_a_strict_positive_without_changing_audit(self):
        actual = dict(status="transcribed", confidence=None, speech_detected=True,
            source="openai_transcription", provider_contract="bounded_openai_audio_v1",
            languages=[dict(code="zh")], text="呃，都对，都对。")
        unchanged = deepcopy(actual)
        self.assertTrue(_explicit_yes(actual, allow_cloud=True))
        result = self.run_dialogue([actual], allow_cloud=True)
        self.assertTrue(result["answer_applicable"]); self.assertEqual(result["response"], unchanged)
        self.recognizer.ask.reset_mock()
        result = self.run_dialogue([dict(status="unheard", capture_status="no_speech"), actual], allow_cloud=True)
        self.assertTrue(result["answer_applicable"])
        self.assertEqual(result["response"]["text"], "呃，都对，都对。")
        self.assertEqual(actual, unchanged)

    def test_oral_normalizer_is_bounded_and_never_accepts_mixed_or_substring_positives(self):
        for text in ("嗯，啊，都对。", "呃都对", "uh, um, all correct all correct",
                     "都对，都对，都对。", "all correct all correct all correct"):
            self.assertTrue(_explicit_yes(LearningFeedbackTests.yes(text)), text)
        for text in ("都对，都对，都对，都对", "all correct all correct all correct all correct",
                     "呃，嗯，啊，都对", "uh um uh all correct", "umbrella all correct", "都对，但是漏了手机",
                     "都对，不对", "都对，全部正确", "都对，可能吧", "all correct but one is missing", "not all correct"):
            self.assertFalse(_explicit_yes(LearningFeedbackTests.yes(text)), text)

    def test_repeated_or_filled_bare_yes_after_meta_question_remains_ambiguous(self):
        for text in ("呃，是，是。", "uh, yes yes", "对，对，对"):
            self.recognizer.ask.reset_mock()
            result = self.run_dialogue([dict(status="unheard", capture_status="no_speech"), LearningFeedbackTests.yes(text)])
            self.assertFalse(result["answer_applicable"])
            self.assertEqual(result["reason"], "bare_yes_to_meta_question_is_not_image_confirmation")


if __name__ == "__main__": unittest.main()
