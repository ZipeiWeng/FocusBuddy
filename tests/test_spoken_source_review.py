"""Synthetic exact-pixel M handoff; no microphone, cloud or saved camera media."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera.spoken_source_review import SpokenSourceReviewBuffer
from tests.test_post_ask_source_audit import Controller


class SpokenSourceReviewTests(unittest.TestCase):
    def fixture(self):
        frame = np.arange(300, dtype=np.uint8).reshape(10, 10, 3)
        question = deepcopy(Controller().question)
        meta = {**question["current_target_presentation"]["current_identity"],
            "source_frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}
        question["current_target_presentation"]["current_identity"] = deepcopy(meta)
        question["interaction_context"]["current_identity"] = deepcopy(meta)
        # Generate the audit through the actual dialogue function, not by
        # manufacturing an accepted training result.
        from types import SimpleNamespace
        from unittest.mock import Mock
        from data_collection.Camera.recognition_voice_feedback import conduct_voice_dialogue
        controller = self.controller(question)
        live = [True]
        def ask(*args, **kwargs):
            live[0] = False
            return {"status": "recognized", "text": "It is a camera.", "confidence": .99, "source": "local_voice"}
        recognizer = SimpleNamespace(ask=Mock(side_effect=ask))
        feedback = conduct_voice_dialogue(controller, "question", recognizer, timeout_seconds=15.,
            context_current=lambda question: live[0])
        self.assertEqual(recognizer.ask.call_count, 1)
        return frame, meta, question, feedback

    @staticmethod
    def controller(question):
        result = Controller()
        result.question = deepcopy(question)
        return result

    def test_exact_actual_ask_anchor_survives_later_frame_only_as_unaccepted_M_hint(self):
        frame, meta, question, feedback = self.fixture()
        buffer = SpokenSourceReviewBuffer(enabled=True)
        self.assertTrue(buffer.anchor_actual_ask("B", question, frame, meta))
        self.assertIsNone(buffer.ready("B"))
        frame[:] = 0  # Capture may advance; the anchor must retain original bytes.
        self.assertTrue(buffer.observe_feedback("B", feedback))
        ready = buffer.ready("B")
        self.assertEqual(hashlib.sha256(ready["frame"].tobytes()).hexdigest(), meta["source_frame_sha256"])
        self.assertEqual(ready["hint"]["object_class_candidate"], "camera")
        self.assertFalse(ready["hint"]["accepted"])
        self.assertFalse(ready["hint"]["training_eligible"])
        self.assertEqual(ready["hint"]["source_identity"]["frame_id"], 10)
        self.assertEqual(ready["meta"]["frame_id"], 11)
        self.assertNotIn("It is a camera", json.dumps(ready["hint"]))

    def test_no_opt_in_wrong_arm_or_wrong_exact_pixels_never_anchor(self):
        frame, meta, question, feedback = self.fixture()
        self.assertFalse(SpokenSourceReviewBuffer().anchor_actual_ask("B", question, frame, meta))
        for key, replacement in (("frame_id", 12), ("sample_id", "other"), ("session_id", "other"),
                ("source_frame_sha256", "f"*64)):
            changed = {**meta, key: replacement}
            buffer = SpokenSourceReviewBuffer(enabled=True)
            self.assertFalse(buffer.anchor_actual_ask("B", question, frame, changed))
            self.assertFalse(buffer.observe_feedback("B", feedback))
        self.assertFalse(SpokenSourceReviewBuffer(enabled=True).anchor_actual_ask("C", question, frame, meta))

    def test_revision_receipt_source_or_question_mismatch_never_ready(self):
        frame, meta, question, feedback = self.fixture()
        for key, value in (("record_revision", 2), ("record_fingerprint", "f"*64),
                ("question_id", "new-question"), ("presentation_sha256", "f"*64),
                ("source_identity", {**question["source_identity"], "frame_id": 9})):
            buffer = SpokenSourceReviewBuffer(enabled=True)
            self.assertTrue(buffer.anchor_actual_ask("B", question, frame, meta))
            changed = deepcopy(feedback)
            changed["source_answer_candidate"][key] = value
            self.assertFalse(buffer.observe_feedback("B", changed))
            self.assertIsNone(buffer.ready("B"))

    def test_no_disk_write_until_existing_explicit_M_review_and_no_prefilled_boxes(self):
        from data_collection.Camera.camera_user_review_learning import create_user_review
        from types import SimpleNamespace
        frame, meta, question, feedback = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            store = SimpleNamespace(allow_training_images=True, logging_mode="development", root=root,
                source_policy="human_only", collection_scope={})
            buffer = SpokenSourceReviewBuffer(enabled=True)
            buffer.anchor_actual_ask("B", question, frame, meta)
            buffer.observe_feedback("B", feedback)
            self.assertEqual(list(root.iterdir()), [])
            ready = buffer.ready("B")
            with self.assertRaises(PermissionError):
                create_user_review(store, ready["frame"], ready["meta"], user_initiated=False)
            review = create_user_review(store, ready["frame"], ready["meta"], user_initiated=True)
            labels = json.loads((Path(review["review_directory"])/"independent_ground_truth.json").read_text("utf-8"))
            self.assertEqual(labels["sources"][0]["objects"], [])
            self.assertFalse(labels["sources"][0]["complete"])
            self.assertFalse(review["training_started"])

    def test_expiration_size_and_clear_are_bounded(self):
        frame, meta, question, feedback = self.fixture()
        now = [0.]
        buffer = SpokenSourceReviewBuffer(enabled=True, clock=lambda: now[0])
        buffer.anchor_actual_ask("B", question, frame, meta)
        buffer.observe_feedback("B", feedback)
        now[0] = 120.001
        self.assertIsNone(buffer.ready("B"))
        buffer.anchor_actual_ask("B", question, frame, meta)
        buffer.observe_feedback("B", feedback)
        buffer.clear()
        self.assertIsNone(buffer.ready("B"))
        huge = np.zeros((2048, 2048, 3), np.uint8)
        self.assertFalse(buffer.anchor_actual_ask("B", question, huge, meta))
        buffer.close()
        self.assertFalse(buffer.anchor_actual_ask("B", question, frame, meta))


if __name__ == "__main__":
    unittest.main()
