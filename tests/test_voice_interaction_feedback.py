"""Real gate + temporary SQLite + source-card UI glue, with mock speech only."""
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback, WINDOW
from data_collection.Camera.voice_interaction_gate import InteractionQuestionGate
from tests.test_recognition_voice_preview import Display
from tests.test_voice_interaction_gate import fixture


def frame_values(number, generation="generation", box=None):
    meta, pose, hand_roi, objects = fixture(number, generation=generation, box=box)
    image = np.random.default_rng(number).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    digest = hashlib.sha256(image.tobytes()).hexdigest()
    meta["source_frame_sha256"] = digest
    pose["config"]["source_frame_sha256"] = digest
    hand_roi["source_frame_sha256"] = digest
    for region in hand_roi["rois"]:
        region["source_frame_sha256"] = digest
    item = objects[0]
    item.update(source_frame_sha256=digest, scope="question_only", adopted=False, identity_status="UNRESOLVED",
        tracking_validation={"status": "VALIDATED", "current_frame_id": number, "current_session_id": meta["session_id"],
            "current_sample_id": meta["sample_id"], "current_source_frame_sha256": digest})
    item.pop("object_key")
    return image, meta, pose, hand_roi, item


class VoiceInteractionFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.memory = RecognitionMemory(self.root / "memory")
        self.display = Display()
        self.gate = InteractionQuestionGate()
        self.tick = threading.Event()

    def bundle(self, first=1, *, generation="generation", box=None, long_ids=False, uncertainty=.4):
        # Eligible named-confirmation fixture. Highly uncertain/open questions
        # explicitly request .7 rather than assuming that a bare yes is a class.
        source = frame_values(first, generation, box)
        current = frame_values(first+1, generation, box)
        if long_ids:
            for _, meta, pose, roi, item in (source, current):
                identity = {"session_id": "s"*64, "sample_id": f"{meta['frame_id']:032x}"}
                meta.update(identity)
                pose["config"].update(source_session_id=identity["session_id"], source_sample_id=identity["sample_id"])
                roi.update(identity)
                for region in roi["rois"]:
                    region.update(identity)
                item.update(identity, track_id="question_track_"+"t"*32, generation="g"*32)
                item["tracking_validation"].update(current_session_id=identity["session_id"], current_sample_id=identity["sample_id"])
        image, source_meta, _, _, source_target = source
        origin = {key: source_meta[key] for key in
            ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
        origin.update(request_id=f"{first:032x}" if long_ids else f"request-{first}", model="mock-vision", uncertainty=uncertainty, object_class=None, candidate_class="speaker")
        candidate = {**origin, "scope": "object", "source": deepcopy(origin),
            "target_bbox_xyxy": deepcopy(source_target["bbox_xyxy"]),
            "ai_result": {"status": "ambiguous", "object_class": None, "candidate_class": "speaker", "uncertainty": uncertainty}}
        record_id = self.memory.add_candidate(candidate)
        ref = {"record_id": record_id, "origin_source": deepcopy(origin),
            "source_bbox_xyxy": deepcopy(source_target["bbox_xyxy"]), "source_box_kind": "source"}
        assessment = None
        for _, meta, pose, hand_roi, item in (source, current):
            item.update(origin_source=deepcopy(origin), source_bbox_xyxy=deepcopy(ref["source_bbox_xyxy"]), source_box_kind="source", uncertainty=uncertainty)
            assessment = self.gate.observe(meta, pose, hand_roi, [item])
        return {"source_image": image, "source_meta": source_meta, "record_id": record_id, "refs": [ref],
                "targets": [current[4]], "assessment": assessment, "current_meta": current[1], "origin": origin}

    def present(self, preview, bundle, **updates):
        options = {"record_refs": bundle["refs"], "question_targets": bundle["targets"],
            "interaction_assessment": bundle["assessment"], "current_meta": bundle["current_meta"]}
        options.update(updates)
        return preview.present(bundle["source_image"], bundle["source_meta"], [bundle["record_id"]], self.display, **options)

    def wait(self, predicate, pump=lambda: None, timeout=2.):
        deadline = time.monotonic()+timeout
        while time.monotonic() < deadline:
            pump()
            if predicate():
                return
            self.tick.wait(.003)
        self.fail("Mock feedback did not complete within bound")

    def test_background_or_missing_interaction_is_silent_by_default(self):
        background = self.bundle(box=[20, 20, 60, 80])
        self.assertFalse(background["assessment"]["decisions"][0]["eligible"])
        recognizer = Mock()
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.assertTrue(preview.require_interaction)
        output = io.StringIO()
        with redirect_stdout(output):
            for _ in range(3):
                self.present(preview, background)
            # Even a selected source alone is insufficient for automatic mode.
            preview.present(background["source_image"], background["source_meta"], [background["record_id"]], self.display)
        recognizer.ask.assert_not_called()
        self.assertEqual(self.display.shown, [])
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(self.memory.get(background["record_id"])["verification_status"], "PSEUDO_LABEL")
        self.assertIsNone(preview.worker._thread)

    def test_actual_gate_current_target_and_exact_source_produce_friendly_question_and_class_only_confirmation(self):
        bundle = self.bundle()
        self.assertTrue(bundle["assessment"]["decisions"][0]["eligible"])
        raw = bundle["source_image"].copy()
        calls = []
        def answer(question, **kwargs):
            self.assertTrue(self.display.shown, "Question must follow actual source-card display acknowledgement")
            calls.append(question)
            self.assertEqual(question, "Is that a speaker by your hand?")
            self.assertNotIn("Frame", question)
            self.assertNotIn("holding", question)
            return {"status": "recognized", "text": "yes", "confidence": .99}
        recognizer = Mock()
        recognizer.ask.side_effect = answer
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer, voice_language="en-US",presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.wait(lambda: self.memory.get(bundle["record_id"])["verification_status"] == "USER_CONFIRMED",
            lambda: self.present(preview, bundle))
        saved = self.memory.get(bundle["record_id"])
        self.assertEqual(saved["object_class"], "speaker")
        self.assertFalse(saved["bbox_verified"])
        self.assertFalse(saved.get("training_sample_saved", False))
        self.assertEqual(self.memory.list_training_samples(), [])
        self.assertEqual(len(calls), 1)
        context = saved["corrections"][-1]["confirmation_context"]["interaction_context"]
        self.assertTrue(context["trusted"])
        self.assertEqual(context["relation"], "near_hand")
        self.assertEqual(context["subject_source"]["request_id"], "request-1")
        self.assertEqual(context["current_identity"]["frame_id"], 2)
        np.testing.assert_array_equal(bundle["source_image"], raw)
        self.assertEqual(self.display.shown[0][0], WINDOW)
        self.assertFalse(any(path.suffix.lower() in (".wav", ".png", ".jpg", ".avi", ".pt") for path in self.root.rglob("*")))

    def test_stale_current_or_wrong_request_box_and_source_never_queue(self):
        bundle = self.bundle()
        for change in ("request", "source_hash", "source_box", "box_kind", "current_frame", "current_sample", "current_hash"):
            with self.subTest(change=change):
                altered = deepcopy(bundle)
                if change == "request": altered["refs"][0]["origin_source"]["request_id"] = "different-request"
                if change == "source_hash": altered["refs"][0]["origin_source"]["source_frame_sha256"] = "f"*64
                if change == "source_box": altered["refs"][0]["source_bbox_xyxy"][0] += 1
                if change == "box_kind": altered["refs"][0]["source_box_kind"] = "review"
                if change == "current_frame": altered["current_meta"]["frame_id"] = 3
                if change == "current_sample": altered["current_meta"]["sample_id"] = "other-sample"
                if change == "current_hash": altered["current_meta"]["source_frame_sha256"] = "f"*64
                recognizer = Mock()
                preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
                self.present(preview, altered)
                preview.close(self.display)
                recognizer.ask.assert_not_called()
                self.assertEqual(self.memory.get(bundle["record_id"])["verification_status"], "PSEUDO_LABEL")
        self.assertEqual(self.display.shown, [])

    def test_production_length_source_and_track_ids_fit_bounded_worker_options(self):
        bundle = self.bundle(long_ids=True)
        recognizer = Mock()
        recognizer.ask.return_value = {"status": "recognized", "text": "yes", "confidence": .99}
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.wait(lambda: self.memory.get(bundle["record_id"])["verification_status"] == "USER_CONFIRMED",
            lambda: self.present(preview, bundle))
        self.assertEqual(recognizer.ask.call_count, 1)

    def test_current_mismatch_during_worker_prepare_cancels_before_audio(self):
        bundle = self.bundle()
        recognizer = Mock()
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        entered, release = threading.Event(), threading.Event()
        original_get = preview.controller.memory.get
        def blocked_get(*args, **kwargs):
            entered.set()
            release.wait(1.)
            return original_get(*args, **kwargs)
        with patch.object(preview.controller.memory, "get", side_effect=blocked_get):
            self.present(preview, bundle)
            self.assertTrue(entered.wait(1.))
            stale = {**bundle["current_meta"], "frame_id": 3, "sample_id": "sample-3"}
            self.present(preview, bundle, current_meta=stale)
            release.set()
            outcomes = []
            def ready():
                outcomes.extend(preview.poll())
                return bool(outcomes)
            self.wait(ready)
        recognizer.ask.assert_not_called()
        self.assertFalse(outcomes[0]["applied"])
        self.assertEqual(self.memory.get(bundle["record_id"])["verification_status"], "PSEUDO_LABEL")

    def test_target_generation_change_while_listening_does_not_confirm_old_source(self):
        bundle = self.bundle()
        started, release = threading.Event(), threading.Event()
        recognizer = Mock()
        def answer(*args, **kwargs):
            started.set()
            release.wait(1.)
            return {"status": "recognized", "text": "yes", "confidence": .99}
        recognizer.ask.side_effect = answer
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.wait(started.is_set, lambda: self.present(preview, bundle))
        changed = deepcopy(bundle)
        changed["targets"][0]["generation"] = "replacement-generation"
        self.present(preview, changed)
        release.set()
        outcomes = []
        def ready():
            outcomes.extend(preview.poll())
            return bool(outcomes)
        self.wait(ready)
        self.assertFalse(outcomes[0]["applied"])
        self.assertEqual(self.memory.get(bundle["record_id"])["verification_status"], "PSEUDO_LABEL")

    def test_one_question_per_current_object_but_fresh_generation_may_be_eligible(self):
        first = self.bundle()
        recognizer = Mock(return_value=None)
        recognizer.ask.return_value = {"status": "recognized", "text": "yes", "confidence": .99}
        preview = LocalVoicePreviewFeedback(self.memory, enabled=True, recognizer=recognizer,presentation_mode="source_review")
        self.addCleanup(preview.close, self.display)
        self.wait(lambda: self.memory.get(first["record_id"])["verification_status"] == "USER_CONFIRMED",
            lambda: self.present(preview, first))
        # New pseudo record for the same current target must not ask again.
        duplicate = deepcopy(first)
        saved = self.memory.get(first["record_id"])
        value = {key: saved[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256", "scope", "target_bbox_xyxy", "source", "ai_result")}
        new_id = self.memory.add_candidate(value)
        duplicate["record_id"] = new_id
        duplicate["refs"][0]["record_id"] = new_id
        for _ in range(4):
            self.present(preview, duplicate)
        self.assertEqual(recognizer.ask.call_count, 1)
        self.assertEqual(self.memory.get(new_id)["verification_status"], "PSEUDO_LABEL")
        # A fresh source and generation need their own temporal gate evidence.
        next_object = self.bundle(first=3, generation="new-generation")
        self.assertTrue(next_object["assessment"]["decisions"][0]["eligible"])
        self.wait(lambda: self.memory.get(next_object["record_id"])["verification_status"] == "USER_CONFIRMED",
            lambda: self.present(preview, next_object))
        self.assertEqual(recognizer.ask.call_count, 2)
        self.assertFalse(self.memory.get(next_object["record_id"])["bbox_verified"])


if __name__ == "__main__":
    unittest.main()
