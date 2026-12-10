"""AI-only object rendering/provenance/evaluation without device or API I/O."""
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.evaluate_live_pipeline import VERSION, evaluate_manifest
from data_collection.Camera.verification_comparison import (
    compose_verification_comparison, current_effective_predictions,
)


def fixture(name="speaker", *, cache=False):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    digest = hashlib.sha256(frame.tobytes()).hexdigest()
    track = {"track_id": "ai_discovery_test", "generation": "generation", "scope": "object",
        "detection_source": "ai_discovery", "session_id": "session", "frame_id": 20,
        "sample_id": "sample-20", "source_frame_sha256": digest,
        "bbox_xyxy": [30, 40, 80, 110], "model_name": "gpt-6.2-sol",
        "object_identity": {"status": "confirmed_candidate", "object_class": name,
            "raw_object_class": name, "source": "ai_track_cache" if cache else "ai_result",
            "identity_authority": "ai", "ai_adopted": True, "uncertainty": .1,
            "label_verification": "PSEUDO_LABEL", "is_ground_truth": False},
        "cache_used": cache, "cache_frame_id": 5,
        "last_ai_result": {"status": "confirmed_candidate", "object_class": name,
            "frame_id": 5, "model": "gpt-6.2-sol", "uncertainty": .1},
        "origin_source": {"session_id": "session", "frame_id": 5, "sample_id": "sample-5",
            "source_frame_sha256": "1" * 64, "request_id": "request-5", "model": "gpt-6.2-sol"},
        "tracking_validation": {"status": "VALIDATED", "current_frame_id": 20,
            "current_session_id": "session", "current_sample_id": "sample-20",
            "current_source_frame_sha256": digest}, "is_ground_truth": False}
    verification = {"operational_policy": "local_then_ai", "session_id": "session", "frame_id": 20,
        "sample_id": "sample-20", "source_frame_sha256": digest, "objects": [track],
        "taxonomy_version": TAXONOMY_VERSION, "events": [], "stats": {}}
    meta = {"session_id": "session", "frame_id": 20, "sample_id": "sample-20",
        "source_frame_sha256": digest, "timestamp_utc": "2026-12-08T15:00:20Z",
        "visual_observation": {"verification": verification}}
    output = {"model_name": "yolo26m.pt", "raw_detections": [], "inference_status": "OK", "inference_ms": 10.}
    return frame, output, meta, track


def reference(current, *, complete=True, objects=None):
    value = {k: current[k] for k in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
    return {**value, "source": "human", "annotation_id": "human-20", "reviewer": "test-human",
        "frame_complete": complete, "objects": [{"class_name": "speaker", "bbox_xyxy": [30, 40, 80, 110],
            "visibility": "visible"}] if objects is None else objects}


class AiDiscoveryPredictionTests(unittest.TestCase):
    def test_ai_only_entity_has_empty_local_alignment_and_actual_ai_model(self):
        for name in ("speaker", "circuit board"):
            with self.subTest(name=name):
                frame, output, meta, track = fixture(name)
                before = deepcopy((output, meta))
                current = current_effective_predictions(frame, output, meta)
                self.assertEqual(current["raw_local_predictions"], [])
                self.assertEqual(current["local_detection_count"], 0)
                self.assertEqual(current["effective_detection_count"], 1)
                self.assertEqual(current["alignment_entity_count"], 1)
                local, effective = current["local_predictions"][0], current["effective_predictions"][0]
                self.assertIsNone(local["class_name"])
                self.assertIsNone(local["model_name"])
                self.assertFalse(local["accepted"])
                self.assertFalse(local["local_detection_present"])
                self.assertTrue(local["alignment_only"])
                self.assertEqual((local["entity_id"], local["bbox_xyxy"]), (effective["entity_id"], effective["bbox_xyxy"]))
                self.assertEqual(effective["class_name"], name)
                self.assertEqual(effective["model_name"], "gpt-6.2-sol")
                self.assertIsNone(effective["local_model_name"])
                self.assertEqual(effective["origin"], "ai_scene_discovery")
                self.assertEqual(effective["request_id"], "request-5")
                self.assertEqual(effective["origin_source"], track["origin_source"])
                self.assertFalse(effective["alignment_only"])
                self.assertFalse(effective["is_ground_truth"])
                self.assertEqual((output, meta), before)

    def test_ai_model_does_not_replace_local_model_provenance(self):
        frame, output, meta, _ = fixture()
        output["raw_detections"] = [{"class_name": "remote", "bbox_xyxy": [30, 40, 80, 110], "confidence": .7}]
        current = current_effective_predictions(frame, output, meta)
        local, effective = current["local_predictions"][0], current["effective_predictions"][0]
        self.assertEqual(local["model_name"], "yolo26m.pt")
        self.assertEqual(effective["model_name"], "gpt-6.2-sol")
        self.assertEqual(effective["local_model_name"], "yolo26m.pt")
        self.assertEqual(current["raw_local_predictions"][0]["class_name"], "remote")

    def test_cache_free_class_retained_with_current_geometry_and_old_origin(self):
        frame, output, meta, _ = fixture("circuit board", cache=True)
        current = current_effective_predictions(frame, output, meta)
        prediction = current["effective_predictions"][0]
        self.assertEqual(prediction["source"], "ai_cache")
        self.assertEqual(prediction["class_name"], "circuit board")
        self.assertEqual(prediction["source_frame_id"], 5)
        self.assertEqual(current["frame_id"], 20)
        self.assertEqual(prediction["tracking_validation"]["current_frame_id"], 20)

    def test_stale_or_unvalidated_discovery_never_becomes_current_box(self):
        changes = [("session_id", "other-session"), ("frame_id", 19), ("sample_id", "other-sample"),
            ("source_frame_sha256", "f" * 64), ("scope", "full_frame"),
            ("tracking_validation", {"status": "SOURCE_ONLY", "current_frame_id": 20}),
            ("tracking_validation", {"status": "VALIDATED", "current_frame_id": 19}),
            ("tracking_validation", {"status": "VALIDATED", "current_frame_id": 20, "current_sample_id": "bad"})]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                frame, output, meta, track = fixture()
                track[key] = value
                current = current_effective_predictions(frame, output, meta)
                self.assertEqual(current["local_predictions"], [])
                self.assertEqual(current["effective_predictions"], [])

    def test_invalid_origin_or_conflicting_model_not_adopted(self):
        for change in ("origin_session", "missing_request", "missing_origin_hash", "wrong_model", "future_origin"):
            with self.subTest(change=change):
                frame, output, meta, track = fixture()
                if change == "origin_session": track["origin_source"]["session_id"] = "other"
                if change == "missing_request": track["origin_source"].pop("request_id")
                if change == "missing_origin_hash": track["origin_source"].pop("source_frame_sha256")
                if change == "wrong_model": track["model_name"] = "yolo26m.pt"
                if change == "future_origin": track["origin_source"]["frame_id"] = 21
                self.assertEqual(current_effective_predictions(frame, output, meta)["effective_predictions"], [])

    def test_preview_does_not_draw_ai_only_box_on_local_panel(self):
        frame, output, meta, _ = fixture()
        texts = []
        original_text = cv2.putText
        def text_spy(image, value, *args, **kwargs):
            texts.append(value)
            return original_text(image, value, *args, **kwargs)
        with patch.object(cv2, "putText", side_effect=text_spy):
            composed = compose_verification_comparison(frame, output, meta, {"pose_overlay": False}, cv2, np)
        # With no local detections/pose/context, the left image remains black.
        from data_collection.Camera.verification_comparison import HEADER_HEIGHT
        self.assertFalse(np.any(composed[HEADER_HEIGHT:HEADER_HEIGHT + 360, :480]))
        self.assertTrue(any("FINAL (AI): speaker" in text for text in texts))
        self.assertFalse(any("LOCAL candidate: speaker" in text for text in texts))
        self.assertTrue(any("LOCAL adopted: 0 | AI: 1" in text for text in texts))

    def test_full_human_truth_ai_addition_reduces_fn_but_wrong_addition_counts_fp(self):
        frame, output, meta, _ = fixture()
        current = current_effective_predictions(frame, output, meta)
        result = evaluate_manifest({"schema_version": VERSION, "observations": [current]}, [reference(current)])
        local, hybrid = result["metrics"]["local_only"], result["metrics"]["hybrid_actual"]
        self.assertEqual((local["true_positive"], local["false_positive"], local["false_negative"]), (0, 0, 1))
        self.assertEqual((hybrid["true_positive"], hybrid["false_positive"], hybrid["false_negative"]), (1, 0, 0))
        self.assertEqual(result["prediction_source_counts"]["local_only"], {})
        self.assertEqual(result["prediction_source_counts"]["hybrid_actual"], {"ai": 1})
        self.assertEqual(result["alignment_or_unknown_record_source_counts"]["local_only"], {"local": 1})
        wrong = evaluate_manifest({"schema_version": VERSION, "observations": [current]}, [reference(current, objects=[])])
        self.assertEqual(wrong["metrics"]["hybrid_actual"]["false_positive"], 1)
        partial = evaluate_manifest({"schema_version": VERSION, "observations": [current]}, [reference(current, objects=[], complete=False)])
        self.assertEqual(partial["metrics"]["hybrid_actual"]["false_positive"], 0)
        self.assertEqual(partial["metrics"]["hybrid_actual"]["unassessed_extra_predictions_partial_frame"], 1)

    def test_all_frames_scored_not_just_successful_ai_discovery(self):
        frame, output, meta, _ = fixture()
        after = current_effective_predictions(frame, output, meta)
        before = deepcopy(after)
        before.update(frame_id=19, sample_id="sample-19", timestamp_utc="2026-12-08T15:00:19Z",
            source_frame_sha256="2" * 64, raw_local_predictions=[], local_predictions=[], effective_predictions=[])
        result = evaluate_manifest({"schema_version": VERSION, "observations": [before, after]},
            [reference(before), reference(after)])
        self.assertEqual(result["observation_count"], 2)
        self.assertEqual(result["metrics"]["local_only"]["false_negative"], 2)
        self.assertEqual(result["metrics"]["hybrid_actual"]["false_negative"], 1)
        self.assertEqual(result["metrics"]["hybrid_actual"]["labelled_frames"], 2)


if __name__ == "__main__":
    unittest.main()
