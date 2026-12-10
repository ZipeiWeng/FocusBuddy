"""Private comparison evidence: synthetic pixels and explicit human fixtures."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera.verification_trial import (
    VerificationTrialRecorder, canonical_label, record_human_label, score_trial, write_trial_report,
    score_specific_classes)


def sample(number=1, value=30, *, label="bottle", box=None):
    pixels = np.full((30, 40, 3), value, np.uint8)
    meta = {"session_id": "s", "frame_id": number, "sample_id": "sample"+str(number),
            "timestamp_utc": "2026-12-07T00:00:00Z", "source_frame_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
    yolo = {"model_name": "yolo26m.pt", "inference_status": "OK", "inference_ms": 4., "config": {},
            "raw_detections": [{"class_name": label, "class_id": 39, "confidence": .8,
                                "bbox_xyxy": box or [8, 6, 20, 23]}]}
    visual = {"sample_id": meta["sample_id"], "pose": {"status": "OK"}, "motion": {}, "hand_roi": {},
              "yolo_fps": 4., "pose_fps": 4., "verification": {"events": [], "stats": {"api_calls": 1}}}
    return pixels, meta, yolo, visual


def event(number=1, *, request="r1", candidate="camera", identity="unknown", applied=True, status="confirmed_candidate", scope="object"):
    return {"event_type": "verification_result", "request_id": request, "session_id": "s", "frame_id": number,
            "sample_id": "sample"+str(number), "timestamp_utc": "2026-12-07T00:00:00Z", "track_id": "t1",
            "scope": scope, "target_bbox_xyxy": [8, 6, 20, 23], "applied_to_current_track": applied,
            "identity_status": identity, "result": {"status": status, "object_class": candidate if status == "confirmed_candidate" else None,
                "uncertainty": .1, "is_mock": True, "network_request_attempted": False,
                "estimated_cost_usd": 0., "latency_ms": 5.}}


def load(recorder):
    return json.loads((recorder.directory/"manifest.json").read_text(encoding="utf-8"))


class TrialRecorderTests(unittest.TestCase):
    def test_recorded_human_correction_is_scored_separately_from_late_ai_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample())
            response = event(candidate="camera", identity="confirmed_candidate")
            response["object_identity"] = {"status": "confirmed_candidate", "object_class": "keyboard",
                "source": "verified_memory", "identity_authority": "user_or_human", "ai_adopted": False}
            recorder.record_events([response])
            record = load(recorder)["records"][0]
            self.assertEqual(record["ai_candidate_prediction"]["raw_class"], "camera")
            self.assertEqual(record["adaptive_prediction"]["raw_class"], "keyboard")

    def test_full_scene_scoring_uses_own_target_not_global_or_another_tracks_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample())
            scene_event = event(candidate=None, identity="confirmed_candidate", applied=True)
            scene_event.update(image_scope="full_frame", generation="g1", target_results=[
                {"track_id": "t1", "generation": "g1", "identity_status": "unknown",
                 "applied_to_current_track": False, "result": {"status": "confirmed_candidate",
                     "object_class": "bowl", "uncertainty": .1}},
                {"track_id": "another", "generation": "g2", "identity_status": "confirmed_candidate",
                 "applied_to_current_track": True, "result": {"status": "confirmed_candidate", "object_class": "camera"}}])
            recorder.record_events([scene_event])
            record = load(recorder)["records"][0]
            self.assertEqual(record["ai_candidate_prediction"]["raw_class"], "bowl")
            self.assertEqual(record["adaptive_prediction"]["status"], "unknown")
            self.assertIsNone(record["adaptive_prediction"]["raw_class"])
            self.assertIsNone(record["event"]["result"]["object_class"])

    def test_specific_scoring_distinguishes_laptop_from_tv_and_monitor(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            specifications = [("keyboard", "keyboard", "ambiguous", "unknown", "keyboard"),
                              ("tv", "computer monitor", "confirmed_candidate", "unknown", "laptop"),
                              ("bowl", "bowl", "confirmed_candidate", "confirmed_candidate", "bowl"),
                              ("cup", "cup", "confirmed_candidate", "confirmed_candidate", "other")]
            for i, (local, ai, status, identity, truth) in enumerate(specifications, 1):
                recorder.observe(*sample(i, label=local))
                recorder.record_events([event(i, request="r"+str(i), candidate=ai, status=status, identity=identity)])
                record_human_label(recorder.directory, "r"+str(i), "other", reviewer="fixture", object_name=truth)
            result = score_specific_classes(recorder.directory)
            local, ai, adaptive = (result["metrics"][p] for p in ("local_only", "ai_candidate_only", "adaptive_live"))
            self.assertEqual(local["evaluated_count"], 3)
            self.assertEqual(local["correct"], 2)
            self.assertEqual(ai["correct"], 1)
            self.assertEqual(ai["wrong_class"], 1)
            self.assertEqual(ai["unknown_count"], 1)
            self.assertEqual(adaptive["correct"], 1)
            self.assertEqual(adaptive["unknown_count"], 2)
            self.assertEqual(result["unspecified_human_class_excluded"], 1)
            self.assertAlmostEqual(result["accuracy_change_percentage_points"], -100/3)
            write_trial_report(recorder.directory)
            self.assertTrue((recorder.directory/"specific_class_evaluation.json").exists())

    def test_specific_scoring_does_not_invent_exact_labels_from_other(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample()); recorder.record_events([event()])
            record_human_label(recorder.directory, "r1", "other", reviewer="fixture")
            result = score_specific_classes(recorder.directory)
            self.assertEqual(result["metrics"]["local_only"]["evaluated_count"], 0)
            self.assertIsNone(result["accuracy_change_percentage_points"])

    def test_chat_label_retains_specific_name_and_can_resume_without_guessing(self):
        from data_collection.Camera.verification_trial import _already_reviewed
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample()); recorder.record_events([event()])
            record = load(recorder)["records"][0]
            self.assertFalse(_already_reviewed(recorder.directory, record))
            saved = record_human_label(recorder.directory, "r1", "other", reviewer="user_chat", object_name="keyboard")
            self.assertEqual(saved["object_name"], "keyboard")
            self.assertEqual(saved["source"], "human")
            self.assertTrue(_already_reviewed(recorder.directory, record))
            altered = deepcopy(record); altered["source"]["image_sha256"] = "0"*64
            self.assertFalse(_already_reviewed(recorder.directory, altered))
            self.assertEqual(score_trial(recorder.directory)["metrics"]["local_only"]["reviewed_count"], 1)

    def test_disabled_and_source_only_do_not_persist(self):
        with tempfile.TemporaryDirectory() as directory:
            disabled = VerificationTrialRecorder(Path(directory)/"off", "s", enabled=False)
            disabled.observe(*sample()); disabled.record_events([event()]); disabled.close()
            self.assertFalse((Path(directory)/"off").exists())
            recorder = VerificationTrialRecorder(Path(directory)/"on", "s")
            recorder.observe(*sample())
            recorder.close()
            self.assertFalse((Path(directory)/"on").exists())

    def test_result_matches_original_frame_not_arrival_frame(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample(1, 30))
            later = list(sample(2, 200)); later[3]["verification"]["events"] = [event(1)]
            recorder.observe(*later)
            manifest = load(recorder); record = manifest["records"][0]
            data = (recorder.directory/record["source"]["image_path"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            self.assertTrue(np.all(image == 30))
            self.assertEqual(record["source"]["frame_id"], 1)
            self.assertEqual(record["source"]["source_frame_sha256"], hashlib.sha256(sample(1, 30)[0].tobytes()).hexdigest())
            self.assertEqual(recorder.state()["source_frames_saved"], 1)

    def test_evicted_frame_does_not_substitute_current_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s", buffer_frames=1)
            recorder.observe(*sample(1)); recorder.observe(*sample(2))
            recorder.record_events([event(1)])
            record = load(recorder)["records"][0]
            self.assertEqual(record["source_status"], "SOURCE_EVICTED_OR_MISSING")
            self.assertIsNone(record["source"])
            self.assertFalse(list(recorder.directory.glob("*.png")))
            recorder.close()
            self.assertEqual(score_trial(recorder.directory)["source_unavailable_count"], 1)

    def test_source_hash_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            values = list(sample()); values[1]["source_frame_sha256"] = "0"*64
            with self.assertRaises(ValueError): recorder.observe(*values)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_sample_cap_and_duplicate_result(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s", max_samples=1)
            recorder.observe(*sample(1)); recorder.record_events([event(1), event(1)])
            recorder.observe(*sample(2)); recorder.record_events([event(2, request="r2")])
            records = load(recorder)["records"]
            self.assertEqual(len(records), 2)
            self.assertEqual(records[1]["source_status"], "SAMPLE_LIMIT_REACHED")
            self.assertEqual(len(list(recorder.directory.glob("*.png"))), 1)

    def test_ram_budget_evicts_large_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s", max_buffer_bytes=1)
            recorder.observe(*sample())
            self.assertEqual(recorder.state()["buffered_frames"], 0)
            self.assertEqual(recorder.state()["buffer_bytes"], 0)

    def test_source_comparison_callback_receives_origin_and_separate_ai_candidate(self):
        seen = []
        def render(image, yolo, meta, visual):
            seen.append((image.copy(), deepcopy(yolo), deepcopy(meta), deepcopy(visual)))
            return np.hstack((image, image))
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s", comparison_renderer=render)
            recorder.observe(*sample(1, 25)); recorder.observe(*sample(2, 225))
            recorder.record_events([event(1)])
            record = load(recorder)["records"][0]
            self.assertTrue(np.all(seen[0][0] == 25))
            self.assertEqual(seen[0][2]["frame_id"], 1)
            snapshot = seen[0][3]["verification"]
            self.assertEqual(snapshot["frame_id"], seen[0][2]["frame_id"])
            self.assertEqual(snapshot["session_id"], seen[0][2]["session_id"])
            self.assertEqual(snapshot["sample_id"], seen[0][2]["sample_id"])
            self.assertEqual(snapshot["objects"][0]["session_id"], seen[0][2]["session_id"])
            identity = seen[0][3]["verification"]["objects"][0]["object_identity"]
            self.assertEqual(identity["status"], "unknown")
            self.assertEqual(identity["ai_candidate"], "camera")
            self.assertTrue((recorder.directory/record["comparison"]["image_path"]).is_file())

    def test_renderer_error_does_not_erase_reviewable_original(self):
        def fail(*args): raise RuntimeError("fixture")
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s", comparison_renderer=fail)
            recorder.observe(*sample()); recorder.record_events([event()])
            record = load(recorder)["records"][0]
            self.assertEqual(record["source_status"], "AVAILABLE")
            self.assertEqual(record["comparison_error"], "RuntimeError")

    def test_original_inputs_not_mutated_and_no_training_files(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            pixels, meta, yolo, visual = sample()
            before = deepcopy((meta, yolo, visual)); pixels_before = pixels.copy()
            recorder.observe(pixels, meta, yolo, visual); recorder.close([event()])
            self.assertEqual((meta, yolo, visual), before)
            self.assertTrue(np.array_equal(pixels, pixels_before))
            self.assertFalse(list(recorder.directory.rglob("*.pt")))
            self.assertFalse(list(recorder.directory.rglob("dataset.yaml")))
            self.assertTrue(load(recorder)["experiment_samples_not_training_authorization"])

    def test_close_drains_events_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = VerificationTrialRecorder(directory, "s")
            recorder.observe(*sample())
            result = recorder.close([event()])
            self.assertTrue(result["closed"])
            self.assertEqual(result, recorder.close([event(2)]))
            self.assertTrue((recorder.directory/"report.md").is_file())


class TrialScoringTests(unittest.TestCase):
    def trial(self, directory, *, label="bottle", box=None, **event_options):
        recorder = VerificationTrialRecorder(directory, "s")
        recorder.observe(*sample(label=label, box=box)); recorder.close([event(**event_options)])
        return recorder

    def test_no_human_labels_no_accuracy_or_gain_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory)
            score = score_trial(recorder.directory)
            self.assertIsNone(score["accuracy_change_percentage_points"])
            self.assertIsNone(score["metrics"]["local_only"]["accuracy"])
            self.assertIn("NOT EVALUATED", (recorder.directory/"report.md").read_text())

    def test_adopting_ai_does_not_make_its_answer_automatically_correct_in_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, label="bottle", candidate="camera", identity="confirmed_candidate")
            record_human_label(recorder.directory, "r1", "bottle", reviewer="synthetic-test-reviewer")
            score = score_trial(recorder.directory)
            self.assertEqual(score["metrics"]["local_only"]["accuracy"], 1.)
            self.assertEqual(score["metrics"]["adaptive_live"]["accuracy"], 0.)
            self.assertEqual(score["metrics"]["adaptive_live"]["unknown_count"], 0)
            self.assertFalse(score["ai_candidates_are_ground_truth"])

    def test_candidate_accuracy_is_not_conservative_live_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, candidate="camera", identity="unknown")
            record_human_label(recorder.directory, "r1", "camera", reviewer="tester")
            score = write_trial_report(recorder.directory)
            self.assertEqual(score["metrics"]["ai_candidate_only"]["accuracy"], 1.)
            self.assertEqual(score["metrics"]["adaptive_live"]["accuracy"], 0.)
            self.assertEqual(score["metrics"]["adaptive_live"]["unknown_count"], 1)
            self.assertEqual(score["accuracy_change_percentage_points"], 0.)

    def test_uncertain_human_label_excluded_not_guessed(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory)
            label = record_human_label(recorder.directory, "r1", "uncertain")
            score = score_trial(recorder.directory)
            self.assertEqual(label["label_status"], "UNASSESSABLE")
            self.assertEqual(score["human_uncertain_count"], 1)
            self.assertEqual(score["metrics"]["local_only"]["reviewed_count"], 0)

    def test_wrong_spatial_detection_is_not_scored_as_target(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, label="camera", box=[25, 1, 38, 10])
            record_human_label(recorder.directory, "r1", "camera")
            score = score_trial(recorder.directory)
            self.assertEqual(score["metrics"]["local_only"]["accuracy"], 0.)
            self.assertEqual(score["metrics"]["local_only"]["unknown_count"], 1)

    def test_failed_api_retained_and_local_score_not_deleted(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, status="unavailable", label="bottle")
            record_human_label(recorder.directory, "r1", "bottle")
            score = score_trial(recorder.directory)
            self.assertEqual(score["failed_or_unavailable_result_count"], 1)
            self.assertEqual(score["metrics"]["local_only"]["accuracy"], 1.)
            self.assertEqual(score["metrics"]["adaptive_live"]["unknown_count"], 1)

    def test_stale_ai_candidate_remains_separate_from_live_result(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, candidate="bottle", identity="confirmed_candidate", applied=False)
            record_human_label(recorder.directory, "r1", "bottle")
            score = score_trial(recorder.directory)
            self.assertEqual(score["metrics"]["ai_candidate_only"]["accuracy"], 1.)
            self.assertEqual(score["metrics"]["adaptive_live"]["accuracy"], 0.)
            self.assertEqual(score["stale_result_count"], 1)

    def test_unlocalized_region_excluded_from_object_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, scope="unexplained_hand_region")
            record_human_label(recorder.directory, "r1", "camera")
            score = score_trial(recorder.directory)
            self.assertEqual(score["unlocalized_region_count"], 1)
            self.assertIsNone(score["metrics"]["ai_candidate_only"]["accuracy"])

    def test_source_tamper_prevents_human_label(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory)
            path = recorder.directory/load(recorder)["records"][0]["source"]["image_path"]
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError): record_human_label(recorder.directory, "r1", "bottle")

    def test_source_tamper_after_review_prevents_score_and_manifest_tracks_review(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory)
            record_human_label(recorder.directory, "r1", "bottle")
            self.assertTrue(load(recorder)["human_ground_truth_available"])
            path = recorder.directory/load(recorder)["records"][0]["source"]["image_path"]
            path.write_bytes(b"changed after review")
            with self.assertRaises(ValueError): score_trial(recorder.directory)

    def test_human_correction_keeps_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory)
            record_human_label(recorder.directory, "r1", "bottle")
            record_human_label(recorder.directory, "r1", "camera")
            labels = json.loads((recorder.directory/"human_labels.json").read_text())
            self.assertEqual(labels["audit"][-1]["previous"]["label"], "bottle")
            self.assertEqual(labels["labels"]["r1"]["label"], "camera")

    def test_explicit_no_object_is_not_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = self.trial(directory, status="unknown")
            record_human_label(recorder.directory, "r1", "no_object")
            score = score_trial(recorder.directory)
            self.assertEqual(score["metrics"]["local_only"]["false_positive"], 1)
            self.assertEqual(score["metrics"]["adaptive_live"]["false_negative"], 0)
            self.assertEqual(score["metrics"]["adaptive_live"]["unknown_count"], 1)

    def test_taxonomy_synonyms_and_other_are_explicit(self):
        self.assertEqual(canonical_label("smartphone"), "cell phone")
        self.assertEqual(canonical_label("action camera"), "camera")
        self.assertEqual(canonical_label("keyboard"), "other")
        self.assertIsNone(canonical_label(None))


if __name__ == "__main__":
    unittest.main()
