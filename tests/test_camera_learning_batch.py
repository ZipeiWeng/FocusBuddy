"""Real synthetic human-box exports, fake trainers and explicit validation only."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import camera_learning_batch as batch
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_model_versions import freeze_baseline
from tests.test_camera_reviewed_training_export import write_review, change, selections


class LearningBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        seed_root = self.root / "seed"; seed_root.mkdir()
        self.seeds = selections(seed_root)
        original = self.root / "yolo26m.pt"; original.write_bytes(b"V0 unchanged fixture")
        self.baseline = freeze_baseline(original, self.root / "versions")
        self.worker = batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"],
            self.root / "learning", epochs=2)
        self.counter = 0

    def frame(self, name="camera", *, session="capture_session", captured="2026-12-09T01:00:05+00:00",
              confirmed="2026-12-09T01:00:20+00:00"):
        self.counter += 1
        parent = self.root / ("new_frame_" + str(self.counter)); parent.mkdir()
        selected = write_review(parent, 0, name, training=True)
        directory = Path(selected["review_directory"])
        image = np.full((24, 32, 3), 123 + self.counter, np.uint8)
        image[5:9, 7:14] = (10, 20 + self.counter, 50)
        ok, encoded = cv2.imencode(".png", image); self.assertTrue(ok)
        raw = encoded.tobytes(); (directory / "original.png").write_bytes(raw)
        def modify(value):
            source = value["sources"][0]
            source.update(session_id=session, frame_id=self.counter, sample_id="sample_new_"+str(self.counter),
                timestamp_utc=captured, source_frame_sha256=sha256(image.tobytes()).hexdigest(),
                image_sha256=sha256(raw).hexdigest(), completeness_at_utc=confirmed)
            source["objects"][0].update(updated_at_utc=captured, bbox_reviewed_at_utc=confirmed)
        change(selected, modify)
        return {"review_directory": str(directory), "source_ids": ["F0"], "environment_id": "unverified_test"}

    def record(self, identifier="round_1", *, enhanced=None, sessions=None, end="2026-12-09T01:00:10+00:00",
               cutoff="2026-12-09T01:00:30+00:00"):
        return {"round_id": identifier, "enhanced_sha256": enhanced or self.baseline["sha256"],
            "timestamp_start_utc": "2026-12-09T01:00:00+00:00", "timestamp_end_utc": end,
            "finished_at_utc": "2026-12-09T01:00:11+00:00", "review_cutoff_utc": cutoff,
            "session_ids": sessions or ["capture_session"]}

    @staticmethod
    def fake_train(plan_directory):
        directory = local_path(plan_directory)
        plan = json.loads((directory / "training_plan.json").read_text())
        weights = directory / "fit/weights/best.pt"; weights.parent.mkdir(parents=True)
        weights.write_bytes(("synthetic trained " + directory.name).encode())
        candidate = {"schema_version": "camera_trained_candidate_v1", "training_started": True,
            "training_completed": True, "baseline_manifest": plan["baseline_manifest"],
            "baseline_weights_modified": False,
            "baseline_sha256": plan["baseline_sha256"], "parent_model_sha256": plan["parent_model_sha256"],
            "parent_candidate_manifest": plan["parent_candidate_manifest"],
            "parent_candidate_manifest_sha256": plan["parent_candidate_manifest_sha256"],
            "candidate_model_path": str(weights), "candidate_model_sha256": sha256(weights.read_bytes()).hexdigest(),
            "dataset": plan["dataset"]}
        (directory / "candidate_manifest.json").write_text(json.dumps(candidate), encoding="utf-8")
        return candidate

    def test_no_new_qualified_frames_skips_without_export_or_training(self):
        with patch.object(batch, "execute_training", side_effect=AssertionError("no train")), \
                patch.object(batch, "export_reviewed_dataset", side_effect=AssertionError("no export")):
            result = self.worker.run_boundary(self.record(), [], execute=True)
        self.assertEqual(result["status"], "SKIPPED")
        self.assertFalse(result["training_started"])
        self.assertEqual(result["reason"], "no_new_qualified_human_frames")
        self.assertTrue(local_path(result["audit_path"]).is_file())

    def test_prepare_retains_replay_locked_splits_and_does_not_train(self):
        frame = self.frame()
        with patch.object(batch, "execute_training", side_effect=AssertionError("no train")):
            result = self.worker.run_boundary(self.record(), [frame], execute=False)
        self.assertEqual(result["status"], "PREPARED")
        self.assertFalse(result["training_completed"]); self.assertFalse(result["accepted"])
        manifest = json.loads((local_path(result["dataset_directory"]) / "manifest.json").read_text())
        self.assertEqual(manifest["split_counts"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual({s["session_id"] for s in manifest["samples"] if s["split"] != "train"},
                         {"session_1", "session_2"})
        prepared = json.loads(local_path(result["prepared_plan"]).read_text())
        self.assertEqual(prepared["parameters"]["epochs"], 2)
        self.assertEqual(prepared["parent_model_sha256"], self.baseline["sha256"])

    def test_incomplete_uncertain_or_category_only_feedback_cannot_train(self):
        for case in ("uncertain", "not_complete", "quick", "unlocalized"):
            with self.subTest(case=case):
                frame = self.frame()
                def modify(value):
                    source = value["sources"][0]
                    if case == "uncertain": source["objects"][0]["visibility"] = "uncertain"
                    elif case == "not_complete": source["complete"] = False
                    elif case == "quick": value["schema_version"] = "camera_quick_category_review_v1"
                    else: source["unlocalized_pending"] = [{"candidate": "missing_box"}]
                change(frame, modify)
                with patch.object(batch, "execute_training", side_effect=AssertionError("no train")):
                    result = self.worker.run_boundary(self.record("r_" + case), [frame], execute=True)
                self.assertEqual(result["status"], "SKIPPED")
                self.assertTrue(result["ignored_frames"])

    def test_future_capture_review_and_unobserved_sessions_are_excluded(self):
        cases = [dict(captured="2026-12-09T01:01:00+00:00"),
                 dict(confirmed="2026-12-09T01:01:00+00:00"), dict(session="unobserved")]
        for index, options in enumerate(cases):
            result = self.worker.run_boundary(self.record("future_"+str(index)), [self.frame(**options)])
            self.assertEqual(result["status"], "SKIPPED")
            self.assertEqual(result["untrained_qualified_frames"], 0)

    def test_late_human_confirmation_in_learning_uses_review_cutoff(self):
        record = self.record()
        self.assertGreater(record["review_cutoff_utc"], record["finished_at_utc"])
        result = self.worker.run_boundary(record, [self.frame()])
        self.assertEqual(result["status"], "PREPARED")
        state = json.loads((local_path(self.root / "learning") / "batch_state.json").read_text())
        entry = next(iter(state["training_frames"].values()))
        self.assertEqual(entry["capture_round_id"], "round_1")

    def test_past_round_capture_can_be_confirmed_at_later_boundary(self):
        record = self.record("round_2", sessions=["round2_session"])
        record["timestamp_start_utc"] = "2026-12-09T01:01:00+00:00"
        record["timestamp_end_utc"] = "2026-12-09T01:01:10+00:00"
        record["review_cutoff_utc"] = "2026-12-09T01:01:30+00:00"
        record["eligible_capture_session_ids"] = ["capture_session", "round2_session"]
        record["capture_history"] = [self.record("round_1"), record.copy()]
        frame = self.frame(confirmed="2026-12-09T01:01:20+00:00")
        result = self.worker.run_boundary(record, [frame])
        self.assertEqual(result["status"], "PREPARED")
        state = json.loads((local_path(self.root / "learning") / "batch_state.json").read_text())
        self.assertEqual(next(iter(state["training_frames"].values()))["capture_round_id"], "round_1")

    def test_reserved_validation_session_never_enters_train(self):
        frame = self.frame(session="session_1")
        result = self.worker.run_boundary(self.record(sessions=["session_1"]), [frame])
        self.assertEqual(result["status"], "SKIPPED")
        self.assertIn("Reserved validation/test", result["ignored_frames"][0]["reason"])

    def test_success_without_validation_is_not_accepted_or_retrained_without_new_data(self):
        frame = self.frame()
        with patch.object(batch, "execute_training", side_effect=self.fake_train) as execute:
            result = self.worker.run_boundary(self.record(), [frame], execute=True)
            duplicate = self.worker.run_boundary(self.record(), [frame], execute=True)
            next_round = self.worker.run_boundary(self.record("round_2"), [frame], execute=True)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(result["status"], "TRAINED_PENDING_VALIDATION")
        self.assertTrue(result["training_completed"]); self.assertFalse(result["accepted"])
        self.assertTrue(duplicate["idempotent_replay"])
        self.assertEqual(next_round["status"], "SKIPPED")

    def test_accepted_candidate_incrementally_trains_next_parent_and_keeps_v0(self):
        accepted = lambda path, record: {"accepted": True, "reason": "synthetic validation passed"}
        with patch.object(batch, "execute_training", side_effect=self.fake_train):
            first = self.worker.run_boundary(self.record(), [self.frame()], execute=True, validation_callback=accepted)
            second_record = self.record("round_2", enhanced=first["candidate_sha256"],
                end="2026-12-09T01:01:10+00:00", cutoff="2026-12-09T01:01:30+00:00")
            second_record["timestamp_start_utc"] = "2026-12-09T01:01:00+00:00"
            second = self.worker.run_boundary(second_record,
                [self.frame("speaker", captured="2026-12-09T01:01:05+00:00", confirmed="2026-12-09T01:01:20+00:00")],
                first["candidate_manifest"], execute=True, validation_callback=accepted)
        self.assertEqual((first["status"], second["status"]), ("ACCEPTED", "ACCEPTED"))
        self.assertEqual(second["parent_sha256"], first["candidate_sha256"])
        self.assertEqual(second["baseline_sha256"], self.baseline["sha256"])
        first_model = json.loads(local_path(first["candidate_manifest"]).read_text())
        second_model = json.loads(local_path(second["candidate_manifest"]).read_text())
        self.assertEqual(second_model["parent_candidate_manifest"], first["candidate_manifest"])
        self.assertTrue(all(second_model["dataset"]["classes"][name] == identifier
                            for name, identifier in first_model["dataset"]["classes"].items()))
        self.assertEqual(second["cumulative_training_frames"], 2)
        self.assertEqual(batch.verify_baseline(self.baseline["manifest_path"])["sha256"], self.baseline["sha256"])

    def test_regressing_candidate_is_retained_but_not_accepted(self):
        with patch.object(batch, "execute_training", side_effect=self.fake_train):
            result = self.worker.run_boundary(self.record(), [self.frame()], execute=True,
                validation_callback=lambda path, record: {"accepted": True, "reason": "bad callback", "regression_detected": True})
        self.assertEqual(result["status"], "REJECTED"); self.assertFalse(result["accepted"])
        self.assertTrue(local_path(result["candidate_manifest"]).is_file())
        state = json.loads((local_path(self.root / "learning") / "batch_state.json").read_text())
        self.assertIsNone(state["accepted_candidate_manifest"])

    def test_invalid_or_failed_validation_never_adopts_model(self):
        with patch.object(batch, "execute_training", side_effect=self.fake_train):
            result = self.worker.run_boundary(self.record(), [self.frame()], execute=True,
                validation_callback=lambda path, record: True)
        self.assertEqual(result["status"], "TRAINED_PENDING_VALIDATION")
        self.assertFalse(result["accepted"]); self.assertIn("validation_error", result)

    def test_training_failure_is_recorded_and_preserves_backlog(self):
        frame = self.frame()
        with patch.object(batch, "execute_training", side_effect=RuntimeError("fake training error")):
            failure = self.worker.run_boundary(self.record(), [frame], execute=True)
        self.assertEqual(failure["status"], "FAILED")
        self.assertFalse(failure["training_completed"])
        self.assertTrue(local_path(failure["audit_path"]).exists())
        retry = self.worker.run_boundary(self.record("round_2"), [frame], execute=False)
        self.assertEqual(retry["status"], "PREPARED")

    def test_wrong_parent_or_changed_seed_fails_closed_with_audit(self):
        wrong = self.worker.run_boundary(self.record(enhanced="0"*64), [self.frame()])
        self.assertEqual(wrong["status"], "FAILED")
        change(self.seeds[0], lambda value: value.update(extra="changed"))
        failure = self.worker.run_boundary(self.record("round_2"), [])
        self.assertEqual(failure["status"], "FAILED")
        self.assertTrue(local_path(failure["audit_path"]).is_file())

    def test_busy_worker_produces_skip_audit_without_touching_training(self):
        self.worker._mutex.acquire()
        try:
            result = self.worker.run_boundary(self.record(), [], execute=True)
        finally:
            self.worker._mutex.release()
        self.assertEqual(result["status"], "SKIPPED")
        self.assertEqual(result["reason"], "batch_worker_busy")
        self.assertTrue(local_path(result["audit_path"]).is_file())

    def test_heldout_pixels_are_locked_even_if_the_session_is_renamed(self):
        frame = self.frame()
        source_dir = Path(self.seeds[1]["review_directory"])
        raw = (source_dir / "original.png").read_bytes()
        source = json.loads((source_dir / "independent_ground_truth.json").read_text())["sources"][0]
        target_dir = Path(frame["review_directory"]); (target_dir / "original.png").write_bytes(raw)
        change(frame, lambda value: value["sources"][0].update(
            source_frame_sha256=source["source_frame_sha256"], image_sha256=source["image_sha256"]))
        result = self.worker.run_boundary(self.record(), [frame])
        self.assertEqual(result["status"], "SKIPPED")
        self.assertIn("Reserved validation/test", result["ignored_frames"][0]["reason"])

    def test_no_silent_seed_training_when_new_frame_threshold_not_met(self):
        worker = batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"], self.root / "threshold", min_new_frames=2)
        first = worker.run_boundary(self.record(), [self.frame()])
        self.assertEqual(first["status"], "SKIPPED")
        self.assertEqual(first["reason"], "insufficient_new_qualified_human_frames")
        second = worker.run_boundary(self.record("round_2"), [self.frame("speaker")])
        self.assertEqual(second["status"], "PREPARED")
        self.assertEqual(second["untrained_qualified_frames"], 2)

    def test_baseline_change_never_accepts_candidate_and_retains_failure_audit(self):
        def corrupt(plan):
            result = self.fake_train(plan)
            local_path(self.baseline["model_path"]).write_bytes(b"unexpected modified V0")
            return result
        with patch.object(batch, "execute_training", side_effect=corrupt):
            result = self.worker.run_boundary(self.record(), [self.frame()], execute=True,
                validation_callback=lambda path, record: {"accepted": True, "reason": "must not accept"})
        self.assertEqual(result["status"], "FAILED"); self.assertFalse(result["accepted"])
        self.assertTrue(result["baseline_weights_modified"])
        self.assertTrue(local_path(result["audit_path"]).exists())

    def test_prior_state_reloads_and_changed_old_frame_cannot_silently_train(self):
        frame = self.frame()
        first = self.worker.run_boundary(self.record(), [frame], execute=False)
        self.assertEqual(first["status"], "PREPARED")
        restored = batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"], self.root / "learning", epochs=2)
        change(frame, lambda value: value["sources"][0]["objects"][0].update(class_name="unreviewed changed label"))
        failure = restored.run_boundary(self.record("round_2"), [], execute=False)
        self.assertEqual(failure["status"], "FAILED")
        self.assertIn("changed outside", failure["reason"])

    def test_explicit_historical_alias_survives_seed_new_frames_and_incremental_replay(self):
        alias_worker = batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"], self.root / "aliases",
            epochs=2, class_aliases={"mirro": "mirror"})
        original_path = Path(self.seeds[1]["review_directory"]) / "independent_ground_truth.json"
        original_bytes = original_path.read_bytes()
        accepted = lambda path, record: {"accepted": True, "reason": "synthetic validation"}
        with patch.object(batch, "execute_training", side_effect=self.fake_train):
            first = alias_worker.run_boundary(self.record(), [self.frame("mirro")], execute=True, validation_callback=accepted)
            second = alias_worker.run_boundary(self.record("round_2", enhanced=first["candidate_sha256"]),
                [self.frame("mirro")], first["candidate_manifest"], execute=True, validation_callback=accepted)
        self.assertEqual((first["status"], second["status"]), ("ACCEPTED", "ACCEPTED"))
        for outcome in (first, second):
            manifest = json.loads((local_path(outcome["dataset_directory"]) / "manifest.json").read_text())
            self.assertIn("mirror", manifest["class_map"])
            self.assertNotIn("mirro", manifest["class_map"])
            self.assertEqual(manifest["class_aliases"], {"mirro": "mirror"})
            annotations = [a for sample in manifest["samples"] for a in sample["annotations"]]
            self.assertTrue(any(a["original_class_name"] == "mirro" and a["class_name"] == "mirror" for a in annotations))
        self.assertEqual(original_path.read_bytes(), original_bytes)
        state = json.loads((local_path(self.root / "aliases") / "batch_state.json").read_text())
        self.assertEqual(state["class_aliases"], {"mirro": "mirror"})

    def test_alias_changes_cannot_silently_reuse_an_existing_learning_state(self):
        self.worker.run_boundary(self.record(), [])
        changed = batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"], self.root / "learning",
            class_aliases={"mirro": "mirror"})
        outcome = changed.run_boundary(self.record("round_2"), [])
        self.assertEqual(outcome["status"], "FAILED")
        self.assertIn("different V0 or replay selections", outcome["reason"])
        with self.assertRaisesRegex(ValueError, "Chained"):
            batch.RoundBatchTrainer(self.seeds, self.baseline["manifest_path"], self.root / "invalid_alias",
                class_aliases={"mirro": "mirror", "mirror": "glass"})


if __name__ == "__main__":
    unittest.main()
