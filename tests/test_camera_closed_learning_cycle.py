"""Synthetic three-round integration, NOT camera/training/accuracy evidence.

Real coordinator, source broker, human-answer gates, SQLite memory, reviewed
export and training preparation run on synthetic pixels. Only execute_training
and validation are faked. Fake checkpoint manifests are explicitly test-tagged
and confined to TemporaryDirectory; no actual model is loaded or trained.
"""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_candidate_training import COCO_NAMES
from data_collection.Camera.camera_learning_batch import RoundBatchTrainer
from data_collection.Camera.camera_learning_feedback import LearningFeedbackBroker
from data_collection.Camera.camera_learning_rounds import RoundCoordinator
from data_collection.Camera.camera_model_versions import freeze_baseline, verify_baseline
from data_collection.Camera.recognition_memory import RecognitionMemory
from tests.test_camera_reviewed_training_export import selections
from tests.test_recognition_memory import candidate, features


class ClosedLearningCycleTests(unittest.TestCase):
    def test_three_real_contract_rounds_with_synthetic_pixels_answers_and_checkpoint_fixtures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "V0.pt"; original.write_bytes(b"SYNTHETIC_V0_NOT_A_TRAINED_MODEL")
            baseline = freeze_baseline(original, root / "versions")
            seed_root = root / "seed"; seed_root.mkdir()
            seed_selections = selections(seed_root)
            # Real contract path is exercised; this test never publishes these
            # temporary fake checkpoints as a real or simulated live experiment.
            coordinator = RoundCoordinator(root / "synthetic_test_only", baseline["manifest_path"], round_count=3)
            coordinator.configure_experiment_budget({"backend": "mock", "real_api_enabled": False,
                "total_call_limit": 0, "total_cost_limit_usd": 0., "explicit_cloud_consent": False})
            trainer = RoundBatchTrainer(seed_selections, baseline["manifest_path"], root / "batches", epochs=2)
            store = RecognitionMemory(coordinator.memory_root)
            confirmed_reviews, outcomes, recorded_rounds, record_ids = [], [], [], []
            fake_training_calls = []

            def fake_execute(plan_directory):
                plan_directory = local_path(plan_directory)
                plan = json.loads((plan_directory / "training_plan.json").read_text(encoding="utf-8"))
                checkpoint = plan_directory / "fit/weights/best.pt"; checkpoint.parent.mkdir(parents=True)
                checkpoint.write_bytes(("SYNTHETIC_TRAINING_FIXTURE_" + str(len(fake_training_calls))).encode())
                value = {"schema_version": "camera_trained_candidate_v1", "test_only": True,
                    "synthetic_training_fixture": True, "training_started": True, "training_completed": True,
                    "baseline_manifest": plan["baseline_manifest"], "baseline_sha256": plan["baseline_sha256"],
                    "baseline_weights_modified": False, "parent_model_sha256": plan["parent_model_sha256"],
                    "parent_candidate_manifest": plan["parent_candidate_manifest"],
                    "parent_candidate_manifest_sha256": plan["parent_candidate_manifest_sha256"],
                    "candidate_model_path": str(checkpoint), "candidate_model_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                    "dataset": plan["dataset"], "accuracy_improvement_established": False}
                (plan_directory / "candidate_manifest.json").write_text(json.dumps(value), encoding="utf-8")
                fake_training_calls.append(plan)
                return value

            def fake_validation(candidate_manifest, round_record):
                value = json.loads(local_path(candidate_manifest).read_text(encoding="utf-8"))
                self.assertTrue(value["synthetic_training_fixture"])
                return {"accepted": True, "reason": "SYNTHETIC_VALIDATION_FIXTURE_NOT_MEASURED_ACCURACY",
                        "test_only": True, "measured_accuracy": None}

            with patch("data_collection.Camera.camera_learning_batch.execute_training", side_effect=fake_execute):
                for number, actual_name in enumerate(("camera", "speaker", "camera"), 1):
                    round_started = coordinator.begin_round(number)
                    recorded_rounds.append(round_started)
                    expected_parent = baseline["sha256"] if number == 1 else outcomes[number - 2]["candidate_sha256"]
                    self.assertEqual(round_started["baseline_sha256"], baseline["sha256"])
                    self.assertEqual(round_started["enhanced_sha256"], expected_parent)
                    pixels = np.full((24, 32, 3), 130 + number, np.uint8)
                    pixels[4:14, 5:20] = (10, 50 + number, 100)
                    captured = f"2026-12-08T12:0{number}:00Z"
                    meta = {"session_id": "new_capture_" + str(number), "frame_id": number,
                        "sample_id": "sample_" + str(number), "timestamp_utc": captured,
                        "source_frame_sha256": sha256(pixels.tobytes()).hexdigest(), "camera_status": "CONNECTED"}
                    box = [5., 4., 20., 14.]
                    identifier = store.add_candidate(candidate(session=meta["session_id"], track="track_"+str(number),
                        frame_id=number, timestamp_utc=captured, sample_id=meta["sample_id"], source=dict(meta),
                        source_frame_sha256=meta["source_frame_sha256"], source_bbox_xyxy=box,
                        original_yolo={"class_name": "bottle", "confidence": .5, "bbox_xyxy": box},
                        ai_result={"status": "ambiguous", "object_class": "bottle", "uncertainty": .6},
                        visual_features=features(.1 * number)))
                    record_ids.append(identifier)
                    original_evidence = store.get(identifier)["original_evidence"]
                    self.assertEqual(store.get(identifier)["verification_status"], "PSEUDO_LABEL")
                    corrected = store.correct(identifier, actual_name, reviewer="synthetic_user_answer")
                    self.assertEqual(corrected["verification_status"], "USER_CONFIRMED")
                    self.assertFalse(corrected["bbox_verified"])
                    self.assertEqual(corrected["original_evidence"], original_evidence)
                    runtime = type("Runtime", (), {"discovery_memory_store": store})()
                    broker = LearningFeedbackBroker(root / "training_reviews", runtime=runtime,
                        round_context=round_started, allow_training_images=True,
                        # This test explicitly covers the preserved whole-image
                        # review, not the new default natural live dialogue.
                        args=SimpleNamespace(legacy_whole_image_review=True,voice_language="zh-CN"))
                    try:
                        stage = broker.stage_frame(pixels, meta, [{"class_name": "bottle", "bbox_xyxy": box}])
                        self.assertEqual(broker.export_ready_reviews(), [])
                        # Exercise actual source-specific memory correction bridge.
                        broker._class_feedback({"record_id": identifier, "record_revision": corrected["revision"], "applied": True})
                        self.assertEqual(broker._stage(stage)["annotations"][0]["class_name"], actual_name)
                        question = broker._active
                        self.assertEqual(question["scope"], "whole_training_image")
                        before_presented = broker.submit_training_response(question["question_id"],
                            {"status": "recognized", "confidence": .99, "text": "都对", "source": "synthetic_answer"})
                        self.assertFalse(before_presented["applied"])
                        self.assertEqual(broker.export_ready_reviews(), [])
                        coordinator.append_observation(meta,
                            [{"class_name": "bottle", "source": "local"}],
                            [{"class_name": "bottle", "source": "local"}],
                            [{"class_name": actual_name, "source": "user"}],
                            {"test_only": True, "feedback_events": broker.drain_events()})
                        coordinator.finish_round({"test_only": True, "synthetic_case": number})
                        self.assertTrue(broker.acknowledge_training_presentation(question["question_id"],
                            question["source_identity"], question["annotation_digest"]))
                        result = broker.submit_training_response(question["question_id"],
                            {"status": "recognized", "confidence": .99,
                             "text": "都对" if number < 3 else "not sure", "source": "synthetic_answer"})
                        self.assertEqual(result["applied"], number < 3)
                        confirmed_reviews.extend(broker.export_ready_reviews())
                        # Source human-ack happens during LEARNING, after capture;
                        # the snapshot cutoff must include it, not use capture stop.
                        snapshot = coordinator.learning_snapshot()
                        outcome = trainer.run_boundary(snapshot, confirmed_reviews,
                            round_started["enhanced_candidate_manifest"], execute=True, validation_callback=fake_validation)
                        outcomes.append(outcome)
                        coordinator.record_learning_outcome(outcome)
                    finally:
                        broker.close()
                finished = coordinator.finish_experiment()

            self.assertEqual(len(fake_training_calls), 2)
            self.assertEqual([row["status"] for row in outcomes], ["ACCEPTED", "ACCEPTED", "SKIPPED"])
            self.assertEqual(outcomes[2]["reason"], "no_new_qualified_human_frames")
            self.assertFalse(outcomes[2]["training_started"])
            self.assertEqual([row["cumulative_training_frames"] for row in outcomes], [1, 2, 2])
            self.assertEqual(fake_training_calls[1]["parent_model_sha256"], outcomes[0]["candidate_sha256"])
            self.assertEqual(recorded_rounds[2]["enhanced_sha256"], outcomes[1]["candidate_sha256"])
            self.assertEqual([plan["dataset"]["split_counts"] for plan in fake_training_calls],
                             [{"train": 2, "val": 1, "test": 1}, {"train": 3, "val": 1, "test": 1}])
            first_classes, second_classes = [plan["dataset"]["classes"] for plan in fake_training_calls]
            self.assertTrue(all(second_classes[name] == value for name, value in first_classes.items()))
            self.assertTrue(all(second_classes[name] == index for index, name in enumerate(COCO_NAMES)))
            self.assertIn("speaker", second_classes)
            reloaded = RecognitionMemory(coordinator.memory_root)
            self.assertEqual([reloaded.get(identifier)["object_class"] for identifier in record_ids],
                             ["camera", "speaker", "camera"])
            self.assertTrue(all(reloaded.get(identifier)["bbox_verified"] is False for identifier in record_ids))
            self.assertEqual(reloaded.list_training_samples(), [])
            self.assertEqual(verify_baseline(baseline["manifest_path"])["sha256"], baseline["sha256"])
            self.assertEqual(sha256(original.read_bytes()).hexdigest(), baseline["sha256"])
            self.assertEqual(finished["state"], "FINISHED")
            self.assertIsNone(finished["accuracy"])
            report = json.loads(local_path(finished["report"]).read_text(encoding="utf-8"))
            self.assertFalse(report["monotonic_improvement_assumed"])
            self.assertEqual(report["this_module_api_calls"], 0)
            self.assertTrue(all(row["accuracy"] is None for row in report["round_table"]))
            self.assertEqual([row["training_completed"] for row in report["round_table"]], [True, True, False])
            # Fake schemas only test the contract. There was no actual .train,
            # YOLO inference, camera, microphone, cloud request or measured score.
            self.assertTrue(all(json.loads(local_path(o["candidate_manifest"]).read_text())["test_only"]
                                for o in outcomes[:2]))


if __name__ == "__main__":
    unittest.main()
