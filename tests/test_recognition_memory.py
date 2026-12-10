"""Synthetic-only memory/dataset tests; no camera, cloud or model training."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.recognition_memory import RecognitionMemory


def features(value=.4):
    return {"version": "appearance_v1", "histogram": [1.]+[0.]*23,
            "thumbnail": [value]*64, "mean_bgr": [value]*3,
            "fingerprint": "test-only"}


def candidate(session="s1", scene="desk", track="track1", **extra):
    value = {"session_id": session, "scene_id": scene, "track_id": track,
             "frame_id": 10, "timestamp_utc": "2026-12-07T12:00:00Z",
             "model_name": "yolo26m.pt", "visual_features": features(),
             "original_yolo": {"class_name": "bottle", "confidence": .81, "bbox_xyxy": [2, 3, 12, 15]},
             "ai_result": {"status": "confirmed_candidate", "object_class": "camera", "uncertainty": .1},
             "spatial_evidence": {"hand": "left", "relation": "near_hand"}}
    value.update(extra)
    return value


class RecognitionMemoryTests(unittest.TestCase):
    def test_constructor_and_disabled_store_do_not_create_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "not_created"
            store = RecognitionMemory(root, enabled=False)
            self.assertIsNone(store.add_candidate(candidate()))
            self.assertIsNone(store.get("abc"))
            self.assertEqual(store.list_records(), [])
            self.assertEqual(store.find_verified(features(), scene_id="desk"), [])
            self.assertFalse(root.exists())
            active = RecognitionMemory(root)
            self.assertFalse(root.exists())
            self.assertTrue(active.enabled)

    def test_candidate_always_pseudo_and_original_metadata_immutable(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            raw = candidate(label_source="Human Verified", verification_status="HUMAN_VERIFIED")
            before = deepcopy(raw)
            identifier = store.add_candidate(raw)
            result = store.get(identifier)
            self.assertEqual(raw, before)
            self.assertEqual(result["verification_status"], "PSEUDO_LABEL")
            self.assertEqual(result["label_source"], "AI")
            self.assertEqual(result["original_evidence"], before)
            self.assertEqual(result["revision"], 1)
            self.assertEqual(result["object_class"], "camera")
            self.assertEqual(store.find_verified(features(), scene_id="desk"), [])
            self.assertEqual(list(Path(directory).rglob("*.png")), [])

    def test_nested_pixels_bytes_and_nonfinite_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            for invalid in (np.zeros((2, 2, 3), np.uint8), b"pixels", float("nan"), float("inf")):
                with self.subTest(type=type(invalid).__name__):
                    with self.assertRaises(ValueError):
                        store.add_candidate(candidate(nested={"private": invalid}))
            self.assertEqual(list(Path(directory).rglob("*.sqlite3")), [])

    def test_safe_user_and_record_names(self):
        for name in ("..", "../other", "a/b", "C:\\outside", "", ".", "a"*81):
            with self.subTest(name=name), self.assertRaises(ValueError):
                RecognitionMemory("unused", user_id=name)
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            for name in ("../other", "..", "a/b"):
                with self.assertRaises(ValueError):
                    store.get(name)

    def test_write_timeout_is_configurable_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(RecognitionMemory(directory).write_timeout_seconds, 30.)
            self.assertEqual(RecognitionMemory(directory, write_timeout_seconds=.02).write_timeout_seconds, .02)
            self.assertEqual(RecognitionMemory(directory, write_timeout_seconds=0).write_timeout_seconds, 0.)
            for invalid in (True, -1, float("nan"), float("inf"), "20"):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    RecognitionMemory(directory, write_timeout_seconds=invalid)

    def test_per_user_isolation_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            first, other = RecognitionMemory(directory, "alice"), RecognitionMemory(directory, "bob")
            identifier = first.add_candidate(candidate())
            first.correct(identifier, "camera")
            self.assertIsNone(other.get(identifier))
            self.assertEqual(other.find_verified(features(), scene_id="desk"), [])
            reloaded = RecognitionMemory(directory, "alice")
            self.assertEqual(reloaded.get(identifier)["object_class"], "camera")

    def test_corrections_are_versioned_and_do_not_replace_original_ai_or_yolo(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            first = store.correct(identifier, "cell phone")
            self.assertEqual(first["revision"], 2)
            self.assertEqual(first["verification_status"], "USER_CONFIRMED")
            self.assertFalse(first["bbox_verified"])
            final = store.correct(identifier, "camera", reviewer="local_reviewer", human_verified=True)
            self.assertEqual(final["revision"], 3)
            self.assertEqual(final["verification_status"], "HUMAN_VERIFIED")
            self.assertEqual(final["original_evidence"]["ai_result"]["object_class"], "camera")
            self.assertEqual(final["original_evidence"]["original_yolo"]["class_name"], "bottle")
            self.assertEqual([item["object_class"] for item in final["corrections"]], ["cell phone", "camera"])

    def test_same_track_appearance_and_scene_may_reuse_but_new_track_is_suggestion(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            store.correct(identifier, "camera")
            same = store.find_verified(features(), scene_id="desk", track_id="track1", session_id="s1")
            self.assertTrue(same[0]["continuity_match"])
            self.assertTrue(same[0]["reuse_allowed"])
            self.assertFalse(same[0]["suggestion_only"])
            other = store.find_verified(features(), scene_id="desk", track_id="new", session_id="s1")
            self.assertFalse(other[0]["reuse_allowed"])
            self.assertTrue(other[0]["suggestion_only"])
            session = store.find_verified(features(), scene_id="desk", track_id="track1", session_id="new")
            self.assertFalse(session[0]["reuse_allowed"])

    def test_appearance_change_descriptor_version_or_scene_change_prevents_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            store.correct(identifier, "camera")
            self.assertEqual(store.find_verified(features(), scene_id="new"), [])
            self.assertEqual(store.find_verified(features(), scene_id=""), [])
            self.assertEqual(store.find_verified(features(.9), scene_id="desk"), [])
            changed = features()
            changed["version"] = "another_model"
            self.assertEqual(store.find_verified(changed, scene_id="desk"), [])
            self.assertEqual(store.find_verified({"version": "appearance_v1"}, scene_id="desk"), [])

    def test_latest_explicit_correction_wins_across_record_revisions(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            older = store.add_candidate(candidate())
            store.correct(older, "bottle")
            store.correct(older, "camera")  # older candidate now has revision 3
            later = store.add_candidate(candidate(frame_id=20))
            store.correct(later, "cell phone")  # newer correction has revision 2
            result = store.find_verified(features(), scene_id="desk", track_id="track1", session_id="s1")
            self.assertEqual(result[0]["record_id"], later)
            self.assertEqual(result[0]["object_class"], "cell phone")
            self.assertEqual(store.list_records()[0]["record_id"], later)
            self.assertEqual(store.get(older)["revision"], 3)
            self.assertEqual(store.get(later)["revision"], 2)

    def test_same_timestamp_corrections_use_global_sequence_not_record_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            # Even an identical clock tick cannot let a revision counter in a
            # different record override the most recent explicit user action.
            stamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            with patch("data_collection.Camera.recognition_memory._iso", return_value=stamp):
                first = store.add_candidate(candidate())
                later = store.add_candidate(candidate(frame_id=20))
                store.correct(first, "bottle")
                store.correct(first, "camera")
                store.correct(later, "cell phone")
            result = store.find_verified(features(), scene_id="desk", track_id="track1", session_id="s1")
            self.assertEqual(result[0]["record_id"], later)
            self.assertGreater(result[0]["correction_sequence"], result[1]["correction_sequence"])
            self.assertEqual(store.list_records()[0]["record_id"], later)

    def test_live_lookup_missing_database_creates_no_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "missing"
            store = RecognitionMemory(root)
            self.assertEqual(store.find_verified(features(), scene_id="desk"), [])
            self.assertFalse(root.exists())

    def test_locked_database_live_lookup_abstains_within_short_time_bound(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            store.correct(identifier, "camera")
            with closing(sqlite3.connect(str(store.database_path), timeout=.02)) as locker:
                locker.execute("BEGIN EXCLUSIVE")
                started = time.perf_counter()
                result = store.find_verified(features(), scene_id="desk", track_id="track1", session_id="s1")
                elapsed = time.perf_counter()-started
                locker.rollback()
            self.assertEqual(result, [])
            self.assertLess(elapsed, .25)
            self.assertEqual(store.get(identifier)["object_class"], "camera")

    def test_live_writer_short_timeout_fails_without_inserting_or_changing_memory(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            live = RecognitionMemory(directory, write_timeout_seconds=.02)
            with closing(sqlite3.connect(str(store.database_path), timeout=.02)) as locker:
                locker.execute("BEGIN EXCLUSIVE")
                started = time.perf_counter()
                with self.assertRaises(sqlite3.OperationalError):
                    live.add_candidate(candidate(frame_id=99))
                elapsed = time.perf_counter()-started
                locker.rollback()
            self.assertLess(elapsed, .75)
            self.assertEqual(len(store.list_records()), 1)
            self.assertEqual(store.get(identifier)["frame_id"], 10)

    def test_invalidation_hides_verified_memory_without_erasing_original(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            store.correct(identifier, "camera")
            result = store.invalidate(identifier, "object_replaced")
            self.assertFalse(result["valid"])
            self.assertEqual(result["invalidation_reason"], "object_replaced")
            self.assertEqual(store.find_verified(features(), scene_id="desk"), [])
            self.assertTrue(result["original_evidence"])

    def test_parallel_writes_are_complete_unique_and_reloadable(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = RecognitionMemory(directory), RecognitionMemory(directory)
            def save(index):
                return (first if index % 2 else second).add_candidate(candidate(frame_id=index))
            with ThreadPoolExecutor(max_workers=4) as executor:
                identifiers = list(executor.map(save, range(24)))
            self.assertEqual(len(set(identifiers)), 24)
            self.assertEqual(len(first.list_records()), 24)
            self.assertEqual({r["frame_id"] for r in second.list_records()}, set(range(24)))

    def test_cleanup_preview_is_non_destructive_and_execution_expires_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory, retention_days=1)
            identifier = store.add_candidate(candidate())
            future = datetime.now(timezone.utc) + timedelta(days=2)
            plan = store.cleanup(now=future)
            self.assertEqual(plan["record_ids"], [identifier])
            self.assertIsNotNone(store.get(identifier))
            store.cleanup(now=future, dry_run=False)
            self.assertIsNone(store.get(identifier))

    def test_concurrent_corrections_keep_all_revisions_and_original_ai(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = RecognitionMemory(directory), RecognitionMemory(directory)
            identifier = first.add_candidate(candidate())
            def correct(index):
                return (first if index % 2 else second).correct(identifier, "camera", reviewer=f"reviewer{index}")
            with ThreadPoolExecutor(max_workers=4) as executor:
                list(executor.map(correct, range(12)))
            result = first.get(identifier)
            self.assertEqual(result["revision"], 13)
            self.assertEqual([item["revision"] for item in result["corrections"]], list(range(2, 14)))
            self.assertEqual(result["original_evidence"]["ai_result"]["object_class"], "camera")

    def test_list_status_and_missing_records(self):
        with tempfile.TemporaryDirectory() as directory:
            store = RecognitionMemory(directory)
            identifier = store.add_candidate(candidate())
            self.assertEqual(len(store.list_records(status="PSEUDO_LABEL")), 1)
            store.correct(identifier, "camera")
            self.assertEqual(store.list_records(status="PSEUDO_LABEL"), [])
            self.assertEqual(len(store.list_records(status="USER_CONFIRMED")), 1)
            with self.assertRaises(KeyError):
                store.correct("missing", "camera")
            self.assertFalse(store.delete("missing"))


class RecognitionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = RecognitionMemory(self.root / "private")
        self.image = np.zeros((24, 32, 3), np.uint8)
        self.image[4:16, 3:18] = (12, 34, 56)
        self.box = [3, 4, 18, 16]
        self.identifier = self.store.add_candidate(candidate())

    def tearDown(self):
        self.temp.cleanup()

    def verify(self):
        self.store.correct(self.identifier, "camera")

    def save(self, **kwargs):
        return self.store.save_training_sample(self.identifier, self.image, self.box,
                                              consent=True, bbox_verified=True, **kwargs)

    def test_no_consent_writes_no_training_image_even_for_verified_label(self):
        self.verify()
        with self.assertRaises(PermissionError):
            self.store.save_training_sample(self.identifier, self.image, self.box)
        self.assertEqual(list(self.root.rglob("*.png")), [])

    def test_pseudo_label_cannot_save_training_image_even_with_consent(self):
        with self.assertRaises(ValueError):
            self.save(annotation_complete=True)
        self.assertEqual(list(self.root.rglob("*.png")), [])

    def test_class_confirmation_does_not_implicitly_verify_box(self):
        self.verify()
        with self.assertRaises(ValueError):
            self.store.save_training_sample(self.identifier, self.image, self.box, consent=True)
        self.assertEqual(list(self.root.rglob("*.png")), [])

    def test_incomplete_annotation_can_be_saved_but_not_exported_for_training(self):
        self.verify()
        sample = self.save()
        self.assertFalse(sample["export_eligible"])
        exported = self.store.export_training(self.root / "export", class_map={"camera": 0})
        self.assertEqual(exported["samples"], [])
        self.assertEqual(exported["skipped"][0]["reason"], "invalid_or_incomplete_annotation")
        self.assertFalse(exported["training_started"])

    def test_save_and_export_yolo_boxes_without_overwriting_or_training(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        self.assertTrue((self.store.directory / sample["image_path"]).exists())
        exported = self.store.export_training(self.root / "export", class_map={"camera": 0})
        self.assertEqual(len(exported["samples"]), 1)
        item = exported["samples"][0]
        label = self.root / "export" / "labels" / item["split"] / (sample["sample_id"] + ".txt")
        self.assertEqual(label.read_text().split()[0], "0")
        self.assertAlmostEqual(float(label.read_text().split()[1]), (3+18)/2/32)
        self.assertFalse(exported["training_started"])
        self.assertFalse(exported["model_weights_modified"])
        self.assertFalse(exported["cross_user_sharing_authorized"])
        self.assertFalse(exported["ready_for_training"])
        with self.assertRaises(FileExistsError):
            self.store.export_training(self.root / "export", class_map={"camera": 0})

    def test_invalid_boxes_and_changed_source_pixels_are_rejected(self):
        self.verify()
        for bbox in ([0, 0, 0, 2], [-1, 2, 4, 6], [1, 2, 40, 6], [1, 2, 3], [1, 2, 3, float("nan")]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                self.store.save_training_sample(self.identifier, self.image, bbox, consent=True, bbox_verified=True)
        identifier = self.store.add_candidate(candidate(source_frame_sha256="0"*64))
        self.store.correct(identifier, "camera")
        with self.assertRaises(ValueError):
            self.store.save_training_sample(identifier, self.image, self.box, consent=True, bbox_verified=True)
        self.assertEqual(list(self.root.rglob("*.png")), [])

    def test_correcting_again_quarantines_saved_old_labels(self):
        self.verify()
        self.save(annotation_complete=True)
        self.store.correct(self.identifier, "cell phone")
        saved = self.store.list_training_samples()[0]
        self.assertFalse(saved["valid"])
        self.assertEqual(saved["invalidation_reason"], "recognition_label_changed")
        exported = self.store.export_training(self.root / "export", class_map={"camera": 0, "cell phone": 1})
        self.assertEqual(exported["samples"], [])

    def test_delete_memory_and_training_samples_are_separate_explicit_actions(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        image = self.store.directory / sample["image_path"]
        self.assertTrue(self.store.delete(self.identifier))
        self.assertTrue(image.exists())
        self.assertFalse(self.store.list_training_samples()[0]["valid"])
        self.assertTrue(self.store.delete_training_sample(sample["sample_id"]))
        self.assertFalse(image.exists())
        self.assertEqual(self.store.list_training_samples(), [])

    def test_delete_samples_with_memory_only_removes_owned_files(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        unrelated = self.store.samples_directory / "do_not_delete.txt"
        unrelated.write_text("keep")
        self.store.delete(self.identifier, delete_samples=True)
        self.assertTrue(unrelated.exists())
        self.assertFalse((self.store.directory / sample["image_path"]).exists())

    def test_tampered_dataset_path_does_not_delete_outside_private_samples(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        outside = self.root / "keep.png"
        outside.write_bytes(b"keep")
        tampered = dict(sample, image_path=str(outside))
        with closing(sqlite3.connect(str(self.store.database_path))) as db:
            db.execute("UPDATE training_samples SET payload=? WHERE id=?", (json.dumps(tampered), sample["sample_id"]))
            db.commit()
        with self.assertRaises(ValueError):
            self.store.delete_training_sample(sample["sample_id"])
        self.assertEqual(outside.read_bytes(), b"keep")

    def test_changed_training_image_requires_review_before_export(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        (self.store.directory / sample["image_path"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.store.export_training(self.root / "export", class_map={"camera": 0})
        self.assertFalse((self.root / "export").exists())

    def test_additional_annotations_require_human_review(self):
        self.verify()
        with self.assertRaises(ValueError):
            self.save(annotation_complete=True, annotations=[{"class_name": "bottle", "bbox_xyxy": [1, 1, 3, 3]}])
        sample = self.save(annotation_complete=True, annotations=[{"class_name": "bottle",
                           "bbox_xyxy": [1, 1, 3, 3], "human_verified": True}])
        self.assertEqual(len(sample["annotations"]), 2)
        result = self.store.export_training(self.root / "export", class_map={"camera": 0})
        self.assertEqual(result["samples"], [])
        self.assertEqual(result["skipped"][0]["reason"], "class_missing_from_explicit_taxonomy")

    def test_explicit_class_map_retains_original_class_ids(self):
        self.verify()
        self.save(annotation_complete=True)
        with self.assertRaises(ValueError):
            self.store.export_training(self.root / "bad", class_map={"camera": 0, "person": 1},
                                       base_class_names=["person"])
        with self.assertRaises(ValueError):
            self.store.export_training(self.root / "bad", class_map={"camera": 0, "person": 0})
        result = self.store.export_training(self.root / "good", class_map={"person": 0, "camera": 1},
                                            base_class_names=["person"])
        self.assertEqual(result["class_map"], {"person": 0, "camera": 1})

    def test_same_source_sessions_and_explicit_groups_never_leak_across_splits(self):
        self.verify()
        # Different group names in one source session must still share a split.
        self.save(annotation_complete=True, group_id="g1", environment_id="old")
        self.save(annotation_complete=True, group_id="g2", environment_id="new")
        second = self.store.add_candidate(candidate(session="s2", frame_id=20))
        self.store.correct(second, "camera")
        # Linking the second session to g2 joins the entire connected group.
        self.store.save_training_sample(second, self.image, self.box, consent=True, bbox_verified=True,
                                        annotation_complete=True, group_id="g2")
        result = self.store.export_training(self.root / "export", class_map={"camera": 0})
        self.assertEqual(len(result["samples"]), 3)
        self.assertEqual(len({sample["split"] for sample in result["samples"]}), 1)
        self.assertFalse(result["ready_for_training"])

    def test_explicit_retention_preview_and_cleanup_of_training_data(self):
        self.verify()
        sample = self.save(annotation_complete=True)
        future = datetime.now(timezone.utc) + timedelta(days=31)
        plan = self.store.cleanup(now=future, include_training=True)
        self.assertEqual(plan["sample_ids"], [sample["sample_id"]])
        self.assertEqual(len(self.store.list_training_samples()), 1)
        self.store.cleanup(now=future, include_training=True, dry_run=False)
        self.assertEqual(self.store.list_training_samples(), [])
        self.assertIsNone(self.store.get(self.identifier))

    def test_missing_session_or_scene_prevents_unsafe_dataset_split(self):
        for extra in ({"session_id": ""}, {"scene_id": ""}):
            identifier = self.store.add_candidate(candidate(**extra))
            self.store.correct(identifier, "camera")
            with self.assertRaises(ValueError):
                self.store.save_training_sample(identifier, self.image, self.box, consent=True, bbox_verified=True)


if __name__ == "__main__":
    unittest.main()
