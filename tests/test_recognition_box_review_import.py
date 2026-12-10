"""Synthetic human box-review bridge tests; no model, API, or training."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_memory_cli import main


class BoxReviewImportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); self.review = self.root / "review"; self.review.mkdir()
        self.image = np.random.default_rng(11).integers(0, 256, (40, 60, 3), dtype=np.uint8)
        _, png = cv2.imencode(".png", self.image); data = png.tobytes()
        (self.review / "original.png").write_bytes(data)
        self.source = {"source_id": "A", "session_id": "original-session", "frame_id": 7,
            "sample_id": "sample-seven", "timestamp_utc": "2026-12-08T00:00:00Z", "image_path": "original.png",
            "image_sha256": hashlib.sha256(data).hexdigest(), "source_frame_sha256": hashlib.sha256(self.image.tobytes()).hexdigest(),
            "frame_width": 60, "frame_height": 40, "complete": True, "completeness_reviewer": "human",
            "completeness_at_utc": "2026-12-08T01:02:00Z", "objects": [
                self.obj("a1", "laptop", [1, 1, 20, 20]), self.obj("a2", "camera", [30, 2, 50, 25])]}
        self.payload = {"schema_version": "independent_object_ground_truth_v1", "purpose": "training_box_review",
            "taxonomy_version": TAXONOMY_VERSION, "eligible_for_independent_test_evaluation": False,
            "sources": [self.source], "audit": []}
        self.write(); self.store = RecognitionMemory(self.root / "memory")

    @staticmethod
    def obj(identifier, name, box, visibility="visible"):
        return {"object_id": identifier, "class_name": name, "bbox_xyxy": box, "visibility": visibility,
            "reviewer": "human", "bbox_reviewed": True, "updated_at_utc": "2026-12-08T01:00:00Z",
            "bbox_reviewed_at_utc": "2026-12-08T01:01:00Z", "taxonomy_version": TAXONOMY_VERSION}

    def write(self):
        (self.review / "independent_ground_truth.json").write_text(json.dumps(self.payload), encoding="utf-8")

    def test_complete_review_imports_canonical_verified_geometry_without_training_pixels(self):
        before = {p.name: p.read_bytes() for p in self.review.iterdir()}
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 2)
        records = self.store.list_records()
        self.assertEqual({r["object_class"] for r in records}, {"monitor", "camera"})
        for record in records:
            self.assertTrue(record["bbox_verified"]); self.assertTrue(record["annotation_complete"])
            self.assertEqual(record["verification_status"], "USER_CONFIRMED")
            self.assertFalse(record["is_ai_pseudo_label"]); self.assertFalse(record["training_started"])
            self.assertEqual(record["source_review_sha256"], hashlib.sha256(before["independent_ground_truth.json"]).hexdigest())
        self.assertEqual(self.store.list_training_samples(), [])
        self.assertFalse(result["images_saved"])
        self.assertFalse(list(self.store.directory.rglob("*.png")))
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.review.iterdir()})

    def test_incomplete_or_pending_boxes_are_not_promoted_by_import(self):
        for state in ("incomplete", "pending"):
            with self.subTest(state=state):
                self.source["complete"] = state != "incomplete"
                self.source["objects"][0]["bbox_reviewed"] = state != "pending"
                self.write(); result = self.store.import_box_review(self.review)
                self.assertEqual(result["imported_count"], 0)
                self.assertTrue(result["skipped"])
        self.assertFalse(self.store.database_path.exists())

    def test_ignored_regions_remain_provenance_and_prevent_complete_training_annotation(self):
        ignored = self.obj("a3", None, [52, 26, 59, 38], "uncertain")
        self.source["objects"].append(ignored); self.write()
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 2)
        for record in self.store.list_records():
            self.assertFalse(record["annotation_complete"])
            self.assertFalse(record["training_export_eligible"])
            self.assertEqual(record["original_evidence"]["unresolved_regions"], [ignored])
        self.assertTrue(any(s.get("object_id") == "a3" for s in result["skipped"]))

    def test_suspected_duplicates_quarantine_whole_source(self):
        twin = self.obj("a3", "monitor", [1, 1, 20, 20])
        self.source["objects"].append(twin); self.write()
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 0)
        self.assertIn("POSSIBLE_DUPLICATE_OBJECT", {i["code"] for i in result["source_reports"][0]["issues"]})
        self.assertFalse(self.store.database_path.exists())

    def test_idempotent_reimport_does_not_undo_user_correction(self):
        first = self.store.import_box_review(self.review); identifier = first["imported"][0]["record_id"]
        self.store.correct(identifier, "camera", reviewer="later-human")
        again = self.store.import_box_review(self.review)
        self.assertEqual(again["imported_count"], 0); self.assertEqual(again["duplicate_count"], 2)
        self.assertEqual(self.store.get(identifier)["object_class"], "camera")

    def test_changed_human_box_appends_evidence_and_supersedes_old_record(self):
        first = self.store.import_box_review(self.review)
        old_id = next(r["record_id"] for r in first["imported"] if r["object_id"] == "a1")
        old = self.store.get(old_id)
        self.source["objects"][0]["bbox_xyxy"] = [2, 1, 21, 20]; self.write()
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 1); self.assertEqual(result["duplicate_count"], 1)
        new = self.store.get(result["imported"][0]["record_id"])
        self.assertIn(old_id, new["supersedes_record_ids"])
        self.assertFalse(self.store.get(old_id)["valid"])
        self.assertEqual(self.store.get(old_id)["original_evidence"], old["original_evidence"])

    def test_changed_pixels_are_not_imported(self):
        (self.review / "original.png").write_bytes(b"changed")
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 0)
        self.assertFalse(self.store.database_path.exists())

    def test_unsupported_annotation_or_taxonomy_version_fails_before_storage(self):
        for key, value in (("schema_version", "invented"), ("taxonomy_version", "invented"),
                           ("purpose", "independent_test"), ("eligible_for_independent_test_evaluation", True)):
            with self.subTest(key=key):
                original = self.payload[key]; self.payload[key] = value; self.write()
                with self.assertRaises(ValueError): self.store.import_box_review(self.review)
                self.payload[key] = original
        self.write()
        with self.assertRaises(ValueError): self.store.import_box_review(self.review, taxonomy="invented")
        self.assertFalse(self.store.database_path.exists())

    def test_parallel_import_is_idempotent_and_cli_creates_metadata_only(self):
        def run(_): return RecognitionMemory(self.root / "memory").import_box_review(self.review)
        with ThreadPoolExecutor(max_workers=2) as executor: results = list(executor.map(run, range(2)))
        self.assertEqual(sum(r["imported_count"] for r in results), 2)
        output = io.StringIO()
        with redirect_stdout(output): main(["--root", str(self.root / "cli"), "import-box-review", str(self.review)])
        result = json.loads(output.getvalue())
        self.assertEqual(result["imported_count"], 2); self.assertFalse(result["training_started"])

    def test_legacy_same_action_microseconds_are_accepted_but_later_edits_are_not(self):
        for obj in self.source["objects"]:
            obj["bbox_reviewed_at_utc"] = "2026-12-08T01:02:00.000400Z"
        self.write()
        self.assertEqual(self.store.import_box_review(self.review)["imported_count"], 2)
        self.source["objects"][0]["updated_at_utc"] = "2026-12-08T01:02:00.000200Z"
        self.write()
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 0)
        self.assertEqual(len(self.store.list_records()), 2)

    def test_an_older_unseen_review_cannot_supersede_newer_human_evidence(self):
        self.store.import_box_review(self.review)
        self.source["completeness_at_utc"] = "2026-12-08T01:01:30Z"
        self.source["objects"][0]["bbox_xyxy"] = [2, 1, 21, 20]
        self.write()
        result = self.store.import_box_review(self.review)
        self.assertEqual(result["imported_count"], 0)
        self.assertTrue(any(s.get("reason") == "older_annotation_than_existing_human_review" for s in result["skipped"]))
        self.assertTrue(all(r["valid"] for r in self.store.list_records()))

    def test_deleted_metadata_can_be_reimported_and_new_session_is_suggestion_only(self):
        result = self.store.import_box_review(self.review); identifier = result["imported"][0]["record_id"]
        record = self.store.get(identifier)
        found = self.store.find_verified(record["visual_features"], scene_id=record["scene_id"],
                                         session_id="new-session", track_id="new-object")
        self.assertTrue(found[0]["suggestion_only"]); self.assertFalse(found[0]["reuse_allowed"])
        self.store.delete(identifier)
        self.assertEqual(self.store.import_box_review(self.review)["imported_count"], 1)

    def test_malformed_objects_fail_with_no_storage(self):
        self.source["objects"].append(None); self.write()
        with self.assertRaises(ValueError): self.store.import_box_review(self.review)
        self.assertFalse(self.store.database_path.exists())

    def test_deleted_object_is_withdrawn_with_revision_audit_and_training_sample_invalidated(self):
        first = self.store.import_box_review(self.review)
        identifier = next(r["record_id"] for r in first["imported"] if r["object_id"] == "a1")
        before = self.store.get(identifier)
        sample = self.store.save_training_sample(identifier, self.image, before["target_bbox_xyxy"],
            consent=True, bbox_verified=True, annotation_complete=True,
            annotations=[{"class_name": "camera", "bbox_xyxy": [30, 2, 50, 25], "human_verified": True}])
        self.source["objects"].clear(); self.source["completeness_at_utc"] = "2026-12-08T01:03:00Z"; self.write()
        result = self.store.import_box_review(self.review)
        self.assertIn(identifier, result["removed_object_record_ids"])
        after = self.store.get(identifier)
        self.assertFalse(after["valid"]); self.assertEqual(after["revision"], before["revision"] + 1)
        self.assertEqual(after["original_evidence"], before["original_evidence"])
        self.assertEqual(after["corrections"][-1]["kind"], "human_box_review_object_deleted")
        self.assertFalse(next(s for s in self.store.list_training_samples() if s["sample_id"] == sample["sample_id"])["valid"])
        again = self.store.import_box_review(self.review)
        self.assertEqual(again["removed_object_record_ids"], [])
        self.assertEqual(self.store.get(identifier)["revision"], after["revision"])

    def test_incomplete_or_corrupt_review_cannot_withdraw_missing_objects(self):
        first = self.store.import_box_review(self.review); identifiers = [r["record_id"] for r in first["imported"]]
        self.source["objects"].clear(); self.source["complete"] = False; self.write()
        self.assertEqual(self.store.import_box_review(self.review)["removed_object_record_ids"], [])
        self.assertTrue(all(self.store.get(i)["valid"] for i in identifiers))
        self.source["complete"] = True; self.source["completeness_at_utc"] = "2026-12-08T01:03:00Z"; self.write()
        (self.review / "original.png").write_bytes(b"changed")
        self.assertEqual(self.store.import_box_review(self.review)["removed_object_record_ids"], [])
        self.assertTrue(all(self.store.get(i)["valid"] for i in identifiers))


if __name__ == "__main__": unittest.main()
