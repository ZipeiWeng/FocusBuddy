"""Synthetic local annotation quality checks; no UI, camera, API or training."""
from datetime import datetime, timedelta
import json
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.recognition_training_readiness import audit
from data_collection.Camera.verification_box_audit import audit_box_review, write_report
from data_collection.Camera.verification_independent_review import create_dataset, mark_complete, save_object
from tests.test_verification_independent_review import fixture, load


def prepare(root):
    source, _ = fixture(Path(root)/"old")
    directory = Path(create_dataset(source)["directory"])
    payload = load(directory)
    payload.update(purpose="training_box_review", taxonomy_version=TAXONOMY_VERSION)
    (directory/"independent_ground_truth.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


class BoxAuditTests(unittest.TestCase):
    def test_edited_frames_are_not_implicitly_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "laptop")
            report = audit_box_review(directory)
            self.assertFalse(report["sources"][0]["metadata_import_eligible"])
            self.assertIn("FRAME_NOT_CONFIRMED", report["summary"]["issue_counts"])
            mark_complete(directory, "D", confirmed=True)
            report = audit_box_review(directory)
            self.assertTrue(report["sources"][0]["training_export_eligible"])
            self.assertEqual(report["sources"][0]["issues"], [])

    def test_overlapping_aliases_are_flagged_without_deleting_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "laptop")
            save_object(directory, "D", [10,10,40,30], "tv")
            mark_complete(directory, "D", confirmed=True)
            before = (directory/"independent_ground_truth.json").read_bytes()
            report = write_report(directory)
            self.assertEqual(report["summary"]["issue_counts"], {"POSSIBLE_DUPLICATE_OBJECT": 1})
            self.assertFalse(report["sources"][0]["metadata_import_eligible"])
            self.assertEqual(before, (directory/"independent_ground_truth.json").read_bytes())
            self.assertTrue(Path(report["directory"], "report_zh.md").is_file())
            self.assertEqual(audit(directory)["eligible_unique_images"], 0)

    def test_uncertainty_is_metadata_only_and_not_training_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "monitor")
            save_object(directory, "D", [60,10,75,50], visibility="occluded")
            mark_complete(directory, "D", confirmed=True)
            quality = audit_box_review(directory)["sources"][0]
            self.assertTrue(quality["metadata_import_eligible"])
            self.assertFalse(quality["training_export_eligible"])
            self.assertEqual(audit(directory)["eligible_unique_images"], 0)

    def test_changed_source_and_unreviewed_candidates_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "monitor")
            mark_complete(directory, "D", confirmed=True)
            payload = load(directory)
            payload["sources"][0]["objects"][0]["bbox_reviewed"] = False
            (directory/"independent_ground_truth.json").write_text(json.dumps(payload))
            quality = audit_box_review(directory)
            self.assertIn("UNREVIEWED_VISIBLE_BOX", quality["summary"]["issue_counts"])
            (directory/payload["sources"][0]["image_path"]).write_bytes(b"changed")
            quality = audit_box_review(directory)
            self.assertIn("SOURCE_INTEGRITY_ERROR", quality["summary"]["issue_counts"])

    def test_real_multiple_objects_of_different_classes_do_not_trigger_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "monitor")
            save_object(directory, "D", [10,10,40,30], "phone")
            mark_complete(directory, "D", confirmed=True)
            self.assertTrue(audit_box_review(directory)["sources"][0]["training_export_eligible"])

    def test_historical_microsecond_confirmation_order_is_accepted_but_later_edit_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = prepare(tmp)
            save_object(directory, "D", [5,5,45,35], "monitor")
            mark_complete(directory, "D", confirmed=True)
            payload = load(directory); source = payload["sources"][0]; obj = source["objects"][0]
            complete = datetime.fromisoformat(source["completeness_at_utc"])
            obj["bbox_reviewed_at_utc"] = (complete+timedelta(microseconds=30)).isoformat()
            (directory/"independent_ground_truth.json").write_text(json.dumps(payload))
            self.assertTrue(audit_box_review(directory)["sources"][0]["metadata_import_eligible"])
            obj["updated_at_utc"] = (complete+timedelta(seconds=10)).isoformat()
            (directory/"independent_ground_truth.json").write_text(json.dumps(payload))
            self.assertFalse(audit_box_review(directory)["sources"][0]["metadata_import_eligible"])


if __name__ == "__main__":
    unittest.main()
