"""Independent manual object GT: synthetic pixels only; no camera/API/UI opened."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.verification_independent_review import (
    create_dataset, delete_object, display_box_to_source, evaluate, mark_complete, save_object)


def fixture(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(123).integers(0, 256, (80, 100, 3), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", pixels); assert ok
    data = encoded.tobytes(); (root / "original.png").write_bytes(data)
    source = {"source_id": "D", "session_id": "session", "frame_id": 7, "sample_id": "sample-7",
        "timestamp_utc": "2099-01-01T00:00:00Z", "source_frame_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
        "image_sha256": hashlib.sha256(data).hexdigest(), "frame_width": 100, "frame_height": 80,
        "image_path": "original.png", "local_detections": [
            {"class_name": "tv", "confidence": .99, "bbox_xyxy": [5, 5, 45, 35]},
            {"class_name": "bottle", "confidence": .8, "bbox_xyxy": [60, 10, 75, 50]}],
        "ai_status": "confirmed_candidate", "ai_structured_response_usable": True,
        "ai_observed_objects": [
            {"object_class": "laptop", "uncertainty": .1, "visibility": "visible", "source_bbox_xyxy": [5, 5, 45, 35]},
            {"object_class": "bottle", "uncertainty": .1, "visibility": "visible", "source_bbox_xyxy": [60, 10, 75, 50]},
            {"object_class": None, "candidate_class": "phone", "uncertainty": .8, "visibility": "uncertain", "source_bbox_xyxy": [10, 50, 30, 75]}]}
    review = {"sources": [source], "candidates": [{"candidate_id": "D1", "bbox_xyxy": [5, 5, 45, 35]}],
        "comparison_source_ids": ["D"], "old_score": 47}
    (root / "review_manifest.json").write_text(json.dumps(review), encoding="utf-8")
    (root / "human_labels.json").write_bytes(b'{"old": "immutable human labels"}')
    return root, source


def load(directory):
    return json.loads((Path(directory) / "independent_ground_truth.json").read_text(encoding="utf-8"))


class IndependentReviewTests(unittest.TestCase):
    def test_drag_coordinate_conversion_uses_actual_resized_dimensions(self):
        self.assertEqual(display_box_to_source((999,749),(0,0),(320,240),(999,749)), [0.,0.,320,240])
        self.assertEqual(display_box_to_source((-8,-9),(1200,800),(320,240),(999,749)), [0.,0.,320,240])
        box = display_box_to_source((99.9,74.9),(499.5,374.5),(320,240),(999,749))
        for actual, expected in zip(box, (32,24,160,120)):
            self.assertAlmostEqual(actual, expected)

    def test_create_has_no_prediction_anchors_and_does_not_change_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, source = fixture(Path(tmp)/"old")
            old = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
            created = create_dataset(root, source_ids=["D"], output_parent=Path(tmp)/"new")
            directory = Path(created["directory"]); value = load(directory)
            self.assertEqual(value["sources"][0]["objects"], [])
            self.assertFalse(value["sources"][0]["complete"])
            self.assertNotIn("candidates", value)
            self.assertNotIn("local_detections", value["sources"][0])
            self.assertNotIn("ai_observed_objects", value["sources"][0])
            self.assertEqual((directory/value["sources"][0]["image_path"]).read_bytes(), old["original.png"])
            self.assertEqual(value["sources"][0]["source_frame_sha256"], source["source_frame_sha256"])
            self.assertEqual({p.name:p.read_bytes() for p in root.iterdir() if p.is_file()}, old)
            self.assertNotEqual(create_dataset(root, output_parent=Path(tmp)/"new")["directory"], str(directory))

    def test_draw_edit_delete_requires_reconfirmation_and_preserves_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            item = save_object(directory, "D", [4, 5, 44, 36], "laptop computer")
            mark_complete(directory, "D", confirmed=True)
            self.assertTrue(load(directory)["sources"][0]["complete"])
            changed = save_object(directory, "D", [5, 5, 45, 35], "laptop", object_id=item["object_id"])
            self.assertEqual(changed["object_id"], item["object_id"])
            self.assertFalse(load(directory)["sources"][0]["complete"])
            self.assertEqual(len(load(directory)["sources"][0]["objects"]), 1)
            save_object(directory, "D", [10, 50, 30, 75], visibility="occluded")
            save_object(directory, "D", [60, 10, 75, 50], visibility="uncertain")
            delete_object(directory, "D", item["object_id"])
            self.assertEqual(len(load(directory)["sources"][0]["objects"]), 2)
            self.assertEqual(len(load(directory)["audit"]), 6)
            with self.assertRaises(ValueError): mark_complete(directory, "D")
            with self.assertRaises(ValueError): save_object(directory, "D", [-1, 0, 20, 20], "phone")
            with self.assertRaises(ValueError): save_object(directory, "D", [0, 0, 20, 20], "unknown")

    def test_semantics_separated_from_localization_unknown_and_misses_not_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            save_object(directory, "D", [5, 5, 45, 35], "laptop")
            save_object(directory, "D", [60, 10, 75, 50], "bottle")
            save_object(directory, "D", [10, 50, 30, 75], "phone")
            mark_complete(directory, "D", confirmed=True)
            before = Path(directory,"independent_ground_truth.json").read_bytes()
            result = evaluate(directory, {"Local": (root,"local_only"), "AI": (root,"ai_corrected")})
            local, ai = result["metrics"]["Local"], result["metrics"]["AI"]
            self.assertEqual(local["visible_ground_truth"], 3)
            self.assertAlmostEqual(local["localization_coverage"], 2/3)
            self.assertEqual(local["semantic_accuracy_given_localization"], .5)
            self.assertEqual((local["true_positive"],local["false_positive"],local["false_negative"]), (1,1,2))
            self.assertEqual((ai["true_positive"],ai.get("false_positive",0),ai["false_negative"]), (2,0,1))
            self.assertEqual(ai["ground_truth_unknown"], 1)
            self.assertAlmostEqual(ai["correctly_localized_and_classified_rate"], 2/3)
            self.assertEqual(ai["semantic_accuracy_given_localization"], 1.)
            self.assertTrue(Path(result["directory"],"objects.csv").exists())
            self.assertIn("不继承模型候选框", Path(result["directory"],"report.md").read_text(encoding="utf-8"))
            self.assertEqual(Path(directory,"independent_ground_truth.json").read_bytes(), before)

    def test_occlusion_uncertainty_and_negative_acceptance_remain_audited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            save_object(directory, "D", [5, 5, 45, 35], visibility="occluded")
            save_object(directory, "D", [60, 10, 75, 50], visibility="no_object")
            save_object(directory, "D", [10, 50, 30, 75], visibility="uncertain")
            mark_complete(directory, "D", confirmed=True)
            result = evaluate(directory, {"Local": (root,"local_only")})["metrics"]["Local"]
            self.assertEqual(result.get("visible_ground_truth",0), 0)
            self.assertIsNone(result["recall"])
            self.assertEqual(result["occluded_regions"], 1)
            self.assertEqual(result["uncertain_regions"], 1)
            self.assertEqual(result["accepted_predictions_on_occluded_regions"], 1)
            self.assertEqual(result["predictions_excluded_by_human_uncertainty"], 1)
            self.assertEqual(result["accepted_predictions_on_no_object_regions"], 1)
            self.assertEqual(result["false_positive"], 1)

    def test_identity_or_changed_pixels_fail_closed_and_incomplete_is_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, source = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            with self.assertRaises(ValueError): evaluate(directory, {"Local":(root,"local_only")})
            save_object(directory,"D",[5,5,45,35],"laptop"); mark_complete(directory,"D",confirmed=True)
            original = (root/"review_manifest.json").read_bytes()
            wrong = json.loads(original); wrong["sources"][0]["frame_id"] = 8
            (root/"review_manifest.json").write_text(json.dumps(wrong),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"exact annotated source"): evaluate(directory,{"Local":(root,"local_only")})
            (root/"review_manifest.json").write_bytes(original)
            (root/source["image_path"]).write_bytes(b"invalid changed PNG")
            with self.assertRaisesRegex(ValueError,"hash"): evaluate(directory,{"Local":(root,"local_only")})

    def test_one_prediction_cannot_match_two_manually_drawn_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            save_object(directory,"D",[5,5,45,35],"laptop")
            save_object(directory,"D",[6,5,46,35],"laptop")
            mark_complete(directory,"D",confirmed=True)
            ai = evaluate(directory,{"AI":(root,"ai_corrected")})["metrics"]["AI"]
            self.assertEqual(ai["visible_ground_truth"],2)
            self.assertEqual(ai["geometry_matched"],1)
            self.assertEqual(ai["true_positive"],1)
            self.assertEqual(ai["false_negative"],1)

    def test_failed_ai_cannot_reuse_clear_objects_and_unknowns_remain_false_negatives(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = fixture(Path(tmp)/"old")
            directory = create_dataset(root)["directory"]
            save_object(directory,"D",[5,5,45,35],"laptop"); mark_complete(directory,"D",confirmed=True)
            manifest = json.loads((root/"review_manifest.json").read_text(encoding="utf-8"))
            manifest["sources"][0]["ai_status"] = "error"
            (root/"review_manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            original = (root/"review_manifest.json").read_bytes()
            ai = evaluate(directory,{"AI":(root,"ai_corrected")})["metrics"]["AI"]
            self.assertEqual(ai["ai_unavailable_source_frames"],1)
            self.assertEqual(ai.get("true_positive",0),0)
            self.assertEqual(ai["false_negative"],1)
            self.assertEqual(ai["ground_truth_unknown"],1)
            self.assertEqual(ai["correctly_localized_and_classified_rate"],0.)
            self.assertEqual((root/"review_manifest.json").read_bytes(),original)


if __name__ == "__main__":
    unittest.main()
