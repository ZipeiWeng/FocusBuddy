"""Real synthetic PNGs verify human provenance and split-safe local export."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.camera_reviewed_training_export import export_reviewed_dataset
from data_collection.Camera.camera_candidate_training import COCO_NAMES


BASE = list(COCO_NAMES)
EARLIER = "2026-12-09T00:00:00+00:00"
CONFIRMED = "2026-12-09T00:00:01+00:00"


def write_review(root, index, name="monitor", *, training=False):
    directory = root / ("review_" + str(index)); directory.mkdir()
    image = np.full((24, 32, 3), 20 + index * 20, np.uint8)
    image[4:14, 5:20] = (40, 70, 100 + index)
    ok, encoded = cv2.imencode(".png", image); assert ok
    raw = encoded.tobytes(); (directory / "original.png").write_bytes(raw)
    obj = {"object_id": "box_" + str(index), "class_name": name,
        "bbox_xyxy": [5., 4., 20., 14.], "visibility": "visible",
        "reviewer": "human_gui", "updated_at_utc": EARLIER}
    if training:
        obj.update(bbox_reviewed=True, bbox_reviewed_at_utc=CONFIRMED)
    source = {"source_id": "F" + str(index), "session_id": "session_" + str(index),
        "frame_id": index, "sample_id": "sample_" + str(index), "timestamp_utc": EARLIER,
        "frame_width": 32, "frame_height": 24, "image_path": "original.png",
        "source_frame_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
        "image_sha256": hashlib.sha256(raw).hexdigest(), "objects": [obj],
        "complete": True, "completeness_reviewer": "human_gui", "completeness_at_utc": CONFIRMED}
    value = {"schema_version": "independent_object_ground_truth_v1", "class_scope": None,
        "purpose": "training_box_review" if training else "live_pipeline_evaluation",
        "taxonomy_version": TAXONOMY_VERSION,
        "annotation_method": "human_drawn_on_original_pixels_without_model_predictions",
        "sources": [source]}
    path = directory / "independent_ground_truth.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return {"review_directory": str(directory), "source_ids": [source["source_id"]],
        "split": ("train", "val", "test")[index], "environment_id": "unverified_" + str(index)}


def change(selection, modify):
    path = Path(selection["review_directory"]) / "independent_ground_truth.json"
    value = json.loads(path.read_text(encoding="utf-8")); modify(value)
    path.write_text(json.dumps(value), encoding="utf-8")


def selections(root):
    return [write_review(root, 0, "monitor", training=True),
            write_review(root, 1, "mirro"), write_review(root, 2, "person")]


class ReviewedTrainingExportTests(unittest.TestCase):
    def test_without_explicit_consent_creates_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root); output = root / "exports"
            with self.assertRaises(PermissionError):
                export_reviewed_dataset(chosen, BASE, output_parent=output)
            self.assertFalse(output.exists())

    def test_valid_original_human_boxes_export_fixed_ids_and_literal_new_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            before = {str(path): path.read_bytes() for path in root.rglob("*") if path.is_file()}
            result = export_reviewed_dataset(chosen, BASE, output_parent=root / "exports", consent=True)
            directory = Path(result["directory"])
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(result["split_counts"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual({name: manifest["class_map"][name] for name in BASE}, dict(zip(BASE, range(80))))
            self.assertEqual(manifest["class_map"]["mirro"], 80)
            self.assertEqual(manifest["class_map"]["monitor"], 81)
            self.assertNotIn("mirror", manifest["class_map"])
            self.assertFalse(manifest["training_started"]); self.assertFalse(manifest["final_acceptance_eligible"])
            self.assertTrue(manifest["pilot"])
            for sample in manifest["samples"]:
                self.assertEqual(sample["verification_status"], "HUMAN_VERIFIED")
                self.assertTrue(sample["bbox_verified"]); self.assertTrue(sample["sample_consent"])
                image = (directory / sample["image_path"]).read_bytes()
                labels = (directory / sample["label_path"]).read_bytes()
                self.assertEqual(hashlib.sha256(image).hexdigest(), sample["image_sha256"])
                self.assertEqual(hashlib.sha256(labels).hexdigest(), sample["label_sha256"])
                self.assertIn(b"0.39062500 0.37500000 0.46875000 0.41666667", labels)
            for path, raw in before.items(): self.assertEqual(Path(path).read_bytes(), raw)
            dataset = json.loads((directory / "dataset.yaml").read_text(encoding="utf-8"))
            self.assertEqual(dataset["path"], str(directory))
            self.assertEqual(hashlib.sha256((directory / "dataset.yaml").read_bytes()).hexdigest(), manifest["dataset_yaml_sha256"])
            self.assertEqual(result["api_calls"], 0)

    def test_explicit_alias_is_recorded_without_overwriting_original_label(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            result = export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True,
                                             class_aliases={"mirro": "mirror"})
            manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
            self.assertIn("mirror", manifest["class_map"]); self.assertNotIn("mirro", manifest["class_map"])
            annotation = manifest["samples"][1]["annotations"][0]
            self.assertEqual(annotation["original_class_name"], "mirro")
            self.assertEqual(annotation["class_name"], "mirror")
            self.assertEqual(manifest["class_aliases"], {"mirro": "mirror"})

    def test_expanded_parent_retains_all_its_extra_ids_and_only_appends_new_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);chosen=selections(root);parent_names=BASE+["camera","speaker"]
            result=export_reviewed_dataset(chosen,parent_names,output_parent=root/"out",consent=True)
            manifest=json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(manifest["class_map"]["camera"],80)
            self.assertEqual(manifest["class_map"]["speaker"],81)
            self.assertEqual(manifest["class_map"]["mirro"],82)
            self.assertEqual(manifest["class_map"]["monitor"],83)
            self.assertEqual(manifest["base_class_names"],parent_names)

    def test_pending_training_box_or_wrong_source_schema_never_exports(self):
        for kind in ("pending", "quick", "pseudo", "unlocalized", "not_complete", "scope"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); chosen = selections(root); output = root / "out"
                def modify(value):
                    source = value["sources"][0]; obj = source["objects"][0]
                    if kind == "pending": obj["bbox_reviewed"] = False
                    elif kind == "quick": value["schema_version"] = "camera_quick_category_review_v1"
                    elif kind == "pseudo": obj["verification_status"] = "PSEUDO_LABEL"
                    elif kind == "unlocalized": obj["bbox_xyxy"] = None; obj["unlocalized_pending"] = True
                    elif kind == "not_complete": source["complete"] = False
                    else: value["class_scope"] = ["monitor"]
                change(chosen[0], modify)
                with self.assertRaises(ValueError):
                    export_reviewed_dataset(chosen, BASE, output_parent=output, consent=True)
                self.assertFalse(output.exists())

    def test_uncertain_and_annotation_edit_after_confirmation_are_rejected(self):
        for kind in ("uncertain", "late", "no_human_method", "empty"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); chosen = selections(root)
                def modify(value):
                    source = value["sources"][0]
                    if kind == "uncertain": source["objects"][0]["visibility"] = "occluded"
                    elif kind == "late": source["objects"][0]["updated_at_utc"] = "2026-12-09T00:00:05+00:00"
                    elif kind == "empty": source["objects"] = []
                    else: value["annotation_method"] = "AI_inferred_boxes"
                change(chosen[1], modify)
                with self.assertRaises(ValueError):
                    export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True)
                self.assertFalse((root / "out").exists())

    def test_corrupt_original_is_not_copied(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            image = Path(chosen[1]["review_directory"]) / "original.png"; image.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True)
            self.assertFalse((root / "out").exists())

    def test_session_or_connected_group_leakage_cannot_cross_splits(self):
        for connection in ("session", "group"):
            with self.subTest(connection=connection), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp); chosen = selections(root)
                if connection == "session":
                    change(chosen[1], lambda value: value["sources"][0].update(session_id="session_0"))
                else:
                    chosen[0]["group_id"] = "connected"; chosen[1]["group_id"] = "connected"
                with self.assertRaisesRegex(ValueError, "session/group leakage"):
                    export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True)
                self.assertFalse((root / "out").exists())

    def test_same_image_from_renamed_session_is_still_cross_split_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            first_dir = Path(chosen[0]["review_directory"]); second_dir = Path(chosen[1]["review_directory"])
            (second_dir / "original.png").write_bytes((first_dir / "original.png").read_bytes())
            first = json.loads((first_dir / "independent_ground_truth.json").read_text())["sources"][0]
            change(chosen[1], lambda value: value["sources"][0].update(
                image_sha256=first["image_sha256"], source_frame_sha256=first["source_frame_sha256"]))
            with self.assertRaisesRegex(ValueError, "Identical original images"):
                export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True)

    def test_same_split_identical_source_is_deduplicated_but_conflicting_labels_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            duplicate = deepcopy(chosen[0]); chosen.append(duplicate)
            result = export_reviewed_dataset(chosen, BASE, output_parent=root / "out", consent=True)
            manifest = json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
            self.assertEqual(result["images"], 3)
            self.assertEqual(len(manifest["duplicate_sources_skipped"]), 1)
            copy_directory = root / "conflicting_review"
            shutil.copytree(chosen[1]["review_directory"], copy_directory)
            conflicting = deepcopy(chosen[1]); conflicting["review_directory"] = str(copy_directory)
            change(conflicting, lambda value: value["sources"][0]["objects"][0].update(class_name="bottle"))
            with self.assertRaisesRegex(ValueError, "conflicting human annotations"):
                export_reviewed_dataset(chosen + [conflicting], BASE, output_parent=root / "bad", consent=True)

    def test_export_can_be_validated_by_actual_candidate_training_gate_without_loading_a_model(self):
        from data_collection.Camera.camera_candidate_training import COCO_NAMES, validate_dataset
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            result = export_reviewed_dataset(chosen, COCO_NAMES, output_parent=root / "exports", consent=True)
            validated = validate_dataset(result["dataset_yaml"], pilot=True)
            self.assertEqual(validated["sample_count"], 3)
            self.assertEqual(validated["split_counts"], {"train": 1, "val": 1, "test": 1})
            self.assertEqual(validated["classes"]["tv"], 62)
            self.assertEqual(validated["classes"]["laptop"], 63)
            self.assertEqual(validated["classes"]["monitor"], 81)
            self.assertEqual(validated["test_scope"], "development_only_not_unseen_generalisation")

    def test_missing_split_original_id_alias_and_output_location_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); chosen = selections(root)
            for names, aliases, selected, output in (
                (BASE[:-1], None, chosen, root / "bad1"),
                (BASE, {"person": "human"}, chosen, root / "bad2"),
                (BASE, None, chosen[:2], root / "bad3"),
                (BASE, None, chosen, Path(chosen[0]["review_directory"]) / "out"),
            ):
                with self.assertRaises(ValueError):
                    export_reviewed_dataset(selected, names, output_parent=output, consent=True, class_aliases=aliases)
                self.assertFalse(output.exists())


if __name__ == "__main__": unittest.main()
