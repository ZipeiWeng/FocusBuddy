from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.verification_taxonomy_review import derive_review, prepare_box_review
from data_collection.Camera.verification_runtime import project_categories
from data_collection.Camera.verification_independent_review import evaluate, mark_complete
from tests.test_verification_independent_review import fixture


def labelled_fixture(root):
    root, source = fixture(root)
    manifest = json.loads((root / "review_manifest.json").read_text(encoding="utf-8"))
    boxes = ([5, 5, 45, 35], [60, 10, 75, 50], [10, 50, 30, 75], [80, 60, 99, 79])
    names = ("laptop", "plastic water bottle", "uncertain", "no_object")
    manifest["candidates"] = [{"candidate_id": f"D{i+1}", "source_id": "D", "bbox_xyxy": box} for i, box in enumerate(boxes)]
    (root / "review_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    labels = {f"D{i+1}": {"source": "human", "label": name, "object_name": name, "reviewer": "human-user",
        "source_image_sha256": source["image_sha256"], "source_frame_sha256": source["source_frame_sha256"],
        "bbox_xyxy": box, "reviewed_at_utc": "2099-01-01T00:00:01Z"} for i, (box, name) in enumerate(zip(boxes, names))}
    (root / "human_labels.json").write_text(json.dumps({"labels": labels, "audit": []}), encoding="utf-8")
    return root, source


class FixedTaxonomyReviewTests(unittest.TestCase):
    def test_new_memory_corrections_keep_raw_names_and_use_fixed_categories(self):
        from data_collection.Camera.recognition_memory import RecognitionMemory
        with tempfile.TemporaryDirectory() as tmp:
            store = RecognitionMemory(tmp)
            identifier = store.add_candidate({"taxonomy_version": TAXONOMY_VERSION,
                "ai_result": {"object_class": "laptop"}})
            original = store.get(identifier)
            self.assertEqual(original["object_class"], "monitor")
            self.assertEqual(original["raw_ai_object_class"], "laptop")
            self.assertEqual(original["verification_status"], "PSEUDO_LABEL")
            corrected = store.correct(identifier, "DJI Osmo Pocket 4p")
            self.assertEqual(corrected["object_class"], "camera")
            self.assertEqual(corrected["label_zh"], "相机")
            self.assertEqual(corrected["original_user_name"], "DJI Osmo Pocket 4p")
            self.assertEqual(corrected["original_evidence"], original["original_evidence"])
            self.assertFalse(corrected["bbox_verified"])

    def test_both_sides_are_projected_in_a_new_report_without_changing_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = labelled_fixture(Path(tmp) / "old")
            before = {p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}
            result = derive_review(root, output_parent=Path(tmp) / "new")
            out = Path(result["directory"])
            labels = json.loads((out / "mapped_human_labels.json").read_text(encoding="utf-8"))["labels"]
            self.assertEqual(labels["D1"]["label"], "monitor")
            self.assertEqual(labels["D1"]["object_name"], "显示器")
            self.assertEqual(labels["D1"]["raw_object_name"], "laptop")
            self.assertFalse(labels["D1"]["bbox_verified"])
            self.assertEqual(result["metrics"]["Local"]["positive_correct"], 2)
            self.assertEqual(result["metrics"]["Local"]["positive_candidates"], 2)
            self.assertEqual(result["metrics"]["Local"]["human_uncertain_excluded"], 1)
            self.assertEqual(result["metrics"]["Local"]["negative_abstention"], 1)
            self.assertFalse(result["trained"])
            self.assertEqual({p.name: p.read_bytes() for p in root.iterdir() if p.is_file()}, before)

    def test_changed_source_or_label_provenance_cannot_be_projected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = labelled_fixture(Path(tmp) / "old")
            payload = json.loads((root / "human_labels.json").read_text(encoding="utf-8"))
            payload["labels"]["D1"]["bbox_xyxy"] = [0, 0, 5, 5]
            (root / "human_labels.json").write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provenance"):
                derive_review(root, output_parent=Path(tmp) / "new")
            self.assertFalse((Path(tmp) / "new").exists())

    def test_failed_ai_is_not_resurrected_by_category_merging(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = labelled_fixture(Path(tmp) / "old")
            payload = json.loads((root / "review_manifest.json").read_text(encoding="utf-8"))
            payload["sources"][0]["ai_status"] = "error"
            (root / "review_manifest.json").write_text(json.dumps(payload), encoding="utf-8")
            result = derive_review(root)
            self.assertEqual(result["metrics"]["AI"]["positive_correct"], 0)
            self.assertEqual(result["metrics"]["AI"]["positive_unknown"], 2)

    def test_prefilled_training_review_is_pending_and_cannot_be_used_as_independent_test_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, _ = labelled_fixture(Path(tmp) / "old")
            created = prepare_box_review(root, output_parent=Path(tmp) / "training")
            path = Path(created["directory"]) / "independent_ground_truth.json"
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertFalse(value["sources"][0]["complete"])
            self.assertFalse(value["sources"][0]["objects"][0]["bbox_reviewed"])
            self.assertEqual(value["sources"][0]["objects"][0]["class_name"], "monitor")
            mark_complete(created["directory"], "D", confirmed=True)
            value = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(all(o["bbox_reviewed"] for o in value["sources"][0]["objects"]))
            with self.assertRaisesRegex(ValueError, "independent test"):
                evaluate(created["directory"], {"Local": (root, "local_only")})

    def test_public_projection_keeps_raw_evidence_uncertainty_and_mobile_separation(self):
        raw = {"status": "unknown", "object_class": None, "candidate_class": "DJI Osmo Pocket 4p",
            "observed_objects": [{"object_class": "laptop", "uncertainty": .1}, {"object_class": "phone screen", "uncertainty": .9}],
            "local_evidence": [{"class_name": "tv", "confidence": .9}]}
        before = deepcopy(raw)
        out = project_categories(raw, TAXONOMY_VERSION)
        self.assertEqual(raw, before)
        self.assertEqual(out["status"], "unknown")
        self.assertIsNone(out["canonical_object_class"])
        self.assertEqual(out["canonical_candidate_class"], "camera")
        self.assertEqual(out["observed_objects"][0]["object_class"], "laptop")
        self.assertEqual(out["observed_objects"][0]["canonical_object_class"], "monitor")
        self.assertEqual(out["observed_objects"][1]["canonical_object_class"], "cell phone")
        self.assertEqual(out["observed_objects"][1]["uncertainty"], .9)
        self.assertEqual(out["local_evidence"], raw["local_evidence"])

    def test_display_alias_changes_are_not_new_visual_class_conflicts(self):
        from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig
        from data_collection.Camera.verification_provider import MockVisionProvider
        from tests import test_verification_engine as core
        provider = MockVisionProvider(); clock = core.Clock()
        engine = AdaptiveVerificationEngine(VerificationConfig(enabled=True, taxonomy_version=TAXONOMY_VERSION,
            phone_absence_check=False, hand_key_items_check=False, allow_unexplained_regions=False), provider, clock=clock)
        try:
            for frame_id, name in ((1, "tv"), (2, "laptop")):
                values = list(core.inputs(frame_id))
                values[2]["raw_detections"][0].update(class_name=name, confidence=.95)
                result = engine.process(*values)
                clock.now += .2
                item = next(o for o in result["objects"] if o["scope"] == "object")
                self.assertEqual(item["object_class"], "monitor")
                self.assertFalse(item["decision"]["factors"]["class_conflict"])
                self.assertEqual(values[2]["raw_detections"][0]["class_name"], name)
            self.assertEqual(provider.calls, [])
        finally:
            engine.close()


if __name__ == "__main__":
    unittest.main()
