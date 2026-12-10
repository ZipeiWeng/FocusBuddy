"""Fixed project text vocabulary tests without an encoder or detector model."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera import camera_object_taxonomy
from data_collection.Camera.camera_text_prompt_experiment import (
    frozen_vocabulary, run_experiment, fixed_tile_boxes, mapped_view_records, ORIGIN,
)
from tests.test_camera_visual_prompt_experiment import review
from tests.test_live_pipeline_evaluation import write_csv, OPERATIONAL_CONTRACT


class FakeTextBackend:
    instances = []
    version = "synthetic"
    dependency_provenance = {}
    text_preparation_seconds = 0.

    def __init__(self, checkpoint, encoder, classes, **_):
        self.classes = list(classes)
        self.embeddings = np.ones((1, len(classes), 8), dtype=np.float32)
        self.raw = [{"bbox_xyxy": [1., 2., 22., 25.], "class_name": classes[0], "class_id": 0,
            "confidence": .9, "provider_origin": ORIGIN, "label_source": "PROJECT_TAXONOMY_TEXT_CONDITIONED_MODEL"}]
        self.instances.append(self)
        self.shapes = []

    def predict(self, pixels):
        self.shapes.append(pixels.shape[:2])
        return self.raw, {"inference": 0.}


class TextPromptExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.development = self.root / "development"
        review(self.development, "development-session", [180], training=False)
        self.checkpoint, self.encoder = self.root / "yoloe-26s-seg.pt", self.root / "mobileclip2_b.ts"
        self.checkpoint.write_bytes(b"checkpoint" * 200)
        self.encoder.write_bytes(b"encoder" * 200)
        FakeTextBackend.instances.clear()

    def test_vocabulary_comes_from_all_project_entities_not_frame_labels(self):
        value = frozen_vocabulary()
        expected = [name for name in camera_object_taxonomy.CLASSES if name not in ("other", "uncertain", "no_object")]
        self.assertEqual(value["classes"], expected)
        self.assertFalse(value["development_labels_used"])
        self.assertEqual(value["sha256"], frozen_vocabulary()["sha256"])

    def test_physical_aliases_preserve_raw_classes_and_fixed_projection(self):
        value = frozen_vocabulary("physical-aliases")
        for name in ("computer monitor", "laptop computer", "television", "desktop computer"):
            self.assertIn(name, value["classes"])
            self.assertEqual(value["raw_prompt_to_canonical"][name], "monitor")
        self.assertIn("computer mouse", value["classes"])
        extended = frozen_vocabulary("prior-request-extension")
        self.assertEqual(extended["classes"][-3:], ["speaker", "circuit board", "electronic components"])
        self.assertNotIn("mirro", extended["classes"])

    def test_fake_run_does_not_learn_words_from_development_annotations(self):
        path = self.development / "independent_ground_truth.json"
        value = json.loads(path.read_bytes())
        value["sources"][0]["objects"][0]["class_name"] = "new_development_only_label"
        path.write_text(json.dumps(value), encoding="utf-8")
        before = path.read_bytes(), self.checkpoint.read_bytes(), self.encoder.read_bytes()
        result = run_experiment(self.development, self.checkpoint, self.encoder, self.root / "output", backend_factory=FakeTextBackend)
        model = FakeTextBackend.instances[0]
        self.assertNotIn("new_development_only_label", model.classes)
        saved = json.loads((Path(result["directory"]) / "raw_predictions.json").read_bytes())
        self.assertEqual(saved["sources"][0]["raw_model_detections"], model.raw)
        self.assertEqual(saved["provider_origin"], ORIGIN)
        self.assertFalse(saved["configuration"]["weight_training"])
        self.assertEqual((path.read_bytes(), self.checkpoint.read_bytes(), self.encoder.read_bytes()), before)

    def test_saved_common_comparison_retains_text_origin_not_cloud_or_visual(self):
        source = json.loads((self.development / "independent_ground_truth.json").read_bytes())["sources"][0]
        identity = {key: source[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
        prediction = {"class_name": "bottle", "bbox_xyxy": [1., 2., 22., 25.], "confidence": .6, "source": "local", "accepted": True}
        current = {**identity, "contract": OPERATIONAL_CONTRACT, "local_predictions": [prediction], "effective_predictions": [deepcopy(prediction)]}
        baseline = self.root / "baseline.csv"
        write_csv(baseline, [current])
        result = run_experiment(self.development, self.checkpoint, self.encoder, self.root / "output",
            baseline_evidence_csv=baseline, backend_factory=FakeTextBackend)
        saved = json.loads((Path(result["directory"]) / "fusion_vs_frozen_yolo_common_dedup.json").read_bytes())
        self.assertEqual(saved["candidate_provider_origin"], ORIGIN)
        self.assertIn("taxonomy_text", saved["policy_labels"]["effective_predictions"])
        self.assertEqual(saved["observations"][0]["effective_predictions"][0]["source"], ORIGIN)

    def test_missing_encoder_never_constructs_backend(self):
        self.encoder.unlink()
        with self.assertRaisesRegex(ValueError, "existing official MobileCLIP2"):
            run_experiment(self.development, self.checkpoint, self.encoder, self.root / "output", backend_factory=FakeTextBackend)
        self.assertFalse(FakeTextBackend.instances)

    def test_m_checkpoint_is_named_as_m_in_saved_candidates_and_derived_policies(self):
        model = self.root / "yoloe-26m-seg.pt"
        model.write_bytes(b"m-checkpoint" * 200)
        source = json.loads((self.development / "independent_ground_truth.json").read_bytes())["sources"][0]
        identity = {key: source[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
        baseline = self.root / "baseline.csv"
        write_csv(baseline, [{**identity, "contract": OPERATIONAL_CONTRACT, "local_predictions": [], "effective_predictions": []}])
        result = run_experiment(self.development, model, self.encoder, self.root / "output",
            baseline_evidence_csv=baseline, backend_factory=FakeTextBackend)
        saved = json.loads((Path(result["directory"]) / "raw_predictions.json").read_bytes())
        self.assertTrue(saved["checkpoint"]["path"].endswith("yoloe-26m-seg.pt"))
        self.assertEqual(saved["sources"][0]["candidate_predictions"][0]["model_name"], "yoloe-26m-seg.pt")
        derived = json.loads((Path(result["directory"]) / "candidate_vs_frozen_yolo_common_dedup.json").read_bytes())
        self.assertEqual(derived["observations"][0]["effective_predictions"][0]["model_name"], "yoloe-26m-seg.pt")

    def test_fixed_tiles_follow_frame_size_and_keep_raw_mapping_and_border_flags(self):
        self.assertEqual(fixed_tile_boxes(300, 240), [[0, 0, 200, 160], [100, 0, 300, 160],
            [0, 80, 200, 240], [100, 80, 300, 240]])
        raw = [{"bbox_xyxy": [10., 20., 50., 60.], "confidence": .9, "class_name": "camera"},
               {"bbox_xyxy": [0., 10., 20., 40.], "confidence": .9, "class_name": "camera"}]
        original = deepcopy(raw)
        mapped = mapped_view_records(raw, [100, 80, 300, 240], view_id="tile_4", is_tile=True)
        self.assertEqual(raw, original)
        self.assertEqual(mapped[0]["bbox_xyxy"], raw[0]["bbox_xyxy"])
        self.assertEqual(mapped[0]["source_bbox_xyxy"], [110., 100., 150., 140.])
        self.assertTrue(mapped[0]["candidate_view_eligible"])
        self.assertTrue(mapped[1]["tile_border_contact"])
        self.assertFalse(mapped[1]["candidate_view_eligible"])
        full = mapped_view_records(raw, [0, 0, 300, 240], view_id="whole", is_tile=False)
        self.assertTrue(full[1]["candidate_view_eligible"])

    def test_fixed_view_run_keeps_all_raw_but_excludes_only_tile_border_candidates(self):
        result = run_experiment(self.development, self.checkpoint, self.encoder, self.root / "output",
            vocabulary_mode="prior-request-extension", tiling="fixed", backend_factory=FakeTextBackend)
        model = FakeTextBackend.instances[0]
        self.assertEqual(model.shapes, [(64, 64), (43, 43), (43, 43), (43, 43), (43, 43)])
        saved = json.loads((Path(result["directory"]) / "raw_predictions.json").read_bytes())
        row = saved["sources"][0]
        self.assertEqual(len(row["raw_model_detections"]), 5)
        self.assertEqual(len(row["candidate_predictions"]), 1)
        self.assertEqual(row["candidate_tile_border_exclusions"], 4)
        self.assertEqual(row["candidate_predictions"][0]["detection_source"], "yoloe_taxonomy_text_whole_frame")
        self.assertTrue(all(view["raw_model_detections"] == model.raw for view in row["inference_views"]))


if __name__ == "__main__":
    unittest.main()
