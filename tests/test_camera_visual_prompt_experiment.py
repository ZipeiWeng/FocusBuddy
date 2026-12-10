"""Local visual-reference experiment provenance tests, without actual models."""
from copy import deepcopy
import hashlib
import csv
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.camera_visual_prompt_experiment import run_experiment, select_references
from data_collection.Camera.evaluate_live_pipeline import EVIDENCE_FIELDS, OPERATIONAL_CONTRACT


STAMP = "2026-12-08T20:00:00+00:00"


def review(root, session, levels, *, training, include_uncertain=False):
    root.mkdir(parents=True)
    (root / "originals").mkdir()
    sources = []
    for index, level in enumerate(levels):
        pixels = np.full((64, 64, 3), level, dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels)
        assert ok
        data = encoded.tobytes()
        filename = f"originals/{index}.png"
        (root / filename).write_bytes(data)
        objects = [{"object_id": f"bottle-{index}", "class_name": "bottle", "visibility": "visible",
            "bbox_xyxy": [2, 2, 20 + index * 5, 20 + index * 5], "reviewer": "human",
            "updated_at_utc": STAMP, "bbox_reviewed": True, "bbox_reviewed_at_utc": STAMP}]
        if include_uncertain:
            objects.append({"object_id": f"hidden-{index}", "class_name": "camera", "visibility": "occluded",
                "bbox_xyxy": [25, 25, 60, 60], "reviewer": "human", "updated_at_utc": STAMP})
        sources.append({"source_id": f"source-{index}", "session_id": session, "frame_id": index,
            "sample_id": f"{session}-{index}", "timestamp_utc": STAMP,
            "source_frame_sha256": hashlib.sha256(pixels.tobytes()).hexdigest(),
            "image_sha256": hashlib.sha256(data).hexdigest(), "image_path": filename,
            "frame_width": 64, "frame_height": 64, "objects": objects,
            "complete": True, "completeness_reviewer": "human", "completeness_at_utc": STAMP})
    payload = {"schema_version": "independent_object_ground_truth_v1", "taxonomy_version": "focusbuddy_camera_objects_v1",
        "purpose": "training_box_review" if training else "live_pipeline_evaluation", "sources": sources, "class_scope": None}
    path = root / "independent_ground_truth.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


class FakeBackend:
    version = "synthetic"
    instances = []

    def __init__(self, checkpoint, **kwargs):
        self.extracted, self.predicted, self.classes = [], [], []
        self.raw = [{"bbox_xyxy": [1., 2., 22., 25.], "confidence": .9, "class_id": 0,
            "class_name": "bottle", "provider_origin": "local_yoloe_visual_reference",
            "label_source": "USER_REFERENCE_CONDITIONED_MODEL", "is_ground_truth": False},
            {"bbox_xyxy": [25., 25., 50., 50.], "confidence": .1, "class_id": 0,
            "class_name": "bottle", "provider_origin": "local_yoloe_visual_reference",
            "label_source": "USER_REFERENCE_CONDITIONED_MODEL", "is_ground_truth": False}]
        self.instances.append(self)

    def extract_reference(self, pixels, box):
        self.extracted.append((int(pixels[0, 0, 0]), list(box)))
        return np.ones((1, 1, 8), dtype=np.float32)

    def set_reference_classes(self, names, embeddings):
        self.classes, self.shape = list(names), embeddings.shape

    def predict(self, pixels):
        self.predicted.append(int(pixels[0, 0, 0]))
        return self.raw, {"inference": 1.}


class VisualReferenceExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.old, self.new = self.root / "old", self.root / "new"
        review(self.old, "old-session", [20, 40], training=True, include_uncertain=True)
        review(self.new, "new-session", [180, 200], training=False)
        self.checkpoint = self.root / "yoloe-26s-seg.pt"
        self.checkpoint.write_bytes(b"synthetic-checkpoint" * 100)
        FakeBackend.instances.clear()

    def test_largest_visible_verified_reference_only_and_stable_order(self):
        _, _, _, references = select_references(self.old)
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0]["source_id"], "source-1")
        self.assertEqual(references[0]["class_name"], "bottle")
        self.assertEqual(references[0]["label_source"], "USER_REFERENCE")

    def test_reference_and_dev_session_reuse_rejected_before_backend(self):
        path = self.new / "independent_ground_truth.json"
        payload = json.loads(path.read_bytes())
        for source in payload["sources"]:
            source["session_id"] = "old-session"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sessions must be disjoint"):
            run_experiment(self.old, self.new, self.checkpoint, self.root / "out", backend_factory=FakeBackend)
        self.assertFalse(FakeBackend.instances)

    def test_same_pixels_cannot_cross_session_split(self):
        path = self.new / "independent_ground_truth.json"
        payload = json.loads(path.read_bytes())
        old = json.loads((self.old / "independent_ground_truth.json").read_bytes())["sources"][0]
        (self.new / payload["sources"][0]["image_path"]).write_bytes((self.old / old["image_path"]).read_bytes())
        payload["sources"][0].update(image_sha256=old["image_sha256"], source_frame_sha256=old["source_frame_sha256"])
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "same pixels"):
            run_experiment(self.old, self.new, self.checkpoint, self.root / "out", backend_factory=FakeBackend)
        self.assertFalse(FakeBackend.instances)

    def test_fake_run_keeps_raw_predictions_labels_weights_and_source_roles(self):
        old_before = (self.old / "independent_ground_truth.json").read_bytes()
        new_before = (self.new / "independent_ground_truth.json").read_bytes()
        checkpoint_before = self.checkpoint.read_bytes()
        result = run_experiment(self.old, self.new, self.checkpoint, self.root / "out", backend_factory=FakeBackend)
        backend = FakeBackend.instances[0]
        self.assertEqual(backend.extracted, [(40, [2., 2., 25., 25.])])
        self.assertEqual(backend.predicted, [180, 200])
        self.assertEqual((backend.classes, backend.shape), (["bottle"], (1, 1, 8)))
        saved = json.loads((Path(result["directory"]) / "raw_predictions.json").read_bytes())
        self.assertEqual(saved["sources"][0]["raw_model_detections"], backend.raw)
        self.assertEqual(len(saved["sources"][0]["candidate_predictions"]), 1)
        self.assertEqual(len(backend.raw), 2)
        self.assertFalse(saved["configuration"]["weight_training"])
        self.assertFalse(saved["development"]["physical_environment_independence_established"])
        self.assertEqual(saved["api_calls"], 0)
        self.assertEqual((self.old / "independent_ground_truth.json").read_bytes(), old_before)
        self.assertEqual((self.new / "independent_ground_truth.json").read_bytes(), new_before)
        self.assertEqual(self.checkpoint.read_bytes(), checkpoint_before)

    def test_unreviewed_reference_box_is_not_used(self):
        path = self.old / "independent_ground_truth.json"
        payload = json.loads(path.read_bytes())
        for source in payload["sources"]:
            source["objects"][0]["bbox_reviewed"] = False
        path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No verified visible"):
            select_references(self.old)

    def test_common_dedup_and_fusion_preserve_raw_origins_and_frozen_baseline(self):
        payload = json.loads((self.new / "independent_ground_truth.json").read_bytes())
        csv_path = self.root / "baseline.csv"
        baseline_predictions = [{"class_name": "remote", "confidence": .8, "bbox_xyxy": [1., 2., 22., 25.],
            "source": "local", "accepted": True, "model_name": "frozen-yolo.pt", "detection_source": "left_hand_roi"}]
        with csv_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=EVIDENCE_FIELDS)
            writer.writeheader()
            for source in payload["sources"]:
                identity = {key: source[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
                current = {**identity, "contract": OPERATIONAL_CONTRACT,
                    "local_predictions": deepcopy(baseline_predictions), "effective_predictions": deepcopy(baseline_predictions),
                    "raw_local_predictions": deepcopy(baseline_predictions)}
                writer.writerow({"schema_version": "camera_verification_v1", **{key: identity[key] for key in
                    ("session_id", "frame_id", "sample_id", "timestamp_utc")}, "event_type": "observation", "status": "enabled",
                    "evidence_json": json.dumps({"current_predictions": current})})
        result = run_experiment(self.old, self.new, self.checkpoint, self.root / "out",
            baseline_evidence_csv=csv_path, backend_factory=FakeBackend)
        directory = Path(result["directory"])
        raw = json.loads((directory / "raw_predictions.json").read_bytes())
        self.assertEqual(raw["sources"][0]["frozen_recorded_current_predictions"]["local_predictions"], baseline_predictions)
        fusion = json.loads((directory / "fusion_vs_frozen_yolo_common_dedup.json").read_bytes())
        self.assertTrue(fusion["baseline_dedup_idempotent_every_frame"])
        self.assertFalse(fusion["cross_backend_confidences_calibrated"])
        self.assertEqual(fusion["observations"][0]["local_predictions"][0]["class_name"], "remote control")
        selected = fusion["observations"][0]["effective_predictions"]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["class_name"], "bottle")
        self.assertEqual(selected[0]["source"], "local_yoloe_visual_reference")
        self.assertEqual(selected[0]["model_name"], "yoloe-26s-seg.pt")
        self.assertNotIn(selected[0]["source"], ("ai", "ai_cache", "openai"))


if __name__ == "__main__":
    unittest.main()
