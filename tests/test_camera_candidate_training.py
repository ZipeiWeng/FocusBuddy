"""Synthetic reviewed pixels and fake checkpoints; never train or use a device/API."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from data_collection.Camera import camera_candidate_training as training
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_model_versions import freeze_baseline


class CandidateTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = local_path(self.tmp.name)
        original = self.root / "yolo26m.pt"
        original.write_bytes(b"original immutable model fixture")
        self.baseline = freeze_baseline(original, self.root / "versions")
        self.dataset = self.root / "reviewed"
        self.dataset.mkdir()
        self.classes = {name: i for i, name in enumerate(training.COCO_NAMES)}
        self.classes["camera"] = 80
        self.samples = []
        for i, split in enumerate(("train", "val", "test")):
            identifier = split + "_sample"
            image_path = self.dataset / "images" / split / (identifier + ".png")
            label_path = self.dataset / "labels" / split / (identifier + ".txt")
            image_path.parent.mkdir(parents=True)
            label_path.parent.mkdir(parents=True)
            image = Image.new("RGB", (8, 8), (50 + i, 80 + i, 100 + i))
            stream = BytesIO(); image.save(stream, format="PNG")
            encoded = stream.getvalue(); image_path.write_bytes(encoded)
            source_hash = sha256(bytes((100 + i, 80 + i, 50 + i)) * 64).hexdigest()
            sample = {"sample_id": identifier, "user_id": "test_user", "split": split,
                "session_id": "session_" + split, "group_id": "group_" + split,
                "source_frame_sha256": source_hash, "width": 8, "height": 8,
                "image_sha256": sha256(encoded).hexdigest(), "verification_status": "USER_CONFIRMED",
                "valid": True, "export_eligible": True, "annotation_complete": True,
                "bbox_verified": True, "sample_consent": True,
                "annotations": [{"class_name": "person", "bbox_xyxy": [1, 1, 6, 6]}]}
            label_path.write_bytes(training._labels(sample, self.classes))
            sample["label_sha256"] = sha256(label_path.read_bytes()).hexdigest()
            self.samples.append(sample)
        self.manifest = {"schema_version": "recognition_training_export_v1", "user_id": "test_user",
            "class_map": self.classes, "samples": self.samples, "ready_for_training": True,
            "split_counts": {"train": 1, "val": 1, "test": 1}}
        self.config = {"path": str(self.dataset), "train": "images/train", "val": "images/val",
            "test": "images/test", "names": {str(i): name for name, i in self.classes.items()}}
        self.write_metadata()

    def write_metadata(self):
        (self.dataset / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        (self.dataset / "dataset.yaml").write_text(json.dumps(self.config), encoding="utf-8")

    def prepare(self, **kwargs):
        return training.prepare_training(self.baseline["manifest_path"], self.dataset / "dataset.yaml",
                                         self.root / "candidates", pilot=True, **kwargs)

    def fake_factory(self, *, wrong_names=False, fail=False, call_log=None):
        expected = {i: name for name, i in self.classes.items()}
        def factory(path):
            if call_log is not None:
                call_log.append(path)
            class FakeYolo:
                names = {0: "incorrect"} if wrong_names else expected
                def train(inner, **kwargs):
                    if fail:
                        raise RuntimeError("synthetic trainer failure")
                    self.assertFalse(kwargs["resume"])
                    self.assertFalse(kwargs["amp"])
                    self.assertEqual(kwargs["workers"], 0)
                    self.assertEqual(kwargs["device"], "cpu")
                    self.assertTrue(local_path(kwargs["data"]).is_relative_to(local_path(kwargs["project"])))
                    with self.assertRaisesRegex(RuntimeError, "Network access"):
                        socket.create_connection(("example.com", 443))
                    checkpoint = local_path(kwargs["project"]) / kwargs["name"] / "weights" / "best.pt"
                    checkpoint.parent.mkdir(parents=True)
                    checkpoint.write_bytes(b"different candidate checkpoint fixture")
                    return SimpleNamespace()
            return FakeYolo()
        return factory

    def execute(self, plan, factory):
        fake_torch = SimpleNamespace(get_num_threads=lambda: 2, set_num_threads=lambda count: None)
        with patch.dict("sys.modules", {"torch": fake_torch}):
            return training.execute_training(plan["directory"], yolo_factory=factory)

    def test_prepare_only_never_loads_model_or_writes_baseline(self):
        before = Path(self.baseline["model_path"]).read_bytes()
        with patch.object(training, "_load_yolo", side_effect=AssertionError("must not load")):
            prepared = self.prepare()
        self.assertFalse(prepared["training_started"])
        self.assertEqual(prepared["sample_count"], 3)
        plan = json.loads(local_path(prepared["plan"]).read_text())
        self.assertTrue(plan["class_expansion"])
        self.assertEqual(before, Path(self.baseline["model_path"]).read_bytes())
        self.assertFalse((local_path(prepared["directory"]) / "training_dataset").exists())
        self.assertFalse((local_path(prepared["directory"]) / "runtime_settings").exists())

    def test_bad_original_pixel_hash_rejected(self):
        self.samples[0]["source_frame_sha256"] = "0" * 64
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "human-reviewed original"):
            self.prepare()

    def test_changed_or_missing_image_label_rejected(self):
        label = self.dataset / "labels/train/train_sample.txt"
        label.write_bytes(b"0 0.1 0.1 0.1 0.1\n")
        with self.assertRaisesRegex(ValueError, "YOLO label"):
            self.prepare()
        label.unlink()
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            self.prepare()

    def test_pseudo_labels_unverified_boxes_and_missing_consent_rejected(self):
        sample = self.samples[0]
        for key, value in (("verification_status", "PSEUDO_LABEL"), ("bbox_verified", False),
                           ("annotation_complete", False), ("sample_consent", False)):
            original = sample[key]
            sample[key] = value; self.write_metadata()
            with self.assertRaises(ValueError): self.prepare()
            sample[key] = original

    def test_group_or_session_leakage_rejected(self):
        for field in ("session_id", "group_id"):
            original = self.samples[1][field]
            self.samples[1][field] = self.samples[0][field]; self.write_metadata()
            with self.assertRaisesRegex(ValueError, "leaked"): self.prepare()
            self.samples[1][field] = original

    def test_coco_ids_cannot_be_reordered(self):
        self.classes["person"], self.classes["bicycle"] = 1, 0
        self.config["names"] = {str(i): name for name, i in self.classes.items()}
        self.write_metadata()
        with self.assertRaisesRegex(ValueError, "COCO 80"):
            self.prepare()

    def test_empty_validation_and_unreviewed_extra_image_rejected(self):
        self.samples[1]["split"] = "train"; self.write_metadata()
        with self.assertRaises(ValueError): self.prepare()
        self.samples[1]["split"] = "val"; self.write_metadata()
        (self.dataset / "images/train/extra.webp").write_bytes(b"not reviewed")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            self.prepare()

    def test_download_yaml_and_baseline_output_are_rejected(self):
        self.config["download"] = "https://example.com/data.zip"; self.write_metadata()
        with self.assertRaisesRegex(ValueError, "downloads"):
            self.prepare()
        del self.config["download"]; self.write_metadata()
        with self.assertRaisesRegex(ValueError, "frozen weights"):
            training.prepare_training(self.baseline["manifest_path"], self.dataset / "dataset.yaml",
                Path(self.baseline["manifest_path"]).parent, pilot=True)

    def test_small_dataset_requires_explicit_pilot(self):
        with self.assertRaisesRegex(ValueError, "--pilot"):
            training.prepare_training(self.baseline["manifest_path"], self.dataset / "dataset.yaml", self.root / "candidates")

    def test_execute_registers_distinct_local_candidate_and_keeps_inputs(self):
        prepared = self.prepare()
        paths = [p for p in self.dataset.rglob("*") if p.is_file()]
        original = {str(path): path.read_bytes() for path in paths}
        baseline_bytes = Path(self.baseline["model_path"]).read_bytes()
        calls = []
        result = self.execute(prepared, self.fake_factory(call_log=calls))
        self.assertEqual(len(calls), 2)
        self.assertTrue(result["training_completed"])
        self.assertNotEqual(result["parent_model_sha256"], result["candidate_model_sha256"])
        self.assertFalse(result["automatically_deployed"])
        self.assertFalse(result["accuracy_improvement_established"])
        self.assertEqual(original, {str(path): path.read_bytes() for path in paths})
        self.assertEqual(baseline_bytes, Path(self.baseline["model_path"]).read_bytes())
        with self.assertRaises(FileExistsError):
            self.execute(prepared, self.fake_factory())

    def test_failed_trainer_never_registers_candidate(self):
        prepared = self.prepare()
        with self.assertRaisesRegex(RuntimeError, "synthetic trainer failure"):
            self.execute(prepared, self.fake_factory(fail=True))
        directory = local_path(prepared["directory"])
        self.assertFalse((directory / "candidate_manifest.json").exists())
        failure = json.loads((directory / "failure.json").read_text())
        self.assertFalse(failure["candidate_registered"])
        self.assertFalse(failure["baseline_weights_modified"])

    def test_changed_prepared_labels_prevent_execution(self):
        prepared = self.prepare()
        (self.dataset / "labels/train/train_sample.txt").write_text("changed", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.execute(prepared, self.fake_factory())
        self.assertFalse((local_path(prepared["directory"]) / "execution_claim.json").exists())

    def test_wrong_checkpoint_class_mapping_never_registered(self):
        prepared = self.prepare()
        with self.assertRaisesRegex(ValueError, "checkpoint class IDs"):
            self.execute(prepared, self.fake_factory(wrong_names=True))
        self.assertFalse((local_path(prepared["directory"]) / "candidate_manifest.json").exists())

    def test_windows_crlf_labels_remain_valid_but_hashes_are_exact(self):
        label = self.dataset / "labels/train/train_sample.txt"
        label.write_bytes(label.read_bytes().replace(b"\n", b"\r\n"))
        self.samples[0]["label_sha256"] = sha256(label.read_bytes()).hexdigest()
        self.write_metadata()
        self.assertEqual(training.validate_dataset(self.dataset / "dataset.yaml", pilot=True)["sample_count"], 3)

    def make_parent(self):
        directory = self.root / "completed_parent"; directory.mkdir()
        checkpoint = directory / "best.pt"; checkpoint.write_bytes(b"completed parent model fixture")
        manifest = {"schema_version": "camera_trained_candidate_v1", "training_started": True,
            "training_completed": True, "baseline_manifest": self.baseline["manifest_path"],
            "baseline_weights_modified": False,
            "parent_model_sha256": self.baseline["sha256"], "candidate_model_path": str(checkpoint),
            "candidate_model_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "dataset": {"classes": dict(self.classes)}}
        path = directory / "candidate_manifest.json"; path.write_text(json.dumps(manifest), encoding="utf-8")
        return path, checkpoint

    def test_child_initializes_from_real_parent_but_keeps_root_v0(self):
        parent, checkpoint = self.make_parent()
        self.classes["speaker"] = 81
        self.config["names"] = {str(i): name for name, i in self.classes.items()}
        self.write_metadata()
        prepared = self.prepare(parent_candidate_manifest=parent)
        plan = json.loads(local_path(prepared["plan"]).read_text())
        self.assertEqual(plan["baseline_sha256"], self.baseline["sha256"])
        self.assertEqual(plan["parent_model_sha256"], sha256(checkpoint.read_bytes()).hexdigest())
        calls = []
        result = self.execute(prepared, self.fake_factory(call_log=calls))
        self.assertEqual(local_path(calls[0]), local_path(checkpoint))
        self.assertEqual(result["parent_model_sha256"], plan["parent_model_sha256"])
        self.assertEqual(result["baseline_sha256"], self.baseline["sha256"])
        resolved = training.resolve_training_parent(self.baseline["manifest_path"],
            local_path(prepared["directory"]) / "candidate_manifest.json")
        self.assertEqual(resolved["parent_class_names"][-2:], ["camera", "speaker"])

    def test_parent_class_reordering_and_checkpoint_tampering_are_rejected(self):
        parent, checkpoint = self.make_parent()
        del self.classes["camera"]; self.classes["speaker"] = 80; self.classes["camera"] = 81
        self.config["names"] = {str(i): name for name, i in self.classes.items()}; self.write_metadata()
        with self.assertRaisesRegex(ValueError, "parent class IDs"):
            self.prepare(parent_candidate_manifest=parent)
        del self.classes["camera"]; del self.classes["speaker"]; self.classes["camera"] = 80
        self.config["names"] = {str(i): name for name, i in self.classes.items()}; self.write_metadata()
        prepared = self.prepare(parent_candidate_manifest=parent)
        checkpoint.write_bytes(b"changed parent model")
        with self.assertRaisesRegex(ValueError, "checkpoint is missing or changed"):
            self.execute(prepared, self.fake_factory())

    def test_parent_lineage_cannot_claim_untrained_or_cyclic_ancestor(self):
        parent, _ = self.make_parent()
        value = json.loads(parent.read_text()); value["training_completed"] = False
        parent.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "genuinely completed"):
            self.prepare(parent_candidate_manifest=parent)
        value["training_completed"] = True; value["parent_candidate_manifest"] = str(parent)
        parent.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "cyclic"):
            self.prepare(parent_candidate_manifest=parent)

    def test_legacy_v1_plan_without_new_parent_fields_still_executes(self):
        prepared = self.prepare(); path = local_path(prepared["plan"])
        plan = json.loads(path.read_text())
        for key in ("baseline_sha256", "parent_candidate_manifest", "parent_candidate_manifest_sha256", "parent_class_names"):
            plan.pop(key)
        path.write_text(json.dumps(plan), encoding="utf-8")
        result = self.execute(prepared, self.fake_factory())
        self.assertEqual(result["baseline_sha256"], self.baseline["sha256"])


if __name__ == "__main__":
    unittest.main()
