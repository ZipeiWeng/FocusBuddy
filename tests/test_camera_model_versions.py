"""Baseline isolation with tiny synthetic weight bytes; no model loading."""
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera.camera_model_versions import freeze_baseline,prepare_enhanced,verify_baseline


class ModelVersionTests(unittest.TestCase):
    def test_separate_candidate_memory_and_weights_cannot_change_frozen_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"yolo.pt";source.write_bytes(b"original model fixture")
            frozen=freeze_baseline(source,root/"versions")
            branch=prepare_enhanced(frozen["manifest_path"],root/"versions")
            source.write_bytes(b"new candidate fixture, never deployed")
            self.assertEqual(Path(frozen["model_path"]).read_bytes(),b"original model fixture")
            self.assertEqual(verify_baseline(frozen["manifest_path"])["sha256"],branch["base_model_sha256"])
            self.assertFalse(branch["training_started"])
            self.assertIsNone(branch["candidate_model_path"])
            self.assertFalse(Path(branch["memory_root"]).exists())
            self.assertFalse(frozen["recognition_memory_enabled"])
            self.assertFalse(frozen["new_training_data_enabled"])

    def test_snapshot_is_idempotent_and_tampering_is_rejected_not_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"base.pt";source.write_bytes(b"baseline fixture")
            result=freeze_baseline(source,root/"versions")
            self.assertFalse(freeze_baseline(source,root/"versions")["created"])
            Path(result["model_path"]).write_bytes(b"corrupted fixture")
            with self.assertRaises(ValueError):verify_baseline(result["manifest_path"])
            with self.assertRaises(ValueError):freeze_baseline(source,root/"versions")


if __name__=="__main__":unittest.main()
