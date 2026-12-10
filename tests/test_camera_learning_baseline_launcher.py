"""Learning launcher isolation with tiny weights, fake env and mocked run."""
import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera.camera_model_versions import freeze_baseline, verify_baseline
from data_collection.Camera.verification_provider import OpenAIVisionProvider
from scripts import start_camera_learning_comparison as launcher


class LearningBaselineLauncherTests(unittest.TestCase):
    def invoke(self, root, options, *, expect_failure=False):
        previous=Path.cwd()
        try:
            with patch.object(launcher,"ROOT",root), \
                 patch.dict(os.environ,{"OPENAI_API_KEY":"synthetic-test-value-not-a-credential"}), \
                 patch("data_collection.Camera.verification_trial_live.run") as run, \
                 patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("no real credential")), \
                 patch.object(OpenAIVisionProvider,"verify",side_effect=AssertionError("no API")), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                if expect_failure:
                    with self.assertRaises(ValueError):launcher.main(options)
                else:launcher.main(options)
                return run,output.getvalue()
        finally:os.chdir(previous)

    def test_prepare_without_manifest_creates_no_frozen_copy_or_run_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with patch("data_collection.Camera.camera_model_versions.freeze_baseline",side_effect=AssertionError("prepare must not copy")):
                run,text=self.invoke(root,["--allow-cloud-vision","--prepare-only","--profile","live-scene"])
            run.assert_not_called()
            value=json.loads(text)
            self.assertTrue(value["prepared_only"])
            self.assertEqual(value["api_calls"],0)
            self.assertFalse(value["camera_opened"])
            self.assertEqual(list(root.iterdir()),[])

    def test_explicit_baseline_is_verified_and_used_for_actual_mocked_run(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"original.pt";source.write_bytes(b"tiny synthetic weights")
            frozen=freeze_baseline(source,root/"versions")
            before=Path(frozen["model_path"]).read_bytes()
            run,_=self.invoke(root,["--allow-cloud-vision","--profile","live-scene",
                "--baseline-manifest",frozen["manifest_path"],"--cost-cap-usd",".77"])
            run.assert_called_once()
            args=run.call_args.args[0]
            self.assertEqual(args.model,frozen["model_path"])
            self.assertFalse(args.recognition_memory)
            self.assertEqual(args.verification_operational_policy,"local_then_ai")
            isolated=json.loads((Path(args.output_dir)/"model_isolation.json").read_text(encoding="utf-8"))
            self.assertEqual(isolated["enhanced_initial_weights_sha256"],frozen["sha256"])
            for name in ("baseline_uses_ai","baseline_reads_recognition_memory","baseline_uses_new_training_data","training_started"):
                self.assertIs(isolated[name],False)
            self.assertEqual(Path(frozen["model_path"]).read_bytes(),before)
            self.assertEqual(source.read_bytes(),b"tiny synthetic weights")

    def test_automatic_baseline_copies_tiny_original_and_switches_model_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"yolo26m.pt";source.write_bytes(b"original-only fixture")
            run,_=self.invoke(root,["--allow-cloud-vision","--cost-cap-usd",".5"])
            run.assert_called_once();args=run.call_args.args[0]
            self.assertNotEqual(Path(args.model),source)
            self.assertEqual(Path(args.model).read_bytes(),source.read_bytes())
            manifest=next((root/"data/Camera/model_versions/baseline").glob("*/baseline_manifest.json"))
            self.assertEqual(verify_baseline(manifest)["model_path"],args.model)
            isolated=json.loads((Path(args.output_dir)/"model_isolation.json").read_text(encoding="utf-8"))
            self.assertEqual(isolated["baseline"]["sha256"],verify_baseline(manifest)["sha256"])
            self.assertFalse(isolated["training_started"])

    def test_tampered_baseline_stops_prepare_and_run_before_camera_or_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);source=root/"base.pt";source.write_bytes(b"baseline fixture")
            frozen=freeze_baseline(source,root/"versions")
            Path(frozen["model_path"]).write_bytes(b"tampered fixture")
            for extra in ([],["--prepare-only"]):
                run,_=self.invoke(root,["--allow-cloud-vision","--baseline-manifest",frozen["manifest_path"],*extra],expect_failure=True)
                run.assert_not_called()
            self.assertFalse((root/"data/Camera/cameraActivityDataCollection").exists())


if __name__=="__main__":unittest.main()
