"""Opt-in live bridge, provider boundaries and historical raw-data preservation."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import live_yolo
from data_collection.Camera.verification_provider import (
    MockVisionProvider, OpenAIVisionProvider, validate_result)
from data_collection.Camera.verification_runtime import VerificationRuntime
from tests import test_camera_phase3_live as PHASE3


class ProviderTests(unittest.TestCase):
    def test_default_mock_abstains_without_credentials_network_or_image_files(self):
        provider = MockVisionProvider()
        with patch("os.environ", {}):
            result = provider.verify({"image": np.ones((20, 20, 3), np.uint8), "frame_id": 1})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["estimated_cost_usd"], 0)
        self.assertFalse(result["is_ground_truth"])
        self.assertNotIn("image", provider.calls[0])

    def test_cloud_requires_separate_consent_model_and_prices(self):
        for options in ({}, {"allow_cloud": True}, {"allow_cloud": True, "model": "test"},
                        {"allow_cloud": True, "model": "test", "input_usd_per_million": -1,
                         "output_usd_per_million": 1}):
            with self.subTest(options=options), self.assertRaises((ValueError, PermissionError)):
                OpenAIVisionProvider(**options)

    def test_structured_response_does_not_promote_uncertainty_or_missing_label(self):
        result = validate_result({"status": "confirmed_candidate", "object_class": "phone", "uncertainty": .8})
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["object_class"])
        for value in ({"status": "confirmed_candidate", "uncertainty": .1},
                      {"status": "unknown", "uncertainty": float("nan")},
                      {"status": "accepted", "uncertainty": 0}):
            with self.assertRaises(ValueError):
                validate_result(value)

    def test_opt_in_transport_only_receives_pixels_and_target_no_local_class(self):
        calls = []
        def transport(payload, key, timeout):
            calls.append(payload)
            return {"status": "completed", "model": "test-vision", "usage": {"input_tokens": 30, "output_tokens": 10},
                    "output": [{"content": [{"type": "output_text", "text": json.dumps({
                        "status": "confirmed_candidate", "object_class": "cell phone", "uncertainty": .1,
                        "reason": "Visible object outline", "hand_relation": "unclear"})}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="test-vision", input_usd_per_million=1.,
                                       output_usd_per_million=2., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-fixture-not-a-real-secret"}, clear=True):
            result = provider.verify({"image": np.ones((20, 30, 3), np.uint8), "target_bbox_in_image_xyxy": [2, 2, 10, 15],
                                      "local_evidence": [{"class_name": "private_local_label"}]})
        self.assertEqual(result["status"], "confirmed_candidate")
        self.assertEqual(result["label_status"], "PSEUDO_LABEL")
        self.assertFalse(calls[0]["store"])
        self.assertNotIn("private_local_label", json.dumps(calls[0]))
        self.assertEqual(result["usage"]["input_tokens"], 30)

    def test_missing_key_and_refusal_are_safe_unknown_and_usage_retained(self):
        provider = OpenAIVisionProvider(allow_cloud=True, model="test", input_usd_per_million=1., output_usd_per_million=2.,
            transport=lambda *a, **k: {"usage": {"input_tokens": 4}, "output": [{"content": [{"type": "refusal"}]}]})
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(provider.verify({"image": np.ones((20, 30, 3), np.uint8)})["status"], "unavailable")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}, clear=True):
            result = provider.verify({"image": np.ones((20, 30, 3), np.uint8)})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["usage"]["input_tokens"], 4)

    def test_transport_error_is_unavailable_without_retry_or_secret_logging(self):
        calls = []
        def failing(*args, **kwargs):
            calls.append(1)
            raise RuntimeError("private transport body must never be logged")
        provider = OpenAIVisionProvider(allow_cloud=True, model="test", input_usd_per_million=1.,
                                       output_usd_per_million=2., transport=failing)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}, clear=True):
            result = provider.verify({"image": np.ones((20, 30, 3), np.uint8)})
        self.assertEqual(result["status"], "unavailable")
        self.assertTrue(result["network_request_attempted"])
        self.assertIsNone(result["usage"])
        self.assertEqual(len(calls), 1)
        self.assertNotIn("private transport body", json.dumps(result))


class RuntimeTests(unittest.TestCase):
    def test_detail_views_are_explicit_bounded_and_do_not_relax_the_budget(self):
        defaults = live_yolo.get_args([])
        self.assertFalse(defaults.ai_context_crops)
        self.assertEqual(defaults.ai_max_context_crops, 2)
        mock = live_yolo.get_args(["--ai-verification", "mock", "--ai-context-crops"])
        self.assertTrue(mock.ai_context_crops)
        options = ["--ai-verification", "openai", "--allow-cloud-vision", "--ai-model", "fixture",
                   "--ai-input-usd-per-million", "1", "--ai-output-usd-per-million", "1",
                   "--ai-context-crops"]
        for extra in (["--verification-max-request-usd", "0.05"],):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                live_yolo.get_args(options + extra)
        valid = live_yolo.get_args(options + ["--verification-max-request-usd", "0.2"])
        from data_collection.Camera.verification_runtime import _provider
        provider = _provider(valid)
        self.assertTrue(provider.context_crops)
        self.assertEqual(provider.max_input_views, 3)
        self.assertGreater(provider.required_reservation_usd, .05)
        for invalid in (["--ai-context-crops"],
                        ["--ai-max-context-crops", "3"],
                        ["--ai-context-crop-padding", "nan"],
                        ["--ai-context-crop-padding", "-0.1"]):
            with self.subTest(options=invalid), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                live_yolo.get_args(invalid)

    def test_real_sqlite_memory_accepts_mock_candidate_and_current_user_correction(self):
        from data_collection.Camera.recognition_memory import RecognitionMemory
        from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig
        from tests import test_verification_engine as CORE
        with tempfile.TemporaryDirectory() as directory:
            memory = RecognitionMemory(directory)
            clock = CORE.Clock()
            provider = MockVisionProvider(responses={"default": {
                "status": "confirmed_candidate", "object_class": "cell phone", "uncertainty": .1}})
            engine = AdaptiveVerificationEngine(VerificationConfig(enabled=True, image_scope="crop", evidence_window_seconds=.1,
                best_frame_window_seconds=0, hand_key_items_check=False), provider, memory=memory, clock=clock)
            try:
                engine.process(*CORE.inputs(1)); clock.now = .2
                engine.process(*CORE.inputs(2)); engine.wait_until_idle()
                records = memory.list_records()
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["verification_status"], "PSEUDO_LABEL")
                memory.correct(records[0]["record_id"], "camera", reviewer="test-user")
                clock.now = .3
                result = engine.process(*CORE.inputs(3))
                self.assertEqual(result["objects"][0]["object_class"], "camera")
                self.assertEqual(result["objects"][0]["object_identity"]["source"], "verified_memory")
                self.assertEqual(len(provider.calls), 1)
            finally:
                engine.close()

    def test_defaults_and_incompatible_explicit_modes(self):
        self.assertEqual(live_yolo.get_args([]).ai_verification, "off")
        self.assertEqual(live_yolo.get_args([]).verification_threshold, .9)
        self.assertEqual(live_yolo.get_args([]).ai_reasoning_effort,"medium")
        self.assertEqual(live_yolo.get_args([]).ai_max_output_tokens, 8192)
        self.assertEqual(live_yolo.get_args(["--ai-reasoning-effort", "high", "--ai-max-output-tokens", "8192",
                                           "--ai-timeout-seconds", "60"]).ai_max_output_tokens, 8192)
        self.assertTrue(live_yolo.get_args([]).phone_missing_check)
        self.assertTrue(live_yolo.get_args([]).hand_key_items_check)
        self.assertEqual(live_yolo.get_args(["--hand-key-object", "book", "--hand-key-object", "camera"]).hand_key_object, ["book", "camera"])
        self.assertTrue(live_yolo.get_args([]).screen_roi)
        self.assertFalse(live_yolo.get_args(["--mode", "benchmark"]).screen_roi)
        self.assertFalse(live_yolo.get_args(["--no-phone-missing-check"]).phone_missing_check)
        self.assertEqual(live_yolo.get_args(["--ai-verification", "mock"]).ai_verification, "mock")
        for options in (["--mode", "benchmark", "--ai-verification", "mock"],
                        ["--no-visual-features", "--ai-verification", "mock"],
                        ["--ai-verification", "openai"],
                        ["--ai-verification", "mock", "--allow-cloud-vision"],
                        ["--verification-user", "../other-user"],
                        ["--verification-best-frame-window", "2"],
                        ["--head-context-angle", "90"], ["--head-context-extent", "nan"],
                        ["--ai-max-output-tokens", "64"], ["--ai-max-output-tokens", "32769"],
                        ["--ai-timeout-seconds", "nan"], ["--ai-timeout-seconds", "0"],
                        ["--ai-timeout-seconds", "601"],
                        ["--ai-verification", "openai", "--allow-cloud-vision", "--recording-mode", "ephemeral"]):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                live_yolo.get_args(options)

    def test_explicit_max_reasoning_bounds_require_the_matching_cost_reservation(self):
        options = ["--ai-verification", "openai", "--allow-cloud-vision", "--ai-model", "gpt-6.2-sol",
                   "--ai-reasoning-effort", "max", "--ai-max-output-tokens", "32768",
                   "--ai-timeout-seconds", "120", "--ai-input-usd-per-million", "2",
                   "--ai-output-usd-per-million", "10", "--ai-context-crops", "--ai-max-context-crops", "1"]
        args = live_yolo.get_args(options + ["--verification-max-request-usd", ".49"])
        self.assertEqual(args.ai_max_output_tokens, 32768)
        self.assertEqual(args.ai_reasoning_effort, "max")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            live_yolo.get_args(options + ["--verification-max-request-usd", ".42"])

    def test_live_synthetic_pipeline_keeps_raw_csv_and_separate_evidence(self):
        harness = PHASE3.Phase3PipelineTests()
        with tempfile.TemporaryDirectory() as directory:
            historical = Path(directory) / "camera_observations_v3_2099-01-01.csv"
            historical.write_bytes(b"old,header\nkeep,data\n")
            pipeline, pose, calls = harness.pipeline(directory, "--ai-verification", "mock")
            with patch("data_collection.Camera.ai_pose_client.post_response", side_effect=AssertionError("network forbidden")):
                result = harness.sample(pipeline)
                pipeline.close()
            self.assertIn("verification", result)
            self.assertNotEqual(result["verification"]["status"], "ERROR")
            self.assertEqual(historical.read_bytes(), b"old,header\nkeep,data\n")
            raw = Path(directory) / "camera_observations_v4_2099-01-01.csv"
            with raw.open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual([x["class_name"] for x in json.loads(row["yolo_detections_json"])], ["person", "bottle"])
            self.assertTrue(list((Path(directory)/"verification").glob("camera_verification_v1_*.csv")))
            self.assertFalse(list(Path(directory).rglob("*.png")))

    def test_ephemeral_mock_creates_no_files(self):
        harness = PHASE3.Phase3PipelineTests()
        with tempfile.TemporaryDirectory() as directory:
            pipeline, _, _ = harness.pipeline(directory, "--ai-verification", "mock", mode="ephemeral")
            result = harness.sample(pipeline)
            pipeline.close()
            self.assertNotEqual(result["verification"]["status"], "ERROR")
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_late_result_csv_preserves_origin_not_current_frame(self):
        class Engine:
            def process(self, *args):
                return {"status": "UNKNOWN", "objects": [], "events": [{"status": "unknown", "frame_id": 1,
                    "sample_id": "original", "session_id": "session", "timestamp_utc": "2099-01-01T23:59:59Z"}]}
            def close(self): return []
        with tempfile.TemporaryDirectory() as directory:
            runtime = VerificationRuntime(live_yolo.get_args(["--ai-verification", "mock"]), directory, engine=Engine())
            runtime.process(None, {"session_id": "session", "frame_id": 2, "sample_id": "later",
                                  "timestamp_utc": "2099-01-02T00:00:00Z"}, {}, {}, {}, {})
            file = Path(directory)/"verification/camera_verification_v1_2099-01-01.csv"
            with file.open(encoding="utf-8-sig", newline="") as stream:
                event = next(csv.DictReader(stream))
            self.assertEqual(event["frame_id"], "1")
            self.assertEqual(event["sample_id"], "original")


if __name__ == "__main__":
    unittest.main()
