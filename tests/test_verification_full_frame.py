"""Whole-scene live bridge E2E with synthetic pixels and a Mock AI only.

No camera, model weights, credentials, paid service or historical files are used.
Explicit trial/media opt-in writes only synthetic PNGs inside TemporaryDirectory.
"""
from concurrent.futures import wait
from copy import deepcopy
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import live_yolo
from data_collection.Camera.camera_test_media import CameraTestMediaRecorder
from data_collection.Camera.verification_comparison import compose_verification_comparison
from data_collection.Camera.verification_provider import MockVisionProvider
from data_collection.Camera.verification_review import ReviewedFrameBuffer
from data_collection.Camera.verification_runtime import VerificationRuntime
from data_collection.Camera.verification_trial import VerificationTrialRecorder


def digest(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def scene_inputs(number):
    # Same visible scene, distinct source pixels outside every relevant ROI.
    pixels = np.random.default_rng(88).integers(0, 256, (240, 320, 3), np.uint8)
    pixels[0, 0] = number
    meta = {"session_id": "synthetic-full-frame", "frame_id": number,
            "sample_id": f"sample-{number}", "timestamp_utc": f"2099-01-01T00:00:{number:02d}Z",
            "camera_status": "CONNECTED", "frame_width": 320, "frame_height": 240,
            "received_monotonic": number*.1, "source_frame_sha256": digest(pixels), "overall_fps": 10.}
    yolo = {"model_name": "yolo26m.pt", "inference_status": "OK", "inference_ms": 2.,
            "raw_detections": [{"class_name": "bottle", "confidence": .6, "bbox_xyxy": [30, 30, 60, 80]},
                               {"class_name": "keyboard", "confidence": .6, "bbox_xyxy": [110, 140, 210, 200]}]}
    hand = {"session_id": meta["session_id"], "frame_id": number,
            "source_frame_sha256": meta["source_frame_sha256"], "status": "ROI_OK",
            "rois": [{"hand": "left", "roi_xyxy": [20, 20, 90, 100], "wrist_xy": [50, 65],
                      "inference_status": "OK", "mapping_status": "OK", "mapped_detections": []}]}
    return pixels, meta, yolo, {"status": "NOT_RUN"}, {"camera_motion_status": "STABLE"}, hand


def mock_scene():
    # The phone was missed locally and is outside the hand region. This fixture
    # is a reference response, not an assertion of real-world model accuracy.
    return {"status": "confirmed_candidate", "object_class": None, "candidate_class": None,
            "uncertainty": .1, "phone_presence": "present", "reason": "Synthetic complete scene",
            "hand_relation": "unclear", "observed_objects": [
                {"object_class": name, "candidate_class": name, "uncertainty": .1,
                 "visibility": "visible", "bbox_xyxy": box}
                for name, box in (("bottle", [30, 30, 60, 80]), ("keyboard", [110, 140, 210, 200]),
                                  ("cell phone", [240, 40, 280, 110]))]}


def packet(inputs, result):
    pixels, meta, yolo, pose, motion, hand = inputs
    return {"original": pixels, "outputs": {"single": yolo}, "comparison": None,
            "meta": {**meta, "visual_observation": {"sample_id": meta["sample_id"], "pose": pose,
                "motion": motion, "hand_roi": hand, "verification": result}}}


class WholeFrameIntegrationTests(unittest.TestCase):
    def test_runtime_adopts_ai_correction_and_keeps_raw_and_unverified_provenance(self):
        response = mock_scene()
        response["observed_objects"][0].update(object_class="cell phone", candidate_class="cell phone")
        provider = MockVisionProvider(lambda request: deepcopy(response))
        with tempfile.TemporaryDirectory() as directory:
            args = live_yolo.get_args(["--ai-verification", "mock", "--no-phone-missing-check",
                "--no-hand-key-items-check", "--verification-evidence-window", "0",
                "--verification-best-frame-window", "0"])
            runtime = VerificationRuntime(args, directory, provider=provider)
            try:
                for number in (1, 2):
                    current = scene_inputs(number)
                    runtime.process(*current)
                _, pending = wait(list(runtime.engine._futures), timeout=3)
                self.assertFalse(pending)
                current = scene_inputs(3)
                result = runtime.process(*current)
                phone = next(item for item in result["objects"] if item["bbox_xyxy"] == [30., 30., 60., 80.])
                identity = phone["object_identity"]
                self.assertEqual(identity["object_class"], "cell phone")
                self.assertEqual(identity["status"], "confirmed_candidate")
                self.assertEqual(identity["identity_authority"], "ai")
                self.assertTrue(identity["ai_adopted"])
                self.assertFalse(identity["is_ground_truth"])
                self.assertEqual(current[2]["raw_detections"][0]["class_name"], "bottle")
                next_result = runtime.process(*scene_inputs(4))
                cached = next(item for item in next_result["objects"] if item["bbox_xyxy"] == [30., 30., 60., 80.])
                self.assertEqual(cached["object_class"], "cell phone")
                self.assertEqual(cached["object_identity"]["source"], "ai_track_cache")
                self.assertEqual(next_result["stats"]["api_calls"], 1)
                records = runtime.memory.list_records()
                self.assertTrue(records)
                self.assertTrue(all(record["verification_status"] == "PSEUDO_LABEL" for record in records))
                self.assertEqual(list(Path(directory).rglob("*.png")), [])
            finally:
                runtime.close()

    def test_defaults_keep_cloud_off_and_explicit_provider_without_consent_is_rejected(self):
        args = live_yolo.get_args([])
        self.assertEqual(args.ai_verification, "off")
        self.assertFalse(args.allow_cloud_vision)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            live_yolo.get_args(["--ai-verification", "openai", "--ai-model", "synthetic-model",
                "--ai-input-usd-per-million", "1", "--ai-output-usd-per-million", "1"])

    def test_runtime_to_scene_annotation_review_trial_and_media_keeps_exact_source(self):
        entered, release = threading.Event(), threading.Event()
        requests = []

        def verify(request):
            requests.append(deepcopy(request))
            entered.set()
            if not release.wait(3):
                raise AssertionError("Synthetic provider was not released")
            return mock_scene()

        def render(original, yolo, meta, visual):
            return compose_verification_comparison(original, yolo,
                {**meta, "visual_observation": visual}, {"scale": 1., "pose_overlay": False}, cv2, np)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            historical = root / "camera_observations_v3_2099-01-01.csv"
            historical_bytes = b"historical,header\nkeep,all-data\n"
            historical.write_bytes(historical_bytes)
            args = live_yolo.get_args(["--ai-verification", "mock", "--no-recognition-memory",
                "--verification-evidence-window", "0", "--verification-best-frame-window", "0"])
            provider = MockVisionProvider(verify)
            runtime = VerificationRuntime(args, root, provider=provider)
            review = ReviewedFrameBuffer()
            trial = VerificationTrialRecorder(root / "trial", "synthetic-full-frame", comparison_renderer=render)
            media = None
            originals, raw_outputs = [], []
            try:
                self.assertEqual(runtime.engine.config.image_scope, "full_frame")
                # Forbid a real request even if a future regression selects the
                # wrong provider. Mock evaluation needs no credential lookup.
                with patch("data_collection.Camera.verification_provider.OpenAIVisionProvider.verify",
                           side_effect=AssertionError("Real API forbidden in synthetic E2E")):
                    packets = []
                    for number in (1, 2, 3):
                        inputs = scene_inputs(number)
                        originals.append(inputs[0].copy())
                        raw_outputs.append(deepcopy(inputs[2]))
                        result = runtime.process(*inputs)
                        self.assertNotEqual(result["status"], "ERROR")
                        current = packet(inputs, result)
                        packets.append(current)
                        review.observe(current)
                        trial.observe(inputs[0], inputs[1], inputs[2], current["meta"]["visual_observation"])
                    self.assertTrue(entered.wait(1), "Mock request should start without blocking the frame loop")
                    self.assertEqual(len(requests), 1)
                    source = packets[1]
                    request = requests[0]
                    self.assertEqual(request["frame_id"], 2)
                    self.assertEqual(request["image_crop_bbox_xyxy"], [0, 0, 320, 240])
                    self.assertGreaterEqual(len(request["targets"]), 3)
                    np.testing.assert_array_equal(request["image"], source["original"])
                    # No normal evidence CSV is allowed to persist image data.
                    self.assertEqual(list(root.rglob("*.png")), [])
                    self.assertEqual(list(root.rglob("*.avi")), [])
                    release.set()
                    _, pending = wait(list(runtime.engine._futures), timeout=3)
                    self.assertFalse(pending)
                    arrival_inputs = scene_inputs(4)
                    result = runtime.process(*arrival_inputs)
                    arrival = packet(arrival_inputs, result)
                    review.observe(arrival)
                    trial.observe(arrival_inputs[0], arrival_inputs[1], arrival_inputs[2],
                                  arrival["meta"]["visual_observation"])

                events = result["events"]
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["frame_id"], 2)
                self.assertTrue(events[0]["usage_accounted_once"])
                self.assertEqual(result["stats"]["api_calls"], 1)
                self.assertEqual(result["stats"].get("network_request_attempts", 0), 0)
                scene = result["scene_annotation"]
                self.assertEqual(scene["source_frame_sha256"], digest(source["original"]))
                self.assertEqual([item["object_class"] for item in scene["observed_objects"]],
                                 ["bottle", "keyboard", "cell phone"])
                self.assertEqual(result["phone_check"]["phone_presence"], "uncertain")
                self.assertEqual(result["phone_check"]["observed_objects"][0]["object_class"], "bottle")
                self.assertNotIn("cell phone", [item["object_class"] for item in result["phone_check"]["observed_objects"]])

                selected = review.select(arrival)
                self.assertEqual(selected["meta"]["frame_id"], 2)
                self.assertEqual(selected["meta"]["live_frame_id"], 4)
                self.assertNotEqual(digest(selected["original"]), digest(arrival["original"]))
                self.assertEqual(digest(selected["original"]), scene["source_frame_sha256"])
                comparison = compose_verification_comparison(selected["original"], selected["outputs"]["single"],
                    selected["meta"], {"scale": 1., "pose_overlay": False}, cv2, np)
                self.assertEqual(comparison.shape, (708, 968, 3))

                # Explicit media opt-in receives this selected source packet,
                # never current live pixels paired with an old AI annotation.
                media = CameraTestMediaRecorder(root / "media", record_video=False, snapshot_interval=1.)
                media_state = media.observe(selected["original"], comparison, selected["meta"], timestamp_seconds=1.)
                self.assertEqual(media_state["error_count"], 0)
                media.close()
                media_record = json.loads((Path(media_state["directory"]) / "frames.jsonl").read_text().splitlines()[0])
                self.assertEqual(media_record["frame_id"], 2)
                self.assertEqual(media_record["original_pixels_sha256"], scene["source_frame_sha256"])
                trial_state = trial.close()
                manifest = json.loads(Path(trial_state["manifest_path"]).read_text(encoding="utf-8"))
                self.assertEqual(manifest["request_results"], 1)
                trial_source = manifest["records"][0]["source"]
                self.assertEqual(trial_source["frame_id"], 2)
                self.assertEqual(trial_source["source_frame_sha256"], scene["source_frame_sha256"])
                self.assertNotIn("comparison_error", manifest["records"][0])
                saved = cv2.imdecode(np.fromfile(Path(trial_state["directory"]) / trial_source["image_path"], np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(digest(saved), scene["source_frame_sha256"])

                evidence_file = root / "verification" / "camera_verification_v1_2099-01-01.csv"
                with evidence_file.open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                persisted = [json.loads(row["evidence_json"]) for row in rows if row["event_type"] == "verification_result"]
                self.assertEqual(len(persisted), 1)
                self.assertEqual(len(persisted[0]["scene_annotation"]["observed_objects"]), 3)
                self.assertNotIn("data:image/", json.dumps(persisted))
                self.assertNotIn('"image":', json.dumps(persisted))
                self.assertEqual(historical.read_bytes(), historical_bytes)
                for source_packet, pixels, yolo in zip(packets, originals, raw_outputs):
                    np.testing.assert_array_equal(source_packet["original"], pixels)
                    self.assertEqual(source_packet["outputs"]["single"], yolo)
            finally:
                release.set()
                runtime.close()
                trial.close()
                if media is not None:
                    media.close()


if __name__ == "__main__":
    unittest.main()
