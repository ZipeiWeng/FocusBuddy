"""Phase 2 live-entry integration with fake models, real linked CSV storage.

Synthetic pixels exercise scheduling and frame identity, not pose accuracy.
The shared Phase 1 harness is imported as a module, never inherited/re-exported
as a TestCase, to avoid executing its tests a second time during discovery.
"""
from __future__ import annotations

import contextlib
import hashlib
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import test_yolo_live as harness_module
from data_collection.Camera import live_yolo as LIVE
from data_collection.Camera import single_camera_observation as PIPELINE
from data_collection.Camera.pose_observation import LANDMARK_NAMES


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class CameraPhase2LiveTests(unittest.TestCase):
    def test_dynamic_crop_keeps_source_frame_link_input_pixels_and_raw_roi_coordinates(self):
        frame = np.zeros((240, 320, 3), np.uint8)
        frame[:, :, 0] = np.arange(320, dtype=np.uint16).astype(np.uint8)[None, :]
        person = (0, .95, [100, 50, 220, 210])
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=[frame], csv_layout=None,
                                  objects_by_slot={"single": [person]},
                                  extra_args=["--pose-input", "person_crop", "--pose-crop-padding", "0"])
            observer = result.observers[0]
            self.assertEqual(observer.options["running_mode"], "IMAGE")
            np.testing.assert_array_equal(observer.calls[0][0], frame[50:210, 100:220])
            row = read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")[0]
            config = json.loads(row["pose_config_json"])
            point = json.loads(row["pose_landmarks_json"])[0]
            self.assertEqual(config["source_frame_id"], int(row["frame_id"]))
            self.assertEqual(config["source_frame_sha256"], hashlib.sha256(frame.tobytes()).hexdigest())
            self.assertAlmostEqual(point["model_x"], .2)
            self.assertAlmostEqual(point["x"], (100 + .2 * 120) / 320)
            self.assertAlmostEqual(point["model_y"], .3)
            self.assertAlmostEqual(point["y"], (50 + .3 * 160) / 240)
            self.assertEqual(point["z"], point["model_z"])

    def collect(self, directory, *, frames=None, keys=(), preview=False,
                extra_args=(), recording_mode="development", pose_error=False,
                visual_features=True, csv_layout="split", **kwargs):
        observers, motions = [], []

        class FakePose:
            def __init__(self, model, **options):
                self.options, self.model, self.calls, self.closed = options, str(model), [], False
                observers.append(self)

            def observe(self, pixels, timestamp_ms):
                self.calls.append((pixels.copy(), timestamp_ms))
                if pose_error:
                    raise RuntimeError("synthetic pose inference failure")
                return {
                    "status": "OK", "model_name": self.model, "timestamp_ms": timestamp_ms,
                    "inference_ms": 3.2, "config": {"source": "synthetic_pose_fixture"}, "error": "",
                    "landmarks": [
                        {"pose_index": 0, "landmark_id": index, "landmark_name": name,
                         "x": 0.2 + index / 100, "y": 0.3 + index / 100, "z": -0.1,
                         "visibility": 0.9, "presence": 0.95, "reliable": True,
                         "missing_reason": ""}
                        for index, name in enumerate(LANDMARK_NAMES)
                    ],
                }

            def close(self):
                self.closed = True

        class FakeMotion:
            def __init__(self, **options):
                self.calls, self.resets, self.options = [], [], options
                motions.append(self)

            def reset(self, reason="CAMERA_DISCONNECTED"):
                self.resets.append(reason)

            def observe(self, pixels, *, timestamp_seconds, yolo, pose):
                self.calls.append({"pixels": pixels.copy(), "timestamp": timestamp_seconds,
                                   "yolo": deepcopy(yolo), "pose": deepcopy(pose)})
                result = {"overall_motion_score": 0.0, "overall_motion_status": "OK",
                          "person_motion_score": None, "person_motion_status": "SKIPPED",
                          "motion_dt_seconds": None, "pose_dt_seconds": None,
                          "camera_motion_status": "UNDETERMINED", "error": "",
                          "config": {"source": "synthetic_motion_fixture"}}
                for feature in ("left_wrist", "right_wrist", "head", "upper_body"):
                    result[feature + "_movement"] = None
                    result[feature + "_status"] = "WARMUP" if pose["status"] == "OK" else pose["status"]
                return result

        layout_args = [] if csv_layout is None else ["--camera-csv-layout",
                        csv_layout if recording_mode == "development" else "single"]
        # Keep Phase 2 regression fixtures explicit; Phase 3 defaults have their
        # own integration tests and a distinct, non-overwriting v4 schema.
        cli = (["--visual-features"] if visual_features else []) + ["--no-hand-roi", "--no-safe-person-crop",
                "--pose-input", "full_frame", "--pose-fps", "0", *layout_args, *extra_args]
        with patch.object(PIPELINE, "PoseObserver", FakePose), \
                patch.object(PIPELINE, "MotionFeatureExtractor", FakeMotion):
            output = harness_module.LiveYOLOTests().collect(
                directory, mode="single", frames=frames, keys=keys, preview=preview,
                recording_mode=recording_mode, extra_args=cli, **kwargs)
        return SimpleNamespace(output=output, observers=observers, motions=motions)

    @staticmethod
    def pixels(*values):
        return [np.full((240, 320, 3), value, dtype=np.uint8) for value in values]

    def test_single_defaults_to_phase2_and_benchmark_stays_raw_and_rejects_phase2(self):
        self.assertTrue(LIVE.get_args([]).visual_features)
        self.assertEqual(LIVE.get_args([]).camera_csv_layout, "single")
        self.assertEqual(Path(LIVE.get_args([]).pose_model).name, "pose_landmarker_heavy.task")
        self.assertEqual(LIVE.get_args([]).pose_input, "person_crop")
        self.assertTrue(LIVE.get_args([]).hand_roi)
        self.assertEqual(LIVE.get_args(["--pose-model", "pose_landmarker_lite.task"]).pose_model,
                         "pose_landmarker_lite.task")
        self.assertFalse(LIVE.get_args(["--mode", "benchmark"]).visual_features)
        self.assertFalse(LIVE.get_args(["--no-visual-features"]).visual_features)
        for args in (["--mode", "benchmark", "--visual-features"],
                     ["--mode", "benchmark", "--yolo-fps", "1"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                LIVE.get_args(args)

    def test_default_development_appends_full_observations_to_one_csv_in_existing_folder(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            historical = root / "camera_motion_2099-01-01.csv"
            original = b"historical,schema\nretained,data\n"
            historical.write_bytes(original)
            self.collect(directory, frames=self.pixels(11, 22), csv_layout=None,
                         objects_by_slot={"single": [harness_module.PERSON, harness_module.BOTTLE]})
            self.assertEqual({path.name for path in root.glob("*.csv")},
                             {historical.name, "camera_observations_v3_2099-01-01.csv"})
            rows = read_rows(root / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual(len(rows), 2)
            self.assertEqual(len({row["sample_id"] for row in rows}), 2)
            for row in rows:
                boxes = json.loads(row["yolo_detections_json"])
                landmarks = json.loads(row["pose_landmarks_json"])
                self.assertEqual([box["class_name"] for box in boxes], ["person", "bottle"])
                self.assertEqual(len(landmarks), 33)
                self.assertEqual({point["landmark_id"] for point in landmarks}, set(range(33)))
                self.assertEqual(row["recording_mode"], "development")
                self.assertEqual(json.loads(row["capture_config_json"])["csv_layout"], "single")
            self.assertEqual(historical.read_bytes(), original)
            self.assertFalse(list(root.rglob("*.png")))
            self.assertFalse(list(root.rglob("*.mp4")))

    def test_yolo_pose_motion_share_one_capture_and_original_pixels_and_linked_csvs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            historical = root / "camera_motion_2099-01-01.csv"
            historical.write_bytes(b"historical,schema\nretained,data\n")
            result = self.collect(directory, frames=self.pixels(11, 22), mutate_slots=("single",),
                                  objects_by_slot={"single": [harness_module.PERSON, harness_module.BOTTLE]})
            self.assertEqual(sum(event[0] == "open" for event in result.output.events), 1)
            self.assertEqual(sum(event[0] == "read" for event in result.output.events), 2)
            self.assertEqual(len(result.observers), 1)
            self.assertEqual(len(result.motions), 1)
            self.assertEqual([int(call["pixels"][0, 0, 0]) for call in result.output.calls], [11, 22])
            self.assertEqual([int(pixels[0, 0, 0]) for pixels, _ in result.observers[0].calls], [11, 22])
            self.assertEqual([int(call["pixels"][0, 0, 0]) for call in result.motions[0].calls], [11, 22])
            self.assertTrue(result.observers[0].closed)
            observations = read_rows(root / "camera_observations_v3_2099-01-01.csv")
            detections = read_rows(root / "camera_detections_v3_2099-01-01.csv")
            poses = read_rows(root / "camera_pose_v3_2099-01-01.csv")
            self.assertEqual((len(observations), len(detections), len(poses)), (2, 4, 66))
            identity = lambda row: (row["session_id"], row["sample_id"], row["timestamp_utc"])
            self.assertEqual({identity(row) for row in observations}, {identity(row) for row in detections})
            self.assertEqual({identity(row) for row in observations}, {identity(row) for row in poses})
            self.assertEqual(len({row["sample_id"] for row in observations}), 2)
            self.assertEqual({row["class_name"] for row in detections}, {"person", "bottle"})
            self.assertEqual({int(row["landmark_id"]) for row in poses}, set(range(33)))
            self.assertEqual({row["pose_status"] for row in observations}, {"OK"})
            self.assertTrue(all("activity_type" not in row and "task_relevance" not in row for row in observations))
            self.assertEqual(historical.read_bytes(), b"historical,schema\nretained,data\n")
            self.assertFalse(result.output.media)
            self.assertFalse(list(root.rglob("*.png")))
            self.assertFalse(list(root.rglob("*.mp4")))

    def test_p_key_toggles_overlay_without_stopping_model_calls_or_logging(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=self.pixels(11, 22, 33), preview=True,
                                  keys=[ord("p"), ord("p"), ord("q")])
            states = [entry["state"]["pose_overlay"] for entry in result.output.composites]
            self.assertIn(False, states)
            self.assertTrue(states[0])
            self.assertTrue(states[-1])
            self.assertEqual(len(result.observers[0].calls), 3)
            self.assertEqual(len(result.output.calls), 3)
            self.assertEqual(len(read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")), 3)

    def test_pose_exception_still_records_yolo_and_does_not_reuse_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=self.pixels(11, 22), pose_error=True)
            rows = read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual([row["yolo_inference_status"] for row in rows], ["OK", "OK"])
            self.assertEqual([row["pose_status"] for row in rows], ["ERROR", "ERROR"])
            self.assertEqual([row["pose_landmark_count"] for row in rows], ["", ""])
            self.assertTrue(all("synthetic pose inference failure" in row["pose_error"] for row in rows))
            self.assertEqual(read_rows(Path(directory) / "camera_pose_v3_2099-01-01.csv"), [])
            self.assertEqual(len(read_rows(Path(directory) / "camera_detections_v3_2099-01-01.csv")), 4)
            self.assertTrue(result.observers[0].closed)

    def test_rate_limits_mark_skipped_instead_of_reusing_previous_boxes_or_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=self.pixels(11, 22, 33),
                                  extra_args=["--yolo-fps", "1", "--pose-fps", "1"])
            rows = read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual([row["yolo_inference_status"] for row in rows], ["OK", "SKIPPED", "SKIPPED"])
            self.assertEqual([row["pose_status"] for row in rows], ["OK", "SKIPPED", "SKIPPED"])
            self.assertEqual(len(result.output.calls), 1)
            self.assertEqual(len(result.observers[0].calls), 1)
            for row in rows[1:]:
                self.assertEqual(row["yolo_detection_count"], "")
                self.assertEqual(row["pose_landmark_count"], "")
            for call in result.motions[0].calls[1:]:
                self.assertIsNone(call["yolo"]["raw_detections"])
                self.assertIsNone(call["pose"]["landmarks"])
            self.assertEqual(len(read_rows(Path(directory) / "camera_detections_v3_2099-01-01.csv")), 2)
            self.assertEqual(len(read_rows(Path(directory) / "camera_pose_v3_2099-01-01.csv")), 33)

    def test_ephemeral_has_no_history_or_images_even_when_s_key_is_pressed(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "must-not-be-created"
            result = self.collect(target, frames=self.pixels(11, 22, 33), preview=True,
                                  recording_mode="ephemeral", keys=[ord("s"), ord("p"), ord("q")])
            self.assertFalse(target.exists())
            self.assertFalse(result.output.media)
            self.assertEqual(len(result.output.calls), 3)
            self.assertEqual(len(result.observers[0].calls), 3)
            self.assertTrue(result.observers[0].closed)

    def test_no_pose_keeps_yolo_motion_and_records_disabled_instead_of_no_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=self.pixels(11, 22), extra_args=["--no-pose"])
            self.assertFalse(result.observers[0].options["enabled"])
            self.assertEqual(result.observers[0].calls, [])
            self.assertEqual(len(result.motions[0].calls), 2)
            rows = read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual([row["pose_status"] for row in rows], ["DISABLED", "DISABLED"])
            self.assertEqual([row["yolo_inference_status"] for row in rows], ["OK", "OK"])
            self.assertTrue(result.observers[0].closed)

    def test_no_visual_features_retains_phase1_single_format(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, visual_features=False)
            self.assertEqual(result.observers, [])
            self.assertEqual(result.motions, [])
            self.assertTrue((Path(directory) / "camera_yolo_samples_2099-01-01.csv").exists())
            self.assertFalse(list(Path(directory).glob("camera_*_v3_*.csv")))

    def test_disconnect_is_unknown_without_running_models_and_recovery_uses_new_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            result = self.collect(directory, frames=[None, *self.pixels(22)])
            rows = read_rows(Path(directory) / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual([row["camera_status"] for row in rows], ["DISCONNECTED", "CONNECTED"])
            self.assertEqual(rows[0]["yolo_inference_status"], "NOT_RUN")
            self.assertEqual(rows[0]["pose_status"], "NOT_RUN")
            self.assertEqual(rows[0]["overall_motion_score"], "")
            self.assertEqual(rows[0]["person_motion_score"], "")
            self.assertEqual(len(result.output.calls), 1)
            self.assertEqual(len(result.observers[0].calls), 1)
            self.assertIn("CAMERA_DISCONNECTED", result.motions[0].resets)
            self.assertNotEqual(rows[0]["sample_id"], rows[1]["sample_id"])


if __name__ == "__main__":
    unittest.main()
