"""Single-mode scheduler integration with fake models and real temporary CSVs."""
from copy import deepcopy
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import UUID

import numpy as np

from data_collection.Camera.camera_observation_logging import CameraObservationLogger
from data_collection.Camera.single_camera_observation import SingleObservationPipeline


def args(mode="development", *, yolo_fps=2.0, pose_fps=1.0, pose_enabled=True):
    return SimpleNamespace(
        pose_model="synthetic_pose.task", pose_min_visibility=0.5, pose_min_presence=0.5,
        pose=pose_enabled, motion_max_gap=2.0, recording_mode=mode,
        yolo_fps=yolo_fps, pose_fps=pose_fps,
    )


def metadata(number, seconds, *, failures=0, status="CONNECTED"):
    stamp = datetime(2099, 1, 1, 12, tzinfo=timezone.utc) + timedelta(seconds=seconds)
    return {"frame_id": number, "timestamp_utc": stamp.isoformat(), "received_monotonic": seconds,
            "camera_status": status, "frame_width": 320, "frame_height": 240,
            "overall_fps": 4.0, "config": {"camera_failures_total": failures,
                                           "camera_frame_sequence": number}}


def yolo(status="OK"):
    return {"model_name": "yolo26m.pt", "inference_status": status,
            "raw_detections": [
                {"class_id": 0, "class_name": "person", "confidence": 0.9,
                 "bbox_xyxy": [10, 5, 250, 235]},
                {"class_id": 39, "class_name": "bottle", "confidence": 0.54,
                 "bbox_xyxy": [90, 90, 110, 140]},
            ] if status == "OK" else None,
            "inference_ms": 12.0 if status == "OK" else None,
            "config": {"conf": 0.25, "iou": 0.5, "imgsz": 640}, "error": ""}


class FakePose:
    def __init__(self, statuses=()):
        self.statuses = list(statuses)
        self.calls = []
        self.closed = 0

    def observe(self, frame, timestamp_ms):
        self.calls.append({"pixels": frame.copy(), "timestamp_ms": timestamp_ms})
        status = self.statuses.pop(0) if self.statuses else "OK"
        points = [{"pose_index": 0, "landmark_id": 15, "landmark_name": "left_wrist",
                   "x": 0.25, "y": 0.5, "z": -0.1, "visibility": 0.8, "presence": 0.9,
                   "reliable": True, "missing_reason": ""}]
        return {"status": status, "model_name": "synthetic_pose.task", "timestamp_ms": timestamp_ms,
                "inference_ms": 5.0 if status in ("OK", "NO_POSE", "ERROR") else None,
                "landmarks": points if status == "OK" else [],
                "config": {"running_mode": "VIDEO"},
                "error": "synthetic_pose_failure" if status == "ERROR" else ""}

    def close(self):
        self.closed += 1


class FakeMotion:
    def __init__(self):
        self.calls = []
        self.resets = []
        self.warmup = True

    def reset(self, reason="CAMERA_DISCONNECTED"):
        self.resets.append(reason)
        self.warmup = True

    def observe(self, frame, *, timestamp_seconds, yolo, pose):
        self.calls.append({"pixels": frame.copy(), "timestamp_seconds": timestamp_seconds,
                           "yolo": deepcopy(yolo), "pose": deepcopy(pose)})
        status, score = ("WARMUP", None) if self.warmup else ("OK", 0.0)
        self.warmup = False
        return {"overall_motion_status": status, "overall_motion_score": score,
                "person_motion_status": "SKIPPED" if yolo["inference_status"] == "SKIPPED" else status,
                "person_motion_score": None, "motion_dt_seconds": None if status == "WARMUP" else 0.25,
                "pose_dt_seconds": None, "camera_motion_status": "NOT_SUSPECTED", "config": {}}


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class SingleObservationPipelineTests(unittest.TestCase):
    def test_quality_failure_retains_successful_raw_model_points_but_disables_analysis(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, _, _, logger = self.pipeline(directory, mode="ephemeral")
            with patch.object(pipeline.reliability, "evaluate", side_effect=RuntimeError("synthetic quality failure")):
                _, result = self.sample(pipeline, 1, 0.0)
            pose = result["pose"]
            self.assertEqual(pose["status"], "OK")
            self.assertIn("synthetic quality failure", pose["config"]["reliability_error"])
            point = pose["landmarks"][0]
            self.assertEqual(point["x"], .25)
            self.assertEqual(point["model_x"], .25)
            self.assertIsNone(point["analysis_x"])
            self.assertFalse(point["reliable"])
            self.assertEqual(point["reliability_status"], "UNKNOWN")
            self.assertEqual(logger.latest_sample["pose"]["landmarks"][0], point)

    def pipeline(self, directory, *, mode="development", statuses=(), config=None, session="synthetic-session"):
        pose, motion = FakePose(statuses), FakeMotion()
        logger = CameraObservationLogger(directory, recording_mode=mode,
                                         csv_layout="split" if mode == "development" else "single")
        pipeline = SingleObservationPipeline(config or args(mode), directory, session,
                                             pose_observer=pose, motion_extractor=motion, logger=logger)
        return pipeline, pose, motion, logger

    def sample(self, pipeline, number, seconds, **kwargs):
        frame = np.full((240, 320, 3), number, dtype=np.uint8)
        status = "OK" if pipeline.yolo_due(seconds) else "SKIPPED"
        result = pipeline.process(frame, metadata(number, seconds, **kwargs), yolo(status))
        return status, result

    def test_yolo_and_pose_frequencies_are_independent_and_skips_do_not_reuse_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, pose, motion, logger = self.pipeline(directory)
            returned, flags = [], []
            for number, seconds in enumerate((0.0, 0.1, 0.5, 0.75, 1.0, 1.5), start=1):
                status, result = self.sample(pipeline, number, seconds)
                flags.append(status)
                returned.append(result)
            self.assertEqual(flags, ["OK", "SKIPPED", "OK", "SKIPPED", "OK", "OK"])
            self.assertEqual([call["timestamp_ms"] for call in pose.calls], [0, 1000])
            self.assertEqual([result["pose"]["status"] for result in returned],
                             ["OK", "SKIPPED", "SKIPPED", "SKIPPED", "OK", "SKIPPED"])
            for index in (1, 2, 3, 5):
                self.assertIsNone(returned[index]["pose"]["landmarks"])
                self.assertIsNone(motion.calls[index]["pose"]["landmarks"])
            root = Path(directory)
            rows = read(root / "camera_observations_v3_2099-01-01.csv")
            points = read(root / "camera_pose_v3_2099-01-01.csv")
            boxes = read(root / "camera_detections_v3_2099-01-01.csv")
            self.assertEqual(len(rows), 6)
            self.assertEqual(len(points), 2)
            self.assertEqual(len(boxes), 8)
            self.assertEqual(rows[1]["pose_landmark_count"], "")
            self.assertEqual(rows[1]["pose_status"], "SKIPPED")
            self.assertEqual(rows[1]["yolo_detection_count"], "")
            config = json.loads(rows[-1]["capture_config_json"])
            self.assertEqual(config["target_yolo_fps"], 2.0)
            self.assertEqual(config["target_pose_fps"], 1.0)
            self.assertIn("observed_pose_fps", config)
            self.assertEqual(logger.latest_sample["pose"]["status"], "SKIPPED")

    def test_frames_and_session_sample_ids_stay_linked_across_all_three_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, pose, motion, _ = self.pipeline(directory, config=args(yolo_fps=0, pose_fps=0))
            results = [self.sample(pipeline, n, float(n))[1] for n in (1, 2)]
            self.assertTrue(np.all(pose.calls[0]["pixels"] == 1))
            self.assertTrue(np.array_equal(pose.calls[0]["pixels"], motion.calls[0]["pixels"]))
            root = Path(directory)
            rows = read(root / "camera_observations_v3_2099-01-01.csv")
            boxes = read(root / "camera_detections_v3_2099-01-01.csv")
            points = read(root / "camera_pose_v3_2099-01-01.csv")
            self.assertEqual({row["sample_id"] for row in rows}, {r["sample_id"] for r in results})
            for result in results:
                UUID(result["sample_id"])
            for row in rows:
                linked = [item for item in boxes + points if item["sample_id"] == row["sample_id"]]
                self.assertEqual(len(linked), 3)
                self.assertTrue(all(item["session_id"] == row["session_id"] and
                                    item["timestamp_utc"] == row["timestamp_utc"] for item in linked))
            second, *_ = self.pipeline(directory, session="second-session")
            self.sample(second, 1, 1.0)
            all_rows = read(root / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual(len({row["sample_id"] for row in all_rows}), 3)
            self.assertEqual({row["session_id"] for row in all_rows}, {"synthetic-session", "second-session"})

    def test_disconnect_resets_measurements_and_models_can_run_immediately_on_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, pose, motion, _ = self.pipeline(directory)
            self.sample(pipeline, 1, 0.0)
            pipeline.disconnected(metadata(2, 0.1, failures=1, status="DISCONNECTED"), yolo("NOT_RUN"))
            self.assertEqual(motion.resets, ["CAMERA_DISCONNECTED"])
            status, result = self.sample(pipeline, 3, 0.2, failures=1)
            self.assertEqual(status, "OK")
            self.assertEqual(result["pose"]["status"], "OK")
            self.assertEqual(len(pose.calls), 2)
            rows = read(Path(directory) / "camera_observations_v3_2099-01-01.csv")
            self.assertEqual(rows[1]["camera_status"], "DISCONNECTED")
            self.assertEqual(rows[1]["pose_status"], "NOT_RUN")
            self.assertEqual(rows[1]["overall_motion_status"], "CAMERA_DISCONNECTED")
            self.assertEqual(rows[1]["overall_motion_score"], "")
            self.assertEqual(rows[2]["sample_dt_seconds"], "")
            self.assertEqual(rows[2]["overall_motion_status"], "WARMUP")

    def test_short_disconnect_evidence_resets_pose_and_motion_even_if_only_recovery_is_selected(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, pose, motion, _ = self.pipeline(directory)
            self.sample(pipeline, 1, 0.0)
            status, result = self.sample(pipeline, 2, 0.1, failures=1)
            self.assertEqual(status, "SKIPPED")
            self.assertEqual(motion.resets, ["CAMERA_DISCONNECTED"])
            self.assertEqual(len(pose.calls), 2)  # Failure evidence overrides the pose rate gate.
            self.assertEqual(result["pose"]["status"], "OK")
            self.assertEqual(result["motion"]["overall_motion_status"], "WARMUP")

    def test_pose_failure_unavailability_and_no_pose_do_not_remove_yolo_results(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, _, _, _ = self.pipeline(directory, statuses=("ERROR", "UNAVAILABLE", "NO_POSE", "OK"),
                                               config=args(yolo_fps=0, pose_fps=0))
            for number in range(1, 5):
                self.sample(pipeline, number, number * 0.25)
            root = Path(directory)
            rows = read(root / "camera_observations_v3_2099-01-01.csv")
            boxes = read(root / "camera_detections_v3_2099-01-01.csv")
            self.assertEqual([row["pose_status"] for row in rows], ["ERROR", "UNAVAILABLE", "NO_POSE", "OK"])
            self.assertTrue(all(row["yolo_inference_status"] == "OK" for row in rows))
            self.assertEqual([row["pose_landmark_count"] for row in rows], ["", "", "0", "1"])
            self.assertEqual(len(boxes), 8)
            self.assertEqual({row["class_name"] for row in boxes}, {"person", "bottle"})
            self.assertEqual(rows[0]["pose_error"], "synthetic_pose_failure")

    def test_minimal_and_ephemeral_modes_have_correct_disk_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in ("minimal", "ephemeral"):
                with self.subTest(mode=mode):
                    target = Path(directory) / mode
                    pipeline, pose, _, logger = self.pipeline(target, mode=mode)
                    self.assertFalse(target.exists())
                    self.sample(pipeline, 1, 0.0)
                    self.assertEqual(len(pose.calls), 1)
                    if mode == "ephemeral":
                        self.assertFalse(target.exists())
                        self.assertEqual(logger.latest_sample["pose"]["status"], "OK")
                    else:
                        self.assertEqual(len(list(target.glob("*.csv"))), 1)
                        row = read(target / "camera_observations_v3_2099-01-01.csv")[0]
                        self.assertEqual(json.loads(row["yolo_detections_json"])[1]["class_name"], "bottle")
                        self.assertEqual(json.loads(row["pose_landmarks_json"])[0]["landmark_name"], "left_wrist")
            self.assertFalse(any(path.suffix in (".png", ".jpg", ".mp4", ".avi") for path in Path(directory).rglob("*")))

    def test_pose_can_be_disabled_and_close_releases_only_its_observer(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline, pose, motion, _ = self.pipeline(directory, config=args(pose_enabled=False))
            _, result = self.sample(pipeline, 1, 0.0)
            self.assertEqual(result["pose"]["status"], "DISABLED")
            self.assertIsNone(result["pose"]["landmarks"])
            self.assertEqual(pose.calls, [])
            self.assertEqual(len(motion.calls), 1)
            pipeline.close()
            self.assertEqual(pose.closed, 1)


if __name__ == "__main__":
    unittest.main()
