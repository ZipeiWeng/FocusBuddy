"""Phase 2 storage tests using fake observations and isolated temporary folders."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera import camera_observation_logging as LOG


def meta(number=1, timestamp="2026-12-07T12:00:00.123Z"):
    return {"session_id": "synthetic-session", "sample_id": f"synthetic-sample-{number}",
            "frame_id": number, "timestamp_utc": timestamp, "camera_status": "CONNECTED",
            "frame_width": 320, "frame_height": 240, "actual_fps": 4.0,
            "sample_dt_seconds": 0.25, "capture_config": {"capture_policy": "latest"}}


def yolo(detections=None, status="OK"):
    return {"model_name": "yolo26m.pt", "inference_status": status,
            "raw_detections": ([] if detections is None and status == "OK" else detections),
            "inference_ms": 10.25 if status == "OK" else None,
            "config": {"conf": 0.25, "iou": 0.5, "imgsz": 640}, "error": ""}


def detections():
    return [{"class_id": 39, "class_name": "bottle", "confidence": 0.538192734,
             "bbox_xyxy": [-2.5, 10.25, 120.5, 245.75], "detection_stage": "full_frame"},
            {"class_id": 0, "class_name": "person", "confidence": 0.912345678,
             "bbox_x1": 0.0, "bbox_y1": 0.0, "bbox_x2": 319.0, "bbox_y2": 239.0}]


def pose(status="OK"):
    landmarks = [
        {"pose_index": 0, "landmark_id": 15, "landmark_name": "left_wrist",
         "x": 0.9, "y": 1.1, "z": -0.12, "world_x": -0.2, "world_y": 0.3, "world_z": -0.4,
         "visibility": 0.1, "presence": 0.8,
         "reliable": False, "missing_reason": "LOW_VISIBILITY"},
        {"pose_index": 0, "landmark_id": 16, "landmark_name": "right_wrist",
         "x": 0.3, "y": 0.5, "z": -0.2, "visibility": 0.95, "presence": 0.97,
         "reliable": True, "missing_reason": ""},
        {"pose_index": 0, "landmark_id": 0, "landmark_name": "nose",
         "x": None, "y": None, "z": None, "visibility": None, "presence": None,
         "reliable": False, "missing_reason": "MISSING_COORDINATES"},
    ]
    return {"status": status, "landmarks": landmarks if status == "OK" else [],
            "model_name": "pose_landmarker_lite.task", "timestamp_ms": 1000,
            "inference_ms": 8.75 if status in ("OK", "NO_POSE") else None,
            "config": {"min_visibility": 0.5, "running_mode": "VIDEO"}, "error": ""}


def motion():
    return {"overall_motion_score": 0.0, "overall_motion_status": "OK",
            "person_motion_score": None, "person_motion_status": "NO_PERSON",
            "left_wrist_movement": None, "left_wrist_status": "LOW_VISIBILITY",
            "right_wrist_movement": 0.2, "right_wrist_status": "OK",
            "head_movement": None, "head_status": "MISSING_COORDINATES",
            "upper_body_movement": 0.0, "upper_body_status": "OK",
            "motion_dt_seconds": 0.25, "person_dt_seconds": 0.75, "pose_dt_seconds": 0.5,
            "camera_motion_status": "NOT_SUSPECTED", "config": {"speed_unit": "normalized_xy_per_second"}}


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class CameraObservationLoggingTests(unittest.TestCase):
    def test_three_tables_keep_shared_ids_all_objects_and_pose_reliability(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = LOG.CameraObservationLogger(directory, csv_layout="split").write_sample(meta(), yolo(detections()), pose(), motion())
            obs, boxes, points = (read(paths[key]) for key in ("observations", "detections", "pose"))
            self.assertEqual(len(obs), 1)
            self.assertEqual(len(boxes), 2)
            self.assertEqual(len(points), 3)
            for rows in (obs, boxes, points):
                self.assertEqual({r["session_id"] for r in rows}, {"synthetic-session"})
                self.assertEqual({r["sample_id"] for r in rows}, {"synthetic-sample-1"})
                self.assertEqual({r["timestamp_utc"] for r in rows}, {"2026-12-07T12:00:00.123Z"})
            self.assertEqual(boxes[0]["class_name"], "bottle")  # Do not correct a possible wrong class.
            self.assertAlmostEqual(float(boxes[0]["confidence"]), 0.538192734)
            self.assertEqual(json.loads(boxes[0]["bbox_xyxy"]), [-2.5, 10.25, 120.5, 245.75])
            self.assertEqual(points[0]["reliable"], "0")
            self.assertEqual(points[0]["x"], "0.9")  # Raw low-visibility coordinates stay raw.
            self.assertEqual(points[0]["y"], "1.1")
            self.assertEqual(points[0]["world_x"], "-0.2")
            self.assertEqual(points[0]["world_y"], "0.3")
            self.assertEqual(points[0]["world_z"], "-0.4")
            self.assertEqual(points[2]["x"], "")  # Missing measurements are not manufactured zeros.
            self.assertEqual(points[2]["world_x"], "")
            self.assertEqual(obs[0]["overall_motion_score"], "0.0")
            self.assertEqual(obs[0]["left_wrist_movement"], "")
            self.assertEqual(obs[0]["left_wrist_status"], "LOW_VISIBILITY")
            self.assertEqual(obs[0]["person_dt_seconds"], "0.75")
            self.assertEqual(obs[0]["inference_ms"], "19.0")
            self.assertNotIn("activity_type", obs[0])
            self.assertEqual(json.loads(boxes[0]["inference_config_json"])["conf"], 0.25)

    def test_successful_zero_not_run_and_failure_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.CameraObservationLogger(directory, csv_layout="split")
            paths = logger.write_sample(meta(), yolo(), pose("NO_POSE"), motion())
            logger.write_sample(meta(2), yolo(status="SKIPPED"), pose("SKIPPED"), motion())
            disconnected = meta(3)
            disconnected["camera_status"] = "DISCONNECTED"
            logger.write_sample(disconnected, yolo(status="NOT_RUN"), pose("NOT_RUN"), {})
            rows = read(paths["observations"])
            self.assertEqual(rows[0]["yolo_detection_count"], "0")
            self.assertEqual(rows[0]["pose_landmark_count"], "0")
            self.assertEqual(rows[1]["yolo_inference_status"], "SKIPPED")
            self.assertEqual(rows[1]["yolo_detection_count"], "")
            self.assertEqual(rows[1]["pose_landmark_count"], "")
            self.assertEqual(rows[2]["camera_status"], "DISCONNECTED")
            self.assertEqual(rows[2]["overall_motion_score"], "")
            self.assertEqual(read(paths["detections"]), [])
            self.assertEqual(read(paths["pose"]), [])

    def test_modes_preserve_base_observations_and_never_write_media(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for mode in LOG.MODES:
                with self.subTest(mode=mode):
                    target = base / mode
                    logger = LOG.CameraObservationLogger(target, mode)
                    self.assertFalse(target.exists())
                    paths = logger.write_sample(meta(), yolo(detections()), pose(), motion())
                    if mode == "ephemeral":
                        self.assertEqual(paths, {})
                        self.assertFalse(target.exists())
                        self.assertEqual(logger.latest_sample["yolo"]["raw_detections"][0]["class_name"], "bottle")
                    else:
                        self.assertEqual(len(list(target.glob("*.csv"))), 1)
                        row = read(paths["observations"])[0]
                        self.assertEqual(json.loads(row["yolo_detections_json"]), detections())
                        self.assertEqual(json.loads(row["pose_landmarks_json"]), pose()["landmarks"])
                        self.assertEqual(json.loads(row["capture_config_json"])["csv_layout"], "single")
            self.assertFalse(any(path.suffix.lower() in (".jpg", ".png", ".mp4", ".avi") for path in base.rglob("*")))

    def test_missing_pose_stays_null_in_minimal_instead_of_an_empty_detection(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.CameraObservationLogger(directory, "minimal")
            paths = logger.write_sample(meta(), yolo(status="ERROR"), pose("UNAVAILABLE"), motion())
            row = read(paths["observations"])[0]
            self.assertEqual(row["pose_landmarks_json"], "")
            self.assertEqual(row["yolo_detections_json"], "")
            self.assertEqual(row["pose_status"], "UNAVAILABLE")

    def test_utc_rotation_appends_without_changing_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "camera_observations_2026-12-07.csv"
            legacy.write_bytes(b"old,header\nprivate,history\n")
            before_legacy = legacy.read_bytes()
            logger = LOG.CameraObservationLogger(root)
            first = logger.write_sample(meta(), yolo(detections()), pose(), motion())
            before = {key: path.read_bytes() for key, path in first.items()}
            second = logger.write_sample(meta(2, "2026-12-08T00:30:00+01:00"), yolo(), pose("NO_POSE"), {})
            self.assertEqual(first, second)
            self.assertEqual(read(first["observations"])[1]["timestamp_utc"], "2026-12-07T23:30:00.000Z")
            next_day = logger.write_sample(meta(3, "2026-12-08T00:00:00Z"), yolo(), pose("NO_POSE"), {})
            self.assertTrue(all("2026-12-08" in path.name for path in next_day.values()))
            self.assertEqual(legacy.read_bytes(), before_legacy)
            self.assertTrue(all(path.read_bytes().startswith(before[key]) for key, path in first.items()))

    def test_incompatible_pose_header_refuses_all_three_appends(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logger = LOG.CameraObservationLogger(root, csv_layout="split")
            paths = logger.write_sample(meta(), yolo(detections()), pose(), motion())
            paths["pose"].write_bytes(b"legacy,pose,header\nkeep,these,bytes\n")
            before = {path.name: path.read_bytes() for path in root.glob("*.csv")}
            with self.assertRaises(ValueError):
                logger.write_sample(meta(2), yolo(detections()), pose(), motion())
            self.assertEqual({path.name: path.read_bytes() for path in root.glob("*.csv")}, before)

    def test_multiple_writers_use_one_header_and_complete_linked_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            def write(number):
                return LOG.CameraObservationLogger(directory, csv_layout="split").write_sample(meta(number), yolo(detections()), pose(), motion())
            with ThreadPoolExecutor(max_workers=4) as workers:
                paths = list(workers.map(write, range(1, 13)))[0]
            observations = read(paths["observations"])
            boxes, points = read(paths["detections"]), read(paths["pose"])
            self.assertEqual(len(observations), 12)
            self.assertEqual(len(boxes), 24)
            self.assertEqual(len(points), 36)
            ids = {row["sample_id"] for row in observations}
            self.assertEqual({row["sample_id"] for row in boxes}, ids)
            self.assertEqual({row["sample_id"] for row in points}, ids)
            with paths["observations"].open(encoding="utf-8", newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(sum(row == LOG.OBSERVATION_FIELDS for row in rows), 1)

    def test_invalid_payload_or_linkage_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "must-not-exist"
            logger = LOG.CameraObservationLogger(target)
            bad_yolo = yolo([], status="ERROR")
            with self.assertRaises(ValueError):
                logger.write_sample(meta(), bad_yolo, pose(), motion())
            bad_pose = pose()
            bad_pose["landmarks"][0]["sample_id"] = "wrong-sample"
            with self.assertRaises(ValueError):
                logger.write_sample(meta(), yolo(), bad_pose, motion())
            bad_motion = motion()
            bad_motion["overall_motion_score"] = float("nan")
            with self.assertRaises(ValueError):
                logger.write_sample(meta(), yolo(), pose(), bad_motion)
            self.assertFalse(target.exists())

    def test_latest_sample_owns_its_data_and_no_activity_file_is_created(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.CameraObservationLogger(directory, "ephemeral")
            yolo_output, pose_output = yolo(detections()), pose()
            original_pose = deepcopy(pose_output)
            logger.write_sample(meta(), yolo_output, pose_output, motion())
            yolo_output["raw_detections"][0]["class_name"] = "changed"
            pose_output["landmarks"][0]["x"] = 999
            self.assertEqual(logger.latest_sample["yolo"]["raw_detections"][0]["class_name"], "bottle")
            self.assertEqual(logger.latest_sample["pose"]["landmarks"], original_pose["landmarks"])
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_default_development_is_one_lossless_csv_with_all_33_landmarks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            full_pose = pose()
            templates = full_pose["landmarks"]
            full_pose["landmarks"] = [dict(deepcopy(templates[index % len(templates)]),
                                           landmark_id=index, landmark_name=f"landmark_{index}")
                                      for index in range(33)]
            logger = LOG.CameraObservationLogger(root)
            source_meta = meta()
            source_meta["capture_config"]["csv_layout"] = "incorrect-requested-layout"
            paths = logger.write_sample(source_meta, yolo(detections()), full_pose, motion())
            self.assertEqual(set(paths), {"observations"})
            self.assertEqual([path.name for path in root.glob("*.csv")], ["camera_observations_v3_2026-12-07.csv"])
            row = read(paths["observations"])[0]
            self.assertEqual(json.loads(row["yolo_detections_json"]), detections())
            self.assertEqual(json.loads(row["pose_landmarks_json"]), full_pose["landmarks"])
            self.assertEqual(len(json.loads(row["pose_landmarks_json"])), 33)
            self.assertEqual(json.loads(row["capture_config_json"])["csv_layout"], "single")
            self.assertEqual(source_meta["capture_config"]["csv_layout"], "incorrect-requested-layout")
            self.assertEqual(row["left_wrist_status"], "LOW_VISIBILITY")
            self.assertEqual(row["left_wrist_movement"], "")
            with paths["observations"].open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.reader(stream)), LOG.OBSERVATION_FIELDS)
            self.assertFalse(any(path.suffix in (".png", ".jpg", ".mp4") for path in root.rglob("*")))

    def test_single_file_append_preserves_successful_empty_versus_skipped_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.CameraObservationLogger(directory)
            paths = logger.write_sample(meta(), yolo(), pose("NO_POSE"), motion())
            before = paths["observations"].read_bytes()
            logger.write_sample(meta(2), yolo(status="SKIPPED"), pose("SKIPPED"), motion())
            logger.write_sample(meta(3), yolo(status="ERROR"), pose("UNAVAILABLE"), {})
            rows = read(paths["observations"])
            self.assertEqual(len(rows), 3)
            self.assertTrue(paths["observations"].read_bytes().startswith(before))
            self.assertEqual(json.loads(rows[0]["yolo_detections_json"]), [])
            self.assertEqual(json.loads(rows[0]["pose_landmarks_json"]), [])
            self.assertEqual(rows[1]["yolo_detections_json"], "")
            self.assertEqual(rows[1]["pose_landmarks_json"], "")
            self.assertEqual(rows[1]["yolo_inference_status"], "SKIPPED")
            self.assertEqual(rows[2]["pose_status"], "UNAVAILABLE")
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 1)

    def test_switch_to_single_appends_compatible_observation_header_and_keeps_split_history(self):
        with tempfile.TemporaryDirectory() as directory:
            split = LOG.CameraObservationLogger(directory, csv_layout="split")
            paths = split.write_sample(meta(), yolo(detections()), pose(), motion())
            old_observations = paths["observations"].read_bytes()
            old_long = {key: paths[key].read_bytes() for key in ("detections", "pose")}
            LOG.CameraObservationLogger(directory).write_sample(meta(2), yolo(detections()), pose(), motion())
            self.assertTrue(paths["observations"].read_bytes().startswith(old_observations))
            rows = read(paths["observations"])
            self.assertEqual(len(rows), 2)
            self.assertEqual(json.loads(rows[0]["capture_config_json"])["csv_layout"], "split")
            self.assertEqual(rows[0]["yolo_detections_json"], "")
            self.assertEqual(json.loads(rows[1]["capture_config_json"])["csv_layout"], "single")
            self.assertEqual(json.loads(rows[1]["yolo_detections_json"]), detections())
            self.assertEqual({key: paths[key].read_bytes() for key in old_long}, old_long)

    def test_extended_raw_roi_coordinates_and_quality_survive_both_layouts_without_new_header(self):
        for layout in ("single", "split"):
            with self.subTest(layout=layout), tempfile.TemporaryDirectory() as directory:
                current = pose()
                current["landmarks"][0].update(model_x=.123, model_y=.456, model_z=-.7,
                    reliability_status="UNKNOWN", reliability_reasons=["synthetic_test"], analysis_x=None)
                paths = LOG.CameraObservationLogger(directory, csv_layout=layout).write_sample(
                    meta(), yolo(detections()), current, motion())
                saved = json.loads(read(paths["observations"])[0]["pose_landmarks_json"])
                self.assertEqual(saved, current["landmarks"])
                with paths["observations"].open(encoding="utf-8-sig", newline="") as stream:
                    self.assertEqual(next(csv.reader(stream)), LOG.OBSERVATION_FIELDS)

    def test_split_layout_is_explicitly_development_only_and_does_not_create_files(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "not-created"
            for mode in ("minimal", "ephemeral"):
                with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "development"):
                    LOG.CameraObservationLogger(target, mode, csv_layout="split")
            with self.assertRaisesRegex(ValueError, "csv_layout"):
                LOG.CameraObservationLogger(target, csv_layout="invalid")
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
