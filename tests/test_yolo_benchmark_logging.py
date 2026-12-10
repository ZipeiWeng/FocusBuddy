"""Pure fake outputs and temporary files; no weights/camera/private history."""
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera import yolo_benchmark_logging as LOG


def frame(number=1, timestamp="2026-12-07T12:00:00.123Z"):
    return {"session_id": "synthetic-session", "frame_id": number,
            "timestamp_utc": timestamp, "camera_status": "CONNECTED",
            "frame_width": 320, "frame_height": 240, "overall_fps": 4.5,
            "source_frame_sha256": "synthetic-frame-hash",
            "config": {"conf": 0.25, "iou": 0.5, "imgsz": 640, "max_det": 1000,
                       "rect": False, "half": False, "augment": False}}


def detection(label="cell phone", class_id=67):
    return {"class_id": class_id, "class_name": label, "confidence": 0.678912345,
            "bbox_xyxy": [-1.25, 2.5, 120.5, 245.75], "detection_stage": "full_frame"}


def output(key, detections=None, status="OK"):
    return {"model_name": f"yolo26{key}.pt", "inference_status": status,
            "raw_detections": [] if detections is None and status == "OK" else detections,
            "inference_ms": 12.75, "error": "synthetic_error" if status != "OK" else "",
            "config": {"conf": 0.25, "iou": 0.5, "imgsz": 640, "postprocess_mode": "test"}}


def outputs():
    return {"n": output("n", [detection()]),
            "s": output("s", [detection("bottle", 39)]),
            "m": output("m", [detection("person", 0), detection()])}


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class BenchmarkLoggingTests(unittest.TestCase):
    def test_wide_and_long_preserve_all_labels_and_same_frame_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            result = LOG.BenchmarkDataLogger(directory).write_frame(frame(), outputs())
            wide, long = read(result["comparison"]), read(result["detections"])
            self.assertEqual(len(wide), 1)
            self.assertEqual(len(long), 4)
            self.assertEqual(json.loads(wide[0]["s_raw_detections"])[0]["class_name"], "bottle")
            self.assertEqual(json.loads(wide[0]["n_raw_detections"])[0]["bbox_xyxy"][0], -1.25)
            self.assertAlmostEqual(float(long[0]["confidence"]), 0.678912345)
            self.assertEqual({row["timestamp_utc"] for row in wide + long}, {"2026-12-07T12:00:00.123Z"})
            self.assertEqual({row["session_id"] for row in wide + long}, {"synthetic-session"})
            self.assertEqual({row["frame_id"] for row in wide + long}, {"1"})
            self.assertEqual({row["class_name"] for row in long}, {"cell phone", "bottle", "person"})
            self.assertEqual(wide[0]["source_frame_sha256"], "synthetic-frame-hash")
            self.assertFalse(json.loads(wide[0]["frame_config_json"])["half"])
            self.assertEqual(wide[0]["iou_threshold"], "0.5")
            self.assertTrue(all(row["iou_threshold"] == "0.5" for row in long))

    def test_zero_detection_and_error_are_distinct_and_long_still_has_header(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.BenchmarkDataLogger(directory)
            result = logger.write_frame(frame(), {"n": output("n"), "s": output("s", status="ERROR"),
                                                   "m": output("m", status="NOT_RUN")})
            row = read(result["comparison"])[0]
            self.assertEqual(row["n_raw_detections"], "[]")
            self.assertEqual(row["s_raw_detections"], "")
            self.assertEqual(row["m_raw_detections"], "")
            self.assertEqual(read(result["detections"]), [])
            self.assertEqual(row["s_inference_status"], "ERROR")

    def test_modes_and_single_model_are_separate_and_no_media_is_saved(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for mode in LOG.MODES:
                target = base / mode
                writer = LOG.BenchmarkDataLogger(target, recording_mode=mode)
                result = writer.write_frame(frame(), outputs())
                if mode == "ephemeral":
                    self.assertEqual(result, {})
                    self.assertFalse(target.exists())
                    self.assertTrue(writer.latest_frame)
                else:
                    self.assertEqual(len(list(target.glob("*.csv"))), 2 if mode == "development" else 1)
                    self.assertTrue(json.loads(read(result["comparison"])[0]["n_raw_detections"]))
            single = LOG.SingleModelDataLogger(base / "single")
            single_path = single.write_frame(frame(), output("m", [detection()]))["samples"]
            self.assertEqual(single_path.name, "camera_yolo_samples_2026-12-07.csv")
            self.assertNotIn("activity_type", read(single_path)[0])
            with single_path.open(encoding="utf-8", newline="") as stream:
                header = next(csv.reader(stream))
            self.assertEqual(len(header), len(set(header)))
            ephemeral = LOG.SingleModelDataLogger(base / "single-ephemeral", "ephemeral")
            self.assertEqual(ephemeral.write_frame(frame(), output("m")), {})
            self.assertFalse((base / "single-ephemeral").exists())
            self.assertFalse(any(path.suffix.lower() in (".jpg", ".png", ".mp4") for path in base.rglob("*")))

    def test_header_conflict_does_not_append_wide_or_change_legacy_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "camera_samples_2026-12-07.csv"
            legacy.write_bytes(b"legacy,header\nold,data\n")
            bad = root / "yolo_benchmark_detections_2026-12-07.csv"
            bad.write_bytes(b"wrong,header\nretain,this\n")
            original = {path.name: path.read_bytes() for path in root.glob("*.csv")}
            with self.assertRaises(ValueError):
                LOG.BenchmarkDataLogger(root).write_frame(frame(), outputs())
            self.assertEqual({path.name: path.read_bytes() for path in root.glob("*.csv")}, original)

    def test_append_utc_rotation_and_concurrent_writers(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.BenchmarkDataLogger(directory)
            first = logger.write_frame(frame(), outputs())
            before = {name: path.read_bytes() for name, path in first.items()}
            logger.write_frame(frame(2, "2026-12-08T00:30:00+01:00"), outputs())
            self.assertEqual(len(read(first["comparison"])), 2)
            self.assertEqual(read(first["comparison"])[1]["timestamp_utc"], "2026-12-07T23:30:00.000Z")
            next_day = logger.write_frame(frame(3, "2026-12-08T00:00:00Z"), outputs())
            self.assertTrue(all("2026-12-08" in path.name for path in next_day.values()))
            with ThreadPoolExecutor(max_workers=4) as workers:
                list(workers.map(lambda n: logger.write_frame(frame(n), outputs()), range(4, 14)))
            self.assertEqual(len(read(first["comparison"])), 12)
            self.assertEqual(len(read(first["detections"])), 48)
            self.assertTrue(first["comparison"].read_bytes().startswith(before["comparison"]))

    def test_invalid_result_shapes_fail_before_creating_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "not-created"
            logger = LOG.BenchmarkDataLogger(root)
            with self.assertRaises(ValueError):
                logger.write_frame(frame(), {"n": output("n")})
            bad = outputs()
            bad["s"] = output("s", [], status="ERROR")
            with self.assertRaises(ValueError):
                logger.write_frame(frame(), bad)
            self.assertFalse(root.exists())

if __name__ == "__main__":
    unittest.main()
