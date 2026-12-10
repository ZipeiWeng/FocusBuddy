"""Human label revision and frame-level metrics using synthetic CSV only."""
import csv
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera import yolo_benchmark_logging as LOG
from data_collection.Camera import yolo_ground_truth as GT


def frame(number=1):
    return {"session_id": "session-test", "frame_id": number,
            "timestamp_utc": f"2026-12-07T12:00:0{number}.000Z", "camera_status": "CONNECTED"}


def output(key, phone=False, error=False):
    return {"model_name": f"yolo26{key}.pt", "inference_status": "ERROR" if error else "OK",
            "raw_detections": None if error else ([{"class_id": 67, "class_name": "cell phone", "confidence": 0.7,
                "bbox_xyxy": [1, 2, 30, 40]}] if phone else []), "inference_ms": 1}


def read(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class GroundTruthTests(unittest.TestCase):
    def test_revisions_append_and_replace_previous_frame_range(self):
        with tempfile.TemporaryDirectory() as directory:
            first = GT.append_annotation(directory, session_id="session-test", phone_present=True,
                                         start_frame=1, end_frame=10)
            path = Path(first["path"])
            before = path.read_bytes()
            revised = GT.append_annotation(directory, session_id="session-test", phone_present=False,
                                           start_frame=1, end_frame=5, annotation_id=first["annotation_id"])
            self.assertEqual(revised["revision"], 2)
            self.assertTrue(path.read_bytes().startswith(before))
            current = GT.latest_annotations(read(path))
            self.assertEqual(len(current), 1)
            self.assertEqual(GT.resolve_ground_truth(frame(3), current), (False, "labelled"))
            self.assertEqual(GT.resolve_ground_truth(frame(8), current), (None, "unlabelled"))

    def test_time_ranges_are_utc_inclusive_and_conflicts_remain_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            first = GT.append_annotation(directory, session_id="session-test", phone_present=True,
                start_time="2026-12-07T13:00:01+01:00", end_time="2026-12-07T13:00:02+01:00")
            GT.append_annotation(directory, session_id="session-test", phone_present=False,
                                 start_frame=2, end_frame=2)
            labels = GT.latest_annotations(read(first["path"]))
            self.assertEqual(GT.resolve_ground_truth(frame(1), labels), (True, "labelled"))
            self.assertEqual(GT.resolve_ground_truth(frame(2), labels), (None, "conflicting"))
            self.assertEqual(GT.resolve_ground_truth(frame(3), labels), (None, "unlabelled"))
            GT.append_annotation(directory, session_id="session-test", phone_present=True,
                                 start_time="2026-12-07T12:00:03Z", end_time="2026-12-07T12:00:03Z",
                                 annotation_id=first["annotation_id"])
            updated = GT.latest_annotations(read(first["path"]))
            self.assertEqual(GT.resolve_ground_truth(frame(1), updated), (None, "unlabelled"))
            self.assertEqual(GT.resolve_ground_truth(frame(3), updated), (True, "labelled"))

    def test_unknown_label_and_other_sessions_are_not_negative_ground_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            row = GT.append_annotation(directory, session_id="session-test", phone_present=None,
                                        start_frame=1, end_frame=2)
            labels = GT.latest_annotations(read(row["path"]))
            self.assertEqual(GT.resolve_ground_truth(frame(1), labels), (None, "uncertain"))
            self.assertEqual(GT.resolve_ground_truth({**frame(1), "session_id": "another"}, labels), (None, "unlabelled"))

    def make_comparison(self, directory):
        logger = LOG.BenchmarkDataLogger(directory)
        result = logger.write_frame(frame(1), {"n": output("n", True), "s": output("s", error=True), "m": output("m")})
        logger.write_frame(frame(2), {"n": output("n", True), "s": output("s"), "m": output("m")})
        for number in (3, 4):
            logger.write_frame(frame(number), {key: output(key) for key in LOG.MODEL_KEYS})
        return result["comparison"]

    def test_missing_gt_does_not_report_precision_recall_or_treat_frames_as_tn(self):
        with tempfile.TemporaryDirectory() as directory:
            comparison = self.make_comparison(directory)
            before = comparison.read_bytes()
            path, rows = GT.analyze_comparison(comparison, directory)
            self.assertEqual(len(rows), 3)
            for row in rows:
                self.assertEqual(row["has_ground_truth"], 0)
                self.assertEqual(row["evaluated_frames"], 0)
                self.assertEqual(row["tn"], 0)
                self.assertIsNone(row["precision"])
                self.assertIsNone(row["recall"])
                self.assertIsNone(row["error_rate"])
                self.assertEqual(row["metric_scope"], "frame_phone_presence_not_bbox_map")
            self.assertTrue(all(row["precision"] == "" for row in read(path)))
            self.assertEqual(comparison.read_bytes(), before)

    def test_metrics_exclude_missing_uncertain_gt_and_failed_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            comparison = self.make_comparison(directory)
            GT.append_annotation(directory, session_id="session-test", phone_present=True, start_frame=1, end_frame=1)
            GT.append_annotation(directory, session_id="session-test", phone_present=False, start_frame=2, end_frame=2)
            GT.append_annotation(directory, session_id="session-test", phone_present=None, start_frame=4, end_frame=4)
            path, rows = GT.analyze_comparison(comparison, directory)
            by_key = {row["model_key"]: row for row in rows}
            self.assertEqual((by_key["n"]["tp"], by_key["n"]["fp"], by_key["n"]["fn"], by_key["n"]["tn"]), (1, 1, 0, 0))
            self.assertEqual(by_key["n"]["precision"], 0.5)
            self.assertEqual(by_key["n"]["recall"], 1.0)
            self.assertEqual(by_key["s"]["inference_error_frames"], 1)
            self.assertEqual(by_key["s"]["evaluated_frames"], 1)
            self.assertEqual(by_key["s"]["tn"], 1)
            self.assertEqual(by_key["m"]["fn"], 1)
            self.assertEqual(by_key["m"]["recall"], 0)
            for row in rows:
                self.assertEqual(row["unlabelled_frames"], 1)
                self.assertEqual(row["uncertain_gt_frames"], 1)
            original = path.read_bytes()
            GT.analyze_comparison(comparison, directory)
            self.assertTrue(path.read_bytes().startswith(original))
            self.assertEqual(len(read(path)), 6)

    def test_invalid_annotations_do_not_create_or_modify_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "not-created"
            with self.assertRaises(ValueError):
                GT.append_annotation(target, session_id="session-test", phone_present=True, start_frame=3, end_frame=1)
            self.assertFalse(target.exists())
            with self.assertRaises(ValueError):
                GT.append_annotation(target, session_id="session-test", phone_present=True)
            self.assertFalse(target.exists())
            first = GT.append_annotation(directory, session_id="session-test", phone_present=True, start_frame=1)
            before = Path(first["path"]).read_bytes()
            with self.assertRaises(ValueError):
                GT.append_annotation(directory, session_id="other-session", phone_present=True,
                                     start_frame=1, annotation_id=first["annotation_id"])
            self.assertEqual(Path(first["path"]).read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
