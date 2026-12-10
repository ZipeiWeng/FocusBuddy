"""Paired Pose storage tests use synthetic pixels/results, not camera data."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera import pose_pair_logging as LOG
from data_collection.Camera import pose_accuracy_benchmark as GT


class PairLoggingTests(unittest.TestCase):
    @staticmethod
    def frame(number=1, stamp="2099-01-01T12:00:00Z"):
        point = {"pose_index": 0, "landmark_id": 15, "landmark_name": "left_wrist",
                 "x": .25, "y": .5, "z": -.1, "model_x": .2, "model_y": .4, "model_z": -.1,
                 "visibility": .9, "presence": .95, "reliable": True,
                 "analysis_x": .25, "analysis_y": .5, "reliability_status": "RELIABLE"}
        branches = {}
        for key in LOG.MODEL_KEYS:
            raw = {"status": "OK", "model_name": key + ".task", "landmarks": [deepcopy(point)],
                   "config": {"running_mode": "IMAGE"}, "inference_ms": 10.0}
            branches[key] = {"raw": raw, "filtered": deepcopy(raw), "inference_ms": 10.0,
                             "processing_ms": 11.0, "complete_ms": 25.0, "error": "",
                             "custom_branch_metadata": {"retained": True}}
        return {"session_id": "synthetic_session", "record_id": "record_" + str(number),
                "frame_id": number, "timestamp_utc": stamp, "camera_status": "CONNECTED",
                "frame_width": 320, "frame_height": 240, "comparison_eligible": True,
                "branches": branches, "shared_crop": {"roi_xyxy": [10, 20, 310, 230]},
                "source_frame_sha256": "", "roi_sha256": "synthetic_roi_hash",
                "shared_preprocess_ms": 14., "crop_ms": .2, "pair_processing_ms": 37.,
                "processing_fps": 20., "frame_age_ms": 50., "execution_order": ["full", "heavy"],
                "disagreement": {"trigger": False, "joints": []}, "config": {"same_thresholds": True},
                "error": "", "extra_current_packet": {"sequence": number}}

    def test_append_and_read_preserve_raw_filtered_and_extra_data_without_images(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.PairLogger(directory)
            frame = self.frame()
            frame["branches"]["full"]["filtered"]["landmarks"][0].update(
                reliable=False, analysis_x=None, analysis_y=None, reliability_status="UNKNOWN")
            original = deepcopy(frame)
            path = logger.write_frame(frame)
            logger.write_frame(self.frame(2))
            rows = LOG.read_pair_frames(path)
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["branches"]["full"]["raw"], original["branches"]["full"]["raw"])
            self.assertEqual(rows[0]["branches"]["full"]["filtered"], original["branches"]["full"]["filtered"])
            self.assertEqual(rows[0]["branches"]["full"]["custom_branch_metadata"], {"retained": True})
            self.assertEqual(rows[0]["record_id"], "record_1")
            self.assertEqual(rows[0]["extra_current_packet"], {"sequence": 1})
            self.assertEqual(frame, original)
            self.assertEqual(rows[0]["timestamp_utc"], "2099-01-01T12:00:00.000Z")
            self.assertEqual(len(list(Path(directory).glob("*.csv"))), 1)
            self.assertFalse(list(Path(directory).rglob("*.png")))
            self.assertFalse(list(Path(directory).rglob("*.mp4")))

    def test_utc_partition_same_day_append_and_history_header_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.PairLogger(directory)
            first = logger.write_frame(self.frame())
            original = first.read_bytes()
            offset = logger.write_frame(self.frame(2, "2099-01-02T00:30:00+01:00"))
            self.assertEqual(first, offset)
            self.assertTrue(first.read_bytes().startswith(original))
            second_day = logger.write_frame(self.frame(3, "2099-01-02T00:01:00Z"))
            self.assertNotEqual(second_day, first)
            self.assertEqual(len(LOG.read_pair_frames(first)), 2)
            self.assertEqual(len(LOG.read_pair_frames(second_day)), 1)
            with first.open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.reader(stream)), LOG.FRAME_FIELDS)

    def test_mismatched_existing_header_is_not_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pose_pair_frames_v1_2099-01-01.csv"
            original = b"historical,header\nretain,all\n"
            path.write_bytes(original)
            with self.assertRaises(ValueError):
                LOG.PairLogger(directory).write_frame(self.frame())
            self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(ValueError):
                LOG.read_pair_frames(path)

    def test_no_detection_and_inference_failure_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            frame = self.frame()
            frame["branches"]["full"]["raw"].update(status="NO_POSE", landmarks=[])
            frame["branches"]["full"]["filtered"].update(status="NO_POSE", landmarks=[])
            frame["branches"]["heavy"]["raw"].update(status="ERROR", landmarks=[])
            frame["branches"]["heavy"]["filtered"].update(status="ERROR", landmarks=[])
            frame["branches"]["heavy"]["error"] = "synthetic failure"
            path = LOG.PairLogger(directory).write_frame(frame)
            saved = LOG.read_pair_frames(path)[0]
            self.assertEqual(saved["branches"]["full"]["raw"]["status"], "NO_POSE")
            self.assertEqual(saved["branches"]["heavy"]["raw"]["status"], "ERROR")
            self.assertEqual(saved["branches"]["heavy"]["error"], "synthetic failure")

    def test_disconnected_records_have_no_source_frame_and_remain_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.PairLogger(directory)
            frame = self.frame()
            frame.update(frame_id=None, camera_status="DISCONNECTED", comparison_eligible=False,
                         frame_width=None, frame_height=None, branches={}, capture_sequence=9)
            path = logger.write_frame(frame)
            frame.update(record_id="another_failure", capture_sequence=10)
            logger.write_frame(frame)
            rows = LOG.read_pair_frames(path)
            self.assertEqual([row["frame_id"] for row in rows], [None, None])
            self.assertEqual([row["capture_sequence"] for row in rows], [9, 10])
            self.assertEqual(GT.evaluate_predictions([LOG.to_gt_frame(rows[0])], []), [])

    def test_ephemeral_all_write_methods_create_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "not_created"
            logger = LOG.PairLogger(target, recording_mode="ephemeral")
            self.assertIsNone(logger.write_frame(self.frame()))
            self.assertEqual(logger.write_snapshot(None, None, self.frame(), trigger="manual", reason={}), {})
            self.assertEqual(logger.write_report({"count": 1}, "No ground truth"), {})
            self.assertFalse(target.exists())

    def test_snapshot_has_exact_original_hash_pair_metadata_and_gt_compatibility(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            pixels = np.zeros((240, 320, 3), np.uint8)
            pixels[:, :, 0] = np.arange(320, dtype=np.uint16).astype(np.uint8)
            comparison = np.hstack((pixels, pixels))
            frame = self.frame()
            frame["source_frame_sha256"] = hashlib.sha256(pixels.tobytes()).hexdigest()
            paths = LOG.PairLogger(directory).write_snapshot(pixels, comparison, frame,
                                                            trigger="manual", reason={"user_selected": True})
            data = paths["original"].read_bytes()
            decoded = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded, pixels)
            sidecar = GT.read_predictions(paths["metadata"])[0]
            self.assertEqual(sidecar["image_sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(sidecar["pair_frame"]["branches"], frame["branches"])
            self.assertEqual(set(sidecar["variants_json"]), {"full_crop_reliability", "heavy_crop_reliability"})
            truth = [dict(session_id="synthetic_session", frame_id=1, landmark_id=15,
                          visibility="visible", x_px=80, y_px=120, frame_width=320, frame_height=240, revision=1)]
            metrics = GT.evaluate_predictions([sidecar], truth)
            self.assertTrue(metrics)
            self.assertTrue(all(row["mean_pixel_error"] == 0 for row in metrics))
            self.assertEqual(len(list(Path(directory).rglob("*.png"))), 2)
            self.assertFalse(list(Path(directory).rglob("*.mp4")))

    def test_snapshot_wrong_source_pixels_and_bad_manifest_preserve_history(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.PairLogger(directory)
            frame = self.frame()
            pixels = np.zeros((240, 320, 3), np.uint8)
            frame["source_frame_sha256"] = "wrong"
            with self.assertRaises(ValueError):
                logger.write_snapshot(pixels, pixels, frame, trigger="auto", reason={})
            self.assertFalse(list(Path(directory).iterdir()))
            frame["source_frame_sha256"] = ""
            manifest = Path(directory) / "pose_pair_snapshots_v1_2099-01-01.csv"
            original = b"old,header\nretain,all\n"
            manifest.write_bytes(original)
            with self.assertRaises(ValueError):
                logger.write_snapshot(pixels, pixels, frame, trigger="auto", reason={})
            self.assertEqual(manifest.read_bytes(), original)
            self.assertFalse(list(Path(directory).rglob("*.png")))

    def test_report_versions_do_not_overwrite_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            logger = LOG.PairLogger(directory)
            first = logger.write_report({"count": 1}, "First report: no GT")
            original = {key: value.read_bytes() for key, value in first.items()}
            second = logger.write_report({"count": 2}, "Second report: no GT")
            self.assertNotEqual(first["json"], second["json"])
            self.assertEqual({key: value.read_bytes() for key, value in first.items()}, original)
            self.assertEqual(json.loads(second["json"].read_text(encoding="utf-8"))["summary"]["count"], 2)

    def test_concurrent_frame_writers_share_header_and_preserve_every_record(self):
        with tempfile.TemporaryDirectory() as directory:
            def write(number):
                return LOG.PairLogger(directory).write_frame(self.frame(number))
            with ThreadPoolExecutor(max_workers=4) as executor:
                paths = list(executor.map(write, range(1, 9)))
            rows = LOG.read_pair_frames(paths[0])
            self.assertEqual({row["frame_id"] for row in rows}, set(range(1, 9)))
            with paths[0].open(encoding="utf-8") as stream:
                self.assertEqual(stream.read().count("schema_version,session_id,frame_id"), 1)

    def test_invalid_values_fail_before_any_write(self):
        with tempfile.TemporaryDirectory() as parent:
            for change in ({"frame_id": 1.5}, {"frame_id": None}, {"frame_width": 0},
                           {"comparison_eligible": "yes"}, {"pair_processing_ms": float("nan")}):
                with self.subTest(change=change):
                    frame = self.frame()
                    frame.update(change)
                    directory = Path(parent) / "invalid"
                    with self.assertRaises(ValueError):
                        LOG.PairLogger(directory).write_frame(frame)
                    self.assertFalse(directory.exists())


if __name__ == "__main__":
    unittest.main()
