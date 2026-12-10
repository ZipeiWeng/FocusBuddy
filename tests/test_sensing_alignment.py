"""Synthetic evidence alignment; no real devices, API, training or private data."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_fusion import sensing_alignment as fusion


BASE = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)


def stamp(seconds):
    return (BASE + timedelta(seconds=seconds)).isoformat().replace("+00:00", "Z")


def camera_row(seconds, *, person=True, inference="OK", camera="CONNECTED", motion=.1,
               motion_state="OK", camera_motion="STABLE", dt=1.):
    return {"timestamp_utc": stamp(seconds), "camera_status": camera,
        "observation": {"full_frame": {"A": {"inference_status": inference,
            "raw_detections": [{"class_name": "person", "confidence": .8}] if person else []},
            "B": {"inference_status": "OK", "raw_detections": [{"class_name": "PRIVATE_B_C_LABEL"}]}},
            "common_motion": {"overall_motion_score": motion, "overall_motion_status": motion_state,
                "person_motion_score": motion, "person_motion_status": motion_state,
                "camera_motion_status": camera_motion, "motion_dt_seconds": dt, "person_dt_seconds": dt}},
        "verification": {"answer": "PRIVATE_ANSWER"}}


class SensingAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.output = self.root / "output"

    def tearDown(self):
        self.temp.cleanup()

    def inputs(self, cameras, pcs):
        camera = self.root / "raw_observations.jsonl"
        camera.write_text("\n".join(json.dumps(item) if not isinstance(item, str) else item for item in cameras) + "\n", encoding="utf-8")
        pc = self.root / "activity.csv"
        with pc.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_utc", "source", "idle_seconds", "activity_title", "app_process", "domain"])
            for row in pcs:
                writer.writerow([*row, "PRIVATE_TITLE", "PRIVATE_APP", "PRIVATE_DOMAIN"])
        return camera, pc

    def analyse(self, camera, pc, **kwargs):
        options = {"session_id": "synthetic_session", "start_utc": stamp(0), "end_utc": stamp(8),
                   "output_parent": self.output, "data_kind": "synthetic", **kwargs}
        return fusion.analyse_alignment(camera, pc, **options)

    def bins(self, folder):
        with (folder / "aligned_bins.csv").open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_basic_same_bin_evidence_and_zero_motion_are_measurements(self):
        camera, pc = self.inputs([camera_row(0, motion=0), camera_row(2, person=False)],
                                 [[stamp(1), "pc", 0], [stamp(2), "pc", 10]])
        folder, report = self.analyse(camera, pc)
        bins = self.bins(folder)
        self.assertEqual(report["co_observed_valid_bins"], 2)
        self.assertEqual(bins[0]["overall_motion_mean"], "0.0")
        self.assertEqual(bins[1]["person_detection_present"], "False")
        self.assertIn("NO_PERSON_DETECTION_RETURNED", bins[1]["co_observed_pattern"])
        self.assertFalse(report["interpretation_policy"]["no_person_detection_means_no_person"])
        self.assertFalse(report["interpretation_policy"]["pc_idle_means_not_working"])

    def test_long_gaps_stay_missing_not_forward_filled(self):
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0]])
        folder, report = self.analyse(camera, pc, end_utc=stamp(12))
        bins = self.bins(folder)
        self.assertEqual(len(bins), 6)
        self.assertEqual(report["co_observed_valid_bins"], 1)
        for row in bins[1:]:
            self.assertEqual((row["camera_status"], row["pc_status"]), ("MISSING", "MISSING"))
            self.assertEqual(row["person_detection_present"], "")
            self.assertEqual(row["pc_recent_input_evidence"], "")
        self.assertFalse(report["interpretation_policy"]["forward_fill"])

    def test_failure_skipped_invalid_idle_not_false_absence(self):
        camera, pc = self.inputs([camera_row(0, inference="ERROR"), camera_row(2, inference="SKIPPED"),
                                 camera_row(4, camera="DISCONNECTED")],
                                 [[stamp(0), "pc", ""], [stamp(2), "pc", -1], [stamp(4), "pc", "nan"]])
        folder, report = self.analyse(camera, pc)
        bins = self.bins(folder)
        self.assertEqual([row["camera_status"] for row in bins[:3]], ["ERROR", "SKIPPED", "ERROR"])
        for row in bins[:3]:
            self.assertEqual(row["person_detection_present"], "")
            self.assertEqual(row["pc_status"], "ERROR")
            self.assertEqual(row["pc_recent_input_evidence"], "")
        self.assertEqual(report["co_observed_valid_bins"], 0)

    def test_explicit_pc_error_overrides_numeric_idle_while_legacy_column_is_optional(self):
        camera, pc = self.inputs([camera_row(0), camera_row(2), camera_row(4)], [])
        with pc.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_utc", "source", "idle_seconds", "pc_status"])
            writer.writerows([[stamp(0), "pc", 0, "ERROR"], [stamp(2), "pc", 0, "OK"],
                              [stamp(4), "pc", 0, "UNKNOWN"]])
        folder, report = self.analyse(camera, pc)
        rows = self.bins(folder)
        self.assertEqual([row["pc_status"] for row in rows[:3]], ["ERROR", "VALID", "ERROR"])
        self.assertEqual(rows[0]["pc_recent_input_evidence"], "")
        self.assertEqual(rows[2]["pc_idle_seconds_mean"], "")
        self.assertEqual(report["inputs"][1]["explicit_pc_status_rejected_rows"], 2)
        # Existing tests exercise old timeline CSVs without pc_status; retain
        # that compatibility explicitly for the same numeric zero observation.
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0]])
        folder, _ = self.analyse(camera, pc)
        self.assertEqual(self.bins(folder)[0]["pc_status"], "VALID")

    def test_mixed_bins_keep_failure_counts_and_use_valid_subset_only(self):
        camera, pc = self.inputs([camera_row(0), camera_row(1, inference="ERROR")],
                                 [[stamp(0), "pc", 0], [stamp(1), "pc", "bad"]])
        folder, _ = self.analyse(camera, pc)
        row = self.bins(folder)[0]
        self.assertEqual((row["camera_status"], row["pc_status"]), ("MIXED", "MIXED"))
        self.assertEqual((row["camera_valid_rows"], row["camera_error_rows"], row["pc_error_rows"]), ("1", "1", "1"))
        self.assertEqual(row["co_observed_valid_evidence"], "True")

    def test_session_is_explicit_half_open_and_fixed_utc_bins(self):
        camera, pc = self.inputs([camera_row(0), camera_row(1), camera_row(4), camera_row(5)],
                                 [[stamp(x), "pc", 0] for x in (0, 1, 4, 5)])
        folder, report = self.analyse(camera, pc, start_utc="2026-12-09T11:00:01+01:00", end_utc=stamp(5))
        bins = self.bins(folder)
        self.assertEqual(len(bins), 3)
        self.assertEqual(bins[0]["bin_start_utc"], stamp(1))
        self.assertEqual(bins[-1]["bin_end_utc_exclusive"], stamp(5))
        self.assertEqual(report["inputs"][0]["outside_session_rows"], 2)
        self.assertEqual(report["inputs"][1]["outside_session_rows"], 2)

    def test_browser_unknown_source_and_private_fields_never_exported(self):
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0],
            [stamp(0), "browser", 0], [stamp(0), "PRIVATE_SOURCE", 0]])
        folder, report = self.analyse(camera, pc)
        self.assertEqual(report["inputs"][1]["browser_rows_excluded"], 1)
        self.assertEqual(report["inputs"][1]["unknown_source_rows_excluded"], 1)
        self.assertEqual(self.bins(folder)[0]["pc_rows"], "1")
        for path in folder.iterdir():
            text = path.read_text(encoding="utf-8-sig")
            for value in ("PRIVATE_TITLE", "PRIVATE_APP", "PRIVATE_DOMAIN", "PRIVATE_SOURCE", "PRIVATE_ANSWER", "PRIVATE_B_C_LABEL"):
                self.assertNotIn(value, text)
        self.assertEqual({path.suffix for path in folder.iterdir()}, {".csv", ".json", ".md"})

    def test_invalid_utc_and_malformed_json_are_traced_not_binned(self):
        invalid = camera_row(0)
        invalid["timestamp_utc"] = "2026-12-09T10:00:00"
        camera, pc = self.inputs([invalid, "not JSON", []], [["bad date", "pc", 0]])
        _, report = self.analyse(camera, pc)
        self.assertEqual(report["inputs"][0]["invalid_utc_rows"], 1)
        self.assertEqual(report["inputs"][0]["unplaceable_malformed_json_rows"], 2)
        self.assertEqual(report["inputs"][1]["invalid_utc_rows"], 1)
        self.assertEqual(report["camera_bin_status_counts"], {"MISSING": 4})

    def test_missing_detection_array_is_error_not_zero_detections(self):
        row = camera_row(0)
        del row["observation"]["full_frame"]["A"]["raw_detections"]
        camera, pc = self.inputs([row], [[stamp(0), "pc", 0]])
        folder, _ = self.analyse(camera, pc)
        self.assertEqual(self.bins(folder)[0]["camera_status"], "ERROR")
        self.assertEqual(self.bins(folder)[0]["person_detection_present"], "")

    def test_camera_movement_and_bad_dt_disable_motion_not_detection(self):
        camera, pc = self.inputs([camera_row(0, camera_motion="CAMERA_MOTION_SUSPECTED"),
            camera_row(2, dt=20), camera_row(4, motion_state="WARMUP"), camera_row(6, motion=None)],
            [[stamp(x), "pc", 0] for x in (0, 2, 4, 6)])
        folder, _ = self.analyse(camera, pc)
        for row in self.bins(folder):
            self.assertEqual(row["camera_status"], "VALID")
            self.assertEqual(row["overall_motion_status"], "UNAVAILABLE")
            self.assertEqual(row["overall_motion_mean"], "")

    def test_descriptive_correlation_only_for_sufficient_variable_pairs(self):
        cameras = [camera_row(x * 2, motion=.1 if x % 2 else .9) for x in range(24)]
        pcs = [[stamp(x * 2), "pc", 20 if x % 2 else 0] for x in range(24)]
        camera, pc = self.inputs(cameras, pcs)
        _, report = self.analyse(camera, pc, end_utc=stamp(48))
        result = next(item for item in report["lag_correlations"] if item["camera_feature"] == "overall_motion_mean" and item["lag_seconds"] == 0)
        self.assertEqual(result["status"], "DESCRIPTIVE_ONLY")
        self.assertEqual(result["paired_bins"], 24)
        self.assertAlmostEqual(result["pearson_r"], 1.)
        self.assertFalse(report["interpretation_policy"]["correlation_significance_established"])

    def test_insufficient_pairs_and_constant_series_report_unavailable(self):
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0]])
        _, sparse = self.analyse(camera, pc)
        self.assertTrue(all(item["status"] == "UNAVAILABLE_INSUFFICIENT_PAIRED_BINS" for item in sparse["lag_correlations"]))
        camera, pc = self.inputs([camera_row(x * 2, motion=.1) for x in range(24)],
                                 [[stamp(x * 2), "pc", 0] for x in range(24)])
        _, constant = self.analyse(camera, pc, end_utc=stamp(48))
        self.assertTrue(all(item["status"] == "UNAVAILABLE_INSUFFICIENT_VARIANCE" for item in constant["lag_correlations"]))

    def test_lag_pairing_uses_time_bins_not_compressed_non_missing_lists(self):
        camera, pc = self.inputs([camera_row(0), camera_row(4)], [[stamp(2), "pc", 0], [stamp(6), "pc", 10]])
        _, report = self.analyse(camera, pc)
        zero = next(item for item in report["lag_correlations"] if item["camera_feature"] == "overall_motion_mean" and item["lag_seconds"] == 0)
        later = next(item for item in report["lag_correlations"] if item["camera_feature"] == "overall_motion_mean" and item["lag_seconds"] == 2)
        self.assertEqual(zero["paired_bins"], 0)
        self.assertEqual(later["paired_bins"], 2)
        self.assertEqual(later["positive_lag_definition"], "PC_evidence_later_than_camera_evidence")

    def test_history_unchanged_and_every_run_has_new_output(self):
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0]])
        original = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (camera, pc)}
        first, report = self.analyse(camera, pc)
        second, _ = self.analyse(camera, pc)
        self.assertNotEqual(first, second)
        for path, digest in original.items():
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
        self.assertTrue(report["input_sha256_unchanged"])
        self.assertEqual(report["new_device_or_network_calls"], 0)
        self.assertFalse(report["training_started"])

    def test_input_change_and_unrecognised_headers_fail_without_output(self):
        camera, pc = self.inputs([camera_row(0)], [[stamp(0), "pc", 0]])
        with patch.object(fusion, "_sha", side_effect=["a", "b", "changed"]):
            with self.assertRaisesRegex(fusion.AlignmentError, "input_changed"):
                self.analyse(camera, pc)
        self.assertFalse(self.output.exists())
        pc.write_text("PRIVATE_HEADER\nPRIVATE_CONTENT\n", encoding="utf-8")
        with self.assertRaisesRegex(fusion.AlignmentError, "pc_requires"):
            self.analyse(camera, pc)
        self.assertFalse(self.output.exists())

    def test_invalid_config_and_resource_limits_rejected(self):
        camera, pc = self.inputs([camera_row(0), camera_row(2)], [[stamp(0), "pc", 0]])
        previous = csv.field_size_limit()
        for options in ({"start_utc": "2026-12-09T10:00:00"}, {"end_utc": stamp(0)},
                        {"min_correlation_pairs": 2}, {"recent_input_seconds": float("nan")},
                        {"max_motion_dt_seconds": 0}, {"lag_bins": -1}, {"data_kind": "fake_verified"},
                        {"max_rows": 1}, {"max_input_bytes": 1}):
            with self.assertRaises(fusion.AlignmentError):
                self.analyse(camera, pc, **options)
            self.assertEqual(csv.field_size_limit(), previous)
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
