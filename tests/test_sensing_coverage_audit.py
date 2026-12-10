"""Synthetic metadata audit tests: never use a camera, network, or private rows."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera import sensing_coverage_audit as audit


class CoverageAuditTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.out = self.root / "out"

    def tearDown(self):
        self.directory.cleanup()

    def csv(self, name, fields, rows):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields)
            writer.writerows(rows)
        return path

    def run_audit(self, *inputs, **kwargs):
        return audit.audit_coverage(inputs, self.out, **kwargs)

    def test_mixed_pc_browser_no_private_body_or_source_leakage(self):
        private = "PRIVATE_TITLE_APP_URL_AND_UNKNOWN_SOURCE"
        path = self.csv("mixed.csv", ["timestamp_utc", "source", "activity_title", "domain"], [
            ["2026-12-01T00:00:00Z", "pc", private, private],
            ["2026-12-01T00:00:30Z", "browser", private, private],
            ["2026-12-01T00:01:00Z", private, private, private],
        ])
        folder, result = self.run_audit(audit.CoverageInput(path, "pc"))
        sources = {item["source"]: item for item in result["sources"]}
        self.assertEqual(set(sources), {"pc", "browser", "pc_unknown_source"})
        self.assertEqual(sources["browser"]["data_model"], "event")
        self.assertEqual(sources["pc_unknown_source"]["data_model"], "unknown")
        for artifact in folder.iterdir():
            self.assertNotIn(private, artifact.read_text(encoding="utf-8-sig"))
        self.assertEqual(len(list(folder.iterdir())), 6)

    def test_legacy_phone_three_and_four_columns_event_not_sampling(self):
        paths = [self.csv("phone3.csv", ["received_at_utc", "app", "event"], [
                    ["2026-12-01T00:00:00Z", "private", "private"],
                    ["2026-12-01T00:10:00Z", "private", "private"]]),
                 self.csv("phone4.csv", ["received_at_utc", "source", "app", "event"], [
                    ["2026-12-02T01:00:00+01:00", "private", "private", "private"]])]
        _, result = self.run_audit(*(audit.CoverageInput(path, "phone") for path in paths))
        source = result["sources"][0]
        self.assertEqual(source["rows"], 3)
        self.assertEqual(source["utc_dates"], ["2026-12-01", "2026-12-02"])
        self.assertFalse(source["sampling_period_inferred"])
        self.assertFalse(source["continuous_monitoring_established"])
        self.assertEqual(source["maximum_observation_gap_seconds"], 85800)
        self.assertEqual(result["files"][0]["timestamp_field"], "received_at_utc")
        self.assertIn("receipt", result["files"][0]["timestamp_semantics"])

    def test_camera_failure_rows_not_converted_into_empty_valid_frames(self):
        camera = self.csv("camera.csv", ["observed_at_utc", "camera_status", "person_detected"], [
            ["2026-12-01T00:00:00Z", "CONNECTED", "false"],
            ["2026-12-01T00:01:00Z", "CAPTURE_FAILED", ""],
            ["2026-12-01T00:02:00Z", "PRIVATE_ERROR", ""],
        ])
        phone = self.csv("phone.csv", ["received_at_utc", "app", "event"], [
            ["2026-12-01T00:01:00Z", "private", "private"]])
        _, result = self.run_audit(audit.CoverageInput(camera, "camera"), audit.CoverageInput(phone, "phone"))
        cam = next(item for item in result["sources"] if item["source"] == "camera")
        self.assertEqual(cam["rows"], 3)
        self.assertEqual(cam["observed_bin_count"], 3)
        self.assertEqual(cam["usable_timestamp_bin_count"], 1)
        self.assertEqual(cam["camera_status_counts"], {"CAPTURE_FAILED": 1, "CONNECTED": 1, "UNKNOWN": 1})
        self.assertEqual(result["source_pairs"][0]["same_bin_observation_count"], 1)
        self.assertEqual(result["source_pairs"][0]["same_bin_usable_timestamp_count"], 0)

    def test_timestamp_quality_offsets_duplicates_and_out_of_order(self):
        path = self.csv("camera.csv", ["timestamp_utc", "camera_status"], [
            ["2026-12-01T01:00:00+01:00", "CONNECTED"],
            ["2026-12-01T00:00:02Z", "CONNECTED"],
            ["2026-12-01T00:00:02Z", "CONNECTED"],
            ["2026-12-01T00:00:01Z", "CONNECTED"],
            ["2026-12-01T00:00:11Z", "CONNECTED"],
            ["2026-12-01T00:00:00", "CONNECTED"], ["not time", "CONNECTED"], ["", "CONNECTED"],
        ])
        _, result = self.run_audit(audit.CoverageInput(path, "camera"))
        source = result["sources"][0]
        self.assertEqual((source["valid_utc_rows"], source["invalid_utc_rows"]), (5, 3))
        self.assertEqual(source["invalid_utc_reasons"], {"malformed": 1, "missing": 1, "timezone_missing": 1})
        self.assertEqual(source["duplicate_timestamp_rows"], 1)
        self.assertEqual(source["out_of_order_rows_within_input"], 1)
        self.assertEqual(source["interarrival_p50_seconds"], 1)
        self.assertEqual(source["interarrival_p95_seconds"], 8.2)
        self.assertEqual(source["maximum_observation_gap_seconds"], 9)

    def test_identical_backup_copies_not_additional_sensing(self):
        path = self.csv("first.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z"]])
        copy = self.root / "backup.csv"
        copy.write_bytes(path.read_bytes())
        _, result = self.run_audit(audit.CoverageInput(path, "pc"), audit.CoverageInput(copy, "phone"))
        self.assertEqual(sum(item["rows"] for item in result["sources"]), 1)
        self.assertEqual(len(result["sources"]), 1)
        self.assertEqual(result["files"][1]["duplicate_of"], "first.csv")
        self.assertIn("same_content_declared_as_different_source_not_independent_evidence", result["files"][1]["warnings"])

    def test_same_fixed_bin_never_claims_synchronized_acquisition(self):
        pc = self.csv("pc.csv", ["timestamp_utc", "source"], [["2026-12-01T00:00:00Z", "pc"]])
        phone = self.csv("phone.csv", ["received_at_utc"], [["2026-12-01T00:00:59Z"]])
        _, result = self.run_audit(audit.CoverageInput(pc, "pc"), audit.CoverageInput(phone, "phone"))
        pair = result["source_pairs"][0]
        self.assertFalse(pair["time_envelopes_overlap"])
        self.assertEqual(pair["same_bin_observation_count"], 1)
        self.assertFalse(pair["synchronized_acquisition_established"])
        self.assertFalse(pair["causal_or_activity_inference_established"])

    def test_fractional_seconds_envelopes_compared_as_times_not_strings(self):
        pc = self.csv("pc.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z"], ["2026-12-01T00:00:00.5Z"]])
        phone = self.csv("phone.csv", ["received_at_utc"], [["2026-12-01T00:00:00.25Z"]])
        _, result = self.run_audit(audit.CoverageInput(pc, "pc"), audit.CoverageInput(phone, "phone"))
        self.assertTrue(result["source_pairs"][0]["time_envelopes_overlap"])

    def test_disjoint_dates_no_cooccurrence_and_legacy_missing_source_recorded(self):
        pc = self.csv("pc.csv", ["timestamp_utc"], [["2026-12-01T23:59:59Z"]])
        phone = self.csv("phone.csv", ["received_at_utc"], [["2026-12-02T00:00:00Z"]])
        _, result = self.run_audit(audit.CoverageInput(pc, "pc"), audit.CoverageInput(phone, "phone"))
        self.assertEqual(result["source_pairs"][0]["same_bin_observation_count"], 0)
        self.assertFalse(result["source_pairs"][0]["time_envelopes_overlap"])
        self.assertIn("legacy_missing_source_inferred_pc_from_explicit_argument", result["files"][0]["warnings"])

    def test_unrecognized_header_does_not_export_header_contents(self):
        path = self.csv("unsupported.csv", ["PRIVATE_HEADER_CONTENT"], [["PRIVATE_VALUE"]])
        folder, result = self.run_audit(audit.CoverageInput(path, "pc"))
        self.assertEqual(result["files"][0]["audit_status"], "unsupported_timestamp_header")
        self.assertIsNone(result["files"][0]["rows"])
        for artifact in folder.iterdir():
            text = artifact.read_text(encoding="utf-8-sig")
            self.assertNotIn("PRIVATE_HEADER_CONTENT", text)
            self.assertNotIn("PRIVATE_VALUE", text)

    def test_changed_input_rejected_without_export(self):
        path = self.csv("pc.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z"]])
        with patch.object(audit, "_sha", side_effect=["a", "b"]):
            with self.assertRaisesRegex(audit.CoverageAuditError, "input_changed"):
                self.run_audit(audit.CoverageInput(path, "pc"))
        self.assertFalse(self.out.exists())

    def test_limits_validation_and_csv_global_limit_restored(self):
        path = self.csv("pc.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z"], ["2026-12-01T00:00:01Z"]])
        before = csv.field_size_limit()
        for kwargs in ({"max_rows": 1}, {"max_input_bytes": 1}, {"bin_seconds": 0}, {"bin_seconds": 1.5}):
            with self.assertRaises(audit.CoverageAuditError):
                self.run_audit(audit.CoverageInput(path, "pc"), **kwargs)
            self.assertEqual(csv.field_size_limit(), before)
        with self.assertRaises(audit.CoverageAuditError):
            self.run_audit()
        self.assertFalse(self.out.exists())

    def test_ambiguous_duplicate_headers_and_malformed_width_rejected(self):
        duplicates = self.csv("duplicate.csv", ["timestamp_utc", "timestamp_utc"], [["private", "private"]])
        malformed = self.csv("malformed.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z", "PRIVATE_EXTRA"]])
        for path in (duplicates, malformed):
            with self.assertRaises(audit.CoverageAuditError) as error:
                self.run_audit(audit.CoverageInput(path, "pc"))
            self.assertNotIn("PRIVATE", str(error.exception))

    def test_explicit_scope_immutable_history_new_output_each_run_no_media(self):
        path = self.csv("pc.csv", ["timestamp_utc"], [["2026-12-01T00:00:00Z"]])
        ignored = self.csv("not_selected.csv", ["timestamp_utc"], [["2026-11-01T00:00:00Z"]])
        originals = {item: hashlib.sha256(item.read_bytes()).hexdigest() for item in (path, ignored)}
        first, result = self.run_audit(audit.CoverageInput(path, "pc"))
        second, _ = self.run_audit(audit.CoverageInput(path, "pc"))
        self.assertNotEqual(first, second)
        self.assertEqual(len(result["files"]), 1)
        self.assertEqual(result["sources"][0]["utc_dates"], ["2026-12-01"])
        self.assertEqual(json.loads((first / "audit.json").read_text(encoding="utf-8")), result)
        self.assertTrue(all(item.suffix in {".csv", ".json", ".md"} for item in first.iterdir()))
        for item, digest in originals.items():
            self.assertEqual(hashlib.sha256(item.read_bytes()).hexdigest(), digest)


if __name__ == "__main__":
    unittest.main()
