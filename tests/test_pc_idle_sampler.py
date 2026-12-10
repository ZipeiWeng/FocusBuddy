"""Opt-in, privacy and timing tests; every sampling reader is synthetic."""
from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data_fusion import pc_idle_sampler as idle
from data_fusion.sensing_alignment import analyse_alignment


class PCIdleSamplerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.collectors = []

    def tearDown(self):
        for collector in self.collectors:
            collector.close()
        self.temp.cleanup()

    def collector(self, **kwargs):
        collector = idle.PCIdleSampler(self.root / "private", **kwargs)
        self.collectors.append(collector)
        return collector

    def wait_rows(self, collector, count=1):
        limit = time.monotonic() + 1
        while collector.snapshot()["sample_rows"] < count and time.monotonic() < limit:
            time.sleep(.005)
        self.assertGreaterEqual(collector.snapshot()["sample_rows"], count)

    def rows(self, collector):
        with collector.csv_path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_disabled_creates_nothing_imports_nothing_and_starts_no_thread(self):
        collector = self.collector()
        with patch.object(idle.importlib, "import_module") as imported, patch.object(idle.threading, "Thread") as thread:
            self.assertIs(collector.start(), collector)
            result = collector.close()
        imported.assert_not_called()
        thread.assert_not_called()
        self.assertFalse(collector.directory.exists())
        self.assertEqual(result["state"], "DISABLED")
        self.assertEqual(result["sample_rows"], 0)

    def test_explicit_injected_reader_has_simulation_marker_and_no_pc_import(self):
        collector = self.collector(enabled=True, interval_seconds=.05, reader=lambda: .5)
        with patch.object(idle.importlib, "import_module") as imported:
            collector.start()
            self.wait_rows(collector, 3)
            result = collector.close()
        imported.assert_not_called()
        rows = self.rows(collector)
        self.assertTrue(result["simulation"])
        self.assertTrue(all(row["simulation"] == "True" for row in rows))
        self.assertTrue(all(row["pc_status"] == "OK" for row in rows))
        self.assertTrue(all(row["source"] == "pc" and float(row["idle_seconds"]) == .5 for row in rows))
        self.assertEqual(len({row["sample_id"] for row in rows}), len(rows))
        self.assertEqual(result["state"], "CLOSED")
        self.assertFalse(result["physical_source_verified"])

    def test_default_interval_is_two_seconds_not_two_hertz_and_close_is_prompt(self):
        collector = self.collector(enabled=True, reader=lambda: 0)
        collector.start()
        self.wait_rows(collector)
        began = time.monotonic()
        result = collector.close()
        self.assertLess(time.monotonic() - began, .4)
        self.assertEqual(result["configured_interval_seconds"], 2)
        self.assertEqual(result["configured_rate_hz"], .5)
        self.assertEqual(result["sample_rows"], 1)
        self.assertIsNone(result["actual_interval_mean_seconds"])

    def test_real_reader_is_loaded_only_after_enabled_start_without_calling_other_pc_functions(self):
        calls = []
        def synthetic_native_reader():
            calls.append("idle")
            return 1
        module = SimpleNamespace(idle_seconds=synthetic_native_reader)
        collector = self.collector(enabled=True)
        with patch.object(idle.importlib, "import_module", return_value=module) as imported:
            imported.assert_not_called()
            collector.start()
            self.wait_rows(collector)
            result = collector.close()
        imported.assert_called_once_with("data_collection.PC.focusbuddy_pc_logger")
        self.assertEqual(calls, ["idle"])
        # Internal module loading is mocked, so this unit test is NOT a real PC
        # measurement even though it verifies the no-public-reader-injection path.
        self.assertFalse(result["simulation"])
        self.assertFalse(result["physical_source_verified"])

    def test_failed_or_invalid_reads_have_error_and_null_never_idle_zero(self):
        readings = iter([None, -1, float("nan"), "PRIVATE_READER_TEXT", True])
        collector = self.collector(enabled=True, reader=lambda: next(readings))
        # This test isolates read validation. Millisecond worker intervals can
        # legitimately coincide on a coarser Windows monotonic clock, making
        # the separate clock-error guard win over INVALID_IDLE_READING. Keep
        # production validation unchanged and supply explicit advancing clocks.
        with patch.object(idle.PCIdleSampler, "_run", return_value=None):
            collector.start()
        collector._thread.join(.5)
        base = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
        for index in range(5):
            now = collector._start_monotonic + (index + 1) * 2
            with patch.object(collector, "_clock_utc", return_value=base + timedelta(seconds=index * 2)), \
                    patch.object(collector, "_clock_monotonic", side_effect=[now, now + .001]):
                collector._sample()
        result = collector.close()
        for row in self.rows(collector):
            self.assertEqual(row["pc_status"], "ERROR")
            self.assertEqual(row["idle_seconds"], "")
            self.assertEqual(row["error_code"], "INVALID_IDLE_READING")
        for path in collector.directory.iterdir():
            self.assertNotIn("PRIVATE_READER_TEXT", path.read_text(encoding="utf-8-sig"))
        self.assertEqual(result["ok_rows"], 0)

    def test_reader_exception_and_backend_unavailable_are_safe_statuses(self):
        def broken():
            raise RuntimeError("PRIVATE_EXCEPTION_BODY")
        collector = self.collector(enabled=True, reader=broken)
        collector.start()
        self.wait_rows(collector)
        collector.close()
        self.assertEqual(self.rows(collector)[0]["error_code"], "IDLE_READ_ERROR")
        for path in collector.directory.iterdir():
            self.assertNotIn("PRIVATE_EXCEPTION_BODY", path.read_text(encoding="utf-8-sig"))
        other = idle.PCIdleSampler(self.root / "unavailable", enabled=True)
        self.collectors.append(other)
        with patch.object(idle.importlib, "import_module", side_effect=SystemExit("PRIVATE_DEPENDENCY_BODY")):
            other.start()
            self.wait_rows(other)
            other.close()
        self.assertEqual(self.rows(other)[0]["error_code"], "IDLE_READER_UNAVAILABLE")

    def test_clock_anomaly_keeps_raw_utc_but_rejects_idle(self):
        previous = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
        collector = self.collector(enabled=True, interval_seconds=.05, reader=lambda: 0)
        with patch.object(idle, "_utc_now", return_value=previous):
            collector.start()
            self.wait_rows(collector, 3)
            result = collector.close()
        rows = self.rows(collector)
        self.assertEqual(rows[0]["pc_status"], "OK")
        self.assertTrue(all(row["pc_status"] == "ERROR" and row["idle_seconds"] == "" and
                            row["error_code"] == "UTC_NOT_ADVANCING" for row in rows[1:]))
        self.assertGreaterEqual(result["error_reason_counts"]["UTC_NOT_ADVANCING"], 2)

    def test_missing_utc_is_traced_as_error_with_empty_timestamp(self):
        collector = self.collector(enabled=True, reader=lambda: 0)
        with patch.object(idle, "_utc_now", return_value=datetime(2026, 12, 9, 10)):
            collector.start()
            self.wait_rows(collector)
            collector.close()
        row = self.rows(collector)[0]
        self.assertEqual(row["timestamp_utc"], "")
        self.assertEqual(row["idle_seconds"], "")
        self.assertEqual(row["error_code"], "UTC_UNAVAILABLE")

    def check_manual_clock_case(self, *, monotonic_delta, utc_delta, expected):
        collector = self.collector(enabled=True, reader=lambda: 0)
        # Bypass only the worker loop for deterministic clock-fault injection.
        # The reader remains explicitly injected and simulation=True.
        with patch.object(idle.PCIdleSampler, "_run", return_value=None):
            collector.start()
        previous = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
        collector._previous_utc = previous
        collector._previous_monotonic = collector._start_monotonic + 5
        now = collector._previous_monotonic + monotonic_delta
        with patch.object(collector, "_clock_utc", return_value=previous + timedelta(seconds=utc_delta)), \
                patch.object(collector, "_clock_monotonic", side_effect=[now, now + .001]):
            collector._sample()
        collector.close()
        row = self.rows(collector)[0]
        self.assertEqual(row["pc_status"], "ERROR")
        self.assertEqual(row["idle_seconds"], "")
        self.assertEqual(row["error_code"], expected)

    def test_monotonic_backward_step_rejects_reading(self):
        self.check_manual_clock_case(monotonic_delta=-1, utc_delta=2, expected="MONOTONIC_CLOCK_ERROR")

    def test_long_sampling_gap_rejects_reading_instead_of_implying_fresh_sample(self):
        self.check_manual_clock_case(monotonic_delta=20, utc_delta=20, expected="SAMPLING_GAP")

    def test_utc_forward_jump_keeps_clock_fault_separate_from_input_idle(self):
        self.check_manual_clock_case(monotonic_delta=2, utc_delta=10, expected="UTC_CLOCK_JUMP")

    def test_actual_monotonic_intervals_and_no_overwrite_or_restart(self):
        collector = self.collector(enabled=True, interval_seconds=.02, reader=lambda: 4)
        collector.start()
        self.wait_rows(collector, 4)
        result = collector.close()
        rows = self.rows(collector)
        self.assertEqual(rows[0]["actual_interval_seconds"], "")
        self.assertTrue(all(float(row["actual_interval_seconds"]) > 0 for row in rows[1:]))
        self.assertEqual(result["actual_interval_count"], len(rows) - 1)
        self.assertGreater(result["actual_interval_mean_seconds"], 0)
        before = collector.csv_path.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "closed_sampler"):
            collector.start()
        with self.assertRaises(FileExistsError):
            idle.PCIdleSampler(collector.directory, enabled=True, reader=lambda: 0).start()
        self.assertEqual(collector.csv_path.read_bytes(), before)

    def test_blocked_reader_close_is_bounded_and_cannot_write_after_close(self):
        entered, release = threading.Event(), threading.Event()
        def blocking():
            entered.set()
            release.wait(2)
            return 0
        collector = self.collector(enabled=True, reader=blocking)
        collector.start()
        self.assertTrue(entered.wait(.5))
        began = time.monotonic()
        result = collector.close(timeout_seconds=.02)
        self.assertLess(time.monotonic() - began, .3)
        self.assertEqual(result["state"], "STOP_TIMEOUT")
        self.assertTrue(result["thread_alive_at_close"])
        before = collector.csv_path.read_bytes()
        release.set()
        collector._thread.join(.5)
        self.assertEqual(collector.csv_path.read_bytes(), before)
        self.assertEqual(len(self.rows(collector)), 0)

    def test_manifest_paths_hash_idempotence_and_external_mutation_safety(self):
        collector = self.collector(enabled=True, reader=lambda: 0)
        self.assertIs(collector.start(), collector)
        thread = collector._thread
        self.assertIs(collector.start(), collector)
        self.assertIs(collector._thread, thread)
        self.wait_rows(collector)
        result = collector.close()
        self.assertEqual(result["csv_path"], str(collector.csv_path))
        self.assertEqual(result["manifest_path"], str(collector.manifest_path))
        self.assertEqual(result["csv_sha256"], hashlib.sha256(collector.csv_path.read_bytes()).hexdigest())
        disk = json.loads(collector.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(disk, result)
        result["privacy"]["keyboard_mouse_idle_only"] = False
        self.assertTrue(collector.close()["privacy"]["keyboard_mouse_idle_only"])
        self.assertFalse(disk["privacy"]["main_pc_logger_or_browser_started"])

    def test_collected_csv_is_compatible_with_session_alignment(self):
        collector = self.collector(enabled=True, reader=lambda: .5)
        collector.start()
        self.wait_rows(collector)
        collector.close()
        first = self.rows(collector)[0]
        when = datetime.fromisoformat(first["timestamp_utc"].replace("Z", "+00:00"))
        camera = self.root / "raw_observations.jsonl"
        camera.write_text(json.dumps({"timestamp_utc": first["timestamp_utc"], "camera_status": "CONNECTED",
            "observation": {"full_frame": {"A": {"inference_status": "OK", "raw_detections": []}}, "common_motion": {}}}) + "\n", encoding="utf-8")
        _, report = analyse_alignment(camera, collector.csv_path, session_id="synthetic_idle_integration",
            start_utc=when.isoformat(), end_utc=(when + timedelta(seconds=2)).isoformat(), data_kind="synthetic",
            output_parent=self.root / "alignment")
        self.assertEqual(report["co_observed_valid_bins"], 1)
        self.assertEqual(report["inputs"][1]["in_session_rows"], 1)

    def test_configuration_requires_explicit_enable_and_valid_intervals(self):
        for kwargs in ({"enabled": 1}, {"interval_seconds": 0}, {"interval_seconds": float("nan")}, {"reader": 4}):
            with self.assertRaises(ValueError):
                idle.PCIdleSampler(self.root / "bad", **kwargs)
        self.assertFalse((self.root / "bad").exists())


if __name__ == "__main__":
    unittest.main()
