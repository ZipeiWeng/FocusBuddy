"""USB diagnostic privacy and capability semantics, using synthetic data only."""

import asyncio  # Preload before blocking socket construction during import.
import builtins
from datetime import datetime, timedelta
import importlib.metadata
import importlib.util
import io
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch


PROBE_PATH = (Path(__file__).resolve().parents[1] / "data_collection" / "Phone"
              / "diagnostics" / "usb_capability_probe.py")


def load_probe():
    spec = importlib.util.spec_from_file_location("focusbuddy_usb_probe_test", PROBE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class UsbProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.probe = load_probe()

    def test_import_needs_no_optional_library_files_or_device_io(self):
        actual_import = builtins.__import__
        optional_imports = []

        def guarded_import(name, *args, **kwargs):
            if name.split(".")[0] in {"pymobiledevice3", "serial", "usb"}:
                optional_imports.append(name)
                raise AssertionError("Device library imported during module import")
            return actual_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=guarded_import), \
                patch("builtins.open") as file_open, patch.object(Path, "open") as path_open, \
                patch.object(socket, "socket") as connect, \
                patch.object(subprocess, "Popen") as process, \
                patch.object(sys, "dont_write_bytecode", True):
            load_probe()
        self.assertEqual(optional_imports, [])
        for operation in (file_open, path_open, connect, process):
            operation.assert_not_called()

    def test_metadata_excludes_identifiers_and_unknown_nested_values(self):
        values = {"ProductVersion": "18.0", "BuildVersion": "22A1", "ProductType": "iPhone16,1",
                  "UniqueDeviceID": "PRIVATE_UDID", "SerialNumber": "PRIVATE_SERIAL",
                  "DeviceName": "PRIVATE_NAME", "PairingRecord": {"key": "PRIVATE_KEY"}}
        selected = self.probe.select_metadata(values, True, "unknown")
        self.assertEqual(selected, {"ProductVersion": "18.0", "BuildVersion": "22A1",
                                   "ProductType": "iPhone16,1", "paired": True, "developer_mode": None})

    def test_missing_foreground_field_does_not_claim_inactive(self):
        missing = self.probe.summarize_processes([{"pid": 7, "isApplication": True}])
        self.assertEqual(missing["foreground_support"], "unsupported")
        self.assertEqual(missing["foreground_field_count"], 0)
        self.assertEqual(missing["foreground_candidates"], [])
        false = self.probe.summarize_processes([{"pid": 7, "foregroundRunning": False}])
        self.assertEqual(false["foreground_support"], "supported")
        invalid = self.probe.summarize_processes([{"foregroundRunning": "false"}])
        self.assertEqual(invalid["foreground_support"], "unusable")

    def test_process_summary_keeps_candidates_without_private_payloads_or_full_paths(self):
        result = self.probe.summarize_processes([{
            "pid": 42, "isApplication": True, "foregroundRunning": 1,
            "name": "Test App", "appName": "Test App", "bundleIdentifier": "org.example.test",
            "realAppName": "/private/PRIVATE_CONTAINER/TestApp.app/TestApp",
            "serialNumber": "PRIVATE_SERIAL", "UniqueDeviceID": "PRIVATE_UDID",
            "path": "PRIVATE_PATH", "argv": ["PRIVATE_ARGUMENT"], "secret": "PRIVATE_TOKEN"},
            {"pid": 43, "isApplication": True, "foregroundRunning": False,
             "name": "PRIVATE_BACKGROUND"}])
        self.assertEqual(len(result["foreground_candidates"]), 1)
        candidate = result["foreground_candidates"][0]
        self.assertEqual((candidate["pid"], candidate["isApplication"], candidate["foregroundRunning"]), (42, True, 1))
        self.assertNotIn("PRIVATE_", json.dumps(result))
        self.assertNotIn("/private/", json.dumps(result))

    def test_app_notifications_keep_identity_but_drop_unrelated_payload(self):
        payload = {"args": [{"appName": "Test App", "displayID": "org.example.test", "pid": 42,
                             "state": 8, "path": "PRIVATE_PATH", "token": "PRIVATE_TOKEN",
                             "timestamp": {"secret": "PRIVATE_NESTED"}}]}
        self.assertEqual(self.probe.filter_app_state("unrelatedNotification:", payload), [])
        rows = self.probe.filter_app_state("applicationStateNotification:", payload)
        self.assertEqual(rows, [{"appName": "Test App", "displayID": "org.example.test", "pid": 42, "state": 8}])
        self.assertNotIn("PRIVATE_", json.dumps(rows))

    def test_notification_schema_records_types_without_unknown_values_or_private_subtrees(self):
        class PrivateType:
            def __str__(self):
                raise AssertionError("Unknown values must not be formatted")

        payload = {"args": [{"futureState": "PRIVATE_VALUE", "count": 7, "opaque": PrivateType(),
                             "serialNumber": "PRIVATE_SERIAL", "privateKey": {"hiddenChild": "PRIVATE_KEY"},
                             "invalid/field": "PRIVATE_PATH"}, {"futureState": 2}]}
        fields = self.probe.app_state_notification_fields("applicationStateNotification:", payload)
        self.assertEqual(fields["futureState"], ["int", "str"])
        self.assertEqual(fields["count"], ["int"])
        self.assertEqual(fields["opaque"], ["other"])
        self.assertNotIn("hiddenChild", fields)
        self.assertNotIn("PRIVATE_", json.dumps(fields))
        self.assertNotIn("PrivateType", json.dumps(fields))
        self.assertEqual(self.probe.app_state_notification_fields("unrelatedNotification:", payload), {})

    def test_watch_signals_ready_once_after_subscription_and_timestamps_private_events(self):
        order = []
        service = SimpleNamespace(
            set_application_state_notifications_enabled_=AsyncMock(
                side_effect=lambda enabled: order.append("enabled" if enabled else "disabled")),
            events=SimpleNamespace(get=AsyncMock(side_effect=[
                ("applicationStateNotification:", {"appName": "Test App", "state": 8, "futureState": "PRIVATE_VALUE"}),
                ("applicationStateNotification:", {"appName": "Other App", "state": 2, "futureState": 9}),
                RuntimeError("PRIVATE_STREAM_ERROR")]))
        )
        previous_queue = object()
        dvt = SimpleNamespace(dtx=SimpleNamespace(ctx={"control_dispatch_queue": previous_queue},
                                                open_channel=AsyncMock(return_value=service)))
        ready = Mock(side_effect=lambda: order.append("ready"))
        actual_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "pymobiledevice3.services.dvt.instruments.notifications":
                return SimpleNamespace(NotificationsService=object())
            return actual_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=fake_import):
            result = asyncio.run(self.probe.watch_apps(dvt, 1, on_ready=ready))
        ready.assert_called_once_with()
        self.assertEqual(order, ["enabled", "ready", "disabled"])
        self.assertIs(dvt.dtx.ctx["control_dispatch_queue"], previous_queue)
        self.assertEqual(result["event_count"], 2)
        self.assertEqual(result["notification_fields"]["futureState"], ["int", "str"])
        stamps = [datetime.fromisoformat(result[key]) for key in
                  ("watch_started_at", "first_notification_at", "last_notification_at", "watch_finished_at")]
        self.assertEqual(stamps, sorted(stamps))
        for stamp in stamps:
            self.assertEqual(stamp.utcoffset(), timedelta(0))
        for event in result["events"]:
            self.assertLessEqual(stamps[0], datetime.fromisoformat(event["received_at"]))
            self.assertLessEqual(datetime.fromisoformat(event["received_at"]), stamps[-1])
        self.assertNotIn("PRIVATE_", json.dumps(result))

    def test_main_ready_signal_reaches_original_stdout_while_library_output_is_discarded(self):
        async def fake_probe(args, report, on_ready=None):
            print("PRIVATE_LIBRARY_OUTPUT")
            print("PRIVATE_LIBRARY_ERROR", file=sys.stderr)
            on_ready()

        output = io.StringIO()
        with patch.object(sys, "argv", [str(PROBE_PATH), "--developer", "--watch-seconds", "1"]), \
                patch.object(sys, "stdout", output), \
                patch.object(self.probe, "probe", side_effect=fake_probe), \
                patch.object(self.probe, "write_report", return_value=Path("synthetic_report.json")), \
                patch.object(importlib.metadata, "version", return_value="synthetic"), \
                patch.object(self.probe.logging, "disable"), \
                patch.object(asyncio, "set_event_loop_policy"):
            result = self.probe.main()
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue().count("app_state_watch: listening (1s)"), 1)
        self.assertNotIn("PRIVATE_", output.getvalue())

    def test_errors_never_format_raw_exception(self):
        class PrivateError(Exception):
            def __str__(self):
                raise AssertionError("Raw exception must not be formatted")

        result = self.probe.safe_error(PrivateError("PRIVATE_UDID_AND_KEY"))
        self.assertEqual(result["error_type"], "PrivateError")
        self.assertNotIn("PRIVATE_", json.dumps(result))

    def test_cleanup_awaits_aclose_preferentially_and_supports_close(self):
        preferred = SimpleNamespace(aclose=AsyncMock(), close=AsyncMock())
        fallback = SimpleNamespace(close=AsyncMock())
        asyncio.run(self.probe.close_quietly(preferred))
        asyncio.run(self.probe.close_quietly(fallback))
        preferred.aclose.assert_awaited_once_with()
        preferred.close.assert_not_called()
        fallback.close.assert_awaited_once_with()

    def test_reports_are_new_files_and_preserve_previous_reports(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            first = self.probe.write_report({"test": "first"}, output)
            original = first.read_bytes()
            second = self.probe.write_report({"test": "second"}, output)
            self.assertNotEqual(first, second)
            self.assertEqual(first.read_bytes(), original)
            self.assertEqual(json.loads(second.read_text(encoding="utf-8")), {"test": "second"})
            self.assertEqual(len(list(output.glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
