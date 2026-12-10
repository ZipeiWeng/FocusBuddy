"""Bounded, read-only USB capability probe; never updates the phone tracker.

Run with the isolated pymobiledevice3 environment. --developer only queries
existing developer services; it never pairs, enables Developer Mode, or mounts
a DDI. Reports contain selected metadata, never UDIDs or pairing records.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib.metadata
import io
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

DEFAULT_OUTPUT = Path(__file__).resolve().parents[3] / "data/Phone/usb_probe"
APP_FIELDS = {"appName", "displayID", "pid", "state", "state_description",
              "elevated_state", "elevated_state_description", "timestamp"}
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def safe_error(exc: Exception) -> dict[str, str]:
    """Do not copy an exception message: it can contain a phone identifier."""
    name = type(exc).__name__
    reasons = {
        "ConnectionFailedToUsbmuxdError": "apple_mobile_device_service_unavailable",
        "NoDeviceConnectedError": "no_usb_device",
        "DeviceNotFoundError": "no_usb_device",
        "NotPairedError": "existing_trust_required",
        "PasswordRequiredError": "unlock_device_required",
        "InvalidServiceError": "service_unavailable_check_developer_mode_and_ddi",
        "DeveloperDiskImageServiceError": "developer_disk_image_service_unavailable",
        "DeviceFeatureNotSupportedError": "feature_not_supported",
        "TimeoutError": "query_timed_out",
        "ModuleNotFoundError": "isolated_pymobiledevice3_environment_required",
    }
    return {"error_type": name, "reason": reasons.get(name, "query_failed")}


def select_metadata(values: dict, paired: bool, developer_mode: Any) -> dict:
    selected = {key: values[key] for key in ("ProductVersion", "BuildVersion", "ProductType")
                if isinstance(values.get(key), str)}
    selected.update(paired=bool(paired), developer_mode=developer_mode if type(developer_mode) is bool else None)
    return selected


def summarize_processes(processes: list[dict]) -> dict:
    """Missing foregroundRunning means unsupported, not a false observation."""
    rows = [row for row in processes if isinstance(row, dict)]
    present = [row for row in rows if "foregroundRunning" in row]
    usable = [row for row in present if type(row["foregroundRunning"]) in (bool, int)
              and row["foregroundRunning"] in (False, True)]
    candidates = []
    for row in usable:
        if not bool(row["foregroundRunning"]) or not bool(row.get("isApplication")):
            continue
        selected = {key: row[key] for key in ("pid", "isApplication", "foregroundRunning")
                    if key in row and type(row[key]) in (int, bool)}
        for key in ("name", "appName", "bundleIdentifier", "realAppName"):
            value = row.get(key)
            if not isinstance(value, str) or (key == "bundleIdentifier" and any(c in value for c in "/\\")):
                continue
            selected[key] = PurePosixPath(value.replace("\\", "/")).name[:256].replace("\r", " ").replace("\n", " ")
        candidates.append(selected)
    schema = {key for row in rows for key in row if isinstance(key, str) and key.isidentifier()
              and len(key) <= 64 and not any(x in key.lower() for x in ("serial", "udid", "certificate", "key", "password", "uniquedevice"))}
    return {"process_count": len(rows),
            "field_names": sorted(schema),
            "foreground_field_count": len(present),
            "foreground_support": "supported" if usable else "unusable" if present else "unsupported",
            "foreground_candidates": candidates,
            "interpretation": "capability_observation_only_not_validated_for_app_tracking"}
def filter_app_state(selector: str, payload: Any) -> list[dict]:
    """Only accept application-state notifications and the explicit allowlist."""
    if selector != "applicationStateNotification:":
        return []
    result = []

    def visit(value: Any, depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item, depth + 1)
        elif isinstance(value, dict):
            row = {}
            for key in APP_FIELDS:
                item = value.get(key)
                if type(item) in (str, int, float, bool):
                    row[key] = item[:256].replace("\r", " ").replace("\n", " ") if isinstance(item, str) else item
                elif key == "timestamp" and isinstance(item, datetime):
                    row[key] = item.isoformat()
            if row:
                result.append(row)
            else:
                for key in ("value", "payload", "args"):
                    if key in value:
                        visit(value[key], depth + 1)

    visit(payload)
    return result

def app_state_notification_fields(selector: str, payload: Any) -> dict[str, list[str]]:
    """Describe application-state structure without retaining unknown values."""
    if selector != "applicationStateNotification:":
        return {}
    fields = {}
    def visit(value, depth=0):
        if depth > 6:
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item, depth + 1)
        elif isinstance(value, dict):
            for key, item in value.items():
                if (not isinstance(key, str) or not key.isidentifier() or len(key) > 64
                        or any(word in key.lower() for word in
                               ("serial", "udid", "key", "certificate", "password", "uniquedevice"))):
                    continue
                kind = type(item)
                fields.setdefault(key, set()).add(kind.__name__ if kind in
                    (str, int, float, bool, dict, list, tuple, bytes, type(None), datetime) else "other")
                visit(item, depth + 1)
    visit(payload)
    return {key: sorted(kinds) for key, kinds in sorted(fields.items())}

def write_report(report: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path = output_dir / f"usb_capabilities_{stamp}_{uuid4().hex[:8]}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    return path
def select_device_info(value: Any, kind: str) -> dict:
    allowed = ({"locked", "isLocked", "deviceLocked", "isDeviceLocked", "passcodeRequired",
                "deviceUnlockedSinceBoot", "unlockedSinceBoot"} if kind == "lock" else
               {"displayId", "primary", "external", "active", "backlightState"})
    if not isinstance(value, dict):
        return {"response_type": type(value).__name__}
    selected = {key: item for key, item in value.items() if key in allowed and type(item) in (bool, int, str)}
    # Unknown values stay private; expose only schema names needed to identify a capability.
    selected["response_fields"] = sorted(key for key in value if isinstance(key, str)
                                          and key.isidentifier() and len(key) <= 64
                                          and not any(x in key.lower() for x in ("serial", "udid", "certificate", "key")))
    if kind == "display" and isinstance(value.get("displays"), list):
        selected["displays"] = [select_device_info(row, "display") for row in value["displays"] if isinstance(row, dict)]
    return selected
async def capture(report: dict, name: str, operation, timeout: float, select=None):
    step = {"step": name, "started_at": utc_now()}
    report["steps"].append(step)
    try:
        value = await asyncio.wait_for(operation(), timeout)
        if select is not None:
            step["data"] = select(value)
        step["status"] = "ok"
        return value
    except Exception as exc:
        step.update(status="unavailable", **safe_error(exc))
        return None
async def close_quietly(resource) -> None:
    with contextlib.suppress(Exception):
        close = getattr(resource, "aclose", None) or resource.close
        await asyncio.wait_for(close(), 3)
async def watch_apps(dvt, seconds: int, on_ready=None) -> dict:
    from pymobiledevice3.services.dvt.instruments.notifications import NotificationsService
    queue = asyncio.Queue()
    old_queue = dvt.dtx.ctx.get("control_dispatch_queue")
    dvt.dtx.ctx["control_dispatch_queue"] = queue  # Some devices send app events on channel 0.
    service = None
    tasks = []
    events = []
    count = 0
    data = {"watch_seconds": seconds, "event_count": 0, "events": events,
            "notification_fields": {}, "memory_notifications_enabled": False}
    try:
        service = await dvt.dtx.open_channel(NotificationsService)
        await service.set_application_state_notifications_enabled_(True)
        deadline = asyncio.get_running_loop().time() + seconds
        data["watch_started_at"] = utc_now()
        if on_ready is not None:
            on_ready()
        tasks = [asyncio.create_task(q.get()) for q in (queue, service.events)]
        while (remaining := deadline - asyncio.get_running_loop().time()) > 0:
            done, _ = await asyncio.wait(tasks, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                break
            for task in done:
                index = tasks.index(task)
                try:
                    item = task.result()
                except Exception as exc:
                    data["stream_error"] = safe_error(exc)
                    return data
                if isinstance(item, (tuple, list)) and len(item) == 2:
                    if item[0] == "applicationStateNotification:":
                        now = utc_now()
                        data.setdefault("first_notification_at", now)
                        data["last_notification_at"] = now
                        for key, kinds in app_state_notification_fields(item[0], item[1]).items():
                            data["notification_fields"][key] = sorted(set(data["notification_fields"].get(key, [])) | set(kinds))
                    rows = filter_app_state(item[0], item[1])
                    count += len(rows)
                    if len(events) < 1000:
                        events.extend({"received_at": utc_now(), **row} for row in rows[:1000 - len(events)])
                tasks[index] = asyncio.create_task((queue, service.events)[index].get())
        return data
    finally:
        data.update(watch_finished_at=utc_now(), event_count=count, truncated=count > len(events))
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if service is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(service.set_application_state_notifications_enabled_(False), 2)
        if old_queue is None:
            dvt.dtx.ctx.pop("control_dispatch_queue", None)
        else:
            dvt.dtx.ctx["control_dispatch_queue"] = old_queue
async def probe(args, report: dict, on_ready=None) -> None:
    from pymobiledevice3 import usbmux
    from pymobiledevice3.lockdown import create_using_usbmux
    devices = await capture(report, "usb_enumeration", usbmux.list_devices, args.timeout,
                            lambda rows: {"usb_device_count": sum(d.is_usb for d in rows)})
    if devices is None:
        return
    usb = [device for device in devices if device.is_usb]
    if not usb or (len(usb) > 1 and args.device_index is None):
        report["selection"] = "no_usb_device" if not usb else "multiple_devices_use_device_index"
        return
    index = args.device_index if args.device_index is not None else 0
    if index >= len(usb):
        report["selection"] = "device_index_out_of_range"
        return
    serial = usb[index].serial  # Internal only: never included in output.
    client = await capture(report, "existing_usb_trust", lambda: create_using_usbmux(
        serial=serial, connection_type="USB", autopair=False, pair_timeout=0), args.timeout)
    if client is None:
        return
    try:
        mode = await capture(report, "developer_mode_query", client.get_developer_mode_status, args.timeout,
                             lambda value: value if type(value) is bool else None)
        report["metadata"] = select_metadata(client.all_values, client.paired, mode)
    finally:
        await close_quietly(client)
    if not args.developer:
        return
    if not report["metadata"]["paired"] or mode is not True:
        report["developer_probe"] = "skipped_existing_trust_and_developer_mode_required"
        return
    from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
    from pymobiledevice3.remote.core_device.device_info import DeviceInfoService
    from pymobiledevice3.services.dvt.instruments.dvt_provider import DvtProvider
    from pymobiledevice3.services.dvt.instruments.device_info import DeviceInfo
    tunnel = UserspaceRsdTunnel(serial=serial, autopair=False, remotepairing_fallback=False)
    try:
        rsd = await capture(report, "usb_developer_tunnel", tunnel.aopen, args.timeout)
        if rsd is None:
            return
        async def query_core(method):
            service = DeviceInfoService(rsd)
            try:
                await service.connect()
                return await getattr(service, method)()
            finally:
                await close_quietly(service)
        await capture(report, "lock_state", lambda: query_core("get_lockstate"), args.timeout,
                      lambda value: select_device_info(value, "lock"))
        await capture(report, "display_info", lambda: query_core("get_display_info"), args.timeout,
                      lambda value: select_device_info(value, "display"))
        dvt = DvtProvider(rsd)
        try:
            await capture(report, "dvt_connection", dvt.connect, args.timeout)
            if report["steps"][-1]["status"] != "ok":
                return
            async def processes():
                async with DeviceInfo(dvt) as service:
                    return await service.proclist()
            await capture(report, "dvt_processes", processes, args.timeout, summarize_processes)
            if args.watch_seconds is not None:
                await capture(report, "app_state_watch", lambda: watch_apps(dvt, args.watch_seconds, on_ready),
                              args.watch_seconds + args.timeout + 5, lambda value: value)
        finally:
            await close_quietly(dvt)
    finally:
        await close_quietly(tunnel)
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--developer", action="store_true", help="Probe existing developer services without changing settings.")
    parser.add_argument("--watch-seconds", type=int, choices=range(1, 61), metavar="1..60")
    parser.add_argument("--timeout", type=float, default=4, help="Per-query timeout in seconds (1..30; default 4).")
    parser.add_argument("--device-index", type=int, help="Zero-based USB device index; identifiers are never printed.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if not 1 <= args.timeout <= 30 or (args.device_index is not None and args.device_index < 0):
        parser.error("timeout must be 1..30 and device-index must be nonnegative")
    if args.watch_seconds is not None and not args.developer:
        parser.error("--watch-seconds requires --developer")
    report = {"created_at": utc_now(), "mode": "read_only_capability_probe", "steps": []}
    logging.disable(logging.CRITICAL)
    try:
        report["pymobiledevice3_version"] = importlib.metadata.version("pymobiledevice3")
        if hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        class Discard(io.TextIOBase):
            def write(self, value):
                return len(value)
        original_stdout = sys.stdout
        def on_ready():
            print(f"app_state_watch: listening ({args.watch_seconds}s)", file=original_stdout, flush=True)
        with contextlib.redirect_stdout(Discard()), contextlib.redirect_stderr(Discard()):
            asyncio.run(probe(args, report, on_ready))
    except KeyboardInterrupt:
        report["interrupted"] = True
    except Exception as exc:
        report["probe_error"] = safe_error(exc)
    report["finished_at"] = utc_now()
    try:
        path = write_report(report, args.output_dir)
    except Exception as exc:
        print("Report unavailable: " + safe_error(exc)["error_type"])
        return 1
    for step in report["steps"]:
        print(f"{step['step']}: {step['status']}" + (f" ({step['reason']})" if "reason" in step else ""))
    for key in ("selection", "developer_probe"):
        if key in report:
            print(report[key])
    if "probe_error" in report:
        print("Probe unavailable: " + report["probe_error"]["reason"])
    print("Report: " + str(path))
    return 1 if "probe_error" in report or "selection" in report or report.get("interrupted") or any(
        step["status"] != "ok" for step in report["steps"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
