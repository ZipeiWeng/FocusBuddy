"""Opt-in PC keyboard/mouse idle sampler for a single private Camera study.

No foreground application, window title, URL, typed content or audio is read.
The existing Windows idle reader is imported only inside an enabled start().
Injected readers are always marked simulation=True. This module itself never
starts the main PC logger or browser receiver and never edits their settings.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import threading
import time
import uuid

from data_collection.Camera.ai_pose_paths import local_path


FIELDS = ["timestamp_utc", "source", "idle_seconds", "pc_status", "sample_id",
          "monotonic_elapsed_seconds", "actual_interval_seconds", "reader_duration_ms", "error_code", "simulation"]


def _utc_now():
    return datetime.now(timezone.utc)


def _utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        return None
    return value.astimezone(timezone.utc)


def _iso(value):
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PCIdleSampler:
    """Small opt-in 0.5 Hz collector; two-second intervals are the default.

    start() and close() are idempotent. A closed enabled collector cannot restart
    or overwrite its file. close() returns a metadata manifest and waits at most
    timeout_seconds (default 0.5 s); a stuck injected reader cannot append later.
    """

    def __init__(self, directory, enabled=False, interval_seconds=2, reader=None):
        if type(enabled) is not bool:
            raise ValueError("enabled_must_be_explicit_boolean")
        interval = _finite(interval_seconds)
        if interval is None or not .01 <= interval <= 3600:
            raise ValueError("interval_seconds_must_be_0_01_to_3600")
        if reader is not None and not callable(reader):
            raise ValueError("injected_reader_must_be_callable")
        self.directory = Path(directory)
        self.enabled, self.interval_seconds = enabled, interval
        self.simulation = reader is not None
        self.csv_path = self.directory / "pc_idle_samples.csv"
        self.manifest_path = self.directory / "pc_idle_manifest.json"
        self.session_id = uuid.uuid4().hex
        self._reader = reader
        self._reader_unavailable = False
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._thread = self._stream = self._writer = None
        self._started = self._closed = False
        self._start_monotonic = self._previous_monotonic = self._previous_utc = None
        self._start_utc = self._end_utc = self._last_utc = None
        self._rows = self._ok = 0
        self._errors = Counter()
        self._interval_count = 0
        self._interval_total = 0.
        self._interval_min = self._interval_max = None
        self._state = "DISABLED" if not enabled else "NOT_STARTED"
        self._last_manifest = None

    @staticmethod
    def _clock_utc():
        try:
            return _utc(_utc_now())
        except Exception:
            return None

    @staticmethod
    def _clock_monotonic():
        try:
            return _finite(time.monotonic())
        except Exception:
            return None

    def start(self):
        with self._lock:
            if not self.enabled:
                return self
            if self._closed:
                raise RuntimeError("closed_sampler_requires_new_instance_and_directory")
            if self._started:
                return self
            self.directory = local_path(self.directory)
            self.csv_path = self.directory / "pc_idle_samples.csv"
            self.manifest_path = self.directory / "pc_idle_manifest.json"
            if self.csv_path.exists() or self.manifest_path.exists():
                raise FileExistsError("refusing_to_overwrite_existing_pc_idle_evidence")
            self.directory.mkdir(parents=True, exist_ok=True)
            self._stream = self.csv_path.open("x", encoding="utf-8-sig", newline="")
            self._writer = csv.DictWriter(self._stream, fieldnames=FIELDS)
            self._writer.writeheader()
            self._stream.flush()
            if self._reader is None:
                try:
                    module = importlib.import_module("data_collection.PC.focusbuddy_pc_logger")
                    self._reader = module.idle_seconds
                except (Exception, SystemExit):
                    self._reader_unavailable = True
            self._start_utc = self._clock_utc()
            self._start_monotonic = self._clock_monotonic()
            self._started, self._state = True, "STARTED"
            self._save_manifest(self.snapshot())
            self._thread = threading.Thread(target=self._run, name="FocusBuddyPCIdle", daemon=True)
            self._thread.start()
        return self

    def _sample(self):
        # No lock is held while invoking the native/injected reader. close() can
        # stop promptly even if a test reader blocks; the stop guard below then
        # prevents writing through a closed stream when that reader returns.
        stamp, mono = self._clock_utc(), self._clock_monotonic()
        reason, raw = None, None
        if self._reader_unavailable:
            reason = "IDLE_READER_UNAVAILABLE"
        else:
            try:
                raw = self._reader()
            except Exception:
                reason = "IDLE_READ_ERROR"
        duration_end = self._clock_monotonic()
        idle = _finite(raw)
        if reason is None and (idle is None or not 0 <= idle <= 1_000_000_000):
            reason = "INVALID_IDLE_READING"
        if stamp is None:
            reason = "UTC_UNAVAILABLE"
        delta = mono - self._previous_monotonic if mono is not None and self._previous_monotonic is not None else None
        elapsed = mono - self._start_monotonic if mono is not None and self._start_monotonic is not None else None
        if mono is None or (delta is not None and delta <= 0) or (elapsed is not None and elapsed < 0):
            reason = "MONOTONIC_CLOCK_ERROR"
            delta = None
        elif delta is not None and delta > max(self.interval_seconds * 3, self.interval_seconds + 2):
            reason = "SAMPLING_GAP"
        if stamp is not None and self._previous_utc is not None:
            utc_delta = (stamp - self._previous_utc).total_seconds()
            if utc_delta <= 0:
                reason = "UTC_NOT_ADVANCING"
            elif delta is not None and abs(utc_delta - delta) > 2.:
                reason = "UTC_CLOCK_JUMP"
        if reason:
            idle = None
        row = {"timestamp_utc": _iso(stamp) or "", "source": "pc", "idle_seconds": idle,
            "pc_status": "ERROR" if reason else "OK", "sample_id": uuid.uuid4().hex,
            "monotonic_elapsed_seconds": round(elapsed, 6) if elapsed is not None and elapsed >= 0 else None,
            "actual_interval_seconds": round(delta, 6) if delta is not None and delta > 0 else None,
            "reader_duration_ms": round((duration_end - mono) * 1000, 3)
                if duration_end is not None and mono is not None and duration_end >= mono else None,
            "error_code": reason or "", "simulation": self.simulation}
        with self._lock:
            if self._stop.is_set() or self._closed:
                return
            self._writer.writerow(row)
            self._stream.flush()
            self._rows += 1
            self._ok += int(reason is None)
            if reason:
                self._errors[reason] += 1
            if delta is not None and delta > 0:
                self._interval_count += 1
                self._interval_total += delta
                self._interval_min = delta if self._interval_min is None else min(self._interval_min, delta)
                self._interval_max = delta if self._interval_max is None else max(self._interval_max, delta)
            self._last_utc = stamp
            self._previous_utc, self._previous_monotonic = stamp, mono

    def _run(self):
        try:
            while not self._stop.is_set():
                began = self._clock_monotonic()
                self._sample()
                ended = self._clock_monotonic()
                duration = ended - began if began is not None and ended is not None and ended >= began else 0.
                if self._stop.wait(max(.001, self.interval_seconds - duration)):
                    break
        except Exception:
            # Do not print exception bodies, reader returns or private paths.
            with self._lock:
                self._state = "WRITER_ERROR"
                self._errors["COLLECTOR_WRITE_ERROR"] += 1
            self._stop.set()

    def snapshot(self):
        with self._lock:
            return {"schema_version": "pc_idle_sampler_v1", "session_id": self.session_id,
                "enabled": self.enabled, "state": self._state, "simulation": self.simulation,
                "reader_source": "injected_reader" if self.simulation else "existing_windows_GetLastInputInfo",
                "configured_interval_seconds": self.interval_seconds, "configured_rate_hz": 1 / self.interval_seconds,
                "started_at_utc": _iso(self._start_utc), "closed_at_utc": _iso(self._end_utc),
                "last_sample_timestamp_utc": _iso(self._last_utc), "sample_rows": self._rows,
                "ok_rows": self._ok, "error_rows": self._rows - self._ok,
                "error_reason_counts": dict(self._errors), "actual_interval_count": self._interval_count,
                "actual_interval_mean_seconds": self._interval_total / self._interval_count if self._interval_count else None,
                "actual_interval_min_seconds": self._interval_min, "actual_interval_max_seconds": self._interval_max,
                "csv_file": "pc_idle_samples.csv", "csv_path": str(self.csv_path),
                "manifest_path": str(self.manifest_path), "fields": list(FIELDS),
                "privacy": {"keyboard_mouse_idle_only": True, "app_title_url_typed_content_or_audio_read": False,
                    "main_pc_logger_or_browser_started": False, "existing_pc_config_modified": False},
                "clock_policy": {"actual_intervals_use_monotonic": True, "utc_jump_tolerance_seconds": 2.,
                    "clock_anomaly_rows_have_error_and_null_idle": True,
                    "same_host_timestamps_prove_hardware_synchronisation": False},
                "physical_source_verified": False, "activity_or_attention_inference": False,
                "network_calls": 0, "training_started": False}

    def _save_manifest(self, value):
        temporary = self.manifest_path.with_name("pc_idle_manifest." + self.session_id + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temporary.replace(self.manifest_path)

    def close(self, timeout_seconds=.5):
        timeout = _finite(timeout_seconds)
        if timeout is None or not 0 <= timeout <= 5:
            raise ValueError("close_timeout_seconds_must_be_0_to_5")
        with self._lock:
            if self._last_manifest is not None:
                return deepcopy(self._last_manifest)
            if not self.enabled or not self._started:
                self._closed = True
                self._last_manifest = self.snapshot()
                return deepcopy(self._last_manifest)
            self._stop.set()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout)
        with self._lock:
            self._closed = True
            self._end_utc = self._clock_utc()
            alive = bool(thread is not None and thread.is_alive())
            if self._state != "WRITER_ERROR":
                self._state = "STOP_TIMEOUT" if alive else "CLOSED"
            self._stream.flush()
            self._stream.close()
            value = self.snapshot()
            value.update(thread_alive_at_close=alive, csv_sha256=_file_sha(self.csv_path))
            self._save_manifest(value)
            self._last_manifest = value
            return deepcopy(value)
