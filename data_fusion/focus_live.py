"""Local intake and complete-window scheduling for a running focus session."""
from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from io import BytesIO
import os
from pathlib import Path
import stat

from data_collection.Camera.ai_pose_paths import local_path

from .focus_decision import FusionConfig, TaskProfile, _FocusState, infer_focus
from .focus_evidence import (
    _CAMERA_OBSERVATION_FIELDS, _CAMERA_VERIFICATION_FIELDS, _csv_records, _frame_identity,
    _unpaired_camera_sample, _verification_sample, read_phone, read_timeline,
)
from .sensing_alignment import _time


_CAMERA_BATCH_BYTES = 4 * 1024 * 1024
_CAMERA_ANCHOR_BYTES = 256
_CAMERA_PENDING_LIMIT = 256
_CAMERA_PENDING_CHARS = 4 * 1024 * 1024


def _utc(stamp):
    if isinstance(stamp, datetime):
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            raise ValueError("live_timestamp_timezone_required")
        return stamp.astimezone(timezone.utc)
    return _time(stamp)


class LiveFocus:
    """Release each complete window once, only using evidence already received."""

    def __init__(self, profile, *, start_utc, config=FusionConfig(), include_review_context=False,
                 include_workstation=False, incremental=False):
        if not isinstance(profile, TaskProfile) or not isinstance(config, FusionConfig):
            raise ValueError("invalid_focus_configuration")
        self.profile, self.config = profile, config
        self.include_review_context = include_review_context
        self.include_workstation = include_workstation
        self.start = _utc(start_utc)
        self._step = timedelta(seconds=config.window_seconds)
        self._last_receipt = self._last_end = self.start
        self._emitted = 0
        self._state = _FocusState() if incremental else None
        self._originals = {}
        self._evidence = []

    def seed_recent(self, previous, *, received_utc):
        """Seed a new task with unexpired observations, never the previous task's decisions."""
        if self._emitted or self._evidence:
            raise ValueError("seed_requires_new_live_session")
        now = _utc(received_utc)
        # Include negative and conflicting observations too. Dropping a close
        # or focus loss could resurrect the preceding active phone or tab.
        self.ingest((item for item in previous._originals.values()
                     if item.available_at <= now and
                     (now - item.observed_at).total_seconds() <= getattr(self.config, item.source + "_max_age")),
                    received_utc=now)
        if self._state is not None and previous._state is not None:
            self._state.browser_episode_floor = previous._state.browser_episode_floor

    def ingest(self, records, *, received_utc):
        # Even if the host wall clock steps backward, newly seen records may
        # never revise a completed window or the order of local receipts.
        receipt = max(_utc(received_utc), self._last_receipt, self._last_end)
        self._last_receipt = receipt
        for item in records:
            existing = self._originals.get(item.evidence_id)
            if existing is not None:
                if existing != item:
                    raise ValueError("conflicting_evidence_ids")
                continue
            # Daily CSV snapshots contain earlier rows on every append. A row
            # older than its channel's latest observation cannot affect fusion.
            if self._state is not None and self._state.precedes_latest(item):
                continue
            self._originals[item.evidence_id] = item
            self._evidence.append(replace(item, available_at=max(item.available_at, receipt)))

    def advance(self, now_utc):
        """Return new windows only. A partial or already delivered window waits."""
        complete = (_utc(now_utc) - self.start) // self._step
        if complete <= self._emitted:
            return []
        end = self.start + complete * self._step
        start = self._last_end if self._state is not None else self.start
        rows = infer_focus(self._evidence, profile=self.profile, start_utc=start.isoformat(),
                           end_utc=end.isoformat(), config=self.config,
                           include_review_context=self.include_review_context,
                           include_workstation=self.include_workstation, _state=self._state)
        if self._state is not None:
            # Keep future receipts, equal-timestamp conflicts and the most
            # recent sample of each source. The state carries the alert streak.
            self._evidence = [item for item in self._evidence if item.available_at >= end]
            self._originals = {key: item for key, item in self._originals.items()
                               if not self._state.precedes_latest(item)}
        else:
            rows = rows[self._emitted:]
        self._emitted, self._last_end = complete, end
        return rows

    def preview(self, now_utc):
        """Read the latest digital change without advancing the window or its vote counters."""
        now = _utc(now_utc)
        if self._state is None or not self._last_end <= now < self._last_end + self._step:
            return None
        state = self._state
        scratch = replace(state, latest=state.latest.copy(), browser_latest=state.browser_latest.copy(),
                          camera_history=state.camera_history.copy(),
                          contested={key: ids.copy() for key, ids in state.contested.items()})
        # Include observations received at this instant in the exclusive-end query.
        return infer_focus(self._evidence, profile=self.profile, start_utc=self._last_end.isoformat(),
                           end_utc=(now + timedelta(microseconds=1)).isoformat(), config=self.config,
                           _state=scratch)[-1]


def _series(specifications, prefix, day):
    """Resolve each explicit CSV or a daily CSV directory at UTC rollover."""
    paths = []
    for value in specifications:
        path = local_path(Path(value))
        if path.suffix.casefold() == ".csv":
            paths.append(path)
        else:
            previous = path / f"{prefix}{day - timedelta(days=1)}.csv"
            if previous.is_file():
                paths.append(previous)
            current = path / f"{prefix}{day}.csv"
            # The previous day's file may be usable briefly after midnight.
            if current.is_file() or not previous.is_file():
                paths.append(current)
    return tuple(dict.fromkeys(paths))


def _signature(paths):
    result = []
    for path in paths:
        info = path.stat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 256 * 1024 * 1024:
            raise ValueError("live_snapshot_invalid_or_too_large")
        result.append((path, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns))
    return tuple(result)


class _SnapshotChanged(OSError):
    pass


def _file_id(info):
    return info.st_dev, info.st_ino


@dataclass(frozen=True)
class _CameraCursor:
    file_id: tuple | None = None
    size: int = 0
    modified_ns: int = 0
    offset: int = 0
    anchor: bytes = b""
    fields: tuple | None = None

    def verify(self, path):
        info = path.stat()
        if (_file_id(info) != self.file_id or info.st_size < self.size
                or info.st_size == self.size and info.st_mtime_ns != self.modified_ns):
            raise _SnapshotChanged
        if info.st_size > self.size and self.anchor:
            with path.open("rb") as stream:
                stream.seek(self.offset - len(self.anchor))
                if (_file_id(os.fstat(stream.fileno())) != self.file_id or
                        stream.read(len(self.anchor)) != self.anchor):
                    raise _SnapshotChanged


def _read_camera_append(path, cursor, required):
    """Read a captured byte prefix, returning only complete CSV records."""
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("live_camera_file_required")
        if cursor.file_id is not None:
            if (_file_id(info) != cursor.file_id or info.st_size < cursor.size
                    or info.st_size == cursor.size and info.st_mtime_ns != cursor.modified_ns):
                raise _SnapshotChanged
            stream.seek(cursor.offset - len(cursor.anchor))
            if stream.read(len(cursor.anchor)) != cursor.anchor:
                raise _SnapshotChanged
        stream.seek(cursor.offset)
        limit = min(info.st_size - cursor.offset, _CAMERA_BATCH_BYTES)
        block = stream.read(limit)
        if len(block) != limit:
            raise _SnapshotChanged

    rows = []
    consumed = 0
    fields = cursor.fields
    try:
        physical = BytesIO(block[:block.rfind(b"\n") + 1])

        def lines():
            first = cursor.offset == 0
            for line in physical:
                yield line.decode("utf-8-sig" if first else "utf-8")
                first = False

        if physical.getbuffer().nbytes:
            reader = csv.DictReader(lines(), fieldnames=fields, strict=True)
            if fields is None:
                fields = tuple(reader.fieldnames or ())
                consumed = physical.tell()
            for row in _csv_records(reader, required):
                rows.append(row)
                consumed = physical.tell()
    except csv.Error as error:
        # A writer may have published a physical newline inside a quoted field
        # but not yet finished the record. Resume at the last complete record.
        if str(error) != "unexpected end of data":
            raise
    if not consumed and limit == _CAMERA_BATCH_BYTES:
        raise ValueError("live_camera_row_exceeds_read_bound")

    updated = _CameraCursor(_file_id(info), info.st_size, info.st_mtime_ns,
                             cursor.offset + consumed, (cursor.anchor + block[:consumed])[-_CAMERA_ANCHOR_BYTES:], fields)
    updated.verify(path)
    return updated, rows


def _index_camera_rows(pending, rows, verification=False):
    indexed = dict(pending)
    for row in rows:
        if verification and row["event_type"] != "observation":
            continue
        identity = _frame_identity(row)
        if identity is None or identity in indexed:
            raise ValueError("live_camera_lacks_unique_source_identity")
        indexed[identity] = row
    return indexed


def _recent_pending(rows):
    kept = []
    characters = 0
    for identity in reversed(rows):
        row = rows[identity]
        characters += sum(len(value) for value in row.values())
        if len(kept) >= _CAMERA_PENDING_LIMIT or characters > _CAMERA_PENDING_CHARS:
            break
        kept.append((identity, row))
    return dict(reversed(kept))


class _CameraPair:
    """Join new observations against their exact verification record."""

    def __init__(self):
        self.verification = self.observation = _CameraCursor()
        self.waiting_verification = {}
        self.waiting_observation = {}

    def read(self, verification_path, observation_path):
        # The camera can be offline from launch. Its first failed frame creates
        # telemetry before any successful inference creates the verification file.
        if observation_path is not None and self.verification.file_id is None and not verification_path.exists():
            verification, raw_verification = self.verification, []
        else:
            verification, raw_verification = _read_camera_append(verification_path, self.verification,
                                                                 _CAMERA_VERIFICATION_FIELDS)
        records = _index_camera_rows(self.waiting_verification, raw_verification, verification=True)
        telemetry = {}
        observation = self.observation
        if observation_path is not None:
            observation, raw_observation = _read_camera_append(observation_path, self.observation,
                                                               _CAMERA_OBSERVATION_FIELDS)
            telemetry = _index_camera_rows(self.waiting_observation, raw_observation)
        result = []
        for identity, record in tuple(records.items()):
            frame = telemetry.pop(identity, None)
            if frame is None and observation_path is not None:
                continue
            sample = _verification_sample(record, frame, require_paired_telemetry=observation_path is not None)
            if sample is not None:
                result.append(sample)
            del records[identity]
        for identity, frame in tuple(telemetry.items()):
            sample = _unpaired_camera_sample(frame, require_paired_telemetry=True)
            if sample is not None:
                result.append(sample)
                del telemetry[identity]
        if verification.file_id is not None:
            verification.verify(verification_path)
        if observation_path is not None:
            observation.verify(observation_path)
        self.verification, self.observation = verification, observation
        self.waiting_verification = _recent_pending(records)
        self.waiting_observation = _recent_pending(telemetry)
        return result


class EvidencePoller:
    """Read completed CSV writes without locking or modifying collector files.

    A replaced or partially appended file is retried on the next poll. Already
    admitted observations retain their original live receipt in ``LiveFocus``.
    """

    def __init__(self, *, timeline=(), phone=(), camera=None, observations=None):
        self.timeline = tuple(timeline)
        self.phone = tuple(phone)
        self.camera = camera
        self.observations = observations
        if observations is not None and camera is None:
            raise ValueError("live_camera_observations_require_verification")
        self.source_errors = {}
        self._read_signatures = {}
        self._camera_pairs = {}

    def _read_stable(self, key, paths, load):
        try:
            before = _signature(paths)
            if self._read_signatures.get(key) == before:
                self.source_errors.pop(key, None)
                return []
            records = list(load())
            if _signature(paths) != before:
                self.source_errors[key] = "snapshot_changed"
                return []
        except FileNotFoundError:
            self.source_errors[key] = "snapshot_missing"
            return []
        except (OSError, ValueError, csv.Error):
            self.source_errors[key] = "snapshot_unavailable"
            return []
        self._read_signatures[key] = before
        self.source_errors.pop(key, None)
        return records

    def read(self, now_utc=None):
        day = _utc(now_utc if now_utc is not None else datetime.now(timezone.utc)).date()
        records = []
        if self.timeline:
            timeline = _series(self.timeline, "activity_timeline_", day)
            records.extend(self._read_stable("timeline", timeline,
                                            lambda: (entry for path in timeline for entry in read_timeline(path))))
        if self.phone:
            phone = _series(self.phone, "phone_activity_", day)
            records.extend(self._read_stable("phone", phone, lambda: read_phone(*phone)))
        if self.camera is not None:
            pairs = [(path, self._paired_observation_path(path))
                     for path in _series((self.camera,), "camera_verification_v1_", day)]
            self._camera_pairs = {pair: self._camera_pairs[pair] if pair in self._camera_pairs else _CameraPair()
                                  for pair in pairs}
            self.source_errors.pop("camera", None)
            for pair, reader in self._camera_pairs.items():
                try:
                    records.extend(reader.read(*pair))
                except _SnapshotChanged:
                    self._camera_pairs[pair] = _CameraPair()
                    self.source_errors["camera"] = "snapshot_changed"
                except FileNotFoundError:
                    self.source_errors["camera"] = "snapshot_missing"
                except (OSError, ValueError, csv.Error):
                    self.source_errors["camera"] = "snapshot_unavailable"
        return records

    def _paired_observation_path(self, verification):
        name = verification.name.replace("camera_verification_v1_", "camera_observations_v4_", 1)
        if self.observations is not None:
            supplied = local_path(Path(self.observations))
            return supplied if supplied.suffix.casefold() == ".csv" else supplied / name
        sibling = verification.parent.parent / name
        return sibling if name.startswith("camera_observations_v4_") else None
