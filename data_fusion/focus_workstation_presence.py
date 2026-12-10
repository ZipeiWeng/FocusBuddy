"""Estimate occupancy of a calibrated work area from current person boxes."""

from collections import deque
from datetime import datetime, timedelta
import math
from statistics import median


UNCALIBRATED = "uncalibrated"
AT_WORKSTATION = "at_workstation"
WORKSTATION_EMPTY = "workstation_empty"
UNKNOWN = "unknown"

_CAMERA_RESET = frozenset({"camera_moved", "disconnected", "reconnected", "reconnecting"})
_CURRENT = frozenset({"ok", "observed"})


def _dimensions(box):
    x1, y1, x2, y2 = box
    return x2 - x1, y2 - y1, (x1 + x2) / 2, (y1 + y2) / 2


def _overlap(first, second):
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height


def _consistent(first, second):
    fw, fh, fx, fy = _dimensions(first)
    sw, sh, sx, sy = _dimensions(second)
    return (abs(fx - sx) <= .32 * min(fw, sw) and abs(fy - sy) <= .32 * min(fh, sh)
            and min(fw, sw) >= .55 * max(fw, sw) and min(fh, sh) >= .55 * max(fh, sh))


def _in_work_area(box, anchor):
    """Treat plausible partial-body and leaning boxes as occupied."""
    width, height, x, y = _dimensions(anchor)
    bw, bh, bx, by = _dimensions(box)
    if bw < .28 * width or bh < .28 * height:
        return False
    if abs(bx - x) <= .57 * width and abs(by - y) <= .55 * height:
        return True
    core = (x - .36 * width, y - .23 * height, x + .36 * width, y + .43 * height)
    return _overlap(box, core) >= .30 * .72 * .66 * width * height


def _uncertain_partial(box, anchor):
    width, height, x, y = _dimensions(anchor)
    bw, bh, bx, by = _dimensions(box)
    return ((bw < .28 * width or bh < .28 * height)
            and abs(bx - x) <= .57 * width and abs(by - y) <= .55 * height)


def _validated_boxes(rows):
    if not isinstance(rows, (tuple, list)):
        return None
    boxes = []
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 4:
            return None
        if not all(type(value) in (float, int) and 0 <= value <= 1 and math.isfinite(value) for value in row):
            return None
        x1, y1, x2, y2 = row
        if x1 >= x2 or y1 >= y2:
            return None
        boxes.append((x1, y1, x2, y2))
    return boxes


class WorkstationPresence:
    """Calibrate once per camera view and abstain when the view is ambiguous."""

    def __init__(self, *, max_age_seconds=4.0, empty_frames=3, empty_seconds=1.0):
        if (not math.isfinite(max_age_seconds) or not math.isfinite(empty_seconds)
                or not 0 <= empty_seconds < max_age_seconds or type(empty_frames) is not int or empty_frames < 3):
            raise ValueError("invalid workstation presence timing")
        self._freshness = timedelta(seconds=max_age_seconds)
        self._empty_frames = empty_frames
        self._empty_duration = timedelta(seconds=empty_seconds)
        self.reset()

    def reset(self):
        self._anchor = None
        self._calibration = deque(maxlen=3)
        self._frame_ids = deque(maxlen=64)
        self._last_at = None
        self._state = UNCALIBRATED
        self._reset_clear_run()

    def _reset_clear_run(self):
        self._clear_from = None
        self._clear_count = 0

    def status(self, now):
        """Read the state with the same freshness limit as camera evidence."""
        if self._last_at is None:
            return self._state
        if (not isinstance(now, datetime) or now.utcoffset() is None
                or not timedelta(0) <= now - self._last_at <= self._freshness):
            return UNKNOWN
        return self._state

    @property
    def calibrated(self):
        return self._anchor is not None

    def observe(self, frame_id, observed_at, person_boxes, *, work_active=False, camera_status="ok", camera_moved=False):
        """Consume one source frame. An empty sequence is a genuine zero-person frame."""
        if not isinstance(observed_at, datetime) or observed_at.utcoffset() is None:
            self._calibration.clear()
            self._reset_clear_run()
            self._state = UNKNOWN
            return self._state
        camera_status = str(camera_status).lower()
        if self._last_at is not None and observed_at <= self._last_at:
            return self.status(self._last_at)
        if camera_moved or camera_status in _CAMERA_RESET:
            self.reset()
            self._last_at, self._state = observed_at, UNKNOWN
            return self._state
        if not isinstance(frame_id, str) or not frame_id or frame_id in self._frame_ids:
            return self.status(observed_at)
        if self._last_at is not None and observed_at - self._last_at > self._freshness:
            self._calibration.clear()
            self._reset_clear_run()
        self._frame_ids.append(frame_id)
        self._last_at = observed_at
        boxes = _validated_boxes(person_boxes) if camera_status in _CURRENT else None
        if boxes is None:
            self._calibration.clear()
            self._reset_clear_run()
            self._state = UNKNOWN
        elif self._anchor is None:
            self._calibrate(boxes, work_active)
        elif any(_in_work_area(box, self._anchor) for box in boxes):
            self._reset_clear_run()
            self._state = AT_WORKSTATION
        elif any(_uncertain_partial(box, self._anchor) for box in boxes):
            self._reset_clear_run()
            self._state = UNKNOWN
        else:
            if self._clear_from is None:
                self._clear_from = observed_at
            self._clear_count += 1
            cleared = self._clear_count >= self._empty_frames and observed_at - self._clear_from >= self._empty_duration
            self._state = WORKSTATION_EMPTY if cleared else UNKNOWN
        return self._state

    def _calibrate(self, boxes, work_active):
        self._state = UNCALIBRATED
        if not work_active or len(boxes) != 1:
            self._calibration.clear()
            return
        current = boxes[0]
        if any(not _consistent(current, previous) for previous in self._calibration):
            self._calibration.clear()
        self._calibration.append(current)
        if len(self._calibration) == self._calibration.maxlen:
            self._anchor = tuple(median(values) for values in zip(*self._calibration))
            self._state = AT_WORKSTATION
