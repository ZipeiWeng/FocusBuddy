"""Normalize closed FocusBuddy snapshots for task-relevance fusion.

The adapters retain timestamps and source health. They never open a device,
call a service, or copy raw camera pixels into fusion records.
"""
from __future__ import annotations

from collections.abc import Mapping
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import unicodedata
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple
from urllib.parse import unquote

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_object_taxonomy import canonical_class

from .sensing_alignment import AlignmentError, CSV_LOCK, _number, _time

_MAX_RECORD_BYTES = 16 * 1024 * 1024
_CAMERA_OBSERVATION_FIELDS = {"session_id", "sample_id", "frame_id", "timestamp_utc", "camera_status",
                              "yolo_inference_status", "yolo_model_name", "pose_status"}
_CAMERA_VERIFICATION_FIELDS = {"session_id", "sample_id", "frame_id", "timestamp_utc", "event_type", "status",
                               "evidence_json"}


@dataclass(frozen=True, slots=True)
class Evidence:
    evidence_id: str
    source: str
    observed_at: datetime
    available_at: datetime
    kind: str
    values: Mapping

    def __post_init__(self):
        if not all(stamp.tzinfo is not None and stamp.utcoffset() is not None
                   for stamp in (self.observed_at, self.available_at)):
            raise ValueError("Evidence timestamps must include a timezone")
        if self.available_at < self.observed_at:
            raise ValueError("Evidence cannot be available before observation")
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))


def _evidence(source, kind, observed, available, values, identity=()):
    # Duplicate exports of the same source observation retain the same ID.
    key = json.dumps([source, kind, observed.isoformat(), available.isoformat(),
                      identity, values], sort_keys=True, ensure_ascii=True)
    identifier = source + "-" + hashlib.sha256(key.encode()).hexdigest()[:24]
    return Evidence(identifier, source, observed, available, kind, values)


def _csv(path, required):
    with local_path(path).open(encoding="utf-8-sig", newline="") as stream:
        yield from _csv_records(csv.DictReader(stream, strict=True), required)


def _csv_records(reader, required):
    fields = reader.fieldnames or []
    if len(fields) != len(set(fields)) or not required.issubset(fields):
        raise AlignmentError("unexpected_fusion_csv_schema")
    while True:
        # Camera payloads can exceed Python's default 128 KiB field limit.
        with CSV_LOCK:
            previous = csv.field_size_limit(_MAX_RECORD_BYTES)
            try:
                row = next(reader, None)
            finally:
                csv.field_size_limit(previous)
        if row is None:
            return
        if None in row or any(value is None for value in row.values()):
            raise AlignmentError("malformed_fusion_csv_row_width")
        yield row


def _jsonl(path):
    with local_path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            if len(line) > _MAX_RECORD_BYTES:
                raise AlignmentError("fusion_jsonl_record_limit_exceeded")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise AlignmentError("fusion_jsonl_row_must_be_an_object")
            yield row


def _mapping(value):
    return value if isinstance(value, Mapping) else {}


def _json_value(value, fallback):
    return json.loads(value) if value else fallback


def _text(value):
    return value.strip() if isinstance(value, str) else ""


def _timing(row, *, observed_field, available_field):
    observed = _time(row[observed_field])
    received = _text(row.get(available_field))
    available = _time(received) if received else observed
    # A known receipt preceding the producer timestamp indicates clock skew.
    # Publish only a health invalidation at receipt, never a future activity.
    return min(observed, available), available, observed > available


def read_timeline(path):
    """Read the PC and Browser sources of the one unified timeline CSV."""
    seen = set()
    fields = {"timestamp_utc", "source", "app_process", "activity_title", "domain",
              "activity_surface", "idle_seconds", "event_type"}
    for row in _csv(path, fields):
        source = _text(row["source"]).casefold()
        if source not in ("pc", "browser"):
            continue
        observed, available, clock_invalid = _timing(
            row, observed_field="timestamp_utc", available_field="received_at_utc")
        process = _text(row["app_process"]).casefold()
        event = _text(row["event_type"]).casefold()
        surface = _text(row["activity_surface"]).casefold()
        values = {"process": process, "title": _text(row["activity_title"]),
                  "surface": surface, "event": event}
        if source == "pc":
            idle = _number(row["idle_seconds"])
            failed = clock_invalid or _text(row.get("pc_status")).upper() not in ("", "OK")
            values.update(status="ok" if not failed and process not in ("", "unknown") else "unknown",
                          idle_seconds=idle if not failed else None)
            kind = "pc_sample"
        else:
            # Old tab metadata may survive an unverified focus event.
            # Its domain must not serve as new activity evidence.
            domain = _text(row["domain"]).casefold().rstrip(".")
            focused = bool(not clock_invalid and domain and surface in ("main_tab", "sidebar") and
                           event not in ("page_unfocused", "focus_unverified", "window_unfocused"))
            values.update(status="ok" if focused else "unknown", domain=domain if focused else "")
            kind = "browser_event"
        if clock_invalid:
            values["signal_reason"] = "producer_timestamp_after_receipt"
        result = _evidence(source, kind, observed, available, values)
        if result.evidence_id not in seen:
            seen.add(result.evidence_id)
            yield result


_PHONE_EVENTS = frozenset({"opened", "closed", "foreground_observed", "device_locked",
                           "device_unlocked", "disconnected"})
_IGNORED_PHONE_SOURCES = frozenset({"iphone_shortcuts_observation_ignored", "iphone_shortcuts_observation_stale"})


def _phone_app(value):
    return value if value and value.casefold() != "unknown" else None


def _phone_identity(app):
    # Compare the same display names as fusion, retaining the received spelling.
    return " ".join(unicodedata.normalize("NFKC", unquote(app)).casefold().split())


def _phone_stamp(row, received):
    stamp = _text(row.get("event_at_utc") or row.get("observed_at_utc"))
    observed = _time(stamp) if stamp else received
    if stamp and observed <= received:
        return observed, "device_event_time", (received - observed).total_seconds()
    return received, "receipt_only", None


def read_phone(path, *additional_paths):
    """Read receipt-ordered iPhone reports. A report only acts after receipt.

    The current CSV has no device event clock. Only explicit optional timing
    columns supply lag, and a gap in reports cannot establish disconnection.
    """
    batches = {}
    for snapshot in (path, *additional_paths):
        for row in _csv(snapshot, {"received_at_utc", "source", "app", "event"}):
            source = _text(row["source"]).casefold()
            event = _text(row["event"]).casefold()
            if source in _IGNORED_PHONE_SOURCES or event not in _PHONE_EVENTS:
                continue
            received = _time(row["received_at_utc"])
            batches.setdefault(received, []).append((row, event, _phone_app(_text(row["app"]))))

    locked = False
    active_app = None
    newest_observation = None
    for received, batch in sorted(batches.items()):
        current = []
        for row, event, app in batch:
            observed, basis, delay = _phone_stamp(row, received)
            if newest_observation is None or observed >= newest_observation:
                current.append((row, event, app))
            else:
                yield _evidence("phone", "phone_event", observed, received,
                    {"status": "unknown", "app": None, "event": event, "receipt_basis": basis,
                     "delay_seconds": delay})
        if not current:
            continue
        batch = current
        foreground = [(row, app) for row, event, app in batch if event == "foreground_observed"]
        opens = [(row, app) for row, event, app in batch if event == "opened"]
        by_event = {event: (row, app) for row, event, app in batch}
        app = None
        if "device_locked" in by_event:
            locked = True
            event, status = "device_locked", "locked"
            row, _ = by_event[event]
        elif "disconnected" in by_event:
            locked = False
            event, status = "disconnected", "disconnected"
            row, _ = by_event[event]
        else:
            if "device_unlocked" in by_event:
                locked = False
            if locked:
                row, event, _ = batch[-1]
                status = "locked"
            elif foreground:
                row, candidate = foreground[-1]
                event = "foreground_observed"
                unique_apps = {value for _, value in foreground}
                # An explicit, guarded foreground report is authoritative at
                # receipt. Disagreeing snapshots remain unknown.
                status = ("active" if candidate else "inactive") if len(unique_apps) == 1 else "unknown"
                app = candidate if status == "active" else None
            elif opens:
                row, candidate = opens[-1]
                event = "opened"
                conflicting_closes = [value for _, kind, value in batch if kind == "closed" and
                                       (value is None or value == candidate)]
                status = ("active" if candidate and len({app for _, app in opens}) == 1
                          and not conflicting_closes else "unknown")
                app = candidate if status == "active" else None
            else:
                # As in CurrentStateTracker, a late close of A after opening B
                # supplies no evidence about B. Never give B a fresh timestamp.
                # Shortcuts may attach device_unlocked to the same close.
                closes = [name for _, kind, name in batch if kind == "closed"]
                if active_app and closes and all(
                        name and _phone_identity(name) != _phone_identity(active_app) for name in closes):
                    continue
                # A close reports only one App left. Unlock with no new
                # foreground observation must not resurrect a stale App.
                row, event, _ = batch[-1]
                status = "unknown" if event == "device_unlocked" else "inactive"

        observed, basis, delay = _phone_stamp(row, received)
        newest_observation = observed
        active_app = app
        values = {"status": status, "app": app, "event": event, "receipt_basis": basis,
                  "delay_seconds": delay}
        if status == "active" and "device_unlocked" in by_event:
            # Only the explicit lock-state check attached to this receipt
            # supports an open-ended foreground session. Do not carry an older
            # unlock across app switches or synthesize any new observations.
            values["unlocked_at_report"] = True
        yield _evidence("phone", "phone_event", observed, received, values)


def _frame_identity(record):
    session = _text(record.get("session_id"))
    sample = _text(record.get("sample_id"))
    frame = record.get("frame_id")
    if not session or not sample or type(frame) not in (int, str):
        return None
    try:
        number = int(frame)
    except (TypeError, ValueError, OverflowError):
        return None
    return (session, number, sample) if number >= 0 and (frame == number or str(number) == frame) else None


def _same_frame(candidate, reference):
    identity = _frame_identity(reference)
    if identity is None or _frame_identity(candidate) != identity:
        return False
    if candidate.get("timestamp_utc") and reference.get("timestamp_utc"):
        if _time(candidate["timestamp_utc"]) != _time(reference["timestamp_utc"]):
            return False
    other_hash = _text(candidate.get("source_frame_sha256"))
    expected_hash = _text(reference.get("source_frame_sha256"))
    return not (other_hash and expected_hash and other_hash != expected_hash)


def _same_pixels(candidate, reference):
    digest = _text(candidate.get("source_frame_sha256"))
    return bool(digest and digest == reference.get("source_frame_sha256"))


def _label(prediction):
    label = (prediction.get("canonical_class") or prediction.get("canonical_class_name")
             or prediction.get("class_name"))
    try:
        return canonical_class(label)
    except (TypeError, ValueError):
        return None


def _named(value):
    return _text(value).replace("\\", "/").rsplit("/", 1)[-1][:160] or None


def _local_model(predictions):
    for candidate in predictions or ():
        if not isinstance(candidate, dict):
            continue
        name = candidate.get("local_model_name")
        if not name and candidate.get("source") == "local":
            name = candidate.get("model_name")
        if _named(name):
            return _named(name)
    return None


def _index_contact(frame, side, wrist, box, width, height):
    """A phone may be held beyond the wrist. Require the same hand's reliable index."""
    try:
        landmarks = _json_value(frame.get("pose_landmarks_json"), [])
    except (ValueError, TypeError):
        return False
    if not isinstance(landmarks, list):
        return False
    scale = min(width, height)
    x1, y1, x2, y2 = box
    for point in landmarks:
        if (not isinstance(point, dict) or point.get("pose_index") != 0
                or point.get("landmark_name") != f"{side}_index"
                or point.get("reliable") is not True or point.get("reliability_status") != "RELIABLE"):
            continue
        nx, ny = (_number(point.get(axis), maximum=1) for axis in ("x", "y"))
        if nx is None or ny is None:
            continue
        fx, fy = nx * width, ny * height
        if (math.hypot(fx - wrist[0], fy - wrist[1]) <= .20 * scale
                and math.hypot(max(x1-fx, 0, fx-x2), max(y1-fy, 0, fy-y2)) <= max(3, .04 * scale)):
            return True
    return False


def _grip_candidate(frame, box, width, height, *, moderate_phone=False):
    """Use a visible wrist plus two fingertips only for cross-frame agreement.

    A broken elbow chain need not hide the whole hand. For moderate phone
    detections require this geometry even when the wrist itself is reliable.
    This never upgrades a pose landmark or creates a direct contact.
    """
    try:
        points = _json_value(frame.get("pose_landmarks_json"), [])
    except (ValueError, TypeError):
        return None
    if not isinstance(points, list):
        return None
    x1, y1, x2, y2 = box
    scale = min(width, height)
    size = max(x2-x1, y2-y1) / scale
    if size > .65 or (moderate_phone and size < .06):
        return None
    visible = {}
    for point in points:
        if not isinstance(point, dict) or point.get("pose_index") != 0:
            continue
        reasons = point.get("reliability_reasons")
        supported = (moderate_phone and point.get("reliable") is True and
                     point.get("reliability_status") == "RELIABLE" and reasons == [])
        partial = (point.get("reliability_status") == "UNKNOWN" and isinstance(reasons, list)
                   and "arm_chain_incomplete" in reasons
                   and all(r in ("arm_chain_incomplete", "same_side_arm_support_unreliable",
                                 "same_side_wrist_unreliable") for r in reasons))
        if (point.get("score_qualified") is not True or not (supported or partial)
                or point.get("crop_boundary_suspected")
                or (_number(point.get("presence"), maximum=1) or 0) < .9):
            continue
        nx, ny = (_number(point.get(axis), maximum=1) for axis in ("x", "y"))
        name = point.get("landmark_name")
        if nx is not None and ny is not None and isinstance(name, str):
            visible[name] = (nx * width, ny * height), (_number(point.get("visibility"), maximum=1) or 0)

    def distance(x, y):
        return math.hypot(max(x1-x, 0, x-x2), max(y1-y, 0, y-y2))

    for side in ("left", "right"):
        wrist, score = visible.get(side + "_wrist", (None, 0))
        if not wrist or score < .70 or distance(*wrist) > .13 * scale:
            continue
        # A less visible wrist needs two particularly clear fingertips.
        finger_floor = .90 if score < .80 else .80
        fingers = [visible.get(side + "_" + part, (None, 0)) for part in ("index", "thumb", "pinky")]
        if sum(bool(pt and visibility >= finger_floor and distance(*pt) <= .035 * scale and
                    .015 * scale <= math.dist(pt, wrist) <= .20 * scale) for pt, visibility in fingers) >= 2:
            return (side, (x1 + x2) / (2 * scale), (y1 + y2) / (2 * scale), frame["source_frame_sha256"])
    return None


def _phone_proximity(hand, prediction, frame, *, continuity_only=False):
    """Positive contact and clear separation need the same frame and reliable wrist geometry."""
    if not _same_frame(hand, frame) or not _same_pixels(hand, frame):
        return None
    moderate = False
    if prediction.get("source") == "local":
        confidence = _number(prediction.get("confidence"), maximum=1)
        if confidence is None or confidence < (.30 if continuity_only else .40):
            return None
        moderate = confidence < .60
    box = prediction.get("bbox_xyxy")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    points = tuple(_number(value) for value in box)
    if any(value is None for value in points):
        return None
    x1, y1, x2, y2 = points
    width, height = (_number(frame.get(key)) for key in ("frame_width", "frame_height"))
    if not (width and height and x1 < x2 <= width and y1 < y2 <= height):
        return None
    if moderate:
        return _grip_candidate(frame, points, width, height, moderate_phone=True)
    # A reliable dynamic crop is often much larger than the hand.
    # Use the actual wrist-to-box distance, not mere overlap with that crop.
    wrists = _mapping(hand.get("hand_status"))
    distant = set()
    for roi in hand.get("rois") or ():
        if not isinstance(roi, dict) or roi.get("hand") not in ("left", "right"):
            continue
        status = _mapping(wrists.get(roi["hand"]))
        wrist = roi.get("wrist_xy")
        if status.get("status") != "RELIABLE" or status.get("reasons") or not isinstance(wrist, list) or len(wrist) != 2:
            continue
        if _frame_identity(roi) is not None and not _same_frame(roi, frame):
            continue
        x, y = (_number(value) for value in wrist)
        if x is None or y is None or not (x < width and y < height):
            continue
        distance = math.hypot(max(x1-x, 0, x-x2), max(y1-y, 0, y-y2))
        if distance <= max(6, min(width, height) * .055):
            return "contact"
        if (distance <= min(width, height) * .20
                and _index_contact(frame, roi["hand"], (x, y), points, width, height)):
            return "contact"
        if distance > min(width, height) * .25:
            distant.add(roi["hand"])
        else:
            # A wrist close to the phone, but no dependable index: ambiguous.
            distant.add("ambiguous")
    if len(distant) < 2:
        grip = _grip_candidate(frame, points, width, height)
        if grip:
            return grip
    if "ambiguous" not in distant and distant:
        return "apart" if len(distant) == 2 else "one_far"
    return None


def _hand_phone(hand, prediction, frame):
    return _phone_proximity(hand, prediction, frame) == "contact"


class _PhoneBox(NamedTuple):
    center: tuple[float, float]
    width: float
    height: float
    confidence: float
    pixels: str
    near_upper_body: bool


def _phone_box(frame, predictions, people, width, height):
    """Single local detection, in short-side units. No inferred wrist coordinates."""
    pixels = _text(frame.get("source_frame_sha256"))
    if not people or not pixels:
        return None
    boxes = []
    for item in predictions:
        if not (isinstance(item, dict) and item.get("accepted") is True and
                item.get("source") == "local" and _label(item) == "cell phone"):
            continue
        score = _number(item.get("confidence"), maximum=1)
        box = item.get("bbox_xyxy")
        if not score or score < .25 or not isinstance(box, (tuple, list)) or len(box) != 4:
            continue
        coords = tuple(_number(v) for v in box)
        if None not in coords and coords[0] < coords[2] <= width and coords[1] < coords[3] <= height:
            boxes.append((score, coords))
    # A weak overlapping duplicate is common on the full-frame / ROI boundary.
    # A separate object still makes the association ambiguous.
    if len(boxes) > 1:
        boxes.sort(reverse=True)
        left, top, right, bottom = boxes[0][1]
        if all(score < .30 and left <= (b[0]+b[2])/2 <= right and top <= (b[1]+b[3])/2 <= bottom
               for score, b in boxes[1:]):
            boxes = boxes[:1]
    if len(boxes) != 1:
        return None
    # A detector may report a face/upper torso inside a second full-person
    # box. Do not associate an untracked phone with two separate people.
    def area(b):
        return (b[2] - b[0]) * (b[3] - b[1])

    body = max(people, key=area)
    left, top, right, bottom = body
    for other in people:
        overlap_x = max(0., min(body[2], other[2]) - max(body[0], other[0]))
        overlap_y = max(0., min(body[3], other[3]) - max(body[1], other[1]))
        # A head can extend above a torso box. Require horizontal containment
        # and substantial vertical overlap; never join two adjacent people.
        head = (len(people) == 2 and other[1] < body[1] and other[3] < body[3]
                and area(other) <= .48 * area(body)
                and overlap_x >= .85 * (other[2] - other[0])
                and overlap_y >= .30 * (other[3] - other[1]))
        if not head and overlap_x * overlap_y < .70 * area(other):
            return None
        if head:
            top = other[1]
    score, (x1, y1, x2, y2) = boxes[0]
    scale = min(width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    # A partial person box may contain just the head. Preserve the phone
    # projection for matching an existing track, without counting it as near.
    partial = (bottom - top) * height <= .55 * scale
    if max(left * width - cx, cx - right * width, top * height - cy, cy - bottom * height) > (
            .50 if partial else .32) * scale:
        return None
    near = (left * width - .11 * scale <= cx <= right * width + .11 * scale and
            top * height - .08 * scale <= cy <= (top + .72 * (bottom - top)) * height)
    return _PhoneBox((cx / scale, cy / scale), (x2 - x1) / scale, (y2 - y1) / scale, score, pixels, near)


def _camera_sample(frame, *, predictions, status, full=None, pose=None, hand=None,
                   motion=None, model=None, availability=None, basis="capture_stamp_no_publish_time"):
    stamp = _time(frame["timestamp_utc"])
    observed_at, available_at = stamp, max(stamp, availability) if availability else stamp
    full, pose, hand, motion = map(_mapping, (full, pose, hand, motion))
    pose_status = _text(pose.get("status")).upper() or "UNKNOWN"
    camera_motion = _text(motion.get("camera_motion_status")).upper() or "UNKNOWN"
    labels = set()
    adopted = []
    if status == "ok" and isinstance(predictions, list):
        for item in predictions:
            if isinstance(item, dict) and item.get("accepted") is True:
                label = _label(item)
                if label:
                    source = item.get("source")
                    if source not in ("ai", "ai_cache", "user", "local"):
                        source = None
                    labels.add(label)
                    adopted.append((label, source, _named(item.get("model_name"))))
    elif status == "ok":
        status = "unavailable"
    present = None
    person_boxes = None
    hand_state, relation_origin = "unknown", None
    phone_view = None
    grip = support = None
    if status == "ok":
        detections = full.get("raw_detections")
        width, height = (_number(frame.get(key)) for key in ("frame_width", "frame_height"))
        if full.get("inference_status") == "OK" and width and height and isinstance(detections, list):
            people = []
            for item in detections:
                if not isinstance(item, dict) or _label(item) != "person":
                    continue
                box = item.get("bbox_xyxy")
                if not isinstance(box, (tuple, list)) or len(box) != 4:
                    continue
                x1, y1, x2, y2 = (_number(value) for value in box)
                if None not in (x1, y1, x2, y2) and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
                    people.append((x1 / width, y1 / height, x2 / width, y2 / height))
            person_boxes = tuple(people)
        if "person" in labels or pose_status == "OK" or (
                full.get("inference_status") == "OK" and isinstance(detections, list)
                and any(isinstance(item, dict) and _label(item) == "person" for item in detections)):
            present = True
        elif (full.get("inference_status") == "OK" and isinstance(detections, list)
              and pose_status == "NO_POSE" and camera_motion != "CAMERA_MOTION_SUSPECTED"):
            present = False
        if (present and person_boxes is not None and camera_motion == "STABLE"
                and "cell phone" not in labels
                and not any(isinstance(d, dict) and _label(d) == "cell phone" for d in detections)):
            phone_view = "not_seen"
        if pose_status == "OK" and camera_motion not in ("CAMERA_MOTION_SUSPECTED", "ERROR"):
            proximity = []
            for item in predictions:
                if (isinstance(item, dict) and item.get("accepted") is True and
                        item.get("source") in ("local", "ai", "ai_cache", "user") and _label(item) == "cell phone"):
                    proximity.append(_phone_proximity(hand, item, frame))
                    if isinstance(proximity[-1], tuple) and camera_motion == "STABLE":
                        grip = proximity[-1]
                    elif (proximity[-1] is None and camera_motion == "STABLE" and item["source"] == "local"
                          and .30 <= (_number(item.get("confidence"), maximum=1) or 0) < .40):
                        # Never start a pickup on a weak box. The decision layer
                        # can use two such frames to bridge an existing grip.
                        trace = _phone_proximity(hand, item, frame, continuity_only=True)
                        if isinstance(trace, tuple):
                            support = trace
                    if proximity[-1] == "contact":
                        hand_state, relation_origin = "phone_near_hand", item["source"]
                        break
            if proximity and all(p in ("apart", "one_far") for p in proximity):
                phone_view = "apart" if all(p == "apart" for p in proximity) else "one_far"
    values = {"status": status, "present": present, "interaction": hand_state,
              "interaction_source": relation_origin, "adopted_labels": tuple(sorted(labels)),
              "adopted_evidence": tuple(dict.fromkeys(adopted)), "pose_status": pose_status,
              "person_boxes": person_boxes,
              "pose_model_version": _named(pose.get("model_name")), "camera_motion_status": camera_motion,
              "model_version": _named(model), "availability_basis": basis}
    if phone_view:
        values["phone_view"] = phone_view
    if present and camera_motion == "STABLE" and "cell phone" in labels and person_boxes:
        box = _phone_box(frame, predictions, person_boxes, width, height)
        if box:
            values["phone_box"] = box
            # The exposure can miss the entire ascent of a fast pickup. Keep
            # the existing normalized body motion as independent corroboration.
            if (motion.get("person_motion_status") == "OK"
                    and (_number(motion.get("person_motion_score"), maximum=1) or 0) >= .03):
                values["phone_body_motion"] = True
    if grip and hand_state == "unknown":
        values["phone_grip_candidate"] = grip
    elif support and hand_state == "unknown" and not phone_view:
        values["phone_grip_support"] = support
    return _evidence("camera", "camera_sample", observed_at, available_at, values,
                     _frame_identity(frame) or ())


def _frame_status(frame, full):
    camera = _text(frame.get("camera_status")).upper()
    inference = _text(full.get("inference_status")).upper()
    if camera == "DISCONNECTED":
        return "disconnected"
    if camera == "ERROR" or inference in ("ERROR", "FAILED"):
        return "error"
    return "ok" if camera == "CONNECTED" and inference == "OK" else "unavailable"


def _study_frames(path):
    rows, invalid, conflicting = {}, set(), set()
    for row in _jsonl(path):
        if row.get("note_type") == "participant_trial_invalidated":
            invalid.add(row.get("invalidated_session_id"))
        if row.get("kind") != "frame" or row.get("phase", "runtime") != "runtime":
            continue
        frame = _mapping(row.get("source_identity"))
        identity = _frame_identity(frame)
        if identity is None:
            continue
        if identity in rows:
            conflicting.add(identity)
        rows[identity] = row
    return {identity: row for identity, row in rows.items()
            if identity[0] not in invalid and identity not in conflicting}, invalid


def _study_sample(frame, row, *, full=None, pose=None, hand=None, motion=None):
    arm = _mapping(_mapping(row.get("arms")).get("C"))
    usable = (arm.get("execution_status") == "EXECUTED" and
              arm.get("preview_only_not_participant_evidence") is not True and
              _same_frame(_mapping(arm.get("source_identity")), frame)
              and _same_pixels(_mapping(arm.get("source_identity")), frame))
    if full is None:
        status = "ok" if usable and arm.get("status") == "OK" else "unavailable"
    else:
        status = _frame_status(frame, full)
        if status == "ok" and (not usable or arm.get("status") != "OK"):
            status = "unavailable"
    if usable and arm.get("status") == "ERROR" and status != "disconnected":
        status = "error"
    logged = row.get("recorded_at_utc")
    return _camera_sample(frame, status=status, predictions=arm.get("predictions") if usable else None,
                          full=full, pose=pose, hand=hand, motion=motion,
                          model=arm.get("model_sha256") if usable else None,
                          availability=_time(logged) if logged else None,
                          basis="study_recorded_at_utc" if logged else "capture_stamp_no_publish_time")


def _observations(path):
    rows = {}
    for row in _csv(path, _CAMERA_OBSERVATION_FIELDS):
        identity = _frame_identity(row)
        if identity is None or identity in rows:
            raise AlignmentError("camera_observations_lack_unique_source_identity")
        rows[identity] = row
    return rows


def _camera_runtime(path, observations, *, require_paired_telemetry=False):
    sibling = local_path(path).parent.parent / local_path(path).name.replace(
        "camera_verification_v1_", "camera_observations_v4_", 1)
    telemetry = _observations(observations) if observations is not None else (
        _observations(sibling) if sibling.name.startswith("camera_observations_v4_") and sibling.is_file() else {})
    seen = set()
    for record in _csv(path, _CAMERA_VERIFICATION_FIELDS):
        if record["event_type"] != "observation":
            continue
        identity = _frame_identity(record)
        if identity is None or identity in seen:
            raise AlignmentError("camera_verification_lacks_unique_source_identity")
        seen.add(identity)
        sample = _verification_sample(record, telemetry.get(identity), require_paired_telemetry=require_paired_telemetry)
        if sample is not None:
            yield sample
    # Health-only rows can exist without a corresponding inference. An
    # unpaired successful raw row cannot replace C's adopted predictions.
    for identity, frame in telemetry.items():
        if identity not in seen:
            sample = _unpaired_camera_sample(frame, require_paired_telemetry=require_paired_telemetry)
            if sample is not None:
                yield sample


def _verification_sample(record, frame, *, require_paired_telemetry):
    data = _mapping(_json_value(record["evidence_json"], {}))
    current = _mapping(data.get("current_predictions"))
    matches = (_same_frame(current, record) and _same_frame(data, record)
               and _same_pixels(current, data)
               and current.get("contract") == "local_then_ai_current_frame_v1"
               and current.get("operational_policy") == "local_then_ai")
    predictions = current.get("effective_predictions") if matches else None
    if current.get("verification_snapshot_current") is False and isinstance(predictions, list):
        # The official selector removes old AI/user identities when the snapshot is stale.
        predictions = [item for item in predictions if isinstance(item, dict) and item.get("source") == "local"]
    stamp = record.get("available_at_utc")
    timing = {"availability": _time(stamp), "basis": "available_at_utc"} if stamp else {}
    if frame is None or not _same_frame(frame, record):
        if require_paired_telemetry:
            return None
        return _camera_sample(record, status="ok" if matches else "unavailable", predictions=predictions,
                              model=_local_model(predictions), **timing)
    full = {"inference_status": frame["yolo_inference_status"],
            "raw_detections": _json_value(frame.get("yolo_detections_json"), None)}
    hand = _mapping(_json_value(frame.get("hand_roi_json"), {}))
    adopted_frame = {**frame, "source_frame_sha256": current.get("source_frame_sha256")}
    return _camera_sample(adopted_frame, status=_frame_status(frame, full), predictions=predictions,
                          full=full, pose={"status": frame["pose_status"], "model_name": frame.get("pose_model_name")},
                          hand=hand, motion=frame, model=frame["yolo_model_name"], **timing)


def _unpaired_camera_sample(frame, *, require_paired_telemetry):
    health = _frame_status(frame, {"inference_status": frame["yolo_inference_status"]})
    if require_paired_telemetry and health == "ok":
        return None
    return _camera_sample(frame, status=health if health != "ok" else "unavailable",
                          predictions=None, model=frame["yolo_model_name"])


def read_camera(path, *, format="verification", study_records=None, observations=None, require_paired_telemetry=False):
    """Read formal C verification CSV or paired C study snapshots.

    Formats: verification_v1 and optionally camera_observations_v4, study
    raw_observations.jsonl with an observations.jsonl ledger, or study_records
    alone. Ledger-only and verification-only inputs lack dynamic wrist geometry.
    A live reader can wait for both verification/telemetry rows of successful samples.
    """
    if format == "verification":
        yield from _camera_runtime(path, observations, require_paired_telemetry=require_paired_telemetry)
        return
    if format == "study_records":
        rows, _ = _study_frames(path)
        for row in rows.values():
            yield _study_sample(row["source_identity"], row)
        return
    if format != "study":
        raise ValueError("Unknown Camera fusion input format")

    source = local_path(path)
    ledger = local_path(study_records) if study_records is not None else source.parent.parent.parent / "observations.jsonl"
    if not ledger.is_file():
        raise AlignmentError("paired_study_requires_C_observations_ledger")
    rows, invalid = _study_frames(ledger)
    for frame in _jsonl(source):
        if frame.get("session_id") in invalid:
            continue
        inputs = _mapping(frame.get("observation"))
        # Shared Pose and motion may validly originate from the same-frame
        # comparison input. C's object evidence always comes from arms.C.
        full = _mapping(_mapping(inputs.get("full_frame")).get("C"))
        hand = _mapping(_mapping(inputs.get("hand_roi")).get("C"))
        row = rows.get(_frame_identity(frame)) or {}
        if row and not _same_frame(row["source_identity"], frame):
            row = {}
        yield _study_sample(frame, row, full=full, pose=inputs.get("common_pose"),
                            motion=inputs.get("common_motion"), hand=hand)
