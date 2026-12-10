"""Spatial model disagreement and explicit local screenshot capture.

This module never changes raw labels, never reads the camera, and does not save
anything until SnapshotCapture.save is explicitly called with enabled=True.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import csv
from copy import deepcopy
import math
import os
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

if __package__:
    from .camera_data_logging import _directory_lock, _row_text, _timestamp
else:
    from camera_data_logging import _directory_lock, _row_text, _timestamp


SCHEMA_VERSION = "yolo_disagreement_v1"
RECORD_FIELDS = [
    "schema_version", "capture_id", "session_id", "frame_id", "timestamp_utc",
    "capture_mode", "disagreement_type", "involved_models",
    "involved_detection_boxes", "comparison_screenshot_path",
    "original_frame_path", "trigger_reason",
]


def bbox_xyxy(detection: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    """Read a positive-area box for matching; keep original detections intact."""
    box = detection.get("bbox_xyxy")
    if box is None:
        box = [detection.get(key) for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
    try:
        if len(box) != 4:
            return None
        x1, y1, x2, y2 = map(float, box)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _overlap_of_smaller(first: Sequence[float], second: Sequence[float]) -> float:
    """Conservative same-class containment guard, not a detection match rule."""
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    smaller_area = min((first[2] - first[0]) * (first[3] - first[1]),
                       (second[2] - second[0]) * (second[3] - second[1]))
    return width * height / smaller_area if smaller_area > 0 else 0.0


def _label(detection: Mapping[str, Any]) -> str:
    return str(detection.get("class_name", "")).strip().casefold()


def _region(items: Sequence[dict[str, Any]]) -> list[float]:
    boxes = [item["bbox"] for item in items]
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def _spatial_groups(items: list[dict[str, Any]], threshold: float) -> list[list[dict[str, Any]]]:
    """Greedy, class-agnostic, one-to-one matching with pairwise spatial checks.

    A group cannot contain two detections from one model. Every new group merge
    must satisfy IoU for every cross-model pair, preventing remote objects from
    being joined through a chain of partially overlapping intermediate boxes.
    """
    groups: dict[int, list[int]] = {index: [index] for index in range(len(items))}
    owner = list(range(len(items)))
    edges = []
    for left, first in enumerate(items):
        for right in range(left + 1, len(items)):
            second = items[right]
            if first["slot"] == second["slot"]:
                continue
            overlap = box_iou(first["bbox"], second["bbox"])
            if overlap >= threshold:
                edges.append((overlap, left, right))
    edges.sort(key=lambda edge: (-edge[0], edge[1], edge[2]))
    for _, left, right in edges:
        first_id, second_id = owner[left], owner[right]
        if first_id == second_id:
            continue
        first_group, second_group = groups[first_id], groups[second_id]
        if {items[index]["slot"] for index in first_group} & {items[index]["slot"] for index in second_group}:
            continue
        if any(box_iou(items[a]["bbox"], items[b]["bbox"]) < threshold
               for a in first_group for b in second_group):
            continue
        first_group.extend(second_group)
        for index in second_group:
            owner[index] = first_id
        del groups[second_id]
    return [[items[index] for index in group] for group in groups.values()]


def _strict_disagreements(successful: Mapping[str, Mapping[str, Any]], items: list[dict[str, Any]],
                          match_iou: float, min_confidence: float) -> list[dict[str, Any]]:
    """Require three distinct class/absence outcomes at a confidently matched region.

    Low-confidence boxes still participate in spatial matching and the missing
    model check. Ignoring them could turn an uncertain return into a false
    absence vote. A missing return is only a model result, never ground truth.
    """
    threshold = max(match_iou, 0.5)
    events = []
    for group in _spatial_groups(items, threshold):
        if len(group) not in (2, 3):
            continue
        if any(not isinstance(item["detection"].get("class_name"), str) for item in group):
            continue
        labels = [_label(item["detection"]) for item in group]
        if not all(labels) or len(set(labels)) != len(group):
            continue
        try:
            scores = [float(item["detection"]["confidence"]) for item in group]
        except (KeyError, TypeError, ValueError):
            continue
        if not all(math.isfinite(score) and min_confidence <= score <= 1 for score in scores):
            continue
        missing = [slot for slot in ("n", "s", "m") if slot not in {item["slot"] for item in group}]
        if missing and any(item["slot"] == missing[0]
                           and any(box_iou(item["bbox"], matched["bbox"]) >= match_iou for matched in group)
                           for item in items):
            # A nearby third-model box below the stricter matching IoU (or
            # confidence floor) is ambiguous; do not call it "not detected".
            continue
        boxes = []
        for item in group:
            recorded = deepcopy(dict(item["detection"]))
            recorded.update(model_slot=item["slot"], model_name=item["model_name"])
            recorded.setdefault("detection_index", item["index"])
            recorded["bbox_xyxy"] = list(item["bbox"])
            boxes.append(recorded)
        outcomes = ", ".join(item["slot"] + "=" + _label(item["detection"]) for item in group)
        reason = (f"Strict policy: all three n/s/m models succeeded; distinct regional outcomes "
                  f"({outcomes}); participating confidence >= {min_confidence:g}; "
                  f"every matched pair IoU >= {threshold:g}")
        if missing:
            reason += (f"; {missing[0]} returned no box overlapping either matched box at IoU >= {match_iou:g}; "
                       "missing means no matching model return, not ground truth absence")
        events.append({
            "disagreement_type": "MAJOR_CLASS_OR_MISSING_CONFLICT" if missing else "MAJOR_CLASS_CONFLICT",
            "involved_models": [str(successful[slot].get("model_name", slot)) for slot in ("n", "s", "m")],
            "involved_detection_boxes": boxes, "region_bbox": _region(group),
            "trigger_reason": reason,
        })
    return events


def _balanced_disagreements(successful: Mapping[str, Mapping[str, Any]], items: list[dict[str, Any]],
                            match_iou: float, min_confidence: float) -> list[dict[str, Any]]:
    """Capture reliable regional class conflicts or clear phone-return differences.

    Two reliable conflicting classes are sufficient, including a two-to-one
    class vote. Every raw nearby box still blocks an absence claim, even when
    its label or confidence is too uncertain to join a reliable spatial group.
    Overlapping same-class phone boxes also block absence when at least half
    the smaller box is covered, so size changes alone do not trigger captures.
    """
    threshold = max(match_iou, 0.4)
    reliable = []
    for item in items:
        label = item["detection"].get("class_name")
        if not isinstance(label, str) or not label.strip():
            continue
        try:
            score = float(item["detection"]["confidence"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(score) and min_confidence <= score <= 1:
            reliable.append(dict(item, score=score))
    events = []
    for group in _spatial_groups(reliable, threshold):
        labels = {_label(item["detection"]) for item in group}
        kind = None
        reason = (f"Balanced policy: all three n/s/m models succeeded; "
                  f"participating confidence >= {min_confidence:g}; every matched pair IoU >= {threshold:g}")
        if len(group) >= 2 and len(labels) >= 2:
            kind = "SIGNIFICANT_CLASS_CONFLICT"
            reason += "; reliable spatially matched raw classes disagree: " + ",".join(sorted(labels))
        elif labels == {"cell phone"} and len(group) < 3:
            phone_threshold = min_confidence if len(group) >= 2 else max(min_confidence, 0.7)
            if len(group) == 1 and group[0]["score"] < phone_threshold:
                continue
            missing = [slot for slot in ("n", "s", "m") if slot not in {item["slot"] for item in group}]
            if any(item["slot"] in missing
                   and any(box_iou(item["bbox"], phone["bbox"]) >= match_iou
                           or (_label(item["detection"]) == "cell phone"
                               and _overlap_of_smaller(item["bbox"], phone["bbox"]) >= 0.5)
                           for phone in group)
                   for item in items):
                continue
            kind = "SIGNIFICANT_PHONE_PRESENCE"
            reason += (f"; {len(group)} model(s) return cell phone with confidence >= {phone_threshold:g}; "
                       f"model slots {','.join(missing)} return no nearby box at IoU >= {match_iou:g} "
                       "and no same-class phone box covering >= 0.5 of the smaller box; "
                       "missing means no matching model return, not ground truth absence")
        if kind is None:
            continue
        boxes = []
        for item in group:
            recorded = deepcopy(dict(item["detection"]))
            recorded.update(model_slot=item["slot"], model_name=item["model_name"])
            recorded.setdefault("detection_index", item["index"])
            recorded["bbox_xyxy"] = list(item["bbox"])
            boxes.append(recorded)
        events.append({
            "disagreement_type": kind,
            "involved_models": [str(successful[slot].get("model_name", slot)) for slot in ("n", "s", "m")],
            "involved_detection_boxes": boxes, "region_bbox": _region(group), "trigger_reason": reason,
        })
    return events


def find_disagreements(model_results: Mapping[str, Mapping[str, Any]], *, match_iou: float = 0.3,
                       confidence_gap: float | None = None, policy: str = "broad",
                       min_confidence: float = 0.6) -> list[dict[str, Any]]:
    """Compare successful models on the same frame without asserting correctness.

    Each result supplies model_name, inference_status and raw_detections. Failed or
    unavailable results are unknown, not an absence vote. Match coordinates must
    refer to the same original frame; no fixed camera-position assumptions exist.
    The compatible broad policy includes partial phone presence and optional
    confidence gaps. Strict requires exactly n/s/m, all successful, three
    distinct class/absence outcomes, and confident pairwise spatial matches.
    Balanced allows two reliable conflicting classes (including a two-to-one
    vote), or reliable phone returns versus no nearby model returns.
    Confidence-only differences do not trigger strict or balanced captures.
    """
    if not math.isfinite(match_iou) or not 0 < match_iou <= 1:
        raise ValueError("match_iou must be between 0 and 1")
    if confidence_gap is not None and (not math.isfinite(confidence_gap) or not 0 <= confidence_gap <= 1):
        raise ValueError("confidence_gap must be between 0 and 1")
    if policy not in ("broad", "strict", "balanced"):
        raise ValueError("policy must be broad, strict or balanced")
    if not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between 0 and 1")
    def returned_boxes(result: Mapping[str, Any]):
        return result.get("raw_detections", result.get("detections"))

    successful = {slot: result for slot, result in model_results.items()
                  if result.get("inference_status") == "OK" and returned_boxes(result) is not None}
    if policy in ("strict", "balanced") and (set(model_results) != {"n", "s", "m"} or len(successful) != 3):
        return []
    if len(successful) < 2:
        return []
    items = []
    for slot, result in successful.items():
        for index, detection in enumerate(returned_boxes(result)):
            box = bbox_xyxy(detection)
            if box is None and policy in ("strict", "balanced"):
                # An unreadable location cannot safely serve as a regional
                # absence vote or establish a three-way spatial comparison.
                return []
            if box is not None:
                items.append({"slot": slot, "model_name": result.get("model_name", slot),
                              "index": index, "detection": detection, "bbox": box})
    if policy == "strict":
        return _strict_disagreements(successful, items, match_iou, min_confidence)
    if policy == "balanced":
        return _balanced_disagreements(successful, items, match_iou, min_confidence)
    events = []
    for group in _spatial_groups(items, match_iou):
        labels = {_label(item["detection"]) for item in group}
        phones = [item for item in group if _label(item["detection"]) == "cell phone"]
        boxes = []
        for item in group:
            recorded = deepcopy(dict(item["detection"]))
            recorded.update(model_slot=item["slot"], model_name=item["model_name"])
            recorded.setdefault("detection_index", item["index"])
            recorded["bbox_xyxy"] = list(item["bbox"])
            boxes.append(recorded)
        all_names = [str(result.get("model_name", slot)) for slot, result in successful.items()]

        def event(kind: str, reason: str, all_models: bool = False) -> None:
            events.append({
                "disagreement_type": kind,
                "involved_models": all_names if all_models else list(dict.fromkeys(item["model_name"] for item in group)),
                "involved_detection_boxes": deepcopy(boxes), "region_bbox": _region(group),
                "trigger_reason": reason,
            })

        if phones and len(phones) < len(successful):
            phone_slots = {item["slot"] for item in phones}
            missing = [slot for slot in successful if slot not in phone_slots]
            event("PHONE_PRESENCE",
                  "Only some successful models return cell phone at this region; "
                  + "other successful model slots: " + ",".join(missing), all_models=True)
        if len(labels) > 1:
            event("PHONE_CLASS_CONFLICT" if phones else "CLASS_CONFLICT",
                  "Spatially matched detections have different raw class names: " + ",".join(sorted(labels)))
        if confidence_gap is not None and len(group) > 1 and len(labels) == 1:
            try:
                scores = [float(item["detection"]["confidence"]) for item in group]
            except (KeyError, TypeError, ValueError):
                scores = []
            if scores and all(math.isfinite(score) for score in scores) and max(scores) - min(scores) > confidence_gap:
                event("CONFIDENCE_GAP", f"Spatially matched same-class confidence gap exceeds {confidence_gap:g}")
    return events


class AutoCaptureGate:
    """Region cooldown and optional global spacing; count successful saved frames."""

    def __init__(self, cooldown_seconds: float = 5.0, max_captures: int = 100, *,
                 clock: Callable[[], float] = time.monotonic, spatial_iou: float = 0.3,
                 min_interval_seconds: float = 0.0):
        if not math.isfinite(cooldown_seconds) or cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be finite and nonnegative")
        if max_captures < 0:
            raise ValueError("max_captures must be nonnegative")
        if not math.isfinite(spatial_iou) or not 0 < spatial_iou <= 1:
            raise ValueError("spatial_iou must be between 0 and 1")
        if not math.isfinite(min_interval_seconds) or min_interval_seconds < 0:
            raise ValueError("min_interval_seconds must be finite and nonnegative")
        self.cooldown_seconds, self.max_captures = cooldown_seconds, max_captures
        self.clock, self.spatial_iou = clock, spatial_iou
        self.min_interval_seconds = min_interval_seconds
        self.saved_count = 0
        self._last_saved: float | None = None
        self._recent: list[tuple[str, tuple[float, ...], float]] = []

    def eligible(self, events: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if self.saved_count >= self.max_captures:
            return []
        now = self.clock()
        if self._last_saved is not None and now - self._last_saved < self.min_interval_seconds:
            return []
        self._recent = [item for item in self._recent if now - item[2] < self.cooldown_seconds]
        eligible = []
        for event in events:
            region = event.get("region_bbox")
            if region is None:
                continue
            if not any(kind == event.get("disagreement_type") and box_iou(region, box) >= self.spatial_iou
                       for kind, box, _ in self._recent):
                eligible.append(deepcopy(dict(event)))
        return eligible

    def mark_saved(self, events: Sequence[Mapping[str, Any]]) -> None:
        if not events:
            return
        now = self.clock()
        self.saved_count += 1
        self._last_saved = now
        self._recent.extend((str(event["disagreement_type"]), tuple(event["region_bbox"]), now)
                            for event in events)


class SnapshotCaptureError(RuntimeError):
    pass


def _safe_id(value: Any, name: str) -> str:
    text = str(value)
    if not text or len(text) > 100 or any(not (char.isascii() and (char.isalnum() or char in "_-")) for char in text):
        raise ValueError(name + " must contain only ASCII letters, digits, underscores or hyphens")
    return text


def _write_png(path: Path, image: Any) -> bool:
    import cv2
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return False
    # Exclusive creation prevents accidental overwrite of any existing media.
    with path.open("xb") as stream:
        stream.write(encoded.tobytes())
        stream.flush()
        os.fsync(stream.fileno())
    return True


class SnapshotCapture:
    """Save one explicit comparison/original pair and linked event records.

    Set enabled=False for ephemeral operation. Disabled construction and calls
    have no filesystem effects, even for manual captures. Images are never
    uploaded and no continuous video writer exists.
    """

    def __init__(self, benchmark_dir: str | Path, *, enabled: bool = True,
                 image_writer: Callable[[Path, Any], bool] | None = None):
        self.benchmark_dir = Path(benchmark_dir)
        self.enabled = enabled
        self.image_writer = image_writer or _write_png

    def save(self, *, session_id: str, frame_id: Any, timestamp_utc: Any,
             comparison: Any, original: Any, events: Sequence[Mapping[str, Any]] = (),
             manual: bool = False) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        if not manual and not events:
            return None
        session = _safe_id(session_id, "session_id")
        _safe_id(frame_id, "frame_id")
        _, timestamp = _timestamp(timestamp_utc)
        capture_id = uuid4().hex
        # Session/frame association lives in the CSV. Repeating two full UUIDs
        # in every filename exceeded Windows' classic 260-character path limit
        # in the project's long OneDrive directory. One complete capture UUID
        # retains uniqueness while leaving substantially more path headroom.
        stem = f"capture_{capture_id}"
        screenshots = self.benchmark_dir / "screenshots"
        comparison_path = screenshots / (stem + "_comparison.png")
        original_path = screenshots / (stem + "_original.png")
        record_path = self.benchmark_dir / f"yolo_disagreements_{timestamp[:10]}.csv"
        entries = list(events) or [{
            "disagreement_type": "MANUAL", "involved_models": [],
            "involved_detection_boxes": [], "trigger_reason": "Manual screenshot key S",
        }]
        records = [{
            "schema_version": SCHEMA_VERSION, "capture_id": capture_id,
            "session_id": session, "frame_id": frame_id, "timestamp_utc": timestamp,
            "capture_mode": "manual" if manual else "automatic",
            "disagreement_type": event["disagreement_type"],
            "involved_models": event.get("involved_models", []),
            "involved_detection_boxes": event.get("involved_detection_boxes", []),
            "comparison_screenshot_path": str(Path("screenshots") / comparison_path.name),
            "original_frame_path": str(Path("screenshots") / original_path.name),
            "trigger_reason": event.get("trigger_reason", ""),
        } for event in entries]
        with _directory_lock(self.benchmark_dir):
            header = not record_path.exists() or record_path.stat().st_size == 0
            if not header:
                with record_path.open(encoding="utf-8-sig", newline="") as stream:
                    if next(csv.reader(stream), None) != RECORD_FIELDS:
                        raise SnapshotCaptureError("Incompatible disagreement CSV header; no screenshots saved")
            payload = _row_text(RECORD_FIELDS, records, header).encode("utf-8")
            screenshots.mkdir(parents=True, exist_ok=True)
            created = []
            original_size = record_path.stat().st_size if record_path.exists() else 0
            record_existed = record_path.exists()
            try:
                for path, image in ((comparison_path, comparison), (original_path, original)):
                    if path.exists():
                        raise SnapshotCaptureError("Unique screenshot path already exists")
                    created.append(path)
                    if not self.image_writer(path, image):
                        raise SnapshotCaptureError("Image encoding or writing failed")
                    if not path.is_file():
                        raise SnapshotCaptureError("Image writer did not create its output")
                with record_path.open("ab") as stream:
                    try:
                        stream.write(payload)
                        stream.flush()
                        os.fsync(stream.fileno())
                    except BaseException:
                        # Roll back only this locked append, preserving all
                        # bytes that existed before this capture attempt.
                        stream.truncate(original_size)
                        raise
            except BaseException as error:
                for path in created:
                    if path.parent.resolve() == screenshots.resolve() and path.is_file():
                        path.unlink()
                if not record_existed and record_path.exists() and record_path.stat().st_size == 0:
                    record_path.unlink()
                if isinstance(error, (KeyboardInterrupt, SystemExit)):
                    raise
                if isinstance(error, SnapshotCaptureError):
                    raise
                detail = f"{type(error).__name__}: {error}"
                if os.name == "nt" and max(len(str(path.resolve())) for path in (comparison_path, original_path)) >= 260:
                    detail += "; screenshot path exceeds the Windows path limit; choose a shorter output directory"
                raise SnapshotCaptureError("Could not save local screenshot pair: " + detail) from error
        return {"comparison_path": str(comparison_path.resolve()),
                "original_path": str(original_path.resolve()),
                "record_path": str(record_path.resolve()), "capture_id": capture_id,
                "event_count": len(records)}
