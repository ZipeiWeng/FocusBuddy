"""Event-driven, conservative object verification; no network or image persistence.

Tracking establishes observable continuity, not physical identity. Identical objects
exchanged without an observable change cannot be distinguished by this module.
AI candidates remain evidence, never ground truth or activity classifications.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

import cv2
import numpy as np

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


VERSION = "adaptive_verification_v6"
IDENTITY_RESOLUTION_POLICY = "ai_preferred"
ANNOTATION_CONTRACT_VERSION = "per_object_annotation_v1"


def _finite(value, default=None):
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _box(item):
    raw = item.get("bbox_xyxy")
    if raw is None:
        raw = [item.get("bbox_" + k) for k in ("x1", "y1", "x2", "y2")]
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    values = [_finite(v) for v in raw]
    if any(v is None for v in values) or values[2] <= values[0] or values[3] <= values[1]:
        return None
    return values


def box_iou(a, b):
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area / union if union > 0 else 0.


def _is_phone(item):
    name = str(item.get("class_name", item.get("object_class", "")) or "").strip().casefold().replace("_", " ")
    return name in ("cell phone", "phone", "mobile phone", "smartphone", "mobile", "telephone") or (not name and item.get("class_id") == 67)


def _key_name(value):
    name = str(value or "").strip().casefold().replace("_", " ")
    if _is_phone({"class_name":name}):
        return "cell phone"
    return {"water bottle":"bottle", "laptop computer":"laptop", "computer keyboard":"keyboard",
            "computer mouse":"mouse"}.get(name, name)


def _key_family(value):
    name = _key_name(value)
    return "computer" if name in ("computer", "laptop", "desktop", "desktop computer", "computer monitor", "monitor") else name


def _local_signature(observations, taxonomy_version=None):
    """Class evidence an AI answer resolved; unchanged disagreement is not new evidence."""
    names = {_key_name(item.get("class_name")) for item in observations if item.get("class_name")}
    if taxonomy_version:
        if __package__:
            from .camera_object_taxonomy import canonical_class
        else:
            from camera_object_taxonomy import canonical_class
        names = {canonical_class(name, version=taxonomy_version) for name in names}
    return tuple(sorted(names))


def valid_per_object_annotations(result):
    """Trusted completion/schema metadata; this is not model accuracy evidence."""
    return bool(result.get("annotation_transport_status") == "valid" and
        result.get("response_status") == "completed" and result.get("schema_validated") is True and
        result.get("status") in ("confirmed_candidate", "ambiguous", "unknown") and not result.get("error_code") and
        result.get("reason") not in ("incomplete_response", "model_refusal", "invalid_structured_response"))


def _public_text(value, length=600):
    if not isinstance(value, str):
        return ""
    value = value.replace("\n", " ").replace("\r", " ")
    if "data:image/" in value:
        return "[image payload omitted]"
    return re.sub(r"sk-[A-Za-z0-9_-]+", "[REDACTED]", value)[:length]


def _observed_objects(result, request):
    raw = result.get("observed_objects") or []
    if not isinstance(raw, list):
        raise ValueError("Observed objects must be a bounded list")
    image = request["image"]
    height, width = image.shape[:2]
    bounds = request["image_crop_bbox_xyxy"]
    output = []
    for item in raw[:32]:
        if not isinstance(item, dict):
            raise ValueError("Observed object must be structured")
        label = _public_text(item.get("object_class"), 100).strip() or None
        candidate = _public_text(item.get("candidate_class"), 100).strip() or label
        uncertainty = _finite(item.get("uncertainty"))
        if uncertainty is None or not 0 <= uncertainty <= 1:
            raise ValueError("Observed object requires uncertainty")
        visibility = item.get("visibility", "uncertain")
        if visibility not in ("visible", "occluded", "uncertain"):
            raise ValueError("Observed object visibility invalid")
        raw_box = item.get("bbox_xyxy")
        box = _box(item) if raw_box is not None else None
        if raw_box is not None and (box is None or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
            raise ValueError("Observed object box outside request image")
        mapped = None if box is None else [bounds[0]+box[0]*(bounds[2]-bounds[0])/width,
            bounds[1]+box[1]*(bounds[3]-bounds[1])/height, bounds[0]+box[2]*(bounds[2]-bounds[0])/width,
            bounds[1]+box[3]*(bounds[3]-bounds[1])/height]
        output.append({"object_class": label, "candidate_class": candidate, "uncertainty": uncertainty,
            "bbox_xyxy": box, "coordinate_space": "request_image_pixels", "source_bbox_xyxy": mapped,
            "visibility": visibility, "source_frame_id": request["frame_id"], "source_session_id": request["session_id"],
            "source_sample_id": request["sample_id"], "source_frame_sha256": request["source_frame_sha256"],
            "request_id": request["request_id"], "is_ground_truth": False})
    return output


def _safe_input_views(result, request):
    """Audit geometry/hashes only; never retain encoded image payloads."""
    raw, image = result.get("image_views"), request["image"]
    if not isinstance(raw, list) or len(raw) > 3:
        return []
    height, width = image.shape[:2]
    output = []
    for item in raw:
        if not isinstance(item, dict) or item.get("coordinate_space") != "request_image_pixels":
            continue
        box, size = item.get("source_bbox_xyxy"), item.get("input_size")
        if (not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box) or
                not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height) or
                not isinstance(size, list) or len(size) != 2 or not all(type(v) is int and 0 < v <= 4096 for v in size)):
            continue
        digest = hashlib.sha256(image[box[1]:box[3],box[0]:box[2]].tobytes()).hexdigest()
        png_hash = item.get("input_png_sha256")
        if item.get("source_pixels_sha256") != digest or not isinstance(png_hash,str) or not re.fullmatch(r"[0-9a-f]{64}",png_hash):
            continue
        view = {"view_id":_public_text(item.get("view_id"),80), "source_bbox_xyxy":list(box),
            "input_size":list(size), "coordinate_space":"request_image_pixels",
            "source_pixels_sha256":digest, "input_png_sha256":png_hash}
        if isinstance(item.get("target_ids"),list):
            view["target_ids"] = [_public_text(value,100) for value in item["target_ids"][:64] if isinstance(value,str)]
        if item.get("view_role") in ("target_detail","scene_detail"):
            view["view_role"]=item["view_role"]
        if item.get("view_role")=="scene_detail" and item.get("scene_grid_version")=="normalized_2x2_overlap_v1":
            normalized=item.get("normalized_source_bbox_xyxy")
            tile,sequence=item.get("scene_tile_id"),item.get("scene_sequence")
            expected=[box[0]/width,box[1]/height,box[2]/width,box[3]/height]
            if (type(tile) is int and 1<=tile<=4 and type(sequence) is int and 0<=sequence<=10**9 and
                    isinstance(normalized,list) and len(normalized)==4 and all(
                        _finite(value) is not None and 0<=value<=1 and abs(value-reference)<=1e-4
                        for value,reference in zip(normalized,expected))):
                view.update(scene_grid_version="normalized_2x2_overlap_v1",scene_tile_id=tile,
                    scene_sequence=sequence,normalized_source_bbox_xyxy=list(normalized))
        output.append(view)
    return output


def extract_visual_features(image):
    """Small appearance descriptor, not a face embedding or unique object ID."""
    if image is None or not image.size:
        return {}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA).astype(float) / 255.
    hist = np.concatenate([np.histogram(image[:, :, c], bins=8, range=(0, 256))[0] for c in range(3)]).astype(float)
    hist /= max(float(np.linalg.norm(hist)), 1e-9)
    return {"version": "appearance_v1", "histogram": hist.round(6).tolist(),
            "thumbnail": thumb.flatten().round(6).tolist(),
            "mean_bgr": (image.mean(axis=(0, 1))/255.).round(6).tolist(),
            "fingerprint": hashlib.sha256((thumb*31).astype(np.uint8).tobytes()).hexdigest()[:20]}


def appearance_similarity(a, b):
    try:
        ah, bh = np.asarray(a["histogram"]), np.asarray(b["histogram"])
        at, bt = np.asarray(a["thumbnail"]), np.asarray(b["thumbnail"])
        if ah.shape != bh.shape or at.shape != bt.shape or ah.size != 24 or at.size != 64:
            return 0.
        color = max(0., min(1., float(np.dot(ah, bh))))
        shape = max(0., 1.-float(np.mean(np.abs(at-bt)))*2.)
        return .6*color + .4*shape
    except (KeyError, TypeError, ValueError):
        return 0.


def _regional_change(a, b):
    """Include a local change so a small new phone is not averaged away."""
    change = 1.-appearance_similarity(a, b)
    try:
        first, second = np.asarray(a["thumbnail"]), np.asarray(b["thumbnail"])
        if first.shape == second.shape == (64,):
            change = max(change, float(np.max(np.abs(first-second))))
    except (KeyError, TypeError, ValueError):
        return 1.
    return change


def image_quality(image):
    if image is None or not image.size:
        return {"score": 0., "sharpness": 0., "brightness": 0., "status": "UNAVAILABLE"}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    light = float(gray.mean())/255.
    exposure = min(1., light/.1, (1.-light)/.1)
    score = min(1., sharp/100.) * max(0., exposure)
    return {"score": round(score, 5), "sharpness": round(sharp, 3),
            "brightness": round(light, 5), "status": "OK" if score >= .15 else "POOR"}


@dataclass
class VerificationConfig:
    enabled: bool = False
    policy: str = "adaptive"
    operational_policy: str = "conservative"
    low_confidence: float = .90
    evidence_window_seconds: float = .7
    best_frame_window_seconds: float = .3
    max_selection_seconds: float = 1.2
    min_observations: int = 2
    max_track_gap_seconds: float = .8
    match_iou: float = .35
    appearance_threshold: float = .88
    cache_appearance_threshold: float = .94
    class_conflict_confidence: float = .5
    min_image_quality: float = .15
    max_concurrent: int = 1
    max_pending: int = 4
    max_objects: int = 24
    max_candidates_per_frame: int = 24
    # None removes only the corresponding request-count cap, never costs.
    # Zero remains an explicit stop switch for existing integer callers.
    hourly_call_limit: int | None = 12
    daily_call_limit: int | None = 60
    hourly_cost_limit_usd: float = .5
    daily_cost_limit_usd: float = 2.
    max_request_cost_usd: float = .02
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    budget_path: str | None = None
    image_scope: str = "full_frame"
    max_context_side: int = 512
    unexplained_region_change: float = .22
    allow_unexplained_regions: bool = True
    phone_absence_check: bool = True
    hand_key_items_check: bool = True
    hand_key_items: tuple[str, ...] = ("cell phone", "computer")
    taxonomy_version: str | None = None

    def __post_init__(self):
        if self.taxonomy_version is not None:
            if __package__:
                from .camera_object_taxonomy import taxonomy_definition
            else:
                from camera_object_taxonomy import taxonomy_definition
            taxonomy_definition(version=self.taxonomy_version)
        if self.image_scope not in ("full_frame", "crop"):
            raise ValueError("image_scope must be full_frame or crop")
        if not isinstance(self.hand_key_items_check, bool) or not isinstance(self.phone_absence_check, bool):
            raise ValueError("Regional verification switches must be booleans")
        if (not isinstance(self.hand_key_items, (list, tuple)) or not self.hand_key_items or
                not all(isinstance(name, str) and name.strip() and len(name) <= 100 for name in self.hand_key_items)):
            raise ValueError("hand_key_items must contain explicit bounded class names")
        self.hand_key_items = tuple(dict.fromkeys(_key_name(name) for name in self.hand_key_items))
        if self.policy not in ("adaptive", "always_per_event", "local_only"):
            raise ValueError("Unknown verification policy")
        if self.operational_policy not in ("conservative", "local_then_ai"):
            raise ValueError("operational_policy must be conservative or local_then_ai")
        for name in ("evidence_window_seconds", "best_frame_window_seconds", "max_selection_seconds",
                     "max_track_gap_seconds"):
            v = getattr(self, name)
            if _finite(v) is None or v < 0:
                raise ValueError(name + " must be finite and nonnegative")
        unbounded_count_window = self.hourly_call_limit is None or self.daily_call_limit is None
        for name in ("hourly_cost_limit_usd", "daily_cost_limit_usd", "max_request_cost_usd"):
            value = getattr(self, name)
            if type(value) not in (int, float) or _finite(value) is None or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
            if unbounded_count_window and value == 0:
                raise ValueError(name + " must be positive with an unbounded count window")
        if self.best_frame_window_seconds > self.max_selection_seconds:
            raise ValueError("Best-frame selection must have a finite upper bound")
        for name in ("low_confidence", "match_iou", "appearance_threshold", "cache_appearance_threshold",
                     "class_conflict_confidence", "min_image_quality", "unexplained_region_change"):
            if _finite(getattr(self, name)) is None or not 0 <= getattr(self, name) <= 1:
                raise ValueError(name + " must lie in [0,1]")
        for name in ("min_observations", "max_concurrent", "max_objects", "max_candidates_per_frame", "max_context_side"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(name + " must be a positive integer")
        if type(self.max_pending) is not int or self.max_pending < 0:
            raise ValueError("max_pending must be a nonnegative integer")
        for name in ("hourly_call_limit", "daily_call_limit"):
            v=getattr(self,name)
            if v is not None and(type(v)is not int or v<0):
                raise ValueError(name + " must be a nonnegative integer or None")
        for name in ("input_cost_per_million", "output_cost_per_million"):
            v = getattr(self, name)
            if v is not None and (_finite(v) is None or v < 0):
                raise ValueError(name + " must be nonnegative")


class BudgetLedger:
    """Transactional reservations shared by processes when a path is supplied.

    Counts are rolling 1 h / 24 h, not local calendar partitions. Reservations
    survive crashes; unknown usage retains the reserved upper bound.
    """
    def __init__(self, config, *, is_mock=False):
        self.config, self.is_mock = config, is_mock
        self._lock = threading.RLock()
        path = config.budget_path
        if path:
            resolved = local_path(path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            path = str(resolved)
        # The Camera thread must fail closed on a contended ledger rather than
        # pause video while another process holds a database write lock.
        self.db = sqlite3.connect(path or ":memory:", timeout=0., check_same_thread=False)
        try:
            self.db.execute("CREATE TABLE IF NOT EXISTS requests (request_id TEXT PRIMARY KEY, stamp REAL NOT NULL, cost REAL NOT NULL, actual_known INTEGER NOT NULL DEFAULT 0, status TEXT NOT NULL)")
            self.db.commit()
        except sqlite3.Error:
            self.db.close()
            raise

    def _totals(self, now):
        rows = self.db.execute("SELECT stamp,cost FROM requests WHERE stamp > ?", (now-86400.,)).fetchall()
        hour = [(t, c) for t, c in rows if t > now-3600.]
        return {"hour_calls": len(hour), "day_calls": len(rows),
                "hour_cost_usd": round(sum(c for _, c in hour), 8),
                "day_cost_usd": round(sum(c for _, c in rows), 8)}

    def reserve(self, request_id, now, reservation=None):
        amount = 0. if self.is_mock else (self.config.max_request_cost_usd if reservation is None else reservation)
        if (type(amount)not in(int,float)or _finite(amount)is None or amount<0 or
                not self.is_mock and amount<=0):
            return False, "invalid_cost_reservation"
        with self._lock:
            try:
                self.db.execute("BEGIN IMMEDIATE")
                total = self._totals(now)
                c = self.config
                reason = ("hourly_call_limit" if c.hourly_call_limit is not None and total["hour_calls"] >= c.hourly_call_limit else
                          "daily_call_limit" if c.daily_call_limit is not None and total["day_calls"] >= c.daily_call_limit else
                          "hourly_cost_limit" if total["hour_cost_usd"] + amount > c.hourly_cost_limit_usd + 1e-10 else
                          "daily_cost_limit" if total["day_cost_usd"] + amount > c.daily_cost_limit_usd + 1e-10 else
                          "invalid_cost_reservation" if not self.is_mock and amount>c.max_request_cost_usd+1e-10 else None)
                if reason:
                    self.db.rollback()
                    return False, reason
                self.db.execute("INSERT INTO requests VALUES (?,?,?,0,'reserved')", (request_id, now, amount))
                self.db.commit()
                return True, "reserved"
            except sqlite3.Error:
                self.db.rollback()
                return False, "budget_ledger_unavailable"

    def settle(self, request_id, result):
        actual = 0. if self.is_mock else _finite(result.get("estimated_cost_usd"))
        known = actual is not None and actual >= 0
        with self._lock:
            try:
                if known:
                    self.db.execute("UPDATE requests SET cost=?,actual_known=1,status=? WHERE request_id=?",
                                    (actual, str(result.get("status", "error")), request_id))
                else:
                    self.db.execute("UPDATE requests SET status=? WHERE request_id=?", (str(result.get("status", "error")), request_id))
                self.db.commit()
                return True
            except sqlite3.Error:
                self.db.rollback()
                # The conservative original reservation remains in force.
                return False

    def snapshot(self, now):
        with self._lock:
            try:
                return {**self._totals(now), "costs_include_unknown_usage_reservations": True,
                        "is_mock": self.is_mock, "status": "available"}
            except sqlite3.Error:
                return {"status": "unavailable", "costs_include_unknown_usage_reservations": True,
                        "is_mock": self.is_mock}

    def close(self):
        self.db.close()


@dataclass
class _Track:
    track_id: str
    generation: str
    scene_id: str
    session_id: str
    kind: str
    bbox: list
    features: dict
    first_seen: float
    last_seen: float
    history: deque = field(default_factory=lambda: deque(maxlen=32))
    cache: dict | None = None
    requested_keys: set = field(default_factory=set)
    requested_quality: dict = field(default_factory=dict)
    best: dict | None = None
    selection_started: float | None = None
    visible: bool = True
    changed: bool = False
    identity: dict = field(default_factory=dict)
    relation: dict = field(default_factory=dict)
    last_decision: dict = field(default_factory=dict)
    memory_record_id: str | None = None
    memory_revision: int | None = None
    event_id: str | None = None
    last_ai: dict | None = None
    region_hands: tuple = ()
    region_anchor: dict = field(default_factory=dict)
    verification_tasks: tuple = ()
    missing_key_classes: tuple = ()


class AdaptiveVerificationEngine:
    def __init__(self, config=None, provider=None, memory=None, clock=time.monotonic):
        self.config = config or VerificationConfig()
        self.provider, self.memory, self.clock = provider, memory, clock
        self._tracks, self._futures, self._pending = {}, {}, deque()
        self._events = deque(maxlen=1000)
        self._scene = self._session = None
        self._roi_baselines = {}
        self._closed = False
        self._stats = Counter()
        self._lock = threading.RLock()
        self._executor = None
        self._ledger = None
        self._last_wall = time.time()
        self._last_meta = {}
        self._phone_context = {"local_phone_detected": None, "region_count": 0}
        self._key_context = {"region_count": 0, "local_key_items": [], "missing_hands": []}
        self._screen_regions = []
        self._head_region = None
        self._scene_annotation = None
        self._current_frame_sha256 = None
        self._scene_responses = deque(maxlen=8)
        self._request_sequence = 0

    def _ensure_workers(self):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.config.max_concurrent, thread_name_prefix="FocusBuddyVerify")
        if self._ledger is None:
            self._ledger = BudgetLedger(self.config, is_mock=getattr(self.provider, "is_mock", False))

    def reset(self, reason="scene_reset"):
        for track in self._tracks.values():
            track.visible = False
            track.cache = None
            track.best = None
        self._tracks.clear()
        self._pending.clear()
        self._scene_responses.clear()
        self._roi_baselines.clear()
        self._phone_context = {"local_phone_detected": None, "region_count": 0}
        self._key_context = {"region_count": 0, "local_key_items": [], "missing_hands": []}
        self._screen_regions = []
        self._head_region = None
        self._stats["scene_resets"] += 1
        self._events.append({**self._last_meta, "event_type": "reset", "reason": str(reason), "status": "unknown"})

    def _regions(self, hand_roi, frame, meta):
        height, width = frame.shape[:2]
        valid = []
        if not hand_roi or hand_roi.get("status") not in ("ROI_OK", "ROI_PARTIAL", "ROI_ERROR"):
            return valid
        # A region is reliable only as a same-frame artifact. Reject reused
        # overlays/regions even when the wrist looked valid on an older frame.
        if (hand_roi.get("frame_id") != meta.get("frame_id") or
                hand_roi.get("session_id") != meta.get("session_id") or
                hand_roi.get("source_frame_sha256") != hashlib.sha256(frame.tobytes()).hexdigest()):
            return valid
        for region in hand_roi.get("rois") or ():
            raw = region.get("roi_xyxy")
            wrist = region.get("wrist_xy")
            if (not isinstance(raw, (list, tuple)) or len(raw) != 4 or
                    not all(_finite(v) is not None for v in raw) or
                    not isinstance(wrist, (list, tuple)) or len(wrist) != 2 or
                    not all(_finite(v) is not None for v in wrist)):
                continue
            hand_status = (hand_roi.get("hand_status") or {}).get(region.get("hand"))
            if isinstance(hand_status, dict) and (hand_status.get("status") != "RELIABLE" or hand_status.get("reasons")):
                continue
            raw, wrist = [_finite(v) for v in raw], [_finite(v) for v in wrist]
            if not (0 <= wrist[0] < width and 0 <= wrist[1] < height):
                continue
            if not (0 <= raw[0] < raw[2] <= width and 0 <= raw[1] < raw[3] <= height):
                continue
            box = list(map(int, raw))
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            # Geometry comes from the same-frame reliable wrist and remains
            # usable if the local detector/box mapping failed. Failed local
            # output stays unavailable, never an ordinary empty detection list.
            local_ok = (region.get("inference_status") == "OK" and region.get("mapping_status") == "OK"
                        and isinstance(region.get("mapped_detections"), list))
            valid.append({"hand": region.get("hand", "unknown"), "bbox": box, "wrist": wrist,
                          "detections": region["mapped_detections"] if local_ok else None,
                          "local_inference_available": local_ok,
                          "local_inference_status": region.get("inference_status", "NOT_RUN"),
                          "local_mapping_status": region.get("mapping_status", "NOT_RUN"), "reliable": True})
        return valid

    def _candidates(self, frame, yolo, regions):
        height, width = frame.shape[:2]
        detections = []
        full_ok = yolo.get("inference_status") == "OK" and isinstance(yolo.get("raw_detections"), list)
        sources = [("full_frame", yolo["raw_detections"])] if full_ok else []
        sources += [(r["hand"] + "_hand_roi", r["detections"]) for r in regions if r["local_inference_available"]]
        for source, items in sources:
            for item in items:
                if not isinstance(item, dict) or str(item.get("class_name", "")).casefold() == "person":
                    continue
                box = _box(item)
                score = _finite(item.get("confidence"))
                if box is None or score is None or not 0 <= score <= 1 or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                    continue
                near = [r for r in regions if box_iou(box, r["bbox"]) > 0]
                # Track distant objects as well: a high-confidence label can
                # conflict on a later frame even when Pose is unavailable.
                copied = {"class_name": str(item.get("class_name", "unknown"))[:100], "confidence": score,
                          "bbox_xyxy": box, "source": source, "class_id": item.get("class_id"),
                          "model_name": item.get("model_name", yolo.get("model_name")),
                          "inference_config": {k: deepcopy(v) for k,v in (item.get("config") or yolo.get("config") or {}).items()
                                               if k in ("conf", "confidence", "iou", "imgsz", "max_det", "agnostic_nms")}}
                screens = [deepcopy(region) for region in self._screen_regions
                           if box_iou(box, region["detection_bbox_xyxy"]) >= .5]
                head_context = None
                if self._head_region:
                    hb = self._head_region["roi_xyxy"]
                    center = ((box[0]+box[2])/2., (box[1]+box[3])/2.)
                    polygon = self._head_region.get("polygon_xy")
                    inside = (cv2.pointPolygonTest(np.asarray(polygon, dtype=np.float32), center, False) >= 0
                              if polygon else hb[0] <= center[0] <= hb[2] and hb[1] <= center[1] <= hb[3])
                    if inside:
                        head_context = deepcopy(self._head_region)
                group = next((d for d in detections if box_iou(d["bbox"], box) >= .65 and source not in d["sources"]), None)
                if group:
                    group["observations"].append(copied)
                    group["sources"].add(source)
                    group["near_hands"] = sorted(set(group["near_hands"]) | {r["hand"] for r in near})
                    group["screen_evidence"].extend(screens)
                    group["head_context_evidence"] = group.get("head_context_evidence") or head_context
                else:
                    detections.append({"bbox": box, "observations": [copied], "sources": {source},
                                       "near_hands": [r["hand"] for r in near], "kind": "object", "screen_evidence": screens,
                                       "head_context_evidence": head_context})
        for candidate in detections:
            candidate["priority"] = (75 if any(r.get("head_alignment") == "ALIGNED" for r in candidate["screen_evidence"])
                                     else 65 if candidate.get("head_context_evidence") else 60 if candidate["screen_evidence"]
                                     else 50 if candidate["near_hands"] else 10)
        detections.sort(key=lambda d: (d["priority"], -max(x["confidence"] for x in d["observations"])), reverse=True)
        detections = detections[:self.config.max_candidates_per_frame]
        for d in detections:
            x1, y1 = [int(v) for v in d["bbox"][:2]]
            x2, y2 = [int(math.ceil(v)) for v in d["bbox"][2:]]
            d["features"] = extract_visual_features(frame[y1:y2, x1:x2])
        phone_candidates = self._phone_candidates(frame, yolo, regions)
        if self.config.allow_unexplained_regions and not phone_candidates:
            for region in regions:
                hand = region["hand"]
                box = region["bbox"]
                pixels = frame[box[1]:box[3], box[0]:box[2]]
                features = extract_visual_features(pixels)
                valid = np.ones(pixels.shape[:2], dtype=np.uint8)
                for known in detections:
                    if known["kind"] != "object":
                        continue
                    k = known["bbox"]
                    left, top = max(0, int(k[0])-box[0]-2), max(0, int(k[1])-box[1]-2)
                    right, bottom = min(valid.shape[1], int(math.ceil(k[2]))-box[0]+2), min(valid.shape[0], int(math.ceil(k[3]))-box[1]+2)
                    if right > left and bottom > top:
                        valid[top:bottom, left:right] = 0
                fraction = float(valid.mean())
                # A detected cup must not suppress a second undetected object
                # elsewhere in the same hand context. Analyze the residual,
                # excluding known boxes and their mask boundaries.
                residual = pixels.copy()
                residual[valid == 0] = 127
                features = extract_visual_features(residual)
                baseline = self._roi_baselines.get(hand)
                known_here = any(d["kind"] == "object" and box_iou(d["bbox"], box) > 0 for d in detections)
                if baseline is None:
                    baseline = {"features": deepcopy(features), "active": not known_here}
                    self._roi_baselines[hand] = baseline
                anchor = baseline["features"]
                global_change = 1.-appearance_similarity(features, anchor)
                local_change = float(np.max(np.abs(np.asarray(features["thumbnail"])-np.asarray(anchor["thumbnail"]))))
                change = max(global_change, local_change)
                significant = baseline is not None and change >= self.config.unexplained_region_change
                if significant:
                    baseline.update(features=deepcopy(features), active=True)
                if not known_here:
                    baseline["active"] = True
                if fraction >= .15 and baseline["active"]:
                    detections.append({"bbox": box, "observations": [], "sources": {hand+"_hand_region"},
                                       "near_hands": [hand], "kind": "unexplained_hand_region", "features": features,
                                       "residual_fraction": fraction, "residual_change": change,
                                       "important_region_change": significant})
        for candidate in detections:
            candidate["full_frame_model_name"] = yolo.get("model_name")
        head_candidates = []
        if self._head_region and not any(candidate.get("head_context_evidence") for candidate in detections):
            box = list(map(int, self._head_region["roi_xyxy"]))
            head_candidates.append({"bbox": box, "observations": [], "sources": {"head_direction_context"},
                "near_hands": [], "kind": "head_context_check", "priority": 65,
                "head_context_evidence": deepcopy(self._head_region),
                "features": extract_visual_features(frame[box[1]:box[3], box[0]:box[2]]),
                "full_frame_model_name": yolo.get("model_name")})
        # Missing-phone checks get the first available review slot instead of
        # allowing low-confidence static keyboards to consume the full budget.
        return sorted(phone_candidates + head_candidates + detections, key=lambda item: item.get("priority", 30), reverse=True)[:self.config.max_candidates_per_frame]

    def _phone_candidates(self, frame, yolo, regions):
        full_ok = yolo.get("inference_status") == "OK" and isinstance(yolo.get("raw_detections"), list)
        measured = full_ok or any(region["local_inference_available"] for region in regions)
        sources = [yolo["raw_detections"]] if full_ok else []
        sources += [region["detections"] for region in regions if region["local_inference_available"]]
        height, width = frame.shape[:2]
        phone_candidates = [deepcopy(item) for items in sources for item in items
                    if isinstance(item, dict) and _is_phone(item) and _box(item) is not None and
                    _finite(item.get("confidence")) is not None and 0 <= float(item["confidence"]) <= 1 and
                    0 <= _box(item)[0] < _box(item)[2] <= width and 0 <= _box(item)[1] < _box(item)[3] <= height]
        raw_phone = bool(phone_candidates)
        # Explicit crop mode retains the legacy offline-policy contract. The
        # current full-frame path uses the same confidence gate as identities.
        phone_threshold = self.config.low_confidence if self.config.image_scope == "full_frame" else 0.
        phone = any(float(item["confidence"]) >= phone_threshold for item in phone_candidates)
        global_phone = phone
        regional_phone = {region["hand"]:any(float(item["confidence"]) >= phone_threshold and
            self._inside_region({"source_bbox_xyxy":_box(item)}, region["bbox"])
            for item in phone_candidates) for region in regions}
        if self.config.image_scope == "full_frame":
            phone = any(regional_phone.values())
        self._phone_context = {"local_phone_detected": phone if measured else None,
                               "global_local_phone_detected": global_phone if measured else None,
                               "raw_local_phone_candidate_detected": raw_phone if measured else None,
                               "local_phone_candidates": phone_candidates,
                               "current_region_boxes": [list(region["bbox"]) for region in regions],
                               "local_phone_confidence_threshold": phone_threshold,
                               "region_count": len(regions), "local_inference_available": measured,
                               "local_roi_inference_available": any(region["local_inference_available"] for region in regions),
                               "local_roi_inference_unavailable_count": sum(not region["local_inference_available"] for region in regions)}
        grouped = []
        key_families = {_key_family(name) for name in self.config.hand_key_items}
        local_keys = []
        missing_hands = []
        missing_by_hand = {}
        for region in regions:
            relevant = []
            for items in sources:
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    score, bbox = _finite(item.get("confidence")), _box(item)
                    name = _key_name(item.get("class_name"))
                    if score is None or score < self.config.low_confidence or bbox is None or _key_family(name) not in key_families:
                        continue
                    if not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
                        continue
                    rb = region["bbox"]
                    center = ((bbox[0]+bbox[2])/2., (bbox[1]+bbox[3])/2.)
                    overlap = max(0., min(rb[2],bbox[2])-max(rb[0],bbox[0]))*max(0., min(rb[3],bbox[3])-max(rb[1],bbox[1]))
                    covered = overlap/((bbox[2]-bbox[0])*(bbox[3]-bbox[1]))
                    if (rb[0] <= center[0] <= rb[2] and rb[1] <= center[1] <= rb[3]) or covered >= .5:
                        matched = [key for key in self.config.hand_key_items if _key_family(key) == _key_family(name)]
                        relevant.append({"hand":region["hand"], "object_class":name, "confidence":score, "bbox_xyxy":bbox,
                                         "matched_key_classes":matched})
            local_keys.extend(relevant)
            missing = [key for key in self.config.hand_key_items if not any(key in item["matched_key_classes"] for item in relevant)]
            missing_by_hand[region["hand"]] = missing
            tasks = []
            if self.config.phone_absence_check and not (regional_phone[region["hand"]] if self.config.image_scope == "full_frame" else phone):
                tasks.append("phone_presence")
            if self.config.hand_key_items_check and missing:
                tasks.append("hand_key_items")
                missing_hands.append(region["hand"])
            if not tasks:
                continue
            previous = next((item for item in grouped if box_iou(item["bbox"], region["bbox"]) >= .65), None)
            if previous is None:
                grouped.append({"bbox": list(region["bbox"]), "hands": [region["hand"]], "tasks":tasks,
                                "regions":[{"hand":region["hand"],"bbox_xyxy":list(region["bbox"])}],
                                "missing_classes":missing if "hand_key_items" in tasks else []})
            else:
                b, r = previous["bbox"], region["bbox"]
                previous["bbox"] = [min(b[0], r[0]), min(b[1], r[1]), max(b[2], r[2]), max(b[3], r[3])]
                previous["hands"] = sorted(set(previous["hands"] + [region["hand"]]))
                previous["tasks"] = sorted(set(previous["tasks"] + tasks))
                previous["regions"].append({"hand":region["hand"],"bbox_xyxy":list(region["bbox"])})
                if "hand_key_items" in tasks:
                    previous["missing_classes"] = sorted(set(previous["missing_classes"] + missing))
        self._key_context = {"region_count":len(regions), "local_key_items":local_keys, "missing_hands":sorted(set(missing_hands)),
                             "missing_key_classes":missing_by_hand}
        result = []
        for group in grouped:
            box = group["bbox"]
            pixels = frame[box[1]:box[3], box[0]:box[2]]
            result.append({"bbox": box, "observations": [], "sources": {"phone_presence_hand_region"},
                           "near_hands": group["hands"], "kind": "phone_presence_check" if "phone_presence" in group["tasks"] else "hand_key_items_check",
                           "features": extract_visual_features(pixels), "local_phone_missing": True,
                           "verification_tasks":group["tasks"], "key_item_classes":list(self.config.hand_key_items),
                           "attention_regions":group["regions"],
                           "missing_key_classes":group["missing_classes"],
                           "missing_key_classes_by_hand":{hand:missing_by_hand[hand] for hand in group["hands"]},
                           "full_frame_model_name": yolo.get("model_name"), "priority": 100 if "phone_presence" in group["tasks"] else 90})
        if self.config.image_scope == "full_frame" and self.config.phone_absence_check and not global_phone:
            # Continuous scene evidence survives deliberately skipped Pose
            # samples. This is a whole-frame check, never a fabricated wrist or
            # a claim that either hand is empty. It uses the ordinary bounded
            # evidence window, scene-change invalidation and one-frame batching.
            box = [0, 0, width, height]
            result.append({"bbox":box, "observations":[], "sources":{"scene_phone_check"},
                "near_hands":[], "kind":"phone_presence_check", "features":extract_visual_features(frame),
                "local_phone_missing":not global_phone if measured else None,
                "region_scope":"full_frame", "region_basis":"scene_phone_check",
                "verification_tasks":["phone_presence"], "attention_regions":[{"bbox_xyxy":box,"region_scope":"full_frame"}],
                "key_item_classes":[], "missing_key_classes":[], "missing_key_classes_by_hand":{},
                "full_frame_model_name":yolo.get("model_name"), "priority":95})
        return result

    def _current_screens(self, frame, meta):
        selection = meta.get("screen_roi") or {}
        valid = []
        digest = hashlib.sha256(frame.tobytes()).hexdigest()
        height, width = frame.shape[:2]
        self._head_region = None
        head = selection.get("head_roi") or {}
        head_box = _box({"bbox_xyxy": head.get("roi_xyxy")}) if isinstance(head, dict) else None
        if (head_box is not None and head.get("status") == "APPROXIMATE_CONTEXT" and head.get("frame_id") == meta.get("frame_id") and head.get("session_id") == meta.get("session_id")
                and head.get("source_frame_sha256") == digest and 0 <= head_box[0] < head_box[2] <= width
                and 0 <= head_box[1] < head_box[3] <= height):
            self._head_region = {k: deepcopy(head.get(k)) for k in ("status", "roi_xyxy", "polygon_xy", "session_id",
                "frame_id", "source_frame_sha256")}
            polygon = self._head_region.get("polygon_xy")
            if polygon is not None and (not isinstance(polygon, (list, tuple)) or len(polygon) < 3 or
                    not all(isinstance(point, (list, tuple)) and len(point) == 2 and all(_finite(x) is not None for x in point) for point in polygon)):
                self._head_region = None
            if self._head_region is not None:
                self._head_region.update(approximate_2d_direction_only=True, not_eye_tracking=True)
        for roi in selection.get("rois") or ():
            if not isinstance(roi, dict):
                continue
            if (roi.get("session_id") != meta.get("session_id") or roi.get("frame_id") != meta.get("frame_id") or
                    roi.get("source_frame_sha256") != digest):
                continue
            box = _box({"bbox_xyxy": roi.get("detection_bbox_xyxy")})
            if box is None or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
                continue
            valid.append({k: deepcopy(roi.get(k)) for k in ("roi_xyxy", "detection_bbox_xyxy", "source_class", "confidence",
                "head_alignment", "requires_ai_review", "session_id", "frame_id", "source_frame_sha256")})
        return valid

    def _associate(self, candidates, now, meta):
        old = list(self._tracks.values())
        # Mutual uniqueness: one old track compatible with two current boxes
        # is just as ambiguous as one current box matching two old tracks.
        # Greedy confidence ordering must never transfer an AI cache to whichever
        # neighboring object happens to be visited first.
        for track in old:
            threshold = 1.-self.config.unexplained_region_change if track.kind != "object" else self.config.appearance_threshold
            compatible = [candidate for candidate in candidates if candidate["kind"] == track.kind and
                          (track.kind not in ("phone_presence_check", "hand_key_items_check") or track.region_hands == tuple(sorted(candidate["near_hands"]))) and
                          box_iou(track.bbox, candidate["bbox"]) >= self.config.match_iou and
                          appearance_similarity(track.features, candidate["features"]) >= threshold]
            if len(compatible) > 1:
                track.visible = False
                track.cache = None
        assignments, used = [], set()
        for candidate in candidates:
            scores = []
            for track in old:
                if track.track_id in used or track.kind != candidate["kind"] or not track.visible:
                    continue
                if track.kind in ("phone_presence_check", "hand_key_items_check") and track.region_hands != tuple(sorted(candidate["near_hands"])):
                    continue
                similarity = appearance_similarity(track.features, candidate["features"])
                overlap = box_iou(track.bbox, candidate["bbox"])
                threshold = 1.-self.config.unexplained_region_change if track.kind != "object" else self.config.appearance_threshold
                if now-track.last_seen <= self.config.max_track_gap_seconds and overlap >= self.config.match_iou and similarity >= threshold:
                    scores.append((overlap*.6+similarity*.4, track))
            scores.sort(key=lambda pair: pair[0], reverse=True)
            ambiguous = len(scores) > 1 and scores[0][0]-scores[1][0] < .1
            if ambiguous:
                for _, uncertain in scores:
                    uncertain.visible = False
                    uncertain.cache = None
            if scores and not ambiguous:
                track = scores[0][1]
                used.add(track.track_id)
                candidate["appearance_similarity"] = appearance_similarity(track.features, candidate["features"])
                if track.kind not in ("phone_presence_check", "hand_key_items_check", "head_context_check") and candidate["appearance_similarity"] < self.config.cache_appearance_threshold:
                    track.cache = None
                    track.changed = True
                    track.generation = uuid4().hex
                    track.requested_keys.clear()
                    track.requested_quality.clear()
                    track.best = None
            else:
                replaced = any(box_iou(t.bbox, candidate["bbox"]) >= self.config.match_iou for t in old)
                identifier = uuid4().hex
                track = _Track(identifier, uuid4().hex, self._scene, self._session, candidate["kind"],
                               candidate["bbox"], candidate["features"], now, now, changed=replaced or ambiguous,
                               region_hands=tuple(sorted(candidate["near_hands"])) if candidate["kind"] in ("phone_presence_check", "hand_key_items_check") else (),
                               region_anchor=deepcopy(candidate["features"]) if candidate["kind"] in ("phone_presence_check", "hand_key_items_check", "head_context_check") else {},
                               verification_tasks=tuple(candidate.get("verification_tasks", ())),
                               missing_key_classes=tuple(sorted(candidate.get("missing_key_classes", ()))))
                self._tracks[identifier] = track
                used.add(identifier)
                candidate["appearance_similarity"] = None
                self._stats["tracks_created"] += 1
            track.visible = True
            new_tasks = tuple(candidate.get("verification_tasks", ()))
            added_tasks = set(new_tasks)-set(track.verification_tasks)
            track.verification_tasks = new_tasks
            missing = tuple(sorted(candidate.get("missing_key_classes", ())))
            changed_missing = missing != track.missing_key_classes
            track.missing_key_classes = missing
            if track.kind in ("phone_presence_check", "hand_key_items_check", "head_context_check"):
                anchor = (track.last_ai or {}).get("visual_features") or track.region_anchor or track.features
                if added_tasks or changed_missing or _regional_change(anchor, candidate["features"]) >= self.config.unexplained_region_change:
                    track.generation = uuid4().hex
                    track.requested_keys.clear()
                    track.requested_quality.clear()
                    track.best = None
                    track.last_ai = None
                    track.region_anchor = deepcopy(candidate["features"])
                    track.changed = True
            if candidate.get("important_region_change"):
                track.changed = True
                track.generation = uuid4().hex
                track.requested_keys.clear()
                track.requested_quality.clear()
            track.last_seen, track.bbox, track.features = now, candidate["bbox"], candidate["features"]
            track.event_id = str(meta.get("event_id", track.event_id or track.track_id))
            track.history.append({"time": now, "classes": [(x["class_name"], x["confidence"]) for x in candidate["observations"]]})
            while track.history and now-track.history[0]["time"] > max(self.config.evidence_window_seconds*3, 2.):
                track.history.popleft()
            assignments.append((track, candidate))
        for track in old:
            if track.track_id not in used:
                # The first missing observation invalidates certainty and all
                # cached verification. A later reappearance gets a new ID.
                track.visible = False
                track.cache = None
                track.best = None
                self._tracks.pop(track.track_id, None)
                self._stats["tracks_lost"] += 1
        for identifier in list(self._tracks)[:-self.config.max_objects]:
            if identifier not in used:
                self._tracks.pop(identifier, None)
        return assignments

    def _context(self, frame, candidate):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = candidate["bbox"]
        pad = 0. if candidate["kind"] in ("phone_presence_check", "hand_key_items_check", "head_context_check") else max(12., .45*max(x2-x1, y2-y1))
        bounds = [max(0, int(x1-pad)), max(0, int(y1-pad)), min(width, int(math.ceil(x2+pad))), min(height, int(math.ceil(y2+pad)))]
        context = candidate.get("head_context_evidence")
        if candidate["kind"] == "object" and context:
            hb = context["roi_xyxy"]
            bounds = [max(0, int(min(bounds[0], hb[0]))), max(0, int(min(bounds[1], hb[1]))),
                      min(width, int(math.ceil(max(bounds[2], hb[2])))), min(height, int(math.ceil(max(bounds[3], hb[3]))))]
        if self.config.image_scope == "full_frame":
            # ROIs are triggers/attention hints; the AI receives the complete,
            # unannotated source image. Never mutate the Camera frame.
            bounds = [0, 0, width, height]
        pixels = frame[bounds[1]:bounds[3], bounds[0]:bounds[2]].copy()
        scale = min(1., self.config.max_context_side/max(pixels.shape[:2]))
        if scale < 1.:
            pixels = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        sx, sy = pixels.shape[1]/(bounds[2]-bounds[0]), pixels.shape[0]/(bounds[3]-bounds[1])
        target = [(x1-bounds[0])*sx, (y1-bounds[1])*sy, (x2-bounds[0])*sx, (y2-bounds[1])*sy]
        return pixels, bounds, target

    def _quality(self, frame, candidate):
        pixels, _, _ = self._context(frame, candidate)
        context = image_quality(pixels)
        x1, y1 = [int(v) for v in candidate["bbox"][:2]]
        x2, y2 = [int(math.ceil(v)) for v in candidate["bbox"][2:]]
        patch = frame[y1:y2, x1:x2]
        target = image_quality(patch)
        if min(patch.shape[:2]) < 4:
            target.update(score=0., status="TOO_SMALL")
        score = min(context["score"], target["score"])
        return {**target, "score": score, "status": "OK" if score >= self.config.min_image_quality else "POOR",
                "context_quality": context, "target_quality": target,
                "basis": "minimum_target_and_context_quality"}

    def _memory_advice(self, track):
        if self.memory is None:
            return []
        try:
            return self.memory.find_verified(track.features, scene_id=track.scene_id,
                track_id=track.track_id, session_id=track.session_id) or []
        except Exception:
            self._stats["memory_errors"] += 1
            if (track.identity.get("source") == "verified_memory" and track.identity.get("generation") == track.generation and
                    track.identity.get("object_class")):
                # A failed lookup differs from a successful lookup after a
                # deletion. Keep the known same-generation human correction.
                return [{"continuity_match":True, "label":track.identity["object_class"],
                    "record_id":track.memory_record_id, "revision":track.memory_revision,
                    "lookup_status":"unavailable_known_verified_identity_retained"}]
            return []

    def _canonical_class(self, value):
        if value is None or self.config.taxonomy_version is None:
            return value
        if __package__:
            from .camera_object_taxonomy import canonical_class
        else:
            from camera_object_taxonomy import canonical_class
        return canonical_class(value, version=self.config.taxonomy_version)

    def _decision(self, track, candidate, quality, now):
        observations = candidate["observations"]
        strongest = max(observations, key=lambda x: x["confidence"], default=None)
        raw_local_class = strongest["class_name"] if strongest else None
        local_class = self._canonical_class(raw_local_class)
        confidence = strongest["confidence"] if strongest else None
        current_classes = {self._canonical_class(x["class_name"]) for x in observations if x["confidence"] >= self.config.class_conflict_confidence}
        recent = [h for h in track.history if now-h["time"] <= max(self.config.evidence_window_seconds, .01)]
        history_classes = [self._canonical_class(name) for h in recent for name, score in h["classes"] if score >= self.config.class_conflict_confidence]
        local_conflict = len(current_classes) > 1 or len(set(history_classes)) > 1
        signature = _local_signature(observations, self.config.taxonomy_version)
        prior_ai = track.last_ai or {}
        prior_signature = prior_ai.get("resolved_local_class_signature")
        new_local_evidence = bool(prior_ai.get("status") == "confirmed_candidate" and prior_ai.get("object_class") and
            prior_signature is not None and tuple(prior_signature) != signature)
        conflict = local_conflict or new_local_evidence
        class_counts = Counter(self._canonical_class(name) for h in recent for name, _ in h["classes"])
        total = sum(class_counts.values())
        consistency = max(class_counts.values(), default=0)/total if total else None
        sustained = len(track.history) >= self.config.min_observations and now-track.first_seen >= self.config.evidence_window_seconds
        low = confidence is not None and confidence < self.config.low_confidence
        memory_advice = self._memory_advice(track)
        verified = next((m for m in memory_advice if m.get("continuity_match") is True), None) if track.kind == "object" else None
        if verified is not None:
            label = self._canonical_class(verified.get("label") or verified.get("object_class"))
            if label and track.kind == "object":
                # Explicit same-track user/human correction is stronger evidence
                # than an unverified AI cache, while raw YOLO stays untouched.
                track.cache = None
                track.memory_record_id = verified.get("record_id", verified.get("id"))
                track.memory_revision = verified.get("revision")
                track.identity = {"status": "confirmed_candidate", "object_class": label,
                                  "source": "verified_memory", "label_verification": "USER_OR_HUMAN_VERIFIED",
                                  "local_conflict": bool(local_class and label != local_class),
                                  "local_disagreement":bool(local_class and label != local_class),
                                  "identity_authority":"user_or_human", "decision_authority":"user_or_human",
                                  "ai_adopted":False, "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                                  "generation":track.generation}
        cached = track.cache
        cache_valid = bool(cached and track.kind == "object" and
                           cached.get("generation") == track.generation and
                           tuple(cached.get("resolved_local_class_signature", ())) == signature and
                           candidate.get("appearance_similarity", 0) is not None and
                           candidate.get("appearance_similarity", 0) >= self.config.cache_appearance_threshold and
                           appearance_similarity(cached.get("visual_features") or {}, candidate["features"]) >= self.config.cache_appearance_threshold)
        if cache_valid:
            # This exact local class set (including stable Full/ROI disagreement)
            # was already reviewed. Its difference from AI is diagnostic only.
            conflict = False
        if cached and not cache_valid:
            track.cache = None
            self._stats["cache_invalidations"] += 1
            if (tuple(cached.get("resolved_local_class_signature", ())) != signature or
                    appearance_similarity(cached.get("visual_features") or {}, candidate["features"]) < self.config.cache_appearance_threshold):
                # Compare with the verified appearance anchor as well as the
                # previous frame so slow drift cannot silently transfer a label.
                track.generation = uuid4().hex
                track.requested_keys.clear()
                track.requested_quality.clear()
                track.changed = True
        if cache_valid:
            self._stats["cache_reuses"] += 1
            track.identity = {"status": "confirmed_candidate", "object_class": cached["object_class"],
                              "source": "ai_track_cache", "label_verification": "PSEUDO_LABEL",
                              "request_id": cached["request_id"], "uncertainty": cached.get("uncertainty"),
                              "identity_authority":"ai", "decision_authority":"ai", "ai_adopted":True,
                              "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY, "is_ground_truth":False,
                              "local_disagreement":bool(signature and signature != (_key_name(cached["object_class"]),)),
                              "local_conflict":bool(signature and signature != (_key_name(cached["object_class"]),))}
        elif not verified:
            track.identity = {"status": "confirmed_candidate" if confidence is not None and confidence >= self.config.low_confidence and not conflict else "unknown",
                              "object_class": local_class if confidence is not None and confidence >= self.config.low_confidence and not conflict else None,
                              "source": "local", "label_verification": "UNVERIFIED_LOCAL", "identity_authority":"local",
                              "decision_authority":"local", "ai_adopted":False,
                              "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY}
            if new_local_evidence:
                track.identity.update(status="unknown", object_class=None, source="conflicting_visual_evidence",
                                      ai_candidate=prior_ai["object_class"], local_conflict=True,
                                      identity_authority="unresolved", decision_authority="unresolved")
            elif (self.config.image_scope == "full_frame" and prior_ai.get("status") in ("ambiguous","unknown") and
                    prior_ai.get("generation") == track.generation and
                    tuple(prior_ai.get("reviewed_local_class_signature",())) == signature and
                    appearance_similarity(prior_ai.get("visual_features") or {},candidate["features"]) >= self.config.cache_appearance_threshold):
                # An unchanged high-confidence local label cannot silently undo
                # an unresolved AI review on the following frame. New class or
                # appearance evidence remains eligible for normal re-evaluation.
                track.identity.update(status="unknown",object_class=None,source="ai_result",
                    ai_candidate=prior_ai.get("candidate_class"),ai_status=prior_ai.get("status"),
                    identity_authority="unresolved",decision_authority="unresolved",
                    inference_reason="unchanged_object_review_remains_unresolved")
        if track.kind != "object":
            track.identity.update(status="unknown", object_class=None, source="unlocalized_visual_change")
        relations = [{"hand": hand, "relation": "near_or_overlapping_region", "basis": "reliable_wrist_dynamic_roi",
                      "not_proof_of_holding": True} for hand in candidate["near_hands"]]
        track.relation = {"status": "candidate" if relations else "unknown", "evidence": relations,
                          "distance_does_not_refute_object_class": True}
        gain = (1. if conflict or track.changed else .8 if low else .65 if track.kind != "object" else .1)
        if track.kind == "phone_presence_check":
            gain = 1.
        factors = {"local_detection_confidence": confidence, "local_class": local_class,
                   "raw_local_class": raw_local_class, "taxonomy_version": self.config.taxonomy_version,
                   "detection_missing": not observations, "temporal_consistency": consistency,
                   "observations": len(track.history), "sustained_evidence": sustained,
                   "object_track_status": "CHANGED" if track.changed else "NEW" if len(track.history)==1 else "CONTINUOUS",
                   "track_appearance_similarity":candidate.get("appearance_similarity"),
                   "class_conflict": conflict, "local_class_conflict":local_conflict,
                   "new_local_evidence_since_ai":new_local_evidence,
                   "stable_local_disagreement_resolved_by_ai":cache_valid and bool(signature and signature != (_key_name(cached["object_class"]),)),
                   "pose_and_roi_reliability": bool(candidate["near_hands"]),
                   "current_image_quality": quality, "cached_verification_validity": cache_valid,
                   "expected_information_gain": gain, "memory_suggestions": len(memory_advice),
                   "phone_verification_required": track.kind == "phone_presence_check",
                   "hand_key_items_verification_required": "hand_key_items" in candidate.get("verification_tasks", ()),
                   "key_item_classes": list(self.config.hand_key_items),
                   "missing_key_classes": list(candidate.get("missing_key_classes", ())),
                   "local_phone_detected": self._phone_context.get("local_phone_detected"),
                   "local_inference_available": self._phone_context.get("local_inference_available", False),
                   "screen_roi_evidence": deepcopy(candidate.get("screen_evidence", []))}
        factors["head_context_evidence"] = deepcopy(candidate.get("head_context_evidence"))
        event_key = track.event_id if self.config.policy == "always_per_event" else "|".join(sorted(current_classes or {local_class or "undetected"}))
        key = f"{event_key}:q{min(3,int(quality['score']*4))}"
        if self.config.policy == "always_per_event":
            key = "event:"+str(track.event_id)
        elif track.kind == "phone_presence_check":
            event_key = "missing_phone:" + track.generation
            key = event_key + f":q{min(3,int(quality['score']*4))}"
        elif track.kind == "hand_key_items_check":
            event_key = "missing_key_items:" + track.generation
            key = event_key + f":q{min(3,int(quality['score']*4))}"
        previous_quality = track.requested_quality.get(event_key)
        duplicate = (previous_quality is not None and
                     (self.config.policy == "always_per_event" or quality["score"] <= previous_quality+.15))
        # A material quality improvement is new information even inside the
        # same coarse quality bucket. Give that review a distinct dedup key;
        # a running identical request is still merged by _enqueue().
        if previous_quality is not None and not duplicate:
            key += ":better:" + str(int(round(quality["score"]*10000)))
        urgent = conflict or track.changed
        reason = ("disabled" if not self.config.enabled else "local_only_policy" if self.config.policy == "local_only" else
                  "verified_memory" if verified else "valid_track_cache" if cache_valid and self.config.policy != "always_per_event" else
                  "duplicate_event_evidence" if duplicate else
                  "verify_each_event" if self.config.policy == "always_per_event" else
                  "class_conflict" if conflict else "important_object_change" if track.changed else
                  "phone_local_inference_unavailable_requires_review" if track.kind == "phone_presence_check" and sustained and self._phone_context.get("local_phone_detected") is None else
                  "phone_not_detected_requires_review" if track.kind == "phone_presence_check" and sustained else
                  "hand_key_items_not_reliably_detected_requires_review" if track.kind == "hand_key_items_check" and sustained else
                  "head_context_objects_require_review" if track.kind == "head_context_check" and sustained else
                  "persistent_unexplained_hand_region" if track.kind != "object" and sustained else
                  "sustained_low_confidence" if low and sustained else
                  "collecting_temporal_evidence" if low or track.kind != "object" else "local_evidence_sufficient")
        trigger = reason in ("verify_each_event", "class_conflict", "important_object_change", "persistent_unexplained_hand_region", "sustained_low_confidence", "phone_not_detected_requires_review", "phone_local_inference_unavailable_requires_review", "hand_key_items_not_reliably_detected_requires_review", "head_context_objects_require_review")
        if trigger and quality["score"] < self.config.min_image_quality:
            reason, trigger = "image_quality_insufficient", False
        if quality["score"] < self.config.min_image_quality:
            reason, trigger = "image_quality_insufficient", False
            track.cache = None
            track.identity.update(status="unknown", object_class=None, source="unreliable_current_image")
        track.last_decision = {"action": "verify" if trigger else "reuse" if reason in ("valid_track_cache", "verified_memory") else "local_or_unknown",
                               "reason": reason, "urgent": urgent, "evidence_key": key, "factors": factors}
        track.last_decision["evidence_identity"] = event_key
        return trigger, urgent, key, factors

    def _operational_identity(self, track):
        """Public adopted state, separate from the unchanged verification state.

        Current local candidates may be used provisionally while verification
        remains pending/unknown. This never updates a track cache, evidence,
        trigger threshold or training-label status.
        """
        evidence = deepcopy(track.identity)
        if self.config.operational_policy == "conservative":
            return evidence
        label = evidence.get("object_class")
        identified = evidence.get("status") == "confirmed_candidate" and isinstance(label,str) and bool(label.strip())
        authority = evidence.get("identity_authority",evidence.get("decision_authority"))
        human = (identified and evidence.get("source") == "verified_memory" and
                 evidence.get("generation") == track.generation)
        cache = track.cache or {}
        ai = (identified and (authority in ("ai","ai_preferred") or evidence.get("ai_adopted") is True) and
              cache.get("generation") == track.generation and
              self._canonical_class(cache.get("object_class")) == self._canonical_class(label))
        if track.visible and track.kind == "object" and (human or ai):
            return evidence
        current = track.history[-1] if track.history else {}
        candidates = []
        if track.visible and track.kind == "object" and _box({"bbox_xyxy":track.bbox}) is not None:
            for raw,score in current.get("classes",()):
                confidence = _finite(score)
                name = _public_text(raw,100).strip() if isinstance(raw,str) else ""
                canonical = self._canonical_class(name) if name else None
                if (confidence is not None and 0 <= confidence <= 1 and canonical and
                        _key_name(canonical) not in ("unknown","uncertain","unidentified","none","null")):
                    candidates.append((confidence,canonical,name))
        if not candidates:
            # Regions and missing detections cannot manufacture a local object
            # or keep an expired AI identity alive.
            return {**evidence,"status":"unknown","object_class":None,"ai_adopted":False,
                "identity_authority":"unresolved","decision_authority":"unresolved",
                "provisional":True,"is_ground_truth":False}
        confidence,canonical,raw = max(candidates,key=lambda item:(item[0],item[1],item[2]))
        return {"status":"confirmed_candidate","object_class":canonical,"raw_object_class":raw,
            "source":"local" if evidence.get("source") == "local" and track.last_ai is None else "local_fallback",
            "identity_authority":"local","decision_authority":"local","confidence":confidence,
            "confidence_source":"current_local_model","provisional":True,"ai_adopted":False,
            "label_verification":"UNVERIFIED_LOCAL","is_ground_truth":False,
            "generation":track.generation,"taxonomy_version":self.config.taxonomy_version,
            "local_disagreement":bool(evidence.get("local_disagreement") or evidence.get("local_conflict")),
            "verification_status":evidence.get("status","unknown"),
            "inference_reason":"current_local_candidate_while_verification_pending_or_unresolved"}

    def _public_track(self, track):
        identity = self._operational_identity(track)
        output = {"track_id": track.track_id, "generation": track.generation, "scene_id": track.scene_id,
                "session_id": track.session_id, "event_id": track.event_id, "scope": track.kind,
                "verification_tasks": list(track.verification_tasks),
                "region_scope":"full_frame" if track.kind == "phone_presence_check" and not track.region_hands else "reliable_hand_roi" if track.region_hands else None,
                "bbox_xyxy": list(track.bbox), "object_identity": identity,
                "object_class": identity.get("object_class"), "status": identity.get("status", "unknown"),
                "cache_used": identity.get("source") == "ai_track_cache", "hand_object_relation": deepcopy(track.relation),
                "decision": deepcopy(track.last_decision), "memory_record_id": track.memory_record_id,
                "local_track_features":deepcopy(track.features),
                "last_ai_result": deepcopy(track.last_ai),
                "ai_candidate_class": (track.last_ai or {}).get("candidate_class") or (track.last_ai or {}).get("object_class"),
                "ai_reason": (track.last_ai or {}).get("reason", ""),
                "cache_frame_id": (track.cache or {}).get("frame_id")}
        if self.config.operational_policy == "local_then_ai":
            output.update(operational_policy="local_then_ai",verification_identity=deepcopy(track.identity))
        return output

    def _scene_phone_summary(self):
        """Visible whole-scene evidence; never a claim about a missing wrist."""
        summary = {"scope":"full_frame", "region_scope":"full_frame", "basis":"scene_phone_check",
            "status":"unavailable", "phone_presence":"uncertain", "observed_objects":[],
            "reason":"no_current_scene_phone_check", "not_hand_localized":True,
            "not_hand_empty":True, "not_global_phone_absence":True, "is_ground_truth":False}
        track = next((track for track in self._tracks.values() if track.visible and
                      track.kind == "phone_presence_check" and not track.region_hands), None)
        if track is None:
            return summary
        ai, decision = track.last_ai or {}, track.last_decision or {}
        summary.update(track_id=track.track_id, generation=track.generation,
            source_frame_id=ai.get("frame_id"), source_request_id=ai.get("request_id"),
            observed_objects=deepcopy(ai.get("observed_objects") or []), ai_status=ai.get("status"))
        pending = next((request for request in [*self._futures.values(), *self._pending]
                        if self._contains_track(request, track)), None) or track.best
        if pending:
            summary.update(status="pending", reason="scene_phone_review_pending",
                pending_source_frame_id=pending.get("frame_id"))
        elif decision.get("reason") == "image_quality_insufficient":
            summary.update(reason="image_quality_insufficient")
        elif decision.get("action") == "unknown":
            summary.update(reason=decision.get("reason", "scene_phone_review_unavailable"))
        elif ai.get("status") in ("error", "unavailable"):
            summary.update(reason=ai.get("error_code") or "ai_unavailable")
        elif ai.get("status") == "confirmed_candidate" and ai.get("phone_presence") == "present":
            summary.update(status="verified_candidate", phone_presence="present", reason="ai_phone_visible_in_source_scene")
        elif ai:
            summary.update(status="ai_uncertain", reason="no_phone_identity_confirmed_in_source_scene")
        else:
            summary.update(status="pending", reason="collecting_scene_phone_evidence")
        return summary

    def _phone_summary(self):
        local = self._phone_context.get("local_phone_detected")
        base = {"local_phone_detected": local, "phone_presence": "uncertain", "candidate_class": None,
                "raw_local_phone_candidate_detected":self._phone_context.get("raw_local_phone_candidate_detected"),
                "local_phone_confidence_threshold":self._phone_context.get("local_phone_confidence_threshold",self.config.low_confidence),
                "observed_objects": [], "checks": [], "scope": "current_reliable_hand_regions",
                "local_inference_available": self._phone_context.get("local_inference_available", False),
                "local_roi_inference_available": self._phone_context.get("local_roi_inference_available", False),
                "local_roi_inference_unavailable_count": self._phone_context.get("local_roi_inference_unavailable_count", 0),
                "not_global_phone_absence": True, "is_ground_truth": False}
        if not self.config.phone_absence_check:
            return {**base, "status": "disabled", "reason": "phone_absence_check_disabled"}
        if not self.config.enabled or self.config.policy == "local_only":
            return {**base, "status": "disabled", "reason": "ai_verification_disabled"}
        if self.config.image_scope == "full_frame":
            base["scene_check"] = self._scene_phone_summary()
        # A raw YOLO phone candidate is not stronger than a valid current AI
        # correction of that same tracked object. Keep both pieces of evidence;
        # never turn rejection of one phone label into proof of an empty hand.
        regions = self._phone_context.get("current_region_boxes", [])
        def relevant(box):
            return self.config.image_scope != "full_frame" or any(
                self._inside_region({"source_bbox_xyxy":box}, region) for region in regions)
        reviewed = [track for track in self._tracks.values() if self.config.image_scope == "full_frame" and track.visible and track.kind == "object" and
                    relevant(track.bbox) and track.identity.get("source") in ("ai_result", "ai_track_cache", "verified_memory")]
        confirmed_phone = [track for track in reviewed if track.identity.get("status") == "confirmed_candidate" and
                           _is_phone({"object_class":track.identity.get("object_class")})]
        if confirmed_phone:
            track = confirmed_phone[0]
            return {**base, "status":"verified_candidate", "phone_presence":"present",
                    "source":track.identity.get("source"), "source_request_id":track.identity.get("request_id"),
                    "reason":"current_spatially_matched_phone_identity", "candidate_class":track.identity.get("object_class")}
        local_candidates = [item for item in self._phone_context.get("local_phone_candidates", []) if
                            float(item["confidence"]) >= base["local_phone_confidence_threshold"] and relevant(_box(item))]
        rejected = []
        for item in local_candidates:
            matches = [track for track in reviewed if box_iou(track.bbox, _box(item)) >= .65]
            if matches:
                rejected.append(item)
        if local is True and len(rejected) < len(local_candidates):
            return {**base, "status": "local_detected", "reason": "phone_returned_by_current_local_model",
                    "phone_presence": "present", "source": "local_unverified"}
        if rejected:
            base.update(local_phone_overridden_by_review=True,
                        local_phone_correction_reason="current_ai_or_user_identity_not_confirmed_as_phone")
        if not self._phone_context.get("region_count"):
            if self.config.image_scope == "full_frame" and not self._phone_context.get("global_local_phone_detected"):
                return {**base, **base["scene_check"]}
            return {**base, "status": "unavailable", "reason": "no_current_reliable_hand_roi"}
        for track in self._tracks.values():
            if not track.visible or track.kind != "phone_presence_check" or not track.region_hands:
                continue
            ai, decision = track.last_ai or {}, track.last_decision or {}
            check = {"track_id": track.track_id, "generation": track.generation,
                     "hands": list(track.region_hands), "source_frame_id": ai.get("frame_id"),
                     "source_request_id": ai.get("request_id"), "phone_presence": ai.get("phone_presence", "uncertain"),
                     "candidate_class": ai.get("candidate_class") or ai.get("object_class"),
                     "observed_objects": deepcopy(ai.get("observed_objects") or []), "ai_status": ai.get("status"),
                     "ai_reason": ai.get("reason", ""), "reason": decision.get("reason", "")}
            reason = decision.get("reason", "")
            matching = lambda request: self._contains_track(request, track)
            in_flight = next((request for request in self._futures.values() if matching(request)), None)
            queued = next((request for request in self._pending if matching(request)), None)
            selecting = track.best if isinstance(track.best, dict) and matching(track.best) else None
            pending = in_flight or queued or selecting
            if reason == "image_quality_insufficient":
                check.update(status="unavailable", reason=reason, phone_presence="uncertain")
            elif decision.get("action") == "unknown" and reason in (
                    "hourly_call_limit", "daily_call_limit", "hourly_cost_limit", "daily_cost_limit",
                    "budget_ledger_unavailable", "request_cost_upper_bound_unavailable", "request_queue_full"):
                check.update(status="unavailable", phone_presence="uncertain")
            elif pending is not None:
                # The earlier candidate remains visible as historical evidence,
                # but it must not hide a newly queued/running verification.
                check.update(status="pending", phone_presence="uncertain",
                    reason="ai_request_in_flight" if in_flight else "ai_request_queued" if queued else "bounded_best_frame_window",
                    pending_request_id=pending.get("request_id"), pending_source_frame_id=pending.get("frame_id"),
                    previous_ai_evidence_retained=bool(ai))
            elif ai.get("status") in ("error", "unavailable"):
                check.update(status="unavailable", reason=ai.get("error_code") or "ai_unavailable", phone_presence="uncertain")
            elif ai.get("status") == "confirmed_candidate" and ai.get("phone_presence") in ("present", "not_visible"):
                check.update(status="verified_candidate", reason="ai_phone_presence_evidence")
            elif ai:
                check.update(status="ai_uncertain", reason="ai_could_not_resolve_phone_presence", phone_presence="uncertain")
            else:
                check.update(status="pending", phone_presence="uncertain")
            base["checks"].append(check)
            base["observed_objects"].extend(check["observed_objects"])
        checks = base["checks"]
        if len(checks) == 1:
            base.update(candidate_class=checks[0]["candidate_class"], source_frame_id=checks[0]["source_frame_id"])
        if any(c["status"] == "verified_candidate" and c["phone_presence"] == "present" for c in checks):
            return {**base, "status": "verified_candidate", "phone_presence": "present", "reason": "ai_phone_candidate_in_checked_region"}
        if checks and all(c["status"] == "verified_candidate" and c["phone_presence"] == "not_visible" for c in checks):
            return {**base, "status": "verified_candidate", "phone_presence": "not_visible", "reason": "ai_no_phone_visible_in_checked_regions"}
        status = ("pending" if any(c["status"] == "pending" for c in checks) else
                  "unavailable" if not checks or any(c["status"] == "unavailable" for c in checks) else "ai_uncertain")
        reason = next((c["reason"] for c in checks if c["status"] == status), "no_current_phone_check_candidate")
        return {**base, "status": status, "reason": reason}

    def _key_summary(self):
        context = self._key_context
        base = {"configured_classes":list(self.config.hand_key_items), "local_key_items":deepcopy(context.get("local_key_items", [])),
                "missing_hands":list(context.get("missing_hands", [])), "observed_objects":[], "checks":[],
                "mode":"ANY_MISSING", "missing_key_classes":deepcopy(context.get("missing_key_classes", {})),
                "scope":"current_reliable_hand_regions", "not_global_key_item_absence":True,
                "local_inference_available":self._phone_context.get("local_inference_available", False), "is_ground_truth":False}
        if not self.config.hand_key_items_check:
            return {**base, "status":"disabled", "reason":"hand_key_items_check_disabled"}
        if not self.config.enabled or self.config.policy == "local_only":
            return {**base, "status":"disabled", "reason":"ai_verification_disabled"}
        if not context.get("region_count"):
            return {**base, "status":"unavailable", "reason":"no_current_reliable_hand_roi"}
        if not base["missing_hands"]:
            return {**base, "status":"local_detected", "reason":"reliable_local_key_item_in_each_checked_region"}
        wanted = {_key_family(name) for name in self.config.hand_key_items}
        for track in self._tracks.values():
            if not track.visible or "hand_key_items" not in track.verification_tasks:
                continue
            ai, decision = track.last_ai or {}, track.last_decision or {}
            observations = deepcopy(ai.get("observed_objects") or [])
            key_objects = [item for item in observations if _key_family(item.get("object_class")) in wanted and
                item.get("visibility") == "visible" and item.get("bbox_xyxy") is not None and
                _finite(item.get("uncertainty"), 1.) <= .3]
            check = {"track_id":track.track_id, "generation":track.generation, "hands":list(track.region_hands),
                "verification_tasks":list(track.verification_tasks), "source_frame_id":ai.get("frame_id"),
                "missing_key_classes":list(track.missing_key_classes),
                "source_request_id":ai.get("request_id"), "candidate_class":ai.get("candidate_class") or ai.get("object_class"),
                "observed_objects":observations, "key_item_candidates":key_objects, "ai_status":ai.get("status"),
                "ai_reason":ai.get("reason", ""), "reason":decision.get("reason", "")}
            reason = decision.get("reason", "")
            matching = lambda request: self._contains_track(request, track)
            running = next((request for request in self._futures.values() if matching(request)), None)
            queued = next((request for request in self._pending if matching(request)), None)
            selecting = track.best if isinstance(track.best, dict) and matching(track.best) else None
            pending = running or queued or selecting
            if reason == "image_quality_insufficient":
                check.update(status="unavailable")
            elif decision.get("action") == "unknown" and reason in (
                    "hourly_call_limit", "daily_call_limit", "hourly_cost_limit", "daily_cost_limit",
                    "budget_ledger_unavailable", "request_cost_upper_bound_unavailable", "request_queue_full"):
                check.update(status="unavailable")
            elif pending is not None:
                check.update(status="pending", reason="ai_request_in_flight" if running else "ai_request_queued" if queued else "bounded_best_frame_window",
                    pending_request_id=pending.get("request_id"), pending_source_frame_id=pending.get("frame_id"),
                    previous_ai_evidence_retained=bool(ai))
            elif ai.get("status") in ("error", "unavailable"):
                check.update(status="unavailable", reason=ai.get("error_code") or "ai_unavailable")
            elif ai.get("status") == "confirmed_candidate" and key_objects:
                check.update(status="candidate_items_observed", reason="ai_key_item_candidates_in_checked_region")
            elif ai:
                check.update(status="ai_uncertain", reason="no_key_item_confirmed_by_ai")
            else:
                check.update(status="pending")
            base["checks"].append(check)
            base["observed_objects"].extend(observations)
        checks = base["checks"]
        status = ("pending" if any(c["status"] == "pending" for c in checks) else
                  "unavailable" if not checks or any(c["status"] == "unavailable" for c in checks) else
                  "candidate_items_observed" if all(c["status"] == "candidate_items_observed" for c in checks) else "ai_uncertain")
        reason = next((c["reason"] for c in checks if c["status"] == status), "no_current_key_items_check")
        return {**base, "status":status, "reason":reason}

    def _request(self, track, candidate, frame, meta, now, key, factors):
        self._request_sequence += 1
        pixels, bounds, target = self._context(frame, candidate)
        quality = self._quality(frame, candidate)
        sample = {"image": pixels, "image_crop_bbox_xyxy": bounds, "image_scope": self.config.image_scope,
                  "target_bbox_xyxy": list(candidate["bbox"]), "target_bbox_in_image_xyxy": target,
                  "source_image_size": [int(frame.shape[1]), int(frame.shape[0])], "scope": track.kind,
                  "request_id": uuid4().hex, "track_id": track.track_id, "generation": track.generation,
                  "session_id": track.session_id, "scene_id": track.scene_id, "frame_id": meta.get("frame_id"),
                  "sample_id": meta.get("sample_id"), "event_id": track.event_id,
                  "timestamp_utc": meta.get("timestamp_utc"), "local_evidence": deepcopy(candidate["observations"]),
                  "source_frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest(),
                  "original_yolo_model": candidate.get("full_frame_model_name"),
                  "local_model_names": sorted({d["model_name"] for d in candidate["observations"] if isinstance(d.get("model_name"), str)}),
                  "visual_features": deepcopy(candidate["features"]), "image_quality": quality,
                  "hand_object_relation": deepcopy(track.relation), "decision_factors": deepcopy(factors),
                  "evidence_key": key, "selected_monotonic": now}
        sample["request_sequence"] = self._request_sequence
        sample["priority"] = candidate.get("priority", 40 if track.changed else 20)
        sample["verification_tasks"] = list(candidate.get("verification_tasks", ()))
        sample["region_scope"] = candidate.get("region_scope", "reliable_hand_roi" if candidate.get("near_hands") else None)
        sample["region_basis"] = candidate.get("region_basis")
        sample["attention_regions"] = deepcopy(candidate.get("attention_regions", []))
        sample["key_item_classes"] = list(candidate.get("key_item_classes", self.config.hand_key_items))
        sample["missing_key_classes"] = list(candidate.get("missing_key_classes", ()))
        sample["missing_key_classes_by_hand"] = deepcopy(candidate.get("missing_key_classes_by_hand", {}))
        sample["evidence_identity"] = track.last_decision.get("evidence_identity", key)
        return sample

    @staticmethod
    def _targets(request):
        return request.get("targets") or [request]

    @classmethod
    def _contains_track(cls, request, track):
        return any(target.get("track_id") == track.track_id and target.get("generation") == track.generation and
                   target.get("session_id") == track.session_id and target.get("scene_id") == track.scene_id
                   for target in cls._targets(request))

    @staticmethod
    def _frame_identity(request):
        return (*tuple(request.get(key) for key in ("session_id", "scene_id", "frame_id", "sample_id", "source_frame_sha256")),
                tuple(request.get("source_image_size") or ()))

    @staticmethod
    def _target_metadata(request):
        return {key: deepcopy(value) for key, value in request.items() if key not in ("image", "targets")}

    def _batch(self, request, targets):
        """One immutable source image and one billing identity, many triggers."""
        root_id = request["request_id"]
        cleaned = [self._target_metadata(target) for target in targets]
        for target in cleaned:
            if self._frame_identity(target) != self._frame_identity(request):
                raise ValueError("Cannot merge triggers from different source frames")
            target["request_id"] = root_id
        batch = {**cleaned[0], "image": request["image"], "request_id": root_id, "targets": cleaned,
                 "priority": max(target.get("priority", 0) for target in cleaned)}
        batch["verification_tasks"] = sorted({task for target in cleaned for task in target.get("verification_tasks", [])})
        return batch

    def _enqueue_full_frame(self, track, request):
        completed = next((prior for prior in reversed(self._scene_responses)
                          if prior["identity"] == self._frame_identity(request)), None)
        if completed is not None:
            # A repeated trigger on these exact original pixels adds no image
            # evidence. Re-project the original scene, without a second bill.
            reuse = {**request, "request_id":completed["request_id"]}
            target, evidence = self._target_results(reuse, completed["result"])[0]
            if self._valid_target(target) is not None:
                evidence["source_scene_annotation_reused"] = True
                self._apply_result(track, target, evidence)
                track.requested_keys.add(request["evidence_key"])
                track.requested_quality[request["evidence_identity"]] = request["image_quality"]["score"]
                track.last_decision.update(action="scene_annotation_reused", request_id=completed["request_id"])
                self._stats["exact_source_scene_reuses"] += 1
            return
        # In-flight de-duplication covers every target, not just the first one.
        if any(target["evidence_key"] == request["evidence_key"] and self._contains_track(target, track)
               for batch in self._futures.values() for target in self._targets(batch)):
            return
        running = next(((future, batch) for future, batch in self._futures.items()
                        if self._frame_identity(batch) == self._frame_identity(request)), None)
        if running is not None:
            # The worker keeps its original immutable request. The poll-side
            # application list may add a trigger only for the exact same pixels.
            future, batch = running
            self._futures[future] = self._batch(batch, [*self._targets(batch), request])
            track.requested_keys.add(request["evidence_key"])
            track.requested_quality[request["evidence_identity"]] = request["image_quality"]["score"]
            track.last_decision.update(action="pending", request_id=batch["request_id"])
            self._stats["same_frame_triggers_coalesced"] += 1
            return
        revised = deque()
        for batch in self._pending:
            targets = self._targets(batch)
            prior = [target for target in targets if target["track_id"] == track.track_id]
            same = next((target for target in prior if target["generation"] == track.generation and
                         target["evidence_key"] == request["evidence_key"]), None)
            if same and same["image_quality"]["score"] >= request["image_quality"]["score"]:
                return
            retained = [target for target in targets if target["track_id"] != track.track_id]
            self._stats["pending_requests_merged"] += len(prior)
            if retained:
                revised.append(self._batch(batch, retained))
        self._pending = revised
        same_frame = next((batch for batch in self._pending if self._frame_identity(batch) == self._frame_identity(request)), None)
        if same_frame is not None:
            self._pending = deque(batch for batch in self._pending if batch is not same_frame)
            self._pending.append(self._batch(same_frame, [*self._targets(same_frame), request]))
            self._stats["same_frame_triggers_coalesced"] += 1
        else:
            if len(self._pending) >= self.config.max_pending:
                removable = next((batch for batch in reversed(self._pending)
                                  if batch.get("priority", 0) < request.get("priority", 0)), None)
                if removable is not None:
                    self._pending = deque(batch for batch in self._pending if batch is not removable)
                    for target in self._targets(removable):
                        old = self._tracks.get(target["track_id"])
                        if old:
                            old.requested_keys.discard(target["evidence_key"])
                            old.requested_quality.pop(target["evidence_identity"], None)
                    self._stats["higher_priority_preemptions"] += 1
            if len(self._pending) >= self.config.max_pending:
                self._stats["queue_rejections"] += 1
                track.last_decision.update(action="unknown", reason="request_queue_full")
                track.identity.update(status="unknown", object_class=None)
                return
            self._pending.append(self._batch(request, [request]))
        track.requested_keys.add(request["evidence_key"])
        track.requested_quality[request["evidence_identity"]] = request["image_quality"]["score"]
        self._pending = deque(sorted(self._pending, key=lambda batch: batch.get("priority", 0), reverse=True))
        self._stats["requests_queued"] += 1

    def _enqueue(self, track, request, now):
        if request.get("image_scope") == "full_frame":
            self._enqueue_full_frame(track, request)
            return
        pending_same = [r for r in self._pending if r["track_id"] == track.track_id]
        if pending_same:
            same = next((r for r in pending_same if r["generation"] == track.generation and r["evidence_key"] == request["evidence_key"]), None)
            if same and same["image_quality"]["score"] >= request["image_quality"]["score"]:
                return
            # Merge queued work for a continuous object to the latest important
            # evidence/best frame. Already-running requests remain linked to
            # their original frame; a genuinely new contradiction can queue.
            self._pending = deque(r for r in self._pending if r["track_id"] != track.track_id)
            self._stats["pending_requests_merged"] += len(pending_same)
        if any(r["track_id"] == track.track_id and r["generation"] == track.generation and r["evidence_key"] == request["evidence_key"] for r in self._futures.values()):
            return
        if len(self._pending) >= self.config.max_pending:
            removable = next((r for r in reversed(self._pending) if r.get("priority", 0) < request.get("priority", 0)), None)
            if removable is not None:
                self._pending.remove(removable)
                old = self._tracks.get(removable["track_id"])
                if old:
                    old.requested_keys.discard(removable["evidence_key"])
                    old.requested_quality.pop(removable["evidence_identity"], None)
                self._stats["higher_priority_preemptions"] += 1
        if len(self._pending) >= self.config.max_pending:
            self._stats["queue_rejections"] += 1
            track.last_decision.update(action="unknown", reason="request_queue_full")
            track.identity.update(status="unknown", object_class=None)
            return
        track.requested_keys.add(request["evidence_key"])
        track.requested_quality[request["evidence_identity"]] = request["image_quality"]["score"]
        self._pending.append(request)
        self._pending = deque(sorted(self._pending, key=lambda r: r.get("priority", 0), reverse=True))
        self._stats["requests_queued"] += 1

    def _invoke(self, request):
        start = time.perf_counter()
        result = None
        try:
            if self.provider is None:
                result = {"status": "unavailable", "error_code": "provider_not_configured"}
            else:
                result = self.provider.verify(request)
            if not isinstance(result, dict):
                raise ValueError("Invalid result type")
            # Whitelist result fields. Never serialize arbitrary provider bytes,
            # image URLs, request payloads, key-bearing exceptions or text dumps.
            status = result.get("status")
            if status not in ("confirmed_candidate", "ambiguous", "unknown", "error", "unavailable"):
                raise ValueError("Invalid result status")
            label = result.get("object_class")
            regional = request.get("scope") == "phone_presence_check"
            context_region = request.get("scope") in ("head_context_check", "hand_key_items_check", "unexplained_hand_region")
            presence = result.get("phone_presence", "uncertain")
            if presence == "not_checked":
                presence = "uncertain"
            if presence not in ("present", "not_visible", "uncertain"):
                raise ValueError("Invalid phone presence evidence")
            objects = _observed_objects(result, request)
            clear_objects = any(o.get("object_class") and o["visibility"] == "visible" and o.get("bbox_xyxy") is not None and o["uncertainty"] <= .3 for o in objects)
            whole_scene = request.get("image_scope") == "full_frame"
            if status == "confirmed_candidate" and (not isinstance(label, str) or not label.strip() or len(label) > 100) and not (label is None and ((whole_scene and (clear_objects or presence == "not_visible")) or (regional and presence in ("present", "not_visible")) or (context_region and clear_objects))):
                raise ValueError("A confirmed candidate requires a class")
            candidate_class = _public_text(result.get("candidate_class"), 100).strip() or _public_text(label, 100).strip() or None
            uncertainty = _finite(result.get("uncertainty"))
            if uncertainty is not None and not 0 <= uncertainty <= 1:
                raise ValueError("Invalid uncertainty")
            if status == "confirmed_candidate" and (uncertainty is None or uncertainty > .3):
                status, label = "ambiguous", None
            phone_objects = [o for o in objects if _is_phone(o) and o.get("visibility") == "visible" and
                             o.get("bbox_xyxy") is not None and o["uncertainty"] <= .3]
            if (regional or whole_scene) and ((presence == "present" and not phone_objects) or (presence == "not_visible" and phone_objects)):
                presence = "uncertain"
                if status == "confirmed_candidate":
                    status = "ambiguous"
            usage = result.get("usage") or {}
            safe_usage = {k: int(v) for k, v in usage.items() if k in ("input_tokens", "output_tokens", "total_tokens") and isinstance(v, int) and not isinstance(v, bool) and v >= 0}
            for detail_key, token_key in (("input_tokens_details", "cached_tokens"), ("output_tokens_details", "reasoning_tokens")):
                detail = usage.get(detail_key)
                if isinstance(detail, dict) and isinstance(detail.get(token_key), int) and not isinstance(detail[token_key], bool) and detail[token_key] >= 0:
                    safe_usage[detail_key] = {token_key: detail[token_key]}
            input_details = usage.get("input_tokens_details") or {}
            written = input_details.get("cache_write_tokens", 0) if isinstance(input_details, dict) else None
            valid_written = (isinstance(written, int) and not isinstance(written, bool) and
                             0 <= written <= safe_usage.get("input_tokens", -1))
            if valid_written and "cache_write_tokens" in input_details:
                safe_usage.setdefault("input_tokens_details", {})["cache_write_tokens"] = written
            cost = _finite(result.get("estimated_cost_usd"))
            if cost is None and valid_written and self.config.input_cost_per_million is not None and self.config.output_cost_per_million is not None and all(k in safe_usage for k in ("input_tokens", "output_tokens")):
                # Match saved-source accounting: do not assume cache-read
                # discounts; known Sol/Terra cache writes add a 25% premium.
                configured_model = getattr(self.provider, "model", None) or result.get("model")
                premium = .25 if configured_model in ("gpt-6.1-terra", "gpt-6.2-sol") else 0.
                cost = ((safe_usage["input_tokens"]+written*premium)*self.config.input_cost_per_million +
                        safe_usage["output_tokens"]*self.config.output_cost_per_million)/1e6
            clean = {"status": status, "object_class": label.strip() if status == "confirmed_candidate" and isinstance(label, str) else None,
                     "candidate_class": candidate_class, "phone_presence": presence, "observed_objects": objects,
                     "reason": _public_text(result.get("reason")),
                     "uncertainty": uncertainty, "usage": safe_usage,
                     "estimated_cost_usd": cost if cost is not None and cost >= 0 else None,
                     "model": str(result.get("model", getattr(self.provider, "model", "unknown")))[:100],
                     "prompt_version": str(result.get("prompt_version", getattr(self.provider, "prompt_version", "unknown")))[:100],
                     "identity_resolution_policy": IDENTITY_RESOLUTION_POLICY,
                     "label_verification": "PSEUDO_LABEL", "is_ground_truth": False,
                     "error_code": str(result.get("error_code", ""))[:80] if status in ("error", "unavailable") else ""}
            if valid_per_object_annotations(result):
                clean.update(annotation_transport_status="valid",response_status="completed",schema_validated=True,
                    annotation_contract_version=ANNOTATION_CONTRACT_VERSION)
            if result.get("raw_observation_contract") is not None or result.get("context_selection_version") is not None:
                if __package__:
                    from .verification_provider import audit_raw_observed_objects, RAW_OBSERVATION_CONTRACT, CONTEXT_SELECTION_VERSION
                else:
                    from verification_provider import audit_raw_observed_objects, RAW_OBSERVATION_CONTRACT, CONTEXT_SELECTION_VERSION
                if result.get("context_selection_version") == CONTEXT_SELECTION_VERSION:
                    clean["context_selection_version"] = CONTEXT_SELECTION_VERSION
                if result.get("raw_observation_contract") == RAW_OBSERVATION_CONTRACT:
                    try:
                        size = result.get("raw_observed_image_size")
                        height,width = request["image"].shape[:2]
                        scale = min(1.,512/max(width,height))
                        expected = [max(8,round(width*scale)),max(8,round(height*scale))]
                        if size != expected or result.get("raw_observed_coordinate_space") != "api_reference_image_pixels":
                            raise ValueError("Raw audit reference does not match request image")
                        raw = audit_raw_observed_objects(result.get("raw_observed_objects"),size)
                        clean.update(raw_observed_objects=raw, raw_observation_contract=RAW_OBSERVATION_CONTRACT,
                            raw_observed_coordinate_space="api_reference_image_pixels",raw_observed_image_size=list(size))
                    except (ValueError,TypeError):
                        clean["raw_observation_audit_status"] = "rejected_invalid_audit"
            views = _safe_input_views(result, request)
            if views:
                clean["image_views"] = views
                clean["input_view_configuration"] = {"context_crops_enabled":getattr(self.provider,"context_crops",False) is True,
                    "max_context_crops":getattr(self.provider,"max_context_crops",0),
                    "context_crop_padding":getattr(self.provider,"context_crop_padding",0.),
                    "max_input_views":getattr(self.provider,"max_input_views",1),
                    "actual_input_views":len(views), "synthetic_upscaling":False,
                    "version":"same_frame_context_views_v1", "views":deepcopy(views)}
                if clean.get("context_selection_version"):
                    clean["input_view_configuration"]["context_selection_version"] = clean["context_selection_version"]
                view_policy=getattr(self.provider,"context_view_policy","targeted")
                if view_policy in ("targeted","target_and_scene"):
                    clean["input_view_configuration"]["context_view_policy"]=view_policy
                detail=next((view for view in views if view.get("scene_grid_version")=="normalized_2x2_overlap_v1"),None)
                if detail is not None and view_policy=="target_and_scene":
                    clean["input_view_configuration"].update(scene_grid_version=detail["scene_grid_version"],
                        scene_tile_id=detail["scene_tile_id"],scene_sequence=detail["scene_sequence"],
                        scene_source_bbox_xyxy=list(detail["source_bbox_xyxy"]),
                        scene_normalized_source_bbox_xyxy=list(detail["normalized_source_bbox_xyxy"]))
        except Exception:
            clean = {"status": "error", "object_class": None, "uncertainty": None, "usage": {},
                     "estimated_cost_usd": None, "error_code": "provider_or_result_error",
                     "label_verification": "PSEUDO_LABEL", "is_ground_truth": False}
        clean["latency_ms"] = round((time.perf_counter()-start)*1000., 3)
        clean["identity_resolution_policy"] = IDENTITY_RESOLUTION_POLICY
        clean["is_mock"] = getattr(self.provider, "is_mock", False) is True
        attempted = result.get("network_request_attempted") if isinstance(result, dict) else None
        clean["network_request_attempted"] = False if clean["is_mock"] else attempted if isinstance(attempted, bool) else None
        # Configuration is taken from our provider, never an arbitrary vendor
        # payload. Keep reasoning/output bounds alongside measured usage.
        provider_config = {}
        effort = getattr(self.provider, "reasoning_effort", None)
        if effort in ("none", "low", "medium", "high", "xhigh", "max"):
            provider_config["reasoning_effort"] = effort
        for field in ("max_output_tokens", "max_input_tokens"):
            value = getattr(self.provider, field, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                provider_config[field] = value
        for field in ("context_crops","max_context_crops","context_crop_padding","max_input_views"):
            value = getattr(self.provider,field,None)
            valid = isinstance(value,bool) if field == "context_crops" else _finite(value) is not None and value >= 0
            if valid:
                provider_config[field] = value
        reservation = _finite(getattr(self.provider, "required_reservation_usd", None))
        if reservation is not None and reservation >= 0:
            provider_config["required_reservation_usd"] = reservation
        if provider_config:
            style = getattr(self.provider, "response_style", None)
            if style in ("standard", "concise", "compact"):
                provider_config["response_style"] = style
            view_policy=getattr(self.provider,"context_view_policy",None)
            if view_policy in ("targeted","target_and_scene"):
                provider_config["context_view_policy"]=view_policy
            clean["provider_config"] = provider_config
        # Transport phases are diagnostic only: never use timing to establish
        # object identity, confidence, budget settlement or scene continuity.
        if isinstance(result, dict):
            wire = result.get("wire_version")
            if wire in ("object_identity_compact_keys_v1", "object_identity_verbose_keys_v1"):
                clean["wire_version"] = wire
            timing = result.get("timing_ms")
            if result.get("timing_contract") == "client_side_phases_v1" and isinstance(timing, dict):
                safe_timing = {name: _finite(timing.get(name)) for name in ("preparation", "transport", "validation", "total")}
                if all(value is not None and 0 <= value <= 3600000 for value in safe_timing.values()):
                    clean.update(timing_contract="client_side_phases_v1", timing_ms=safe_timing)
        if self.memory is not None and request.get("image_scope") == "full_frame":
            # One paid scene result may produce several independent, spatially
            # matched pseudo-label records. Never clone a root scalar class.
            records = {}
            for target, evidence in self._target_results(request, clean):
                record = self._target_metadata(target)
                record.update(ai_result=evidence, ai_object_class=evidence.get("object_class"), label_source="AI",
                    taxonomy_version=self.config.taxonomy_version,
                    verification_status="PSEUDO_LABEL", model_version=clean.get("model"),
                    inference_reason="full_frame_spatially_matched_verification")
                try:
                    records[target["track_id"]] = self.memory.add_candidate(record)
                except Exception:
                    clean["memory_persistence_failed"] = True
            clean["target_memory_record_ids"] = records
        elif self.memory is not None:
            # Metadata persistence belongs to this bounded worker, never the
            # Camera frame/poll thread. No image arrays or encoded pixels enter
            # RecognitionMemory. Even a delayed/stale result retains its own
            # original frame/track provenance as an unverified candidate.
            record = {k: deepcopy(request.get(k)) for k in ("track_id", "generation", "session_id", "scene_id", "frame_id", "sample_id", "event_id", "timestamp_utc", "scope", "target_bbox_xyxy", "local_evidence", "visual_features", "hand_object_relation", "source_frame_sha256", "original_yolo_model", "local_model_names", "verification_tasks", "key_item_classes", "missing_key_classes", "missing_key_classes_by_hand")}
            record.update(ai_result=deepcopy(clean), ai_object_class=clean.get("object_class"), label_source="AI",
                          taxonomy_version=self.config.taxonomy_version,
                          verification_status="PSEUDO_LABEL", model_version=clean.get("model"), inference_reason="adaptive_visual_verification")
            try:
                clean["memory_record_id"] = self.memory.add_candidate(record)
            except Exception:
                clean["memory_persistence_failed"] = True
        return clean

    @staticmethod
    def _inside_region(item, region):
        box = item.get("source_bbox_xyxy")
        if box is None:
            return False
        cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
        intersection = max(0., min(box[2], region[2])-max(box[0], region[0])) * max(0., min(box[3], region[3])-max(box[1], region[1]))
        return (region[0] <= cx <= region[2] and region[1] <= cy <= region[3] and
                intersection / ((box[2]-box[0])*(box[3]-box[1])) >= .5)

    def _target_results(self, request, result):
        """Project a scene annotation to each original target by geometry.

        Object matches are class-agnostic, conservative and one-to-one. Regional
        observations are restricted to the original region, not the whole scene.
        The global scalar class is deliberately never an object-track fallback.
        """
        targets = self._targets(request)
        objects = result.get("observed_objects") or []
        independent_annotations = valid_per_object_annotations(result)
        pairs, ambiguous_targets = [], set()
        for ti, target in enumerate(targets):
            if target.get("scope") != "object":
                continue
            choices = sorted(((box_iou(target["target_bbox_xyxy"], item["source_bbox_xyxy"]), oi)
                              for oi, item in enumerate(objects) if item.get("source_bbox_xyxy") is not None), reverse=True)
            choices = [(score, oi) for score, oi in choices if score >= .2]
            if (len(choices) > 1 and choices[0][0]-choices[1][0] < .1 and
                    objects[choices[0][1]].get("object_class") != objects[choices[1][1]].get("object_class")):
                ambiguous_targets.add(ti)
            pairs.extend((score, ti, oi) for score, oi in choices)
        # Do not transfer one broad AI box to either of two similarly plausible
        # local objects. Their independent scene annotation still stays visible.
        for oi in range(len(objects)):
            contenders = sorted((score, ti) for score, ti, index in pairs if index == oi)
            if len(contenders) > 1 and contenders[-1][0]-contenders[-2][0] < .1:
                ambiguous_targets.update((contenders[-1][1], contenders[-2][1]))
        matched, used = {}, set()
        for score, ti, oi in sorted(pairs, reverse=True):
            if ti not in ambiguous_targets and ti not in matched and oi not in used:
                matched[ti] = oi
                used.add(oi)
        output = []
        for ti, target in enumerate(targets):
            scoped = deepcopy(result)
            # Costs and usage belong to the one scene request, not N targets.
            for field in ("usage", "estimated_cost_usd", "target_memory_record_ids"):
                scoped.pop(field, None)
            scoped.update(object_class=None, candidate_class=None, observed_objects=[],
                usage_accounted_to_request_id=request["request_id"], image_scope="full_frame",
                target_bbox_xyxy=list(target["target_bbox_xyxy"]), not_ground_truth=True,
                region_scope=target.get("region_scope"),region_basis=target.get("region_basis"),
                scene_summary_status=result.get("status"),
                annotation_evaluation=ANNOTATION_CONTRACT_VERSION if independent_annotations else "legacy_scene_status_gate")
            if target.get("scope") == "object":
                index = matched.get(ti)
                item = objects[index] if index is not None else None
                if item is not None:
                    scoped["observed_objects"] = [deepcopy(item)]
                    scoped["candidate_class"] = item.get("candidate_class") or item.get("object_class")
                    scoped["uncertainty"] = item.get("uncertainty")
                    certain = ((result.get("status") == "confirmed_candidate" or independent_annotations) and item.get("object_class") and
                               item.get("visibility") == "visible" and item.get("uncertainty", 1.) <= .3)
                    scoped["status"] = "confirmed_candidate" if certain else "ambiguous" if result.get("status") not in ("error", "unavailable", "unknown") else result["status"]
                    scoped["object_class"] = item["object_class"] if certain else None
                    scoped["matching_reason"] = "unique_source_box_overlap"
                elif result.get("status") not in ("error", "unavailable"):
                    scoped.update(status="unknown", uncertainty=None,
                        matching_reason="ambiguous_source_box_match" if ti in ambiguous_targets else "no_spatially_matched_scene_object")
            else:
                regions = [region["bbox_xyxy"] for region in target.get("attention_regions", [])] or [target["target_bbox_xyxy"]]
                selected = [deepcopy(item) for item in objects if any(self._inside_region(item, region) for region in regions)]
                scoped["observed_objects"] = selected
                clear = [item for item in selected if item.get("object_class") and item.get("visibility") == "visible" and
                         item.get("uncertainty", 1.) <= .3]
                phones = [item for item in clear if _is_phone(item)]
                actionable = result.get("status") == "confirmed_candidate" or independent_annotations
                scoped["phone_presence"] = "present" if phones and actionable else "uncertain"
                scoped["scene_phone_presence"] = result.get("phone_presence", "uncertain")
                scoped.update(phone_presence_scope="visible_objects_in_original_target_region",
                    not_global_phone_absence=True, not_hand_empty=True, absence_is_visibility_only=True)
                if actionable:
                    scoped["status"] = "confirmed_candidate" if clear else "ambiguous"
                    scoped["uncertainty"] = max((item["uncertainty"] for item in clear), default=result.get("uncertainty"))
                scoped["matching_reason"] = "source_region_center_and_majority_overlap"
            record_id = (result.get("target_memory_record_ids") or {}).get(target["track_id"])
            if record_id:
                scoped["memory_record_id"] = record_id
            output.append((target, scoped))
        return output

    def _valid_target(self, target):
        track = self._tracks.get(target["track_id"])
        valid = bool(track and track.visible and track.generation == target["generation"] and
                     track.scene_id == target["scene_id"] and track.session_id == target["session_id"])
        if valid and track.last_ai:
            valid = target.get("request_sequence", -1) >= track.last_ai.get("request_sequence", -1)
        if valid:
            threshold = self.config.cache_appearance_threshold if track.kind == "object" else 1.-self.config.unexplained_region_change
            valid = appearance_similarity(track.features, target.get("visual_features") or {}) >= threshold
        if valid and track.kind == "object":
            current = [{"class_name":name} for history in list(track.history)[-1:] for name, _ in history["classes"]]
            valid = _local_signature(current, self.config.taxonomy_version) == _local_signature(target.get("local_evidence") or [], self.config.taxonomy_version)
        return track if valid else None

    def _release_stale_target(self, target):
        """Retire unapplied request ownership without accepting stale evidence.

        Adjacent observations can remain continuous while drifting away from
        an older request's appearance anchor. Rejection must not leave that
        request's dedup reservation suppressing fresh source pixels forever.
        A newer applied review or another queued/running owner retains it.
        """
        track = self._tracks.get(target.get("track_id"))
        if (track is None or not track.visible or track.generation != target.get("generation")
                or track.scene_id != target.get("scene_id") or track.session_id != target.get("session_id")):
            return
        if track.last_ai and track.last_ai.get("request_sequence", -1) >= target.get("request_sequence", -1):
            return
        identity = target.get("evidence_identity")
        if identity is None:
            return
        owners = [*self._futures.values(), *self._pending]
        if any(other.get("evidence_identity") == identity and self._contains_track(other, track)
               for request in owners for other in self._targets(request)):
            return
        track.requested_keys.discard(target.get("evidence_key"))
        if identity in track.requested_quality:
            track.requested_quality.pop(identity)
            self._stats["stale_evidence_reservations_released"] += 1

    def _dispatch(self):
        if not self._pending or self._closed:
            return
        try:
            self._ensure_workers()
        except (sqlite3.Error, OSError):
            self._stats["budget_ledger_errors"] += 1
            while self._pending:
                blocked = self._pending.popleft()
                for target in self._targets(blocked):
                    track = self._tracks.get(target["track_id"])
                    if track:
                        track.identity.update(status="unknown", object_class=None, source="budget_fallback")
                        track.last_decision.update(action="unknown", reason="budget_ledger_unavailable")
            return
        while self._pending and len(self._futures) < self.config.max_concurrent:
            request = self._pending.popleft()
            targets = []
            for target in self._targets(request):
                if self._valid_target(target) is not None:
                    targets.append(target)
                else:
                    self._release_stale_target(target)
            self._stats["stale_before_send"] += len(self._targets(request))-len(targets)
            if not targets:
                continue
            if request.get("image_scope") == "full_frame":
                request = self._batch(request, targets)
            bound = getattr(self.provider, "required_reservation_usd", None)
            if not getattr(self.provider, "is_mock", False) and (_finite(bound) is None or bound > self.config.max_request_cost_usd):
                allowed, reason = False, "request_cost_upper_bound_unavailable"
            else:
                allowed, reason = self._ledger.reserve(request["request_id"], self._last_wall)
            if not allowed:
                for target in targets:
                    track = self._tracks[target["track_id"]]
                    track.identity.update(status="unknown", object_class=None, source="budget_fallback")
                    track.last_decision.update(action="unknown", reason=reason)
                self._stats["budget_rejections"] += 1
                self._events.append({**{k: request.get(k) for k in ("request_id", "track_id", "generation", "session_id", "scene_id", "frame_id", "sample_id", "event_id", "timestamp_utc")},
                    "event_type": "budget_blocked", "status": "unavailable", "reason": reason})
                continue
            future = self._executor.submit(self._invoke, request)
            self._futures[future] = request
            self._stats["api_calls"] += 1
            for target in targets:
                self._tracks[target["track_id"]].last_decision.update(action="pending", request_id=request["request_id"])

    def poll(self):
        for future in list(self._futures):
            if not future.done():
                continue
            request = self._futures.pop(future)
            if future.cancelled():
                result = {"status": "unavailable", "object_class": None, "uncertainty": None,
                          "usage": {}, "estimated_cost_usd": None, "latency_ms": None,
                          "error_code": "request_cancelled", "label_verification": "PSEUDO_LABEL", "is_ground_truth": False}
                self._stats["cancelled_requests"] += 1
            else:
                try:
                    result = future.result()
                except Exception:
                    result = {"status": "error", "object_class": None, "uncertainty": None,
                              "usage": {}, "estimated_cost_usd": None, "latency_ms": None,
                              "error_code": "provider_worker_error", "label_verification": "PSEUDO_LABEL", "is_ground_truth": False}
            if not self._ledger.settle(request["request_id"], result):
                self._stats["budget_ledger_errors"] += 1
            if result.get("memory_persistence_failed"):
                self._stats["memory_errors"] += 1
            result.setdefault("is_mock", getattr(self.provider, "is_mock", False) is True)
            target_results = self._target_results(request, result) if request.get("image_scope") == "full_frame" else [(request, result)]
            applications = []
            for target, evidence in target_results:
                track = self._valid_target(target)
                if track is not None:
                    self._apply_result(track, target, evidence)
                else:
                    self._stats["stale_results_rejected"] += 1
                    self._release_stale_target(target)
                applications.append({"track_id":target["track_id"], "generation":target["generation"],
                    "scope":target["scope"], "target_bbox_xyxy":list(target["target_bbox_xyxy"]),
                    "region_scope":target.get("region_scope"),"region_basis":target.get("region_basis"),
                    "applied_to_current_track":track is not None, "result":deepcopy(evidence),
                    "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                    "identity_authority":track.identity.get("identity_authority", "unresolved") if track else "unresolved",
                    "ai_adopted":track.identity.get("ai_adopted", False) if track else False,
                    "object_identity":deepcopy(track.identity) if track else {"status":"unknown", "object_class":None,
                        "identity_authority":"unresolved", "ai_adopted":False},
                    "identity_status":track.identity.get("status") if track else "unknown"})
            applies = any(item["applied_to_current_track"] for item in applications)
            public = {k: request.get(k) for k in ("request_id", "track_id", "generation", "session_id", "scene_id", "frame_id", "sample_id", "event_id", "timestamp_utc", "scope", "target_bbox_xyxy", "image_crop_bbox_xyxy", "image_scope", "source_frame_sha256", "source_image_size", "verification_tasks", "key_item_classes", "missing_key_classes", "missing_key_classes_by_hand")}
            public.update(event_type="verification_result", result=deepcopy(result), applied_to_current_track=applies,
                          region_scope=request.get("region_scope"),region_basis=request.get("region_basis"),
                          status=result["status"], identity_status=applications[0]["identity_status"],
                          identity_resolution_policy=IDENTITY_RESOLUTION_POLICY,
                          identity_authority=applications[0]["identity_authority"], ai_adopted=applications[0]["ai_adopted"],
                          object_identity=deepcopy(applications[0]["object_identity"]))
            if request.get("image_scope") == "full_frame":
                self._scene_responses.append({"identity":self._frame_identity(request),
                    "request_id":request["request_id"], "result":deepcopy(result)})
                public.update(target_results=applications, usage_accounted_once=True)
                annotation = {key: request.get(key) for key in ("request_id", "session_id", "scene_id", "frame_id",
                    "sample_id", "timestamp_utc", "source_frame_sha256", "source_image_size", "image_scope")}
                annotation.update(status=result["status"], result=deepcopy(result),
                    identity_resolution_policy=IDENTITY_RESOLUTION_POLICY,
                    observed_objects=deepcopy(result.get("observed_objects") or []), is_ground_truth=False,
                    usage_accounted_once=True, applied_to_current_tracks=[item["track_id"] for item in applications if item["applied_to_current_track"]])
                # Out-of-order completion cannot replace a newer source scene.
                if self._scene_annotation is None or request.get("request_sequence", -1) >= self._scene_annotation.get("request_sequence", -1):
                    self._scene_annotation = {**annotation, "selected_monotonic": request["selected_monotonic"],
                        "request_sequence":request.get("request_sequence", -1)}
                public["scene_annotation"] = annotation
            self._events.append(public)
            self._stats["completed_requests"] += 1
            if result.get("network_request_attempted") is True:
                self._stats["network_request_attempts"] += 1
        self._dispatch()
        events = list(self._events)
        self._events.clear()
        return events

    def _apply_result(self, track, request, result):
        original_classes = {self._canonical_class(d["class_name"]) for d in request["local_evidence"]}
        current_classes = {self._canonical_class(name) for h in list(track.history)[-1:] for name, _ in h["classes"]}
        raw_label = result.get("object_class")
        label = self._canonical_class(raw_label)
        contradicts = bool(label and ((original_classes and original_classes != {label}) or
                                     (current_classes and current_classes != {label})))
        usable = bool(result["status"] == "confirmed_candidate" and isinstance(label, str) and label.strip() and
                      0. <= _finite(result.get("uncertainty"), 1.) <= .3 and track.kind == "object")
        identity = {"status": "unknown", "object_class": None, "source": "ai_result",
                    "raw_object_class": raw_label, "taxonomy_version": self.config.taxonomy_version,
                    "request_id": request["request_id"], "label_verification": "PSEUDO_LABEL",
                    "ai_candidate": result.get("candidate_class") or label, "ai_status": result["status"], "uncertainty": result.get("uncertainty"),
                    "local_conflict": contradicts, "local_disagreement":contradicts,
                    "identity_authority":"unresolved", "decision_authority":"unresolved", "ai_adopted":False,
                    "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY, "is_ground_truth":False}
        # A late AI reply must not erase a user/human correction entered while
        # the request was pending. AI remains an independent pseudo-label.
        verified = next((record for record in self._memory_advice(track) if record.get("continuity_match") is True and
                         (record.get("label") or record.get("object_class"))), None) if track.kind == "object" else None
        human_identity = (track.identity if self.memory is None and track.identity.get("source") == "verified_memory" and
                          track.identity.get("generation") == track.generation else None)
        if verified is not None or human_identity:
            human_label = self._canonical_class((verified.get("label") or verified.get("object_class")) if verified else human_identity.get("object_class"))
            identity = {**deepcopy(human_identity or {}), "status":"confirmed_candidate", "object_class":human_label,
                "source":"verified_memory", "label_verification":"USER_OR_HUMAN_VERIFIED",
                "generation":track.generation,
                "identity_authority":"user_or_human", "decision_authority":"user_or_human", "ai_adopted":False,
                "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                "local_disagreement":bool(current_classes and current_classes != {human_label}),
                "local_conflict":bool(current_classes and current_classes != {human_label})}
            track.cache = None
            if verified:
                track.memory_record_id = verified.get("record_id", verified.get("id"))
                track.memory_revision = verified.get("revision")
        elif usable:
            identity.update(status="confirmed_candidate", object_class=label, identity_authority="ai", decision_authority="ai", ai_adopted=True)
            track.cache = {**deepcopy(result), "object_class": label, "raw_object_class": raw_label, "request_id": request["request_id"],
                           "verified_timestamp_utc": request["timestamp_utc"], "visual_features": request["visual_features"],
                           "resolved_local_class_signature":_local_signature(request["local_evidence"], self.config.taxonomy_version), "generation":track.generation}
        else:
            track.cache = None
        track.identity = identity
        track.last_ai = {**deepcopy(result), "request_id": request["request_id"], "frame_id": request["frame_id"],
            "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY, "adopted_as_final_identity":identity.get("ai_adopted", False),
            "request_sequence":request.get("request_sequence", -1), "selected_monotonic":request["selected_monotonic"],
            "generation":track.generation,"reviewed_local_class_signature":_local_signature(request["local_evidence"], self.config.taxonomy_version),
            "visual_features":deepcopy(request["visual_features"])}
        if usable:
            track.last_ai["resolved_local_class_signature"] = _local_signature(request["local_evidence"], self.config.taxonomy_version)
        if track.kind in ("phone_presence_check", "hand_key_items_check", "head_context_check"):
            track.last_ai["visual_features"] = deepcopy(request["visual_features"])
        if track.cache:
            track.cache["frame_id"] = request["frame_id"]
        if verified is None and not human_identity:
            track.memory_record_id = result.get("memory_record_id", track.memory_record_id)

    def process(self, frame, meta, yolo, pose=None, motion=None, hand_roi=None):
        if self._closed:
            raise RuntimeError("Verification engine is closed")
        now = float(self.clock())
        # Budget time uses the actual trusted local wall clock, never event
        # timestamps supplied by a phone, replay file or delayed frame.
        self._last_wall = time.time()
        self._last_meta = {k: meta.get(k) for k in ("session_id", "frame_id", "sample_id", "timestamp_utc", "event_id")}
        self._current_frame_sha256 = hashlib.sha256(frame.tobytes()).hexdigest() if frame is not None else None
        session = str(meta.get("session_id", "unknown"))
        scene = str(meta.get("scene_id", meta.get("config", {}).get("scene_id", session)))
        if (self._session is not None and (session != self._session or scene != self._scene)):
            self.reset("session_or_scene_changed")
        self._session, self._scene = session, scene
        if meta.get("camera_status", "CONNECTED") != "CONNECTED" or frame is None or (motion or {}).get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED":
            self.reset("camera_or_scene_unavailable")
            events = self.poll()
            return {"version": VERSION, "status": "unknown", "objects": [], "events": events,
                    "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                    "operational_policy":self.config.operational_policy,
                    "active_requests": self._public_active_requests(),
                    "frame_id": meta.get("frame_id"), "stats": self.stats(), "phone_check": self._phone_summary(), "key_items_check": self._key_summary(),
                    "scene_annotation":self._public_scene_annotation()}
        if not self.config.enabled or self.config.policy == "local_only":
            # Local-only still uses the same spatial tracking and reports its
            # own abstentions; it never constructs a worker or opens a ledger.
            pass
        regions = self._regions(hand_roi, frame, meta)
        self._screen_regions = self._current_screens(frame, meta)
        candidates = self._candidates(frame, yolo, regions)
        active = self._associate(candidates, now, meta)
        # Validate both crop and full-frame async work against this frame's
        # actual appearances and visibility before adopting or dispatching it.
        events = self.poll()
        for track, candidate in active:
            quality = self._quality(frame, candidate)
            trigger, urgent, key, factors = self._decision(track, candidate, quality, now)
            if not trigger:
                track.best = None
                track.selection_started = None
                continue
            sample = self._request(track, candidate, frame, meta, now, key, factors)
            if track.selection_started is None:
                track.selection_started = now
            if track.best is None or track.best["evidence_key"] != key or sample["image_quality"]["score"] > track.best["image_quality"]["score"]:
                track.best = sample
            waited = now-track.selection_started
            ready = urgent or waited >= self.config.best_frame_window_seconds or waited >= self.config.max_selection_seconds
            if ready:
                self._enqueue(track, track.best, now)
                track.best, track.selection_started = None, None
            else:
                track.last_decision.update(action="selecting_best_frame", reason="bounded_best_frame_window")
        self._dispatch()
        snapshot = {"version": VERSION, "status": "enabled" if self.config.enabled else "disabled",
                    "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                    "operational_policy":self.config.operational_policy,
                    "active_requests": self._public_active_requests(),
                    "session_id": session, "frame_id": meta.get("frame_id"), "sample_id": meta.get("sample_id"),
                    "timestamp_utc": meta.get("timestamp_utc"), "objects": [self._public_track(t) for t, _ in active],
                    "events": events, "stats": self.stats(), "phone_check": self._phone_summary(), "key_items_check": self._key_summary(),
                    "scene_annotation":self._public_scene_annotation(), "image_scope":self.config.image_scope, "is_ground_truth": False}
        return snapshot

    def _public_scene_annotation(self):
        annotation = deepcopy(self._scene_annotation)
        if annotation is not None:
            annotation.pop("selected_monotonic", None)
            annotation["source_frame_matches_current"] = bool(
                all(annotation.get(key) == self._last_meta.get(key) for key in ("session_id", "frame_id", "sample_id")) and
                annotation.get("source_frame_sha256") == self._current_frame_sha256)
        return annotation

    def _public_active_requests(self):
        """Exact source identities for bounded preview retention, never pixels.

        Track visibility is not a proxy for request lifetime: an already-sent
        request can still return after its object has left the current scene.
        """
        fields = ("request_id", "session_id", "frame_id", "sample_id",
                  "source_frame_sha256", "image_scope")
        return [{**{key: deepcopy(request.get(key)) for key in fields}, "stage": stage}
                for stage, requests in (("in_flight", self._futures.values()), ("queued", self._pending))
                for request in requests]

    def snapshot(self):
        """Current public state after an offline drain; does not add a frame."""
        return {"version": VERSION, "status": "enabled" if self.config.enabled else "disabled",
                "identity_resolution_policy":IDENTITY_RESOLUTION_POLICY,
                "operational_policy":self.config.operational_policy,
                "active_requests": self._public_active_requests(),
                "objects": [self._public_track(t) for t in self._tracks.values() if t.visible],
                "stats": self.stats(), "phone_check": self._phone_summary(), "key_items_check": self._key_summary(),
                "scene_annotation":self._public_scene_annotation(), "image_scope":self.config.image_scope, "is_ground_truth": False}

    def stats(self):
        return {**dict(self._stats), "in_flight": len(self._futures), "queued": len(self._pending),
                "active_tracks": len(self._tracks), "budget": self._ledger.snapshot(self._last_wall) if self._ledger else None}

    def wait_until_idle(self, timeout=5.):
        """Offline replay/test helper only. Live process() never waits for AI."""
        deadline = time.monotonic()+timeout
        results = []
        while self._futures or self._pending:
            results += self.poll()
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                break
            if self._futures:
                wait(list(self._futures), timeout=remaining)
        results += self.poll()
        return results

    def close(self):
        if self._closed:
            return []
        # Bounded providers are required; no waiting for network on the Camera
        # frame loop. Shutdown itself waits for already started provider calls.
        self._pending.clear()
        self._closed = True
        if self._executor:
            self._executor.shutdown(wait=True, cancel_futures=True)
        events = self.poll()
        if self._ledger:
            self._ledger.close()
            self._ledger = None
        self._tracks.clear()
        return events
