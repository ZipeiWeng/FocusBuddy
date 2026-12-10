"""Apply explicit source-bound user labels to the enhanced continuous track.

This is a public-evidence projection, not training or a new object tracker.
Database admission is asynchronous; each use rechecks a bounded read-only
snapshot. An old label never establishes the identity of a new-session object.
"""
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
import time
from urllib.parse import quote

if __package__:
    from .ai_discovery_attachment import _current_object
    from .verification_comparison import _identity_authority, _overlap_iou
    from .recognition_memory import _inside, validate_local_question_candidate
    from .verification_engine import appearance_similarity
    from .voice_interaction_gate import HAND_CLUSTER_REASON, valid_hand_projection_contract
else:
    from ai_discovery_attachment import _current_object
    from verification_comparison import _identity_authority, _overlap_iou
    from recognition_memory import _inside, validate_local_question_candidate
    from verification_engine import appearance_similarity
    from voice_interaction_gate import HAND_CLUSTER_REASON, valid_hand_projection_contract


VERSION = "verified_discovery_feedback_v1"
SOURCE_FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
VERIFIED = ("USER_CONFIRMED", "HUMAN_VERIFIED")


def _stamp(value):
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return result.astimezone(timezone.utc) if result.tzinfo is not None else None
    except ValueError:
        return None


def _source(first, second):
    return (_valid_source(first) and _valid_source(second)
            and all(first.get(k) == second.get(k) for k in SOURCE_FIELDS if k != "timestamp_utc")
            and _stamp(first.get("timestamp_utc")) is not None
            and _stamp(first.get("timestamp_utc")) == _stamp(second.get("timestamp_utc")))


def _valid_source(value):
    return (isinstance(value, dict)
            and all(isinstance(value.get(k), str) and value[k] for k in ("session_id", "sample_id"))
            and type(value.get("frame_id")) is int and value["frame_id"] >= 0
            and isinstance(value.get("source_frame_sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", value["source_frame_sha256"]) is not None
            and _stamp(value.get("timestamp_utc")) is not None)


def _box(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
            or not 0 <= value[0] < value[2] or not 0 <= value[1] < value[3]):
        return None
    return list(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def read_verified_records(memory, identifiers):
    """No create/write transaction or wait; None means unavailable, {} missing."""
    identifiers = list(identifiers)[:16]
    if not getattr(memory, "enabled", False) or not identifiers:
        return {}
    connection = None
    try:
        path = _inside(Path(memory.database_path), Path(memory.directory))
        if not path.is_file():
            return {}
        connection = sqlite3.connect("file:" + quote(str(path), safe="/:\\") + "?mode=ro",
                                     uri=True, timeout=0.)
        connection.execute("PRAGMA query_only=ON")
        connection.execute("PRAGMA busy_timeout=0")
        rows = connection.execute(
            "SELECT r.id,r.payload,(SELECT c.payload FROM corrections c WHERE c.record_id=r.id "
            "ORDER BY c.revision DESC LIMIT 1) FROM records r WHERE r.id IN (" +
            ",".join("?" for _ in identifiers) + ") AND r.status IN ('USER_CONFIRMED','HUMAN_VERIFIED')",
            identifiers).fetchall()
        result = {}
        cutoff = datetime.now(timezone.utc) - timedelta(days=float(memory.retention_days))
        for identifier, payload, correction in rows:
            record = json.loads(payload); audit = json.loads(correction) if correction else None
            if (isinstance(record, dict) and isinstance(audit, dict) and record.get("valid") is True
                    and record.get("verification_status") in VERIFIED
                    and record.get("status") in VERIFIED and record.get("record_id") == identifier
                    and type(record.get("revision")) is int and record["revision"] == audit.get("revision")
                    and _stamp(record.get("updated_at")) is not None
                    and _stamp(record["updated_at"]) >= cutoff):
                result[identifier] = {"record": record, "audit": audit}
        return result
    except (OSError, sqlite3.Error, ValueError, TypeError, json.JSONDecodeError):
        return None
    finally:
        if connection is not None:
            connection.close()


def _bound_record(value):
    if not isinstance(value, dict):
        return None
    record, audit = value.get("record") or {}, value.get("audit") or {}
    if not isinstance(record, dict) or not isinstance(audit, dict):
        return None
    context = audit.get("confirmation_context") or {}
    if not isinstance(context, dict) or context.get("answer_scope") == "presented_source_only":
        return None
    interaction = context.get("interaction_context") or {}
    original = record.get("source") or {}
    if not isinstance(interaction, dict) or not isinstance(original, dict):
        return None
    local = record.get("origin") == "local_question_fallback"
    # Reuse a projection-based confirmation only with its original geometry proof.
    if ((local or interaction.get("interaction_reason") in
            ("repeated_coarse_hand_landmark_projection", HAND_CLUSTER_REASON))
            and not valid_hand_projection_contract(interaction)):
        return None
    box = _box(record.get("source_bbox_xyxy"))
    label = record.get("object_class")
    if local:
        evidence = record.get("original_evidence") or {}
        receipt = context.get("current_target_presentation") or {}
        presented = receipt.get("current_identity") or {}
        observed = interaction.get("current_identity") or {}
        try:
            validate_local_question_candidate(evidence)
        except (ValueError, TypeError):
            return None
        if (any(record.get(key) != evidence.get(key) for key in
                (*SOURCE_FIELDS, "source", "source_bbox_xyxy", "target_bbox_xyxy", "local_result",
                 "visual_features", "track_id", "generation", "source_kind", "local_question_contract"))
                or record.get("ai_result") is not None
                or context.get("evidence_source") != "local_detection"
                or interaction.get("source_kind") != "local_detection"
                or interaction.get("local_question_contract") != "local_question_fallback_v1"
                or interaction.get("target_id") != record.get("track_id")
                or interaction.get("target_generation") != record.get("generation")
                or interaction.get("current_target_reliable") is not True
                or interaction.get("relation") not in ("near_hand","held","use","work_context","using")
                or _box(interaction.get("current_bbox_xyxy")) is None
                or interaction.get("gate_version") != "voice_interaction_gate_v1"
                or receipt.get("presentation_kind") != "live_current_target"
                or receipt.get("target_id") != record.get("track_id")
                or receipt.get("target_generation") != record.get("generation")
                or _box(receipt.get("bbox_xyxy")) is None
                or not _valid_source(presented) or not _valid_source(observed)
                or presented["session_id"] != original.get("session_id")
                or presented["frame_id"] < observed["frame_id"]
                or _stamp(presented["timestamp_utc"]) < _stamp(observed["timestamp_utc"])
                or (presented["frame_id"]==observed["frame_id"] and
                    (not _source(presented,observed) or receipt.get("bbox_xyxy")!=interaction.get("current_bbox_xyxy")))):
            return None
    if (record.get("origin") not in ("ai_scene_discovery", "local_question_fallback") or record.get("scope") != "object"
            or record.get("valid") is not True or record.get("verification_status") not in VERIFIED
            or audit.get("verification_status") != record.get("verification_status")
            or audit.get("revision") != record.get("revision") or audit.get("object_class") != label
            or not isinstance(label, str) or not label.strip()
            or label.strip().casefold() in ("unknown", "uncertain", "no_object", "none", "null")
            or box is None or (not local and (record.get("ai_result") or {}).get("visibility") != "visible")
            or context.get("kind") != "local_voice_class_feedback_v1"
            or context.get("record_id") != record.get("record_id")
            or context.get("answer_status") not in ("confirmed", "corrected")
            or not _source(original, record) or not _source(context.get("source_identity"), original)
            or context["source_identity"].get("bbox_xyxy") != box
            or not _source(interaction.get("subject_source"), original)
            or interaction["subject_source"].get("bbox_xyxy") != box
            or not isinstance(original.get("request_id"), str) or not original["request_id"]
            or interaction["subject_source"].get("request_id") != original["request_id"]
            or interaction.get("trusted") is not True or interaction.get("eligible") is not True
            or not all(isinstance(interaction.get(k), str) and interaction[k]
                       for k in ("target_id", "target_generation"))
            or _stamp(audit.get("timestamp_utc")) is None):
        return None
    return record, audit, interaction, original, box


def _local_projection_target(record, proof, original, source_box, meta, detector_objects):
    """Revalidate a user answer against the existing engine, never a new track.

    Asking stops after confirmation. A label can outlive its question-only view
    only while the exact engine identity and measured appearance still agree.
    No optical-flow, AI completion or perfect appearance score is fabricated.
    """
    matches = [obj for obj in detector_objects or [] if isinstance(obj, dict)
        and obj.get("track_id") == proof["target_id"]
        and obj.get("generation") == proof["target_generation"] and _current_object(obj, meta)]
    if len(matches) != 1:
        return None
    obj = matches[0]
    if (obj.get("scope", "object") != "object" or
            (obj.get("decision") or {}).get("factors", {}).get("object_track_status") != "CONTINUOUS"):
        return None
    anchor = record.get("visual_features") or {}
    current = obj.get("local_track_features") or {}
    for descriptor in (anchor, current):
        if (descriptor.get("version") != "appearance_v1" or any(
                not isinstance(descriptor.get(key), list) or len(descriptor[key]) != size or
                any(type(v) not in (int,float) or not math.isfinite(v) or not 0 <= v <= 1
                    for v in descriptor[key]) for key, size in (("histogram",24),("thumbnail",64)))):
            return None
    score = appearance_similarity(anchor,current)
    if type(score) not in (int,float) or not math.isfinite(score) or score < .94:
        return None
    return {**{key:meta[key] for key in SOURCE_FIELDS}, "scope":"question_only",
        "identity_status":"UNRESOLVED", "adopted":False, "track_id":proof["target_id"],
        "generation":proof["target_generation"], "source_kind":"local_detection",
        "local_question_contract":"local_question_fallback_v1", "origin_source":deepcopy(original),
        "source_box_kind":"source", "source_bbox_xyxy":deepcopy(source_box),
        "bbox_xyxy":deepcopy(obj.get("bbox_xyxy")), "tracking_validation":{
            "status":"VALIDATED", "algorithm":"local_engine_track_continuity_v1",
            "current_session_id":meta["session_id"], "current_frame_id":meta["frame_id"],
            "current_sample_id":meta["sample_id"], "current_source_frame_sha256":meta["source_frame_sha256"],
            "anchor_appearance_similarity":score, "engine_track_id":proof["target_id"],
            "engine_generation":proof["target_generation"]}}


def project_verified_feedback(objects, targets, meta, detections, records, *, detector_objects=None):
    """Pure projection; only existing uniquely grounded current detector objects."""
    result = deepcopy(list(objects or [])); proposals = defaultdict(list); events = []
    if (not _valid_source(meta) or meta.get("camera_status", "CONNECTED") != "CONNECTED"
            or meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED"):
        return {"objects": result, "events": [], "applied": 0}
    for value in records.values():
        bound = _bound_record(value)
        if bound is None:
            continue
        record, audit, proof, original, source_box = bound
        local = record.get("origin") == "local_question_fallback"
        if local:
            presented = audit["confirmation_context"]["current_target_presentation"]["current_identity"]
            if (presented["session_id"] != meta["session_id"] or presented["frame_id"] > meta["frame_id"]
                    or _stamp(presented["timestamp_utc"]) > _stamp(meta["timestamp_utc"])):
                continue
            target = _local_projection_target(record,proof,original,source_box,meta,detector_objects)
            matches = [target] if target is not None else []
        else:
            matches = [target for target in targets or [] if isinstance(target, dict)
                and target.get("track_id") == proof["target_id"]
                and target.get("generation") == proof["target_generation"]]
        if len(matches) != 1:
            continue
        target = matches[0]; validation = target.get("tracking_validation") or {}
        box = _box(target.get("bbox_xyxy"))
        observed = proof.get("current_identity") or {}
        if (target.get("scope") != "question_only" or target.get("identity_status") != "UNRESOLVED"
                or target.get("adopted") is not False or target.get("source_box_kind") != "source"
                or not _source(target, meta) or not _source(target.get("origin_source"), original)
                or (target.get("origin_source") or {}).get("request_id") != original["request_id"]
                or target.get("source_bbox_xyxy") != source_box
                or validation.get("status") != "VALIDATED" or box is None
                or validation.get("algorithm") != ("local_engine_track_continuity_v1" if local else "sparse_lk_fb_ransac_anchor_v1")
                or not _valid_source(observed) or observed["session_id"] != meta["session_id"]
                or not original["frame_id"] <= observed["frame_id"] <= meta["frame_id"]
                or _stamp(meta["timestamp_utc"]) < _stamp(audit["timestamp_utc"])
                or any(validation.get(key) != meta.get(field) for key, field in
                    (("current_session_id", "session_id"), ("current_frame_id", "frame_id"),
                     ("current_sample_id", "sample_id"), ("current_source_frame_sha256", "source_frame_sha256")))):
            continue
        current = [(index, obj) for index, obj in enumerate(result)
            if _current_object(obj, meta) and _overlap_iou(obj["bbox_xyxy"], box) >= .65]
        raw = [_box(detection.get("bbox_xyxy")) for detection in detections or [] if isinstance(detection, dict)]
        raw = [other for other in raw if other is not None and _overlap_iou(other, box) >= .65]
        if (len(current) != 1 or not raw
                or any(_overlap_iou(first, second) < .65 for i, first in enumerate(raw) for second in raw[i+1:])):
            continue
        index, existing = current[0]
        if not all(isinstance(existing.get(k), str) and existing[k] for k in ("track_id", "generation")):
            continue
        if local and (existing["track_id"],existing["generation"]) != (proof["target_id"],proof["target_generation"]):
            continue
        if any(sum(isinstance(obj, dict) and obj.get("track_id") == existing["track_id"]
                   for obj in collection) != 1 for collection in (result, detector_objects or [])):
            continue
        engine_matches = [obj for obj in detector_objects or [] if _current_object(obj, meta)
            and obj.get("track_id") == existing["track_id"] and obj.get("generation") == existing["generation"]
            and obj.get("bbox_xyxy") == existing.get("bbox_xyxy")]
        if len(engine_matches) != 1:
            continue
        previous = existing.get("object_identity") or {}
        if _identity_authority(previous) == "verified":
            # Preserve an unrelated/newer human decision, including one without
            # enough provenance to establish a safe ordering.
            previous_time = _stamp(previous.get("confirmed_at_utc"))
            if previous_time is None or previous_time >= _stamp(audit["timestamp_utc"]):
                continue
        question_frame = (proof.get("current_identity") or {}).get("frame_id")
        previous_ai = existing.get("last_ai_result") or {}
        newer = [previous.get("source_frame_id"), previous_ai.get("frame_id"),
                 (existing.get("origin_source") or {}).get("frame_id")]
        if type(question_frame) is not int or (not local and any(type(frame) is int and frame > question_frame for frame in newer)):
            continue
        proposals[index].append((record, audit, target, previous))
    for index, choices in proposals.items():
        choices.sort(key=lambda item: _stamp(item[1]["timestamp_utc"]), reverse=True)
        record, audit, target, previous = choices[0]
        if any(_stamp(other[1]["timestamp_utc"]) == _stamp(audit["timestamp_utc"])
               and other[0]["object_class"] != record["object_class"] for other in choices[1:]):
            continue
        label = record["object_class"]; existing = result[index]
        local_label = previous.get("object_class") or existing.get("object_class")
        identity = {"status": "confirmed_candidate", "object_class": label,
            "raw_object_class": record.get("original_user_name") or label,
            "source": "verified_memory", "identity_authority": "user_or_human",
            "decision_authority": "user_or_human", "label_verification": record["verification_status"],
            "confidence": None, "uncertainty": None, "ai_adopted": False,
            "local_conflict": bool(local_label and local_label != label),
            "source_frame_id": record["frame_id"], "confirmed_at_utc": audit["timestamp_utc"],
            "memory_record_id": record["record_id"], "memory_revision": record["revision"], "is_ground_truth": False}
        result[index] = {**existing, "object_class": label, "status": "confirmed_candidate",
            "origin": "user_verified_current_detection", "detection_source": "user_verified_current_detection",
            "object_identity": identity, "pre_feedback_identity": deepcopy(previous),
            "verified_feedback": {"contract": VERSION, "record_id": record["record_id"],
                "revision": record["revision"], "question_id": audit["confirmation_context"].get("question_id"),
                "source_identity": deepcopy(audit["confirmation_context"]["source_identity"]),
                "request_id": record["source"]["request_id"], "continuous_target_id": target["track_id"],
                "continuous_target_generation": target["generation"], "tracking_validation": deepcopy(target["tracking_validation"]),
                "class_only_confirmation": True, "bbox_verified": False, "training_started": False}}
        events.append({"event_type": "verified_feedback_applied", "record_id": record["record_id"],
            "revision": record["revision"], "track_id": existing["track_id"], "generation": existing["generation"],
            "object_class": label, "authority": "user_or_human", "is_ground_truth": False})
    return {"objects": result, "events": events, "applied": len(events)}


class VerifiedFeedbackBridge:
    def __init__(self, memory=None, *, enabled=False, executor=None, reader=read_verified_records,
                 clock=time.monotonic):
        self.memory = memory; self.enabled = enabled is True; self.reader = reader
        self.clock = clock
        self._executor = executor; self._owned_executor = executor is None
        self._pending = {}; self._records = OrderedDict(); self._lock = threading.RLock(); self._closed = False
        self._validation = None; self._epoch = 0

    def _read(self, identifiers):
        try:
            value = self.reader(self.memory, identifiers)
        except Exception:
            value = None
        return value, self.clock()

    def _submit_read(self, identifiers):
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verified-feedback")
        return self._executor.submit(self._read, identifiers)

    def submit(self, record_id):
        """UI-safe admission; no SQLite, image, API, model or speech work."""
        if not self.enabled or not isinstance(record_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", record_id):
            return False
        with self._lock:
            if self._closed or record_id in self._pending or len(self._pending) >= 16:
                return False
            self._pending[record_id] = self._submit_read([record_id])
            return True

    def observe(self, objects, targets, meta, detections, *, detector_objects=None):
        with self._lock:
            if not self.enabled or self._closed:
                return {"objects": deepcopy(list(objects or [])), "events": [], "applied": 0,
                        "status": "closed" if self._closed else "disabled"}
            for identifier, future in list(self._pending.items()):
                if not future.done():
                    continue
                del self._pending[identifier]
                try:
                    loaded, _ = future.result()
                    value = loaded.get(identifier) if loaded is not None else None
                except Exception:
                    value = None
                if value is not None:
                    self._records[identifier] = value
                    self._records.move_to_end(identifier)
            while len(self._records) > 16:
                self._records.popitem(last=False)
            current = {}
            # Fresh validation is a separate background read AFTER admission.
            # A pending/failed read supplies no label. Each completed validation
            # is consumed once, not reused while the next read is pending.
            if self._validation is not None and self._validation[0].done():
                future, epoch, expected = self._validation; self._validation = None
                try:
                    fresh, completed_at = future.result()
                except Exception:
                    fresh, completed_at = None, None
                timely = (type(completed_at) in (int, float)
                          and 0 <= self.clock() - completed_at <= 3.)
                if epoch == self._epoch and timely and fresh is not None:
                    for identifier, digest in expected.items():
                        value = self._records.get(identifier)
                        if value is None or _digest(value) != digest:
                            continue
                        if identifier in fresh and _digest(fresh[identifier]) == digest:
                            current[identifier] = value
                        else:
                            del self._records[identifier]
            if self._validation is None and self._records:
                expected = {identifier:_digest(value) for identifier,value in self._records.items()}
                self._validation = (self._submit_read(list(expected)), self._epoch, expected)
            projected = project_verified_feedback(objects, targets, meta, detections, current,
                                                   detector_objects=detector_objects)
            return {**projected, "contract": VERSION,
                "status": "current_verified" if projected["applied"] else "not_applicable",
                "validation_pending": self._validation is not None,
                "cached_verified_records": len(current), "cross_session_adoption": False, "training_started": False}

    def _clear_locked(self):
        self._epoch += 1
        for future in self._pending.values():
            future.cancel()
        if self._validation is not None:
            self._validation[0].cancel()
        self._pending.clear(); self._records.clear(); self._validation = None

    def reset(self):
        with self._lock:
            self._clear_locked()

    def close(self):
        with self._lock:
            self._closed = True
            self._clear_locked()
            if self._executor is not None and self._owned_executor:
                self._executor.shutdown(wait=False, cancel_futures=True)
