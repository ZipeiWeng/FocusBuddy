"""Bounded asynchronous metadata-only imports into existing RecognitionMemory.

This adapter never reads a camera, calls AI, saves training pixels, retrieves a
recognition answer for YOLO, trains, or replaces weights. AI discoveries remain
fallible PSEUDO_LABEL records until the existing explicit correction workflow.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from datetime import datetime, timezone
import hashlib
import json
import math
from queue import Empty, Full, Queue
import re
import threading
import time

if __package__:
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from .recognition_memory import RecognitionMemory
else:
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from recognition_memory import RecognitionMemory


VERSION = "ai_discovery_memory_v1"
_FORBIDDEN = frozenset(("key", "apikey", "accesskey", "authorization", "password", "secret", "privatekey",
    "image", "images", "imagebytes", "imagedata", "imagebgr", "frame", "frames", "rawframe", "framebgr",
    "pixels", "bytes", "dataurl", "base64", "jpeg", "jpg", "png", "cropimage"))


def _safe_metadata(value, *, max_bytes):
    """Reject pixel/credential payloads before making a bounded JSON copy."""
    nodes = 0
    def check(item, depth=0):
        nonlocal nodes
        nodes += 1
        if nodes > 4096 or depth > 10:
            raise ValueError("Metadata nesting/size limit")
        if item is None or type(item) is bool:
            return
        if type(item) in (int, float):
            if not math.isfinite(item): raise ValueError("Nonfinite metadata")
            return
        if isinstance(item, str):
            if len(item) > 4096 or item.casefold().startswith("data:") or re.search(r"sk-[A-Za-z0-9_-]{16,}", item):
                raise ValueError("Pixel/credential/string payload refused")
            return
        if isinstance(item, dict):
            if len(item) > 128: raise ValueError("Metadata mapping limit")
            for key, child in item.items():
                if not isinstance(key, str) or len(key) > 120 or re.sub(r"[^a-z0-9]", "", key.casefold()) in _FORBIDDEN:
                    raise ValueError("Pixel/credential metadata field refused")
                check(child, depth+1)
            return
        if isinstance(item, (list, tuple)):
            if len(item) > 2048: raise ValueError("Metadata array limit")
            for child in item: check(child, depth+1)
            return
        raise ValueError("Only finite JSON metadata is accepted; never arrays/bytes")
    check(value)
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > max_bytes: raise ValueError("Metadata byte limit")
    return json.loads(encoded), len(encoded)


def _record(proposal, *, max_bytes):
    proposal, _ = _safe_metadata(proposal, max_bytes=max_bytes)
    if not isinstance(proposal, dict): raise ValueError("A source proposal is required")
    origin = proposal.get("origin_source")
    if not isinstance(origin, dict): raise ValueError("Original AI request source identity required")
    for key in ("session_id", "sample_id", "request_id", "model"):
        if not isinstance(origin.get(key), str) or not origin[key].strip() or len(origin[key]) > 160:
            raise ValueError("Complete original AI source identity required")
    if type(origin.get("frame_id")) is not int or origin["frame_id"] < 0:
        raise ValueError("Original source frame ID required")
    if not isinstance(origin.get("source_frame_sha256"), str) or re.fullmatch(r"[0-9a-f]{64}", origin["source_frame_sha256"]) is None:
        raise ValueError("Original source image hash required")
    stamp = origin.get("timestamp_utc", proposal.get("timestamp_utc"))
    if not isinstance(stamp, str): raise ValueError("Original source timestamp required")
    parsed = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    if parsed.tzinfo is None: raise ValueError("Source timestamp must include UTC offset")
    stamp = parsed.astimezone(timezone.utc).isoformat()
    box = proposal.get("source_bbox_xyxy")
    if box is not None and (not isinstance(box, list) or len(box) != 4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in box) or
            not 0 <= box[0] < box[2] or not 0 <= box[1] < box[3]):
        raise ValueError("Source-pixel bounding box required; no invented coordinates")
    box = [float(value) for value in box] if box is not None else None
    review_box=proposal.get("review_bbox_xyxy")
    if review_box is not None:
        if (proposal.get("review_bbox_status")!="UNVERIFIED_MODEL_PROPOSAL" or
                proposal.get("review_bbox_usage")!="human_source_review_only" or
                not isinstance(review_box,list) or len(review_box)!=4 or
                any(type(v)not in(int,float) or not math.isfinite(v) for v in review_box) or
                not 0<=review_box[0]<review_box[2] or not 0<=review_box[1]<review_box[3]):
            raise ValueError("Only explicit unverified source-review boxes are accepted")
    localized = box is not None
    uncertainty = proposal.get("uncertainty", origin.get("uncertainty"))
    if type(uncertainty) not in (int,float) or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1:
        raise ValueError("AI uncertainty must be explicit")
    raw_class = proposal.get("object_class")
    raw_candidate = proposal.get("candidate_class")
    name = canonical_class(raw_class)
    candidate = canonical_class(raw_candidate)
    if name in (None,"uncertain","no_object"): name = None
    if candidate in (None,"uncertain","no_object"): candidate = None
    visible = proposal.get("visibility") == "visible"
    live_eligible = proposal.get("live_eligible") is True
    # Uncertain/occluded suggestions are retained only as candidate metadata.
    # A named proposal does not become a confirmed label or training permission.
    status = "confirmed_candidate" if localized and live_eligible and visible and name is not None and uncertainty <= .3 else "ambiguous"
    object_class = name if status == "confirmed_candidate" else None
    candidate = candidate or name
    key_data = {key: origin[key] for key in ("request_id", "session_id", "frame_id", "sample_id", "source_frame_sha256")}
    key_data.update(source_bbox_xyxy=box, object_class=name, candidate_class=candidate)
    if review_box is not None:key_data["review_bbox_xyxy"]=review_box
    import_key = "ai_discovery_" + hashlib.sha256(json.dumps(key_data,sort_keys=True,separators=(",", ":")).encode()).hexdigest()
    source = {key: origin[key] for key in ("session_id", "frame_id", "sample_id", "source_frame_sha256", "request_id", "model")}
    source.update(timestamp_utc=stamp, uncertainty=float(uncertainty))
    local_present = proposal.get("local_detection_present",proposal.get("source_locally_represented"))
    if type(local_present) is not bool: local_present = None
    local_status = ("MATCHING_LOCAL_DETECTION_CLASS_UNAVAILABLE" if local_present is True else
                    "NO_MATCHING_LOCAL_DETECTION" if local_present is False and localized else "UNKNOWN_LOCAL_MATCH_STATUS")
    record = {"adapter_schema_version":VERSION, "origin":"ai_scene_discovery", "scope":"object", "source":source,
        "session_id":source["session_id"], "scene_id":str(origin.get("scene_id") or source["session_id"]),
        "frame_id":source["frame_id"], "sample_id":source["sample_id"], "timestamp_utc":stamp,
        "source_frame_sha256":source["source_frame_sha256"], "request_id":source["request_id"],
        "track_id":proposal.get("track_id"), "generation":proposal.get("generation"),
        "target_bbox_xyxy":box, "source_bbox_xyxy":box,"localization_status":"LOCALIZED" if localized else "UNLOCALIZED",
        "model_name":source["model"], "ai_model_name":source["model"], "original_yolo_model":proposal.get("local_model_name"),
        "local_detection_status":local_status,
        "original_yolo":{"class_name":None,"confidence":None,"bbox_xyxy":None,
            "detection_present":local_present if local_status!="UNKNOWN_LOCAL_MATCH_STATUS" else None,
            "status":local_status,"model_name":proposal.get("local_model_name")},
        "ai_result":{"status":status,"object_class":object_class,"candidate_class":candidate,
            "raw_object_class":raw_class,"raw_candidate_class":raw_candidate,"uncertainty":float(uncertainty),
            "model":source["model"],"visibility":proposal.get("visibility"),
            "localization_status":"LOCALIZED" if localized else "UNLOCALIZED","is_ground_truth":False},
        "live_eligible":live_eligible and localized,"eligibility_reason":proposal.get("eligibility_reason"),
        "taxonomy_version":TAXONOMY_VERSION,"label_source":"AI","label_verification":"PSEUDO_LABEL",
        "is_ground_truth":False,"bbox_verified":False,"training_eligible":False,
        "training_sample_saved":False,"training_started":False,"training_image_consent":False}
    if review_box is not None:
        record.update(review_bbox_xyxy=review_box,review_bbox_status="UNVERIFIED_MODEL_PROPOSAL",
            review_bbox_usage="human_source_review_only")
    features = proposal.get("visual_features")
    if features is not None:
        if not isinstance(features,dict): raise ValueError("Visual features must be numeric descriptor metadata")
        # No image/thumbnail/pixel payload is copied into recognition memory.
        record["visual_features"] = {key:features[key] for key in
            ("version","descriptor_version","histogram","mean_bgr","vector","embedding","fingerprint") if key in features}
    record, size = _safe_metadata(record,max_bytes=max_bytes)
    return import_key,record,size


class AiDiscoveryMemoryAdapter:
    """Metadata-only writer with one bounded background queue and no retries.

    submit/observe perform bounded validation + put_nowait; SQLite runs only on
    the worker. max_records/max_total_bytes are per-adapter admission budgets,
    not an API quota. Existing DB import keys also deduplicate across restarts.
    close() reports an active write explicitly if its bounded wait expires.
    """
    def __init__(self, memory=None, *, enabled=False, logging_mode="development", queue_capacity=16,
                 max_records=256, max_record_bytes=32768, max_total_bytes=8*1024*1024,
                 db_timeout_seconds=.05, include_locally_represented_uncertain=False,question_min_uncertainty=.3):
        for name,value in (("queue_capacity",queue_capacity),("max_records",max_records),
                           ("max_record_bytes",max_record_bytes),("max_total_bytes",max_total_bytes)):
            if type(value) is not int or value <= 0: raise ValueError(name+" must be positive")
        if queue_capacity > 256 or max_records > 10000 or max_record_bytes > 262144 or max_total_bytes > 64*1024*1024:
            raise ValueError("Metadata storage bounds exceeded")
        if logging_mode not in ("development","minimal","ephemeral"): raise ValueError("Unknown logging mode")
        if type(db_timeout_seconds) not in (int,float) or not math.isfinite(db_timeout_seconds) or not 0 <= db_timeout_seconds <= 1:
            raise ValueError("Database wait must be bounded within one second")
        self.enabled = bool(enabled and memory is not None and getattr(memory,"enabled",False) and logging_mode != "ephemeral")
        self.logging_mode= logging_mode
        self.include_locally_represented_uncertain=bool(include_locally_represented_uncertain)
        if type(question_min_uncertainty) not in (int,float) or not math.isfinite(question_min_uncertainty) or not 0<=question_min_uncertainty<=1:
            raise ValueError("Question uncertainty threshold must be finite in [0,1]")
        self.question_min_uncertainty=float(question_min_uncertainty)
        self.max_records,self.max_record_bytes,self.max_total_bytes=max_records,max_record_bytes,max_total_bytes
        self._queue=Queue(maxsize=queue_capacity);self._condition=threading.Condition()
        self._stop=threading.Event();self._thread=None;self._closing=False;self._active=0
        self._seen=set();self._recent=OrderedDict();self._recent_refs=OrderedDict();self._counts=Counter();self._bytes=0;self._last_error=None
        self._store=None
        if self.enabled:
            # Same existing store/user/database, with a short worker-only lock
            # wait. Do not mutate a shared memory instance's timeout setting.
            self._store=(RecognitionMemory(memory.root,memory.user_id,enabled=True,
                retention_days=memory.retention_days,write_timeout_seconds=min(memory.write_timeout_seconds,db_timeout_seconds))
                if isinstance(memory,RecognitionMemory) else memory)

    def submit(self, proposal):
        if not self.enabled: return False
        locally_represented=isinstance(proposal,dict) and (
            proposal.get("source_locally_represented") is True or proposal.get("local_detection_present") is True)
        if locally_represented and not self.include_locally_represented_uncertain:
            with self._condition:self._counts["already_locally_represented_skipped"]+=1
            return False
        try:key,record,size=_record(proposal,max_bytes=self.max_record_bytes)
        except Exception as error:
            with self._condition:self._counts["rejected_metadata"]+=1;self._last_error=type(error).__name__
            return False
        if locally_represented:
            if record["ai_result"]["uncertainty"] < self.question_min_uncertainty:
                with self._condition:self._counts["already_locally_represented_skipped"]+=1
                return False
            # Voice-review candidates are not an adopted recognition answer.
            # Preserve the named AI suggestion, but never promote it to a label
            # or fabricate the unavailable original local class/confidence/box.
            record["ai_result"].update(status="ambiguous",object_class=None)
            record["live_eligible"]=False
            record,size=_safe_metadata(record,max_bytes=self.max_record_bytes)
        return self._enqueue_record(key,record,size)

    def _enqueue_record(self,key,record,size):
        """Bounded metadata admission shared by AI and separate local-question writers."""
        with self._condition:
            if self._closing:
                self._counts["rejected_after_close"]+=1;return False
            if key in self._seen:
                self._counts["duplicates_coalesced"]+=1;return False
            if len(self._seen)>=self.max_records or self._bytes+size>self.max_total_bytes:
                self._counts["write_budget_blocked"]+=1;return False
            try:self._queue.put_nowait((key,record,size))
            except Full:
                self._counts["queue_full_dropped"]+=1;return False
            self._seen.add(key);self._bytes+=size;self._counts["admitted"]+=1
            if self._thread is None:
                self._thread=threading.Thread(target=self._work,name="FocusBuddyAiDiscoveryMemory",daemon=True)
                try:self._thread.start()
                except Exception as error:
                    self._thread=None
                    self._queue.get_nowait();self._queue.task_done()
                    self._counts["worker_start_errors"]+=1;self._last_error=type(error).__name__
                    self._condition.notify_all();return False
            self._condition.notify_all()
        return True

    def _write_candidate(self,record,key):
        return self._store.add_candidate(record,import_key=key)

    @staticmethod
    def _record_reference(record,identifier):
        box=record.get("source_bbox_xyxy") or record.get("review_bbox_xyxy")
        return {"record_id":identifier,"origin_source":dict(record["source"]),
            "source_bbox_xyxy":list(box) if box else None,
            "source_box_kind":"source" if record.get("source_bbox_xyxy") else "review",
            "uncertainty":record["ai_result"]["uncertainty"],
            "candidate_class":record["ai_result"].get("candidate_class") or record["ai_result"].get("object_class")}

    def observe(self, registry_result):
        if not self.enabled: return self.stats()
        if not isinstance(registry_result,dict):
            with self._condition:self._counts["rejected_metadata"]+=1
            return self.stats()
        proposals=registry_result.get("source_proposals") or []
        if not isinstance(proposals,list):
            with self._condition:self._counts["rejected_metadata"]+=1
            return self.stats()
        for proposal in proposals[:128]:self.submit(proposal)
        if len(proposals)>128:
            with self._condition:self._counts["proposal_limit_dropped"]+=len(proposals)-128
        return self.stats()

    def _work(self):
        while not self._stop.is_set():
            try:key,record,size=self._queue.get(timeout=.05)
            except Empty:continue
            if self._stop.is_set():
                self._queue.task_done()
                with self._condition:self._counts["close_discarded_queued"]+=1;self._condition.notify_all()
                break
            with self._condition:self._active=1
            try:
                identifier=self._write_candidate(record,key)
                if not identifier:raise RuntimeError("Memory unavailable")
                with self._condition:
                    self._counts["storage_operations_succeeded"]+=1
                    self._recent[key]=identifier
                    self._recent_refs[key]=self._record_reference(record,identifier)
                    while len(self._recent)>16:
                        removed,_=self._recent.popitem(last=False);self._recent_refs.pop(removed,None)
            except Exception as error:
                with self._condition:self._counts["storage_errors"]+=1;self._last_error=type(error).__name__
            finally:
                self._queue.task_done()
                with self._condition:self._active=0;self._condition.notify_all()

    def stats(self):
        with self._condition:
            counts={key:self._counts[key] for key in ("admitted","duplicates_coalesced","rejected_metadata",
                "already_locally_represented_skipped","rejected_after_close","queue_full_dropped",
                "write_budget_blocked","proposal_limit_dropped","storage_operations_succeeded",
                "storage_errors","worker_start_errors","close_discarded_queued")}
            return {"schema_version":VERSION,"enabled":self.enabled,"logging_mode":self.logging_mode,
                "include_locally_represented_uncertain":self.include_locally_represented_uncertain,
                "status":"disabled" if not self.enabled else "closing" if self._closing else "enabled",
                **counts,"reserved_metadata_bytes":self._bytes,"max_records":self.max_records,
                "max_total_bytes":self.max_total_bytes,"queued":self._queue.qsize(),"active_write":self._active,
                "writer_alive":bool(self._thread and self._thread.is_alive()),"last_error_type":self._last_error,
                "recent_record_ids":list(self._recent.values()),
                "recent_record_refs":json.loads(json.dumps(list(self._recent_refs.values()))),
                "images_saved":0,"training_started":False,
                "baseline_memory_reads":0,"pseudo_labels_are_ground_truth":False}

    def flush(self, timeout=2.):
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Flush timeout must be finite and nonnegative")
        deadline=time.monotonic()+timeout
        with self._condition:
            while self._queue.unfinished_tasks or self._active:
                left=deadline-time.monotonic()
                if left<=0:return False
                self._condition.wait(left)
        return True

    def close(self, timeout=2., *, flush=True):
        if type(timeout) not in (int,float) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Close timeout must be finite and nonnegative")
        started=time.monotonic()
        with self._condition:self._closing=True
        flushed=self.flush(timeout) if flush else False
        self._stop.set()
        # Explicitly account for queued metadata left behind after a deadline;
        # no unbounded queue drain/retry can keep the application open.
        while True:
            try:self._queue.get_nowait()
            except Empty:break
            self._queue.task_done()
            with self._condition:self._counts["close_discarded_queued"]+=1
        if self._thread:self._thread.join(max(0.,timeout-(time.monotonic()-started)))
        result=self.stats();result.update(flushed=flushed,close_complete=not result["writer_alive"])
        return result
