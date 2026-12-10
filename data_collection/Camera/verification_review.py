"""Bounded RAM source-frame review; no camera, files, credentials or network.

An asynchronous scene annotation belongs to its original pixels, not whichever
frame happens to be displayed when it arrives. This buffer supplies a matched
before/after packet while the independent camera capture continues normally.
"""
from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import math
import time


class ReviewedFrameBuffer:
    def __init__(self, *, max_frames=300, max_bytes=64*1024*1024, clock=time.monotonic):
        for value in (max_frames, max_bytes):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Review buffer limits must be positive integers")
        self.max_frames, self.max_bytes, self.clock = max_frames, max_bytes, clock
        self._frames, self._bytes = OrderedDict(), 0
        self._reviewed, self._annotation, self._reviewed_at = None, None, None
        self._seen = OrderedDict()
        self._active_sources = {}
        self._incoming_sources = set()
        self._session = None
        self.status = "waiting_for_full_frame_annotation"

    @staticmethod
    def _identity(meta):
        visual = meta.get("visual_observation") or {}
        return (meta.get("session_id"), meta.get("frame_id"), meta.get("sample_id") or visual.get("sample_id"))

    @staticmethod
    def _annotation_from_event(event):
        if not isinstance(event, dict) or event.get("event_type") != "verification_result":
            return None
        if isinstance(event.get("scene_annotation"), dict):
            return event["scene_annotation"]
        if event.get("image_scope") != "full_frame":
            return None
        return {**{key: event.get(key) for key in (
            "request_id", "session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256", "image_scope")},
            "result": deepcopy(event.get("result") or {})}

    def _sync_active_sources(self, verification):
        # Complete, public request identities from the engine; never infer a
        # source from a current track position or retain request image copies.
        active = {}
        for request in verification.get("active_requests") or []:
            if not isinstance(request, dict) or request.get("image_scope") != "full_frame":
                continue
            key = self._identity(request)
            digest, request_id = request.get("source_frame_sha256"), request.get("request_id")
            if (any(value is None for value in key) or key[0] != self._session or
                    not isinstance(request_id, str) or not request_id or
                    not isinstance(digest, str) or len(digest) != 64 or
                    request.get("stage") not in ("in_flight", "queued")):
                continue
            active[request_id] = (key, digest, request["stage"])
        self._active_sources = active

    def _retention_priority(self, key):
        source = self._frames[key]
        digest = source["meta"]["source_frame_sha256"]
        priorities = [4 if stage == "in_flight" else 3 for identity, expected, stage
                      in self._active_sources.values() if identity == key and expected == digest]
        if ((key, digest) in self._incoming_sources and (self._reviewed is None or
                source["meta"].get("received_monotonic", 0) >=
                self._reviewed["meta"].get("received_monotonic", 0))):
            priorities.append(2)
        if source is self._reviewed:
            priorities.append(1)
        return max(priorities, default=0)

    def _unavailable_source_count(self):
        return sum(key not in self._frames or self._frames[key]["meta"]["source_frame_sha256"] != digest
                   for key, digest in {(identity, digest) for identity, digest, _ in self._active_sources.values()})

    def _remember(self, packet):
        import numpy as np
        original, meta = packet.get("original"), packet.get("meta") or {}
        if (not isinstance(original, np.ndarray) or original.dtype != np.uint8 or original.ndim != 3 or
                original.shape[2] != 3):
            raise ValueError("Review source must be original uint8 BGR pixels")
        key = self._identity(meta)
        if any(value is None for value in key):
            raise ValueError("Review source requires session/frame/sample identity")
        if self._session != key[0]:
            self.clear()
            self._session = key[0]
        digest = hashlib.sha256(original.tobytes()).hexdigest()
        if meta.get("source_frame_sha256") != digest:
            raise ValueError("Review source pixels do not match SHA256")
        # Arrays account for the dominant memory. Never retain annotated frames,
        # per-frame scene histories, or recursively copied verification snapshots.
        source_meta = {k: deepcopy(v) for k, v in meta.items() if k != "visual_observation"}
        source_meta["sample_id"] = key[2]
        source_meta["visual_observation"] = deepcopy({k: v for k, v in (meta.get("visual_observation") or {}).items()
                                                     if k != "verification"})
        source = {"original": original.copy(), "meta": source_meta,
                  "outputs": {slot: deepcopy({k: v for k, v in output.items() if k != "annotated_frame"})
                              for slot, output in (packet.get("outputs") or {}).items()}, "comparison": None}
        previous = self._frames.pop(key, None)
        if previous is not None:
            self._bytes -= previous["original"].nbytes
        self._frames[key] = source
        if previous is not None and previous is self._reviewed:
            self._reviewed = source
        self._bytes += source["original"].nbytes
        while self._frames and (len(self._frames) > self.max_frames or self._bytes > self.max_bytes):
            # Never increase the hard caps. Under pressure prefer in-flight
            # sources, queued sources, incoming results, then the newest review.
            removed_key = min(self._frames, key=self._retention_priority)
            removed = self._frames.pop(removed_key)
            self._bytes -= removed["original"].nbytes
            if removed is self._reviewed:
                self._reviewed = self._annotation = self._reviewed_at = None
                self.status = "reviewed_source_expired_from_bounded_buffer"
        if self._unavailable_source_count():
            self.status = "pending_source_unavailable_within_memory_cap"

    def observe(self, packet):
        verification = ((packet.get("meta") or {}).get("visual_observation") or {}).get("verification") or {}
        session = self._identity(packet.get("meta") or {})[0]
        if self._session != session:
            self.clear()
            self._session = session
        self._sync_active_sources(verification)
        candidates = [self._annotation_from_event(event) for event in verification.get("events") or []]
        # The latest snapshot also works if an event was consumed by another
        # observer; request IDs prevent it being reapplied each camera frame.
        candidates.append(verification.get("scene_annotation"))
        self._incoming_sources = {(self._identity(item), item.get("source_frame_sha256"))
            for item in candidates if isinstance(item, dict) and item.get("image_scope") == "full_frame"
            and (item.get("result") or item).get("status") not in ("error", "unavailable")}
        try:
            self._remember(packet)
            self.record_annotations(candidates)
        finally:
            self._incoming_sources.clear()
        return self.state()

    def record_annotations(self, annotations):
        for annotation in annotations or []:
            if not isinstance(annotation, dict) or annotation.get("image_scope") != "full_frame":
                continue
            request_id = annotation.get("request_id")
            if isinstance(request_id, str):
                self._active_sources.pop(request_id, None)
            if not isinstance(request_id, str) or not request_id or request_id in self._seen:
                continue
            self._seen[request_id] = None
            while len(self._seen) > self.max_frames*2:
                self._seen.popitem(last=False)
            key = self._identity(annotation)
            source = self._frames.get(key)
            if source is None or source["meta"]["source_frame_sha256"] != annotation.get("source_frame_sha256"):
                self.status = "source_evicted_or_hash_mismatch"
                continue
            result = annotation.get("result") or annotation
            if result.get("status") in ("error", "unavailable"):
                self.status = "annotation_unavailable"
                continue
            if (self._annotation is not None and self._annotation.get("session_id") == key[0] and
                    source["meta"].get("received_monotonic", 0) < self._reviewed["meta"].get("received_monotonic", 0)):
                # Out-of-order API completion must not move review backwards.
                continue
            self._reviewed, self._annotation = source, deepcopy(annotation)
            self._reviewed_at = self.clock()
            self.status = "reviewed_source_available"

    def select(self, current, *, reviewed=True):
        if not reviewed or self._reviewed is None:
            if reviewed and self.status in ("pending_source_unavailable_within_memory_cap",
                    "source_evicted_or_hash_mismatch", "reviewed_source_expired_from_bounded_buffer"):
                return {**current, "meta": {**current.get("meta", {}), "review_buffer_status": self.status}}
            return current
        source, annotation = self._reviewed, self._annotation
        live_meta = current.get("meta") or {}
        if source["meta"].get("session_id") != live_meta.get("session_id"):
            return current
        meta = deepcopy(source["meta"])
        now = self.clock()
        elapsed = now - self._reviewed_at
        received = meta.get("received_monotonic")
        source_age = (now - received if isinstance(received, (int, float)) and not isinstance(received, bool)
                      and math.isfinite(received) else None)
        meta.update(reviewed_source_frame=True, live_frame_id=live_meta.get("frame_id"),
                    review_age_seconds=round(max(0., elapsed), 3) if math.isfinite(elapsed) else None,
                    source_age_seconds=round(max(0., source_age), 3) if source_age is not None and math.isfinite(source_age) else None)
        visual = meta["visual_observation"]
        current_verification = (live_meta.get("visual_observation") or {}).get("verification") or {}
        visual["verification"] = {
            **{key: annotation.get(key) for key in ("session_id", "frame_id", "sample_id", "timestamp_utc")},
            "status": "source_frame_result", "image_scope": "full_frame", "objects": [], "events": [],
            "scene_annotation": deepcopy(annotation), "backend": current_verification.get("backend", "off"),
            "api_configuration": deepcopy(current_verification.get("api_configuration") or {}),
            "stats": deepcopy(current_verification.get("stats") or {}),
        }
        return {"original": source["original"], "outputs": source["outputs"], "meta": meta, "comparison": None}

    def state(self):
        return {"status": self.status, "buffered_frames": len(self._frames), "buffer_bytes": self._bytes,
                "pending_source_frames": len({key for key, _, _ in self._active_sources.values()}),
                "unavailable_source_frames": self._unavailable_source_count(),
                "reviewed_frame_id": self._annotation.get("frame_id") if self._annotation else None}

    def clear(self):
        self._frames.clear()
        self._bytes = 0
        self._reviewed = self._annotation = self._reviewed_at = None
        self._seen.clear()
        self._active_sources.clear()
        self._incoming_sources.clear()
        self._session = None
        self.status = "waiting_for_full_frame_annotation"
