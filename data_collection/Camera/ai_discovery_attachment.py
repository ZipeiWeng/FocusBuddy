"""Pure current-frame projection of validated discovery evidence.

This does not change engine tracks/cache, local detections, thresholds or models.
It only attaches already-validated AI evidence to a unique public local entity.
"""
from collections import Counter
from copy import deepcopy
import math
import re

if __package__:
    from .verification_comparison import (
        _box, _current_ai_discovery, _identity_accepted, _identity_authority,
        _is_ai_discovery, _overlap_iou,
    )
else:
    from verification_comparison import (
        _box, _current_ai_discovery, _identity_accepted, _identity_authority,
        _is_ai_discovery, _overlap_iou,
    )


def _candidate_valid(item, meta):
    if not isinstance(item, dict) or not _is_ai_discovery(item):
        return False
    if any(not isinstance(item.get(key), str) or not item[key] for key in ("track_id", "generation")):
        return False
    width, height = meta.get("frame_width"), meta.get("frame_height")
    digest, sample = meta.get("source_frame_sha256"), meta.get("sample_id")
    if (type(width) is not int or type(height) is not int or min(width, height) < 1 or
            not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        return False
    uncertainty = (item.get("object_identity") or {}).get("uncertainty")
    if type(uncertainty) not in (int, float) or not math.isfinite(uncertainty) or not 0 <= uncertainty <= .3:
        return False
    return _current_ai_discovery(item, meta, digest, sample, width, height)


def _current_object(item, meta):
    if not isinstance(item, dict):
        return False
    box = _box(item)
    width, height = meta.get("frame_width"), meta.get("frame_height")
    return (item.get("scope") in (None, "object") and box is not None and
            type(width) is int and type(height) is int and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height and
            all(item.get(key, value) == value for key, value in (
                ("session_id", meta.get("session_id")), ("frame_id", meta.get("frame_id")),
                ("sample_id", meta.get("sample_id")), ("source_frame_sha256", meta.get("source_frame_sha256")))))


def _protected(existing, candidate):
    identity = existing.get("object_identity") or {}
    if (_identity_authority(identity) == "verified" or identity.get("label_verification") in
            ("USER_OR_HUMAN_VERIFIED", "HUMAN_VERIFIED", "USER_CONFIRMED")):
        return True
    if _identity_accepted(existing) and _identity_authority(identity) == "ai":
        # Frame ordering is shared across the same session. Equal origins from
        # different requests are ambiguous, so never choose one by list order.
        origin = existing.get("origin_source") or {}
        previous = [origin.get("frame_id"), existing.get("cache_frame_id"),
                    (existing.get("last_ai_result") or {}).get("frame_id"), identity.get("source_frame_id")]
        previous = [value for value in previous if type(value) is int]
        source_frame = (candidate.get("origin_source") or {})["frame_id"]
        if not previous or max(previous) >= source_frame:
            return True
    return False


def merge_discovery_objects(existing_objects, discovered, meta):
    """Return new public objects; ambiguous/stale evidence leaves inputs intact.

    Dimensions and pixel digest come from the current capture metadata. The
    registry has already verified those pixels; this pure helper has no image,
    camera, worker, API, database or filesystem access.
    """
    original = list(existing_objects or [])
    merged = deepcopy(original)
    if not isinstance(meta, dict) or not isinstance(discovered, dict):
        return merged
    candidates = [item for item in discovered.get("attachment_candidates") or []
                  if _candidate_valid(item, meta) and item.get("attachment_status") == "UNIQUE_LOCAL_MATCH"]
    counts = Counter(item.get("matched_local_track_id") for item in candidates
                     if isinstance(item.get("matched_local_track_id"), str))
    ids = Counter(item.get("track_id") for item in candidates)
    append = []
    for candidate in candidates:
        target_id = candidate.get("matched_local_track_id")
        generation = candidate.get("matched_local_generation")
        if target_id is not None and not isinstance(target_id, str):
            continue
        if ids[candidate.get("track_id")] != 1 or (target_id is not None and counts[target_id] != 1):
            continue
        named = [(index, item) for index, item in enumerate(original)
                 if isinstance(item, dict) and item.get("track_id") == target_id] if target_id is not None else []
        overlaps = [(index, item) for index, item in enumerate(original)
                    if _current_object(item, meta) and _overlap_iou(_box(item), _box(candidate)) >= .65]
        if not named:
            # An independent validated discovery may align with raw detections
            # in the common selector. Do not manufacture an absent local track.
            if not overlaps:
                append.append(candidate)
            continue
        if (len(named) != 1 or not isinstance(target_id, str) or not target_id or
                not isinstance(generation, str) or not generation):
            continue
        index, existing = named[0]
        if (not _current_object(existing, meta) or existing.get("generation") != generation or
                len(overlaps) != 1 or overlaps[0][0] != index or _protected(existing, candidate)):
            continue
        adopted = deepcopy(candidate)
        adopted.update(track_id=target_id, generation=generation, bbox_xyxy=list(_box(existing)),
            discovery_track_id=candidate.get("track_id"), discovery_generation=candidate.get("generation"),
            object_class=candidate["object_identity"]["object_class"], status=candidate["object_identity"]["status"],
            discovery_attachment={"policy": "unique_current_id_generation_iou_v1", "iou": _overlap_iou(_box(existing), _box(candidate)),
                "tracked_bbox_xyxy": deepcopy(candidate["bbox_xyxy"]), "is_ground_truth": False})
        # Preserve public engine evidence and operational metadata for auditing.
        # The authoritative current identity is the validated discovery above.
        merged[index] = {**deepcopy(existing), **adopted}
    append += [item for item in discovered.get("objects") or [] if _candidate_valid(item, meta)]
    append_counts = Counter(item.get("track_id") for item in append)
    for position, item in enumerate(append):
        if append_counts[item.get("track_id")] != 1:
            continue
        if any(position != index and _overlap_iou(_box(item), _box(other)) >= .65 for index, other in enumerate(append)):
            continue
        if any(isinstance(other, dict) and (other.get("track_id") == item.get("track_id") or
                (_current_object(other, meta) and _overlap_iou(_box(other), _box(item)) >= .65)) for other in merged):
            continue
        merged.append(deepcopy(item))
    return merged
