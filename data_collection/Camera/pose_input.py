"""Optional person-box Pose input experiment with explicit coordinate mapping.

This module has no camera, model, tracking, or filesystem side effects. A crop
can reduce background but cannot recover detail absent from the source image.
YOLO boxes do not guarantee that extended/occluded hands are inside the box;
padding and boundary warnings expose that limitation rather than assuming it
away. Callers must compare this opt-in experiment against full-frame Pose.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any


INPUT_VERSION = "pose_input_v1"
SAFE_CROP_VERSION = "phase3_safe_person_crop_v1"
PADDING_FALLBACK_REASON = "person_crop_margin_clipped_full_frame"
SOURCE_BOUNDARY_FALLBACK_REASON = "person_crop_source_boundary_full_frame"
RETRY_NO_POSE_REASON = "crop_pose_unavailable"
RETRY_MISSING_WRIST_REASON = "crop_wrist_missing_or_unqualified"
RETRY_UPPER_LIMB_BOUNDARY_REASON = "crop_upper_limb_near_boundary"
RETRY_AMBIGUITY_REASON = "crop_pose_ambiguous"
RETRY_MAPPING_REASON = "crop_pose_mapping_unverified"
RETRY_TRANSFORM_REASON = "crop_transform_invalid"


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _person(detection: dict[str, Any]) -> bool:
    # The current YOLO interface always has class_name; class_id=0 is a
    # compatibility fallback for COCO outputs that omitted the name.
    name = str(detection.get("class_name", "")).strip().lower()
    return name == "person" or (not name and detection.get("class_id") == 0)


def _box(detection: dict[str, Any]) -> list[float] | None:
    values = detection.get("bbox_xyxy")
    if values is None:
        values = [detection.get("bbox_" + key) for key in ("x1", "y1", "x2", "y2")]
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        return None
    converted = [_finite(value) for value in values]
    if any(value is None for value in converted):
        return None
    return converted


def prepare_pose_input(frame: Any, yolo: dict[str, Any] | None, *,
                       mode: str = "full_frame", padding: float = 0.35,
                       min_person_confidence: float = 0.5,
                       min_crop_fraction: float = 0.15) -> tuple[Any, dict[str, Any]]:
    """Return unresized BGR pixels plus the source-to-input transform.

    ``padding`` is a fraction of person-box width/height added on EACH side.
    A crop requires exactly one current-frame person, sufficient confidence,
    and person-box width and height each >= ``min_crop_fraction`` of the frame.
    Missing, skipped, failed, ambiguous, malformed or tiny evidence falls back
    to the full frame. No previous box is reused. Coordinates use continuous
    image-width/image-height normalization and exclusive pixel-edge xyxy ROI.
    """
    if mode not in ("full_frame", "person_crop"):
        raise ValueError("Pose input mode must be full_frame or person_crop")
    for name, value in (("padding", padding),
                        ("min_person_confidence", min_person_confidence),
                        ("min_crop_fraction", min_crop_fraction)):
        number = _finite(value)
        if number is None or (name == "padding" and number < 0) or (
                name != "padding" and not 0 <= number <= 1):
            raise ValueError(name + " must be finite and within its valid range")
    shape = getattr(frame, "shape", ())
    if len(shape) != 3 or shape[2] != 3 or shape[0] < 1 or shape[1] < 1:
        raise ValueError("Pose input must be a nonempty three-channel BGR frame")
    height, width = int(shape[0]), int(shape[1])
    metadata = {
        "version": INPUT_VERSION, "requested_mode": mode, "actual_mode": "full_frame",
        "fallback_reason": "", "source_size": [width, height], "input_size": [width, height],
        "roi_xyxy": [0, 0, width, height], "roi_coordinate_convention": "pixel_edges_xyxy_exclusive",
        "padding_fraction_per_side": float(padding),
        "min_person_confidence": float(min_person_confidence),
        "min_crop_fraction": float(min_crop_fraction),
        "input_was_resized": False, "mirrored": False, "person_box_xyxy": None,
        "person_box_confidence": None, "requested_roi_xyxy": None,
        "person_count": None, "clipped_sides": [], "warnings": [],
        "boundary_margin_px": 2.0,
        "output_xy_space": "normalized_source_image",
        "model_xyz_space": "normalized_pose_input;z_relative_to_hip_midpoint",
        "z_policy": "z_and_model_z_retained_in_model_input_scale;image_z_is_approximate_width_rescaling_not_metres",
        "mapping": "x=(model_x*roi_width+roi_x1)/source_width;y=(model_y*roi_height+roi_y1)/source_height",
        "no_extra_crop_truncation": True,
        "extremities_containment_guaranteed": False,
    }

    def fallback(reason: str) -> tuple[Any, dict[str, Any]]:
        metadata["fallback_reason"] = reason
        return frame.copy(), metadata

    if mode == "full_frame":
        return frame.copy(), metadata
    if not isinstance(yolo, dict) or yolo.get("inference_status") != "OK":
        return fallback("current_yolo_unavailable")
    detections = yolo.get("raw_detections")
    if not isinstance(detections, (list, tuple)):
        return fallback("current_yolo_unavailable")
    people = [detection for detection in detections if isinstance(detection, dict) and _person(detection)]
    metadata["person_count"] = len(people)
    if not people:
        return fallback("no_person")
    if len(people) != 1:
        return fallback("multiple_people")
    detection = people[0]
    confidence = _finite(detection.get("confidence"))
    metadata["person_box_confidence"] = confidence
    if confidence is None or not min_person_confidence <= confidence <= 1:
        return fallback("person_low_confidence")
    box = _box(detection)
    metadata["person_box_xyxy"] = box
    if box is None:
        return fallback("person_box_invalid")
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0 or x2 > width or y2 > height:
        return fallback("person_box_invalid")
    box_width, box_height = x2 - x1, y2 - y1
    if box_width < max(2.0, width * min_crop_fraction) or box_height < max(2.0, height * min_crop_fraction):
        return fallback("person_box_too_small")
    requested = [x1 - padding * box_width, y1 - padding * box_height,
                 x2 + padding * box_width, y2 + padding * box_height]
    metadata["requested_roi_xyxy"] = requested
    bounds = [max(0, math.floor(requested[0])), max(0, math.floor(requested[1])),
              min(width, math.ceil(requested[2])), min(height, math.ceil(requested[3]))]
    metadata["clipped_sides"] = [name for name, clipped in (
        ("left", requested[0] < 0), ("top", requested[1] < 0),
        ("right", requested[2] > width), ("bottom", requested[3] > height)) if clipped]
    if metadata["clipped_sides"]:
        metadata["warnings"].append("padding_clipped_by_source_frame")
    if x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1:
        metadata["warnings"].append("person_box_touches_source_boundary")
    if bounds == [0, 0, width, height]:
        return fallback("expanded_box_covers_full_frame")
    left, top, right, bottom = bounds
    metadata.update(actual_mode="person_crop", roi_xyxy=bounds,
                    input_size=[right - left, bottom - top],
                    no_extra_crop_truncation=False)
    metadata["warnings"].append("person_box_padding_cannot_guarantee_extended_or_occluded_hands")
    return frame[top:bottom, left:right].copy(), metadata


def prepare_safe_pose_input(frame: Any, yolo: dict[str, Any] | None, *,
                            mode: str = "person_crop", padding: float = 0.35,
                            min_person_confidence: float = 0.5,
                            min_crop_fraction: float = 0.15) -> tuple[Any, dict[str, Any]]:
    """Phase 3 crop policy without changing the historical crop experiment.

    The existing crop candidate and mapping are reused. If source boundaries
    prevent retaining the requested margin, keep all available source pixels
    instead of removing further pixels. This is not a claim that hands outside
    the camera image can be recovered or that person boxes contain every hand.
    Missing/ambiguous person evidence retains the original explicit fallback.
    """
    pixels, metadata = prepare_pose_input(
        frame, yolo, mode=mode, padding=padding,
        min_person_confidence=min_person_confidence,
        min_crop_fraction=min_crop_fraction)
    metadata.update(safe_crop_policy=SAFE_CROP_VERSION,
                    candidate_roi_xyxy=deepcopy(metadata["roi_xyxy"]),
                    candidate_input_size=deepcopy(metadata["input_size"]),
                    candidate_actual_mode=metadata["actual_mode"],
                    candidate_fallback_reason=metadata["fallback_reason"])
    if metadata["actual_mode"] != "person_crop":
        return pixels, metadata
    reason = (PADDING_FALLBACK_REASON if metadata["clipped_sides"] else
              SOURCE_BOUNDARY_FALLBACK_REASON if
              "person_box_touches_source_boundary" in metadata["warnings"] else None)
    if reason is None:
        return pixels, metadata
    width, height = metadata["source_size"]
    metadata.update(actual_mode="full_frame", input_size=[width, height],
                    roi_xyxy=[0, 0, width, height], fallback_reason=reason,
                    no_extra_crop_truncation=True)
    metadata["warnings"].append("safe_policy_uses_all_available_source_pixels")
    return frame.copy(), metadata


def pose_needs_full_frame_retry(mapped_pose: dict[str, Any],
                               metadata: dict[str, Any]) -> str | None:
    """Return a reason for one same-frame full-image retry, or ``None``.

    Only a current person-crop observation is inspected. No landmarks are
    changed, cached or invented. A missing/unqualified wrist does not prove a
    crop error, so the reason says uncertainty rather than claiming truncation.
    The caller owns the optional retry and must retain the original crop result
    and both timings. A full-frame observation never requests another retry.
    """
    if metadata.get("actual_mode") != "person_crop":
        return None
    if not isinstance(mapped_pose, dict) or mapped_pose.get("status") != "OK":
        return RETRY_NO_POSE_REASON
    mapping = mapped_pose.get("config", {}).get("pose_input", {})
    if mapping.get("coordinates_mapped") is not True:
        return RETRY_MAPPING_REASON
    try:
        width, height = metadata["source_size"]
        left, top, right, bottom = metadata["roi_xyxy"]
        if not (width > 0 and height > 0 and 0 <= left < right <= width and
                0 <= top < bottom <= height):
            return RETRY_TRANSFORM_REASON
        margin = _finite(metadata.get("boundary_margin_px", 2.0))
        if margin is None or margin < 0:
            return RETRY_TRANSFORM_REASON
    except (KeyError, TypeError, ValueError, OverflowError):
        return RETRY_TRANSFORM_REASON
    points: dict[int, dict[str, Any]] = {}
    identities = set()
    for point in mapped_pose.get("landmarks") or ():
        if not isinstance(point, dict):
            continue
        identifier, pose_index = point.get("landmark_id"), point.get("pose_index", 0)
        if pose_index != 0:
            return RETRY_AMBIGUITY_REASON
        # Pose already provides coarse pinky/index/thumb points (17..22).
        # A wrist inside the crop does not imply an extended hand is inside it.
        # Missing fingertips alone never request a retry or invent a position.
        if identifier not in (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22):
            continue
        if identifier in identities:
            return RETRY_AMBIGUITY_REASON
        identities.add(identifier)
        points[identifier] = point
    if mapped_pose.get("pose_count", 1) not in (None, 0, 1):
        return RETRY_AMBIGUITY_REASON
    for identifier in (15, 16):
        point = points.get(identifier)
        if point is None:
            return RETRY_MISSING_WRIST_REASON
        try:
            x, y = _finite(point.get("x")), _finite(point.get("y"))
        except OverflowError:
            return RETRY_MISSING_WRIST_REASON
        qualified = point.get("score_qualified", point.get("reliable")) is True
        if not qualified or x is None or y is None:
            return RETRY_MISSING_WRIST_REASON
    for point in points.values():
        if point.get("score_qualified", point.get("reliable")) is not True:
            continue
        try:
            x, y = _finite(point.get("x")), _finite(point.get("y"))
        except OverflowError:
            return RETRY_UPPER_LIMB_BOUNDARY_REASON
        if x is None or y is None:
            return RETRY_UPPER_LIMB_BOUNDARY_REASON
        distance = min(x * width - left, y * height - top,
                       right - x * width, bottom - y * height)
        if distance <= margin or point.get("crop_boundary_suspected"):
            return RETRY_UPPER_LIMB_BOUNDARY_REASON
    return None


def map_pose_to_frame(observation: dict[str, Any], metadata: dict[str, Any]) -> dict[str, Any]:
    """Preserve input-space predictions and derive source-image x/y.

    x/y become source-normalized coordinates for the existing preview/Motion
    interface. Original model_x/y/z are always retained. z itself remains the
    model's relative input-space estimate; image_z is only an approximate
    width-scale conversion, not a measured depth. World estimates are copied
    unchanged. No result is clamped, interpolated, mirrored or anatomically
    corrected. A second mapping is rejected to expose accidental double scaling.
    """
    if observation.get("config", {}).get("pose_input", {}).get("coordinates_mapped"):
        raise ValueError("Pose observation has already been mapped to the source image")
    source_width, source_height = metadata["source_size"]
    left, top, right, bottom = metadata["roi_xyxy"]
    roi_width, roi_height = right - left, bottom - top
    if source_width <= 0 or source_height <= 0 or roi_width <= 0 or roi_height <= 0:
        raise ValueError("Pose mapping requires positive source and ROI dimensions")
    if not (0 <= left < right <= source_width and 0 <= top < bottom <= source_height):
        raise ValueError("Pose ROI must be inside the source frame")
    if list(metadata["input_size"]) != [roi_width, roi_height]:
        raise ValueError("Pose input dimensions must match its unresized ROI")
    result = deepcopy(observation)
    configuration = deepcopy(metadata)
    configuration["coordinates_mapped"] = True
    result.setdefault("config", {})["pose_input"] = configuration
    for point in result.get("landmarks") or ():
        for axis in ("x", "y", "z"):
            point["model_" + axis] = point.get(axis)
        model_x, model_y, model_z = (_finite(point.get("model_" + axis)) for axis in ("x", "y", "z"))
        point["x"] = None if model_x is None else (left + model_x * roi_width) / source_width
        point["y"] = None if model_y is None else (top + model_y * roi_height) / source_height
        point["image_z"] = None if model_z is None else model_z * roi_width / source_width
        distance = None if model_x is None or model_y is None else min(
            model_x * roi_width, model_y * roi_height,
            (1 - model_x) * roi_width, (1 - model_y) * roi_height)
        point["input_boundary_distance_px"] = distance
        point["crop_boundary_suspected"] = bool(metadata["actual_mode"] == "person_crop" and
                                                distance is not None and
                                                distance <= metadata.get("boundary_margin_px", 2.0))
    return result
