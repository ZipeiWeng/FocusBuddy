"""Current-frame screen candidates with a cautious 2-D head-direction cue.

This module selects existing YOLO boxes. It does not recognise a work activity,
measure eye gaze, replace an object's class, run another model, or save pixels.
An opposite/unknown direction lowers selection priority, never refutes a class.
"""
from __future__ import annotations

import hashlib
import math
from numbers import Integral


VERSION = "dynamic_screen_roi_v1"
SCREEN_CLASSES = frozenset(("tv", "television", "laptop", "monitor", "computer monitor",
                            "screen", "display", "computer screen", "laptop computer"))


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def _box(item, width, height):
    raw = item.get("bbox_xyxy")
    if raw is None:
        raw = [item.get("bbox_" + name) for name in ("x1", "y1", "x2", "y2")]
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    values = [_number(value) for value in raw]
    if any(value is None for value in values):
        return None
    x1, y1, x2, y2 = values
    return values if 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height else None


def _clip_polygon(polygon, width, height):
    """Clip a source-edge-coordinate polygon to the current image rectangle."""
    values = polygon
    for axis, boundary, lower in ((0, 0., True), (0, float(width), False),
                                  (1, 0., True), (1, float(height), False)):
        if not values:
            break
        clipped = []
        previous = values[-1]
        previous_inside = previous[axis] >= boundary if lower else previous[axis] <= boundary
        for point in values:
            inside = point[axis] >= boundary if lower else point[axis] <= boundary
            if inside != previous_inside:
                ratio = (boundary-previous[axis])/(point[axis]-previous[axis])
                clipped.append([previous[i]+ratio*(point[i]-previous[i]) for i in (0, 1)])
            if inside:
                clipped.append(list(point))
            previous, previous_inside = point, inside
        values = clipped
    clean = []
    for point in values:
        point = [min(float(width), max(0., point[0])), min(float(height), max(0., point[1]))]
        if not clean or math.dist(point, clean[-1]) > 1e-7:
            clean.append(point)
    if len(clean) > 1 and math.dist(clean[0], clean[-1]) < 1e-7:
        clean.pop()
    return clean


class ScreenROISelector:
    def __init__(self, min_confidence=.90, *, padding=.12, max_angle_degrees=70.,
                 min_direction_pixels=3., frontal_ear_span_ratio=.15,
                 head_cone_half_angle_degrees=35., head_extent_fraction=.6):
        if _number(min_confidence) is None or not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be in (0,1]")
        if _number(padding) is None or not 0 <= padding <= 1:
            raise ValueError("Screen padding must be in [0,1]")
        if _number(max_angle_degrees) is None or not 0 < max_angle_degrees < 90:
            raise ValueError("Screen direction cone must be in (0,90) degrees")
        if _number(min_direction_pixels) is None or min_direction_pixels <= 0:
            raise ValueError("Minimum apparent direction must be positive")
        if _number(frontal_ear_span_ratio) is None or not 0 <= frontal_ear_span_ratio <= 1:
            raise ValueError("Frontal ambiguity ratio must be in [0,1]")
        if _number(head_cone_half_angle_degrees) is None or not 0 < head_cone_half_angle_degrees < 85:
            raise ValueError("Head-context cone half-angle must be in (0,85) degrees")
        if _number(head_extent_fraction) is None or not 0 < head_extent_fraction <= 2:
            raise ValueError("Head-context extent must be in (0,2] image diagonals")
        self.config = {"min_confidence": float(min_confidence), "padding": float(padding),
            "max_angle_degrees": float(max_angle_degrees), "min_direction_pixels": float(min_direction_pixels),
            "frontal_ear_span_ratio": float(frontal_ear_span_ratio),
            "head_cone_half_angle_degrees": float(head_cone_half_angle_degrees),
            "head_extent_fraction": float(head_extent_fraction),
            "direction_is_2d_apparent_head_cue": True, "is_eye_gaze": False,
            "is_task_or_activity_inference": False, "fixed_workspace_coordinates": False,
            "coordinate_convention": "source_pixel_edges_xyxy_exclusive", "higher_priority_first": True}

    @staticmethod
    def _unknown(reason):
        return {"status": "UNKNOWN", "origin_xy": None, "vector_xy": None,
                "supporting_landmark_ids": [], "reliability": "UNKNOWN", "reason": reason,
                "is_eye_gaze": False, "anatomical_sides_are_not_screen_sides": True}

    @staticmethod
    def _unknown_context(reason, identity=None):
        return {**(identity or {}), "status": "UNKNOWN", "roi_xyxy": None, "polygon_xy": [],
                "scope": "head_direction_context", "reason": reason, "is_eye_gaze": False,
                "is_working_area_confirmation": False, "roi_scope_is_heuristic": True,
                "field_of_view_is_calibrated": False}

    def _head_context(self, head, identity, width, height):
        if head["status"] != "APPROXIMATE":
            return self._unknown_context(head["reason"], identity)
        origin, direction = head["origin_xy"], head["vector_xy"]
        extent = math.hypot(width, height)*self.config["head_extent_fraction"]
        half_width = extent*math.tan(math.radians(self.config["head_cone_half_angle_degrees"]))
        endpoint = [origin[i]+direction[i]*extent for i in (0, 1)]
        perpendicular = [-direction[1], direction[0]]
        requested = [list(origin), [endpoint[i]+perpendicular[i]*half_width for i in (0, 1)],
                     [endpoint[i]-perpendicular[i]*half_width for i in (0, 1)]]
        polygon = _clip_polygon(requested, width, height)
        area = abs(sum(polygon[i][0]*polygon[(i+1) % len(polygon)][1]-
                       polygon[(i+1) % len(polygon)][0]*polygon[i][1] for i in range(len(polygon))))/2 if polygon else 0.
        if len(polygon) < 3 or area < 1.:
            return self._unknown_context("forward_context_outside_source", identity)
        bounds = [max(0, math.floor(min(point[0] for point in polygon))),
                  max(0, math.floor(min(point[1] for point in polygon))),
                  min(width, math.ceil(max(point[0] for point in polygon))),
                  min(height, math.ceil(max(point[1] for point in polygon)))]
        return {**identity, "status": "APPROXIMATE_CONTEXT", "scope": "head_direction_context",
                "roi_xyxy": bounds, "polygon_xy": polygon, "origin_xy": list(origin),
                "vector_xy": list(direction), "extent_pixels": extent,
                "cone_half_angle_degrees": self.config["head_cone_half_angle_degrees"],
                "source_boundary_clipped": any(not 0 <= point[0] <= width or not 0 <= point[1] <= height for point in requested),
                "head_direction_status": head["status"], "head_support": head["reliability"],
                "is_eye_gaze": False, "is_working_area_confirmation": False,
                "roi_scope_is_heuristic": True, "field_of_view_is_calibrated": False,
                "reason": "dynamic_apparent_2d_forward_context_not_a_detected_object"}

    @staticmethod
    def _point(points, identifier, width, height):
        matches = [point for point in points if isinstance(point, dict) and
                   point.get("landmark_id") == identifier and not isinstance(point.get("landmark_id"), bool)
                   and point.get("pose_index", 0) == 0]
        if len(matches) != 1:
            return None
        point = matches[0]
        if (point.get("reliable") is not True or point.get("reliability_status") != "RELIABLE"
                or point.get("score_qualified") is False or point.get("reliability_reasons")):
            return None
        for axis in ("x", "y", "analysis_x", "analysis_y"):
            number = _number(point.get(axis))
            if number is None or not 0 <= number < 1:
                return None
        return [float(point["analysis_x"]) * width, float(point["analysis_y"]) * height]

    def _head_direction(self, pose, meta, width, height, digest):
        if not isinstance(pose, dict) or pose.get("status") != "OK":
            return self._unknown("current_pose_unavailable")
        config = pose.get("config") or {}
        if (config.get("source_frame_id") != meta["frame_id"] or
                not isinstance(config.get("source_frame_id"), Integral) or
                isinstance(config.get("source_frame_id"), bool) or
                config.get("source_session_id") != meta["session_id"] or
                config.get("source_frame_sha256") != digest):
            return self._unknown("pose_source_identity_or_pixels_mismatch")
        if config.get("reliability_enabled") is not True:
            return self._unknown("pose_reliability_not_enabled")
        size = (config.get("pose_input") or {}).get("source_size")
        if size is not None and list(size) != [width, height]:
            return self._unknown("pose_source_dimensions_mismatch")
        if (pose.get("pose_count", 1) != 1 or config.get("scene_ambiguity") or meta.get("scene_ambiguity")
                or pose.get("reliability_status") in ("UNKNOWN", "AMBIGUOUS")
                or meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED"):
            return self._unknown("pose_or_scene_ambiguous")
        points = pose.get("landmarks") or []
        if any(isinstance(point, dict) and point.get("pose_index", 0) != 0 for point in points):
            return self._unknown("pose_count_ambiguous")
        nose = self._point(points, 0, width, height)
        ears = [(identifier, self._point(points, identifier, width, height)) for identifier in (7, 8)]
        ears = [(identifier, position) for identifier, position in ears if position is not None]
        if nose is None or not ears:
            return self._unknown("reliable_nose_or_ear_missing")
        centre = [sum(position[axis] for _, position in ears)/len(ears) for axis in (0, 1)]
        delta = [nose[axis]-centre[axis] for axis in (0, 1)]
        length = math.hypot(*delta)
        ear_span = math.dist(ears[0][1], ears[1][1]) if len(ears) == 2 else 0.
        lateral_gate = max(self.config["min_direction_pixels"], self.config["frontal_ear_span_ratio"] * ear_span)
        # Nose height relative to ears has an anatomical offset even in a
        # frontal face. A near-vertical projection alone cannot establish gaze.
        if length < self.config["min_direction_pixels"] or abs(delta[0]) < lateral_gate:
            return self._unknown("frontal_or_vertical_projection_ambiguous")
        return {"status": "APPROXIMATE", "origin_xy": nose,
                "vector_xy": [value/length for value in delta],
                "raw_nose_from_ears_xy": delta, "ear_centre_xy": centre,
                "supporting_landmark_ids": [0] + [identifier for identifier, _ in ears],
                "reliability": "TWO_EAR_SUPPORT" if len(ears) == 2 else "SINGLE_EAR_SUPPORT",
                "reason": "apparent_2d_nose_from_ear_projection",
                "is_eye_gaze": False, "anatomical_sides_are_not_screen_sides": True}

    def observe(self, frame, meta, yolo, pose):
        meta = meta if isinstance(meta, dict) else {}
        result = {"version": VERSION, "status": "UNAVAILABLE", "rois": [],
                  "head_direction": self._unknown("current_frame_unavailable"), "reasons": [],
                  "head_roi": self._unknown_context("current_frame_unavailable"),
                  "config": dict(self.config)}
        shape = getattr(frame, "shape", ())
        if len(shape) < 2 or min(shape[:2]) <= 0 or not callable(getattr(frame, "tobytes", None)):
            result["reasons"] = ["invalid_current_frame"]
            return result
        height, width = int(shape[0]), int(shape[1])
        digest = hashlib.sha256(frame.tobytes()).hexdigest()
        identity = {key: meta.get(key) for key in ("session_id", "frame_id", "sample_id", "timestamp_utc")}
        identity["source_frame_sha256"] = digest
        result.update(identity, frame_width=width, frame_height=height)
        result["head_roi"] = self._unknown_context("invalid_current_source_metadata", identity)
        if (not isinstance(meta.get("session_id"), str) or not meta["session_id"] or
                not isinstance(meta.get("frame_id"), Integral) or isinstance(meta["frame_id"], bool)
                or meta["frame_id"] < 0 or meta.get("camera_status", "CONNECTED") != "CONNECTED"
                or meta.get("source_frame_sha256", digest) != digest
                or (meta.get("frame_width", width), meta.get("frame_height", height)) != (width, height)):
            result["reasons"] = ["invalid_current_source_metadata"]
            return result
        result["head_direction"] = self._head_direction(pose, meta, width, height, digest)
        result["head_roi"] = self._head_context(result["head_direction"], identity, width, height)
        if not isinstance(yolo, dict) or yolo.get("inference_status") != "OK":
            result["reasons"] = ["current_yolo_unavailable"]
            return result
        for key, expected in (("frame_id", meta["frame_id"]), ("session_id", meta["session_id"]),
                              ("source_frame_sha256", digest)):
            if key in yolo and (yolo[key] != expected or
                    (key == "frame_id" and (not isinstance(yolo[key], Integral) or isinstance(yolo[key], bool)))):
                result["reasons"] = ["yolo_source_identity_or_pixels_mismatch"]
                return result
        for index, item in enumerate(yolo.get("raw_detections") or []):
            if not isinstance(item, dict):
                continue
            name = str(item.get("class_name", "")).strip().casefold()
            if name not in SCREEN_CLASSES:
                continue
            box, confidence = _box(item, width, height), _number(item.get("confidence"))
            if box is None or confidence is None or not 0 <= confidence <= 1:
                result["reasons"].append("screen_detection_"+str(index)+"_invalid")
                continue
            x1, y1, x2, y2 = box
            dx, dy = (x2-x1)*self.config["padding"], (y2-y1)*self.config["padding"]
            roi = [max(0, math.floor(x1-dx)), max(0, math.floor(y1-dy)),
                   min(width, math.ceil(x2+dx)), min(height, math.ceil(y2+dy))]
            head = result["head_direction"]
            alignment, projection, cosine = "UNKNOWN", None, None
            if head["status"] == "APPROXIMATE":
                offset = [(x1+x2)/2-head["origin_xy"][0], (y1+y2)/2-head["origin_xy"][1]]
                distance = math.hypot(*offset)
                if distance > 1e-9:
                    projection = sum(offset[axis]*head["vector_xy"][axis] for axis in (0, 1))
                    cosine = max(-1., min(1., projection/distance))
                    alignment = ("OPPOSED" if projection <= 0 else "ALIGNED" if
                                 cosine >= math.cos(math.radians(self.config["max_angle_degrees"])) else "OUTSIDE_CONE")
            requires_review = confidence < self.config["min_confidence"]
            priority = {"ALIGNED": 3., "UNKNOWN": 2., "OUTSIDE_CONE": 1., "OPPOSED": 0.}[alignment] + (.25 if requires_review else 0.)
            result["rois"].append({**identity, "roi_id": "screen_"+str(meta["frame_id"])+"_"+str(index),
                "roi_xyxy": roi, "detection_bbox_xyxy": box, "source_class": item.get("class_name"),
                "class_name": item.get("class_name"), "class_id": item.get("class_id"),
                "model_name": yolo.get("model_name"), "confidence": confidence,
                "requires_ai_review": requires_review, "head_alignment": alignment,
                "head_projection_pixels": projection, "head_alignment_cosine": cosine,
                "head_direction_status": head["status"], "priority": priority,
                "detection_index": index, "scope": "screen_candidate",
                "semantic_class_confirmed": False, "is_working_area_confirmation": False})
        result["rois"].sort(key=lambda value: (-value["priority"], value["confidence"], value["detection_index"]))
        for rank, roi in enumerate(result["rois"]):
            roi["rank"] = rank
        if result["rois"]:
            result["status"] = "CANDIDATES"
        else:
            result["status"] = "NO_SCREEN_DETECTIONS"
            result["reasons"].append("no_valid_current_screen_boxes")
        return result
