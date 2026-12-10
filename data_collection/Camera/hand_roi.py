"""Same-frame, reliability-gated hand crops and independent raw YOLO results.

There is no camera, model loading, tracking, file I/O or anatomical correction
here. ``infer`` is the owner's already-loaded YOLO callback. The complete-frame
output remains separate and unchanged, including when no current wrist can be
used. Spatial comparison counts describe candidates, never true object counts
or verified phone detection accuracy.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from numbers import Integral
import time
from typing import Any, Callable, Mapping
from uuid import uuid4


VERSION = "dynamic_hand_roi_v1"
HANDS = {"left": (15, 13), "right": (16, 14)}
SOURCE_NAMES = {"left": "left_hand_roi", "right": "right_hand_roi"}
RESULT_STATUSES = ("ROI_OK", "ROI_PARTIAL", "ROI_ERROR", "FULL_FRAME_FALLBACK")


def _number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _bbox(detection):
    value = detection.get("bbox_xyxy")
    if value is None:
        value = [detection.get("bbox_" + axis) for axis in ("x1", "y1", "x2", "y2")]
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    box = [_number(item) for item in value]
    if any(item is None for item in box) or box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _iou(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0., right - left) * max(0., bottom - top)
    union = ((first[2]-first[0])*(first[3]-first[1]) +
             (second[2]-second[0])*(second[3]-second[1]) - intersection)
    return intersection / union if union > 0 else 0.


def _is_phone(detection):
    name = str(detection.get("class_name", "")).strip().casefold()
    return name == "cell phone" or (not name and detection.get("class_id") == 67)


def _is_person(detection):
    name = str(detection.get("class_name", "")).strip().casefold()
    return name == "person" or (not name and detection.get("class_id") == 0)


def _candidates(detections, threshold):
    """Greedy same-frame overlap groups, without changing any raw outputs."""
    result = []
    ordered = sorted((deepcopy(item) for item in detections if _bbox(item)),
                     key=lambda item: _number(item.get("confidence")) or 0., reverse=True)
    for item in ordered:
        box = _bbox(item)
        existing = next((old for old in result if _iou(box, _bbox(old)) >= threshold), None)
        source = {key:item.get(key) for key in ("detection_source", "roi_id", "detection_index")}
        if existing is None:
            item["supporting_detections"] = [source]
            result.append(item)
        else:
            existing["supporting_detections"].append(source)
    return result


class HandROIProcessor:
    def __init__(self, infer: Callable, model_name: str, *, size_multiplier=2.4,
                 min_fraction=.20, max_fraction=.65, hand_offset=.35):
        if not callable(infer) or not isinstance(model_name, str) or not model_name:
            raise ValueError("A callable infer and model_name are required")
        for name, value in (("size_multiplier", size_multiplier), ("min_fraction", min_fraction),
                            ("max_fraction", max_fraction), ("hand_offset", hand_offset)):
            if _number(value) is None:
                raise ValueError(name + " must be finite")
        if size_multiplier <= 0 or not 0 < min_fraction <= max_fraction <= 1 or not 0 <= hand_offset <= 1:
            raise ValueError("Invalid hand ROI scale, fractions or offset")
        self.infer, self.model_name = infer, model_name
        self.config = {"version":VERSION, "size_multiplier":float(size_multiplier),
            "min_fraction":float(min_fraction), "max_fraction":float(max_fraction),
            "hand_offset":float(hand_offset), "coordinate_convention":"pixel_edges_xyxy_exclusive",
            "left_right_definition":"subject_anatomical_not_screen_side", "wrist_history_reuse":False,
            "requires_current_reliability_filter":True, "candidate_match_iou":.3,
            "candidate_counts_are_ground_truth":False, "raw_detections_are_deduplicated":False,
            "mapping_policy":"crop_boxes_must_be_in_bounds_raw_retained_mapping_withheld_on_error"}

    @staticmethod
    def _point(points, identifier):
        values = [item for item in points if isinstance(item, Mapping) and
                  item.get("pose_index", 0) == 0 and item.get("landmark_id") == identifier and
                  isinstance(item.get("landmark_id"), Integral) and
                  not isinstance(item.get("landmark_id"), bool)]
        return (values[0], None) if len(values) == 1 else (None, "duplicate_landmark_id" if values else "landmark_missing")

    @staticmethod
    def _position(point, width, height):
        if point is None or point.get("reliable") is not True or point.get("reliability_status") != "RELIABLE":
            return None
        if point.get("score_qualified") is False or point.get("reliability_reasons"):
            return None
        original_x, original_y = (_number(point.get(axis)) for axis in ("x", "y"))
        if original_x is None or original_y is None or not (0 <= original_x < 1 and 0 <= original_y < 1):
            return None
        x, y = (_number(point.get(axis)) for axis in ("analysis_x", "analysis_y"))
        if x is None or y is None or not (0 <= x < 1 and 0 <= y < 1):
            return None
        return x * width, y * height

    def _source_problem(self, frame, pose, meta, digest):
        if pose.get("status") != "OK":
            return "pose_" + str(pose.get("status", "NOT_RUN")).lower()
        if not isinstance(meta.get("session_id"), str) or not meta["session_id"]:
            return "source_session_missing"
        if isinstance(meta.get("frame_id"), bool) or not isinstance(meta.get("frame_id"), Integral) or meta["frame_id"] < 0:
            return "source_frame_id_invalid"
        if meta.get("camera_status", "CONNECTED") != "CONNECTED":
            return "camera_not_connected"
        config = pose.get("config") or {}
        height, width = frame.shape[:2]
        expected_size = (config.get("pose_input") or {}).get("source_size")
        if (("frame_width" in meta and meta["frame_width"] != width) or
                ("frame_height" in meta and meta["frame_height"] != height) or
                (expected_size is not None and list(expected_size) != [width, height])):
            return "pose_source_dimensions_mismatch"
        if config.get("reliability_enabled") is not True:
            return "reliability_filter_not_enabled"
        source_id = config.get("source_frame_id")
        if (isinstance(source_id, bool) or not isinstance(source_id, Integral) or
                source_id != meta["frame_id"] or config.get("source_session_id") != meta["session_id"]):
            return "pose_source_identity_mismatch"
        if config.get("source_frame_sha256") != digest or meta.get("source_frame_sha256", digest) != digest:
            return "pose_source_pixels_mismatch"
        if config.get("scene_ambiguity") or meta.get("scene_ambiguity"):
            return "scene_ambiguous"
        if pose.get("pose_count", 1) != 1:
            return "pose_count_ambiguous"
        points = pose.get("landmarks") or []
        if any(isinstance(item, Mapping) and item.get("pose_index", 0) != 0 for item in points):
            return "pose_count_ambiguous"
        if meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED":
            return "camera_motion_suspected"
        if pose.get("reliability_status") in ("UNKNOWN", "AMBIGUOUS"):
            return "pose_reliability_ambiguous"
        return None

    def _region(self, frame, points, hand, wrist, full_frame):
        height, width = frame.shape[:2]
        elbow, _ = self._point(points, HANDS[hand][1])
        elbow_xy = self._position(elbow, width, height)
        centre = list(wrist)
        length = None if elbow_xy is None else math.dist(elbow_xy, wrist)
        if length is not None and length > 0:
            size = self.config["size_multiplier"] * length
            centre = [wrist[axis] + self.config["hand_offset"] * (wrist[axis]-elbow_xy[axis]) for axis in (0, 1)]
            scale_source = "reliable_forearm"
        else:
            lengths = []
            for first, second in ((11, 12), (11, 23), (12, 24)):
                a, _ = self._point(points, first); b, _ = self._point(points, second)
                a_xy, b_xy = self._position(a, width, height), self._position(b, width, height)
                if a_xy is not None and b_xy is not None and math.dist(a_xy, b_xy) > 0:
                    lengths.append(math.dist(a_xy, b_xy))
            if lengths:
                size, scale_source = max(lengths), "reliable_upper_body"
            else:
                people = [item for item in full_frame.get("raw_detections") or []
                          if isinstance(item, Mapping) and _is_person(item) and _bbox(item)]
                if full_frame.get("inference_status") == "OK" and len(people) == 1:
                    box = _bbox(people[0])
                    size, scale_source = .35 * max(box[2]-box[0], box[3]-box[1]), "current_person_box"
                else:
                    size, scale_source = self.config["min_fraction"] * min(width, height), "image_fraction"
        bounded = min(self.config["max_fraction"] * min(width, height),
                      max(self.config["min_fraction"] * min(width, height), size))
        # The measured wrist must remain inside the crop even if the optional
        # hand-direction offset and maximum-size cap interact near an edge.
        half = bounded / 2
        centre = [min(wrist[axis]+half*.8, max(wrist[axis]-half*.8, centre[axis])) for axis in (0, 1)]
        requested = [centre[0]-half, centre[1]-half, centre[0]+half, centre[1]+half]
        bounds = [max(0, math.floor(requested[0])), max(0, math.floor(requested[1])),
                  min(width, math.ceil(requested[2])), min(height, math.ceil(requested[3]))]
        clipped = [name for name, condition in (("left", requested[0]<0), ("top", requested[1]<0),
                                                ("right", requested[2]>width), ("bottom", requested[3]>height)) if condition]
        if not (bounds[0] <= wrist[0] < bounds[2] and bounds[1] <= wrist[1] < bounds[3] and
                bounds[2]-bounds[0] >= 2 and bounds[3]-bounds[1] >= 2):
            return None
        return {"roi_xyxy":bounds, "requested_roi_xyxy":requested,
                "clipped_sides":clipped, "scale_source":scale_source,
                "wrist_xy":list(wrist), "reliable_elbow_xy":None if elbow_xy is None else list(elbow_xy),
                "requested_side_px":size, "bounded_side_px":bounded,
                "input_size":[bounds[2]-bounds[0], bounds[3]-bounds[1]]}

    def _infer_region(self, frame, hand, region, meta):
        x1, y1, x2, y2 = region["roi_xyxy"]
        identifier = uuid4().hex
        result = {"hand":hand, "roi_id":identifier, **deepcopy(region),
            "detection_source":SOURCE_NAMES[hand], "detection_stage":SOURCE_NAMES[hand],
            "model_name":self.model_name, "inference_status":"ERROR", "mapping_status":"NOT_RUN",
            "inference_ms":None, "raw_detections":None, "mapped_detections":None,
            "inference_callback_wall_ms":None, "inference_timing_source":"not_run",
            "config":{}, "error":"", "session_id":meta.get("session_id"),
            "sample_id":meta.get("sample_id"), "frame_id":meta.get("frame_id"),
            "timestamp_utc":meta.get("timestamp_utc")}
        began = time.perf_counter()
        try:
            output = self.infer(frame[y1:y2, x1:x2].copy())
            result["inference_callback_wall_ms"] = round((time.perf_counter()-began)*1000, 3)
            if not isinstance(output, Mapping):
                raise ValueError("ROI inference must return a mapping")
            result.update(model_name=output.get("model_name", self.model_name),
                inference_status=output.get("inference_status", "ERROR"),
                inference_ms=_number(output.get("inference_ms")),
                config=deepcopy(output.get("config") or {}), error=str(output.get("error", ""))[:300])
            detections = output.get("raw_detections")
            if result["inference_status"] != "OK":
                if detections is not None:
                    raise ValueError("Failed ROI inference must not claim detections")
                return result
            if not isinstance(detections, list):
                raise ValueError("Successful ROI inference requires a detection list")
            result["raw_detections"] = deepcopy(detections)
            mapped = []
            for index, item in enumerate(detections):
                box = _bbox(item) if isinstance(item, Mapping) else None
                if box is None:
                    raise ValueError("ROI returned an invalid detection box")
                if not (0 <= box[0] < box[2] <= x2-x1 and 0 <= box[1] < box[3] <= y2-y1):
                    raise ValueError("ROI box outside crop bounds; source mapping withheld")
                translated = [box[0]+x1, box[1]+y1, box[2]+x1, box[3]+y1]
                copied = deepcopy(item)
                copied.update(bbox_roi_xyxy=box, bbox_xyxy=translated,
                    bbox_x1=translated[0], bbox_y1=translated[1], bbox_x2=translated[2], bbox_y2=translated[3],
                    model_name=result["model_name"], roi_id=identifier,
                    detection_index=item.get("detection_index", index),
                    detection_source=SOURCE_NAMES[hand], detection_stage=SOURCE_NAMES[hand],
                    frame_id=meta.get("frame_id"), session_id=meta.get("session_id"),
                    sample_id=meta.get("sample_id"), timestamp_utc=meta.get("timestamp_utc"))
                mapped.append(copied)
            result.update(mapped_detections=mapped, mapping_status="OK")
        except Exception as error:
            # Preserve a successful raw return if coordinate expansion failed;
            # mapping_status makes it unusable for spatial comparison.
            if result["raw_detections"] is not None:
                result["mapping_status"] = "ERROR"
            else:
                result.update(inference_status="ERROR", mapped_detections=None)
            result["error"] = type(error).__name__ + ": " + str(error)[:240]
        finally:
            if result["inference_callback_wall_ms"] is None:
                result["inference_callback_wall_ms"] = round((time.perf_counter()-began)*1000, 3)
            if result["inference_ms"] is None:
                result["inference_ms"] = result["inference_callback_wall_ms"]
                result["inference_timing_source"] = "processor_callback_wall_fallback"
            else:
                result["inference_timing_source"] = "detector_reported"
            result["processing_ms"] = round((time.perf_counter()-began)*1000, 3)
        return result

    def _comparison(self, full_frame, rois):
        full_ok = full_frame.get("inference_status") == "OK" and isinstance(full_frame.get("raw_detections"), list)
        full_phones = [deepcopy(item) for item in full_frame.get("raw_detections") or []
                       if isinstance(item, Mapping) and _is_phone(item) and _bbox(item)] if full_ok else []
        successful = [roi for roi in rois if roi["inference_status"] == "OK" and roi["mapping_status"] == "OK"]
        phones = [item for roi in successful for item in roi["mapped_detections"] if _is_phone(item)]
        groups = _candidates(phones, self.config["candidate_match_iou"])
        extra = [item for item in groups if not any(_iou(_bbox(item), _bbox(full)) >= self.config["candidate_match_iou"] for full in full_phones)]
        return {"status":"NOT_RUN" if not rois else "UNAVAILABLE_FULL_FRAME" if not full_ok else
                          "OK" if len(successful)==len(rois) else "PARTIAL_ROI" if successful else "ROI_ERROR",
                "full_frame_phone_count":len(full_phones) if full_ok else None,
                "roi_phone_count":len(groups) if successful else None,
                "roi_phone_detection_count":len(phones) if successful else None,
                "roi_phone_candidates":groups if successful else None,
                "roi_only_phone_candidates":extra if successful and full_ok else None,
                "roi_only_phone_candidate_count":len(extra) if successful and full_ok else None,
                "spatial_match_iou":self.config["candidate_match_iou"],
                "interpretation":"same-frame spatial candidates, not ground truth, precision or recall"}

    def process(self, frame: Any, *, pose: Mapping[str, Any], full_frame: Mapping[str, Any],
                meta: Mapping[str, Any]) -> dict[str, Any]:
        began = time.perf_counter()
        shape = getattr(frame, "shape", ())
        if len(shape) != 3 or shape[2] != 3 or shape[0] < 2 or shape[1] < 2:
            raise ValueError("A nonempty BGR source frame is required")
        height, width = shape[:2]
        digest = hashlib.sha256(frame.tobytes()).hexdigest()
        result = {"version":VERSION, "status":"FULL_FRAME_FALLBACK", "fallback_reason":"",
            "hand_status":{}, "rois":[], "roi_count":0, "detection_count":None,
            "additional_inference_ms":0., "total_ms":None, "config":deepcopy(self.config),
            "session_id":meta.get("session_id"), "frame_id":meta.get("frame_id"),
            "sample_id":meta.get("sample_id"),
            "timestamp_utc":meta.get("timestamp_utc"), "source_frame_sha256":digest,
            "full_frame_status":full_frame.get("inference_status", "NOT_RUN"),
            "full_frame_reused":True, "fallback_is_observation_not_idle_state":True}
        problem = self._source_problem(frame, pose, meta, digest)
        points = pose.get("landmarks") or []
        for hand, (identifier, _) in HANDS.items():
            point, issue = self._point(points, identifier)
            position = self._position(point, width, height)
            status = "UNKNOWN" if problem else str((point or {}).get("reliability_status", "NOT_DETECTED"))
            reasons = [problem] if problem else list((point or {}).get("reliability_reasons") or [])
            if not problem:
                if issue: reasons.append(issue)
                if position is None: reasons.append("current_reliable_wrist_unavailable")
                if issue == "duplicate_landmark_id" or (position is None and status == "RELIABLE"):
                    status = "UNKNOWN"
            hand_result = {"status":status, "reasons":list(dict.fromkeys(reasons)), "landmark_id":identifier}
            result["hand_status"][hand] = hand_result
            if problem or position is None:
                continue
            region = self._region(frame, points, hand, position, full_frame)
            if region is None:
                hand_result.update(status="UNKNOWN", reasons=["hand_roi_invalid_or_too_small"])
                continue
            hand_result.update(status="RELIABLE", reasons=[])
            result["rois"].append(self._infer_region(frame, hand, region, meta))
        rois = result["rois"]
        result["roi_count"] = len(rois)
        if not rois:
            result["fallback_reason"] = problem or "no_current_reliable_wrists"
        else:
            successful = sum(roi["inference_status"] == "OK" and roi["mapping_status"] == "OK" for roi in rois)
            result["status"] = "ROI_OK" if successful == len(rois) else "ROI_PARTIAL" if successful else "ROI_ERROR"
            result["fallback_reason"] = "" if successful == len(rois) else "roi_inference_or_mapping_failed_full_frame_retained"
            result["detection_count"] = sum(len(roi["mapped_detections"] or []) for roi in rois) if successful else None
            result["additional_inference_ms"] = round(sum(roi["inference_ms"] or 0 for roi in rois), 3)
        result["comparison"] = self._comparison(full_frame, rois)
        result["total_ms"] = round((time.perf_counter()-began)*1000, 3)
        return result
