"""Pure current-frame spatial gate for optional uncertain-object questions.

Existing broad hand ROI overlap is not proof of holding. The main route uses
same-frame reliable wrist geometry. A compact, score-qualified hand cluster
can provide question context when the arm chain alone is incomplete.
This is only a question context; it neither reads pixels nor determines
activity, gaze, task relevance, object truth, or whether a hand is empty.
"""
from collections import Counter, OrderedDict, deque
from copy import deepcopy
from datetime import datetime, timezone
import math
import re


VERSION = "voice_interaction_gate_v1"
GEOMETRY_VERSION = "wrist_and_reliable_pose_hand_points_v2"
HAND_CLUSTER_GEOMETRY = "score_qualified_hand_cluster_v1"
HAND_CLUSTER_REASON = "repeated_hand_cluster_projection"
IMMEDIATE_HAND_QUESTION_REASON = "current_uncertain_hand_roi_object"
IMMEDIATE_HAND_QUESTION_GEOMETRY = "single_frame_hand_contact_question_v2"
SOURCE_FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
HANDS = {"left": 15, "right": 16}
_ARM_SUPPORT_REASONS = {"arm_chain_incomplete", "same_side_arm_support_unreliable"}
_FINGER_SUPPORT_REASONS = {"arm_chain_incomplete", "same_side_wrist_unreliable"}


def valid_hand_projection_contract(context):
    reason = context.get("interaction_reason")
    if reason == IMMEDIATE_HAND_QUESTION_REASON:
        return context.get("geometry_version") == IMMEDIATE_HAND_QUESTION_GEOMETRY
    if reason in ("repeated_contact_projection", "hand_object_co_motion"):
        return True
    if reason == "repeated_coarse_hand_landmark_projection":
        version, minimum = GEOMETRY_VERSION, 1
    elif reason == HAND_CLUSTER_REASON:
        version, minimum = HAND_CLUSTER_GEOMETRY, 2
    else:
        return False
    identifiers = context.get("supporting_coarse_hand_landmark_ids")
    return (context.get("geometry_version") == version and isinstance(identifiers, list) and
            minimum <= len(identifiers) <= 3 and all(type(value) is int for value in identifiers) and
            len(set(identifiers)) == len(identifiers) and
            any(set(identifiers) <= {wrist+2, wrist+4, wrist+6} for wrist in HANDS.values()))


def _pose_problem(status):
    """Diagnostic only: every non-OK status remains ineligible as before.

    NO_POSE is a model result, never evidence that no person is actually there.
    Retain the existing NOT_RUN reason for consumers of that genuine condition.
    """
    if status is None:
        return "pose_status_missing"
    if not isinstance(status, str):
        return "pose_status_unrecognized"
    return {"NO_POSE": "pose_ran_no_pose_detected",
        "NOT_RUN": "pose_not_run_on_current_frame",
        "SKIPPED": "pose_sampling_skipped_on_current_frame",
        "ERROR": "pose_inference_error",
        "UNAVAILABLE": "pose_model_unavailable",
        "DISABLED": "pose_disabled"}.get(status, "pose_status_unrecognized")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _utc(value):
    if not isinstance(value, str):
        raise ValueError("Timestamp required")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Timezone required")
    return parsed.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _source(meta):
    if (not isinstance(meta, dict) or type(meta.get("frame_id")) is not int or meta["frame_id"] < 0 or
            not all(isinstance(meta.get(key), str) and meta[key] for key in ("session_id", "sample_id")) or
            not isinstance(meta.get("source_frame_sha256"), str) or
            re.fullmatch(r"[0-9a-f]{64}", meta["source_frame_sha256"]) is None):
        return None
    try:
        result = {key: meta[key] for key in SOURCE_FIELDS}
        result["timestamp_utc"] = _utc(result["timestamp_utc"])
        return result
    except (KeyError, ValueError, TypeError, OverflowError):
        return None


def _matches(value, source):
    return _source(value) == source


def _current_object_matches(value, source):
    if type(value.get("frame_id")) is not int or not all(
            value.get(key) == source[key] for key in SOURCE_FIELDS if key != "timestamp_utc"):
        return False
    if "timestamp_utc" in value:
        try:
            return _utc(value["timestamp_utc"]) == source["timestamp_utc"]
        except (TypeError, ValueError, OverflowError):
            return False
    return True


def _box(value, width, height):
    if (not isinstance(value, (list, tuple)) or len(value) != 4 or not all(_finite(v) for v in value) or
            not 0 <= value[0] < value[2] <= width or not 0 <= value[1] < value[3] <= height):
        return None
    return list(map(float, value))


def _distance(point, box):
    return math.hypot(max(box[0]-point[0], 0., point[0]-box[2]),
                      max(box[1]-point[1], 0., point[1]-box[3]))


def _center(box):
    return ((box[0]+box[2])/2, (box[1]+box[3])/2)


def _overlap_fraction(box, region):
    return max(0., min(box[2], region[2])-max(box[0], region[0])) * max(
        0., min(box[3], region[3])-max(box[1], region[1])) / ((box[2]-box[0])*(box[3]-box[1]))


def _key(item):
    if not isinstance(item, dict):
        return None
    track, generation = item.get("track_id"), item.get("generation")
    if not isinstance(track, str) or not track or not isinstance(generation, str) or not generation:
        return None
    return str(item.get("object_key") or track+":"+generation)


def _support_only(reasons, allowed):
    return (isinstance(reasons, (list, tuple)) and bool(reasons) and
            all(isinstance(reason, str) and reason in allowed for reason in reasons))


def _score_qualified_point(point, support_reasons, width, height):
    if (point.get("score_qualified") is not True or point.get("reliable") is not False or
            point.get("reliability_status") != "UNKNOWN" or
            not _support_only(point.get("reliability_reasons"), support_reasons) or
            not all(_finite(point.get(axis)) and 0 <= point[axis] < 1 for axis in ("x", "y")) or
            not all(_finite(point.get(score)) and minimum <= point[score] <= 1
                    for score, minimum in (("visibility", .7), ("presence", .75)))):
        return None
    # Pose analysis_x/y are intentionally absent for these rejected landmarks.
    return [point["x"]*width, point["y"]*height]


def _visible_hand_cluster(points, wrist_id, wrist_point, width, height):
    wrist = _score_qualified_point(wrist_point, _ARM_SUPPORT_REASONS, width, height)
    if wrist is None:
        return None
    tips = {}
    for identifier in (wrist_id+2, wrist_id+4, wrist_id+6):
        candidates = [point for point in points if isinstance(point, dict) and
                      type(point.get("landmark_id")) is int and point["landmark_id"] == identifier]
        if len(candidates) != 1:
            return None
        xy = _score_qualified_point(candidates[0], _FINGER_SUPPORT_REASONS, width, height)
        if xy is None:
            return None
        tips[identifier] = xy
    scale = min(width, height)
    if (max(math.dist(wrist, xy) for xy in tips.values()) > .16*scale or
            max(math.dist(a, b) for a in tips.values() for b in tips.values()) > .12*scale):
        return None
    return {"wrist_xy": wrist, "hand_cluster_points": tips}


class InteractionQuestionGate:
    def __init__(self, *, min_ai_uncertainty=.30, min_observations=2, min_duration_seconds=.30,
                 max_gap_seconds=3., max_history_seconds=3., max_objects=128, use_coarse_hand_points=True,
                 use_visible_hand_cluster=True, allow_immediate_hand_question=False,
                 require_hand_motion=False):
        numeric = (min_ai_uncertainty, min_duration_seconds, max_gap_seconds, max_history_seconds)
        if (not all(_finite(v) for v in numeric) or not 0 <= min_ai_uncertainty <= 1 or
                not 0 <= min_duration_seconds <= 3 or not 0 < max_gap_seconds <= 3 or
                not min_duration_seconds <= max_history_seconds <= 6 or type(min_observations) is not int or
                not 2 <= min_observations <= 6 or type(max_objects) is not int or not 1 <= max_objects <= 256 or
                type(use_coarse_hand_points) is not bool or type(use_visible_hand_cluster) is not bool or
                type(allow_immediate_hand_question) is not bool or type(require_hand_motion) is not bool):
            raise ValueError("Invalid bounded interaction gate settings")
        self.min_ai_uncertainty = min_ai_uncertainty
        self.min_observations, self.min_duration = min_observations, min_duration_seconds
        self.max_gap, self.max_history = max_gap_seconds, max_history_seconds
        self.max_objects = max_objects
        self.use_coarse_hand_points=use_coarse_hand_points
        self.use_visible_hand_cluster = use_coarse_hand_points and use_visible_hand_cluster
        self.allow_immediate_hand_question = allow_immediate_hand_question
        self.require_hand_motion = require_hand_motion
        self._history = OrderedDict()
        self._last_source = self._last_stamp = None

    def reset(self):
        self._history.clear()
        self._last_source = self._last_stamp = None

    @staticmethod
    def _immediate_hand_evidence(hands, box, width, height):
        box = _box(box, width, height)
        if (box is None or min(box[2]-box[0], box[3]-box[1]) < 3 or
                (box[2]-box[0])*(box[3]-box[1]) > .35*width*height):
            return None
        for hand, evidence in hands.items():
            distance = _distance(evidence["wrist_xy"], box)
            if "hand_cluster_points" in evidence:
                tolerance = min(.035*min(width, height), .26*min(box[2]-box[0], box[3]-box[1]))
                projected = [identifier for identifier, xy in evidence["hand_cluster_points"].items()
                             if _distance(xy, box) <= tolerance]
                if len(projected) < 2 or distance > .14*min(width, height):
                    continue
                return {"hand": hand, "hands": {hand: deepcopy(evidence)},
                    "wrist_object_distance_px": distance, "supporting_coarse_hand_landmark_ids": projected,
                    "rule": "current_score_qualified_hand_cluster_projection"}
            coverage = _overlap_fraction(box, evidence["roi_xyxy"])
            projected = [identifier for identifier, xy in evidence["reliable_hand_points"].items()
                         if _distance(xy, box) < .01]
            # The detector ROI can cover a whole desk. When the model has
            # reliable finger points, require them to support the same box.
            wrist_limit = min(evidence["near_limit_px"], .18*min(box[2]-box[0], box[3]-box[1]))
            near_contact = len(projected) >= 2 if evidence["reliable_hand_points"] else distance <= wrist_limit
            if near_contact:
                return {"hand": hand, "hands": {hand: deepcopy(evidence)},
                    "wrist_object_distance_px": distance, "object_in_hand_roi_fraction": coverage,
                    "supporting_coarse_hand_landmark_ids": projected,
                    "rule": "current_finger_contact_or_strict_wrist_proximity"}
        return None

    def current_hand_proximity(self, meta, pose, hand_roi):
        """A frame-bound candidate predicate; never accepts an object identity.

        Only current source-validated single-person evidence is captured. The
        caller must not carry this predicate to another frame. Offer/display
        freshness and exact candidate identity remain separate downstream gates.
        """
        reject = lambda box_xyxy: False
        if not self.allow_immediate_hand_question or not isinstance(meta, dict):
            return reject
        source = _source(meta)
        width, height = meta.get("frame_width"), meta.get("frame_height")
        if (source is None or type(width) is not int or type(height) is not int or min(width, height) < 2 or
                meta.get("camera_status", "CONNECTED") != "CONNECTED" or
                meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED"):
            return reject
        hands, problem = self._hands(source, meta, pose, hand_roi, width, height)
        if problem is not None:
            return reject
        return lambda box_xyxy: self._immediate_hand_evidence(hands, box_xyxy, width, height) is not None

    def _hands(self, source, meta, pose, hand_roi, width, height):
        if not isinstance(pose, dict) or not isinstance(hand_roi, dict):
            return {}, "current_pose_or_hand_roi_missing"
        config = pose.get("config") or {}
        if pose.get("status") != "OK":
            return {}, _pose_problem(pose.get("status"))
        if (config.get("reliability_enabled") is not True or pose.get("pose_count", 1) != 1 or
                config.get("scene_ambiguity") or meta.get("scene_ambiguity") or
                pose.get("reliability_status") in ("UNKNOWN", "AMBIGUOUS")):
            return {}, "pose_or_person_ambiguous"
        if (config.get("source_session_id") != source["session_id"] or
                type(config.get("source_frame_id")) is not int or config["source_frame_id"] != source["frame_id"] or
                config.get("source_frame_sha256") != source["source_frame_sha256"] or
                config.get("source_sample_id", source["sample_id"]) != source["sample_id"] or
                pose.get("sample_id", source["sample_id"]) != source["sample_id"]):
            return {}, "pose_source_mismatch"
        expected_size = (config.get("pose_input") or {}).get("source_size")
        if expected_size is not None and expected_size != [width, height]:
            return {}, "pose_source_dimensions_mismatch"
        if not _matches(hand_roi, source):
            return {}, "hand_roi_source_mismatch"
        roi_status = hand_roi.get("status")
        if roi_status not in ("ROI_OK", "ROI_PARTIAL", "ROI_ERROR") and not (
                self.use_visible_hand_cluster and roi_status == "FULL_FRAME_FALLBACK" and
                hand_roi.get("fallback_reason") == "no_current_reliable_wrists"):
            return {}, "no_current_reliable_wrist"
        points = pose.get("landmarks") or []
        if any(isinstance(point, dict) and point.get("pose_index", 0) != 0 for point in points):
            return {}, "multiple_people_or_identity_ambiguous"
        hands = {}
        for hand, identifier in HANDS.items():
            selected = [point for point in points if isinstance(point, dict) and point.get("landmark_id") == identifier
                        and type(point.get("landmark_id")) is int]
            regions = [region for region in hand_roi.get("rois") or [] if isinstance(region, dict) and region.get("hand") == hand]
            state = (hand_roi.get("hand_status") or {}).get(hand) or {}
            if (self.use_visible_hand_cluster and len(selected) == 1 and not regions and
                    state.get("status") == "UNKNOWN" and state.get("landmark_id") == identifier and
                    _support_only(state.get("reasons"), _ARM_SUPPORT_REASONS | {"current_reliable_wrist_unavailable"})):
                cluster = _visible_hand_cluster(points, identifier, selected[0], width, height)
                if cluster is not None:
                    hands[hand] = cluster
                    continue
            if len(selected) != 1 or len(regions) != 1 or state.get("status") != "RELIABLE" or state.get("reasons"):
                continue
            point, region = selected[0], regions[0]
            if (point.get("reliable") is not True or point.get("reliability_status") != "RELIABLE" or
                    point.get("reliability_reasons") or point.get("score_qualified") is False or
                    not all(_finite(point.get(axis)) and 0 <= point[axis] < 1 for axis in ("x", "y", "analysis_x", "analysis_y"))):
                continue
            wrist = [point["analysis_x"]*width, point["analysis_y"]*height]
            rb = _box(region.get("roi_xyxy"), width, height)
            recorded = region.get("wrist_xy")
            if (not rb or not isinstance(recorded, (list, tuple)) or len(recorded) != 2 or
                    not all(_finite(v) for v in recorded) or math.dist(recorded, wrist) > 1. or
                    not rb[0] <= wrist[0] < rb[2] or not rb[1] <= wrist[1] < rb[3] or
                    any(region.get(key) != source[key] for key in ("session_id", "frame_id", "sample_id"))):
                continue
            elbow = region.get("reliable_elbow_xy")
            if not (isinstance(elbow, (list, tuple)) and len(elbow) == 2 and all(_finite(v) for v in elbow)):
                elbow = None
            if elbow:
                elbow_points = [value for value in points if isinstance(value, dict) and value.get("landmark_id") == identifier-2]
                if (len(elbow_points) != 1 or elbow_points[0].get("reliable") is not True or
                        elbow_points[0].get("reliability_status") != "RELIABLE" or elbow_points[0].get("reliability_reasons") or
                        not all(_finite(elbow_points[0].get(axis)) for axis in ("analysis_x", "analysis_y")) or
                        math.dist(elbow, [elbow_points[0]["analysis_x"]*width, elbow_points[0]["analysis_y"]*height]) > 1.):
                    elbow = None
            scale = math.dist(wrist, elbow) if elbow else .4*min(rb[2]-rb[0], rb[3]-rb[1])
            hand_points={}
            # Measured Pose pinky/index/thumb points, never invented palm
            # coordinates. Keep the same-side reliable wrist AND elbow and
            # bound the auxiliary hand points by the current forearm scale.
            if self.use_coarse_hand_points and elbow and scale>=4.:
                reliability=config.get("reliability") or {}
                min_visibility=reliability.get("min_visibility",.5)
                min_presence=reliability.get("min_presence",.5)
                for hand_id in (identifier+2,identifier+4,identifier+6):
                    found=[p for p in points if isinstance(p,dict) and type(p.get("landmark_id")) is int
                           and p["landmark_id"]==hand_id]
                    if len(found)!=1:continue
                    p=found[0]
                    if (p.get("reliable") is not True or p.get("reliability_status")!="RELIABLE" or
                            p.get("reliability_reasons") or p.get("score_qualified") is not True or
                            not all(_finite(value) and 0<=value<=1 for value in (min_visibility,min_presence,
                                p.get("visibility"),p.get("presence"))) or
                            p["visibility"]<min_visibility or p["presence"]<min_presence or
                            not all(_finite(p.get(axis)) and 0<=p[axis]<1 for axis in ("x","y","analysis_x","analysis_y"))):continue
                    xy=[p["analysis_x"]*width,p["analysis_y"]*height]
                    if (rb[0]<=xy[0]<rb[2] and rb[1]<=xy[1]<rb[3] and
                            math.dist(wrist,xy)<=.6*min(scale,.25*math.hypot(width,height))):
                        hand_points[hand_id]=xy
                # One projected coarse point needs corroboration from the
                # other two reliable, compact same-hand estimates. A lone
                # visible point must not manufacture a hand region.
                if len(hand_points)!=3 or any(math.dist(a,b)>.5*min(scale,.25*math.hypot(width,height))
                        for a in hand_points.values() for b in hand_points.values()):hand_points={}
            hands[hand] = {"wrist_xy": wrist, "roi_xyxy": rb,
                "near_limit_px": max(2., min(.20*scale, .04*math.hypot(width, height))),
                "forearm_or_roi_scale_px": scale,"reliable_hand_points":hand_points}
        return hands, "no_current_reliable_wrist" if not hands else None

    def observe(self, meta, pose, hand_roi, objects):
        source = _source(meta)
        items = list(objects or [])[:self.max_objects] if isinstance(objects, (list, tuple)) else []
        decisions = []
        width, height = (meta.get("frame_width"), meta.get("frame_height")) if isinstance(meta, dict) else (None, None)
        problem = None
        if source is None or type(width) is not int or type(height) is not int or min(width, height) < 2:
            problem = "invalid_current_source"
            self.reset()
        elif meta.get("camera_status", "CONNECTED") != "CONNECTED" or meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED":
            problem = "camera_or_scene_unavailable"
            self.reset()
        stamp = None
        hands = {}
        if problem is None:
            monotonic = meta.get("received_monotonic")
            stamp = float(monotonic) if _finite(monotonic) else datetime.fromisoformat(source["timestamp_utc"]).timestamp()
            if self._last_source is not None and source != self._last_source and (
                    source["session_id"] != self._last_source["session_id"] or source["frame_id"] <= self._last_source["frame_id"] or
                    not 0 < stamp-self._last_stamp <= self.max_gap):
                self.reset()
            self._last_source, self._last_stamp = source, stamp
            hands, problem = self._hands(source, meta, pose, hand_roi, width, height)
        counts = Counter(_key(item) for item in items)
        track_counts = Counter((item["track_id"], item["generation"]) for item in items if _key(item) is not None)
        live_keys = {_key(item) for item in items if _key(item) is not None}
        for key in list(self._history):
            if key not in live_keys or stamp is None or stamp-self._history[key][-1]["stamp"] > self.max_history:
                self._history.pop(key, None)
        for index, item in enumerate(items):
            key = _key(item)
            decision = {"object_key": key, "object_index": index, "eligible": False, "reason": problem,
                "pose_status": pose.get("status") if isinstance(pose, dict) and isinstance(pose.get("status"), str) else None,
                "interaction_context": "unknown", "source_identity": deepcopy(source), "evidence": {},
                "context_trusted": False, "relation": "unknown",
                "not_proof_of_holding": True, "activity_classification": None, "gaze_inferred": False}
            if problem is not None:
                self._history.pop(key, None)
                decisions.append(decision)
                continue
            scope = item.get("scope", "object") if isinstance(item, dict) else None
            if (key is None or counts[key] != 1 or track_counts[(item["track_id"], item["generation"])] != 1 or
                    scope not in ("object", "question_only") or
                    not _current_object_matches(item, source)):
                decision["reason"] = "current_object_identity_missing_or_ambiguous"
                self._history.pop(key, None)
                decisions.append(decision)
                continue
            if scope == "question_only":
                validation = item.get("tracking_validation") or {}
                if (item.get("adopted") is not False or item.get("identity_status") != "UNRESOLVED" or
                        validation.get("status") != "VALIDATED" or type(validation.get("current_frame_id")) is not int or
                        any(validation.get(key) != source[name] for key, name in
                        (("current_frame_id", "frame_id"), ("current_session_id", "session_id"),
                         ("current_sample_id", "sample_id"), ("current_source_frame_sha256", "source_frame_sha256")))):
                    decision["reason"] = "question_geometry_not_current_validated"
                    self._history.pop(key, None)
                    decisions.append(decision)
                    continue
            identity = item.get("object_identity") or {}
            if identity.get("label_verification") in ("USER_OR_HUMAN_VERIFIED", "USER_CONFIRMED", "HUMAN_VERIFIED") or identity.get("source") == "verified_memory":
                decision["reason"] = "already_user_verified"
                decisions.append(decision)
                continue
            local_candidate=item.get("source_kind")=="local_detection"
            uncertainty = item.get("uncertainty", identity.get("uncertainty"))
            if local_candidate:
                local=item.get("local_result") or {};score=item.get("local_confidence")
                valid_local=(item.get("local_question_contract")=="local_question_fallback_v1"
                    and item.get("ai_result")is None and local.get("status")=="detected"
                    and _finite(score) and 0<=score<=1 and local.get("confidence")==score
                    and (score<1-self.min_ai_uncertainty or item.get("class_conflict")is True)
                    and (item.get("tracking_validation") or {}).get("algorithm")=="local_engine_track_continuity_v1")
                if not valid_local:
                    decision["reason"]="invalid_local_uncertain_candidate"
                    self._history.pop(key,None);decisions.append(decision);continue
                uncertainty=None
                decision.update(source_kind="local_detection",local_detection_confidence=score)
            else:
                if uncertainty is None:
                    uncertainty = (item.get("last_ai_result") or {}).get("uncertainty")
                if not _finite(uncertainty) or not self.min_ai_uncertainty <= uncertainty <= 1:
                    decision["reason"] = "no_uncertain_ai_candidate"
                    self._history.pop(key, None)
                    decisions.append(decision)
                    continue
            box = _box(item.get("bbox_xyxy"), width, height)
            if (box is None or min(box[2]-box[0], box[3]-box[1]) < 3 or
                    (box[2]-box[0])*(box[3]-box[1]) > .35*width*height):
                decision["reason"] = "object_geometry_unavailable_or_too_broad"
                self._history.pop(key, None)
                decisions.append(decision)
                continue
            if (self.allow_immediate_hand_question and not self.require_hand_motion and
                    local_candidate and scope == "question_only" and
                    item.get("immediate_hand_question") is True and score < 1-self.min_ai_uncertainty):
                immediate = self._immediate_hand_evidence(hands, box, width, height)
                if immediate is not None:
                    decision.update(eligible=True, reason=IMMEDIATE_HAND_QUESTION_REASON, bbox_xyxy=box,
                        interaction_context="possible_hand_interaction", context_trusted=True, relation="near_hand")
                    decision["evidence"] = {**immediate, "reliable_observations": 1, "interval_seconds": 0.,
                        "geometry_version": IMMEDIATE_HAND_QUESTION_GEOMETRY, "single_frame_question_only": True,
                        "not_object_identity_or_holding_truth": True}
                    decisions.append(decision)
                    continue
            nearby = {}
            for hand, evidence in hands.items():
                distance = _distance(evidence["wrist_xy"], box)
                if "hand_cluster_points" in evidence:
                    frame_scale, object_scale = min(width, height), min(box[2]-box[0], box[3]-box[1])
                    close_limit = min(.045*frame_scale, .48*object_scale)
                    support_limit = min(.075*frame_scale, .85*object_scale)
                    center = _center(box)
                    wrist = evidence["wrist_xy"]
                    distances = {identifier: _distance(xy, box) for identifier, xy in evidence["hand_cluster_points"].items()
                        if distance == 0 or sum((xy[i]-wrist[i])*(center[i]-wrist[i]) for i in (0, 1)) > 0}
                    primary = [identifier for identifier, gap in distances.items() if gap <= close_limit]
                    projected = [identifier for identifier, gap in distances.items() if gap <= support_limit]
                    if primary and len(projected) >= 2 and distance <= .18*frame_scale:
                        nearby[hand] = {**evidence, "wrist_object_distance_px": distance,
                                        "hand_landmark_projection_ids": projected, "closest_hand_landmark_ids": primary}
                    continue
                coverage = _overlap_fraction(box, evidence["roi_xyxy"])
                projected=[identifier for identifier,xy in evidence["reliable_hand_points"].items() if _distance(xy,box)<.01]
                if (distance <= evidence["near_limit_px"] or projected) and coverage >= .5:
                    nearby[hand] = {**deepcopy(evidence), "wrist_object_distance_px": distance,
                        "object_in_hand_roi_fraction": coverage, "contact_projection": distance < .01,
                        "hand_landmark_projection_ids":projected}
            if not nearby:
                decision["reason"] = "background_or_no_strong_hand_relation"
                self._history.pop(key, None)
                decisions.append(decision)
                continue
            sample = {"source": source, "stamp": stamp, "box": box, "hands": nearby,
                      "track_id": item["track_id"], "generation": item["generation"]}
            history = self._history.setdefault(key, deque(maxlen=6))
            if history and (history[-1]["track_id"], history[-1]["generation"]) != (sample["track_id"], sample["generation"]):
                history.clear()
            while history and stamp-history[0]["stamp"] > self.max_history:
                history.popleft()
            if not history or history[-1]["source"] != source:
                history.append(deepcopy(sample))
            self._history.move_to_end(key)
            while len(self._history) > self.max_objects:
                self._history.popitem(last=False)
            decision.update(reason="awaiting_temporal_interaction_evidence", bbox_xyxy=box,
                interaction_context="hand_near", evidence={"reliable_observations": len(history), "hands": nearby,
                    "ai_uncertainty": uncertainty, "rule": "current_reliable_wrist_geometry_not_broad_roi_overlap"})
            for hand in nearby:
                cluster_route = "hand_cluster_points" in nearby[hand]
                supporting = [old for old in history if hand in old["hands"] and
                              ("hand_cluster_points" in old["hands"][hand]) == cluster_route]
                if len(supporting) < self.min_observations or stamp-supporting[0]["stamp"] < self.min_duration:
                    continue
                previous = supporting[0]
                wd = [nearby[hand]["wrist_xy"][axis]-previous["hands"][hand]["wrist_xy"][axis] for axis in (0, 1)]
                old_center, new_center = _center(previous["box"]), _center(box)
                od = [new_center[axis]-old_center[axis] for axis in (0, 1)]
                wrist_move, object_move = math.hypot(*wd), math.hypot(*od)
                coherence = sum(a*b for a, b in zip(wd, od))/max(wrist_move*object_move, 1e-9)
                residual = math.dist(wd, od)
                if self.require_hand_motion:
                    displacement = max(4., .018*min(width, height))
                    if (min(wrist_move, object_move) < displacement or coherence < .88 or
                            residual > max(3., .45*object_move)):
                        decision["reason"] = "awaiting_matched_hand_and_object_motion"
                        continue
                common_hand_points = set(nearby[hand]["hand_landmark_projection_ids"])
                for old in supporting:
                    common_hand_points.intersection_update(old["hands"][hand]["hand_landmark_projection_ids"])
                if cluster_route:
                    common_primary = set(nearby[hand]["closest_hand_landmark_ids"])
                    for old in supporting:
                        common_primary.intersection_update(old["hands"][hand]["closest_hand_landmark_ids"])
                    if len(common_hand_points) < 2 or not common_primary:
                        decision["reason"] = "hand_cluster_projection_inconsistent"
                        continue
                    decision.update(eligible=True, reason=HAND_CLUSTER_REASON,
                        interaction_context="possible_hand_interaction", context_trusted=True, relation="near_hand")
                    decision["evidence"].update(hand=hand, interval_seconds=stamp-previous["stamp"],
                        contact_is_2d_projection_only=True, geometry_version=HAND_CLUSTER_GEOMETRY,
                        rule="repeated_score_qualified_hand_cluster_near_current_object",
                        primary_hand_landmark_ids=sorted(common_primary),
                        supporting_coarse_hand_landmark_ids=sorted(common_hand_points))
                    break
                contacts = all(old["hands"][hand]["contact_projection"] for old in supporting)
                hand_points_contact=bool(common_hand_points)
                co_motion = (wrist_move >= 2 and object_move >= 2 and coherence >= .8 and
                             residual <= max(3., nearby[hand]["near_limit_px"]))
                if not contacts and not co_motion and not hand_points_contact:
                    decision["reason"] = "nearby_without_contact_or_coherent_motion"
                    continue
                reason = "hand_object_co_motion"
                if not self.require_hand_motion:
                    if contacts:
                        reason = "repeated_contact_projection"
                    elif hand_points_contact:
                        reason = "repeated_coarse_hand_landmark_projection"
                decision.update(eligible=True, reason=reason,
                    interaction_context="possible_hand_interaction", context_trusted=True, relation="near_hand")
                decision["evidence"].update(hand=hand, interval_seconds=stamp-previous["stamp"],
                    wrist_displacement_px=wrist_move, object_displacement_px=object_move,
                    motion_direction_similarity=coherence, relative_motion_residual_px=residual,
                    contact_is_2d_projection_only=contacts or hand_points_contact,
                    supporting_coarse_hand_landmark_ids=sorted(common_hand_points),geometry_version=GEOMETRY_VERSION)
                break
            decisions.append(decision)
        return {"version": VERSION,"geometry_version":GEOMETRY_VERSION,
            "coarse_hand_point_context_enabled":self.use_coarse_hand_points,"decisions": decisions,
            "visible_hand_cluster_context_enabled": self.use_visible_hand_cluster,
            "require_hand_motion":self.require_hand_motion,
            "immediate_hand_question_enabled": self.allow_immediate_hand_question,
            "by_object_key": {value["object_key"]: value for value in decisions if value["object_key"] is not None},
            "status": problem or "CURRENT_EVIDENCE_EVALUATED", "history_objects": len(self._history),
            "pose_status": pose.get("status") if isinstance(pose, dict) and isinstance(pose.get("status"), str) else None,
            "pixels_read": False, "gaze_inferred": False, "activity_classification": None}
