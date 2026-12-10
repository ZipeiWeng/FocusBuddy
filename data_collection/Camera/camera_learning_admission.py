"""Object-only opt-in training admission, never human ground truth or training.

This independent queue does not change the historical human-only exporter.
AI pseudo-labels and user-confirmed CLASSES retain automatically estimated boxes.
The MVP saves a tight target-box crop, with no surrounding margin, for a separate
train-only single-target detection route. Known other objects/unknown regions
intersecting that crop block admission. Undetected overlap can still exist;
neither class confirmation nor cropping certifies complete scene annotations.
"""
from copy import deepcopy
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import threading
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
from .evaluate_live_pipeline import _identity


VERSION = "object_training_admission_v1"
LABEL_STATES = ("AI_PSEUDO_LABEL", "USER_CLASS_CONFIRMED")
LOCAL_QUESTION_CONTRACT = "local_question_fallback_v1"
SOURCE_POLICIES = ("ai_and_user", "user_only")


def _local_only_payload(value):
    """A local source must not carry discarded AI or simulation provenance."""
    return (isinstance(value,dict) and value.get("is_mock")is not True and value.get("simulation")is not True and
        all(value.get(field)is None for field in ("ai_result","last_ai_result","ai_evidence","ai_origin_source_identity")))


def validate_learning_source(record, *, source_policy=None, collection_scope=None):
    """Validate optional new collection provenance without upgrading old data.

    Legacy manifests remain usable by the old mixed route. A User-only
    collection must carry its own exact scope and must contain no AI evidence,
    including an AI suggestion that a user happened to confirm.
    """
    if record.get("is_mock")is True or record.get("simulation")is True or record.get("backend")=="mock":
        raise ValueError("Simulated observations cannot become real learning evidence")
    policy,scope=record.get("learning_source_policy"),record.get("collection_scope")
    if policy is None and scope is None:
        if source_policy=="user_only" or (collection_scope is not None and source_policy!="ai_and_user"):
            raise ValueError("Explicit collection provenance required for this learning branch")
        return
    if policy not in SOURCE_POLICIES or not isinstance(scope,str) or re.fullmatch(r"[0-9a-f]{64}",scope)is None:
        raise ValueError("Invalid learning source policy or collection scope")
    if source_policy is not None and policy!=source_policy:
        raise ValueError("Learning source policy does not match this branch")
    if collection_scope is not None and scope!=collection_scope:
        raise ValueError("Learning sample belongs to another collection scope")
    if policy=="user_only":
        confirmation=record.get("user_class_confirmation") or {}
        if (record.get("label_state")!="USER_CLASS_CONFIRMED" or record.get("label_source")!="User" or
                record.get("verification_status")!="USER_CLASS_CONFIRMED" or
                record.get("source_kind")!="local_detection" or record.get("origin")!="local_question_fallback" or
                record.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or
                record.get("ai_evidence") is not None or record.get("ai_origin_source_identity") is not None or
                confirmation.get("evidence_source")!="local_detection" or confirmation.get("explicit")is not True or
                confirmation.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or
                not _local_only_payload(record) or not _local_only_payload(record.get("local_evidence")or {}) or
                not _local_only_payload(confirmation)):
            raise ValueError("User-only learning rejects AI, simulated or unconfirmed labels")


def _stamp(): return datetime.now(timezone.utc).isoformat(timespec="milliseconds")
def _sha(value): return hashlib.sha256(value).hexdigest()
def _json(value): return (json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)+"\n").encode("utf-8")
def _time(value): return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _box(value, width, height):
    if not isinstance(value, (list, tuple)) or len(value) != 4: raise ValueError("valid_source_bbox_required")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value): raise ValueError("valid_source_bbox_required")
    x1,y1,x2,y2 = map(float, value)
    if not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height: raise ValueError("bbox_outside_source_or_empty")
    return [x1,y1,x2,y2]


def _intersection(a,b): return max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
def _iou(a,b):
    intersection = _intersection(a,b)
    return intersection/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection)


def _class(value):
    if not isinstance(value,str) or not 1 <= len(value.strip()) <= 120: return None
    name = canonical_class(value)
    return None if name in (None,"uncertain","unknown","other","no_object") else name


def _generation(value):
    return ((type(value) is int and value >= 0) or
        (isinstance(value,str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}",value) is not None))


def candidate_token(source, candidate):
    """Bind a later class reply to one source/track/automatic box, not position alone."""
    _identity(source)
    return _sha(_json({"source_identity":source,"candidate_id":candidate.get("candidate_id"),
        "track_id":candidate.get("track_id"),"scene_id":candidate.get("scene_id"),"bbox_xyxy":candidate.get("bbox_xyxy")}))


def _local_learning_evidence(candidate, source, box, track, measured_features):
    """Independent Local/User provenance; a local request ID is never AI transport.

    Actual descriptors are recomputed from current source pixels. Missing or
    changed appearance remains ineligible even after an accepted class reply.
    """
    from .local_question_fallback import _features, _appearance
    local=candidate.get("local_result") or {}; origin=candidate.get("origin_source") or {}
    mapping=track.get("tracking_validation") or {}; key=_identity(source)
    if (candidate.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or candidate.get("source_kind")!="local_detection" or
            candidate.get("origin")!="local_question_fallback" or candidate.get("ai_result") is not None or
            local.get("status")!="detected" or local.get("visibility")!="visible" or _class(local.get("class_name")) is None or
            not isinstance(local.get("model_name"),str) or not local["model_name"] or
            type(local.get("confidence")) not in (int,float) or not math.isfinite(local["confidence"]) or not 0<=local["confidence"]<=1 or
            _identity(local.get("source_identity") or {})!=key or list(local.get("bbox_xyxy") or [])!=box or
            origin.get("source_kind")!="local_detection" or not isinstance(origin.get("request_id"),str) or
            not origin["request_id"].startswith("local_question_") or not origin.get("model")):
        raise ValueError("explicit_local_question_provenance_required")
    anchor=_identity(origin)
    if (mapping.get("status")!="VALIDATED" or mapping.get("algorithm")!="local_engine_track_continuity_v1" or
            _identity(track.get("origin_source") or {})!=anchor or
            _identity(mapping.get("anchor_source_identity") or {})!=anchor or
            _identity(mapping.get("current_source_identity") or {})!=key or
            _identity({k:mapping.get("current_"+k) for k in source})!=key or
            anchor[0]!=key[0] or anchor[1]>key[1] or _time(anchor[3])>_time(key[3]) or
            mapping.get("engine_track_id")!=candidate.get("track_id") or
            mapping.get("engine_generation")!=candidate.get("generation") or
            type(mapping.get("observed_frame_steps"))is not int or mapping["observed_frame_steps"]<2):
        raise ValueError("local_question_source_track_mapping_required")
    anchor_features=_features(candidate.get("anchor_visual_features"));current=_features(candidate.get("current_visual_features"))
    adjacent=_features(candidate.get("adjacent_visual_features"));measured=_features(measured_features)
    if None in (anchor_features,current,adjacent,measured) or current!=measured:
        raise ValueError("local_question_actual_appearance_evidence_required")
    anchor_score=_appearance(anchor_features,current);adjacent_score=_appearance(adjacent,current)
    history=candidate.get("temporal_observations") or []
    if len(history)<2 or _identity(candidate.get("adjacent_source_identity") or {})!=_identity(history[-2].get("source_identity") or {}):
        raise ValueError("local_question_adjacent_appearance_source_required")
    detections=candidate.get("local_detection_evidence")
    if not isinstance(detections,list) or not 1<=len(detections)<=32:
        raise ValueError("local_question_actual_raw_detection_required")
    matched=[]
    for item in detections:
        confidence=item.get("confidence");raw_box=item.get("bbox_xyxy")
        if (item.get("source_identity")==source and isinstance(raw_box,list) and len(raw_box)==4 and
                all(type(v)in (int,float)and math.isfinite(v)for v in raw_box)and
                raw_box[0]<raw_box[2]and raw_box[1]<raw_box[3]and
                _iou(box,raw_box)>=.65 and _class(item.get("class_name"))==_class(local["class_name"])and
                item.get("model_name")==local["model_name"]and type(confidence)in(int,float)and
                math.isfinite(confidence)and abs(confidence-local["confidence"])<1e-8):matched.append(item)
    if not matched or any(item.get("class_evidence")!="local_detector"for item in history[-2:]):
        raise ValueError("local_question_actual_raw_detection_required")
    for label,score in (("anchor",anchor_score),("adjacent",adjacent_score)):
        claimed=mapping.get(label+"_appearance_similarity")
        if (type(score)not in (int,float) or not .94<=score<=1 or type(claimed)not in (int,float) or
                not math.isfinite(claimed) or abs(claimed-score)>1e-8):
            raise ValueError("local_question_actual_appearance_continuity_required")
    if (candidate.get("source_bbox_xyxy") is None or not _generation(candidate.get("generation")) or
            track.get("generation")!=candidate["generation"]):raise ValueError("local_question_original_box_generation_required")
    return {"local_question_contract":LOCAL_QUESTION_CONTRACT,"origin":"local_question_fallback","source_kind":"local_detection",
        "origin_source":deepcopy(origin),"source_bbox_xyxy":deepcopy(candidate["source_bbox_xyxy"]),
        "local_result":deepcopy(local),"anchor_visual_features":anchor_features,"current_visual_features":current,
        "adjacent_visual_features":adjacent,"adjacent_source_identity":deepcopy(candidate["adjacent_source_identity"]),
        "local_detection_evidence":deepcopy(matched),
        "anchor_appearance_similarity":anchor_score,"adjacent_appearance_similarity":adjacent_score}


@dataclass(frozen=True)
class AdmissionConfig:
    max_ai_uncertainty: float = .20
    min_temporal_frames: int = 2
    max_temporal_span_seconds: float = 3.
    min_temporal_iou: float = .35
    min_crop_side_pixels: int = 12
    min_sharpness: float = 5.
    min_contrast: float = 4.
    max_clipped_fraction: float = .85
    allow_stable_local_class_disagreement: bool = False

    def __post_init__(self):
        for name,value in asdict(self).items():
            if name=="allow_stable_local_class_disagreement":
                if type(value)is not bool:raise ValueError("Explicit stable-disagreement policy required")
                continue
            if type(value) not in (int,float) or not math.isfinite(value): raise ValueError("Finite admission thresholds required: "+name)
        if not (0 <= self.max_ai_uncertainty <= .5 and type(self.min_temporal_frames) is int and 2 <= self.min_temporal_frames <= 20 and
                0 < self.max_temporal_span_seconds <= 30 and 0 < self.min_temporal_iou <= 1 and
                type(self.min_crop_side_pixels) is int and 4 <= self.min_crop_side_pixels <= 256 and
                self.min_sharpness >= 0 and self.min_contrast >= 0 and 0 <= self.max_clipped_fraction <= 1):
            raise ValueError("Invalid bounded admission thresholds")


class AdmissionStore:
    """No directory or file is created until an opted-in candidate is admitted.

    candidate contract: candidate_id/track_id/scene_id/bbox_xyxy/source_identity;
    ai_result with completed+validated transport, model/request_id and its exact
    source_identity; track with state=TRACKED, continuity_valid=True, unchanged
    appearance, no occlusion and exact source identity; temporal_observations
    with source_identity/track_id/scene_id/bbox_xyxy/class_name; context_objects
    contains other known object/unknown-region boxes (never the target itself).
    """
    def __init__(self, root, user_id="local", *, allow_training_images=False,
            logging_mode="development", config=None, reserved_source_hashes=(), reserved_groups=(),
            source_policy="ai_and_user", collection_scope=None):
        if not isinstance(user_id,str) or re.fullmatch(r"[A-Za-z0-9_-]{1,64}",user_id) is None: raise ValueError("Safe private user_id required")
        if logging_mode not in ("development","minimal","ephemeral"): raise ValueError("Unknown logging mode")
        self.root = local_path(root)/"users"/user_id
        if source_policy not in SOURCE_POLICIES:raise ValueError("Unknown learning source policy")
        self.source_policy=source_policy
        expected_scope=_sha(_json({"contract":"learning_collection_scope_v1","root":str(self.root.resolve()),
            "source_policy":source_policy}))
        if collection_scope is not None and collection_scope!=expected_scope:
            raise ValueError("Collection scope must match this private store and source policy")
        self.collection_scope=expected_scope
        self.user_id = user_id; self.allow_training_images = allow_training_images is True; self.logging_mode = logging_mode
        self.config = config or AdmissionConfig()
        if not isinstance(self.config,AdmissionConfig): raise TypeError("AdmissionConfig required")
        self.reserved_source_hashes = set(reserved_source_hashes); self.reserved_groups = {tuple(v) for v in reserved_groups}
        if any(not isinstance(v,str) or re.fullmatch(r"[0-9a-f]{64}",v) is None for v in self.reserved_source_hashes):
            raise ValueError("Reserved source hashes must be SHA256")
        self._lock = threading.RLock()

    def _evaluate(self, frame, source, candidate, confirmation):
        import cv2
        import numpy as np
        key = _identity(source)
        if not isinstance(frame,np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("exact_bgr_source_pixels_required")
        if _sha(frame.tobytes()) != key[-1]: raise ValueError("source_pixel_hash_mismatch")
        if not isinstance(candidate,dict): raise ValueError("candidate_object_required")
        if any(isinstance(value,dict)and(value.get("is_mock")is True or value.get("simulation")is True or value.get("backend")=="mock")
                for value in(source,candidate,candidate.get("ai_result"),candidate.get("track"),confirmation)):
            raise ValueError("simulated_observations_cannot_train_real_models")
        if self.source_policy=="user_only" and (not _local_only_payload(candidate) or
                confirmation is not None and not _local_only_payload(confirmation)):
            raise ValueError("user_only_rejects_ai_or_simulated_provenance")
        if _identity(candidate.get("source_identity") or {}) != key: raise ValueError("candidate_source_mismatch")
        track_id,scene_id = candidate.get("track_id"),candidate.get("scene_id")
        if any(not isinstance(v,str) or not 1 <= len(v) <= 160 for v in (candidate.get("candidate_id"),track_id,scene_id)):
            raise ValueError("candidate_track_and_scene_required")
        if key[-1] in self.reserved_source_hashes or (source["session_id"],scene_id) in self.reserved_groups:
            raise ValueError("reserved_validation_or_test_source")
        height,width = frame.shape[:2]; box = _box(candidate.get("bbox_xyxy"),width,height)
        ai = candidate.get("ai_result") or {}; track = candidate.get("track") or {}
        local_route=(candidate.get("source_kind")=="local_detection" or candidate.get("local_question_contract") is not None)
        if not local_route and (ai.get("response_status") != "completed" or ai.get("schema_validated") is not True or
                ai.get("annotation_transport_status") != "valid" or ai.get("error_code") or
                ai.get("status") not in ("confirmed_candidate","ambiguous","unknown") or
                not isinstance(ai.get("model"),str) or not ai["model"] or not isinstance(ai.get("request_id"),str) or not ai["request_id"]):
            raise ValueError("completed_validated_ai_transport_required")
        ai_key = _identity((candidate.get("origin_source") if local_route else ai.get("source_identity")) or {})
        mapping = None
        if ai_key != key or local_route:
            mapping = track.get("tracking_validation") or {}
            mapped_identity = {name:mapping.get("current_"+name) for name in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
            similarity = mapping.get("appearance_similarity")
            if (_identity(track.get("origin_source") or {}) != ai_key or mapping.get("status") != "VALIDATED" or
                    _identity(mapped_identity) != key or not _generation(candidate.get("generation")) or
                    track.get("generation") != candidate["generation"] or type(mapping.get("observed_frame_steps")) is not int or
                    mapping["observed_frame_steps"] < 2 or type(similarity) not in (int,float) or
                    not math.isfinite(similarity) or not .8 <= similarity <= 1):
                raise ValueError("ai_source_mismatch_without_validated_current_track_mapping")
        if (_identity(track.get("source_identity") or {}) != key or track.get("track_id") != track_id or
                track.get("scene_id") != scene_id or track.get("state") not in ("TRACKED","SOURCE_MATCHED") or
                track.get("continuity_valid") is not True or track.get("appearance_changed") is not False or
                track.get("occluded") is not False): raise ValueError("reliable_same_scene_source_track_required")
        scope = track.get("identity_scope", "live_track")
        if scope not in ("live_track","training_source_sequence") or (track.get("state") == "SOURCE_MATCHED" and scope != "training_source_sequence"):
            raise ValueError("explicit_training_sequence_identity_scope_required")
        if (candidate.get("generation") is not None or track.get("generation") is not None) and (
                not _generation(candidate.get("generation")) or track.get("generation") != candidate["generation"]):
            raise ValueError("track_generation_changed")
        if candidate.get("visibility",ai.get("visibility")) != "visible": raise ValueError("visible_localized_target_required")
        history = candidate.get("temporal_observations")
        if not isinstance(history,list) or not self.config.min_temporal_frames <= len(history) <= 60:
            raise ValueError("insufficient_temporal_evidence")
        previous = None; seen = set(); classes = set(); canonical_history = []
        for item in history:
            item_key = _identity(item.get("source_identity") or {})
            current_box = _box(item.get("bbox_xyxy"),width,height)
            if (item_key[0] != key[0] or item.get("scene_id") != scene_id or item.get("track_id") != track_id or
                    item.get("appearance_changed") is not False or item.get("occluded") is not False or
                    item_key[-1] in seen or ("generation" in item and item["generation"] != candidate.get("generation"))):
                raise ValueError("temporal_track_scene_or_duplicate_conflict")
            if previous and (item_key[1] <= previous[0][1] or _time(item_key[3]) <= _time(previous[0][3]) or
                    _iou(previous[1],current_box) < self.config.min_temporal_iou): raise ValueError("temporal_discontinuity")
            seen.add(item_key[-1]); previous = (item_key,current_box)
            name = _class(item.get("class_name"))
            if name: classes.add(name)
            canonical_history.append({"source_identity":deepcopy(item["source_identity"]),"bbox_xyxy":current_box,
                "track_id":track_id,"scene_id":scene_id,"class_name":name,"appearance_changed":False,"occluded":False})
            if item.get("class_evidence") in ("local_detector","no_independent_local_class_observation"):
                canonical_history[-1]["class_evidence"] = item["class_evidence"]
        if previous[0] != key or _iou(previous[1],box) < .95: raise ValueError("latest_temporal_source_mismatch")
        span = (_time(key[3])-_time(history[0]["source_identity"]["timestamp_utc"])).total_seconds()
        if not 0 < span <= self.config.max_temporal_span_seconds: raise ValueError("temporal_window_outside_bound")
        bounds = [math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])]
        if min(bounds[2]-bounds[0],bounds[3]-bounds[1]) < self.config.min_crop_side_pixels: raise ValueError("target_crop_too_small")
        context = candidate.get("context_objects")
        if not isinstance(context,list) or len(context)>256: raise ValueError("explicit_bounded_other_object_context_required")
        for other in context:
            other_box = _box(other.get("bbox_xyxy"),width,height)
            if _intersection(bounds,other_box)>0: raise ValueError("other_or_unknown_object_intersects_tight_crop")
        crop = frame[bounds[1]:bounds[3],bounds[0]:bounds[2]].copy(); gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
        quality = {"sharpness_laplacian_variance":float(cv2.Laplacian(gray,cv2.CV_64F).var()),
            "contrast_stddev":float(gray.std()),"clipped_fraction":float(((gray<=2)|(gray>=253)).mean())}
        if (quality["sharpness_laplacian_variance"] < self.config.min_sharpness or quality["contrast_stddev"] < self.config.min_contrast or
                quality["clipped_fraction"] > self.config.max_clipped_fraction): raise ValueError("insufficient_measured_crop_quality")
        local_evidence=None
        if local_route:
            from .verification_engine import extract_visual_features
            _box(candidate.get("source_bbox_xyxy"),width,height)
            local_evidence=_local_learning_evidence(candidate,source,box,track,extract_visual_features(crop))
        token = candidate_token(source,candidate); ai_name = _class(ai.get("object_class")); name = ai_name
        uncertainty = ai.get("uncertainty"); confirmed = None
        if confirmation is not None:
            original_reply_source = confirmation.get("confirmed_origin_source_identity") if isinstance(confirmation,dict) else None
            presentation_key = key
            if original_reply_source is not None:
                original_key = _identity(original_reply_source)
                if (confirmation.get("live_context_verified") is not True or original_key[0] != key[0] or
                        _time(original_key[3]) > _time(key[3])): raise ValueError("prior_user_answer_requires_verified_current_binding")
                presentation_key = original_key
            if (not isinstance(confirmation,dict) or confirmation.get("label_source") != "User" or
                    confirmation.get("scope") != "object_class_only" or confirmation.get("explicit") is not True or
                    confirmation.get("status") not in ("confirmed","corrected") or confirmation.get("candidate_token") != token or
                    confirmation.get("track_id") != track_id or _identity(confirmation.get("source_identity") or {}) not in (key,ai_key) or
                    _identity(confirmation.get("presentation_source_identity") or confirmation.get("source_identity") or {}) != presentation_key or
                    not isinstance(candidate.get("target_id"),str) or not candidate["target_id"] or
                    not _generation(candidate.get("generation")) or
                    track.get("generation") != candidate["generation"] or
                    confirmation.get("target_id") != candidate["target_id"] or confirmation.get("generation") != candidate["generation"] or
                    confirmation.get("presentation_acknowledged") is not True or
                    not isinstance(confirmation.get("confirmation_id"),str) or not confirmation["confirmation_id"]):
                raise ValueError("explicit_source_bound_user_class_confirmation_required")
            name = _class(confirmation.get("class_name"))
            if name is None: raise ValueError("specific_user_class_required")
            if local_route:
                question_source=confirmation.get("original_question_source_identity") or {}
                displayed=confirmation.get("presentation_track_observation")or {}
                if (_identity(question_source)!=ai_key or question_source.get("bbox_xyxy")!=candidate["source_bbox_xyxy"] or
                        confirmation.get("evidence_source")!="local_detection" or
                        confirmation.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or
                        _identity(displayed.get("source_identity")or {})!=presentation_key or
                        displayed.get("track_id")!=track_id or displayed.get("generation")!=candidate["generation"]or
                        displayed.get("scene_id")!=scene_id or
                        _box(displayed.get("bbox_xyxy"),width,height)!=confirmation.get("presentation_bbox_xyxy")):
                    raise ValueError("local_question_exact_original_user_answer_required")
            confirmed = {field:deepcopy(confirmation.get(field)) for field in ("confirmation_id","label_source","scope","explicit","status",
                "candidate_token","track_id","source_identity","class_name","target_id","generation","presentation_acknowledged","presentation_source_identity")}
            if local_route:
                confirmed.update(original_question_source_identity=deepcopy(question_source),evidence_source="local_detection",
                    local_question_contract=LOCAL_QUESTION_CONTRACT,presentation_track_observation=deepcopy(displayed),
                    presentation_bbox_xyxy=deepcopy(confirmation["presentation_bbox_xyxy"]))
            if original_reply_source is not None:
                confirmed.update(confirmed_origin_source_identity=deepcopy(original_reply_source),live_context_verified=True,
                    confirmation_evidence_kind="derived_current_binding_of_prior_user_class_answer")
            state = "USER_CLASS_CONFIRMED"
        else:
            if local_route:
                return {"status":"PENDING_USER","reason":"local_question_requires_explicit_current_user_class_answer",
                    "candidate_token":token,"user_class_confirmation_required":True,"ai_evidence":None,
                    "source_kind":"local_detection","local_question_contract":LOCAL_QUESTION_CONTRACT}
            low = (ai_name is None or type(uncertainty) not in (int,float) or
                not math.isfinite(uncertainty) or not 0 <= uncertainty <= self.config.max_ai_uncertainty)
            conflict=(len(classes)>1 if self.config.allow_stable_local_class_disagreement else any(old!=ai_name for old in classes))
            if low or conflict:
                return {"status":"PENDING_USER","reason":"class_uncertainty_or_temporal_conflict","candidate_token":token,"user_class_confirmation_required":True}
            state = "AI_PSEUDO_LABEL"
        return {"status":"ELIGIBLE","state":state,"class_name":name,"candidate_token":token,
            "candidate_id":candidate["candidate_id"],"token_bbox_xyxy":deepcopy(candidate["bbox_xyxy"]),"visibility":"visible",
            "candidate_generation":candidate.get("generation"),
            "candidate_target_id":candidate.get("target_id"),
            "source_identity":deepcopy(source),"track_id":track_id,"scene_id":scene_id,"source_bbox_xyxy":box,
            "track_identity_scope":scope,
            "ai_origin_source_identity":None if local_route else deepcopy(ai["source_identity"]),"current_track_mapping":deepcopy(mapping),
            **({"local_question_contract":LOCAL_QUESTION_CONTRACT,"source_kind":"local_detection","origin":"local_question_fallback",
                "local_evidence":local_evidence}if local_route else {}),
            "track_evidence":{k:deepcopy(track.get(k)) for k in ("state","continuity_valid","appearance_changed","occluded","generation","origin_source","source_identity","track_id","scene_id")},
            "context_objects":[{"bbox_xyxy":_box(v["bbox_xyxy"],width,height),"class_name":_class(v.get("class_name"))} for v in context],
            "context_overlap_checked":True,"source_width":width,"source_height":height,"source_pixel_integrity_verified_at_admission":True,
            "crop_bounds_xyxy":bounds,"target_bbox_in_crop":[box[0]-bounds[0],box[1]-bounds[1],box[2]-bounds[0],box[3]-bounds[1]],
            "quality":quality,"temporal_observations":canonical_history,"temporal_span_seconds":span,
            "local_model_classes":sorted(classes),"ai_local_class_disagreement":None if local_route else any(old!=ai_name for old in classes),
            "ai_evidence":None if local_route else {k:deepcopy(ai.get(k)) for k in ("request_id","model","status","response_status","schema_validated",
                "annotation_transport_status","object_class","uncertainty","source_identity")},
            "user_class_confirmation":confirmed,"_crop":crop}

    def admit(self, frame, source, candidate, user_confirmation=None):
        result = {"schema_version":VERSION,"training_started":False,"model_weights_modified":False,
            "cloud_requests_enabled":False,"human_bbox_verified":False,"bbox_verified":False,
            "full_image_complete":False,"annotation_complete":False,"is_ground_truth":False}
        if not self.allow_training_images or self.logging_mode == "ephemeral":
            return {**result,"status":"DISABLED","reason":"training_image_consent_missing_or_ephemeral"}
        with self._lock:
            try: checked = self._evaluate(frame,source,candidate,user_confirmation)
            except (ValueError,TypeError,KeyError,AttributeError,OverflowError) as error:
                return {**result,"status":"REJECTED","reason":str(error)}
            if checked["status"] != "ELIGIBLE": return {**result,**checked}
            if self.source_policy=="user_only" and (candidate.get("source_kind")!="local_detection" or
                    candidate.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or
                    candidate.get("ai_result")is not None or checked.get("state")!="USER_CLASS_CONFIRMED"):
                return {**result,"status":"REJECTED","reason":"user_only_learning_requires_explicit_local_user_label"}
            import cv2
            crop = checked.pop("_crop"); object_key = _sha(_json({"source_frame_sha256":source["source_frame_sha256"],"source_bbox_xyxy":checked["source_bbox_xyxy"]}))
            admission_key = _sha(_json({"object_key":object_key,"class_name":checked["class_name"],"state":checked["state"]}))
            directory = self.root/"queues"/checked["state"].lower()/admission_key
            if directory.exists():
                if not (directory/"manifest.json").is_file():
                    return {**result,"status":"REJECTED","reason":"incomplete_prior_admission_artifact","record_directory":str(directory)}
                return {**result,"status":"DUPLICATE","reason":"exact_source_box_label_already_queued",
                    "admission_key":admission_key,"record_directory":str(directory),"manifest_path":str(directory/"manifest.json")}
            encoded_ok,encoded = cv2.imencode(".png",crop)
            if not encoded_ok: return {**result,"status":"REJECTED","reason":"crop_encoding_failed"}
            data = encoded.tobytes(); identifier = uuid4().hex
            record = {**result,**checked,"status":"ADMITTED","sample_id":identifier,"admission_key":admission_key,
                "learning_source_policy":self.source_policy,"collection_scope":self.collection_scope,
                "object_key":object_key,"created_at_utc":_stamp(),"user_id":self.user_id,"label_state":checked["state"],
                "label_source":"AI" if checked["state"] == "AI_PSEUDO_LABEL" else "User",
                "verification_status":"PSEUDO_LABEL" if checked["state"] == "AI_PSEUDO_LABEL" else "USER_CLASS_CONFIRMED",
                "image_path":"crop.png","image_sha256":_sha(data),"exact_crop_pixel_hash":_sha(crop.tobytes()),
                "crop_width":crop.shape[1],"crop_height":crop.shape[0],"taxonomy_version":TAXONOMY_VERSION,
                "crop_policy":"tight_source_bbox_floor_ceil_pixel_rounding_only_no_margin",
                "training_route":"train_only_single_target_detection_crop","standard_human_export_eligible":False,
                "sample_consent":True,"split":"train","exclude_from_independent_evaluation":True,
                "validation_required_before_model_adoption":True,"admission_config":asdict(self.config),
                "limitations":["The box is automatic, not human verified; class confirmation verifies no geometry.",
                    "A tight crop and known-context exclusion do not prove no undetected/overlapping object remains.",
                    "Pseudo-label admission is not model training, accuracy evidence, or permission to replace runtime weights."]}
            validate_learning_source(record,source_policy=self.source_policy,collection_scope=self.collection_scope)
            try: directory.mkdir(parents=True,exist_ok=False)
            except FileExistsError:
                return {**result,"status":"REJECTED","reason":"concurrent_admission_in_progress","record_directory":str(directory)}
            with (directory/".gitignore").open("x",encoding="utf-8") as stream: stream.write("*\n")
            with (directory/"crop.png").open("xb") as stream: stream.write(data)
            with (directory/"manifest.json").open("xb") as stream: stream.write(_json(record))
            return {**record,"record_directory":str(directory),"manifest_path":str(directory/"manifest.json")}

    def list_samples(self):
        """Read admitted crops, verify integrity; user class corrections supersede pseudo evidence in exports."""
        import cv2
        import numpy as np
        samples = []
        for state in LABEL_STATES:
            for path in sorted((self.root/"queues"/state.lower()).glob("*/manifest.json")):
                record = json.loads(path.read_bytes())
                if (record.get("schema_version") != VERSION or record.get("status") != "ADMITTED" or
                        record.get("label_state") != state or record.get("user_id") != self.user_id or record.get("split") != "train" or
                        record.get("human_bbox_verified") is not False or record.get("full_image_complete") is not False or
                        record.get("image_path") != "crop.png"): raise ValueError("Admission record contract changed")
                if self.source_policy=="user_only":
                    validate_learning_source(record,source_policy=self.source_policy,collection_scope=self.collection_scope)
                else:
                    validate_learning_source(record)
                data = (path.parent/"crop.png").read_bytes(); pixels = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                if pixels is None or _sha(data) != record["image_sha256"] or _sha(pixels.tobytes()) != record["exact_crop_pixel_hash"]:
                    raise ValueError("Admitted crop image changed")
                samples.append({**record,"record_directory":str(path.parent),"manifest_path":str(path),"manifest_sha256":_sha(path.read_bytes())})
        return samples

    def snapshot_train_queue(self, output_parent):
        """Executable data interface for a separate mixed train-only exporter; never trains."""
        if not self.allow_training_images or self.logging_mode == "ephemeral": raise PermissionError("Training image export needs its explicit consent")
        samples = self.list_samples(); confirmed = {v["object_key"] for v in samples if v["label_state"] == "USER_CLASS_CONFIRMED"}
        selected = [v for v in samples if v["label_state"] == "USER_CLASS_CONFIRMED" or v["object_key"] not in confirmed]
        # Multiple different user corrections on one source retain history;
        # only the last explicit class revision is supplied for training.
        latest = {}
        for sample in sorted(selected,key=lambda v:(v["created_at_utc"],v["sample_id"])): latest[sample["object_key"]] = sample
        value = {"schema_version":"object_training_admission_snapshot_v1","created_at_utc":_stamp(),"user_id":self.user_id,
            "samples":list(latest.values()),"sample_count":len(latest),"label_states":dict((s,sum(v["label_state"]==s for v in latest.values())) for s in LABEL_STATES),
            "training_started":False,"model_weights_modified":False,"split":"train","validation_sources_must_be_independent_human_labels":True}
        directory = local_path(output_parent)/("admission_snapshot_"+uuid4().hex)
        directory.mkdir(parents=True,exist_ok=False)
        with (directory/".gitignore").open("x",encoding="utf-8") as stream: stream.write("*\n")
        with (directory/"manifest.json").open("xb") as stream: stream.write(_json(value))
        return {"directory":str(directory),"manifest_path":str(directory/"manifest.json"),**value}

    def create_user_review(self,frame,source,**options):
        """Explicit manual missed-object entry; no detection or ROI is required."""
        from .camera_user_review_learning import create_user_review
        return create_user_review(self,frame,source,**options)

    def admit_reviewed_frame(self,selection,**options):
        from .camera_user_review_learning import admit_user_review
        return admit_user_review(self,selection,**options)

    def list_reviewed_frames(self):
        from .camera_user_review_learning import read_user_review_admissions
        return read_user_review_admissions(self)
