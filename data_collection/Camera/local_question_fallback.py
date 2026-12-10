"""RAM-only local question candidates when cloud identity remains unresolved.

This module follows the existing local engine's track/generation continuity;
it never reassociates objects by location. It does not establish hand contact,
speak, save pixels, call an API or turn a detector suggestion into a label.
The interaction gate and actually displayed current-target ACK remain required.
"""
from collections import Counter, OrderedDict
from copy import deepcopy
from datetime import datetime
import math
import re
from uuid import uuid4


CONTRACT = "local_question_fallback_v1"
SOURCE_FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _source(value):
    if not isinstance(value, dict):return None
    if (type(value.get("frame_id")) is not int or value["frame_id"] < 0 or
            not all(isinstance(value.get(key), str) and value[key] for key in ("session_id", "sample_id")) or
            not isinstance(value.get("source_frame_sha256"), str) or
            re.fullmatch(r"[0-9a-f]{64}", value["source_frame_sha256"]) is None):return None
    try:
        stamp = datetime.fromisoformat(value["timestamp_utc"].replace("Z", "+00:00"))
        if stamp.tzinfo is None:return None
    except (KeyError, AttributeError, ValueError, TypeError, OverflowError):return None
    return {key: value[key] for key in SOURCE_FIELDS}


def _box(value, width, height):
    if (not isinstance(value, (list, tuple)) or len(value) != 4 or not all(_finite(x) for x in value) or
            not 0 <= value[0] < value[2] <= width or not 0 <= value[1] < value[3] <= height):return None
    return list(map(float, value))


def _iou(a, b):
    area = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area/union if union > 0 else 0.


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100:return None
    name = value.strip()
    if name.casefold() in ("person", "unknown", "uncertain", "none", "null", "unidentified"):return None
    return name


def _features(value):
    """Validate the engine's small descriptor, never accept arrays or pixels."""
    if not isinstance(value,dict) or value.get("version")!="appearance_v1":return None
    for key,length in (("histogram",24),("thumbnail",64)):
        values=value.get(key)
        if (not isinstance(values,list) or len(values)!=length or
                not all(_finite(v) and 0<=v<=1 for v in values)):return None
    if not .99<=math.sqrt(sum(v*v for v in value["histogram"]))<=1.01:return None
    result={key:deepcopy(value[key])for key in ("version","histogram","thumbnail")}
    mean=value.get("mean_bgr")
    if isinstance(mean,list) and len(mean)==3 and all(_finite(v)and 0<=v<=1 for v in mean):result["mean_bgr"]=list(mean)
    fingerprint=value.get("fingerprint")
    if isinstance(fingerprint,str) and re.fullmatch(r"[0-9a-f]{20}",fingerprint):result["fingerprint"]=fingerprint
    return result


def _appearance(first,second):
    if first is None or second is None:return None
    # Reuse exactly the local tracker's actual descriptor comparison; do not
    # translate missing information to a perfect match.
    if __package__:from .verification_engine import appearance_similarity
    else:from verification_engine import appearance_similarity
    score=appearance_similarity(first,second)
    return float(score)if _finite(score) else None


class LocalQuestionFallback:
    """observe returns question_targets and source_proposals, never permission to speak.

    ``local_detections=None`` uses the engine's same-frame decision factors.
    Supplying an empty detections list means no local object was measured and
    cannot manufacture a candidate. With actual detections, a unique spatial
    group must agree with the engine track; duplicate Full/ROI boxes are okay.
    """
    def __init__(self, *, wait_seconds=5., low_confidence=.9, min_observations=2,
                 max_gap_seconds=3., min_image_quality=.15, max_objects=24):
        if (not _finite(wait_seconds) or not 0 <= wait_seconds <= 30 or
                not _finite(low_confidence) or not 0 < low_confidence <= 1 or
                type(min_observations) is not int or not 2 <= min_observations <= 10 or
                not _finite(max_gap_seconds) or not 0 < max_gap_seconds <= 5 or
                not _finite(min_image_quality) or not 0 <= min_image_quality <= 1 or
                type(max_objects) is not int or not 1 <= max_objects <= 128):
            raise ValueError("Invalid bounded local-question fallback settings")
        self.wait_seconds, self.low_confidence = float(wait_seconds), float(low_confidence)
        self.min_observations, self.max_gap = min_observations, float(max_gap_seconds)
        self.min_image_quality, self.max_objects = float(min_image_quality), max_objects
        self._states = OrderedDict(); self._asked = OrderedDict(); self._confirmed = OrderedDict()
        self._last_source = self._last_time = self._scene = None

    def reset(self, reason="scene_reset"):
        self._states.clear()
        self._last_source = self._last_time = self._scene = None
        # Asked/confirmed IDs remain bounded suppression receipts, never labels.

    def _remember(self, mapping, key):
        if not all(isinstance(value, str) and value for value in key):return False
        mapping[key] = True; mapping.move_to_end(key)
        while len(mapping) > self.max_objects*4:mapping.popitem(last=False)
        return True

    def mark_asked(self, track_id, generation):
        """Suppress another offer, retaining the live target for an active answer."""
        return self._remember(self._asked, (track_id, generation))

    def mark_confirmed(self, track_id, generation):
        """Only the caller with an actual accepted reply should invoke this."""
        key = (track_id, generation)
        result = self._remember(self._confirmed, key); self._states.pop(key, None)
        return result

    def _local(self, obj, detections, width, height, *, retain_dialogue=False):
        decision = obj.get("decision") or {}
        if not isinstance(decision, dict):return None
        factors = decision.get("factors") or {}
        if not isinstance(factors, dict):return None
        box = _box(obj.get("bbox_xyxy"), width, height)
        if box is None or min(box[2]-box[0], box[3]-box[1]) < 3 or (
                box[2]-box[0])*(box[3]-box[1]) > .35*width*height:return None
        quality = factors.get("current_image_quality") or {}
        if (not isinstance(quality, dict) or not _finite(quality.get("score")) or
                quality["score"] < self.min_image_quality or quality.get("status") in ("POOR", "TOO_SMALL")):
            return None
        identity = obj.get("object_identity") or {}
        if not isinstance(identity, dict):return None
        if (identity.get("label_verification") in ("USER_OR_HUMAN_VERIFIED", "USER_CONFIRMED", "HUMAN_VERIFIED") or
                identity.get("source") == "verified_memory"):return None
        if (identity.get("status") == "confirmed_candidate" and
                identity.get("source") in ("ai_result", "ai_track_cache") and
                _finite(identity.get("uncertainty")) and identity["uncertainty"] <= 1-self.low_confidence+1e-12
                and not retain_dialogue):
            return None
        score = factors.get("local_detection_confidence")
        name = _name(factors.get("raw_local_class") or factors.get("local_class"))
        model = obj.get("model_name") or obj.get("original_yolo_model") or "local_detector"
        support_indices = None
        raw_label_disagreement = False
        if detections is not None:
            matches = []
            for index, raw in enumerate(detections):
                if not isinstance(raw, dict):continue
                raw_box = _box(raw.get("bbox_xyxy"), width, height)
                raw_score = raw.get("confidence"); raw_name = _name(raw.get("class_name"))
                if raw_box and _iou(box, raw_box) >= .65 and raw_name and _finite(raw_score) and 0 <= raw_score <= 1:
                    matches.append((raw_score, raw_name, raw_box, raw.get("model_name"), index))
            if not matches:return None
            if any(_iou(a[2], b[2]) < .65 for index, a in enumerate(matches) for b in matches[index+1:]):return None
            support_indices = [value[4] for value in matches]
            raw_label_disagreement = len({value[1].casefold() for value in matches}) > 1
            score, name, _, raw_model, _ = max(matches, key=lambda value:value[0])
            model = raw_model or model
        if not _finite(score) or not 0 <= score <= 1 or not name:return None
        conflict = factors.get("class_conflict") is True or raw_label_disagreement
        # Confidence decides whether to START a question. Once the existing
        # displayed dialogue has been acknowledged, the same unique current
        # track must remain bindable while the user answers, even if YOLO
        # crosses .90. All source, geometry, quality and appearance checks stay.
        if score >= self.low_confidence and not conflict and not retain_dialogue:return None
        # Immutable Windows weight locations can exceed 200 characters (the
        # real OneDrive baseline path is 232). This is provenance metadata,
        # not recognition confidence or evidence quality; retain it intact.
        if not isinstance(model, str) or not model or len(model) > 4096:return None
        ai = obj.get("last_ai_result") or {}
        if not isinstance(ai, dict):return None
        reason = ("cloud_unavailable" if ai.get("status") in ("error", "unavailable") or
                  "budget" in str(decision.get("reason", "")) else
                  "cloud_unresolved" if ai.get("status") in ("unknown", "ambiguous") else
                  "cloud_pending" if decision.get("action") in ("pending", "verify", "selecting_best_frame") else
                  "no_reliable_cloud_identity")
        return {"box":box, "confidence":float(score), "class_name":name, "model_name":model,
                "class_conflict":conflict, "quality":deepcopy(quality), "wait_reason":reason,
                "raw_support_indices":support_indices, "raw_label_disagreement":raw_label_disagreement}

    def observe(self, meta, verification, pose=None, hand_roi=None, local_detections=None, *,
                immediate_hand_proximity=None):
        source = _source(meta); result = {"contract":CONTRACT, "question_targets":[], "source_proposals":[],
            "events":[], "candidate_decisions":[], "status":"WAITING", "new_api_requests":0, "writes_images":False,
            "interaction_validated":False, "requires_interaction_gate":True}
        width, height = (meta.get("frame_width"), meta.get("frame_height")) if isinstance(meta, dict) else (None, None)
        verified_source = _source(verification)
        if (source is None or verified_source != source or type(width) is not int or type(height) is not int or min(width, height) < 2):
            self.reset(); result["status"]="INVALID_CURRENT_SOURCE"; return result
        if (meta.get("camera_status", "CONNECTED") != "CONNECTED" or meta.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED" or
                meta.get("scene_ambiguity") or any(isinstance(e,dict) and e.get("event_type")=="reset" for e in verification.get("events") or [])):
            self.reset(); result["status"]="SCENE_UNAVAILABLE"; return result
        try:
            stamp = meta.get("received_monotonic")
            if not _finite(stamp):stamp = datetime.fromisoformat(meta["timestamp_utc"].replace("Z", "+00:00")).timestamp()
        except (ValueError, TypeError, OverflowError):
            self.reset(); result["status"]="INVALID_CURRENT_TIME"; return result
        scene = str(meta.get("scene_id") or verification.get("scene_id") or source["session_id"])
        repeated = self._last_source == source
        if self._last_source is not None and not repeated and (
                source["session_id"] != self._last_source["session_id"] or scene != self._scene or
                source["frame_id"] <= self._last_source["frame_id"] or not 0 < stamp-self._last_time <= self.max_gap):
            self.reset()
        if repeated:stamp = self._last_time
        self._last_source, self._last_time, self._scene = deepcopy(source), stamp, scene
        objects = verification.get("objects") or []
        if not isinstance(objects, list):objects=[]
        objects = objects[:self.max_objects]
        keys = [(obj.get("track_id"), obj.get("generation")) for obj in objects if isinstance(obj,dict)
                and all(isinstance(obj.get(field),str) for field in ("track_id","generation"))]
        counts = Counter(keys); candidates=[]; live=set()
        detections = None if local_detections is None else list(local_detections)[:128]
        for obj in objects:
            if not isinstance(obj,dict) or obj.get("scope")!="object":continue
            key=(obj.get("track_id"),obj.get("generation"))
            if (not all(isinstance(value,str) and value for value in key) or counts[key]!=1 or
                    obj.get("session_id") != source["session_id"] or key in self._confirmed):continue
            if any(field in obj and obj[field]!=source[field] for field in SOURCE_FIELDS):continue
            retain_dialogue=key in self._asked and bool((self._states.get(key) or {}).get("record"))
            local = self._local(obj,detections,width,height,retain_dialogue=retain_dialogue)
            if local is not None and verification.get("backend")=="local":
                local["wait_reason"]="local_user_evidence_wait"
            if local is None:continue
            candidates.append((key,obj,local))
        # NMS can legitimately return distinct, partially overlapping boxes
        # (its IoU threshold is normally .5). Overlap >=.4 alone did discard
        # both bottle candidates in the real trial. Require an actual support
        # ambiguity: shared same-frame raw evidence, highly overlapping tracks,
        # or missing raw support with the earlier conservative overlap rule.
        # This only permits a question; it establishes no physical identity.
        ambiguous=set()
        for index,(key,_,local) in enumerate(candidates):
            for other,_,candidate in candidates[index+1:]:
                overlap=_iou(local["box"],candidate["box"])
                first,second=local["raw_support_indices"],candidate["raw_support_indices"]
                if (overlap>=.65 or (first is not None and second is not None and set(first)&set(second)) or
                        ((first is None or second is None) and overlap>=.4)):
                    ambiguous.update((key,other))
        for key,obj,local in candidates:
            diagnostic={"track_id":key[0],"generation":key[1],"candidate_class":local["class_name"],
                "raw_support_count":None if local["raw_support_indices"] is None else len(local["raw_support_indices"]),
                "raw_label_disagreement":local["raw_label_disagreement"],"eligible_to_ask":False,
                "retaining_existing_dialogue":key in self._asked}
            result["candidate_decisions"].append(diagnostic)
            if key in ambiguous:
                diagnostic["reason"]="raw_support_or_track_geometry_ambiguous"
                continue
            live.add(key)
            state=self._states.get(key)
            if state is None:
                state={"first_time":stamp,"last_source":None,"observations":0,"record":None,"scene":scene,
                    "last_features":None,"appearance_metrics":(None,None)}
                self._states[key]=state
            features=_features(obj.get("local_track_features"))
            if state["last_source"]!=source:
                anchor=_features((state.get("record") or {}).get("visual_features"))
                adjacent_similarity=_appearance(state.get("last_features"),features)
                anchor_similarity=_appearance(anchor,features)
                if any(score is not None and score<.88 for score in (anchor_similarity,adjacent_similarity)):
                    result["events"].append({"event_type":"local_question_appearance_reset","source_identity":deepcopy(source),
                        "track_id":key[0],"generation":key[1],"reason":"appearance_changed_since_local_question_anchor",
                        "anchor_appearance_similarity":anchor_similarity,"adjacent_appearance_similarity":adjacent_similarity})
                    state={"first_time":stamp,"last_source":None,"observations":0,"record":None,"scene":scene,
                        "last_features":None,"appearance_metrics":(None,None)}
                    self._states[key]=state
                    anchor_similarity=adjacent_similarity=None
                state["observations"]+=1;state["last_source"]=deepcopy(source)
                state["last_features"]=deepcopy(features)
                state["appearance_metrics"]=(anchor_similarity,adjacent_similarity)
            waited=max(0.,stamp-state["first_time"])
            immediate = (immediate_hand_proximity is not None and bool(local["raw_support_indices"]) and
                         local["confidence"] < self.low_confidence and immediate_hand_proximity(local["box"]))
            diagnostic.update(reason="collecting_track_evidence",observations=state["observations"],wait_seconds=waited)
            if not (immediate or key in self._asked and state["record"] is not None) and (
                    state["observations"]<self.min_observations or waited+1e-12<self.wait_seconds):
                continue
            if state["record"] is None:
                request_id="local_question_"+uuid4().hex
                origin={**deepcopy(source),"request_id":request_id,"model":local["model_name"],
                    "model_name":local["model_name"],"source_kind":"local_detection"}
                local_result={"status":"detected","class_name":local["class_name"],"confidence":local["confidence"],
                    "model_name":local["model_name"],"bbox_xyxy":list(local["box"]),"visibility":"visible",
                    "source_identity":deepcopy(source)}
                state["record"]={"local_question_contract":CONTRACT,"origin":"local_question_fallback", "source_kind":"local_detection",
                    "scope":"object","track_id":key[0],"generation":key[1],"scene_id":scene,
                    **deepcopy(source),"source":origin,"origin_source":deepcopy(origin),"request_id":request_id,
                    "source_bbox_xyxy":list(local["box"]),"target_bbox_xyxy":list(local["box"]),"source_box_kind":"source",
                    "local_result":local_result,"local_confidence":local["confidence"],"class_conflict":local["class_conflict"],
                    "candidate_class":local["class_name"],"object_class":None,"ai_result":None,"label_source":"Local",
                    "verification_status":"LOCAL_CANDIDATE","status":"LOCAL_CANDIDATE","bbox_verified":False,
                    "training_eligible":False,"training_sample_saved":False,"training_started":False,
                    "wait_seconds":waited,"waiting_reason":local["wait_reason"],"is_ground_truth":False,
                    "visual_features":deepcopy(features)if features is not None else {}}
            record=state["record"];origin=record["source"]
            anchor_similarity=_appearance(_features(record.get("visual_features")),features)
            adjacent_similarity=state["appearance_metrics"][1]
            validation={"status":"VALIDATED","algorithm":"local_engine_track_continuity_v1",
                "current_frame_id":source["frame_id"],"current_session_id":source["session_id"],
                "current_sample_id":source["sample_id"],"current_source_frame_sha256":source["source_frame_sha256"],
                "source_frame_id":origin["frame_id"],"source_session_id":origin["session_id"],
                "source_sample_id":origin["sample_id"],"source_frame_sha256":origin["source_frame_sha256"],
                "anchor_source_identity":{field:origin[field] for field in SOURCE_FIELDS},
                "current_source_identity":deepcopy(source),"observed_frame_steps":state["observations"],
                "engine_track_id":key[0],"engine_generation":key[1],
                "anchor_appearance_similarity":anchor_similarity,"adjacent_appearance_similarity":adjacent_similarity,
                "continuity_basis":"existing_engine_iou_appearance_class_checks","not_proof_of_holding":True}
            target={**deepcopy(source),"local_question_contract":CONTRACT,"source_kind":"local_detection",
                "origin":"local_question_fallback","scene_id":scene,
                "scope":"question_only","question_only":True,"track_id":key[0],"generation":key[1],"object_key":key[0]+":"+key[1],
                "identity_status":"UNRESOLVED","adopted":False,"bbox_xyxy":list(local["box"]),
                "source_bbox_xyxy":deepcopy(record["source_bbox_xyxy"]),"source_box_kind":"source",
                "origin_source":deepcopy(origin),"candidate_class":record["candidate_class"],"ai_result":None,"uncertainty":None,
                "local_confidence":local["confidence"],"class_conflict":local["class_conflict"],
                "local_result":{"status":"detected","class_name":local["class_name"],"confidence":local["confidence"],
                    "model_name":local["model_name"],"bbox_xyxy":list(local["box"]),"visibility":"visible","source_identity":deepcopy(source)},
                "anchor_visual_features":deepcopy(record.get("visual_features") or {}),
                "current_visual_features":deepcopy(features)if features is not None else {},
                "tracking_validation":validation,"wait_seconds":waited,"waiting_reason":local["wait_reason"],
                "already_asked":key in self._asked,"requires_interaction_gate":True,"interaction_validated":False,
                "not_proof_of_holding":True,"is_ground_truth":False}
            if immediate:
                target["immediate_hand_question"] = True
            result["question_targets"].append(target)
            diagnostic["reason"]="awaiting_current_interaction_validation"
            if key not in self._asked:result["source_proposals"].append(deepcopy(record))
            self._states.move_to_end(key)
        for key in list(self._states):
            if key not in live:self._states.pop(key,None)
        while len(self._states)>self.max_objects:self._states.popitem(last=False)
        result["status"]="AWAITING_INTERACTION_VALIDATION" if result["question_targets"] else "COLLECTING_LOCAL_EVIDENCE"
        return result
