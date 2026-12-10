"""Nonblocking object-level learning evidence from the continuing live stream.

No camera, microphone, AI request or model training is started here. Accepted
cropped pseudo/user-class samples are a separate train-only data source.
"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime
import hashlib
import math
import threading
import time

from .ai_scene_discovery import CONTRACT
from .camera_learning_admission import (AdmissionConfig, AdmissionStore, candidate_token, _box, _iou,
    LOCAL_QUESTION_CONTRACT, SOURCE_POLICIES, validate_learning_source, _local_only_payload)
from .camera_object_taxonomy import canonical_class
from .evaluate_live_pipeline import _identity
from .recognition_voice_feedback import QUESTION_REFERENCE_SECONDS

FIELDS=("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")


def identity(value):return {field:value.get(field) for field in FIELDS}


class LiveLearningCollector:
    def __init__(self,root,*,user_id="local",allow_training_images=False,logging_mode="development",
            automatic_confidence=.9,store=None,source_policy="ai_and_user",retain_question_reference=False):
        if source_policy not in SOURCE_POLICIES:raise ValueError("Unknown learning source policy")
        self.source_policy=source_policy
        self.enabled=allow_training_images is True and logging_mode!="ephemeral"
        self.store=store or AdmissionStore(root,user_id,allow_training_images=self.enabled,logging_mode=logging_mode,
            source_policy=source_policy,
            config=AdmissionConfig(max_ai_uncertainty=1-automatic_confidence,allow_stable_local_class_disagreement=True))
        if source_policy=="user_only" and getattr(self.store,"source_policy",None)!="user_only":
            raise ValueError("User-only collection requires a matching private admission store")
        self.collection_scope=getattr(self.store,"collection_scope",None)
        self._lock=threading.RLock();self._histories=OrderedDict();self._answers=OrderedDict()
        self._events=deque(maxlen=256);self._pending=set();self._saved=set();self._closed=False
        self._scheduled=set()
        # Consent-gated RAM only: at most 8 recent targets and 8 MiB of pixels.
        # Accepted work owns the immutable cached frame; no new video archive.
        self._local_pending=OrderedDict();self._feedback_replays=set()
        self._local_cache_bytes=8*1024*1024;self._local_cache_seconds=3.
        self.retain_question_reference = retain_question_reference is True
        self._pinned_question = None
        self._export_exclusions=[]
        self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="LiveObjectLearning")

    def pin_question_reference(self, reference):
        """Keep one acknowledged question's independently measured source evidence in RAM."""
        if not (self.enabled and self.retain_question_reference and isinstance(reference, dict)):
            return
        question_id = reference.get("question_id")
        receipt = reference.get("receipt") or {}
        if (not isinstance(question_id, str) or not question_id or
                receipt.get("answer_scope") != "presented_source_only" or
                receipt.get("presentation_kind") != "live_current_target"):
            return
        try:
            _identity(receipt["current_identity"])
            key = (receipt["target_id"], receipt["target_generation"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return
        with self._lock:
            if self._closed or (self._pinned_question or {}).get("id") == question_id:
                return
            self._pinned_question = {"id": question_id, "key": key, "receipt": deepcopy(receipt),
                                     "started": time.monotonic(), "cached": None}
            self._retain_pinned_evidence(key, self._local_pending.get(key))

    def _retain_pinned_evidence(self, key, cached):
        pinned = self._pinned_question
        if pinned is None or pinned["key"] != key or cached is None or time.monotonic()-pinned["started"] > QUESTION_REFERENCE_SECONDS:
            return
        receipt = pinned["receipt"]
        shown = _identity(receipt["current_identity"])
        if any(_identity(item["source_identity"]) == shown and item["bbox_xyxy"] == receipt["bbox_xyxy"]
               for item in cached["observed_sources"]):
            pinned["cached"] = cached

    def record_feedback(self,feedback):
        if not self.enabled or not isinstance(feedback,dict) or feedback.get("applied") is not True:return
        if self.source_policy=="user_only" and (feedback.get("evidence_source")!="local_detection" or
                not _local_only_payload(feedback)):return
        if feedback.get("status") not in ("confirmed","corrected"):return
        receipt=feedback.get("current_target_presentation") or {}
        if receipt.get("presentation_kind")!="live_current_target":return
        key=(receipt.get("target_id"),receipt.get("target_generation"))
        if any(value is None for value in key) or not feedback.get("object_class"):return
        try:
            _identity(feedback.get("source_identity") or {})
            _identity(receipt.get("current_identity") or {})
        except (ValueError,KeyError,TypeError,OverflowError):return
        with self._lock:
            self._answers[key]=deepcopy(feedback)
            while len(self._answers)>64:self._answers.popitem(last=False)
            cached=self._local_pending.get(key);question_id=feedback.get("question_id")
            if (self._closed or not isinstance(question_id,str)or not question_id or question_id in self._feedback_replays or
                    len(self._pending)>=8):return
            pinned = self._pinned_question or {}
            pinned_cached = (pinned.get("cached") if pinned.get("id") == question_id and
                             pinned.get("receipt") == receipt and time.monotonic()-pinned["started"] <= QUESTION_REFERENCE_SECONDS else None)
            if pinned_cached is not None:
                cached = pinned_cached
            if cached is None or (pinned_cached is None and time.monotonic()-cached["created"]>self._local_cache_seconds):
                if (feedback.get("evidence_source")=="local_detection"or
                        (feedback.get("source_identity")or {}).get("source_kind")=="local_detection"):
                    self._pending_local(feedback["source_identity"],{"track_id":key[0],"generation":key[1]},
                        "local_question_current_frame_cache_missing_or_expired")
                return
            # No SQLite, pixel processing, or disk work in the UI answer callback.
            self._feedback_replays.add(question_id)
            if len(self._feedback_replays)>256:self._feedback_replays={question_id}
            future=self._executor.submit(self._save_local_answer,cached,deepcopy(feedback))
            self._pending.add(future);future.add_done_callback(self._done)

    def _save_local_answer(self,cached,feedback):
        """Immutable pre-answer evidence, not a replay of an old target on new pixels."""
        candidate=cached["candidate"];source=cached["source"];obj=cached["object"]
        receipt=feedback.get("current_target_presentation")or {};origin=candidate["origin_source"]
        try:
            shown=_identity(receipt.get("current_identity")or {});current=_identity(source);anchor=_identity(origin)
            valid=(_identity(feedback.get("source_identity")or {})==anchor and
                (feedback.get("source_identity")or {}).get("bbox_xyxy")==candidate["source_bbox_xyxy"]and
                receipt.get("presentation_kind")=="live_current_target"and
                (receipt.get("target_id"),receipt.get("target_generation"))==(candidate["track_id"],candidate["generation"])and
                shown[0]==current[0]and anchor[1]<=shown[1]<=current[1]and
                datetime.fromisoformat(shown[3])<=datetime.fromisoformat(current[3]))
            observed=next((item for item in cached["observed_sources"]if _identity(item["source_identity"])==shown),None)
            valid=valid and observed is not None and receipt.get("bbox_xyxy")==observed["bbox_xyxy"]
        except(ValueError,KeyError,TypeError,OverflowError):valid=False
        if not valid:self._pending_local(source,obj,"local_question_original_source_or_current_presentation_mismatch");return
        presented=identity(receipt["current_identity"])
        confirmation={"label_source":"User","scope":"object_class_only","explicit":True,"status":feedback["status"],
            "class_name":feedback["object_class"],"confirmation_id":feedback["question_id"],"track_id":candidate["track_id"],
            "target_id":candidate["target_id"],"generation":candidate["generation"],"source_identity":deepcopy(source),
            "candidate_token":candidate_token(source,candidate),"presentation_acknowledged":True,"presentation_source_identity":presented,
            "confirmed_origin_source_identity":deepcopy(presented),"live_context_verified":True,
            "original_question_source_identity":deepcopy(feedback["source_identity"]),"evidence_source":"local_detection",
            "local_question_contract":LOCAL_QUESTION_CONTRACT,"presentation_track_observation":deepcopy(observed),
            "presentation_bbox_xyxy":deepcopy(receipt["bbox_xyxy"])}
        saved_key=(candidate["track_id"],candidate["generation"],confirmation["class_name"],"User")
        with self._lock:
            if saved_key in self._saved or saved_key in self._scheduled:return
            self._scheduled.add(saved_key)
        self._save(cached["frame"],source,candidate,confirmation,saved_key)

    def observe(self,frame,meta,verification,local_detections=()):
        if not self.enabled or self._closed:return
        if isinstance(verification,dict)and(verification.get("is_mock")is True or verification.get("simulation")is True or
                verification.get("backend")=="mock"):
            with self._lock:
                self._local_pending.clear();self._histories.clear();self._answers.clear()
                self._events.append({"event_type":"live_training_source_rejected","reason":"simulated_observations_cannot_train_real_models",
                    "learning_source_policy":self.source_policy,"collection_scope":self.collection_scope,"training_started":False})
            return
        if self.source_policy=="user_only" and (not isinstance(verification,dict) or
                verification.get("backend")!="local" or verification.get("real_cloud_enabled")is not False or
                verification.get("is_mock")is not False):
            with self._lock:
                self._local_pending.clear();self._histories.clear();self._answers.clear()
                self._events.append({"event_type":"live_training_source_rejected","reason":"user_only_requires_real_local_backend",
                    "learning_source_policy":self.source_policy,"collection_scope":self.collection_scope,"training_started":False})
            return
        discovery=(verification or {}).get("ai_scene_discovery") or {}
        source=identity(meta)
        if frame is None or hashlib.sha256(frame.tobytes()).hexdigest()!=source.get("source_frame_sha256"):
            with self._lock:self._local_pending.clear()
            return
        current_objects=(list(discovery.get("objects") or [])+list(discovery.get("question_targets") or [])
            if self.source_policy!="user_only" and discovery.get("contract")==CONTRACT else [])
        current_objects += [obj for obj in (verification or {}).get("question_targets",[]) if isinstance(obj,dict) and
            obj.get("local_question_contract")==LOCAL_QUESTION_CONTRACT]
        if self.source_policy=="user_only":
            current_objects=[obj for obj in current_objects if obj.get("source_kind")=="local_detection" and
                obj.get("origin")=="local_question_fallback" and _local_only_payload(obj)]
        live_keys={(obj.get("track_id"),obj.get("generation"))for obj in current_objects if isinstance(obj,dict)and
            obj.get("local_question_contract")==LOCAL_QUESTION_CONTRACT}
        live_scenes={(obj.get("track_id"),obj.get("generation")):obj.get("scene_id")for obj in current_objects if isinstance(obj,dict)}
        with self._lock:
            pinned = self._pinned_question
            if pinned is not None and (time.monotonic()-pinned["started"] > QUESTION_REFERENCE_SECONDS or
                    pinned["receipt"]["current_identity"]["session_id"] != source["session_id"]):
                self._pinned_question = None
            for cached_key in list(self._local_pending):
                cached=self._local_pending[cached_key]
                if (cached_key not in live_keys or cached["source"]["session_id"]!=source["session_id"]or
                        live_scenes.get(cached_key)!=cached["object"].get("scene_id")or
                        time.monotonic()-cached["created"]>self._local_cache_seconds):self._local_pending.pop(cached_key,None)
        for obj in current_objects[:32]:
            try:self._object(frame,source,obj,current_objects,local_detections)
            except (ValueError,KeyError,TypeError,AttributeError,OverflowError) as error:
                if obj.get("local_question_contract")==LOCAL_QUESTION_CONTRACT:
                    self._pending_local(source,obj,"local_question_evidence_incomplete:"+type(error).__name__)

    def _pending_local(self,source,obj,reason):
        with self._lock:self._events.append({"event_type":"live_training_admission","status":"PENDING_USER",
            "reason":reason,"source_identity":deepcopy(source),"track_id":obj.get("track_id"),
            "generation":obj.get("generation"),"source_kind":"local_detection","ai_evidence":None,"training_started":False})

    def _object(self,frame,source,obj,objects,local):
        local_route=obj.get("local_question_contract")==LOCAL_QUESTION_CONTRACT
        validation=obj.get("tracking_validation") or {}
        if validation.get("status")!="VALIDATED":return
        if any(validation.get("current_"+key)!=source[key] for key in FIELDS if key!="timestamp_utc"):return
        if any(obj.get(key)!=source[key] for key in FIELDS if key!="timestamp_utc"):return
        track_id,generation=obj.get("track_id"),obj.get("generation")
        if not isinstance(track_id,str) or generation is None:return
        origin=identity(obj.get("origin_source") or {})
        raw_origin=obj.get("origin_source") or {}
        result=obj.get("last_ai_result") or obj.get("object_identity") or {}
        name=canonical_class((obj.get("local_result") or {}).get("class_name")if local_route else
            raw_origin.get("object_class") or raw_origin.get("candidate_class") or result.get("object_class"))
        uncertainty=raw_origin.get("uncertainty",result.get("uncertainty"))
        box=_box(obj.get("bbox_xyxy"),frame.shape[1],frame.shape[0]);key=(track_id,generation)
        appearances = (validation.get("anchor_appearance_similarity"), validation.get("adjacent_appearance_similarity"))
        steps = validation.get("observed_frame_steps", 0)
        reliable_mapping = (steps >= 2 and all(type(value) in (int, float) and math.isfinite(value) for value in appearances)
                            and min(appearances) >= (.94 if local_route else .8))
        first_question_observation = (self.retain_question_reference and local_route and steps == 1 and
                                      obj.get("immediate_hand_question") is True)
        if not reliable_mapping and not first_question_observation:
            if local_route:self._pending_local(source,obj,"local_question_current_appearance_or_temporal_mapping_unverified")
            return
        scene_id=str(obj.get("scene_id") or source["session_id"])
        local_classes=set();matching_local=[]
        for detection in local:
            try:
                local_box=_box(detection.get("bbox_xyxy"),frame.shape[1],frame.shape[0])
                local_name=canonical_class(detection.get("class_name"))
            except (ValueError,KeyError,TypeError,AttributeError):continue
            if _iou(box,local_box)>=.65 and local_name not in (None,"uncertain","no_object","other"):
                local_classes.add(local_name)
                matching_local.append(detection)
        independent_class=next(iter(local_classes)) if len(local_classes)==1 else None
        observation={"source_identity":source,"track_id":track_id,"scene_id":scene_id,"bbox_xyxy":box,
            "class_name":independent_class,"class_evidence":"local_detector" if independent_class else "no_independent_local_class_observation",
            "appearance_changed":False,"occluded":False}
        if local_route:
            from .verification_engine import extract_visual_features
            from .local_question_fallback import _features
            measured=extract_visual_features(frame[int(box[1]):math.ceil(box[3]),int(box[0]):math.ceil(box[2])])
            if (_features(obj.get("current_visual_features"))!=_features(measured) or
                    _features(obj.get("anchor_visual_features"))is None or not matching_local):
                self._pending_local(source,obj,"local_question_actual_descriptor_or_raw_detection_missing");return
            observation["visual_features"]=deepcopy(measured)
        with self._lock:
            history=self._histories.setdefault(key,deque(maxlen=32 if local_route else 6))
            if history and (history[-1]["source_identity"]["session_id"]!=source["session_id"] or
                    history[-1]["source_identity"]["frame_id"]>source["frame_id"]):history.clear()
            if not history or history[-1]["source_identity"]["source_frame_sha256"]!=source["source_frame_sha256"]:
                history.append(deepcopy(observation))
            while len(self._histories)>64:self._histories.popitem(last=False)
            retained=list(history)[-2:];feedback=deepcopy(self._answers.get(key))
            observed_sources=[{"source_identity":deepcopy(item["source_identity"]),"bbox_xyxy":deepcopy(item["bbox_xyxy"]),
                "track_id":track_id,"generation":generation,"scene_id":scene_id}for item in history]if local_route else []
        if not reliable_mapping or len(retained)<2:
            if local_route:self._pending_local(source,obj,"local_question_two_independent_current_frames_required")
            return
        similarity = min(appearances)
        if feedback:
            receipt=feedback.get("current_target_presentation") or {}
            try:
                actual_origin=_identity(raw_origin)
                reply_origin=_identity(feedback.get("source_identity") or {})
                presented_key=_identity(receipt.get("current_identity") or {})
                current_key=_identity(source)
                valid=(reply_origin==actual_origin and receipt.get("presentation_kind")=="live_current_target"
                    and (receipt.get("target_id"),receipt.get("target_generation"))==key
                    and presented_key[0]==current_key[0]
                    and actual_origin[1]<=presented_key[1]<=current_key[1]
                    and datetime.fromisoformat(presented_key[3])<=datetime.fromisoformat(current_key[3]))
                # If the old question explicitly names its original box, keep
                # that same box association when the registry supplies it.
                question_box=(feedback.get("source_identity") or {}).get("bbox_xyxy")
                origin_box=obj.get("source_bbox_xyxy")
                if local_route:valid=valid and question_box is not None and origin_box is not None and question_box==origin_box
                elif question_box is not None and origin_box is not None:valid=valid and question_box==origin_box
            except (ValueError,KeyError,TypeError,OverflowError):valid=False
            if not valid:
                with self._lock:self._events.append({"event_type":"live_training_feedback_not_applicable",
                    "reason":"original_source_or_current_presentation_mismatch","source_identity":deepcopy(source),
                    "track_id":track_id,"generation":generation,"training_started":False})
                feedback=None
        # Human carrier regions are not competing object annotations. Other
        # detected objects and unknown regions remain overlap vetoes.
        context=[]
        equivalent_local=(local_route and matching_local and len(local_classes)==1 and
            all(item.get("model_name")== (obj.get("local_result")or {}).get("model_name")for item in matching_local)and
            all(_iou(_box(a["bbox_xyxy"],frame.shape[1],frame.shape[0]),_box(b["bbox_xyxy"],frame.shape[1],frame.shape[0]))>=.85
                for index,a in enumerate(matching_local)for b in matching_local[index+1:]))
        for other in list(objects)+list(local):
            if other is obj or other.get("track_id")==track_id:continue
            if len(matching_local)==1 and other is matching_local[0]:continue
            if equivalent_local and any(other is measured for measured in matching_local):continue
            other_name=canonical_class(other.get("class_name") or (other.get("object_identity") or {}).get("object_class"))
            if other_name=="person" and name!="person":continue
            other_box=other.get("bbox_xyxy")
            if other_box is not None:context.append({"bbox_xyxy":other_box,"class_name":other_name})
        mapping={**deepcopy(validation),"current_timestamp_utc":source["timestamp_utc"],"appearance_similarity":similarity}
        candidate={"candidate_id":track_id,"track_id":track_id,"target_id":track_id,"generation":generation,
            "scene_id":scene_id,"source_identity":source,"bbox_xyxy":box,"visibility":"visible",
            "ai_result":None if local_route else {"response_status":"completed","schema_validated":True,"annotation_transport_status":"valid",
                "status":result.get("status","ambiguous"),"model":raw_origin.get("model") or result.get("model"),
                "request_id":raw_origin.get("request_id"),"object_class":name,"uncertainty":uncertainty,"source_identity":origin},
            "track":{"source_identity":source,"origin_source":origin,"track_id":track_id,"generation":generation,
                "scene_id":scene_id,"state":"TRACKED","continuity_valid":True,"appearance_changed":False,"occluded":False,
                "tracking_validation":mapping},"temporal_observations":retained,"context_objects":context}
        if local_route:
            candidate.update(local_question_contract=LOCAL_QUESTION_CONTRACT,source_kind="local_detection",origin="local_question_fallback",
                ai_result=None,origin_source=deepcopy(raw_origin),local_result=deepcopy(obj.get("local_result")),
                source_bbox_xyxy=deepcopy(obj.get("source_bbox_xyxy")),anchor_visual_features=deepcopy(obj.get("anchor_visual_features")),
                current_visual_features=deepcopy(measured),adjacent_visual_features=deepcopy(retained[-2].get("visual_features")),
                adjacent_source_identity=deepcopy(retained[-2]["source_identity"]),
                local_detection_evidence=[{**{field:deepcopy(item.get(field))for field in
                    ("class_name","confidence","model_name","bbox_xyxy","source","detection_stage")},"source_identity":deepcopy(source)}
                    for item in matching_local])
            if not feedback:
                if frame.nbytes<=self._local_cache_bytes:
                    with self._lock:
                        self._local_pending[key]={"created":time.monotonic(),"frame":frame.copy(),"source":deepcopy(source),
                            "object":deepcopy(obj),"candidate":deepcopy(candidate),"observed_sources":deepcopy(observed_sources)}
                        self._retain_pinned_evidence(key, self._local_pending[key])
                        self._local_pending.move_to_end(key)
                        while len(self._local_pending)>8 or sum(v["frame"].nbytes for v in self._local_pending.values())>self._local_cache_bytes:
                            self._local_pending.popitem(last=False)
                self._pending_local(source,obj,"local_question_requires_explicit_current_user_class_answer");return
        confirmation=None
        if feedback:
            presented=feedback["current_target_presentation"].get("current_identity") or {}
            confirmation={"label_source":"User","scope":"object_class_only","explicit":True,
                "status":feedback["status"],"class_name":feedback["object_class"],"confirmation_id":feedback.get("question_id"),
                "track_id":track_id,"target_id":track_id,"generation":generation,"source_identity":source,
                "candidate_token":candidate_token(source,candidate),"presentation_acknowledged":True,
                "presentation_source_identity":identity(presented),"confirmed_origin_source_identity":identity(presented),
                "live_context_verified":True}
            if local_route:
                shown=_identity(presented)
                observed=next((item for item in observed_sources if _identity(item["source_identity"])==shown),None)
                if observed is None or feedback["current_target_presentation"].get("bbox_xyxy")!=observed["bbox_xyxy"]:
                    self._pending_local(source,obj,"local_question_display_receipt_not_in_observed_track");return
                confirmation.update(original_question_source_identity=deepcopy(feedback["source_identity"]),
                    evidence_source="local_detection",local_question_contract=LOCAL_QUESTION_CONTRACT,
                    presentation_track_observation=deepcopy(observed),presentation_bbox_xyxy=deepcopy(observed["bbox_xyxy"]))
        saved_key=(track_id,generation,confirmation["class_name"] if confirmation else name,"User" if confirmation else "AI")
        with self._lock:
            if self._closed or saved_key in self._saved or saved_key in self._scheduled or len(self._pending)>=8:return
            self._scheduled.add(saved_key)
            future=self._executor.submit(self._save,frame.copy(),deepcopy(source),candidate,confirmation,saved_key)
            self._pending.add(future);future.add_done_callback(self._done)

    def _save(self,frame,source,candidate,confirmation,key):
        try:
            if self.source_policy=="user_only" and (candidate.get("ai_result")is not None or
                    candidate.get("source_kind")!="local_detection" or not isinstance(confirmation,dict) or
                    confirmation.get("evidence_source")!="local_detection"):
                with self._lock:self._events.append({"event_type":"live_training_source_rejected",
                    "reason":"user_only_rejects_ai_or_unconfirmed_candidate","learning_source_policy":self.source_policy,
                    "collection_scope":self.collection_scope,"training_started":False})
                return
            result=self.store.admit(frame,source,candidate,confirmation)
            with self._lock:
                if result.get("status") in ("ADMITTED","DUPLICATE"):self._saved.add(key)
                self._events.append({"event_type":"live_training_admission","source_identity":source,
                    **{field:result.get(field) for field in ("status","reason","label_state","manifest_path","training_started")}})
        finally:
            with self._lock:self._scheduled.discard(key)

    def _done(self,future):
        with self._lock:self._pending.discard(future)
        try:future.result()
        except Exception as error:
            with self._lock:self._events.append({"event_type":"live_training_admission_error","error_type":type(error).__name__})

    def drain_events(self):
        with self._lock:result=list(self._events);self._events.clear();return result

    def pending_status(self):
        with self._lock:return {"worker_jobs":len(self._pending),"saved_objects":len(self._saved),
            "learning_source_policy":self.source_policy,"collection_scope":self.collection_scope}

    def export_manifests(self):
        if not self.enabled:return []
        samples=self.store.list_samples()
        for sample in samples:
            validate_learning_source(sample,source_policy=self.source_policy,collection_scope=self.collection_scope)
        confirmed={s["object_key"] for s in samples if s["label_state"]=="USER_CLASS_CONFIRMED"}
        def scope(sample):
            track=sample.get("track_evidence") or {};generation=sample.get("candidate_generation")
            if (generation is None or type(generation)is bool or track.get("generation")!=generation or
                    track.get("track_id")!=sample.get("track_id") or track.get("scene_id")!=sample.get("scene_id")):
                return None
            return (sample.get("track_id"),generation,sample.get("scene_id"),(sample.get("source_identity") or {}).get("session_id"))
        later_user={}
        for sample in samples:
            group=scope(sample)
            if group is not None and sample["label_state"]=="USER_CLASS_CONFIRMED":
                previous=later_user.get(group)
                if previous is None or sample["created_at_utc"]>previous["created_at_utc"]:later_user[group]=sample
        latest={}
        exclusions=[]
        for sample in sorted(samples,key=lambda s:(s["created_at_utc"],s["sample_id"])):
            user=later_user.get(scope(sample))
            if (sample["label_state"]=="AI_PSEUDO_LABEL" and user is not None and
                    sample["created_at_utc"]<=user["created_at_utc"] and sample["class_name"]!=user["class_name"]):
                exclusions.append({"event_type":"live_training_export_exclusion",
                    "reason":"earlier_ai_class_conflicts_with_same_track_generation_later_user_class",
                    "manifest_path":sample["manifest_path"],"user_manifest_path":user["manifest_path"],
                    "track_id":sample["track_id"],"generation":sample.get("candidate_generation"),"scene_id":sample["scene_id"],
                    "source_identity":deepcopy(sample["source_identity"]),"training_started":False})
                continue
            if sample["label_state"]=="USER_CLASS_CONFIRMED" or sample["object_key"] not in confirmed:latest[sample["object_key"]]=sample
        with self._lock:
            if exclusions!=self._export_exclusions:self._events.extend(deepcopy(exclusions))
            self._export_exclusions=deepcopy(exclusions)
        return [sample["manifest_path"] for sample in latest.values()]

    def export_exclusions(self):
        with self._lock:return deepcopy(self._export_exclusions)

    def close(self,timeout=5.):
        with self._lock:
            self._closed=True;self._local_pending.clear();self._pinned_question=None;pending=tuple(self._pending)
        _,remaining=wait(pending,timeout=timeout) if pending else ((),())
        self._executor.shutdown(wait=False,cancel_futures=True)
        return {"quiescent":not remaining,"worker_jobs":len(remaining)}
