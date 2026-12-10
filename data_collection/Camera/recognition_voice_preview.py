"""Opt-in current-target conversation while the main camera view stays live.

Automatic questions use validated current tracking and a truthful live display
acknowledgement. A historical source card is available only by explicit mode.
Only the voice worker touches SQLite or speech; this UI hook never waits for it.
"""
from collections import deque
from copy import deepcopy
import hashlib
import math
import threading
import time

if __package__:
    from .recognition_voice_feedback import (
        ANCHORED_LOCAL_TURN_SECONDS, LOCAL_AI_TURN_SECONDS, QUESTION_REFERENCE_SECONDS,
        SOURCE_FIELDS, VoiceFeedbackController, VoiceFeedbackWorker, _source_matches, _utc_stamp,
    )
    from .voice_interaction_gate import HAND_CLUSTER_REASON, IMMEDIATE_HAND_QUESTION_REASON
else:
    from recognition_voice_feedback import (
        ANCHORED_LOCAL_TURN_SECONDS, LOCAL_AI_TURN_SECONDS, QUESTION_REFERENCE_SECONDS,
        SOURCE_FIELDS, VoiceFeedbackController, VoiceFeedbackWorker, _source_matches, _utc_stamp,
    )
    from voice_interaction_gate import HAND_CLUSTER_REASON, IMMEDIATE_HAND_QUESTION_REASON


WINDOW = "FocusBuddy - Voice feedback source"


class LocalVoicePreviewFeedback:
    def __init__(self,memory,*,enabled=False,recognizer=None,voice_language="en-US",voice_backend="local",
                 allow_cloud_audio=False,voice_daily_usd=.01,voice_hourly_calls=10,voice_daily_calls=20,
                 require_interaction=True,voice_profile=None,voice_energy_threshold=.012,
                 presentation_mode="live",live_max_age_seconds=3.,min_ai_uncertainty=.30,
                 new_offer_max_age_seconds=2., anchored_question_feedback=False,
                 local_transcriber=None, voice_whisper_model=None):
        if voice_backend not in ("local","openai","whisper"):raise ValueError("Unsupported voice backend")
        if presentation_mode not in ("live","source_review"):raise ValueError("Unsupported voice presentation mode")
        if (type(live_max_age_seconds) not in (int,float) or not math.isfinite(live_max_age_seconds)
                or not .2<=live_max_age_seconds<=10):raise ValueError("Live target age must be bounded")
        if (type(new_offer_max_age_seconds) not in (int, float) or not math.isfinite(new_offer_max_age_seconds)
                or not .2 <= new_offer_max_age_seconds <= 4.):
            raise ValueError("New question source age must be bounded")
        if (type(voice_energy_threshold) not in (int,float) or not math.isfinite(voice_energy_threshold)
                or not .0005<=voice_energy_threshold<=.05):
            raise ValueError("voice_energy_threshold must be finite in [.0005,.05]")
        cloud=voice_backend=="openai"
        offline = voice_backend == "whisper"
        if cloud and allow_cloud_audio is not True:raise ValueError("Explicit audio cloud consent required")
        self.enabled = enabled is True
        self.voice_profile=voice_profile or "configured"
        self.voice_energy_threshold=float(voice_energy_threshold)
        self.require_interaction=require_interaction is True
        self.presentation_mode=presentation_mode;self.live_max_age_seconds=float(live_max_age_seconds)
        self.new_offer_max_age_seconds = min(self.live_max_age_seconds, float(new_offer_max_age_seconds))
        self.anchored_question_feedback = anchored_question_feedback is True
        anchored_local_turn = self.anchored_question_feedback and not cloud
        local_timeout = LOCAL_AI_TURN_SECONDS if offline else ANCHORED_LOCAL_TURN_SECONDS if anchored_local_turn else 15.
        self.controller = VoiceFeedbackController(memory,voice_language=voice_language,
            min_ai_uncertainty=min_ai_uncertainty,
            allow_cloud_transcription=cloud,question_timeout_seconds=45 if cloud else local_timeout,
            anchored_local_turn=anchored_local_turn,
            allow_local_ai_transcription=offline,
            require_interaction=self.require_interaction)
        if cloud and recognizer is None:
            if __package__:
                from .recognition_cloud_voice import CloudVoiceFeedback
            else:
                from recognition_cloud_voice import CloudVoiceFeedback
            if __package__:from .voice_profiles import configured_cached_speaker
            else:from voice_profiles import configured_cached_speaker
            cached=configured_cached_speaker(enable=self.enabled,profile=voice_profile,language=voice_language)
            recognizer=CloudVoiceFeedback(enable=self.enabled,allow_cloud_audio=True,language=voice_language,
                speaker=cached.speak if cached is not None else None,
                speaker_preflight=cached.resolve if cached is not None else None,
                question_preparer=getattr(cached,"prepare_question",None),
                question_ready=cached.resolve if cached is not None else None,
                question_poller=getattr(cached,"poll",None),
                voice_energy_threshold=self.voice_energy_threshold,
                budget_path=None,daily_usd=voice_daily_usd,hourly_calls=voice_hourly_calls,daily_calls=voice_daily_calls)
            recognizer.selected_speaker=cached
            recognizer.owns_selected_speaker=cached is not None
        elif offline and self.enabled and recognizer is None:
            if __package__:
                from .recognition_cloud_voice import PreparedVoiceFeedback
                from .voice_local_transcription import configured_local_transcriber
                from .voice_profiles import configured_cached_speaker
            else:
                from recognition_cloud_voice import PreparedVoiceFeedback
                from voice_local_transcription import configured_local_transcriber
                from voice_profiles import configured_cached_speaker
            cached = configured_cached_speaker(enable=True, profile=voice_profile, language=voice_language)
            recognizer = PreparedVoiceFeedback(enable=True, language=voice_language, capture_seconds=12.,
                local_transcriber=local_transcriber or configured_local_transcriber(voice_whisper_model),
                speaker=cached.speak if cached else None,
                speaker_preflight=cached.resolve if cached else None,
                question_preparer=getattr(cached,"prepare_question",None),
                question_ready=getattr(cached,"resolve",None), question_poller=getattr(cached,"poll",None),
                voice_energy_threshold=self.voice_energy_threshold)
            recognizer.selected_speaker=cached
            recognizer.owns_selected_speaker=cached is not None
        elif recognizer is None:
            if __package__:from .voice_profiles import configured_local_recognizer
            else:from voice_profiles import configured_local_recognizer
            recognizer=configured_local_recognizer(enable=self.enabled,language=voice_language,profile=voice_profile)
        self.worker = VoiceFeedbackWorker(self.controller,enable_local_voice=self.enabled,
            recognizer=recognizer,voice_language=voice_language,max_pending=16,context_validator=self._context_valid,
            allow_cloud_transcription=cloud,timeout_seconds=40 if cloud else local_timeout)
        self._lock=threading.RLock()
        self._source=None;self._original=None;self._opened=False;self._closed=False
        self._shown_question=None;self._seen=set();self._results=deque(maxlen=128);self._cv2=None
        self._bindings={};self._asked_questions=set();self._asked_targets=set()
        self._live_identity=None;self._live_displayed=False;self._live_updated_at=None;self._pending_live=None
        self._question_reference = None

    def _context_valid(self,question):
        if self.presentation_mode=="live":return self._live_context_valid(question)
        with self._lock:
            source_ok=bool(not self._closed and self._source and
                _source_matches(self._source,question.get("source_identity") or {}))
            if not source_ok or not self.require_interaction:return source_ok
            live=self._bindings.get(question.get("record_id")) or {}
            original=question.get("interaction_context") or {}
            same_target=(live.get("target_id")==original.get("target_id") and
                         live.get("target_generation")==original.get("target_generation"))
            # Starting a question requires current interaction. Once spoken,
            # the answer still refers to the frozen source card; keep its
            # validated object identity, without claiming continued hand use.
            return bool(same_target and (live.get("eligible") is True or
                question.get("question_id") in self._asked_questions))

    def _live_context_valid(self,question):
        with self._lock:
            reference = self._question_reference
            if (reference is not None and not self._closed and self._live_displayed and self._live_identity and
                    question.get("live_ack_in_progress") is not True and
                    question.get("question_id") == reference["question_id"] and
                    question.get("current_target_presentation") == reference["receipt"] and
                    self._live_identity["session_id"] == reference["receipt"]["current_identity"]["session_id"] and
                    time.monotonic() - reference["created"] <= QUESTION_REFERENCE_SECONDS):
                return True
            if (self._closed or not self._live_identity or not self._live_displayed or self._live_updated_at is None
                    or time.monotonic()-self._live_updated_at>self.live_max_age_seconds):return False
            live=self._bindings.get(question.get("record_id")) or {}
            original=question.get("interaction_context") or {}
            if (live.get("current_target_reliable") is not True
                    or not _source_matches(live.get("current_identity") or {},self._live_identity)
                    or not _source_matches(live.get("subject_source") or {},question.get("source_identity") or {},require_box=True)
                    or (live.get("target_id"),live.get("target_generation"))!=(original.get("target_id"),original.get("target_generation"))
                    or not all(isinstance(live.get(k),str) and live[k] for k in ("target_id","target_generation"))):return False
            if not (live.get("eligible") is True and live.get("trusted") is True
                    or question.get("question_id") in self._asked_questions):return False
            receipt=question.get("current_target_presentation")
            if question.get("live_ack_in_progress") is True:
                return bool(isinstance(receipt,dict) and receipt.get("presentation_kind")=="live_current_target"
                    and _source_matches(receipt.get("current_identity") or {},self._live_identity)
                    and receipt.get("bbox_xyxy")==live.get("current_bbox_xyxy")
                    and (receipt.get("target_id"),receipt.get("target_generation"))==(live["target_id"],live["target_generation"]))
            return True

    @staticmethod
    def interaction_bindings(record_refs,question_targets,assessment,current_meta,*,
                             source_meta=None,source_detections=None,current_detections=None):
        """Join by exact source request+frame+box, never by class or proximity."""
        bindings={}
        decisions=assessment.get("by_object_key") or {}
        for ref in list(record_refs or [])[:16]:
            if not isinstance(ref,dict):continue
            origin=ref.get("origin_source") or {};matches=[]
            for target in list(question_targets or [])[:16]:
                if not isinstance(target,dict) or target.get("scope")!="question_only":continue
                source=target.get("origin_source") or {}
                if (not _source_matches(source,origin) or source.get("request_id")!=origin.get("request_id") or
                        target.get("source_bbox_xyxy")!=ref.get("source_bbox_xyxy") or
                        target.get("source_box_kind")!=ref.get("source_box_kind") or
                        not _source_matches({key:target.get(key) for key in SOURCE_FIELDS},current_meta)):
                    continue
                key=target.get("object_key") or str(target.get("track_id"))+":"+str(target.get("generation"))
                decision=decisions.get(key) or {}
                validation=target.get("tracking_validation") or {}
                if (validation.get("status")!="VALIDATED" or target.get("adopted")is not False or
                        target.get("identity_status")!="UNRESOLVED" or
                        any(validation.get(key)!=current_meta.get(field) for key,field in
                            (("current_frame_id","frame_id"),("current_session_id","session_id"),
                             ("current_sample_id","sample_id"),("current_source_frame_sha256","source_frame_sha256"))) or
                        current_meta.get("camera_status","CONNECTED")!="CONNECTED" or
                        decision.get("reason") in ("camera_or_scene_unavailable","invalid_current_source",
                            "current_object_identity_missing_or_ambiguous","question_geometry_not_current_validated") or
                        not _source_matches(decision.get("source_identity") or {},current_meta)):
                    continue
                subject={**{key:origin.get(key) for key in SOURCE_FIELDS},
                    "request_id":origin.get("request_id"),"bbox_xyxy":ref.get("source_bbox_xyxy")}
                eligible=decision.get("eligible")is True and decision.get("context_trusted")is True
                context={"trusted":eligible,"eligible":eligible,"relation":decision.get("relation","unknown"),
                    "target_id":target.get("track_id"),"target_generation":target.get("generation"),
                    "subject_source":subject,"current_identity":{key:current_meta.get(key) for key in SOURCE_FIELDS},
                    "current_bbox_xyxy":target.get("bbox_xyxy"),"gate_version":assessment.get("version"),
                    "interaction_reason":decision.get("reason"),"not_proof_of_holding":True,
                    "current_target_reliable":True}
                if decision.get("reason") in ("repeated_coarse_hand_landmark_projection", HAND_CLUSTER_REASON):
                    evidence=decision.get("evidence") or {}
                    context.update(geometry_version=evidence.get("geometry_version"),
                        supporting_coarse_hand_landmark_ids=deepcopy(evidence.get("supporting_coarse_hand_landmark_ids")))
                if decision.get("reason") == IMMEDIATE_HAND_QUESTION_REASON:
                    context["geometry_version"] = (decision.get("evidence") or {}).get("geometry_version")
                if eligible:
                    hand = (decision.get("evidence") or {}).get("hand")
                    if hand in ("left", "right"):
                        context["hand_side"] = hand
                    others = [item for item in decisions.values() if item is not decision and
                              item.get("eligible") is True and item.get("context_trusted") is True]
                    if others:
                        context["multiple_eligible_objects"] = True
                        context["hand_referent_unique"] = hand is not None and all(
                            (item.get("evidence") or {}).get("hand") != hand for item in others)
                if target.get("source_kind")=="local_detection":
                    context.update(source_kind="local_detection",local_question_contract=target.get("local_question_contract"),
                                   question_intent="object_identity")
                for field in ("holding_confirmed","use_confirmed","strong_use_evidence"):
                    if decision.get(field) is True:context[field]=True
                if decision.get("question_intent") in ("identity_confirmation","object_identity","activity_context"):
                    context["question_intent"]=decision["question_intent"]
                # A location phrase must agree in the reviewed and current
                # frames. A lone old box or model name does not ground it.
                if eligible and _source_matches(source_meta,origin):
                    if __package__:from .voice_relative_reference import relative_reference
                    else:from voice_relative_reference import relative_reference
                    relative=relative_reference(ref.get("source_bbox_xyxy"),source_detections,
                        target.get("bbox_xyxy"),current_detections)
                    if relative is not None:context["relative_reference"]=relative
                matches.append(context)
            if len(matches)==1:bindings[ref["record_id"]]=matches[0]
        return bindings

    @staticmethod
    def _identity(original,meta):
        import numpy as np
        if (not isinstance(original,np.ndarray) or original.dtype!=np.uint8 or original.ndim!=3 or
                original.shape[2]!=3 or min(original.shape[:2])<2):
            return None
        source={key:meta.get(key) for key in SOURCE_FIELDS}
        if (not all(isinstance(source[key],str) and source[key] for key in
                ("session_id","sample_id","timestamp_utc","source_frame_sha256")) or
                type(source["frame_id"])is not int or source["frame_id"]<0 or
                source["source_frame_sha256"]!=hashlib.sha256(original.tobytes()).hexdigest()):
            return None
        try:source["timestamp_utc"]=_utc_stamp(source["timestamp_utc"])
        except (ValueError,TypeError):return None
        return source

    def _hide(self,cv2):
        if self._opened:
            try:cv2.destroyWindow(WINDOW)
            except Exception:pass
        with self._lock:
            self._opened=False;self._shown_question=None

    def present(self,original,meta,record_ids,cv2,*,record_refs=None,question_targets=None,
                interaction_assessment=None,current_meta=None,source_detections=None,current_detections=None,
                current_image=None,current_frame_displayed=False):
        """Update RAM context; only acknowledge an actually displayed live frame.

        No extra window, frozen photo, database access, audio wait or disk write
        occurs in live mode. Use displayed=False before annotating the frame,
        then True only after the main preview's real imshow.
        """
        if self.presentation_mode=="source_review":
            return self._present_source_review(original,meta,record_ids,cv2,record_refs=record_refs,
                question_targets=question_targets,interaction_assessment=interaction_assessment,
                current_meta=current_meta,source_detections=source_detections,current_detections=current_detections)
        if not self.enabled or self._closed:return
        current_meta=current_meta or {};identity=self._identity(current_image,current_meta)
        bindings=self.interaction_bindings(record_refs,question_targets,interaction_assessment or {},current_meta,
            source_meta=meta,source_detections=source_detections,current_detections=current_detections) if identity else {}
        if identity is not None:
            bindings={key:value for key,value in bindings.items() if self._valid_live_box(
                value.get("current_bbox_xyxy"),current_image.shape[1],current_image.shape[0])}
        if identity is not None and current_frame_displayed is not True:
            # A pre-render pass is useful for annotation, but never claims the
            # next frame is already visible and never releases microphone ACK.
            with self._lock:self._pending_live={"identity":identity,"bindings":bindings}
            return
        with self._lock:
            changed=not self._live_identity or not _source_matches(self._live_identity,identity or {})
            if changed:
                stamp=current_meta.get("received_monotonic")
                self._live_updated_at=(min(time.monotonic(),stamp) if type(stamp) in (int,float) and math.isfinite(stamp)
                    else time.monotonic()) if identity else None
            self._live_identity=identity;self._live_displayed=identity is not None and current_frame_displayed is True
            self._bindings=bindings;self._pending_live=None
        self._results.extend(self.worker.poll())
        active=self.worker.active_question()
        if active is not None and not self._live_context_valid(active):
            if active.get("question_id"):self.controller.cancel(active["question_id"])
            if identity is None or current_frame_displayed is not True:return
        if identity is None or current_frame_displayed is not True:return
        received=current_meta.get("received_monotonic")
        new_offer_fresh=(type(received)in(int,float)and math.isfinite(received)and
                         0<=time.monotonic()-received<=self.new_offer_max_age_seconds)
        # Recheck at the actual enqueue boundary: a queued worker may finish
        # between owner selection and this call. A retained context never
        # authorizes a brand-new question past the configured offer deadline.
        if active is None and current_meta.get("voice_new_offers_allowed",True)is True and new_offer_fresh:
            for identifier in list(record_ids or [])[-16:]:
                context=bindings.get(identifier) or {};target=(context.get("target_id"),context.get("target_generation"))
                if (context.get("eligible") is not True or context.get("trusted") is not True
                        or context.get("current_target_reliable") is not True or target in self._asked_targets):continue
                origin=context.get("subject_source") or {}
                key=(identifier,origin.get("session_id"),origin.get("frame_id"),origin.get("source_frame_sha256"),target)
                if key in self._seen or len(self._seen)>=512:continue
                offer_context = ({**context, "highlighted_target": True, "anchored_question_feedback": True}
                                 if self.anchored_question_feedback else context)
                if self.worker.offer_record(identifier,live_context_verified=True,interaction_context=offer_context):
                    self._seen.add(key);break
            active=self.worker.active_question()
        if (not active or active.get("awaiting_presentation_ack") is not True
                or not self._live_context_valid(active)):return
        context=bindings.get(active.get("record_id")) or {};box=context.get("current_bbox_xyxy")
        reference = None
        if self.anchored_question_feedback:
            height, width = current_image.shape[:2]
            if not self._valid_live_box(box, width, height):
                return
            padding = max(6, round(.35*max(box[2]-box[0], box[3]-box[1])))
            x1, y1 = max(0, math.floor(box[0])-padding), max(0, math.floor(box[1])-padding)
            x2, y2 = min(width, math.ceil(box[2])+padding), min(height, math.ceil(box[3])+padding)
            reference = {"question_id": active["question_id"], "created": time.monotonic(),
                "receipt": {"current_identity": deepcopy(identity), "bbox_xyxy": deepcopy(box),
                    "target_id": context.get("target_id"), "target_generation": context.get("target_generation"),
                    "presentation_kind": "live_current_target", "answer_scope": "presented_source_only"},
                "image": current_image[y1:y2, x1:x2].copy(),
                "box": [box[0]-x1, box[1]-y1, box[2]-x1, box[3]-y1]}
            with self._lock:
                self._question_reference = reference
        ack_options = {"reference_only": True} if reference is not None else {}
        if self.worker.acknowledge_current_target(active["question_id"],identity,box,
                context.get("target_id"),context.get("target_generation"), **ack_options):
            with self._lock:
                self._asked_questions.add(active["question_id"])
                self._asked_targets.add((context.get("target_id"),context.get("target_generation")))
        elif reference is not None:
            with self._lock:
                self._question_reference = None

    def question_reference_receipt(self):
        with self._lock:
            reference = self._question_reference
            if reference is None or time.monotonic()-reference["created"] > QUESTION_REFERENCE_SECONDS:
                self._question_reference = None
                return None
            return {"question_id": reference["question_id"], "receipt": deepcopy(reference["receipt"])}

    def question_reference_image(self, cv2):
        """Small original crop for the question card. Never overlay it on a new frame."""
        question = self.worker.active_question()
        with self._lock:
            reference = self._question_reference
            if (not question or reference is None or question.get("question_id") != reference["question_id"] or
                    time.monotonic()-reference["created"] > QUESTION_REFERENCE_SECONDS):
                return None
            image = reference["image"].copy()
            x1, y1, x2, y2 = map(round, reference["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 230, 255), 2)
        return image

    def live_question_overlay(self):
        """Current display metadata only; never returns original pixels."""
        if self.presentation_mode!="live" or not self.enabled or self._closed:return None
        question=self.worker.active_question()
        if not question or not self._live_context_valid(question):return None
        with self._lock:
            context=self._bindings.get(question.get("record_id")) or {}
            reference = self._question_reference
            if reference and reference["question_id"] == question.get("question_id"):
                receipt = reference["receipt"]
                return {"question_id": question["question_id"], "question_text": question["question_text"],
                        "current_identity": deepcopy(receipt["current_identity"]), "bbox_xyxy": deepcopy(receipt["bbox_xyxy"]),
                        "target_id": receipt["target_id"], "target_generation": receipt["target_generation"],
                        "origin_source_identity": deepcopy(question["source_identity"]), "presentation_kind": "live_current_target",
                        "answer_scope": "presented_source_only"}
            return {"question_id":question.get("question_id"),"question_text":question.get("question_text"),
                "status":question.get("status"),"preparing_audio":question.get("status")=="preparing_audio",
                "current_identity":deepcopy(self._live_identity),"bbox_xyxy":deepcopy(context.get("current_bbox_xyxy")),
                "target_id":context.get("target_id"),"target_generation":context.get("target_generation"),
                "origin_source_identity":deepcopy(question.get("source_identity")),"presentation_kind":"live_current_target"}

    def offerable_target_count(self,current_meta,*,now=None):
        """RAM-only new-offer eligibility, not playback/ACK or DB authority.

        A queued/cancelled source already in _seen must not keep winning the
        shared audio owner merely because the detector repeats its target.
        Pre-render bindings may guide selection, but never release the mic.
        """
        if not self.enabled or self._closed or self.presentation_mode!="live":return 0
        now=time.monotonic()if now is None else now
        stamp=(current_meta or{}).get("received_monotonic")
        if (type(stamp) not in (int,float) or not math.isfinite(stamp) or
                not 0 <= now-stamp <= self.new_offer_max_age_seconds):
            return 0
        with self._lock:
            pending=self._pending_live or{}
            if _source_matches(pending.get("identity")or{},current_meta or{}):bindings=pending.get("bindings")or{}
            elif self._live_displayed and _source_matches(self._live_identity or{},current_meta or{}):bindings=self._bindings
            else:return 0
            if len(self._seen)>=512:return 0
            count=0
            for identifier,context in bindings.items():
                target=(context.get("target_id"),context.get("target_generation"))
                if (context.get("eligible")is not True or context.get("trusted")is not True or
                        context.get("current_target_reliable")is not True or target in self._asked_targets or
                        not _source_matches(context.get("current_identity")or{},current_meta or{})):continue
                origin=context.get("subject_source")or{}
                key=(identifier,origin.get("session_id"),origin.get("frame_id"),origin.get("source_frame_sha256"),target)
                if key not in self._seen:count+=1
            return count

    def diagnostics(self):
        """Bounded lifecycle metadata; no text, pixels, DB or audio access."""
        with self._lock:
            result={"binding_count":len(self._bindings),"eligible_binding_count":sum(
                item.get("eligible") is True and item.get("trusted") is True
                for item in self._bindings.values()),"frame_displayed":self._live_displayed}
        return {**result,**self.worker.pending_status()}

    def annotate_live(self,frame,meta,cv2):
        """Draw a current target/question onto a COPY; never opens a window."""
        image=frame.copy();overlay=self.live_question_overlay()
        identity=self._identity(frame,meta)
        if overlay and identity and overlay.get("answer_scope") != "presented_source_only" and not _source_matches(identity,overlay["current_identity"]):
            with self._lock:pending=deepcopy(self._pending_live)
            question=self.worker.active_question()
            context=(pending or {}).get("bindings",{}).get((question or {}).get("record_id")) or {}
            if (pending and _source_matches(identity,pending["identity"])
                    and (context.get("target_id"),context.get("target_generation"))==(overlay["target_id"],overlay["target_generation"])
                    and _source_matches(context.get("subject_source") or {},overlay["origin_source_identity"],require_box=True)):
                overlay={**overlay,"current_identity":identity,"bbox_xyxy":context["current_bbox_xyxy"]}
        if not overlay or not identity or not _source_matches(identity,overlay["current_identity"]):return image
        box=overlay.get("bbox_xyxy")
        if not self._valid_live_box(box,frame.shape[1],frame.shape[0]):return image
        cv2.rectangle(image,(round(box[0]),round(box[1])),(round(box[2]),round(box[3])),(0,230,255),2)
        text=str(overlay.get("question_text") or "")[:160]
        if any(ord(c)>127 for c in text):
            try:
                from PIL import Image,ImageDraw
                from .verification_comparison import _chinese_prompt_font
                font=_chinese_prompt_font(14)
                if font is not None:
                    canvas=Image.fromarray(image[:,:,::-1]);draw=ImageDraw.Draw(canvas)
                    draw.rectangle((0,0,image.shape[1],23),fill=(0,0,0));draw.text((4,3),text,font=font,fill=(255,230,0))
                    import numpy as np
                    return np.asarray(canvas)[:,:,::-1].copy()
            except (ImportError,OSError,ValueError):pass
        else:
            cv2.rectangle(image,(0,0),(image.shape[1],22),(0,0,0),-1)
            cv2.putText(image,text,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,230,255),1)
        return image

    @staticmethod
    def _valid_live_box(box,width,height):
        return (isinstance(box,list) and len(box)==4 and
            all(type(v) in (int,float) and math.isfinite(v) for v in box) and
            0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height)

    def _present_source_review(self,original,meta,record_ids,cv2,*,record_refs=None,question_targets=None,
                interaction_assessment=None,current_meta=None,source_detections=None,current_detections=None):
        """Call on UI thread. No database access, audio waits or file writes."""
        if not self.enabled or self._closed:return
        self._cv2=cv2
        with self._lock:
            self._bindings=self.interaction_bindings(record_refs,question_targets,interaction_assessment or {},current_meta or {},
                source_meta=meta,source_detections=source_detections,current_detections=current_detections)
        self._results.extend(self.worker.poll())
        active=self.worker.active_question()
        if self._opened:
            try:visible=cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)>=1
            except Exception:visible=False
            if not visible:
                # Closing the question card cancels its answer, even if ASR
                # was already running. It never closes the main live window.
                with self._lock:self._source=None
                if active:self.controller.cancel(active["question_id"])
                self._hide(cv2)
                return
        if active is None:
            self._hide(cv2)
            source=self._identity(original,meta)
            if source is None:
                with self._lock:self._source=None;self._original=None
                return
            with self._lock:
                self._source=source;self._original=original.copy()
            # Admission is metadata-only and bounded across the whole session.
            for identifier in list(record_ids or [])[-16:]:
                if not isinstance(identifier,str):continue
                context=self._bindings.get(identifier) or {}
                target_key=(context.get("target_id"),context.get("target_generation"))
                if self.require_interaction and (context.get("eligible")is not True or target_key in self._asked_targets):continue
                key=(identifier,source["session_id"],source["frame_id"],source["source_frame_sha256"])
                if key in self._seen or len(self._seen)>=512:continue
                if self.worker.offer_record(identifier,review_context_verified=True,reviewed_source_identity=source,
                        interaction_context=context if self.require_interaction else None):
                    self._seen.add(key)
                    break
            active=self.worker.active_question()
        preparing=bool(active and active.get("status")=="preparing_audio")
        if not active or not (active.get("awaiting_presentation_ack") or preparing) or not self._context_valid(active):return
        with self._lock:
            source=deepcopy(self._source)
            image=self._original.copy() if self._original is not None else None
        if image is None:return
        box=(active.get("source_identity") or {}).get("bbox_xyxy")
        height,width=image.shape[:2]
        if (not isinstance(box,list) or len(box)!=4 or
                not 0<=box[0]<box[2]<=width or not 0<=box[1]<box[3]<=height):
            self.controller.cancel(active["question_id"]);return
        # Show exactly one question target. Raw pixels retained in RAM stay
        # unchanged, and the card is never sent to the AI or video recorder.
        cv2.rectangle(image,(round(box[0]),round(box[1])),(round(box[2]),round(box[3])),(0,255,255),2)
        image=cv2.resize(image,(width*2,height*2))
        label=str(active.get("candidate_class") or "?").encode("ascii","replace").decode()[:55]
        cv2.putText(image,f"SOURCE frame {source['frame_id']} | {label}?",(8,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
        message=("Preparing selected voice; microphone is OFF" if preparing else
                 "Answer refers to this yellow box, not the current live view")
        cv2.putText(image,message,(8,40),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,255,255),1)
        try:
            cv2.imshow(WINDOW,image)
            with self._lock:self._opened=True;self._shown_question=active["question_id"]
            if not preparing and self.worker.acknowledge_presented(active["question_id"],source,box):
                with self._lock:
                    self._asked_questions.add(active["question_id"])
                    context=active.get("interaction_context") or {}
                    self._asked_targets.add((context.get("target_id"),context.get("target_generation")))
        except Exception:
            with self._lock:self._source=None
            self.controller.cancel(active["question_id"])
            self._hide(cv2)

    def poll(self):
        self._results.extend(self.worker.poll())
        results=list(self._results);self._results.clear()
        return results

    def close(self,cv2=None):
        with self._lock:
            self._closed=True;self._source=None;self._original=None;self._live_identity=None;self._live_displayed=False;self._pending_live=None
            self._question_reference = None
        result=self.worker.close(timeout=1.)
        if cv2 is not None or self._cv2 is not None:self._hide(cv2 or self._cv2)
        return result
