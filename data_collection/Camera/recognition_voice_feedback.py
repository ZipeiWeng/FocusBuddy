"""Opt-in LOCAL class feedback; no audio, images, cloud or training by default.

CLI examples (a record must already exist in the explicitly selected store)::

    py -m data_collection.Camera.recognition_voice_feedback --memory-root PATH --record-id ID
    py -m data_collection.Camera.recognition_voice_feedback --memory-root PATH --record-id ID --text-answer "不是，是电路板"
    py -m data_collection.Camera.recognition_voice_feedback --memory-root PATH --record-id ID --enable-local-voice

An explicit record selection refers to its saved source frame/box, NOT whatever
is now on camera. The caller must display that source or verify a current target
before asking. Yes confirms only its class. Boxes/completeness/training remain
unverified. Text answers are an explicit local user action, not an AI response.
"""
from __future__ import annotations

import argparse
import base64
from collections import OrderedDict, deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import threading
import time
import unicodedata
import wave
from uuid import uuid4

if __package__:
    from .recognition_memory import RecognitionMemory
    from .camera_object_taxonomy import CLASSES, canonical_class, label_zh
    from .voice_interaction_gate import IMMEDIATE_HAND_QUESTION_REASON, valid_hand_projection_contract
else:
    from recognition_memory import RecognitionMemory
    from camera_object_taxonomy import CLASSES, canonical_class, label_zh
    from voice_interaction_gate import IMMEDIATE_HAND_QUESTION_REASON, valid_hand_projection_contract


VERSION = "local_voice_class_feedback_v1"
SOURCE_FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
ANCHORED_LOCAL_TURN_SECONDS = 20.
ANCHORED_CONVERSATION_SECONDS = 50.
LOCAL_AI_TURN_SECONDS = 40.
LOCAL_AI_CONVERSATION_SECONDS = 80.
QUESTION_REFERENCE_SECONDS = 85.
# Explicit linguistic aliases, not visual predictions or model retraining.
VOICE_CLASS_ALIASES = {"扬声器":"speaker", "喇叭":"speaker", "音箱":"speaker", "speaker":"speaker",
    "loudspeaker":"speaker", "speakers":"speaker",
    "电路板":"circuit board", "开发板":"circuit board", "pcb":"circuit board",
    "电子模块":"electronic module", "电子元件":"electronic component",
    "loudspeaker":"speaker","circuitboard":"circuit board","printed circuit board":"circuit board",
    "development board":"circuit board","electronic components":"electronic component"}
VOICE_DISPLAY_NAMES = {"speaker":"扬声器", "circuit board":"电路板",
    "electronic module":"电子模块", "electronic component":"电子元件"}
_SPOKEN_CLASSES = sorted({name for name in (*VOICE_CLASS_ALIASES.keys(),
    *(label_zh(name) for name in CLASSES if name not in ("other","no_object","uncertain")))
    if 1<=len(name)<=24 and any("\u4e00"<=character<="\u9fff" for character in name)})
# This is an explicit local answer grammar, not learned recognition knowledge.
# Dictation remains available for names outside this small command vocabulary.
LOCAL_COMMAND_PHRASES = tuple(dict.fromkeys(("是","是的","对","对的","正确","没错",
    "不是","不对","否","取消","跳过","不知道","不确定","看不清",
    "哪个","哪一个","哪个呢","哪个啊","你指哪个","你说哪个","你指的是哪个","你说的是哪一个",
    *(prefix+name for name in _SPOKEN_CLASSES for prefix in ("不是是","不对是")))))
VOICE_LANGUAGES = ("zh-CN","en-US")
LOCAL_COMMAND_PHRASES_BY_LANGUAGE = {"zh-CN":LOCAL_COMMAND_PHRASES,
    "en-US":tuple(dict.fromkeys(("yes","yes it is","correct","that's correct","no","incorrect",
        "cancel","skip","I don't know","not sure","which one","which object",
        "which one do you mean","what are you referring to","where is it",
        *(prefix+name for name in sorted({*VOICE_DISPLAY_NAMES,*[name for name in CLASSES
            if name not in ("other","no_object","uncertain")]})
          for prefix in ("no it is a ","no it's a ","no this is a ")))))}
SPEECH_DIAGNOSTIC_STAGES = frozenset(("startup","tts_init","tts_wait","asr_init",
    "grammar_commands","grammar_dictation","audio_input","ready_tone","recognize","complete"))
SAPI_OUTCOMES = frozenset(("initial_silence_timeout","babble_timeout","utterance_deadline",
    "listening_turn_deadline","input_stream_ended","no_recognition_result","recognition_cancelled",
    "playback_timeout","preparation_deadline","listening_deadline_before_start","sapi_runtime_error",
    "sapi_process_timeout","sapi_process_unavailable"))


def _answer_choice_grammar(answer_choices,language):
    """Opt-in fixed English nouns; no arbitrary grammar/code from user speech."""
    if language!="en-US"or not isinstance(answer_choices,(list,tuple))or not 1<=len(answer_choices)<=12:
        raise ValueError("Choose one to twelve predefined English answer classes")
    allowed=set(CLASSES)|set(VOICE_DISPLAY_NAMES)|{"skip"};names=[]
    for value in answer_choices:
        if (not isinstance(value,str)or re.fullmatch(r"[a-z][a-z ]{0,39}",value)is None):
            raise ValueError("Answer choices must be predefined lowercase English class names")
        name="skip"if value=="skip"else canonical_class(value)
        if name not in allowed or name in(None,"uncertain","no_object")or name in names:
            raise ValueError("Answer choices must be distinct predefined canonical classes")
        names.append(name)
    aliases={"cell phone":("cell phone","phone","mobile phone"),"bottle":("bottle","water bottle"),
        "speaker":("speaker","loudspeaker")}
    phrases=[]
    for name in names:
        if name=="skip":phrases.extend(("skip","cancel"));continue
        for noun in aliases.get(name,(name,)):
            article="an"if noun[0]in"aeiou"else"a"
            phrases.extend((noun,f"{article} {noun}",f"it is {article} {noun}",f"it's {article} {noun}",
                f"this is {article} {noun}",f"that is {article} {noun}"))
    return tuple(names),tuple(dict.fromkeys(phrases))


# Support natural short replies like "camera" when an automatic question is
# open-ended. Dictation remains available for any answer outside this list.
_SHORT_ENGLISH_REPLIES = _answer_choice_grammar(("camera", "cell phone", "bottle", "speaker"), "en-US")[1]
LOCAL_COMMAND_PHRASES_BY_LANGUAGE["en-US"] = tuple(dict.fromkeys((
    *LOCAL_COMMAND_PHRASES_BY_LANGUAGE["en-US"], *_SHORT_ENGLISH_REPLIES,
)))


def record_fingerprint(record):
    frozen={key:value for key,value in record.items() if key != "corrections"}
    return hashlib.sha256(json.dumps(frozen,ensure_ascii=False,allow_nan=False,sort_keys=True,
        separators=(",",":")).encode("utf-8")).hexdigest()


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _utc_stamp(value):
    if not isinstance(value,str):raise ValueError("A source timestamp is required")
    stamp=datetime.fromisoformat(value.replace("Z","+00:00"))
    if stamp.tzinfo is None:raise ValueError("The source timestamp must include a timezone")
    return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00","Z")


def _source_matches(reference,source,*,require_box=False):
    if not isinstance(reference,dict):return False
    try:
        return (all(reference.get(key)==source[key] for key in SOURCE_FIELDS if key!="timestamp_utc") and
            _utc_stamp(reference.get("timestamp_utc"))==_utc_stamp(source["timestamp_utc"]) and
            (not require_box and "bbox_xyxy" not in reference or reference.get("bbox_xyxy")==source["bbox_xyxy"]))
    except (ValueError,TypeError,KeyError):return False


def _source(record,*,allow_review_bbox=False):
    source={key:deepcopy(record.get(key)) for key in SOURCE_FIELDS}
    if (not all(isinstance(source[key],str) and source[key].strip() for key in
            ("session_id","sample_id","timestamp_utc","source_frame_sha256")) or
            type(source["frame_id"]) is not int or source["frame_id"] < 0 or
            not re.fullmatch(r"[0-9a-f]{64}",source["source_frame_sha256"])):
        raise ValueError("A complete saved source identity is required")
    source["timestamp_utc"]=_utc_stamp(source["timestamp_utc"])
    box=record.get("target_bbox_xyxy",record.get("bbox_xyxy"))
    if (box is None and allow_review_bbox and record.get("review_bbox_status")=="UNVERIFIED_MODEL_PROPOSAL" and
            record.get("review_bbox_usage")=="human_source_review_only"):
        box=record.get("review_bbox_xyxy")
        source["bbox_status"]="UNVERIFIED_MODEL_PROPOSAL"
    if (not isinstance(box,(list,tuple)) or len(box)!=4 or not all(_finite(v) for v in box) or
            not 0 <= box[0] < box[2] or not 0 <= box[1] < box[3]):
        raise ValueError("A localized source box is required; do not ask about an unknown region")
    source["bbox_xyxy"]=list(box)
    return source


def _class_name(value):
    if not isinstance(value,str):return None
    text=unicodedata.normalize("NFKC",value).strip()
    if re.search(r"\b(?:or|and|maybe|perhaps|probably)\b|或者|还是|或是|也许|可能|好像",text,re.IGNORECASE):
        return None
    if re.match(r"(?:not|no|uncertain|unsure|could|might|seems|appears)\b|i\s+think\b",text,re.IGNORECASE) or re.match(r"^(?:似乎|大概|应该|疑似|是不是|不确定|不知道|不是|并非)",text):
        return None
    if not text or len(text)>80 or not re.fullmatch(r"[\w\s\-.]+",text,re.UNICODE):return None
    mapped=VOICE_CLASS_ALIASES.get(text.casefold(),text)
    mapped=canonical_class(mapped)
    return None if mapped in (None,"uncertain","no_object","other") else mapped


def interpret_response(text, candidate_class):
    """Small explicit answer grammar; vague speech never confirms a label."""
    if not isinstance(text,str) or len(text)>160:return "unheard",None
    cleaned=unicodedata.normalize("NFKC",text).strip().rstrip("。.!！?？")
    # Only a short whitelist of pure discourse fillers is removable. Operate
    # on a local parsing copy: the unchanged response text remains in audit.
    filler=re.compile(r"^(?:(?:oh|well|um|uh)(?=$|[\s,，])|[哦嗯呃啊])[\s,，]*",re.IGNORECASE)
    for _ in range(2):
        prefix=filler.match(cleaned)
        if prefix is None:break
        cleaned=cleaned[prefix.end():].lstrip()
    # Accept normal ASR punctuation in the explicit yes/no intent, without
    # deleting commas inside arbitrary labels or accepting fragments y,e,s.
    intent=re.sub(r"^(yes|no)\s*,\s*",r"\1 ",cleaned,flags=re.IGNORECASE)
    compact=re.sub(r"\s+","",intent).casefold()
    clarification_text=re.sub(r"[啊呀呢]$","",compact)
    if clarification_text in ("哪个","哪一个","指哪个","你指哪个","你指哪一个","你指的是哪个",
            "你指的是哪一个","你说哪个","你说的是哪个","你说的是哪一个","哪个东西",
            "你说的是哪个东西","你说的是什么","whichone","whichobject","whichspeaker","whichonedoyoumean",
            "whichobjectdoyoumean","whatareyoureferringto","whatdoyoumean","whereisit"):
        return "needs_clarification",None
    if compact in ("取消","跳过","不知道","不确定","看不清","cancel","skip","idon'tknow","idontknow","notsure","uncertain"):
        return "cancelled",None
    if compact in ("是","是的","对","对的","正确","没错","yes","correct","yesitis","that'scorrect","thatiscorrect"):
        return "confirmed",candidate_class
    if compact in ("否","不是","不对","错误","no","incorrect","noitisnot","noitisn't","noit'snot"):
        return "needs_correction",None
    # Fillers do not authorize hedging, contrast, negated identities, or a
    # choice between multiple classes. Keep the explicit negative intents
    # above separate from any attempted positive/corrected object label.
    if re.search(r"\b(?:but|however|maybe|perhaps|probably|possibly|or|and)\b|但是|不过|可是|或者|还是|或是|也许|可能|好像",cleaned,re.IGNORECASE):
        return "unheard",None
    match=re.fullmatch(r"(?:不是|不对|否|no)[\s,，:：]*(?:它)?是[\s,，:：]*(.+)",cleaned,re.IGNORECASE)
    if match:
        label=re.sub(r"^(?:一个|一块|一只|一台)\s*","",match.group(1)).strip()
        if re.match(r"^(?:可能|好像|似乎|也许|大概|应该|疑似|是不是|不确定|不知道|不是|并非)",label):
            return "unheard",None
        normalized=_class_name(label)
        if normalized:return "corrected",normalized
    english=re.fullmatch(r"no[\s,;:]*?(?:it|this)\s*(?:is|['’]s)\s+(?:(?:a|an|the)\s+)?(.+)",cleaned,re.IGNORECASE)
    if english:
        label=english.group(1).strip()
        if re.match(r"(?:not|no|maybe|probably|perhaps|possibly|uncertain|unsure|could|might|seems|appears)\b|i\s+think\b",label,re.IGNORECASE):
            return "unheard",None
        normalized=_class_name(label)
        if normalized:return "corrected",normalized
    affirmative=re.fullmatch(r"(?:这是|这个是|它是|是)[\s,，:：]*(.+)",cleaned)
    if affirmative:
        normalized=_class_name(affirmative.group(1))
        if normalized:return ("confirmed" if normalized==candidate_class else "corrected"),normalized
    english_affirmative=re.fullmatch(r"(?:it|this)\s*(?:is|['’]s)\s+(?:(?:a|an|the)\s+)?(.+)",cleaned,re.IGNORECASE)
    if english_affirmative:
        normalized=_class_name(english_affirmative.group(1))
        if normalized:return ("confirmed" if normalized==candidate_class else "corrected"),normalized
    return "unheard",None


def _parse_question_answer(text, question):
    """Structured intent-aware interpretation; never invokes an AI service."""
    if __package__:from .voice_short_answers import parse_short_answer
    else:from voice_short_answers import parse_short_answer
    return parse_short_answer(text,candidate_class=question.get("candidate_class"),
        question_intent=question.get("question_intent","identity_confirmation"),
        legacy_result=interpret_response(text,question.get("candidate_class")))


class VoiceFeedbackController:
    """Binds one active question to one immutable pseudo-label/source revision.

    Construction does not read memory. prepare_question is an explicit caller
    action and performs local DB I/O; use it away from the capture thread.
    apply_response rechecks revision AND evidence atomically in memory.correct.
    """
    def __init__(self,memory,*,min_ai_uncertainty=.30,min_speech_confidence=.75,
                 question_timeout_seconds=15.,max_questions=32,clock=time.monotonic,voice_language="en-US",
                 allow_cloud_transcription=False,require_interaction=True,anchored_local_turn=False,
                 allow_local_ai_transcription=False):
        self.require_interaction=require_interaction is True
        self.allow_cloud_transcription=allow_cloud_transcription is True
        self.allow_local_ai_transcription = allow_local_ai_transcription is True
        if self.allow_local_ai_transcription and self.allow_cloud_transcription:
            raise ValueError("Select a single transcription backend")
        self.anchored_local_turn = anchored_local_turn is True and not self.allow_cloud_transcription
        maximum_timeout = 45 if self.allow_cloud_transcription else (
            LOCAL_AI_TURN_SECONDS if self.allow_local_ai_transcription else
            ANCHORED_LOCAL_TURN_SECONDS if self.anchored_local_turn else 15)
        if (not _finite(min_ai_uncertainty) or not 0<=min_ai_uncertainty<=1 or
                not _finite(min_speech_confidence) or not 0<=min_speech_confidence<=1 or
                not _finite(question_timeout_seconds) or not 0<question_timeout_seconds<=maximum_timeout or
                type(max_questions) is not int or not 1<=max_questions<=128):
            raise ValueError("Invalid bounded feedback settings")
        if voice_language not in VOICE_LANGUAGES:raise ValueError("Unsupported voice_language")
        self.voice_language=voice_language
        # A feedback worker must not hold cancel/status locks through a long
        # SQLite busy wait. This adapter shares only the same selected store,
        # with short fail-closed transactions; construction opens nothing.
        self.memory=(RecognitionMemory(memory.root,user_id=memory.user_id,enabled=memory.enabled,
            retention_days=memory.retention_days,write_timeout_seconds=.05)
            if type(memory) is RecognitionMemory and memory.write_timeout_seconds>.05 else memory)
        self.min_ai_uncertainty=min_ai_uncertainty
        self.min_speech_confidence=min_speech_confidence;self.timeout=question_timeout_seconds
        self.max_questions=max_questions;self.clock=clock;self._lock=threading.RLock()
        self._questions=OrderedDict();self._dedupe={};self._active=None

    def _question_evidence(self,record_id,*,review_context_verified=False,user_selected_record=False,
                         current_target=None,reviewed_source_identity=None,interaction_context=None,
                         live_context_verified=False, anchored_open_prompt=None):
        if not (review_context_verified is True or user_selected_record is True or
                live_context_verified is True or
                isinstance(current_target,dict) and current_target.get("reliable") is True):
            raise ValueError("Explicit source review or a verified current target is required")
        record=self.memory.get(record_id)
        if not isinstance(record,dict):raise KeyError(record_id)
        local_candidate=(record.get("origin")=="local_question_fallback" and
            record.get("source_kind")=="local_detection" and record.get("verification_status")=="LOCAL_CANDIDATE")
        if record.get("valid") is not True or (record.get("verification_status")!="PSEUDO_LABEL" and not local_candidate):
            raise ValueError("Only valid, unconfirmed source candidates are eligible")
        if local_candidate:
            if __package__:from .recognition_memory import validate_local_question_candidate
            else:from recognition_memory import validate_local_question_candidate
            validate_local_question_candidate(record)
            if live_context_verified is not True:
                raise ValueError("A local fallback question requires a displayed reliable current target")
        if record.get("scope")!="object":
            raise ValueError("A scene/hand region is not a specific object")
        source=_source(record,allow_review_bbox=review_context_verified is True or user_selected_record is True or live_context_verified is True)
        if reviewed_source_identity is not None and not _source_matches(reviewed_source_identity,source):
            raise ValueError("Displayed source review does not match this exact record and box")
        if current_target is not None and not (review_context_verified is True or user_selected_record is True or live_context_verified is True):
            if not _source_matches(current_target,source,require_box=True):
                raise ValueError("Current target does not match the exact question source")
        ai=record.get("ai_result") or {}
        if local_candidate:
            # Ask openly instead of asking the user to affirm a local guess.
            uncertainty=None;candidate=None
        else:
            if not isinstance(ai,dict) or ai.get("status") not in ("confirmed_candidate","ambiguous","unknown"):
                raise ValueError("A completed AI object candidate is required")
            uncertainty=ai.get("uncertainty",record.get("uncertainty"))
            if not _finite(uncertainty) or not self.min_ai_uncertainty<=uncertainty<=1:
                raise ValueError("This record has no eligible low-confidence AI evidence")
            candidate=_class_name(ai.get("candidate_class") or ai.get("object_class") or
                record.get("ai_object_class") or record.get("object_class"))
        context=deepcopy(interaction_context) if isinstance(interaction_context,dict) else {}
        if (local_candidate or not user_selected_record) and (self.require_interaction or live_context_verified is True):
            origin=record.get("source") or record
            proof=context.get("subject_source") or {}
            current=context.get("current_identity") or {}
            if (context.get("trusted") is not True or context.get("eligible") is not True or
                    live_context_verified is True and context.get("current_target_reliable") is not True or
                    context.get("relation") not in ("near_hand","held","use","work_context","using") or
                    not _source_matches(proof,source,require_box=True) or
                    not isinstance(proof.get("request_id"),str) or not proof["request_id"] or
                    proof.get("request_id")!=origin.get("request_id",record.get("request_id")) or
                    context.get("gate_version")!="voice_interaction_gate_v1" or
                    not valid_hand_projection_contract(context) or
                    not all(isinstance(context.get(k),str) and context[k] for k in ("target_id","target_generation")) or
                    not _source_matches(current,{**current,"bbox_xyxy":context.get("current_bbox_xyxy")}) or
                    type(current.get("frame_id"))is not int or current["frame_id"]<source["frame_id"] or
                    not isinstance(current.get("source_frame_sha256"),str) or
                    re.fullmatch(r"[0-9a-f]{64}",current["source_frame_sha256"])is None or
                    current.get("session_id")!=source["session_id"]):
                raise ValueError("Automatic questions require current grounded interaction evidence")
        if user_selected_record or (not self.require_interaction and live_context_verified is not True):context.setdefault("explicit_manual_review",True)
        if __package__:from .voice_question_templates import clarification_question,friendly_question,question_intent
        else:from voice_question_templates import clarification_question,friendly_question,question_intent
        context["ai_uncertainty"]=None if local_candidate else float(uncertainty)
        if local_candidate:
            if (context.get("source_kind")!="local_detection" or
                    context.get("local_question_contract")!="local_question_fallback_v1" or
                    context.get("target_id")!=record.get("track_id") or
                    context.get("target_generation")!=record.get("generation")):
                raise ValueError("The local question source must remain explicit")
            context.update(question_intent="object_identity",evidence_source="local_detection",
                           local_detection_confidence=record["local_result"]["confidence"])
            if (context.get("anchored_question_feedback") is True and
                    .6 <= record["local_result"]["confidence"] < .9 and record.get("class_conflict") is not True):
                candidate = _class_name(record["local_result"].get("class_name"))
                if candidate is not None:
                    context["question_intent"] = "identity_confirmation"
        wording_context = context
        if anchored_open_prompt is not None:
            if (anchored_open_prompt not in ("grounded", "yellow_box", "near_hand_retry") or live_context_verified is not True or
                    context.get("anchored_question_feedback") is not True or context.get("trusted") is not True or
                    context.get("eligible") is not True or context.get("current_target_reliable") is not True or
                    question_intent(candidate, context) == "activity_context"):
                raise ValueError("A cached open prompt requires a trusted live question anchor")
            candidate = None
            context["question_intent"] = "object_identity"
            if anchored_open_prompt == "yellow_box":
                if context.get("highlighted_target") is not True:
                    raise ValueError("A yellow box prompt requires a highlighted target")
                wording_context = {**context, "multiple_eligible_objects":True, "hand_referent_unique":False,
                                   "relative_reference_unique":False}
            elif anchored_open_prompt == "near_hand_retry":
                if context.get("highlighted_target") is not True or context.get("relation") != "near_hand":
                    raise ValueError("A cached near-hand retry requires a highlighted current hand target")
                wording_context = {**context, "highlighted_target":False, "relative_reference":None,
                                   "multiple_eligible_objects":False}
        intent=question_intent(candidate,context)
        if candidate is None and not (live_context_verified is True and intent=="object_identity"):
            raise ValueError("A named candidate or a reliable current object-identity target is required")
        render_prompt = clarification_question if anchored_open_prompt == "near_hand_retry" else friendly_question
        question_text=render_prompt(candidate,self.voice_language,wording_context)
        if question_text is None:raise ValueError("No supported interaction for this automatic question")
        return {"record":record,"source":source,"candidate":candidate,"uncertainty":uncertainty,
                "context":context,"question_text":question_text,"question_intent":intent,
                "evidence_source":"local_detection" if local_candidate else "ai_result",
                "live_context_verified":live_context_verified is True,"fingerprint":record_fingerprint(record)}

    def preview_question(self,record_id,**options):
        """Validate/read the source and template without starting a turn TTL."""
        evidence=self._question_evidence(record_id,**options)
        return {"record_id":record_id,"record_revision":evidence["record"]["revision"],
            "record_fingerprint":evidence["fingerprint"],"source_identity":deepcopy(evidence["source"]),
            "candidate_class":evidence["candidate"],"interaction_context":deepcopy(evidence["context"]),
            "question_intent":evidence["question_intent"],"live_context_verified":evidence["live_context_verified"],
            "question_text":evidence["question_text"],"voice_language":self.voice_language,
            "question_id":None,"status":"preparing_audio","awaiting_presentation_ack":False}

    def prepare_question(self,record_id,*,review_context_verified=False,user_selected_record=False,
                         current_target=None,reviewed_source_identity=None,interaction_context=None,
                         live_context_verified=False, anchored_open_prompt=None):
        evidence=self._question_evidence(record_id,review_context_verified=review_context_verified,
            user_selected_record=user_selected_record,current_target=current_target,
            reviewed_source_identity=reviewed_source_identity,interaction_context=interaction_context,
            live_context_verified=live_context_verified,anchored_open_prompt=anchored_open_prompt)
        record,source,candidate,uncertainty,context,question_text,fingerprint=(evidence[key] for key in
            ("record","source","candidate","uncertainty","context","question_text","fingerprint"))
        if __package__:from .voice_question_templates import QUESTION_TEMPLATE_VERSION
        else:from voice_question_templates import QUESTION_TEMPLATE_VERSION
        key=(record_id,fingerprint,evidence["question_intent"],evidence["live_context_verified"])
        with self._lock:
            previous=self._dedupe.get(key)
            if previous in self._questions:return deepcopy(self._questions[previous])
            if self._active in self._questions:
                old=self._questions[self._active]
                if old["status"] in ("pending","needs_correction"):old["status"]="superseded"
            identifier=uuid4().hex;now=self.clock()
            conversation_seconds = min(60., 2*self.timeout)
            if self.allow_cloud_transcription:
                conversation_seconds = min(120., 3*self.timeout)
            elif self.allow_local_ai_transcription:
                conversation_seconds = LOCAL_AI_CONVERSATION_SECONDS
            elif self.anchored_local_turn:
                conversation_seconds = ANCHORED_CONVERSATION_SECONDS
            question={"schema_version":VERSION,"question_id":identifier,"record_id":record_id,
                "source_identity":source,"record_revision":record["revision"],"record_fingerprint":fingerprint,
                "candidate_class":candidate,"ai_uncertainty":uncertainty,"status":"pending",
                "evidence_source":evidence["evidence_source"],
                "question_intent":evidence["question_intent"],"live_context_verified":evidence["live_context_verified"],
                "context":"selected_source_record" if review_context_verified or user_selected_record else "current_exact_source",
                "review_context_verified":review_context_verified is True,
                "user_selected_record":user_selected_record is True,
                "created_at_utc":datetime.now(timezone.utc).isoformat(),
                "created_monotonic":now,"deadline_monotonic":now+self.timeout,
                "conversation_deadline_monotonic":now+conversation_seconds,
                "clarification_count":0,"silence_retry_count":0,"unclear_retry_count":0,
                "invalid_answer_retry_count":0,"dialogue_history":[],"context_evidence":[],"initial_question_text":question_text,
                "question_text":question_text,"voice_language":self.voice_language,
                "question_template_version":QUESTION_TEMPLATE_VERSION,"interaction_context":context,
                "bbox_verified":False,"annotation_complete":False,"training_started":False}
            self._questions[identifier]=question;self._dedupe[key]=identifier;self._active=identifier
            while len(self._questions)>self.max_questions:
                old_id,_=self._questions.popitem(last=False)
                self._dedupe={key:value for key,value in self._dedupe.items() if value!=old_id}
            return deepcopy(question)

    def get_question(self,question_id):
        with self._lock:return deepcopy(self._questions.get(question_id))

    def question_source_current(self,question_id):
        """Revalidate immutable source/revision immediately before a mic turn."""
        question=self.get_question(question_id)
        if not question:return False
        try:record=self.memory.get(question["record_id"])
        except Exception:return False
        return bool(isinstance(record,dict) and record.get("valid") is True and
            record.get("verification_status")==("LOCAL_CANDIDATE" if question.get("evidence_source")=="local_detection" else "PSEUDO_LABEL") and
            record.get("revision")==question["record_revision"] and
            record_fingerprint(record)==question["record_fingerprint"])

    def source_presented(self,question_id):
        """RAM-only acknowledgement; never treat a planned card as visible."""
        with self._lock:
            question=self._questions.get(question_id)
            if question and question.get("live_context_verified") is not True and question["status"] in ("pending","needs_correction"):
                question["interaction_context"]["source_card_visible"]=True

    def current_target_presented(self,question_id,presentation):
        """RAM-only current-display receipt; never claims the source was shown."""
        with self._lock:
            question=self._questions.get(question_id)
            if (not question or question.get("live_context_verified") is not True or
                    question["status"] not in ("pending","needs_correction") or self._active!=question_id or
                    self.clock()>question["deadline_monotonic"]):return False
            context=question["interaction_context"]
            try:
                current=_source({**presentation["current_identity"],"target_bbox_xyxy":presentation["bbox_xyxy"]})
                offered=context["current_identity"]
            except (ValueError,KeyError,TypeError):return False
            if (presentation.get("presentation_kind")!="live_current_target" or
                    presentation.get("target_id")!=context.get("target_id") or
                    presentation.get("target_generation")!=context.get("target_generation") or
                    current["session_id"]!=question["source_identity"]["session_id"] or
                    current["frame_id"]<max(question["source_identity"]["frame_id"],offered["frame_id"])):
                return False
            question["current_target_presentation"]=deepcopy(presentation)
            return True

    def prepare_silence_retry(self,question_id):
        """One gentle reminder, without changing the target or confirming it."""
        with self._lock:
            question=self._questions.get(question_id)
            outcome={"question_id":question_id,"applied":False}
            if not question or self._active!=question_id or question["status"] not in ("pending","needs_correction"):
                return {**outcome,"status":(question or {}).get("status","unknown_question")}
            if self.clock()>question["deadline_monotonic"]:
                question["status"]="timeout";self._active=None
                return {**outcome,"status":"timeout"}
            question["dialogue_history"].append({"question_text":question["question_text"],
                "answer_text":"","answer_status":"no_response","answer_source":"no_recognized_answer"})
            question["dialogue_history"]=question["dialogue_history"][-4:]
            if question["invalid_answer_retry_count"]>=1:
                question["status"]="no_response";self._active=None
                return {**outcome,"status":"no_response"}
            question["silence_retry_count"]=1
            question["invalid_answer_retry_count"]=1
            # Restate the OBJECT question last: a bare yes to "Did you say
            # something?" alone must not accidentally certify an object label.
            question["question_text"]=("你说话了吗？" if question["voice_language"]=="zh-CN"
                else "Did you say something? ")+question["initial_question_text"]
            question["deadline_monotonic"]=min(question["conversation_deadline_monotonic"],self.clock()+self.timeout)
            return {**outcome,"status":"needs_repeat","question_text":question["question_text"]}

    def prepare_unclear_retry(self,question_id,response):
        """One neutral re-ask for unusable speech, sharing the silence limit.

        Only the dialogue's validated non-error unclear path calls this. No
        coordinate, label or training state changes until a later clear answer.
        """
        with self._lock:
            question=self._questions.get(question_id)
            outcome={"question_id":question_id,"applied":False}
            if not question or self._active!=question_id or question["status"] not in ("pending","needs_correction"):
                return {**outcome,"status":(question or {}).get("status","unknown_question")}
            if self.clock()>question["deadline_monotonic"]:
                question["status"]="timeout";self._active=None
                return {**outcome,"status":"timeout"}
            if not _unclear_voice_answer(self,question,response):
                return self.apply_response(question_id,response)
            question["dialogue_history"].append({"question_text":question["question_text"],
                "answer_text":str(response.get("text") or "")[:160],"answer_status":"unheard",
                "question_intent":question["question_intent"],"answer_semantics":_parse_question_answer(response.get("text"),question),
                "answer_source":response.get("source","local_voice"),
                "transcription":{key:deepcopy(response.get(key)) for key in
                    ("model","request_id","usage","estimated_cost_usd")} if response.get("status")=="transcribed" else None})
            question["dialogue_history"]=question["dialogue_history"][-4:]
            if question["invalid_answer_retry_count"]>=1:
                question["status"]="unheard";self._active=None
                return {**outcome,"status":"unheard"}
            question["unclear_retry_count"]=1;question["invalid_answer_retry_count"]=1
            question["question_text"]="你说什么？" if question["voice_language"]=="zh-CN" else "What did you say?"
            question["deadline_monotonic"]=min(question["conversation_deadline_monotonic"],self.clock()+self.timeout)
            return {**outcome,"status":"needs_repeat","question_text":question["question_text"]}

    def cancel(self,question_id):
        with self._lock:
            question=self._questions.get(question_id)
            if question is None:return {"status":"unknown_question","applied":False}
            if question["status"] in ("pending","needs_correction"):question["status"]="cancelled"
            if self._active==question_id:self._active=None
            return {"status":question["status"],"question_id":question_id,"applied":False}

    def apply_response(self,question_id,response):
        with self._lock:
            question=self._questions.get(question_id)
            if question is None:return {"status":"unknown_question","applied":False}
            outcome={"question_id":question_id,"record_id":question["record_id"],"applied":False,
                "evidence_source":question.get("evidence_source","ai_result"),
                "bbox_verified":False,"annotation_complete":False,"training_started":False}
            if question["status"] not in ("pending","needs_correction") or self._active!=question_id:
                return {**outcome,"status":question["status"]}
            if self.clock()>question["deadline_monotonic"]:
                question["status"]="timeout";self._active=None
                return {**outcome,"status":"timeout"}
            if question.get("evidence_source")=="local_detection":
                # A low-level controller call cannot bypass the live preview's
                # actually displayed target ACK. Source-review APIs retain
                # their existing explicit manual workflow.
                presentation=question.get("current_target_presentation") or {}
                context=question.get("interaction_context") or {}
                try:
                    presented=_source({**presentation["current_identity"],"target_bbox_xyxy":presentation["bbox_xyxy"]})
                    valid=(presentation.get("presentation_kind")=="live_current_target"
                        and presentation.get("target_id")==context.get("target_id")
                        and presentation.get("target_generation")==context.get("target_generation")
                        and presented["session_id"]==question["source_identity"]["session_id"]
                        and presented["frame_id"]>=max(question["source_identity"]["frame_id"],context["current_identity"]["frame_id"]))
                except (KeyError,TypeError,ValueError):valid=False
                if not valid:return {**outcome,"status":"presentation_required"}
            if isinstance(response,str):response={"status":"recognized","text":response,"confidence":1.,"source":"text"}
            if not isinstance(response,dict):response={}
            status=response.get("status")
            confidence=response.get("confidence")
            cloud = _cloud_voice_response_valid(response,self.allow_cloud_transcription)
            local_ai = _local_ai_voice_response_valid(response,self.allow_local_ai_transcription)
            audio_model = cloud or local_ai
            if status in ("cancelled","timeout","unavailable","error") or _voice_retry_blocked(response):
                status=status if status in ("cancelled","timeout","unavailable","error") else "unavailable"
                question["status"]=status;self._active=None
                return {**outcome,"status":status}
            cloud_marked=(status=="transcribed" or response.get("source")=="openai_transcription" or
                          response.get("provider_contract") is not None)
            if not audio_model and (cloud_marked or status!="recognized" or not _finite(confidence) or not self.min_speech_confidence<=confidence<=1):
                question["status"]="unheard";self._active=None
                return {**outcome,"status":"unheard"}
            semantics=_parse_question_answer(response.get("text"),question)
            answer,label=semantics["status"],semantics["object_class"]
            outcome.update(question_intent=question["question_intent"],answer_semantics=deepcopy(semantics),
                context_evidence=deepcopy(semantics["context_evidence"]),
                source_identity=deepcopy(question["source_identity"]),
                current_target_presentation=deepcopy(question.get("current_target_presentation")))
            if (question.get("current_target_presentation") or {}).get("answer_scope") == "presented_source_only":
                outcome["answer_scope"] = "presented_source_only"
            question["dialogue_history"].append({"question_text":question["question_text"],
                "answer_text":str(response.get("text") or "")[:160],"answer_status":answer,
                "question_intent":question["question_intent"],"answer_semantics":deepcopy(semantics),
                "context_evidence":deepcopy(semantics["context_evidence"]),
                "answer_source":"openai_transcription" if cloud else response.get("source","local_voice"),
                "transcription":{key:deepcopy(response.get(key)) for key in
                    ("model","request_id","usage","estimated_cost_usd")} if cloud else None})
            question["dialogue_history"]=question["dialogue_history"][-4:]
            if answer=="context_recorded":
                if not self.question_source_current(question_id):
                    question["status"]="revision_conflict";self._active=None
                    return {**outcome,"status":"revision_conflict"}
                question["context_evidence"].extend(deepcopy(semantics["context_evidence"]))
                question["status"]="context_recorded";self._active=None
                return {**outcome,"status":"context_recorded","context_evidence":deepcopy(question["context_evidence"]),
                    "object_class":None,"label_eligible":False,"training_authorization":False}
            if answer=="needs_clarification":
                if question["clarification_count"]>=1:
                    question["status"]="clarification_limit";self._active=None
                    return {**outcome,"status":"clarification_limit"}
                if __package__:from .voice_question_templates import clarification_question
                else:from voice_question_templates import clarification_question
                followup=clarification_question(question["candidate_class"],question["voice_language"],
                    question.get("interaction_context"))
                if followup is None:
                    question["status"]="clarification_unavailable";self._active=None
                    return {**outcome,"status":"clarification_unavailable"}
                question["clarification_count"]=1;question["status"]="pending"
                question["question_text"]=followup
                question["deadline_monotonic"]=min(question["conversation_deadline_monotonic"],
                    self.clock()+self.timeout)
                return {**outcome,"status":"needs_clarification","followup_question_text":followup,
                    "question_text":followup,"clarification_count":1}
            if answer not in ("confirmed","corrected"):
                question["status"]=answer
                if answer!="needs_correction":self._active=None
                return {**outcome,"status":answer}
            context={"kind":VERSION,"question_id":question_id,"record_id":question["record_id"],
                "evidence_source":question.get("evidence_source","ai_result"),
                "source_identity":deepcopy(question["source_identity"]),"question_text":question["question_text"],
                "candidate_class":question["candidate_class"],"answer_text":response["text"],
                "question_intent":question["question_intent"],"answer_semantics":deepcopy(semantics),
                "current_target_presentation":deepcopy(question.get("current_target_presentation")),
                "answer_confidence":None if audio_model else float(confidence),"answer_status":answer,
                "confidence_policy":("offline_whisper_literal_answer_with_speech_presence_v1" if local_ai else
                    "explicit_literal_answer_with_speech_presence_v1" if cloud else "local_asr_threshold_v1"),
                "voice_language":question["voice_language"],
                "initial_question_text":question["initial_question_text"],
                "clarification_count":question["clarification_count"],
                "silence_retry_count":question["silence_retry_count"],
                "unclear_retry_count":question["unclear_retry_count"],
                "invalid_answer_retry_count":question["invalid_answer_retry_count"],
                "dialogue_history":deepcopy(question["dialogue_history"]),
                "interaction_context":deepcopy(question.get("interaction_context") or {}),
                "answer_source":("openai_transcription" if cloud else "local_whisper_transcription" if local_ai else
                    "text" if response.get("source")=="text" else "local_voice"),
                "context":question["context"],"class_only_confirmation":True,
                "bbox_verified":False,"annotation_complete":False,"training_authorization":False}
            if outcome.get("answer_scope") == "presented_source_only":
                context["answer_scope"] = outcome["answer_scope"]
            if cloud:
                context["transcription"]={key:deepcopy(response.get(key)) for key in
                    ("provider_contract","model","request_id","languages","usage","estimated_cost_usd")}
            try:
                record=self.memory.correct(question["record_id"],label,reviewer="user_voice",
                    human_verified=False,bbox_verified=False,expected_revision=question["record_revision"],
                    expected_record_fingerprint=question["record_fingerprint"],confirmation_context=context)
            except (KeyError,ValueError):
                question["status"]="revision_conflict";self._active=None
                return {**outcome,"status":"revision_conflict"}
            except Exception:
                question["status"]="storage_unavailable";self._active=None
                # A post-commit read can fail as well as the write itself.
                # Do not claim a known storage outcome on an unavailable DB.
                return {**outcome,"status":"storage_unavailable","applied":None}
            question["status"]="answered";self._active=None
            return {**outcome,"status":answer,"applied":True,"object_class":record["object_class"],
                "verification_status":record["verification_status"],"record_revision":record["revision"]}


# User strings are NEVER interpolated into PowerShell code or command arguments.
# Only the static program below is executable; question text arrives as stdin JSON.
SAPI_SCRIPT = r'''
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false)
$synth = $null
$player = $null
$audioStream = $null
$recognizer = $null
$recognizing = $false
$result = @{status='unavailable';text='';confidence=0}
$stage = 'startup'
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$diagnostics = @{tts_ms=0;asr_ms=0;dictation_available=$false;playback_completed=$false;listening_started=$false;speech_detected=$false}
try {
    $request = [Console]::In.ReadToEnd() | ConvertFrom-Json
    Add-Type -AssemblyName System.Speech
    $culture = [System.Globalization.CultureInfo]::GetCultureInfo([string]$request.language)
    # Prepare the engine, grammars and input before speaking. The recognizer
    # does not start processing microphone input until the prompt finishes.
    $asrPreloadStarted = $timer.Elapsed.TotalMilliseconds
    $stage = 'asr_init'
    $recognizer = New-Object System.Speech.Recognition.SpeechRecognitionEngine($culture)
    $stage = 'grammar_commands'
    $choices = New-Object System.Speech.Recognition.Choices
    $choices.Add([string[]]$request.command_phrases)
    $builder = New-Object System.Speech.Recognition.GrammarBuilder
    $builder.Culture = $culture
    $builder.Append($choices)
    $commands = New-Object System.Speech.Recognition.Grammar($builder)
    $commands.Name = 'focusbuddy_commands'
    $commands.Priority = 1
    $recognizer.LoadGrammar($commands)
    if ($request.disable_dictation -ne $true) {
        $stage = 'grammar_dictation'
        try {
            $dictation = New-Object System.Speech.Recognition.DictationGrammar
            $dictation.Name = 'focusbuddy_dictation'
            $recognizer.LoadGrammar($dictation)
            $diagnostics.dictation_available = $true
        } catch {
            # The bounded command grammar still works without local dictation.
            $diagnostics.dictation_available = $false
        }
    }
    $stage = 'audio_input'
    $recognizer.SetInputToDefaultAudioDevice()
    $recognizer.InitialSilenceTimeout = [TimeSpan]::FromSeconds(6.)
    $recognizer.EndSilenceTimeout = [TimeSpan]::FromSeconds(1.5)
    $recognizer.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromSeconds(2.4)
    $recognizer.BabbleTimeout = [TimeSpan]::FromSeconds([double]$request.timeout_seconds)
    Register-ObjectEvent -InputObject $recognizer -EventName SpeechDetected -SourceIdentifier 'focusbuddy.speech-detected' | Out-Null
    Register-ObjectEvent -InputObject $recognizer -EventName RecognizeCompleted -SourceIdentifier 'focusbuddy.recognize-completed' | Out-Null
    $diagnostics.asr_preload_ms = $timer.Elapsed.TotalMilliseconds - $asrPreloadStarted
    if ($timer.Elapsed.TotalSeconds -ge $request.timeout_seconds) {
        $diagnostics.reason = 'preparation_deadline'
        throw [System.TimeoutException]::new('Local turn deadline reached')
    }
    $stage = 'tts_init'
    $ttsStarted = $timer.Elapsed.TotalMilliseconds
    $speechCompleted = $false
    if ($request.audio_base64) {
        $bytes = [Convert]::FromBase64String([string]$request.audio_base64)
        $audioStream = [System.IO.MemoryStream]::new($bytes)
        $player = [System.Media.SoundPlayer]::new($audioStream)
        $player.Load()
        $stage = 'tts_wait'
        $player.PlaySync()
        $speechCompleted = $true
    } else {
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voice = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $culture.Name } | Select-Object -First 1
        if ($null -eq $voice) { throw 'No matching local voice' }
        $synth.SelectVoice($voice.VoiceInfo.Name)
        $stage = 'tts_wait'
        $prompt = $synth.SpeakAsync([string]$request.question)
        while (-not $prompt.IsCompleted -and $timer.Elapsed.TotalSeconds -lt $request.timeout_seconds) {
            Start-Sleep -Milliseconds 40
        }
        $speechCompleted = $prompt.IsCompleted
    }
    $diagnostics.tts_ms = $timer.Elapsed.TotalMilliseconds - $ttsStarted
    if ($speechCompleted) {
        $diagnostics.playback_completed = $true
        $diagnostics.playback_completed_at_ms = $timer.Elapsed.TotalMilliseconds
    }
    if (-not $speechCompleted) {
        $result.status = 'timeout'
        $diagnostics.reason = 'playback_timeout'
    } elseif ($timer.Elapsed.TotalSeconds -ge $request.timeout_seconds) {
        $result.status = 'timeout'
        $diagnostics.reason = 'listening_deadline_before_start'
    } else {
        $stage = 'recognize'
        $recognizer.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Single)
        $recognizing = $true
        $asrStarted = $timer.Elapsed.TotalMilliseconds
        $diagnostics.listening_started = $true
        $diagnostics.listening_started_at_ms = $asrStarted
        $diagnostics.listen_ready_delay_ms = $asrStarted - $diagnostics.playback_completed_at_ms
        $completed = $null
        do {
            $detected = Get-Event -SourceIdentifier 'focusbuddy.speech-detected' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $detected -and -not $diagnostics.speech_detected) {
                $diagnostics.speech_detected = $true
                $diagnostics.speech_detected_at_ms = $timer.Elapsed.TotalMilliseconds
            }
            $completed = Get-Event -SourceIdentifier 'focusbuddy.recognize-completed' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($null -ne $completed) { break }
            if ($timer.Elapsed.TotalSeconds -ge $request.timeout_seconds) { break }
            Start-Sleep -Milliseconds 30
        } while ($true)
        $diagnostics.asr_ms = $timer.Elapsed.TotalMilliseconds - $asrStarted
        if ($null -eq $completed) {
            $result.status = 'timeout'
            $diagnostics.reason = if ($diagnostics.speech_detected) { 'utterance_deadline' } else { 'listening_turn_deadline' }
        } else {
            $recognizing = $false
            $completion = $completed.SourceEventArgs
            if ($null -ne $completion.Error) { throw $completion.Error }
            if ($completion.Cancelled) {
                $diagnostics.reason = 'recognition_cancelled'
            } elseif ($completion.InitialSilenceTimeout) {
                $result.status = 'timeout'
                $diagnostics.reason = 'initial_silence_timeout'
            } elseif ($completion.BabbleTimeout) {
                $result.status = 'timeout'
                $diagnostics.reason = 'babble_timeout'
            } elseif ($completion.InputStreamEnded) {
                $diagnostics.reason = 'input_stream_ended'
            } elseif ($null -eq $completion.Result) {
                $result.status = 'timeout'
                $diagnostics.reason = 'no_recognition_result'
            } else {
                $heard = $completion.Result
                $diagnostics.speech_detected = $true
                $result = @{status='recognized';text=[string]$heard.Text;confidence=[double]$heard.Confidence}
                $diagnostics.recognized_grammar = if ($heard.Grammar.Name -eq 'focusbuddy_commands') { 'commands' } else { 'dictation' }
                $stage = 'complete'
            }
        }
    }
} catch {
    $result = @{status='unavailable';text='';confidence=0}
    if (-not $diagnostics.reason) { $diagnostics.reason = 'sapi_runtime_error' }
    if ($diagnostics.reason -eq 'preparation_deadline') { $result.status = 'timeout' }
    $failure = $_.Exception
    while ($null -ne $failure.InnerException) { $failure = $failure.InnerException }
    $diagnostics.error_type = $failure.GetType().FullName
} finally {
    if ($null -ne $recognizer) {
        if ($recognizing) {
            try { $recognizer.RecognizeAsyncCancel() } catch { }
        }
        Unregister-Event -SourceIdentifier 'focusbuddy.speech-detected' -ErrorAction SilentlyContinue
        Unregister-Event -SourceIdentifier 'focusbuddy.recognize-completed' -ErrorAction SilentlyContinue
        $recognizer.Dispose()
    }
    if ($null -ne $player) { $player.Stop(); $player.Dispose() }
    if ($null -ne $audioStream) { $audioStream.Dispose() }
    if ($null -ne $synth) { $synth.SpeakAsyncCancelAll(); $synth.Dispose() }
}
$diagnostics.stage = $stage
$diagnostics.elapsed_ms = $timer.Elapsed.TotalMilliseconds
$result.diagnostics = $diagnostics
[Console]::Out.Write(($result | ConvertTo-Json -Compress))
'''


class SapiLocalVoice:
    def __init__(self,*,enable_local_voice=False,runner=subprocess.run,language="en-US",wav_resolver=None,
                 question_preparer=None,question_ready=None,question_poller=None):
        if language not in VOICE_LANGUAGES:raise ValueError("Unsupported local speech language")
        self.language=language
        self.enabled=enable_local_voice is True;self.runner=runner
        self.wav_resolver=wav_resolver
        self.question_preparer=question_preparer
        self.question_ready=question_ready or wav_resolver
        self.question_poller=question_poller
        self.supports_question_preparation=callable(self.question_ready)

    def prepare_question_audio(self,question,*,max_duration_seconds=7.5):
        if not self.enabled or not callable(self.question_preparer):return None
        return self.question_preparer(question,language=self.language,max_duration_seconds=max_duration_seconds)

    def question_audio_ready(self,question,*,max_duration_seconds=7.5):
        if not self.enabled:return {"status":"unavailable","reason":"voice_not_enabled"}
        return (self.question_ready(question,language=self.language,enable=True,
            max_duration_seconds=max_duration_seconds) if self.question_ready else {"status":"ready"})

    def question_audio_status(self,identifier):
        return self.question_poller(identifier) if callable(self.question_poller) else None

    def cancel_question_audio(self,identifier):
        selected=getattr(self,"selected_speaker",None)
        cancel=getattr(selected,"cancel",None)
        if callable(cancel) and getattr(self,"owns_selected_speaker",False) is True:cancel(identifier)

    def ask(self,question,*,timeout_seconds=15.,language=None,answer_choices=None):
        language=self.language if language is None else language
        if language not in VOICE_LANGUAGES:raise ValueError("Unsupported local speech language")
        if not self.enabled:raise PermissionError("Local microphone/speech requires explicit opt-in")
        if os.name!="nt":return {"status":"unavailable","text":"","confidence":0.}
        if (not isinstance(question,str) or not 1<=len(question)<=240 or
                not _finite(timeout_seconds) or not 0<timeout_seconds<=20):
            raise ValueError("A bounded local question and timeout are required")
        # Leave a small startup/disposal margin inside the caller's
        # complete local-process bound; never extend the turn on silence.
        request={"question":question,"timeout_seconds":max(.01,float(timeout_seconds)-.5),
            "language":language,"command_phrases":list(LOCAL_COMMAND_PHRASES_BY_LANGUAGE[language])}
        selected=None
        if answer_choices is not None:
            selected,phrases=_answer_choice_grammar(answer_choices,language)
            request.update(command_phrases=list(phrases),disable_dictation=True)
        if self.wav_resolver is not None:
            try:
                resolved=self.wav_resolver(question,language=language,enable=True,
                    max_duration_seconds=min(8.,float(timeout_seconds)-.5))
                if resolved.get("status")!="ready":
                    return {"status":"unavailable","confidence":0.,"text":"",
                        "reason":resolved.get("reason","voice_cache_unavailable")}
                if not resolved.get("use_system_voice"):
                    if __package__:from .voice_audio_capture import validate_question_wav
                    else:from voice_audio_capture import validate_question_wav
                    validate_question_wav(resolved["wav_bytes"],max_seconds=min(8.,float(timeout_seconds)-.5))
                    request["audio_base64"]=base64.b64encode(resolved["wav_bytes"]).decode("ascii")
            except (OSError,ValueError,TypeError,KeyError,EOFError,wave.Error):
                return {"status":"unavailable","confidence":0.,"text":"","reason":"voice_cache_unavailable"}
        payload=json.dumps(request,ensure_ascii=True)
        try:
            completed=self.runner(["powershell.exe","-NoProfile","-NonInteractive","-Command",SAPI_SCRIPT],
                input=payload,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                timeout=float(timeout_seconds),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            if completed.returncode!=0 or len(completed.stdout)>4096:raise ValueError("Local speech unavailable")
            value=json.loads(completed.stdout)
            if not isinstance(value,dict):raise ValueError("Invalid local speech result")
            result={"status":value.get("status","unavailable"),"text":str(value.get("text",""))[:160],
                "confidence":value.get("confidence",0.)}
            result["voice_profile"]=(resolved.get("profile_id","c-bright") if self.wav_resolver is not None else "system")
            result["voice_audio_source"]=(resolved.get("voice_audio_source") or resolved.get("audio_source") or "cached_wav"
                if "audio_base64" in request else "system_sapi")
            diagnostics=value.get("diagnostics")
            if isinstance(diagnostics,dict):
                safe={key:float(diagnostics[key]) for key in ("tts_ms","asr_ms","elapsed_ms","asr_preload_ms","listen_ready_delay_ms",
                    "playback_completed_at_ms","listening_started_at_ms","speech_detected_at_ms")
                    if _finite(diagnostics.get(key)) and 0<=diagnostics[key]<=60000}
                if diagnostics.get("stage") in SPEECH_DIAGNOSTIC_STAGES:safe["stage"]=diagnostics["stage"]
                reason=diagnostics.get("reason")
                if isinstance(reason,str) and reason in SAPI_OUTCOMES:safe["reason"]=reason
                if diagnostics.get("recognized_grammar") in ("commands","dictation"):
                    safe["recognized_grammar"]=diagnostics["recognized_grammar"]
                for key in ("dictation_available","playback_completed","listening_started","speech_detected"):
                    if type(diagnostics.get(key))is bool:safe[key]=diagnostics[key]
                error_type=diagnostics.get("error_type")
                if isinstance(error_type,str) and len(error_type)<=160 and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.`+]*",error_type):
                    safe["error_type"]=error_type
                result["diagnostics"]=safe
            if selected is not None:
                result.update(recognition_mode="constrained_choice_local",constrained_answer_choices=list(selected))
                result.setdefault("diagnostics",{}).update(constrained_vocabulary=True,dictation_disabled=True,
                    answer_choice_count=len(selected))
                heard=re.sub(r"\s+"," ",result["text"].strip().rstrip(".!?")).casefold()
                if result["status"]=="recognized"and(
                        result["diagnostics"].get("recognized_grammar")!="commands"or heard not in phrases):
                    result.update(status="unheard",text="",confidence=0.,reason="outside_constrained_answer_vocabulary")
            return result
        except subprocess.TimeoutExpired:
            return {"status":"timeout","text":"","confidence":0.,"diagnostics":{"reason":"sapi_process_timeout"}}
        except (OSError,ValueError,TypeError):
            return {"status":"unavailable","text":"","confidence":0.,"diagnostics":{"reason":"sapi_process_unavailable"}}


def _cloud_voice_response_valid(response,allow_cloud):
    return bool(allow_cloud and isinstance(response,dict) and response.get("status")=="transcribed" and
        response.get("source")=="openai_transcription" and
        response.get("provider_contract")=="bounded_openai_audio_v1" and
        response.get("confidence") is None and response.get("speech_detected") is True and
        isinstance(response.get("languages"),list) and 1<=len(response["languages"])<=2 and
        all(isinstance(item,dict) and item.get("code") in ("zh","en") for item in response["languages"]))


def _local_ai_voice_response_valid(response, allowed):
    return bool(allowed and response.get("status") == "local_ai_transcribed" and
        response.get("provider_contract") == "bounded_local_whisper_v1" and
        response.get("source") == "local_whisper_transcription" and response.get("speech_detected") is True and
        response.get("confidence") is None and response.get("network_request_attempted") is False)


def _voice_retry_blocked(response):
    if not isinstance(response,dict):return True
    if response.get("status") in ("cancelled","error","unavailable","disabled","denied","refused"):return True
    if response.get("error_code") or response.get("capture_status")=="capture_error":return True
    reason=str(response.get("reason") or "").casefold()
    return any(marker in reason for marker in ("budget","quota","permission","unauthor","not_enabled","denied","failed","capture_error"))


def _missing_voice_answer(response):
    if _voice_retry_blocked(response):return False
    if not isinstance(response,dict):return False
    diagnostics=response.get("diagnostics")
    diagnostics=diagnostics if isinstance(diagnostics,dict) else {}
    return (response.get("status")=="unheard" and response.get("capture_status")=="no_speech" or
        response.get("status")=="timeout" and diagnostics.get("stage")=="recognize" and
        diagnostics.get("reason") in (None, "initial_silence_timeout") and diagnostics.get("speech_detected") is not True)


def _unclear_voice_answer(controller,question,response):
    if _voice_retry_blocked(response) or not isinstance(question,dict):return False
    status=response.get("status")
    if status=="unheard" and response.get("capture_status") in ("too_short","audio_too_short","clipped",
            "incomplete_utterance", "unreliable_transcript"):
        return True
    diagnostics = response.get("diagnostics") or {}
    if (status in ("timeout", "unheard") and isinstance(diagnostics, dict) and diagnostics.get("speech_detected") is True and
            diagnostics.get("reason") in ("utterance_deadline", "babble_timeout", "no_recognition_result")):
        return True
    cloud=_cloud_voice_response_valid(response,controller.allow_cloud_transcription)
    local_ai=_local_ai_voice_response_valid(response, getattr(controller, "allow_local_ai_transcription", False))
    cloud_marked=(status=="transcribed" or response.get("source")=="openai_transcription" or response.get("provider_contract") is not None)
    intent=_parse_question_answer(response.get("text"),question)["status"]
    if intent in ("cancelled","needs_correction"):return False
    if intent=="unheard" and isinstance(response.get("text"),str):
        # A compound denial/refusal is not a failed attempt at saying yes.
        # This only suppresses retry; it never extracts or adopts a label.
        # Recognized explicit corrections bypass this guard unchanged.
        text=unicodedata.normalize("NFKC",response["text"]).casefold().replace("’","'")
        if (re.search(r"\b(?:no|not|never|skip|cancel|stop|unsure|uncertain|maybe|perhaps|probably|possibly|refuse|decline)\b|\b(?:don't|cannot|can't)\b",text)
                or re.search(r"不是|不对|不要|不想|不愿|不知道|不清楚|不确定|看不清|别问|别再|停止|停下|跳过|取消|算了|可能|也许|好像|^\s*不(?:[，,。.!！\s]|$)",text)):
            return False
    if cloud or local_ai:
        return intent=="unheard"
    if cloud_marked or status!="recognized":return False
    confidence=response.get("confidence")
    if not _finite(confidence) or not 0<=confidence<=1:return False
    if confidence<controller.min_speech_confidence:return True
    return intent=="unheard"


def prepare_question_audio(recognizer,text,*,timeout_seconds=180.,context_current=None,stop_event=None):
    """Prepare outside an ASR turn; READY checks never start synthesis.

    Initial callers invoke this before creating the controller's timed question.
    Follow-ups pass only their already remaining conversation time. No audio,
    microphone or API request is started by this bounded preparation loop.
    """
    if getattr(recognizer,"supports_question_preparation",False) is not True:
        return {"status":"ready"}
    if not _finite(timeout_seconds) or not 0<timeout_seconds<=180:
        return {"status":"unavailable","reason":"voice_preparation_timeout","text_available":True}
    deadline=time.monotonic()+float(timeout_seconds)
    request_id=None
    def unavailable(reason,*,status="unavailable"):
        cancel=getattr(recognizer,"cancel_question_audio",None)
        if request_id is not None and callable(cancel):
            try:cancel(request_id)
            except Exception:pass
        return {"status":status,"reason":reason,"text_available":True}
    while True:
        if stop_event is not None and stop_event.is_set():
            return unavailable("voice_preparation_cancelled",status="cancelled")
        if context_current is not None:
            try:current=context_current() is True
            except Exception:current=False
            if not current:return unavailable("context_unavailable")
        try:
            ready=recognizer.question_audio_ready(text,max_duration_seconds=7.5)
            if isinstance(ready,dict) and ready.get("status")=="ready":return {"status":"ready"}
            if request_id is None:
                request_id=recognizer.prepare_question_audio(text,max_duration_seconds=7.5)
                if not request_id:
                    return unavailable((ready or {}).get("reason","voice_preparation_unavailable"))
            progress=recognizer.question_audio_status(request_id)
            state=(progress.get("state",progress.get("status")) if isinstance(progress,dict)
                else getattr(progress,"state",None))
            if state in ("failed","cancelled"):
                error=(progress.get("error",progress.get("reason")) if isinstance(progress,dict)
                    else getattr(progress,"error",None))
                return unavailable(error or "voice_preparation_failed")
        except Exception:
            return unavailable("voice_preparation_unavailable")
        remaining=deadline-time.monotonic()
        if remaining<=0:
            return unavailable("voice_preparation_timeout")
        if stop_event is not None:stop_event.wait(min(.05,remaining))
        else:time.sleep(min(.05,remaining))


def _post_ask_context_loss_audit(controller,question,answer):
    """Audit a REAL returned local turn; never accepts a label or saves text.

    Called only after recognizer.ask, not after UI ACK or speech preparation.
    This cannot authorize live reuse, model/label writes or training.
    """
    if (not isinstance(question,dict)or question.get("evidence_source")!="local_detection"or
            question.get("live_context_verified")is not True or not isinstance(answer,dict)or
            answer.get("provider_contract")is not None or answer.get("source")=="openai_transcription"or
            answer.get("status")=="transcribed"):return {}
    status=answer.get("status")
    bounded=status if status in("recognized","timeout","unavailable","error","cancelled","unheard")else "unknown"
    confidence=answer.get("confidence")
    audit={"post_ask_asr_outcome":{"status":bounded,"confidence":confidence if _finite(confidence)and 0<=confidence<=1 else None,
        "recognized_text_present":isinstance(answer.get("text"),str)and bool(answer["text"].strip()),
        "actual_local_ask_returned":True,"transcript_saved":False,"audio_saved":False,
        "label_accepted":False,"training_eligible":False}}
    if (status!="recognized"or not _finite(confidence)or not controller.min_speech_confidence<=confidence<=1 or
            answer.get("source")=="text"or _voice_retry_blocked(answer)):return audit
    identifier=question.get("question_id");current=controller.get_question(identifier)
    if (not current or any(current.get(k)!=question.get(k)for k in
            ("record_id","record_revision","record_fingerprint","source_identity",
             "current_target_presentation","interaction_context"))or
            controller.clock()>question["deadline_monotonic"]or not controller.question_source_current(identifier)):return audit
    receipt=question.get("current_target_presentation")or{};context=question.get("interaction_context")or{}
    try:
        presented=_source({**receipt["current_identity"],"target_bbox_xyxy":receipt["bbox_xyxy"]})
        valid=(receipt.get("presentation_kind")=="live_current_target"and
            (receipt.get("target_id"),receipt.get("target_generation"))==(context["target_id"],context["target_generation"])and
            context.get("trusted")is True and context.get("eligible")is True and context.get("current_target_reliable")is True and
            _source_matches(context.get("subject_source")or{},question["source_identity"],require_box=True)and
            presented["session_id"]==question["source_identity"]["session_id"]and
            presented["frame_id"]>=max(question["source_identity"]["frame_id"],context["current_identity"]["frame_id"]))
    except(KeyError,TypeError,ValueError):valid=False
    if not valid:return audit
    semantics=_parse_question_answer(answer.get("text"),question);label=semantics.get("object_class")
    if semantics.get("status")not in("confirmed","corrected")or not label:return audit
    if __package__:
        from .spoken_source_review import presentation_sha256
    else:
        from spoken_source_review import presentation_sha256
    audit["source_answer_candidate"]={"contract":"post_ask_source_answer_audit_v1","scope":"original_source_class_candidate_only",
        "question_id":identifier,"record_id":question["record_id"],"record_revision":question["record_revision"],
        "record_fingerprint":question["record_fingerprint"],"source_identity":deepcopy(question["source_identity"]),
        "current_target_presentation":deepcopy(receipt),
        "presentation_sha256":presentation_sha256(receipt),
        "object_class_candidate":label,"verification_status":"UNACCEPTED_AUDIT_ONLY","label_source":"User",
        "accepted":False,"applied":False,"live_reuse_authorized":False,"training_eligible":False,
        "training_authorization":False,"training_sample_saved":False,"is_ground_truth":False}
    return audit


def conduct_voice_dialogue(controller,question_id,recognizer,*,timeout_seconds,
                           context_current=None,stop_event=None):
    """One answer, one clarification and one shared invalid-answer reminder.

    The same source/revision stays bound to both turns. No silent retry on bad
    audio, negative answers or API failure. Silence uses the capture's start
    wait; unclear speech gets an immediate short re-ask on the same target.
    Each ask retains its consent and budget; clarification requires e.g. 'which one?'.
    """
    for _ in range(3):
        question=controller.get_question(question_id)
        if stop_event is not None and stop_event.is_set():return controller.cancel(question_id)
        if not question or question["status"] not in ("pending","needs_correction"):
            return {"question_id":question_id,"status":(question or {}).get("status","unknown_question"),"applied":False}
        if context_current is not None and context_current(question) is not True:
            return {**controller.cancel(question_id),"status":"context_unavailable"}
        remaining=question["deadline_monotonic"]-controller.clock()-.1
        if remaining>0:
            prepared=prepare_question_audio(recognizer,question["question_text"],
                timeout_seconds=min(180.,remaining),stop_event=stop_event,
                context_current=(lambda:context_current(controller.get_question(question_id))) if context_current else None)
            if prepared.get("status")!="ready":
                return {**controller.cancel(question_id),**prepared,"status":"voice_unavailable",
                    "question_id":question_id,"applied":False}
            # Synthesis consumed only preparation time. Re-read remaining turn
            # budget and current source immediately before any mic may open.
            question=controller.get_question(question_id)
            if not question or question.get("status")not in("pending","needs_correction"):
                return {"question_id":question_id,"status":"cancelled","applied":False}
            if context_current is not None and context_current(question) is not True:
                return {**controller.cancel(question_id),"status":"context_unavailable"}
            if not controller.question_source_current(question_id):
                return {**controller.cancel(question_id),"status":"context_unavailable"}
            remaining=question["deadline_monotonic"]-controller.clock()-.1
        asked_question=None
        if remaining<=0:answer={"status":"timeout"}
        else:
            question_at_ask=deepcopy(question)
            try:
                answer=recognizer.ask(question["question_text"],timeout_seconds=min(timeout_seconds,remaining))
                asked_question=question_at_ask
            except Exception:answer={"status":"unavailable"}
        if stop_event is not None and stop_event.is_set():return controller.cancel(question_id)
        if context_current is not None and context_current(question) is not True:
            audit=_post_ask_context_loss_audit(controller,asked_question,answer)
            return {**controller.cancel(question_id),"status":"context_unavailable",**audit}
        if not controller.question_source_current(question_id):
            audit=_post_ask_context_loss_audit(controller,asked_question,answer)
            return {**controller.cancel(question_id),"status":"context_unavailable",**audit}
        if _missing_voice_answer(answer):result=controller.prepare_silence_retry(question_id)
        elif _unclear_voice_answer(controller,controller.get_question(question_id),answer):
            result=controller.prepare_unclear_retry(question_id,answer)
        else:result=controller.apply_response(question_id,answer)
        if result.get("status") not in ("needs_clarification","needs_repeat"):return result
    return result


class VoiceFeedbackWorker:
    """Bounded nonblocking submission; one local question/recognizer at a time."""
    def __init__(self,controller,*,enable_local_voice=False,recognizer=None,max_pending=4,
                 timeout_seconds=15.,context_validator=None,presentation_timeout_seconds=3.,voice_language="en-US",
                 allow_cloud_transcription=False,speech_preparation_timeout_seconds=180.):
        self.allow_cloud_transcription=allow_cloud_transcription is True
        maximum_timeout = 45 if self.allow_cloud_transcription else (
            LOCAL_AI_TURN_SECONDS if controller.allow_local_ai_transcription else
            ANCHORED_LOCAL_TURN_SECONDS if controller.anchored_local_turn else 15)
        if self.allow_cloud_transcription and (not controller.allow_cloud_transcription or recognizer is None):
            raise ValueError("Cloud worker requires an opted-in controller and explicit cloud recognizer")
        if type(max_pending)is not int or not 1<=max_pending<=32 or not _finite(timeout_seconds) or not 0<timeout_seconds<=maximum_timeout:
            raise ValueError("Invalid bounded voice-worker settings")
        self.controller=controller;self.enabled=enable_local_voice is True
        if voice_language not in VOICE_LANGUAGES or voice_language!=controller.voice_language:
            raise ValueError("Worker voice_language must match the question controller")
        self.voice_language=voice_language
        if recognizer is None:
            if __package__:from .voice_profiles import configured_local_recognizer
            else:from voice_profiles import configured_local_recognizer
            recognizer=configured_local_recognizer(enable=self.enabled,language=voice_language)
        self.recognizer=recognizer
        if not _finite(speech_preparation_timeout_seconds) or not 0<speech_preparation_timeout_seconds<=180:
            raise ValueError("Invalid bounded speech preparation timeout")
        self.speech_preparation_timeout=float(speech_preparation_timeout_seconds)
        if context_validator is not None and not callable(context_validator):
            raise ValueError("context_validator must be callable")
        if not _finite(presentation_timeout_seconds) or not 0<presentation_timeout_seconds<=3:
            raise ValueError("Presentation acknowledgement must have a bounded timeout")
        self.context_validator=context_validator
        self.presentation_timeout=presentation_timeout_seconds
        self.timeout=timeout_seconds;self._queue=queue.Queue(max_pending);self._lock=threading.RLock()
        self._pending=set();self._results=deque(maxlen=128);self._thread=None;self._closed=False
        self._active=None;self._stop=threading.Event()
        self._awaiting_ack=None;self._presentation_event=None
        self._preparing_preview=None
        self._external_audio_lease=None
        self._last_offer={"status":"NOT_ATTEMPTED","reason":None}
        self._last_worker_result_status=None

    def acquire_audio_lease(self):
        """Reserve the idle recognizer for a separate explicit review question.

        Never interrupts a queued/presented object question. The owner must
        release the opaque token; offers remain nonblocking while reserved.
        """
        with self._lock:
            if self._closed or self._pending or self._external_audio_lease is not None:
                return None
            self._external_audio_lease=uuid4().hex
            return self._external_audio_lease

    def release_audio_lease(self,token):
        with self._lock:
            if token is None or token!=self._external_audio_lease:return False
            self._external_audio_lease=None
            return True

    def pending_status(self):
        """RAM-only lifecycle information; does not read memory or open audio."""
        with self._lock:
            return {"pending_questions":len(self._pending),
                "unpolled_results":len(self._results),
                "external_audio_reserved":self._external_audio_lease is not None,
                "closed":self._closed,"worker_running":bool(self._thread and self._thread.is_alive()),
                "last_offer":deepcopy(self._last_offer),"last_worker_result_status":self._last_worker_result_status}

    def _offer_rejected(self,reason,**metadata):
        with self._lock:self._last_offer={"status":"REJECTED","reason":reason,**metadata}
        return False

    def submit(self,question_id):
        with self._lock:
            if not self.enabled or self._closed or self._external_audio_lease is not None or question_id in self._pending:return False
            question=self.controller.get_question(question_id)
            if not question or question["status"]not in("pending","needs_correction"):return False
            # Local fallback questions must use offer_record -> current-target
            # acknowledgement -> live context revalidation, never this legacy
            # direct question queue intended for an explicit source review.
            if question.get("evidence_source")=="local_detection":return False
            return self._enqueue(question_id,{"kind":"question","question_id":question_id})

    def offer_record(self,record_id,*,review_context_verified=False,reviewed_source_identity=None,current_target=None,
                     interaction_context=None,live_context_verified=False):
        """Automatically queue metadata only; preparation/DB reads occur here
        on the worker. The caller must display the exact frozen source/box or
        supply an exact reliable current target. A live context validator is
        mandatory for automatic offers and runs before AND after speech.
        """
        if (self.context_validator is None or not isinstance(record_id,str) or
                not (review_context_verified is True and isinstance(reviewed_source_identity,dict) or
                     live_context_verified is True and isinstance(interaction_context,dict) or
                     isinstance(current_target,dict) and current_target.get("reliable") is True)):
            return self._offer_rejected("missing_source_or_context_contract")
        options={"review_context_verified":review_context_verified is True,
            "reviewed_source_identity":deepcopy(reviewed_source_identity),"current_target":deepcopy(current_target),
            "interaction_context":deepcopy(interaction_context),"live_context_verified":live_context_verified is True}
        try:
            encoded=json.dumps(options,sort_keys=True,allow_nan=False)
            if len(encoded)>2048:return self._offer_rejected("metadata_size_limit",encoded_chars=len(encoded))
        except (ValueError,TypeError):return self._offer_rejected("invalid_metadata")
        key="record:"+record_id+":"+hashlib.sha256(encoded.encode()).hexdigest()
        with self._lock:
            if not self.enabled:return self._offer_rejected("disabled")
            if self._closed:return self._offer_rejected("closed")
            if self._external_audio_lease is not None:return self._offer_rejected("external_audio_reserved")
            if key in self._pending:return self._offer_rejected("already_pending")
            accepted=self._enqueue(key,{"kind":"record","record_id":record_id,"options":options})
            self._last_offer={"status":"QUEUED" if accepted else "REJECTED",
                "reason":None if accepted else "queue_full","encoded_chars":len(encoded)}
            return accepted

    def _enqueue(self,key,job):
        try:self._queue.put_nowait({**job,"pending_key":key})
        except queue.Full:return False
        self._pending.add(key)
        if self._thread is None:
            self._thread=threading.Thread(target=self._run,name="FocusBuddyLocalVoice",daemon=True)
            self._thread.start()
        return True

    def _context_current(self,question):
        if self.context_validator is None:return True
        try:return self.context_validator(deepcopy(question)) is True
        except Exception:return False

    def active_question(self):
        """RAM-only question metadata for a dedicated source-card highlight."""
        with self._lock:
            if self._preparing_preview is not None:return deepcopy(self._preparing_preview)
            identifier=self._active;awaiting=self._awaiting_ack
        question=self.controller.get_question(identifier) if identifier else None
        if question and question["status"] in ("pending","needs_correction"):
            return {**question,"awaiting_presentation_ack":identifier==awaiting}
        return None

    def acknowledge_presented(self,question_id,source_identity,bbox_xyxy):
        """Call only AFTER displaying this exact frozen frame and one box.

        Never opens audio on the UI thread. A different source, region or old
        question cannot release the waiting speech worker.
        """
        with self._lock:
            if self._closed or self._awaiting_ack!=question_id or self._presentation_event is None:return False
            question=self.controller.get_question(question_id)
            if (not question or question["status"] not in ("pending","needs_correction") or
                    question.get("live_context_verified") is True or
                    not _source_matches(source_identity,question["source_identity"]) or
                    bbox_xyxy!=question["source_identity"]["bbox_xyxy"]):return False
            self.controller.source_presented(question_id)
            self._presentation_event.set();return True

    def acknowledge_current_target(self,question_id,current_identity,bbox_xyxy,target_id,target_generation,*,reference_only=False):
        """Acknowledge only a validated target on an actually displayed live frame.

        The original source remains immutable audit evidence. A new display
        frame may advance the same target/generation; it never impersonates
        presentation of that old source or authorizes a different object.
        """
        with self._lock:
            if self._closed or self.context_validator is None or self._awaiting_ack!=question_id or self._presentation_event is None:return False
            question=self.controller.get_question(question_id)
            if not question or question.get("live_context_verified") is not True:return False
            presentation={"current_identity":deepcopy(current_identity),"bbox_xyxy":deepcopy(bbox_xyxy),
                "target_id":target_id,"target_generation":target_generation,"presentation_kind":"live_current_target"}
            if reference_only:
                if (question.get("interaction_context") or {}).get("anchored_question_feedback") is not True:
                    return False
                presentation["answer_scope"] = "presented_source_only"
            checked={**question,"current_target_presentation":presentation,"live_ack_in_progress":True}
            if not self._context_current(checked):return False
            if not self.controller.current_target_presented(question_id,presentation):return False
            self._presentation_event.set();return True

    def _prepare_record(self,job):
        """No controller TTL or microphone runs during initial synthesis."""
        options = job["options"]
        preview = self.controller.preview_question(job["record_id"], **options)
        anchor = (preview.get("interaction_context") or {}).get("anchored_question_feedback") is True
        if (anchor and preview["question_intent"] in ("identity_confirmation", "object_identity") and
                getattr(self.recognizer, "supports_question_preparation", False) is True):
            preview, options = self._prefer_ready_anchor_prompt(job["record_id"], preview, options)
        with self._lock:self._preparing_preview=preview
        try:
            if anchor:
                # A brief detection can be shown and acknowledged immediately.
                # The dialogue worker prepares speech only after that display;
                # it can then refer to the acknowledged original during a gap.
                if self._stop.is_set() or not self._context_current(preview):
                    return None,{"record_id":job["record_id"],"status":"context_unavailable","applied":False}
                question=self.controller.prepare_question(job["record_id"],**options)
                with self._lock:self._active=question["question_id"]
                return question,None
            audio=prepare_question_audio(self.recognizer,preview["question_text"],
                timeout_seconds=self.speech_preparation_timeout,stop_event=self._stop,
                context_current=lambda:self._context_current(preview))
            if audio.get("status")!="ready":
                return None,{**audio,"record_id":job["record_id"],"status":"voice_unavailable","applied":False}
            # The source, pseudo-label revision and current interaction may
            # change while a background model is preparing the question.
            current=self.controller.preview_question(job["record_id"],**job["options"])
            if (self._stop.is_set() or not self._context_current(current) or
                    any(current.get(key)!=preview.get(key) for key in
                        ("record_revision","record_fingerprint","source_identity","question_text","question_intent","live_context_verified"))):
                return None,{"record_id":job["record_id"],"status":"context_unavailable","applied":False}
            question=self.controller.prepare_question(job["record_id"],**job["options"])
            with self._lock:self._active=question["question_id"]
            return question,None
        finally:
            with self._lock:self._preparing_preview=None

    def _prefer_ready_anchor_prompt(self, record_id, preview, options):
        """Prefer exact existing audio without opening a stream or requesting synthesis."""
        def cached(text):
            try:
                ready = self.recognizer.question_audio_ready(text, max_duration_seconds=7.5)
            except Exception:
                return False
            return isinstance(ready, dict) and ready.get("status") == "ready"

        if cached(preview["question_text"]):
            return preview, options
        alternatives = ["grounded"] if preview["question_intent"] == "identity_confirmation" else []
        if preview["interaction_context"].get("highlighted_target") is True:
            alternatives.append("yellow_box")
            if (preview["interaction_context"].get("relation") == "near_hand" and
                    preview["interaction_context"].get("interaction_reason") != IMMEDIATE_HAND_QUESTION_REASON):
                alternatives.append("near_hand_retry")
        tried = {preview["question_text"], "What is that?", "那是什么呀？"}
        for alternative in alternatives:
            alternate_options = {**options, "anchored_open_prompt":alternative}
            alternate = self.controller.preview_question(record_id, **alternate_options)
            text = alternate["question_text"]
            if text not in tried and cached(text):
                return alternate, alternate_options
            tried.add(text)
        return preview, options

    def _run(self):
        while not self._stop.is_set():
            try:job=self._queue.get(timeout=.1)
            except queue.Empty:continue
            key=job["pending_key"];identifier=job.get("question_id")
            if job["kind"]=="record":
                try:
                    prepared,preparation_error=self._prepare_record(job)
                    identifier=prepared["question_id"] if prepared else None
                except Exception:
                    preparation_error={"record_id":job["record_id"],"status":"ineligible_or_unavailable","applied":False}
                if preparation_error is not None:
                    with self._lock:
                        self._last_worker_result_status=preparation_error.get("status")
                        self._results.append(preparation_error)
                        self._pending.discard(key)
                    self._queue.task_done();continue
            with self._lock:self._active=identifier
            question=self.controller.get_question(identifier)
            if self._stop.is_set():result=self.controller.cancel(identifier)
            elif not question or question["status"]not in("pending","needs_correction"):
                result={"question_id":identifier,"status":(question or{}).get("status","unknown_question"),"applied":False}
            elif self.controller.clock()>question["deadline_monotonic"]:
                result=self.controller.apply_response(identifier,{"status":"timeout"})
            elif not self._context_current(question):
                result={**self.controller.cancel(identifier),"status":"context_unavailable"}
            else:
                presented=True
                if job["kind"]=="record":
                    event=threading.Event()
                    with self._lock:self._awaiting_ack=identifier;self._presentation_event=event
                    presented=event.wait(min(self.presentation_timeout,max(0.,question["deadline_monotonic"]-self.controller.clock())))
                    with self._lock:self._awaiting_ack=None;self._presentation_event=None
                if not presented:
                    result=self.controller.cancel(identifier)
                else:
                    result=conduct_voice_dialogue(self.controller,identifier,self.recognizer,
                        timeout_seconds=self.timeout,context_current=self._context_current,stop_event=self._stop)
            with self._lock:
                self._last_worker_result_status=result.get("status")
                self._results.append(result);self._pending.discard(key);self._active=None
            self._queue.task_done()

    def poll(self):
        with self._lock:
            results=list(self._results);self._results.clear();return results

    def close(self,timeout=1.):
        if not _finite(timeout) or not 0<=timeout<=15:raise ValueError("Invalid close timeout")
        with self._lock:
            self._closed=True;self._stop.set()
            if self._presentation_event is not None:self._presentation_event.set()
            if self._active:self.controller.cancel(self._active)
            while True:
                try:job=self._queue.get_nowait()
                except queue.Empty:break
                if job.get("question_id"):self.controller.cancel(job["question_id"])
                self._pending.discard(job["pending_key"]);self._queue.task_done()
            thread=self._thread
        if thread is not None:thread.join(timeout)
        selected=getattr(self.recognizer,"selected_speaker",None)
        close=getattr(selected,"close",None)
        if callable(close) and getattr(self.recognizer,"owns_selected_speaker",False) is True:close()
        return {"closed":True,"worker_running":bool(thread and thread.is_alive()),"pending":len(self._pending)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-root",required=True,help="Existing private RecognitionMemory root")
    parser.add_argument("--user-id",default="local")
    parser.add_argument("--record-id",required=True,help="Explicitly select the saved frame/box record being reviewed")
    answers=parser.add_mutually_exclusive_group()
    answers.add_argument("--text-answer",help="Explicit local text answer; never opens a microphone")
    answers.add_argument("--enable-local-voice",action="store_true",help="Opt into TTS and microphone; at most one requested clarification")
    parser.add_argument("--timeout-seconds",type=float,default=None)
    parser.add_argument("--voice-backend",choices=("local","openai"),default="local")
    parser.add_argument("--voice-profile",choices=("system","c-bright","cosyvoice-english","cosyvoice-native"),default=None)
    parser.add_argument("--allow-cloud-audio",action="store_true")
    parser.add_argument("--voice-language",choices=VOICE_LANGUAGES,default="en-US",
        help="Select one installed local TTS/ASR locale; no automatic language switching")
    args=parser.parse_args(argv)
    cloud=args.voice_backend=="openai"
    if cloud!=args.allow_cloud_audio:parser.error("Cloud speech requires --voice-backend openai --allow-cloud-audio")
    args.timeout_seconds=args.timeout_seconds if args.timeout_seconds is not None else (40. if cloud else 15.)
    if not _finite(args.timeout_seconds) or not 0<args.timeout_seconds<=(40 if cloud else 15):
        parser.error("Invalid bounded speech timeout")
    memory=RecognitionMemory(args.memory_root,user_id=args.user_id,write_timeout_seconds=.05)
    recognizer=None
    try:
        controller=VoiceFeedbackController(memory,question_timeout_seconds=45. if cloud else 15.,
            voice_language=args.voice_language,allow_cloud_transcription=cloud)
        preview=controller.preview_question(args.record_id,user_selected_record=True)
        print(json.dumps({"question":preview,"audio_enabled":args.enable_local_voice,
            "note":"Review the selected saved source frame and box; this is not necessarily the current live camera object.",
            "class_aliases":VOICE_CLASS_ALIASES,"images_saved":False,"audio_saved":False,"training_started":False},ensure_ascii=True))
        if args.text_answer is not None:
            question=controller.prepare_question(args.record_id,user_selected_record=True)
            result=controller.apply_response(question["question_id"],args.text_answer)
        elif args.enable_local_voice:
            if cloud:
                if __package__:from .recognition_cloud_voice import CloudVoiceFeedback
                else:from recognition_cloud_voice import CloudVoiceFeedback
                if __package__:from .voice_profiles import configured_cached_speaker
                else:from voice_profiles import configured_cached_speaker
                cached=configured_cached_speaker(enable=True,profile=args.voice_profile,language=args.voice_language)
                recognizer=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,language=args.voice_language,
                    speaker=cached.speak if cached is not None else None,
                    speaker_preflight=cached.resolve if cached is not None else None,
                    question_preparer=getattr(cached,"prepare_question",None),
                    question_ready=cached.resolve if cached is not None else None,
                    question_poller=getattr(cached,"poll",None))
                recognizer.selected_speaker=cached;recognizer.owns_selected_speaker=cached is not None
            else:
                if __package__:from .voice_profiles import configured_local_recognizer
                else:from voice_profiles import configured_local_recognizer
                recognizer=configured_local_recognizer(enable=True,language=args.voice_language,profile=args.voice_profile)
            prepared=prepare_question_audio(recognizer,preview["question_text"],timeout_seconds=180.)
            if prepared.get("status")!="ready":
                print(json.dumps({**prepared,"status":"voice_unavailable","question_text":preview["question_text"]},ensure_ascii=True))
                return 2
            current=controller.preview_question(args.record_id,user_selected_record=True)
            if any(current.get(key)!=preview.get(key) for key in ("record_revision","record_fingerprint","source_identity","question_text")):
                print(json.dumps({"status":"context_unavailable","applied":False}));return 2
            question=controller.prepare_question(args.record_id,user_selected_record=True)
            result=conduct_voice_dialogue(controller,question["question_id"],recognizer,timeout_seconds=args.timeout_seconds)
        else:return 0
        print(json.dumps(result,ensure_ascii=True));return 0 if result.get("applied") else 2
    finally:
        selected=getattr(recognizer,"selected_speaker",None)
        close=getattr(selected,"close",None)
        if callable(close) and getattr(recognizer,"owns_selected_speaker",False) is True:close()
        # RecognitionMemory owns per-operation connections, not a persistent
        # handle. Keep compatibility if a future adapter supplies close().
        if hasattr(memory,"close"):memory.close()


if __name__=="__main__":raise SystemExit(main())
