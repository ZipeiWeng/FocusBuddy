"""Explicit context-only live speech check; never labels memory or trains.

The caller owns current-frame display and the exclusive audio lease. No
recognizer, camera, API, audio file or thread is created on import/construction.
An explicit start runs one bounded local SAPI ask in the existing voice.
"""
from collections import deque
from copy import deepcopy
from datetime import datetime
import math
import re
import threading
import time
from uuid import uuid4

from .recognition_voice_feedback import SapiLocalVoice,SPEECH_DIAGNOSTIC_STAGES,_answer_choice_grammar
from .voice_short_answers import parse_short_answer


SOURCE_FIELDS=("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")
QUESTION="What is that?"
DEMO_ANSWER_CHOICES=("camera","cell phone","bottle","speaker","skip")


def _finite(value):return type(value)in(int,float)and math.isfinite(value)


class AssistedVoiceCheck:
    """One V-key-requested local question, with no derived reliability claims.

    Pass the real enabled SapiLocalVoice, unwrapping study audit proxies first.
    Its subprocess deadline bounds the actual ask; twelve seconds leaves a
    three-second disposal margin. close() joins, and never conceals a worker
    that violates that contract. The recognizer/audio lease remain caller-owned.
    """
    def __init__(self,recognizer,*,timeout_seconds=12.,voice_language="en-US",clock=time.monotonic,
                 answer_choices=DEMO_ANSWER_CHOICES):
        if not isinstance(recognizer,SapiLocalVoice)or recognizer.enabled is not True:
            raise ValueError("An explicitly enabled local SAPI recognizer is required; no cloud or audit proxy")
        if voice_language!="en-US"or recognizer.language!=voice_language:
            raise ValueError("This bounded context check uses the configured English local voice")
        if not _finite(timeout_seconds)or not 0<timeout_seconds<=12:
            raise ValueError("A local ask deadline in (0,12] seconds is required")
        self.recognizer=recognizer;self.timeout=float(timeout_seconds);self.clock=clock
        self.answer_choices,_=_answer_choice_grammar(answer_choices,voice_language)
        self._lock=threading.RLock();self._stop=threading.Event();self._thread=None
        self._closed=False;self._events=deque(maxlen=32);self._seen=deque(maxlen=128)

    @property
    def busy(self):
        with self._lock:return self._thread is not None and self._thread.is_alive()

    def start(self,meta):
        """Call only after showing this fresh source and acquiring audio lease.

        Source identity is frozen for audit only, with no box/current-object
        identity asserted. Freshness is independently checked; pixels are never
        accepted or retained. A second active or duplicate-source start fails.
        """
        try:
            source={key:deepcopy(meta[key])for key in SOURCE_FIELDS}
            stamp=datetime.fromisoformat(source["timestamp_utc"].replace("Z","+00:00"))
            received=meta["received_monotonic"];age=self.clock()-received
            valid=(stamp.tzinfo is not None and type(source["frame_id"])is int and source["frame_id"]>0
                and all(isinstance(source[key],str)and 0<len(source[key])<=128 for key in("session_id","sample_id"))
                and isinstance(source["source_frame_sha256"],str)
                and re.fullmatch(r"[0-9a-f]{64}",source["source_frame_sha256"])is not None
                and _finite(received)and _finite(age)and 0<=age<=2.)
        except (KeyError,TypeError,ValueError,AttributeError):return False
        if not valid:return False
        identity=tuple(source[key]for key in SOURCE_FIELDS)
        with self._lock:
            if self._closed or self.busy or identity in self._seen:return False
            self._seen.append(identity);request_id="assisted_voice_"+uuid4().hex
            self._thread=threading.Thread(target=self._run,args=(source,request_id),
                name="FocusBuddyAssistedLocalVoice",daemon=True)
            self._thread.start();return True

    def _event(self,source,request_id,event_type,**fields):
        with self._lock:self._events.append({"event":event_type,"request_id":request_id,
            "source_identity":deepcopy(source),"context_only":True,"user_requested":True,
            "automatic_question":False,"memory_written":False,"label_eligible":False,
            "bbox_verified":False,"training_authorization":False,"api_calls":0,**fields})

    def _run(self,source,request_id):
        started=self.clock()
        if self._stop.is_set():return
        self._event(source,request_id,"ask_started",question=QUESTION,
            playback_attempt_started=True,participant_hearing_verified=False,
            recognition_mode="constrained_choice_local",answer_choices=list(self.answer_choices),dictation_disabled=True)
        try:answer=self.recognizer.ask(QUESTION,timeout_seconds=self.timeout,answer_choices=self.answer_choices)
        except Exception as error:answer={"status":"error","error_type":type(error).__name__}
        if not isinstance(answer,dict):answer={"status":"unavailable"}
        status=answer.get("status")
        if status not in("recognized","unheard","timeout","unavailable","cancelled","error"):status="unavailable"
        confidence=answer.get("confidence")
        confidence=float(confidence)if _finite(confidence)and 0<=confidence<=1 else None
        parsed=None
        if status=="recognized"and confidence is not None and confidence>=.75:
            parsed=parse_short_answer(answer.get("text"),candidate_class=None,question_intent="object_identity")
        result={"status":status,"confidence":confidence,"object_class":None,
            "parser_status":parsed.get("status")if parsed else "not_eligible",
            "elapsed_ms":max(0.,self.clock()-started)*1000,"transcript_stored":False,
            "recognition_mode":"constrained_choice_local","answer_choices":list(self.answer_choices),
            "dictation_disabled":True}
        if parsed and parsed.get("label_eligible")is True:result["object_class"]=parsed.get("object_class")
        profile=answer.get("voice_profile")
        if isinstance(profile,str)and re.fullmatch(r"[A-Za-z0-9_.-]{1,100}",profile):result["voice_profile"]=profile
        diagnostics=answer.get("diagnostics")or{}
        if isinstance(diagnostics,dict):
            safe={}
            if diagnostics.get("stage")in SPEECH_DIAGNOSTIC_STAGES:safe["stage"]=diagnostics["stage"]
            if diagnostics.get("recognized_grammar")in("commands","dictation"):safe["recognized_grammar"]=diagnostics["recognized_grammar"]
            if safe:result["diagnostics"]=safe
        if self._stop.is_set():result.update(status="cancelled",object_class=None,parser_status="cancelled_on_close")
        self._event(source,request_id,"answer_result",**result)

    def poll(self):
        with self._lock:
            events=list(self._events);self._events.clear();return events

    def close(self):
        """Stop admission and join the existing bounded ask; events stay pollable.

        No unsafe Python thread termination is attempted. A broken injected or
        production recognizer deadline is explicit, and callers must retain the
        audio lease if worker_alive=True rather than starting overlapping audio.
        """
        with self._lock:self._closed=True;self._stop.set();thread=self._thread
        if thread is not None:thread.join(timeout=15.)
        alive=thread is not None and thread.is_alive()
        return {"status":"STOP_TIMEOUT"if alive else "CLOSED","worker_alive":alive,
            "context_only":True,"audio_lease_may_be_released":not alive}
