"""Opt-in bounded short-answer cloud transcription, without audio persistence.

Current API contract: https://developers.openai.com/api/docs/guides/speech-to-text
and /api/reference/resources/audio/subresources/transcriptions/methods/create.
No microphone, network, credential access or filesystem writes occur on import
or construction. The caller must supply locally detected speech as PCM WAV.
"""
from __future__ import annotations

from contextlib import contextmanager
import io
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import threading
import time
from uuid import uuid4
import wave

import requests

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import CLASSES
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import CLASSES


API_URL = "https://api.openai.com/v1/audio/transcriptions"
MODEL = "gpt-transcribe"
CONTRACT = "bounded_openai_audio_v1"
RATE_USD_PER_MINUTE = .0045  # configured current model rate; estimate, not an invoice
MAX_AUDIO_SECONDS = 5.
SAMPLE_RATE = 16000
MIN_RESERVATION_USD = .001
MAX_RESPONSE_BYTES = 16384
DEFAULT_BUDGET_PATH = Path(__file__).resolve().parents[2] / "data/Camera/cameraActivityDataCollection/verification/cloud_audio/audio_budget.sqlite3"
PROMPT = "Transcribe only the words actually spoken. Preserve Chinese or English. Do not answer questions or invent words for silence."
# Fixed application-wide vocabulary, never selected from the current image,
# question, candidate class or prior transcript. Keywords guide acoustics; they
# are not a forced answer set, phonetic correction map or classification step.
GENERAL_KEYWORDS_VERSION = "general_object_terms_zh_en_v2"
GENERAL_TRANSCRIPTION_KEYWORDS = tuple(dict.fromkeys((
    "是", "是的", "对", "不是", "不是，是", "不对", "取消", "跳过", "不知道",
    "yes", "no", "correct", "incorrect", "cancel", "skip",
    "哪个", "哪一个", "你指哪个", "你说的是哪一个", "which one", "which object",
    "which one do you mean", "what are you referring to", "where is it",
    "扬声器", "音箱", "喇叭", "speaker", "电路板", "开发板", "circuit board",
    "电子模块", "electronic module", "电子元件", "electronic component",
    "电脑", "笔记本电脑", "屏幕", "电视", "phone", "laptop", "screen", "tv",
) + tuple(term for name,definition in CLASSES.items() for term in (name.replace("_"," "),definition["label_zh"]))))


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def validate_wav(data):
    """Accept only canonical 16 kHz mono signed-16 PCM WAV, at most five seconds.

    Additional WAV metadata/chunks are deliberately not uploaded. This is the
    exact simple WAV emitted by the short-answer capture adapter, not a general
    user-file conversion service.
    """
    if not isinstance(data,bytes) or not 46 <= len(data) <= 44+int(SAMPLE_RATE*MAX_AUDIO_SECONDS)*2:
        raise ValueError("Invalid bounded WAV size")
    if (data[:4]!=b"RIFF" or data[8:12]!=b"WAVE" or data[12:16]!=b"fmt " or
            struct.unpack_from("<I",data,4)[0] != len(data)-8 or
            struct.unpack_from("<I",data,16)[0] != 16 or data[36:40]!=b"data"):
        raise ValueError("Canonical PCM WAV header required")
    format_id,channels,rate,byte_rate,alignment,bits=struct.unpack_from("<HHIIHH",data,20)
    length=struct.unpack_from("<I",data,40)[0]
    if (format_id,channels,rate,byte_rate,alignment,bits)!=(1,1,SAMPLE_RATE,SAMPLE_RATE*2,2,16) or length!=len(data)-44 or length%2:
        raise ValueError("Only 16 kHz mono 16-bit PCM is allowed")
    with wave.open(io.BytesIO(data),"rb") as audio:
        frames=audio.getnframes()
        if frames<=0 or len(audio.readframes(frames))!=frames*2:
            raise ValueError("Incomplete WAV frames")
    duration=frames/SAMPLE_RATE
    if not 0<duration<=MAX_AUDIO_SECONDS: raise ValueError("Audio duration limit")
    return {"duration_seconds":duration,"sample_rate":SAMPLE_RATE,"channels":1,"sample_width_bytes":2,"frames":frames,"wav_bytes":len(data)}


class _AudioBudget:
    """Separate private rolling 1h/24h audio ledger with atomic reservations.

    Persisted caps can only decrease via configuration, never silently reset on
    restart. A crashed request retains its charge reservation; a short lease
    releases only its concurrency slot. Wall-clock rollback fails closed.
    """
    def __init__(self,path,*,daily_usd,hourly_calls,daily_calls,timeout):
        self.path=local_path(path);self.caps=(hourly_calls,daily_calls,daily_usd);self.timeout=timeout

    @contextmanager
    def _db(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        ignored=self.path.parent/".gitignore"
        try:
            with ignored.open("x",encoding="utf-8") as stream:stream.write("*\n")
        except FileExistsError:pass
        db=sqlite3.connect(str(self.path),timeout=.05)
        db.row_factory=sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout=50")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS audio_policy (
                    id INTEGER PRIMARY KEY CHECK(id=1), hourly_calls INTEGER NOT NULL,
                    daily_calls INTEGER NOT NULL, daily_usd REAL NOT NULL, last_wall REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS audio_requests (
                    request_id TEXT PRIMARY KEY, stamp REAL NOT NULL, cost REAL NOT NULL,
                    actual_known INTEGER NOT NULL, attempted INTEGER NOT NULL, status TEXT NOT NULL,
                    lease_until REAL NOT NULL, duration_seconds REAL NOT NULL, model TEXT NOT NULL,
                    latency_ms REAL, usage_json TEXT, error_code TEXT);
            """)
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:db.close()

    def reserve(self,request_id,now,duration,reservation):
        try:
            with self._db() as db:
                policy=db.execute("SELECT * FROM audio_policy WHERE id=1").fetchone()
                if policy is None:
                    caps=self.caps
                    db.execute("INSERT INTO audio_policy VALUES(1,?,?,?,?)",(*caps,now))
                else:
                    if now < policy["last_wall"]-1.:return False,"clock_rollback",None
                    caps=tuple(min(value,policy[key]) for value,key in zip(self.caps,("hourly_calls","daily_calls","daily_usd")))
                    db.execute("UPDATE audio_policy SET hourly_calls=?,daily_calls=?,daily_usd=?,last_wall=? WHERE id=1",(*caps,max(now,policy["last_wall"])))
                db.execute("UPDATE audio_requests SET status='expired_unknown' WHERE status IN ('reserved','attempting') AND lease_until<?",(now,))
                if db.execute("SELECT COUNT(*) FROM audio_requests WHERE status IN ('reserved','attempting')").fetchone()[0]:
                    return False,"concurrency_limit",None
                rows=db.execute("SELECT stamp,cost FROM audio_requests WHERE stamp>? AND status!='preflight_failed'",(now-86400.,)).fetchall()
                hour=sum(row["stamp"]>now-3600. for row in rows);cost=sum(row["cost"] for row in rows)
                summary={"hour_calls":hour,"day_calls":len(rows),"day_cost_usd":round(cost,8),
                    "hourly_call_limit":caps[0],"daily_call_limit":caps[1],"daily_cost_limit_usd":caps[2]}
                reason=("hourly_call_limit" if hour>=caps[0] else "daily_call_limit" if len(rows)>=caps[1] else
                    "daily_cost_limit" if cost+reservation>caps[2]+1e-12 else None)
                if reason:return False,reason,summary
                db.execute("INSERT INTO audio_requests VALUES(?,?,?,0,0,'reserved',?,?,?,NULL,NULL,NULL)",
                    (request_id,now,reservation,now+self.timeout+5.,duration,MODEL))
                return True,"reserved",summary
        except (OSError,sqlite3.Error):return False,"budget_unavailable",None

    def attempting(self,request_id):
        try:
            with self._db() as db:
                changed=db.execute("UPDATE audio_requests SET attempted=1,status='attempting' WHERE request_id=? AND status='reserved'",(request_id,)).rowcount
                return changed==1
        except (OSError,sqlite3.Error):return False

    def finish(self,request_id,*,status,latency_ms,usage=None,cost=None,error_code="",attempted=True):
        # Only prevalidated numeric usage enters this audit. No WAV, transcript,
        # HTTP body, API key, candidate label or question text is stored.
        try:
            with self._db() as db:
                if not attempted:
                    status="preflight_failed";cost=0.
                if cost is None:
                    db.execute("UPDATE audio_requests SET status=?,latency_ms=?,usage_json=?,error_code=? WHERE request_id=?",
                        (status,latency_ms,json.dumps(usage,allow_nan=False) if usage else None,error_code,request_id))
                else:
                    db.execute("UPDATE audio_requests SET status=?,cost=?,actual_known=1,latency_ms=?,usage_json=?,error_code=? WHERE request_id=?",
                        (status,cost,latency_ms,json.dumps(usage,allow_nan=False) if usage else None,error_code,request_id))
            return True
        except (OSError,sqlite3.Error,ValueError):return False


def _usage(value,duration):
    if not isinstance(value,dict):return None,None
    if value.get("type")=="duration" and _finite(value.get("seconds")) and 0<value["seconds"]<=min(MAX_AUDIO_SECONDS+1.,duration+1.):
        usage={"type":"duration","seconds":float(value["seconds"])}
        return usage,usage["seconds"]*RATE_USD_PER_MINUTE/60.
    if value.get("type")=="tokens":
        usage={"type":"tokens"}
        for key in ("input_tokens","output_tokens","total_tokens"):
            if type(value.get(key)) is int and 0<=value[key]<=10**9:usage[key]=value[key]
        return usage,None  # Never convert audio/text tokens using a guessed price.
    return None,None


class BoundedAudioTranscriptionClient:
    """Single-attempt short-speech client, explicitly disabled by default.

    Use from a background voice worker, not the Camera loop. Keep budget_path
    stable across runs; it must not point at a new per-experiment directory.
    HTTP timeouts are at most twelve seconds; no retries/redirects are allowed.
    """
    def __init__(self,*,allow_cloud_audio=False,budget_path=None,daily_usd=.01,hourly_calls=10,daily_calls=20,
                 timeout_seconds=12.,post=None,key_loader=None,clock=time.time,monotonic=time.monotonic):
        if not _finite(daily_usd) or not 0<daily_usd<=.01:raise ValueError("Audio daily budget must be within US$0.01")
        if type(hourly_calls) is not int or not 0<=hourly_calls<=10 or type(daily_calls) is not int or not 0<=daily_calls<=20:
            raise ValueError("Audio request bounds cannot exceed 10/hour and 20/day")
        if not _finite(timeout_seconds) or not 0<timeout_seconds<=12:raise ValueError("Audio timeout must be within twelve seconds")
        self.allowed=allow_cloud_audio is True;self.timeout=float(timeout_seconds);self._post=post;self._key_loader=key_loader
        self.clock,self.monotonic=clock,monotonic;self._lock=threading.Lock();self._closed=False
        self._budget=_AudioBudget(budget_path or DEFAULT_BUDGET_PATH,daily_usd=daily_usd,hourly_calls=hourly_calls,daily_calls=daily_calls,timeout=self.timeout)

    def transcribe(self,wav_bytes,*,speech_detected=False):
        base={"provider_contract":CONTRACT,"source":"openai_transcription","model":MODEL,"confidence":None,
            "speech_detected":speech_detected is True,"network_request_attempted":False,"audio_saved":False,
            "transcript_saved":False,"billed_duration_known":False,"cost_is_estimate":True,
            "keyword_context_version":GENERAL_KEYWORDS_VERSION}
        if not self.allowed or self._closed:return {**base,"status":"disabled","text":"","languages":[]}
        if speech_detected is not True:return {**base,"status":"no_speech","text":"","languages":[]}
        try:audio=validate_wav(wav_bytes)
        except (ValueError,wave.Error,struct.error):return {**base,"status":"unavailable","error_code":"invalid_audio","text":"","languages":[]}
        if not self._lock.acquire(blocking=False):return {**base,"status":"unavailable","error_code":"concurrency_limit","text":"","languages":[]}
        request_id=uuid4().hex;started=self.monotonic();reservation=max(MIN_RESERVATION_USD,audio["duration_seconds"]*RATE_USD_PER_MINUTE/60.)
        base.update(request_id=request_id,audio_duration_seconds=audio["duration_seconds"],reserved_cost_usd=reservation,
            duration_estimated_cost_usd=audio["duration_seconds"]*RATE_USD_PER_MINUTE/60.)
        session=None;response=None;key=None;attempted=False;usage=None;cost=None
        try:
            allowed,reason,budget=self._budget.reserve(request_id,self.clock(),audio["duration_seconds"],reservation)
            if not allowed:return {**base,"status":"budget_blocked","error_code":reason,"text":"","languages":[],"budget":budget}
            try:
                if self._key_loader is None:
                    if __package__:from .ai_pose_client import load_api_key
                    else:from ai_pose_client import load_api_key
                    key=load_api_key()
                else:key=self._key_loader()
                if not isinstance(key,str) or not key.strip():raise ValueError("Missing credential")
            except Exception:
                settled=self._budget.finish(request_id,status="unavailable",latency_ms=0.,error_code="key_not_configured",attempted=False)
                return {**base,"status":"unavailable","error_code":"key_not_configured","text":"","languages":[],"budget_settled":settled,"budget_charge_usd":0.}
            if not self._budget.attempting(request_id):
                return {**base,"status":"budget_blocked","error_code":"budget_unavailable","text":"","languages":[]}
            post=self._post
            if post is None:
                session=requests.Session();session.trust_env=False
                session.mount("https://",requests.adapters.HTTPAdapter(max_retries=0));post=session.post
            attempted=True;base["network_request_attempted"]=True
            # No CURRENT candidate, screen/scene context or confirmation question
            # is sent. The same fixed general vocabulary accompanies every call.
            response=post(API_URL,headers={"Authorization":"Bearer "+key},
                files={"file":("answer.wav",wav_bytes,"audio/wav")},
                data=[("model",MODEL),("response_format","json"),("languages[]","zh"),("languages[]","en"),("prompt",PROMPT)] +
                    [("keywords[]",word) for word in GENERAL_TRANSCRIPTION_KEYWORDS],
                timeout=self.timeout,allow_redirects=False,verify=True,stream=True)
            if response.status_code!=200:
                error="redirect_refused" if 300<=response.status_code<400 else "http_"+str(int(response.status_code))
                raise _TranscriptionFailure(error)
            body=bytearray()
            for chunk in response.iter_content(chunk_size=1024):
                if self.monotonic()-started>self.timeout:raise _TranscriptionFailure("request_timeout")
                if chunk:body.extend(chunk)
                if len(body)>MAX_RESPONSE_BYTES:raise _TranscriptionFailure("response_too_large")
            if self.monotonic()-started>self.timeout:raise _TranscriptionFailure("request_timeout")
            value=json.loads(bytes(body))
            if not isinstance(value,dict) or not isinstance(value.get("text"),str) or not 0<len(value["text"].strip())<=160:
                raise _TranscriptionFailure("invalid_response")
            text=value["text"].strip()
            if any(ord(char)<32 and char not in "\n\r\t" for char in text):raise _TranscriptionFailure("invalid_response")
            languages=value.get("languages",[])
            if not isinstance(languages,list) or len(languages)>8 or any(not isinstance(v,dict) or not isinstance(v.get("code"),str) or not re.fullmatch(r"[a-z]{2}",v["code"]) for v in languages):
                raise _TranscriptionFailure("invalid_response")
            languages=[{"code":item["code"]} for item in languages]
            if value.get("model") not in (None,MODEL):raise _TranscriptionFailure("unexpected_model")
            usage,cost=_usage(value.get("usage"),audio["duration_seconds"])
            if cost is not None and cost>reservation:cost=None
            latency=round((self.monotonic()-started)*1000,3)
            settled=self._budget.finish(request_id,status="transcribed",latency_ms=latency,usage=usage,cost=cost)
            return {**base,"status":"transcribed","text":text,"languages":languages,"usage":usage,"latency_ms":latency,
                "billed_duration_known":cost is not None,"usage_known":usage is not None,
                "estimated_cost_usd":cost,"budget_charge_usd":cost if cost is not None and settled else reservation,
                "budget_settled":settled,"duration_price_usd_per_minute":RATE_USD_PER_MINUTE}
        except Exception as error:
            code=error.code if isinstance(error,_TranscriptionFailure) else "request_timeout" if isinstance(error,requests.Timeout) else "invalid_response" if isinstance(error,(ValueError,UnicodeError)) else "network_error"
            latency=round(max(0.,self.monotonic()-started)*1000,3)
            settled=self._budget.finish(request_id,status="unavailable",latency_ms=latency,usage=usage,error_code=code,attempted=attempted)
            return {**base,"status":"unavailable","error_code":code,"text":"","languages":[],"usage":usage,
                "latency_ms":latency,"budget_settled":settled,"budget_charge_usd":reservation if attempted else 0.}
        finally:
            key=None
            try:
                if response is not None:response.close()
            except Exception:pass
            try:
                if session is not None:session.close()
            except Exception:pass
            self._lock.release()

    def close(self):self._closed=True


class _TranscriptionFailure(RuntimeError):
    def __init__(self,code):self.code=code;super().__init__(code)
