"""Optional short-answer cloud transcription, with free local question audio.

One question -> one bounded RAM recording -> at most one transcription call.
No conversational LLM, cloud TTS, video, image upload or continuous listening.
"""
import time
import math


LOCAL_TTS_MAX_SECONDS = 8.
TRANSCRIPTION_MAX_SECONDS = 12.  # Existing client contract; no retry/extension.
DEADLINE_MARGIN_SECONDS = .1
ANSWER_START_WAIT_SECONDS = 6.


class PreparedVoiceFeedback:
    def __init__(self,*,enable=False,allow_cloud_audio=False,language="en-US",client=None,
                 budget_path=None,daily_usd=.01,hourly_calls=10,daily_calls=20,
                 capture_seconds=5.,speaker=None,speaker_preflight=None,capture=None,capture_preparer=None,clock=time.monotonic,
                 question_preparer=None,question_ready=None,question_poller=None,voice_energy_threshold=.012,
                 answer_start_wait_seconds=ANSWER_START_WAIT_SECONDS,local_transcriber=None):
        local = local_transcriber is not None
        if local and (allow_cloud_audio or client is not None):
            raise ValueError("Local transcription cannot use a cloud client or audio consent")
        if language not in ("zh-CN","en-US"):raise ValueError("Unsupported question language")
        if type(capture_seconds)not in(int,float) or not 1<=capture_seconds<=(12 if local else 5):
            raise ValueError("Voice recording exceeds its backend's time bound")
        if (type(answer_start_wait_seconds) not in (int,float) or not math.isfinite(answer_start_wait_seconds)
                or not .12<=answer_start_wait_seconds<=6):
            raise ValueError("answer_start_wait_seconds must be finite in [.12,6]")
        if (type(voice_energy_threshold) not in (int,float) or not math.isfinite(voice_energy_threshold)
                or not .0005<=voice_energy_threshold<=.05):
            raise ValueError("voice_energy_threshold must be finite in [.0005,.05]")
        if type(daily_usd)not in(int,float) or not math.isfinite(daily_usd) or not 0<daily_usd<=.01 or type(hourly_calls)is not int or not 0<=hourly_calls<=10 or type(daily_calls)is not int or not 0<=daily_calls<=20:
            raise ValueError("Cloud speech budget cannot exceed US$0.01/day, ten requests/hour or twenty/day")
        self.enabled=enable is True and (local or allow_cloud_audio is True)
        self._local_transcriber=local_transcriber
        self._transcription_seconds=5. if local else TRANSCRIPTION_MAX_SECONDS
        self.language=language;self.capture_seconds=float(capture_seconds);self.clock=clock
        self.answer_start_wait_seconds=float(answer_start_wait_seconds)
        self.voice_energy_threshold=float(voice_energy_threshold)
        self._client=client;self.budget_path=budget_path;self.daily_usd=daily_usd
        self.hourly_calls=hourly_calls;self.daily_calls=daily_calls
        self._speaker=speaker;self._capture=capture
        self._speaker_preflight=speaker_preflight
        self._capture_preparer=capture_preparer
        self.question_preparer=question_preparer
        self.question_ready=question_ready or speaker_preflight
        self.question_poller=question_poller
        self.selected_speaker=None;self.owns_selected_speaker=False
        # Direct production construction must follow the same selected voice
        # as the Camera factory, instead of silently reverting to system TTS.
        # Disabled construction still performs no config/model/file work.
        if self.enabled and speaker is None:
            if __package__:from .voice_profiles import configured_cached_speaker
            else:from voice_profiles import configured_cached_speaker
            selected=configured_cached_speaker(enable=True,language=language)
            self.selected_speaker=selected;self.owns_selected_speaker=selected is not None
            if selected is not None:
                self._speaker=selected.speak
                self._speaker_preflight=selected.resolve
                self.question_ready=selected.resolve
                self.question_preparer=getattr(selected,"prepare_question",None)
                self.question_poller=getattr(selected,"poll",None)
        self.supports_question_preparation=callable(self.question_ready)

    def prepare_question_audio(self,question,*,max_duration_seconds=7.5):
        if not self.enabled or not callable(self.question_preparer):return None
        return self.question_preparer(question,language=self.language,max_duration_seconds=max_duration_seconds)

    def question_audio_ready(self,question,*,max_duration_seconds=7.5):
        if not self.enabled:return {"status":"unavailable","reason":self._disabled_reason()}
        return (self.question_ready(question,language=self.language,enable=True,
            max_duration_seconds=max_duration_seconds) if self.question_ready else {"status":"ready"})

    def question_audio_status(self,identifier):
        return self.question_poller(identifier) if callable(self.question_poller) else None

    def cancel_question_audio(self,identifier):
        selected=getattr(self,"selected_speaker",None)
        cancel=getattr(selected,"cancel",None)
        if callable(cancel) and self.owns_selected_speaker is True:cancel(identifier)

    def _disabled_reason(self):
        return "local_audio_not_enabled" if self._local_transcriber is not None else "cloud_audio_not_enabled"

    def ask(self,question,*,timeout_seconds=40.):
        if not self.enabled:
            return {"status":"unavailable","reason":self._disabled_reason(),"confidence":None}
        if type(timeout_seconds)not in(int,float) or not 0<timeout_seconds<=45:
            raise ValueError("A bounded cloud voice deadline is required")
        started=self.clock()
        remaining=lambda:max(0.,float(timeout_seconds)-(self.clock()-started))
        if __package__:
            from .voice_audio_capture import speak_local,capture_bounded,_capture_deadline
        else:
            from voice_audio_capture import speak_local,capture_bounded,_capture_deadline
        speaker=self._speaker or speak_local;capture=self._capture or capture_bounded
        local = self._local_transcriber is not None
        capture_settings = {"max_seconds": self.capture_seconds, "start_wait_seconds": self.answer_start_wait_seconds}
        if local:
            capture_settings.update(local_only=True, silence_after_seconds=1.5)
        if self._speaker_preflight is not None:
            checked=self._speaker_preflight(question,language=self.language,enable=True,
                max_duration_seconds=LOCAL_TTS_MAX_SECONDS-.5)
            if checked.get("status")!="ready":
                return {"status":"unavailable","reason":checked.get("reason","voice_cache_unavailable"),
                    "confidence":None,"network_request_attempted":False}
        capture_bound=_capture_deadline(capture_settings)
        preparation_bound=3. if self._capture_preparer is not None or self._capture is None else 0.
        # Reserve COMPLETE known stage bounds before any audio side effect.
        # A late clarification must not start a turn it cannot safely finish.
        # This changes neither monetary limits nor the client's HTTP contract.
        if remaining()<preparation_bound+LOCAL_TTS_MAX_SECONDS+capture_bound+self._transcription_seconds+DEADLINE_MARGIN_SECONDS:
            return {"status":"timeout","confidence":None,"reason":"insufficient_turn_deadline",
                "network_request_attempted":False}
        prepared=None
        try:
            preparer=self._capture_preparer
            if preparer is None and self._capture is None:
                if __package__:from .voice_audio_capture import prepare_capture_bounded
                else:from voice_audio_capture import prepare_capture_bounded
                preparer=prepare_capture_bounded
            if preparer is not None:
                prepared=preparer(enable=True,**capture_settings,ready_tone=False,
                    energy_threshold=self.voice_energy_threshold)
                ready=prepared.wait_ready(timeout_seconds=min(3.,remaining()))
                if ready.get("status")!="ready":
                    return {"status":"unavailable","reason":"capture_preparation_unavailable",
                        "confidence":None,"network_request_attempted":False}
            spoken=speaker(question,language=self.language,enable=True,timeout_seconds=LOCAL_TTS_MAX_SECONDS)
            if spoken.get("status")!="completed":
                return {"status":"unavailable","reason":"local_question_unavailable","confidence":None}
            if remaining()<capture_bound+self._transcription_seconds+DEADLINE_MARGIN_SECONDS:
                return {"status":"timeout","confidence":None,"reason":"insufficient_capture_deadline",
                    "network_request_attempted":False}
            # Real capture is already prepared. START is sent immediately on
            # TTS completion, without a new process, cue or calibration pause.
            recorded=(prepared.capture() if prepared is not None else
                capture(enable=True,**capture_settings,ready_tone=not local,
                    energy_threshold=self.voice_energy_threshold))
        finally:
            if prepared is not None:prepared.close()
        if (recorded.get("status")!="captured" or recorded.get("upload_eligible")is not True or
                recorded.get("speech_detected")is not True or not recorded.get("wav_bytes")):
            return {"status":"unheard","confidence":None,"reason":"no_uploadable_short_answer",
                "capture_status":recorded.get("status"),"capture_quality":recorded.get("quality") or {},
                "network_request_attempted":False}
        quality = recorded.get("quality") or {}
        if local and quality.get("stop_reason") == "max_audio_duration":
            recorded["wav_bytes"] = None
            return {"status":"unheard", "confidence":None, "capture_status":"incomplete_utterance",
                    "capture_quality":quality, "network_request_attempted":False}
        if remaining()<self._transcription_seconds+DEADLINE_MARGIN_SECONDS:
            recorded["wav_bytes"]=None
            return {"status":"timeout","confidence":None,"reason":"insufficient_http_deadline",
                "network_request_attempted":False}
        if not local and self._client is None:
            if __package__:
                from .voice_transcription_client import BoundedAudioTranscriptionClient
            else:
                from voice_transcription_client import BoundedAudioTranscriptionClient
            self._client=BoundedAudioTranscriptionClient(allow_cloud_audio=True,budget_path=self.budget_path,
                daily_usd=self.daily_usd,hourly_calls=self.hourly_calls,daily_calls=self.daily_calls)
        try:
            result = (self._local_transcriber.transcribe(recorded["wav_bytes"], speech_detected=True, language=self.language)
                      if local else self._client.transcribe(recorded["wav_bytes"],speech_detected=True))
        finally:
            recorded["wav_bytes"]=None
        if remaining()<=0:
            # Defensive handling of an injected/failed transport that violated
            # its bound: retain billing evidence, never adopt a late transcript.
            return {"status":"timeout","confidence":None,"reason":"turn_deadline_exceeded",
                "network_request_attempted":result.get("network_request_attempted"),
                **{key:result[key] for key in ("model","request_id","usage","estimated_cost_usd") if key in result}}
        return {**result,"capture_quality":recorded.get("quality") or {}}


class CloudVoiceFeedback(PreparedVoiceFeedback):
    """Compatibility entry point for explicitly authorized short cloud turns."""
