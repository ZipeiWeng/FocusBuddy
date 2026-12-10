"""Select a speaking voice independently of microphone/transcription consent."""
import json
import math
import hashlib
import io
import threading
import wave
from pathlib import Path

VOICE_PROFILES = ("system", "c-bright", "cosyvoice-english", "cosyvoice-native")
CONFIG_PATH = Path(__file__).resolve().with_name("voice_profile.json")
PROFILE_ROOT = Path(__file__).resolve().parents[2] / "data/Camera/voice_profiles"


def selected_voice_profile(override=None, *, language=None):
    if override is not None:
        if override not in VOICE_PROFILES:
            raise ValueError("Unsupported speaking voice profile")
        return override
    try:
        if CONFIG_PATH.stat().st_size > 4096:
            raise ValueError("Voice configuration is too large")
        value = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return "system"
    if not isinstance(value, dict) or value.get("selected_profile") not in VOICE_PROFILES:
        raise ValueError("Invalid speaking voice configuration")
    selections=value.get("selected_profiles_by_language",{})
    if (not isinstance(selections,dict) or any(key not in ("zh-CN","en-US") or
            profile not in VOICE_PROFILES for key,profile in selections.items())):
        raise ValueError("Invalid language-specific speaking voice configuration")
    return selections.get(language,value["selected_profile"])


def configured_cached_speaker(*, enable=False, profile=None, language="zh-CN"):
    # Disabled voice feedback must not read a profile or audio cache.
    if enable is not True:
        return None
    selected=selected_voice_profile(profile,language=language)
    try:
        if CONFIG_PATH.stat().st_size > 4096:
            raise ValueError("Voice configuration is too large")
        config=json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        config={}
    # A transcription locale does not establish the speaker's accent. Keep
    # English paused until a British speaking voice is explicitly selected and
    # verified; even an explicit system override must not silently bypass this.
    if (isinstance(language,str) and language.startswith("en-") and
            config.get("english_voice_pending_reason")=="british_english_required"):
        return UnavailableVoiceSpeaker("british_english_required",profile_id=selected)
    approved=config.get("approved_english_profiles")
    if approved is not None and (not isinstance(approved,list) or not approved or
            any(item not in VOICE_PROFILES for item in approved)):
        raise ValueError("Invalid approved English voice profiles")
    if (isinstance(language,str) and language.startswith("en-") and
            approved is not None and selected not in approved):
        return UnavailableVoiceSpeaker("british_english_profile_not_approved",profile_id=selected)
    if selected == "system":
        return None
    if __package__:
        from .voice_audio_cache import CachedVoiceSpeaker
    else:
        from voice_audio_cache import CachedVoiceSpeaker
    policy=config.get("cache_miss","unavailable_keep_text_card")
    if policy not in ("system_with_notice","unavailable_keep_text_card"):
        raise ValueError("Invalid voice cache-miss policy")
    dynamic_enabled = config.get("dynamic_speech_enabled", False) is True
    return SelectedVoiceSpeaker(CachedVoiceSpeaker(profile_id=selected),
        system_fallback=not dynamic_enabled and selected=="c-bright" and policy=="system_with_notice",
        dynamic_factory=(lambda: configured_dynamic_speech(enable=True, profile=selected))
            if dynamic_enabled else None)


def dynamic_voice_profile(language, *, profile=None):
    """Resolve an installed local voice without loading/downloading its model.

    This is called only after explicit speech opt-in. Environment/model locations
    are machine-local installation metadata, separate from the chosen timbre.
    """
    if language not in ("zh-CN", "en-US"):
        raise ValueError("Unsupported speech language")
    speaker = configured_cached_speaker(enable=True, profile=profile, language=language)
    if not isinstance(speaker, SelectedVoiceSpeaker):
        raise ValueError("The selected voice is not available for dynamic speech")
    selected = speaker.cached.profile_id
    if selected != {"zh-CN": "c-bright", "en-US": "cosyvoice-native"}[language]:
        raise ValueError("No dynamic engine for this language/voice combination")
    if __package__: from .ai_pose_paths import local_path
    else: from ai_pose_paths import local_path
    root = local_path(PROFILE_ROOT / selected.replace("-", "_"))
    def read(name):
        path = root / name
        if path.stat().st_size > 65536:
            raise ValueError("Local voice metadata exceeds its bound")
        value = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(value, dict):
            raise ValueError("Invalid local voice metadata")
        return value
    value, runtime = read("profile.json"), read("local_voice_runtime.json")
    relative = Path(value["reference_audio"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Reference audio must be inside its voice profile")
    reference = root / relative
    if reference.stat().st_size > 1024 * 1024:
        raise ValueError("Voice reference exceeds its bound")
    if (value.get("profile_id") != selected or language not in value.get("supported_languages", [])
            or hashlib.sha256(reference.read_bytes()).hexdigest() != value.get("reference_sha256")):
        raise ValueError("Selected voice reference/profile differs")
    expected_backend = "cosyvoice3" if selected == "cosyvoice-native" else "qwen3"
    if runtime.get("backend") != expected_backend:
        raise ValueError("Voice engine differs from the selected profile")
    return {**runtime, **value, "backend": expected_backend, "profile_root": str(root),
            "reference_audio": str(reference)}


def configured_dynamic_speech(*, enable=False, profile=None, **options):
    """Shared output service for AI-generated questions, answers and reminders.

    Disabled construction never reads profiles or starts a model/player. The
    returned service owns bounded RAM audio and must be closed by its caller.
    """
    if __package__: from .dynamic_speech import DynamicSpeechService
    else: from dynamic_speech import DynamicSpeechService
    return DynamicSpeechService(enabled=enable,
        profile_resolver=lambda language: dynamic_voice_profile(language, profile=profile), **options)


class UnavailableVoiceSpeaker:
    """Stop a pending voice selection before playback or microphone setup."""
    def __init__(self,reason,*,profile_id):
        self.reason=reason
        self.profile_id=profile_id

    def resolve(self,question,language="zh-CN",*,enable=True,max_duration_seconds=8.):
        if enable is not True:
            return {"status":"disabled","api_calls":0}
        return {"status":"unavailable","reason":self.reason,
                "requested_profile":self.profile_id,"api_calls":0}

    def speak(self,question,language="zh-CN",*,enable=False,timeout_seconds=8.):
        return self.resolve(question,language,enable=enable)


class SelectedVoiceSpeaker:
    """Selected voice: exact static audio, then READY dynamic RAM audio."""
    def __init__(self,cached,*,system_fallback=False,dynamic_factory=None):
        self.cached=cached
        self.system_fallback=system_fallback is True
        self._announced=set()
        self._dynamic_factory=dynamic_factory
        self._speech=None
        self._dynamic_lock=threading.RLock()
        self._closed=False

    def prepare_question(self,question,language="zh-CN",*,max_duration_seconds=7.5):
        # Explicit background preparation; resolve/ask never waits for a model.
        with self._dynamic_lock:
            if self._closed or self._dynamic_factory is None:
                return None
            if self._speech is None:
                self._speech=self._dynamic_factory()
            return self._speech.request_question(question,language,
                max_duration_seconds=max_duration_seconds)

    def poll(self,request_id):
        return self._speech.poll(request_id) if self._speech is not None else None

    def close(self):
        with self._dynamic_lock:
            self._closed=True
            speech=self._speech
        if speech is not None:
            speech.close()

    def cancel(self,request_id):
        if self._speech is not None:
            self._speech.cancel(request_id)

    def _cached_retry(self, question, language, maximum):
        prefixes = {"en-US": ("Did you say something?", "Sorry?"),
                    "zh-CN": ("你说话了吗？", "你说什么？")}
        for prefix in prefixes.get(language, ()):
            if not question.startswith(prefix) or not question[len(prefix):].strip():
                continue
            sentences = (prefix, question[len(prefix):].strip())
            clips = [self.cached.resolve(text, language=language, enable=True,
                                        max_duration_seconds=maximum) for text in sentences]
            if any(clip.get("status") != "ready" for clip in clips):
                return None
            try:
                with wave.open(io.BytesIO(clips[0]["wav_bytes"])) as first, \
                        wave.open(io.BytesIO(clips[1]["wav_bytes"])) as second:
                    layout = first.getframerate(), first.getnchannels(), first.getsampwidth()
                    if (layout != (second.getframerate(), second.getnchannels(), second.getsampwidth()) or
                            first.getcomptype() != "NONE" or second.getcomptype() != "NONE" or layout[2] != 2):
                        return None
                    rate, channels, width = layout
                    pause = round(.12*rate)
                    if first.getnframes()+second.getnframes()+pause > maximum*rate:
                        return None
                    buffer = io.BytesIO()
                    with wave.open(buffer,"wb") as output:
                        output.setparams((channels,width,rate,0,"NONE","not compressed"))
                        output.writeframes(first.readframes(first.getnframes()))
                        output.writeframes(bytes(pause*channels*width))
                        output.writeframes(second.readframes(second.getnframes()))
                return {"status":"ready", "wav_bytes":buffer.getvalue(), "api_calls":0,
                        "profile_id":clips[0].get("profile_id"), "profile_version":clips[0].get("profile_version"),
                        "voice_audio_source":"composed_cached_ram"}
            except (KeyError, TypeError, ValueError, EOFError, wave.Error):
                return None
        return None

    def resolve(self,question,language="zh-CN",*,enable=True,max_duration_seconds=8.):
        result=self.cached.resolve(question,language=language,enable=enable,
                                   max_duration_seconds=max_duration_seconds)
        if enable is True and result.get("status") != "ready" and isinstance(question, str):
            retry = self._cached_retry(question, language, max_duration_seconds)
            if retry is not None:
                return retry
        if (enable is True and result.get("status") != "ready" and self._speech is not None):
            dynamic=self._speech.resolve(question,language,enable=True,
                max_duration_seconds=min(7.5,max_duration_seconds))
            if dynamic.get("status")=="ready":
                return dynamic
        if (enable is True and self.system_fallback and language=="zh-CN" and
                result.get("status")=="unavailable" and result.get("reason") in
                ("cache_missing","voice_profile_unavailable","cache_incomplete","cache_corrupt",
                 "cache_hash_mismatch","cache_profile_mismatch","cache_audio_metadata_mismatch","cached_audio_too_long")):
            reason=result["reason"]
            if reason not in self._announced:
                print("[voice] C Bright 暂无匹配语句缓存，当前句子使用原系统声；可离线补充缓存。原因："+reason,flush=True)
                self._announced.add(reason)
            return {"status":"ready","use_system_voice":True,"profile_id":"system",
                    "requested_profile":"c-bright","fallback_reason":reason,"api_calls":0}
        return result

    def speak(self,question,language="zh-CN",*,enable=False,timeout_seconds=8.):
        if enable is not True:
            return {"status":"disabled","api_calls":0}
        if type(timeout_seconds) not in (int,float) or not math.isfinite(timeout_seconds) or not 0<timeout_seconds<=15:
            return {"status":"unavailable","reason":"invalid_speech_timeout","api_calls":0}
        if timeout_seconds<=.5:
            return {"status":"unavailable","reason":"cached_audio_too_long","api_calls":0}
        result=self.resolve(question,language,enable=enable,max_duration_seconds=min(8.,timeout_seconds-.5))
        if result.get("status")!="ready":
            return result
        if result.get("use_system_voice"):
            if __package__:from .voice_audio_capture import speak_local
            else:from voice_audio_capture import speak_local
            return {**speak_local(question,language=language,enable=True,timeout_seconds=timeout_seconds),
                    "profile_id":"system","requested_profile":"c-bright",
                    "fallback_reason":result["fallback_reason"]}
        if result.get("voice_audio_source") in ("dynamic_ram", "composed_cached_ram") or result.get("dynamic_speech"):
            if __package__:from .voice_audio_capture import speak_local
            else:from voice_audio_capture import speak_local
            return {**speak_local(question,language=language,enable=True,timeout_seconds=timeout_seconds,
                                 wav_bytes=result["wav_bytes"]),"profile_id":result.get("profile_id"),
                    "profile_version":result.get("profile_version"),
                    "voice_audio_source":result.get("voice_audio_source", "dynamic_ram"),
                    "no_audio_saved":True}
        return self.cached.speak(question,language,enable=enable,timeout_seconds=timeout_seconds)


def configured_local_recognizer(*, enable=False, language="zh-CN", profile=None):
    if __package__:
        from .recognition_voice_feedback import SapiLocalVoice
    else:
        from recognition_voice_feedback import SapiLocalVoice
    speaker = configured_cached_speaker(enable=enable, profile=profile, language=language)
    recognizer = SapiLocalVoice(enable_local_voice=enable, language=language,
        wav_resolver=speaker.resolve if speaker is not None else None,
        question_preparer=getattr(speaker,"prepare_question",None),
        question_ready=getattr(speaker,"resolve",None),
        question_poller=getattr(speaker,"poll",None))
    recognizer.selected_speaker=speaker
    recognizer.owns_selected_speaker=speaker is not None
    return recognizer
