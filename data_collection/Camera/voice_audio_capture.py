"""Explicit local TTS and bounded RAM-only microphone audio, with NO API client.

Nothing speaks or opens a microphone unless enable=True. capture_bounded()
returns mono 16 kHz PCM16 WAV bytes only after an energy-activity gate. This is
an acoustic heuristic, NOT a reliable speech/background-noise classifier.
The caller must independently authorize any subsequent cloud transcription.

For tests, recorder(sample_rate, block_frames, device) returns a context manager
with read(timeout)->int16 mono ndarray|None. It must not write files. Production
capture runs in an owned local subprocess so a stalled driver can be stopped.
"""
from __future__ import annotations

import base64
from collections import deque
from contextlib import nullcontext
import io
import json
import math
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import wave


SAMPLE_RATE = 16000
BLOCK_FRAMES = 320
MAX_AUDIO_SECONDS = 5.
MAX_TOTAL_SECONDS = 13.
LOCAL_MAX_AUDIO_SECONDS = 12.
STARTUP_MARGIN_SECONDS = 2.
VOICE_LANGUAGES = ("zh-CN","en-US")
VAD_VERSION = "adaptive_energy_activity_heuristic_v1"
CAPTURE_STAGES = frozenset(("recorder_construct","stream_open","stream_start","ready_tone",
    "read","validate_pcm","vad","encode_wav","worker_launch","worker_result","worker_deadline","decode_wav"))


def _finite(value):
    return type(value) in (int,float) and math.isfinite(value)


def _capture_deadline(config):
    maximum = LOCAL_MAX_AUDIO_SECONDS + 6. + STARTUP_MARGIN_SECONDS if config.get("local_only") is True else MAX_TOTAL_SECONDS
    return min(maximum, config["max_seconds"] + config["start_wait_seconds"] + STARTUP_MARGIN_SECONDS)


def _capture_message_limit(config):
    if config.get("local_only") is not True:
        return 300000
    pcm_bytes = round(config["max_seconds"] * SAMPLE_RATE) * 2
    return 4 * math.ceil((44 + pcm_bytes) / 3) + 8192


def _result(status,*,wav_bytes=None,duration_seconds=0.,speech_detected=False,quality=None):
    return {"status":status,"wav_bytes":wav_bytes,"duration_seconds":duration_seconds,
        "sample_rate":SAMPLE_RATE,"channels":1,"sample_width_bytes":2,
        "speech_detected":bool(speech_detected),"upload_eligible":status=="captured" and wav_bytes is not None,
        "quality":quality or {},"no_audio_saved":True,"api_calls":0}


def _error_quality(error,stage):
    name=type(error).__name__
    result={"failure_stage":stage if stage in CAPTURE_STAGES else "worker_result",
        "error_type":name if re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,119}",name) else "CaptureError"}
    codes=[value for value in getattr(error,"args",())if type(value)is int and -100000<=value<=100000]
    if codes:result["numeric_error_code"]=codes[0]
    return result


TTS_ONLY_SCRIPT = r'''
$ErrorActionPreference='Stop'
[Console]::InputEncoding=New-Object System.Text.UTF8Encoding($false)
[Console]::OutputEncoding=New-Object System.Text.UTF8Encoding($false)
$synth=$null
$player=$null
$audioStream=$null
$stage='startup'
$timer=[System.Diagnostics.Stopwatch]::StartNew()
$result=@{status='unavailable'}
try {
    $request=[Console]::In.ReadToEnd() | ConvertFrom-Json
    $stage='tts_init'
    if ($request.audio_base64) {
        $bytes=[Convert]::FromBase64String([string]$request.audio_base64)
        $audioStream=[System.IO.MemoryStream]::new($bytes)
        $player=[System.Media.SoundPlayer]::new($audioStream)
        $player.Load()
        $stage='tts_wait'
        $player.PlaySync()
        $result.status='completed';$stage='complete'
    } else {
        Add-Type -AssemblyName System.Speech
        $culture=[System.Globalization.CultureInfo]::GetCultureInfo([string]$request.language)
        $synth=New-Object System.Speech.Synthesis.SpeechSynthesizer
        $voice=$synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -eq $culture.Name } | Select-Object -First 1
        if($null -eq $voice){throw 'Matching local voice unavailable'}
        $synth.SelectVoice($voice.VoiceInfo.Name)
        $stage='tts_wait'
        $prompt=$synth.SpeakAsync([string]$request.question)
        while(-not $prompt.IsCompleted -and $timer.Elapsed.TotalSeconds -lt $request.timeout_seconds){
            Start-Sleep -Milliseconds 30
        }
        if($prompt.IsCompleted){$result.status='completed';$stage='complete'}
        else {$result.status='timeout'}
    }
} catch {$result.status='unavailable'}
finally {
    if($null -ne $player){$player.Stop();$player.Dispose()}
    if($null -ne $audioStream){$audioStream.Dispose()}
    if($null -ne $synth){$synth.SpeakAsyncCancelAll();$synth.Dispose()}
}
$result.stage=$stage
$result.elapsed_ms=$timer.Elapsed.TotalMilliseconds
[Console]::Out.Write(($result | ConvertTo-Json -Compress))
'''


def validate_question_wav(wav_bytes,max_seconds=8.):
    """Validate a bounded cached question without sound, models or hardware."""
    if not isinstance(wav_bytes,bytes) or not 44<=len(wav_bytes)<=400000:
        raise ValueError("Invalid bounded question WAV")
    if not _finite(max_seconds) or not 0<max_seconds<=8:
        raise ValueError("Invalid cached question duration bound")
    with wave.open(io.BytesIO(wav_bytes),"rb") as source:
        if (source.getnchannels()!=1 or source.getsampwidth()!=2 or source.getframerate()!=24000 or
                source.getcomptype()!="NONE" or not 0<source.getnframes()/24000<=max_seconds):
            raise ValueError("Cached questions require <=8s mono 24kHz PCM16")
        frames=source.getnframes()
        if len(source.readframes(frames+1))!=frames*2:
            raise ValueError("Truncated question WAV")
        return frames/24000


def speak_local(question,language="zh-CN",*,enable=False,timeout_seconds=10.,tts_runner=None,wav_bytes=None):
    """Bounded local SAPI or exact cached-WAV playback. Never opens a mic."""
    if language not in VOICE_LANGUAGES:raise ValueError("Unsupported local TTS language")
    if not _finite(timeout_seconds) or not 0<timeout_seconds<=15:raise ValueError("TTS timeout must be <=15 seconds")
    if enable is not True:return {"status":"disabled","no_audio_saved":True,"api_calls":0}
    if not isinstance(question,str) or not 1<=len(question)<=240:raise ValueError("A bounded question is required")
    runner=subprocess.run if tts_runner is None else tts_runner
    payload={"question":question,"language":language,"timeout_seconds":max(.01,timeout_seconds-.5)}
    if wav_bytes is not None:
        try:
            duration=validate_question_wav(wav_bytes)
            if duration>timeout_seconds-.5:
                return {"status":"unavailable","reason":"cached_audio_exceeds_deadline","api_calls":0}
            payload["audio_base64"]=base64.b64encode(wav_bytes).decode("ascii")
        except (ValueError,TypeError,EOFError,wave.Error):
            return {"status":"unavailable","reason":"invalid_cached_question_wav","api_calls":0}
    try:
        completed=runner(["powershell.exe","-NoProfile","-NonInteractive","-Command",TTS_ONLY_SCRIPT],
            input=json.dumps(payload,ensure_ascii=True),
            encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout_seconds,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        if completed.returncode!=0 or len(completed.stdout)>2048:raise ValueError("Local TTS unavailable")
        value=json.loads(completed.stdout)
        if not isinstance(value,dict) or value.get("status") not in ("completed","timeout","unavailable"):
            raise ValueError("Invalid local TTS result")
        result={"status":value["status"],"no_audio_saved":True,"api_calls":0,"language":language}
        result["voice_audio_source"]="cached_wav" if wav_bytes is not None else "system_sapi"
        if value.get("stage") in ("startup","tts_init","tts_wait","complete"):result["stage"]=value["stage"]
        if _finite(value.get("elapsed_ms")) and 0<=value["elapsed_ms"]<=20000:result["elapsed_ms"]=value["elapsed_ms"]
        return result
    except subprocess.TimeoutExpired:return {"status":"timeout","no_audio_saved":True,"api_calls":0}
    except (ValueError,TypeError,OSError):return {"status":"unavailable","no_audio_saved":True,"api_calls":0}


def _input_backend(sd, device):
    """Prefer only a unique WASAPI view of the default MME physical input.

    PortAudio's MME names can be truncated to 32 characters. A long matching
    prefix is a conservative inventory association, not a hardware-ID proof.
    Explicit devices are never replaced; unavailable/ambiguous metadata keeps
    the existing default, whose ADC gate must still pass before audio is used.
    """
    selected=device;info={};host="";reason="explicit_device" if device is not None else "default_unchanged"
    try:
        info=dict(sd.query_devices(device,"input"))
        host=str(sd.query_hostapis(info["hostapi"])["name"])
        if device is None and host.casefold()=="mme":
            prefix=str(info.get("name","")).strip().casefold()
            candidates=[]
            if len(prefix)>=20:
                for index,other in enumerate(sd.query_devices()):
                    other_host=str(sd.query_hostapis(other["hostapi"])["name"])
                    if (other.get("max_input_channels",0)>0 and "wasapi" in other_host.casefold()
                            and str(other.get("name","")).strip().casefold().startswith(prefix)):
                        candidates.append((index,dict(other),other_host))
            if len(candidates)==1:
                selected,info,host=candidates[0];reason="unique_default_mme_name_prefix_wasapi"
            elif len(candidates)>1:reason="ambiguous_default_mme_wasapi_match"
            else:reason="no_unique_default_mme_wasapi_match"
        if selected is None:
            index=getattr(getattr(sd,"default",None),"device",(None,None))[0]
            if type(index)is int and index>=0:selected=index
    except Exception:
        # A metadata failure must not select a different microphone.
        selected=device;info={};host="";reason="backend_metadata_unavailable"
    settings={};conversion="wasapi" in host.casefold()
    if conversion:
        # Conversion is a WASAPI stream option, never an MME argument or a
        # change to Windows' default device/sample rate/gain settings.
        settings["extra_settings"]=sd.WasapiSettings(auto_convert=True)
    metadata={"input_backend_selection":reason,"input_wasapi_auto_convert":conversion}
    if type(selected)is int and selected>=0:metadata["input_device_index"]=selected
    if host:metadata["input_hostapi"]=host
    if info.get("name"):metadata["input_device_name"]=str(info["name"])
    return selected,settings,metadata


def _backend_quality(value):
    """Bounded device/clock diagnostics only; no PCM or callback payloads."""
    if not isinstance(value,dict):return {}
    result={}
    for key in ("input_device_index","callback_blocks","callback_valid_adc_blocks","callback_invalid_adc_blocks",
                "post_start_callback_blocks","post_start_valid_adc_blocks","post_start_invalid_adc_blocks"):
        if type(value.get(key))is int and 0<=value[key]<=100000:result[key]=value[key]
    for key in ("input_hostapi","input_device_name","input_backend_selection"):
        text=value.get(key)
        if isinstance(text,str) and 1<=len(text)<=160 and all(ord(char)>=32 for char in text):result[key]=text
    for key in ("input_wasapi_auto_convert","resume_stream_clock_valid"):
        if type(value.get(key))is bool:result[key]=value[key]
    lag=value.get("last_callback_adc_lag_ms")
    if _finite(lag) and -10000<=lag<=60000:result["last_callback_adc_lag_ms"]=lag
    return result


class _SoundDeviceFrames:
    def __init__(self,*,sample_rate,block_frames,device):
        self.sample_rate=sample_rate;self.block_frames=block_frames;self.device=device
        self._frames=queue.Queue(maxsize=64);self.dropped_blocks=0;self.stream_status_count=0;self._stream=None
        self.failure_stage="stream_open"
        self._gate_lock=threading.RLock();self._accept_frames=True;self._accept_after=None
        self.adc_gate_dropped_blocks=0;self.adc_gate_missing_blocks=0
        self._backend={};self._clock_diagnostics={"callback_blocks":0,"callback_valid_adc_blocks":0,
            "callback_invalid_adc_blocks":0,"post_start_callback_blocks":0,"post_start_valid_adc_blocks":0,
            "post_start_invalid_adc_blocks":0,"resume_stream_clock_valid":False}

    def __enter__(self):
        import sounddevice as sd
        selected,settings,self._backend=_input_backend(sd,self.device)
        def callback(data,frames,timing,status):
            with self._gate_lock:
                adc=getattr(timing,"inputBufferAdcTime",None)
                valid_adc=_finite(adc) and adc>0
                self._clock_diagnostics["callback_blocks"]+=1
                self._clock_diagnostics["callback_valid_adc_blocks" if valid_adc else "callback_invalid_adc_blocks"]+=1
                current=getattr(timing,"currentTime",None)
                if valid_adc and _finite(current) and current>0:
                    self._clock_diagnostics["last_callback_adc_lag_ms"]=(current-adc)*1000
                # Prepared capture discards all question/TTS-period PCM.
                if not self._accept_frames:return
                if self._accept_after is not None:
                    self._clock_diagnostics["post_start_callback_blocks"]+=1
                    self._clock_diagnostics["post_start_valid_adc_blocks" if valid_adc else "post_start_invalid_adc_blocks"]+=1
                    if not valid_adc:
                        self.adc_gate_missing_blocks+=1;return
                    # PaStream.time and inputBufferAdcTime share PortAudio's
                    # time base. Trim any pre-START portion of a queued block,
                    # rather than dropping post-START speech with that block.
                    # Sub-sample floating-point clock noise must not trim one
                    # additional genuine post-START sample.
                    offset=max(0,math.ceil((self._accept_after-adc)*self.sample_rate-1e-6))
                    if offset>=len(data):self.adc_gate_dropped_blocks+=1;return
                    data=data[offset:]
                if status:self.stream_status_count+=1
                try:self._frames.put_nowait(data.copy())
                except queue.Full:self.dropped_blocks+=1
        self._stream=sd.InputStream(samplerate=self.sample_rate,blocksize=self.block_frames,
            channels=1,dtype="int16",callback=callback,device=selected,**settings)
        self.failure_stage="stream_start"
        self._stream.start();return self

    def read(self,timeout):
        try:return self._frames.get(timeout=timeout)
        except queue.Empty:return None

    def signal_ready(self):
        # Called only by an explicitly enabled real capture with ready_tone.
        # The queue contains any pre-listen samples/the cue itself: discard
        # those before the activity gate starts, then calibrate fresh noise.
        import winsound
        winsound.Beep(880,80)
        while True:
            try:self._frames.get_nowait()
            except queue.Empty:break
        self.dropped_blocks=0;self.stream_status_count=0

    def pause_capture(self):
        with self._gate_lock:
            self._accept_frames=False
            while True:
                try:self._frames.get_nowait()
                except queue.Empty:break

    def resume_capture(self):
        with self._gate_lock:
            self.pause_capture()
            current=float(self._stream.time)
            self._clock_diagnostics["resume_stream_clock_valid"]=math.isfinite(current) and current>0
            if not math.isfinite(current) or current<=0:raise ValueError("PortAudio capture clock unavailable")
            self._accept_after=current
            self.dropped_blocks=0;self.stream_status_count=0
            self._accept_frames=True

    def diagnostics(self):
        with self._gate_lock:return _backend_quality({**self._backend,**self._clock_diagnostics})

    def __exit__(self,*errors):
        if self._stream is not None:
            try:self._stream.abort(ignore_errors=True)
            finally:self._stream.close(ignore_errors=True)


def _capture_inline(config,recorder=None,clock=time.monotonic,*,prepared_source=None,precalibrated_noise=None,
                    last_speech_frame=None):
    import numpy as np
    absolute_start=clock();start=absolute_start
    hard_deadline=absolute_start+_capture_deadline(config)
    deadline=hard_deadline
    factory=_SoundDeviceFrames if recorder is None else recorder
    calibration=[];noise_floor=0.;active_run=0;silence=0;seen=0;captured=[];voiced_samples=0
    total_frames=0;pre_roll=deque();pre_frames=0;peaks=[];detected=False;stop_reason="start_wait"
    previous_speech_frame=0
    calibration_frames=round(.12*SAMPLE_RATE);start_wait=config["start_wait_seconds"]
    if precalibrated_noise is not None:
        if not _finite(precalibrated_noise) or not 0<=precalibrated_noise<=1:
            return _result("capture_error",quality={"error_code":"invalid_prepared_noise"})
        noise_floor=float(precalibrated_noise);seen=calibration_frames
    max_frames=round(config["max_seconds"]*SAMPLE_RATE);pre_limit=round(.15*SAMPLE_RATE)
    min_voiced=round(.12*SAMPLE_RATE);silence_limit=round(config["silence_after_seconds"]*SAMPLE_RATE)
    source=None;opened_source=None;dropped=0;stream_status=0;tone_delivered=False;stage="recorder_construct"
    try:
        opened_source=(prepared_source if prepared_source is not None else
            factory(sample_rate=SAMPLE_RATE,block_frames=BLOCK_FRAMES,device=config["device"]))
        stage="stream_open"
        with (nullcontext(opened_source) if prepared_source is not None else opened_source) as source:
            if config.get("ready_tone"):
                # Synthetic fixtures can implement this without any hardware.
                # Never call a real cue for an injected recorder lacking it.
                if hasattr(source,"signal_ready"):
                    stage="ready_tone"
                    source.signal_ready();tone_delivered=True
            start=clock()  # Initial-answer wait begins AFTER driver/cue readiness.
            deadline=min(hard_deadline,start+config["max_seconds"]+config["start_wait_seconds"])
            while clock()<deadline:
                if not detected and clock()-start>=start_wait:
                    # A user who starts just before six seconds must be
                    # allowed to finish the existing 120ms onset check. This
                    # is not an extra listening turn or a longer reply cap.
                    if not active_run or clock()-start>=start_wait+min_voiced/SAMPLE_RATE:break
                stage="read"
                block=source.read(timeout=min(.1,max(.001,deadline-clock())))
                if block is None:continue
                stage="validate_pcm"
                if (not isinstance(block,np.ndarray) or block.dtype!=np.int16 or
                        block.ndim not in (1,2) or block.ndim==2 and block.shape[1]!=1 or
                        not 0<len(block)<=4*BLOCK_FRAMES):
                    raise ValueError("Invalid mono PCM16 block")
                stage="vad"
                samples=block.reshape(-1).copy();count=len(samples);total_frames+=count
                floating=samples.astype(np.float64)/32768.
                centered=floating-floating.mean()
                rms=float(np.sqrt(np.mean(centered*centered)));peaks.append(rms)
                # Constant initial fan/DC noise becomes a noise floor, rather
                # than automatically meaning speech. Immediate speech during
                # calibration can be missed; this is an explicit heuristic.
                if seen<calibration_frames:
                    calibration.append(rms);noise_floor=float(np.median(calibration))
                    seen+=count
                    pre_roll.append(samples);pre_frames+=count
                    continue
                threshold=max(config["energy_threshold"],noise_floor*3.)
                acoustic_activity=rms>=threshold
                if last_speech_frame is not None:
                    speech_frame=last_speech_frame()
                    if not detected:
                        pre_roll.append(samples);pre_frames+=count
                        while pre_frames>pre_limit+round(.4*SAMPLE_RATE) and pre_roll:
                            pre_frames-=len(pre_roll.popleft())
                        active_run=active_run+count if acoustic_activity else 0
                        if not speech_frame:continue
                        detected=True;captured=list(pre_roll);seen=pre_frames;voiced_samples=min_voiced
                    else:
                        captured.append(samples);seen+=count
                        voiced_samples+=min(count,max(0,speech_frame-previous_speech_frame))
                    previous_speech_frame=speech_frame
                    silence=total_frames-speech_frame
                    if seen>=max_frames:stop_reason="max_audio_duration";break
                    if silence>=silence_limit:stop_reason="ending_silence";break
                    continue
                if not detected:
                    pre_roll.append(samples);pre_frames+=count
                    while pre_frames>pre_limit+min_voiced and pre_roll:
                        pre_frames-=len(pre_roll.popleft())
                    active_run=active_run+count if acoustic_activity else 0
                    if not acoustic_activity:noise_floor=.95*noise_floor+.05*rms
                    if active_run<min_voiced:continue
                    detected=True;voiced_samples=active_run;captured=list(pre_roll);seen=sum(len(x)for x in captured)
                    silence=0
                else:
                    captured.append(samples);seen+=count
                    if acoustic_activity:voiced_samples+=count;silence=0
                    else:silence+=count
                if seen>=max_frames:stop_reason="max_audio_duration";break
                if silence>=silence_limit:stop_reason="ending_silence";break
        dropped=int(getattr(source,"dropped_blocks",0));stream_status=int(getattr(source,"stream_status_count",0))
    except Exception as error:
        if stage=="stream_open":stage=getattr(opened_source,"failure_stage",stage)
        return _result("capture_error",quality={"vad_method":VAD_VERSION,"error_code":"local_capture_unavailable",
            "audio_activity_is_not_proof_of_speech":True,
            "total_deadline_seconds":_capture_deadline(config),
            **_error_quality(error,stage)})
    quality={"vad_method":VAD_VERSION,"audio_activity_is_not_proof_of_speech":True,
        "non_speech_noise_possible":True,"initial_calibration_seconds":0. if prepared_source is not None else .12,
        "noise_rms":round(noise_floor,6),"activity_rms_threshold":round(max(config["energy_threshold"],noise_floor*3.),6),
        "answer_start_wait_seconds":float(start_wait),
        "peak_block_rms":round(max(peaks,default=0.),6),"observed_audio_seconds":round(total_frames/SAMPLE_RATE,4),
        "voiced_activity_seconds":round(voiced_samples/SAMPLE_RATE,4),"stop_reason":stop_reason,
        "dropped_blocks":dropped,"stream_status_count":stream_status,
        "ready_tone_requested":config.get("ready_tone",False),"ready_tone_delivered":tone_delivered,
        "total_deadline_seconds":_capture_deadline(config)}
    if last_speech_frame is not None:
        quality.update(vad_method="silero_onnx", audio_activity_is_not_proof_of_speech=True)
    if callable(getattr(source,"diagnostics",None)):quality.update(_backend_quality(source.diagnostics()))
    if prepared_source is not None:
        quality.update(capture_start_mode="prepared_device",noise_calibration_before_tts=True,tts_audio_retained=False,
            adc_gate_dropped_blocks=int(getattr(prepared_source,"adc_gate_dropped_blocks",0)),
            adc_gate_missing_blocks=int(getattr(prepared_source,"adc_gate_missing_blocks",0)))
    if dropped or stream_status or quality.get("adc_gate_missing_blocks",0):
        return _result("capture_error",speech_detected=detected,quality=quality)
    if not detected:return _result("no_speech",quality=quality)
    samples=np.concatenate(captured)[:max_frames]
    # Retain only 150 ms of final quiet context instead of uploading all 600 ms.
    if stop_reason=="ending_silence":samples=samples[:max(1,len(samples)-silence+round(.15*SAMPLE_RATE))]
    clipping=float(np.mean(np.abs(samples.astype(np.int32))>=32760))
    quality["clipped_sample_fraction"]=round(clipping,6)
    if clipping>.20:return _result("clipped",speech_detected=True,quality=quality)
    if voiced_samples<min_voiced:return _result("too_short",speech_detected=True,quality=quality)
    output=io.BytesIO()
    try:
        with wave.open(output,"wb")as wav:
            wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(SAMPLE_RATE)
            wav.writeframes(samples.astype("<i2",copy=False).tobytes())
    except Exception as error:
        return _result("capture_error",speech_detected=True,quality={**quality,**_error_quality(error,"encode_wav")})
    return _result("captured",wav_bytes=output.getvalue(),duration_seconds=round(len(samples)/SAMPLE_RATE,4),
        speech_detected=True,quality=quality)


def _decode_child_result(value, max_audio_seconds=MAX_AUDIO_SECONDS):
    if not isinstance(value,dict) or value.get("status") not in ("captured","no_speech","too_short","clipped","capture_error"):
        return _result("capture_error",quality={"error_code":"invalid_capture_result"})
    audio=None
    if value["status"]=="captured":
        try:
            if value.get("speech_detected") is not True:raise ValueError("No activity gate")
            audio=base64.b64decode(value["wav_base64"],validate=True)
            if len(audio)>44+round(max_audio_seconds*SAMPLE_RATE)*2:raise ValueError("Oversized audio")
            with wave.open(io.BytesIO(audio),"rb")as wav:
                if (wav.getnchannels()!=1 or wav.getsampwidth()!=2 or wav.getframerate()!=SAMPLE_RATE or
                        wav.getcomptype()!="NONE" or not 0<wav.getnframes()<=max_audio_seconds*SAMPLE_RATE):
                    raise ValueError("Unexpected audio format")
                duration=wav.getnframes()/SAMPLE_RATE
                if len(wav.readframes(wav.getnframes()))!=wav.getnframes()*2:raise ValueError("Truncated audio")
        except (ValueError,KeyError,TypeError,EOFError,wave.Error) as error:
            return _result("capture_error",quality={"error_code":"invalid_capture_audio",**_error_quality(error,"decode_wav")})
    else:duration=0.
    raw_quality=value.get("quality") or {};quality={}
    if isinstance(raw_quality,dict):
        quality.update(_backend_quality(raw_quality))
        for key in ("noise_rms","activity_rms_threshold","peak_block_rms","observed_audio_seconds",
                "voiced_activity_seconds","initial_calibration_seconds","clipped_sample_fraction",
                "dropped_blocks","stream_status_count","total_deadline_seconds",
                "adc_gate_dropped_blocks","adc_gate_missing_blocks","answer_start_wait_seconds"):
            if _finite(raw_quality.get(key)) and 0<=raw_quality[key]<=100000:quality[key]=raw_quality[key]
        for key in ("audio_activity_is_not_proof_of_speech","non_speech_noise_possible",
                    "ready_tone_requested","ready_tone_delivered","noise_calibration_before_tts","tts_audio_retained"):
            if type(raw_quality.get(key))is bool:quality[key]=raw_quality[key]
        if raw_quality.get("vad_method")==VAD_VERSION:quality["vad_method"]=VAD_VERSION
        if raw_quality.get("stop_reason")in("start_wait","max_audio_duration","ending_silence"):
            quality["stop_reason"]=raw_quality["stop_reason"]
        if raw_quality.get("error_code")=="local_capture_unavailable":quality["error_code"]="local_capture_unavailable"
        if raw_quality.get("capture_start_mode")=="prepared_device":quality["capture_start_mode"]="prepared_device"
        if raw_quality.get("failure_stage")in CAPTURE_STAGES:quality["failure_stage"]=raw_quality["failure_stage"]
        error_type=raw_quality.get("error_type")
        if isinstance(error_type,str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,119}",error_type):quality["error_type"]=error_type
        code=raw_quality.get("numeric_error_code")
        if type(code)is int and -100000<=code<=100000:quality["numeric_error_code"]=code
    return _result(value["status"],wav_bytes=audio,duration_seconds=round(duration,4),
        speech_detected=value.get("speech_detected") is True,quality=quality)


def capture_bounded(*,enable=False,max_seconds=5.,start_wait_seconds=6.,silence_after_seconds=.6,
                    energy_threshold=.012,device=None,ready_tone=False,recorder=None,
                    clock=time.monotonic,process_runner=None,local_only=False):
    """Capture ONE explicitly enabled answer. Audio <=5s; complete worker <=13s.

    Silence/invalid capture never yields uploadable bytes. The production
    process is terminated at its deadline even if a device driver blocks.
    Initial noise calibration can miss immediate speech; this is not a VAD
    model or proof that detected activity was human speech.
    """
    max_audio = LOCAL_MAX_AUDIO_SECONDS if local_only is True else MAX_AUDIO_SECONDS
    max_silence = 2.4 if local_only is True else 1.
    if (not _finite(max_seconds) or not .12<=max_seconds<=max_audio or
            not _finite(start_wait_seconds) or not .12<=start_wait_seconds<=6 or
            not _finite(silence_after_seconds) or not .1<=silence_after_seconds<=max_silence or
            not _finite(energy_threshold) or not .0005<=energy_threshold<=.5 or
            type(ready_tone)is not bool or
            device is not None and not (type(device)is int and device>=-1 or
                isinstance(device,str) and 1<=len(device)<=160)):
        raise ValueError("Invalid bounded PCM capture settings")
    if enable is not True:return _result("disabled")
    config={"max_seconds":float(max_seconds),"start_wait_seconds":float(start_wait_seconds),
        "silence_after_seconds":float(silence_after_seconds),"energy_threshold":float(energy_threshold),
        "device":device,"ready_tone":ready_tone}
    if local_only is True:
        config["local_only"] = True
    if recorder is not None:return _capture_inline(config,recorder=recorder,clock=clock)
    runner=subprocess.run if process_runner is None else process_runner
    stage="worker_launch"
    try:
        completed=runner([sys.executable,str(Path(__file__).resolve()),"--internal-capture"],
            input=json.dumps({**config,"enable":True}),encoding="utf-8",stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,timeout=_capture_deadline(config),
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        stage="worker_result"
        if completed.returncode!=0 or len(completed.stdout)>_capture_message_limit(config):raise ValueError("Capture worker failed")
        return _decode_child_result(json.loads(completed.stdout),max_audio_seconds=max_seconds)
    except subprocess.TimeoutExpired as error:
        return _result("timeout",quality={"error_code":"capture_hard_deadline",**_error_quality(error,"worker_deadline")})
    except (OSError,ValueError,TypeError) as error:
        return _result("capture_error",quality={"error_code":"capture_worker_unavailable",**_error_quality(error,stage)})


class PreparedCaptureHandle:
    """One explicitly enabled, pre-initialized microphone; never a listener.

    wait_ready() finishes device setup/calibration BEFORE TTS. While awaiting
    capture(), incoming PCM is discarded. capture() uses that same device and
    noise floor, once, without a new process or post-question calibration.
    A 3s setup bound, 12s START bound and <=13s capture bound clean up the child.
    """
    def __init__(self,config,*,enable=False,popen_factory=None):
        self._config=dict(config);self._lock=threading.RLock();self._cleanup_lock=threading.Lock()
        self._ready=threading.Event();self._capture_started=threading.Event();self._done=threading.Event()
        self._process=None;self._reader=None;self._watcher=None;self._closed=False;self._used=False
        self._status="preparing" if enable is True else "disabled";self._result=None;self._prepare_quality={}
        self._capture_timeout=_capture_deadline(config)
        if enable is not True:
            self._result=_result("disabled");self._ready.set();self._done.set();return
        factory=subprocess.Popen if popen_factory is None else popen_factory
        try:
            self._process=factory([sys.executable,str(Path(__file__).resolve()),"--internal-prepared-capture"],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
                text=True,encoding="utf-8",bufsize=1,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            self._process.stdin.write(json.dumps({**config,"enable":True})+"\n");self._process.stdin.flush()
            self._reader=threading.Thread(target=self._read_messages,name="FocusBuddyPreparedAudioReader",daemon=True)
            self._watcher=threading.Thread(target=self._watch_deadlines,name="FocusBuddyPreparedAudioDeadline",daemon=True)
            self._reader.start();self._watcher.start()
        except Exception as error:self._fail("capture_error","prepared_worker_unavailable",error)

    def _terminate(self):
        with self._cleanup_lock:
            process=self._process
            if process is None:return
            try:
                if process.poll()is None:
                    process.terminate()
                    try:process.wait(timeout=.25)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=.25)
            except (OSError,subprocess.TimeoutExpired):pass
            for pipe in (getattr(process,"stdin",None),getattr(process,"stdout",None)):
                try:
                    if pipe is not None:pipe.close()
                except (OSError,ValueError):pass

    def _fail(self,status,reason,error=None):
        with self._lock:
            if self._done.is_set():return
            quality={"error_code":reason,"capture_start_mode":"prepared_device"}
            if error is not None:quality.update(_error_quality(error,"worker_result"))
            self._status=status;self._result=_result(status,quality=quality)
            self._ready.set();self._done.set();self._capture_started.set()
        self._terminate()

    def _read_messages(self):
        try:
            while not self._done.is_set():
                limit = _capture_message_limit(self._config)
                line=self._process.stdout.readline(limit+1)
                if not line or len(line)>limit:raise ValueError("Prepared capture ended without a bounded result")
                value=json.loads(line)
                if not isinstance(value,dict):raise ValueError("Invalid prepared capture message")
                if value.get("event")=="prepared" and value.get("status")=="ready":
                    noise=value.get("noise_rms")
                    if not _finite(noise) or not 0<=noise<=1:raise ValueError("Invalid calibration metadata")
                    with self._lock:
                        if self._closed:return
                        if self._status!="preparing":raise ValueError("Duplicate readiness message")
                        self._status="ready";self._prepare_quality={"noise_rms":float(noise),
                            "noise_calibration_before_tts":True,"tts_audio_retained":False}
                        self._prepare_quality.update(_backend_quality(value.get("backend_quality")))
                        self._ready.set()
                elif value.get("event")=="result":
                    result=_decode_child_result(value.get("result"),max_audio_seconds=self._config["max_seconds"])
                    with self._lock:
                        if self._closed:return
                        if result["status"]=="captured" and not self._used:
                            raise ValueError("Audio arrived before explicit START")
                        self._result=result;self._status=result["status"];self._done.set();self._ready.set()
                    return
                else:raise ValueError("Unexpected prepared capture message")
        except Exception as error:self._fail("capture_error","prepared_protocol_unavailable",error)

    def _watch_deadlines(self):
        if not self._ready.wait(3.):self._fail("timeout","prepare_deadline");return
        if self._done.is_set():return
        if not self._capture_started.wait(12.):self._fail("timeout","await_start_deadline");return
        if self._done.is_set():return
        if not self._done.wait(self._capture_timeout):self._fail("timeout","prepared_capture_deadline")

    def prepare_status(self):
        with self._lock:
            return {"status":self._status,"ready":self._status=="ready","used":self._used,
                "quality":{**self._prepare_quality,**(self._result or {}).get("quality",{})},
                "no_audio_saved":True,"api_calls":0}

    def wait_ready(self,timeout_seconds=3.):
        if not _finite(timeout_seconds) or not 0<timeout_seconds<=3:
            raise ValueError("Preparation wait must be positive and at most three seconds")
        if not self._ready.wait(timeout_seconds):self._fail("timeout","prepare_deadline")
        return self.prepare_status()

    def capture(self):
        state=self.wait_ready()
        with self._lock:
            if self._closed:return _result("closed")
            if self._used:return _result("capture_error",quality={"error_code":"capture_already_used"})
            if state["status"]!="ready":return dict(self._result or _result(state["status"]))
            self._used=True;self._status="capturing";self._capture_started.set()
        try:
            self._process.stdin.write('{"command":"capture"}\n');self._process.stdin.flush()
        except Exception as error:self._fail("capture_error","prepared_start_unavailable",error)
        if not self._done.wait(self._capture_timeout+.05):self._fail("timeout","prepared_capture_deadline")
        with self._lock:return dict(self._result or _result("capture_error"))

    def close(self):
        with self._lock:
            self._closed=True;self._status="closed"
            if self._result is not None:self._result["wav_bytes"]=None
            if not self._done.is_set():self._result=_result("closed")
            self._ready.set();self._done.set();self._capture_started.set()
        self._terminate()
        return {"status":"closed","no_audio_saved":True,"api_calls":0}


def prepare_capture_bounded(*,enable=False,max_seconds=5.,start_wait_seconds=6.,silence_after_seconds=.6,
                            energy_threshold=.012,device=None,ready_tone=False,popen_factory=None,local_only=False):
    """Prepare ONE authorized answer before speaking; no hardware by default.

    Invoke wait_ready(), then TTS, then capture(), finally close(). Prepared
    capture has no cue or new calibration after TTS. It may still incur the
    physical driver's input-buffer latency; this is not a zero-latency claim.
    """
    capture_bounded(enable=False,max_seconds=max_seconds,start_wait_seconds=start_wait_seconds,
        silence_after_seconds=silence_after_seconds,energy_threshold=energy_threshold,device=device,
        ready_tone=ready_tone,local_only=local_only)
    if ready_tone:raise ValueError("Prepared capture uses no ready tone; legacy capture can provide one")
    config={"max_seconds":float(max_seconds),"start_wait_seconds":float(start_wait_seconds),
        "silence_after_seconds":float(silence_after_seconds),"energy_threshold":float(energy_threshold),
        "device":device,"ready_tone":False}
    if local_only is True:
        config["local_only"] = True
    return PreparedCaptureHandle(config,enable=enable,popen_factory=popen_factory)


def _calibrate_background(source,clock=time.monotonic):
    import numpy as np
    deadline=clock()+1.5;needed=round(.12*SAMPLE_RATE);seen=0;energy=[]
    while seen<needed and clock()<deadline:
        block=source.read(timeout=.1)
        if block is None:continue
        if not isinstance(block,np.ndarray) or block.dtype!=np.int16 or block.ndim!=2 or block.shape[1]!=1:
            raise ValueError("Invalid calibration PCM")
        floating=block.reshape(-1).astype(np.float64)/32768.;floating-=floating.mean()
        energy.append(float(np.sqrt(np.mean(floating*floating))));seen+=len(block)
    if seen<needed:raise TimeoutError("Noise calibration unavailable")
    return float(np.median(energy))


def _internal_prepared_capture_main():
    value=json.loads(sys.stdin.readline(4096))
    if value.pop("enable",False)is not True:raise PermissionError("Explicit microphone enable is required")
    capture_bounded(enable=False,**value)
    if value.get("ready_tone"):raise ValueError("Prepared capture does not use a ready tone")
    try:
        with _SoundDeviceFrames(sample_rate=SAMPLE_RATE,block_frames=BLOCK_FRAMES,device=value["device"])as source:
            noise=_calibrate_background(source)
            source.pause_capture()  # discard all PCM while the parent speaks.
            sys.stdout.write(json.dumps({"event":"prepared","status":"ready","noise_rms":noise,
                "backend_quality":source.diagnostics()})+"\n");sys.stdout.flush()
            line=sys.stdin.readline(512)
            if not line:return
            command=json.loads(line)
            if command!={"command":"capture"}:raise ValueError("Only one explicit START is accepted")
            source.resume_capture()
            result=_capture_inline(value,prepared_source=source,precalibrated_noise=noise)
    except Exception as error:
        result=_result("capture_error",quality={"error_code":"prepared_capture_unavailable",**_error_quality(error,"stream_open")})
    audio=result.pop("wav_bytes")
    result["wav_base64"]=base64.b64encode(audio).decode("ascii") if audio is not None else None
    sys.stdout.write(json.dumps({"event":"result","result":result},allow_nan=False,separators=(",",":"))+"\n");sys.stdout.flush()


def _internal_capture_main():
    # Private RAM-only parent/child protocol, not a recording CLI. Never print
    # these bytes from application diagnostics; the parent consumes stdout.
    value=json.loads(sys.stdin.read(4096))
    if value.pop("enable",False)is not True:raise PermissionError("Explicit microphone enable is required")
    # Reuse public validation without starting a recursive child process.
    capture_bounded(enable=False,**value)
    result=_capture_inline(value)
    audio=result.pop("wav_bytes")
    result["wav_base64"]=base64.b64encode(audio).decode("ascii") if audio is not None else None
    sys.stdout.write(json.dumps(result,allow_nan=False,separators=(",",":")))


if __name__=="__main__":
    if sys.argv[1:]==["--internal-capture"]:_internal_capture_main()
    elif sys.argv[1:]==["--internal-prepared-capture"]:_internal_prepared_capture_main()
    else:raise SystemExit("Use the explicitly enabled Python interfaces; no automatic recording")
