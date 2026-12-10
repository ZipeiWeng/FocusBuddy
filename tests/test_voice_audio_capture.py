"""All capture/TTS is injected RAM data; no microphone, speaker, files or API."""
import base64
import io
import json
from pathlib import Path
import subprocess
import queue
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
import wave

import numpy as np

from data_collection.Camera.voice_audio_capture import (
    BLOCK_FRAMES,SAMPLE_RATE,TTS_ONLY_SCRIPT,VAD_VERSION,capture_bounded,speak_local,
    _SoundDeviceFrames,_capture_inline,prepare_capture_bounded,
)


class Clock:
    def __init__(self):self.now=0.
    def __call__(self):return self.now


class Frames:
    def __init__(self,blocks,clock,*,dropped=0,status=0):
        self.blocks=iter(blocks);self.clock=clock;self.closed=False;self.opened=False
        self.dropped_blocks=dropped;self.stream_status_count=status
    def __enter__(self):self.opened=True;return self
    def read(self,timeout):
        value=next(self.blocks,None)
        self.clock.now+=len(value)/SAMPLE_RATE if value is not None else timeout
        return value
    def __exit__(self,*errors):self.closed=True


def tone(seconds,amplitude=.08):
    count=round(seconds*SAMPLE_RATE)
    return np.round(np.sin(np.arange(count)*2*np.pi*230/SAMPLE_RATE)*amplitude*32767).astype(np.int16)


def chunks(values):
    return [values[index:index+BLOCK_FRAMES].reshape(-1,1)for index in range(0,len(values),BLOCK_FRAMES)]


def wav_bytes(seconds=.3,*,channels=1,rate=SAMPLE_RATE):
    stream=io.BytesIO()
    with wave.open(stream,"wb")as wav:
        wav.setnchannels(channels);wav.setsampwidth(2);wav.setframerate(rate)
        wav.writeframes(np.zeros((round(seconds*rate),channels),dtype="<i2").tobytes())
    return stream.getvalue()


class CaptureTests(unittest.TestCase):
    def capture(self,values,*,dropped=0,status=0,**settings):
        clock=Clock();source=Frames(chunks(values),clock,dropped=dropped,status=status);calls=[]
        def recorder(**options):calls.append(options);return source
        result=capture_bounded(enable=True,recorder=recorder,clock=clock,**settings)
        return result,source,calls,clock

    def test_disabled_defaults_never_construct_recorders_or_subprocesses(self):
        recorder=Mock();runner=Mock()
        self.assertEqual(capture_bounded(recorder=recorder,process_runner=runner)["status"],"disabled")
        recorder.assert_not_called();runner.assert_not_called()
        self.assertEqual(speak_local("hello",tts_runner=runner)["status"],"disabled")
        runner.assert_not_called()

    def test_opt_in_ready_tone_is_simulated_only_after_stream_start_and_does_not_remove_hard_bound(self):
        clock=Clock();order=[]
        class ReadyFrames(Frames):
            def __enter__(self):
                order.append("stream-start");clock.now+=.3;return super().__enter__()
            def signal_ready(self):order.append("ready-cue");clock.now+=.08
        values=np.concatenate([np.zeros(3200,np.int16),tone(.4),np.zeros(12800,np.int16)])
        source=ReadyFrames(chunks(values),clock)
        with patch.dict("sys.modules",{"winsound":None}):
            result=capture_bounded(enable=True,ready_tone=True,recorder=lambda **options:source,clock=clock)
        self.assertEqual(order,["stream-start","ready-cue"])
        self.assertEqual(result["status"],"captured")
        self.assertTrue(result["quality"]["ready_tone_delivered"])
        self.assertLessEqual(clock.now,12.)
        runner=Mock()
        self.assertEqual(capture_bounded(ready_tone=True,process_runner=runner)["status"],"disabled")
        runner.assert_not_called()

    def test_one_bounded_answer_is_pcm16_mono16k_in_ram_and_ends_on_silence(self):
        values=np.concatenate([np.zeros(3200,np.int16),tone(.4),np.zeros(12800,np.int16)])
        with patch("builtins.open",side_effect=AssertionError("No audio file writes")):
            result,source,calls,clock=self.capture(values)
        self.assertEqual(result["status"],"captured")
        self.assertTrue(result["speech_detected"]);self.assertTrue(result["upload_eligible"])
        self.assertTrue(result["no_audio_saved"]);self.assertEqual(result["api_calls"],0)
        self.assertTrue(source.closed)
        self.assertLess(clock.now,2.)
        self.assertEqual(calls,[{"sample_rate":16000,"block_frames":320,"device":None}])
        with wave.open(io.BytesIO(result["wav_bytes"]),"rb")as wav:
            self.assertEqual((wav.getframerate(),wav.getnchannels(),wav.getsampwidth()),(16000,1,2))
            self.assertEqual(result["duration_seconds"],wav.getnframes()/16000)
        self.assertLess(result["duration_seconds"],1.)
        self.assertEqual(result["quality"]["stop_reason"],"ending_silence")
        self.assertTrue(result["quality"]["audio_activity_is_not_proof_of_speech"])

    def test_silence_dc_and_stable_initial_background_never_yield_uploadable_wav(self):
        for values in (np.zeros(48000,np.int16),np.full(48000,18000,np.int16),tone(3.,.06)):
            with self.subTest(values=values[:2]):
                result,source,_,clock=self.capture(values)
                self.assertEqual(result["status"],"no_speech")
                self.assertIsNone(result["wav_bytes"]);self.assertFalse(result["upload_eligible"])
                self.assertFalse(result["speech_detected"]);self.assertTrue(source.closed)
                self.assertLessEqual(clock.now,6.1)

    def test_short_impulse_does_not_count_as_a_spoken_answer(self):
        values=np.concatenate([np.zeros(3200,np.int16),tone(.02,.5),np.zeros(48000,np.int16)])
        result,_,_,_=self.capture(values)
        self.assertEqual(result["status"],"no_speech")
        self.assertIsNone(result["wav_bytes"])

    def test_audio_duration_is_hard_capped_without_continuous_listening(self):
        values=np.concatenate([np.zeros(3200,np.int16),tone(3.)])
        result,source,_,clock=self.capture(values,max_seconds=.5)
        self.assertEqual(result["status"],"captured")
        self.assertEqual(result["duration_seconds"],.5)
        self.assertEqual(result["quality"]["stop_reason"],"max_audio_duration")
        self.assertTrue(source.closed);self.assertLess(clock.now,1.)

    def test_bad_format_overflow_stream_error_or_clipping_cannot_be_uploaded(self):
        values=np.concatenate([np.zeros(3200,np.int16),tone(.4),np.zeros(12800,np.int16)])
        for settings in ({"dropped":1},{"status":1}):
            result,source,_,_=self.capture(values,**settings)
            self.assertEqual(result["status"],"capture_error");self.assertIsNone(result["wav_bytes"])
            self.assertTrue(source.closed)
        clipped=np.tile(np.array([-32768,32767],np.int16),3200)
        result,_,_,_=self.capture(np.concatenate([np.zeros(3200,np.int16),clipped,np.zeros(12800,np.int16)]))
        self.assertEqual(result["status"],"clipped");self.assertIsNone(result["wav_bytes"])
        clock=Clock();source=Frames([np.zeros((320,1),np.float32)],clock)
        result=capture_bounded(enable=True,recorder=lambda **kwargs:source,clock=clock)
        self.assertEqual(result["status"],"capture_error");self.assertTrue(source.closed)

    def test_invalid_duration_or_device_settings_are_rejected_without_hardware(self):
        for options in ({"max_seconds":6},{"start_wait_seconds":6.01},{"silence_after_seconds":0},
                {"energy_threshold":float("nan")},{"device":True}):
            with self.subTest(options=options),self.assertRaises(ValueError):capture_bounded(**options)

    def test_production_capture_is_an_owned_deadlined_ram_only_process(self):
        audio=wav_bytes(.3);calls=[]
        def runner(args,**options):
            calls.append((args,options))
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"captured",
                "speech_detected":True,"wav_base64":base64.b64encode(audio).decode(),
                "quality":{"vad_method":VAD_VERSION,"non_speech_noise_possible":True,"private":"must-not-retain"}}))
        result=capture_bounded(enable=True,process_runner=runner)
        self.assertEqual(result["wav_bytes"],audio);self.assertTrue(result["upload_eligible"])
        args,options=calls[0]
        self.assertEqual(args[-1],"--internal-capture")
        self.assertTrue(Path(args[-2]).is_absolute())
        self.assertEqual(options["timeout"],13)
        self.assertTrue(json.loads(options["input"])["enable"])
        self.assertFalse(json.loads(options["input"])["ready_tone"])
        self.assertNotIn("shell",options);self.assertNotIn("private",result["quality"])

    def test_five_second_ready_answer_wait_is_allowed_with_twelve_second_total_cap(self):
        values=np.concatenate([np.zeros(round(3.*SAMPLE_RATE),np.int16),tone(.4),np.zeros(12800,np.int16)])
        result,source,_,clock=self.capture(values,start_wait_seconds=5.)
        self.assertEqual(result["status"],"captured")
        self.assertTrue(source.closed);self.assertLess(result["duration_seconds"],5.)
        self.assertLessEqual(clock.now,12.)
        self.assertEqual(result["quality"]["total_deadline_seconds"],12.)
        calls=[]
        def runner(args,**options):
            calls.append(options)
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"no_speech","speech_detected":False}))
        result=capture_bounded(enable=True,start_wait_seconds=5.,process_runner=runner)
        self.assertEqual(calls[0]["timeout"],12)
        self.assertEqual(result["status"],"no_speech")

    def test_failed_or_malformed_child_audio_retains_no_uploadable_bytes(self):
        bad_results=[{"status":"captured","speech_detected":False,"wav_base64":base64.b64encode(wav_bytes()).decode()},
            {"status":"captured","speech_detected":True,"wav_base64":"not-valid!"},
            {"status":"captured","speech_detected":True,"wav_base64":base64.b64encode(wav_bytes(channels=2)).decode()},
            {"status":"captured","speech_detected":True,"wav_base64":base64.b64encode(wav_bytes(seconds=5.1)).decode()}]
        for value in bad_results:
            runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps(value)))
            result=capture_bounded(enable=True,process_runner=runner)
            self.assertEqual(result["status"],"capture_error");self.assertIsNone(result["wav_bytes"])
        runner=Mock(side_effect=subprocess.TimeoutExpired("static-capture",7))
        result=capture_bounded(enable=True,process_runner=runner)
        self.assertEqual(result["status"],"timeout");self.assertFalse(result["upload_eligible"])
        self.assertEqual(result["quality"]["failure_stage"],"worker_deadline")
        self.assertEqual(result["quality"]["error_type"],"TimeoutExpired")

    def test_capture_error_diagnostics_expose_only_fixed_stage_type_and_numeric_code(self):
        class PortAudioError(Exception):pass
        def recorder(**options):raise PortAudioError("private device/path/answer",-9997)
        result=capture_bounded(enable=True,recorder=recorder)
        self.assertEqual(result["quality"]["failure_stage"],"recorder_construct")
        self.assertEqual(result["quality"]["error_type"],"PortAudioError")
        self.assertEqual(result["quality"]["numeric_error_code"],-9997)
        self.assertNotIn("private device",json.dumps(result))
        clock=Clock();source=Frames([np.zeros((320,1),np.float32)],clock)
        result=capture_bounded(enable=True,recorder=lambda **options:source,clock=clock)
        self.assertEqual(result["quality"]["failure_stage"],"validate_pcm")
        self.assertEqual(result["quality"]["error_type"],"ValueError")
        wire={"status":"capture_error","speech_detected":False,"quality":{
            "failure_stage":"stream_start","error_type":"PortAudioError","numeric_error_code":-9997,
            "exception_message":"private-device-name","audio_path":"private.wav"}}
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps(wire)))
        result=capture_bounded(enable=True,process_runner=runner)
        self.assertEqual(result["quality"]["failure_stage"],"stream_start")
        self.assertEqual(result["quality"]["numeric_error_code"],-9997)
        self.assertNotIn("private-device-name",json.dumps(result))
        self.assertNotIn("audio_path",result["quality"])


class TtsOnlyTests(unittest.TestCase):
    def test_local_speech_waits_for_prompt_and_never_contains_asr_or_microphone_access(self):
        calls=[];question="hello; $(Start-Process calc)"
        def runner(args,**options):
            calls.append((args,options))
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"completed","stage":"complete","elapsed_ms":1000}))
        result=speak_local(question,language="en-US",enable=True,tts_runner=runner)
        self.assertEqual(result["status"],"completed")
        args,options=calls[0]
        self.assertEqual(args[-1],TTS_ONLY_SCRIPT)
        self.assertNotIn(question," ".join(args))
        self.assertEqual(json.loads(options["input"])["language"],"en-US")
        self.assertEqual(json.loads(options["input"])["question"],question)
        self.assertIn("$prompt.IsCompleted",TTS_ONLY_SCRIPT)
        self.assertIn("$synth.Dispose()",TTS_ONLY_SCRIPT)
        for forbidden in ("SpeechRecognition","SetInputToDefaultAudioDevice",".Recognize("):
            self.assertNotIn(forbidden,TTS_ONLY_SCRIPT)
        self.assertNotIn("shell",options)

    def test_tts_unavailable_timeout_and_wrong_locale_fail_without_audio_side_effects(self):
        with self.assertRaises(ValueError):speak_local("hi",language="auto")
        runner=Mock(side_effect=subprocess.TimeoutExpired("static-tts",10))
        self.assertEqual(speak_local("hi",enable=True,tts_runner=runner)["status"],"timeout")
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout="invalid-json"))
        self.assertEqual(speak_local("hi",enable=True,tts_runner=runner)["status"],"unavailable")


class FakePreparedProcess:
    def __init__(self,*,ready=True,early_audio=False):
        self.lines=queue.Queue();self.writes=[];self.returncode=None;self.terminations=0;self.kills=0
        process=self
        class Input:
            def write(self,line):
                process.writes.append(json.loads(line))
                if len(process.writes)==1 and ready:
                    if early_audio:process.send_audio()
                    else:process.lines.put(json.dumps({"event":"prepared","status":"ready","noise_rms":.001})+"\n")
                elif json.loads(line)=={"command":"capture"}:process.send_audio()
            def flush(self):pass
            def close(self):pass
        class Output:
            def readline(self,size):return process.lines.get(timeout=3.)
            def close(self):process.lines.put("")
        self.stdin=Input();self.stdout=Output()
    def send_audio(self):
        self.lines.put(json.dumps({"event":"result","result":{"status":"captured","speech_detected":True,
            "wav_base64":base64.b64encode(wav_bytes()).decode(),"quality":{"capture_start_mode":"prepared_device",
            "noise_calibration_before_tts":True,"tts_audio_retained":False}}})+"\n")
        self.returncode=0
    def poll(self):return self.returncode
    def terminate(self):self.terminations+=1;self.returncode=-15;self.lines.put("")
    def kill(self):self.kills+=1;self.returncode=-9;self.lines.put("")
    def wait(self,timeout):return self.returncode


class PreparedCaptureTests(unittest.TestCase):
    def test_missing_adc_clock_is_capture_failure_rather_than_user_silence(self):
        clock=Clock();source=Frames(chunks(np.zeros(4*SAMPLE_RATE,np.int16)),clock)
        source.adc_gate_missing_blocks=1
        config={"max_seconds":5.,"start_wait_seconds":3.,"silence_after_seconds":.6,
            "energy_threshold":.012,"device":None,"ready_tone":False}
        result=_capture_inline(config,clock=clock,prepared_source=source,precalibrated_noise=.001)
        self.assertEqual(result["status"],"capture_error")
        self.assertFalse(result["upload_eligible"])
        self.assertFalse(result["speech_detected"])

    def test_disabled_preparation_never_launches_a_process_or_touches_hardware(self):
        factory=Mock()
        handle=prepare_capture_bounded(popen_factory=factory)
        self.assertEqual(handle.prepare_status()["status"],"disabled")
        self.assertEqual(handle.wait_ready()["status"],"disabled")
        self.assertEqual(handle.capture()["status"],"disabled")
        handle.close();handle.close();factory.assert_not_called()

    def test_one_prepared_device_waits_for_explicit_start_and_can_only_capture_once(self):
        process=FakePreparedProcess();factory=Mock(return_value=process)
        handle=prepare_capture_bounded(enable=True,start_wait_seconds=3.,popen_factory=factory)
        try:
            self.assertEqual(handle.wait_ready()["status"],"ready")
            self.assertEqual(len(process.writes),1)  # TTS period: no START/audio request.
            self.assertFalse(process.writes[0]["ready_tone"])
            self.assertNotIn("wav_bytes",handle.prepare_status())
            result=handle.capture()
            self.assertEqual(result["status"],"captured")
            self.assertEqual(result["quality"]["capture_start_mode"],"prepared_device")
            self.assertEqual(process.writes[1],{"command":"capture"})
            self.assertEqual(factory.call_count,1)
            self.assertEqual(factory.call_args.args[0][-1],"--internal-prepared-capture")
            self.assertNotIn("shell",factory.call_args.kwargs)
            self.assertEqual(handle.capture()["quality"]["error_code"],"capture_already_used")
        finally:handle.close();handle.close()
        self.assertIsNotNone(result["wav_bytes"])  # returned bytes belong to the caller.
        self.assertIsNone(handle._result["wav_bytes"])

    def test_prepare_timeout_closes_child_and_never_sends_start(self):
        process=FakePreparedProcess(ready=False)
        handle=prepare_capture_bounded(enable=True,popen_factory=Mock(return_value=process))
        self.assertEqual(handle.wait_ready(timeout_seconds=.02)["status"],"timeout")
        self.assertEqual(process.terminations,1)
        self.assertEqual(len(process.writes),1)
        self.assertIsNone(handle.capture()["wav_bytes"])
        handle.close()

    def test_audio_before_explicit_start_is_rejected_without_returning_pcm(self):
        process=FakePreparedProcess(early_audio=True)
        handle=prepare_capture_bounded(enable=True,popen_factory=Mock(return_value=process))
        try:
            self.assertEqual(handle.wait_ready()["status"],"capture_error")
            self.assertIsNone(handle.capture()["wav_bytes"])
            self.assertEqual(len(process.writes),1)
        finally:handle.close()

    def test_precalibrated_capture_keeps_immediate_first_speech_without_fresh_calibration(self):
        clock=Clock();values=np.concatenate([tone(.24),np.zeros(12800,np.int16)])
        source=Frames(chunks(values),clock)
        config={"max_seconds":5.,"start_wait_seconds":3.,"silence_after_seconds":.6,
            "energy_threshold":.012,"device":None,"ready_tone":False}
        result=_capture_inline(config,clock=clock,prepared_source=source,precalibrated_noise=.001)
        self.assertEqual(result["status"],"captured")
        self.assertEqual(result["quality"]["initial_calibration_seconds"],0.)
        self.assertTrue(result["quality"]["noise_calibration_before_tts"])
        self.assertFalse(source.closed)  # prepared-child context owns disposal.
        with wave.open(io.BytesIO(result["wav_bytes"]),"rb")as wav:
            audio=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2")
        np.testing.assert_array_equal(audio[:BLOCK_FRAMES],values[:BLOCK_FRAMES])

    def test_prepared_gate_discards_tts_and_trims_only_pre_start_part_using_portaudio_clock(self):
        stored={}
        class Stream:
            time=10.
            def __init__(self,**options):stored["callback"]=options["callback"]
            def start(self):pass
            def abort(self,**options):pass
            def close(self,**options):pass
        fake=SimpleNamespace(InputStream=Stream)
        with patch.dict("sys.modules",{"sounddevice":fake}):
            with _SoundDeviceFrames(sample_rate=16000,block_frames=320,device=None)as source:
                callback=stored["callback"]
                callback(np.full((320,1),100,np.int16),320,SimpleNamespace(inputBufferAdcTime=9.),False)
                source.pause_capture()
                callback(np.full((320,1),1234,np.int16),320,SimpleNamespace(inputBufferAdcTime=9.5),False)
                source.resume_capture()
                self.assertIsNone(source.read(0))
                values=np.concatenate([np.full(160,-123,np.int16),np.full(160,456,np.int16)]).reshape(-1,1)
                callback(values,320,SimpleNamespace(inputBufferAdcTime=9.99),False)
                recorded=source.read(0)
                self.assertEqual(len(recorded),160)
                self.assertTrue(np.all(recorded==456))
                self.assertIsNone(source.read(0))

    def test_prepared_capture_has_no_post_question_beep(self):
        with self.assertRaises(ValueError):prepare_capture_bounded(ready_tone=True)

    def test_closing_a_warm_device_before_question_answer_never_sends_start(self):
        process=FakePreparedProcess()
        handle=prepare_capture_bounded(enable=True,popen_factory=Mock(return_value=process))
        self.assertEqual(handle.wait_ready()["status"],"ready")
        handle.close();handle.close()
        self.assertEqual(process.terminations,1)
        self.assertEqual(len(process.writes),1)
        self.assertEqual(handle.prepare_status()["status"],"closed")
        self.assertEqual(handle.capture()["status"],"closed")

    def test_prepared_silence_does_not_yield_audio_or_upload_eligibility(self):
        clock=Clock();source=Frames(chunks(np.zeros(60000,np.int16)),clock)
        config={"max_seconds":5.,"start_wait_seconds":3.,"silence_after_seconds":.6,
            "energy_threshold":.012,"device":None,"ready_tone":False}
        result=_capture_inline(config,clock=clock,prepared_source=source,precalibrated_noise=.001)
        self.assertEqual(result["status"],"no_speech")
        self.assertIsNone(result["wav_bytes"])
        self.assertFalse(result["upload_eligible"])
        self.assertLessEqual(clock.now,3.1)


if __name__=="__main__":unittest.main()
