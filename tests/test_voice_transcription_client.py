"""Synthetic PCM and temporary audio-budget SQLite; NEVER network/key/audio I/O."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import io
import json
from pathlib import Path
import sqlite3
import struct
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch
import wave

import requests

from data_collection.Camera.voice_transcription_client import (
    API_URL, CONTRACT, MODEL, PROMPT, GENERAL_TRANSCRIPTION_KEYWORDS, BoundedAudioTranscriptionClient, validate_wav,
)


def wav(seconds=5., *, rate=16000, channels=1):
    stream=io.BytesIO()
    with wave.open(stream,"wb") as output:
        output.setnchannels(channels);output.setsampwidth(2);output.setframerate(rate)
        output.writeframes(b"\x00\x01"*round(seconds*rate)*channels)
    return stream.getvalue()


class Response:
    def __init__(self,body=None,status=200):
        self.status_code=status;self.closed=False;self.reads=0
        self.body=json.dumps(body if body is not None else {"text":"yes","languages":[{"code":"en"}],
            "usage":{"type":"duration","seconds":5}},ensure_ascii=False).encode()
    def iter_content(self,chunk_size=1024):
        self.reads+=1
        for start in range(0,len(self.body),chunk_size):yield self.body[start:start+chunk_size]
    @property
    def text(self):raise AssertionError("Never read/log an HTTP error body")
    def close(self):self.closed=True


def rows(path):
    with closing(sqlite3.connect(Path(path).as_uri()+"?mode=ro",uri=True)) as db:
        db.row_factory=sqlite3.Row
        return [dict(value) for value in db.execute("SELECT * FROM audio_requests ORDER BY stamp,rowid")]


class TranscriptionTests(unittest.TestCase):
    def setUp(self):
        self.no_session=patch("data_collection.Camera.voice_transcription_client.requests.Session",side_effect=AssertionError("No real HTTP in tests"))
        self.no_session.start();self.addCleanup(self.no_session.stop)

    def client(self,path,*,response=None,post=None,**kwargs):
        key=Mock(return_value="unit-secret-placeholder")
        post=post or Mock(return_value=response or Response())
        client=BoundedAudioTranscriptionClient(allow_cloud_audio=True,budget_path=path,post=post,key_loader=key,**kwargs)
        return client,key,post

    def test_default_disabled_silence_and_invalid_audio_do_not_create_ledger_or_read_key(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"audio"/"budget.sqlite3";key=Mock(side_effect=AssertionError("no key"));post=Mock(side_effect=AssertionError("no HTTP"))
            disabled=BoundedAudioTranscriptionClient(budget_path=path,key_loader=key,post=post)
            self.assertEqual(disabled.transcribe(wav(),speech_detected=True)["status"],"disabled")
            enabled=BoundedAudioTranscriptionClient(allow_cloud_audio=True,budget_path=path,key_loader=key,post=post)
            self.assertEqual(enabled.transcribe(wav(),speech_detected=False)["status"],"no_speech")
            for bad in (b"",b"not WAV",wav(5.01),wav(rate=8000),wav(channels=2),wav()+b"trailing hidden bytes"):
                self.assertEqual(enabled.transcribe(bad,speech_detected=True)["error_code"],"invalid_audio")
            self.assertFalse(path.parent.exists());key.assert_not_called();post.assert_not_called()

    def test_success_uses_fixed_multipart_languages_and_never_fabricates_confidence(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";response=Response({"text":"yes","languages":[{"code":"en"}],
                "confidence":.99,"usage":{"type":"duration","seconds":5}})
            client,key,post=self.client(path,response=response)
            result=client.transcribe(wav(),speech_detected=True)
            self.assertEqual(result["status"],"transcribed");self.assertIsNone(result["confidence"])
            self.assertTrue(result["speech_detected"]);self.assertEqual(result["provider_contract"],CONTRACT)
            self.assertEqual(result["source"],"openai_transcription")
            self.assertEqual(result["model"],"gpt-transcribe")
            self.assertEqual(result["languages"],[{"code":"en"}])
            self.assertTrue(result["billed_duration_known"]);self.assertTrue(result["cost_is_estimate"])
            self.assertAlmostEqual(result["budget_charge_usd"],.000375)
            self.assertTrue(response.closed);post.assert_called_once();key.assert_called_once()
            args=post.call_args
            self.assertEqual(args.args,(API_URL,))
            self.assertEqual(args.kwargs["files"]["file"],("answer.wav",wav(),"audio/wav"))
            fields=args.kwargs["data"]
            self.assertIn(("model",MODEL),fields);self.assertIn(("response_format","json"),fields)
            self.assertIn(("languages[]","zh"),fields);self.assertIn(("languages[]","en"),fields)
            self.assertNotIn("language",dict(fields));self.assertNotIn("keywords",dict(fields))
            self.assertEqual(dict(fields)["prompt"],PROMPT)
            self.assertNotIn("speaker",PROMPT);self.assertNotIn("circuit board",PROMPT)
            self.assertEqual(tuple(value for name,value in fields if name=="keywords[]"),GENERAL_TRANSCRIPTION_KEYWORDS)
            self.assertFalse(args.kwargs["allow_redirects"]);self.assertTrue(args.kwargs["verify"])
            self.assertLessEqual(args.kwargs["timeout"],12.)
            audit=rows(path)[0]
            self.assertEqual(audit["actual_known"],1);self.assertEqual(audit["attempted"],1)
            self.assertNotIn("unit-secret",str(audit));self.assertNotIn('"text"',str(audit))
            self.assertEqual(list(Path(temp).rglob("*.wav")),[])

    def test_general_keywords_cover_all_categories_and_never_rewrite_phonetic_output(self):
        from data_collection.Camera.camera_object_taxonomy import CLASSES
        from data_collection.Camera.recognition_voice_feedback import interpret_response
        hints=set(GENERAL_TRANSCRIPTION_KEYWORDS)
        for name,definition in CLASSES.items():
            self.assertIn(name.replace("_"," "),hints)
            self.assertIn(definition["label_zh"],hints)
        for word in ("yes","no","是","不是","speaker","扬声器","circuit board","电路板","bottle","水瓶"):
            self.assertIn(word,hints)
        sent=[]
        for raw_text in ("夕阳生气。","不是，是水瓶"):
            with self.subTest(raw_text=raw_text),TemporaryDirectory() as temp:
                path=Path(temp)/"budget.sqlite3"
                client,_,post=self.client(path,response=Response({"text":raw_text,"languages":[{"code":"zh"}],
                    "usage":{"type":"duration","seconds":2}}))
                result=client.transcribe(wav(1.33),speech_detected=True)
                self.assertEqual(result["text"],raw_text)
                self.assertIsNone(result["confidence"])
                self.assertAlmostEqual(result["budget_charge_usd"],.00015)
                sent.append(tuple(value for key,value in post.call_args.kwargs["data"] if key=="keywords[]"))
        self.assertEqual(sent[0],sent[1])
        self.assertEqual(interpret_response("夕阳生气。","speaker"),("unheard",None))

    def test_missing_or_token_usage_keeps_full_reservation(self):
        for usage in (None,{"type":"tokens","input_tokens":40,"output_tokens":4,"total_tokens":44}):
            with self.subTest(usage=usage),TemporaryDirectory() as temp:
                path=Path(temp)/"budget.sqlite3";client,_,_=self.client(path,response=Response({"text":"yes","languages":[],"usage":usage}))
                result=client.transcribe(wav(),speech_detected=True)
                self.assertEqual(result["status"],"transcribed")
                self.assertFalse(result["billed_duration_known"])
                self.assertEqual(result["budget_charge_usd"],.001)
                self.assertEqual(rows(path)[0]["actual_known"],0)

    def test_budget_rejection_precedes_credential_and_http(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";client,key,post=self.client(path,daily_usd=.0005)
            result=client.transcribe(wav(),speech_detected=True)
            self.assertEqual((result["status"],result["error_code"]),("budget_blocked","daily_cost_limit"))
            key.assert_not_called();post.assert_not_called();self.assertEqual(rows(path),[])
            # Reinstantiating with a larger config cannot erase the sticky lower
            # cap or bypass the persisted safety decision.
            restarted,key2,post2=self.client(path,daily_usd=.01)
            self.assertEqual(restarted.transcribe(wav(),speech_detected=True)["status"],"budget_blocked")
            key2.assert_not_called();post2.assert_not_called()

    def test_http_failures_redirects_and_timeouts_are_single_attempt_no_body_leak(self):
        for status in (302,401,429,500):
            with self.subTest(status=status),TemporaryDirectory() as temp:
                path=Path(temp)/"budget.sqlite3";response=Response({"error":"private transcript and key"},status=status)
                client,_,post=self.client(path,response=response)
                result=client.transcribe(wav(),speech_detected=True)
                self.assertEqual(result["status"],"unavailable")
                self.assertEqual(result["error_code"],"redirect_refused" if status==302 else "http_"+str(status))
                self.assertEqual(result["budget_charge_usd"],.001)
                self.assertEqual(response.reads,0);self.assertTrue(response.closed);post.assert_called_once()
                self.assertNotIn("private",str(result));self.assertNotIn("private",str(rows(path)))
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";post=Mock(side_effect=requests.Timeout("private key/transcript"))
            client,_,_=self.client(path,post=post)
            result=client.transcribe(wav(),speech_detected=True)
            self.assertEqual(result["error_code"],"request_timeout");post.assert_called_once()
            self.assertEqual(rows(path)[0]["cost"],.001)
            self.assertNotIn("private",str(result))

    def test_hourly_daily_limits_persist_across_restarts(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";now=[100000.]
            first,_,_=self.client(path,hourly_calls=1,daily_calls=2,clock=lambda:now[0])
            self.assertEqual(first.transcribe(wav(),speech_detected=True)["status"],"transcribed")
            second,key,post=self.client(path,hourly_calls=10,daily_calls=20,clock=lambda:now[0])
            self.assertEqual(second.transcribe(wav(),speech_detected=True)["error_code"],"hourly_call_limit")
            key.assert_not_called();post.assert_not_called()
            now[0]+=3601
            self.assertEqual(second.transcribe(wav(),speech_detected=True)["status"],"transcribed")
            now[0]+=3601
            self.assertEqual(second.transcribe(wav(),speech_detected=True)["error_code"],"daily_call_limit")
            self.assertEqual(len(rows(path)),2)

    def test_unknown_failure_reservations_exhaust_day_cost_after_ten_calls(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";now=[100000.]
            client,key,post=self.client(path,post=Mock(side_effect=requests.ConnectionError("private")),clock=lambda:now[0])
            for _ in range(10):self.assertEqual(client.transcribe(wav(),speech_detected=True)["status"],"unavailable")
            now[0]+=3601
            self.assertEqual(client.transcribe(wav(),speech_detected=True)["error_code"],"daily_cost_limit")
            self.assertEqual(post.call_count,10);self.assertEqual(key.call_count,10)
            self.assertAlmostEqual(sum(row["cost"] for row in rows(path)),.01)

    def test_shared_ledger_concurrency_limit_blocks_second_client_before_key(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";entered=threading.Event();release=threading.Event()
            def blocked(*args,**kwargs):entered.set();release.wait(2.);return Response()
            first,_,_=self.client(path,post=blocked);second,key2,post2=self.client(path)
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(first.transcribe,wav(),speech_detected=True)
                try:
                    self.assertTrue(entered.wait(1.))
                    result=second.transcribe(wav(),speech_detected=True)
                    self.assertEqual(result["error_code"],"concurrency_limit")
                    key2.assert_not_called();post2.assert_not_called()
                finally:release.set()
                self.assertEqual(future.result(timeout=2.)["status"],"transcribed")

    def test_missing_key_is_not_charged_and_does_not_block_a_configured_restart(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";post=Mock(side_effect=AssertionError("no HTTP"))
            client=BoundedAudioTranscriptionClient(allow_cloud_audio=True,budget_path=path,post=post,
                key_loader=Mock(side_effect=RuntimeError("private credential error")))
            result=client.transcribe(wav(),speech_detected=True)
            self.assertEqual(result["error_code"],"key_not_configured");self.assertFalse(result["network_request_attempted"])
            self.assertEqual(rows(path)[0]["cost"],0.);post.assert_not_called()
            restarted,_,_=self.client(path)
            self.assertEqual(restarted.transcribe(wav(),speech_detected=True)["status"],"transcribed")

    def test_clock_rollback_cannot_reset_daily_budget(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"budget.sqlite3";client,_,_=self.client(path,clock=lambda:100000.)
            self.assertEqual(client.transcribe(wav(),speech_detected=True)["status"],"transcribed")
            earlier,key,post=self.client(path,clock=lambda:99990.)
            self.assertEqual(earlier.transcribe(wav(),speech_detected=True)["error_code"],"clock_rollback")
            key.assert_not_called();post.assert_not_called()

    def test_malformed_overlong_or_late_response_never_creates_a_shortened_answer(self):
        for body in ({"text":"yes"*100,"languages":[]},{"text":"yes","languages":"English"},{"text":"yes","model":"other-paid-model"}):
            with self.subTest(body=list(body)),TemporaryDirectory() as temp:
                path=Path(temp)/"budget.sqlite3";client,_,_=self.client(path,response=Response(body))
                result=client.transcribe(wav(),speech_detected=True)
                self.assertEqual(result["status"],"unavailable");self.assertEqual(result["text"],"")
        with TemporaryDirectory() as temp:
            clock=iter([0.,13.,13.]);path=Path(temp)/"budget.sqlite3"
            client,_,_=self.client(path,monotonic=lambda:next(clock))
            result=client.transcribe(wav(),speech_detected=True)
            self.assertEqual(result["error_code"],"request_timeout")

    def test_wav_frames_and_configuration_bounds_are_strict(self):
        self.assertEqual(validate_wav(wav())["frames"],80000)
        damaged=bytearray(wav());struct.pack_into("<I",damaged,40,999999)
        with self.assertRaises(ValueError):validate_wav(bytes(damaged))
        for kwargs in ({"daily_usd":.02},{"daily_usd":float("nan")},{"hourly_calls":11},{"daily_calls":21},{"timeout_seconds":13}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):BoundedAudioTranscriptionClient(**kwargs)


if __name__=="__main__":unittest.main()
