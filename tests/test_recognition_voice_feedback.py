"""No real TTS, microphone, camera, keys or API calls in this test suite."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_feedback import (
    LOCAL_COMMAND_PHRASES_BY_LANGUAGE, SAPI_SCRIPT, SapiLocalVoice, VoiceFeedbackController, VoiceFeedbackWorker,
    interpret_response, main, record_fingerprint,
)


class Clock:
    def __init__(self):self.now=100.
    def __call__(self):return self.now


def candidate(**updates):
    value={"session_id":"synthetic-session", "frame_id":34, "sample_id":"synthetic-sample",
        "timestamp_utc":"2026-12-08T14:38:01Z", "source_frame_sha256":"a"*64,
        "scope":"object", "target_bbox_xyxy":[20,30,45,65], "track_id":"source-track",
        "ai_result":{"status":"ambiguous","object_class":None,"candidate_class":"speaker","uncertainty":.65}}
    value.update(updates);return value


class VoiceFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.root=Path(self.temporary.name)
        self.memory=RecognitionMemory(self.root/"hybrid");self.clock=Clock()
        self.identifier=self.memory.add_candidate(candidate())
        # Isolate source/revision/audio protocol from automatic interaction.
        # Production automatic gating is covered by voice_interaction tests.
        self.controller=VoiceFeedbackController(self.memory,clock=self.clock,voice_language="zh-CN",require_interaction=False)

    def tearDown(self):self.temporary.cleanup()

    def question(self,identifier=None,**options):
        return self.controller.prepare_question(identifier or self.identifier,user_selected_record=True,**options)

    def test_default_construction_and_disabled_worker_do_not_read_memory_or_start_audio(self):
        memory=Mock();controller=VoiceFeedbackController(memory)
        voice=Mock();worker=VoiceFeedbackWorker(controller,recognizer=voice)
        self.assertFalse(worker.submit("not-a-question"))
        self.assertIsNone(worker._thread)
        self.assertEqual(controller.voice_language,"en-US")
        self.assertEqual(worker.voice_language,"en-US")
        self.assertEqual(SapiLocalVoice().language,"en-US")
        memory.get.assert_not_called();voice.ask.assert_not_called()
        with self.assertRaises(PermissionError):SapiLocalVoice().ask("speaker?")

    def test_preparation_requires_source_context_pseudo_label_named_candidate_and_box(self):
        with self.assertRaises(ValueError):self.controller.prepare_question(self.identifier)
        for fields in ({"target_bbox_xyxy":None},{"scope":"phone_presence_check"},{"scope":None},
                {"source_frame_sha256":"invalid"},{"sample_id":None},
                {"ai_result":{"candidate_class":"speaker","uncertainty":.1}},
                {"ai_result":{"status":"unavailable","candidate_class":"speaker","uncertainty":.8}},
                {"ai_result":{"candidate_class":None,"object_class":None,"uncertainty":.8}}):
            identifier=self.memory.add_candidate(candidate(**fields))
            with self.subTest(fields=fields),self.assertRaises(ValueError):self.question(identifier)
        question=self.question()
        self.assertEqual(question["question_text"],"那是扬声器吗？")
        self.assertEqual(question["source_identity"]["frame_id"],34)
        self.assertEqual(question["source_identity"]["bbox_xyxy"],[20,30,45,65])
        self.assertFalse(question["bbox_verified"])

    def test_current_target_must_match_exact_reliable_source(self):
        context={key:value for key,value in candidate().items() if key in
            ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
        context.update(bbox_xyxy=[20,30,45,65],reliable=True)
        bad={**context,"frame_id":35}
        with self.assertRaises(ValueError):self.controller.prepare_question(self.identifier,current_target=bad)
        question=self.controller.prepare_question(self.identifier,current_target=context)
        self.assertEqual(question["context"],"current_exact_source")

    def test_yes_updates_only_class_and_preserves_original_evidence_and_confirmation_provenance(self):
        before=self.memory.get(self.identifier);question=self.question()
        result=self.controller.apply_response(question["question_id"],{"status":"recognized","text":"是的","confidence":.94})
        after=self.memory.get(self.identifier)
        self.assertTrue(result["applied"])
        self.assertEqual(after["object_class"],"speaker")
        self.assertEqual(after["verification_status"],"USER_CONFIRMED")
        self.assertEqual(after["label_source"],"User")
        self.assertFalse(after["bbox_verified"])
        self.assertIsNot(after.get("annotation_complete"),True)
        self.assertEqual(after["original_evidence"],before["original_evidence"])
        audit=after["corrections"][-1]
        self.assertEqual(audit["reviewer"],"user_voice")
        self.assertEqual(audit["confirmation_context"]["question_id"],question["question_id"])
        self.assertEqual(audit["confirmation_context"]["source_identity"],question["source_identity"])
        self.assertEqual(audit["confirmation_context"]["answer_text"],"是的")
        self.assertEqual(audit["confirmation_context"]["voice_language"],"zh-CN")
        self.assertFalse(audit["confirmation_context"]["training_authorization"])
        self.assertEqual(self.memory.list_training_samples(),[])
        self.assertFalse(any(x.suffix.lower()in(".wav",".png",".jpg",".avi")for x in self.root.rglob('*')))

    def test_explicit_not_is_correction_maps_chinese_alias_without_certifying_box(self):
        question=self.question()
        result=self.controller.apply_response(question["question_id"],"不是，是电路板")
        self.assertEqual(result["status"],"corrected")
        after=self.memory.get(self.identifier)
        self.assertEqual(after["object_class"],"circuit board")
        self.assertEqual(after["corrections"][-1]["confirmation_context"]["answer_source"],"text")
        self.assertFalse(after["bbox_verified"])

    def test_no_unclear_cancel_timeout_and_low_speech_confidence_do_not_confirm(self):
        answers=[{"status":"recognized","text":"是","confidence":.74},
            {"status":"recognized","text":"可能是吧","confidence":.99},
            {"status":"recognized","text":"取消","confidence":.99},
            {"status":"timeout"},{"status":"unavailable"},"不是"]
        for answer in answers:
            identifier=self.memory.add_candidate(candidate())
            question=self.question(identifier)
            result=self.controller.apply_response(question["question_id"],answer)
            with self.subTest(answer=answer):
                self.assertFalse(result["applied"])
                self.assertEqual(self.memory.get(identifier)["verification_status"],"PSEUDO_LABEL")
                self.assertEqual(self.memory.get(identifier)["corrections"],[])

    def test_no_leaves_question_available_for_an_explicit_correction(self):
        question=self.question();identifier=question["question_id"]
        self.assertEqual(self.controller.apply_response(identifier,"否")["status"],"needs_correction")
        self.assertTrue(self.controller.apply_response(identifier,"不是，是电子模块")["applied"])
        self.assertEqual(self.memory.get(self.identifier)["object_class"],"electronic module")

    def test_duplicate_and_superseded_answers_never_update_another_record(self):
        first=self.question();duplicate=self.question()
        self.assertEqual(first["question_id"],duplicate["question_id"])
        second_id=self.memory.add_candidate(candidate(frame_id=35,sample_id="next-sample"))
        second=self.question(second_id)
        self.assertEqual(self.controller.apply_response(first["question_id"],"是")["status"],"superseded")
        self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
        self.assertTrue(self.controller.apply_response(second["question_id"],"是")["applied"])
        after=self.memory.get(second_id)
        self.assertFalse(self.controller.apply_response(second["question_id"],"不是，是手机")["applied"])
        self.assertEqual(self.memory.get(second_id),after)

    def test_expired_or_cancelled_question_does_not_apply_even_a_clear_yes(self):
        question=self.question();self.clock.now+=15.01
        self.assertEqual(self.controller.apply_response(question["question_id"],"是")["status"],"timeout")
        other=self.memory.add_candidate(candidate())
        second=self.question(other);self.controller.cancel(second["question_id"])
        self.assertEqual(self.controller.apply_response(second["question_id"],"是")["status"],"cancelled")

    def test_revision_change_conflicts_without_overwriting_an_existing_human_answer(self):
        question=self.question();self.memory.correct(self.identifier,"camera",reviewer="separate-user")
        before=self.memory.get(self.identifier)
        result=self.controller.apply_response(question["question_id"],"是")
        self.assertEqual(result["status"],"revision_conflict")
        self.assertEqual(self.memory.get(self.identifier),before)

    def test_source_mutation_with_unchanged_revision_is_detected_by_atomic_fingerprint(self):
        question=self.question()
        with self.memory._db() as db:
            value=self.memory._decode(db.execute("SELECT payload FROM records WHERE id=?",(self.identifier,)).fetchone())
            value["source_frame_sha256"]="b"*64
            db.execute("UPDATE records SET payload=? WHERE id=?",(json.dumps(value,ensure_ascii=False),self.identifier))
        before=self.memory.get(self.identifier)
        result=self.controller.apply_response(question["question_id"],"是")
        self.assertEqual(result["status"],"revision_conflict")
        self.assertEqual(self.memory.get(self.identifier),before)

    def test_memory_correct_legacy_defaults_still_work_and_question_id_is_one_use(self):
        record=self.memory.get(self.identifier)
        self.memory.correct(self.identifier,"camera",reviewer="legacy")
        self.assertNotIn("confirmation_context",self.memory.get(self.identifier)["corrections"][-1])
        identifier=self.memory.add_candidate(candidate())
        value=self.memory.get(identifier)
        self.memory.correct(identifier,"speaker",expected_revision=1,
            expected_record_fingerprint=record_fingerprint(value),confirmation_context={"question_id":"synthetic-question"})
        value=self.memory.get(identifier)
        with self.assertRaises(ValueError):
            self.memory.correct(identifier,"camera",expected_revision=value["revision"],
                expected_record_fingerprint=record_fingerprint(value),confirmation_context={"question_id":"synthetic-question"})
        self.assertEqual(self.memory.get(identifier),value)

    def test_cli_prepare_and_text_answer_never_open_microphone_or_speak(self):
        args=["--memory-root",str(self.memory.root),"--record-id",self.identifier]
        with patch.object(SapiLocalVoice,"ask",side_effect=AssertionError("No real audio")),redirect_stdout(io.StringIO())as stream:
            self.assertEqual(main(args),0)
            self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
            self.assertEqual(main([*args,"--text-answer","不是，是电路板"]),0)
        self.assertIn('"audio_enabled": false',stream.getvalue())
        self.assertEqual(self.memory.get(self.identifier)["object_class"],"circuit board")

    def test_baseline_store_is_not_read_or_changed_by_hybrid_feedback(self):
        baseline=RecognitionMemory(self.root/"baseline")
        try:
            baseline_id=baseline.add_candidate(candidate());before=baseline.get(baseline_id)
            with patch.object(baseline,"get",side_effect=AssertionError("Baseline memory must stay separate")):
                question=self.question();self.assertTrue(self.controller.apply_response(question["question_id"],"是")["applied"])
            self.assertEqual(baseline.get(baseline_id),before)
        finally:pass  # Memory closes every connection after the operation.

    def test_worker_submission_is_bounded_serial_and_superseded_speech_cannot_confirm(self):
        entered=threading.Event();release=threading.Event();calls=[]
        class MockRecognizer:
            def ask(self,question,*,timeout_seconds):
                calls.append(question)
                if len(calls)==1:entered.set();release.wait(2)
                return {"status":"recognized","text":"是","confidence":.95}
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=MockRecognizer(),max_pending=1)
        try:
            first=self.question();started=time.monotonic()
            self.assertTrue(worker.submit(first["question_id"]))
            self.assertLess(time.monotonic()-started,.5)
            self.assertTrue(entered.wait(1));self.assertFalse(worker.submit(first["question_id"]))
            second_id=self.memory.add_candidate(candidate(frame_id=35,sample_id="second"));second=self.question(second_id)
            self.assertTrue(worker.submit(second["question_id"]))
            third_id=self.memory.add_candidate(candidate(frame_id=36,sample_id="third"));third=self.question(third_id)
            self.assertFalse(worker.submit(third["question_id"]))  # one active + one queued only
            release.set()
            deadline=time.monotonic()+2;results=[]
            while len(results)<2 and time.monotonic()<deadline:results+=worker.poll();time.sleep(.01)
            self.assertEqual(len(results),2)
            self.assertTrue(all(not x["applied"]for x in results))
            self.assertEqual(len(calls),1)  # superseded queued question never opens a microphone
            self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
        finally:release.set();worker.close()
        self.assertFalse(worker.submit(third["question_id"]))

    def test_mock_recognizer_worker_applies_one_answer_and_does_not_save_media(self):
        recognizer=Mock();recognizer.ask.return_value={"status":"recognized","text":"不是，是电路板","confidence":.97}
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer)
        try:
            question=self.question();self.assertTrue(worker.submit(question["question_id"]))
            deadline=time.monotonic()+2;results=[]
            while not results and time.monotonic()<deadline:results=worker.poll();time.sleep(.01)
            self.assertTrue(results[0]["applied"])
            self.assertEqual(self.memory.get(self.identifier)["object_class"],"circuit board")
            self.assertEqual(recognizer.ask.call_count,1)
        finally:worker.close()

    @staticmethod
    def wait_for(predicate,seconds=2.):
        deadline=time.monotonic()+seconds
        while time.monotonic()<deadline:
            value=predicate()
            if value:return value
            time.sleep(.005)
        raise AssertionError("Timed out waiting for the synthetic voice worker")

    def source_reference(self,**updates):
        raw=candidate();source={key:raw[key]for key in
            ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
        source.update(updates);return source

    def test_automatic_offer_is_metadata_only_and_waits_for_exact_displayed_box_ack(self):
        recognizer=Mock();recognizer.ask.return_value={"status":"recognized","text":"是","confidence":.95}
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:True)
        read_threads=[];original_get=self.controller.memory.get;caller=threading.get_ident()
        def observed_get(identifier):read_threads.append(threading.get_ident());return original_get(identifier)
        try:
            with patch.object(self.controller.memory,"get",side_effect=observed_get):
                reference=self.source_reference(timestamp_utc="2026-12-08T14:38:01+00:00")
                self.assertTrue(worker.offer_record(self.identifier,review_context_verified=True,reviewed_source_identity=reference))
                question=self.wait_for(lambda:(worker.active_question()or{})if (worker.active_question()or{}).get("awaiting_presentation_ack")else None)
                self.assertTrue(read_threads);self.assertTrue(all(identifier!=caller for identifier in read_threads))
                recognizer.ask.assert_not_called()
                self.assertFalse(worker.acknowledge_presented(question["question_id"],{**reference,"frame_id":35},[20,30,45,65]))
                self.assertFalse(worker.acknowledge_presented(question["question_id"],reference,[1,2,3,4]))
                self.assertTrue(worker.acknowledge_presented(question["question_id"],reference,[20,30,45,65]))
                result=self.wait_for(worker.poll)[0]
                self.assertTrue(result["applied"])
            self.assertIn("扬声器",recognizer.ask.call_args.args[0])
            self.assertNotIn("帧",recognizer.ask.call_args.args[0])
        finally:worker.close()

    def test_automatic_offer_without_ack_or_with_wrong_source_never_starts_audio(self):
        recognizer=Mock()
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:True,presentation_timeout_seconds=.05)
        try:
            self.assertTrue(worker.offer_record(self.identifier,review_context_verified=True,
                reviewed_source_identity=self.source_reference()))
            self.assertFalse(self.wait_for(worker.poll)[0]["applied"])
            recognizer.ask.assert_not_called()
            other=self.memory.add_candidate(candidate())
            self.assertTrue(worker.offer_record(other,review_context_verified=True,
                reviewed_source_identity=self.source_reference(frame_id=35)))
            self.assertEqual(self.wait_for(worker.poll)[0]["status"],"ineligible_or_unavailable")
            recognizer.ask.assert_not_called()
            self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
        finally:worker.close()

    def test_automatic_offer_requires_a_live_context_guard_and_rejects_changed_context_after_speech(self):
        recognizer=Mock()
        disabled=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer)
        self.assertFalse(disabled.offer_record(self.identifier,review_context_verified=True,
            reviewed_source_identity=self.source_reference()))
        disabled.close()
        entered=threading.Event();release=threading.Event();context={"valid":True}
        def answer(question,*,timeout_seconds):
            entered.set();release.wait(2);return {"status":"recognized","text":"是","confidence":.99}
        recognizer.ask.side_effect=answer
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:context["valid"])
        try:
            self.assertTrue(worker.offer_record(self.identifier,review_context_verified=True,
                reviewed_source_identity=self.source_reference()))
            question=self.wait_for(lambda:(worker.active_question()or{})if (worker.active_question()or{}).get("awaiting_presentation_ack")else None)
            self.assertTrue(worker.acknowledge_presented(question["question_id"],self.source_reference(),[20,30,45,65]))
            self.assertTrue(entered.wait(1));context["valid"]=False;release.set()
            self.assertEqual(self.wait_for(worker.poll)[0]["status"],"context_unavailable")
            self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
        finally:release.set();worker.close()

    def test_queued_automatic_records_do_not_supersede_the_in_flight_question(self):
        recognizer=Mock();recognizer.ask.return_value={"status":"recognized","text":"是","confidence":.95}
        worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:True,max_pending=16)
        other=self.memory.add_candidate(candidate(frame_id=35,sample_id="second"))
        try:
            worker.offer_record(self.identifier,review_context_verified=True,reviewed_source_identity=self.source_reference())
            first=self.wait_for(lambda:(worker.active_question()or{})if (worker.active_question()or{}).get("awaiting_presentation_ack")else None)
            self.assertTrue(worker.offer_record(other,review_context_verified=True,
                reviewed_source_identity=self.source_reference(frame_id=35,sample_id="second")))
            self.assertEqual(self.controller.get_question(first["question_id"])["status"],"pending")
            self.assertTrue(worker.acknowledge_presented(first["question_id"],self.source_reference(),[20,30,45,65]))
            first_result=self.wait_for(worker.poll)[0];self.assertTrue(first_result["applied"])
            second=self.wait_for(lambda:(worker.active_question()or{})if (worker.active_question()or{}).get("awaiting_presentation_ack")else None)
            self.assertEqual(second["record_id"],other)
            self.assertTrue(worker.acknowledge_presented(second["question_id"],
                self.source_reference(frame_id=35,sample_id="second"),[20,30,45,65]))
            self.assertTrue(self.wait_for(worker.poll)[0]["applied"])
            self.assertEqual(recognizer.ask.call_count,2)
        finally:worker.close()

    def test_close_while_waiting_for_display_ack_is_bounded_and_cannot_confirm(self):
        recognizer=Mock();worker=VoiceFeedbackWorker(self.controller,voice_language="zh-CN",enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:True)
        worker.offer_record(self.identifier,review_context_verified=True,reviewed_source_identity=self.source_reference())
        self.wait_for(lambda:(worker.active_question()or{}).get("awaiting_presentation_ack"))
        started=time.monotonic();state=worker.close(timeout=.5)
        self.assertLess(time.monotonic()-started,.7)
        self.assertFalse(state["worker_running"])
        recognizer.ask.assert_not_called()
        self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")


class LocalSpeechBoundaryTests(unittest.TestCase):
    def test_untrusted_question_is_stdin_json_not_executable_command(self):
        calls=[];question="扬声器吗？; Start-Process calc; $(private)"
        def runner(args,**options):
            calls.append((args,options))
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"recognized","text":"是","confidence":.9}))
        voice=SapiLocalVoice(enable_local_voice=True,runner=runner)
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            result=voice.ask(question,timeout_seconds=12.)
        self.assertEqual(result["status"],"recognized")
        args,options=calls[0]
        self.assertEqual(args[-1],SAPI_SCRIPT)
        self.assertNotIn(question," ".join(args))
        self.assertEqual(json.loads(options["input"])["question"],question)
        self.assertNotIn("shell",options)
        self.assertLessEqual(options["timeout"],15)
        self.assertIn("finally",SAPI_SCRIPT)
        self.assertIn("$recognizer.Dispose()",SAPI_SCRIPT)
        self.assertIn("$synth.Dispose()",SAPI_SCRIPT)

    def test_speech_unavailable_timeout_invalid_and_injected_answer_never_confirm(self):
        self.assertEqual(interpret_response("不是，是$(Start-Process calc)","speaker"),("unheard",None))
        for exception in (subprocess.TimeoutExpired("static",12),OSError("private body")):
            voice=SapiLocalVoice(enable_local_voice=True,runner=Mock(side_effect=exception))
            with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
                result=voice.ask("扬声器吗？")
            self.assertIn(result["status"],("timeout","unavailable"))
            self.assertNotIn("private body",json.dumps(result))
        voice=SapiLocalVoice(enable_local_voice=True,runner=Mock(return_value=SimpleNamespace(returncode=0,stdout="bad json")))
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            self.assertEqual(voice.ask("扬声器吗？")["status"],"unavailable")
            with self.assertRaises(ValueError):voice.ask("扬声器吗？",timeout_seconds=21.)

    def test_tts_completion_precedes_microphone_and_commands_keep_dictation_fallback(self):
        self.assertIn("$prompt = $synth.SpeakAsync",SAPI_SCRIPT)
        self.assertIn("while (-not $prompt.IsCompleted",SAPI_SCRIPT)
        self.assertNotIn("$synth.State -ne",SAPI_SCRIPT)
        self.assertLess(SAPI_SCRIPT.index("if (-not $speechCompleted"),SAPI_SCRIPT.index("$recognizer.RecognizeAsync("))
        self.assertIn("System.Speech.Recognition.Choices",SAPI_SCRIPT)
        self.assertIn("System.Speech.Recognition.DictationGrammar",SAPI_SCRIPT)
        self.assertIn("是的",LOCAL_COMMAND_PHRASES_BY_LANGUAGE["zh-CN"])
        self.assertIn("不是是电路板",LOCAL_COMMAND_PHRASES_BY_LANGUAGE["zh-CN"])

    def test_asr_preload_precedes_tts_then_listens_without_beep_until_end_of_speech(self):
        speech=SAPI_SCRIPT.index("$prompt = $synth.SpeakAsync")
        self.assertLess(SAPI_SCRIPT.index("New-Object System.Speech.Recognition.SpeechRecognitionEngine"),speech)
        self.assertLess(SAPI_SCRIPT.index("$recognizer.LoadGrammar($commands)"),speech)
        self.assertLess(SAPI_SCRIPT.index("$recognizer.LoadGrammar($dictation)"),speech)
        input_ready=SAPI_SCRIPT.index("$recognizer.SetInputToDefaultAudioDevice()")
        self.assertLess(input_ready,speech)
        self.assertNotIn("[Console]::Beep",SAPI_SCRIPT)
        self.assertIn("$recognizer.InitialSilenceTimeout = [TimeSpan]::FromSeconds(6.)",SAPI_SCRIPT)
        self.assertIn("$recognizer.EndSilenceTimeout = [TimeSpan]::FromSeconds(1.5)",SAPI_SCRIPT)
        self.assertIn("$recognizer.EndSilenceTimeoutAmbiguous = [TimeSpan]::FromSeconds(2.4)",SAPI_SCRIPT)
        self.assertIn("$recognizer.BabbleTimeout = [TimeSpan]::FromSeconds([double]$request.timeout_seconds)",SAPI_SCRIPT)
        self.assertLess(speech,SAPI_SCRIPT.index("$recognizer.RecognizeAsync([System.Speech.Recognition.RecognizeMode]::Single)"))
        self.assertIn("$recognizer.RecognizeAsyncCancel()",SAPI_SCRIPT)
        self.assertNotIn("$recognizer.RecognizeAsyncStop()",SAPI_SCRIPT)
        self.assertIn("$diagnostics.asr_preload_ms =",SAPI_SCRIPT)
        self.assertIn("$diagnostics.listen_ready_delay_ms =",SAPI_SCRIPT)

    def test_ready_diagnostics_are_safe_and_original_process_deadline_is_unchanged(self):
        calls=[]
        def runner(args,**options):
            calls.append(options)
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"timeout","confidence":0.,
                "diagnostics":{"stage":"ready_tone","asr_preload_ms":350.,"listen_ready_delay_ms":81.,
                    "elapsed_ms":2200.,"private_audio":"never logged"}}))
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            value=SapiLocalVoice(enable_local_voice=True,runner=runner,language="en-US").ask("Is that a speaker?",timeout_seconds=12.)
        self.assertEqual(calls[0]["timeout"],12.)
        self.assertEqual(json.loads(calls[0]["input"])["timeout_seconds"],11.5)
        self.assertEqual(value["diagnostics"]["stage"],"ready_tone")
        self.assertEqual(value["diagnostics"]["asr_preload_ms"],350.)
        self.assertEqual(value["diagnostics"]["listen_ready_delay_ms"],81.)
        self.assertNotIn("private_audio",value["diagnostics"])
        for invalid in (float("nan"),float("inf"),-1.,60001.):
            runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps({"status":"timeout",
                "diagnostics":{"stage":"ready_tone","asr_preload_ms":invalid,"listen_ready_delay_ms":invalid}})))
            with self.subTest(invalid=invalid),patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
                value=SapiLocalVoice(enable_local_voice=True,runner=runner,language="zh-CN").ask("那是扬声器吗？")
                self.assertNotIn("asr_preload_ms",value["diagnostics"])
                self.assertNotIn("listen_ready_delay_ms",value["diagnostics"])

    def test_mid_speech_deadline_preserves_typed_endpoint_diagnostics(self):
        diagnostics={"stage":"recognize","reason":"utterance_deadline","playback_completed":True,
            "playback_completed_at_ms":2200,"listening_started":True,"listening_started_at_ms":2230,
            "speech_detected":True,"speech_detected_at_ms":7400,"private_transcript":"discard"}
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps({"status":"timeout","diagnostics":diagnostics})))
        voice=SapiLocalVoice(enable_local_voice=True,runner=runner)
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            value=voice.ask("What are you holding?",timeout_seconds=20.)
        self.assertEqual(value["status"],"timeout")
        self.assertEqual(value["diagnostics"],{key:entry for key,entry in diagnostics.items() if key!="private_transcript"})
        self.assertEqual(runner.call_args.kwargs["timeout"],20.)
        self.assertEqual(json.loads(runner.call_args.kwargs["input"])["timeout_seconds"],19.5)

    @unittest.skipUnless(os.name=="nt","PowerShell syntax parser is Windows-only")
    def test_sapi_script_parses_without_executing_speech_or_microphone_code(self):
        parser_code=("$tokens=$null; $parseErrors=$null; "
            "[System.Management.Automation.Language.Parser]::ParseInput([Console]::In.ReadToEnd(),"
            "[ref]$tokens,[ref]$parseErrors) | Out-Null; "
            "if ($parseErrors.Count) { $parseErrors | ForEach-Object { $_.Message }; exit 1 }")
        # ParseInput only constructs syntax metadata. The SAPI script is stdin
        # data and is NEVER dot-sourced, invoked or passed to Invoke-Expression.
        result=subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",parser_code],
            input=SAPI_SCRIPT,encoding="utf-8",stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            timeout=5.,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_safe_stage_timings_are_retained_without_exception_messages_or_private_fields(self):
        diagnostics={"stage":"recognize","error_type":"System.InvalidOperationException",
            "tts_ms":2500.,"asr_ms":1200.,"elapsed_ms":4000.,"dictation_available":True,
            "recognized_grammar":"commands","exception_message":"private device text","audio":"never"}
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps({
            "status":"recognized","text":"是的","confidence":.9,"diagnostics":diagnostics})))
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            result=SapiLocalVoice(enable_local_voice=True,runner=runner,language="zh-CN").ask("扬声器吗？")
        self.assertEqual(result["diagnostics"]["stage"],"recognize")
        self.assertEqual(result["diagnostics"]["tts_ms"],2500.)
        self.assertEqual(result["diagnostics"]["recognized_grammar"],"commands")
        self.assertNotIn("private device text",json.dumps(result))
        self.assertNotIn("audio",result["diagnostics"])

    def test_selected_language_drives_real_tts_asr_culture_and_explicit_command_vocabulary(self):
        calls=[]
        def runner(args,**options):
            calls.append(options)
            return SimpleNamespace(returncode=0,stdout=json.dumps({"status":"recognized","text":"yes","confidence":.9}))
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            SapiLocalVoice(enable_local_voice=True,runner=runner,language="en-US").ask("Is this a speaker?")
            SapiLocalVoice(enable_local_voice=True,runner=runner,language="zh-CN").ask("扬声器吗？")
        english,chinese=(json.loads(call["input"])for call in calls)
        self.assertEqual(english["language"],"en-US")
        self.assertEqual(chinese["language"],"zh-CN")
        self.assertIn("yes",english["command_phrases"])
        self.assertIn("no it's a speaker",english["command_phrases"])
        self.assertNotIn("是的",english["command_phrases"])
        self.assertIn("是的",chinese["command_phrases"])
        self.assertIn("GetCultureInfo([string]$request.language)",SAPI_SCRIPT)
        self.assertIn("$_.VoiceInfo.Culture.Name -eq $culture.Name",SAPI_SCRIPT)
        self.assertIn("SpeechRecognitionEngine($culture)",SAPI_SCRIPT)
        with self.assertRaises(ValueError):SapiLocalVoice(language="auto")

    def test_english_yes_no_and_explicit_corrections_preserve_abstention_for_ambiguous_words(self):
        for answer,expected in (("yes",("confirmed","speaker")),("that's correct",("confirmed","speaker")),
                ("No, it is a circuit board",("corrected","circuit board")),
                ("No, it's a speaker",("corrected","speaker")),
                ("No, this is a phone",("corrected","cell phone")),
                ("not sure",("cancelled",None)),("maybe yes",("unheard",None)),
                ("No, it is not a phone",("unheard",None)),
                ("No, it is probably a speaker",("unheard",None)),
                ("No, it's maybe a circuit board",("unheard",None)),
                ("不是，是可能的扬声器",("unheard",None)),
                ("不是，是不是手机",("unheard",None)),
                ("circuit board",("unheard",None)),("no speaker",("unheard",None))):
            with self.subTest(answer=answer):self.assertEqual(interpret_response(answer,"speaker"),expected)


class VoiceLanguageTests(unittest.TestCase):
    setUp=VoiceFeedbackTests.setUp
    tearDown=VoiceFeedbackTests.tearDown
    def test_english_controller_generates_short_english_question_and_persists_explicit_correction(self):
        controller=VoiceFeedbackController(self.memory,clock=self.clock,voice_language="en-US")
        question=controller.prepare_question(self.identifier,user_selected_record=True)
        self.assertEqual(question["voice_language"],"en-US")
        self.assertEqual(question["question_text"],"Is that a speaker?")
        result=controller.apply_response(question["question_id"],"No, it is a circuit board")
        self.assertTrue(result["applied"])
        stored=self.memory.get(self.identifier)
        self.assertEqual(stored["object_class"],"circuit board")
        self.assertEqual(stored["corrections"][-1]["confirmation_context"]["voice_language"],"en-US")

    def test_language_validation_is_eager_and_worker_cannot_mismatch_question_language(self):
        with self.assertRaises(ValueError):VoiceFeedbackController(self.memory,voice_language="auto")
        english=VoiceFeedbackController(self.memory,voice_language="en-US")
        with self.assertRaises(ValueError):VoiceFeedbackWorker(english,voice_language="zh-CN")
        worker=VoiceFeedbackWorker(english,voice_language="en-US")
        self.assertEqual(worker.recognizer.language,"en-US")
        self.assertFalse(worker.enabled)
        worker.close()


if __name__=="__main__":unittest.main()
