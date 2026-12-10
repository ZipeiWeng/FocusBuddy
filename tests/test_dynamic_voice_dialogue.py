"""Preparation lifecycle tests; no TTS models, audio devices or API calls."""
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_feedback import (
    SapiLocalVoice, VoiceFeedbackController, VoiceFeedbackWorker, conduct_voice_dialogue,
    prepare_question_audio,
)
from data_collection.Camera.recognition_cloud_voice import CloudVoiceFeedback
from tests.test_recognition_voice_feedback import candidate, Clock


class FakePreparedVoice:
    supports_question_preparation = True
    def __init__(self):
        self.preparing=threading.Event();self.ready=threading.Event()
        self.requests=[];self.cancelled=[];self.asked=[];self.error=None
    def question_audio_ready(self,text,*,max_duration_seconds):
        return {"status":"ready"} if self.ready.is_set() else {"status":"unavailable","reason":"dynamic_speech_not_ready"}
    def prepare_question_audio(self,text,*,max_duration_seconds):
        self.requests.append((text,max_duration_seconds));self.preparing.set();return "request-1"
    def question_audio_status(self,identifier):
        return SimpleNamespace(state="failed" if self.error else "preparing",error=self.error)
    def cancel_question_audio(self,identifier):self.cancelled.append(identifier)
    def ask(self,text,*,timeout_seconds):
        self.asked.append((text,timeout_seconds));return {"status":"recognized","text":"yes","confidence":.99}


def wav_question():
    target=io.BytesIO()
    with wave.open(target,"wb") as audio:
        audio.setparams((1,2,24000,0,"NONE","not compressed"));audio.writeframes(b"\0\0"*2400)
    return target.getvalue()


class DynamicDialogueTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.memory=RecognitionMemory(Path(temporary.name)/"memory")
        self.record_id=self.memory.add_candidate(candidate())
        self.clock=Clock()
        self.controller=VoiceFeedbackController(self.memory,clock=self.clock,voice_language="en-US",require_interaction=False)
        self.voice=FakePreparedVoice()

    def worker(self,**options):
        worker=VoiceFeedbackWorker(self.controller,enable_local_voice=True,recognizer=self.voice,
            voice_language="en-US",context_validator=lambda question:True,**options)
        self.addCleanup(worker.close)
        return worker

    def job(self):return {"record_id":self.record_id,"options":{"user_selected_record":True}}

    def anchored_job(self, *, uncertainty=.4, **context_updates):
        raw = candidate(ai_result={"status":"ambiguous","candidate_class":"speaker","uncertainty":uncertainty})
        identity = {key:raw[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
        origin = {**identity, "request_id":"found-object"}
        record_id = self.memory.add_candidate({**raw, "source":origin})
        box = raw["target_bbox_xyxy"]
        context = {"anchored_question_feedback":True,"highlighted_target":True,"trusted":True,"eligible":True,
            "current_target_reliable":True,"relation":"near_hand","target_id":"track","target_generation":"generation",
            "subject_source":{**origin,"bbox_xyxy":box},"current_identity":identity,"current_bbox_xyxy":box,
            "gate_version":"voice_interaction_gate_v1","interaction_reason":"repeated_contact_projection",
            **context_updates}
        return {"record_id":record_id,"options":{"live_context_verified":True,"interaction_context":context}}

    def test_preview_does_not_create_active_question_or_start_a_deadline(self):
        preview=self.controller.preview_question(self.record_id,user_selected_record=True)
        self.assertEqual(preview["question_text"],"Is that a speaker?")
        self.assertEqual(preview["status"],"preparing_audio")
        self.assertIsNone(self.controller._active)
        self.assertEqual(len(self.controller._questions),0)

    def test_initial_generation_can_outlast_turn_ttl_then_starts_fresh_unchanged_turn(self):
        worker=self.worker();result=[]
        thread=threading.Thread(target=lambda:result.append(worker._prepare_record(self.job())))
        thread.start();self.addCleanup(thread.join,1.)
        self.assertTrue(self.voice.preparing.wait(1.))
        self.assertIsNone(self.controller._active)
        self.assertEqual(worker.active_question()["status"],"preparing_audio")
        self.assertEqual(self.voice.asked,[])
        # Represents slow model load/synthesis, not permission to lengthen ASR.
        self.clock.now+=120.
        self.voice.ready.set();thread.join(1.)
        self.assertFalse(thread.is_alive())
        question,error=result[0]
        self.assertIsNone(error)
        self.assertEqual(question["created_monotonic"],self.clock.now)
        self.assertEqual(question["deadline_monotonic"]-self.clock.now,15.)
        self.assertEqual(question["conversation_deadline_monotonic"]-self.clock.now,30.)
        self.assertEqual(self.voice.asked,[])

    def test_changed_context_during_preparation_cancels_work_without_opening_mic(self):
        validity={"current":True};outcomes=[]
        thread=threading.Thread(target=lambda:outcomes.append(prepare_question_audio(self.voice,"Is that a speaker?",
            timeout_seconds=1.,context_current=lambda:validity["current"])))
        thread.start();self.assertTrue(self.voice.preparing.wait(1.))
        validity["current"]=False;thread.join(1.)
        self.assertEqual(outcomes[0]["reason"],"context_unavailable")
        self.assertEqual(self.voice.cancelled,["request-1"])
        self.assertEqual(self.voice.asked,[])

    def test_context_check_exception_fails_closed_and_cancels_owned_request(self):
        context=Mock(side_effect=[True,RuntimeError("source unavailable")])
        result=prepare_question_audio(self.voice,"Is that a speaker?",timeout_seconds=.5,context_current=context)
        self.assertEqual(result["reason"],"context_unavailable")
        self.assertEqual(self.voice.cancelled,["request-1"])
        self.assertEqual(self.voice.asked,[])

    def test_changed_record_after_generation_cannot_create_or_ask_a_stale_question(self):
        worker=self.worker();errors=[]
        def prepare():
            try:worker._prepare_record(self.job())
            except ValueError as error:errors.append(error)
        thread=threading.Thread(target=prepare);thread.start()
        self.assertTrue(self.voice.preparing.wait(1.))
        self.memory.invalidate(self.record_id,"changed during synthesis")
        self.voice.ready.set();thread.join(1.)
        self.assertTrue(errors)
        self.assertIsNone(self.controller._active)
        self.assertEqual(self.voice.asked,[])

    def test_preparation_timeout_failure_and_stop_are_clear_without_mic_or_deadline_reset(self):
        result=prepare_question_audio(self.voice,"Is that a camera?",timeout_seconds=.01)
        self.assertEqual(result["reason"],"voice_preparation_timeout")
        self.assertTrue(result["text_available"])
        self.assertEqual(self.voice.cancelled,["request-1"])
        failed=FakePreparedVoice();failed.error="generation_failed"
        self.assertEqual(prepare_question_audio(failed,"Is that a camera?",timeout_seconds=.1)["reason"],"generation_failed")
        stop=threading.Event();stop.set()
        stopped=FakePreparedVoice()
        self.assertEqual(prepare_question_audio(stopped,"Question?",stop_event=stop)["status"],"cancelled")
        self.assertFalse(stopped.preparing.is_set())
        self.assertIsNone(self.controller._active)

    def test_static_ready_audio_does_not_queue_a_dynamic_request(self):
        self.voice.ready.set()
        self.assertEqual(prepare_question_audio(self.voice,"Is that a speaker?")["status"],"ready")
        self.assertEqual(self.voice.requests,[])

    def test_anchored_worker_keeps_named_audio_when_exact_named_clip_is_ready(self):
        named = "Is that a speaker by your hand?"
        self.voice.question_audio_ready = lambda text, **options: {"status":"ready" if text == named else "unavailable"}
        question, error = self.worker()._prepare_record(self.anchored_job())
        self.assertIsNone(error)
        self.assertEqual(question["question_text"], named)
        self.assertEqual(question["question_intent"], "identity_confirmation")
        self.assertEqual(question["candidate_class"], "speaker")
        self.assertEqual(self.voice.requests,[])
        self.assertEqual(self.voice.asked,[])

    def test_anchored_worker_uses_exact_grounded_open_clip_without_assuming_the_named_label(self):
        open_text = "What's the item by your hand?"
        self.voice.question_audio_ready = lambda text, **options: {"status":"ready" if text == open_text else "unavailable"}
        job = self.anchored_job()
        question, error = self.worker()._prepare_record(job)
        self.assertIsNone(error)
        self.assertEqual(question["question_text"], open_text)
        self.assertEqual(question["question_intent"], "object_identity")
        self.assertIsNone(question["candidate_class"])
        self.assertEqual(self.voice.requests,[])
        self.assertEqual(self.voice.asked,[])
        context = question["interaction_context"]
        receipt = {"presentation_kind":"live_current_target","current_identity":context["current_identity"],
            "bbox_xyxy":context["current_bbox_xyxy"],"target_id":context["target_id"],
            "target_generation":context["target_generation"],"answer_scope":"presented_source_only"}
        self.assertTrue(self.controller.current_target_presented(question["question_id"], receipt))
        self.assertFalse(self.controller.apply_response(question["question_id"], "yes")["applied"])

    def test_anchored_open_variant_can_use_exact_yellow_box_clip_when_specific_audio_is_missing(self):
        yellow_text = "What's the item in the yellow box?"
        self.voice.question_audio_ready = lambda text, **options: {"status":"ready" if text == yellow_text else "unavailable"}
        job = self.anchored_job(uncertainty=.7,multiple_eligible_objects=True,hand_side="left",hand_referent_unique=True)
        specific = self.controller.preview_question(job["record_id"],**job["options"])
        self.assertEqual(specific["question_text"], "What's the one by your left hand?")
        question, error = self.worker()._prepare_record(job)
        self.assertIsNone(error)
        self.assertEqual(question["question_text"], yellow_text)
        self.assertIsNone(question["candidate_class"])
        self.assertTrue(question["interaction_context"]["hand_referent_unique"])

    def test_forced_cache_fallback_cannot_claim_an_unverified_yellow_box_or_unanchored_source(self):
        hidden = self.anchored_job(highlighted_target=False)
        with self.assertRaises(ValueError):
            self.controller.preview_question(hidden["record_id"],**hidden["options"],anchored_open_prompt="yellow_box")
        with self.assertRaises(ValueError):
            self.controller.prepare_question(self.record_id,user_selected_record=True,anchored_open_prompt="grounded")

    def test_anchored_worker_can_use_old_exact_near_hand_audio_only_with_current_hand_evidence(self):
        near_text = "I mean the one beside your hand. What is it?"
        self.voice.question_audio_ready = lambda text, **options: {"status":"ready" if text == near_text else "unavailable"}
        question, error = self.worker()._prepare_record(self.anchored_job())
        self.assertIsNone(error)
        self.assertEqual(question["question_text"], near_text)
        self.assertIsNone(question["candidate_class"])
        held = self.anchored_job(relation="held",holding_confirmed=True)
        with self.assertRaises(ValueError):
            self.controller.preview_question(held["record_id"],**held["options"],anchored_open_prompt="near_hand_retry")

    def test_no_dynamic_preparer_returns_unavailable_promptly(self):
        voice=FakePreparedVoice();voice.prepare_question_audio=lambda *args,**kwargs:None
        result=prepare_question_audio(voice,"Question?",timeout_seconds=180.)
        self.assertEqual(result["reason"],"dynamic_speech_not_ready")
        self.assertEqual(voice.asked,[])

    def test_silence_followup_is_prepared_in_same_voice_and_existing_conversation_bound(self):
        self.voice.ready.set()
        question=self.controller.prepare_question(self.record_id,user_selected_record=True)
        calls=[]
        def answer(text,*,timeout_seconds):
            calls.append((text,timeout_seconds))
            return ({"status":"timeout","diagnostics":{"stage":"recognize"}} if len(calls)==1 else
                    {"status":"recognized","text":"yes","confidence":.99})
        self.voice.ask=answer
        result=conduct_voice_dialogue(self.controller,question["question_id"],self.voice,timeout_seconds=12.)
        self.assertTrue(result["applied"])
        self.assertEqual(len(calls),2)
        self.assertEqual(calls[1][0],"Did you say something? Is that a speaker?")
        self.assertTrue(all(0<limit<=12. for _,limit in calls))
        self.assertEqual(self.controller.get_question(question["question_id"])["conversation_deadline_monotonic"],130.)

    def test_worker_default_uses_selected_factory_and_disabled_construction_does_not_queue(self):
        with patch("data_collection.Camera.voice_profiles.configured_local_recognizer",return_value=self.voice) as configured:
            worker=VoiceFeedbackWorker(self.controller,voice_language="en-US")
        self.addCleanup(worker.close)
        configured.assert_called_once_with(enable=False,language="en-US")
        self.assertFalse(worker.submit("not-active"))
        self.assertFalse(self.voice.preparing.is_set())

    def test_worker_cleanup_does_not_close_injected_shared_speaker_or_require_blocked_voice_close(self):
        from data_collection.Camera.voice_profiles import UnavailableVoiceSpeaker
        shared=Mock();self.voice.selected_speaker=shared;self.voice.owns_selected_speaker=False
        worker=self.worker();worker.close();shared.close.assert_not_called()
        self.voice.selected_speaker=UnavailableVoiceSpeaker("not_approved",profile_id="system")
        self.voice.owns_selected_speaker=True
        worker.close()  # A fail-closed selection owns no synthesis process.


class DynamicVoiceAdapterTests(unittest.TestCase):
    def test_cloud_default_binds_selected_voice_before_any_capture_and_peek_does_not_prepare(self):
        selected=Mock()
        selected.resolve.return_value={"status":"unavailable","reason":"dynamic_speech_not_ready"}
        capture=Mock();client=Mock()
        with patch("data_collection.Camera.voice_profiles.configured_cached_speaker",return_value=selected) as configured:
            voice=CloudVoiceFeedback(enable=True,allow_cloud_audio=True,language="en-US",capture=capture,client=client)
        result=voice.ask("Is that a speaker?")
        configured.assert_called_once_with(enable=True,language="en-US")
        self.assertFalse(result["network_request_attempted"])
        selected.prepare_question.assert_not_called();selected.speak.assert_not_called()
        capture.assert_not_called();client.transcribe.assert_not_called()

    def test_disabled_cloud_does_not_read_configuration_or_prepare(self):
        with patch("data_collection.Camera.voice_profiles.configured_cached_speaker") as configured:
            voice=CloudVoiceFeedback(enable=False,allow_cloud_audio=True,language="en-US")
            self.assertIsNone(voice.prepare_question_audio("Question?"))
        configured.assert_not_called()

    def test_local_ready_peek_and_ask_preserve_ram_audio_source_without_starting_generation(self):
        preparer=Mock()
        ready=Mock(return_value={"status":"ready","wav_bytes":wav_question(),"profile_id":"cosyvoice-native",
            "voice_audio_source":"dynamic_ram"})
        runner=Mock(return_value=SimpleNamespace(returncode=0,stdout=json.dumps({
            "status":"recognized","text":"yes","confidence":.9}),stderr=""))
        voice=SapiLocalVoice(enable_local_voice=True,language="en-US",wav_resolver=ready,
            question_preparer=preparer,question_ready=ready,runner=runner)
        with patch("data_collection.Camera.recognition_voice_feedback.os.name","nt"):
            result=voice.ask("Is that a speaker?",timeout_seconds=12.)
        self.assertEqual(result["voice_audio_source"],"dynamic_ram")
        preparer.assert_not_called();runner.assert_called_once()


if __name__=="__main__":unittest.main()
