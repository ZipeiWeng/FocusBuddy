"""Real local-question storage/gate/live-preview path; mocked speech only."""
from copy import deepcopy
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from data_collection.Camera.local_question_fallback import LocalQuestionFallback
from data_collection.Camera.local_question_memory import LocalQuestionMemoryAdapter
from data_collection.Camera.recognition_memory import RecognitionMemory, validate_local_question_candidate
from data_collection.Camera.recognition_voice_feedback import VoiceFeedbackController, VoiceFeedbackWorker
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback, WINDOW
from data_collection.Camera.voice_interaction_gate import InteractionQuestionGate
from tests.test_local_question_fallback import descriptor, fixture as local_fixture
from tests.test_recognition_voice_preview import Display
from tests.test_voice_interaction_feedback import frame_values


class LocalQuestionIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name);self.memory=RecognitionMemory(self.root/"memory")
        self.display=Display();self.tick=threading.Event()

    def wait(self,predicate,pump=lambda:None,timeout=2.):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            pump()
            if predicate():return
            self.tick.wait(.003)
        self.fail("Mock local-question operation did not complete")

    def bundle(self,*,box=None,confidence=.45):
        fallback=LocalQuestionFallback(wait_seconds=0.);gate=InteractionQuestionGate();frames={}
        for number in (1,2,3):
            image,meta,pose,hand,_=frame_values(number,box=box);frames[number]=(image,meta)
            _,verification,detections=local_fixture(number,confidence=confidence,box=box or [125,140,145,166])
            verification.update({key:meta[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")})
            verification["objects"][0]["local_track_features"]=descriptor()
            result=fallback.observe(meta,verification,pose,hand,detections)
            assessment=gate.observe(meta,pose,hand,result["question_targets"])
        raw=result["source_proposals"][0]
        adapter=LocalQuestionMemoryAdapter(self.memory,enabled=True)
        self.addCleanup(adapter.close)
        self.assertTrue(adapter.submit(raw));self.assertTrue(adapter.flush())
        refs=adapter.stats()["recent_record_refs"];self.assertEqual(len(refs),1)
        source_image,source_meta=frames[raw["frame_id"]]
        return {"raw":raw,"adapter":adapter,"record_id":refs[0]["record_id"],"refs":refs,
            "targets":result["question_targets"],"assessment":assessment,"current_meta":meta,
            "current_image":image,"source_image":source_image,"source_meta":source_meta,
            "fallback":fallback,"gate":gate}

    def present(self,preview,bundle,*,displayed=True):
        if displayed:self.display.imshow("MAIN LIVE",bundle["current_image"])
        current=deepcopy(bundle["current_meta"]);current["received_monotonic"]=time.monotonic()
        preview.present(bundle["source_image"],bundle["source_meta"],[bundle["record_id"]],self.display,
            record_refs=bundle["refs"],question_targets=bundle["targets"],
            interaction_assessment=bundle["assessment"],current_meta=current,
            current_image=bundle["current_image"],current_frame_displayed=displayed)

    def test_metadata_local_candidate_never_becomes_ai_evidence_or_training_permission(self):
        bundle=self.bundle();raw=deepcopy(bundle["raw"]);saved=self.memory.get(bundle["record_id"])
        self.assertEqual((saved["verification_status"],saved["label_source"]),("LOCAL_CANDIDATE","Local"))
        self.assertIsNone(saved["object_class"]);self.assertIsNone(saved["ai_result"])
        self.assertEqual(saved["original_evidence"],raw)
        self.assertFalse(saved["bbox_verified"]);self.assertFalse(saved["training_eligible"])
        self.assertFalse(saved["training_image_consent"])
        self.assertFalse(bundle["adapter"].stats()["local_candidates_are_ai_results"])
        self.assertFalse(bundle["adapter"].submit(raw),"Same source/track import is deduplicated")
        self.assertEqual(self.memory.list_training_samples(),[])
        self.assertFalse(any(p.suffix in (".png",".wav",".avi",".pt") for p in self.root.rglob("*")))

    def test_contract_rejects_ai_disguise_wrong_source_and_nonmetadata_payloads(self):
        bundle=self.bundle();adapter=bundle["adapter"]
        for change in ("ai","object_class","source_hash","source_box","track","pixels"):
            wrong=deepcopy(bundle["raw"])
            if change=="ai":wrong["ai_result"]={"object_class":"camera","uncertainty":.1}
            elif change=="object_class":wrong["object_class"]="bottle"
            elif change=="source_hash":wrong["source"]["source_frame_sha256"]="f"*64
            elif change=="source_box":wrong["target_bbox_xyxy"][0]+=1
            elif change=="track":wrong["generation"]=None
            else:wrong["image_bytes"]=b"not allowed"
            with self.subTest(change=change):
                self.assertFalse(adapter.submit(wrong))
                if change!="pixels":
                    with self.assertRaises(ValueError):validate_local_question_candidate(wrong)
        self.assertEqual(adapter.stats()["storage_operations_succeeded"],1)

    def test_disabled_and_ephemeral_adapter_open_no_database_or_worker(self):
        for enabled,mode in ((False,"development"),(True,"ephemeral")):
            memory=RecognitionMemory(self.root/(mode+str(enabled)))
            adapter=LocalQuestionMemoryAdapter(memory,enabled=enabled,logging_mode=mode)
            try:
                self.assertFalse(adapter.submit({}));self.assertIsNone(adapter._thread)
                self.assertFalse(memory.directory.exists())
            finally:adapter.close()

    def test_open_local_question_does_not_treat_yes_as_a_category(self):
        bundle=self.bundle()
        context=LocalVoicePreviewFeedback.interaction_bindings(bundle["refs"],bundle["targets"],
            bundle["assessment"],bundle["current_meta"])[bundle["record_id"]]
        controller=VoiceFeedbackController(self.memory)
        question=controller.prepare_question(bundle["record_id"],live_context_verified=True,interaction_context=context)
        before=self.memory.get(bundle["record_id"])
        self.assertEqual(question["question_intent"],"object_identity")
        self.assertEqual(question["question_text"],"What's the item by your hand?")
        self.assertEqual(question["evidence_source"],"local_detection")
        self.assertIsNone(question["candidate_class"]);self.assertIsNone(question["ai_uncertainty"])
        self.assertTrue(controller.current_target_presented(question["question_id"],{
            "presentation_kind":"live_current_target","current_identity":deepcopy(context["current_identity"]),
            "bbox_xyxy":deepcopy(context["current_bbox_xyxy"]),"target_id":context["target_id"],
            "target_generation":context["target_generation"]}))
        answer=controller.apply_response(question["question_id"],"yes")
        self.assertFalse(answer["applied"]);self.assertEqual(self.memory.get(bundle["record_id"]),before)
        self.assertNotEqual(answer["status"],"presentation_required","Bare yes must fail semantics after a valid synthetic ACK")

    def test_low_level_local_question_cannot_bypass_live_ack_or_direct_worker_queue(self):
        bundle=self.bundle()
        context=LocalVoicePreviewFeedback.interaction_bindings(bundle["refs"],bundle["targets"],
            bundle["assessment"],bundle["current_meta"])[bundle["record_id"]]
        controller=VoiceFeedbackController(self.memory)
        question=controller.prepare_question(bundle["record_id"],live_context_verified=True,interaction_context=context)
        before=self.memory.get(bundle["record_id"])
        result=controller.apply_response(question["question_id"],"camera")
        self.assertEqual(result["status"],"presentation_required");self.assertFalse(result["applied"])
        self.assertEqual(self.memory.get(bundle["record_id"]),before)
        recognizer=Mock();worker=VoiceFeedbackWorker(controller,enable_local_voice=True,recognizer=recognizer,
            context_validator=lambda question:True)
        try:
            self.assertFalse(worker.submit(question["question_id"]))
            self.assertIsNone(worker._thread);recognizer.ask.assert_not_called()
        finally:worker.close()

    def test_local_context_cannot_rebind_saved_candidate_to_another_track_or_manual_source_review(self):
        bundle=self.bundle()
        context=LocalVoicePreviewFeedback.interaction_bindings(bundle["refs"],bundle["targets"],
            bundle["assessment"],bundle["current_meta"])[bundle["record_id"]]
        before=self.memory.get(bundle["record_id"])
        for field in ("target_id","target_generation"):
            wrong=deepcopy(context);wrong[field]="replaced"
            with self.subTest(field=field),self.assertRaises(ValueError):
                VoiceFeedbackController(self.memory).prepare_question(bundle["record_id"],
                    live_context_verified=True,interaction_context=wrong)
        with self.assertRaises(ValueError):
            VoiceFeedbackController(self.memory).prepare_question(bundle["record_id"],user_selected_record=True,
                interaction_context=context)
        self.assertEqual(self.memory.get(bundle["record_id"]),before)

    def test_real_live_gate_and_ack_accept_explicit_name_with_truthful_local_provenance(self):
        bundle=self.bundle();before=self.memory.get(bundle["record_id"]);source=bundle["source_image"].copy()
        self.assertTrue(bundle["assessment"]["decisions"][0]["eligible"])
        seen=[];recognizer=Mock()
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        self.addCleanup(preview.close,self.display)
        def answer(text,**kwargs):
            question=preview.controller.get_question(preview.controller._active);seen.append(question)
            self.assertEqual(text,"What's the item by your hand?")
            self.assertEqual(question["current_target_presentation"]["presentation_kind"],"live_current_target")
            self.assertEqual(question["evidence_source"],"local_detection")
            return {"status":"recognized","text":"speaker","confidence":.99}
        recognizer.ask.side_effect=answer
        self.wait(lambda:self.memory.get(bundle["record_id"])["verification_status"]=="USER_CONFIRMED",
            lambda:self.present(preview,bundle))
        saved=self.memory.get(bundle["record_id"])
        self.assertEqual(saved["object_class"],"speaker");self.assertEqual(len(seen),1)
        proof=saved["corrections"][-1]["confirmation_context"]
        self.assertEqual(proof["evidence_source"],"local_detection")
        self.assertFalse(proof["bbox_verified"]);self.assertFalse(proof["training_authorization"])
        self.assertIsNone(saved["ai_result"]);self.assertEqual(saved["original_evidence"],before["original_evidence"])
        self.assertEqual(self.memory.list_training_samples(),[])
        self.assertTrue(all(name!="FocusBuddy source review" and name!=WINDOW for name,_ in self.display.shown))
        np.testing.assert_array_equal(bundle["source_image"],source)

    def test_no_interaction_or_no_actual_live_display_never_starts_speech(self):
        for kind in ("background","no_ack","invalid_contract","unvalidated_track"):
            with self.subTest(kind=kind):
                bundle=self.bundle(box=[20,20,60,80] if kind=="background" else None)
                if kind=="invalid_contract":bundle["targets"][0]["local_question_contract"]="not-local"
                if kind=="unvalidated_track":bundle["targets"][0]["tracking_validation"]["status"]="INVALID"
                recognizer=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
                try:
                    for _ in range(3):self.present(preview,bundle,displayed=kind!="no_ack")
                    if kind=="invalid_contract":
                        self.wait(lambda:not preview.worker.pending_status()["pending_questions"])
                    else:self.assertIsNone(preview.worker._thread)
                    recognizer.ask.assert_not_called()
                    self.assertIsNone(preview.live_question_overlay())
                    self.assertEqual(self.memory.get(bundle["record_id"])["verification_status"],"LOCAL_CANDIDATE")
                finally:preview.close(self.display)

    def test_changed_generation_cannot_apply_a_late_local_name(self):
        bundle=self.bundle();before=self.memory.get(bundle["record_id"])
        entered=threading.Event();release=threading.Event();recognizer=Mock()
        def answer(*args,**kwargs):
            entered.set();release.wait(1.)
            return {"status":"recognized","text":"camera","confidence":.99}
        recognizer.ask.side_effect=answer;preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        try:
            self.wait(entered.is_set,lambda:self.present(preview,bundle))
            replaced={**bundle,"targets":deepcopy(bundle["targets"])}
            image,meta,pose,hand,_=frame_values(4,generation="replacement")
            target=replaced["targets"][0];target["generation"]="replacement"
            target["object_key"]=target["track_id"]+":replacement"
            for field in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256"):
                target[field]=meta[field]
            target["tracking_validation"].update(current_frame_id=meta["frame_id"],current_session_id=meta["session_id"],
                current_sample_id=meta["sample_id"],current_source_frame_sha256=meta["source_frame_sha256"])
            replaced.update(current_meta=meta,current_image=image,
                assessment=bundle["gate"].observe(meta,pose,hand,[target]))
            self.present(preview,replaced);release.set()
            results=[]
            def complete():results.extend(preview.poll());return bool(results)
            self.wait(complete,lambda:self.present(preview,replaced))
            self.assertFalse(any(x.get("applied") is True for x in results))
            self.assertEqual(self.memory.get(bundle["record_id"]),before)
            self.assertEqual(recognizer.ask.call_count,1)
        finally:release.set();preview.close(self.display)


if __name__=="__main__":unittest.main()
