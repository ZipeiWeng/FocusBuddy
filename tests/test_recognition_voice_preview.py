"""Source-card + actual local SQLite + mock speech, never real audio/UI/API."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from data_collection.Camera.ai_discovery_memory import AiDiscoveryMemoryAdapter
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback,WINDOW
from tests.test_ai_discovery_memory import proposal
from tests.test_ai_scene_discovery import scene
from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry


class Display:
    WND_PROP_VISIBLE=cv2.WND_PROP_VISIBLE
    FONT_HERSHEY_SIMPLEX=cv2.FONT_HERSHEY_SIMPLEX
    rectangle=staticmethod(cv2.rectangle)
    resize=staticmethod(cv2.resize)
    putText=staticmethod(cv2.putText)
    def __init__(self):self.shown=[];self.destroyed=[];self.visible=True
    def imshow(self,name,image):self.shown.append((name,image.copy()))
    def getWindowProperty(self,*args):return 1 if self.visible else -1
    def destroyWindow(self,name):self.destroyed.append(name)


class VoicePreviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.memory=RecognitionMemory(self.root/"memory")
        self.image=np.random.default_rng(3).integers(0,255,(90,100,3),dtype=np.uint8)
        self.meta={"session_id":"session","sample_id":"sample-5","frame_id":5,
            "timestamp_utc":"2026-12-08T15:00:05Z",
            "source_frame_sha256":hashlib.sha256(self.image.tobytes()).hexdigest()}
        item=proposal(uncertainty=.65,live_eligible=False)
        item["origin_source"].update(self.meta)
        sink=AiDiscoveryMemoryAdapter(self.memory,enabled=True)
        self.assertTrue(sink.submit(item));self.assertTrue(sink.flush(2));sink.close()
        self.identifier=self.memory.list_records()[0]["record_id"]
        self.display=Display()

    def wait_until(self,predicate,pump):
        until=time.monotonic()+2
        while time.monotonic()<until:
            pump()
            if predicate():return
            time.sleep(.005)
        self.fail("Synthetic worker did not complete within bound")

    def test_default_no_microphone_no_display_no_database_read(self):
        memory=Mock();voice=Mock()
        preview=LocalVoicePreviewFeedback(memory,recognizer=voice,presentation_mode="source_review")
        self.assertEqual(preview.controller.voice_language,"en-US")
        self.assertEqual(preview.worker.timeout,15.)
        preview.present(self.image,self.meta,[self.identifier],self.display);preview.close(self.display)
        memory.get.assert_not_called();voice.ask.assert_not_called()
        self.assertEqual(self.display.shown,[])

    def test_offerability_is_exact_fresh_and_excludes_previously_queued_sources(self):
        recognizer=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        self.addCleanup(preview.close,self.display)
        meta={**self.meta,'received_monotonic':100.}
        context={'eligible':True,'trusted':True,'current_target_reliable':True,'target_id':'track',
            'target_generation':'generation','current_identity':deepcopy(self.meta),
            'subject_source':deepcopy(self.meta),'current_bbox_xyxy':[10,10,20,20]}
        preview._pending_live={'identity':deepcopy(self.meta),'bindings':{self.identifier:context}}
        with patch.object(self.memory,'get',side_effect=AssertionError('No DB read')):
            self.assertEqual(preview.offerable_target_count(meta,now=101.),1)
            self.assertEqual(preview.offerable_target_count(meta,now=102.001),0)
            changed={**meta,'frame_id':6}
            self.assertEqual(preview.offerable_target_count(changed,now=101.),0)
            key=(self.identifier,self.meta['session_id'],self.meta['frame_id'],self.meta['source_frame_sha256'],('track','generation'))
            preview._seen.add(key)
            self.assertEqual(preview.offerable_target_count(meta,now=101.),0)
        recognizer.ask.assert_not_called()
        self.assertFalse(preview._live_displayed)

    def test_retained_context_never_enqueues_after_two_seconds_or_when_new_offers_disabled(self):
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=Mock())
        self.addCleanup(preview.close,self.display)
        context={'eligible':True,'trusted':True,'current_target_reliable':True,'target_id':'track',
            'target_generation':'generation','current_identity':deepcopy(self.meta),
            'subject_source':deepcopy(self.meta),'current_bbox_xyxy':[10,10,20,20]}
        for age,allowed in ((2.5,True),(1.,False)):
            meta={**self.meta,'received_monotonic':100.-age,'voice_new_offers_allowed':allowed}
            with patch('data_collection.Camera.recognition_voice_preview.time.monotonic',return_value=100.), \
                    patch.object(preview,'interaction_bindings',return_value={self.identifier:context}), \
                    patch.object(preview.worker,'active_question',return_value=None), \
                    patch.object(preview.worker,'offer_record',return_value=False)as offer:
                preview.present(self.image,meta,[self.identifier],self.display,current_meta=meta,
                    current_image=self.image,current_frame_displayed=True)
                offer.assert_not_called()

    def test_opted_in_cloud_uses_existing_english_voice_with_a_bounded_complete_six_second_turn(self):
        voice=Mock()
        preview=LocalVoicePreviewFeedback(Mock(),recognizer=voice,voice_backend="openai",allow_cloud_audio=True,presentation_mode="source_review")
        try:
            self.assertEqual(preview.controller.voice_language,"en-US")
            self.assertEqual(preview.worker.voice_language,"en-US")
            self.assertEqual(preview.controller.timeout,45.)
            self.assertEqual(preview.worker.timeout,40.)
            self.assertFalse(preview.enabled);voice.ask.assert_not_called()
        finally:preview.close(self.display)

    def test_preparing_voice_card_has_no_question_id_ack_or_microphone_until_ready(self):
        from tests.test_dynamic_voice_dialogue import FakePreparedVoice
        voice=FakePreparedVoice()
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=voice,
            voice_language="en-US",require_interaction=False,presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        pump=lambda:preview.present(self.image,self.meta,[self.identifier],self.display)
        with patch.object(preview.worker,"acknowledge_presented",wraps=preview.worker.acknowledge_presented) as acknowledge, \
                patch.object(self.display,"putText",side_effect=cv2.putText) as put_text:
            self.wait_until(lambda:voice.preparing.is_set() and bool(self.display.shown),pump)
            active=preview.worker.active_question()
            self.assertEqual(active["status"],"preparing_audio")
            self.assertIsNone(active["question_id"])
            self.assertIsNone(preview.controller._active)
            self.assertEqual(voice.asked,[])
            acknowledge.assert_not_called()
            self.assertTrue(any("Preparing selected voice; microphone is OFF" in call.args[1]
                for call in put_text.call_args_list))
            voice.ready.set()
            self.wait_until(lambda:self.memory.get(self.identifier)["verification_status"]=="USER_CONFIRMED",pump)
            self.assertTrue(acknowledge.called)
            self.assertTrue(all(isinstance(call.args[0],str) and call.args[0]
                for call in acknowledge.call_args_list))

    def test_english_question_and_explicit_correction_use_same_database_protocol(self):
        calls=[]
        class Recognizer:
            def ask(inner,question,**kwargs):
                calls.append(question)
                self.assertTrue(self.display.shown)
                self.assertEqual(question,"Is that a speaker?")
                self.assertNotIn("扬声器",question)
                return {"status":"recognized","text":"No, it's a circuit board","confidence":.98}
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=Recognizer(),voice_language="en-US",require_interaction=False,presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        self.wait_until(lambda:self.memory.get(self.identifier)["verification_status"]=="USER_CONFIRMED",
            lambda:preview.present(self.image,self.meta,[self.identifier],self.display))
        self.assertEqual(len(calls),1)
        self.assertEqual(self.memory.get(self.identifier)["object_class"],"circuit board")
        self.assertFalse(self.memory.get(self.identifier)["bbox_verified"])

    def test_actual_candidate_to_user_confirmed_after_one_box_display(self):
        before=self.image.copy();calls=[]
        class Recognizer:
            def ask(inner,*args,**kwargs):
                self.assertTrue(self.display.shown,"Speech cannot precede actual source-card imshow")
                calls.append(args)
                return {"status":"recognized","text":"是","confidence":.99}
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=Recognizer(),require_interaction=False,presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        pump=lambda:preview.present(self.image,self.meta,[self.identifier],self.display)
        self.wait_until(lambda:self.memory.get(self.identifier)["verification_status"]=="USER_CONFIRMED",pump)
        confirmed=self.memory.get(self.identifier)
        self.assertFalse(confirmed["bbox_verified"])
        self.assertFalse(confirmed["training_sample_saved"])
        self.assertEqual(confirmed["object_class"],"speaker")
        self.assertEqual(len(calls),1)
        np.testing.assert_array_equal(self.image,before)
        self.assertEqual(self.display.shown[0][0],WINDOW)
        self.assertEqual(self.display.shown[0][1].shape,(180,200,3))
        self.assertEqual(list(self.root.rglob("*.png")),[])
        self.assertEqual(list(self.root.rglob("*.wav")),[])
        self.assertEqual(list(self.root.rglob("*.pt")),[])

    def test_mismatched_pixels_never_show_or_ask(self):
        voice=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=voice,require_interaction=False,presentation_mode="source_review")
        preview.present(np.zeros_like(self.image),self.meta,[self.identifier],self.display)
        preview.close(self.display)
        voice.ask.assert_not_called();self.assertEqual(self.display.shown,[])

    def test_provider_filtered_low_confidence_box_is_only_a_review_proposal(self):
        registry=AiSceneDiscoveryRegistry();self.addCleanup(registry.close)
        registry.observe(self.image,self.meta,{})
        snapshot=scene(self.meta,name="speaker",uncertainty=.65,box=[10,20,50,70])
        annotation=snapshot["events"][0]["scene_annotation"]
        item=annotation["observed_objects"][0]
        item.update(object_class=None,source_bbox_xyxy=None)
        result=annotation["result"]
        result.update(raw_observation_contract="provider_schema_objects_before_reliability_filter_v1",
            raw_observed_coordinate_space="api_reference_image_pixels",raw_observed_image_size=[100,90],
            raw_observed_objects=[{"object_class":"speaker","candidate_class":"speaker",
                "uncertainty":.65,"visibility":"visible","bbox_xyxy":[10,20,50,70]}])
        discovered=registry.observe(self.image,self.meta,snapshot)
        self.assertEqual(discovered["objects"],[])
        self.assertIsNone(discovered["source_proposals"][0]["source_bbox_xyxy"])
        sink=AiDiscoveryMemoryAdapter(self.memory,enabled=True)
        sink.observe(discovered);self.assertTrue(sink.flush(2));identifier=sink.stats()["recent_record_ids"][-1];sink.close()
        before=self.memory.get(identifier)
        self.assertIsNone(before["target_bbox_xyxy"])
        self.assertEqual(before["review_bbox_status"],"UNVERIFIED_MODEL_PROPOSAL")
        voice=Mock();voice.ask.return_value={"status":"recognized","text":"是","confidence":.99}
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=voice,require_interaction=False,presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        self.wait_until(lambda:self.memory.get(identifier)["verification_status"]=="USER_CONFIRMED",
            lambda:preview.present(self.image,self.meta,[identifier],self.display))
        confirmed=self.memory.get(identifier)
        self.assertFalse(confirmed["bbox_verified"])
        self.assertIsNone(confirmed["target_bbox_xyxy"])
        self.assertFalse(confirmed["training_eligible"])

    def test_raw_review_box_with_mismatched_label_is_not_a_question_target(self):
        registry=AiSceneDiscoveryRegistry();self.addCleanup(registry.close)
        registry.observe(self.image,self.meta,{})
        snapshot=scene(self.meta,name="speaker",uncertainty=.65)
        annotation=snapshot["events"][0]["scene_annotation"]
        annotation["observed_objects"][0].update(object_class=None,source_bbox_xyxy=None)
        annotation["result"].update(raw_observation_contract="provider_schema_objects_before_reliability_filter_v1",
            raw_observed_coordinate_space="api_reference_image_pixels",raw_observed_image_size=[100,90],
            raw_observed_objects=[{"object_class":"keyboard","candidate_class":"keyboard",
                "uncertainty":.65,"visibility":"visible","bbox_xyxy":[10,20,50,70]}])
        result=registry.observe(self.image,self.meta,snapshot)
        self.assertNotIn("review_bbox_xyxy",result["source_proposals"][0])

    def test_wrong_saved_source_does_not_question_current_object(self):
        voice=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=voice,require_interaction=False,presentation_mode="source_review")
        other={**self.meta,"frame_id":6,"sample_id":"sample-6"}
        preview.present(self.image,other,[self.identifier],self.display)
        self.wait_until(lambda:bool(preview.poll()),lambda:None)
        preview.close(self.display)
        voice.ask.assert_not_called();self.assertEqual(self.display.shown,[])
        self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")

    def test_closing_card_during_answer_cancels_confirmation(self):
        import threading
        started=threading.Event();release=threading.Event()
        class Recognizer:
            def ask(inner,*args,**kwargs):
                started.set();release.wait(1)
                return {"status":"recognized","text":"是","confidence":.99}
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=Recognizer(),require_interaction=False,presentation_mode="source_review")
        self.addCleanup(preview.close,self.display)
        pump=lambda:preview.present(self.image,self.meta,[self.identifier],self.display)
        self.wait_until(started.is_set,pump)
        self.display.visible=False;pump();release.set()
        self.wait_until(lambda:bool(preview.poll()),lambda:None)
        self.assertEqual(self.memory.get(self.identifier)["verification_status"],"PSEUDO_LABEL")
        self.assertNotIn("FocusBuddy | single",self.display.destroyed)


if __name__=="__main__":unittest.main()
