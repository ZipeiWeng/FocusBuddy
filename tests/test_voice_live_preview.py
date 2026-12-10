"""Current-target dialogue on a live main view, no hardware, API or pictures saved."""
from copy import deepcopy
import threading
import time
import unittest
from unittest.mock import Mock

import numpy as np

from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback,WINDOW
from tests import test_voice_interaction_feedback as fixtures


class LiveVoicePreviewTests(unittest.TestCase):
    setUp=fixtures.VoiceInteractionFeedbackTests.setUp
    bundle=fixtures.VoiceInteractionFeedbackTests.bundle
    wait=fixtures.VoiceInteractionFeedbackTests.wait

    def present(self,preview,bundle,*,displayed=True,current_image=None,refresh_stamp=True):
        current_image=(np.random.default_rng(bundle["current_meta"]["frame_id"]).integers(0,255,(240,320,3),dtype=np.uint8)
            if current_image is None else current_image)
        if displayed:self.display.imshow("MAIN LIVE",current_image)
        current_meta=deepcopy(bundle["current_meta"])
        if refresh_stamp:current_meta["received_monotonic"]=time.monotonic()
        return preview.present(bundle["source_image"],bundle["source_meta"],[bundle["record_id"]],self.display,
            record_refs=bundle["refs"],question_targets=bundle["targets"],interaction_assessment=bundle["assessment"],
            current_meta=current_meta,current_image=current_image,current_frame_displayed=displayed)

    def advance(self,bundle,number,*,generation="generation"):
        image,meta,pose,roi,target=fixtures.frame_values(number,generation)
        target.update(origin_source=deepcopy(bundle["origin"]),
            source_bbox_xyxy=deepcopy(bundle["refs"][0]["source_bbox_xyxy"]),source_box_kind="source")
        assessment=self.gate.observe(meta,pose,roi,[target]);result=deepcopy(bundle)
        result.update(current_meta=meta,targets=[target],assessment=assessment)
        return result,image

    def test_default_live_ack_uses_actual_current_frame_and_never_claims_historical_photo_was_shown(self):
        bundle=self.bundle();before=self.memory.get(bundle["record_id"]);recognizer=Mock();seen=[]
        preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        self.addCleanup(preview.close,self.display)
        def answer(text,**kwargs):
            question=preview.controller.get_question(preview.controller._active);seen.append(question)
            self.assertEqual(preview.presentation_mode,"live")
            self.assertTrue(self.display.shown)
            self.assertTrue(all(name=="MAIN LIVE" for name,image in self.display.shown))
            receipt=question["current_target_presentation"]
            self.assertEqual(receipt["presentation_kind"],"live_current_target")
            self.assertEqual(receipt["current_identity"]["frame_id"],bundle["current_meta"]["frame_id"])
            self.assertEqual(question["source_identity"]["frame_id"],bundle["source_meta"]["frame_id"])
            self.assertNotEqual(question["source_identity"]["frame_id"],receipt["current_identity"]["frame_id"])
            self.assertNotIn("source_card_visible",question["interaction_context"])
            return {"status":"recognized","text":"yes","confidence":.99}
        recognizer.ask.side_effect=answer
        self.wait(lambda:self.memory.get(bundle["record_id"])["verification_status"]=="USER_CONFIRMED",
            lambda:self.present(preview,bundle))
        saved=self.memory.get(bundle["record_id"])
        self.assertEqual(len(seen),1);self.assertFalse(saved["bbox_verified"])
        self.assertEqual(saved["original_evidence"],before["original_evidence"])
        self.assertFalse(list(self.root.rglob("*.png")));self.assertFalse(list(self.root.rglob("*.wav")))

    def test_missing_current_pixels_display_ack_or_current_identity_stays_silent(self):
        for kind in ("missing_pixels","not_displayed","wrong_pixel_hash","background","unvalidated"):
            with self.subTest(kind=kind):
                bundle=self.bundle(first=10,box=[20,20,60,80] if kind=="background" else None)
                recognizer=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer,require_interaction=False)
                try:
                    image=np.random.default_rng(bundle["current_meta"]["frame_id"]).integers(0,255,(240,320,3),dtype=np.uint8)
                    if kind=="wrong_pixel_hash":image=np.zeros_like(image)
                    if kind=="unvalidated":bundle["targets"][0]["tracking_validation"]["status"]="UNRELIABLE"
                    preview.present(bundle["source_image"],bundle["source_meta"],[bundle["record_id"]],self.display,
                        record_refs=bundle["refs"],question_targets=bundle["targets"],interaction_assessment=bundle["assessment"],
                        current_meta=bundle["current_meta"],current_image=None if kind=="missing_pixels" else image,
                        current_frame_displayed=kind!="not_displayed")
                    recognizer.ask.assert_not_called();self.assertIsNone(preview.worker._thread)
                    self.assertFalse(any(name==WINDOW for name,image in self.display.shown))
                finally:preview.close(self.display)

    def test_source_advances_for_same_target_but_replacement_cancels_a_late_yes(self):
        for replaced in (False,True):
            with self.subTest(replaced=replaced):
                bundle=self.bundle(first=20 if replaced else 1);before=self.memory.get(bundle["record_id"])
                entered=threading.Event();release=threading.Event();recognizer=Mock()
                def answer(*args,**kwargs):
                    entered.set();release.wait(1.)
                    return {"status":"recognized","text":"yes","confidence":.99}
                recognizer.ask.side_effect=answer
                preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
                try:
                    self.wait(entered.is_set,lambda:self.present(preview,bundle))
                    changed,image=self.advance(bundle,bundle["current_meta"]["frame_id"]+1,
                        generation="replacement" if replaced else "generation")
                    self.present(preview,changed,current_image=image);release.set()
                    results=[]
                    def complete():results.extend(preview.poll());return bool(results)
                    self.wait(complete,lambda:self.present(preview,changed,current_image=image))
                    self.assertEqual(recognizer.ask.call_count,1)
                    self.assertEqual(any(result.get("applied") is True for result in results),not replaced)
                    if replaced:self.assertEqual(self.memory.get(bundle["record_id"]),before)
                    self.assertFalse(any(name==WINDOW for name,image in self.display.shown))
                finally:release.set();preview.close(self.display)

    def test_live_overlay_only_draws_current_valid_target_on_a_copy_and_prerender_does_not_ack(self):
        bundle=self.bundle();entered=threading.Event();release=threading.Event();recognizer=Mock()
        def answer(*args,**kwargs):entered.set();release.wait(1.);return {"status":"recognized","text":"yes","confidence":.99}
        recognizer.ask.side_effect=answer;preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        try:
            self.wait(entered.is_set,lambda:self.present(preview,bundle))
            overlay=preview.live_question_overlay();self.assertIsNotNone(overlay)
            current=np.random.default_rng(bundle["current_meta"]["frame_id"]).integers(0,255,(240,320,3),dtype=np.uint8)
            before=current.copy();annotated=preview.annotate_live(current,bundle["current_meta"],self.display)
            np.testing.assert_array_equal(current,before);self.assertEqual(annotated.shape,current.shape)
            self.assertFalse(np.array_equal(current,annotated))
            wrong=preview.annotate_live(bundle["source_image"],bundle["source_meta"],self.display)
            np.testing.assert_array_equal(wrong,bundle["source_image"])
            newer,image=self.advance(bundle,3)
            self.present(preview,newer,displayed=False,current_image=image)
            self.assertEqual(preview.live_question_overlay()["current_identity"]["frame_id"],2)
            rendered=preview.annotate_live(image,newer["current_meta"],self.display)
            self.assertFalse(np.array_equal(rendered,image))
            self.assertEqual(recognizer.ask.call_count,1)
            self.assertFalse(any(name==WINDOW for name,image in self.display.shown))
        finally:release.set();preview.close(self.display)

    def test_stale_live_frame_cannot_ack_or_apply_an_answer(self):
        bundle=self.bundle();bundle["current_meta"]["received_monotonic"]=time.monotonic()-5
        recognizer=Mock();preview=LocalVoicePreviewFeedback(self.memory,enabled=True,recognizer=recognizer)
        try:
            self.present(preview,bundle,refresh_stamp=False)
            self.wait(lambda:not preview.worker.pending_status()["pending_questions"],lambda:self.present(preview,bundle,refresh_stamp=False))
            recognizer.ask.assert_not_called();self.assertIsNone(preview.live_question_overlay())
        finally:preview.close(self.display)


if __name__=="__main__":unittest.main()
