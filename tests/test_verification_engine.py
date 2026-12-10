"""Synthetic, deterministic verification safety tests. No real API/model/camera."""
from copy import deepcopy
from concurrent.futures import Future
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest

import numpy as np

from data_collection.Camera.verification_engine import (
    AdaptiveVerificationEngine, BudgetLedger, VerificationConfig)


class Clock:
    def __init__(self): self.now = 0.
    def __call__(self): return self.now


class Provider:
    is_mock = True
    required_reservation_usd = 0.
    def __init__(self, result=None):
        self.requests = []
        self.result = result or {"status":"confirmed_candidate", "object_class":"cell phone", "uncertainty":.1,
                                 "model":"synthetic-mock", "usage":{"input_tokens":10,"output_tokens":4}}
    def verify(self, request):
        self.requests.append(request)
        return deepcopy(self.result)


def inputs(number=1, score=.55, name="cell phone", frame=None, detections=True, session="s", event="event1"):
    if frame is None:
        frame = np.random.default_rng(42).integers(0,256,(80,100,3),dtype=np.uint8)
    digest = hashlib.sha256(frame.tobytes()).hexdigest()
    meta = {"frame_id":number,"sample_id":f"sample{number}","session_id":session,
            "timestamp_utc":"2026-12-07T00:00:00Z","camera_status":"CONNECTED", "event_id":event}
    detection = {"class_name":name,"class_id":67,"confidence":score,"bbox_xyxy":[30,20,50,45]}
    yolo = {"inference_status":"OK","raw_detections":[detection] if detections else []}
    hand = {"status":"ROI_OK","session_id":session,"frame_id":number,"source_frame_sha256":digest,
            "rois":[{"hand":"left","roi_xyxy":[20,10,65,65],"wrist_xy":[35,40],
                     "inference_status":"OK","mapping_status":"OK","mapped_detections":[]}]}
    return frame,meta,yolo,{"status":"OK"},{"camera_motion_status":"STABLE"},hand


class VerificationEngineTests(unittest.TestCase):
    def engine(self, provider=None, **config):
        clock = Clock()
        config.setdefault("phone_absence_check", False)
        config.setdefault("hand_key_items_check", False)
        config.setdefault("image_scope", "crop")
        engine = AdaptiveVerificationEngine(VerificationConfig(enabled=True, best_frame_window_seconds=0,
            evidence_window_seconds=.1, **config), provider or Provider(), clock=clock)
        self.addCleanup(engine.close)
        return engine,clock

    @staticmethod
    def regional_result(presence="not_visible", label="bottle"):
        return {"status": "confirmed_candidate", "object_class": None, "phone_presence": presence,
                "uncertainty": .1, "reason": "Clear objects in the checked hand region only",
                "observed_objects": [{"object_class": label, "candidate_class": label,
                    "uncertainty": .1, "visibility": "visible", "bbox_xyxy": [5, 5, 20, 30]}]}

    def test_default_ninety_percent_threshold_reviews_point_eight_five_and_reuses_cache(self):
        self.assertEqual(VerificationConfig().low_confidence, .9)
        engine, clock = self.engine()
        self.run_trigger(engine, clock, score=.85)
        self.assertEqual(len(engine.provider.requests), 1)
        self.assertEqual(engine.provider.requests[0]["scope"], "object")
        for number in (3,4,5):
            clock.now=number*.2
            output=engine.process(*inputs(number,score=.85))
        self.assertTrue(output["objects"][0]["cache_used"])
        self.assertEqual(len(engine.provider.requests),1)

    def test_exactly_ninety_percent_does_not_trigger_low_confidence_review(self):
        engine,clock=self.engine()
        for number in range(1,6):
            clock.now=number*.2
            output=engine.process(*inputs(number,score=.90))
        self.assertEqual(engine.provider.requests,[])
        self.assertEqual(output["objects"][0]["decision"]["reason"],"local_evidence_sufficient")

    def test_explicit_eighty_percent_threshold_is_still_supported(self):
        engine,clock=self.engine(low_confidence=.8)
        self.run_trigger(engine,clock,score=.85)
        self.assertEqual(engine.provider.requests,[])

    def test_missing_phone_is_checked_even_with_high_confidence_known_object(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        original = deepcopy(inputs(1, score=.98, name="bottle")[2])
        self.run_trigger(engine, clock, score=.98, name="bottle")
        self.assertEqual(len(engine.provider.requests), 1)
        request = engine.provider.requests[0]
        self.assertEqual(request["scope"], "phone_presence_check")
        self.assertIsNone(request["decision_factors"]["local_detection_confidence"])
        self.assertEqual(request["image_crop_bbox_xyxy"], [20, 10, 65, 65])
        summary = engine.snapshot()["phone_check"]
        self.assertEqual(summary["status"], "verified_candidate")
        self.assertEqual(summary["phone_presence"], "not_visible")
        self.assertTrue(summary["not_global_phone_absence"])
        self.assertEqual(summary["observed_objects"][0]["object_class"], "bottle")
        self.assertEqual(summary["observed_objects"][0]["source_bbox_xyxy"], [25., 15., 40., 40.])
        self.assertEqual(original, inputs(1, score=.98, name="bottle")[2])

    def test_zero_local_detections_have_null_confidence_and_independent_phone_check(self):
        engine, clock = self.engine(Provider(self.regional_result("present", "cell phone")), phone_absence_check=True)
        self.run_trigger(engine, clock, detections=False)
        summary = engine.snapshot()["phone_check"]
        self.assertEqual(summary["phone_presence"], "present")
        self.assertEqual(summary["status"], "verified_candidate")
        self.assertEqual(engine.snapshot()["objects"][0]["status"], "unknown")
        self.assertIsNone(engine.provider.requests[0]["decision_factors"]["local_detection_confidence"])

    def test_phone_visible_in_roi_prevents_absence_checks(self):
        engine, clock = self.engine(phone_absence_check=True)
        for number in (1, 2):
            args = list(inputs(number, score=.99, name="bottle"))
            args[-1]["rois"][0]["mapped_detections"] = [{"class_name":"cell phone", "class_id":67,
                "confidence":.9,"bbox_xyxy":[30,20,50,45]}]
            clock.now = number*.2
            output = engine.process(*args)
        engine.wait_until_idle()
        self.assertEqual(output["phone_check"]["status"], "local_detected")
        self.assertTrue(all(r["scope"] != "phone_presence_check" for r in engine.provider.requests))

    def test_missing_phone_without_current_reliable_roi_is_explicit_unavailable(self):
        engine, clock = self.engine(phone_absence_check=True)
        args = list(inputs(score=.99, name="bottle")); args[-1] = None
        result = engine.process(*args)
        self.assertEqual(result["phone_check"]["status"], "unavailable")
        self.assertEqual(result["phone_check"]["reason"], "no_current_reliable_hand_roi")
        self.assertEqual(engine.provider.requests, [])

    def test_failed_roi_inference_keeps_reliable_crop_for_ai_without_negative_local_claim(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        for number in (1,2):
            args=list(inputs(number)); args[2].update(inference_status="ERROR",raw_detections=None)
            args[-1]["status"]="ROI_ERROR"
            args[-1]["hand_status"]={"left":{"status":"RELIABLE","reasons":[]}}
            args[-1]["rois"][0].update(inference_status="ERROR",mapping_status="NOT_RUN",mapped_detections=None)
            before=deepcopy(args[2:]); clock.now=number*.2; output=engine.process(*args)
            self.assertEqual(args[2:],before)
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        request=engine.provider.requests[0]
        self.assertEqual(request["scope"],"phone_presence_check")
        self.assertIsNone(request["decision_factors"]["local_phone_detected"])
        self.assertIsNone(request["decision_factors"]["local_detection_confidence"])
        summary=engine.snapshot()["phone_check"]
        self.assertIsNone(summary["local_phone_detected"])
        self.assertFalse(summary["local_inference_available"])
        self.assertFalse(summary["local_roi_inference_available"])
        self.assertEqual(summary["local_roi_inference_unavailable_count"],1)
        self.assertEqual(summary["status"],"verified_candidate")

    def test_failed_roi_mapping_does_not_turn_leftover_phone_boxes_into_local_measurement(self):
        engine, clock=self.engine(phone_absence_check=True)
        args=list(inputs()); args[2].update(inference_status="ERROR",raw_detections=None)
        args[-1]["status"]="ROI_ERROR"
        args[-1]["rois"][0].update(inference_status="OK",mapping_status="ERROR",mapped_detections=[
            {"class_name":"cell phone","confidence":.99,"bbox_xyxy":[30,20,50,45]}])
        output=engine.process(*args)
        self.assertIsNone(output["phone_check"]["local_phone_detected"])
        self.assertEqual(output["phone_check"]["status"],"pending")
        self.assertTrue(all(obj["scope"]!="object" for obj in output["objects"]))

    def test_partial_rois_measure_only_successful_local_results(self):
        engine, clock=self.engine(phone_absence_check=True)
        args=list(inputs()); args[2].update(inference_status="ERROR",raw_detections=None)
        args[-1]["status"]="ROI_PARTIAL"
        args[-1]["rois"][0].update(inference_status="ERROR",mapping_status="NOT_RUN",mapped_detections=None)
        args[-1]["rois"].append({"hand":"right","roi_xyxy":[55,5,95,60],"wrist_xy":[70,30],
            "inference_status":"OK","mapping_status":"OK","mapped_detections":[
                {"class_name":"cell phone","confidence":.95,"bbox_xyxy":[60,15,80,35]}]})
        output=engine.process(*args)
        self.assertTrue(output["phone_check"]["local_phone_detected"])
        self.assertEqual(output["phone_check"]["status"],"local_detected")
        self.assertEqual(output["phone_check"]["local_roi_inference_unavailable_count"],1)

    def test_phone_pending_retry_takes_precedence_over_old_ambiguous_evidence(self):
        gate=threading.Event()
        class SlowSecond(Provider):
            def verify(self,request):
                self.requests.append(request)
                if len(self.requests)>1:
                    gate.wait(2.)
                return {"status":"ambiguous","object_class":None,"candidate_class":"camera", "uncertainty":.6,
                        "phone_presence":"uncertain","reason":"partly hidden"}
        engine, clock=self.engine(SlowSecond(),phone_absence_check=True)
        engine._quality=lambda frame,candidate:{"score":.5,"status":"OK"}
        self.run_trigger(engine,clock,name="bottle",score=.99)
        self.assertEqual(engine.snapshot()["phone_check"]["status"],"ai_uncertain")
        engine._quality=lambda frame,candidate:{"score":.8,"status":"OK"}
        try:
            clock.now=.3; output=engine.process(*inputs(3,name="bottle",score=.99))
            check=output["phone_check"]["checks"][0]
            self.assertEqual(output["phone_check"]["status"],"pending")
            self.assertEqual(check["reason"],"ai_request_in_flight")
            self.assertEqual(check["source_frame_id"],2)
            self.assertEqual(check["pending_source_frame_id"],3)
            self.assertEqual(check["candidate_class"],"camera")
        finally:
            gate.set(); engine.wait_until_idle()

    def test_phone_best_frame_selection_and_queue_are_pending_not_old_unknown(self):
        response={"status":"ambiguous","object_class":None,"candidate_class":"camera", "uncertainty":.6}
        engine, clock=self.engine(Provider(response),phone_absence_check=True)
        engine._quality=lambda frame,candidate:{"score":.5,"status":"OK"}
        self.run_trigger(engine,clock,name="bottle",score=.99)
        engine.config.best_frame_window_seconds=.3
        engine._quality=lambda frame,candidate:{"score":.8,"status":"OK"}
        clock.now=.3; output=engine.process(*inputs(3,name="bottle",score=.99))
        check=output["phone_check"]["checks"][0]
        self.assertEqual(check["status"],"pending")
        self.assertEqual(check["reason"],"bounded_best_frame_window")
        self.assertEqual(check["source_frame_id"],2)
        self.assertEqual(check["pending_source_frame_id"],3)
        # Occupy the only worker slot without an actual call, to model another
        # ongoing verification while this same-generation retry is queued.
        other=Future(); request=deepcopy(engine.provider.requests[0])
        request.update(request_id="other",track_id="other")
        engine._futures[other]=request
        try:
            clock.now=.7; output=engine.process(*inputs(4,name="bottle",score=.99))
            check=output["phone_check"]["checks"][0]
            self.assertEqual(check["status"],"pending")
            self.assertEqual(check["reason"],"ai_request_queued")
            self.assertEqual(check["source_frame_id"],2)
            self.assertEqual(check["pending_source_frame_id"],3)
        finally:
            other.cancel(); engine.wait_until_idle()

    def test_hand_key_items_default_any_missing_even_phone_is_visible(self):
        self.assertEqual(VerificationConfig().hand_key_items, ("cell phone","computer"))
        engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),hand_key_items_check=True)
        self.run_trigger(engine,clock,score=.99)
        requests=[r for r in engine.provider.requests if r["scope"]=="hand_key_items_check"]
        self.assertEqual(len(requests),1)
        self.assertEqual(requests[0]["verification_tasks"],["hand_key_items"])
        self.assertEqual(requests[0]["missing_key_classes"],["computer"])
        result=engine.snapshot()["key_items_check"]
        self.assertEqual(result["mode"],"ANY_MISSING")
        self.assertEqual(result["missing_key_classes"],{"left":["computer"]})
        self.assertEqual(result["status"],"candidate_items_observed")

    def test_hand_missing_phone_and_computer_merges_into_one_phone_request(self):
        engine, clock=self.engine(Provider(self.regional_result()),phone_absence_check=True,hand_key_items_check=True)
        self.run_trigger(engine,clock,score=.99,name="bottle")
        self.assertEqual(len(engine.provider.requests),1)
        request=engine.provider.requests[0]
        self.assertEqual(request["scope"],"phone_presence_check")
        self.assertEqual(set(request["verification_tasks"]),{"phone_presence","hand_key_items"})
        self.assertEqual(set(request["missing_key_classes"]),{"cell phone","computer"})
        self.assertEqual(request["key_item_classes"],["cell phone","computer"])
        self.assertIsNone(request["decision_factors"]["local_detection_confidence"])

    def test_global_phone_elsewhere_does_not_explain_this_hand_region(self):
        engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),phone_absence_check=True,hand_key_items_check=True)
        for number in (1,2):
            args=list(inputs(number,score=.99,name="bottle"))
            args[2]["raw_detections"].append({"class_name":"cell phone","confidence":.99,"bbox_xyxy":[80,2,96,18]})
            clock.now=number*.2; engine.process(*args)
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        request=engine.provider.requests[0]
        self.assertEqual(request["scope"],"hand_key_items_check")
        self.assertEqual(set(request["missing_key_classes"]),{"cell phone","computer"})
        self.assertEqual(engine.snapshot()["phone_check"]["status"],"local_detected")

    def test_high_confidence_computer_alias_counts_but_tv_does_not(self):
        for computer, expected_calls in (("laptop",0),("computer monitor",0),("monitor",0),("desktop computer",0),("tv",1)):
            with self.subTest(computer=computer):
                engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),hand_key_items_check=True)
                for number in (1,2):
                    args=list(inputs(number,score=.99))
                    args[2]["raw_detections"].append({"class_name":computer,"confidence":.95,"bbox_xyxy":[48,25,62,55]})
                    before=deepcopy(args[2]); clock.now=number*.2; engine.process(*args)
                    self.assertEqual(args[2],before)
                engine.wait_until_idle()
                self.assertEqual(len([r for r in engine.provider.requests if r["scope"]=="hand_key_items_check"]),expected_calls)

    def test_low_confidence_key_item_does_not_block_regional_review(self):
        engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),hand_key_items_check=True)
        for number in (1,2):
            args=list(inputs(number,score=.99))
            args[2]["raw_detections"].append({"class_name":"laptop","confidence":.75,"bbox_xyxy":[48,25,62,55]})
            clock.now=number*.2; engine.process(*args)
        engine.wait_until_idle()
        requests=[r for r in engine.provider.requests if r["scope"]=="hand_key_items_check"]
        self.assertEqual(len(requests),1)
        self.assertEqual(requests[0]["missing_key_classes"],["computer"])

    def test_missing_key_class_set_change_rechecks_even_when_pixels_unchanged(self):
        engine, clock=self.engine(Provider(self.regional_result()),phone_absence_check=True,hand_key_items_check=True)
        self.run_trigger(engine,clock,score=.99,name="bottle")
        args=list(inputs(3,score=.99,name="bottle"))
        args[2]["raw_detections"].append({"class_name":"laptop","confidence":.99,"bbox_xyxy":[48,25,62,55]})
        clock.now=.3; engine.process(*args); engine.wait_until_idle()
        requests=[r for r in engine.provider.requests if r["scope"]=="phone_presence_check"]
        self.assertEqual(len(requests),2)
        self.assertEqual(requests[-1]["missing_key_classes"],["cell phone"])

    def test_stable_key_item_episode_is_deduplicated_and_reappearance_resets(self):
        engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),hand_key_items_check=True)
        self.run_trigger(engine,clock,score=.99)
        for number in (3,4):
            clock.now=number*.1; engine.process(*inputs(number,score=.99))
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        both=list(inputs(5,score=.99))
        both[2]["raw_detections"].append({"class_name":"laptop","confidence":.99,"bbox_xyxy":[48,25,62,55]})
        clock.now=.5; engine.process(*both)
        clock.now=.6; engine.process(*inputs(6,score=.99))
        clock.now=.8; engine.process(*inputs(7,score=.99)); engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),2)

    def test_empty_hand_region_key_check_keeps_null_detection_confidence(self):
        engine, clock=self.engine(Provider(self.regional_result("uncertain","laptop")),hand_key_items_check=True)
        self.run_trigger(engine,clock,detections=False)
        request=engine.provider.requests[0]
        self.assertEqual(request["scope"],"hand_key_items_check")
        self.assertIsNone(request["decision_factors"]["local_detection_confidence"])

    def test_unchanged_missing_phone_episode_is_not_resent_each_frame(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        for number in range(3, 8):
            clock.now = number*.1
            result = engine.process(*inputs(number, score=.99, name="bottle"))
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests), 1)
        self.assertEqual(result["phone_check"]["phone_presence"], "not_visible")

    def test_new_missing_phone_episode_after_a_visible_phone_is_rechecked(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        clock.now=.3; engine.process(*inputs(3, score=.99))
        clock.now=.4; engine.process(*inputs(4, score=.99, name="bottle"))
        clock.now=.6; engine.process(*inputs(5, score=.99, name="bottle")); engine.wait_until_idle()
        self.assertEqual(len([r for r in engine.provider.requests if r["scope"] == "phone_presence_check"]), 2)

    def test_meaningful_new_visual_evidence_rechecks_missing_phone(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        changed=np.random.default_rng(2).integers(0,70,(80,100,3),dtype=np.uint8)
        clock.now=.3; engine.process(*inputs(3, score=.99, name="bottle", frame=changed)); engine.wait_until_idle()
        self.assertGreaterEqual(len([r for r in engine.provider.requests if r["scope"] == "phone_presence_check"]), 2)

    def test_small_new_visual_patch_is_not_averaged_out_of_phone_episode(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        frame=inputs()[0].copy(); frame[35:48,40:53]=0
        clock.now=.3; engine.process(*inputs(3, score=.99, name="bottle", frame=frame)); engine.wait_until_idle()
        self.assertGreaterEqual(len([r for r in engine.provider.requests if r["scope"] == "phone_presence_check"]), 2)

    def test_phone_check_budget_or_provider_failure_is_not_phone_absence(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True, hourly_call_limit=0)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        self.assertEqual(engine.provider.requests, [])
        self.assertEqual(engine.snapshot()["phone_check"]["status"], "unavailable")
        self.assertEqual(engine.snapshot()["phone_check"]["phone_presence"], "uncertain")
        failing, fclock = self.engine(Provider({"status":"unavailable","uncertainty":1.,"reason":"offline"}), phone_absence_check=True)
        self.run_trigger(failing, fclock, score=.99, name="bottle")
        self.assertEqual(failing.snapshot()["phone_check"]["status"], "unavailable")

    def test_phone_check_precedes_low_confidence_background_objects(self):
        engine, clock = self.engine(Provider(self.regional_result()), phone_absence_check=True)
        self.run_trigger(engine, clock, name="keyboard", score=.3)
        self.assertEqual(engine.provider.requests[0]["scope"], "phone_presence_check")

    def test_ai_uncertain_candidate_name_and_reason_are_preserved(self):
        engine, clock = self.engine(Provider({"status":"ambiguous","candidate_class":"camera", "uncertainty":.6,
            "reason":"Likely camera, target is partly hidden"}))
        self.run_trigger(engine, clock)
        obj=engine.snapshot()["objects"][0]
        self.assertEqual(obj["status"], "unknown")
        self.assertEqual(obj["ai_candidate_class"], "camera")
        self.assertIn("partly hidden", obj["ai_reason"])

    def test_invalid_observed_box_cannot_claim_phone_present(self):
        response=self.regional_result("present", "cell phone")
        response["observed_objects"][0]["bbox_xyxy"]=[-3,1,10,20]
        engine, clock = self.engine(Provider(response), phone_absence_check=True)
        self.run_trigger(engine, clock, score=.99, name="bottle")
        self.assertEqual(engine.snapshot()["phone_check"]["phone_presence"], "uncertain")
        self.assertEqual(engine.snapshot()["phone_check"]["status"], "unavailable")

    def test_screen_candidate_gets_priority_without_relabeling_tv(self):
        engine, clock = self.engine()
        original=[]
        for number in (1, 2):
            args=list(inputs(number, score=.75, name="tv")); digest=hashlib.sha256(args[0].tobytes()).hexdigest()
            args[2]["raw_detections"].append({"class_name":"keyboard", "confidence":.3,"bbox_xyxy":[70,5,90,18]})
            args[1]["screen_roi"]={"rois":[{"session_id":"s", "frame_id":number, "source_frame_sha256":digest,
                "detection_bbox_xyxy":[30,20,50,45],"roi_xyxy":[25,15,55,50],"source_class":"tv",
                "confidence":.75,"head_alignment":"ALIGNED","requires_ai_review":True}]}
            original.append(deepcopy(args[2])); clock.now=number*.2; engine.process(*args)
            self.assertEqual(args[2], original[-1])
        engine.wait_until_idle()
        request=engine.provider.requests[0]
        self.assertEqual(request["local_evidence"][0]["class_name"], "tv")
        self.assertTrue(request["decision_factors"]["screen_roi_evidence"])

    def test_stale_head_and_screen_context_cannot_add_priority(self):
        engine, clock = self.engine()
        args=list(inputs(score=.99, name="tv")); digest=hashlib.sha256(args[0].tobytes()).hexdigest()
        args[1]["screen_roi"]={"rois":[{"session_id":"s","frame_id":0,"source_frame_sha256":digest,
            "detection_bbox_xyxy":[30,20,50,45],"head_alignment":"ALIGNED"}],
            "head_roi":{"session_id":"s","frame_id":0,"source_frame_sha256":digest,"roi_xyxy":[10,10,70,70]}}
        result=engine.process(*args)
        factors=result["objects"][0]["decision"]["factors"]
        self.assertFalse(factors["screen_roi_evidence"])
        self.assertIsNone(factors["head_context_evidence"])

    def test_head_direction_region_with_zero_objects_gets_independent_named_observations(self):
        response={"status":"confirmed_candidate","object_class":None,"uncertainty":.1,"phone_presence":"uncertain",
                  "observed_objects":[{"object_class":"laptop","uncertainty":.1,"visibility":"visible","bbox_xyxy":[5,5,20,25]}]}
        engine, clock=self.engine(Provider(response))
        for number in (1,2):
            args=list(inputs(number,detections=False)); args[-1]=None
            args[1]["screen_roi"]={"head_roi":{"status":"APPROXIMATE_CONTEXT", "roi_xyxy":[10,10,70,70],
                "polygon_xy":[[10,10],[70,10],[70,70],[10,70]],"session_id":"s","frame_id":number,
                "source_frame_sha256":hashlib.sha256(args[0].tobytes()).hexdigest()},"rois":[]}
            clock.now=number*.2; engine.process(*args)
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        self.assertEqual(engine.provider.requests[0]["scope"],"head_context_check")
        obj=engine.snapshot()["objects"][0]
        self.assertEqual(obj["status"],"unknown")
        self.assertEqual(obj["last_ai_result"]["observed_objects"][0]["object_class"],"laptop")

    def test_existing_screen_object_uses_head_context_without_duplicate_region_request(self):
        engine, clock=self.engine()
        for number in (1,2):
            args=list(inputs(number,score=.75,name="tv")); args[-1]=None
            args[1]["screen_roi"]={"head_roi":{"status":"APPROXIMATE_CONTEXT", "roi_xyxy":[10,10,70,70],
                "polygon_xy":[[10,10],[70,10],[70,70],[10,70]],"session_id":"s","frame_id":number,
                "source_frame_sha256":hashlib.sha256(args[0].tobytes()).hexdigest()},"rois":[]}
            clock.now=number*.2; engine.process(*args)
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        request=engine.provider.requests[0]
        self.assertEqual(request["scope"],"object")
        self.assertEqual(request["local_evidence"][0]["class_name"],"tv")
        self.assertTrue(request["decision_factors"]["head_context_evidence"]["not_eye_tracking"])
        self.assertLessEqual(request["image_crop_bbox_xyxy"][0],10)
        self.assertGreaterEqual(request["image_crop_bbox_xyxy"][2],70)

    def test_objects_outside_head_polygon_do_not_claim_head_context(self):
        engine, clock=self.engine()
        args=list(inputs(score=.99)); args[-1]=None
        args[1]["screen_roi"]={"head_roi":{"status":"APPROXIMATE_CONTEXT", "roi_xyxy":[0,0,80,70],
            "polygon_xy":[[0,0],[80,0],[0,10]],"session_id":"s","frame_id":1,
            "source_frame_sha256":hashlib.sha256(args[0].tobytes()).hexdigest()},"rois":[]}
        result=engine.process(*args)
        obj=next(o for o in result["objects"] if o["scope"]=="object")
        self.assertIsNone(obj["decision"]["factors"]["head_context_evidence"])

    def run_trigger(self, engine, clock, **options):
        engine.process(*inputs(1, **options)); clock.now = .2
        output = engine.process(*inputs(2, **options))
        events = engine.wait_until_idle()
        return output,events

    def test_single_low_confidence_frame_does_not_call(self):
        engine,clock = self.engine()
        result = engine.process(*inputs())
        self.assertEqual(result["objects"][0]["decision"]["reason"],"collecting_temporal_evidence")
        self.assertEqual(engine.provider.requests,[])

    def test_stable_high_confidence_local_evidence_needs_no_api(self):
        engine,clock = self.engine()
        for i in range(5):
            clock.now = i*.2; result = engine.process(*inputs(i,score=.95))
        self.assertEqual(engine.provider.requests,[])
        self.assertEqual(result["objects"][0]["object_class"],"cell phone")

    def test_sustained_low_score_then_same_track_cache(self):
        engine,clock = self.engine()
        _,events = self.run_trigger(engine,clock)
        self.assertEqual(len(engine.provider.requests),1)
        clock.now=.3
        result=engine.process(*inputs(3))
        self.assertTrue(result["objects"][0]["cache_used"])
        self.assertEqual(result["objects"][0]["object_class"],"cell phone")
        self.assertFalse(events[0]["result"]["is_ground_truth"])
        self.assertEqual(len(engine.provider.requests),1)

    def test_high_confidence_class_conflict_can_trigger_immediately(self):
        engine,clock=self.engine()
        engine.process(*inputs(1,score=.98,name="bottle"));clock.now=.05
        engine.process(*inputs(2,score=.99,name="cell phone"));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        self.assertTrue(engine.provider.requests[0]["decision_factors"]["class_conflict"])

    def test_simultaneous_full_and_roi_label_conflict_preserves_both(self):
        engine,clock=self.engine()
        args=list(inputs(score=.97,name="bottle"))
        args[-1]["rois"][0]["mapped_detections"]=[{"class_name":"cell phone","confidence":.99,"bbox_xyxy":[30,20,50,45]}]
        original=deepcopy(args[2])
        engine.process(*args);engine.wait_until_idle()
        request=engine.provider.requests[0]
        self.assertEqual({o["class_name"] for o in request["local_evidence"]},{"bottle","cell phone"})
        self.assertEqual(args[2],original)

    def test_clear_ai_overrides_yolo_and_stable_disagreement_uses_cache(self):
        provider=Provider({"status":"confirmed_candidate","object_class":"camera","uncertainty":.1})
        engine,clock=self.engine(provider)
        self.run_trigger(engine,clock)
        self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
        clock.now=.3
        result=engine.process(*inputs(3))
        self.assertEqual(result["objects"][0]["status"],"confirmed_candidate")
        self.assertEqual(result["objects"][0]["object_class"],"camera")
        self.assertTrue(result["objects"][0]["cache_used"])
        self.assertTrue(result["objects"][0]["object_identity"]["ai_adopted"])
        self.assertEqual(len(provider.requests),1)

    def test_pending_ai_cannot_override_a_new_user_verified_label(self):
        started,release=threading.Event(),threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(3);return super().verify(request)
        class Memory:
            corrected=False
            def find_verified(self,*args,**kwargs):
                return [{"continuity_match":True,"label":"camera","id":"human-label","revision":2}] if self.corrected else []
            def add_candidate(self,record):return "ai-pseudo"
        engine,clock=self.engine(Slow());memory=Memory();engine.memory=memory
        try:
            engine.process(*inputs(1));clock.now=.2;engine.process(*inputs(2))
            self.assertTrue(started.wait(1));memory.corrected=True
            release.set();events=engine.wait_until_idle()
            obj=engine.snapshot()["objects"][0]
            self.assertEqual(obj["object_class"],"camera")
            self.assertEqual(obj["memory_record_id"],"human-label")
            self.assertEqual(obj["object_identity"]["identity_authority"],"user_or_human")
            self.assertFalse(obj["object_identity"]["ai_adopted"])
            self.assertEqual(events[0]["object_identity"]["object_class"],"camera")
            self.assertFalse(events[0]["ai_adopted"])
        finally:release.set()

    def test_temporary_memory_failure_preserves_known_human_label_during_late_ai(self):
        started,release=threading.Event(),threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(3);return super().verify(request)
        class Memory:
            corrected=False
            failed=False
            def find_verified(self,*args,**kwargs):
                if self.failed:raise OSError("synthetic database temporarily unavailable")
                return [{"continuity_match":True,"label":"camera","id":"human-label","revision":2}] if self.corrected else []
            def add_candidate(self,record):return "ai-pseudo"
        engine,clock=self.engine(Slow());memory=Memory();engine.memory=memory
        try:
            engine.process(*inputs(1));clock.now=.2;engine.process(*inputs(2));self.assertTrue(started.wait(1))
            memory.corrected=True;clock.now=.25;engine.process(*inputs(3))
            self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
            memory.failed=True;release.set();engine.wait_until_idle()
            self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
            self.assertFalse(engine.snapshot()["objects"][0]["object_identity"]["ai_adopted"])
        finally:release.set()

    def test_older_async_ai_cannot_replace_newer_ai_identity(self):
        first_started,release=threading.Event(),threading.Event()
        class OutOfOrder(Provider):
            def verify(self,request):
                self.requests.append(request)
                if request["frame_id"]==2:
                    first_started.set();release.wait(3)
                return {"status":"confirmed_candidate","object_class":"cell phone" if request["frame_id"]==2 else "camera","uncertainty":.1}
        engine,clock=self.engine(OutOfOrder(),max_concurrent=2)
        engine._quality=lambda frame,candidate:{"score":.5,"status":"OK"}
        try:
            engine.process(*inputs(1));clock.now=.2;engine.process(*inputs(2));self.assertTrue(first_started.wait(1))
            engine._quality=lambda frame,candidate:{"score":.8,"status":"OK"}
            clock.now=.3;engine.process(*inputs(3))
            newer=next(future for future,request in engine._futures.items() if request["frame_id"]==3)
            newer.result(timeout=1);engine.poll()
            self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
            release.set();events=engine.wait_until_idle()
            self.assertFalse(events[0]["applied_to_current_track"])
            self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
        finally:release.set()

    def test_detection_absence_not_zero_confidence_or_confirmed_empty(self):
        engine,clock=self.engine()
        result=engine.process(*inputs(detections=False))
        self.assertEqual(result["objects"][0]["scope"],"unexplained_hand_region")
        self.assertIsNone(result["objects"][0]["decision"]["factors"]["local_detection_confidence"])
        self.assertEqual(engine.provider.requests,[])

    def test_persistent_unexplained_region_is_unknown_even_ai_confident(self):
        engine,clock=self.engine()
        base=np.zeros((80,100,3),dtype=np.uint8)
        engine.process(*inputs(frame=base,detections=False))
        changed=np.random.default_rng(7).integers(0,256,(80,100,3),dtype=np.uint8)
        clock.now=.2;engine.process(*inputs(2,frame=changed,detections=False))
        clock.now=.4;result=engine.process(*inputs(3,frame=changed,detections=False))
        engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        self.assertIsNone(result["objects"][0]["decision"]["factors"]["local_detection_confidence"])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"unknown")
        self.assertEqual(engine.provider.requests[0]["scope"],"unexplained_hand_region")

    def test_stale_roi_has_no_spatial_authority(self):
        engine,clock=self.engine()
        args=list(inputs(score=.99));args[-1]["frame_id"]=0
        result=engine.process(*args)
        self.assertFalse(result["objects"][0]["decision"]["factors"]["pose_and_roi_reliability"])

    def test_object_replacement_invalidates_track_despite_same_class_and_box(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock)
        old=engine.snapshot()["objects"][0]["track_id"]
        frame=np.random.default_rng(2).integers(0,70,(80,100,3),dtype=np.uint8)
        clock.now=.3;result=engine.process(*inputs(3,frame=frame))
        self.assertNotEqual(result["objects"][0]["track_id"],old)
        self.assertFalse(result["objects"][0]["cache_used"])
        engine.wait_until_idle()
        self.assertEqual(len([r for r in engine.provider.requests if r["scope"] == "object"]),2)

    def test_lost_then_similar_reappearance_new_track(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock)
        old=engine.snapshot()["objects"][0]["track_id"]
        clock.now=.25;engine.process(*inputs(3,detections=False))
        clock.now=.3;result=engine.process(*inputs(4))
        self.assertNotEqual(result["objects"][0]["track_id"],old)
        self.assertFalse(result["objects"][0]["cache_used"])

    def test_scene_change_invalidates_cache(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock)
        old=engine.snapshot()["objects"][0]["track_id"]
        args=list(inputs(3));args[1]["scene_id"]="new-scene"
        result=engine.process(*args)
        self.assertNotEqual(result["objects"][0]["track_id"],old)
        self.assertFalse(result["objects"][0]["cache_used"])

    def test_nonblocking_and_late_result_cannot_attach_replacement(self):
        started=threading.Event();release=threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(3)
                return super().verify(request)
        engine,clock=self.engine(Slow())
        engine.process(*inputs(1));clock.now=.2
        before=time.perf_counter();engine.process(*inputs(2));elapsed=time.perf_counter()-before
        self.assertLess(elapsed,.2);self.assertTrue(started.wait(1))
        old=engine.snapshot()["objects"][0]["track_id"]
        clock.now=.3;engine.process(*inputs(3,detections=False))
        clock.now=.4;new=engine.process(*inputs(4))["objects"][0]["track_id"]
        self.assertNotEqual(old,new)
        release.set();events=engine.wait_until_idle()
        self.assertFalse(events[0]["applied_to_current_track"])
        self.assertFalse(engine.snapshot()["objects"][0]["cache_used"])

    def test_no_raw_image_or_arbitrary_provider_fields_in_snapshot(self):
        provider=Provider({"status":"unknown","image":b"private pixels","secret":"sk-secret"})
        engine,clock=self.engine(provider)
        output,events=self.run_trigger(engine,clock)
        serialized=json.dumps([output,events,engine.snapshot()],allow_nan=False)
        self.assertNotIn("private pixels",serialized);self.assertNotIn("sk-secret",serialized)
        self.assertIn("image",provider.requests[0])
        self.assertLess(provider.requests[0]["image"].size,inputs()[0].size)
        self.assertIn("target_bbox_in_image_xyxy",provider.requests[0])

    def test_unknown_error_and_malformed_results_are_not_cached(self):
        for result in ({"status":"unknown"},{"status":"error"},{"status":"incorrect"},
                       {"status":"confirmed_candidate","object_class":"phone","uncertainty":.9}):
            with self.subTest(result=result):
                engine,clock=self.engine(Provider(result))
                self.run_trigger(engine,clock)
                clock.now=.3;output=engine.process(*inputs(3))
                self.assertFalse(output["objects"][0]["cache_used"])
                engine.wait_until_idle()
                self.assertEqual(len(engine.provider.requests),1)

    def test_zero_budget_blocks_requests_without_fake_certainty(self):
        engine,clock=self.engine(hourly_call_limit=0)
        self.run_trigger(engine,clock)
        self.assertEqual(engine.provider.requests,[])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"unknown")
        self.assertEqual(engine.stats()["budget_rejections"],1)

    def test_image_quality_insufficient_abstains(self):
        engine,clock=self.engine()
        image=np.full((80,100,3),127,dtype=np.uint8)
        self.run_trigger(engine,clock,frame=image)
        self.assertEqual(engine.provider.requests,[])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"unknown")

    def test_always_policy_calls_per_event_not_per_frame(self):
        engine,clock=self.engine(policy="always_per_event")
        for i in range(3):
            clock.now=i*.1;engine.process(*inputs(i,score=.99));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        clock.now=.4;engine.process(*inputs(4,score=.99,event="event2"));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),2)

    def test_disabled_and_local_only_never_initialize_workers(self):
        for cfg in (VerificationConfig(),VerificationConfig(enabled=True,policy="local_only")):
            engine=AdaptiveVerificationEngine(cfg,Provider())
            self.addCleanup(engine.close)
            for i in range(3):engine.process(*inputs(i))
            self.assertIsNone(engine._executor);self.assertIsNone(engine._ledger)

    def test_same_track_user_correction_overrides_pseudo_cache(self):
        class Memory:
            correction=False
            def find_verified(self,*a,**k):
                return [{"continuity_match":True,"label":"camera","id":"m1","revision":2}] if self.correction else []
            def add_candidate(self,record):return "m1"
        memory=Memory();engine,clock=self.engine();engine.memory=memory
        self.run_trigger(engine,clock);memory.correction=True;clock.now=.3
        result=engine.process(*inputs(3))
        self.assertEqual(result["objects"][0]["object_class"],"camera")
        self.assertEqual(result["objects"][0]["object_identity"]["source"],"verified_memory")
        self.assertFalse(result["objects"][0]["cache_used"])

    def test_cross_track_verified_memory_is_suggestion_not_identity(self):
        class Memory:
            def find_verified(self,*a,**k):return [{"continuity_match":False,"label":"camera"}]
        engine,clock=self.engine();engine.memory=Memory()
        output=engine.process(*inputs())
        self.assertIsNone(output["objects"][0]["object_class"])

    def test_camera_disconnect_resets_and_never_reuses_old_evidence(self):
        engine,clock=self.engine();self.run_trigger(engine,clock)
        args=list(inputs(3));args[1]["camera_status"]="DISCONNECTED"
        out=engine.process(*args)
        self.assertEqual(out["objects"],[])
        self.assertEqual(out["status"],"unknown")

    def test_high_confidence_conflict_still_reviewed_without_pose_or_roi(self):
        engine,clock=self.engine()
        first=list(inputs(1,score=.98,name="bottle"));first[-1]=None;first[3]={"status":"ERROR"}
        second=list(inputs(2,score=.99,name="cell phone"));second[-1]=None
        engine.process(*first);clock.now=.05;engine.process(*second);engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        self.assertTrue(engine.provider.requests[0]["decision_factors"]["class_conflict"])
        self.assertFalse(engine.provider.requests[0]["decision_factors"]["pose_and_roi_reliability"])

    def test_unknown_initial_region_not_assumed_empty(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock,detections=False)
        self.assertEqual(len(engine.provider.requests),1)
        self.assertEqual(engine.provider.requests[0]["scope"],"unexplained_hand_region")
        self.assertIsNone(engine.provider.requests[0]["decision_factors"]["local_detection_confidence"])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"unknown")

    def test_sharp_background_does_not_make_blurred_target_acceptable(self):
        engine,clock=self.engine()
        frame=inputs()[0];frame[20:45,30:50]=127
        self.run_trigger(engine,clock,frame=frame)
        self.assertEqual(engine.provider.requests,[])
        factors=engine.snapshot()["objects"][0]["decision"]["factors"]
        self.assertGreater(factors["current_image_quality"]["context_quality"]["score"],.8)
        self.assertEqual(factors["current_image_quality"]["target_quality"]["score"],0.)

    def test_best_frame_window_has_finite_delay_and_keeps_original_frame_id(self):
        clock=Clock();provider=Provider()
        config=VerificationConfig(enabled=True,evidence_window_seconds=.1,best_frame_window_seconds=.3,
                                  phone_absence_check=False,hand_key_items_check=False)
        engine=AdaptiveVerificationEngine(config,provider,clock=clock);self.addCleanup(engine.close)
        engine.process(*inputs(1));clock.now=.2;output=engine.process(*inputs(2))
        self.assertEqual(output["objects"][0]["decision"]["action"],"selecting_best_frame")
        self.assertEqual(provider.requests,[])
        clock.now=.55;engine.process(*inputs(3));engine.wait_until_idle()
        self.assertEqual(len(provider.requests),1)
        self.assertEqual(provider.requests[0]["frame_id"],2)
        self.assertEqual(provider.requests[0]["sample_id"],"sample2")

    def test_multiple_adjacent_similar_tracks_crossing_do_not_reuse_cache(self):
        engine,clock=self.engine()
        # Identical overlapping alternatives make association ambiguous. The
        # implementation must replace IDs rather than silently select one.
        first=list(inputs(1,score=.95))
        first[2]["raw_detections"].append({"class_name":"bottle","confidence":.9,"bbox_xyxy":[31,20,51,45]})
        old=engine.process(*first)["objects"]
        clock.now=.2;second=engine.process(*inputs(2,score=.95))
        self.assertNotIn(second["objects"][0]["track_id"],{o["track_id"] for o in old})
        self.assertFalse(second["objects"][0]["cache_used"])

    def test_queue_bound_does_not_block_frame_or_invent_identity(self):
        engine,clock=self.engine(max_pending=0)
        self.run_trigger(engine,clock)
        self.assertEqual(engine.provider.requests,[])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"unknown")
        self.assertEqual(engine.stats()["queue_rejections"],1)

    def test_contended_budget_database_fails_closed_without_blocking_frame(self):
        with tempfile.TemporaryDirectory() as root:
            path=str(Path(root)/"budget.db")
            init=BudgetLedger(VerificationConfig(budget_path=path));init.close()
            locker=sqlite3.connect(path);locker.execute("BEGIN EXCLUSIVE")
            engine,clock=self.engine(budget_path=path)
            try:
                engine.process(*inputs(1));clock.now=.2
                start=time.perf_counter();result=engine.process(*inputs(2));elapsed=time.perf_counter()-start
                self.assertLess(elapsed,.2)
                self.assertEqual(engine.provider.requests,[])
                self.assertEqual(result["objects"][0]["status"],"unknown")
            finally:
                locker.rollback();locker.close();engine.close()

    def test_slow_memory_writer_runs_outside_camera_thread(self):
        started=threading.Event();release=threading.Event()
        class Memory:
            def find_verified(self,*a,**k):return []
            def add_candidate(self,record):
                started.set();release.wait(3);return "m1"
        engine,clock=self.engine();engine.memory=Memory()
        try:
            engine.process(*inputs(1));clock.now=.2
            start=time.perf_counter();engine.process(*inputs(2));elapsed=time.perf_counter()-start
            self.assertLess(elapsed,.2);self.assertTrue(started.wait(1))
            clock.now=.3;start=time.perf_counter();engine.process(*inputs(3))
            self.assertLess(time.perf_counter()-start,.2)
        finally:release.set()
        engine.wait_until_idle()
        self.assertEqual(engine.snapshot()["objects"][0]["memory_record_id"],"m1")

    def test_queued_same_object_requests_merge_to_new_conflicting_evidence(self):
        started=threading.Event();release=threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(3);return super().verify(request)
        engine,clock=self.engine(Slow())
        def two(number, second_name="cell phone", second_score=.55):
            args=list(inputs(number))
            args[2]["raw_detections"].append({"class_name":second_name,"confidence":second_score,"bbox_xyxy":[65,20,85,45]})
            return args
        try:
            engine.process(*two(1));clock.now=.2;engine.process(*two(2));self.assertTrue(started.wait(1))
            self.assertEqual(len(engine._pending),1)
            clock.now=.25;engine.process(*two(3,"bottle",.95))
            self.assertEqual(len(engine._pending),1)
            self.assertEqual(engine._pending[0]["frame_id"],3)
            self.assertEqual(engine.stats()["pending_requests_merged"],1)
        finally:release.set()
        engine.wait_until_idle()

    def test_worse_image_does_not_retry_same_failed_evidence(self):
        engine,clock=self.engine(Provider({"status":"error"}))
        engine._quality=lambda f,c:{"score":.9,"status":"OK"}
        self.run_trigger(engine,clock)
        engine._quality=lambda f,c:{"score":.55,"status":"OK"}
        clock.now=.3;engine.process(*inputs(3));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)

    def test_ai_cache_contradiction_triggers_even_when_history_window_has_elapsed(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock)
        clock.now=.7  # Track remains continuous; old .1s class history expired.
        engine.process(*inputs(3,score=.99,name="bottle"));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),2)
        self.assertTrue(engine.provider.requests[-1]["decision_factors"]["class_conflict"])
        self.assertEqual(engine.snapshot()["objects"][0]["status"],"confirmed_candidate")
        self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"cell phone")

    def test_cancelled_future_is_logged_unavailable_without_raising(self):
        engine,clock=self.engine()
        self.run_trigger(engine,clock)
        original=engine.provider.requests[0]
        request={**original,"request_id":"cancelled-test"}
        future=Future();self.assertTrue(future.cancel())
        engine._ledger.reserve("cancelled-test",time.time())
        engine._futures[future]=request
        events=engine.poll()
        self.assertEqual(events[0]["result"]["status"],"unavailable")
        self.assertEqual(events[0]["result"]["error_code"],"request_cancelled")
        self.assertEqual(engine.stats()["cancelled_requests"],1)

    def test_one_old_track_matching_two_current_boxes_invalidates_both_cache_assignments(self):
        engine,clock=self.engine();self.run_trigger(engine,clock)
        old=engine.snapshot()["objects"][0]["track_id"]
        args=list(inputs(3,score=.95))
        args[2]["raw_detections"].append({"class_name":"cell phone","confidence":.94,"bbox_xyxy":[39,20,59,45]})
        clock.now=.3;result=engine.process(*args)
        current=[obj for obj in result["objects"] if obj["scope"] == "object"]
        self.assertEqual(len(current),2)
        self.assertNotIn(old,{obj["track_id"] for obj in current})
        self.assertTrue(all(not obj["cache_used"] for obj in current))

    def test_high_local_confidence_cannot_override_unusable_current_pixels(self):
        engine,clock=self.engine()
        flat=np.full((80,100,3),127,dtype=np.uint8)
        output=engine.process(*inputs(score=.99,frame=flat))
        self.assertEqual(output["objects"][0]["status"],"unknown")
        self.assertIsNone(output["objects"][0]["object_class"])
        self.assertEqual(output["objects"][0]["decision"]["reason"],"image_quality_insufficient")
        self.assertEqual(engine.provider.requests,[])

    def test_material_quality_improvement_inside_same_bucket_allows_new_review(self):
        engine,clock=self.engine(Provider({"status":"unknown"}))
        engine._quality=lambda f,c:{"score":.52924,"status":"OK"}
        self.run_trigger(engine,clock)
        engine._quality=lambda f,c:{"score":.69587,"status":"OK"}
        clock.now=.3;engine.process(*inputs(3));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),2)

    def test_known_object_does_not_hide_changed_unexplained_residual(self):
        engine,clock=self.engine()
        flat=np.full((80,100,3),127,dtype=np.uint8)
        engine.process(*inputs(1,score=.95,name="cup",frame=flat))
        changed=flat.copy();changed[48:63,48:64]=0
        clock.now=.2;out=engine.process(*inputs(2,score=.95,name="cup",frame=changed));engine.wait_until_idle()
        regions=[o for o in out["objects"] if o["scope"] == "unexplained_hand_region"]
        self.assertEqual(len(regions),1)
        self.assertIsNone(regions[0]["decision"]["factors"]["local_detection_confidence"])
        self.assertTrue(any(r["scope"] == "unexplained_hand_region" for r in engine.provider.requests))
        self.assertTrue(any(o["scope"] == "object" for o in out["objects"]))


class FullFrameVerificationTests(unittest.TestCase):
    """Full-scene review tests use only in-memory synthetic frames/providers."""
    boxes = ([5, 8, 25, 32], [42, 8, 75, 43], [78, 45, 98, 72])
    names = ("keyboard", "laptop", "bottle")

    def engine(self, provider=None, **config):
        clock = Clock()
        config.setdefault("phone_absence_check", False)
        config.setdefault("hand_key_items_check", False)
        engine = AdaptiveVerificationEngine(VerificationConfig(enabled=True, best_frame_window_seconds=0,
            evidence_window_seconds=.1, **config), provider or Provider(self.scene_result()), clock=clock)
        self.addCleanup(engine.close)
        return engine, clock

    @classmethod
    def scene_result(cls, **updates):
        result = {"status":"confirmed_candidate", "object_class":None, "uncertainty":.1,
            "phone_presence":"not_visible", "usage":{"input_tokens":100,"output_tokens":80},
            "observed_objects":[{"object_class":name, "candidate_class":name, "uncertainty":.1,
                "visibility":"visible", "bbox_xyxy":list(box)} for name, box in zip(cls.names, cls.boxes)]}
        result.update(updates)
        return result

    @classmethod
    def scene_inputs(cls, number, **options):
        args = list(inputs(number, **options))
        args[2]["raw_detections"] = [{"class_name":name,"confidence":.6,"bbox_xyxy":list(box)}
                                    for name, box in zip(cls.names, cls.boxes)]
        args[-1] = None
        return args

    def trigger(self, engine, clock, make_inputs=None):
        make_inputs = make_inputs or self.scene_inputs
        engine.process(*make_inputs(1))
        clock.now = .2
        engine.process(*make_inputs(2))
        return engine.wait_until_idle()

    def test_default_full_original_pixels_and_same_frame_three_targets_one_call(self):
        engine, clock = self.engine(max_pending=1)
        source = self.scene_inputs(2)[0].copy()
        events = self.trigger(engine, clock)
        self.assertEqual(VerificationConfig().image_scope, "full_frame")
        self.assertEqual(len(engine.provider.requests), 1)
        request = engine.provider.requests[0]
        self.assertEqual(request["image_scope"], "full_frame")
        self.assertEqual(request["image_crop_bbox_xyxy"], [0, 0, 100, 80])
        np.testing.assert_array_equal(request["image"], source)
        self.assertEqual(len(request["targets"]), 3)
        self.assertTrue(all(target["frame_id"] == 2 for target in request["targets"]))
        self.assertEqual(len(events), 1)
        self.assertEqual(len(events[0]["target_results"]), 3)
        self.assertTrue(events[0]["usage_accounted_once"])
        self.assertTrue(all("usage" not in item["result"] for item in events[0]["target_results"]))

    def test_global_root_label_cannot_be_copied_to_laptop_and_keyboard(self):
        engine, clock = self.engine(Provider(self.scene_result(object_class="bottle", candidate_class="bottle")))
        self.trigger(engine, clock)
        objects = engine.snapshot()["objects"]
        by_box = {tuple(obj["bbox_xyxy"]):obj for obj in objects}
        for name, box in zip(self.names, self.boxes):
            self.assertEqual(by_box[tuple(box)]["ai_candidate_class"], name)
            self.assertEqual(by_box[tuple(box)]["object_class"], name)

    def test_unmatched_scene_objects_never_label_target_from_root_scalar(self):
        result = self.scene_result(object_class="bottle", observed_objects=[{
            "object_class":"bottle", "candidate_class":"bottle", "uncertainty":.1,
            "visibility":"visible", "bbox_xyxy":[27, 50, 40, 75]}])
        engine, clock = self.engine(Provider(result))
        self.trigger(engine, clock)
        self.assertTrue(all(obj["status"] == "unknown" and obj["ai_candidate_class"] is None
                            for obj in engine.snapshot()["objects"]))
        self.assertEqual(engine.snapshot()["scene_annotation"]["observed_objects"][0]["object_class"], "bottle")

    def test_clear_matched_ai_label_overrides_yolo_while_raw_yolo_is_unchanged(self):
        result = self.scene_result()
        result["observed_objects"][0].update(object_class="mouse", candidate_class="mouse")
        engine, clock = self.engine(Provider(result))
        originals = []
        def current(number):
            args = self.scene_inputs(number)
            originals.append((args[0], args[0].copy(), args[2], deepcopy(args[2])))
            return args
        self.trigger(engine, clock, current)
        keyboard = next(obj for obj in engine.snapshot()["objects"] if obj["bbox_xyxy"] == self.boxes[0])
        self.assertEqual(keyboard["status"], "confirmed_candidate")
        self.assertEqual(keyboard["object_class"], "mouse")
        self.assertTrue(keyboard["object_identity"]["local_disagreement"])
        self.assertTrue(keyboard["object_identity"]["ai_adopted"])
        self.assertEqual(keyboard["ai_candidate_class"], "mouse")
        for pixels, saved, yolo, raw in originals:
            np.testing.assert_array_equal(pixels, saved)
            self.assertEqual(yolo, raw)

    def test_ai_preferred_tv_to_laptop_and_bottle_to_phone_keep_one_call(self):
        for local,label in (("tv","laptop"),("bottle","cell phone")):
            with self.subTest(local=local,label=label):
                observed={"object_class":label,"candidate_class":label,"uncertainty":.1,"visibility":"visible","bbox_xyxy":[30,20,50,45]}
                result=self.scene_result(observed_objects=[observed],phone_presence="present" if label=="cell phone" else "not_checked")
                engine,clock=self.engine(Provider(result))
                originals=[]
                def current(number):
                    args=list(inputs(number,name=local));args[-1]=None
                    originals.append((args[2],deepcopy(args[2])))
                    return args
                events=self.trigger(engine,clock,current)
                first=engine.snapshot()["objects"][0]
                self.assertEqual(first["object_class"],label)
                self.assertEqual(first["object_identity"]["identity_authority"],"ai")
                self.assertTrue(first["object_identity"]["local_disagreement"])
                self.assertFalse(first["object_identity"]["is_ground_truth"])
                self.assertEqual(events[0]["identity_resolution_policy"],"ai_preferred")
                application=events[0]["target_results"][0]
                self.assertTrue(application["ai_adopted"])
                self.assertEqual(application["object_identity"]["object_class"],label)
                for number in (3,4,5):
                    clock.now+=.1;state=engine.process(*current(number))
                    self.assertEqual(state["objects"][0]["object_class"],label)
                    self.assertTrue(state["objects"][0]["cache_used"])
                self.assertEqual(len(engine.provider.requests),1)
                self.assertEqual(engine.stats()["budget"]["day_calls"],1)
                for actual,original in originals:self.assertEqual(actual,original)

    def test_ambiguous_unknown_failed_or_uncertain_scene_never_adopts_ai_as_final(self):
        for status,uncertainty in (("ambiguous",.1),("unknown",.1),("error",.1),("unavailable",.1),("confirmed_candidate",.8)):
            with self.subTest(status=status,uncertainty=uncertainty):
                result=self.scene_result(status=status,uncertainty=uncertainty,observed_objects=[{
                    "object_class":"camera","candidate_class":"camera","uncertainty":.1,
                    "visibility":"visible","bbox_xyxy":[30,20,50,45]}])
                engine,clock=self.engine(Provider(result))
                def current(number):
                    args=list(inputs(number));args[-1]=None;return args
                self.trigger(engine,clock,current)
                obj=engine.snapshot()["objects"][0]
                self.assertEqual(obj["status"],"unknown")
                self.assertIsNone(obj["object_class"])
                self.assertFalse(obj["object_identity"]["ai_adopted"])

    def test_valid_completed_unknown_scene_adopts_clear_objects_but_not_uncertain_phone(self):
        result=self.scene_result(status="unknown",uncertainty=.8,phone_presence="uncertain",
            annotation_transport_status="valid",response_status="completed",schema_validated=True,
            observed_objects=[{"object_class":"laptop","candidate_class":"laptop","uncertainty":.08,
                "visibility":"visible","bbox_xyxy":list(self.boxes[0])},
                {"object_class":"cell phone","candidate_class":"cell phone","uncertainty":.8,
                 "visibility":"visible","bbox_xyxy":list(self.boxes[1])}])
        engine,clock=self.engine(Provider(result))
        events=self.trigger(engine,clock)
        by_box={tuple(obj["bbox_xyxy"]):obj for obj in engine.snapshot()["objects"]}
        laptop=by_box[tuple(self.boxes[0])]
        phone=by_box[tuple(self.boxes[1])]
        self.assertEqual(laptop["object_class"],"laptop")
        self.assertTrue(laptop["object_identity"]["ai_adopted"])
        self.assertFalse(laptop["object_identity"]["is_ground_truth"])
        self.assertIsNone(phone["object_class"])
        self.assertFalse(phone["object_identity"]["ai_adopted"])
        self.assertEqual(phone["ai_candidate_class"],"cell phone")
        self.assertEqual(events[0]["result"]["status"],"unknown")
        self.assertEqual(events[0]["scene_annotation"]["status"],"unknown")
        self.assertEqual(laptop["last_ai_result"]["scene_summary_status"],"unknown")
        self.assertEqual(laptop["last_ai_result"]["annotation_contract_version"],"per_object_annotation_v1")

    def test_unknown_scene_transport_markers_are_all_required_and_failures_never_promote(self):
        base=self.scene_result(status="unknown",annotation_transport_status="valid",response_status="completed",schema_validated=True)
        invalid=[]
        for field in ("annotation_transport_status","response_status","schema_validated"):
            value=deepcopy(base);value.pop(field);invalid.append(value)
        for field,value in (("response_status","incomplete"),("schema_validated",False),("schema_validated",1),
                            ("annotation_transport_status","refused"),("status","error"),("status","unavailable"),
                            ("reason","model_refusal"),("reason","incomplete_response"),("error_code","synthetic_failure")):
            item=deepcopy(base);item[field]=value;invalid.append(item)
        for index,result in enumerate(invalid):
            with self.subTest(index=index):
                engine,clock=self.engine(Provider(result));self.trigger(engine,clock)
                self.assertTrue(all(obj["status"]=="unknown" and obj["object_class"] is None
                                    for obj in engine.snapshot()["objects"]))

    def test_raw_rejected_camera_candidate_remains_audit_only_and_cannot_label_local_object(self):
        from data_collection.Camera.verification_provider import RAW_OBSERVATION_CONTRACT, CONTEXT_SELECTION_VERSION
        raw={"object_class":"camera","candidate_class":"camera","uncertainty":.8,
            "visibility":"visible","bbox_xyxy":list(self.boxes[0]),"private_key":"never-persist"}
        filtered={"object_class":None,"candidate_class":"camera","uncertainty":.8,
            "visibility":"visible","bbox_xyxy":None}
        result=self.scene_result(status="unknown",uncertainty=.8,observed_objects=[filtered],
            annotation_transport_status="valid",response_status="completed",schema_validated=True,
            raw_observation_contract=RAW_OBSERVATION_CONTRACT,raw_observed_objects=[raw],
            raw_observed_image_size=[100,80],raw_observed_coordinate_space="api_reference_image_pixels",
            context_selection_version=CONTEXT_SELECTION_VERSION)
        engine,clock=self.engine(Provider(result))
        events=self.trigger(engine,clock)
        saved=events[0]["result"]
        self.assertEqual(saved["raw_observed_objects"][0]["object_class"],"camera")
        self.assertEqual(saved["raw_observed_objects"][0]["bbox_xyxy"],list(self.boxes[0]))
        self.assertEqual(saved["context_selection_version"],CONTEXT_SELECTION_VERSION)
        self.assertIsNone(saved["observed_objects"][0]["object_class"])
        self.assertIsNone(saved["observed_objects"][0]["source_bbox_xyxy"])
        self.assertTrue(all(obj["object_class"] is None for obj in engine.snapshot()["objects"]))
        self.assertNotIn("never-persist",json.dumps(events))
        self.assertFalse(saved["is_ground_truth"])

    def test_invalid_raw_audit_reference_or_values_are_omitted_without_replacing_valid_predictions(self):
        from data_collection.Camera.verification_provider import RAW_OBSERVATION_CONTRACT
        raw={"object_class":"camera","candidate_class":None,"uncertainty":.1,
            "visibility":"visible","bbox_xyxy":list(self.boxes[0])}
        for updates in ({"raw_observed_image_size":[101,80]},
                {"raw_observed_objects":[{**raw,"bbox_xyxy":[0,0,float("nan"),2]}]},
                {"raw_observed_objects":[{**raw,"candidate_class":"sk-private-token"}]}):
            with self.subTest(updates=str(updates)):
                result=self.scene_result(**{"raw_observation_contract":RAW_OBSERVATION_CONTRACT,
                    "raw_observed_objects":[raw],"raw_observed_image_size":[100,80],
                    "raw_observed_coordinate_space":"api_reference_image_pixels",**updates})
                engine,clock=self.engine(Provider(result))
                events=self.trigger(engine,clock)
                saved=events[0]["result"]
                self.assertNotIn("raw_observed_objects",saved)
                self.assertEqual(saved["raw_observation_audit_status"],"rejected_invalid_audit")
                self.assertEqual(len(saved["observed_objects"]),3)
                self.assertTrue(all(obj["object_class"] is not None for obj in engine.snapshot()["objects"]))
                self.assertNotIn("sk-private-token",json.dumps(events))

    def test_valid_completed_unknown_scene_keeps_hand_phone_uncertain_when_only_other_objects_clear(self):
        result=self.scene_result(status="unknown",uncertainty=.8,phone_presence="uncertain",
            annotation_transport_status="valid",response_status="completed",schema_validated=True,
            observed_objects=[{"object_class":"laptop","candidate_class":"laptop","uncertainty":.08,
                "visibility":"visible","bbox_xyxy":[30,20,50,45]},
                {"object_class":"cell phone","candidate_class":"cell phone","uncertainty":.8,
                 "visibility":"visible","bbox_xyxy":[25,35,45,55]}])
        engine,clock=self.engine(Provider(result),phone_absence_check=True,hand_key_items_check=True)
        self.trigger(engine,clock,lambda number: inputs(number,detections=False))
        summary=engine.snapshot()["phone_check"]
        self.assertEqual(summary["phone_presence"],"uncertain")
        self.assertNotEqual(summary["status"],"verified_candidate")
        self.assertTrue(summary["not_global_phone_absence"])
        self.assertEqual(engine.snapshot()["key_items_check"]["status"],"candidate_items_observed")

    def test_batch_usage_and_cost_are_reserved_and_settled_once(self):
        class ChargedSynthetic(Provider):
            is_mock = False
            required_reservation_usd = .02
        result = self.scene_result(estimated_cost_usd=.012, network_request_attempted=False)
        engine, clock = self.engine(ChargedSynthetic(result), hourly_call_limit=1)
        events = self.trigger(engine, clock)
        self.assertEqual(engine.stats()["api_calls"], 1)
        self.assertEqual(engine.stats()["budget"]["day_calls"], 1)
        self.assertEqual(engine.stats()["budget"]["day_cost_usd"], .012)
        self.assertEqual(events[0]["result"]["usage"]["input_tokens"], 100)
        self.assertEqual(engine._ledger.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0], 1)

    def test_one_stale_target_is_rejected_without_discarding_other_batch_targets(self):
        started, release = threading.Event(), threading.Event()
        class Slow(Provider):
            def verify(self, request):
                started.set(); release.wait(3)
                return super().verify(request)
        engine, clock = self.engine(Slow(self.scene_result()))
        try:
            engine.process(*self.scene_inputs(1)); clock.now=.2
            engine.process(*self.scene_inputs(2)); self.assertTrue(started.wait(1))
            target = next(iter(engine._futures.values()))["targets"][0]
            engine._tracks[target["track_id"]].generation = "replaced-generation"
            release.set(); events=engine.wait_until_idle()
            applications=events[0]["target_results"]
            self.assertEqual(sum(item["applied_to_current_track"] for item in applications),2)
            stale=next(item for item in applications if item["track_id"]==target["track_id"])
            self.assertFalse(stale["applied_to_current_track"])
            self.assertEqual(engine.snapshot()["scene_annotation"]["frame_id"],2)
            self.assertEqual(len(engine.snapshot()["scene_annotation"]["observed_objects"]),3)
        finally:
            release.set()

    def test_scene_annotation_keeps_original_frame_and_is_not_current_overlay(self):
        engine, clock = self.engine()
        self.trigger(engine, clock)
        source = deepcopy(engine.snapshot()["scene_annotation"])
        self.assertTrue(source["source_frame_matches_current"])
        clock.now=.3
        engine.process(*self.scene_inputs(3))
        annotation = engine.snapshot()["scene_annotation"]
        self.assertEqual(annotation["frame_id"],2)
        self.assertEqual(annotation["source_frame_sha256"],source["source_frame_sha256"])
        self.assertEqual(annotation["observed_objects"],source["observed_objects"])
        self.assertFalse(annotation["source_frame_matches_current"])
        json.dumps(engine.snapshot(),allow_nan=False)  # No image arrays/public pixels.

    def test_global_phone_outside_hand_is_not_phone_in_hand(self):
        result = self.scene_result(phone_presence="present", observed_objects=[{
            "object_class":"cell phone", "candidate_class":"cell phone", "uncertainty":.1,
            "visibility":"visible", "bbox_xyxy":[76, 48, 96, 76]}])
        engine, clock = self.engine(Provider(result), phone_absence_check=True)
        self.trigger(engine, clock, lambda number: inputs(number, detections=False))
        summary=engine.snapshot()["phone_check"]
        self.assertEqual(summary["phone_presence"],"uncertain")
        self.assertEqual(summary["observed_objects"],[])
        self.assertEqual(engine.snapshot()["scene_annotation"]["observed_objects"][0]["object_class"],"cell phone")

    def test_scene_not_visible_does_not_assert_empty_occluded_hand(self):
        engine, clock = self.engine(Provider(self.scene_result(observed_objects=[])), phone_absence_check=True)
        self.trigger(engine, clock, lambda number: inputs(number, detections=False))
        summary=engine.snapshot()["phone_check"]
        self.assertEqual(summary["phone_presence"],"uncertain")
        evidence=engine.snapshot()["objects"][0]["last_ai_result"]
        self.assertEqual(evidence["scene_phone_presence"],"not_visible")
        self.assertTrue(evidence["not_hand_empty"])

    def test_key_items_outside_hand_do_not_satisfy_regional_summary(self):
        result = self.scene_result(observed_objects=[{"object_class":"laptop","candidate_class":"laptop",
            "uncertainty":.1,"visibility":"visible","bbox_xyxy":[76, 45, 99, 79]}])
        engine, clock = self.engine(Provider(result), hand_key_items_check=True)
        self.trigger(engine, clock, lambda number: inputs(number,detections=False))
        checks=engine.snapshot()["key_items_check"]["checks"]
        self.assertTrue(checks)
        self.assertTrue(all(check["key_item_candidates"]==[] for check in checks))

    def test_all_batch_targets_participate_in_flight_dedup_but_new_conflict_uses_new_frame(self):
        started, release = threading.Event(), threading.Event()
        class Slow(Provider):
            def verify(self, request):
                started.set(); release.wait(3)
                return super().verify(request)
        engine, clock = self.engine(Slow(self.scene_result()))
        try:
            engine.process(*self.scene_inputs(1)); clock.now=.2
            engine.process(*self.scene_inputs(2)); self.assertTrue(started.wait(1))
            clock.now=.25; engine.process(*self.scene_inputs(3))
            self.assertEqual(len(engine._pending),0)
            changed=self.scene_inputs(4)
            changed[2]["raw_detections"][1]["class_name"]="tv"
            clock.now=.27; engine.process(*changed)
            self.assertEqual(len(engine._futures),1)
            self.assertEqual(len(engine._pending),1)
            self.assertEqual(engine._pending[0]["frame_id"],4)
            original=next(iter(engine._futures.values()))
            self.assertEqual(original["frame_id"],2)
            self.assertEqual(len(original["targets"]),3)
            release.set(); engine.wait_until_idle()
            self.assertEqual(len(engine.provider.requests),2)
            self.assertEqual(engine.provider.requests[1]["frame_id"],4)
        finally:
            release.set()

    def test_legacy_crop_scope_remains_available_explicitly(self):
        engine, clock = self.engine(Provider(), image_scope="crop")
        self.trigger(engine, clock, inputs)
        request=engine.provider.requests[0]
        self.assertEqual(request["image_scope"],"crop")
        self.assertLess(request["image"].size,inputs()[0].size)

    def test_invalid_scope_is_rejected(self):
        with self.assertRaises(ValueError):
            VerificationConfig(image_scope="roi-only-by-default")

    def test_root_unknown_error_or_unavailable_cannot_be_promoted_by_hand_boxes(self):
        for status in ("unknown", "error", "unavailable"):
            with self.subTest(status=status):
                result=self.scene_result(status=status, phone_presence="present", observed_objects=[{
                    "object_class":"cell phone","candidate_class":"cell phone","uncertainty":.1,
                    "visibility":"visible","bbox_xyxy":[30,20,50,45]}])
                engine, clock=self.engine(Provider(result),phone_absence_check=True,hand_key_items_check=True)
                self.trigger(engine,clock,lambda number: inputs(number,detections=False))
                self.assertEqual(engine.snapshot()["phone_check"]["phone_presence"],"uncertain")
                self.assertNotEqual(engine.snapshot()["phone_check"]["status"],"verified_candidate")
                self.assertNotEqual(engine.snapshot()["key_items_check"]["status"],"candidate_items_observed")
                self.assertTrue(all(obj["status"]=="unknown" for obj in engine.snapshot()["objects"]))

    def test_not_checked_presence_is_safe_unmeasured_not_provider_error(self):
        engine,clock=self.engine(Provider(self.scene_result(phone_presence="not_checked")))
        events=self.trigger(engine,clock)
        self.assertEqual(events[0]["result"]["status"],"confirmed_candidate")
        self.assertEqual(events[0]["result"]["phone_presence"],"uncertain")

    def test_full_frame_local_phone_elsewhere_still_requires_hand_review(self):
        engine,clock=self.engine(phone_absence_check=True)
        def elsewhere(number):
            args=list(inputs(number,detections=False))
            args[2]["raw_detections"]=[{"class_name":"cell phone","confidence":.99,"bbox_xyxy":[80,2,96,18]}]
            return args
        self.trigger(engine,clock,elsewhere)
        self.assertEqual(len(engine.provider.requests),1)
        self.assertEqual(engine.provider.requests[0]["scope"],"phone_presence_check")
        self.assertFalse(engine.snapshot()["phone_check"]["local_phone_detected"])

    def test_memory_receives_separate_matched_labels_instead_of_global_root_label(self):
        class Memory:
            def __init__(self):self.records=[]
            def find_verified(self,*args,**kwargs):return []
            def add_candidate(self,record):
                self.records.append(deepcopy(record));return "record-"+record["track_id"]
        memory=Memory()
        engine,clock=self.engine(Provider(self.scene_result(object_class="bottle")))
        engine.memory=memory
        self.trigger(engine,clock)
        self.assertEqual(len(memory.records),3)
        by_box={tuple(record["target_bbox_xyxy"]):record for record in memory.records}
        for name,box in zip(self.names,self.boxes):
            self.assertEqual(by_box[tuple(box)]["ai_object_class"],name)
            self.assertEqual(by_box[tuple(box)]["verification_status"],"PSEUDO_LABEL")
        self.assertTrue(all(obj["memory_record_id"] == "record-"+obj["track_id"] for obj in engine.snapshot()["objects"]))
        json.dumps(memory.records,allow_nan=False)

    def test_proportional_resize_keeps_full_scene_and_maps_boxes_back(self):
        class EchoGeometry(Provider):
            def verify(self,request):
                self.requests.append(request)
                return {"status":"confirmed_candidate","object_class":None,"uncertainty":.1,
                    "phone_presence":"present","observed_objects":[{"object_class":"cell phone",
                    "candidate_class":"cell phone","uncertainty":.1,"visibility":"visible",
                    "bbox_xyxy":request["target_bbox_in_image_xyxy"]}]}
        frame=np.random.default_rng(2).integers(0,256,(720,1280,3),dtype=np.uint8)
        saved=frame.copy()
        engine,clock=self.engine(EchoGeometry())
        def large(number):
            args=list(inputs(number,frame=frame));args[-1]=None;return args
        self.trigger(engine,clock,large)
        request=engine.provider.requests[0]
        self.assertEqual(request["image_crop_bbox_xyxy"],[0,0,1280,720])
        self.assertEqual(request["image"].shape[:2],(288,512))
        self.assertEqual(engine.snapshot()["scene_annotation"]["observed_objects"][0]["source_bbox_xyxy"],[30.,20.,50.,45.])
        np.testing.assert_array_equal(frame,saved)

    def test_exact_source_repeat_reuses_scene_without_second_budget_reservation(self):
        engine,clock=self.engine(hourly_call_limit=1)
        self.trigger(engine,clock)
        track=next(iter(engine._tracks.values()))
        track.generation="new-same-frame-generation"
        track.cache=track.last_ai=None
        track.requested_keys.clear();track.requested_quality.clear()
        clock.now=.25;engine.process(*self.scene_inputs(2));engine.wait_until_idle()
        self.assertEqual(len(engine.provider.requests),1)
        self.assertEqual(engine.stats()["budget"]["hour_calls"],1)
        self.assertTrue(track.last_ai["source_scene_annotation_reused"])
        self.assertEqual(track.last_ai["frame_id"],2)

    def test_all_stale_tracks_still_retain_independent_original_scene_annotation(self):
        started,release=threading.Event(),threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(3);return super().verify(request)
        engine,clock=self.engine(Slow(self.scene_result()))
        try:
            engine.process(*self.scene_inputs(1));clock.now=.2
            engine.process(*self.scene_inputs(2));self.assertTrue(started.wait(1))
            clock.now=.25
            empty=list(inputs(3,detections=False));empty[-1]=None
            engine.process(*empty)
            release.set();events=engine.wait_until_idle()
            self.assertFalse(events[0]["applied_to_current_track"])
            self.assertEqual(engine.snapshot()["objects"],[])
            annotation=engine.snapshot()["scene_annotation"]
            self.assertEqual(annotation["frame_id"],2)
            self.assertEqual(annotation["sample_id"],"sample2")
            self.assertEqual(len(annotation["observed_objects"]),3)
            self.assertFalse(annotation["source_frame_matches_current"])
        finally:release.set()


class BudgetTests(unittest.TestCase):
    def test_optional_count_limits_allow_requests_beyond_legacy_caps_but_keep_costs(self):
        config=VerificationConfig(hourly_call_limit=None,daily_call_limit=None,
            max_request_cost_usd=.001,hourly_cost_limit_usd=.075,daily_cost_limit_usd=.075)
        ledger=BudgetLedger(config);self.addCleanup(ledger.close)
        for index in range(75):self.assertEqual(ledger.reserve('request-'+str(index),10000.),(True,'reserved'))
        self.assertEqual(ledger.snapshot(10000.)['day_calls'],75)
        self.assertEqual(ledger.reserve('blocked',10000.),(False,'hourly_cost_limit'))
        # An hourly time reset cannot reset the existing daily hard cost cap.
        self.assertEqual(ledger.reserve('still-blocked',13601.),(False,'daily_cost_limit'))

    def test_each_count_window_can_independently_be_disabled_and_zero_remains_stop(self):
        for hourly,daily,expected in ((None,1,'daily_call_limit'),(1,None,'hourly_call_limit')):
            with self.subTest(hourly=hourly,daily=daily):
                ledger=BudgetLedger(VerificationConfig(hourly_call_limit=hourly,daily_call_limit=daily))
                try:
                    self.assertTrue(ledger.reserve('first',10000.)[0])
                    self.assertEqual(ledger.reserve('second',10001.),(False,expected))
                finally:ledger.close()
        for hourly,daily in ((0,None),(None,0)):
            ledger=BudgetLedger(VerificationConfig(hourly_call_limit=hourly,daily_call_limit=daily))
            try:self.assertFalse(ledger.reserve('never',10000.)[0])
            finally:ledger.close()

    def test_unlimited_counts_keep_persistent_unknown_usage_and_shared_cost_reservations(self):
        with tempfile.TemporaryDirectory()as root:
            config=VerificationConfig(hourly_call_limit=None,daily_call_limit=None,
                hourly_cost_limit_usd=.02,daily_cost_limit_usd=.02,budget_path=str(Path(root)/'budget.db'))
            first=BudgetLedger(config);self.assertTrue(first.reserve('first',10000.)[0])
            self.assertTrue(first.settle('first',{'status':'unavailable'}));first.close()
            second=BudgetLedger(config)
            try:
                self.assertEqual(second.snapshot(10001.)['day_cost_usd'],.02)
                self.assertEqual(second.reserve('second',10001.),(False,'hourly_cost_limit'))
            finally:second.close()

    def test_optional_counts_never_allow_unbounded_or_nonpositive_cost_configuration(self):
        for field in ('hourly_call_limit','daily_call_limit'):
            for value in (-1,True,1.5,float('inf'),'unlimited'):
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                    VerificationConfig(**{field:value})
        for field in ('hourly_cost_limit_usd','daily_cost_limit_usd','max_request_cost_usd'):
            for value in (None,0,-1,True,float('inf'),float('nan')):
                with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                    VerificationConfig(hourly_call_limit=None,daily_call_limit=None,**{field:value})

    def test_legacy_zero_cost_budget_still_disables_paid_requests(self):
        ledger = BudgetLedger(VerificationConfig(daily_cost_limit_usd=0.))
        self.addCleanup(ledger.close)
        self.assertEqual(ledger.reserve("never", 10000.), (False, "daily_cost_limit"))

    def test_real_reservations_require_positive_bounded_amount_mock_remains_free(self):
        config=VerificationConfig(hourly_call_limit=None,daily_call_limit=None)
        ledger=BudgetLedger(config);self.addCleanup(ledger.close)
        for value in (0,-1,None,True,float('inf')):
            if value is None:continue # None means use the configured positive reservation.
            self.assertEqual(ledger.reserve('bad-'+str(value),10000.,reservation=value),(False,'invalid_cost_reservation'))
        self.assertEqual(ledger.reserve('too-large',10000.,reservation=.03),(False,'invalid_cost_reservation'))
        self.assertEqual(ledger.snapshot(10000.)['day_calls'],0)
        mock=BudgetLedger(config,is_mock=True);self.addCleanup(mock.close)
        self.assertTrue(mock.reserve('free-mock',10000.)[0])
        self.assertEqual(mock.snapshot(10000.)['day_cost_usd'],0.)

    def test_reservations_persist_and_unknown_usage_remains_charged(self):
        with tempfile.TemporaryDirectory() as root:
            cfg=VerificationConfig(budget_path=str(Path(root)/"budget.db"),hourly_call_limit=1)
            first=BudgetLedger(cfg)
            self.assertTrue(first.reserve("r1",10000)[0])
            first.settle("r1",{"status":"error","usage":{}});first.close()
            second=BudgetLedger(cfg)
            try:
                self.assertEqual(second.snapshot(10001)["hour_cost_usd"],.02)
                self.assertEqual(second.reserve("r2",10001),(False,"hourly_call_limit"))
            finally:second.close()

    def test_cost_hard_cap_and_actual_usage_settlement(self):
        cfg=VerificationConfig(hourly_cost_limit_usd=.025,max_request_cost_usd=.02)
        ledger=BudgetLedger(cfg);self.addCleanup(ledger.close)
        self.assertTrue(ledger.reserve("r1",10000)[0])
        self.assertEqual(ledger.reserve("r2",10001),(False,"hourly_cost_limit"))
        ledger.settle("r1",{"status":"confirmed_candidate","estimated_cost_usd":.001})
        self.assertTrue(ledger.reserve("r3",10002)[0])

    def test_two_process_connections_cannot_both_consume_last_slot(self):
        with tempfile.TemporaryDirectory() as root:
            cfg=VerificationConfig(budget_path=str(Path(root)/"budget.db"),daily_call_limit=1)
            first,second=BudgetLedger(cfg),BudgetLedger(cfg)
            try:
                self.assertTrue(first.reserve("a",10000)[0])
                self.assertEqual(second.reserve("b",10000),(False,"daily_call_limit"))
            finally:first.close();second.close()


class CacheWriteBudgetTests(unittest.TestCase):
    """Paid-ledger semantics with a local fake provider; no API or credentials."""
    def invoke(self, usage, *, model="gpt-6.2-sol"):
        provider = Provider({"status":"unknown", "object_class":None, "uncertainty":1.,
            "model":model, "usage":deepcopy(usage)})
        provider.is_mock = False
        provider.model = model
        config = VerificationConfig(input_cost_per_million=2., output_cost_per_million=10.,
            max_request_cost_usd=.25, hourly_cost_limit_usd=.5)
        engine = AdaptiveVerificationEngine(config, provider)
        self.addCleanup(engine.close)
        return engine._invoke({"scope":"object", "image_scope":"crop", "image_crop_bbox_xyxy":[0,0,100,80],
            "image":np.zeros((80,100,3),dtype=np.uint8)}), config

    def test_sol_and_terra_cache_writes_include_premium_without_losing_existing_details(self):
        usage = {"input_tokens":2000,"output_tokens":100,"total_tokens":2100,
            "input_tokens_details":{"cached_tokens":500,"cache_write_tokens":1000},
            "output_tokens_details":{"reasoning_tokens":90}}
        for model in ("gpt-6.2-sol", "gpt-6.1-terra"):
            with self.subTest(model=model):
                result, config = self.invoke(usage, model=model)
                self.assertEqual(result["usage"],usage)
                self.assertAlmostEqual(result["estimated_cost_usd"],.0055)
                ledger = BudgetLedger(config, is_mock=False)
                try:
                    self.assertTrue(ledger.reserve("one",10000)[0])
                    self.assertTrue(ledger.settle("one",result))
                    self.assertAlmostEqual(ledger.snapshot(10001)["hour_cost_usd"],.0055)
                finally:ledger.close()

    def test_legacy_usage_and_cost_do_not_change_without_cache_write_field(self):
        usage = {"input_tokens":2000,"output_tokens":100,"total_tokens":2100,
            "input_tokens_details":{"cached_tokens":500},"output_tokens_details":{"reasoning_tokens":90}}
        result, _ = self.invoke(usage)
        self.assertEqual(result["usage"],usage)
        self.assertAlmostEqual(result["estimated_cost_usd"],.005)

    def test_invalid_cache_write_count_retains_full_unknown_usage_reservation(self):
        for written in (True, -1, 2001, "1000", None):
            with self.subTest(written=written):
                result, config = self.invoke({"input_tokens":2000,"output_tokens":100,
                    "input_tokens_details":{"cache_write_tokens":written}})
                self.assertIsNone(result["estimated_cost_usd"])
                ledger = BudgetLedger(config, is_mock=False)
                try:
                    self.assertTrue(ledger.reserve("one",10000)[0])
                    self.assertTrue(ledger.settle("one",result))
                    self.assertEqual(ledger.snapshot(10001)["hour_cost_usd"],.25)
                finally:ledger.close()


if __name__ == "__main__":
    unittest.main()
