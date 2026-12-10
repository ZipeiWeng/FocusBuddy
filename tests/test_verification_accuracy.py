"""Accuracy safety regressions on synthetic pixels; no network or Camera."""
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig


class Clock:
    now = 0.
    def __call__(self): return self.now


class Provider:
    is_mock = True
    required_reservation_usd = 0.
    def __init__(self, result): self.result, self.requests = result, []
    def verify(self, request):
        self.requests.append(request)
        return deepcopy(self.result)


def scene(label="camera", box=(30,20,50,45), **updates):
    result = {"status":"confirmed_candidate", "object_class":None, "uncertainty":.1,
        "phone_presence":"uncertain", "observed_objects":[{"object_class":label,
        "candidate_class":label, "uncertainty":.1, "visibility":"visible", "bbox_xyxy":list(box)}]}
    result.update(updates)
    return result


def sample(number, *, confidence=.2, name="cell phone", hands=True, empty=False):
    frame = np.random.default_rng(42).integers(0,256,(80,100,3),dtype=np.uint8)
    meta = {"session_id":"session", "frame_id":number, "sample_id":f"s{number}",
        "timestamp_utc":"2026-12-08T00:00:00Z", "camera_status":"CONNECTED"}
    yolo = {"inference_status":"OK", "raw_detections":[] if empty else [
        {"class_name":name,"class_id":67,"confidence":confidence,"bbox_xyxy":[30,20,50,45]}]}
    roi = {"status":"ROI_OK", "session_id":"session", "frame_id":number,
        "source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest(), "rois":[
        {"hand":"left", "roi_xyxy":[20,10,65,65], "wrist_xy":[35,40],
         "inference_status":"OK", "mapping_status":"OK", "mapped_detections":[]}]} if hands else None
    return frame,meta,yolo,{"status":"OK" if hands else "SKIPPED"},{"camera_motion_status":"STABLE"},roi


class VerificationAccuracyTests(unittest.TestCase):
    def engine(self, result=None, provider=None, **options):
        clock = Clock()
        config = {"enabled":True,"hand_key_items_check":False,"evidence_window_seconds":.1,
            "best_frame_window_seconds":0., **options}
        engine = AdaptiveVerificationEngine(VerificationConfig(**config), provider or Provider(result or scene()),clock=clock)
        self.addCleanup(engine.close)
        return engine,clock

    def trigger(self, engine, clock, **options):
        for number in (1,2):
            args=sample(number,**options); before=deepcopy(args[2:])
            clock.now=(number-1)*.2; engine.process(*args)
            self.assertEqual(args[2:],before)
        return engine.wait_until_idle()

    def test_low_confidence_raw_phone_is_not_reported_present(self):
        engine,clock=self.engine()
        self.trigger(engine,clock)
        result=engine.snapshot()["phone_check"]
        self.assertTrue(result["raw_local_phone_candidate_detected"])
        self.assertFalse(result["local_phone_detected"])
        self.assertNotEqual(result["phone_presence"],"present")
        self.assertEqual(result["local_phone_confidence_threshold"],.9)
        self.assertEqual(len(engine.provider.requests),1)

    def test_ai_camera_correction_overrides_high_confidence_raw_phone_summary(self):
        engine,clock=self.engine(policy="always_per_event")
        self.trigger(engine,clock,confidence=.99)
        snapshot=engine.snapshot(); summary=snapshot["phone_check"]
        self.assertEqual(snapshot["objects"][0]["object_class"],"camera")
        self.assertTrue(summary["raw_local_phone_candidate_detected"])
        self.assertTrue(summary["local_phone_overridden_by_review"])
        self.assertNotEqual(summary["phone_presence"],"present")
        self.assertTrue(summary["not_global_phone_absence"])

    def test_ambiguous_review_does_not_fall_back_to_definite_raw_phone(self):
        result=scene(status="unknown",uncertainty=.9)
        engine,clock=self.engine(result,policy="always_per_event")
        self.trigger(engine,clock,confidence=.99)
        self.assertNotEqual(engine.snapshot()["phone_check"]["phone_presence"],"present")

    def test_current_clear_ai_phone_is_accepted_despite_local_bottle(self):
        engine,clock=self.engine(scene("cell phone"))
        self.trigger(engine,clock,name="bottle",confidence=.55)
        summary=engine.snapshot()["phone_check"]
        self.assertEqual(summary["phone_presence"],"present")
        self.assertEqual(summary["reason"],"current_spatially_matched_phone_identity")

    def test_scene_check_survives_alternating_pose_skips_and_deduplicates(self):
        engine,clock=self.engine(scene("cell phone",box=(80,50,96,75)))
        scene_ids=[]
        for number in range(1,7):
            clock.now=(number-1)*.2
            output=engine.process(*sample(number,hands=bool(number%2),empty=True))
            scene_ids.append(next(obj["track_id"] for obj in output["objects"]
                if obj["scope"]=="phone_presence_check" and obj["region_scope"]=="full_frame"))
            engine.wait_until_idle()
        self.assertEqual(len(set(scene_ids)),1)
        self.assertEqual(len(engine.provider.requests),1)
        request=engine.provider.requests[0]
        global_target=next(target for target in request["targets"] if target.get("region_scope")=="full_frame")
        self.assertEqual(global_target["region_basis"],"scene_phone_check")
        self.assertEqual(global_target["target_bbox_xyxy"],[0,0,100,80])
        summary=engine.snapshot()["phone_check"]
        self.assertEqual(summary["scope"],"full_frame")
        self.assertEqual(summary["phone_presence"],"present")
        self.assertTrue(summary["not_hand_localized"])
        self.assertTrue(summary["not_hand_empty"])

    def test_global_phone_outside_hand_does_not_establish_phone_in_hand(self):
        engine,clock=self.engine(scene("cell phone",box=(80,50,96,75)))
        self.trigger(engine,clock,empty=True)
        summary=engine.snapshot()["phone_check"]
        self.assertNotEqual(summary["phone_presence"],"present")
        self.assertEqual(summary["scene_check"]["phone_presence"],"present")

    def test_empty_scene_and_failed_inference_remain_uncertain(self):
        engine,clock=self.engine(scene(observed_objects=[],phone_presence="not_visible"))
        for number in (1,2):
            args=list(sample(number,hands=False,empty=True));args[2].update(inference_status="ERROR",raw_detections=None)
            clock.now=(number-1)*.2;engine.process(*args)
        engine.wait_until_idle()
        summary=engine.snapshot()["phone_check"]
        self.assertIsNone(summary["local_phone_detected"])
        self.assertEqual(summary["phone_presence"],"uncertain")
        self.assertTrue(summary["not_global_phone_absence"])

    def test_scene_check_hard_budget_and_local_only_never_bypass_safety(self):
        engine,clock=self.engine(hourly_call_limit=0)
        self.trigger(engine,clock,hands=False,empty=True)
        self.assertEqual(engine.provider.requests,[])
        self.assertNotEqual(engine.snapshot()["phone_check"]["phone_presence"],"present")
        disabled,clock2=self.engine(policy="local_only")
        self.trigger(disabled,clock2,hands=False,empty=True)
        self.assertEqual(disabled.provider.requests,[])

    def test_view_audit_metadata_is_bounded_and_drops_payloads_and_wrong_hashes(self):
        class Views(Provider):
            context_crops=True;max_context_crops=2;context_crop_padding=.35;max_input_views=3
            def verify(self,request):
                result=super().verify(request);image=request["image"]
                result["image_views"]=[{"view_id":"full_frame","source_bbox_xyxy":[0,0,100,80],
                    "coordinate_space":"request_image_pixels","input_size":[100,80],
                    "source_pixels_sha256":hashlib.sha256(image.tobytes()).hexdigest(),
                    "input_png_sha256":"a"*64,"image_url":"data:image/png;base64,PRIVATE"},
                    {"view_id":"bad","source_bbox_xyxy":[0,0,10,10],"coordinate_space":"request_image_pixels",
                    "input_size":[10,10],"source_pixels_sha256":"b"*64,"input_png_sha256":"c"*64}]
                return result
        engine,clock=self.engine(provider=Views(scene()),phone_absence_check=False)
        events=self.trigger(engine,clock)
        result=events[0]["result"]
        self.assertEqual(len(result["image_views"]),1)
        self.assertNotIn("image_url",result["image_views"][0])
        self.assertEqual(result["input_view_configuration"]["actual_input_views"],1)
        self.assertTrue(result["provider_config"]["context_crops"])


if __name__ == "__main__": unittest.main()
