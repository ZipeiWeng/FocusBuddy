"""Slow local inference + asynchronous current-track reuse, entirely simulated.

No model, camera, key, thread, sleep, disk history or network is used. A manually
completed Future represents a delayed provider response; simulated sample times
represent the observed 1–2 second YOLO/Heavy/ROI processing cadence.
"""
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import unittest

import cv2
import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig
from data_collection.Camera.verification_provider import MockVisionProvider
from data_collection.Camera.verification_comparison import compose_verification_comparison
from scripts.start_camera_live import configured_args


class DeferredExecutor:
    """Run the worker only when the test explicitly completes its Future."""
    def __init__(self):self.jobs=[]
    def submit(self, function, *args):
        future=Future()
        self.jobs.append((future,function,args))
        return future
    def complete(self,index=0):
        future,function,args=self.jobs[index]
        if not future.done():future.set_result(function(*args))
    def shutdown(self,wait=True,cancel_futures=False):
        for future,_,_ in self.jobs:
            if not future.done():future.cancel()


class DrawSpy:
    def __init__(self):self.labels=[];self.rectangles=[]
    def __getattr__(self,name):return getattr(cv2,name)
    def putText(self,image,text,*args,**kwargs):
        self.labels.append(text)
        return cv2.putText(image,text,*args,**kwargs)
    def rectangle(self,image,first,second,color,*args,**kwargs):
        self.rectangles.append((first,second,color))
        return cv2.rectangle(image,first,second,color,*args,**kwargs)


class SlowSamplingVerificationTests(unittest.TestCase):
    def make_engine(self,gap=3.,timing=None):
        clock=[0.]
        executor=DeferredExecutor()
        def response(request):
            return {"status":"confirmed_candidate","object_class":None,"uncertainty":.1,
                "phone_presence":"present","reason":"synthetic reference label, not a visual oracle",
                "observed_objects":[{"object_class":"cell phone","candidate_class":None,
                    "uncertainty":.1,"visibility":"visible","bbox_xyxy":list(request["target_bbox_xyxy"])}]}
        class TimedMock(MockVisionProvider):
            reasoning_effort="medium"
            response_style="compact"
            max_output_tokens=4096
            def verify(self,request):
                result=super().verify(request)
                if timing is not None:
                    result.update(timing_contract="client_side_phases_v1",timing_ms=deepcopy(timing),
                                  wire_version="object_identity_compact_keys_v1")
                return result
        provider=TimedMock(response)
        engine=AdaptiveVerificationEngine(VerificationConfig(enabled=True,image_scope="full_frame",
            max_track_gap_seconds=gap,phone_absence_check=False,hand_key_items_check=False),
            provider,clock=lambda:clock[0])
        engine._executor=executor
        self.addCleanup(engine.close)
        return engine,clock,executor,provider

    @staticmethod
    def sample(number,seconds,*,offset=0,appearance="red",detected=True):
        frame=np.random.default_rng(51).integers(35,220,(240,320,3),dtype=np.uint8)
        box=[110+offset,90,160+offset,160]
        color=(30,30,220) if appearance=="red" else (220,30,30)
        patch=np.full((70,50,3),color,np.uint8)
        patch[::4,:,:]=225
        patch[:,::7,:]=55
        frame[box[1]:box[3],box[0]:box[2]]=patch
        meta={"session_id":"slow-session","frame_id":number,"sample_id":f"slow-sample-{number}",
            "timestamp_utc":f"2099-01-01T00:00:{int(seconds):02d}Z","received_monotonic":seconds,
            "camera_status":"CONNECTED","source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest()}
        yolo={"model_name":"yolo26m.pt","inference_status":"OK","raw_detections":[
            {"class_name":"remote","confidence":.6,"bbox_xyxy":box}] if detected else []}
        return frame,meta,yolo,{"status":"NOT_RUN"},{"camera_motion_status":"STABLE"},None

    def feed(self,engine,clock,number,seconds,**options):
        clock[0]=seconds
        args=self.sample(number,seconds,**options)
        return args,engine.process(*args)

    def start_delayed_request(self,gap=3.):
        engine,clock,executor,provider=self.make_engine(gap)
        ids=[];sources={}
        for number,seconds in enumerate((0.,1.,2.5),1):
            args,result=self.feed(engine,clock,number,seconds,offset=number)
            sources[number]=args
            ids.append(result["objects"][0]["track_id"])
        request=next(iter(engine._futures.values()))
        return engine,clock,executor,provider,sources[request["frame_id"]],result,ids

    def test_normal_mock_launcher_explicitly_supports_measured_slow_sampling(self):
        args=get_args(configured_args("mock"))
        self.assertEqual(args.verification_track_gap,3.)
        self.assertEqual(args.verification_source_view,"live")
        self.assertFalse(args.record_source_video)
        self.assertFalse(args.record_test_video)

    def test_one_to_two_second_samples_keep_track_and_late_ai_updates_current_bbox_and_ui(self):
        engine,clock,executor,provider,source,_,ids=self.start_delayed_request()
        self.assertEqual(len(set(ids)),1)
        self.assertEqual(len(executor.jobs),1)
        original_track=ids[0]
        original_generation=engine._tracks[original_track].generation
        # About 25 simulated seconds pass while actual image evidence continues.
        for number,seconds in enumerate((4.,6.,8.,10.,12.,14.,16.,18.,20.,22.,24.,26.),4):
            _,result=self.feed(engine,clock,number,seconds,offset=number)
            self.assertEqual(result["objects"][0]["track_id"],original_track)
            self.assertEqual(result["objects"][0]["generation"],original_generation)
            self.assertEqual(len(executor.jobs),1)
        self.assertEqual(provider.calls,[])
        executor.complete()
        current,result=self.feed(engine,clock,20,28.,offset=20)
        track=result["objects"][0]
        self.assertEqual(track["track_id"],original_track)
        self.assertTrue(track["object_identity"]["ai_adopted"])
        self.assertEqual(track["object_identity"]["object_class"],"cell phone")
        self.assertEqual(track["bbox_xyxy"],[130.,90.,180.,160.])
        event=next(item for item in result["events"] if item["event_type"]=="verification_result")
        self.assertTrue(event["target_results"][0]["applied_to_current_track"])
        self.assertEqual(event["frame_id"],source[1]["frame_id"])
        self.assertNotEqual(event["frame_id"],current[1]["frame_id"])
        self.assertEqual(current[2]["raw_detections"][0]["class_name"],"remote")
        # Historical scene boxes stay suppressed; current safe track is labeled.
        meta={**current[1],"visual_observation":{"sample_id":current[1]["sample_id"],
            "pose":{"status":"NOT_RUN"},"verification":result}}
        spy=DrawSpy()
        compose_verification_comparison(current[0],current[2],meta,{"scale":1.,"pose_overlay":False},spy,np)
        self.assertIn("FINAL (AI): cell phone","\n".join(spy.labels))
        self.assertTrue(any(first==(130,90) and second==(180,160) for first,second,_ in spy.rectangles))
        old_box=source[2]["raw_detections"][0]["bbox_xyxy"]
        self.assertFalse(any(first==tuple(old_box[:2]) and second==tuple(old_box[2:]) for first,second,_ in spy.rectangles))
        _,cached=self.feed(engine,clock,21,29.,offset=21)
        self.assertTrue(cached["objects"][0]["cache_used"])
        self.assertEqual(len(executor.jobs),1)

    def test_point_eight_gap_cannot_claim_continuity_across_one_second_samples(self):
        engine,clock,executor,provider=self.make_engine(.8)
        ids=[]
        for number,seconds in enumerate((0.,1.,2.5),1):
            _,result=self.feed(engine,clock,number,seconds)
            ids.append(result["objects"][0]["track_id"])
        self.assertEqual(len(set(ids)),3)
        # A replacement can legitimately trigger an urgent request. What it
        # cannot do is claim continuity or reuse the first track's identity.
        self.assertEqual(engine.stats()["tracks_created"],3)
        self.assertTrue(all(request["track_id"]!=ids[0] for request in engine._futures.values()))

    def test_same_location_appearance_replacement_rejects_old_ai_even_with_three_second_gap(self):
        engine,clock,executor,provider,source,_,ids=self.start_delayed_request()
        current,changed=self.feed(engine,clock,4,4.,offset=3,appearance="blue")
        self.assertNotEqual(changed["objects"][0]["generation"],engine._futures[executor.jobs[0][0]]["generation"])
        executor.complete()
        _,result=self.feed(engine,clock,5,5.,offset=3,appearance="blue")
        old_event=next(item for item in result["events"] if item["event_type"]=="verification_result")
        self.assertFalse(old_event["target_results"][0]["applied_to_current_track"])
        self.assertFalse(result["objects"][0]["object_identity"].get("ai_adopted",False))
        self.assertIsNone(engine._tracks[result["objects"][0]["track_id"]].cache)

    def test_explicit_generation_change_rejects_old_result_despite_same_pixels(self):
        engine,clock,executor,provider,source,_,ids=self.start_delayed_request()
        track=engine._tracks[ids[0]]
        track.generation="replacement-generation"
        executor.complete()
        _,result=self.feed(engine,clock,4,4.,offset=3)
        old_event=next(item for item in result["events"] if item["event_type"]=="verification_result")
        self.assertFalse(old_event["target_results"][0]["applied_to_current_track"])
        self.assertFalse(result["objects"][0]["object_identity"].get("ai_adopted",False))
        self.assertIsNone(engine._tracks[ids[0]].cache)

    def test_missing_object_then_reappearance_does_not_resurrect_old_verified_track(self):
        engine,clock,executor,provider,source,_,ids=self.start_delayed_request()
        _,missing=self.feed(engine,clock,4,4.,detected=False)
        self.assertEqual(missing["objects"],[])
        executor.complete()
        _,returned=self.feed(engine,clock,5,5.,offset=3)
        self.assertNotEqual(returned["objects"][0]["track_id"],ids[0])
        old_event=next(item for item in returned["events"] if item["event_type"]=="verification_result")
        self.assertFalse(old_event["target_results"][0]["applied_to_current_track"])
        self.assertFalse(returned["objects"][0]["object_identity"].get("ai_adopted",False))

    def test_client_phase_timings_are_preserved_only_as_diagnostics_not_identity(self):
        valid={"preparation":2.5,"transport":25000.,"validation":1.5,"total":25004.}
        for timing in (valid,{**valid,"transport":float("inf")},None):
            with self.subTest(valid_timing=timing is valid):
                engine,clock,executor,provider=self.make_engine(timing=timing)
                for number,seconds in enumerate((0.,1.,2.5),1):
                    self.feed(engine,clock,number,seconds)
                executor.complete()
                _,result=self.feed(engine,clock,4,4.)
                event=next(item for item in result["events"] if item["event_type"]=="verification_result")
                ai=event["result"]
                self.assertTrue(result["objects"][0]["object_identity"]["ai_adopted"])
                self.assertEqual(result["objects"][0]["object_identity"]["object_class"],"cell phone")
                self.assertEqual(ai["provider_config"]["response_style"],"compact")
                if timing is valid:
                    self.assertEqual(ai["timing_ms"],valid)
                    self.assertEqual(ai["timing_contract"],"client_side_phases_v1")
                    self.assertEqual(ai["wire_version"],"object_identity_compact_keys_v1")
                else:
                    self.assertNotIn("timing_ms",ai)


if __name__=="__main__":unittest.main()
