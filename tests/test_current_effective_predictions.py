"""Shared LOCAL -> safe adopted AI predictions; synthetic pixels, no APIs."""
from copy import deepcopy
import hashlib
import unittest

import cv2
import numpy as np

from data_collection.Camera.verification_comparison import (
    current_effective_predictions,compose_verification_comparison)
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION


class TextSpy:
    def __init__(self):self.texts=[];self.rectangles=[]
    def __getattr__(self,name):return getattr(cv2,name)
    def putText(self,image,text,*args,**kwargs):
        self.texts.append(text);return cv2.putText(image,text,*args,**kwargs)
    def rectangle(self,image,first,second,color,*args,**kwargs):
        self.rectangles.append((first,second,color));return cv2.rectangle(image,first,second,color,*args,**kwargs)


def fixture():
    original=np.random.default_rng(37).integers(0,256,(240,320,3),dtype=np.uint8)
    digest=hashlib.sha256(original.tobytes()).hexdigest()
    output={"model_name":"yolo26m.pt","inference_status":"OK","inference_ms":20.,"raw_detections":[
        {"class_name":"remote","confidence":.61,"bbox_xyxy":[60,80,140,180]},
        {"class_name":"bottle","confidence":.93,"bbox_xyxy":[220,40,260,160]}]}
    track={"track_id":"current-track","generation":"g1","scope":"object","bbox_xyxy":[60,80,140,180],
        "object_identity":{"status":"confirmed_candidate","object_class":"remote","raw_object_class":"remote",
            "source":"local","confidence":.7,"provisional":True,"identity_authority":"local"},
        "verification_identity":{"status":"unknown","object_class":None,"source":"local"},
        "decision":{"action":"pending","request_id":"r1"},"last_ai_result":None}
    verification={"session_id":"s","sample_id":"sample11","frame_id":11,"backend":"mock",
        "operational_policy":"local_then_ai","objects":[track],"active_requests":[{"request_id":"r1"}],
        "events":[],"stats":{"in_flight":1}}
    hand={"session_id":"s","sample_id":"sample11","frame_id":11,"source_frame_sha256":digest,"rois":[
        {"hand":"left","model_name":"yolo26m.pt","inference_status":"OK","mapping_status":"OK",
            "roi_xyxy":[40,60,170,200],"mapped_detections":[
                {"class_name":"remote","confidence":.7,"bbox_xyxy":[62,81,141,179]}]}]}
    meta={"session_id":"s","sample_id":"sample11","frame_id":11,"timestamp_utc":"2099-01-01T00:00:11Z",
        "source_frame_sha256":digest,"camera_status":"CONNECTED","visual_observation":{
            "sample_id":"sample11","hand_roi":hand,"pose":{"status":"NOT_RUN"},"verification":verification}}
    return original,output,meta


class EffectivePredictionTests(unittest.TestCase):
    def render(self,original,output,meta):
        spy=TextSpy()
        compose_verification_comparison(original,output,meta,{"scale":1.,"pose_overlay":False},spy,np)
        return spy

    def test_raw_baseline_and_hybrid_share_class_blind_entity_geometry(self):
        original,output,meta=fixture();before=deepcopy((output,meta))
        result=current_effective_predictions(original,output,meta)
        self.assertEqual(result["contract"],"local_then_ai_current_frame_v1")
        self.assertEqual(len(result["raw_local_predictions"]),3)
        self.assertEqual(len(result["local_predictions"]),2)
        self.assertEqual(len(result["effective_predictions"]),2)
        self.assertEqual(result["source_frame_sha256"],hashlib.sha256(original.tobytes()).hexdigest())
        self.assertEqual(result["sample_id"],"sample11")
        self.assertEqual([item["bbox_xyxy"] for item in result["local_predictions"]],
                         [item["bbox_xyxy"] for item in result["effective_predictions"]])
        remote=next(item for item in result["effective_predictions"] if item["track_id"]=="current-track")
        self.assertEqual(remote["class_name"],"remote")
        self.assertEqual(remote["confidence"],.7)
        self.assertTrue(remote["provisional"])
        self.assertEqual(remote["source"],"local")
        self.assertEqual(remote["verification_state"],"pending")
        self.assertEqual(remote["source_frame_id"],11)
        self.assertEqual((output,meta),before)

    def test_pending_to_ai_to_cache_then_replacement_restores_current_local(self):
        original,output,meta=fixture()
        verification=meta["visual_observation"]["verification"]
        track=verification["objects"][0]
        pending=current_effective_predictions(original,output,meta)
        self.assertEqual(next(item for item in pending["effective_predictions"] if item["track_id"])["source"],"local")
        track["object_identity"]={"status":"confirmed_candidate","object_class":"cell phone","raw_object_class":"cell phone",
            "source":"ai_result","identity_authority":"ai","ai_adopted":True,"uncertainty":.1}
        track["last_ai_result"]={"status":"confirmed_candidate","object_class":"cell phone","frame_id":2}
        verification["active_requests"]=[]
        accepted=current_effective_predictions(original,output,meta)
        applied=next(item for item in accepted["effective_predictions"] if item["track_id"])
        self.assertEqual((applied["class_name"],applied["source"],applied["source_frame_id"]),("cell phone","ai",2))
        self.assertFalse(applied["provisional"])
        self.assertEqual(applied["bbox_xyxy"],[60.,80.,140.,180.])
        self.assertEqual([item["bbox_xyxy"] for item in pending["local_predictions"]],
                         [item["bbox_xyxy"] for item in accepted["effective_predictions"]])
        self.assertIn("FINAL (AI): cell phone","\n".join(self.render(original,output,meta).texts))
        track["cache_used"]=True;track["cache_frame_id"]=2;track["object_identity"]["source"]="ai_track_cache"
        cached=current_effective_predictions(original,output,meta)
        self.assertEqual(next(item for item in cached["effective_predictions"] if item["track_id"])["source"],"ai_cache")
        track.update(track_id="replacement",generation="g2",cache_used=False,cache_frame_id=None)
        track["object_identity"]={"status":"confirmed_candidate","object_class":"bottle","raw_object_class":"bottle",
            "source":"local_fallback","confidence":.65,"provisional":True,"identity_authority":"local"}
        track["verification_identity"]={"status":"unknown","object_class":None,"source":"conflicting_visual_evidence"}
        output["raw_detections"][0].update(class_name="bottle",confidence=.65)
        meta["visual_observation"]["hand_roi"]["rois"][0]["mapped_detections"][0].update(class_name="bottle",confidence=.65)
        replacement=current_effective_predictions(original,output,meta)
        current=next(item for item in replacement["effective_predictions"] if item["track_id"])
        self.assertEqual((current["class_name"],current["source"],current["source_frame_id"]),("bottle","local",11))
        self.assertTrue(current["provisional"])
        text="\n".join(self.render(original,output,meta).texts)
        self.assertIn("LOCAL candidate: bottle",text)
        self.assertNotIn("FINAL (AI): cell phone",text)

    def test_ai_unknown_keeps_actual_local_answer_and_explicit_uncertainty(self):
        original,output,meta=fixture();track=meta["visual_observation"]["verification"]["objects"][0]
        track["object_identity"]["source"]="local_fallback"
        track["verification_identity"]={"status":"unknown","object_class":None,"source":"ai_result"}
        track["decision"]={"action":"local_or_unknown"}
        track["last_ai_result"]={"status":"unknown","candidate_class":"camera","frame_id":2,"uncertainty":.8}
        result=current_effective_predictions(original,output,meta)
        current=next(item for item in result["effective_predictions"] if item["track_id"])
        self.assertEqual(current["class_name"],"remote")
        self.assertEqual(current["verification_state"],"uncertain")
        self.assertTrue(current["provisional"])
        spy=self.render(original,output,meta);text="\n".join(spy.texts)
        self.assertIn("LOCAL candidate: remote | AI uncertain",text)
        self.assertIn("LOCAL adopted (provisional)",text)
        self.assertFalse(any(value.startswith("Tcurren UNKNOWN") for value in spy.texts))

    def test_untracked_clear_local_objects_are_drawn_and_not_fabricated_when_missing(self):
        original,output,meta=fixture()
        text="\n".join(self.render(original,output,meta).texts)
        self.assertIn("LOCAL candidate: bottle | not reviewed",text)
        verification=meta["visual_observation"]["verification"]
        verification["objects"]=[{"track_id":"region","scope":"phone_presence_check","bbox_xyxy":[0,0,320,240],
            "object_identity":{"status":"unknown","object_class":None},"decision":{"action":"controlled_wait"}}]
        output["raw_detections"]=[]
        meta["visual_observation"]["hand_roi"]["rois"]=[]
        result=current_effective_predictions(original,output,meta)
        self.assertEqual(result["raw_local_predictions"],[])
        self.assertEqual(result["local_predictions"],[])
        self.assertEqual(result["effective_predictions"],[])

    def test_ai_renaming_never_changes_deduplication_or_local_baseline(self):
        original,output,meta=fixture();track=meta["visual_observation"]["verification"]["objects"][0]
        track["object_identity"]={"status":"confirmed_candidate","object_class":"cell phone","source":"ai_result",
            "identity_authority":"ai","ai_adopted":True,"uncertainty":.1}
        first=current_effective_predictions(original,output,meta)
        track["object_identity"]["object_class"]="camera"
        second=current_effective_predictions(original,output,meta)
        self.assertEqual(first["raw_local_predictions"],second["raw_local_predictions"])
        self.assertEqual(first["local_predictions"],second["local_predictions"])
        self.assertEqual([(p["entity_id"],p["bbox_xyxy"]) for p in first["effective_predictions"]],
                         [(p["entity_id"],p["bbox_xyxy"]) for p in second["effective_predictions"]])

    def test_review_source_retains_actual_ai_uncertainty_not_live_local_fallback(self):
        original,output,meta=fixture();meta["reviewed_source_frame"]=True
        meta["visual_observation"]["verification"]["scene_annotation"]={
            "session_id":"s","sample_id":"sample11","frame_id":11,"image_scope":"full_frame",
            "source_frame_sha256":meta["source_frame_sha256"],"result":{"status":"ambiguous"},
            "observed_objects":[{"object_class":None,"candidate_class":"camera","uncertainty":.8,
                "visibility":"uncertain","source_bbox_xyxy":[60,80,140,180]}]}
        text="\n".join(self.render(original,output,meta).texts)
        self.assertIn("AI? camera (unverified)",text)
        self.assertNotIn("LOCAL adopted (provisional)",text)

    def test_raw_local_names_stay_raw_while_baseline_and_effective_share_taxonomy(self):
        original,output,meta=fixture()
        meta["visual_observation"]["verification"]["taxonomy_version"]=TAXONOMY_VERSION
        output["raw_detections"][1]["class_name"]="tv"
        result=current_effective_predictions(original,output,meta)
        self.assertIn("tv",[item["class_name"] for item in result["raw_local_predictions"]])
        self.assertIn("monitor",[item["class_name"] for item in result["local_predictions"]])
        self.assertIn("monitor",[item["class_name"] for item in result["effective_predictions"]])

    def test_old_or_wrong_origin_verification_never_adopts_ai_on_current_pixels(self):
        for field,value in (("sample_id","old-sample"),("sample_id",None),("session_id","other-user"),
                            ("frame_id",10),("source_frame_sha256","0"*64)):
            with self.subTest(field=field,value=value):
                original,output,meta=fixture()
                verification=meta["visual_observation"]["verification"]
                verification["objects"][0]["object_identity"]={"status":"confirmed_candidate",
                    "object_class":"cell phone","source":"ai_result","identity_authority":"ai","ai_adopted":True}
                verification[field]=value
                result=current_effective_predictions(original,output,meta)
                self.assertFalse(result["verification_snapshot_current"])
                self.assertTrue(all(item["source"]=="local" for item in result["effective_predictions"]))
                self.assertNotIn("cell phone",[item["class_name"] for item in result["effective_predictions"]])

    def test_local_name_is_not_invented_from_absent_raw_detections_or_old_ai(self):
        original,output,meta=fixture()
        output["raw_detections"]=[];meta["visual_observation"]["hand_roi"]["rois"]=[]
        track=meta["visual_observation"]["verification"]["objects"][0]
        track["decision"]["factors"]={"raw_local_class":"camera","local_detection_confidence":.99}
        track["last_ai_result"]={"status":"unknown","candidate_class":"cell phone","frame_id":2}
        result=current_effective_predictions(original,output,meta)
        self.assertEqual(result["raw_local_predictions"],[])
        self.assertTrue(all(item["class_name"] is None for item in result["effective_predictions"]))


if __name__=="__main__":unittest.main()
