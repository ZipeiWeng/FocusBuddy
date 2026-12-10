"""Actual per-frame chosen predictions survive the runtime/log boundary.

Snapshots and pixels are synthetic; no camera, cloud, key, sleep or model.
Engine transition and overlay selection have their own independent tests.
"""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime
from scripts.start_camera_live import configured_args


class SnapshotEngine:
    def __init__(self): self.calls=0
    def process(self, frame, meta, *args):
        self.calls+=1
        ai=self.calls==2
        identity={"status":"confirmed_candidate","object_class":"cell phone" if ai else "remote",
            "source":"ai_track_cache" if ai else "local_fallback","ai_adopted":ai,
            "identity_authority":"ai" if ai else "local","confidence":None if ai else .6,
            "provisional":not ai,"generation":"generation-two" if self.calls==3 else "generation-one",
            "label_verification":"PSEUDO_LABEL" if ai else "UNVERIFIED_LOCAL","is_ground_truth":False}
        item={"track_id":"track-one","generation":identity["generation"],"session_id":meta["session_id"],
            "scope":"object","bbox_xyxy":[20,20,45,55],"object_identity":identity,
            "verification_identity":{"status":"unknown","object_class":None},
            "cache_used":ai,"cache_frame_id":1 if ai else None,
            "decision":{"action":"reuse" if ai else "pending","request_id":"request-one",
                "factors":{"local_class":"remote","raw_local_class":"remote","local_detection_confidence":.6}},
            "last_ai_result":{"status":"confirmed_candidate","object_class":"cell phone","frame_id":1} if ai else None}
        return {**{k:meta[k] for k in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},
            "status":"enabled","operational_policy":"local_then_ai","objects":[item],"events":[],
            "active_requests":[] if ai else [{"request_id":"request-one"}],"stats":{}}
    def close(self): return []
    def reset(self, reason): pass


class OperationalRuntimeTests(unittest.TestCase):
    def invoke(self, runtime, number):
        frame=np.full((80,100,3),number*35,np.uint8)
        meta={"session_id":"synthetic-session","frame_id":number,"sample_id":f"sample-{number}",
            "timestamp_utc":f"2099-01-01T00:00:0{number}Z",
            "source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest()}
        yolo={"model_name":"yolo26m.pt","inference_status":"OK","raw_detections":[
            {"class_name":"remote","confidence":.6,"bbox_xyxy":[20,20,45,55]}]}
        before=deepcopy(yolo)
        result=runtime.process(frame,meta,yolo,{"status":"NOT_RUN"},{"status":"NOT_RUN"},None)
        self.assertEqual(yolo,before)
        self.assertNotIn("operational_output_error",result)
        return result

    def test_development_records_all_frames_not_only_ai_returns(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=get_args(configured_args("mock")+["--verification-dir",str(Path(tmp)/"verification")])
            runtime=VerificationRuntime(args,tmp,engine=SnapshotEngine())
            results=[self.invoke(runtime,n) for n in (1,2,3)]
            runtime.close()
            csv_path=next(Path(tmp).rglob("camera_verification_v1_*.csv"))
            with csv_path.open(encoding="utf-8-sig",newline="") as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),3)
            adopted=[]
            for row,result in zip(rows,results):
                value=json.loads(row["evidence_json"])["current_predictions"]
                self.assertEqual(value,result["current_predictions"])
                self.assertEqual(str(value["frame_id"]),row["frame_id"])
                self.assertEqual(value["session_id"],row["session_id"])
                self.assertEqual(value["sample_id"],row["sample_id"])
                self.assertEqual(value["local_predictions"][0]["class_name"],"remote control")
                adopted.append(value["effective_predictions"][0]["class_name"])
            self.assertEqual(adopted,["remote control","cell phone","remote control"])
            self.assertFalse(list(Path(tmp).rglob("*.png")))
            self.assertFalse(list(Path(tmp).rglob("*.avi")))

    def test_ephemeral_produces_current_state_without_writing_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=get_args(configured_args("mock")+["--recording-mode","ephemeral","--verification-dir",str(Path(tmp)/"verification")])
            runtime=VerificationRuntime(args,tmp,engine=SnapshotEngine())
            result=self.invoke(runtime,1)
            runtime.close()
            self.assertEqual(result["current_predictions"]["effective_predictions"][0]["class_name"],"remote control")
            self.assertEqual(list(Path(tmp).rglob("*")),[])

    def test_legacy_policy_does_not_reinterpret_old_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=get_args(["--ai-verification","mock","--recording-mode","ephemeral"])
            runtime=VerificationRuntime(args,tmp,engine=SnapshotEngine())
            result=runtime.process(np.ones((80,100,3),np.uint8),
                {"session_id":"legacy","frame_id":1,"sample_id":"legacy-1", "timestamp_utc":"2099-01-01T00:00:01Z",
                 "source_frame_sha256":"a"*64}, {"raw_detections":[]},{},{},None)
            runtime.close()
            self.assertNotIn("current_predictions",result)


if __name__ == "__main__": unittest.main()
