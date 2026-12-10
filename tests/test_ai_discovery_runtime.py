"""Runtime integration of simulated scene results; no network/device/models."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime
from tests.test_ai_scene_discovery import Frames,ManualExecutor,scene


class SceneEngine:
    def __init__(self):self.result={};self.memory=None
    def process(self,frame,meta,*args):
        return {**deepcopy(self.result),**{key:meta[key] for key in
            ("session_id","frame_id","sample_id","source_frame_sha256","timestamp_utc")},
            "operational_policy":"local_then_ai"}
    def close(self):return []
    def reset(self,reason):pass


class AiDiscoveryRuntimeTests(unittest.TestCase):
    def run_case(self,root,*,mode="development",memory=True):
        args=get_args(["--ai-verification","mock","--verification-operational-policy","local_then_ai",
            "--ai-scene-discovery","--recording-mode",mode]+([] if memory else ["--no-ai-discovery-memory"]))
        engine=SceneEngine();runtime=VerificationRuntime(args,root,engine=engine)
        executor=ManualExecutor();runtime.discovery._executor=executor
        self.addCleanup(runtime.close)
        frames=Frames()
        def invoke(number):
            image,meta=frames.get(number)
            meta.update(frame_width=320,frame_height=240)
            raw={"inference_status":"OK","model_name":"yolo26m.pt","raw_detections":[]}
            before=deepcopy(raw)
            result=runtime.process(image,meta,raw,{},{},None)
            self.assertEqual(raw,before)
            return result,meta
        _,source=invoke(1)
        engine.result=scene(source)
        pending,_=invoke(2)
        executor.complete();engine.result={}
        current,_=invoke(3)
        return runtime,pending,current

    def test_actual_runtime_saves_pseudo_metadata_and_adopts_current_new_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            runtime,pending,current=self.run_case(tmp)
            self.assertEqual(pending["current_predictions"]["effective_detection_count"],0)
            self.assertEqual(current["current_predictions"]["effective_predictions"][0]["class_name"],"speaker")
            self.assertEqual(current["current_predictions"]["local_detection_count"],0)
            self.assertTrue(runtime.discovery_memory.flush(2))
            records=runtime.discovery_memory_store.list_records()
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]["frame_id"],1)
            self.assertEqual(records[0]["verification_status"],"PSEUDO_LABEL")
            self.assertFalse(records[0]["bbox_verified"])
            self.assertIsNone(runtime.engine.memory)
            runtime.close()
            self.assertEqual(list(Path(tmp).rglob("*.png")),[])
            self.assertEqual(list(Path(tmp).rglob("*.pt")),[])
            import csv
            with next(Path(tmp).rglob("camera_verification_v1_*.csv")).open(encoding="utf-8-sig",newline="") as stream:
                rows=list(csv.DictReader(stream))
            self.assertTrue(any(row["event_type"]=="ai_discovery_evidence" for row in rows))
            observation=[json.loads(row["evidence_json"]) for row in rows if row["event_type"]=="observation"][-1]
            self.assertEqual(observation["current_predictions"]["effective_detection_count"],1)

    def test_ephemeral_and_disabled_candidate_sink_never_create_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"ephemeral"
            runtime,_,current=self.run_case(root,mode="ephemeral")
            self.assertIsNone(runtime.discovery_memory)
            self.assertEqual(current["current_predictions"]["effective_detection_count"],1)
            runtime.close();self.assertFalse(root.exists())
            runtime,_,_=self.run_case(Path(tmp)/"development",memory=False)
            runtime.close()
            self.assertEqual(list(Path(tmp).rglob("*.sqlite3")),[])

    def test_discovery_failure_keeps_local_inference_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=get_args(["--ai-verification","mock","--verification-operational-policy","local_then_ai",
                "--ai-scene-discovery","--recording-mode","ephemeral"])
            runtime=VerificationRuntime(args,tmp,engine=SceneEngine())
            image,meta=Frames().get(1)
            raw={"inference_status":"OK","model_name":"yolo26m.pt","raw_detections":[
                {"class_name":"keyboard","confidence":.9,"bbox_xyxy":[2,3,30,20]}]}
            with patch.object(runtime.discovery,"observe",side_effect=RuntimeError("private details")):
                result=runtime.process(image,meta,raw,{},{},None)
            self.assertEqual(result["current_predictions"]["effective_predictions"][0]["class_name"],"keyboard")
            self.assertEqual(result["ai_scene_discovery"]["status"],"ERROR")
            self.assertNotIn("private details",json.dumps(result))
            runtime.close()

    def test_late_shutdown_answer_is_stored_as_source_only_not_applied_to_last_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=get_args(["--ai-verification","mock","--verification-operational-policy","local_then_ai",
                "--ai-scene-discovery"])
            engine=SceneEngine();runtime=VerificationRuntime(args,tmp,engine=engine)
            image,meta=Frames().get(1);meta.update(frame_width=320,frame_height=240)
            before=runtime.process(image,meta,{"inference_status":"OK","raw_detections":[]},{},{},None)
            engine.close=lambda:scene(meta)["events"]
            runtime.close()
            records=runtime.discovery_memory_store.list_records()
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]["frame_id"],1)
            self.assertEqual(records[0]["verification_status"],"PSEUDO_LABEL")
            self.assertEqual(before["current_predictions"]["effective_detection_count"],0)


if __name__=="__main__":unittest.main()
