"""Real runtime method wiring with synthetic images; no voice/device/API calls."""
from collections import deque
from contextlib import redirect_stderr
from copy import deepcopy
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from data_collection.Camera.camera_continuous_learning import ContinuousLearningService
from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_runtime import VerificationRuntime
from scripts.start_camera_live import configured_args
from tests.test_camera_learning_admission import fixture


class FeedbackCollector:
    def __init__(self):self.answers=[];self.closed=False
    def record_feedback(self,value):self.answers.append(deepcopy(value))
    def drain_events(self):return []
    def close(self):self.closed=True;return {"quiescent":True}


class NaturalVoiceRuntimeWiringTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.frame,self.meta,_=fixture();self.services=[]
    def tearDown(self):
        for service in self.services:service.close()
        self.temp.cleanup()
    def runtime(self,answers=()):
        # __new__ only avoids constructing a real recognizer. The method under
        # test is the production VerificationRuntime.present_feedback itself.
        runtime=VerificationRuntime.__new__(VerificationRuntime)
        runtime.args=SimpleNamespace();runtime._closed=False;runtime.last_meta=deepcopy(self.meta)
        runtime._user_feedback_events=deque(maxlen=64)
        runtime.voice_feedback=SimpleNamespace(present=Mock(),poll=Mock(return_value=list(answers)),
                                               close=Mock(),diagnostics=Mock(return_value={}))
        runtime.discovery_memory=SimpleNamespace(stats=lambda:{"recent_record_ids":["record"],"recent_record_refs":[{"record_id":"record"}]},
            close=lambda **kwargs:{"admitted":0,"rejected_metadata":0})
        runtime.discovery=None;runtime.discovery_memory_store=None;runtime.memory=None
        runtime.local_question_memory=None;runtime.local_question_fallback=None
        runtime.verified_feedback=SimpleNamespace(submit=Mock(),close=Mock())
        runtime.engine=SimpleNamespace(close=lambda:[]);runtime.logger=SimpleNamespace(write=Mock())
        collector=FeedbackCollector()
        args=SimpleNamespace(allow_training_images=True,ai_verification="openai",allow_cloud_vision=True,
            recording_mode="development",execute_adaptive_training=False)
        service=ContinuousLearningService(self.root/"learning",args,collector,start_supervisor=False)
        self.services.append(service);runtime.continuous_learning=service
        return runtime,collector
    def packets(self):
        current_meta={**self.meta,"visual_observation":{"sample_id":self.meta["sample_id"],"verification":{
            "ai_scene_discovery":{"question_targets":[{"track_id":"target","generation":"uuid-generation","bbox_xyxy":[10,12,40,44]}]},
            "question_interaction":{"eligible":True}}}}
        current={"original":self.frame,"meta":current_meta,"outputs":{"single":{"inference_status":"OK", "raw_detections":[{"class_name":"speaker","bbox_xyxy":[10,12,40,44]}]}}}
        source={"original":np.zeros_like(self.frame),"meta":{**self.meta,"frame_id":1,"sample_id":"earlier-source"},
            "outputs":{"single":{"inference_status":"OK","raw_detections":[{"class_name":"bottle"}]}}}
        return source,current
    def test_real_runtime_forwards_current_pixels_identity_and_display_ack_to_same_voice(self):
        runtime,collector=self.runtime();source,current=self.packets()
        before=deepcopy(current["meta"])
        runtime.present_feedback(source,Mock(),current_packet=current,current_frame_displayed=True)
        call=runtime.voice_feedback.present.call_args
        self.assertIs(call.args[0],source["original"])
        self.assertIs(call.kwargs["current_image"],self.frame)
        self.assertTrue(call.kwargs["current_frame_displayed"])
        self.assertEqual(call.kwargs["current_meta"]["sample_id"],self.meta["sample_id"])
        self.assertEqual(call.kwargs["current_meta"]["source_frame_sha256"],self.meta["source_frame_sha256"])
        self.assertEqual(call.kwargs["question_targets"][0]["generation"],"uuid-generation")
        self.assertEqual(call.kwargs["source_detections"],[{"class_name":"bottle"}])
        self.assertEqual(call.kwargs["current_detections"][0]["class_name"],"speaker")
        self.assertEqual(current["meta"],before);self.assertEqual(collector.answers,[])
        runtime.present_feedback(source,Mock(),current_packet=current,current_frame_displayed=False)
        self.assertFalse(runtime.voice_feedback.present.call_args.kwargs["current_frame_displayed"])
        self.assertFalse((self.root/"learning").exists())
    def test_actual_polled_class_feedback_reaches_same_continuous_collector_without_becoming_whole_gt(self):
        answer={"applied":True,"status":"corrected","record_id":"record","object_class":"speaker","question_id":"question",
            "current_target_presentation":{"presentation_kind":"live_current_target","target_id":"target",
                "target_generation":"uuid-generation","current_identity":self.meta},"bbox_verified":False}
        runtime,collector=self.runtime([answer]);source,current=self.packets()
        runtime.present_feedback(source,Mock(),current_packet=current,current_frame_displayed=True)
        self.assertEqual(collector.answers,[answer]);self.assertIs(runtime.continuous_learning.collector,collector)
        runtime.verified_feedback.submit.assert_called_once_with("record")
        self.assertEqual(runtime.drain_user_feedback(),[answer])
        logged=runtime.logger.write.call_args.args[0]
        self.assertEqual(logged["event_type"],"user_class_feedback");self.assertFalse(logged["bbox_verified"])
        self.assertNotIn("full_image_complete",logged);self.assertNotIn("training_started",logged)
        self.assertFalse((self.root/"learning").exists())
    def test_failed_presentation_cannot_poll_or_manufacture_an_answer(self):
        runtime,collector=self.runtime([{"applied":True,"status":"confirmed"}]);source,current=self.packets()
        runtime.voice_feedback.present.side_effect=RuntimeError("synthetic unavailable preview")
        result=runtime.present_feedback(source,Mock(),current_packet=current,current_frame_displayed=False)
        self.assertEqual(result["status"],"unavailable");runtime.voice_feedback.poll.assert_not_called()
        self.assertEqual(collector.answers,[]);self.assertEqual(runtime.drain_user_feedback(),[])
    def test_default_cli_is_english_and_voice_training_need_separate_optins(self):
        args=get_args([])
        self.assertEqual(args.voice_language,"en-US");self.assertFalse(args.local_voice_feedback)
        self.assertFalse(args.allow_training_images);self.assertFalse(args.execute_adaptive_training)
        chinese=get_args(configured_args("mock")+["--local-voice-feedback","--voice-language","zh-CN"])
        self.assertTrue(chinese.local_voice_feedback);self.assertEqual(chinese.voice_language,"zh-CN")
        for extra in (["--execute-adaptive-training"],
                ["--execute-adaptive-training","--allow-training-images","--learning-baseline-manifest","synthetic.json","--learning-seed-selections","seed.json"],
                ["--local-voice-feedback","--recording-mode","ephemeral"]):
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):get_args(configured_args("mock")+extra)
    def test_real_runtime_ephemeral_does_not_construct_continuous_training_or_write_files(self):
        args=get_args(configured_args("mock")+["--recording-mode","ephemeral","--allow-training-images","--verification-dir",str(self.root/"verification")])
        runtime=VerificationRuntime(args,self.root,engine=SimpleNamespace(close=lambda:[]))
        self.assertIsNone(runtime.continuous_learning);self.assertIsNone(runtime.voice_feedback)
        runtime.close();self.assertEqual(list(self.root.rglob("*")),[])
    def test_existing_direct_script_import_mode_can_reach_new_learning_bridge(self):
        import data_collection.Camera.verification_runtime as module
        args=get_args(['--allow-training-images','--verification-dir',str(self.root/'direct')])
        with patch.object(module,'__package__',''):
            runtime=VerificationRuntime(args,self.root,engine=SimpleNamespace(close=lambda:[]))
            self.assertIsNotNone(runtime.continuous_learning)
            self.assertFalse(runtime.continuous_learning.collection_enabled)
            self.assertFalse(runtime.continuous_learning.training_enabled)
            runtime.close()
        self.assertEqual(list(self.root.rglob('*')),[])
    def test_shutdown_cancels_owned_training_before_waiting_for_engine_or_voice(self):
        runtime,_=self.runtime();order=[]
        service=SimpleNamespace(close=Mock(side_effect=lambda:order.append("training")))
        runtime.continuous_learning=service
        runtime.voice_feedback.close=Mock(side_effect=lambda:order.append("voice"))
        runtime.engine.close=lambda:(order.append("engine") or [])
        runtime.close()
        self.assertLess(order.index("training"),order.index("voice"))
        self.assertLess(order.index("training"),order.index("engine"))
        self.assertEqual(order[0],"training")


if __name__=="__main__":unittest.main()
