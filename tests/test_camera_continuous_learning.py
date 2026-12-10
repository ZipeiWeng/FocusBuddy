"""Synthetic service/child-process doubles only; never train or open hardware."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from data_collection.Camera.camera_continuous_learning import ContinuousLearningService,_worker_environment,_launch_worker
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.camera_candidate_training import COCO_NAMES
from tests.test_camera_learning_admission import fixture


class Collector:
    def __init__(self,paths=()):self.paths=list(paths);self.observed=[];self.feedback=[];self.closed=False
    def observe(self,*values):self.observed.append(values)
    def record_feedback(self,value):self.feedback.append(value)
    def drain_events(self):return []
    def export_manifests(self):return list(self.paths)
    def close(self):self.closed=True;return {"quiescent":True}


class Process:
    def __init__(self):self.code=None;self.terminated=False;self.killed=False
    def poll(self):return self.code
    def terminate(self):self.terminated=True;self.code=-15
    def kill(self):self.killed=True;self.code=-9
    def wait(self,timeout=None):return self.code


class ContinuousLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name);self.services=[];self.now=0.
        source=self.root/"original.pt";source.write_bytes(b"SYNTHETIC BASELINE BYTES NOT A REAL MODEL")
        self.baseline=freeze_baseline(source,self.root/"baseline")
        self.frame,self.meta,_=fixture();self.launches=[]
        self.args=SimpleNamespace(allow_training_images=True,logging_mode="development",execute_adaptive_training=True,
            ai_verification="openai",allow_cloud_vision=True,
            learning_baseline_manifest=self.baseline["manifest_path"],learning_seed_selections=[{"synthetic_fixture_only":True}],
            learning_parent_candidate=None,learning_min_samples=3,learning_batch_seconds=60.,learning_epochs=3)
    def tearDown(self):
        for service in self.services:service.close()
        self.temp.cleanup()
    def make(self,**overrides):
        args=deepcopy(self.args)
        for key,value in overrides.items():setattr(args,key,value)
        paths=[]
        for index in range(3):
            path=self.root/f"synthetic_admission_{index}.json";path.write_text(json.dumps({"fixture":index}),encoding="utf-8");paths.append(str(path))
        collector=Collector(paths)
        def launch(spec,directory):
            process=Process();self.launches.append((process,Path(spec),Path(directory)));return process
        service=ContinuousLearningService(self.root/"service",args,collector,clock=lambda:self.now,worker_launcher=launch,start_supervisor=False)
        self.services.append(service);return service,collector
    def start(self,service):
        service.observe(self.frame,self.meta,{"synthetic":True},[]);self.now=60.;service._tick()
        return self.launches[-1]
    def complete(self,service,*,accepted=True,validation=True,complete=True,parent=None):
        process,spec_path,directory=self.start(service);spec=json.loads(spec_path.read_bytes())
        model=directory/"synthetic_candidate.pt";model.write_bytes(b"SYNTHETIC CANDIDATE NOT A REAL MODEL")
        value={"schema_version":"camera_trained_candidate_v1","simulation":False,"training_started":True,"training_completed":complete,
            "baseline_manifest":self.baseline["manifest_path"],"baseline_sha256":self.baseline["sha256"],"baseline_weights_modified":False,
            "parent_model_sha256":parent or self.baseline["sha256"],"candidate_model_path":str(model),
            "candidate_model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),"dataset":{"classes":dict(zip(COCO_NAMES,range(80)))}}
        path=directory/"candidate_manifest.json";path.write_text(json.dumps(value),encoding="utf-8")
        (directory/"result.json").write_text(json.dumps({"status":"ACCEPTED" if accepted else "REJECTED","accepted":accepted,
            "training_started":True,"training_completed":complete,"candidate_manifest":str(path),"validation":{"accepted":validation,"reason":"synthetic only"}}),encoding="utf-8")
        process.code=0
        return path,spec
    def test_observe_only_buffers_and_enqueues_without_manifest_reads_or_process_launch(self):
        service,collector=self.make()
        with patch("data_collection.Camera.camera_continuous_learning._read",side_effect=AssertionError("disk read on observe")),\
                patch("data_collection.Camera.camera_continuous_learning._write",side_effect=AssertionError("disk write on observe")):
            service.observe(self.frame,self.meta,{},[]);service.record_feedback({"synthetic":True})
        self.assertEqual(len(collector.observed),1);self.assertEqual(len(collector.feedback),1)
        self.assertEqual(self.launches,[]);self.assertFalse((self.root/"service").exists())
    def test_training_needs_every_optin_and_configuration_guard(self):
        for override in ({"execute_adaptive_training":False},{"allow_training_images":False},{"logging_mode":"ephemeral"},
                {"recording_mode":"ephemeral"},
                {"learning_baseline_manifest":None},{"learning_seed_selections":None},{"controlled_comparison":True},{"mode":"benchmark"},
                {"ai_verification":"mock"},{"ai_verification":"off"},{"allow_cloud_vision":False}):
            service,_=self.make(**override);service.observe(self.frame,self.meta,{},[]);self.now=100.;service._tick()
            self.assertFalse(service.training_enabled);self.assertEqual(self.launches,[])
    def test_threshold_and_interval_apply_before_launch_and_capture_is_real_source_metadata(self):
        service,collector=self.make();service.observe(self.frame,self.meta,{},[])
        self.now=59.;service._tick();self.assertEqual(self.launches,[])
        collector.paths.pop();self.now=60.;service._tick();self.assertEqual(self.launches,[])
        collector.paths.append(str(self.root/"synthetic_admission_2.json"));service._tick()
        self.assertEqual(len(self.launches),1)
        spec=json.loads(self.launches[0][1].read_bytes());capture=spec["capture_record"]
        self.assertEqual(capture["session_ids"],[self.meta["session_id"]])
        self.assertEqual(capture["timestamp_start_utc"],capture["timestamp_end_utc"])
        self.assertEqual(capture["observed_source_counts"],{self.meta["session_id"]:1})
        self.assertTrue(spec["execute_training"]);self.assertEqual(spec["expected_parent_sha256"],self.baseline["sha256"])
        service._tick();self.assertEqual(len(self.launches),1)
    def test_only_actual_validated_candidate_is_offered_and_parent_waits_for_adoption_ack(self):
        service,_=self.make();path,_=self.complete(service);service._tick()
        candidate=service.take_validated_candidate();self.assertIsNotNone(candidate)
        self.assertEqual(candidate["parent_sha256"],self.baseline["sha256"])
        self.assertIsNone(service._parent);self.assertIsNone(service.take_validated_candidate())
        self.now=200.;service._tick();self.assertEqual(len(self.launches),1)
        self.assertFalse(service.mark_candidate_adopted(str(path)+"wrong"))
        self.assertTrue(service.mark_candidate_adopted(str(path)));self.assertEqual(service._parent,candidate["candidate_manifest"])
        self.assertEqual(Path(self.baseline["model_path"]).read_bytes(),b"SYNTHETIC BASELINE BYTES NOT A REAL MODEL")
    def test_rejected_or_unvalidated_or_incomplete_candidate_is_not_offered(self):
        for options in ({"accepted":False},{"validation":False},{"complete":False},{"parent":"b"*64}):
            with self.subTest(options=options):
                service,_=self.make();path,_=self.complete(service,**options)
                try:service._tick()
                except ValueError:pass
                self.assertIsNone(service.take_validated_candidate());self.assertIsNone(service._parent)
    def test_failed_caller_model_load_keeps_old_parent_and_preserves_candidate(self):
        service,_=self.make();path,_=self.complete(service);service._tick();service.take_validated_candidate()
        original=path.read_bytes();self.assertTrue(service.reject_candidate("synthetic load failure"))
        self.assertIsNone(service._parent);self.assertEqual(path.read_bytes(),original)
    def test_close_terminates_only_owned_child_and_writes_cancellation_metadata(self):
        service,collector=self.make();process,_,directory=self.start(service)
        state=service.close();self.assertTrue(process.terminated);self.assertTrue(state["owned_child_cancelled"]);self.assertTrue(collector.closed)
        receipt=json.loads((directory/"service_cancelled.json").read_bytes())
        self.assertFalse(receipt["candidate_adopted"]);self.assertTrue(receipt["training_completion_not_assumed"])
        self.assertIsNone(service.take_validated_candidate());service._tick();self.assertEqual(len(self.launches),1)
    def test_subprocess_is_hidden_without_shell_and_cloud_secrets_are_removed(self):
        with patch.dict(os.environ,{"OPENAI_API_KEY":"SYNTHETIC_SECRET","GEMINI_API_KEY":"SYNTHETIC_SECRET","HF_TOKEN":"SYNTHETIC_SECRET"}):
            env=_worker_environment();self.assertNotIn("OPENAI_API_KEY",env);self.assertNotIn("HF_TOKEN",env)
            self.assertEqual(env["HF_HUB_OFFLINE"],"1")
        directory=self.root/"launcher";directory.mkdir();spec=directory/"job.json";spec.write_text("{}")
        with patch("data_collection.Camera.camera_continuous_learning.subprocess.Popen",return_value=Mock()) as start:
            _launch_worker(spec,directory)
        self.assertFalse(start.call_args.kwargs["shell"])
        self.assertIn("--worker",start.call_args.args[0])
        self.assertNotIn("OPENAI_API_KEY",start.call_args.kwargs["env"])
    def test_failed_child_launch_is_recorded_and_does_not_retry_every_frame(self):
        service,_=self.make();service._launcher=Mock(side_effect=OSError("synthetic launch failure"))
        service.observe(self.frame,self.meta,{},[]);self.now=60.;service._tick();service._tick()
        self.assertEqual(service._launcher.call_count,1)
        receipts=list((self.root/"service"/"jobs").glob("*/service_launch_failed.json"))
        self.assertEqual(len(receipts),1);self.assertFalse(json.loads(receipts[0].read_bytes())["training_started"])
    def test_crashed_child_without_valid_result_cannot_become_an_adoptable_model(self):
        service,_=self.make();process,_,directory=self.start(service)
        (directory/"result.json").write_bytes(b"not valid json");process.code=1;service._tick()
        self.assertIsNone(service.take_validated_candidate());self.assertIsNone(service._child)
        self.assertTrue(any(v.get("reason")=="invalid_or_unreadable_child_result" for v in service.drain_events()))
    def test_actual_current_model_must_match_parent_before_any_child_launch(self):
        other=self.root/"other_model.pt";other.write_bytes(b"SYNTHETIC OTHER MODEL")
        service,_=self.make(model=str(other));service.observe(self.frame,self.meta,{},[]);self.now=60.;service._tick()
        self.assertEqual(self.launches,[])
        self.assertTrue(any(v["event_type"]=="continuous_learning_parent_mismatch" for v in service.drain_events()))
    def test_default_collector_receives_private_user_scope_and_adoption_receipt_survives_close(self):
        args=deepcopy(self.args);args.verification_user="Alice";args.execute_adaptive_training=False
        with patch("data_collection.Camera.camera_live_learning.LiveLearningCollector",return_value=Collector()) as factory:
            service=ContinuousLearningService(self.root/"alice",args,start_supervisor=False);self.services.append(service)
        self.assertEqual(factory.call_args.kwargs["user_id"],"Alice")
        service,_=self.make();path,_=self.complete(service);service._tick();service.take_validated_candidate()
        self.assertTrue(service.mark_candidate_adopted(path));service.close()
        receipts=list((self.root/"service"/"adoptions").glob("*.json"))
        self.assertEqual(len(receipts),1)
        self.assertEqual(json.loads(receipts[0].read_bytes())["event_type"],"caller_confirmed_candidate_adopted")


if __name__=="__main__":unittest.main()
