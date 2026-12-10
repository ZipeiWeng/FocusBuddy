"""Private Local/User-only admissions; synthetic pixels and workers, no devices/API/training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera.camera_adaptive_training_export import _read_admissions, export_adaptive_dataset
from data_collection.Camera.camera_continuous_learning import ContinuousLearningService, run_worker, _validate_learning_lineage
from data_collection.Camera.camera_learning_admission import AdmissionStore, validate_learning_source
from data_collection.Camera.camera_live_learning import LiveLearningCollector
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.camera_candidate_training import validate_dataset
from tests.test_camera_continuous_learning import Process
from tests.test_camera_learning_admission import fixture as ai_fixture
from tests.test_local_question_learning import fixture, candidate_fixture, BOX, TRACK, GENERATION
from tests.test_camera_reviewed_training_export import selections, BASE


LOCAL={"backend":"local","real_cloud_enabled":False,"is_mock":False}


def wait_idle(collector):
    deadline=time.monotonic()+3;pause=threading.Event()
    while collector.pending_status()["worker_jobs"]and time.monotonic()<deadline:pause.wait(.003)
    if collector.pending_status()["worker_jobs"]:raise AssertionError("Synthetic collector did not finish")


def answer(source,target):
    return {"applied":True,"status":"corrected","object_class":"camera","question_id":"accepted-question",
        "evidence_source":"local_detection","source_identity":{**target["origin_source"],"bbox_xyxy":deepcopy(BOX)},
        "current_target_presentation":{"presentation_kind":"live_current_target","current_identity":source,
            "target_id":TRACK,"target_generation":GENERATION,"bbox_xyxy":deepcopy(BOX)}}


class UserOnlySourceTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name);self.collectors=[];self.services=[]
        self.now=0.;self.launches=[]
    def tearDown(self):
        for service in self.services:service.close()
        for collector in self.collectors:collector.close()
        self.temp.cleanup()
    def store(self,name="queue",policy="user_only",**options):
        return AdmissionStore(self.root/name,source_policy=policy,allow_training_images=True,**options)
    def admit(self,store=None):
        pixels,source,candidate,confirmation=candidate_fixture()
        result=(store or self.store()).admit(pixels,source,candidate,confirmation)
        self.assertEqual(result["status"],"ADMITTED",result)
        return result
    def collector(self,**options):
        collector=LiveLearningCollector(self.root/("collector_"+str(len(self.collectors))),source_policy="user_only",
            allow_training_images=True,**options)
        self.collectors.append(collector);return collector
    def observe(self,collector,number,*,backend=None,change=None):
        pixels,source,target,raw=fixture(number)
        if change:change(target)
        collector.observe(pixels,source,{**(backend or LOCAL),"question_targets":[target]},[raw]);wait_idle(collector)
        return source,target
    def service(self,**options):
        args=SimpleNamespace(ai_verification="local",allow_cloud_vision=False,allow_training_images=True,
            logging_mode="development",execute_adaptive_training=False,learning_min_samples=1,
            learning_batch_seconds=1.,learning_epochs=1)
        for key,value in options.items():setattr(args,key,value)
        def launch(path,directory):
            self.launches.append((path,directory));return Process()
        service=ContinuousLearningService(self.root/("service_"+str(len(self.services))),args,
            clock=lambda:self.now,worker_launcher=launch,start_supervisor=False)
        self.services.append(service);return service

    def test_local_service_enables_only_real_user_learning_and_preserves_all_optins(self):
        local=self.service();self.assertTrue(local.collection_enabled);self.assertFalse(local.training_enabled)
        self.assertEqual(local.source_policy,"user_only");self.assertEqual(len(local.collection_scope),64)
        self.assertEqual(local.collector.store.source_policy,"user_only")
        for options in ({"allow_training_images":False},{"logging_mode":"ephemeral"},{"recording_mode":"ephemeral"},
                {"allow_cloud_vision":True},{"ai_verification":"mock"},{"ai_verification":"off"}):
            service=self.service(**options);self.assertFalse(service.collection_enabled);self.assertFalse(service.training_enabled)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_source_scope_is_stable_private_policy_specific_and_not_user_id_only(self):
        first=self.store("B");again=self.store("B");other=self.store("C");mixed=self.store("B",policy="ai_and_user")
        self.assertEqual(first.collection_scope,again.collection_scope)
        self.assertEqual(len({first.collection_scope,other.collection_scope,mixed.collection_scope}),3)
        with self.assertRaises(ValueError):self.store("B",collection_scope=other.collection_scope)
        with self.assertRaises(ValueError):self.store("B",policy="anything")

    def test_admitted_user_sample_is_not_ground_truth_and_has_exact_branch_provenance(self):
        store=self.store();result=self.admit(store)
        self.assertEqual(result["learning_source_policy"],"user_only");self.assertEqual(result["collection_scope"],store.collection_scope)
        records,_=_read_admissions([result["manifest_path"]],source_policy="user_only",collection_scope=store.collection_scope)
        self.assertEqual(records[0][0]["label_source"],"User");self.assertIsNone(records[0][0]["ai_evidence"])
        self.assertFalse(records[0][0]["bbox_verified"]);self.assertFalse(records[0][0]["is_ground_truth"])
        self.assertFalse(records[0][0]["training_started"])

    def test_user_only_rejects_ai_and_ai_user_confirmation_even_if_eligible_for_mixed(self):
        pixels,source,candidate=ai_fixture();mixed=self.store("mixed",policy="ai_and_user")
        ai=mixed.admit(pixels,source,candidate);self.assertEqual(ai["status"],"ADMITTED",ai)
        self.assertEqual(self.store().admit(pixels,source,candidate)["status"],"REJECTED")
        for field,value in (("last_ai_result",{"object_class":"camera"}),("ai_evidence",{"model":"synthetic"}),
                ("is_mock",True),("simulation",True)):
            pixels,source,local,confirmation=candidate_fixture();local[field]=value
            self.assertEqual(self.store().admit(pixels,source,local,confirmation)["status"],"REJECTED")
        self.assertFalse((self.root/"queue").exists())

    def test_mock_flags_are_rejected_in_mixed_route_as_well_as_user_only(self):
        pixels,source,candidate=ai_fixture();store=self.store("mixed",policy="ai_and_user")
        for target in("source","candidate","ai_result","track"):
            current_source,current=deepcopy(source),deepcopy(candidate)
            payload=current_source if target=="source"else current if target=="candidate"else current[target]
            payload["is_mock"]=True
            self.assertEqual(store.admit(pixels,current_source,current)["status"],"REJECTED")
        self.assertFalse(store.root.exists())

    def test_legacy_or_foreign_branch_cannot_be_relabelled_as_user_only_at_export(self):
        source=self.store("C",policy="ai_and_user");result=self.admit(source)
        path=Path(result["manifest_path"]);before=path.read_bytes()
        for policy,scope in (("user_only",self.store("B").collection_scope),("ai_and_user",self.store("other",policy="ai_and_user").collection_scope)):
            with self.assertRaises(ValueError):_read_admissions([str(path)],source_policy=policy,collection_scope=scope)
        legacy=deepcopy(result);legacy.pop("learning_source_policy");legacy.pop("collection_scope")
        validate_learning_source(legacy,source_policy="ai_and_user",collection_scope=source.collection_scope)
        with self.assertRaises(ValueError):validate_learning_source(legacy,source_policy="user_only")
        self.assertEqual(path.read_bytes(),before)

    def test_copying_foreign_queue_does_not_change_scope_or_admit_it_in_local_branch(self):
        source=self.store("C");result=self.admit(source);destination=self.store("B")
        destination.root.mkdir(parents=True)
        shutil.copytree(Path(result["manifest_path"]).parent,destination.root/"foreign")
        self.assertEqual(destination.list_samples(),[])
        collector=self.collector()
        with patch.object(collector.store,"list_samples",return_value=[result]):
            with self.assertRaises(ValueError):collector.export_manifests()

    def test_user_only_crop_exports_with_unchanged_human_seeds_and_valid_training_schema(self):
        store=self.store();admitted=self.admit(store);seeds=selections(self.root)
        before={path:path.read_bytes()for path in self.root.rglob("*")if path.is_file()}
        result=export_adaptive_dataset(seeds,BASE,[admitted["manifest_path"]],self.root/"exports",consent=True)
        dataset=validate_dataset(result["dataset_yaml"],pilot=True)
        self.assertEqual(dataset["split_counts"],{"train":2,"val":1,"test":1})
        manifest=json.loads(Path(result["manifest"]).read_bytes())
        crops=[sample for sample in manifest["samples"]if sample.get("supervision_scope")=="exact_object_crop"]
        self.assertEqual(len(crops),1);self.assertEqual(crops[0]["learning_source_policy"],"user_only")
        self.assertEqual(crops[0]["collection_scope"],store.collection_scope)
        self.assertIsNone(crops[0]["admission_evidence"]["ai_evidence"])
        parent=self.root/"synthetic_candidate.json";parent.write_text(json.dumps({"dataset":dataset}),encoding="utf-8")
        _validate_learning_lineage(parent,self.root/"batch","user_only",store.collection_scope)
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)
        self.assertFalse(result["training_started"])

    def test_live_local_user_answer_saves_source_despite_target_suppression_without_ai(self):
        collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
        self.assertEqual(collector.store.list_samples(),[])
        collector.record_feedback(answer(source,target))
        pixels,later,_,_=fixture(4);collector.observe(pixels,later,{**LOCAL,"question_targets":[]},[]);wait_idle(collector)
        samples=collector.store.list_samples();self.assertEqual(len(samples),1,collector.drain_events())
        self.assertEqual(samples[0]["source_identity"],source);self.assertEqual(samples[0]["class_name"],"camera")
        self.assertEqual(samples[0]["learning_source_policy"],"user_only")
        self.assertEqual(len(collector.export_manifests()),1)

    def test_live_ai_discovery_fields_and_mock_backend_cannot_supply_local_training(self):
        for backend in ({"backend":"mock","real_cloud_enabled":False,"is_mock":True},
                {"backend":"openai","real_cloud_enabled":True,"is_mock":False},
                {"backend":"local","real_cloud_enabled":False}):
            collector=self.collector();self.observe(collector,2)
            source,target=self.observe(collector,3,backend=backend);collector.record_feedback(answer(source,target));wait_idle(collector)
            self.assertEqual(collector.store.list_samples(),[]);self.assertEqual(collector._local_pending,{})
        collector=self.collector()
        for number in (2,3):
            pixels,source,target,raw=fixture(number)
            collector.observe(pixels,source,{**LOCAL,"ai_scene_discovery":{"contract":"ai_scene_discovery_v1",
                "objects":[target],"question_targets":[target]}},[raw])
        self.assertEqual(collector._local_pending,{})

    def test_live_missing_user_source_or_ai_spoof_never_enters_queue(self):
        for field,value in (("evidence_source","AI"),("is_mock",True),("ai_result",{"status":"confirmed_candidate"})):
            collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
            feedback=answer(source,target);feedback[field]=value;collector.record_feedback(feedback);wait_idle(collector)
            self.assertEqual(collector.store.list_samples(),[])
        for field,value in (("ai_evidence",{"model":"synthetic"}),("last_ai_result",{"object_class":"camera"})):
            collector=self.collector();self.observe(collector,2,change=lambda target:target.update({field:value}))
            source,target=self.observe(collector,3,change=lambda target:target.update({field:value}))
            collector.record_feedback(answer(source,target));wait_idle(collector)
            self.assertEqual(collector.store.list_samples(),[])

    def test_service_local_real_collection_and_fake_worker_schedule_keep_scope(self):
        weights=self.root/"synthetic.pt";weights.write_bytes(b"SYNTHETIC NOT A TRAINABLE MODEL")
        baseline=freeze_baseline(weights,self.root/"V0")
        service=self.service(execute_adaptive_training=True,learning_baseline_manifest=baseline["manifest_path"],
            learning_seed_selections=[{"synthetic_fixture_only":True}])
        self.assertTrue(service.training_enabled)
        for number in (2,3):
            pixels,source,target,raw=fixture(number)
            service.observe(pixels,source,{**LOCAL,"question_targets":[target]},[raw])
        service.record_feedback(answer(source,target));wait_idle(service.collector)
        self.now=1.;service._tick();self.assertEqual(len(self.launches),1)
        job=json.loads(Path(self.launches[0][0]).read_bytes())
        self.assertEqual(job["learning_source_policy"],"user_only");self.assertEqual(job["collection_scope"],service.collection_scope)
        self.assertFalse(job["api_calls_allowed"]);self.assertEqual(len(job["admission_manifests"]),1)
        self.assertEqual(Path(baseline["model_path"]).read_bytes(),b"SYNTHETIC NOT A TRAINABLE MODEL")

    def test_service_rejects_mock_frames_before_capture_and_foreign_exports_before_launch(self):
        service=self.service();pixels,source,target,raw=fixture(2)
        service.observe(pixels,source,{"backend":"mock","real_cloud_enabled":False,"is_mock":True},[raw])
        self.assertEqual(service._sessions,{})
        foreign=self.admit(self.store("foreign",policy="ai_and_user"))
        service.training_enabled=True;self.now=1.
        with patch.object(service.collector,"export_manifests",return_value=[foreign["manifest_path"]]):service._tick()
        self.assertEqual(self.launches,[])
        self.assertTrue(any(v.get("reason")=="training_samples_outside_learning_branch"for v in service.drain_events()))

    def test_source_scoped_worker_checks_manifest_before_any_trainer_or_network(self):
        foreign=self.admit(self.store("foreign",policy="ai_and_user"));directory=self.root/"job";directory.mkdir()
        spec={"schema_version":"continuous_learning_service_v1","execute_training":True,
            "learning_source_policy":"user_only","collection_scope":self.store().collection_scope,
            "admission_manifests":[foreign["manifest_path"]],"batch_root":str(self.root/"batch")}
        path=directory/"job.json";path.write_text(json.dumps(spec),encoding="utf-8")
        with patch("data_collection.Camera.camera_learning_batch.RoundBatchTrainer",side_effect=AssertionError("No training"))as trainer:
            self.assertEqual(run_worker(path),1);trainer.assert_not_called()
        result=json.loads((directory/"result.json").read_bytes());self.assertFalse(result["accepted"])
        self.assertFalse(result["training_started"]);self.assertEqual(result["error_type"],"ValueError")

    def test_lineage_rejects_inherited_ai_samples_and_old_batch_sources(self):
        store=self.store("B");mixed=self.admit(self.store("C",policy="ai_and_user"))
        dataset=self.root/"dataset";dataset.mkdir();manifest=dataset/"manifest.json"
        manifest.write_text(json.dumps({"samples":[{"admission_evidence":mixed}]}),encoding="utf-8")
        parent=self.root/"candidate.json"
        parent.write_text(json.dumps({"dataset":{"dataset_root":str(dataset),
            "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}}),encoding="utf-8")
        with self.assertRaises(ValueError):_validate_learning_lineage(parent,self.root/"batch","user_only",store.collection_scope)
        manifest.write_text(json.dumps({"samples":[{"label_source":"User","verification_status":"HUMAN_VERIFIED",
            "bbox_verified":True,"annotation_complete":True}]}),encoding="utf-8")
        parent.write_text(json.dumps({"dataset":{"dataset_root":str(dataset),
            "manifest_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}}),encoding="utf-8")
        _validate_learning_lineage(parent,self.root/"batch","user_only",store.collection_scope)
        batch=self.root/"batch";batch.mkdir()
        (batch/"batch_state.json").write_text(json.dumps({"adaptive_samples":{"foreign":{"manifest_path":mixed["manifest_path"]}}}),encoding="utf-8")
        with self.assertRaises(ValueError):_validate_learning_lineage(parent,batch,"user_only",store.collection_scope)


if __name__=="__main__":unittest.main()
