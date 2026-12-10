"""Real service capture receipts into real synthetic exports, never training."""
from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import camera_learning_batch as batch
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_continuous_learning import ContinuousLearningService
from data_collection.Camera.camera_candidate_training import resolve_training_parent, validate_dataset
from data_collection.Camera.camera_learning_admission import AdmissionStore
from tests import test_camera_learning_batch as fixtures
from tests.test_camera_learning_admission import fixture


class Collector:
    def observe(self,*args):pass
    def record_feedback(self,*args):pass
    def drain_events(self):return []
    def export_manifests(self):return []
    def close(self):return {"quiescent":True}


class ContinuousBatchIntegrationTests(unittest.TestCase):
    setUp=fixtures.LearningBatchTests.setUp

    def service(self):
        args=SimpleNamespace(allow_training_images=True,recording_mode="development",ai_verification="openai",
            allow_cloud_vision=True,execute_adaptive_training=False,learning_baseline_manifest=self.baseline["manifest_path"],
            learning_seed_selections=self.seeds)
        service=ContinuousLearningService(self.root/"service",args,Collector(),start_supervisor=False)
        self.addCleanup(service.close)
        return service

    def admitted(self,number=1,*,session="continuous_session",created=None,captured=None):
        image,source,candidate=fixture()
        image=np.roll(image,number,axis=1).copy()
        minute=number-1
        stamp=captured or f"2026-12-09T12:{minute:02d}:01Z"
        created=created or f"2026-12-09T12:{minute:02d}:20Z"
        source.update(session_id=session,frame_id=number*2,sample_id=f"live_{number}",timestamp_utc=stamp,
            source_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
        candidate["source_identity"]=deepcopy(source)
        candidate["ai_result"]["source_identity"]=deepcopy(source)
        candidate["track"]["source_identity"]=deepcopy(source)
        for index,item in enumerate(candidate["temporal_observations"]):
            item["source_identity"].update(session_id=session,frame_id=number*2-1+index,
                sample_id=f"live_{number}" if index else f"prior_{number}",
                timestamp_utc=stamp if index else f"2026-12-09T12:{minute:02d}:00Z")
            if index:item["source_identity"]=deepcopy(source)
        store=AdmissionStore(self.root/f"objects_{self.counter}",allow_training_images=True);self.counter+=1
        with patch("data_collection.Camera.camera_learning_admission._stamp",return_value=created):
            result=store.admit(image,source,candidate)
        self.assertEqual(result["status"],"ADMITTED",result)
        return result,image,source

    def capture(self,service,cutoff):
        parent=resolve_training_parent(self.baseline["manifest_path"])
        with patch("data_collection.Camera.camera_continuous_learning._stamp",return_value=cutoff):
            return service._capture_record(parent)

    def test_actual_service_receipts_prepare_two_cumulative_batches_without_duplicate_capture_rounds(self):
        service=self.service();first,image,source=self.admitted()
        service.observe(image,source,{})
        record=self.capture(service,"2026-12-09T12:00:30Z")
        before=local_path(self.baseline["model_path"]).read_bytes()
        with patch.object(batch,"execute_training",side_effect=AssertionError("No actual model training")):
            first_result=self.worker.run_boundary(record,[],adaptive_samples=[first["manifest_path"]],execute=False)
            self.assertEqual(first_result["status"],"PREPARED",first_result)
            second,image,source=self.admitted(2);service.observe(image,source,{})
            later=self.capture(service,"2026-12-09T12:01:30Z")
            second_result=self.worker.run_boundary(later,[],adaptive_samples=[first["manifest_path"],second["manifest_path"]],execute=False)
        self.assertNotEqual(record["round_id"],later["round_id"])
        self.assertEqual(record["capture_history"][0]["round_id"],later["capture_history"][0]["round_id"])
        self.assertEqual(second_result["status"],"PREPARED",second_result)
        self.assertEqual(second_result["new_adaptive_samples"],1)
        self.assertEqual(second_result["cumulative_adaptive_samples"],2)
        self.assertFalse(second_result["training_started"])
        state=json.loads((local_path(self.root/"learning")/"batch_state.json").read_bytes())
        self.assertTrue(all(value["capture_attribution"]=="continuous_observed_session" for value in state["adaptive_samples"].values()))
        self.assertEqual({value["capture_round_id"] for value in state["adaptive_samples"].values()},
            {record["capture_history"][0]["round_id"]})
        checked=validate_dataset(local_path(second_result["dataset_directory"])/"dataset.yaml",pilot=True)
        self.assertEqual(checked["split_counts"],{"train":3,"val":1,"test":1})
        self.assertEqual(local_path(self.baseline["model_path"]).read_bytes(),before)

    def test_continuous_jobs_do_not_relax_unknown_future_cutoff_or_heldout_source_guards(self):
        for kind in ("unknown_session","future_capture","late_admission","locked_session","locked_pixels"):
            with self.subTest(kind=kind):
                self.counter+=10
                worker=batch.RoundBatchTrainer(self.seeds,self.baseline["manifest_path"],self.root/f"guard_{kind}",epochs=2)
                service=self.service();admitted,image,source=self.admitted()
                observed=deepcopy(source)
                if kind=="unknown_session":observed["session_id"]="another_observed_session"
                if kind=="future_capture":observed["timestamp_utc"]="2026-12-09T12:00:00Z"
                if kind=="locked_session":worker.locked_sessions.add(source["session_id"])
                if kind=="locked_pixels":worker.locked_pixels.add(source["source_frame_sha256"])
                service.observe(image,observed,{})
                record=self.capture(service,"2026-12-09T12:00:19Z" if kind=="late_admission" else "2026-12-09T12:00:30Z")
                with patch.object(batch,"execute_training",side_effect=AssertionError("No training")):
                    result=worker.run_boundary(record,[],adaptive_samples=[admitted["manifest_path"]],execute=True)
                self.assertEqual(result["status"],"SKIPPED",result)
                self.assertEqual(result["new_adaptive_samples"],0)
                self.assertTrue(result["ignored_adaptive_samples"])

    def test_continuous_receipts_cannot_change_owner_start_or_regress_or_leave_observed_job(self):
        service=self.service();_,image,source=self.admitted();service.observe(image,source,{})
        first=self.capture(service,"2026-12-09T12:00:30Z")
        _,image,source=self.admitted(2);service.observe(image,source,{})
        later=self.capture(service,"2026-12-09T12:01:30Z")
        for kind in ("owner","start","regress","outside","missing","duplicate_owner"):
            with self.subTest(kind=kind):
                changed=deepcopy(later);receipt=changed["capture_history"][0]
                if kind=="owner":receipt["round_id"]+="_replacement"
                elif kind=="start":receipt["timestamp_start_utc"]="2026-12-09T12:00:02Z"
                elif kind=="regress":receipt["timestamp_end_utc"]="2026-12-09T12:00:00Z"
                elif kind=="outside":receipt["timestamp_end_utc"]="2026-12-09T12:02:00Z"
                elif kind=="missing":changed["capture_history"]=[]
                else:
                    duplicate=deepcopy(receipt);duplicate["round_id"]+="_second_capture"
                    changed["capture_history"].append(duplicate)
                with self.assertRaises(ValueError):batch.RoundBatchTrainer._adaptive_capture_history({"rounds":[first]},changed)

    def test_ordinary_overlapping_recorded_rounds_remain_ambiguous(self):
        _,_,source=self.admitted()
        records=[{"round_id":key,"session_ids":[source["session_id"]],
            "timestamp_start_utc":"2026-12-09T12:00:00Z","timestamp_end_utc":"2026-12-09T12:00:10Z"}
            for key in ("real_round_1","real_round_2")]
        history=batch.RoundBatchTrainer._adaptive_capture_history({"rounds":[records[0]]},records[1])
        self.assertIsNone(batch.RoundBatchTrainer._capture_round(source,history))


if __name__=="__main__":unittest.main()
