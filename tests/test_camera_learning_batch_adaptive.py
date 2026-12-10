"""Admitted synthetic object crops in cumulative batches, never real training."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

from data_collection.Camera import camera_learning_batch as batch
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_learning_admission import AdmissionStore,candidate_token
from data_collection.Camera.camera_candidate_training import validate_dataset
from tests.test_camera_learning_admission import fixture
from tests import test_camera_learning_batch as human_fixtures


class AdaptiveLearningBatchTests(unittest.TestCase):
    setUp=human_fixtures.LearningBatchTests.setUp
    frame=human_fixtures.LearningBatchTests.frame
    old_record=human_fixtures.LearningBatchTests.record
    fake_train=staticmethod(human_fixtures.LearningBatchTests.fake_train)

    def record(self,number=1,*,enhanced=None,sessions=None):
        minute=number-1
        return {"round_id":f"adaptive_round_{number}","enhanced_sha256":enhanced or self.baseline["sha256"],
            "timestamp_start_utc":f"2026-12-09T12:{minute:02d}:00Z",
            "timestamp_end_utc":f"2026-12-09T12:{minute:02d}:10Z",
            "finished_at_utc":f"2026-12-09T12:{minute:02d}:11Z",
            "review_cutoff_utc":f"2026-12-09T12:{minute:02d}:30Z",
            "session_ids":sessions or [f"s{number}"],"eligible_capture_session_ids":[f"s{i}" for i in range(1,number+1)]}

    def admission(self,*,session="s1",scene="scene",box=None,name="speaker",created="2026-12-09T12:00:20Z",
                  captured="2026-12-09T12:00:01Z",older="2026-12-09T12:00:00Z",user=False,store=None):
        image,source,candidate=fixture();source.update(session_id=session,timestamp_utc=captured)
        candidate["source_identity"]=deepcopy(source);candidate["ai_result"].update(source_identity=deepcopy(source),object_class=name)
        candidate["scene_id"]=scene;candidate["track"].update(source_identity=deepcopy(source),scene_id=scene)
        if box is not None:candidate["bbox_xyxy"]=box
        for index,row in enumerate(candidate["temporal_observations"]):
            row.update(scene_id=scene,bbox_xyxy=candidate["bbox_xyxy"],class_name=name)
            row["source_identity"].update(session_id=session,timestamp_utc=older if index==0 else captured)
            if index==1:row["source_identity"]=deepcopy(source)
        confirmation=None
        if user:
            confirmation={"label_source":"User","scope":"object_class_only","explicit":True,"status":"corrected",
                "class_name":name,"confirmation_id":"synthetic_answer","track_id":candidate["track_id"],
                "source_identity":source,"candidate_token":candidate_token(source,candidate),"target_id":candidate["target_id"],
                "generation":candidate["generation"],"presentation_acknowledged":True}
        self.counter+=1;store=store or AdmissionStore(self.root/f"adaptive_queue_{self.counter}",allow_training_images=True)
        with patch("data_collection.Camera.camera_learning_admission._stamp",return_value=created):
            value=store.admit(image,source,candidate,confirmation)
        self.assertEqual(value["status"],"ADMITTED",value)
        return value,store

    def state(self):return json.loads((local_path(self.root/"learning")/"batch_state.json").read_text(encoding="utf-8"))

    def test_pseudo_only_new_sample_prepares_mixed_train_without_claiming_human_ground_truth(self):
        admission,_=self.admission();manifest=local_path(admission["manifest_path"]);before=manifest.read_bytes()
        with patch.object(batch,"execute_training",side_effect=AssertionError("Real training forbidden")):
            result=self.worker.run_boundary(self.record(),[],adaptive_samples=[admission["manifest_path"]],execute=False)
        self.assertEqual(result["status"],"PREPARED");self.assertFalse(result["training_started"])
        self.assertEqual(result["newly_confirmed_frames"],0);self.assertEqual(result["newly_confirmed_human_frames"],0)
        self.assertEqual(result["new_adaptive_samples"],1);self.assertEqual(result["new_adaptive_source_frames"],1)
        self.assertEqual(result["adaptive_label_counts"],{"AI_PSEUDO_LABEL":1})
        exported=json.loads((local_path(result["dataset_directory"])/"manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(exported["schema_version"],"recognition_training_export_v2_mixed")
        self.assertEqual(exported["split_counts"],{"train":2,"val":1,"test":1})
        self.assertTrue(all(s["verification_status"]=="HUMAN_VERIFIED" for s in exported["samples"] if s["split"]!="train"))
        crop=next(s for s in exported["samples"] if s.get("supervision_scope")=="exact_object_crop")
        self.assertEqual(crop["verification_status"],"PSEUDO_LABEL");self.assertFalse(crop["is_ground_truth"])
        self.assertFalse(crop["bbox_verified"]);self.assertFalse(crop["annotation_complete"])
        self.assertEqual(validate_dataset(local_path(result["dataset_directory"])/"dataset.yaml",pilot=True)["split_counts"],exported["split_counts"])
        self.assertEqual(manifest.read_bytes(),before)

    def test_actual_fake_train_consumes_admission_only_once_and_keeps_parent_and_validation_gates(self):
        admission,store=self.admission();seen=[]
        with patch.object(batch,"execute_training",side_effect=self.fake_train) as train:
            first=self.worker.run_boundary(self.record(),[],adaptive_samples=admission["manifest_path"],execute=True,
                validation_callback=lambda path,record:seen.append(path) or {"accepted":True,"reason":"SIMULATED_acceptance_only"})
            snapshot=store.snapshot_train_queue(self.root/"snapshots")
            second=self.worker.run_boundary(self.record(2,enhanced=first["candidate_sha256"]),[],first["candidate_manifest"],
                adaptive_samples=[snapshot],execute=True)
        self.assertEqual(train.call_count,1);self.assertEqual(len(seen),1)
        self.assertTrue(first["training_completed"]);self.assertTrue(first["accepted"])
        self.assertEqual(second["status"],"SKIPPED");self.assertFalse(second["training_started"])
        self.assertEqual(first["parent_sha256"],self.baseline["sha256"])
        self.assertEqual(second["parent_sha256"],first["candidate_sha256"])
        self.assertEqual(batch.verify_baseline(self.baseline["manifest_path"])["sha256"],self.baseline["sha256"])
        self.assertTrue(second["ignored_adaptive_samples"])

    def test_user_class_revision_supersedes_pseudo_without_changing_original_and_rejected_candidate_is_not_adopted(self):
        admission,_=self.admission();original=local_path(admission["manifest_path"]).read_bytes()
        with patch.object(batch,"execute_training",side_effect=self.fake_train):
            first=self.worker.run_boundary(self.record(),[],adaptive_samples=[admission["manifest_path"]],execute=True,
                validation_callback=lambda *args:{"accepted":True,"reason":"SIMULATED_initial_acceptance"})
            corrected,_=self.admission(name="camera",user=True,created="2026-12-09T12:01:20Z")
            result=self.worker.run_boundary(self.record(2,enhanced=first["candidate_sha256"]),[],first["candidate_manifest"],
                adaptive_samples=[corrected["manifest_path"]],execute=True,
                validation_callback=lambda *args:{"accepted":False,"reason":"SIMULATED_validation_regression"})
        self.assertEqual(result["status"],"REJECTED");self.assertFalse(result["accepted"])
        self.assertEqual(result["new_adaptive_samples"],1);self.assertEqual(len(result["adaptive_revisions"]),1)
        self.assertEqual(result["adaptive_label_counts"],{"USER_CLASS_CONFIRMED":1})
        self.assertEqual(result["parent_sha256"],first["candidate_sha256"])
        self.assertEqual(self.state()["accepted_candidate_manifest"],first["candidate_manifest"])
        self.assertEqual(local_path(admission["manifest_path"]).read_bytes(),original)
        exported=json.loads((local_path(result["dataset_directory"])/"manifest.json").read_text())
        crops=[s for s in exported["samples"] if s.get("supervision_scope")=="exact_object_crop"]
        self.assertEqual(len(crops),1);self.assertEqual(crops[0]["annotations"][0]["class_name"],"camera")
        self.assertEqual(crops[0]["verification_status"],"USER_CLASS_CONFIRMED");self.assertFalse(crops[0]["human_bbox_verified"])

    def test_two_crops_on_one_original_do_not_satisfy_two_new_frame_threshold(self):
        first,_=self.admission();second,_=self.admission(box=[44.,12.,75.,44.],name="camera")
        worker=batch.RoundBatchTrainer(self.seeds,self.baseline["manifest_path"],self.root/"two_frames",min_new_frames=2)
        with patch.object(batch,"execute_training",side_effect=AssertionError("No train")):
            result=worker.run_boundary(self.record(),[],adaptive_samples=[first["manifest_path"],second["manifest_path"]],execute=True)
        self.assertEqual(result["status"],"SKIPPED");self.assertEqual(result["new_adaptive_samples"],2)
        self.assertEqual(result["new_adaptive_source_frames"],1);self.assertEqual(result["untrained_qualified_frames"],1)
        self.assertEqual(result["reason"],"insufficient_new_qualified_source_frames")

    def test_future_late_unknown_capture_and_heldout_session_or_group_are_excluded(self):
        cases=[({"captured":"2026-12-09T12:01:01Z","older":"2026-12-09T12:01:00Z"},None),
            ({"created":"2026-12-09T12:00:31Z"},None),({"session":"unknown"},None),
            ({"captured":"2026-12-09T11:59:01Z","older":"2026-12-09T11:59:00Z"},None),
            ({"session":"session_1"},["session_1"]),({"scene":"session_2"},None)]
        for index,(options,sessions) in enumerate(cases):
            with self.subTest(options=options):
                admission,_=self.admission(**options);record=self.record(sessions=sessions);record["round_id"]=f"excluded_{index}"
                result=self.worker.run_boundary(record,[],adaptive_samples=[admission["manifest_path"]])
                self.assertEqual(result["status"],"SKIPPED");self.assertEqual(result["new_adaptive_samples"],0)
                self.assertTrue(result["ignored_adaptive_samples"]);self.assertFalse(result["training_started"])

    def test_locked_source_pixels_and_corrupt_crop_or_snapshot_fail_closed(self):
        for mode in ("locked_pixel","crop","snapshot"):
            with self.subTest(mode=mode):
                admission,store=self.admission()
                inputs=[admission["manifest_path"]]
                if mode=="locked_pixel":self.worker.locked_pixels.add(admission["source_identity"]["source_frame_sha256"])
                elif mode=="crop":(local_path(admission["manifest_path"]).parent/"crop.png").write_bytes(b"corrupt")
                else:
                    snapshot=store.snapshot_train_queue(self.root/f"snapshots_{mode}");inputs=[snapshot["manifest_path"]]
                    path=local_path(admission["manifest_path"]);v=json.loads(path.read_bytes());v["created_at_utc"]="2026-12-09T12:00:21Z"
                    path.write_text(json.dumps(v),encoding="utf-8")
                record=self.record();record["round_id"]="corrupt_"+mode
                result=self.worker.run_boundary(record,[],adaptive_samples=inputs)
                self.assertEqual(result["status"],"SKIPPED");self.assertFalse(result["training_started"])
                self.assertTrue(result["ignored_adaptive_samples"])
                self.worker.locked_pixels.discard(admission["source_identity"]["source_frame_sha256"])

    def test_previous_admission_mutation_is_detected_before_replay_training(self):
        admission,_=self.admission();first=self.worker.run_boundary(self.record(),[],adaptive_samples=[admission["manifest_path"]])
        self.assertEqual(first["status"],"PREPARED")
        path=local_path(admission["manifest_path"]);v=json.loads(path.read_bytes());v["note"]="out_of_band_change"
        path.write_text(json.dumps(v),encoding="utf-8")
        with patch.object(batch,"execute_training",side_effect=AssertionError("No train")):
            result=self.worker.run_boundary(self.record(2),[],execute=True)
        self.assertEqual(result["status"],"FAILED");self.assertIn("adaptive admission changed",result["reason"])

    def test_old_state_defaults_and_new_human_frames_remain_compatible_with_mixed_export(self):
        human=self.frame(session="s1",captured="2026-12-09T12:00:05Z",confirmed="2026-12-09T12:00:20Z")
        first=self.worker.run_boundary(self.record(),[human]);self.assertEqual(first["status"],"PREPARED")
        state=self.state();state.pop("adaptive_samples");state.pop("trained_adaptive_signatures")
        (local_path(self.root/"learning")/"batch_state.json").write_text(json.dumps(state),encoding="utf-8")
        admission,_=self.admission()
        worker=batch.RoundBatchTrainer(self.seeds,self.baseline["manifest_path"],self.root/"learning",epochs=2)
        result=worker.run_boundary(self.record(2),[],adaptive_samples=[admission["manifest_path"]])
        self.assertEqual(result["status"],"PREPARED");self.assertEqual(result["cumulative_human_training_frames"],1)
        self.assertEqual(result["cumulative_adaptive_samples"],1)
        self.assertEqual(result["split_counts"],{"train":3,"val":1,"test":1})

    def test_duplicate_manifest_copy_does_not_create_another_revision_and_ai_cannot_downgrade_user(self):
        admitted,_=self.admission(user=True,name="camera")
        first=self.worker.run_boundary(self.record(),[],adaptive_samples=[admitted["manifest_path"]])
        self.assertEqual(first["new_adaptive_samples"],1)
        original=local_path(admitted["manifest_path"]);copy=self.root/"duplicate";copy.mkdir()
        shutil.copyfile(original.parent/"crop.png",copy/"crop.png");value=json.loads(original.read_bytes());value["cosmetic_copy"]=True
        (copy/"manifest.json").write_text(json.dumps(value),encoding="utf-8")
        pseudo,_=self.admission(created="2026-12-09T12:01:20Z")
        second=self.worker.run_boundary(self.record(2),[],adaptive_samples=[str(copy/"manifest.json"),pseudo["manifest_path"]])
        self.assertEqual(second["new_adaptive_samples"],0)
        self.assertEqual(second["adaptive_label_counts"],{"USER_CLASS_CONFIRMED":1})
        self.assertEqual(len(second["ignored_adaptive_samples"]),2)
        self.assertEqual(next(iter(self.state()["adaptive_samples"].values()))["manifest_path"],str(original))


if __name__=="__main__":unittest.main()
