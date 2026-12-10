"""Study training uses synthetic PNGs/checkpoints and fake trainers, never real models/API/devices."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock,patch
from uuid import uuid4
from data_collection.Camera.ai_pose_paths import local_path

from data_collection.Camera.camera_ai_value_experiment import prepare_study,ABCStudyRecorder,read_records
from data_collection.Camera.camera_ai_value_training import train_study_branch
from data_collection.Camera.camera_candidate_training import COCO_NAMES
from data_collection.Camera.camera_learning_admission import AdmissionStore
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.verification_independent_review import save_object,mark_complete
from tests.test_camera_reviewed_training_export import selections
from tests.test_local_question_learning import frame,candidate_fixture


class StudyTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=local_path(self.temp.name);self.temp.name=str(self.root)
        original=self.root/"synthetic.pt";original.write_bytes(b"SYNTHETIC ONLY NOT A REAL MODEL")
        self.baseline=freeze_baseline(original,self.root/"V0")
        self.plan=prepare_study(self.root/"studies",self.baseline["manifest_path"],classes=["camera","bottle","speaker"],
            environments={"desk":"development","heldout":"final_test"},round_count=3)
        self.plan_path=self.plan["plan"];self.directory=Path(self.plan_path).parent
        seed_root=self.root/"seeds";seed_root.mkdir();self.seeds=selections(seed_root)
    def tearDown(self):self.temp.cleanup()
    def record(self,numbers=(1,2,3),environment="desk",session=None):
        with ABCStudyRecorder(self.plan_path)as recorder:
            for number in numbers:
                _,source=frame(number)
                if session:source["session_id"]=session
                arms={arm:{"source_identity":source,"predictions":[],"status":"OK","is_mock":False,
                    "cloud_vision_enabled":False,"decision_latency_ms":1.,"model_sha256":recorder.context(arm)["current_model_sha256"]}
                    for arm in("A","B","C")}
                recorder.append_frame(source,arms,environment_id=environment,capture_group=environment+"-capture",event_id="held-item",
                    elapsed_seconds=float(number),round_number=1)
    def store(self,arm="B"):
        return AdmissionStore(self.directory/"arms"/arm/"training"/"admissions",
            allow_training_images=True,source_policy="user_only"if arm=="B"else"ai_and_user")
    def automatic_plan(self):
        self.plan=prepare_study(self.root/'automatic',self.baseline['manifest_path'],classes=['camera','bottle','speaker'],
            environments={'desk':'development','heldout':'final_test'},automatic_feedback_only=True)
        self.plan_path=self.plan['plan'];self.directory=Path(self.plan_path).parent
        return [selection for selection in self.seeds if selection['split']!='train']
    def admit(self,arm="B"):
        pixels,source,candidate,answer=candidate_fixture()
        admitted=self.store(arm).admit(pixels,source,candidate,answer)
        self.assertEqual(admitted["status"],"ADMITTED",admitted);return admitted
    def manual(self,arm="B"):
        pixels,source=frame(3);store=self.store(arm)
        review=store.create_user_review(pixels,source,user_initiated=True,environment_id="desk")
        save_object(review["review_directory"],"F0001",[10,10,45,45],"speaker")
        mark_complete(review["review_directory"],"F0001",confirmed=True)
        return store.admit_reviewed_frame({"review_directory":review["review_directory"],"source_ids":["F0001"],
            "environment_id":"desk","split":"train"},user_initiated=True)
    def fake_trainer(self,*,accepted=True,regression=False,escaped=False):
        owner=self
        class FakeTrainer:
            def __init__(self,seeds,baseline,root,**options):self.root=Path(root)
            def run_boundary(self,capture,reviews,**options):
                owner.assertTrue(options["execute"]);owner.assertIsNotNone(options["validation_callback"])
                directory=(owner.directory/"arms"/"C"if escaped else self.root)/("fake_candidate_"+uuid4().hex)
                directory.mkdir(parents=True);model=directory/"candidate.pt";model.write_bytes(b"SYNTHETIC CANDIDATE MODEL")
                manifest={"schema_version":"camera_trained_candidate_v1","training_started":True,"training_completed":True,
                    "baseline_weights_modified":False,"baseline_manifest":owner.baseline["manifest_path"],
                    "baseline_sha256":owner.baseline["sha256"],"parent_model_sha256":capture["enhanced_sha256"],
                    "candidate_model_path":str(model),"candidate_model_sha256":hashlib.sha256(model.read_bytes()).hexdigest(),
                    "dataset":{"classes":dict(zip(COCO_NAMES,range(80)))}}
                path=directory/"candidate_manifest.json";path.write_text(json.dumps(manifest),encoding="utf-8")
                return {"status":"ACCEPTED"if accepted else"REJECTED","reason":"synthetic validation only","accepted":accepted,
                    "training_started":True,"training_completed":True,"candidate_manifest":str(path),
                    "validation":{"accepted":accepted,"reason":"synthetic only","regression_detected":regression}}
        return FakeTrainer

    def test_default_is_real_export_prepare_only_and_keeps_baseline_and_source_files(self):
        self.record();admitted=self.admit();before=Path(admitted["manifest_path"]).read_bytes()
        with patch("data_collection.Camera.camera_learning_batch.execute_training",side_effect=AssertionError("No actual training"))as train:
            result=train_study_branch(self.plan_path,"B",self.seeds);train.assert_not_called()
        self.assertEqual(result["status"],"PREPARED",result);self.assertFalse(result["training_started"])
        self.assertFalse(result["candidate_registered"]);self.assertEqual(result["learning_source_policy"],"user_only")
        self.assertTrue(Path(result["dataset_directory"]).is_relative_to(self.directory/"arms"/"B"))
        self.assertEqual(Path(admitted["manifest_path"]).read_bytes(),before)
        self.assertEqual(Path(self.baseline["model_path"]).read_bytes(),b"SYNTHETIC ONLY NOT A REAL MODEL")
        self.assertEqual(read_records(self.plan_path)[-1]["event_type"],"training_result")
        self.assertTrue(result["training_source_sha256"])
        self.assertEqual(read_records(self.plan_path)[-1]["training_source_sha256"],result["training_source_sha256"])

    def test_full_miss_manual_box_route_enters_human_replay_without_detector_or_fake_roi(self):
        self.record();manual=self.manual()
        result=train_study_branch(self.plan_path,"B",self.seeds)
        self.assertEqual(result["status"],"PREPARED",result)
        self.assertEqual(result["newly_confirmed_human_frames"],1);self.assertEqual(result["new_adaptive_samples"],0)
        dataset=json.loads((Path(result["dataset_directory"])/"manifest.json").read_bytes())
        target=next(sample for sample in dataset["samples"]if sample["source_frame_sha256"]==manual["source_identity"]["source_frame_sha256"])
        self.assertEqual(target["verification_status"],"HUMAN_VERIFIED");self.assertTrue(target["bbox_verified"])
        self.assertEqual(target["annotations"][0]["class_name"],"speaker")

    def test_no_new_samples_or_no_development_capture_skips_without_trainer(self):
        with patch("data_collection.Camera.camera_ai_value_training.RoundBatchTrainer",side_effect=AssertionError("No trainer")):
            result=train_study_branch(self.plan_path,"B",self.seeds)
            self.assertEqual(result["reason"],"no_recorded_development_sources")
            self.record();result=train_study_branch(self.plan_path,"B",self.seeds)
            self.assertEqual(result["reason"],"no_qualified_new_training_samples")
            self.assertFalse(result["candidate_registered"])

    def test_automatic_policy_one_adaptive_sample_prepares_without_manual_train_seed(self):
        evaluation=self.automatic_plan();self.record();admitted=self.admit()
        with patch('data_collection.Camera.camera_learning_batch.execute_training',side_effect=AssertionError('No actual training')):
            result=train_study_branch(self.plan_path,'B',evaluation)
        self.assertEqual(result['status'],'PREPARED',result);self.assertTrue(result['automatic_feedback_only'])
        self.assertEqual(result['new_adaptive_samples'],1);self.assertEqual(result['newly_confirmed_human_frames'],0)
        dataset=json.loads((Path(result['dataset_directory'])/'manifest.json').read_bytes())
        training=[sample for sample in dataset['samples']if sample['split']=='train']
        self.assertEqual(len(training),1);self.assertTrue(dataset['automatic_feedback_only'])
        self.assertEqual(training[0]['source_frame_sha256'],admitted['source_identity']['source_frame_sha256'])
        self.assertEqual(training[0]['verification_status'],'USER_CLASS_CONFIRMED')
        self.assertFalse(training[0]['human_bbox_verified']);self.assertTrue(dataset['ready_for_training'])
        self.assertEqual(result['training_source_sha256'],[])
        self.assertEqual(result['prepared_training_source_sha256'],[admitted['source_identity']['source_frame_sha256']])
        self.assertEqual(len(result['evaluation_source_sha256']),2)
        self.assertTrue(set(result['prepared_training_source_sha256']).isdisjoint(result['evaluation_source_sha256']))

    def test_automatic_policy_refuses_manual_train_seeds_and_manual_admissions(self):
        evaluation=self.automatic_plan();self.record();self.admit()
        with self.assertRaisesRegex(ValueError,'manual train seed'):
            train_study_branch(self.plan_path,'B',self.seeds)
        self.manual()
        with self.assertRaisesRegex(ValueError,'manual reviewed frames'):
            train_study_branch(self.plan_path,'B',evaluation)

    def test_automatic_policy_refuses_manual_admission_audit_even_if_record_deleted(self):
        evaluation=self.automatic_plan();self.record();self.admit()
        with ABCStudyRecorder(self.plan_path)as recorder:
            recorder.record_event('C','note',note_type='user_manual_box_review_admitted')
        with self.assertRaisesRegex(ValueError,'in-study manual admissions'):
            train_study_branch(self.plan_path,'B',evaluation)

    def test_automatic_policy_without_qualified_feedback_skips_and_does_not_fake_training(self):
        evaluation=self.automatic_plan();self.record()
        with patch('data_collection.Camera.camera_ai_value_training.RoundBatchTrainer',side_effect=AssertionError('No trainer')):
            result=train_study_branch(self.plan_path,'B',evaluation)
        self.assertEqual(result['reason'],'no_qualified_new_training_samples');self.assertFalse(result['training_started'])
        self.assertEqual(result['training_source_sha256'],[]);self.assertEqual(result['prepared_training_source_sha256'],[])
        self.assertEqual(len(result['evaluation_source_sha256']),2)
        self.assertEqual(result['exposed_source_sha256'],result['evaluation_source_sha256'])
        latest=read_records(self.plan_path)[-1]
        for key in('training_source_sha256','evaluation_source_sha256','exposed_source_sha256'):
            self.assertEqual(latest[key],result[key])

    def test_automatic_policy_locks_historical_evaluation_source_sessions(self):
        evaluation=self.automatic_plan();self.record();self.admit()
        path=Path(evaluation[0]['review_directory'])/'independent_ground_truth.json'
        value=json.loads(path.read_bytes());value['sources'][0]['session_id']='local-session'
        path.write_text(json.dumps(value),encoding='utf-8')
        with patch('data_collection.Camera.camera_ai_value_training.RoundBatchTrainer',side_effect=AssertionError('No trainer')):
            with self.assertRaisesRegex(ValueError,'locked historical evaluation'):
                train_study_branch(self.plan_path,'B',evaluation)

    def test_automatic_policy_c_eligible_user_sample_uses_only_adaptive_training(self):
        evaluation=self.automatic_plan();self.record();self.admit('C')
        before={Path(s['review_directory'])/'independent_ground_truth.json':
            (Path(s['review_directory'])/'independent_ground_truth.json').read_bytes()for s in evaluation}
        result=train_study_branch(self.plan_path,'C',evaluation)
        self.assertEqual(result['status'],'PREPARED',result);self.assertEqual(result['new_adaptive_samples'],1)
        self.assertEqual(result['learning_source_policy'],'ai_and_user');self.assertEqual(result['newly_confirmed_human_frames'],0)
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)

    def test_new_source_threshold_prevents_training_on_insufficient_qualified_frames(self):
        self.record();self.admit()
        with patch("data_collection.Camera.camera_learning_batch.execute_training",side_effect=AssertionError("No training"))as trainer:
            result=train_study_branch(self.plan_path,"B",self.seeds,execute=True,min_new_frames=2)
        self.assertEqual(result["status"],"SKIPPED",result);self.assertFalse(result["training_started"])
        self.assertFalse(result["candidate_registered"]);trainer.assert_not_called()
        for options in ({"epochs":0},{"min_new_frames":True},{"epochs":1001}):
            with self.assertRaises(ValueError):train_study_branch(self.plan_path,"B",self.seeds,**options)

    def test_a_and_simulated_study_can_never_train(self):
        with self.assertRaises(ValueError):train_study_branch(self.plan_path,"A",self.seeds,execute=True)
        simulation=prepare_study(self.root/"simulations",self.baseline["manifest_path"],classes=["camera"],
            environments={"desk":"development"},simulation=True)
        with self.assertRaises(ValueError):train_study_branch(simulation["plan"],"B",self.seeds,execute=True)

    def test_final_test_labels_and_unrecorded_source_evidence_are_refused_before_export(self):
        self.record(environment="heldout");self.admit()
        with patch("data_collection.Camera.camera_ai_value_training.RoundBatchTrainer",side_effect=AssertionError("No trainer"))as trainer:
            with self.assertRaises(ValueError):train_study_branch(self.plan_path,"B",self.seeds,execute=True)
            trainer.assert_not_called()
        self.assertFalse((self.directory/"arms"/"B"/"training"/"study_batches").exists())

    def test_same_capture_session_cannot_cross_development_and_final_test(self):
        self.record(numbers=(1,2));self.record(numbers=(3,),environment="heldout");self.admit()
        with self.assertRaisesRegex(ValueError,"source session"):train_study_branch(self.plan_path,"B",self.seeds)

    def test_entire_temporal_origin_history_must_be_recorded_not_just_last_frame(self):
        self.record(numbers=(3,));self.admit()
        with self.assertRaisesRegex(ValueError,"non-development"):train_study_branch(self.plan_path,"B",self.seeds)

    def test_locked_study_final_sources_cannot_be_sneaked_in_through_seed_selection(self):
        self.record();self.admit()
        seed=json.loads((Path(self.seeds[0]["review_directory"])/"independent_ground_truth.json").read_bytes())["sources"][0]
        source={key:seed[key]for key in("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
        with ABCStudyRecorder(self.plan_path)as recorder:
            arms={arm:{"source_identity":source,"predictions":[],"status":"OK","is_mock":False,"cloud_vision_enabled":False,
                "decision_latency_ms":1.,"model_sha256":recorder.context(arm)["current_model_sha256"]}for arm in("A","B","C")}
            recorder.append_frame(source,arms,environment_id="heldout",capture_group="heldout-group",event_id="test",elapsed_seconds=0.)
        with self.assertRaisesRegex(ValueError,"seed"):train_study_branch(self.plan_path,"B",self.seeds)

    def test_c_can_prepare_existing_consented_samples_without_any_cloud_request(self):
        self.record();self.admit("C")
        with patch("urllib.request.urlopen",side_effect=AssertionError("No network")):
            result=train_study_branch(self.plan_path,"C",self.seeds)
        self.assertEqual(result["status"],"PREPARED",result);self.assertEqual(result["new_api_calls"],0)
        self.assertEqual(result["learning_source_policy"],"ai_and_user")

    def test_cannot_run_training_while_live_recorder_holds_writer_lease(self):
        self.record();self.admit()
        with ABCStudyRecorder(self.plan_path):
            with self.assertRaisesRegex(ValueError,"writer"):train_study_branch(self.plan_path,"B",self.seeds)

    def test_cross_branch_copies_never_enter_b_training(self):
        self.record();foreign=self.admit("C");store=self.store("B")
        copied=store.root/"queues"/"user_class_confirmed"/"foreign";copied.parent.mkdir(parents=True)
        shutil.copytree(Path(foreign["manifest_path"]).parent,copied)
        with self.assertRaises(ValueError):train_study_branch(self.plan_path,"B",self.seeds,execute=True)

    def test_explicit_execution_registers_only_accepted_validated_branch_candidate(self):
        self.record();self.admit()
        with patch("data_collection.Camera.camera_ai_value_training.RoundBatchTrainer",self.fake_trainer()),\
                patch("data_collection.Camera.camera_ai_value_training._default_validation",return_value=lambda *args:{"accepted":True,"reason":"synthetic"}):
            result=train_study_branch(self.plan_path,"B",self.seeds,execute=True)
        self.assertTrue(result["candidate_registered"]);self.assertTrue(result["requires_runtime_restart_to_load_registered_model"])
        adopted=[row for row in read_records(self.plan_path)if row["kind"]=="model_adopted"]
        self.assertEqual([row["arm"]for row in adopted],["B"])
        with ABCStudyRecorder(self.plan_path)as recorder:
            self.assertEqual(recorder.context("A")["current_model_sha256"],self.baseline["sha256"])
            self.assertNotEqual(recorder.context("B")["current_model_sha256"],self.baseline["sha256"])

    def test_rejected_or_regressing_candidate_is_retained_without_registration(self):
        self.record();self.admit()
        for options in ({"accepted":False},{"regression":True}):
            with self.subTest(options=options):
                # Separate temporary output names keep fake checkpoints immutable.
                trainer=self.fake_trainer(**options)
                with patch("data_collection.Camera.camera_ai_value_training.RoundBatchTrainer",trainer),\
                        patch("data_collection.Camera.camera_ai_value_training._default_validation",return_value=lambda *args:{}):
                    result=train_study_branch(self.plan_path,"B",self.seeds,execute=True)
                self.assertFalse(result["candidate_registered"]);self.assertTrue(Path(result["candidate_manifest"]).exists())
        self.assertEqual([row for row in read_records(self.plan_path)if row["kind"]=="model_adopted"],[])

    def test_wrong_branch_candidate_output_cannot_be_registered(self):
        self.record();self.admit()
        with patch("data_collection.Camera.camera_ai_value_training.RoundBatchTrainer",self.fake_trainer(escaped=True)),\
                patch("data_collection.Camera.camera_ai_value_training._default_validation",return_value=lambda *args:{}):
            with self.assertRaisesRegex(ValueError,"escaped"):train_study_branch(self.plan_path,"B",self.seeds,execute=True)
        self.assertEqual([row for row in read_records(self.plan_path)if row["kind"]=="model_adopted"],[])


if __name__=="__main__":unittest.main()
