"""User-requested missed-object labels use synthetic originals and actual review/export code."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_collection.Camera.camera_learning_admission import AdmissionStore
from data_collection.Camera.verification_independent_review import save_object,mark_complete
from data_collection.Camera.camera_adaptive_training_export import export_adaptive_dataset
from data_collection.Camera.camera_candidate_training import validate_dataset
from tests.test_local_question_learning import frame
from tests.test_camera_reviewed_training_export import selections,BASE


class UserReviewLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=AdmissionStore(self.root/"B",allow_training_images=True,source_policy="user_only")
    def tearDown(self):self.temp.cleanup()
    def create(self,store=None):
        pixels,meta=frame(1)
        result=(store or self.store).create_user_review(pixels,meta,user_initiated=True,environment_id="desk")
        selection={key:result[key]for key in("review_directory","source_ids","environment_id")}
        selection["split"]="train";return result,selection
    def complete(self,result,name="speaker"):
        obj=save_object(result["review_directory"],"F0001",[10,10,45,45],name)
        mark_complete(result["review_directory"],"F0001",confirmed=True)
        return obj

    def test_fully_missed_object_requires_no_detector_track_or_roi_and_uses_real_manual_box(self):
        result,selection=self.create();metadata=json.loads((Path(result["review_directory"])/"independent_ground_truth.json").read_bytes())
        self.assertEqual(metadata["sources"][0]["objects"],[]);self.assertFalse(result["training_started"])
        with self.assertRaises(ValueError):self.store.admit_reviewed_frame(selection,user_initiated=True)
        self.complete(result);receipt=self.store.admit_reviewed_frame(selection,user_initiated=True)
        self.assertEqual(receipt["status"],"ADMITTED_REVIEWED_FRAME")
        self.assertEqual(receipt["annotations"][0]["bbox_xyxy"],[10,10,45,45])
        self.assertEqual(receipt["annotations"][0]["class_name"],"speaker")
        self.assertEqual(receipt["verification_status"],"HUMAN_VERIFIED");self.assertIsNone(receipt["ai_evidence"])
        self.assertEqual(self.store.list_samples(),[]);self.assertEqual(len(self.store.list_reviewed_frames()),1)

    def test_explicit_initiation_training_image_consent_and_persistence_are_all_required(self):
        pixels,meta=frame(1)
        for store,options in ((self.store,{}),(AdmissionStore(self.root/"off",source_policy="user_only"),{"user_initiated":True}),
                (AdmissionStore(self.root/"ephemeral",source_policy="user_only",allow_training_images=True,logging_mode="ephemeral"),{"user_initiated":True})):
            with self.assertRaises(PermissionError):store.create_user_review(pixels,meta,**options)
        self.assertEqual(list(self.root.iterdir()),[])
        result,selection=self.create();self.complete(result)
        with self.assertRaises(PermissionError):self.store.admit_reviewed_frame(selection)
        self.assertEqual(self.store.list_reviewed_frames(),[])
        with self.assertRaises(ValueError):self.store.create_user_review(pixels,{**meta,"is_mock":True},user_initiated=True)

    def test_actual_pixels_appearance_path_and_whole_frame_confirmation_are_required(self):
        pixels,meta=frame(1)
        with self.assertRaises(ValueError):self.store.create_user_review(255-pixels,meta,user_initiated=True)
        result,selection=self.create();self.complete(result)
        path=Path(result["review_directory"])/"original.png";raw=path.read_bytes();path.write_bytes(b"broken")
        with self.assertRaises(ValueError):self.store.admit_reviewed_frame(selection,user_initiated=True)
        path.write_bytes(raw)
        for change in (lambda value:value["sources"][0].update(complete=False),
                lambda value:value["sources"][0]["objects"][0].update(visibility="uncertain"),
                lambda value:value["sources"][0]["objects"][0].update(source="hand_roi"),
                lambda value:value["sources"][0]["objects"][0].update(label_source="AI")):
            metadata=Path(result["review_directory"])/"independent_ground_truth.json";before=metadata.read_bytes()
            value=json.loads(before);change(value);metadata.write_text(json.dumps(value),encoding="utf-8")
            with self.assertRaises(ValueError):self.store.admit_reviewed_frame(selection,user_initiated=True)
            metadata.write_bytes(before)

    def test_cross_branch_ai_prefill_final_test_and_class_only_reviews_cannot_enter(self):
        result,selection=self.create();self.complete(result)
        other=AdmissionStore(self.root/"C",source_policy="ai_and_user",allow_training_images=True)
        with self.assertRaises(ValueError):other.admit_reviewed_frame(selection,user_initiated=True)
        metadata=Path(result["review_directory"])/"independent_ground_truth.json";before=metadata.read_bytes()
        for change in (lambda value:value.update(annotation_method="AI_prefilled"),
                lambda value:value.update(collection_scope="f"*64),
                lambda value:value["sources"][0].update(final_acceptance_eligible=True),
                lambda value:value["sources"][0]["objects"][0].pop("bbox_xyxy")):
            value=json.loads(before);change(value);metadata.write_text(json.dumps(value),encoding="utf-8")
            with self.assertRaises(ValueError):self.store.admit_reviewed_frame(selection,user_initiated=True)
            metadata.write_bytes(before)

    def test_high_confidence_wrong_class_can_be_manually_corrected_with_history_preserved(self):
        result,selection=self.create();obj=self.complete(result,"bottle")
        first=self.store.admit_reviewed_frame(selection,user_initiated=True);before=Path(first["manifest_path"]).read_bytes()
        save_object(result["review_directory"],"F0001",[10,10,45,45],"camera",object_id=obj["object_id"])
        mark_complete(result["review_directory"],"F0001",confirmed=True)
        with self.assertRaises(ValueError):self.store.list_reviewed_frames()
        second=self.store.admit_reviewed_frame(selection,user_initiated=True)
        self.assertNotEqual(first["manifest_path"],second["manifest_path"])
        self.assertEqual(Path(first["manifest_path"]).read_bytes(),before)
        current=self.store.list_reviewed_frames();self.assertEqual(len(current),1)
        self.assertEqual(current[0]["annotations"][0]["class_name"],"camera")

    def test_manual_route_exports_real_human_frame_with_seed_replay_without_any_training(self):
        result,selection=self.create();self.complete(result)
        receipt=self.store.admit_reviewed_frame(selection,user_initiated=True)
        seeds=selections(self.root);before={path:path.read_bytes()for path in self.root.rglob("*")if path.is_file()}
        exported=export_adaptive_dataset(seeds+[receipt["selection"]],BASE,[],self.root/"exports",consent=True)
        validated=validate_dataset(exported["dataset_yaml"],pilot=True)
        self.assertEqual(validated["split_counts"],{"train":2,"val":1,"test":1})
        self.assertFalse(exported["training_started"])
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)


if __name__=="__main__":unittest.main()
