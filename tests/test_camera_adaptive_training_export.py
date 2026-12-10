"""Mixed train-only pseudo export from synthetic pixels; no real training/API."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from copy import deepcopy
import numpy as np
from data_collection.Camera.camera_adaptive_training_export import export_adaptive_dataset
from data_collection.Camera.camera_learning_admission import AdmissionStore, AdmissionConfig, candidate_token
from tests.test_camera_learning_admission import fixture
from tests.test_camera_reviewed_training_export import selections, BASE


class AdaptiveExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
        self.seeds=selections(self.root);self.frame,self.source,self.candidate=fixture()
        self.store=AdmissionStore(self.root/"queue",allow_training_images=True)
        self.admitted=self.store.admit(self.frame,self.source,self.candidate)
        self.paths=[self.admitted["manifest_path"]]
    def tearDown(self):self.temp.cleanup()
    def export(self,**kwargs):
        options=dict(seed_selections=self.seeds,parent_class_names=BASE,admission_manifests=self.paths,
            output_parent=self.root/"exports",consent=True);options.update(kwargs)
        return export_adaptive_dataset(**options)
    def test_mixed_export_appends_train_only_and_keeps_human_seed_bytes_and_ids(self):
        before={p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result=self.export();root=Path(result["directory"]);m=json.loads(Path(result["manifest"]).read_bytes())
        self.assertEqual(m["schema_version"],"recognition_training_export_v2_mixed")
        self.assertEqual(m["training_label_policy"],"user_authorised_pseudo_train_only")
        self.assertEqual(result["split_counts"],{"train":2,"val":1,"test":1})
        self.assertEqual([m["class_map"][name] for name in BASE],list(range(80)))
        crop=next(v for v in m["samples"] if v.get("supervision_scope")=="exact_object_crop")
        self.assertEqual(crop["verification_status"],"PSEUDO_LABEL");self.assertEqual(crop["split"],"train")
        self.assertEqual(crop["source_frame_sha256"],self.source["source_frame_sha256"])
        self.assertEqual(crop["admission_manifest_path"],self.admitted["manifest_path"])
        self.assertEqual(crop["annotations"][0]["bbox_xyxy"],self.admitted["target_bbox_in_crop"])
        for key in ("human_bbox_verified","bbox_verified","annotation_complete","full_image_complete","is_ground_truth"):
            self.assertFalse(crop[key])
        self.assertTrue(crop["pseudo_label_training_authorized"])
        seed=json.loads(Path(m["human_seed_export_manifest"]).read_bytes());seedroot=Path(m["human_seed_export_manifest"]).parent
        for sample in seed["samples"]:
            self.assertEqual((root/sample["image_path"]).read_bytes(),(seedroot/sample["image_path"]).read_bytes())
            self.assertEqual((root/sample["label_path"]).read_bytes(),(seedroot/sample["label_path"]).read_bytes())
        for p,data in before.items():self.assertEqual(p.read_bytes(),data)
        self.assertFalse(result["training_started"])
    def test_no_consent_no_export_and_snapshot_inputs_supported(self):
        with self.assertRaises(PermissionError):self.export(consent=False)
        self.assertFalse((self.root/"exports").exists())
        snapshot=self.store.snapshot_train_queue(self.root/"snapshots")
        result=self.export(admission_manifests=[snapshot["manifest_path"]])
        self.assertEqual(result["pseudo_samples"],1)

    def test_stable_local_disagreement_is_explicit_pseudo_policy_not_fake_model_agreement(self):
        candidate=deepcopy(self.candidate)
        for item in candidate['temporal_observations']:
            item.update(class_name='bottle',class_evidence='local_detector')
        legacy=AdmissionStore(self.root/'legacy_policy',allow_training_images=True)
        self.assertEqual(legacy.admit(self.frame,self.source,candidate)['status'],'PENDING_USER')
        store=AdmissionStore(self.root/'correction_policy',allow_training_images=True,
            config=AdmissionConfig(max_ai_uncertainty=.1,allow_stable_local_class_disagreement=True))
        admitted=store.admit(self.frame,self.source,candidate)
        self.assertEqual(admitted['status'],'ADMITTED')
        self.assertEqual(admitted['class_name'],'speaker')
        self.assertTrue(admitted['ai_local_class_disagreement'])
        result=self.export(admission_manifests=[admitted['manifest_path']])
        manifest=json.loads(Path(result['manifest']).read_bytes())
        crop=next(s for s in manifest['samples'] if s.get('supervision_scope')=='exact_object_crop')
        self.assertEqual(crop['verification_status'],'PSEUDO_LABEL')
        self.assertFalse(crop['is_ground_truth'])
        self.assertEqual(crop['admission_evidence']['local_model_classes'],['bottle'])

    def test_later_same_track_user_class_excludes_earlier_conflicting_pseudo_without_rewriting_it(self):
        store=AdmissionStore(self.root/"cross_frame",allow_training_images=True)
        first=deepcopy(self.candidate);first["track"]["generation"]=first["generation"]
        old=store.admit(self.frame,self.source,first);original=Path(old["manifest_path"]).read_bytes()
        frame=np.roll(self.frame,1,axis=1).copy()
        source={**self.source,"frame_id":3,"sample_id":"f3","timestamp_utc":"2026-12-09T12:00:02Z",
            "source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest()}
        newer=deepcopy(first);newer["source_identity"]=source
        newer["ai_result"].update(source_identity=source,request_id="next_request")
        newer["track"]["source_identity"]=source
        history=deepcopy(newer["temporal_observations"][-1]);history["source_identity"]=source
        newer["temporal_observations"]=[deepcopy(first["temporal_observations"][-1]),history]
        confirmation={"label_source":"User","scope":"object_class_only","explicit":True,"status":"corrected",
            "class_name":"camera","confirmation_id":"actual_synthetic_answer","track_id":newer["track_id"],
            "source_identity":source,"candidate_token":candidate_token(source,newer),"target_id":newer["target_id"],
            "generation":newer["generation"],"presentation_acknowledged":True}
        corrected=store.admit(frame,source,newer,confirmation)
        self.assertEqual(corrected["label_state"],"USER_CLASS_CONFIRMED")
        result=self.export(admission_manifests=[old["manifest_path"],corrected["manifest_path"]])
        manifest=json.loads(Path(result["manifest"]).read_bytes())
        crops=[sample for sample in manifest["samples"] if sample.get("supervision_scope")=="exact_object_crop"]
        self.assertEqual([sample["annotations"][0]["class_name"] for sample in crops],["camera"])
        self.assertEqual(Path(old["manifest_path"]).read_bytes(),original)
    def test_corrupt_crop_or_flags_or_temporal_evidence_rejected(self):
        path=Path(self.admitted["manifest_path"]);original=path.read_bytes()
        for change in ({"human_bbox_verified":True},{"full_image_complete":True},{"temporal_observations":[]},{"target_bbox_in_crop":[0,0,1,1]}):
            record=json.loads(original);record.update(change);path.write_text(json.dumps(record),encoding="utf-8")
            with self.assertRaises(ValueError):self.export()
        path.write_bytes(original);(path.parent/"crop.png").write_bytes(b"broken")
        with self.assertRaises(ValueError):self.export()
    def test_session_overlap_with_human_val_or_test_is_rejected(self):
        # Regenerate valid admitted evidence in the same session as seed val;
        # export must reject leakage even though the crop pixels are different.
        source={**self.source,"session_id":"session_1"};c=json.loads(json.dumps(self.candidate))
        c["source_identity"]=source;c["ai_result"]["source_identity"]=source;c["track"]["source_identity"]=source
        for row in c["temporal_observations"]:row["source_identity"]["session_id"]="session_1"
        record=AdmissionStore(self.root/"overlap_queue",allow_training_images=True).admit(self.frame,source,c)
        with self.assertRaisesRegex(ValueError,"overlaps human"):
            self.export(admission_manifests=[record["manifest_path"]])
    def test_alias_does_not_silently_change_admitted_class(self):
        with self.assertRaisesRegex(ValueError,"already be canonical"):
            self.export(class_aliases={"speaker":"radio"})
    def test_real_training_validator_accepts_export_without_loading_any_model(self):
        from data_collection.Camera.camera_candidate_training import validate_dataset
        result=self.export()
        validated=validate_dataset(result["dataset_yaml"],pilot=True)
        self.assertEqual(validated["split_counts"],{"train":2,"val":1,"test":1})


if __name__=="__main__":unittest.main()
