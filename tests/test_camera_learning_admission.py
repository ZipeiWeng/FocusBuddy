"""Synthetic pixels/proposals only; no devices, AI calls or training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from data_collection.Camera.camera_learning_admission import AdmissionStore, candidate_token


def fixture():
    frame=np.random.default_rng(12).integers(20,230,(60,80,3),dtype=np.uint8)
    source=dict(session_id="s1",frame_id=2,sample_id="f2",timestamp_utc="2026-12-09T12:00:01Z",
        source_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest())
    older={**source,"frame_id":1,"sample_id":"f1","timestamp_utc":"2026-12-09T12:00:00Z","source_frame_sha256":"a"*64}
    box=[10.2,12.3,40.7,43.8]
    history=[dict(source_identity=v,track_id="track",scene_id="scene",bbox_xyxy=box,class_name="speaker",appearance_changed=False,occluded=False) for v in (older,source)]
    candidate=dict(candidate_id="candidate",track_id="track",scene_id="scene",source_identity=source,bbox_xyxy=box,visibility="visible",
        ai_result=dict(response_status="completed",schema_validated=True,annotation_transport_status="valid",status="ambiguous",model="synthetic",
            request_id="request",object_class="speaker",uncertainty=.01,source_identity=source),
        track=dict(source_identity=source,track_id="track",scene_id="scene",state="TRACKED",generation=1,continuity_valid=True,appearance_changed=False,occluded=False),
        temporal_observations=history,context_objects=[],target_id="target",generation=1)
    return frame,source,candidate


class AdmissionTests(unittest.TestCase):
    def setUp(self): self.temp=TemporaryDirectory();self.root=Path(self.temp.name);self.frame,self.source,self.candidate=fixture()
    def tearDown(self):self.temp.cleanup()
    def store(self,**kwargs):return AdmissionStore(self.root/"admission",allow_training_images=True,**kwargs)
    def reply(self,name="camera"):
        return dict(label_source="User",scope="object_class_only",explicit=True,status="corrected",class_name=name,confirmation_id="answer",
            track_id="track",source_identity=self.source,candidate_token=candidate_token(self.source,self.candidate),target_id="target",generation=1,presentation_acknowledged=True)
    def test_high_confidence_object_in_global_ambiguous_scene_is_pseudo_crop_not_gt(self):
        result=self.store().admit(self.frame,self.source,self.candidate)
        self.assertEqual(result["status"],"ADMITTED");self.assertEqual(result["label_state"],"AI_PSEUDO_LABEL")
        self.assertFalse(result["human_bbox_verified"]);self.assertFalse(result["full_image_complete"]);self.assertFalse(result["is_ground_truth"])
        self.assertFalse(result["training_started"]);self.assertEqual(result["split"],"train")
        crop=self.frame[12:44,10:41]
        self.assertEqual(result["exact_crop_pixel_hash"],hashlib.sha256(crop.tobytes()).hexdigest())
        self.assertTrue(np.allclose(result["target_bbox_in_crop"],[.2,.3,30.7,31.8]))
        self.assertFalse((Path(result["record_directory"])/"full_frame.png").exists())
    def test_no_consent_and_ephemeral_never_write(self):
        for store in (AdmissionStore(self.root/"off"),self.store(logging_mode="ephemeral")):
            self.assertEqual(store.admit(self.frame,self.source,self.candidate)["status"],"DISABLED")
        self.assertEqual(list(self.root.iterdir()),[])
    def test_low_uncertainty_alone_cannot_override_bad_source_track_quality_or_overlap(self):
        changes=[lambda c:c["ai_result"].update(response_status="incomplete"),lambda c:c["ai_result"].update(source_identity={**self.source,"source_frame_sha256":"b"*64}),
            lambda c:c["track"].update(appearance_changed=True),lambda c:c.update(temporal_observations=c["temporal_observations"][-1:]),
            lambda c:c.update(context_objects=[dict(bbox_xyxy=[20,20,30,30],class_name="unknown")]),lambda c:c.update(bbox_xyxy=[-1,2,4,8])]
        for change in changes:
            candidate=deepcopy(self.candidate);change(candidate)
            self.assertEqual(self.store().admit(self.frame,self.source,candidate)["status"],"REJECTED")
        self.assertEqual(self.store().admit(np.zeros_like(self.frame),self.source,self.candidate)["status"],"REJECTED")
        blank=np.zeros_like(self.frame);source={**self.source,"source_frame_sha256":hashlib.sha256(blank.tobytes()).hexdigest()}
        candidate=deepcopy(self.candidate);candidate["source_identity"]=source;candidate["ai_result"]["source_identity"]=source
        candidate["track"]["source_identity"]=source;candidate["temporal_observations"][-1]["source_identity"]=source
        self.assertEqual(self.store().admit(blank,source,candidate)["reason"],"insufficient_measured_crop_quality")
    def test_uncertain_or_conflicting_class_needs_user_but_user_does_not_verify_bbox(self):
        self.candidate["ai_result"]["uncertainty"]=.7
        self.assertEqual(self.store().admit(self.frame,self.source,self.candidate)["status"],"PENDING_USER")
        result=self.store().admit(self.frame,self.source,self.candidate,self.reply())
        self.assertEqual(result["label_state"],"USER_CLASS_CONFIRMED");self.assertEqual(result["class_name"],"camera")
        self.assertFalse(result["bbox_verified"]);self.assertFalse(result["annotation_complete"])
    def test_user_answer_requires_same_target_generation_source_and_actual_ack(self):
        for changed in ({"generation":2},{"target_id":"other"},{"presentation_acknowledged":False},{"label_source":"AI"},{"candidate_token":"wrong"}):
            self.assertEqual(self.store().admit(self.frame,self.source,self.candidate,{**self.reply(),**changed})["status"],"REJECTED")
    def test_exact_duplicate_and_user_correction_snapshot_preserve_original_history(self):
        store=self.store();first=store.admit(self.frame,self.source,self.candidate);path=Path(first["manifest_path"]);original=path.read_bytes()
        self.assertEqual(store.admit(self.frame,self.source,self.candidate)["status"],"DUPLICATE")
        store.admit(self.frame,self.source,self.candidate,self.reply())
        snapshot=store.snapshot_train_queue(self.root/"exports")
        self.assertEqual(snapshot["sample_count"],1);self.assertEqual(snapshot["samples"][0]["class_name"],"camera")
        self.assertEqual(path.read_bytes(),original);self.assertEqual(len(store.list_samples()),2)
    def test_reserved_test_sources_and_tampered_crops_reject(self):
        self.assertEqual(self.store(reserved_source_hashes=[self.source["source_frame_sha256"]]).admit(self.frame,self.source,self.candidate)["status"],"REJECTED")
        store=self.store();result=store.admit(self.frame,self.source,self.candidate)
        (Path(result["record_directory"])/"crop.png").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):store.list_samples()
    def test_training_sequence_identity_is_explicit_not_a_fake_live_track(self):
        self.candidate["track"].update(state="SOURCE_MATCHED",identity_scope="training_source_sequence")
        result=self.store().admit(self.frame,self.source,self.candidate)
        self.assertEqual(result["track_identity_scope"],"training_source_sequence")
    def test_uuid_generation_is_preserved_without_cast_and_bool_is_rejected(self):
        self.candidate["generation"]="c4100f77f16b44a3ba27b6f45a4483fc"
        self.candidate["track"]["generation"]=self.candidate["generation"]
        reply=self.reply();reply["generation"]=self.candidate["generation"]
        result=self.store().admit(self.frame,self.source,self.candidate,reply)
        self.assertEqual(result["label_state"],"USER_CLASS_CONFIRMED")
        self.assertEqual(result["user_class_confirmation"]["generation"],self.candidate["generation"])
        self.candidate["generation"]=True;self.candidate["track"]["generation"]=True;reply["generation"]=True
        self.assertEqual(self.store().admit(self.frame,self.source,self.candidate,reply)["status"],"REJECTED")
    def test_old_ai_origin_requires_complete_current_mapping_and_preserves_both_identities(self):
        old=deepcopy(self.candidate["temporal_observations"][0]["source_identity"])
        self.candidate["ai_result"]["source_identity"]=old
        self.candidate["track"].update(origin_source=old,generation=1,tracking_validation={
            **{"current_"+k:v for k,v in self.source.items()},"status":"VALIDATED","observed_frame_steps":2,"appearance_similarity":.95})
        store=self.store();result=store.admit(self.frame,self.source,self.candidate)
        self.assertEqual(result["status"],"ADMITTED")
        self.assertEqual(result["ai_origin_source_identity"],old)
        self.assertEqual(result["source_identity"],self.source)
        reply={**self.reply(),"source_identity":self.source,"confirmed_origin_source_identity":old,"live_context_verified":True,"presentation_source_identity":old}
        result=store.admit(self.frame,self.source,self.candidate,reply)
        self.assertEqual(result["label_state"],"USER_CLASS_CONFIRMED")
        self.candidate["track"]["tracking_validation"]["current_source_frame_sha256"]="b"*64
        self.assertEqual(store.admit(self.frame,self.source,self.candidate)["status"],"REJECTED")


if __name__=="__main__":unittest.main()
