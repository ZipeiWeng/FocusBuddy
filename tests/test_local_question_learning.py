"""Local/User-only learning with synthetic pixels, no API, devices or training."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.camera_learning_admission import AdmissionStore, candidate_token
from data_collection.Camera.camera_live_learning import LiveLearningCollector
from data_collection.Camera.camera_adaptive_training_export import _read_admissions
from data_collection.Camera.local_question_fallback import CONTRACT, LocalQuestionFallback
from data_collection.Camera.verification_engine import extract_visual_features, appearance_similarity


BOX=[10.2,12.3,40.7,43.8]
TRACK="local-track"; GENERATION="local-generation"
BASE=np.random.default_rng(18).integers(20,230,(60,80,3),dtype=np.uint8)


def frame(number):
    pixels=BASE.copy();pixels[0,0,0]=number
    source={"session_id":"local-session","frame_id":number,"sample_id":"sample-"+str(number),
        "timestamp_utc":f"2026-12-09T12:00:{number:02d}Z","source_frame_sha256":hashlib.sha256(pixels.tobytes()).hexdigest()}
    return pixels,source


def fixture(number=3):
    pixels,source=frame(number);_,origin=frame(1)
    origin={**origin,"request_id":"local_question_123","model":"yolo26m.pt","source_kind":"local_detection"}
    features=extract_visual_features(pixels[12:44,10:41])
    score=appearance_similarity(features,features)
    mapping={"status":"VALIDATED","algorithm":"local_engine_track_continuity_v1",
        **{"current_"+key:value for key,value in source.items()},"current_source_identity":deepcopy(source),
        "anchor_source_identity":{key:origin[key]for key in source},"observed_frame_steps":number,
        "engine_track_id":TRACK,"engine_generation":GENERATION,"anchor_appearance_similarity":score,
        "adjacent_appearance_similarity":score,"appearance_similarity":score}
    local={"status":"detected","class_name":"bottle","confidence":.65,"model_name":"yolo26m.pt",
        "bbox_xyxy":deepcopy(BOX),"visibility":"visible","source_identity":deepcopy(source)}
    target={**source,"local_question_contract":CONTRACT,"origin":"local_question_fallback","source_kind":"local_detection",
        "scope":"question_only","question_only":True,"track_id":TRACK,"generation":GENERATION,"scene_id":"scene",
        "bbox_xyxy":deepcopy(BOX),"source_bbox_xyxy":deepcopy(BOX),"origin_source":origin,
        "tracking_validation":mapping,"local_result":local,"ai_result":None,
        "anchor_visual_features":deepcopy(features),"current_visual_features":deepcopy(features)}
    raw={"class_name":"bottle","confidence":.65,"model_name":"yolo26m.pt","bbox_xyxy":deepcopy(BOX),"source":"full_frame"}
    return pixels,source,target,raw


def candidate_fixture():
    pixels,source,target,raw=fixture();_,previous=frame(2)
    features=target["current_visual_features"]
    history=[{"source_identity":identity,"track_id":TRACK,"scene_id":"scene","bbox_xyxy":deepcopy(BOX),
        "class_name":"bottle","class_evidence":"local_detector","appearance_changed":False,"occluded":False}
        for identity in (previous,source)]
    track={"source_identity":source,"origin_source":target["origin_source"],"track_id":TRACK,"generation":GENERATION,
        "scene_id":"scene","state":"TRACKED","continuity_valid":True,"appearance_changed":False,"occluded":False,
        "tracking_validation":target["tracking_validation"]}
    candidate={key:deepcopy(value)for key,value in target.items()if key in
        ("local_question_contract","origin","source_kind","origin_source","local_result","ai_result","source_bbox_xyxy","anchor_visual_features","current_visual_features")}
    candidate.update(candidate_id=TRACK,target_id=TRACK,track_id=TRACK,generation=GENERATION,scene_id="scene",source_identity=source,
        bbox_xyxy=deepcopy(BOX),visibility="visible",track=track,temporal_observations=history,context_objects=[],
        adjacent_visual_features=deepcopy(features),adjacent_source_identity=previous,
        local_detection_evidence=[{**raw,"source_identity":source}])
    confirmation={"label_source":"User","scope":"object_class_only","explicit":True,"status":"corrected","class_name":"camera",
        "confirmation_id":"user-question","candidate_token":candidate_token(source,candidate),"track_id":TRACK,"target_id":TRACK,
        "generation":GENERATION,"source_identity":source,"presentation_acknowledged":True,"presentation_source_identity":previous,
        "confirmed_origin_source_identity":previous,"live_context_verified":True,"evidence_source":"local_detection",
        "presentation_bbox_xyxy":deepcopy(BOX),"presentation_track_observation":{"source_identity":previous,
            "track_id":TRACK,"generation":GENERATION,"scene_id":"scene","bbox_xyxy":deepcopy(BOX)},
        "local_question_contract":CONTRACT,"original_question_source_identity":{**target["origin_source"],"bbox_xyxy":deepcopy(BOX)}}
    return pixels,source,candidate,confirmation


class LocalAdmissionTests(unittest.TestCase):
    def setUp(self):self.temp=TemporaryDirectory();self.root=Path(self.temp.name)
    def tearDown(self):self.temp.cleanup()
    def store(self,**options):return AdmissionStore(self.root/"queue",allow_training_images=True,**options)

    def test_user_answer_admits_separate_local_evidence_without_any_ai_claim(self):
        pixels,source,candidate,answer=candidate_fixture()
        result=self.store().admit(pixels,source,candidate,answer)
        self.assertEqual(result["status"],"ADMITTED",result)
        self.assertEqual(result["label_state"],"USER_CLASS_CONFIRMED")
        self.assertEqual(result["class_name"],"camera")
        self.assertEqual(result["source_kind"],"local_detection")
        self.assertIsNone(result["ai_evidence"]);self.assertIsNone(result["ai_origin_source_identity"])
        self.assertEqual(result["local_evidence"]["local_result"]["class_name"],"bottle")
        for key in ("training_started","model_weights_modified","bbox_verified","is_ground_truth"):self.assertFalse(result[key])
        self.assertEqual(result["split"],"train");self.assertTrue(result["exclude_from_independent_evaluation"])
        self.assertEqual(len(list(self.root.rglob("*.png"))),1)

    def test_no_answer_is_pending_not_automatic_local_pseudo_training(self):
        pixels,source,candidate,_=candidate_fixture()
        result=self.store().admit(pixels,source,candidate)
        self.assertEqual(result["status"],"PENDING_USER");self.assertIsNone(result["ai_evidence"])
        self.assertEqual(list(self.root.iterdir()),[])

    def test_exact_original_box_source_generation_receipt_and_raw_detection_required(self):
        pixels,source,candidate,answer=candidate_fixture()
        changes=[lambda c,a:a["original_question_source_identity"].update(source_frame_sha256="a"*64),
            lambda c,a:a["original_question_source_identity"].update(bbox_xyxy=[11,12,40,44]),
            lambda c,a:a.update(generation="replacement"),lambda c,a:a.update(presentation_acknowledged=False),
            lambda c,a:c.update(ai_result={"status":"unknown"}),lambda c,a:c.update(local_detection_evidence=[]),
            lambda c,a:c["local_detection_evidence"][0].update(model_name="different"),
            lambda c,a:c["track"]["tracking_validation"].update(engine_generation="replacement")]
        for change in changes:
            c,a=deepcopy(candidate),deepcopy(answer);change(c,a)
            result=self.store().admit(pixels,source,c,a)
            self.assertEqual(result["status"],"REJECTED",result)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_real_descriptors_required_not_unsubstantiated_perfect_similarity(self):
        pixels,source,candidate,answer=candidate_fixture()
        for key in ("anchor_visual_features","current_visual_features","adjacent_visual_features"):
            c=deepcopy(candidate);c[key]={}
            self.assertEqual(self.store().admit(pixels,source,c,answer)["status"],"REJECTED")
        c=deepcopy(candidate);c["anchor_visual_features"]=extract_visual_features(255-pixels[12:44,10:41])
        self.assertEqual(self.store().admit(pixels,source,c,answer)["status"],"REJECTED")

    def test_privacy_quality_context_and_reserved_source_veto_still_apply(self):
        pixels,source,candidate,answer=candidate_fixture()
        for store in (AdmissionStore(self.root/"off"),self.store(logging_mode="ephemeral")):
            self.assertEqual(store.admit(pixels,source,candidate,answer)["status"],"DISABLED")
        reserved=self.store(reserved_source_hashes=[source["source_frame_sha256"]])
        self.assertEqual(reserved.admit(pixels,source,candidate,answer)["reason"],"reserved_validation_or_test_source")
        c=deepcopy(candidate);c["context_objects"]=[{"bbox_xyxy":[20,20,30,30],"class_name":"unknown"}]
        self.assertEqual(self.store().admit(pixels,source,c,answer)["reason"],"other_or_unknown_object_intersects_tight_crop")
        self.assertEqual(self.store().admit(np.zeros_like(pixels),source,candidate,answer)["reason"],"source_pixel_hash_mismatch")
        self.assertEqual(list(self.root.iterdir()),[])

    def test_export_reader_preserves_local_user_branch_and_rejects_ai_upgrade(self):
        pixels,source,candidate,answer=candidate_fixture();admitted=self.store().admit(pixels,source,candidate,answer)
        path=Path(admitted["manifest_path"]);before=path.read_bytes()
        records,_=_read_admissions([str(path)])
        self.assertEqual(records[0][0]["source_kind"],"local_detection");self.assertIsNone(records[0][0]["ai_evidence"])
        self.assertEqual(path.read_bytes(),before)
        changed=json.loads(before);changed.update(label_state="AI_PSEUDO_LABEL",label_source="AI",verification_status="PSEUDO_LABEL")
        path.write_text(json.dumps(changed),encoding="utf-8")
        with self.assertRaises(ValueError):_read_admissions([str(path)])


class LocalLiveLearningTests(unittest.TestCase):
    def setUp(self):self.temp=TemporaryDirectory();self.root=Path(self.temp.name);self.collectors=[]
    def tearDown(self):
        for collector in self.collectors:collector.close()
        self.temp.cleanup()
    def collector(self,**options):
        value=LiveLearningCollector(self.root/"queue",allow_training_images=True,**options);self.collectors.append(value);return value
    def observe(self,collector,number,change=None):
        pixels,source,target,raw=fixture(number)
        if change:change(target,raw)
        collector.observe(pixels,source,{"question_targets":[target]},[raw])
        deadline=time.monotonic()+3;pause=threading.Event()
        while collector.pending_status()["worker_jobs"]and time.monotonic()<deadline:pause.wait(.003)
        return source,target
    def answer(self,source,target):
        return {"applied":True,"status":"corrected","object_class":"camera","question_id":"accepted-question",
            "source_identity":{**target["origin_source"],"bbox_xyxy":deepcopy(BOX)},
            "current_target_presentation":{"presentation_kind":"live_current_target","current_identity":source,
                "target_id":TRACK,"target_generation":GENERATION,"bbox_xyxy":deepcopy(BOX)}}

    def test_combined_local_targets_without_ai_discovery_feed_user_only_training(self):
        collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
        self.assertEqual(collector.store.list_samples(),[])
        collector.record_feedback(self.answer(source,target));self.observe(collector,4)
        samples=collector.store.list_samples();self.assertEqual(len(samples),1,collector.drain_events())
        sample=samples[0];self.assertIsNone(sample["ai_evidence"])
        self.assertEqual((sample["label_source"],sample["class_name"]),("User","camera"))
        self.assertFalse(sample["training_started"])

    def test_wrong_original_source_or_replacement_never_reuses_answer(self):
        for mode in ("origin","generation","receipt"):
            collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
            answer=self.answer(source,target)
            if mode=="origin":answer["source_identity"]["source_frame_sha256"]="a"*64
            if mode=="receipt":answer["current_target_presentation"]["presentation_kind"]="frozen_source_card"
            self.observe(collector,4,lambda obj,raw:obj.update(generation="replacement")if mode=="generation"else None)
            collector.record_feedback(answer)
            deadline=time.monotonic()+3;pause=threading.Event()
            while collector.pending_status()["worker_jobs"]and time.monotonic()<deadline:pause.wait(.003)
            self.assertEqual(collector.store.list_samples(),[])

    def test_missing_actual_features_or_raw_cannot_collect_user_crop(self):
        collector=self.collector();self.observe(collector,2)
        source,target=self.observe(collector,3,lambda obj,raw:obj.update(current_visual_features={}))
        collector.record_feedback(self.answer(source,target))
        self.observe(collector,4,lambda obj,raw:obj.update(current_visual_features={}))
        self.assertEqual(collector.store.list_samples(),[])
        self.assertTrue(any("descriptor"in e.get("reason","")for e in collector.drain_events()))

    def test_ephemeral_keeps_learning_disabled_after_accepted_answer(self):
        collector=self.collector(logging_mode="ephemeral");source,target=self.observe(collector,2)
        collector.record_feedback(self.answer(source,target));self.observe(collector,3)
        self.assertEqual(list(self.root.iterdir()),[])

    def test_confirmed_suppression_does_not_lose_the_exact_cached_source_sample(self):
        collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
        fallback=LocalQuestionFallback();fallback.mark_confirmed(TRACK,GENERATION)
        collector.record_feedback(self.answer(source,target))
        pixels,later=frame(4);collector.observe(pixels,later,{"question_targets":[]},[])
        deadline=time.monotonic()+3;pause=threading.Event()
        while collector.pending_status()["worker_jobs"]and time.monotonic()<deadline:pause.wait(.003)
        samples=collector.store.list_samples();self.assertEqual(len(samples),1,collector.drain_events())
        self.assertEqual(samples[0]["source_identity"],source)
        self.assertNotEqual(samples[0]["source_identity"],later)
        self.assertIsNone(samples[0]["ai_evidence"])
        self.assertEqual(collector._local_pending,{})

    def test_cached_feedback_is_idempotent_and_never_uses_expired_or_replaced_object(self):
        collector=self.collector();self.observe(collector,2);source,target=self.observe(collector,3)
        answer=self.answer(source,target);collector.record_feedback(answer);collector.record_feedback(answer)
        deadline=time.monotonic()+3;pause=threading.Event()
        while collector.pending_status()["worker_jobs"]and time.monotonic()<deadline:pause.wait(.003)
        self.assertEqual(len(collector.store.list_samples()),1)
        for mode in ("expired","absent","replaced","camera_lost","scene"):
            other=self.collector();self.observe(other,2);source,target=self.observe(other,3)
            if mode=="expired":
                other._local_pending[(TRACK,GENERATION)]["created"]-=4
            elif mode=="camera_lost":other.observe(None,source,{},[])
            elif mode=="absent":
                pixels,later=frame(4);other.observe(pixels,later,{"question_targets":[]},[])
            else:self.observe(other,4,lambda obj,raw:obj.update(**({"generation":"replacement"}if mode=="replaced"else {"scene_id":"new-scene"})))
            with patch.object(other.store,"admit",side_effect=AssertionError("An old object cannot be admitted")):
                other.record_feedback(self.answer(source,target));pause.wait(.015)
            self.assertEqual(other.pending_status()["worker_jobs"],0)

    def test_cache_is_consent_gated_and_has_explicit_memory_bounds(self):
        collector=self.collector();self.observe(collector,2);self.observe(collector,3)
        self.assertLessEqual(len(collector._local_pending),8)
        self.assertLessEqual(sum(v["frame"].nbytes for v in collector._local_pending.values()),8*1024*1024)
        disabled=self.collector(logging_mode="ephemeral");self.observe(disabled,2);self.observe(disabled,3)
        self.assertEqual(disabled._local_pending,{})


if __name__=="__main__":unittest.main()
