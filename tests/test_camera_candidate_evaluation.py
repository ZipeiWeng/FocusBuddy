"""Same-frame candidate evaluation uses fake detectors and synthetic originals."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_candidate_evaluation import (
    SharedHandROIPair, category_metric, evaluate_candidate)
from data_collection.Camera.camera_candidate_training import COCO_NAMES, validate_dataset
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.camera_reviewed_training_export import export_reviewed_dataset
from tests.test_camera_reviewed_training_export import selections


def args():
    return SimpleNamespace(conf=.25,iou=.5,imgsz=640,max_det=1000,device="cpu",warmup=0,
        recording_mode="ephemeral",no_preview=True,auto_screenshots=False,pose_fps=0,yolo_fps=0,
        hand_roi=False,screen_roi=False,ai_verification="off")


def detection(name, width, height):
    return {"class_id":0 if name=="person" else 39,"class_name":name,"confidence":.9,
        "bbox_xyxy":[1.,1.,float(width-1),float(height-1)]}


class FakePose:
    def __init__(self, *, reliable=True):
        self.calls=[];self.resets=[];self.closed=False;self.reliable=reliable
    def process(self,frame,meta,full):
        self.calls.append((frame.copy(),deepcopy(meta),deepcopy(full)))
        points=[]
        if self.reliable:
            for identifier,(x,y) in {11:(.3,.2),12:(.6,.2),13:(.3,.4),14:(.6,.4),15:(.3,.6),16:(.6,.6)}.items():
                points.append({"landmark_id":identifier,"pose_index":0,"x":x,"y":y,
                    "analysis_x":x,"analysis_y":y,"visibility":.99,"presence":.99,
                    "reliable":True,"reliability_status":"RELIABLE","reliability_reasons":[]})
        return {"pose":{"status":"OK","pose_count":1,"landmarks":points,"config":{
            "reliability_enabled":True,"source_frame_id":meta["frame_id"],
            "source_session_id":meta["session_id"],"source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest()}},
            "motion":{"camera_motion_status":"WARMUP"}}
    def reset(self,reason):self.resets.append(reason)
    def close(self):self.closed=True


class Detector:
    def __init__(self, *, fail_candidate=False):self.calls=[];self.fail_candidate=fail_candidate
    def __call__(self,model,name,frame,options,*,warmed=False):
        self.calls.append((model,name,frame.copy(),options.conf,options.iou,options.imgsz))
        if self.fail_candidate and model=="V1":
            return {"model_name":name,"inference_status":"ERROR","raw_detections":None,
                "inference_ms":1.,"error":"synthetic_failure","config":{}}
        height,width=frame.shape[:2]
        box=detection("person",width,height)
        if model=="V1":box["bbox_xyxy"]=[2.,2.,float(width-2),float(height-2)]
        return {"model_name":name,"inference_status":"OK","raw_detections":[box],
            "inference_ms":2.,"error":"","config":{"conf":options.conf,"iou":options.iou,"imgsz":options.imgsz}}


def bundle(root):
    chosen=selections(root)
    exported=export_reviewed_dataset(chosen,COCO_NAMES,output_parent=root/"exports",consent=True)
    baseline_file=root/"V0.pt";baseline_file.write_bytes(b"original mock weight bytes")
    baseline=freeze_baseline(baseline_file,root/"models")
    directory=root/"trained";directory.mkdir();checkpoint=directory/"best.pt"
    checkpoint.write_bytes(b"different mock candidate weight bytes")
    value={"schema_version":"camera_trained_candidate_v1","training_completed":True,
        "baseline_manifest":baseline["manifest_path"],"parent_model_sha256":baseline["sha256"],
        "candidate_model_path":str(checkpoint),"candidate_model_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "dataset":validate_dataset(exported["dataset_yaml"],pilot=True)}
    path=directory/"candidate_manifest.json";path.write_text(json.dumps(value),encoding="utf-8")
    return path,exported,baseline,checkpoint


class CandidateEvaluationTests(unittest.TestCase):
    def test_exact_source_pixels_pose_and_roi_are_shared_even_if_candidate_person_box_differs(self):
        pixels=np.arange(120*160*3,dtype=np.uint8).reshape(120,160,3)
        pose=FakePose();detector=Detector()
        pair=SharedHandROIPair({"baseline":"V0","candidate":"V1"},{"baseline":"b.pt","candidate":"c.pt"},
                              args(),"pair-session",inference=detector,pose_pipeline=pose)
        meta={"frame_id":41,"sample_id":"source-sample","timestamp_utc":"2026-12-09T00:00:00Z"}
        output=pair.infer(pixels,meta)
        self.assertEqual(len(pose.calls),1)
        self.assertEqual(len(detector.calls),6)
        np.testing.assert_array_equal(detector.calls[0][2],pixels)
        np.testing.assert_array_equal(detector.calls[1][2],pixels)
        self.assertEqual(pose.calls[0][2]["model_name"],"b.pt")
        self.assertNotEqual(output["full_frame"]["baseline"]["raw_detections"][0]["bbox_xyxy"],
                            output["full_frame"]["candidate"]["raw_detections"][0]["bbox_xyxy"])
        self.assertEqual(len(output["roi_signature"]),2)
        for offset,signature in enumerate(output["roi_signature"]):
            np.testing.assert_array_equal(detector.calls[2+offset][2],detector.calls[4+offset][2])
            x1,y1,x2,y2=signature["roi_xyxy"]
            self.assertEqual(signature["crop_pixel_sha256"],hashlib.sha256(pixels[y1:y2,x1:x2].tobytes()).hexdigest())
        for role in ("baseline","candidate"):
            self.assertEqual(output["hand_roi"][role]["sample_id"],"source-sample")
            self.assertEqual(output["hand_roi"][role]["frame_id"],41)
            self.assertEqual(output["full_frame"][role]["raw_detections"][0]["class_name"],"person")
        self.assertEqual(pose.resets,["INDEPENDENT_SAVED_FRAME"])
        self.assertTrue(all(call[3:]==(.25,.5,640) for call in detector.calls))
        pair.close();self.assertTrue(pose.closed)

    def test_zero_reliable_wrists_means_both_full_frame_fallback_not_no_objects(self):
        pixels=np.zeros((40,60,3),np.uint8);pose=FakePose(reliable=False);detector=Detector()
        pair=SharedHandROIPair({"baseline":"V0","candidate":"V1"},{"baseline":"b","candidate":"c"},args(),
                              "s",inference=detector,pose_pipeline=pose)
        output=pair.infer(pixels,{"frame_id":1,"sample_id":"one"})
        self.assertEqual(len(detector.calls),2);self.assertEqual(output["roi_signature"],[])
        for role in ("baseline","candidate"):
            self.assertEqual(output["hand_roi"][role]["status"],"FULL_FRAME_FALLBACK")
            self.assertEqual(len(output["full_frame"][role]["raw_detections"]),1)

    def test_wrong_shared_pixel_identity_is_rejected_before_any_model_call(self):
        detector=Detector();pose=FakePose()
        pair=SharedHandROIPair({"baseline":"V0","candidate":"V1"},{"baseline":"b","candidate":"c"},args(),
                              "s",inference=detector,pose_pipeline=pose)
        with self.assertRaisesRegex(ValueError,"source identity"):
            pair.infer(np.zeros((40,60,3),np.uint8),{"frame_id":1,"source_frame_sha256":"wrong"})
        self.assertFalse(detector.calls);self.assertFalse(pose.calls)

    def test_category_presence_deduplicates_and_is_not_a_target_box_score(self):
        metric=category_metric(["bottle","bottle","monitor"],["bottle","person"])
        self.assertEqual((metric["true_positive"],metric["false_positive"],metric["false_negative"]),(1,1,1))
        self.assertEqual(metric["precision"],.5);self.assertEqual(metric["recall"],.5)

    def test_offline_run_reads_only_test_split_preserves_raw_and_inputs_and_saves_images_opt_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,exported,baseline,checkpoint=bundle(root)
            before={str(file):file.read_bytes() for file in root.rglob("*") if file.is_file()}
            loaded=[];poses=[];detector=Detector()
            def models(name):loaded.append(name);return "V0" if "baseline" in name else "V1"
            def pose(args,session):value=FakePose(reliable=False);poses.append(value);return value
            result=evaluate_candidate(path,output_parent=root/"results",save_images=True,
                                      model_factory=models,inference=detector,pose_factory=pose)
            summary=json.loads(Path(result["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(len(loaded),2);self.assertEqual(len(poses),1);self.assertTrue(poses[0].closed)
            self.assertEqual(result["test_frames"],1);self.assertEqual(len(detector.calls),2)
            self.assertTrue(summary["only_test_split_processed"])
            self.assertEqual(summary["frame_rows"][0]["truth_classes"],["person"])
            self.assertEqual(summary["metrics"]["baseline"]["true_positive"],1)
            raw=summary["frame_rows"][0]["policies"]["baseline"]["full_frame"]["raw_detections"]
            self.assertEqual(raw[0]["class_name"],"person")
            self.assertEqual(raw[0]["bbox_xyxy"],[1.,1.,31.,23.])
            self.assertEqual(summary["api_calls"],0);self.assertEqual(summary["camera_connections"],0)
            self.assertFalse(summary["final_acceptance_eligible"]);self.assertFalse(summary["live_video_recorded"])
            self.assertEqual(len(list(Path(result["directory"]).glob("images/*.png"))),2)
            for filename,data in before.items():self.assertEqual(Path(filename).read_bytes(),data)

    def test_candidate_hash_or_dataset_test_image_corruption_never_loads_any_model(self):
        for kind in ("weight","image"):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);path,exported,baseline,checkpoint=bundle(root);loaded=[]
                if kind=="weight":checkpoint.write_bytes(b"modified checkpoint")
                else:
                    dataset=Path(exported["directory"])
                    next((dataset/"images"/"test").glob("*.png")).write_bytes(b"modified original")
                with self.assertRaises(ValueError):
                    evaluate_candidate(path,output_parent=root/"out",model_factory=lambda name:loaded.append(name))
                self.assertFalse(loaded);self.assertFalse((root/"out").exists())

    def test_failed_inference_has_no_formal_empty_detection_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path,exported,baseline,checkpoint=bundle(root)
            result=evaluate_candidate(path,output_parent=root/"results",model_factory=lambda name:
                "V0" if "baseline" in name else "V1",inference=Detector(fail_candidate=True),
                pose_factory=lambda options,session:FakePose(reliable=False))
            summary=json.loads(Path(result["summary"]).read_text(encoding="utf-8"))
            row=summary["frame_rows"][0]
            self.assertFalse(row["paired_score_valid"])
            self.assertIsNone(row["policies"]["candidate"]["full_frame"]["raw_detections"])
            self.assertEqual(row["policies"]["candidate"]["full_frame"]["error"],"synthetic_failure")
            for role in ("baseline","candidate"):
                self.assertIsNone(row["policies"][role]["metrics"])
                self.assertEqual(summary["metrics"][role]["scored_frames"],0)
                self.assertIsNone(summary["metrics"][role]["precision"])
            self.assertFalse((Path(result["directory"])/"images").exists())

    def test_cumulative_candidate_uses_verified_parent_chain_but_compares_to_the_same_v0(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);parent,exported,baseline,checkpoint=bundle(root)
            value=json.loads(parent.read_text(encoding="utf-8"))
            next_dir=root/"second_candidate";next_dir.mkdir();next_weights=next_dir/"best.pt"
            next_weights.write_bytes(b"SECOND_SIMULATED_CHECKPOINT_FIXTURE_NOT_REAL_TRAINING")
            value.update(parent_model_sha256=value["candidate_model_sha256"],
                parent_candidate_manifest=str(parent),
                parent_candidate_manifest_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
                candidate_model_path=str(next_weights),candidate_model_sha256=hashlib.sha256(next_weights.read_bytes()).hexdigest())
            path=next_dir/"candidate_manifest.json";path.write_text(json.dumps(value),encoding="utf-8")
            loaded=[]
            result=evaluate_candidate(path,output_parent=root/"results",model_factory=lambda name:
                loaded.append(name) or ("V0" if "baseline" in name else "V1"),inference=Detector(),
                pose_factory=lambda options,session:FakePose(reliable=False))
            summary=json.loads(Path(result["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(summary["baseline_model_sha256"],baseline["sha256"])
            self.assertEqual(summary["candidate_model_sha256"],value["candidate_model_sha256"])
            self.assertEqual(len(loaded),2)
            checkpoint.write_bytes(b"changed ancestor checkpoint")
            with self.assertRaisesRegex(ValueError,"ancestry checkpoint"):
                evaluate_candidate(path,output_parent=root/"rejected",model_factory=lambda name:self.fail("Must fail before loading"))


if __name__=="__main__":unittest.main()
