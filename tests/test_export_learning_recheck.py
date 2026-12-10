"""Synthetic local export tests; no camera, API, model loading or cloud access."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from scripts.export_learning_recheck import export, validate_inputs


def write(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False),encoding="utf-8")


def fixture(root):
    root=Path(root);recording=root/"recording";recording.mkdir()
    original=recording/"live_trial";original.mkdir()
    recheck=root/"recheck";recheck.mkdir();trial=recheck/"offline_trial";trial.mkdir()
    sources,attempts,old_records,new_records=[],[],[],[]
    for number in range(1,5):
        image=np.full((80,100,3),number*30,np.uint8)
        ok,encoded=cv2.imencode(".png",image);assert ok
        data=encoded.tobytes();name=f"original_{number}.png"
        (original/name).write_bytes(data);(trial/name).write_bytes(data)
        identity={"session_id":"one-session","frame_id":number*10,"sample_id":f"sample-{number}",
            "timestamp_utc":f"2099-01-01T00:00:{number*10:02d}Z","source_frame_sha256":hashlib.sha256(image.tobytes()).hexdigest()}
        raw=[{"class_name":"tv","confidence":.8,"bbox_xyxy":[10,10,70,70]}]
        source={**identity,"image_path":name,"image_sha256":hashlib.sha256(data).hexdigest(),"frame_width":100,"frame_height":80,
            "raw_yolo":{"model_name":"synthetic-yolo","inference_status":"OK","inference_ms":1.,"raw_detections":raw,"config":{"conf":.25}},
            "all_local_detections":raw}
        expected={**identity,"source_id":str(number),"image_path":name,"image_sha256":source["image_sha256"],
            "frame_width":100,"frame_height":80,"original_request_id":f"old-request-{number}"}
        objects=[{"object_class":"monitor","visibility":"visible","uncertainty":.1,"source_bbox_xyxy":[10,10,70,70],
            "source_session_id":identity["session_id"],"source_frame_id":identity["frame_id"],"source_sample_id":identity["sample_id"],
            "source_frame_sha256":identity["source_frame_sha256"]},
            {"object_class":None,"candidate_class":"cell phone","visibility":"uncertain","uncertainty":.8,"source_bbox_xyxy":None}]
        result={"status":"ambiguous","observed_objects":objects,"annotation_transport_status":"valid","schema_validated":True,
            "response_status":"completed","model":"fixture-ai","latency_ms":400000.,"usage":{"input_tokens":100,"output_tokens":10},"estimated_cost_usd":.001}
        attempt={**identity,"source_id":str(number),"request_id":f"new-request-{number}","structured_result_usable":True}
        event={**identity,"source_id":str(number),"request_id":attempt["request_id"],"original_request_id":expected["original_request_id"],
            "result":result,"scene_annotation":{**identity,"source_id":str(number),"request_id":attempt["request_id"],
                "image_scope":"full_frame","result":deepcopy(result),"observed_objects":deepcopy(objects)}}
        comparison=np.full((120,640,3),number*40,np.uint8)
        ok,encoded=cv2.imencode(".png",comparison);assert ok
        comparison_name=f"comparison_{number}.png";(trial/comparison_name).write_bytes(encoded.tobytes())
        old_records.append({"request_id":expected["original_request_id"],"source_status":"AVAILABLE","source":deepcopy(source),
            "event":{**identity,"request_id":expected["original_request_id"],"result":{"status":"unavailable","error_code":"network_error"}}})
        new_records.append({"request_id":attempt["request_id"],"source_status":"AVAILABLE","source":source,"event":event,
            "comparison":{"image_path":comparison_name,"image_sha256":hashlib.sha256(encoded.tobytes()).hexdigest(),
                "source_frame_id":identity["frame_id"],"ai_request_source_frame_id":identity["frame_id"]}})
        sources.append(expected);attempts.append(attempt)
    write(original/"manifest.json",{"records":old_records})
    write(trial/"manifest.json",{"records":list(reversed(new_records))})
    write(recheck/"run_plan.json",{"schema_version":"learning_saved_frame_recheck_v1","run_id":"test-run","source_trial":str(original),
        "source_manifest_sha256":hashlib.sha256((original/"manifest.json").read_bytes()).hexdigest(),"sources":sources})
    write(recheck/"run_summary_test.json",{"schema_version":"learning_saved_frame_recheck_v1","run_id":"test-run","attempts":attempts,
        "trial":{"directory":str(trial),"manifest_path":str(trial/"manifest.json")},"lifetime_cost_or_reservations_usd":.004})
    media=recording/"camera_test_media/session";media.mkdir(parents=True)
    (media/"preview.avi").write_bytes(b"Historical video must never be opened or copied")
    write(media/"manifest.json",{"video_path":"preview.avi","video_content":"historical_live_preview","encoded_duration_seconds":120.})
    return recording,recheck,trial


class LearningRecheckExportTests(unittest.TestCase):
    def test_exports_four_same_frame_pairs_full_json_and_decodable_labelled_slideshow(self):
        with tempfile.TemporaryDirectory() as tmp:
            recording,recheck,trial=fixture(tmp)
            before={str(p):p.read_bytes() for directory in (recording,recheck) for p in directory.rglob("*") if p.is_file()}
            titles=[];original_text=cv2.putText
            def text(image,title,*args,**kwargs):titles.append(title);return original_text(image,title,*args,**kwargs)
            with patch.object(cv2,"putText",side_effect=text):
                result=export(recording,recheck,Path(tmp)/"exports",fps=5.)
            output=Path(result["directory"])
            self.assertEqual(result["duration_seconds"],16.)
            self.assertEqual(len(list(output.glob("*_original.png"))),4)
            self.assertEqual(len(list(output.glob("*_comparison.png"))),4)
            self.assertEqual(len(list(output.glob("*.avi"))),1)
            self.assertIn("OFFLINE SOURCE-FRAME REVIEW | NOT LIVE",titles)
            with Path(result["frames_csv"]).open(encoding="utf-8-sig",newline="") as stream:rows=list(csv.DictReader(stream))
            self.assertEqual([r["frame_id"] for r in rows],["10","20","30","40"])
            self.assertEqual(json.loads(rows[0]["local_raw_detections_json"])[0]["class_name"],"tv")
            self.assertEqual(json.loads(rows[0]["ai_observations_json"])[0]["object_class"],"monitor")
            self.assertIsNone(json.loads(rows[0]["ai_observations_json"])[1]["source_bbox_xyxy"])
            manifest=json.loads(Path(result["manifest"]).read_text(encoding="utf-8"))
            self.assertFalse(manifest["accuracy_computed"])
            self.assertTrue(manifest["historical_live_ai_all_unavailable"])
            self.assertFalse(manifest["slideshow"]["live_video"])
            self.assertEqual(manifest["slideshow"]["encoded_frames"],80)
            self.assertFalse(manifest["historical_video_references"][0]["copied"])
            self.assertEqual(manifest["new_api_calls"],0)
            self.assertEqual(before,{str(p):p.read_bytes() for directory in (recording,recheck) for p in directory.rglob("*") if p.is_file()})

    def test_wrong_source_identity_or_comparison_hash_refuses_before_export(self):
        for field in ("sample_id","comparison_sha"):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as tmp:
                recording,recheck,trial=fixture(tmp)
                path=trial/"manifest.json";payload=json.loads(path.read_text())
                if field=="sample_id":payload["records"][0]["source"]["sample_id"]="other-frame"
                else:payload["records"][0]["comparison"]["image_sha256"]="0"*64
                write(path,payload)
                with self.assertRaises(ValueError):export(recording,recheck,Path(tmp)/"exports")
                self.assertFalse((Path(tmp)/"exports").exists())

    def test_different_object_origin_and_failed_structured_result_are_not_exported(self):
        for field in ("object_origin","schema"):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as tmp:
                recording,recheck,trial=fixture(tmp)
                path=trial/"manifest.json";payload=json.loads(path.read_text())
                event=payload["records"][0]["event"]
                if field=="object_origin":
                    event["result"]["observed_objects"][0]["source_frame_id"]=999
                    event["scene_annotation"]["observed_objects"]=deepcopy(event["result"]["observed_objects"])
                else:event["result"]["schema_validated"]=False
                write(path,payload)
                with self.assertRaises(ValueError):validate_inputs(recording,recheck)

    def test_exports_are_unique_and_inputs_outside_recording_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            recording,recheck,trial=fixture(tmp)
            first=export(recording,recheck,Path(tmp)/"exports",seconds_per_source=.2,fps=5.)
            second=export(recording,recheck,Path(tmp)/"exports",seconds_per_source=.2,fps=5.)
            self.assertNotEqual(first["directory"],second["directory"])
            with self.assertRaises(ValueError):validate_inputs(Path(tmp)/"another",recheck)


if __name__=="__main__":unittest.main()
