"""Sparse review preparation/export with synthetic existing PNGs, no GUI/API."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime,timedelta,timezone
from unittest.mock import patch

import cv2
import numpy as np

from scripts.prepare_live_pipeline_review import prepare,export,TARGET_SECONDS
from data_collection.Camera.evaluate_live_pipeline import EVIDENCE_FIELDS,_references
from data_collection.Camera.verification_independent_review import save_object,mark_complete


class PrepareLiveReviewTests(unittest.TestCase):
    def completed_review(self,root):
        run,_=self.make_run(root)
        directory=Path(prepare(run,root/"reviews")["directory"])
        save_object(directory,"F01",[1,2,15,20],"cell phone",reviewer="human-tester")
        mark_complete(directory,"F01",confirmed=True,reviewer="human-tester")
        path=directory/"independent_ground_truth.json"
        return directory,path,json.loads(path.read_text(encoding="utf-8"))

    def legacy_time(self,value,seconds=.00001):
        stamp=datetime.fromisoformat(value["sources"][0]["completeness_at_utc"])
        value["audit"][-1]["at_utc"]=(stamp+timedelta(seconds=seconds)).isoformat()

    def test_complete_uses_one_identical_timestamp_for_record_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,path,_=self.completed_review(Path(temp))
            stamp=(datetime.now(timezone.utc)+timedelta(seconds=1)).isoformat()
            with patch("data_collection.Camera.verification_independent_review._stamp",return_value=stamp) as clock:
                mark_complete(directory,"F01",confirmed=True,reviewer="human-tester")
            clock.assert_called_once_with()
            value=json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(value["sources"][0]["completeness_at_utc"],value["audit"][-1]["at_utc"])
            result=export(directory,Path(temp)/"references.json")
            self.assertEqual(result["reference_count"],1)

    def test_legacy_microsecond_delta_is_audited_without_rewriting_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,path,value=self.completed_review(root)
            self.legacy_time(value);path.write_text(json.dumps(value),encoding="utf-8")
            before=path.read_bytes();export(directory,root/"references.json")
            result=json.loads((root/"references.json").read_text(encoding="utf-8"))
            proof=result["references"][0]["completeness_audit_validation"]
            self.assertEqual(proof["method"],"legacy_successive_timestamp_compatibility")
            self.assertAlmostEqual(proof["delta_seconds"],.00001)
            self.assertEqual(path.read_bytes(),before)

    def test_legacy_audit_cannot_borrow_another_source_or_reviewer(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,path,original=self.completed_review(root)
            for field,value in (("source_id","F02"),("reviewer","someone-else")):
                payload=deepcopy(original);self.legacy_time(payload);payload["audit"][-1][field]=value
                path.write_text(json.dumps(payload),encoding="utf-8")
                with self.subTest(field=field),self.assertRaises(ValueError):export(directory,root/(field+".json"))

    def test_large_or_negative_completion_clock_delta_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,path,original=self.completed_review(root)
            for index,delta in enumerate((-.00001,.051,1.,60.)):
                payload=deepcopy(original);self.legacy_time(payload,delta)
                path.write_text(json.dumps(payload),encoding="utf-8")
                with self.subTest(delta=delta),self.assertRaises(ValueError):export(directory,root/(str(index)+".json"))

    def test_out_of_order_audit_or_later_object_edit_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,path,original=self.completed_review(root)
            for mode in ("out_of_order","later_edit"):
                payload=deepcopy(original);self.legacy_time(payload)
                later=(datetime.fromisoformat(payload["audit"][-1]["at_utc"])+timedelta(seconds=1)).isoformat()
                if mode=="out_of_order":payload["audit"][0]["at_utc"]=later
                else:payload["audit"].append({"action":"save_object","after":payload["sources"][0]["objects"][0],"at_utc":later})
                path.write_text(json.dumps(payload),encoding="utf-8")
                with self.subTest(mode=mode),self.assertRaises(ValueError):export(directory,root/(mode+".json"))

    def test_legacy_confirmation_needs_actual_matching_saved_object_evidence(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,path,original=self.completed_review(root)
            for mode in ("missing_save","changed_object"):
                payload=deepcopy(original);self.legacy_time(payload)
                if mode=="missing_save":payload["audit"]=payload["audit"][-1:]
                else:payload["sources"][0]["objects"][0]["class_name"]="keyboard"
                path.write_text(json.dumps(payload),encoding="utf-8")
                with self.subTest(mode=mode),self.assertRaises(ValueError):export(directory,root/(mode+".json"))

    def make_run(self,root):
        run=root/"run";media=run/"camera_test_media"/"recording";media.mkdir(parents=True)
        evidence=run/"verification"/"controlled";evidence.mkdir(parents=True)
        snapshots=[];rows=[]
        for i,seconds in enumerate(range(0,120,10),1):
            pixels=np.full((24,32,3),i*15,np.uint8)
            ok,encoded=cv2.imencode(".png",pixels);self.assertTrue(ok)
            name=f"frame{i}.png";(media/name).write_bytes(encoded.tobytes())
            png_hash=hashlib.sha256(encoded.tobytes()).hexdigest();pixel_hash=hashlib.sha256(pixels.tobytes()).hexdigest()
            stamp=f"2099-01-01T00:{seconds//60:02d}:{seconds%60:02d}Z"
            identity={"session_id":"s","frame_id":i,"sample_id":f"p{i}","timestamp_utc":stamp,"source_frame_sha256":pixel_hash}
            current={**identity,"contract":"local_then_ai_current_frame_v1","local_predictions":[],
                "effective_predictions":[{"class_name":"DO_NOT_PREFILL_AI_LABEL","bbox_xyxy":[1,1,10,10]}]}
            rows.append({"schema_version":"camera_verification_v1",**{key:identity[key] for key in
                ("session_id","frame_id","sample_id","timestamp_utc")},"event_type":"observation",
                "status":"unavailable" if i%2 else "enabled","evidence_json":json.dumps({"current_predictions":current})})
            snapshots.append({**{key:identity[key] for key in ("session_id","frame_id","sample_id","timestamp_utc")},
                "status":"OK","original":{"path":name,"png_sha256":png_hash,"pixels_sha256":pixel_hash,"size":[32,24]}})
        (media/"manifest.json").write_text(json.dumps({"closed":True,"snapshots":snapshots}),encoding="utf-8")
        with (evidence/"camera_verification_v1_2099-01-01.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=EVIDENCE_FIELDS);writer.writeheader();writer.writerows(rows)
        return run,media

    def test_prepare_selects_predeclared_times_not_ai_success_and_starts_blank(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run,_=self.make_run(root)
            result=prepare(run,root/"reviews");directory=Path(result["directory"])
            ground=json.loads((directory/"independent_ground_truth.json").read_text(encoding="utf-8"))
            plan=json.loads((directory/"selection_plan.json").read_text(encoding="utf-8"))
            self.assertEqual([source["frame_id"] for source in ground["sources"]],[2,3,5,6,8,9,11,12])
            self.assertEqual(plan["predeclared_target_seconds"],list(TARGET_SECONDS))
            self.assertEqual(ground["purpose"],"live_pipeline_evaluation")
            self.assertIsNone(ground["class_scope"])
            self.assertTrue(all(source["objects"]==[] and source["complete"] is False for source in ground["sources"]))
            self.assertNotIn("DO_NOT_PREFILL_AI_LABEL",json.dumps(ground))
            self.assertTrue((directory/"originals_contact_sheet.png").is_file())
            blank=export(directory,root/"blank_references.json")
            self.assertEqual((blank["reference_count"],blank["excluded_count"]),(0,8))

    def test_export_requires_human_completeness_and_preserves_uncertainty(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run,_=self.make_run(root)
            directory=Path(prepare(run,root/"reviews")["directory"])
            save_object(directory,"F01",[1,2,15,20],"cell phone",reviewer="human-tester")
            save_object(directory,"F01",[16,2,30,20],None,visibility="uncertain",reviewer="human-tester")
            save_object(directory,"F01",[1,3,14,21],"camera",visibility="occluded",reviewer="human-tester")
            before=export(directory,root/"before.json");self.assertEqual(before["reference_count"],0)
            mark_complete(directory,"F01",confirmed=True,reviewer="human-tester")
            result=export(directory,root/"after.json");self.assertEqual(result["reference_count"],1)
            payload=json.loads((root/"after.json").read_text(encoding="utf-8"));reference=payload["references"][0]
            self.assertEqual(reference["source"],"human");self.assertTrue(reference["frame_complete"])
            self.assertEqual([item["visibility"] for item in reference["objects"]],["visible","uncertain","occluded"])
            self.assertEqual(len(_references(payload)),1)
            with self.assertRaises(FileExistsError):export(directory,root/"after.json")

    def test_explicitly_human_completed_empty_frame_is_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run,_=self.make_run(root)
            directory=Path(prepare(run,root/"reviews")["directory"])
            mark_complete(directory,"F01",confirmed=True,reviewer="human-tester")
            result=export(directory,root/"empty_complete.json")
            self.assertEqual((result["reference_count"],result["excluded_count"]),(1,7))
            payload=json.loads((root/"empty_complete.json").read_text(encoding="utf-8"))
            reference=next(iter(_references(payload).values()))
            self.assertEqual(reference["truth"],[])
            self.assertTrue(reference["complete_for_extra_false_positives"])

    def test_tampered_png_or_source_identity_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run,media=self.make_run(root)
            path=media/"manifest.json";manifest=json.loads(path.read_text())
            manifest["snapshots"][1]["sample_id"]="wrong"
            path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):prepare(run,root/"reviews")
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);run,_=self.make_run(root)
            directory=Path(prepare(run,root/"reviews")["directory"])
            (directory/"originals/F01.png").write_bytes(b"corrupt")
            with self.assertRaises(ValueError):export(directory,root/"references.json")


if __name__=="__main__":unittest.main()
