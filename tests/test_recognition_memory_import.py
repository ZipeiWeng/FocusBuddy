"""Human correction import tests, with synthetic pictures only; no training/API."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_memory_cli import main


class SceneReviewMemoryImportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.review=self.root/"review";self.review.mkdir()
        self.image=np.random.default_rng(3).integers(0,256,(40,60,3),dtype=np.uint8)
        _,png=cv2.imencode(".png",self.image);data=png.tobytes();(self.review/"original.png").write_bytes(data)
        self.source={"source_id":"A","session_id":"source-session","frame_id":42,"sample_id":"original-sample",
            "timestamp_utc":"2026-12-08T00:00:00Z","image_path":"original.png",
            "image_sha256":hashlib.sha256(data).hexdigest(),"source_frame_sha256":hashlib.sha256(self.image.tobytes()).hexdigest(),
            "frame_width":60,"frame_height":40,"ground_truth_objects":[],"manual_ground_truth_complete":False}
        self.review_data={"schema_version":"verification_scene_review_v1","sources":[self.source],"candidates":[]}
        self.labels={"schema_version":"verification_scene_review_v1","labels":{},"audit":[]}
        for index,(name,box) in enumerate((("laptop",[1,2,20,20]),("dji osmo pocket 4p",[22,2,35,20]),
                                          ("no_object",[36,2,45,20]),("uncertain",[46,2,58,20])),1):
            identifier=f"A{index}"
            self.review_data["candidates"].append({"candidate_id":identifier,"source_id":"A","bbox_xyxy":box,"origin":"local_ai_union"})
            self.labels["labels"][identifier]={"label":name,"object_name":name,"reviewer":"user_gui","source":"human",
                "source_image_sha256":self.source["image_sha256"],"source_frame_sha256":self.source["source_frame_sha256"],
                "bbox_xyxy":box,"reviewed_at_utc":"2026-12-08T01:00:00Z"}
        self.write()
        self.store=RecognitionMemory(self.root/"memory")

    def write(self):
        for name,value in (("review_manifest.json",self.review_data),("human_labels.json",self.labels)):
            (self.review/name).write_text(json.dumps(value),encoding="utf-8")

    def test_human_answers_become_canonical_metadata_not_ai_or_training(self):
        before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.review.iterdir()}
        result=self.store.import_scene_review(self.review)
        self.assertEqual(result["imported_count"],2);self.assertEqual(len(result["skipped"]),2)
        records=self.store.list_records()
        self.assertEqual({r["object_class"] for r in records},{"monitor","camera"})
        self.assertEqual({r["original_user_name"] for r in records},{"laptop","dji osmo pocket 4p"})
        for record in records:
            self.assertEqual(record["verification_status"],"USER_CONFIRMED")
            self.assertEqual(record["label_source"],"User")
            self.assertFalse(record["bbox_verified"]);self.assertFalse(record["annotation_complete"])
            self.assertFalse(record["is_ai_pseudo_label"]);self.assertFalse(record["training_started"])
            self.assertEqual(record["source_frame_sha256"],self.source["source_frame_sha256"])
            self.assertEqual(record["original_evidence"]["human_label"]["source"],"human")
            self.assertTrue(record["visual_features"]["thumbnail"])
        self.assertFalse(result["images_saved"]);self.assertEqual(self.store.list_training_samples(),[])
        self.assertEqual(list(self.store.directory.rglob("*.png")),[])
        self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.review.iterdir()})

    def test_reimport_is_idempotent_and_does_not_undo_later_user_correction(self):
        first=self.store.import_scene_review(self.review);identifier=first["imported"][0]["record_id"]
        self.store.correct(identifier,"camera",reviewer="user-again")
        second=self.store.import_scene_review(self.review)
        self.assertEqual(second["imported_count"],0);self.assertEqual(second["duplicate_count"],2)
        self.assertEqual(len(self.store.list_records()),2)
        self.assertEqual(self.store.get(identifier)["object_class"],"camera")
        self.assertEqual(len(self.store.get(identifier)["corrections"]),2)

    def test_new_track_or_session_remains_suggestion_and_new_scene_does_not_match(self):
        self.store.import_scene_review(self.review);record=self.store.list_records()[0];features=record["visual_features"]
        same=self.store.find_verified(features,scene_id=record["scene_id"],track_id=record["track_id"],session_id=record["session_id"])
        self.assertTrue(same[0]["reuse_allowed"])
        for track,session in (("new-live-object",record["session_id"]),(record["track_id"],"new-session")):
            found=self.store.find_verified(features,scene_id=record["scene_id"],track_id=track,session_id=session)
            self.assertTrue(found[0]["suggestion_only"]);self.assertFalse(found[0]["reuse_allowed"])
        self.assertEqual(self.store.find_verified(features,scene_id="new-environment"),[])

    def test_forged_label_and_changed_pixels_are_rejected_before_database_creation(self):
        self.labels["labels"]["A2"]["source_frame_sha256"]="0"*64;self.write()
        with self.assertRaises(ValueError):self.store.import_scene_review(self.review)
        self.assertFalse(self.store.database_path.exists())
        self.labels["labels"]["A2"]["source_frame_sha256"]=self.source["source_frame_sha256"];self.write()
        (self.review/"original.png").write_bytes(b"changed")
        with self.assertRaises(ValueError):self.store.import_scene_review(self.review)
        self.assertFalse(self.store.database_path.exists())

    def test_model_candidate_flags_cannot_certify_a_box(self):
        self.labels["labels"]["A1"].update(bbox_verified=True,annotation_complete=True)
        self.source.update(manual_ground_truth_complete=True,completeness_reviewer="user",completeness_confirmed_at_utc="2026-12-08T01:00:00Z")
        self.write();result=self.store.import_scene_review(self.review)
        self.assertFalse(next(r for r in result["imported"] if r["candidate_id"]=="A1")["bbox_verified"])

    def test_explicit_manual_box_and_complete_review_can_preserve_verified_geometry(self):
        candidate=self.review_data["candidates"][0];candidate["origin"]="human_added_object"
        self.source.update(manual_ground_truth_complete=True,completeness_reviewer="user",completeness_confirmed_at_utc="2026-12-08T01:00:00Z")
        self.source["ground_truth_objects"]=[{"source":"human_drawn","reviewer":"user","bbox_xyxy":candidate["bbox_xyxy"],"class_name":"laptop"}]
        self.write();result=self.store.import_scene_review(self.review)
        record=self.store.get(next(r for r in result["imported"] if r["candidate_id"]=="A1")["record_id"])
        self.assertTrue(record["bbox_verified"]);self.assertTrue(record["annotation_complete"])
        self.assertFalse(record["training_sample_saved"]);self.assertEqual(self.store.list_training_samples(),[])

    def test_parallel_imports_do_not_duplicate_and_users_are_isolated(self):
        def run(_):return RecognitionMemory(self.root/"memory").import_scene_review(self.review)
        with ThreadPoolExecutor(max_workers=2) as executor:results=list(executor.map(run,range(2)))
        self.assertEqual(sum(r["imported_count"] for r in results),2)
        self.assertEqual(len(self.store.list_records()),2)
        other=RecognitionMemory(self.root/"memory",user_id="other")
        self.assertEqual(other.import_scene_review(self.review)["imported_count"],2)
        self.assertNotEqual({r["record_id"] for r in self.store.list_records()},{r["record_id"] for r in other.list_records()})

    def test_changed_answer_appends_provenance_instead_of_rewriting_original(self):
        self.store.import_scene_review(self.review);before=deepcopy(self.store.list_records())
        self.labels["labels"]["A1"].update(label="camera",object_name="camera",reviewed_at_utc="2026-12-08T02:00:00Z");self.write()
        result=self.store.import_scene_review(self.review)
        self.assertEqual(result["imported_count"],1);self.assertEqual(result["duplicate_count"],1)
        for record in before:self.assertEqual(self.store.get(record["record_id"])["original_evidence"],record["original_evidence"])

    def test_cli_import_and_delete_are_supported_without_retaining_pixels(self):
        output=io.StringIO()
        with redirect_stdout(output):main(["--root",str(self.root/"cli-memory"),"import-review",str(self.review)])
        result=json.loads(output.getvalue());self.assertEqual(result["imported_count"],2)
        imported=RecognitionMemory(self.root/"cli-memory");identifier=result["imported"][0]["record_id"]
        self.assertTrue(imported.delete(identifier));again=imported.import_scene_review(self.review)
        self.assertEqual(again["imported_count"],1)

    def test_unknown_taxonomy_version_and_nonhuman_answers_fail_closed(self):
        with self.assertRaises(ValueError):self.store.import_scene_review(self.review,taxonomy="invented-version")
        self.assertFalse(self.store.database_path.exists())
        self.labels["labels"]["A1"]["source"]="AI";self.write()
        with self.assertRaises(ValueError):self.store.import_scene_review(self.review)
        self.assertFalse(self.store.database_path.exists())


if __name__ == "__main__":unittest.main()
