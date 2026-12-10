"""Opt-in exact-original crops keep occluded regions out of TRAIN only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2

from data_collection.Camera.camera_reviewed_training_export import _load_selected, export_reviewed_dataset
from tests.test_camera_reviewed_training_export import BASE, EARLIER, change, selections, write_review


def manual_selection(root):
    selection = write_review(root, 0, "camera")
    selection["exclude_unresolved_around_class"] = "camera"
    def modify(value):
        value.update(purpose="user_initiated_training_review", user_initiated=True, training_image_consent=True)
        source = value["sources"][0]
        source.update(used_for_training=True, final_acceptance_eligible=False)
        source["objects"][0]["bbox_xyxy"] = [19., 4., 28., 15.]
        source["objects"].extend([
            {"object_id":"blocked", "class_name":"bottle", "bbox_xyxy":[0.,0.,16.1,24.],
             "visibility":"occluded", "reviewer":"human_gui", "updated_at_utc":EARLIER},
            {"object_id":"person", "class_name":"person", "bbox_xyxy":[10.,0.,31.,23.],
             "visibility":"visible", "reviewer":"human_gui", "updated_at_utc":EARLIER}])
    change(selection, modify)
    return selection


class ManualTrainingCropTests(unittest.TestCase):
    def test_crop_keeps_camera_and_clips_person_without_overwriting_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); selection=manual_selection(root)
            directory=Path(selection["review_directory"])
            before={p.name:p.read_bytes() for p in directory.iterdir() if p.is_file()}
            items,_=_load_selected(selection,{})
            item=items[0]; evidence=item["training_crop"]
            self.assertEqual(evidence["bbox_xyxy"],[17,0,32,24])
            self.assertEqual(item["source"]["frame_width"],32)
            self.assertEqual(item["training_width"],15)
            self.assertEqual(evidence["excluded_unresolved_source_object_ids"],["blocked"])
            self.assertEqual([a["class_name"] for a in item["annotations"]],["camera","person"])
            self.assertEqual(item["annotations"][0]["bbox_xyxy"],[2.,4.,11.,15.])
            self.assertEqual(item["annotations"][1]["bbox_xyxy"],[0.,0.,14.,23.])
            import numpy as np
            derived=cv2.imdecode(np.frombuffer(item["image"],np.uint8),cv2.IMREAD_COLOR)
            original=cv2.imread(str(directory/"original.png"))
            self.assertTrue(np.array_equal(derived,original[:,17:32]))
            self.assertEqual(hashlib.sha256(derived.tobytes()).hexdigest(),item["training_frame_sha256"])
            self.assertNotEqual(item["training_frame_sha256"],item["source"]["source_frame_sha256"])
            for name,raw in before.items():self.assertEqual((directory/name).read_bytes(),raw)

    def test_without_optin_or_for_eval_or_seed_crop_is_rejected(self):
        for mode in ("off","val","test","ordinary","no_consent","heldout"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                selection=manual_selection(Path(tmp))
                if mode=="off":selection.pop("exclude_unresolved_around_class")
                elif mode in("val","test"):selection["split"]=mode
                elif mode=="ordinary":change(selection,lambda v:v.update(purpose="live_pipeline_evaluation"))
                elif mode=="no_consent":change(selection,lambda v:v.update(training_image_consent=False))
                else:change(selection,lambda v:v["sources"][0].update(final_acceptance_eligible=True))
                with self.assertRaises(ValueError):_load_selected(selection,{})

    def test_target_overlapping_unresolved_or_missing_target_never_guesses(self):
        for mode in ("overlap","missing","unlocalized","pseudo"):
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as tmp:
                selection=manual_selection(Path(tmp))
                def modify(value):
                    objects=value["sources"][0]["objects"]
                    if mode=="overlap":objects[1]["bbox_xyxy"]=[0.,0.,20.,24.]
                    elif mode=="missing":objects[0]["class_name"]="speaker"
                    elif mode=="unlocalized":objects[1]["bbox_xyxy"]=None
                    else:objects[1]["verification_status"]="PSEUDO_LABEL"
                change(selection,modify)
                with self.assertRaises(ValueError):_load_selected(selection,{})

    def test_export_manifest_separates_source_and_training_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); chosen=[manual_selection(root),write_review(root,1,"mirror"),write_review(root,2,"person")]
            result=export_reviewed_dataset(chosen,BASE,output_parent=root/"export",consent=True)
            manifest=json.loads(Path(result["manifest"]).read_bytes())
            sample=next(s for s in manifest["samples"] if s["split"]=="train")
            self.assertEqual((sample["width"],sample["height"]),(15,24))
            self.assertEqual(sample["training_crop"]["source_width"],32)
            self.assertEqual(sample["source_frame_sha256"],sample["training_crop"]["source_frame_sha256"])
            self.assertNotEqual(sample["source_frame_sha256"],sample["training_frame_sha256"])
            self.assertNotIn("bottle",[a["class_name"] for a in sample["annotations"]])
            self.assertTrue(all(s["training_crop"] is None for s in manifest["samples"] if s["split"]!="train"))


if __name__=="__main__":unittest.main()
