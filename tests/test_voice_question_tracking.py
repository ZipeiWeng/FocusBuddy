"""Geometry-only question targets: synthetic frames, no camera/audio/API."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from data_collection.Camera.ai_discovery_memory import AiDiscoveryMemoryAdapter
from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.verification_comparison import current_effective_predictions
from tests.test_ai_scene_discovery import Frames, ManualExecutor, scene


def local(number, *, duplicate=False):
    x,y=2*(number-1),number-1
    result=[{"class_name":"remote","confidence":.55,"bbox_xyxy":[60+x,70+y,120+x,120+y]}]
    if duplicate:result.append({"class_name":"bottle","confidence":.5,"bbox_xyxy":[62+x,70+y,124+x,120+y]})
    return result


def uncertain_scene(source, *, review=False):
    snapshot=scene(source,uncertainty=.65)
    annotation=snapshot["events"][0]["scene_annotation"]
    if review:
        filtered=annotation["observed_objects"][0]
        filtered.update(object_class=None,candidate_class="speaker",source_bbox_xyxy=None)
        result=annotation["result"]
        result.update(raw_observation_contract="provider_schema_objects_before_reliability_filter_v1",
            raw_observed_coordinate_space="api_reference_image_pixels",raw_observed_image_size=[320,240],
            raw_observed_objects=[{"object_class":None,"candidate_class":"speaker","bbox_xyxy":[60,70,120,120],
                "visibility":"visible","uncertainty":.65}])
    return snapshot


class VoiceQuestionTrackingTests(unittest.TestCase):
    def tracked(self, *, review=False):
        frames=Frames();executor=ManualExecutor()
        registry=AiSceneDiscoveryRegistry(executor=executor,max_sync_ms=100,track_question_candidates=True)
        self.addCleanup(registry.close)
        image,source=frames.get(1);registry.observe(image,source,{},local(1))
        image,meta=frames.get(2)
        pending=registry.observe(image,meta,uncertain_scene(source,review=review),local(2))
        self.assertEqual(pending["question_targets"],[])
        self.assertEqual(len(executor.jobs),1)
        executor.complete()
        image,meta=frames.get(3)
        current=registry.observe(image,meta,{},local(3))
        self.assertEqual(len(current["question_targets"]),1,current)
        return registry,frames,source,pending,current,image,meta

    def test_uncertain_formal_or_review_box_only_tracks_question_geometry(self):
        for review in (False,True):
            with self.subTest(review=review):
                _,_,source,pending,current,image,meta=self.tracked(review=review)
                self.assertEqual(current["objects"],[])
                self.assertEqual(current["attachment_candidates"],[])
                target=current["question_targets"][0]
                self.assertEqual(target["scope"],"question_only")
                self.assertEqual(target["identity_status"],"UNRESOLVED")
                self.assertFalse(target["adopted"])
                self.assertNotIn("object_identity",target)
                self.assertFalse(target["is_ground_truth"])
                self.assertEqual(target["candidate_class"],"speaker")
                self.assertEqual(target["origin_source"]["frame_id"],source["frame_id"])
                self.assertEqual(target["frame_id"],meta["frame_id"])
                self.assertEqual(target["source_frame_sha256"],meta["source_frame_sha256"])
                self.assertEqual(target["tracking_validation"]["status"],"VALIDATED")
                self.assertEqual(target["geometry_seed_basis"],"unique_source_local_detection")
                self.assertEqual(target["tracking_seed_bbox_xyxy"],[60,70,120,120])
                np.testing.assert_allclose(target["bbox_xyxy"],[64,72,124,122],atol=.8)
                self.assertEqual(target["source_box_kind"],"review" if review else "source")
                if review:
                    self.assertIsNone(pending["source_proposals"][0]["source_bbox_xyxy"])
                    self.assertIsNone(pending["source_proposals"][0]["object_class"])
                    self.assertEqual(pending["source_proposals"][0]["review_bbox_usage"],"human_source_review_only")
                # Even a public question-only entry is not an adopted object.
                snapshot={**{key:meta[key] for key in ("session_id","frame_id","sample_id","source_frame_sha256")},
                    "operational_policy":"local_then_ai","objects":current["objects"],"question_targets":[target]}
                output=current_effective_predictions(image,{"model_name":"yolo26m.pt","raw_detections":[]},
                    {**meta,"visual_observation":{"verification":snapshot}})
                self.assertEqual(output["raw_local_predictions"],[])
                self.assertEqual(output["effective_detection_count"],0)

    def test_no_unique_local_seed_or_default_flag_never_creates_question_target(self):
        for mode in ("missing_local","ambiguous_local","legacy_default"):
            with self.subTest(mode=mode):
                frames=Frames();executor=ManualExecutor()
                options={} if mode=="legacy_default" else {"track_question_candidates":True}
                registry=AiSceneDiscoveryRegistry(executor=executor,max_sync_ms=100,**options)
                self.addCleanup(registry.close)
                image,source=frames.get(1)
                detections=[] if mode=="missing_local" else local(1,duplicate=mode=="ambiguous_local")
                registry.observe(image,source,{},detections)
                image,meta=frames.get(2)
                result=registry.observe(image,meta,uncertain_scene(source,review=True),local(2))
                self.assertEqual(result["question_targets"],[])
                self.assertEqual(result["objects"],[])
                self.assertEqual(result["attachment_candidates"],[])
                self.assertEqual(executor.jobs,[])

    def test_replacement_and_gap_invalidate_question_geometry(self):
        for mode in ("replacement","gap"):
            with self.subTest(mode=mode):
                registry,frames,_,_,_,_,_=self.tracked()
                image,meta=frames.get(4,replacement=mode=="replacement",seconds=10 if mode=="gap" else None)
                result=registry.observe(image,meta,{},local(4))
                self.assertEqual(result["question_targets"],[])
                self.assertEqual(result["objects"],[])
                self.assertEqual(result["attachment_candidates"],[])
                self.assertTrue(result["events"])

    def test_memory_recent_refs_join_exact_source_box_without_image_payload(self):
        _,_,source,pending,current,_,_=self.tracked(review=True)
        with TemporaryDirectory() as temp:
            memory=RecognitionMemory(Path(temp)/"memory")
            adapter=AiDiscoveryMemoryAdapter(memory,enabled=True,include_locally_represented_uncertain=True)
            try:
                adapter.observe(pending);self.assertTrue(adapter.flush(2.))
                refs=adapter.stats()["recent_record_refs"]
                self.assertEqual(len(refs),1)
                ref=refs[0];target=current["question_targets"][0]
                self.assertEqual(ref["record_id"],adapter.stats()["recent_record_ids"][0])
                for key in ("request_id","session_id","frame_id","sample_id","source_frame_sha256"):
                    self.assertEqual(ref["origin_source"][key],target["origin_source"][key])
                self.assertEqual(ref["origin_source"]["source_frame_sha256"],source["source_frame_sha256"])
                self.assertEqual(ref["source_bbox_xyxy"],target["source_bbox_xyxy"])
                self.assertEqual(ref["source_box_kind"],"review")
                self.assertEqual(ref["candidate_class"],"speaker")
                self.assertEqual(ref["uncertainty"],.65)
                json.dumps(refs,allow_nan=False)  # ndarray/bytes cannot cross this metadata interface.
                self.assertNotIn("image",ref);self.assertNotIn("wav_bytes",ref)
                refs[0]["origin_source"]["sample_id"]="mutated-caller-copy"
                self.assertEqual(adapter.stats()["recent_record_refs"][0]["origin_source"]["sample_id"],source["sample_id"])
                self.assertEqual(list(Path(temp).rglob("*.png")),[])
            finally:adapter.close()


if __name__=="__main__":unittest.main()
