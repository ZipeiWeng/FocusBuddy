"""One validated AI track may also be questioned; no camera/audio/API."""
from copy import deepcopy
import unittest

from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
from data_collection.Camera.verification_comparison import current_effective_predictions
from tests.test_ai_scene_discovery import Frames,ManualExecutor,scene
from tests.test_voice_question_tracking import uncertain_scene


class NaturalQuestionGapTests(unittest.TestCase):
    def setup_registry(self,**options):
        frames=Frames();executor=ManualExecutor()
        config={"executor":executor,"max_sync_ms":100,"track_question_candidates":True,"question_min_uncertainty":1-.9}
        config.update(options);registry=AiSceneDiscoveryRegistry(**config);self.addCleanup(registry.close)
        return registry,frames,executor

    def tracked(self,uncertainty=.18,*,transform=None,**options):
        registry,frames,executor=self.setup_registry(**options)
        image,source=frames.get(1);registry.observe(image,source,{},[])
        snapshot=scene(source,uncertainty=uncertainty)
        if transform:transform(snapshot)
        image,meta=frames.get(2);pending=registry.observe(image,meta,snapshot,[])
        self.assertEqual(pending["question_targets"],[])
        while executor.jobs:executor.complete()
        image,meta=frames.get(3);current=registry.observe(image,meta,{},[])
        return registry,frames,source,pending,current,image,meta

    def test_mid_confidence_new_ai_object_has_same_track_question_view_without_local_box(self):
        registry,frames,source,pending,current,image,meta=self.tracked()
        self.assertEqual(len(current["objects"]),1,current)
        self.assertEqual(len(current["question_targets"]),1,current)
        self.assertEqual(len(registry._states),1,"A question view must not allocate a competing object track")
        obj=current["objects"][0];question=current["question_targets"][0]
        self.assertEqual(question["track_id"],obj["track_id"])
        self.assertEqual(question["generation"],obj["generation"])
        self.assertEqual(question["tracking_validation"],obj["tracking_validation"])
        self.assertEqual(question["bbox_xyxy"],obj["bbox_xyxy"])
        self.assertEqual(question["geometry_seed_basis"],"existing_validated_ai_source_track")
        self.assertEqual(question["source_bbox_xyxy"],[60,70,120,120])
        self.assertEqual(question["origin_source"]["source_frame_sha256"],source["source_frame_sha256"])
        self.assertEqual(question["source_frame_sha256"],meta["source_frame_sha256"])
        self.assertEqual(question["scope"],"question_only")
        self.assertEqual(question["identity_status"],"UNRESOLVED")
        self.assertFalse(question["adopted"]);self.assertFalse(question["is_ground_truth"])
        self.assertNotIn("object_identity",question)
        self.assertEqual(obj["object_identity"]["label_verification"],"PSEUDO_LABEL")
        snapshot={**{key:meta[key] for key in ("session_id","frame_id","sample_id","source_frame_sha256")},
            "operational_policy":"local_then_ai","objects":current["objects"],"question_targets":current["question_targets"]}
        output=current_effective_predictions(image,{"model_name":"fixture","raw_detections":[]},
            {**meta,"visual_observation":{"verification":snapshot}})
        self.assertEqual(output["effective_detection_count"],1,"The question view must not double-adopt an object")

    def test_training_boundary_and_live_adoption_boundary_are_distinct_and_high_confidence_does_not_ask(self):
        for uncertainty,objects,questions in ((.09,1,0),(.1,1,0),(1-.9,1,0),(.10001,1,1),(.18,1,1),(.3,1,1),(.30001,0,0)):
            with self.subTest(uncertainty=uncertainty):
                *_,current,image,meta=self.tracked(uncertainty)
                self.assertEqual(len(current["objects"]),objects,current)
                self.assertEqual(len(current["question_targets"]),questions,current)
        *_,current,image,meta=self.tracked(.18,track_question_candidates=False)
        self.assertEqual(len(current["objects"]),1);self.assertEqual(current["question_targets"],[])

    def test_duplicate_source_boxes_do_not_create_duplicate_questions_or_compete_with_adoption(self):
        def duplicate(snapshot):
            scene_annotation=snapshot["events"][0]["scene_annotation"]
            scene_annotation["observed_objects"].append(deepcopy(scene_annotation["observed_objects"][0]))
        registry,_,_,_,current,_,_=self.tracked(transform=duplicate)
        self.assertEqual(len(current["objects"]),1,current)
        self.assertEqual(len(current["question_targets"]),1,current)
        self.assertEqual(len(registry._states),1)

    def test_review_only_unlocalized_or_corrupt_source_cannot_use_the_new_ai_geometry_path(self):
        for kind in ("review_only","no_box","wrong_source"):
            with self.subTest(kind=kind):
                registry,frames,executor=self.setup_registry()
                image,source=frames.get(1);registry.observe(image,source,{},[])
                snapshot=uncertain_scene(source,review=True) if kind=="review_only" else scene(source,uncertainty=.18)
                annotation=snapshot["events"][0]["scene_annotation"]
                if kind=="no_box":annotation["observed_objects"][0]["source_bbox_xyxy"]=None
                if kind=="wrong_source":annotation["source_frame_sha256"]="f"*64
                image,meta=frames.get(2);pending=registry.observe(image,meta,snapshot,[])
                while executor.jobs:executor.complete()
                image,meta=frames.get(3);current=registry.observe(image,meta,{},[])
                self.assertEqual(pending["question_targets"],[])
                self.assertEqual(current["question_targets"],[],current)
                self.assertEqual(current["objects"],[],current)

    def test_replacement_gap_or_scene_change_invalidates_both_adoption_and_question_view(self):
        for kind in ("replacement","gap","new_session"):
            with self.subTest(kind=kind):
                registry,frames,_,_,current,_,_=self.tracked()
                self.assertEqual(len(current["question_targets"]),1)
                image,meta=frames.get(4,replacement=kind=="replacement",seconds=10 if kind=="gap" else None,
                    session="another_session" if kind=="new_session" else "session")
                changed=registry.observe(image,meta,{},[])
                self.assertEqual(changed["question_targets"],[],changed)
                self.assertEqual(changed["objects"],[],changed)

    def test_ambiguous_current_correspondence_and_missing_source_box_do_not_release_question_geometry(self):
        for kind in ("ambiguous_current","missing_source_box"):
            with self.subTest(kind=kind):
                registry,frames,_,_,current,image,meta=self.tracked()
                if kind=="missing_source_box":
                    next(iter(registry._states.values()))["source_bbox"]=None
                    _,_,questions=registry._public(registry._history[next(reversed(registry._history))],{},[])
                    self.assertEqual(questions,[])
                else:
                    detections=[{"class_name":"speaker","bbox_xyxy":box} for box in ([53,72,113,122],[75,72,135,122])]
                    objects,attachments,questions=registry._public(registry._history[next(reversed(registry._history))],{},detections)
                    self.assertEqual((objects,attachments,questions),([],[],[]))


if __name__=="__main__":unittest.main()
