"""Strict stale-ID recovery on synthetic pixels; no API, models or files."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry
from data_collection.Camera.ai_discovery_attachment import merge_discovery_objects
from tests.test_ai_scene_discovery import Frames,ManualExecutor,scene


def delayed_scene(meta):
    snapshot=scene(meta,name="speaker")
    item=deepcopy(snapshot["events"][0]["scene_annotation"]["observed_objects"][0])
    scoped=deepcopy(snapshot["events"][0]["scene_annotation"]["result"])
    scoped.update(object_class="speaker",uncertainty=.1,observed_objects=[item])
    snapshot["events"][0]["target_results"]=[{"scope":"object","track_id":"old-local",
        "generation":"old-generation","target_bbox_xyxy":[60,70,120,120],
        "applied_to_current_track":False,"result":scoped}]
    return snapshot


def local_track(meta,box=None):
    return {**meta,"track_id":"new-local","generation":"new-generation","scope":"object",
        "bbox_xyxy":box or [64,72,124,122],"object_class":"remote",
        "object_identity":{"status":"confirmed_candidate","object_class":"remote","source":"local",
            "identity_authority":"local","provisional":True}}


class DiscoveryReassociationTests(unittest.TestCase):
    def registry(self):
        executor=ManualExecutor();registry=AiSceneDiscoveryRegistry(executor=executor,max_sync_ms=100.)
        self.addCleanup(registry.close)
        return registry,executor,Frames()

    def seed(self,registry,frames):
        image,meta=frames.get(1)
        registry.observe(image,meta,{},[{"class_name":"remote","bbox_xyxy":[60,70,120,120]}])
        return meta

    def ready(self,*,replacement=False,current_box=None,identity=None):
        registry,executor,frames=self.registry();source=self.seed(registry,frames)
        image,meta=frames.get(2,replacement=replacement)
        pending=registry.observe(image,meta,delayed_scene(source),[{"class_name":"remote","bbox_xyxy":[62,71,122,121]}])
        self.assertEqual(len(executor.jobs),1)
        executor.complete()
        image,meta=frames.get(3,replacement=replacement);meta.update(frame_width=320,frame_height=240)
        target=local_track(meta,current_box)
        if identity is not None:target["object_identity"].update(identity)
        current=registry.observe(image,meta,{"objects":[target]},[{"class_name":"remote","bbox_xyxy":target["bbox_xyxy"]}])
        return pending,current,meta,target

    def test_lost_engine_id_recovers_semantics_only_after_strict_continuity_and_current_unique_track(self):
        pending,current,meta,target=self.ready()
        self.assertEqual(pending["source_proposals"][0]["eligibility_reason"],"stale_source_object_reassociation")
        self.assertEqual(current["objects"],[])
        self.assertEqual(len(current["attachment_candidates"]),1)
        item=current["attachment_candidates"][0]
        self.assertGreaterEqual(item["tracking_validation"]["observed_frame_steps"],2)
        proof=item["origin_source"]["stale_target_reassociation"]
        self.assertEqual((proof["source_track_id"],proof["source_generation"]),("old-local","old-generation"))
        before=deepcopy(target)
        merged=merge_discovery_objects([target],current,meta)
        self.assertEqual(merged[0]["object_identity"]["object_class"],"speaker")
        self.assertEqual((merged[0]["track_id"],merged[0]["generation"]),("new-local","new-generation"))
        self.assertEqual(target,before)

    def test_unclaimed_scene_label_corrects_a_unique_low_confidence_local_detection(self):
        registry,executor,frames=self.registry()
        image,source=frames.get(1)
        raw={"class_name":"remote","confidence":.296,"bbox_xyxy":[60,70,120,120]}
        registry.observe(image,source,{},[raw])
        image,meta=frames.get(2)
        pending=registry.observe(image,meta,scene(source,name="can"))
        self.assertEqual(pending["source_proposals"][0]["eligibility_reason"],"unclaimed_local_class_correction")
        self.assertEqual(pending["objects"],[])
        executor.complete()

        image,current=frames.get(3)
        current.update(frame_width=320,frame_height=240)
        target=local_track(current)
        detections=[{**raw,"bbox_xyxy":target["bbox_xyxy"]}]
        output=registry.observe(image,current,{"objects":[target]},detections)
        self.assertEqual(output["objects"],[])
        [attachment]=output["attachment_candidates"]
        self.assertEqual(attachment["origin_source"]["unclaimed_local_class_correction"]["source_local_class"],"remote")
        self.assertEqual(merge_discovery_objects([target],output,current)[0]["object_class"],"can")
        self.assertEqual(target["object_class"],"remote")
        self.assertEqual(raw["class_name"],"remote")

    def test_unclaimed_source_correction_requires_low_confidence_and_one_object(self):
        raw={"class_name":"remote","confidence":.296,"bbox_xyxy":[60,70,120,120]}
        for source_detections in ([{**raw,"confidence":.90}],
                                  [{**raw,"class_name":"can"}],
                                  [raw,{**raw,"bbox_xyxy":[65,70,125,120]}]):
            with self.subTest(detections=source_detections):
                registry,executor,frames=self.registry()
                image,source=frames.get(1)
                registry.observe(image,source,{},source_detections)
                image,meta=frames.get(2)
                result=registry.observe(image,meta,scene(source,name="can"))
                self.assertFalse(executor.jobs)
                self.assertFalse(result["source_proposals"][0]["live_eligible"])

    def test_background_candidates_cannot_take_the_reserved_reassociation_slot(self):
        executor=ManualExecutor()
        registry=AiSceneDiscoveryRegistry(executor=executor,max_objects=2,max_sync_ms=100.)
        self.addCleanup(registry.close)
        frames=Frames()
        source=self.seed(registry,frames)
        result=delayed_scene(source)
        observed=result["events"][0]["scene_annotation"]["observed_objects"]
        background=[{**observed[0],"object_class":label,"candidate_class":label,"source_bbox_xyxy":box}
                    for label,box in (("keyboard",[220,160,270,210]),("cup",[220,20,270,70]))]
        observed[:0]=background
        image,meta=frames.get(2)
        pending=registry.observe(image,meta,result)
        self.assertEqual([p["eligibility_reason"] for p in pending["source_proposals"]],
                         ["visible_low_uncertainty","object_capacity_reached","stale_source_object_reassociation"])
        plans=executor.jobs[0][2][0]["plans"]
        self.assertEqual([state["origin_source"]["object_class"] for state,_ in plans],["keyboard","speaker"])
        executor.complete()
        image,meta=frames.get(3)
        target=local_track(meta)
        result=registry.observe(image,meta,{"objects":[target]},[{"bbox_xyxy":target["bbox_xyxy"]}])
        self.assertEqual(len(result["attachment_candidates"]),1)

    def test_correction_uses_the_bounded_current_frame_catch_up_before_background(self):
        registry,_,frames=self.registry()
        registry.max_sync_ms=20.
        image,meta=frames.get(1)
        registry.observe(image,meta,{})
        image,meta=frames.get(2)
        registry.observe(image,meta,{})
        previous,current=registry._history.values()
        background={"last_key":previous["key"],"track_id":"background"}
        correction={"last_key":previous["key"],"track_id":"correction","reassociation_only":True}
        registry._states={"background":background,"correction":correction}
        advanced={**correction,"last_key":current["key"]}
        with patch("data_collection.Camera.ai_scene_discovery.time.perf_counter",side_effect=[0.,.001,.021,.022]),\
             patch("data_collection.Camera.ai_scene_discovery._propagate",return_value=advanced) as propagate:
            registry._catch_up(current)
        propagate.assert_called_once_with(correction,[previous,current],registry.config)
        self.assertEqual(registry._states["correction"],advanced)
        self.assertEqual(registry._states["background"],background)

    def test_applied_ambiguous_unlocalized_or_unbound_source_target_does_not_retry(self):
        for mode in ("applied","unknown","unlocalized","wrong_box","missing_generation","wrong_observation"):
            with self.subTest(mode=mode):
                registry,executor,frames=self.registry();source=self.seed(registry,frames)
                event=delayed_scene(source);target=event["events"][0]["target_results"][0]
                if mode=="applied":target["applied_to_current_track"]=True
                elif mode=="unknown":target["result"].update(status="unknown",object_class=None)
                elif mode=="unlocalized":
                    event["events"][0]["scene_annotation"]["observed_objects"][0]["source_bbox_xyxy"]=None
                elif mode=="wrong_box":target["target_bbox_xyxy"]=[200,20,250,60]
                elif mode=="missing_generation":target["generation"]=None
                else:target["result"]["observed_objects"][0]["object_class"]="camera"
                image,meta=frames.get(2);result=registry.observe(image,meta,event)
                self.assertEqual(executor.jobs,[])
                self.assertEqual(result["objects"],[])

    def test_replaced_visual_object_fails_continuity_even_with_matching_current_track_box(self):
        _,current,meta,target=self.ready(replacement=True)
        self.assertEqual(current["attachment_candidates"],[])
        self.assertEqual(merge_discovery_objects([target],current,meta),[target])

    def test_unrelated_current_object_is_not_changed_and_retry_never_becomes_free_floating_ai_object(self):
        _,current,meta,target=self.ready(current_box=[220,170,280,220])
        self.assertEqual(current["objects"],[])
        self.assertEqual(current["attachment_candidates"],[])
        self.assertEqual(merge_discovery_objects([target],current,meta),[target])

    def test_verified_or_newer_ai_identity_is_not_overwritten(self):
        for identity in ({"identity_authority":"user_or_human","label_verification":"HUMAN_VERIFIED"},
                         {"identity_authority":"ai","source":"ai_result","ai_adopted":True}):
            with self.subTest(identity=identity):
                _,current,meta,target=self.ready(identity=identity)
                if identity["identity_authority"]=="ai":target["last_ai_result"]={"frame_id":3}
                self.assertEqual(merge_discovery_objects([target],current,meta),[target])

    def test_source_taxonomy_synonyms_are_duplicates_not_conflicting_classes(self):
        registry,executor,frames=self.registry()
        image,source=frames.get(1);registry.observe(image,source,{})
        event=scene(source,name="plastic bottle")
        observed=event["events"][0]["scene_annotation"]["observed_objects"]
        alias=deepcopy(observed[0]);alias.update(object_class="water bottle",candidate_class="water bottle")
        observed.append(alias)
        image,meta=frames.get(2);result=registry.observe(image,meta,event)
        self.assertEqual(len(executor.jobs),1)
        self.assertFalse(any(item.get("reason")=="ambiguous_source_overlap" for item in result["events"]))
        self.assertEqual(observed[0]["object_class"],"plastic bottle")
        self.assertEqual(observed[1]["object_class"],"water bottle")

    def test_replayed_synonyms_from_separate_requests_do_not_reject_both_tracks(self):
        registry,executor,frames=self.registry()
        image,source=frames.get(1);registry.observe(image,source,{})
        image,second=frames.get(2);registry.observe(image,second,scene(source,name="plastic bottle"))
        executor.complete()
        image,third=frames.get(3)
        registry.observe(image,third,scene(second,name="water bottle",box=[62,71,122,121],request="request-2"))
        executor.complete()
        image,fourth=frames.get(4);result=registry.observe(image,fourth,{})
        self.assertEqual(len(result["objects"]),1)
        self.assertIn(result["objects"][0]["object_identity"]["object_class"],("plastic bottle","water bottle"))

    def test_explicit_legacy_taxonomy_keeps_original_raw_class_conflict_policy(self):
        executor=ManualExecutor();registry=AiSceneDiscoveryRegistry(executor=executor,taxonomy_version=None)
        self.addCleanup(registry.close);frames=Frames()
        image,source=frames.get(1);registry.observe(image,source,{})
        event=scene(source,name="plastic bottle")
        items=event["events"][0]["scene_annotation"]["observed_objects"]
        other=deepcopy(items[0]);other.update(object_class="water bottle",candidate_class="water bottle");items.append(other)
        image,current=frames.get(2);result=registry.observe(image,current,event)
        self.assertEqual(executor.jobs,[])
        self.assertTrue(any(item.get("reason")=="ambiguous_source_overlap" for item in result["events"]))


if __name__=="__main__":unittest.main()
