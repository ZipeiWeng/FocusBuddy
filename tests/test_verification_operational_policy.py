"""Current adopted local/AI state, independent of UI and real API/camera."""
from copy import deepcopy
import threading
import unittest

import numpy as np

from data_collection.Camera.verification_engine import AdaptiveVerificationEngine,VerificationConfig
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from tests.test_verification_engine import Clock,Provider,inputs


def result(label="camera", *, status="confirmed_candidate",uncertainty=.1):
    return {"status":status,"object_class":None,"candidate_class":None,"uncertainty":uncertainty,
        "phone_presence":"uncertain","annotation_transport_status":"valid","response_status":"completed",
        "schema_validated":True,"observed_objects":[{"object_class":label if status=="confirmed_candidate" else None,
            "candidate_class":label,"uncertainty":uncertainty,"visibility":"visible",
            "bbox_xyxy":[30,20,50,45] if status=="confirmed_candidate" else None}]}


class OperationalPolicyTests(unittest.TestCase):
    def engine(self,provider=None,**options):
        clock=Clock()
        values={"enabled":True,"operational_policy":"local_then_ai","best_frame_window_seconds":0.,
            "evidence_window_seconds":0.,"min_observations":1,"phone_absence_check":False,
            "hand_key_items_check":False,**options}
        engine=AdaptiveVerificationEngine(VerificationConfig(**values),provider or Provider(result()),clock=clock)
        self.addCleanup(engine.close)
        return engine,clock

    def frame(self,number=1,name="remote",score=.55,**options):
        args=list(inputs(number,name=name,score=score,**options));args[-1]=None
        return args

    def test_pending_is_actual_local_operational_state_and_preserves_unknown_verification(self):
        started,release=threading.Event(),threading.Event()
        class Slow(Provider):
            def verify(self,request):
                started.set();release.wait(2)
                return super().verify(request)
        engine,clock=self.engine(Slow(result()))
        raw=self.frame()[2];before=deepcopy(raw)
        try:
            output=engine.process(*self.frame())
            self.assertTrue(started.wait(1))
            item=output["objects"][0]
            self.assertEqual(output["operational_policy"],"local_then_ai")
            self.assertEqual(item["object_class"],"remote")
            self.assertEqual(item["status"],"confirmed_candidate")
            self.assertEqual(item["object_identity"]["object_class"],"remote")
            self.assertEqual(item["object_identity"]["identity_authority"],"local")
            self.assertEqual(item["object_identity"]["confidence"],.55)
            self.assertTrue(item["object_identity"]["provisional"])
            self.assertFalse(item["object_identity"]["ai_adopted"])
            self.assertFalse(item["object_identity"]["is_ground_truth"])
            self.assertEqual(item["verification_identity"]["status"],"unknown")
            self.assertEqual(next(iter(engine._tracks.values())).identity["status"],"unknown")
            self.assertEqual(raw,before)
            clock.now=.1;engine.process(*self.frame(2))
            self.assertEqual(engine.stats()["api_calls"],1)
        finally:release.set();engine.wait_until_idle()

    def test_valid_ai_and_current_cache_override_local_without_changing_local_raw_label(self):
        provider=Provider(result("camera"));engine,clock=self.engine(provider)
        current=self.frame();original=deepcopy(current[2]);engine.process(*current);engine.wait_until_idle()
        item=engine.snapshot()["objects"][0]
        self.assertEqual(item["object_class"],"camera")
        self.assertEqual(item["object_identity"]["identity_authority"],"ai")
        self.assertTrue(item["object_identity"]["ai_adopted"])
        self.assertEqual(item["verification_identity"]["object_class"],"camera")
        self.assertEqual(current[2],original)
        clock.now=.1;item=engine.process(*self.frame(2))["objects"][0]
        self.assertEqual(item["object_class"],"camera")
        self.assertTrue(item["cache_used"])
        self.assertEqual(item["object_identity"]["source"],"ai_track_cache")
        self.assertEqual(len(provider.requests),1)

    def test_removed_cache_cannot_keep_previous_ai_as_operational_answer(self):
        engine,_=self.engine();engine.process(*self.frame());engine.wait_until_idle()
        track=next(iter(engine._tracks.values()));self.assertEqual(track.identity["object_class"],"camera")
        track.cache=None
        item=engine.snapshot()["objects"][0]
        self.assertEqual(item["object_class"],"remote")
        self.assertEqual(item["object_identity"]["source"],"local_fallback")
        self.assertFalse(item["cache_used"])
        self.assertEqual(item["verification_identity"]["object_class"],"camera")
        self.assertFalse(item["object_identity"]["ai_adopted"])

    def test_replacement_uses_new_current_local_class_not_old_ai(self):
        engine,clock=self.engine();engine.process(*self.frame());engine.wait_until_idle()
        old=engine.snapshot()["objects"][0]["track_id"]
        replacement=np.random.default_rng(99).integers(0,70,(80,100,3),np.uint8)
        clock.now=.2;item=engine.process(*self.frame(2,name="bottle",score=.52,frame=replacement))["objects"][0]
        self.assertNotEqual(item["track_id"],old)
        self.assertEqual(item["object_class"],"bottle")
        self.assertEqual(item["object_identity"]["confidence"],.52)
        self.assertEqual(item["object_identity"]["identity_authority"],"local")
        self.assertFalse(item["cache_used"])

    def test_uncertain_ai_keeps_local_operational_label_and_independent_unknown_evidence(self):
        engine,_=self.engine(Provider(result("camera",status="ambiguous",uncertainty=.8)))
        engine.process(*self.frame());events=engine.wait_until_idle();item=engine.snapshot()["objects"][0]
        self.assertEqual(item["object_class"],"remote")
        self.assertEqual(item["object_identity"]["source"],"local_fallback")
        self.assertEqual(item["object_identity"]["label_verification"],"UNVERIFIED_LOCAL")
        self.assertEqual(item["verification_identity"]["status"],"unknown")
        self.assertIsNone(item["verification_identity"]["object_class"])
        self.assertEqual(events[0]["result"]["observed_objects"][0]["candidate_class"],"camera")
        self.assertFalse(item["object_identity"]["ai_adopted"])

    def test_budget_block_or_api_error_falls_back_without_fake_verification(self):
        cases=[(Provider(result()),{"hourly_call_limit":0}),
            (Provider({"status":"error","object_class":None,"error_code":"synthetic_error"}),{})]
        for provider,options in cases:
            with self.subTest(options=options):
                engine,_=self.engine(provider,**options);engine.process(*self.frame());engine.wait_until_idle()
                item=engine.snapshot()["objects"][0]
                self.assertEqual(item["object_class"],"remote")
                self.assertEqual(item["object_identity"]["identity_authority"],"local")
                self.assertEqual(item["verification_identity"]["status"],"unknown")
                self.assertFalse(item["object_identity"]["is_ground_truth"])

    def test_missing_detection_invalidates_previous_local_and_ai_objects(self):
        engine,clock=self.engine();engine.process(*self.frame());engine.wait_until_idle()
        clock.now=.1;out=engine.process(*self.frame(2,detections=False))
        self.assertEqual(out["objects"],[])
        self.assertEqual(engine.snapshot()["objects"],[])

    def test_regions_never_create_one_operational_object_when_model_did_not_detect_one(self):
        engine,_=self.engine(Provider(result("cell phone")),phone_absence_check=True)
        engine.process(*self.frame(detections=False));engine.wait_until_idle()
        objects=engine.snapshot()["objects"]
        self.assertTrue(objects)
        self.assertTrue(all(item["scope"]!="object" for item in objects))
        self.assertTrue(all(item["object_class"] is None and item["status"]=="unknown" for item in objects))
        self.assertTrue(all(item["object_identity"]["identity_authority"]=="unresolved" for item in objects))

    def test_local_taxonomy_uses_actual_current_label_and_confidence(self):
        engine,_=self.engine(policy="local_only",taxonomy_version=TAXONOMY_VERSION)
        item=engine.process(*self.frame(name="tv",score=.37))["objects"][0]
        self.assertEqual(item["object_class"],"monitor")
        self.assertEqual(item["object_identity"]["raw_object_class"],"tv")
        self.assertEqual(item["object_identity"]["confidence"],.37)
        self.assertIsNone(item["verification_identity"]["object_class"])
        self.assertEqual(engine.stats().get("api_calls",0),0)

    def test_verified_current_user_identity_remains_stronger_and_stale_generation_does_not(self):
        engine,_=self.engine(policy="local_only");engine.process(*self.frame())
        track=next(iter(engine._tracks.values()))
        track.identity={"status":"confirmed_candidate","object_class":"camera","source":"verified_memory",
            "generation":track.generation,"identity_authority":"user_or_human","label_verification":"USER_OR_HUMAN_VERIFIED"}
        self.assertEqual(engine.snapshot()["objects"][0]["object_class"],"camera")
        track.generation="replacement-generation"
        item=engine.snapshot()["objects"][0]
        self.assertEqual(item["object_class"],"remote")
        self.assertEqual(item["object_identity"]["identity_authority"],"local")

    def test_conservative_default_and_invalid_policy(self):
        self.assertEqual(VerificationConfig().operational_policy,"conservative")
        engine,_=self.engine(policy="local_only",operational_policy="conservative")
        item=engine.process(*self.frame())["objects"][0]
        self.assertIsNone(item["object_class"])
        self.assertEqual(item["status"],"unknown")
        self.assertNotIn("verification_identity",item)
        with self.assertRaises(ValueError):VerificationConfig(operational_policy="always_trust_ai")


if __name__=="__main__":unittest.main()
