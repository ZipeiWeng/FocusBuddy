"""Opt-in scene-detail scanning; synthetic pixels and injected transport only."""
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.verification_provider import (
    CONCISE_FULL_FRAME_INSTRUCTIONS, SCENE_DETAIL_INSTRUCTIONS, SCENE_DETAIL_VERSION,
    OpenAIVisionProvider,
)
from data_collection.Camera.verification_engine import BudgetLedger, VerificationConfig


def response(objects=None):
    return {"status":"ambiguous", "object_class":None, "candidate_class":None,
        "uncertainty":.8, "reason":"Some objects remain uncertain.",
        "hand_relation":"unclear", "phone_presence":"uncertain",
        "observed_objects":objects if objects is not None else [
            {"object_class":"speaker", "candidate_class":None, "uncertainty":.1,
             "bbox_xyxy":[20,30,45,65], "visibility":"visible"},
            {"object_class":None, "candidate_class":"electronic module", "uncertainty":.8,
             "bbox_xyxy":None, "visibility":"uncertain"}]}


def target_request(pixels):
    return {"image":pixels, "image_scope":"full_frame", "targets":[
        {"scope":"phone_presence_check", "target_bbox_in_image_xyxy":[84,84,234,235]},
        {"scope":"object", "target_bbox_in_image_xyxy":[140,125,175,164],
         "local_evidence":{"class_name":"private-local-prediction"}}],
        "test_action_prompt":"private-action-answer", "private":"private-request-value"}


def decode_images(payload):
    return [cv2.imdecode(np.frombuffer(base64.b64decode(item["image_url"].split(",",1)[1]),np.uint8),
        cv2.IMREAD_COLOR) for item in payload["input"][0]["content"] if item["type"]=="input_image"]


class SceneDetailTests(unittest.TestCase):
    def provider(self, *, value=None, barrier=None, **options):
        calls=[]; lock=threading.Lock()
        def transport(payload,key,*,timeout):
            if barrier is not None:barrier.wait(timeout=5)
            with lock:calls.append(deepcopy(payload))
            return {"status":"completed", "model":"synthetic-vision",
                "usage":{"input_tokens":150,"output_tokens":100},
                "output":[{"content":[{"type":"output_text", "text":json.dumps(
                    response() if value is None else value)}]}]}
        defaults={"allow_cloud":True, "model":"gpt-6.2-sol", "reasoning_effort":"medium",
            "input_usd_per_million":2., "output_usd_per_million":10., "max_output_tokens":8192,
            "timeout":60., "response_style":"concise", "context_crops":True,
            "max_context_crops":2, "context_view_policy":"target_and_scene", "transport":transport}
        defaults.update(options)
        return OpenAIVisionProvider(**defaults),calls

    def pixels(self,shape=(240,320)):
        return np.random.default_rng(17).integers(0,256,(*shape,3),np.uint8)

    def verify(self,provider,request):
        with patch.dict("os.environ",{"OPENAI_API_KEY":"synthetic-fixture-key"},clear=True):
            return provider.verify(request)

    def test_overview_target_and_scene_use_the_same_unmodified_source_pixels(self):
        provider,calls=self.provider();pixels=self.pixels();before=pixels.copy()
        result=self.verify(provider,target_request(pixels));images=decode_images(calls[0])
        self.assertEqual(len(images),3)
        np.testing.assert_array_equal(images[0],pixels)
        np.testing.assert_array_equal(images[1],pixels[111:178,127:188])
        views=result["image_views"]
        self.assertEqual([view.get("view_role") for view in views],[None,"target_detail","scene_detail"])
        scene=views[2];x1,y1,x2,y2=scene["source_bbox_xyxy"]
        np.testing.assert_array_equal(images[2],pixels[y1:y2,x1:x2])
        self.assertEqual(scene["source_pixels_sha256"],hashlib.sha256(pixels[y1:y2,x1:x2].tobytes()).hexdigest())
        self.assertEqual(views[0]["source_pixels_sha256"],hashlib.sha256(pixels.tobytes()).hexdigest())
        np.testing.assert_array_equal(pixels,before)
        self.assertFalse(result["input_view_configuration"]["synthetic_upscaling"])
        self.assertEqual(result["input_view_configuration"]["actual_input_views"],3)
        self.assertEqual(result["context_view_policy"],"target_and_scene")
        self.assertIn("_scene_detail_v1",result["prompt_version"])

    def test_four_requests_rotate_over_generic_overlapping_quadrants(self):
        provider,_=self.provider();pixels=self.pixels();summaries=[]
        for _ in range(4):
            result=self.verify(provider,target_request(pixels))
            summaries.append(result["input_view_configuration"])
        self.assertEqual([x["scene_tile_id"]for x in summaries],[1,2,3,4])
        self.assertEqual([x["scene_sequence"]for x in summaries],[0,1,2,3])
        self.assertTrue(all(x["scene_grid_version"]==SCENE_DETAIL_VERSION for x in summaries))
        expected=[[0.,0.,.56,.56],[.44,0.,1.,.56],[0.,.44,.56,1.],[.44,.44,1.,1.]]
        for entry,bounds in zip(summaries,expected):
            np.testing.assert_allclose(entry["scene_normalized_source_bbox_xyxy"],bounds)
        first,second=summaries[:2]
        self.assertGreater(first["scene_source_bbox_xyxy"][2],second["scene_source_bbox_xyxy"][0])
        fifth=self.verify(provider,target_request(pixels))["input_view_configuration"]
        self.assertEqual((fifth["scene_tile_id"],fifth["scene_sequence"]),(1,4))

    def test_missing_target_still_sends_overview_and_scene_without_fake_target(self):
        provider,calls=self.provider();pixels=self.pixels()
        result=self.verify(provider,{"image":pixels,"image_scope":"full_frame","targets":[]})
        self.assertEqual(len(decode_images(calls[0])),2)
        self.assertEqual([x["view_id"]for x in result["image_views"]],["full_frame","scene_tile_001"])
        self.assertEqual(result["image_views"][1]["target_ids"],[])
        self.assertEqual(result["input_view_configuration"]["actual_input_views"],2)
        self.assertEqual(result["input_view_configuration"]["max_input_views"],3)

    def test_invalid_policy_or_inadequate_view_budget_fails_explicitly(self):
        for options in ({"context_view_policy":"invalid"},{"context_crops":False},
                {"max_context_crops":1},{"max_context_crops":3}):
            with self.subTest(options=options),self.assertRaises(ValueError):self.provider(**options)
        provider,calls=self.provider()
        with self.assertRaises(ValueError):
            self.verify(provider,{"image":self.pixels(),"image_scope":"crop"})
        self.assertEqual(calls,[])
        with self.assertRaises(PermissionError):self.provider(allow_cloud=False)

    def test_three_view_reservation_is_conservative_and_existing_budget_cannot_expand(self):
        provider,_=self.provider()
        targeted,_=self.provider(context_view_policy="targeted",max_context_crops=1)
        self.assertEqual(provider.max_input_views,3)
        self.assertEqual(provider.max_input_tokens,3*32768)
        self.assertAlmostEqual(provider.required_reservation_usd,.278528)
        self.assertAlmostEqual(targeted.required_reservation_usd,.212992)
        self.assertEqual(provider.reasoning_effort,targeted.reasoning_effort)
        self.assertEqual(provider.max_output_tokens,targeted.max_output_tokens)
        ledger=BudgetLedger(VerificationConfig(hourly_cost_limit_usd=.25,daily_cost_limit_usd=.25,
            max_request_cost_usd=.25,budget_path=None))
        try:
            accepted,reason=ledger.reserve("scene-request",1000.,provider.required_reservation_usd)
            self.assertFalse(accepted)
            self.assertIn(reason,("hourly_cost_limit","daily_cost_limit"))
            self.assertEqual(ledger.snapshot(1000.)["day_calls"],0)
        finally:ledger.close()

    def test_default_targeted_payload_and_instructions_are_unchanged(self):
        explicit,first_calls=self.provider(context_view_policy="targeted")
        second_calls=[]
        def transport(payload,key,*,timeout):
            second_calls.append(deepcopy(payload))
            return {"status":"completed","output":[{"content":[{"type":"output_text",
                "text":json.dumps(response())}]}]}
        implicit=OpenAIVisionProvider(allow_cloud=True,model="gpt-6.2-sol",reasoning_effort="medium",
            input_usd_per_million=2.,output_usd_per_million=10.,max_output_tokens=8192,timeout=60.,
            response_style="concise",context_crops=True,max_context_crops=2,transport=transport)
        pixels=self.pixels();a=self.verify(explicit,target_request(pixels));b=self.verify(implicit,target_request(pixels))
        self.assertEqual(first_calls,second_calls)
        self.assertEqual(first_calls[0]["instructions"],CONCISE_FULL_FRAME_INSTRUCTIONS)
        self.assertNotIn(SCENE_DETAIL_INSTRUCTIONS,first_calls[0]["instructions"])
        self.assertEqual(a["prompt_version"],b["prompt_version"])
        self.assertNotIn("_scene_detail_v1",b["prompt_version"])
        self.assertEqual(explicit.required_reservation_usd,implicit.required_reservation_usd)

    def test_open_vocabulary_uncertainty_raw_audit_and_source_coordinates_are_preserved(self):
        objects=[{"object_class":"unfamiliar apparatus","candidate_class":None,"uncertainty":.1,
            "bbox_xyxy":[64,32,128,96],"visibility":"visible"},
            {"object_class":"electronic module","candidate_class":None,"uncertainty":.8,
             "bbox_xyxy":[1,2,10,20],"visibility":"uncertain"}]
        provider,calls=self.provider(value=response(objects));pixels=self.pixels((400,800))
        result=self.verify(provider,{"image":pixels,"image_scope":"full_frame","targets":[]})
        self.assertEqual(result["raw_observed_image_size"],[512,256])
        self.assertEqual(result["raw_observed_objects"][0]["bbox_xyxy"],[64,32,128,96])
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"],[100.,50.,200.,150.])
        self.assertEqual(result["observed_objects"][0]["object_class"],"unfamiliar apparatus")
        self.assertEqual(result["raw_observed_objects"][1]["bbox_xyxy"],[1,2,10,20])
        self.assertIsNone(result["observed_objects"][1]["object_class"])
        self.assertIsNone(result["observed_objects"][1]["bbox_xyxy"])
        self.assertEqual(result["observed_objects"][1]["candidate_class"],"electronic module")
        description=next(json.loads(item["text"]) for item in calls[0]["input"][0]["content"]
            if item["type"]=="input_text" and item["text"].startswith('{"context_view_id": "scene_tile_'))
        box=result["image_views"][1]["source_bbox_xyxy"]
        self.assertEqual(description["bounds_in_first_full_frame_xyxy"],
            [round(coordinate*.64,4)for coordinate in box])
        instructions=calls[0]["instructions"]
        self.assertIn("open vocabulary",instructions)
        self.assertIn("Do not guess",instructions)
        self.assertFalse(result["is_ground_truth"])

    def test_scene_scan_does_not_reduce_object_capacity_or_replace_unknown_names(self):
        objects=[{"object_class":"unfamiliar object "+str(i),"candidate_class":None,
            "uncertainty":.1,"bbox_xyxy":[20,30,45,65],"visibility":"visible"}for i in range(32)]
        provider,calls=self.provider(value=response(objects))
        result=self.verify(provider,target_request(self.pixels()))
        self.assertEqual(len(result["observed_objects"]),32)
        self.assertEqual(len(result["raw_observed_objects"]),32)
        self.assertEqual(result["observed_objects"][-1]["object_class"],"unfamiliar object 31")
        self.assertEqual(calls[0]["text"]["format"]["schema"]["properties"]["observed_objects"]["maxItems"],32)

    def test_scene_policy_only_sends_whitelisted_geometry_and_no_request_private_values(self):
        provider,calls=self.provider();self.verify(provider,target_request(self.pixels()))
        payload=json.dumps(calls[0])
        for value in ("private-local-prediction","private-action-answer","private-request-value"):
            self.assertNotIn(value,payload)
        self.assertFalse(calls[0]["store"])
        self.assertEqual(calls[0]["reasoning"],{"effort":"medium"})
        self.assertEqual(calls[0]["max_output_tokens"],8192)
        self.assertTrue(all(item["detail"]=="high" for item in calls[0]["input"][0]["content"]
            if item["type"]=="input_image"))
        self.assertIn("FIRST full-frame image",payload)

    def test_concurrent_verify_assigns_unique_scan_sequences_without_serializing_transport(self):
        count=8;barrier=threading.Barrier(count)
        provider,calls=self.provider(barrier=barrier);pixels=self.pixels()
        with patch.dict("os.environ",{"OPENAI_API_KEY":"synthetic-fixture-key"},clear=True):
            with ThreadPoolExecutor(max_workers=count) as pool:
                results=list(pool.map(lambda _:provider.verify(target_request(pixels)),range(count)))
        self.assertEqual(len(calls),count)
        configs=[result["input_view_configuration"]for result in results]
        self.assertEqual(sorted(x["scene_sequence"]for x in configs),list(range(count)))
        self.assertEqual(sorted(x["scene_tile_id"]for x in configs),[1,1,2,2,3,3,4,4])
        self.assertTrue(all(result["schema_validated"]for result in results))

    def test_missing_key_never_advances_scan_or_attempts_transport(self):
        provider,calls=self.provider();pixels=self.pixels()
        with patch.dict("os.environ",{},clear=True):result=provider.verify(target_request(pixels))
        self.assertFalse(result["network_request_attempted"])
        self.assertEqual(calls,[])
        self.assertEqual(provider._scene_sequence,0)


if __name__=="__main__":unittest.main()
