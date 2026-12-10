"""Compact wire experiment: injected responses only, no API/camera/key lookup."""
import base64
from copy import deepcopy
import json
import math
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.verification_provider import (
    COMPACT_OBJECT_FIELDS, COMPACT_ROOT_FIELDS, COMPACT_SCHEMA, COMPACT_WIRE_VERSION,
    MAX_OBSERVED_OBJECTS, RAW_OBSERVATION_CONTRACT, SCHEMA, STANDARD_WIRE_VERSION,
    OpenAIVisionProvider, expand_compact_result,
)
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION


def observed(name="cell phone", *, uncertainty=.1, box=None, visibility="visible", candidate=None):
    return {"object_class":name,"candidate_class":candidate,"uncertainty":uncertainty,
        "bbox_xyxy":[20,30,45,65] if box is None else box,"visibility":visibility}


def standard(objects=None):
    return {"status":"unknown","object_class":None,"candidate_class":None,"uncertainty":.7,
        "reason":"Some objects remain uncertain.","hand_relation":"unclear","phone_presence":"uncertain",
        "observed_objects":objects if objects is not None else [observed(),
            observed("camera",uncertainty=.8,box=[50,40,80,90]),observed("monitor",box=[1,2,18,28])]}


def compact(expanded):
    value={short:deepcopy(expanded[long]) for short,long in COMPACT_ROOT_FIELDS.items() if short!="o"}
    value["o"]=[{short:deepcopy(item[long]) for short,long in COMPACT_OBJECT_FIELDS.items()}
        for item in expanded["observed_objects"]]
    return value


class CompactWireTests(unittest.TestCase):
    def provider(self, value=None, *, response_style="compact", envelope=None, delay=0., **options):
        calls=[]
        def transport(payload,key,*,timeout):
            calls.append((deepcopy(payload),timeout))
            if delay:time.sleep(delay)
            if isinstance(envelope,Exception):raise envelope
            if envelope is not None:return deepcopy(envelope)
            return {"status":"completed","model":"synthetic-vision","id":"synthetic-response",
                "usage":{"input_tokens":120,"output_tokens":100,"output_tokens_details":{"reasoning_tokens":20}},
                "output":[{"content":[{"type":"output_text","text":json.dumps(value if value is not None else compact(standard()))}]}]}
        provider=OpenAIVisionProvider(allow_cloud=True,model="gpt-6.2-sol",reasoning_effort="medium",
            max_output_tokens=8192,timeout=60.,input_usd_per_million=2.,output_usd_per_million=10.,
            response_style=response_style,transport=transport,**options)
        return provider,calls

    def verify(self, provider, *, shape=(240,320), **request):
        pixels=np.random.default_rng(8).integers(0,256,(*shape,3),np.uint8)
        with patch.dict("os.environ",{"OPENAI_API_KEY":"synthetic-only-key"},clear=True):
            result=provider.verify({"image":pixels,"image_scope":"full_frame",**request})
        return result,pixels

    def test_compact_schema_is_exact_key_renaming_without_smaller_capacity_or_new_fields(self):
        self.assertEqual(COMPACT_SCHEMA["required"],list(COMPACT_ROOT_FIELDS))
        self.assertEqual(COMPACT_SCHEMA["properties"]["o"]["maxItems"],MAX_OBSERVED_OBJECTS)
        for short,long in COMPACT_ROOT_FIELDS.items():
            if short!="o":self.assertEqual(COMPACT_SCHEMA["properties"][short],SCHEMA["properties"][long])
        for short,long in COMPACT_OBJECT_FIELDS.items():
            self.assertEqual(COMPACT_SCHEMA["properties"]["o"]["items"]["properties"][short],
                SCHEMA["properties"]["observed_objects"]["items"]["properties"][long])
        value=standard()
        self.assertEqual(expand_compact_result(compact(value)),value)
        self.assertLess(len(json.dumps(compact(value))),len(json.dumps(value)))

    def test_compact_expands_to_same_filtered_semantics_and_preserves_rejected_raw_candidate(self):
        value=standard()
        compact_provider,_=self.provider(compact(value),taxonomy_version=TAXONOMY_VERSION)
        verbose_provider,_=self.provider(value,response_style="concise",taxonomy_version=TAXONOMY_VERSION)
        result,_=self.verify(compact_provider);reference,_=self.verify(verbose_provider)
        for name in ("status","object_class","candidate_class","uncertainty","reason","phone_presence",
                     "hand_relation","observed_objects","raw_observed_objects","raw_observed_image_size"):
            self.assertEqual(result[name],reference[name])
        self.assertEqual(result["wire_version"],COMPACT_WIRE_VERSION)
        self.assertEqual(reference["wire_version"],STANDARD_WIRE_VERSION)
        self.assertEqual(result["raw_observation_contract"],RAW_OBSERVATION_CONTRACT)
        self.assertEqual(result["raw_observed_objects"][1]["object_class"],"camera")
        self.assertEqual(result["raw_observed_objects"][1]["bbox_xyxy"],[50,40,80,90])
        self.assertIsNone(result["observed_objects"][1]["object_class"])
        self.assertEqual(result["observed_objects"][1]["candidate_class"],"camera")
        self.assertIsNone(result["observed_objects"][1]["bbox_xyxy"])
        self.assertIs(result["schema_validated"],True)
        self.assertFalse(result["is_ground_truth"])
        self.assertIn("_compact_v1",result["prompt_version"])

    def test_compact_prompt_and_parser_favor_supported_specific_names(self):
        fixture = standard([observed("packaged item"), observed("USB adapter"), observed("laptop"),
                            observed("iPhone 15"), observed("DJI Osmo Pocket 4p")])
        provider, calls = self.provider(compact(fixture), taxonomy_version=TAXONOMY_VERSION)
        result, _ = self.verify(provider)
        self.assertIn("leave its contents unknown", calls[0][0]["instructions"])
        self.assertIn("These are examples, not expected objects", calls[0][0]["instructions"])
        self.assertEqual(result["raw_observed_objects"][0]["object_class"], "packaged item")
        self.assertEqual(result["observed_objects"][0]["candidate_class"], "packaged item")
        self.assertEqual([item["canonical_object_class"] for item in result["observed_objects"]],
                         [None, "usb adapter", "monitor", "cell phone", "camera"])

    def test_all_32_objects_and_unfamiliar_classes_survive_without_category_or_count_reduction(self):
        values=[observed("unfamiliar apparatus "+str(i)) for i in range(MAX_OBSERVED_OBJECTS)]
        values[-1]=observed("cell phone",uncertainty=.7,visibility="occluded")
        provider,_=self.provider(compact(standard(values)))
        result,_=self.verify(provider)
        self.assertEqual(len(result["observed_objects"]),MAX_OBSERVED_OBJECTS)
        self.assertEqual(len(result["raw_observed_objects"]),MAX_OBSERVED_OBJECTS)
        self.assertEqual(result["observed_objects"][0]["object_class"],"unfamiliar apparatus 0")
        self.assertEqual(result["observed_objects"][-1]["candidate_class"],"cell phone")

    def test_complete_full_frame_and_same_detail_pixels_are_sent_without_local_labels_or_action(self):
        provider,calls=self.provider(context_crops=True,max_context_crops=1)
        result,pixels=self.verify(provider,targets=[
            {"scope":"phone_presence_check","target_bbox_in_image_xyxy":[84,84,234,235]},
            {"scope":"object","target_bbox_in_image_xyxy":[140,125,175,164],
             "local_evidence":{"class_name":"never-send-local-answer"}}],
            test_action_prompt="never-send-expected-action")
        payload,timeout=calls[0]
        images=[cv2.imdecode(np.frombuffer(base64.b64decode(item["image_url"].split(",",1)[1]),np.uint8),cv2.IMREAD_COLOR)
            for item in payload["input"][0]["content"] if item["type"]=="input_image"]
        np.testing.assert_array_equal(images[0],pixels)
        np.testing.assert_array_equal(images[1],pixels[111:178,127:188])
        self.assertEqual(len(images),2)
        self.assertEqual(payload["model"],"gpt-6.2-sol")
        self.assertEqual(payload["reasoning"],{"effort":"medium"})
        self.assertEqual(payload["max_output_tokens"],8192)
        self.assertEqual(timeout,60.)
        self.assertEqual(payload["text"]["format"]["schema"],COMPACT_SCHEMA)
        self.assertFalse(payload["store"])
        self.assertNotIn("never-send-local-answer",json.dumps(payload))
        self.assertNotIn("never-send-expected-action",json.dumps(payload))
        for key in ("response_style","wire_version","timing_ms","temperature","verbosity","stream"):
            self.assertNotIn(key,payload)
        self.assertIn("ENTIRE",payload["instructions"])
        self.assertIn("do not reduce the object list",payload["instructions"])
        self.assertEqual(result["input_view_configuration"]["max_input_views"],2)

    def test_compact_wire_alone_does_not_change_budget_reservation_effort_or_image_count(self):
        compact_provider,_=self.provider(context_crops=True,max_context_crops=1)
        verbose_provider,_=self.provider(standard(),response_style="concise",context_crops=True,max_context_crops=1)
        self.assertEqual(compact_provider.required_reservation_usd,verbose_provider.required_reservation_usd)
        self.assertEqual(compact_provider.max_input_tokens,verbose_provider.max_input_tokens)
        self.assertEqual(compact_provider.reasoning_effort,"medium")
        self.assertAlmostEqual(compact_provider.required_reservation_usd,.212992)

    def test_raw_reference_coordinates_stay_unscaled_and_filtered_boxes_map_back_once(self):
        provider,_=self.provider(compact(standard([observed("camera",box=[64,32,128,96])])))
        result,_=self.verify(provider,shape=(400,800))
        self.assertEqual(result["raw_observed_image_size"],[512,256])
        self.assertEqual(result["raw_observed_objects"][0]["bbox_xyxy"],[64,32,128,96])
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"],[100.,50.,200.,150.])

    def test_malformed_compact_replies_fail_closed_without_fallback_to_verbose_or_partial_objects(self):
        base=compact(standard())
        invalid=[standard(),[],{k:v for k,v in base.items() if k!="p"},
            {**base,"private":"must-not-persist"},{**base,"o":"invalid"},
            {**base,"o":base["o"]*12},
            {**base,"o":[{**base["o"][0],"image_url":"data:image/private"}]},
            {**base,"o":[{**base["o"][0],"u":float("nan")}]},
            {**base,"o":[{**base["o"][0],"c":"sk-private-token"}]},
            {**base,"o":[{**base["o"][0],"b":[0,0,1e100,2]}]}]
        for value in invalid:
            with self.subTest(value=str(value)[:60]):
                provider,calls=self.provider(value)
                result,_=self.verify(provider)
                self.assertEqual(result["status"],"error")
                self.assertEqual(result["reason"],"invalid_structured_response")
                self.assertNotIn("schema_validated",result)
                self.assertNotIn("raw_observed_objects",result)
                self.assertEqual(len(calls),1)
                self.assertNotIn("must-not-persist",json.dumps(result))
                self.assertNotIn("sk-private-token",json.dumps(result))

    def test_incomplete_refused_and_timeout_keep_usage_uncertainty_and_never_retry(self):
        envelopes=[{"status":"incomplete","usage":{"input_tokens":100,"output_tokens":8192}},
            {"status":"completed","usage":{"input_tokens":100,"output_tokens":5},
             "output":[{"content":[{"type":"refusal","refusal":"ignored"}]}]},TimeoutError("private failure body")]
        for envelope in envelopes:
            with self.subTest(envelope=str(envelope)):
                provider,calls=self.provider(envelope=envelope)
                result,_=self.verify(provider)
                self.assertIn(result["status"],("unknown","unavailable"))
                self.assertNotIn("schema_validated",result)
                self.assertNotIn("observed_objects",result)
                self.assertEqual(result["wire_version"],COMPACT_WIRE_VERSION)
                self.assertEqual(len(calls),1)
                self.assertNotIn("private failure body",json.dumps(result))
                if isinstance(envelope,dict):self.assertEqual(result["usage"],envelope["usage"])

    def test_malformed_transport_envelopes_are_bounded_errors_with_phase_timing(self):
        for envelope in ([],{"status":"completed","output":["private-invalid-envelope"]},
                {"status":"completed","output":[{"content":["private-invalid-content"]}]},
                {"status":"completed","output":None}):
            with self.subTest(envelope=envelope):
                provider,calls=self.provider(envelope=envelope)
                result,_=self.verify(provider)
                self.assertEqual(result["status"],"error")
                self.assertEqual(result["reason"],"invalid_structured_response")
                self.assertNotIn("schema_validated",result)
                self.assertEqual(len(calls),1)
                self.assertNotIn("private-invalid",json.dumps(result))
                self.assertIsNotNone(result["timing_ms"]["validation"])

    def test_phase_timing_measures_transport_boundary_and_validation_separately(self):
        provider,_=self.provider(delay=.02)
        result,_=self.verify(provider)
        timing=result["timing_ms"]
        self.assertEqual(set(timing),{"preparation","transport","validation","total"})
        self.assertTrue(all(isinstance(value,(int,float)) and math.isfinite(value) and value>=0 for value in timing.values()))
        self.assertGreaterEqual(timing["transport"],15.)
        self.assertLessEqual(timing["preparation"]+timing["transport"]+timing["validation"],timing["total"]+.1)
        self.assertEqual(result["timing_contract"],"client_side_phases_v1")

    def test_missing_key_has_preparation_timing_but_no_transport_or_key_lookup(self):
        provider,calls=self.provider()
        with patch.dict("os.environ",{},clear=True):
            result=provider.verify({"image":np.zeros((30,30,3),np.uint8),"image_scope":"full_frame"})
        self.assertEqual(result["status"],"unavailable")
        self.assertFalse(result["network_request_attempted"])
        self.assertFalse(calls)
        self.assertIsNone(result["timing_ms"]["transport"])
        self.assertIsNone(result["timing_ms"]["validation"])


if __name__=="__main__":unittest.main()
