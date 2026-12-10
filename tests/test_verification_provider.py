"""Structured names/phone evidence with injected transport; no real AI calls."""
import base64
import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.verification_provider import (
    MAX_OBSERVED_OBJECTS, SCHEMA, validate_result, OpenAIVisionProvider, MockVisionProvider,
    PROMPT_VERSION, FULL_FRAME_INSTRUCTIONS, CONCISE_FULL_FRAME_INSTRUCTIONS,
    CONTEXT_SELECTION_VERSION, RAW_OBSERVATION_CONTRACT, audit_raw_observed_objects,
)
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION


def observation(name="cell phone", *, uncertainty=.1, box=None, visibility="visible", candidate=None):
    return {"object_class": name, "candidate_class": candidate, "uncertainty": uncertainty,
            "bbox_xyxy": [2, 2, 15, 18] if box is None else box, "visibility": visibility}


class ProviderEvidenceTests(unittest.TestCase):
    def test_ambiguous_name_survives_as_candidate_without_becoming_confirmed(self):
        value = validate_result({"status": "ambiguous", "object_class": "Keyboard", "uncertainty": .5,
                                 "reason": "Small keys are partly hidden"})
        self.assertIsNone(value["object_class"])
        self.assertEqual(value["candidate_class"], "keyboard")
        self.assertIn("keys", value["reason"])
        self.assertFalse(value["is_ground_truth"])

    def test_high_uncertainty_confirmation_keeps_name_and_abstains(self):
        value = validate_result({"status": "confirmed_candidate", "object_class": "laptop", "uncertainty": .7})
        self.assertEqual(value["status"], "ambiguous")
        self.assertEqual(value["candidate_class"], "laptop")
        self.assertIsNone(value["object_class"])

    def test_vague_target_stays_ambiguous_even_if_the_suggested_name_is_specific(self):
        value = validate_result({"status": "confirmed_candidate", "object_class": "Packaged-item",
                                 "candidate_class": "jelly", "uncertainty": .05})
        self.assertEqual(value["status"], "ambiguous")
        self.assertIsNone(value["object_class"])
        self.assertEqual(value["candidate_class"], "jelly")

    def test_generic_scene_objects_keep_candidate_geometry_and_raw_names(self):
        raw = [observation("Small handheld item"), observation("white cylindrical object"),
               observation("foil sachet"), observation("jelly"), observation("snack package"),
               observation("laptop"), observation("cell phone"), observation("camera")]
        provider = self.provider({"status": "confirmed_candidate", "object_class": None, "uncertainty": .05,
                                  "observed_objects": raw})
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((40, 40, 3), np.uint8),
                                      "scope": "object", "image_scope": "full_frame"})
        self.assertEqual(result["status"], "confirmed_candidate")
        self.assertEqual(result["raw_observed_objects"], raw)
        self.assertEqual([obj["object_class"] for obj in result["observed_objects"]],
                         [None, None, "foil sachet", "jelly", "snack package", "laptop", "cell phone", "camera"])
        self.assertEqual(result["observed_objects"][0]["candidate_class"], "small handheld item")
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"], [2, 2, 15, 18])

    def test_a_whole_scene_with_only_placeholder_names_abstains(self):
        result = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .05,
                                  "observed_objects": [observation("small container")]},
                                 image_scope="full_frame", image_size=(30, 30))
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["observed_objects"][0]["candidate_class"], "small container")
        self.assertIsNone(result["observed_objects"][0]["object_class"])

    def test_phone_region_can_report_several_specific_objects_without_one_region_label(self):
        value = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "phone_presence": "present", "observed_objects": [observation(), observation("bottle")]},
            scope="phone_presence_check", image_size=(30, 30))
        self.assertEqual(value["phone_presence"], "present")
        self.assertIsNone(value["object_class"])
        self.assertEqual([o["object_class"] for o in value["observed_objects"]], ["cell phone", "bottle"])

    def test_absence_is_region_scoped_and_possible_phone_prevents_negative(self):
        value = validate_result({"status": "ambiguous", "object_class": None, "uncertainty": .1,
            "phone_presence": "not_visible", "observed_objects": [observation(None, uncertainty=.6, candidate="phone")]},
            scope="phone_presence_check", image_size=(30, 30))
        self.assertEqual(value["phone_presence"], "uncertain")
        self.assertEqual(value["observed_objects"][0]["candidate_class"], "phone")

    def test_outside_or_occluded_boxes_preserve_names_but_not_fabricated_positions(self):
        for item in (observation(box=[2, 2, 500, 500]), observation(visibility="occluded")):
            value = validate_result({"status": "ambiguous", "uncertainty": .1, "phone_presence": "present",
                                     "observed_objects": [item]}, scope="phone_presence_check", image_size=(30, 30))
            self.assertEqual(value["phone_presence"], "uncertain")
            self.assertIsNone(value["observed_objects"][0]["bbox_xyxy"])
            self.assertEqual(value["observed_objects"][0]["candidate_class"], "cell phone")

    def test_head_context_reports_names_without_claiming_single_object_identity(self):
        value = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [observation("laptop"), observation("keyboard")]},
            scope="head_context_check", image_size=(30, 30))
        self.assertEqual(len(value["observed_objects"]), 2)
        self.assertIsNone(value["object_class"])

    def test_missing_key_region_preserves_specific_non_phone_names(self):
        value = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [observation("laptop"), observation("keyboard")]},
            scope="hand_key_items_check", image_size=(30, 30))
        self.assertEqual([o["object_class"] for o in value["observed_objects"]], ["laptop", "keyboard"])
        self.assertIsNone(value["object_class"])

    def provider(self, result):
        def transport(*args, **kwargs):
            return {"status": "completed", "usage": {"input_tokens": 1, "output_tokens": 1},
                    "output": [{"content": [{"type": "output_text", "text": json.dumps(result)}]}]}
        return OpenAIVisionProvider(allow_cloud=True, model="test", input_usd_per_million=1.,
                                   output_usd_per_million=1., transport=transport)

    def test_adjacent_named_object_cannot_replace_indicated_target(self):
        provider = self.provider({"status": "confirmed_candidate", "object_class": "bottle", "uncertainty": .1,
            "observed_objects": [observation("bottle", box=[50, 50, 75, 75])]})
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((100, 100, 3), np.uint8),
                                     "target_bbox_in_image_xyxy": [2, 2, 20, 20], "scope": "object"})
        self.assertEqual(value["status"], "ambiguous")
        self.assertEqual(value["candidate_class"], "bottle")
        self.assertIn("outside", value["reason"])

    def test_resized_image_boxes_return_in_request_pixel_coordinates(self):
        provider = self.provider({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "phone_presence": "present", "observed_objects": [observation(box=[64, 32, 128, 96])]})
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((400, 800, 3), np.uint8), "scope": "phone_presence_check"})
        self.assertEqual(value["observed_objects"][0]["bbox_xyxy"], [100., 50., 200., 150.])
        self.assertEqual(value["observed_image_size"], [800, 400])

    def test_phone_and_key_item_goals_share_one_structured_request(self):
        payloads = []
        response = {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
                    "phone_presence": "present", "observed_objects": [observation(), observation("laptop")]}
        def transport(payload, *args, **kwargs):
            payloads.append(payload)
            return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="test", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((30, 30, 3), np.uint8), "scope": "phone_presence_check",
                "verification_tasks": ["phone_presence", "hand_key_items"],
                "key_item_classes": ["cell phone", "computer"]})
        self.assertEqual(len(payloads), 1)
        prompt = payloads[0]["input"][0]["content"][0]["text"]
        self.assertIn("computer", prompt)
        self.assertIn("phone_presence", prompt)
        self.assertEqual(value["phone_presence"], "present")
        self.assertEqual(len(value["observed_objects"]), 2)

    def test_full_frame_scene_has_independent_objects_and_no_global_identity(self):
        result = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "phone_presence": "present", "observed_objects": [observation(), observation("laptop", box=[35, 4, 75, 60]),
                                                                  observation("bottle", box=[80, 30, 95, 90])]},
            image_scope="full_frame", image_size=(100, 100))
        self.assertIsNone(result["object_class"])
        self.assertEqual(result["image_scope"], "full_frame")
        self.assertEqual([item["object_class"] for item in result["observed_objects"]], ["cell phone", "laptop", "bottle"])

    def test_full_frame_transports_entire_unannotated_image_and_geometry_only(self):
        import cv2
        payloads = []
        source = np.zeros((48, 64, 3), np.uint8)
        source[0, 0], source[0, -1], source[-1, 0], source[-1, -1] = [12, 24, 36], [50, 60, 70], [80, 90, 100], [111, 122, 133]
        source[20:30, 30:40] = [3, 130, 90]
        result = {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
                  "phone_presence": "not_visible", "observed_objects": [observation("keyboard")]}
        def transport(payload, *args, **kwargs):
            payloads.append(payload)
            return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": json.dumps(result)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="fixture", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        request = {"image": source, "image_scope": "full_frame", "scope": "object",
            "targets": [{"scope": "object", "target_bbox_in_image_xyxy": [2, 2, 15, 18],
                         "local_evidence": {"object_class": "secret_wrong_prediction"}, "track_id": "private_track"},
                        {"scope": "head_context_check", "target_bbox_in_image_xyxy": [30, 4, 60, 40]}],
            "session_id": "private_session", "local_evidence": {"label": "private_prediction"}}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            output = provider.verify(request)
        self.assertEqual(len(payloads), 1)
        content = payloads[0]["input"][0]["content"]
        actual = cv2.imdecode(np.frombuffer(base64.b64decode(content[1]["image_url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(actual, source)
        prompt = content[0]["text"]
        self.assertIn("entire image", prompt)
        self.assertIn("not crops", prompt)
        self.assertIn("[30.0, 4.0, 60.0, 40.0]", prompt)
        for private in ("secret_wrong_prediction", "private_track", "private_session", "private_prediction"):
            self.assertNotIn(private, prompt)
        self.assertIn("ENTIRE", payloads[0]["instructions"])
        self.assertFalse(payloads[0]["store"])
        self.assertEqual(output["image_scope"], "full_frame")

    def test_full_frame_allows_objects_outside_attention_target(self):
        provider = self.provider({"status": "confirmed_candidate", "object_class": "bottle", "uncertainty": .1,
            "observed_objects": [observation("bottle", box=[50, 50, 75, 75])]})
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((100, 100, 3), np.uint8), "image_scope": "full_frame",
                                    "target_bbox_in_image_xyxy": [2, 2, 20, 20], "scope": "object"})
        self.assertEqual(value["status"], "confirmed_candidate")
        self.assertEqual(value["observed_objects"][0]["object_class"], "bottle")
        self.assertNotIn("outside", value["reason"])

    def test_full_frame_resized_box_mapping_uses_actual_axis_dimensions(self):
        provider = self.provider({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [observation("keyboard", box=[64, 32, 128, 96])]})
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((403, 801, 3), np.uint8), "image_scope": "full_frame"})
        actual = value["observed_objects"][0]["bbox_xyxy"]
        np.testing.assert_allclose(actual, [64 * 801 / 512, 32 * 403 / 258, 128 * 801 / 512, 96 * 403 / 258])
        self.assertEqual(value["observed_image_size"], [801, 403])

    def test_full_frame_schema_capacity_is_bounded_but_exceeds_old_region_limit(self):
        count = 20
        self.assertGreater(MAX_OBSERVED_OBJECTS, count)
        self.assertEqual(SCHEMA["properties"]["observed_objects"]["maxItems"], MAX_OBSERVED_OBJECTS)
        result = validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [observation("cup") for _ in range(count)]}, image_scope="full_frame", image_size=(30, 30))
        self.assertEqual(len(result["observed_objects"]), count)
        with self.assertRaises(ValueError):
            validate_result({"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
                "observed_objects": [observation("cup") for _ in range(MAX_OBSERVED_OBJECTS + 1)]}, image_scope="full_frame")

    def test_full_frame_mock_keeps_scene_observations_and_uncertain_positions(self):
        provider = MockVisionProvider({"default": {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [observation("laptop"), observation(None, candidate="camera", uncertainty=.7)]}})
        output = provider.verify({"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(output["observed_objects"][1]["candidate_class"], "camera")
        self.assertIsNone(output["observed_objects"][1]["bbox_xyxy"])
        self.assertTrue(output["is_mock"])
        self.assertFalse(output["network_request_attempted"])

    def test_more_output_capacity_increases_reservation_without_overriding_budget(self):
        provider = self.provider({})
        self.assertEqual(provider.max_output_tokens, 2048)
        self.assertEqual(provider.required_reservation_usd, (32768 + 2048) / 1_000_000)

    def test_incomplete_whole_frame_output_never_becomes_empty_scene_success(self):
        def transport(*args, **kwargs):
            return {"status": "incomplete", "usage": {"input_tokens": 10, "output_tokens": 2048}}
        provider = OpenAIVisionProvider(allow_cloud=True, model="fixture", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "incomplete_response")
        self.assertEqual(result["image_scope"], "full_frame")
        self.assertNotIn("observed_objects", result)
        self.assertNotIn("schema_validated",result)

    def test_completed_valid_unknown_scene_retains_clear_annotations_and_transport_contract(self):
        provider=self.provider({"status":"unknown","object_class":None,"uncertainty":.8,
            "phone_presence":"uncertain","observed_objects":[observation("laptop",uncertainty=.08),
                observation(None,candidate="cell phone",uncertainty=.8)]})
        with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
            result=provider.verify({"image":np.ones((30,30,3),np.uint8),"image_scope":"full_frame"})
        self.assertEqual(result["status"],"unknown")
        self.assertEqual(result["annotation_transport_status"],"valid")
        self.assertEqual(result["response_status"],"completed")
        self.assertIs(result["schema_validated"],True)
        self.assertEqual(result["annotation_contract_version"],"per_object_annotation_v1")
        self.assertEqual(result["observed_objects"][0]["object_class"],"laptop")
        self.assertFalse(result["is_ground_truth"])

    def test_refusal_incomplete_and_invalid_response_never_get_trusted_annotation_markers(self):
        responses=({"status":"completed","output":[{"content":[{"type":"refusal"}]}]},
                   {"status":"incomplete","output":[]},
                   {"status":"completed","output":[{"content":[{"type":"output_text","text":"invalid json"}]}]},
                   {"output":[{"content":[{"type":"output_text","text":"{}"}]}]})
        for response in responses:
            with self.subTest(response=response):
                provider=OpenAIVisionProvider(allow_cloud=True,model="fixture",input_usd_per_million=1.,
                    output_usd_per_million=1.,transport=lambda *args,**kwargs:response)
                with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
                    result=provider.verify({"image":np.ones((30,30,3),np.uint8),"image_scope":"full_frame"})
                self.assertNotIn("schema_validated",result)
                self.assertNotIn("annotation_transport_status",result)

    def test_mock_transport_contract_requires_explicit_fixture_opt_in(self):
        request={"image":np.ones((30,30,3),np.uint8),"image_scope":"full_frame"}
        default=MockVisionProvider().verify(request)
        self.assertNotIn("schema_validated",default)
        fixture={"status":"unknown","uncertainty":.8,"observed_objects":[observation("laptop",uncertainty=.08)],
            "annotation_transport_status":"valid","response_status":"completed","schema_validated":True}
        result=MockVisionProvider({"default":fixture}).verify(request)
        self.assertIs(result["schema_validated"],True)
        self.assertEqual(result["status"],"unknown")

    def test_legacy_provider_omits_unspecified_reasoning_parameter(self):
        payloads = []
        response = {"status": "unknown", "object_class": None, "uncertainty": 1.}
        def transport(payload, *args, **kwargs):
            payloads.append(payload)
            return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="legacy-fixture", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            value = provider.verify({"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame"})
        self.assertNotIn("reasoning", payloads[0])
        self.assertIsNone(value["reasoning_effort"])
        self.assertEqual(value["max_output_tokens"], 2048)

    def test_astra_high_8192_tokens_keeps_complete_320_frame_and_cost_reservation(self):
        import cv2
        payloads, timeouts = [], []
        source = np.zeros((240, 320, 3), np.uint8)
        source[0, 0], source[0, -1], source[-1, 0], source[-1, -1] = [13, 24, 31], [42, 55, 63], [71, 84, 99], [104, 117, 125]
        response = {"status": "unknown", "object_class": None, "uncertainty": .8, "phone_presence": "uncertain",
                    "observed_objects": [observation("keyboard", uncertainty=.1)]}
        def transport(payload, key, *, timeout):
            payloads.append(payload); timeouts.append(timeout)
            return {"status": "completed", "model": "gpt-6.2-astra-fixture", "usage": {"input_tokens": 800,
                "output_tokens": 3000, "output_tokens_details": {"reasoning_tokens": 2000}},
                "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="gpt-6.2-astra", input_usd_per_million=8.,
            output_usd_per_million=40., max_output_tokens=8192, reasoning_effort="high", timeout=60., transport=transport)
        self.assertAlmostEqual(provider.required_reservation_usd, .589824)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": source, "image_scope": "full_frame"})
        self.assertEqual(payloads[0]["reasoning"], {"effort": "high"})
        self.assertEqual(payloads[0]["max_output_tokens"], 8192)
        self.assertEqual(timeouts, [60.])
        content = payloads[0]["input"][0]["content"]
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(content[1]["image_url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(decoded, source)
        self.assertEqual(result["reasoning_effort"], "high")
        self.assertEqual(result["max_output_tokens"], 8192)
        self.assertEqual(result["max_input_tokens_reservation"], 32768)
        self.assertAlmostEqual(result["required_reservation_usd"], .589824)
        self.assertEqual(result["usage"]["output_tokens_details"]["reasoning_tokens"], 2000)
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["observed_objects"][0]["object_class"], "keyboard")
        self.assertIs(result["schema_validated"], True)

    def test_global_context_prompt_uses_neutral_region_ids_and_no_local_predictions(self):
        payloads = []
        response = {"status": "unknown", "object_class": None, "uncertainty": 1.}
        def transport(payload, *args, **kwargs):
            payloads.append(payload)
            return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="fixture", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            provider.verify({"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame", "targets": [
                {"target_id": "private_model_target", "track_id": "private_track", "class_name": "wrong_yolo_label",
                 "target_bbox_in_image_xyxy": [2, 2, 12, 18]},
                {"target_bbox_in_image_xyxy": [15, 3, 28, 29]}]})
        prompt = payloads[0]["input"][0]["content"][0]["text"]
        self.assertIn('"target_id": "region_001"', prompt)
        self.assertIn('"target_id": "region_002"', prompt)
        for private in ("private_model_target", "private_track", "wrong_yolo_label"):
            self.assertNotIn(private, prompt)
        instructions = payloads[0]["instructions"]
        for phrase in ("whole scene", "isolated crop", "relative object scale", "hinge", "continuity", "supporting surfaces",
                       "independently for each object", "brief summary of visible supporting evidence"):
            self.assertIn(phrase, instructions)

    def test_reasoning_and_extended_token_timeout_bounds_are_explicit_and_validated(self):
        def make(**options):
            return OpenAIVisionProvider(allow_cloud=True, model=options.pop("model", "fixture"),
                input_usd_per_million=1., output_usd_per_million=1., **options)
        for model in ("gpt-6.2-astra", "gpt-6.2-astra-2026-12-01", "gpt-6.2-sol"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                make(model=model, reasoning_effort="none")
        for options in ({"reasoning_effort": "unsupported"}, {"max_output_tokens": 32769}, {"max_output_tokens": 127},
                        {"max_output_tokens": 8192.5}, {"max_output_tokens": True}, {"timeout": 601}, {"timeout": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                make(**options)
        for effort in (None, "none", "low", "medium", "high", "xhigh", "max"):
            self.assertEqual(make(reasoning_effort=effort, max_output_tokens=16384, timeout=600).reasoning_effort, effort)

    def test_high_reasoning_incomplete_output_records_usage_but_no_trusted_annotations(self):
        def transport(*args, **kwargs):
            return {"status": "incomplete", "usage": {"input_tokens": 800, "output_tokens": 8192,
                "output_tokens_details": {"reasoning_tokens": 8192}},
                "output": [{"content": [{"type": "output_text", "text": '{"observed_objects":['}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="gpt-6.2-astra", input_usd_per_million=8.,
            output_usd_per_million=40., max_output_tokens=8192, reasoning_effort="high", transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((240, 320, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["reason"], "incomplete_response")
        self.assertEqual(result["reasoning_effort"], "high")
        self.assertEqual(result["usage"]["output_tokens"], 8192)
        self.assertNotIn("observed_objects", result)
        self.assertNotIn("schema_validated", result)

    def test_explicit_offline_long_timeout_preserves_max_effort_store_false_and_single_attempt(self):
        payloads, timeouts = [], []
        def transport(payload, key, *, timeout):
            payloads.append(payload); timeouts.append(timeout)
            raise TimeoutError("fixture timeout; no real network call")
        provider = OpenAIVisionProvider(allow_cloud=True, model="gpt-6.1-terra", input_usd_per_million=1.,
            output_usd_per_million=5., max_output_tokens=16384, reasoning_effort="max", timeout=600., transport=transport)
        self.assertAlmostEqual(provider.required_reservation_usd, .114688)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((240, 320, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(timeouts, [600.])
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["reasoning"], {"effort": "max"})
        self.assertEqual(payloads[0]["max_output_tokens"], 16384)
        self.assertFalse(payloads[0]["store"])
        self.assertNotIn("background", payloads[0])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["error_code"], "request_timeout")
        self.assertEqual(result["timeout_seconds"], 600.)
        self.assertEqual(result["reasoning_effort"], "max")
        self.assertEqual(result["max_output_tokens"], 16384)
        self.assertTrue(result["network_request_attempted"])
        self.assertIsNone(result["usage"])
        self.assertNotIn("observed_objects", result)
        self.assertNotIn("schema_validated", result)
        self.assertNotIn("fixture timeout", result["reason"])

    def test_default_timeout_stays_short_and_transport_network_errors_are_unavailable(self):
        class TransportNetworkError(Exception):
            code = "network_error"
        calls = []
        def transport(*args, **kwargs):
            calls.append(kwargs["timeout"])
            raise TransportNetworkError("Do not leak details")
        provider = OpenAIVisionProvider(allow_cloud=True, model="fixture", input_usd_per_million=1.,
                                       output_usd_per_million=1., transport=transport)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(calls, [20.])
        self.assertEqual(provider.timeout, 20.)
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["error_code"], "network_error")
        self.assertEqual(result["timeout_seconds"], 20.)
        self.assertNotIn("observed_objects", result)
        self.assertNotIn("schema_validated", result)

    def test_default_http_transport_preserves_typed_timeout_as_unavailable_without_retry(self):
        from urllib.error import URLError
        from data_collection.Camera import ai_pose_client
        for error in (TimeoutError("private timeout detail"),URLError(TimeoutError("private wrapped detail"))):
            with self.subTest(error_type=type(error).__name__):
                provider=OpenAIVisionProvider(allow_cloud=True,model="fixture",timeout=120.,
                    input_usd_per_million=1.,output_usd_per_million=1.)
                with patch.object(ai_pose_client,"build_opener") as opener, patch.dict(
                        "os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
                    opener.return_value.open.side_effect=error
                    result=provider.verify({"image":np.ones((30,30,3),np.uint8),"image_scope":"full_frame"})
                    opener.return_value.open.assert_called_once()
                self.assertEqual(result["status"],"unavailable")
                self.assertEqual(result["error_code"],"request_timeout")
                self.assertEqual(result["reason"],"request_timeout")
                self.assertTrue(result["network_request_attempted"])
                self.assertIsNone(result["usage"])
                self.assertNotIn("observed_objects",result)
                self.assertNotIn("schema_validated",result)
                self.assertNotIn("private",json.dumps(result))

    def test_explicit_offline_32768_output_bound_preserves_max_and_full_cost_reservation(self):
        payloads = []
        response = {"status": "unknown", "object_class": None, "uncertainty": .8,
                    "observed_objects": [observation("keyboard", uncertainty=.1)]}
        def transport(payload, key, *, timeout):
            payloads.append(payload)
            self.assertEqual(timeout, 600.)
            return {"status": "completed", "usage": {"input_tokens": 1175, "output_tokens": 20000,
                "output_tokens_details": {"reasoning_tokens": 19000}},
                "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="gpt-6.1-terra", input_usd_per_million=1.,
            output_usd_per_million=5., max_output_tokens=32768, reasoning_effort="max", timeout=600., transport=transport)
        self.assertAlmostEqual(provider.required_reservation_usd, .196608)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.ones((240, 320, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(len(payloads), 1)
        self.assertEqual(payloads[0]["max_output_tokens"], 32768)
        self.assertEqual(payloads[0]["reasoning"], {"effort": "max"})
        self.assertFalse(payloads[0]["store"])
        self.assertEqual(result["max_output_tokens"], 32768)
        self.assertAlmostEqual(result["required_reservation_usd"], .196608)
        self.assertEqual(result["reasoning_effort"], "max")
        self.assertIs(result["schema_validated"], True)
        self.assertEqual(result["observed_objects"][0]["object_class"], "keyboard")

    def context_provider(self, *, response=None, **options):
        payloads = []
        response = response or {"status": "unknown", "object_class": None, "uncertainty": 1.}
        def transport(payload, key, *, timeout):
            payloads.append(payload)
            return {"status": "completed", "output": [{"content": [{"type": "output_text", "text": json.dumps(response)}]}]}
        provider = OpenAIVisionProvider(allow_cloud=True, model="fixture", input_usd_per_million=1.,
            output_usd_per_million=1., transport=transport, **options)
        return provider, payloads

    @staticmethod
    def decoded_images(payload):
        import cv2
        return [cv2.imdecode(np.frombuffer(base64.b64decode(item["image_url"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
                for item in payload["input"][0]["content"] if item["type"] == "input_image"]

    def test_optional_context_views_repeat_same_frame_pixels_keep_full_frame_first_and_deduplicate(self):
        source = np.random.default_rng(18).integers(0, 256, (240, 320, 3), np.uint8)
        before = source.copy()
        provider, payloads = self.context_provider(context_crops=True)
        request = {"image": source, "image_scope": "full_frame", "targets": [
            {"target_bbox_in_image_xyxy": [30, 40, 60, 80]},
            {"target_bbox_in_image_xyxy": [31, 41, 61, 81]},
            {"target_bbox_in_image_xyxy": [210, 110, 240, 150]},
            {"target_bbox_in_image_xyxy": [120, 40, 140, 80]}],
            "context_images": [np.full_like(source, 255)], "source_frame_sha256": "not-a-new-image-input"}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify(request)
        images = self.decoded_images(payloads[0])
        self.assertEqual(len(images), 3)
        np.testing.assert_array_equal(images[0], source)
        np.testing.assert_array_equal(source, before)
        views = result["input_view_configuration"]["views"]
        self.assertEqual(result["image_views"], views)
        self.assertEqual(views[0]["source_pixels_sha256"], hashlib.sha256(source.tobytes()).hexdigest())
        self.assertEqual(views[1]["target_ids"], ["region_001", "region_002"])
        for actual, view in zip(images[1:], views[1:]):
            x1, y1, x2, y2 = view["source_bbox_xyxy"]
            np.testing.assert_array_equal(actual, source[y1:y2, x1:x2])
            self.assertEqual(view["input_size"], [x2-x1, y2-y1])
            self.assertEqual(view["coordinate_space"], "request_image_pixels")
            self.assertEqual(view["source_pixels_sha256"], hashlib.sha256(actual.tobytes()).hexdigest())
        self.assertFalse(result["input_view_configuration"]["synthetic_upscaling"])
        self.assertEqual(result["input_view_configuration"]["actual_input_views"], 3)
        self.assertTrue(result["prompt_version"].endswith("_multiview_v1"))
        text = " ".join(item["text"] for item in payloads[0]["input"][0]["content"] if item["type"] == "input_text")
        self.assertIn("not recovered detail", text)
        self.assertIn("never crop-relative coordinates", text)
        self.assertIn("do not count an object twice", text)

    def test_context_view_response_coordinates_stay_in_full_frame_not_crop_space(self):
        response = {"status": "unknown", "object_class": None, "uncertainty": .8,
                    "observed_objects": [observation("keyboard", box=[110, 70, 135, 100], uncertainty=.1)]}
        provider, payloads = self.context_provider(context_crops=True, max_context_crops=1, response=response)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.zeros((240, 320, 3), np.uint8), "image_scope": "full_frame",
                "targets": [{"target_bbox_in_image_xyxy": [110, 70, 135, 100]}]})
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"], [110, 70, 135, 100])
        self.assertEqual(result["status"], "unknown")
        self.assertIs(result["schema_validated"], True)
        self.assertEqual(len(self.decoded_images(payloads[0])), 2)

    def test_context_crop_descriptions_map_to_resized_overview_while_output_maps_back_once(self):
        response = {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
                    "observed_objects": [observation("keyboard", box=[64, 32, 128, 96], uncertainty=.1)]}
        provider, payloads = self.context_provider(context_crops=True, max_context_crops=1, response=response)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.zeros((400, 800, 3), np.uint8), "image_scope": "full_frame",
                "targets": [{"target_bbox_in_image_xyxy": [100, 50, 200, 150]}]})
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"], [100., 50., 200., 150.])
        view = result["input_view_configuration"]["views"][1]
        descriptions = [json.loads(item["text"]) for item in payloads[0]["input"][0]["content"]
                        if item["type"] == "input_text" and item["text"].startswith('{"context_view_id"')]
        self.assertEqual(descriptions[0]["bounds_in_first_full_frame_xyxy"], [v*.64 for v in view["source_bbox_xyxy"]])
        self.assertEqual(self.decoded_images(payloads[0])[0].shape[:2], (256, 512))

    def test_context_crops_skip_invalid_tiny_and_nearly_complete_regions(self):
        provider, payloads = self.context_provider(context_crops=True)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.zeros((240, 320, 3), np.uint8), "image_scope": "full_frame", "targets": [
                {"target_bbox_in_image_xyxy": [-1, 5, 30, 40]}, {"target_bbox_in_image_xyxy": [1, 1, 400, 300]},
                {"target_bbox_in_image_xyxy": [5, 5, 7, 7]}, {"target_bbox_in_image_xyxy": [0, 0, 320, 240]}]})
        self.assertEqual(len(self.decoded_images(payloads[0])), 1)
        self.assertEqual(result["input_view_configuration"]["actual_input_views"], 1)

    def test_hand_associated_small_object_gets_detail_before_broad_hand_or_head(self):
        source=np.random.default_rng(71).integers(0,256,(240,320,3),np.uint8)
        before=source.copy()
        targets=[{"scope":"phone_presence_check","target_bbox_in_image_xyxy":[84,84,234,235]},
            {"scope":"head_context_check","target_bbox_in_image_xyxy":[10,80,100,215]},
            {"scope":"object","target_bbox_in_image_xyxy":[140,125,175,164],
             "local_evidence":{"class_name":"never_send_local_label"},"confidence":.99},
            {"scope":"object","target_bbox_in_image_xyxy":[81,118,103,181]},
            {"scope":"phone_presence_check","target_bbox_in_image_xyxy":[0,0,320,240]}]
        for ordered in (targets,list(reversed(targets)),targets[2:]+targets[:2]):
            provider,payloads=self.context_provider(context_crops=True,max_context_crops=1,response_style="concise")
            reservation=provider.required_reservation_usd
            with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
                result=provider.verify({"image":source,"image_scope":"full_frame","targets":ordered,
                    "test_action_prompt":"never_send_action_as_ground_truth"})
            views=result["image_views"]
            self.assertEqual(len(views),2)
            self.assertEqual(views[1]["source_bbox_xyxy"],[127,111,188,178])
            self.assertLess((188-127)*(178-111),.1*320*240)
            self.assertEqual(result["context_selection_version"],CONTEXT_SELECTION_VERSION)
            self.assertEqual(provider.required_reservation_usd,reservation)
            self.assertEqual(result["input_view_configuration"]["max_input_views"],2)
            decoded=self.decoded_images(payloads[0])
            np.testing.assert_array_equal(decoded[0],source)
            np.testing.assert_array_equal(decoded[1],source[111:178,127:188])
            self.assertNotIn("never_send_local_label",json.dumps(payloads[0]))
            self.assertNotIn("never_send_action_as_ground_truth",json.dumps(payloads[0]))
        np.testing.assert_array_equal(source,before)

    def test_partly_overlapping_object_outside_hand_center_keeps_its_complete_extent(self):
        provider,payloads=self.context_provider(context_crops=True,max_context_crops=1)
        targets=[{"scope":"phone_presence_check","target_bbox_in_image_xyxy":[128,168,225,240]},
            {"scope":"object","target_bbox_in_image_xyxy":[122.58,88.73,146.03,183.83]}]
        with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
            result=provider.verify({"image":np.zeros((240,320,3),np.uint8),"image_scope":"full_frame","targets":targets})
        box=result["image_views"][1]["source_bbox_xyxy"]
        self.assertLessEqual(box[0],122.58);self.assertLessEqual(box[1],88.73)
        self.assertGreaterEqual(box[2],146.03);self.assertGreaterEqual(box[3],183.83)
        self.assertLess((box[2]-box[0])*(box[3]-box[1]),.3*320*240)
        self.assertEqual(len(self.decoded_images(payloads[0])),2)

    def test_no_hand_region_falls_back_to_head_then_original_other_hints(self):
        provider,_=self.context_provider(context_crops=True,max_context_crops=1)
        with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
            result=provider.verify({"image":np.zeros((240,320,3),np.uint8),"image_scope":"full_frame","targets":[
                {"scope":"object","target_bbox_in_image_xyxy":[20,20,50,60]},
                {"scope":"head_context_check","target_bbox_in_image_xyxy":[200,20,240,80]}]})
        self.assertEqual(result["image_views"][1]["target_ids"],["region_002"])

    def test_raw_audit_retains_rejected_candidate_coordinates_without_changing_filtered_output(self):
        values=[observation("Camera",candidate="camera",uncertainty=.8,box=[20,30,46,62]),
            observation("cell phone",uncertainty=.1,visibility="occluded",box=[50,40,65,80])]
        provider,_=self.context_provider(response={"status":"unknown","object_class":None,"uncertainty":.8,
            "observed_objects":values})
        with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
            result=provider.verify({"image":np.zeros((240,320,3),np.uint8),"image_scope":"full_frame"})
        self.assertEqual(result["raw_observed_objects"],values)
        self.assertEqual(result["raw_observation_contract"],RAW_OBSERVATION_CONTRACT)
        self.assertEqual(result["raw_observed_image_size"],[320,240])
        self.assertEqual(result["raw_observed_coordinate_space"],"api_reference_image_pixels")
        for item in result["observed_objects"]:
            self.assertIsNone(item["object_class"])
            self.assertIsNone(item["bbox_xyxy"])
        self.assertEqual(result["observed_objects"][0]["candidate_class"],"camera")

    def test_raw_audit_keeps_api_reference_coordinates_while_accepted_boxes_map_back_once(self):
        values=[observation("camera",box=[64,32,128,96])]
        provider,_=self.context_provider(response={"status":"unknown","object_class":None,"uncertainty":.8,
            "observed_objects":values})
        with patch.dict("os.environ",{"OPENAI_API_KEY":"fixture-not-real"},clear=True):
            result=provider.verify({"image":np.zeros((400,800,3),np.uint8),"image_scope":"full_frame"})
        self.assertEqual(result["raw_observed_objects"][0]["bbox_xyxy"],[64,32,128,96])
        self.assertEqual(result["raw_observed_image_size"],[512,256])
        self.assertEqual(result["observed_objects"][0]["bbox_xyxy"],[100.,50.,200.,150.])

    def test_raw_audit_is_schema_whitelist_bounded_and_never_persists_arbitrary_payload(self):
        value={**observation("camera",box=[-2,2,35,40]),"api_key":"must-not-persist",
            "image":"data:image/png;base64,private","private_metadata":{"secret":"no"}}
        raw=audit_raw_observed_objects([value],(30,30))
        self.assertEqual(set(raw[0]),{"object_class","candidate_class","uncertainty","visibility","bbox_xyxy"})
        self.assertEqual(raw[0]["bbox_xyxy"],[-2,2,35,40])
        self.assertNotIn("must-not-persist",json.dumps(raw))
        self.assertNotIn("data:image",json.dumps(raw))
        for invalid in ([observation()]*33,[{**value,"bbox_xyxy":[0,0,float("nan"),4]}],
                [{**value,"bbox_xyxy":[0,0,1e200,4]}],[{**value,"candidate_class":"sk-private-fixture"}],
                [{**value,"candidate_class":"data:image/png;private"}]):
            with self.subTest(invalid=str(invalid)[:80]),self.assertRaises(ValueError):
                audit_raw_observed_objects(invalid,(30,30))

    def test_context_opt_in_increases_conservative_reservation_without_changing_default(self):
        legacy, _ = self.context_provider()
        enabled, _ = self.context_provider(context_crops=True)
        self.assertFalse(legacy.context_crops)
        self.assertEqual(legacy.max_input_tokens, 32768)
        self.assertEqual(enabled.max_input_tokens, 3*32768)
        self.assertEqual(enabled.required_reservation_usd, (3*32768 + 2048)/1_000_000)
        for options in ({"context_crops": "yes"}, {"max_context_crops": 0}, {"max_context_crops": 3},
                        {"max_context_crops": True}, {"context_crop_padding": -1}, {"context_crop_padding": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.context_provider(**options)

    def test_context_option_never_adds_views_to_legacy_crop_request(self):
        provider, payloads = self.context_provider(context_crops=True)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.zeros((40, 60, 3), np.uint8), "image_scope": "crop",
                                      "target_bbox_in_image_xyxy": [5, 5, 30, 30]})
        self.assertEqual(len(self.decoded_images(payloads[0])), 1)
        self.assertEqual(result["input_view_configuration"]["actual_input_views"], 1)

    def test_default_and_explicit_standard_keep_identical_historical_payload(self):
        request = {"image": np.ones((30, 30, 3), np.uint8), "image_scope": "full_frame"}
        default, default_payloads = self.context_provider()
        standard, standard_payloads = self.context_provider(response_style="standard")
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            before, after = default.verify(request), standard.verify(request)
        self.assertEqual(default_payloads[0], standard_payloads[0])
        self.assertEqual(default_payloads[0]["instructions"], FULL_FRAME_INSTRUCTIONS)
        self.assertEqual(before["prompt_version"], PROMPT_VERSION)
        self.assertEqual(after["prompt_version"], PROMPT_VERSION)
        self.assertEqual(before["response_style"], "standard")
        self.assertEqual(after["response_style"], "standard")

    def test_concise_whole_frame_keeps_all_objects_raw_classes_and_independent_unknowns(self):
        observations = [observation("cup", box=[2, 2, 15, 18]) for _ in range(20)]
        observations += [observation("DJI Osmo Pocket 4p", box=[16, 2, 29, 20]),
                         observation(None, candidate="cell phone", uncertainty=.7)]
        response = {"status": "unknown", "object_class": None, "uncertainty": .8,
                    "reason": "Handheld object is unclear.", "observed_objects": observations}
        provider, payloads = self.context_provider(response=response, response_style="concise",
            taxonomy_version=TAXONOMY_VERSION)
        image = np.random.default_rng(17).integers(0,256,(30,30,3),dtype=np.uint8)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image":image,"image_scope":"full_frame","targets":[
                {"target_bbox_in_image_xyxy":[16,2,29,20],"local_evidence":{"class_name":"do_not_send_prediction"}}]})
        self.assertEqual(len(result["observed_objects"]), 22)
        self.assertEqual(result["observed_objects"][20]["object_class"], "dji osmo pocket 4p")
        self.assertEqual(result["observed_objects"][20]["canonical_object_class"], "camera")
        self.assertIsNone(result["observed_objects"][-1]["object_class"])
        self.assertEqual(result["observed_objects"][-1]["candidate_class"], "cell phone")
        self.assertIsNone(result["observed_objects"][-1]["bbox_xyxy"])
        self.assertEqual(result["status"], "unknown")
        self.assertFalse(result["is_ground_truth"])
        self.assertEqual(result["reason"], response["reason"])
        self.assertIn("_concise_v1_", result["prompt_version"])
        self.assertEqual(result["response_style"], "concise")
        self.assertEqual(payloads[0]["text"]["format"]["schema"], SCHEMA)
        self.assertEqual(SCHEMA["properties"]["observed_objects"]["maxItems"], MAX_OBSERVED_OBJECTS)
        np.testing.assert_array_equal(self.decoded_images(payloads[0])[0], image)
        serialized = json.dumps(payloads[0])
        self.assertNotIn("do_not_send_prediction", serialized)
        instructions = payloads[0]["instructions"]
        for phrase in ("ENTIRE", "whole-scene context", "outside attention regions", "null coordinates",
                       "independently", "one short sentence", "private screens/chats", "PSEUDO_LABELs"):
            self.assertIn(phrase, instructions)
        self.assertNotIn("Distinguish laptop from monitor/TV", instructions)
        self.assertIn("do not guess laptop versus TV", instructions)

    def test_concise_is_prompt_only_and_does_not_change_supported_fields_or_reservation(self):
        standard, standard_payloads = self.context_provider(context_crops=True,max_context_crops=1)
        concise, concise_payloads = self.context_provider(context_crops=True,max_context_crops=1,response_style="concise")
        self.assertEqual(standard.required_reservation_usd, concise.required_reservation_usd)
        self.assertEqual(standard.max_input_tokens, concise.max_input_tokens)
        request = {"image":np.zeros((240,320,3),np.uint8),"image_scope":"full_frame",
                   "targets":[{"target_bbox_in_image_xyxy":[50,60,90,110]}]}
        with patch.dict("os.environ", {"OPENAI_API_KEY":"fixture-not-real"}, clear=True):
            standard_result, concise_result = standard.verify(request), concise.verify(request)
        self.assertEqual(set(standard_payloads[0]), set(concise_payloads[0]))
        self.assertEqual(standard_payloads[0]["max_output_tokens"], concise_payloads[0]["max_output_tokens"])
        self.assertEqual(standard_payloads[0]["text"], concise_payloads[0]["text"])
        self.assertEqual(standard_result["image_views"], concise_result["image_views"])
        for before, after in zip(self.decoded_images(standard_payloads[0]), self.decoded_images(concise_payloads[0])):
            np.testing.assert_array_equal(before, after)

    def test_concise_crop_still_uses_target_context_and_does_not_force_global_scene_identity(self):
        provider,payloads = self.context_provider(response_style="concise",
            response={"status":"confirmed_candidate","object_class":"bottle","uncertainty":.1,
                      "observed_objects":[observation("bottle")]})
        with patch.dict("os.environ", {"OPENAI_API_KEY":"fixture-not-real"}, clear=True):
            result=provider.verify({"image":np.zeros((30,30,3),np.uint8),"image_scope":"crop",
                "scope":"object","target_bbox_in_image_xyxy":[2,2,15,18]})
        self.assertEqual(result["object_class"],"bottle")
        self.assertIn("indicated target",payloads[0]["instructions"])
        self.assertIn("whole image's visible context",payloads[0]["instructions"])
        self.assertNotEqual(payloads[0]["instructions"],CONCISE_FULL_FRAME_INSTRUCTIONS)

    def test_invalid_response_styles_fail_before_transport(self):
        for style in (None,True,12,"fast","","CONCISE"):
            with self.subTest(style=style), self.assertRaises(ValueError):
                self.context_provider(response_style=style)

    def test_explicit_taxonomy_adds_categories_but_preserves_physical_ai_labels_and_unknown_status(self):
        response = {"status": "unknown", "object_class": None, "candidate_class": "laptop", "uncertainty": .8,
            "phone_presence": "uncertain", "observed_objects": [observation("laptop", uncertainty=.1),
                observation("DJI Osmo Pocket 4p", box=[16, 2, 29, 20], uncertainty=.1)]}
        provider, payloads = self.context_provider(response=response, taxonomy_version=TAXONOMY_VERSION)
        with patch.dict("os.environ", {"OPENAI_API_KEY": "fixture-not-real"}, clear=True):
            result = provider.verify({"image": np.zeros((30, 30, 3), np.uint8), "image_scope": "full_frame"})
        self.assertEqual(result["status"], "unknown")
        self.assertEqual(result["candidate_class"], "laptop")
        self.assertEqual(result["canonical_candidate_class"], "monitor")
        self.assertEqual(result["taxonomy_version"], TAXONOMY_VERSION)
        self.assertEqual(result["observed_objects"][0]["object_class"], "laptop")
        self.assertEqual(result["observed_objects"][0]["canonical_object_class"], "monitor")
        self.assertEqual(result["observed_objects"][1]["object_class"], "dji osmo pocket 4p")
        self.assertEqual(result["observed_objects"][1]["canonical_object_class"], "camera")
        self.assertFalse(result["is_ground_truth"])
        instructions = payloads[0]["instructions"]
        self.assertIn(TAXONOMY_VERSION, instructions)
        self.assertIn("Keyboard and mouse remain separate", instructions)
        self.assertNotIn("4p", instructions)
        self.assertEqual(payloads[0]["text"]["format"]["schema"], SCHEMA)

    def test_legacy_provider_taxonomy_stays_disabled_and_mock_opt_in_is_explicit(self):
        fixture = {"status": "confirmed_candidate", "object_class": "laptop", "uncertainty": .1}
        legacy = MockVisionProvider({"default": fixture})
        enabled = MockVisionProvider({"default": fixture}, taxonomy_version=TAXONOMY_VERSION)
        request = {"image": np.ones((30, 30, 3), np.uint8), "image_scope": "crop"}
        old_result, new_result = legacy.verify(request), enabled.verify(request)
        self.assertEqual(old_result["object_class"], "laptop")
        self.assertNotIn("canonical_object_class", old_result)
        self.assertNotIn("taxonomy_version", old_result)
        self.assertEqual(new_result["object_class"], "laptop")
        self.assertEqual(new_result["canonical_object_class"], "monitor")
        self.assertEqual(new_result["object_class_zh"], "显示器")
        self.assertTrue(new_result["is_mock"])
        with self.assertRaises(ValueError):
            MockVisionProvider(taxonomy_version="unsupported_taxonomy")
        with self.assertRaises(ValueError):
            self.context_provider(taxonomy_version="unsupported_taxonomy")


if __name__ == "__main__":
    unittest.main()
