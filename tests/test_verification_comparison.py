"""Same-frame rendering only: synthetic pixels, no cameras, keys or APIs."""
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.verification_comparison import (
    compose_verification_comparison, current_effective_predictions,
    HEADER_HEIGHT, FOOTER_HEIGHT, DIVIDER_WIDTH)


class TextSpy:
    def __init__(self):
        self.texts = []
        self.rectangles = []
        self.polygons = []
    def __getattr__(self, name):
        return getattr(cv2, name)
    def putText(self, image, text, *args, **kwargs):
        self.texts.append(text)
        return cv2.putText(image, text, *args, **kwargs)
    def rectangle(self, image, first, second, color, *args, **kwargs):
        self.rectangles.append((first, second, color))
        return cv2.rectangle(image, first, second, color, *args, **kwargs)
    def polylines(self, image, points, *args, **kwargs):
        self.polygons.extend(np.asarray(point).copy() for point in points)
        return cv2.polylines(image, points, *args, **kwargs)


def data():
    pixels = np.random.default_rng(7).integers(0, 256, (240, 320, 3), np.uint8)
    digest = hashlib.sha256(pixels.tobytes()).hexdigest()
    output = {"model_name": "yolo26m.pt", "inference_ms": 72., "inference_status": "OK", "raw_detections": []}
    meta = {"session_id": "session", "frame_id": 9, "timestamp_utc": "2026-12-07T17:00:00Z",
            "camera_status": "CONNECTED", "overall_fps": 4.2, "source_frame_sha256": digest,
            "visual_observation": {"pose": {"status": "NOT_RUN", "config": {}}, "hand_roi": None,
                "verification": {"backend": "mock", "session_id": "session", "frame_id": 9,
                                 "objects": [], "stats": {"api_calls": 2}}}}
    return pixels, output, meta, {"scale": 1., "pose_overlay": False}


def scene_annotation(meta):
    meta["sample_id"] = "source-sample-9"
    return {"image_scope": "full_frame", "session_id": meta["session_id"],
            "frame_id": meta["frame_id"], "sample_id": meta["sample_id"],
            "source_frame_sha256": meta["source_frame_sha256"], "request_id": "whole-scene-request",
            "result": {"status": "confirmed_candidate", "latency_ms": 1050.},
            "observed_objects": [
                {"object_class": "keyboard", "candidate_class": None, "uncertainty": .1,
                 "visibility": "visible", "source_bbox_xyxy": [15, 165, 125, 220]},
                {"object_class": "bottle", "candidate_class": None, "uncertainty": .15,
                 "visibility": "visible", "source_bbox_xyxy": [220, 50, 270, 140]},
                {"object_class": None, "candidate_class": "camera", "uncertainty": .6,
                 "visibility": "uncertain", "source_bbox_xyxy": [140, 80, 200, 130]},
                {"object_class": None, "candidate_class": "laptop", "uncertainty": .7,
                 "visibility": "occluded", "source_bbox_xyxy": None}]}


class LocalRepresentativeTests(unittest.TestCase):
    def conflicting_track(self, source="local"):
        pixels, output, meta, _ = data()
        meta["sample_id"] = "current-sample"
        output["raw_detections"] = [
            {"class_name": "person", "confidence": .8, "bbox_xyxy": [40, 40, 200, 160]},
            {"class_name": "cat", "confidence": .3, "bbox_xyxy": [40, 40, 200, 160]}]
        track = {"track_id": "current-track", "generation": "current-generation",
            "session_id": meta["session_id"], "scope": "object", "bbox_xyxy": [40, 40, 200, 160],
            "object_identity": {"status": "confirmed_candidate", "object_class": "cat",
                "raw_object_class": "cat", "confidence": .3, "source": source,
                "identity_authority": "local", "ai_adopted": False,
                "generation": "current-generation"}, "last_ai_result": None}
        meta["visual_observation"]["verification"].update(
            operational_policy="local_then_ai", sample_id=meta["sample_id"],
            source_frame_sha256=meta["source_frame_sha256"], objects=[track])
        return pixels, output, meta, track

    def test_lower_confidence_local_track_cannot_replace_deduplicated_representative(self):
        for source in ("local", "local_fallback"):
            with self.subTest(source=source):
                pixels, output, meta, track = self.conflicting_track(source)
                before_output, before_meta = deepcopy(output), deepcopy(meta)
                result = current_effective_predictions(pixels, output, meta)
                self.assertEqual(len(result["local_predictions"]), 1)
                self.assertEqual(result["local_predictions"][0]["class_name"], "person")
                chosen = result["effective_predictions"][0]
                self.assertEqual(chosen["class_name"], "person")
                self.assertEqual(chosen["raw_class_name"], "person")
                self.assertEqual(chosen["confidence"], .8)
                self.assertEqual(chosen["source"], "local")
                self.assertEqual(len(result["raw_local_predictions"]), 2)
                self.assertEqual(output, before_output)
                self.assertEqual(meta, before_meta)

    def test_accepted_ai_override_remains_distinct_from_local_track_candidate(self):
        for cached in (False, True):
            with self.subTest(cached=cached):
                pixels, output, meta, track = self.conflicting_track()
                track["object_identity"].update(source="ai_track_cache" if cached else "ai_result",
                    identity_authority="ai", ai_adopted=True, uncertainty=.1,
                    label_verification="PSEUDO_LABEL")
                track.update(cache_used=cached, cache_frame_id=8 if cached else None,
                    last_ai_result={"status": "confirmed_candidate", "object_class": "cat",
                        "frame_id": 8, "model": "synthetic-vision"})
                result = current_effective_predictions(pixels, output, meta)
                self.assertEqual(result["local_predictions"][0]["class_name"], "person")
                chosen = result["effective_predictions"][0]
                self.assertEqual(chosen["class_name"], "cat")
                self.assertEqual(chosen["source"], "ai_cache" if cached else "ai")
                self.assertFalse(chosen["provisional"])
                # Existing current-frame identity guards still reject a stale snapshot.
                meta["visual_observation"]["verification"]["sample_id"] = "old-sample"
                stale = current_effective_predictions(pixels, output, meta)
                self.assertEqual(stale["effective_predictions"][0]["class_name"], "person")
                self.assertEqual(stale["effective_predictions"][0]["source"], "local")


class ComparisonTests(unittest.TestCase):
    def render(self, pixels, output, meta, state):
        spy = TextSpy()
        image = compose_verification_comparison(pixels, output, meta, state, spy, np)
        return image, spy

    def test_live_pending_config_is_explicit_without_stale_scene_overlay(self):
        pixels,output,meta,state=data()
        verification=meta["visual_observation"]["verification"]
        verification["api_configuration"]={"reasoning_effort":"medium","response_style":"concise"}
        verification["stats"]["in_flight"]=1
        old_scene=scene_annotation(meta)
        old_scene["frame_id"]=8
        verification["scene_annotation"]=old_scene
        _,spy=self.render(pixels,output,meta,state)
        text="\n".join(spy.texts)
        self.assertIn("AI PENDING (1 in flight)",text)
        self.assertIn("medium/concise",text)
        self.assertEqual(spy.rectangles,[])

    def test_expired_review_source_is_explained_without_stale_overlay(self):
        pixels,output,meta,state=data()
        meta["review_buffer_status"]="pending_source_unavailable_within_memory_cap"
        _,spy=self.render(pixels,output,meta,state)
        self.assertIn("AI source unavailable in RAM; showing live","\n".join(spy.texts))
        self.assertEqual(spy.rectangles,[])

    def test_two_panels_use_identical_source_not_sdk_annotated_frame(self):
        pixels, output, meta, state = data()
        output["annotated_frame"] = np.zeros_like(pixels)
        image, spy = self.render(pixels, output, meta, state)
        left = image[HEADER_HEIGHT:HEADER_HEIGHT+360, :480]
        right = image[HEADER_HEIGHT:HEADER_HEIGHT+360, 480+DIVIDER_WIDTH:]
        np.testing.assert_array_equal(left, right)
        np.testing.assert_array_equal(left, cv2.resize(pixels, (480, 360)))
        self.assertEqual(sum("Same source frame #9" in text for text in spy.texts), 2)
        self.assertEqual(image.shape, (HEADER_HEIGHT+360+FOOTER_HEIGHT, 968, 3))

    def test_raw_sources_are_distinct_and_inputs_immutable(self):
        pixels, output, meta, state = data()
        output["raw_detections"] = [{"class_name": "bottle", "confidence": .64, "bbox_xyxy": [20, 50, 50, 100]}]
        meta["visual_observation"]["hand_roi"] = {"session_id": "session", "frame_id": 9,
            "source_frame_sha256": meta["source_frame_sha256"], "rois": [{"hand": "left", "roi_xyxy": [10, 30, 90, 130],
            "mapped_detections": [{"class_name": "cell phone", "confidence": .55, "bbox_xyxy": [35, 55, 65, 95]}]}]}
        before_output, before_meta, before_pixels = deepcopy(output), deepcopy(meta), pixels.copy()
        image, spy = self.render(pixels, output, meta, state)
        self.assertTrue(any(text == "bottle 0.64" for text in spy.texts))
        self.assertTrue(any(text == "ROI cell phone 0.55" for text in spy.texts))
        self.assertEqual(output, before_output)
        self.assertEqual(meta, before_meta)
        np.testing.assert_array_equal(pixels, before_pixels)

    def test_whole_scene_draws_all_source_objects_including_outside_trigger_roi(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["trigger_roi_xyxy"] = [100, 80, 200, 150]
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        before = deepcopy(meta)
        source_pixels = pixels.copy()
        image, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("AI WHOLE-FRAME ANNOTATION", text)
        self.assertIn("AI adopted: keyboard (unverified)", text)
        self.assertIn("AI adopted: bottle (unverified)", text)
        self.assertIn("AI? camera (unverified)", text)
        self.assertIn("3 localized AI objects", text)
        self.assertIn("AI scene: 4 | adopted: 2 | UNKNOWN: 2", text)
        self.assertIn("laptop", text)  # Unlocalized candidate is named, not given a fake box.
        self.assertEqual(len(spy.rectangles), 3)
        self.assertEqual(meta, before)
        np.testing.assert_array_equal(pixels, source_pixels)
        np.testing.assert_array_equal(image[HEADER_HEIGHT:HEADER_HEIGHT+360, :480], cv2.resize(pixels, (480, 360)))
        self.assertEqual(image.shape, (708, 968, 3))

    def test_full_scene_requires_exact_session_frame_sample_and_pixel_origin(self):
        for key, bad in (("session_id", "other"), ("frame_id", 8),
                         ("sample_id", "another-sample"), ("source_frame_sha256", "wrong-pixels")):
            with self.subTest(key=key):
                pixels, output, meta, state = data()
                scene = scene_annotation(meta)
                scene[key] = bad
                meta["visual_observation"]["verification"]["scene_annotation"] = scene
                _, spy = self.render(pixels, output, meta, state)
                self.assertEqual(spy.rectangles, [])
                self.assertNotIn("AI adopted: keyboard (unverified)", "\n".join(spy.texts))
                self.assertIn("past whole frame", "\n".join(spy.texts))
                self.assertIn("keyboard", "\n".join(spy.texts))
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        meta.pop("sample_id")
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        _, spy = self.render(pixels, output, meta, state)
        self.assertEqual(spy.rectangles, [])

    def test_scene_rejects_mismatched_per_object_origin_and_invalid_source_boxes(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["observed_objects"][0]["source_frame_id"] = 8
        scene["observed_objects"][1]["source_bbox_xyxy"] = [-10, 10, 20, 30]
        scene["observed_objects"][2]["source_bbox_xyxy"] = [float("nan"), 10, 20, 30]
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        _, spy = self.render(pixels, output, meta, state)
        self.assertEqual(spy.rectangles, [])
        self.assertIn("0 localized AI objects", "\n".join(spy.texts))

    def test_scene_can_arrive_in_result_event_and_reviewed_source_is_explicit(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        meta.update(reviewed_source_frame=True, live_frame_id=32, source_age_seconds=2.5, review_age_seconds=.5)
        meta["visual_observation"]["verification"]["events"] = [
            {"event_type": "verification_result", "scene_annotation": scene}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("REVIEW source #9 | LIVE capture #32", text)
        self.assertIn("source age 2.5 s", text)
        self.assertEqual(len(spy.rectangles), 3)
        self.assertIn("full original frame", text)

    def test_current_action_and_countdown_remain_separate_from_live_or_reviewed_source(self):
        from data_collection.Camera.verification_trial_live import SINGLE_SAMPLE_PROMPTS
        for reviewed in (False,True):
            for stage,action in enumerate(SINGLE_SAMPLE_PROMPTS,1):
                with self.subTest(reviewed=reviewed,stage=stage):
                    pixels,output,meta,state=data()
                    prompt=f"STAGE {stage}/4 | {action} | 19s"
                    state["test_action_prompt"]=prompt
                    if reviewed:
                        scene=scene_annotation(meta)
                        meta.update(reviewed_source_frame=True,live_frame_id=99,source_age_seconds=12.)
                        meta["visual_observation"]["verification"]["scene_annotation"]=scene
                    _,spy=self.render(pixels,output,meta,state)
                    # It has its own full-width row, not a controls/source suffix
                    # that can be overwritten or truncated by a long header.
                    self.assertIn(prompt,spy.texts)
                    self.assertTrue(any("L: source/live" in text for text in spy.texts))
                    if reviewed:
                        self.assertTrue(any("REVIEW source #9 | LIVE capture #99" in text for text in spy.texts))
                    else:
                        self.assertTrue(any("LIVE capture #9" in text for text in spy.texts))

    def test_source_unavailable_warning_does_not_replace_current_action(self):
        pixels,output,meta,state=data()
        state["test_action_prompt"]="STAGE 2/4 | BOTTLE: hold near hand, move slowly | 17s"
        meta["review_buffer_status"]="pending_source_unavailable_within_memory_cap"
        _,spy=self.render(pixels,output,meta,state)
        self.assertIn(state["test_action_prompt"],spy.texts)
        self.assertTrue(any("AI source unavailable in RAM; showing live" in text for text in spy.texts))

    def test_unavailable_scene_cannot_render_residual_observations_as_success(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["result"]["status"] = "unavailable"
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        _, spy = self.render(pixels, output, meta, state)
        self.assertEqual(spy.rectangles, [])

    def test_ai_conflict_keeps_unknown_and_independent_candidate(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "abcd12", "bbox_xyxy": [60, 80, 150, 150],
            "object_identity": {"status": "unknown", "object_class": None, "ai_candidate": "camera", "local_conflict": True},
            "last_ai_result": {"object_class": "camera", "frame_id": 7, "latency_ms": 1200.}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("LOCAL candidate: ? | AI conflict", text)
        self.assertIn("AI CANDIDATE: camera", text)
        self.assertNotIn("candidate: camera", text)
        self.assertIn("UNKNOWN: 1", text)
        self.assertIn("YOLO / AI conflict", text)

    def test_adopted_ai_label_wins_operational_identity_despite_raw_yolo_disagreement(self):
        pixels, output, meta, state = data()
        output["raw_detections"] = [{"class_name": "tv", "confidence": .92, "bbox_xyxy": [20, 50, 180, 150]}]
        track = {"track_id": "adopted", "bbox_xyxy": [20, 50, 180, 150],
            "object_identity": {"status": "confirmed_candidate", "object_class": "laptop",
                "source": "ai_result", "identity_authority": "ai", "ai_adopted": True,
                "local_conflict": True, "local_disagreement": True, "label_verification": "PSEUDO_LABEL",
                "is_ground_truth": False},
            "last_ai_result": {"status": "confirmed_candidate", "object_class": "laptop", "frame_id": 9}}
        meta["visual_observation"]["verification"]["objects"] = [track]
        before_output, before_meta = deepcopy(output), deepcopy(meta)
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("tv 0.92", text)
        self.assertIn("FINAL (AI): laptop", text)
        self.assertIn("AI adopted: laptop", text)
        self.assertIn("UNKNOWN: 0", text)
        self.assertNotIn("Why UNKNOWN", text)
        self.assertNotIn("conflicts remain UNKNOWN", text)
        self.assertIn("none; clear AI labels adopted", text)
        self.assertIn("AI is NOT Ground Truth", text)
        self.assertEqual(output, before_output)
        self.assertEqual(meta, before_meta)

    def test_verified_user_memory_is_not_rejected_because_yolo_disagrees(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "human", "bbox_xyxy": [20, 50, 180, 150],
            "object_identity": {"status": "confirmed_candidate", "object_class": "camera",
                "source": "verified_memory", "identity_authority": "user_or_human", "local_conflict": True}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("FINAL (verified): camera", text)
        self.assertIn("UNKNOWN: 0", text)
        self.assertNotIn("Why UNKNOWN", text)

    def test_ai_authority_cannot_promote_an_ambiguous_or_unmatched_identity(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "unclear", "bbox_xyxy": [20, 50, 180, 150],
            "object_identity": {"status": "unknown", "object_class": None, "source": "ai_result",
                "identity_authority": "ai", "ai_adopted": False},
            "last_ai_result": {"status": "ambiguous", "candidate_class": "laptop", "frame_id": 9,
                "reason": "insufficient visual details"}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("Tunclea UNKNOWN", text)
        self.assertIn("AI CANDIDATE: laptop", text)
        self.assertIn("AI uncertain", text)
        self.assertIn("UNKNOWN: 1", text)
        self.assertNotIn("FINAL (AI):", text)

    def test_unknown_scene_response_does_not_adopt_residual_clear_boxes(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["result"]["status"] = "unknown"
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertNotIn("AI adopted:", text)
        self.assertIn("AI? keyboard", text)
        self.assertIn("AI scene: 4 | adopted: 0 | UNKNOWN: 4", text)

    def test_trusted_complete_unknown_scene_can_adopt_clear_objects_without_adopting_uncertain_phone(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["result"].update(status="unknown", annotation_transport_status="valid", response_status="completed",
                               schema_validated=True, reason="Phone occluded; keyboard and bottle are clear")
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        before = deepcopy(meta)
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("AI adopted: keyboard (unverified)", text)
        self.assertIn("AI adopted: bottle (unverified)", text)
        self.assertIn("AI? camera (unverified)", text)
        self.assertNotIn("AI adopted: camera", text)
        self.assertIn("AI scene: 4 | adopted: 2 | UNKNOWN: 2", text)
        self.assertIn("AI is NOT Ground Truth", text)
        self.assertEqual(meta, before)

    def test_unknown_scene_requires_every_trusted_flag_and_never_overrides_failure(self):
        cases = (("schema_validated", False), ("schema_validated", None),
                 ("response_status", "incomplete"), ("annotation_transport_status", "invalid"),
                 ("error_code", "provider_worker_error"), ("reason", "model_refusal"),
                 ("reason", "incomplete_response"), ("status", "error"), ("status", "unavailable"))
        for key, value in cases:
            with self.subTest(key=key, value=value):
                pixels, output, meta, state = data()
                scene = scene_annotation(meta)
                scene["result"].update(status="unknown", annotation_transport_status="valid",
                                       response_status="completed", schema_validated=True)
                scene["result"][key] = value
                meta["visual_observation"]["verification"]["scene_annotation"] = scene
                _, spy = self.render(pixels, output, meta, state)
                self.assertNotIn("AI adopted:", "\n".join(spy.texts))

    def test_trusted_complete_unknown_still_requires_original_pixels_for_scene_boxes(self):
        pixels, output, meta, state = data()
        scene = scene_annotation(meta)
        scene["result"].update(status="unknown", annotation_transport_status="valid",
                               response_status="completed", schema_validated=True)
        scene["source_frame_sha256"] = "wrong-source-pixels"
        meta["visual_observation"]["verification"]["scene_annotation"] = scene
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("AI adopted:", "\n".join(spy.texts))
        self.assertEqual(spy.rectangles, [])

    def test_ambiguous_ai_keeps_named_candidate_without_promoting_identity(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "uncertain", "bbox_xyxy": [60, 80, 150, 150],
            "object_identity": {"status": "unknown", "object_class": None},
            "last_ai_result": {"status": "ambiguous", "candidate_class": "cell phone", "frame_id": 9,
                               "reason": "hand occludes most of target"}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("AI CANDIDATE: cell phone", text)
        self.assertIn("AI uncertain", text)
        self.assertIn("hand occludes most of target", text)
        self.assertNotIn("candidate: cell phone", text)
        self.assertIn("AI source #9", text)

    def test_observed_region_objects_are_named_without_drawing_their_old_boxes(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "region", "scope": "phone_presence_check",
            "bbox_xyxy": [60, 80, 150, 150], "object_identity": {"status": "unknown", "object_class": None},
            "last_ai_result": {"status": "ambiguous", "phone_presence": "uncertain", "frame_id": 4,
                "observed_objects": [{"object_class": "camera", "bbox_xyxy": [1, 1, 10, 10], "uncertainty": .2},
                                     {"object_class": "bottle", "bbox_xyxy": [12, 1, 20, 10], "uncertainty": .1}]}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("camera, bottle", text)
        self.assertIn("AI source #4", text)
        self.assertIn("UNKNOWN", text)
        self.assertFalse(any(first == (1, 1) and second == (10, 10) for first, second, _ in spy.rectangles))
        self.assertFalse(any(first == (12, 1) and second == (20, 10) for first, second, _ in spy.rectangles))

    def test_phone_check_without_reliable_roi_stays_unknown_and_explains_why(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["phone_check"] = {
            "status": "unavailable", "reason": "no_current_reliable_hand_roi", "phone_presence": "uncertain"}
        image, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("Phone check: UNKNOWN", text)
        self.assertIn("no current reliable hand roi", text)
        self.assertNotIn("no phone", text.casefold())
        self.assertEqual(image.shape, (708, 968, 3))

    def test_phone_check_names_remain_visible_and_not_visible_is_scoped(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["phone_check"] = {
            "status": "completed", "reason": "checked_current_hand_crop", "phone_presence": "not_visible",
            "source_frame_id": 7, "observed_objects": [{"object_class": "keyboard", "uncertainty": .1}]}
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("AI did not see phone in checked view", text)
        self.assertIn("phone-check: keyboard", text)
        self.assertNotIn("no phone exists", text.casefold())

    def test_hand_key_check_pending_does_not_hide_phone_or_candidate_names(self):
        pixels, output, meta, state = data()
        verification = meta["visual_observation"]["verification"]
        verification["phone_check"] = {"status": "unavailable", "reason": "hourly_call_limit", "source_frame_id": 7}
        verification["key_items_check"] = {"status": "pending", "reason": "no_key_items_in_reliable_hand_roi",
            "missing_hands": ["left"], "observed_objects": [{"object_class": "camera", "uncertainty": .1}]}
        image, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("Hand key check: PENDING", text)
        self.assertIn("hand-key-check: camera", text)
        self.assertIn("Phone check: UNKNOWN", text)
        self.assertIn("hourly call limit", text)
        self.assertIn("AI source #7", text)
        self.assertIn("Accuracy: pending HUMAN review", text)
        self.assertEqual(image.shape, (708, 968, 3))
        verification["key_items_check"].update(status="candidate_items_observed", reason="ai_key_item_candidate")
        _, spy = self.render(pixels, output, meta, state)
        self.assertIn("Hand key check: AI evidence (unverified)", "\n".join(spy.texts))
        self.assertIn("hand-key-check: camera", "\n".join(spy.texts))

    def test_hand_key_check_unavailable_does_not_claim_empty_hands(self):
        pixels, output, meta, state = data()
        check = {"status": "unavailable", "reason": "no_current_reliable_hand_roi", "missing_hands": []}
        meta["visual_observation"]["verification"]["key_items_check"] = check
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("Hand key check: UNKNOWN", text)
        self.assertIn("no current reliable hand roi", text)
        self.assertNotIn("empty hand", text.casefold())
        check.update(status="ai_uncertain", reason="ai_could_not_resolve_key_items")
        _, spy = self.render(pixels, output, meta, state)
        self.assertIn("Hand key check: UNKNOWN", "\n".join(spy.texts))

    def test_local_phone_detection_is_not_claimed_as_ai_confirmation(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["phone_check"] = {
            "status": "local_detected", "local_phone_detected": True, "phone_presence": "present"}
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("LOCAL phone detection (not AI-confirmed)", text)
        self.assertNotIn("AI reports PRESENT", text)

    def test_budget_and_pending_are_not_presented_as_ai_cannot_recognize(self):
        pixels, output, meta, state = data()
        track = {"track_id": "blocked", "bbox_xyxy": [60, 80, 150, 150],
            "object_identity": {"status": "unknown", "object_class": None, "source": "budget_fallback"},
            "decision": {"action": "unknown", "reason": "hourly_call_limit"}}
        meta["visual_observation"]["verification"]["objects"] = [track]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("budget limit; not AI rejection", text)
        self.assertNotIn("AI could not identify", text)
        track["object_identity"]["source"] = "local"
        track["decision"] = {"action": "pending", "reason": "class_conflict"}
        _, spy = self.render(pixels, output, meta, state)
        self.assertIn("AI request pending; local class conflict", "\n".join(spy.texts))
        self.assertNotIn("YOLO / AI conflict", "\n".join(spy.texts))

    def test_pending_track_has_local_candidate_without_pretending_ai_returned_unknown(self):
        pixels,output,meta,state=data()
        verification=meta["visual_observation"]["verification"]
        box=[20,40,110,150]
        output["raw_detections"]=[{"class_name":"remote","confidence":.72,"bbox_xyxy":box}]
        track={"track_id":"pending","bbox_xyxy":box,"scope":"object",
            "object_identity":{"status":"unknown","object_class":None},
            "decision":{"action":"pending","request_id":"r1","reason":"verify_each_event"}}
        verification.update(objects=[track],active_requests=[{"request_id":"r1"}])
        before=deepcopy(meta)
        _,spy=self.render(pixels,output,meta,state)
        self.assertTrue(any("LOCAL candidate: remote | AI pending" in text for text in spy.texts))
        self.assertFalse(any("Tpendin UNKNOWN" in text for text in spy.texts))
        self.assertEqual(meta,before)
        self.assertEqual(track["object_identity"]["status"],"unknown")

    def test_global_pending_or_unsubmitted_selection_does_not_mark_every_track_submitted(self):
        for action in ("local_or_unknown","controlled_wait","controlled_selecting","selecting_best_frame","pending"):
            with self.subTest(action=action):
                pixels,output,meta,state=data()
                verification=meta["visual_observation"]["verification"]
                verification["stats"]["in_flight"]=1
                track={"track_id":"waiting","scope":"object","bbox_xyxy":[20,40,110,150],
                    "object_identity":{"status":"unknown"},"decision":{"action":action,
                        "factors":{"raw_local_class":"keyboard"}}}
                verification["objects"]=[track]
                output["raw_detections"]=[{"class_name":"keyboard","confidence":.75,"bbox_xyxy":[20,40,110,150]}]
                _,spy=self.render(pixels,output,meta,state)
                labels=[text for text in spy.texts if text.startswith("Twaitin")]
                self.assertTrue(labels)
                self.assertFalse(any("AI pending" in text for text in labels))
                expected="selecting frame" if action in ("controlled_selecting","selecting_best_frame") else "not reviewed"
                self.assertTrue(any(expected in text for text in labels))

    def test_hand_region_pending_is_not_drawn_as_an_unknown_physical_object(self):
        pixels,output,meta,state=data()
        verification=meta["visual_observation"]["verification"]
        verification.update(objects=[{"track_id":"hand","generation":"g1","scope":"hand_key_items_check",
            "region_scope":"reliable_hand_roi","bbox_xyxy":[15,15,300,230],
            "object_identity":{"status":"unknown"},"decision":{"action":"pending","request_id":"hand-r"}}],
            active_requests=[{"request_id":"hand-r"}])
        _,spy=self.render(pixels,output,meta,state)
        self.assertIn("HAND REGION | review pending","\n".join(spy.texts))
        self.assertFalse(any("LOCAL candidate" in text or text.startswith("Thand UNKNOWN") for text in spy.texts))
        self.assertEqual(spy.rectangles,[])

    def test_past_scene_phone_is_visible_in_source_card_without_current_phone_box(self):
        pixels,output,meta,state=data()
        verification=meta["visual_observation"]["verification"]
        scene=scene_annotation(meta)
        scene["frame_id"]=37
        scene["observed_objects"]=[{"object_class":"cell phone","visibility":"visible","uncertainty":.25,
            "source_bbox_xyxy":[114,132,142,170]}]
        verification["scene_annotation"]=scene
        verification["objects"]=[{"track_id":"new","scope":"object","bbox_xyxy":[200,90,270,170],
            "object_identity":{"status":"unknown"},"decision":{"action":"controlled_wait",
                "factors":{"raw_local_class":"bottle"}}}]
        output["raw_detections"]=[{"class_name":"bottle","confidence":.81,"bbox_xyxy":[200,90,270,170]}]
        before=deepcopy(meta)
        _,spy=self.render(pixels,output,meta,state)
        text="\n".join(spy.texts)
        self.assertIn("PAST SOURCE AI #37",text)
        self.assertIn("scene boxes not overlaid on live",text)
        self.assertIn("phone: AI candidate u=0.25 | camera: not confirmed",text)
        self.assertIn("LOCAL candidate: bottle | not reviewed",text)
        self.assertNotIn("FINAL (AI): cell phone",text)
        self.assertFalse(any(first==(114,132) and second==(142,170) for first,second,_ in spy.rectangles))
        self.assertEqual(meta,before)

    def test_key_source_summary_prioritizes_phone_camera_without_reordering_raw_objects(self):
        pixels,output,meta,state=data()
        scene=scene_annotation(meta);scene["frame_id"]=8
        ordinary=[{"object_class":name,"visibility":"visible","uncertainty":.1,
            "source_bbox_xyxy":[10,10,50,50]} for name in ("person","curtain","desk","cup","bottle","chair")]
        scene["observed_objects"]=ordinary+[
            {"object_class":"cell phone","visibility":"visible","uncertainty":.2,"source_bbox_xyxy":[100,100,130,150]},
            {"candidate_class":"camera","object_class":None,"visibility":"uncertain","uncertainty":.7,
                "source_bbox_xyxy":None}]
        meta["visual_observation"]["verification"]["scene_annotation"]=scene
        before=deepcopy(scene)
        _,spy=self.render(pixels,output,meta,state)
        text="\n".join(spy.texts)
        self.assertIn("phone: AI candidate u=0.20 | camera: AI uncertain",text)
        self.assertEqual(scene,before)

    def test_no_key_objects_or_no_ai_result_never_means_phone_absent(self):
        for has_scene in (False,True):
            with self.subTest(has_scene=has_scene):
                pixels,output,meta,state=data()
                if has_scene:
                    scene=scene_annotation(meta);scene["observed_objects"]=scene["observed_objects"][:2]
                    scene["frame_id"]=8
                    meta["visual_observation"]["verification"]["scene_annotation"]=scene
                _,spy=self.render(pixels,output,meta,state)
                text="\n".join(spy.texts)
                expected="phone: not confirmed | camera: not confirmed" if has_scene else "phone: not reviewed | camera: not reviewed"
                self.assertIn(expected,text)
                self.assertNotIn("phone absent",text.casefold())

    def test_stale_result_name_is_visible_as_past_evidence_without_current_box(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["events"] = [{"event_type": "verification_result",
            "session_id": "session", "frame_id": 3, "track_id": "old", "applied_to_current_track": False,
            "target_bbox_xyxy": [1, 1, 10, 10], "result": {"status": "confirmed_candidate", "object_class": "camera"}}]
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("#3 (past/stale): camera", text)
        self.assertIn("stale result not applied", text)
        self.assertFalse(any(first == (1, 1) and second == (10, 10) for first, second, _ in spy.rectangles))

    def test_async_evidence_source_is_named_and_not_redrawn_as_old_box(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "track", "bbox_xyxy": [50, 100, 160, 170],
            "cache_used": True, "cache_frame_id": 3, "object_identity": {"status": "confirmed_candidate", "object_class": "cell phone"},
            "last_ai_result": {"object_class": "cell phone", "frame_id": 3, "bbox_xyxy": [1, 1, 10, 10]}}]
        _, spy = self.render(pixels, output, meta, state)
        self.assertTrue(any("AI source #3" in text for text in spy.texts))
        self.assertTrue(any("same-track cache" in text for text in spy.texts))
        self.assertFalse(any(first == (1, 1) and second == (10, 10) for first, second, _ in spy.rectangles))

    def test_stale_snapshot_and_other_session_tracks_are_not_applied(self):
        pixels, output, meta, state = data()
        verification = meta["visual_observation"]["verification"]
        verification["frame_id"] = 8
        verification["objects"] = [{"track_id": "stale", "bbox_xyxy": [20, 20, 80, 80],
            "object_identity": {"status": "confirmed_candidate", "object_class": "camera"}}]
        _, spy = self.render(pixels, output, meta, state)
        self.assertFalse(any("Tstale" in text for text in spy.texts))
        self.assertTrue(any("no current snapshot" in text for text in spy.texts))
        verification["frame_id"] = 9
        verification["objects"][0]["session_id"] = "old-session"
        _, spy = self.render(pixels, output, meta, state)
        self.assertFalse(any("Tstale" in text for text in spy.texts))

    def test_pose_requires_same_frame_session_and_pixels(self):
        pixels, output, meta, state = data()
        state["pose_overlay"] = True
        pose = {"status": "OK", "landmarks": [], "config": {"source_frame_id": 8,
            "source_session_id": "session", "source_frame_sha256": meta["source_frame_sha256"]}}
        meta["visual_observation"]["pose"] = pose
        with patch("data_collection.Camera.pose_observation.draw_pose_overlay", side_effect=lambda image, *a, **k: image) as draw:
            self.render(pixels, output, meta, state)
            self.assertEqual(draw.call_count, 0)
            pose["config"]["source_frame_id"] = 9
            self.render(pixels, output, meta, state)
            self.assertEqual(draw.call_count, 2)
            pose["config"]["source_frame_sha256"] = "wrong-pixels"
            self.render(pixels, output, meta, state)
            self.assertEqual(draw.call_count, 2)

    def test_stale_hand_roi_is_not_reused(self):
        pixels, output, meta, state = data()
        meta["visual_observation"]["hand_roi"] = {"session_id": "session", "frame_id": 8,
            "source_frame_sha256": meta["source_frame_sha256"], "rois": [{"hand": "left", "roi_xyxy": [10, 20, 80, 90]}]}
        _, spy = self.render(pixels, output, meta, state)
        self.assertFalse(any(text == "left hand ROI" for text in spy.texts))

    def test_current_screen_candidate_preserves_source_class_and_unknown_alignment(self):
        pixels, output, meta, state = data()
        identity = {"session_id": "session", "frame_id": 9, "source_frame_sha256": meta["source_frame_sha256"]}
        meta["visual_observation"]["screen_roi"] = {**identity, "status": "OK", "head_direction": {"status": "UNKNOWN"},
            "rois": [{**identity, "roi_xyxy": [20, 40, 110, 140], "source_class": "tv", "head_alignment": "UNKNOWN"}]}
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("screen candidate (tv)", text)
        self.assertIn("head UNKNOWN", text)
        self.assertIn("head cue UNKNOWN (not gaze)", text)
        self.assertNotIn("looking at screen", text)
        self.assertNotIn("ON_TASK", text)

    def test_screen_roi_requires_current_pixel_identity_at_artifact_and_region_level(self):
        pixels, output, meta, state = data()
        identity = {"session_id": "session", "frame_id": 9, "source_frame_sha256": meta["source_frame_sha256"]}
        screen = {**identity, "head_direction": {"status": "APPROXIMATE"},
            "rois": [{**identity, "roi_xyxy": [20, 40, 110, 140], "source_class": "laptop", "head_alignment": "ALIGNED"}]}
        meta["visual_observation"]["screen_roi"] = screen
        screen["frame_id"] = 8
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("screen candidate", "\n".join(spy.texts))
        self.assertIn("stale ignored", "\n".join(spy.texts))
        screen["frame_id"] = 9
        screen["rois"][0]["source_frame_sha256"] = "old"
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("screen candidate", "\n".join(spy.texts))
        screen["rois"][0]["source_frame_sha256"] = identity["source_frame_sha256"]
        _, spy = self.render(pixels, output, meta, state)
        self.assertIn("screen candidate (laptop)", "\n".join(spy.texts))

    def test_head_direction_context_is_visible_without_any_screen_detection(self):
        pixels, output, meta, state = data()
        identity = {"session_id": "session", "frame_id": 9, "source_frame_sha256": meta["source_frame_sha256"]}
        meta["visual_observation"]["screen_roi"] = {**identity, "status": "NO_SCREEN_CANDIDATES",
            "head_direction": {"status": "APPROXIMATE"}, "rois": [],
            "head_roi": {**identity, "status": "APPROXIMATE_CONTEXT", "roi_xyxy": [70, 50, 280, 180],
                         "polygon_xy": [[70, 80], [280, 50], [280, 180], [70, 130]]}}
        image, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("head direction context (approx)", text)
        self.assertIn("head ROI approx (not gaze)", text)
        self.assertEqual(len(spy.polygons), 2)
        self.assertEqual(image.shape, (708, 968, 3))
        self.assertNotIn("ON_TASK", text)

    def test_unknown_or_stale_head_context_never_reuses_old_polygon(self):
        pixels, output, meta, state = data()
        identity = {"session_id": "session", "frame_id": 9, "source_frame_sha256": meta["source_frame_sha256"]}
        head = {**identity, "status": "UNKNOWN", "roi_xyxy": [70, 50, 280, 180],
                "polygon_xy": [[70, 80], [280, 50], [280, 180], [70, 130]]}
        meta["visual_observation"]["screen_roi"] = {**identity, "rois": [], "head_roi": head}
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("head direction context", "\n".join(spy.texts))
        self.assertEqual(spy.polygons, [])
        head["status"] = "APPROXIMATE"; head["frame_id"] = 8
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("head direction context", "\n".join(spy.texts))
        self.assertEqual(spy.polygons, [])
        head["frame_id"] = 9
        head["polygon_xy"] = [[float("nan"), 1], [20, 20], [30, 30]]
        _, spy = self.render(pixels, output, meta, state)
        self.assertNotIn("head direction context", "\n".join(spy.texts))
        self.assertEqual(spy.polygons, [])

    def test_no_accuracy_percentage_is_invented_without_human_review(self):
        pixels, output, meta, state = data()
        state["accuracy"] = .99
        meta["visual_observation"]["verification"]["accuracy"] = .99
        _, spy = self.render(pixels, output, meta, state)
        text = "\n".join(spy.texts)
        self.assertIn("Accuracy: pending HUMAN review", text)
        self.assertIn("AI is NOT Ground Truth", text)
        self.assertNotIn("99%", text)

    def test_fixed_dimensions_despite_missing_data_long_labels_and_status_changes(self):
        pixels, output, meta, state = data()
        first, _ = self.render(pixels, output, meta, state)
        state.update(test_media_status="Saved " + "x"*1000, snapshot_status="".join(["long status "]*100),
                     test_action_prompt="TEST: " + "x"*1000)
        meta["visual_observation"]["verification"]["objects"] = [{"track_id": "a", "bbox_xyxy": [1, 1, 100, 100],
            "object_identity": {"status": "confirmed_candidate", "object_class": "x"*1000}}]
        second, _ = self.render(pixels, output, meta, state)
        self.assertEqual(first.shape, second.shape)
        meta.pop("visual_observation")
        third, _ = self.render(pixels, output, meta, state)
        self.assertEqual(first.shape, third.shape)

    def test_optional_scale_and_bad_pixels(self):
        pixels, output, meta, state = data()
        first, _ = self.render(pixels, output, meta, state)
        state["scale"] = .5
        second, _ = self.render(pixels, output, meta, state)
        self.assertEqual(second.shape[:2], (round(first.shape[0]*.5), round(first.shape[1]*.5)))
        for bad in (None, pixels[:, :, 0], pixels.astype(float)):
            with self.assertRaises(ValueError):
                self.render(bad, output, meta, state)


if __name__ == "__main__":
    unittest.main()
