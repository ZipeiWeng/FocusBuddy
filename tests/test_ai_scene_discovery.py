"""AI-only discovery: deterministic local image fixtures, no camera/API/disk."""
from concurrent.futures import Future
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.ai_scene_discovery import AiSceneDiscoveryRegistry, _box, _propagated_visible_box, _advance
from data_collection.Camera.verification_comparison import current_effective_predictions


class ManualExecutor:
    """Run a submitted replay only when the test explicitly completes it."""
    def __init__(self):
        self.jobs = []
        self.closed = False

    def submit(self, function, *args):
        future = Future()
        self.jobs.append((future, function, args))
        return future

    def complete(self):
        future, function, args = self.jobs.pop(0)
        if not future.cancelled():
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)

    def shutdown(self, wait=True, cancel_futures=False):
        self.closed = True
        if cancel_futures:
            for future, _, _ in self.jobs:
                future.cancel()


class Frames:
    def __init__(self):
        self.texture = np.random.default_rng(817).integers(30, 230, (50, 60, 3), dtype=np.uint8)

    def get(self, number, *, shift=None, seconds=None, session="session", replacement=False,
            flat=False, status="CONNECTED"):
        x, y = shift if shift is not None else (2 * (number - 1), number - 1)
        image = np.full((240, 320, 3), 25, dtype=np.uint8)
        tile = np.full_like(self.texture, 110) if flat else self.texture
        if replacement:
            tile = np.random.default_rng(991).integers(0, 70, tile.shape, dtype=np.uint8)
        image[70+y:120+y, 60+x:120+x] = tile
        stamp = number if seconds is None else seconds
        meta = {"session_id": session, "frame_id": number, "sample_id": f"sample-{number}",
                "received_monotonic": float(stamp), "camera_status": status,
                "timestamp_utc": datetime.fromtimestamp(1796730000+stamp, timezone.utc).isoformat(),
                "source_frame_sha256": hashlib.sha256(image.tobytes()).hexdigest()}
        return image, meta


class PropagatedBoundaryTests(unittest.TestCase):
    def test_subpixel_point_zero_one_and_point_two_are_clipped_with_audit(self):
        for amount in (.01,.2):
            with self.subTest(amount=amount):
                raw=[-amount,20.,320.+amount,100.]
                box,audit=_propagated_visible_box(raw,(240,320,3))
                self.assertEqual(box,[0.,20.,320.,100.])
                self.assertEqual(audit["preclip_bbox_xyxy"],raw)
                self.assertTrue(audit["clipped"])
                self.assertEqual(audit["tolerance_px"],.25)
                self.assertAlmostEqual(audit["overflow_pixels"]["left"],amount)
                self.assertAlmostEqual(audit["overflow_pixels"]["right"],amount)

    def test_exact_limit_and_larger_exit_remain_rejected(self):
        for raw in ([-.25,10,30,50],[10,10,320.25,50],[10,10,330,50],[10,-1,40,50]):
            with self.subTest(raw=raw),self.assertRaisesRegex(ValueError,"outside_visible_frame"):
                _propagated_visible_box(raw,(240,320,3))

    def test_no_area_nonfinite_and_reversed_boxes_never_become_visible(self):
        for raw in ([-.2,10,-.1,50],[10,10,10,40],[10,40,40,10],[float('nan'),10,40,50]):
            with self.subTest(raw=raw),self.assertRaises(ValueError):
                _propagated_visible_box(raw,(240,320,3))

    def test_external_source_boxes_keep_strict_bounds(self):
        self.assertIsNone(_box([-.01,10,30,40],(240,320,3)))
        self.assertIsNone(_box([10,10,320.01,40],(240,320,3)))

    def test_affine_clipping_still_enforces_appearance_and_minimum_size(self):
        image=np.zeros((240,320,3),np.uint8)
        points=np.array([[[x,y]] for x in (270.,280.,290.,300.) for y in (60.,70.,80.)],np.float32)
        valid=np.ones((len(points),1),np.uint8)
        previous={"order":1,"time":1.,"image":image,"key":("s",1,"one","a"*64)}
        current={"order":2,"time":2.,"image":image,"key":("s",2,"two","b"*64)}
        config={"max_gap_seconds":3.,"min_features":8,"appearance_threshold":.94}
        for similarity in (.99,.5):
            state={"bbox":[260.,50.,320.,110.],"anchor":{},"updates":0}
            with self.subTest(similarity=similarity),patch('data_collection.Camera.ai_scene_discovery._points',return_value=points),\
                patch('data_collection.Camera.ai_scene_discovery.cv2.calcOpticalFlowPyrLK',side_effect=[(points+.01,valid,None),(points,valid,None)]),\
                patch('data_collection.Camera.ai_scene_discovery.cv2.estimateAffinePartial2D',return_value=(np.array([[1.,0.,.01],[0.,1.,0.]]),valid)),\
                patch('data_collection.Camera.ai_scene_discovery.extract_visual_features',return_value={}),\
                patch('data_collection.Camera.ai_scene_discovery.appearance_similarity',return_value=similarity):
                if similarity<.94:
                    with self.assertRaisesRegex(ValueError,'object_appearance_changed'):
                        _advance(state,previous,current,config)
                else:
                    result=_advance(state,previous,current,config)
                    self.assertEqual(result['bbox'][2],320.)
                    self.assertTrue(result['metrics']['boundary_handling']['clipped'])
        tiny={"bbox":[315.,50.,320.,110.],"anchor":{},"updates":0}
        with patch('data_collection.Camera.ai_scene_discovery._points',return_value=points),\
            patch('data_collection.Camera.ai_scene_discovery.cv2.calcOpticalFlowPyrLK',side_effect=[(points,valid,None),(points,valid,None)]),\
            patch('data_collection.Camera.ai_scene_discovery.cv2.estimateAffinePartial2D',return_value=(np.array([[1.,0.,0.],[0.,1.,0.]]),valid)):
            with self.assertRaisesRegex(ValueError,'below_min_size'):
                _advance(tiny,previous,current,config)


def scene(meta, *, name="speaker", box=None, uncertainty=.1, visibility="visible", request="request-1"):
    item = {"object_class": name, "candidate_class": name, "source_bbox_xyxy": box or [60, 70, 120, 120],
            "uncertainty": uncertainty, "visibility": visibility,
            "source_session_id": meta["session_id"], "source_frame_id": meta["frame_id"],
            "source_sample_id": meta["sample_id"], "source_frame_sha256": meta["source_frame_sha256"]}
    result = {"status": "confirmed_candidate", "annotation_transport_status": "valid",
              "response_status": "completed", "schema_validated": True,
              "model": "mock-vision", "observed_objects": [item]}
    annotation = {key: meta[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
    annotation.update(request_id=request, image_scope="full_frame", result=result, observed_objects=[item])
    event = {**annotation, "event_type": "verification_result", "scene_annotation": annotation}
    return {"events": [event], "objects": []}


class AiSceneDiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.frames = Frames()
        self.executor = ManualExecutor()
        self.registry = AiSceneDiscoveryRegistry(executor=self.executor, max_sync_ms=100)
        self.addCleanup(self.registry.close)

    def observe(self, number, snapshot=None, local=None, **kwargs):
        image, meta = self.frames.get(number, **kwargs)
        return self.registry.observe(image, meta, snapshot or {}, local), image, meta

    def seed(self, *, name="speaker", uncertainty=.1, visibility="visible", flat=False):
        _, _, source = self.observe(1, flat=flat)
        pending, _, _ = self.observe(2, scene(source, name=name, uncertainty=uncertainty, visibility=visibility), flat=flat)
        return source, pending

    def validated(self):
        source, pending = self.seed()
        self.executor.complete()
        current, image, meta = self.observe(3)
        self.assertEqual(len(current["objects"]), 1, current)
        return source, pending, current, image, meta

    def test_new_non_yolo_class_replayed_then_current_box_and_helper_baseline_empty(self):
        source, pending, current, image, meta = self.validated()
        self.assertEqual(pending["objects"], [])
        self.assertEqual(pending["stats"]["in_flight"], 1)
        item = current["objects"][0]
        self.assertEqual(item["object_identity"]["object_class"], "speaker")
        self.assertEqual(item["model_name"], "mock-vision")
        self.assertEqual(item["frame_id"], 3)
        self.assertEqual(item["origin_source"]["frame_id"], 1)
        self.assertEqual(item["origin_source"]["source_frame_sha256"], source["source_frame_sha256"])
        np.testing.assert_allclose(item["bbox_xyxy"], [64, 72, 124, 122], atol=.8)
        self.assertFalse(item["is_ground_truth"])
        self.assertEqual(item["object_identity"]["label_verification"], "PSEUDO_LABEL")
        self.assertGreater(item["tracking_validation"]["inlier_count"], 7)
        snapshot = {"operational_policy": "local_then_ai", "objects": current["objects"],
                    **{key: meta[key] for key in ("session_id", "frame_id", "sample_id", "source_frame_sha256")}}
        result = current_effective_predictions(image, {"model_name": "yolo26m.pt", "raw_detections": []},
            {**meta, "visual_observation": {"verification": snapshot}})
        self.assertEqual(result["effective_detection_count"], 1)
        self.assertIsNone(result["local_predictions"][0]["class_name"])
        self.assertEqual(result["effective_predictions"][0]["class_name"], "speaker")
        self.assertEqual(result["effective_predictions"][0]["model_name"], "mock-vision")
        self.assertEqual(current["new_api_requests"], 0)
        self.assertFalse(current["writes_images"])

    def test_continuous_same_object_has_same_id_and_uses_cache_with_current_geometry(self):
        _, _, before, _, _ = self.validated()
        after, _, _ = self.observe(4)
        a, b = before["objects"][0], after["objects"][0]
        self.assertEqual((a["track_id"], a["generation"]), (b["track_id"], b["generation"]))
        self.assertFalse(a["cache_used"])
        self.assertTrue(b["cache_used"])
        self.assertEqual(b["object_identity"]["source"], "ai_track_cache")
        self.assertEqual(b["cache_frame_id"], 1)
        np.testing.assert_allclose(b["bbox_xyxy"], [66, 73, 126, 123], atol=1)

    def test_replay_pending_never_pastes_source_or_lagged_box_on_current_image(self):
        self.seed()
        for number in (3, 4, 5):
            result, _, _ = self.observe(number)
            self.assertEqual(result["objects"], [])
        self.executor.complete()
        result, _, _ = self.observe(6)
        self.assertEqual(result["objects"], [])
        self.assertEqual(len(self.executor.jobs), 1)
        self.executor.complete()
        result, _, _ = self.observe(6)
        self.assertEqual(result["objects"][0]["frame_id"], 6)
        np.testing.assert_allclose(result["objects"][0]["bbox_xyxy"], [70, 75, 130, 125], atol=1)

    def test_replacement_does_not_reuse_ai_identity(self):
        self.validated()
        result, _, _ = self.observe(4, replacement=True)
        self.assertEqual(result["objects"], [])
        self.assertEqual(result["attachment_candidates"], [])
        self.assertTrue(any("appearance" in item["reason"] or "flow" in item["reason"] for item in result["events"]), result)
        again, _, _ = self.observe(5)
        self.assertEqual(again["objects"], [])

    def test_low_texture_is_source_candidate_not_current_identity(self):
        _, pending = self.seed(flat=True)
        self.assertTrue(pending["source_proposals"])
        self.executor.complete()
        result, _, _ = self.observe(3, flat=True)
        self.assertEqual(result["objects"], [])
        self.assertTrue(any("texture" in value["reason"] or "features" in value["reason"] for value in result["events"]))

    def test_uncertain_or_occluded_candidate_retained_only_as_pseudolabel_metadata(self):
        for values in ({"uncertainty": .31}, {"visibility": "occluded"}, {"visibility": "uncertain"}):
            with self.subTest(values=values):
                executor = ManualExecutor()
                registry = AiSceneDiscoveryRegistry(executor=executor)
                self.addCleanup(registry.close)
                frame, meta = self.frames.get(1)
                registry.observe(frame, meta, {})
                frame2, meta2 = self.frames.get(2)
                result = registry.observe(frame2, meta2, scene(meta, **values))
                self.assertEqual(result["objects"], [])
                self.assertEqual(executor.jobs, [])
                self.assertFalse(result["source_proposals"][0]["live_eligible"])
                self.assertFalse(result["source_proposals"][0]["is_ground_truth"])

    def test_unlocalized_candidate_is_metadata_only_without_upgrading_candidate_to_label(self):
        _, _, source = self.observe(1)
        snapshot = scene(source, uncertainty=.75)
        item = snapshot["events"][0]["scene_annotation"]["observed_objects"][0]
        item.update(source_bbox_xyxy=None, object_class=None, candidate_class="electronic component")
        result, _, _ = self.observe(2, snapshot)
        self.assertEqual(self.executor.jobs, [])
        self.assertEqual(result["objects"], [])
        proposal = result["source_proposals"][0]
        self.assertIsNone(proposal["source_bbox_xyxy"])
        self.assertIsNone(proposal["object_class"])
        self.assertIsNone(proposal["origin_source"]["object_class"])
        self.assertEqual(proposal["candidate_class"], "electronic component")
        self.assertIsNone(proposal["source_locally_represented"])
        self.assertFalse(proposal["live_eligible"])
        self.assertEqual(proposal["eligibility_reason"], "unlocalized")

    def test_localized_generic_name_never_starts_a_confirmed_identity_track(self):
        _, _, source = self.observe(1)
        for name, candidate in (("packaged item", "packaged item"), (None, "jelly")):
            with self.subTest(name=name):
                snapshot = scene(source, request="unresolved-" + candidate, uncertainty=.05)
                item = snapshot["events"][0]["scene_annotation"]["observed_objects"][0]
                item.update(object_class=name, candidate_class=candidate)
                result, _, _ = self.observe(2, snapshot)
                proposal = result["source_proposals"][0]
                self.assertEqual(proposal["candidate_class"], candidate)
                self.assertEqual(proposal["source_bbox_xyxy"], [60, 70, 120, 120])
                self.assertIsNone(proposal["object_class"])
                self.assertEqual(proposal["eligibility_reason"], "category_unresolved")
                self.assertFalse(proposal["live_eligible"])
        self.assertEqual(result["objects"], [])
        self.assertEqual(self.executor.jobs, [])

    def test_missing_label_or_invalid_bbox_does_not_invent_object_or_memory_candidate(self):
        _, _, meta = self.observe(1)
        for field, value in (("source_bbox_xyxy", [0, 0, -1, 8]), ("object_class", None)):
            with self.subTest(field=field):
                snapshot = scene(meta, request=field)
                item = snapshot["events"][0]["scene_annotation"]["observed_objects"][0]
                item[field] = value
                if field == "object_class":
                    item["candidate_class"] = None
                result, _, _ = self.observe(2, snapshot)
                self.assertEqual(result["source_proposals"], [])
                self.assertEqual(result["objects"], [])
                self.assertEqual(self.executor.jobs, [])

    def test_transport_crop_and_source_identity_rejections(self):
        _, _, source = self.observe(1)
        for change in ("transport", "crop", "sample", "pixels", "source_object_id"):
            with self.subTest(change=change):
                snapshot = scene(source, request=change)
                annotation = snapshot["events"][0]["scene_annotation"]
                if change == "transport": annotation["result"]["schema_validated"] = False
                if change == "crop": annotation["image_scope"] = "hand_roi"
                if change == "sample": annotation["sample_id"] = "wrong"
                if change == "pixels": annotation["source_frame_sha256"] = "f" * 64
                if change == "source_object_id": annotation["observed_objects"][0]["source_frame_id"] = 999
                result, _, _ = self.observe(2, snapshot)
                self.assertFalse(result["objects"])
                self.assertFalse(self.executor.jobs)

    def test_gap_disconnect_motion_and_session_reset_invalidate_inflight_source(self):
        for change in ("gap", "disconnect", "camera_motion", "reset", "session"):
            with self.subTest(change=change):
                executor = ManualExecutor()
                registry = AiSceneDiscoveryRegistry(executor=executor, max_sync_ms=100)
                self.addCleanup(registry.close)
                one, first = self.frames.get(1)
                two, second = self.frames.get(2)
                registry.observe(one, first, {})
                registry.observe(two, second, scene(first))
                frame, meta = self.frames.get(3)
                snapshot = {}
                if change == "gap": meta["received_monotonic"] = 10
                if change == "disconnect": meta["camera_status"] = "DISCONNECTED"
                if change == "camera_motion": meta["camera_motion_status"] = "CAMERA_MOTION_SUSPECTED"
                if change == "reset": snapshot = {"events": [{"event_type": "reset"}]}
                if change == "session": meta["session_id"] = "other"
                result = registry.observe(frame, meta, snapshot)
                self.assertEqual(result["objects"], [])
                executor.complete()
                next_image, next_meta = self.frames.get(4)
                result = registry.observe(next_image, next_meta, {})
                self.assertEqual(result["objects"], [])

    def test_hash_invalid_source_never_copied_or_returned(self):
        frame, meta = self.frames.get(1)
        meta["source_frame_sha256"] = "0" * 64
        result = self.registry.observe(frame, meta, {})
        self.assertEqual(result["stats"]["history_frames"], 0)
        self.assertEqual(result["objects"], [])

    def test_duplicate_request_and_same_source_boxes_do_not_create_extra_tracks(self):
        _, _, source = self.observe(1)
        snapshot = scene(source)
        snapshot["events"][0]["scene_annotation"]["observed_objects"] *= 2
        self.observe(2, snapshot)
        result, _, _ = self.observe(2, snapshot)
        self.assertEqual(result["source_proposals"], [])
        self.assertEqual(len(self.executor.jobs), 1)
        self.executor.complete()
        result, _, _ = self.observe(3)
        self.assertEqual(len(result["objects"]), 1)

    def test_conflicting_overlapping_scene_labels_are_both_rejected(self):
        _, _, source = self.observe(1)
        snapshot = scene(source)
        items = snapshot["events"][0]["scene_annotation"]["observed_objects"]
        conflict = deepcopy(items[0])
        conflict.update(object_class="keyboard", candidate_class="keyboard")
        items.append(conflict)
        result, _, _ = self.observe(2, snapshot)
        self.assertFalse(self.executor.jobs)
        self.assertTrue(all(not item["live_eligible"] for item in result["source_proposals"]))
        self.assertTrue(any(item["reason"] == "ambiguous_source_overlap" for item in result["events"]))

    def test_source_local_or_original_object_target_is_not_duplicated(self):
        for target_only in (False, True):
            with self.subTest(target_only=target_only):
                executor = ManualExecutor()
                registry = AiSceneDiscoveryRegistry(executor=executor)
                self.addCleanup(registry.close)
                image, first = self.frames.get(1)
                local = [] if target_only else [{"bbox_xyxy": [60, 70, 120, 120], "class_name": "remote"}]
                registry.observe(image, first, {}, local)
                event = scene(first)
                if target_only:
                    event["events"][0]["target_results"] = [{"scope": "object", "result": {
                        "observed_objects": [{"source_bbox_xyxy": [60, 70, 120, 120]}]}}]
                frame, meta = self.frames.get(2)
                result = registry.observe(frame, meta, event)
                self.assertEqual(executor.jobs, [])
                self.assertTrue(result["source_proposals"][0]["source_locally_represented"])
                self.assertTrue(any(item["reason"] == "source_object_already_locally_represented" for item in result["events"]))

    def test_contained_small_object_not_suppressed_by_laptop(self):
        frame, meta = self.frames.get(1)
        self.registry.observe(frame, meta, {}, [{"class_name": "laptop", "bbox_xyxy": [10, 10, 250, 220]}])
        result, _, _ = self.observe(2, scene(meta, name="electronic component"))
        self.assertEqual(len(self.executor.jobs), 1)
        self.assertTrue(result["source_proposals"][0]["live_eligible"])

    def test_new_local_detection_keeps_valid_ai_as_unique_attachment(self):
        self.validated()
        local = [{"class_name": "remote", "bbox_xyxy": [66, 73, 126, 123], "confidence": .8}]
        track = {"scope": "object", "track_id": "local-8", "generation": "gen-8", "bbox_xyxy": local[0]["bbox_xyxy"]}
        result, _, _ = self.observe(4, {"objects": [track]}, local)
        self.assertEqual(result["objects"], [])
        item = result["attachment_candidates"][0]
        self.assertEqual(item["matched_local_track_id"], "local-8")
        self.assertEqual(item["matched_local_generation"], "gen-8")
        self.assertEqual(item["matched_local_detection_indices"], [0])
        self.assertEqual(item["object_identity"]["object_class"], "speaker")

    def test_ambiguous_two_current_tracks_do_not_receive_ai_identity(self):
        self.validated()
        one = {"scope": "object", "track_id": "one", "bbox_xyxy": [66, 73, 126, 123]}
        two = {**one, "track_id": "two"}
        result, _, _ = self.observe(4, {"objects": [one, two]})
        self.assertEqual((result["objects"], result["attachment_candidates"]), ([], []))
        self.assertTrue(any(item["reason"] == "ambiguous_current_local_match" for item in result["events"]))

    def test_bgr_memory_cap_counts_worker_pins_not_just_ring_and_never_uses_evicted_history(self):
        registry = AiSceneDiscoveryRegistry(executor=self.executor, max_frames=2, max_bytes=2*240*320*3)
        self.addCleanup(registry.close)
        one, first = self.frames.get(1)
        two, second = self.frames.get(2)
        registry.observe(one, first, {})
        registry.observe(two, second, scene(first))
        three, third = self.frames.get(3)
        pressure = registry.observe(three, third, {})
        self.assertEqual(pressure["status"], "MEMORY_PRESSURE_SOURCE_ONLY")
        self.assertLessEqual(pressure["stats"]["memory_bytes"], 2*one.nbytes)
        self.assertLessEqual(pressure["stats"]["retained_frame_count"], 2)
        self.assertEqual(pressure["objects"], [])
        self.executor.complete()
        four, fourth = self.frames.get(4)
        result = registry.observe(four, fourth, {})
        self.assertEqual(result["objects"], [])
        self.assertTrue(any(item["reason"] == "source_history_missing" for item in result["events"]))

    def test_evicted_ai_source_and_large_frame_are_safely_source_only(self):
        registry = AiSceneDiscoveryRegistry(executor=self.executor, max_frames=2, max_bytes=240*320*3*2)
        self.addCleanup(registry.close)
        frame, first = self.frames.get(1)
        registry.observe(frame, first, {})
        for number in (2, 3, 4):
            frame, meta = self.frames.get(number)
            result = registry.observe(frame, meta, scene(first) if number == 4 else {})
            self.assertLessEqual(result["stats"]["memory_bytes"], 2*frame.nbytes)
        self.assertEqual(result["objects"], [])
        self.assertFalse(self.executor.jobs)
        self.assertTrue(any(event["reason"] == "source_history_missing" for event in result["events"]))
        self.assertEqual(result["source_proposals"][0]["eligibility_reason"], "source_history_missing")
        self.assertFalse(result["source_proposals"][0]["live_eligible"])
        self.assertIsNone(result["source_proposals"][0]["source_locally_represented"])

    def test_returned_records_are_metadata_only_and_do_not_write_images_or_video(self):
        with patch.object(cv2, "imwrite", side_effect=AssertionError("image persistence")), \
             patch.object(cv2, "VideoWriter", side_effect=AssertionError("video persistence")):
            _, _, result, _, _ = self.validated()
            payload = json.dumps(result, allow_nan=False)
        self.assertNotIn("data:image", payload)
        self.assertNotIn('"image"', payload)
        self.assertGreaterEqual(result["stats"]["processing_ms"], 0)
        self.assertGreaterEqual(result["stats"]["worker_processing_ms"], 0)

    def test_close_cancels_unstarted_worker_and_is_idempotent(self):
        self.seed()
        self.registry.close()
        self.registry.close()
        self.assertTrue(self.executor.closed)
        result, _, _ = self.observe(3)
        self.assertEqual(result["status"], "CLOSED")

    def test_partial_exit_or_occlusion_never_keeps_old_box(self):
        image, first = self.frames.get(1)
        image[:] = 25
        image[70:120, 260:320] = self.frames.texture
        first["source_frame_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        self.registry.observe(image, first, {})
        cropped, second = self.frames.get(2)
        cropped[:] = 25
        cropped[70:120, 270:320] = self.frames.texture[:, :50]
        second["source_frame_sha256"] = hashlib.sha256(cropped.tobytes()).hexdigest()
        self.registry.observe(cropped, second, scene(first, box=[260, 70, 320, 120]))
        self.executor.complete()
        result = self.registry.observe(cropped, second, {})
        self.assertEqual(result["objects"], [])
        self.assertGreater(result["stats"]["rejected_objects"], 0)

    def test_final_overlap_gate_rejects_crossed_distinct_identities(self):
        self.validated()
        # Isolate the final crossing/overlap guard from tracker errors: even if
        # optical flow accepted both, ambiguous object geometry is not published.
        first = next(iter(self.registry._states.values()))
        other = deepcopy(first)
        other.update(track_id="other-discovery", generation="other-generation")
        other["origin_source"]["object_class"] = "camera"
        self.registry._states[other["track_id"]] = other
        result, _, _ = self.observe(3)
        self.assertEqual(result["objects"], [])
        self.assertEqual(result["attachment_candidates"], [])
        self.assertTrue(any(item["reason"] == "discovery_objects_overlap_or_duplicate" for item in result["events"]))

    def test_reordered_input_invalid_metadata_and_nonfinite_configuration_are_safe(self):
        self.validated()
        reordered, _, _ = self.observe(2)
        self.assertEqual(reordered["objects"], [])
        self.assertTrue(any(item["reason"] == "registry_reset" for item in reordered["events"]))
        frame, meta = self.frames.get(4)
        meta.pop("received_monotonic")
        meta["timestamp_utc"] = 123
        invalid = self.registry.observe(frame, meta, {})
        self.assertEqual(invalid["objects"], [])
        invalid = self.registry.observe(frame, None, None)
        self.assertEqual(invalid["objects"], [])
        for config in ({"appearance_threshold": float("nan")}, {"max_gap_seconds": float("inf")},
                       {"max_sync_ms": float("nan")}, {"appearance_threshold": .93}):
            with self.subTest(config=config):
                with self.assertRaises(ValueError):
                    AiSceneDiscoveryRegistry(**config)


if __name__ == "__main__":
    unittest.main()
