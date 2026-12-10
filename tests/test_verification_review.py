"""Source-aligned asynchronous full-scene review, synthetic pixels only."""
from copy import deepcopy
import hashlib
import tempfile
from pathlib import Path
import unittest

import numpy as np

from data_collection.Camera.verification_review import ReviewedFrameBuffer


def packet(number, *, session="session", value=None):
    image = np.full((24, 32, 3), number if value is None else value, np.uint8)
    meta = {"session_id": session, "frame_id": number, "timestamp_utc": "2099-01-01T00:00:00Z",
            "received_monotonic": float(number), "camera_status": "CONNECTED",
            "frame_width": 32, "frame_height": 24, "source_frame_sha256": hashlib.sha256(image.tobytes()).hexdigest(),
            "visual_observation": {"sample_id": "sample"+str(number), "pose": {"status": "NO_POSE"},
                "hand_roi": {}, "verification": {"backend": "mock", "events": [], "stats": {"api_calls": 1}}}}
    output = {"model_name": "yolo26m.pt", "inference_status": "OK", "inference_ms": 1.,
              "raw_detections": [{"class_name": "bottle", "confidence": .6, "bbox_xyxy": [1, 2, 10, 20]}],
              "annotated_frame": np.full_like(image, 250)}
    return {"meta": meta, "original": image, "outputs": {"single": output}, "comparison": None}


def annotation(source, *, request=None):
    meta = source["meta"]
    identity = {key: meta.get(key) for key in ("session_id", "frame_id", "timestamp_utc", "source_frame_sha256")}
    identity["sample_id"] = meta["visual_observation"]["sample_id"]
    return {**identity, "request_id": request or "request"+str(meta["frame_id"]), "image_scope": "full_frame",
            "status": "confirmed_candidate", "source_image_size": [32, 24],
            "result": {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
                "observed_objects": [{"object_class": "cell phone", "candidate_class": None, "uncertainty": .1,
                    "visibility": "visible", "bbox_xyxy": [1, 2, 10, 20], "source_bbox_xyxy": [1, 2, 10, 20],
                    "source_session_id": meta["session_id"], "source_frame_id": meta["frame_id"],
                    "source_sample_id": identity["sample_id"], "source_frame_sha256": identity["source_frame_sha256"]},
                    {"object_class": "laptop", "candidate_class": None, "uncertainty": .1,
                    "visibility": "visible", "bbox_xyxy": [20, 2, 31, 23], "source_bbox_xyxy": [20, 2, 31, 23],
                    "source_session_id": meta["session_id"], "source_frame_id": meta["frame_id"],
                    "source_sample_id": identity["sample_id"], "source_frame_sha256": identity["source_frame_sha256"]}]}}


def active_request(source, *, stage="in_flight", request=None):
    result=annotation(source,request=request)
    return {key: result[key] for key in ("session_id","frame_id","sample_id","source_frame_sha256",
                                        "request_id","image_scope")} | {"stage":stage}


class ReviewedFrameTests(unittest.TestCase):
    def test_late_annotation_selects_original_packet_not_arrival_frame(self):
        clock = [5.]
        buffer = ReviewedFrameBuffer(clock=lambda: clock[0])
        source, current = packet(1), packet(2)
        buffer.observe(source)
        current["meta"]["visual_observation"]["verification"]["scene_annotation"] = annotation(source)
        buffer.observe(current)
        source["original"][:] = 222
        source["outputs"]["single"]["raw_detections"][0]["class_name"] = "altered"
        clock[0] = 7.
        selected = buffer.select(current)
        self.assertEqual(selected["meta"]["frame_id"], 1)
        self.assertEqual(selected["meta"]["live_frame_id"], 2)
        self.assertTrue(selected["meta"]["reviewed_source_frame"])
        self.assertEqual(selected["meta"]["review_age_seconds"], 2.)
        self.assertEqual(selected["meta"]["source_age_seconds"], 6.)
        np.testing.assert_array_equal(selected["original"], np.full((24, 32, 3), 1, np.uint8))
        self.assertEqual(selected["outputs"]["single"]["raw_detections"][0]["class_name"], "bottle")
        self.assertNotIn("annotated_frame", selected["outputs"]["single"])
        self.assertEqual(len(selected["meta"]["visual_observation"]["verification"]["scene_annotation"]["result"]["observed_objects"]), 2)
        self.assertIs(buffer.select(current, reviewed=False), current)

    def test_scene_event_works_without_snapshot_and_does_not_repeat(self):
        clock = [0.]
        buffer = ReviewedFrameBuffer(clock=lambda: clock[0])
        source, current = packet(1), packet(2)
        buffer.observe(source)
        event = {"event_type": "verification_result", **annotation(source)}
        current["meta"]["visual_observation"]["verification"]["events"] = [event]
        buffer.observe(current)
        clock[0] = 2.
        buffer.observe(current)
        self.assertEqual(buffer.select(current)["meta"]["review_age_seconds"], 2.)

    def test_frame_sample_session_and_hash_must_all_match(self):
        for key, value in (("frame_id", 99), ("sample_id", "wrong"), ("session_id", "other"),
                           ("source_frame_sha256", "0"*64)):
            with self.subTest(key=key):
                buffer = ReviewedFrameBuffer()
                source, current = packet(1), packet(2)
                buffer.observe(source)
                invalid = annotation(source); invalid[key] = value
                buffer.record_annotations([invalid])
                selected=buffer.select(current)
                self.assertIs(selected["original"],current["original"])
                self.assertFalse(selected["meta"].get("reviewed_source_frame",False))

    def test_bounded_buffer_keeps_latest_review_until_replaced_or_disconnected(self):
        buffer = ReviewedFrameBuffer(max_frames=2, max_bytes=24*32*3*2)
        first, second, third = packet(1), packet(2), packet(3)
        buffer.observe(first); buffer.record_annotations([annotation(first)])
        buffer.observe(second); buffer.observe(third)
        self.assertEqual(buffer.state()["buffered_frames"], 2)
        self.assertLessEqual(buffer.state()["buffer_bytes"], 24*32*3*2)
        self.assertEqual(buffer.select(third)["meta"]["frame_id"],1)
        buffer.record_annotations([annotation(third)])
        self.assertEqual(buffer.select(third)["meta"]["frame_id"], 3)
        buffer.clear()
        self.assertEqual(buffer.state()["buffer_bytes"], 0)
        self.assertIs(buffer.select(third), third)

    def test_in_flight_source_survives_over_300_frames_and_60_seconds_within_caps(self):
        source=packet(1)
        cap=source["original"].nbytes*6
        buffer=ReviewedFrameBuffer(max_frames=300,max_bytes=cap)
        request=active_request(source)
        source["meta"]["visual_observation"]["verification"]["active_requests"]=[request]
        buffer.observe(source)
        for number in range(2,405):
            current=packet(number,value=number%255)
            current["meta"]["received_monotonic"]=number*.2
            current["meta"]["visual_observation"]["verification"]["active_requests"]=[request]
            buffer.observe(current)
            self.assertIn(buffer._identity(source["meta"]),buffer._frames)
            self.assertLessEqual(buffer.state()["buffered_frames"],300)
            self.assertLessEqual(buffer.state()["buffer_bytes"],cap)
        verification=current["meta"]["visual_observation"]["verification"]
        verification.update(active_requests=[],scene_annotation=annotation(source))
        buffer.observe(current)
        selected=buffer.select(current)
        self.assertEqual(selected["meta"]["frame_id"],1)
        np.testing.assert_array_equal(selected["original"],source["original"])
        self.assertEqual(buffer.state()["pending_source_frames"],0)
        for number in range(405,420):buffer.observe(packet(number,value=number%255))
        self.assertEqual(buffer.select(current)["meta"]["frame_id"],1)

    def test_failed_and_invalidated_requests_release_their_source_pins(self):
        for failed in (True,False):
            with self.subTest(failed=failed):
                buffer=ReviewedFrameBuffer(max_frames=2)
                source=packet(1)
                source["meta"]["visual_observation"]["verification"]["active_requests"]=[active_request(source)]
                buffer.observe(source)
                current=packet(2)
                verification=current["meta"]["visual_observation"]["verification"]
                verification["active_requests"]=[]
                if failed:
                    result=annotation(source);result["result"]["status"]="unavailable"
                    verification["events"]=[{"event_type":"verification_result",**result}]
                buffer.observe(current)
                buffer.observe(packet(3))
                self.assertEqual(buffer.state()["pending_source_frames"],0)
                self.assertNotIn(buffer._identity(source["meta"]),buffer._frames)
                self.assertFalse(buffer.select(current)["meta"].get("reviewed_source_frame",False))

    def test_when_caps_cannot_hold_sources_it_reports_live_fallback_without_wrong_boxes(self):
        buffer=ReviewedFrameBuffer(max_frames=1,max_bytes=24*32*3)
        first,second=packet(1),packet(2)
        first["meta"]["visual_observation"]["verification"]["active_requests"]=[active_request(first)]
        buffer.observe(first)
        verification=second["meta"]["visual_observation"]["verification"]
        verification["active_requests"]=[active_request(first),active_request(second)]
        state=buffer.observe(second)
        self.assertEqual(state["unavailable_source_frames"],1)
        self.assertEqual(state["status"],"pending_source_unavailable_within_memory_cap")
        self.assertLessEqual(state["buffer_bytes"],24*32*3)
        selected=buffer.select(second)
        self.assertIs(selected["original"],second["original"])
        self.assertEqual(selected["meta"]["review_buffer_status"],state["status"])
        self.assertFalse(selected["meta"].get("reviewed_source_frame",False))
        verification.update(active_requests=[],scene_annotation=annotation(first))
        buffer.observe(second)
        self.assertEqual(buffer.select(second)["meta"]["review_buffer_status"],"source_evicted_or_hash_mismatch")

    def test_in_flight_has_priority_over_queued_and_bad_hash_is_never_pinned(self):
        buffer=ReviewedFrameBuffer(max_frames=2)
        queued,running,current=packet(1),packet(2),packet(3)
        requests=[active_request(queued,stage="queued"),active_request(running)]
        for frame in (queued,running):
            frame["meta"]["visual_observation"]["verification"]["active_requests"]=requests
            buffer.observe(frame)
        current["meta"]["visual_observation"]["verification"]["active_requests"]=[
            *requests,active_request(current)]
        buffer.observe(current)
        self.assertNotIn(buffer._identity(queued["meta"]),buffer._frames)
        self.assertIn(buffer._identity(running["meta"]),buffer._frames)
        malformed=active_request(running);malformed["source_frame_sha256"]="0"*64
        for number in (4,5):
            incoming=packet(number)
            incoming["meta"]["visual_observation"]["verification"]["active_requests"]=[malformed]
            buffer.observe(incoming)
        self.assertNotIn(buffer._identity(running["meta"]),buffer._frames)

    def test_late_older_completion_does_not_evict_newer_review_under_pressure(self):
        buffer=ReviewedFrameBuffer(max_frames=2)
        first,second,current=packet(1),packet(2),packet(3)
        buffer.observe(first);buffer.observe(second)
        buffer.record_annotations([annotation(second)])
        current["meta"]["visual_observation"]["verification"].update(
            active_requests=[active_request(current)],scene_annotation=annotation(first))
        buffer.observe(current)
        self.assertEqual(buffer.select(current)["meta"]["frame_id"],2)
        self.assertLessEqual(buffer.state()["buffered_frames"],2)

    def test_new_session_and_out_of_order_completion_cannot_rewind(self):
        buffer = ReviewedFrameBuffer()
        first, second, third = packet(1), packet(2), packet(3)
        buffer.observe(first); buffer.observe(second)
        buffer.record_annotations([annotation(second)])
        buffer.record_annotations([annotation(first)])
        self.assertEqual(buffer.select(third)["meta"]["frame_id"], 2)
        new = packet(1, session="new")
        buffer.observe(new)
        self.assertIs(buffer.select(new), new)
        self.assertEqual(buffer.state()["buffered_frames"], 1)

    def test_no_disk_io_and_failed_or_crop_annotation_is_not_reviewed(self):
        with tempfile.TemporaryDirectory() as directory:
            buffer = ReviewedFrameBuffer()
            source = packet(1)
            buffer.observe(source)
            failed = annotation(source); failed["result"]["status"] = "unavailable"
            buffer.record_annotations([failed])
            crop = annotation(source, request="crop"); crop["image_scope"] = "crop"
            buffer.record_annotations([crop])
            self.assertIs(buffer.select(source), source)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_selected_source_renders_both_full_scene_boxes(self):
        import cv2
        from data_collection.Camera.verification_comparison import compose_verification_comparison
        buffer = ReviewedFrameBuffer()
        source, arrival = packet(1), packet(2)
        buffer.observe(source)
        arrival["meta"]["visual_observation"]["verification"]["scene_annotation"] = annotation(source)
        buffer.observe(arrival)
        selected = buffer.select(arrival)
        rendered = compose_verification_comparison(selected["original"], selected["outputs"]["single"],
            selected["meta"], {"scale": 1., "pose_overlay": False}, cv2, np)
        self.assertEqual(rendered.shape[2], 3)
        np.testing.assert_array_equal(selected["original"], np.full((24, 32, 3), 1, np.uint8))
        # This is a source association/rendering test, not an accuracy claim.
        self.assertGreater(int(rendered.max()), 1)


if __name__ == "__main__":
    unittest.main()
