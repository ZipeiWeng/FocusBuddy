"""Deferred, local replay of track continuity and stale request ownership.

No camera, model, provider network, credentials or real-time sleep is used.
Appearance changes are computed from the replay pixels rather than mocked
identity decisions. Stale source evidence must remain rejected.
"""
from concurrent.futures import Future
from copy import deepcopy
import hashlib
import unittest

import numpy as np

from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig


class DeferredExecutor:
    def __init__(self):
        self.jobs = []

    def submit(self, function, *args):
        future = Future()
        self.jobs.append((future, function, args))
        return future

    def complete(self, index=0):
        future, function, args = self.jobs[index]
        future.set_result(function(*args))

    def shutdown(self, wait=True, cancel_futures=False):
        for future, _, _ in self.jobs:
            if not future.done():
                future.cancel()


class Provider:
    is_mock = True
    required_reservation_usd = 0.

    def verify(self, request):
        if request.get("image_scope") == "crop":
            return {"status": "confirmed_candidate", "object_class": "camera", "uncertainty": .1}
        return {"status": "confirmed_candidate", "object_class": None, "uncertainty": .1,
            "observed_objects": [{"object_class": "camera", "candidate_class": "camera",
                "visibility": "visible", "uncertainty": .1,
                "bbox_xyxy": list(request["target_bbox_xyxy"])}]}


class TrackingRequestLifecycleTests(unittest.TestCase):
    def engine(self, **settings):
        clock, executor = [0.], DeferredExecutor()
        options = dict(enabled=True, image_scope="full_frame", phone_absence_check=False,
            hand_key_items_check=False, allow_unexplained_regions=False,
            min_observations=1, evidence_window_seconds=0., best_frame_window_seconds=0.)
        options.update(settings)
        engine = AdaptiveVerificationEngine(VerificationConfig(**options), Provider(), clock=lambda: clock[0])
        engine._executor = executor
        engine._quality = lambda *_: {"score": 1., "status": "OK"}
        self.addCleanup(engine.close)
        return engine, clock, executor

    @staticmethod
    def sample(number, *, moving_level=64, include_second=False):
        frame = np.full((80, 120, 3), 120, dtype=np.uint8)
        first, second = [10, 20, 40, 50], [70, 20, 100, 50]
        frame[20:50, 10:40] = 64 if include_second else moving_level
        detections = [{"class_name": "remote", "confidence": .6, "bbox_xyxy": first}]
        if include_second:
            frame[20:50, 70:100] = moving_level
            detections.append({"class_name": "remote", "confidence": .6, "bbox_xyxy": second})
        meta = {"session_id": "replay", "scene_id": "scene", "frame_id": number,
            "sample_id": "sample-" + str(number), "timestamp_utc": "2026-12-08T00:00:00Z",
            "camera_status": "CONNECTED", "source_frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}
        return frame, meta, {"inference_status": "OK", "raw_detections": detections}, {}, {}, None

    def feed(self, engine, clock, number, **options):
        clock[0] = number * .1
        return engine.process(*self.sample(number, **options))

    def test_rejected_in_flight_anchor_releases_reservation_for_fresh_pixels(self):
        engine, clock, executor = self.engine()
        first = self.feed(engine, clock, 1)
        identifier = first["objects"][0]["track_id"]
        generation = first["objects"][0]["generation"]
        self.feed(engine, clock, 2, moving_level=72)
        self.feed(engine, clock, 3, moving_level=80)
        executor.complete()
        current = self.feed(engine, clock, 4, moving_level=88)
        obj = current["objects"][0]
        self.assertEqual((obj["track_id"], obj["generation"]), (identifier, generation))
        stale = next(event for event in current["events"] if event["event_type"] == "verification_result")
        self.assertFalse(stale["target_results"][0]["applied_to_current_track"])
        self.assertFalse(obj["cache_used"])
        self.assertEqual(len(executor.jobs), 2, "Rejected evidence must not permanently suppress fresh source pixels")
        replacement = next(iter(engine._futures.values()))
        self.assertEqual(replacement["frame_id"], 4)
        self.assertEqual(replacement["source_frame_sha256"], self.sample(4, moving_level=88)[1]["source_frame_sha256"])

    def test_rejected_queued_anchor_allows_fresh_source_without_reusing_old_identity(self):
        engine, clock, executor = self.engine()
        self.feed(engine, clock, 1)
        second = self.feed(engine, clock, 2, include_second=True)
        identifier = second["objects"][1]["track_id"]
        self.assertEqual(len(engine._pending), 1)
        self.feed(engine, clock, 3, moving_level=72, include_second=True)
        self.feed(engine, clock, 4, moving_level=80, include_second=True)
        executor.complete()
        current = self.feed(engine, clock, 5, moving_level=88, include_second=True)
        obj = next(item for item in current["objects"] if item["track_id"] == identifier)
        self.assertFalse(obj["cache_used"])
        self.assertFalse(obj["object_identity"].get("ai_adopted", False))
        self.assertEqual(engine.stats()["stale_before_send"], 1)
        self.assertEqual(len(executor.jobs), 2)
        self.assertEqual(next(iter(engine._futures.values()))["frame_id"], 5)

    def test_old_completion_does_not_release_newer_in_flight_evidence_ownership(self):
        engine, clock, executor = self.engine(max_concurrent=2)
        engine._quality = lambda *_: {"score": .5, "status": "OK"}
        self.feed(engine, clock, 1)
        engine._quality = lambda *_: {"score": .8, "status": "OK"}
        self.feed(engine, clock, 2)
        self.assertEqual(len(executor.jobs), 2)
        # Original request pixels become stale while the higher-quality request
        # is still running. Its reservation must continue suppressing duplicates.
        self.feed(engine, clock, 3, moving_level=72)
        self.feed(engine, clock, 4, moving_level=80)
        executor.complete(0)
        result = self.feed(engine, clock, 5, moving_level=88)
        self.assertEqual(len(executor.jobs), 2)
        self.assertEqual(result["objects"][0]["decision"]["reason"], "duplicate_event_evidence")

    def test_older_completion_does_not_erase_applied_newer_result_reservation(self):
        engine, clock, executor = self.engine(max_concurrent=2)
        engine._quality = lambda *_: {"score": .5, "status": "OK"}
        self.feed(engine, clock, 1)
        engine._quality = lambda *_: {"score": .8, "status": "OK"}
        self.feed(engine, clock, 2)
        executor.complete(1)
        engine.poll()
        track = next(iter(engine._tracks.values()))
        expected = deepcopy(track.requested_quality)
        executor.complete(0)
        events = engine.poll()
        self.assertFalse(events[0]["applied_to_current_track"])
        self.assertEqual(track.requested_quality, expected)
        self.assertTrue(track.identity["ai_adopted"])

    def test_unchanged_completed_unknown_is_not_automatically_retried(self):
        engine, clock, executor = self.engine()
        engine.provider.verify = lambda request: {"status": "unknown", "object_class": None, "uncertainty": .9}
        self.feed(engine, clock, 1)
        executor.complete()
        self.feed(engine, clock, 2)
        later = self.feed(engine, clock, 3)
        self.assertEqual(len(executor.jobs), 1)
        self.assertEqual(later["objects"][0]["decision"]["reason"], "duplicate_event_evidence")

    def test_crop_completion_after_current_disappearance_is_not_applied(self):
        engine, clock, executor = self.engine(image_scope="crop")
        self.feed(engine, clock, 1)
        executor.complete()
        current = list(self.sample(2))
        current[2]["raw_detections"] = []
        clock[0] = .2
        result = engine.process(*current)
        self.assertEqual(result["objects"], [])
        self.assertFalse(result["events"][0]["applied_to_current_track"])

    def test_crop_completion_after_current_replacement_is_not_applied(self):
        engine, clock, executor = self.engine(image_scope="crop")
        old = self.feed(engine, clock, 1)["objects"][0]["track_id"]
        executor.complete()
        result = self.feed(engine, clock, 2, moving_level=220)
        self.assertNotEqual(result["objects"][0]["track_id"], old)
        self.assertFalse(result["events"][0]["applied_to_current_track"])
        self.assertFalse(result["objects"][0]["object_identity"].get("ai_adopted", False))

    def test_crop_anchor_drift_rejects_old_completion_and_requests_current_pixels(self):
        engine, clock, executor = self.engine(image_scope="crop")
        first = self.feed(engine, clock, 1)
        self.feed(engine, clock, 2, moving_level=72)
        self.feed(engine, clock, 3, moving_level=80)
        executor.complete()
        current = self.feed(engine, clock, 4, moving_level=88)
        self.assertEqual(current["objects"][0]["generation"], first["objects"][0]["generation"])
        self.assertFalse(current["events"][0]["applied_to_current_track"])
        self.assertFalse(current["objects"][0]["object_identity"].get("ai_adopted", False))
        self.assertEqual(len(executor.jobs), 2)
        self.assertEqual(next(iter(engine._futures.values()))["frame_id"], 4)


if __name__ == "__main__":
    unittest.main()
