"""Preview retention sees exact request sources, never images or credentials."""
from collections import deque
from concurrent.futures import Future
import json
import unittest

from data_collection.Camera.verification_engine import AdaptiveVerificationEngine, VerificationConfig
from tests.test_verification_engine import Provider, inputs


class RequestSourceStateTests(unittest.TestCase):
    def test_snapshot_exposes_only_explicit_source_fields_for_running_and_queued_work(self):
        engine = AdaptiveVerificationEngine(VerificationConfig(enabled=False), Provider())
        self.addCleanup(engine.close)
        source = {"request_id": "request-a", "session_id": "session-a", "frame_id": 18,
                  "sample_id": "sample-a", "source_frame_sha256": "sha-a", "image_scope": "full_frame",
                  "image": object(), "private_context": "must-not-be-exported"}
        future = Future()
        engine._futures[future] = source
        engine._pending = deque([{**source, "request_id": "request-b", "frame_id": 19}])
        try:
            state = engine.snapshot()["active_requests"]
            self.assertEqual([item["stage"] for item in state], ["in_flight", "queued"])
            self.assertEqual([item["frame_id"] for item in state], [18, 19])
            self.assertEqual(set(state[0]), {"request_id", "session_id", "frame_id", "sample_id",
                             "source_frame_sha256", "image_scope", "stage"})
            self.assertNotIn("must-not-be-exported", json.dumps(state))
            state[0]["frame_id"] = -1
            self.assertEqual(engine.snapshot()["active_requests"][0]["frame_id"], 18)
        finally:
            engine._futures.clear()
            engine._pending.clear()

    def test_normal_and_camera_unavailable_snapshots_both_expose_request_state(self):
        engine = AdaptiveVerificationEngine(VerificationConfig(enabled=True, policy="local_only"), Provider())
        self.addCleanup(engine.close)
        self.assertEqual(engine.process(*inputs())["active_requests"], [])
        current = list(inputs(2))
        current[0] = None
        current[1]["camera_status"] = "DISCONNECTED"
        self.assertEqual(engine.process(*current)["active_requests"], [])
        self.assertEqual(engine.snapshot()["active_requests"], [])


if __name__ == "__main__":
    unittest.main()
