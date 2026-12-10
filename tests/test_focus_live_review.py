from threading import Event
import unittest

from data_fusion.focus_live_review import LiveReview
from data_fusion.focus_review import FusionReviewer, ReviewEvidence


class LiveReviewTest(unittest.TestCase):
    def test_mock_review_is_nonblocking_deduplicated_and_bound_to_original_window(self):
        release = Event()

        class BlockingMock:
            is_mock = True
            model_version = "test"

            def __call__(self, payload, timeout_seconds):
                self.payload = payload
                release.wait(timeout_seconds)
                return {"advice": "work_related", "evidence_ids": ["e1", "e2"]}

        mock = BlockingMock()
        live = LiveReview(FusionReviewer(mock, mode="mock"))
        context = (ReviewEvidence("private-1", "browser", "task_domain_match", "match"),
                   ReviewEvidence("private-2", "pc", "recent_input"))
        row = {"task_id": "local-task", "window_end_utc": "2026-12-10T10:00:05Z",
               "activity": "computer_interaction", "relation": "insufficient_evidence"}
        following = {**row, "window_end_utc": "2026-12-10T10:00:10Z"}
        try:
            self.assertEqual(live.submit({**row, "local_model": {"status": "candidate"}}, context), "local_candidate")
            self.assertEqual(live.submit(row, ()), "not_eligible")
            self.assertEqual(live.submit(row, context), "requested")
            self.assertEqual(live.submit(following, context), "busy")
            self.assertIsNone(live.take())
            release.set()
            live._pending[2].result(timeout=3)
            result = live.take()
            self.assertEqual(result["advice"], "work_related")
            self.assertEqual(result["window_end_utc"], row["window_end_utc"])
            self.assertEqual(result["evidence_ids"], ["private-1", "private-2"])
            self.assertEqual([v["id"] for v in mock.payload["evidence"]], ["e1", "e2"])
            self.assertNotIn("local-task", repr(mock.payload))
            self.assertEqual(live.submit(following, context), "deduplicated")
        finally:
            release.set()
            live.close()
