"""Pure navigation/progress tests; no GUI, pixels, API or automatic labels."""
import unittest

from data_collection.Camera.verification_scene_review_gui import KEY_LABELS, next_unreviewed, progress_summary


class SceneReviewNavigationTests(unittest.TestCase):
    def setUp(self):
        self.candidates = [{"candidate_id": name} for name in ("A1", "A2", "B1")]

    def test_resume_visits_unreviewed_without_propagating_similar_labels(self):
        labels = {"A1": {"label": "keyboard"}}
        self.assertEqual(next_unreviewed(self.candidates, labels), 1)
        self.assertEqual(next_unreviewed(self.candidates, labels, start=2), 2)
        labels["B1"] = {"label": "uncertain"}
        self.assertEqual(next_unreviewed(self.candidates, labels, start=2), 1)
        self.assertEqual(len(labels), 2)

    def test_partial_close_is_not_complete_and_explicit_uncertain_is_reviewed(self):
        labels = {"A1": {}, "A2": {"label": "uncertain"}, "not-a-candidate": {}}
        self.assertEqual(progress_summary(self.candidates, labels), {"total": 3, "reviewed": 2, "remaining": 1, "complete": False})
        labels["B1"] = {"label": "bottle"}
        self.assertTrue(progress_summary(self.candidates, labels)["complete"])
        self.assertIsNone(next_unreviewed(self.candidates, labels))
        self.assertEqual(KEY_LABELS["0"], "no_object")
        self.assertEqual(KEY_LABELS["u"], "uncertain")
        self.assertEqual(KEY_LABELS["4"], "laptop")
        self.assertNotIn("o", KEY_LABELS)


if __name__ == "__main__":
    unittest.main()
