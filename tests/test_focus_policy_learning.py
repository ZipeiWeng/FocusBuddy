from datetime import datetime, timedelta, timezone
import unittest

from data_fusion.focus_policy_learning import evaluate_policy_learning


EPOCH = datetime(2026, 12, 10, tzinfo=timezone.utc)


def _action(session, decision, seconds, action="ask", context="insufficient_evidence"):
    return {
        "event": "policy_action",
        "session_id": session,
        "decision_id": decision,
        "timestamp_utc": (EPOCH + timedelta(seconds=seconds)).isoformat(),
        "context": context,
        "action": action,
    }


def _feedback(action, seconds, value):
    return {
        "event": "policy_feedback",
        "session_id": action["session_id"],
        "decision_id": action["decision_id"],
        "timestamp_utc": (EPOCH + timedelta(seconds=seconds)).isoformat(),
        "feedback": value,
    }


class PolicyLearningTests(unittest.TestCase):
    def test_scores_only_held_out_observed_action_matches(self):
        first = _action("z-older", "same-id", 0)
        second = _action("z-older", "second", 10)
        matching = _action("a-newer", "same-id", 100)
        different = _action("a-newer", "different", 110, action="quiet")
        neutral = _action("a-newer", "neutral", 120)
        missing_context = _action("a-newer", "different-context", 130, context="work_related")
        records = [first, second, matching, different, neutral, missing_context,
                   _feedback(first, 3, "helpful"), _feedback(second, 12, "helpful"),
                   _feedback(matching, 103, "unhelpful"), _feedback(different, 113, "helpful"),
                   _feedback(neutral, 123, "neutral"), _feedback(missing_context, 133, "helpful")]

        report = evaluate_policy_learning(reversed(records))

        self.assertEqual(report["status"], "evaluated")
        self.assertEqual(report["recommendations"]["insufficient_evidence"]["action"], "ask")
        self.assertNotIn("work_related", report["recommendations"])
        self.assertEqual(report["training"]["observed"]["reward_mean"], 1)
        held_out = report["held_out"]
        self.assertEqual(held_out["observed"]["reward_mean"], 1 / 3)
        self.assertEqual(held_out["matched"]["reward_mean"], -1)
        self.assertEqual(held_out["matched"]["explicit_feedback"], 1)
        self.assertEqual(held_out["recommendation_coverage"], 3 / 4)
        self.assertEqual(held_out["action_match_coverage"], 2 / 4)
        self.assertEqual(held_out["scored_coverage"], 1 / 4)

    def test_duplicate_and_silent_events_do_not_add_reward(self):
        first = _action("old", "1", 0)
        second = _action("new", "2", 100)
        silent = _action("new", "3", 104)
        absent = _action("new", "4", 110)
        helpful = _feedback(first, 2, "helpful")
        records = [first, first.copy(), helpful, helpful.copy(), _feedback(first, 5, "helpful"),
                   second, _feedback(second, 103, None), silent, _feedback(silent, 106, "silence"), absent]

        report = evaluate_policy_learning(records)

        self.assertEqual(report["training"]["decisions"], 1)
        self.assertEqual(report["training"]["observed"]["explicit_feedback"], 1)
        self.assertEqual(report["recommendations"], {})
        observed = report["held_out"]["observed"]
        self.assertEqual(observed["decisions"], 3)
        self.assertEqual(observed["explicit_feedback"], 0)
        self.assertEqual(observed["feedback_coverage"], 0)
        self.assertIsNone(observed["reward_mean"])

    def test_late_training_votes_and_overlapping_sessions_do_not_leak(self):
        early = _action("old", "1", 0)
        overlap = _action("old", "2", 110)
        test = _action("new", "1", 100)
        records = [early, overlap, test, _feedback(early, 100, "helpful"),
                   _feedback(overlap, 112, "helpful"), _feedback(test, 101, "helpful")]

        report = evaluate_policy_learning(records, min_feedback=1)

        self.assertEqual(report["held_out_start_utc"], test["timestamp_utc"])
        self.assertEqual(report["excluded_overlapping_training_decisions"], 1)
        self.assertEqual(report["excluded_late_training_feedback"], 1)
        self.assertEqual(report["training"]["observed"]["explicit_feedback"], 0)
        self.assertEqual(report["recommendations"], {})
        self.assertEqual(report["held_out"]["scored_coverage"], 0)
        self.assertIsNone(report["held_out"]["matched"]["reward_mean"])

    def test_sessions_are_held_out_whole_and_ties_prefer_quiet(self):
        ask = _action("one", "1", 0)
        quiet = _action("two", "1", 100, action="quiet")
        future = _action("three", "1", 200, action="quiet")
        next_in_future = _action("three", "2", 210, action="alert")
        records = [ask, quiet, future, next_in_future, _feedback(ask, 2, "helpful"),
                   _feedback(quiet, 102, "helpful"), _feedback(future, 202, "helpful"),
                   _feedback(next_in_future, 212, "unhelpful")]

        report = evaluate_policy_learning(records, min_feedback=1)

        self.assertEqual(report["training"]["sessions"], 2)
        self.assertEqual(report["held_out"]["sessions"], 1)
        self.assertEqual(report["held_out"]["decisions"], 2)
        self.assertEqual(report["recommendations"]["insufficient_evidence"]["action"], "quiet")
        self.assertEqual(report["held_out"]["matched"]["reward_mean"], 1)

    def test_no_held_out_claim_without_independent_sessions(self):
        action = _action("one", "1", 0)
        for records in ([], [action, _feedback(action, 3, "helpful")]):
            with self.subTest(records=len(records)):
                report = evaluate_policy_learning(records, min_feedback=1)
                self.assertEqual(report["status"], "insufficient_sessions")
                self.assertEqual(report["recommendations"], {})
                self.assertIsNone(report["held_out"]["scored_coverage"])

    def test_rejects_misbound_or_conflicting_events_and_noncoarse_contexts(self):
        action = _action("one", "1", 10)
        helpful = _feedback(action, 11, "helpful")
        cases = (
            ([action, {**helpful, "session_id": "elsewhere"}], "same session"),
            ([action, _feedback(action, 9, "helpful")], "must follow"),
            ([action, helpful, _feedback(action, 12, "unhelpful")], "conflicting explicit feedback"),
            ([action, {**action, "action": "alert"}], "conflicting policy actions"),
            ([{**action, "context": "a private browser title"}], "unsupported policy context"),
            ([{**action, "timestamp_utc": "2026-12-10T00:00:10"}], "include a UTC offset"),
        )
        for records, reason in cases:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                evaluate_policy_learning(records)


if __name__ == "__main__":
    unittest.main()
