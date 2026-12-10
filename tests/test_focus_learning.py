from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from data_fusion.focus_decision import RULE_VERSION, UNKNOWN, UNRELATED, WORK
from data_fusion.focus_learning import classify_activity, fit_activity_model, read_confirmed_loopy_episodes


START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _episode(index, label=WORK, *, activity="computer_interaction", duration=1):
    base = START + timedelta(hours=index)
    rows = []
    for offset in range(duration):
        start = base + timedelta(seconds=5 * offset)
        rows.append({
            "task_id": "private task name",
            "window_start_utc": start.isoformat(),
            "window_end_utc": (start + timedelta(seconds=5)).isoformat(),
            "rule_version": RULE_VERSION,
            "activity": activity,
            "local_relation": UNKNOWN,
            "confidence": "moderate",
            "source_health": {"pc": {"status": "fresh"}, "camera": {"status": "fresh"}},
            "evidence": [{
                "source": "pc",
                "reason": "recent_input" if activity == "computer_interaction" else "idle_pc",
                "title": "private browser title",
                "url": "https://private.example/report",
            }, {"source": "camera", "reason": "person_present"}],
        })
    return {
        "session_id": f"private session {index}",
        "episode_id": f"private episode {index}",
        "confirmed_by": "user",
        "label": label,
        "decisions": rows,
    }


def _loopy_schema(database):
    database.execute("CREATE TABLE activity_feedback (session_id TEXT NOT NULL, decision_end_utc TEXT NOT NULL, "
                     "decision_json TEXT NOT NULL, activity_text TEXT NOT NULL, label TEXT, label_source TEXT, "
                     "PRIMARY KEY (session_id, decision_end_utc))")


def _loopy_row(database, episode, *, label_source):
    decision, = episode["decisions"]
    database.execute("INSERT INTO activity_feedback VALUES (?, ?, ?, ?, ?, ?)",
                     (episode["session_id"], decision["window_end_utc"], json.dumps(decision),
                      "Private spoken activity description", episode["label"], label_source))


class FocusLearningTests(unittest.TestCase):
    def test_support_and_held_out_errors_use_independent_episodes(self):
        episodes = [
            _episode(1, UNRELATED, duration=3),
            _episode(2, UNRELATED),
            _episode(3, WORK),
        ]
        model = fit_activity_model(reversed(episodes))
        prediction = classify_activity(model, episodes[2]["decisions"][0])
        self.assertEqual(prediction["status"], "candidate")
        self.assertEqual(prediction["relation"], UNRELATED)
        self.assertEqual(prediction["support"], 2)
        self.assertEqual(prediction["supporting_sessions"], 2)
        self.assertEqual(model["training_sessions"], 2)
        metrics = model["validation"]
        self.assertEqual(metrics["coverage"], 1)
        self.assertEqual(metrics["episodes"], 1)
        self.assertEqual(metrics["by_label"][UNRELATED]["false_positives"], 1)
        self.assertEqual(metrics["by_label"][WORK]["false_negatives"], 1)
        self.assertEqual(model["split"]["train"], {"sessions": 2, "episodes": 2, "decision_windows": 4})
        self.assertEqual(model["split"]["holdout"], {"sessions": 1, "episodes": 1, "decision_windows": 1})
        self.assertEqual(metrics["deterministic_baseline"]["episodes"], metrics["episodes"])
        self.assertEqual(metrics["deterministic_baseline"]["abstained"], 1)
        self.assertEqual(metrics["delta_vs_deterministic_baseline"], {"classified": 1, "coverage": 1, "correct": 0})

    def test_baseline_uses_same_episode_consensus_and_human_labels(self):
        known, partial = _episode(3), _episode(4, duration=2)
        partial["session_id"] = known["session_id"]
        known["decisions"][0]["local_relation"] = WORK
        partial["decisions"][1]["local_relation"] = WORK
        model = fit_activity_model([_episode(1), _episode(2), known, partial])
        learned = model["validation"]
        baseline = learned["deterministic_baseline"]
        self.assertEqual(model["split"]["holdout"], {"sessions": 1, "episodes": 2, "decision_windows": 3})
        self.assertEqual(learned["by_label"][WORK]["support"], 2)
        self.assertEqual(baseline["by_label"][WORK]["support"], 2)
        self.assertEqual(baseline["by_label"][WORK]["true_positives"], 1)
        self.assertEqual(baseline["by_label"][WORK]["false_negatives"], 1)
        self.assertEqual(baseline["coverage"], 0.5)
        self.assertEqual(learned["coverage"], 0)
        self.assertEqual(learned["delta_vs_deterministic_baseline"]["correct"], -1)

    def test_conflicting_labels_and_unseen_tasks_abstain(self):
        episodes = [_episode(1), _episode(2, UNRELATED), _episode(3)]
        model = fit_activity_model(episodes)
        row = episodes[-1]["decisions"][0]
        self.assertEqual(classify_activity(model, row)["reason"], "conflicting_confirmations")
        self.assertEqual(classify_activity(model, {**row, "task_id": "different task"})["status"], "unknown")
        self.assertEqual(model["validation"]["coverage"], 0)
        self.assertEqual(model["validation"]["abstained"], 1)
        self.assertEqual(model["validation"]["by_label"][WORK]["false_negatives"], 1)

    def test_idle_presence_never_supports_learned_distraction(self):
        episodes = [_episode(index, UNRELATED, activity="present_after_inactivity") for index in range(3)]
        model = fit_activity_model(episodes)
        prediction = classify_activity(model, episodes[-1]["decisions"][0])
        self.assertEqual(prediction["reason"], "insufficient_observed_context")
        self.assertEqual(prediction["relation"], UNKNOWN)
        self.assertEqual(model["validation"]["coverage"], 0)

    def test_rejects_unverified_labels_and_reused_windows(self):
        first, second, third = [_episode(index) for index in range(3)]
        with self.assertRaisesRegex(ValueError, "user-confirmed"):
            fit_activity_model([first, second, {**third, "confirmed_by": "ai"}])
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_activity_model([first, second, {**third, "decisions": first["decisions"]}])
        with self.assertRaisesRegex(ValueError, "three independent sessions"):
            fit_activity_model([first, second, {**third, "session_id": first["session_id"]}])

    def test_temporally_interleaved_session_cannot_be_used_as_holdout(self):
        first, second, third = [_episode(index) for index in range(3)]
        later_in_first_session = _episode(4)
        later_in_first_session["session_id"] = first["session_id"]
        with self.assertRaisesRegex(ValueError, "holdout sessions must begin"):
            fit_activity_model([first, second, third, later_in_first_session])

    def test_model_does_not_store_raw_context_and_rejects_stale_evidence(self):
        episodes = [_episode(index) for index in range(3)]
        model = fit_activity_model(episodes)
        persisted = json.dumps(model)
        self.assertNotIn("private", persisted)
        self.assertNotIn("https:", persisted)
        row = episodes[-1]["decisions"][0]
        stale = {**row, "source_health": {"pc": {"status": "stale"}}}
        self.assertEqual(classify_activity(model, stale)["reason"], "insufficient_observed_context")
        self.assertEqual(classify_activity(json.loads(persisted), row)["relation"], WORK)
        self.assertEqual(classify_activity({**model, "patterns": None}, row)["reason"], "invalid_pattern")

    def test_cross_session_learning_cannot_override_conflicting_local_evidence(self):
        episodes = [_episode(index) for index in range(3)]
        for episode in episodes:
            episode["decisions"][0]["local_relation"] = UNRELATED
        model = fit_activity_model(episodes)
        prediction = classify_activity(model, episodes[-1]["decisions"][0])
        self.assertEqual(prediction["reason"], "conflicting_local_evidence")
        self.assertEqual(prediction["relation"], UNKNOWN)

    def test_loopy_training_excludes_inferred_and_unanswered_relevance(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        self.assertEqual(read_confirmed_loopy_episodes(database), [])
        _loopy_schema(database)
        for index in range(3):
            _loopy_row(database, _episode(index), label_source="user")
        _loopy_row(database, _episode(3, UNRELATED), label_source="inferred")
        _loopy_row(database, _episode(4, None), label_source=None)
        unrelated_task = _episode(5)
        unrelated_task["decisions"][0]["task_id"] = "other task"
        _loopy_row(database, unrelated_task, label_source="user")

        episodes = read_confirmed_loopy_episodes(database, task_id="private task name")
        self.assertEqual([episode["label"] for episode in episodes], [WORK, WORK, WORK])
        self.assertNotIn("Private spoken activity description", json.dumps(episodes))
        model = fit_activity_model(episodes)
        self.assertEqual(model["training_sessions"], 2)
        self.assertEqual(model["validation_sessions"], 1)

    def test_loopy_training_rejects_confirmation_bound_to_a_different_window(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        _loopy_schema(database)
        _loopy_row(database, _episode(0), label_source="user")
        database.execute("UPDATE activity_feedback SET decision_end_utc = '2026-12-02T00:00:00Z'")
        with self.assertRaisesRegex(ValueError, "original decision window"):
            read_confirmed_loopy_episodes(database)

    def test_train_activity_cli_can_fit_from_loopy_database_alone(self):
        from scripts.run_focus_learning import main

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            database_path = path / "context_memory.sqlite"
            database = sqlite3.connect(database_path)
            try:
                with database:
                    _loopy_schema(database)
                    for index in range(3):
                        _loopy_row(database, _episode(index), label_source="user")
            finally:
                database.close()
            output = path / "local_candidate.json"
            with patch("builtins.print"):
                main(["train-activity", "--loopy-db", str(database_path), "--output", str(output)])
            model = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(model["validation"]["correct"], 1)
            self.assertNotIn("Private spoken activity description", json.dumps(model))


if __name__ == "__main__":
    unittest.main()
