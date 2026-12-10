"""Learn task-relevance candidates from human-confirmed observation episodes.

This fits a supervised classifier. Whether to ask, stay quiet, or alert is a
separate policy decision. A learned candidate alone cannot authorize an alert.
"""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
from hashlib import sha256
import json

from .focus_decision import BREAK, RULE_VERSION, SOURCES, UNKNOWN, UNRELATED, WORK


MODEL_VERSION = "focus-categorical-v1"
LABELS = (WORK, UNRELATED, BREAK)
ACTIVITIES = (
    "computer_interaction", "browser_reading", "document_reading", "mixed_device_activity",
    "possible_phone_use", "phone_activity", "present_after_inactivity", "away_or_idle",
    "scheduled_break", "unobserved",
)
REASONS = (
    "foreground_browser", "recent_input", "foreground_context", "person_present",
    "person_absent", "idle_pc", "reliable_phone_interaction", "fresh_app_event",
)
HEALTH = ("fresh", "stale", "missing", "unavailable")


def decision_features(row):
    """Use only known categorical evidence from a local fusion decision."""
    activity = row.get("activity")
    relation = row.get("local_relation")
    confidence = row.get("confidence")
    health = row.get("source_health", {})
    reasons = {
        (item.get("source"), item.get("reason"))
        for item in row.get("evidence", ())
        if item.get("source") in SOURCES and item.get("reason") in REASONS
    }
    return {
        "activity": activity if activity in ACTIVITIES else "unknown",
        "local_relation": relation if relation in LABELS else UNKNOWN,
        "confidence": confidence if confidence in ("high", "moderate") else "uncertain",
        "source_health": {
            source: health[source]["status"]
            if health.get(source, {}).get("status") in HEALTH else "missing"
            for source in SOURCES
        },
        "observations": sorted(
            f"{source}:{reason}" for source, reason in reasons
            if health.get(source, {}).get("status") == "fresh"
        ),
    }


def _signature(features):
    return json.dumps(features, sort_keys=True, separators=(",", ":"))


def _identity(task_id):
    return sha256(task_id.encode("utf-8")).hexdigest()


def _utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("decision timestamps must have a UTC offset")
    return stamp


def _has_diagnostic_evidence(features):
    activity = features["activity"]
    evidence = features["observations"]
    if activity == "computer_interaction":
        return "pc:recent_input" in evidence
    if activity in ("browser_reading", "document_reading"):
        return "camera:person_present" in evidence and features["local_relation"] == WORK
    if activity == "possible_phone_use":
        return "camera:reliable_phone_interaction" in evidence and "phone:fresh_app_event" in evidence
    if activity == "away_or_idle":
        return "camera:person_absent" in evidence and "pc:idle_pc" in evidence
    return activity == "scheduled_break"


def classify_activity(model, row):
    """Return an evidence candidate or abstain, without a probability estimate."""
    unknown = {"status": "unknown", "relation": UNKNOWN, "support": 0, "supporting_sessions": 0}
    task_id = row.get("task_id")
    if (
        not isinstance(model, dict)
        or model.get("model_version") != MODEL_VERSION
        or row.get("rule_version") != model.get("rule_version")
        or not isinstance(task_id, str)
        or model.get("task_fingerprint") != _identity(task_id)
    ):
        return {**unknown, "reason": "incompatible_model"}
    features = decision_features(row)
    if not _has_diagnostic_evidence(features):
        return {**unknown, "reason": "insufficient_observed_context"}
    patterns = model.get("patterns")
    support = patterns.get(_signature(features), {}) if isinstance(patterns, dict) else None
    if not isinstance(support, dict):
        return {**unknown, "reason": "invalid_pattern"}
    if len(support) != 1:
        reason = "conflicting_confirmations" if support else "unseen_pattern"
        return {**unknown, "reason": reason}
    label, counts = next(iter(support.items()))
    sessions = counts.get("sessions") if isinstance(counts, dict) else None
    episodes = counts.get("episodes") if isinstance(counts, dict) else None
    if label not in LABELS or type(sessions) is not int or type(episodes) is not int or not 1 <= sessions <= episodes:
        return {**unknown, "reason": "invalid_pattern"}
    if sessions < 2:
        return {**unknown, "reason": "insufficient_independent_sessions"}
    local = features["local_relation"]
    if local in LABELS and local != label:
        return {**unknown, "reason": "conflicting_local_evidence"}
    return {
        "status": "candidate",
        "relation": label,
        "support": episodes,
        "supporting_sessions": sessions,
        "reason": "consistent_human_confirmations",
    }


def _validated_episodes(episodes):
    groups = defaultdict(list)
    seen_ids = set()
    intervals = []
    tasks = set()
    for episode in episodes:
        session_id, episode_id = episode.get("session_id"), episode.get("episode_id")
        if not all(isinstance(value, str) and value.strip() for value in (session_id, episode_id)):
            raise ValueError("session_id and episode_id are required")
        if (session_id, episode_id) in seen_ids:
            raise ValueError("duplicate episode in the same session")
        seen_ids.add((session_id, episode_id))
        if episode.get("confirmed_by") != "user" or episode.get("label") not in LABELS:
            raise ValueError("each episode needs an explicit user-confirmed label")
        rows = episode.get("decisions")
        if not isinstance(rows, list) or not rows:
            raise ValueError("each episode needs at least one actual fusion decision")
        for row in rows:
            task_id = row.get("task_id")
            if not isinstance(task_id, str) or not task_id.strip() or row.get("rule_version") != RULE_VERSION:
                raise ValueError("each decision needs a task_id and the current fusion rule version")
            tasks.add(task_id)
            try:
                start = _utc(row["window_start_utc"])
                end = _utc(row["window_end_utc"])
            except (KeyError, AttributeError, ValueError) as exc:
                raise ValueError("each decision needs valid UTC window timestamps") from exc
            if start >= end:
                raise ValueError("decision window must have positive duration")
            intervals.append((start, end))
        groups[session_id].append(episode)
    if len(tasks) != 1 or len(groups) < 3:
        raise ValueError("training needs one task and at least three independent sessions")
    intervals.sort()
    if any(previous[1] > current[0] for previous, current in zip(intervals, intervals[1:])):
        raise ValueError("observation windows overlap; reused capture intervals are not independent")
    return groups, next(iter(tasks))


def _evaluate(episodes, relation_for):
    predictions = []
    for episode in episodes:
        relations = {relation_for(row) for row in episode["decisions"]}
        consensus = next(iter(relations)) if len(relations) == 1 else UNKNOWN
        predictions.append((episode["label"], consensus))
    classified = sum(pred != UNKNOWN for _, pred in predictions)
    return {
        "unit": "held_out_episode",
        "episodes": len(predictions),
        "classified": classified,
        "abstained": len(predictions) - classified,
        "coverage": classified / len(predictions),
        "correct": sum(truth == pred for truth, pred in predictions),
        "by_label": {
            label: {
                "support": sum(truth == label for truth, _ in predictions),
                "true_positives": sum(truth == label and pred == label for truth, pred in predictions),
                "false_positives": sum(truth != label and pred == label for truth, pred in predictions),
                "false_negatives": sum(truth == label and pred != label for truth, pred in predictions),
            }
            for label in LABELS
        },
    }


def _split_stats(sessions, episodes):
    return {
        "sessions": len(sessions),
        "episodes": len(episodes),
        "decision_windows": sum(len(episode["decisions"]) for episode in episodes),
    }


def _local_baseline(row):
    relation = row.get("local_relation")
    return relation if relation in LABELS else UNKNOWN


def read_confirmed_loopy_episodes(database, *, task_id=None):
    """Read spoken confirmations in the same format as manually labeled episodes."""
    if not database.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'activity_feedback'").fetchone():
        return []
    rows = database.execute(
        "SELECT session_id, decision_end_utc, decision_json, label FROM activity_feedback "
        "WHERE label_source = 'user' AND label IN (?, ?, ?) ORDER BY decision_end_utc, session_id", LABELS)
    episodes = []
    for session_id, window_end, serialized, label in rows:
        decision = json.loads(serialized)
        if not isinstance(decision, dict) or decision.get("window_end_utc") != window_end:
            raise ValueError("Loopy confirmation does not match its original decision window")
        if task_id is None or decision.get("task_id") == task_id:
            episodes.append({"session_id": session_id, "episode_id": window_end, "confirmed_by": "user",
                             "label": label, "decisions": [decision]})
    return episodes


def fit_activity_model(episodes):
    """Fit categorical patterns and evaluate against sessions unseen at fit time."""
    groups, task_id = _validated_episodes(episodes)
    ordered_sessions = sorted(
        groups,
        key=lambda session: max(
            _utc(row["window_end_utc"])
            for episode in groups[session] for row in episode["decisions"]
        ),
    )
    holdout_count = max(1, len(ordered_sessions) // 5)
    train, holdout = ordered_sessions[:-holdout_count], ordered_sessions[-holdout_count:]
    train_episodes = [episode for session in train for episode in groups[session]]
    holdout_episodes = [episode for session in holdout for episode in groups[session]]
    last_training_end = max(
        _utc(row["window_end_utc"]) for episode in train_episodes for row in episode["decisions"]
    )
    first_holdout_start = min(
        _utc(row["window_start_utc"]) for episode in holdout_episodes for row in episode["decisions"]
    )
    if last_training_end > first_holdout_start:
        raise ValueError("holdout sessions must begin after the training sessions end")
    episodes_by_pattern = defaultdict(Counter)
    sessions_by_pattern = defaultdict(set)
    for session in train:
        for episode in groups[session]:
            label = episode["label"]
            patterns = {_signature(decision_features(row)) for row in episode["decisions"]}
            for pattern in patterns:
                episodes_by_pattern[pattern][label] += 1
                sessions_by_pattern[(pattern, label)].add(session)
    model = {
        "model_version": MODEL_VERSION,
        "rule_version": RULE_VERSION,
        "task_fingerprint": _identity(task_id),
        "patterns": {
            pattern: {
                label: {"episodes": count, "sessions": len(sessions_by_pattern[(pattern, label)])}
                for label, count in counts.items()
            }
            for pattern, counts in episodes_by_pattern.items()
        },
        "training_sessions": len(train),
        "validation_sessions": len(holdout),
        "split": {
            "grouping": "session",
            "holdout_selection": "latest_sessions_by_recorded_end",
            "train": _split_stats(train, train_episodes),
            "holdout": _split_stats(holdout, holdout_episodes),
        },
    }
    validation = _evaluate(holdout_episodes, lambda row: classify_activity(model, row)["relation"])
    baseline = _evaluate(holdout_episodes, _local_baseline)
    model["validation"] = {
        **validation,
        "deterministic_baseline": baseline,
        "delta_vs_deterministic_baseline": {
            key: validation[key] - baseline[key] for key in ("classified", "coverage", "correct")
        },
    }
    return model
