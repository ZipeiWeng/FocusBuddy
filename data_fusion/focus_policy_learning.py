"""Fit and audit an offline intervention policy using explicit user feedback."""

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta


POLICY_CONTEXTS = ("work_related", "possibly_unrelated", "break_or_away", "insufficient_evidence")
POLICY_ACTIONS = ("quiet", "ask", "alert")
EXPLICIT_FEEDBACK = ("helpful", "unhelpful")
REPORT_VERSION = "focus-policy-reward-v1"


@dataclass(frozen=True)
class _Action:
    timestamp: datetime
    context: str
    action: str


@dataclass(frozen=True)
class _Feedback:
    timestamp: datetime
    value: str | None


def _utc(value):
    if not isinstance(value, str):
        raise ValueError("policy records require a valid timestamp_utc")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("policy records require a valid timestamp_utc") from exc
    if stamp.utcoffset() != timedelta(0):
        raise ValueError("policy timestamps must include a UTC offset")
    return stamp


def _validated_events(records):
    actions = {}
    feedback = defaultdict(list)
    for record in records:
        if not isinstance(record, Mapping):
            raise ValueError("policy events must be objects")
        key = record.get("session_id"), record.get("decision_id")
        if not all(isinstance(value, str) and value == value.strip() and 0 < len(value) <= 128 for value in key):
            raise ValueError("policy events require session_id and decision_id")
        stamp = _utc(record.get("timestamp_utc"))
        event = record.get("event")
        if event == "policy_action":
            context, action = record.get("context"), record.get("action")
            if context not in POLICY_CONTEXTS or action not in POLICY_ACTIONS:
                raise ValueError("unsupported policy context or action")
            candidate = _Action(stamp, context, action)
            if actions.setdefault(key, candidate) != candidate:
                raise ValueError("conflicting policy actions for a session and decision")
        elif event == "policy_feedback":
            value = record.get("feedback")
            if "feedback" not in record or value not in (*EXPLICIT_FEEDBACK, "neutral", "silence", None):
                raise ValueError("unsupported policy feedback")
            feedback[key].append(_Feedback(stamp, value))
        else:
            raise ValueError("unsupported policy event")

    explicit_feedback = {}
    for key, votes in feedback.items():
        action = actions.get(key)
        if action is None or any(vote.timestamp < action.timestamp for vote in votes):
            raise ValueError("policy feedback must follow the action in the same session")
        explicit = [vote for vote in votes if vote.value in EXPLICIT_FEEDBACK]
        if len({vote.value for vote in explicit}) > 1:
            raise ValueError("conflicting explicit feedback for a session and decision")
        if explicit:
            explicit_feedback[key] = min(explicit, key=lambda vote: vote.timestamp)
    return actions, explicit_feedback


@dataclass
class _Counts:
    decisions: int = 0
    helpful: int = 0
    unhelpful: int = 0

    def add(self, vote):
        self.decisions += 1
        self.helpful += vote is not None and vote.value == "helpful"
        self.unhelpful += vote is not None and vote.value == "unhelpful"

    def report(self):
        explicit = self.helpful + self.unhelpful
        return {
            "decisions": self.decisions,
            "explicit_feedback": explicit,
            "helpful": self.helpful,
            "unhelpful": self.unhelpful,
            "reward_mean": _ratio(self.helpful - self.unhelpful, explicit),
            "feedback_coverage": _ratio(explicit, self.decisions),
        }


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _observed(actions, feedback):
    counts = _Counts()
    cells = defaultdict(lambda: defaultdict(_Counts))
    for key, action in actions.items():
        vote = feedback.get(key)
        counts.add(vote)
        cells[action.context][action.action].add(vote)
    return {
        "sessions": len({key[0] for key in actions}),
        "decisions": counts.decisions,
        "observed": counts.report(),
        "by_context": {
            context: {action: cell.report() for action, cell in actions_by_context.items()}
            for context, actions_by_context in cells.items()
        },
    }


def _recommendations(training, min_feedback):
    recommendations = {}
    for context, actions in training["by_context"].items():
        supported = [action for action in POLICY_ACTIONS
                     if actions.get(action, {}).get("explicit_feedback", 0) >= min_feedback]
        if supported:
            best = max(supported, key=lambda action: actions[action]["reward_mean"])
            recommendations[context] = {"action": best, **actions[best]}
    return recommendations


def evaluate_policy_learning(records, *, train_fraction=0.7, min_feedback=2):
    """Train on earlier sessions and report held-out reward for observed action matches.

    An explicit helpful vote is +1 and an explicit unhelpful vote is -1.
    Missing, neutral and silent feedback contribute to coverage only. A tie
    favours the less interruptive action. No recommendation is made for a
    context with insufficient feedback. The returned report is for offline use.
    """
    if (isinstance(train_fraction, bool) or not isinstance(train_fraction, (float, int))
            or not 0 < train_fraction < 1):
        raise ValueError("train_fraction must be between zero and one")
    if type(min_feedback) is not int or min_feedback < 1:
        raise ValueError("min_feedback must be a positive integer")

    actions, feedback = _validated_events(records)
    session_starts = {}
    for (session, _), action in actions.items():
        session_starts[session] = min(session_starts.get(session, action.timestamp), action.timestamp)
    sessions = sorted(session_starts, key=lambda session: (session_starts[session], session))
    status = "evaluated" if len(sessions) >= 2 else "insufficient_sessions"
    held_out_sessions = set()
    cutoff = None
    if len(sessions) >= 2:
        split = max(1, min(len(sessions) - 1, int(len(sessions) * train_fraction)))
        held_out_sessions = set(sessions[split:])
        cutoff = session_starts[sessions[split]]

    train_actions = {key: action for key, action in actions.items()
                     if key[0] not in held_out_sessions and (cutoff is None or action.timestamp < cutoff)}
    train_feedback = {key: vote for key, vote in feedback.items()
                      if key in train_actions and (cutoff is None or vote.timestamp < cutoff)}
    training = _observed(train_actions, train_feedback)
    recommendations = _recommendations(training, min_feedback) if cutoff is not None else {}

    held_out_actions = {key: action for key, action in actions.items() if key[0] in held_out_sessions}
    held_out = _observed(held_out_actions, feedback)
    eligible = 0
    matched = _Counts()
    for key, action in held_out_actions.items():
        choice = recommendations.get(action.context)
        if choice is None:
            continue
        eligible += 1
        if choice["action"] == action.action:
            matched.add(feedback.get(key))
    matched_report = matched.report()
    total = held_out["decisions"]
    held_out.update({
        "recommended_decisions": eligible,
        "matched": matched_report,
        "recommendation_coverage": _ratio(eligible, total),
        "action_match_coverage": _ratio(matched.decisions, total),
        "scored_coverage": _ratio(matched_report["explicit_feedback"], total),
    })
    return {
        "report_version": REPORT_VERSION,
        "status": status,
        "min_feedback": min_feedback,
        "train_fraction": train_fraction,
        "held_out_start_utc": cutoff.isoformat() if cutoff is not None else None,
        "excluded_overlapping_training_decisions": len(actions) - len(train_actions) - total,
        "excluded_late_training_feedback": sum(key in train_actions for key in feedback) - len(train_feedback),
        "training": training,
        "held_out": held_out,
        "recommendations": recommendations,
    }
