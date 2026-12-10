"""Score the captured real-user acceptance against independent browser markers."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path


PHASES = {
    "work": ("work_related", 0),
    "brief": ("possibly_unrelated", 0),
    "reset": ("work_related", 0),
    "sustained": ("possibly_unrelated", 1),
    "unknown": ("insufficient_evidence", 0),
    "recover": ("work_related", 0),
}
SOURCES = ("camera", "pc", "browser", "phone")


def utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("expected a timezone in every timestamp")
    return stamp


def read_jsonl(path):
    data = path.read_bytes()
    rows = {"sha256": hashlib.sha256(data).hexdigest(),
            "rows": [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]}
    return rows


def source_counts(windows):
    state_counts = {source: Counter() for source in SOURCES}
    fresh_ids = {source: set() for source in SOURCES}
    fully_fresh = 0
    for row in windows:
        health = row["source_health"]
        for source in SOURCES:
            status = health.get(source, {}).get("status", "missing")
            state_counts[source][status] += 1
            evidence_id = health.get(source, {}).get("evidence_id")
            if status == "fresh" and evidence_id:
                fresh_ids[source].add(evidence_id)
        fully_fresh += all(health.get(source, {}).get("status") == "fresh" for source in SOURCES)
    return {"windows_all_four_fresh": fully_fresh,
            "source_health_windows": {k: dict(v) for k, v in state_counts.items()},
            "distinct_fresh_evidence_ids": {k: len(v) for k, v in fresh_ids.items()}}


def score(actions, decisions, window_seconds, phase_names=tuple(PHASES)):
    if not phase_names or len(set(phase_names)) != len(phase_names) or any(name not in PHASES for name in phase_names):
        raise ValueError("expected unique known phase names")
    starts = {}
    ends = {}
    clicks = {name: [] for name in phase_names}
    activities = {name: [] for name in phase_names}
    for event in actions:
        name = event.get("phase")
        if name not in activities:
            continue
        stamp = utc(event["timestamp_utc"])
        if event["event"] == "phase_shown":
            starts.setdefault(name, stamp)
        elif event["event"] == "phase_ended_in_preview":
            ends.setdefault(name, stamp)
        elif event["event"] == "participant_clicked":
            clicks[name].append(stamp)
        elif event["event"] == "participant_activity" and event.get("activity") in ("input", "scroll", "open_item"):
            activities[name].append((stamp, event["activity"]))

    assigned = set()
    eligible_windows = []
    phase_results = {}
    for name in phase_names:
        expected, expected_alerts = PHASES[name]
        start, end = starts.get(name), ends.get(name)
        bounded = start is not None and end is not None and start < end
        if bounded:
            eligible = [row for row in decisions if start <= utc(row["window_start_utc"])
                        and utc(row["window_end_utc"]) <= end
                        and (utc(row["window_end_utc"]) - utc(row["window_start_utc"])).total_seconds() == window_seconds]
        else:
            eligible = []
        eligible_windows.extend(eligible)
        assigned.update(row["window_start_utc"] for row in eligible)
        observed_alerts = [row["window_end_utc"] for row in eligible if row["alert"] is True]
        count_matches = sum(row["relation"] == expected for row in eligible)
        clicked_window_count = sum(any(utc(row["window_start_utc"]) <= click < utc(row["window_end_utc"])
                                       for click in clicks[name]) for row in eligible)
        activity_times = [stamp for stamp, _ in activities[name]]
        active_window_count = sum(any(utc(row["window_start_utc"]) <= activity < utc(row["window_end_utc"])
                                      for activity in (*clicks[name], *activity_times)) for row in eligible)
        delayed_references = sum(utc(item["available_utc"]) >= utc(row["window_end_utc"])
                                 for row in eligible for item in row["evidence"])
        result = {"phase_shown_utc": start.isoformat() if start else None,
                  "phase_ended_utc": end.isoformat() if end else None,
                  "participant_click_count": len(clicks[name]),
                  "participant_click_utc": [stamp.isoformat() for stamp in clicks[name]],
                  "participant_activity_count": len(activities[name]),
                  "participant_activity_kind_counts": dict(Counter(kind for _, kind in activities[name])),
                  "participant_activity_utc": [{"timestamp_utc": stamp.isoformat(), "kind": kind}
                                               for stamp, kind in activities[name]],
                  "phase_evidence_complete": bounded and bool(clicks[name] or activities[name]) and bool(eligible),
                  "complete_windows": len(eligible), "windows_with_participant_click": clicked_window_count,
                  "windows_with_participant_activity": active_window_count,
                  "expected_relation": expected, "relation_matches": count_matches,
                  "observed_relation_counts": dict(Counter(row["relation"] for row in eligible)),
                  "expected_alerts": expected_alerts, "observed_alerts": len(observed_alerts),
                  "alert_window_ends_utc": observed_alerts, "references_available_at_or_after_cutoff": delayed_references,
                  **source_counts(eligible)}
        if observed_alerts:
            result["first_alert_seconds_after_phase_shown"] = round((utc(observed_alerts[0]) - start).total_seconds(), 3)
        result["status"] = ("INCOMPLETE" if not result["phase_evidence_complete"] else
                            "PASS" if count_matches == len(eligible) and len(observed_alerts) == expected_alerts
                            and not delayed_references else "FAIL")
        phase_results[name] = result

    unassigned = [row for row in decisions if row["window_start_utc"] not in assigned]
    return {"scoring_scope": "whole windows within actual acknowledged browser phases",
            "window_seconds": window_seconds, "phase_results": phase_results,
            "windows_in_scored_phases": len(eligible_windows), "unscored_transition_or_partial_windows": len(unassigned),
            "unscored_transition_alerts_utc": [row["window_end_utc"] for row in unassigned if row["alert"] is True],
            "all_fusion_windows": source_counts(decisions), "scored_windows_only": source_counts(eligible_windows),
            "reference_limit": "Scripted task contexts and independent user interaction markers. No measure of attention.",
            "decision_delivery_limit": "Post-capture replay; alert times are decision-window ends, not live notification times."}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--fusion-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    actions = read_jsonl(options.run_dir / "participant_actions.jsonl")
    decisions = read_jsonl(options.fusion_dir / "decisions.jsonl")
    fusion = json.loads((options.fusion_dir / "run.json").read_text(encoding="utf-8"))
    schedule_path = options.run_dir / "participant_schedule.json"
    schedule_bytes = schedule_path.read_bytes()
    phase_names = tuple(phase["phase"] for phase in json.loads(schedule_bytes)["phase_schedule"])
    result = score(actions["rows"], decisions["rows"], fusion["window_config"]["window_seconds"], phase_names)
    result["hashes"] = {"participant_actions": actions["sha256"], "fusion_decisions": decisions["sha256"]}
    result["hashes"]["participant_schedule"] = hashlib.sha256(schedule_bytes).hexdigest()
    result["fusion_run"] = fusion
    output = options.output or options.run_dir / "acceptance_score.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    brief = {name: {key: item[key] for key in ("status", "complete_windows", "relation_matches",
              "observed_alerts", "participant_click_count", "participant_activity_count")}
             for name, item in result["phase_results"].items()}
    print(json.dumps({"artifact": str(output), "phases": brief,
                      "all_fusion_windows": result["all_fusion_windows"],
                      "scored_fusion_windows": result["scored_windows_only"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
