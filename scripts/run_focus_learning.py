"""Record explicit feedback for completed focus windows and fit local candidates."""

from argparse import ArgumentParser
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_learning import LABELS, fit_activity_model, read_confirmed_loopy_episodes
from data_fusion.focus_policy_learning import evaluate_policy_learning
from data_fusion.focus_test_scoring import score_test_cues


def _read_rows(run):
    if not (run / "run.json").is_file():
        raise ValueError("use a completed live session folder")
    with (run / "decisions.jsonl").open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_new(path, value):
    content = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def _policy_action(session_id, decision):
    action = "quiet"
    if decision.get("sound_status") == "played":
        action = "alert"
    elif decision.get("context_review_requested"):
        action = "ask"
    return {"event": "policy_action", "session_id": session_id, "decision_id": decision["window_end_utc"],
            "timestamp_utc": decision["delivery_utc"], "context": decision["relation"], "action": action}


def _feedback(args, rows):
    first = args.from_window if args.from_window is not None else args.window
    if not 1 <= first <= args.window <= len(rows):
        raise ValueError("window numbers must be in the order shown by list")
    if not (args.label or args.usefulness):
        raise ValueError("supply an explicit activity label or action feedback")
    session_id = args.run.resolve().name
    selected = rows[first - 1:args.window]
    if any(row["task_id"] != selected[-1]["task_id"] for row in selected):
        raise ValueError("select windows from one task")
    episode_id = uuid4().hex
    feedback = {"episode": None, "policy_events": []}
    if args.label:
        feedback["episode"] = {"session_id": session_id, "episode_id": episode_id,
                               "confirmed_by": "user", "label": args.label, "decisions": selected}
    if args.usefulness:
        action = _policy_action(session_id, selected[-1])
        feedback["policy_events"] = [
            {"session_id": session_id, "decision_id": action["decision_id"], "event": "policy_feedback",
             "timestamp_utc": datetime.now(timezone.utc).isoformat(),
             "feedback": args.usefulness},
        ]
    return episode_id, feedback


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("list")
    show.add_argument("--run", required=True, type=Path)
    record = commands.add_parser("feedback")
    record.add_argument("--run", required=True, type=Path)
    record.add_argument("--window", required=True, type=int, help="1-based final window number")
    record.add_argument("--from-window", type=int, help="First window of a single confirmed activity")
    record.add_argument("--label", choices=LABELS)
    record.add_argument("--usefulness", choices=("helpful", "unhelpful"))
    record.add_argument("--feedback-dir", required=True, type=Path)
    train = commands.add_parser("train-activity")
    train.add_argument("--feedback-dir", type=Path, help="Folder containing manually labeled episodes")
    train.add_argument("--loopy-db", type=Path, help="Local Loopy context_memory.sqlite with spoken confirmations")
    train.add_argument("--task-id", help="Select an existing task when the input contains more than one")
    train.add_argument("--output", required=True, type=Path)
    score = commands.add_parser("score-alerts")
    policy = commands.add_parser("evaluate-policy")
    policy.add_argument("--run", required=True, type=Path, action="append", help="Complete live session; repeat for each session")
    for command in (policy, score):
        command.add_argument("--feedback-dir", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            for number, row in enumerate(_read_rows(local_path(args.run)), 1):
                print(f"{number:3} {row['window_end_utc']} {row['activity']} {row['relation']} "
                      f"{row.get('sound_status', 'not_requested')}")
            return
        feedback_dir = local_path(args.feedback_dir) if args.feedback_dir else None
        if args.command == "feedback":
            episode_id, feedback = _feedback(args, _read_rows(local_path(args.run)))
            feedback_dir.mkdir(parents=True, exist_ok=True)
            marker = feedback_dir / ".gitignore"
            if not marker.exists():
                marker.write_text("*\n", encoding="utf-8")
            saved = feedback_dir / f"feedback_{episode_id}.json"
            _write_new(saved, feedback)
        else:
            feedback = ([json.loads(path.read_text(encoding="utf-8"))
                         for path in sorted(feedback_dir.glob("feedback_*.json"))] if feedback_dir else [])
            if args.command == "train-activity":
                if not (feedback_dir or args.loopy_db):
                    raise ValueError("supply --feedback-dir, --loopy-db, or both")
                episodes = [row["episode"] for row in feedback if row["episode"]]
                if args.task_id:
                    episodes = [episode for episode in episodes
                                if all(row["task_id"] == args.task_id for row in episode["decisions"])]
                if args.loopy_db:
                    db_path = local_path(args.loopy_db)
                    if not db_path.is_file():
                        raise ValueError("Loopy feedback database does not exist")
                    with closing(sqlite3.connect(db_path)) as database:
                        database.execute("PRAGMA query_only = ON")
                        episodes.extend(read_confirmed_loopy_episodes(database, task_id=args.task_id))
                result = fit_activity_model(episodes)
            elif args.command == "score-alerts":
                result = score_test_cues([row["episode"] for row in feedback if row["episode"]])
            else:
                runs = [local_path(path) for path in args.run]
                sessions = {run.name for run in runs}
                if len(sessions) != len(runs):
                    raise ValueError("policy evaluation requires distinct session folders")
                actions = [_policy_action(run.name, row) for run in runs for row in _read_rows(run)]
                votes = [event for row in feedback for event in row["policy_events"] if event["session_id"] in sessions]
                result = evaluate_policy_learning(actions + votes)
            saved = local_path(args.output)
            _write_new(saved, result)
    except (ValueError, OSError, KeyError, sqlite3.Error) as exc:
        parser.exit(2, f"Focus learning stopped: {exc}\n")
    print(saved)


if __name__ == "__main__":
    main()
