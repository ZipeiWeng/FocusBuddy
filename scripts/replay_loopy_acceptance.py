"""Offline focus replay. No arguments runs synthetic data only.

py -B scripts/replay_loopy_acceptance.py --session data/Fusion/live_acceptance/four_sources_20261210_01 data/Fusion/live_acceptance/four_sources_20261210_02
"""
from argparse import ArgumentParser
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_decision import BREAK, UNKNOWN, UNRELATED, WORK, FusionConfig, TaskProfile, infer_focus
from data_fusion.focus_evidence import Evidence, read_camera, read_phone, read_timeline
from data_fusion.loopy_bridge import live_task_defaults
from data_fusion.sensing_alignment import _time
from scripts.run_loopy import _FOCUS_DEMO_CONFIG


def synthetic():
    """Four timestamped streams with no user data, files, or device access."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    profile = TaskProfile.from_dict(dict(task_id="demo", work_browser=[{"domain": "project.example"}],
                                         unrelated_browser=[{"domain": "games.example"}]))
    records, phases = [], []
    examples = (("project", WORK), ("games", UNRELATED), ("other", UNKNOWN), ("project", WORK))
    for i, (domain, expected) in enumerate(examples):
        begin = start + timedelta(seconds=10 * i)
        phases.append((begin, begin + timedelta(seconds=10), expected, int(expected == UNRELATED)))
        for j in range(10):
            stamp = begin + timedelta(seconds=j, milliseconds=100)
            for source, kind, values in (
                ("pc", "pc_sample", dict(process="browser.exe", surface="browser_window", idle_seconds=0)),
                ("browser", "browser_event", dict(process="browser.exe", surface="main_tab",
                                                   domain=domain + ".example", event="page_focused")),
                ("camera", "camera_sample", dict(present=True, interaction="unknown")),
                ("phone", "phone_event", dict(status="closed", event="closed", app="")),
            ):
                records.append(Evidence(f"{source}-{i}-{j}", source, stamp, stamp, kind,
                                        {"status": "ok", **values}))
    return profile, records, phases, FusionConfig(window_seconds=5, prompt_after_windows=2), start, phases[-1][1]


def load_session(directory):
    if str(directory).replace("\\", "/").startswith("//") or "://" in str(directory):
        raise ValueError("local directory required")
    root = local_path(directory)
    score = json.loads((root / "acceptance_score.json").read_text("utf-8-sig"))
    run = score["fusion_run"]
    profile = TaskProfile.from_dict(json.loads((root / "task_profile.json").read_text("utf-8-sig")))
    phases = sorted((_time(p["phase_shown_utc"]), _time(p["phase_ended_utc"]),
                     p["expected_relation"], p["expected_alerts"])
                    for p in score["phase_results"].values() if p["phase_evidence_complete"] is True)
    if not phases or any(a[1] > b[0] for a, b in zip(phases, phases[1:])):
        raise ValueError("missing or overlapping complete phases")
    records = []
    for path in sorted((root / "timeline").glob("activity_timeline_*.csv")):
        records.extend(read_timeline(path))
    phones = sorted((root / "phone").glob("phone_activity_*.csv"))
    if phones:
        records.extend(read_phone(*phones))
    for path in sorted((root / "camera" / "verification").glob("camera_verification_v1_*.csv")):
        records.extend(read_camera(path))  # adapter pairs the sibling observations CSV by date
    if not {"pc", "camera"}.issubset({r.source for r in records}):
        raise ValueError("missing replay sources")
    return (profile, records, phases, FusionConfig(**run["window_config"]),
            _time(run["start_utc"]), _time(run["end_utc"]))


def replay(session):
    profile, records, phases, original, start, end = session
    result = {"source_events": dict(Counter(item.source for item in records))}
    for key, task, config in (("reference_config", profile, original),
                              ("demo_fixed_profile", profile, _FOCUS_DEMO_CONFIG),
                              ("current_demo", live_task_defaults(profile), _FOCUS_DEMO_CONFIG)):
        windows = infer_focus(records, profile=task, start_utc=start.isoformat(), end_utc=end.isoformat(), config=config)
        span = timedelta(seconds=config.window_seconds)
        complete = [(_time(w["window_start_utc"]), _time(w["window_end_utc"]), w) for w in windows]
        scores = []
        for left, right, expected, alerts in phases:
            if (expected not in (WORK, UNRELATED, UNKNOWN, BREAK) or not start <= left < right <= end
                    or type(alerts) is not int or alerts < 0):
                raise ValueError("invalid phase")
            rows = [w for begin, finish, w in complete if left <= begin and finish <= right and finish - begin == span]
            counts = Counter(w["relation"] for w in rows)
            scores.append(dict(expected=expected, matches=counts[expected], windows=len(rows),
                               observed=dict(counts), alerts=sum(w["alert"] for w in rows), expected_alerts=alerts))
        result[key] = dict(window_seconds=config.window_seconds, phases=scores,
                           **{k: sum(p[k] for p in scores) for k in ("matches", "windows", "alerts", "expected_alerts")})
    return result


def main(argv=None):
    parser = ArgumentParser(description="Replay complete scripted phases. No arguments uses a synthetic example.")
    parser.add_argument("--session", nargs="+", metavar="DIRECTORY", help="Local acceptance session directories")
    args = parser.parse_args(argv)
    try:
        summaries = [replay(load_session(path)) for path in args.session] if args.session else [replay(synthetic())]
    except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error):
        parser.exit(2, "Invalid local session or missing data. Check acceptance score, profile and source CSVs.\n")
    print(json.dumps({"input": "recorded" if args.session else "synthetic",
                      "scope": "Complete scripted windows using current code. Historical settings, "
                               "then demo settings with frozen profile, then demo with live task defaults. "
                               "Not attention accuracy or live device delivery.",
                      "sessions": summaries}, indent=2))


if __name__ == "__main__":
    main()
