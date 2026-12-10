"""Run FocusBuddy task relevance over explicit local evidence snapshots."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_decision import RULE_VERSION, FusionConfig, TaskProfile, infer_focus
from data_fusion.focus_evidence import read_camera, read_phone, read_timeline
from data_fusion.focus_review import FusionReviewer, MockReviewProvider
from data_fusion.sensing_alignment import _input, _iso, _sha


class UnavailableMock:
    is_mock = True
    model_version = "focus-offline-unavailable-simulator"

    def __call__(self, payload, timeout_seconds):
        raise ConnectionError("simulated_unavailable")


def _read_snapshots(options, parser):
    if not (options.camera or options.timeline or options.phone):
        parser.error("supply at least one explicit source snapshot")
    if options.camera_observations and (not options.camera or options.camera_format != "verification"):
        parser.error("--camera-observations needs a Camera verification CSV")
    if options.camera_study_records and (not options.camera or options.camera_format != "study"):
        parser.error("--camera-study-records needs --camera-format study with a Camera raw snapshot")
    profile_path, profile_hash = _input(options.profile, 256 * 1024)
    profile = TaskProfile.from_dict(json.loads(profile_path.read_text(encoding="utf-8-sig")))
    inputs = {"profile": (profile_path, profile_hash)}
    evidence = []

    def load(source, paths, reader, *, grouped=False, **kwargs):
        snapshots = []
        for index, value in enumerate(paths):
            path, digest = _input(value, 256 * 1024 * 1024)
            inputs[f"{source}:{index + 1}"] = (path, digest)
            snapshots.append(path)
        if grouped and snapshots:
            evidence.extend(reader(*snapshots, **kwargs))
        else:
            for snapshot in snapshots:
                evidence.extend(reader(snapshot, **kwargs))

    if options.camera:
        supplemental = {}
        if options.camera_study_records:
            supplemental["study_records"] = options.camera_study_records
        elif options.camera_format == "study":
            supplemental["study_records"] = local_path(options.camera).parent.parent.parent / "observations.jsonl"
        if options.camera_observations:
            supplemental["observations"] = options.camera_observations
        elif options.camera_format == "verification":
            verification = local_path(options.camera)
            name = verification.name.replace("camera_verification_v1_", "camera_observations_v4_", 1)
            adjacent = verification.parent.parent / name
            if name.startswith("camera_observations_v4_") and adjacent.is_file():
                supplemental["observations"] = adjacent
        for key, value in supplemental.items():
            inputs[key] = _input(value, 256 * 1024 * 1024)
        load("camera", (options.camera,), read_camera, format=options.camera_format, **supplemental)
    load("timeline", options.timeline, read_timeline)
    load("phone", options.phone, read_phone, grouped=True)
    if any(_sha(path) != digest for path, digest in inputs.values()):
        raise ValueError("input_changed_during_analysis_use_closed_snapshots")
    return profile, evidence, {key: digest for key, (_, digest) in inputs.items()}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("demo", "run", "replay"):
        sub = commands.add_parser(name)
        sub.add_argument("--output-parent", default="data/Fusion/task_relevance")
        sub.add_argument("--ai", choices=("off", "mock", "mock-unavailable"), default="off")
        sub.add_argument("--mock-advice", choices=("unknown", "work_related", "possibly_unrelated"), default="unknown")
        sub.add_argument("--window-seconds", type=int, default=FusionConfig.window_seconds)
        sub.add_argument("--prompt-after-windows", type=int, default=FusionConfig.prompt_after_windows)
        if name == "demo":
            continue
        sub.add_argument("--profile", required=True)
        sub.add_argument("--camera")
        sub.add_argument("--camera-format", choices=("verification", "study", "study_records"), default="verification")
        sub.add_argument("--camera-observations", help="Matching formal camera_observations_v4 CSV")
        sub.add_argument("--camera-study-records", help="Matching study observations.jsonl ledger")
        sub.add_argument("--timeline", action="append", default=[], help="Unified PC/Browser CSV. Repeat across UTC days.")
        sub.add_argument("--phone", action="append", default=[], help="Phone CSV. Repeat for further snapshots.")
        if name == "replay":
            sub.add_argument("--start-utc", required=True)
            sub.add_argument("--end-utc", required=True)
        else:
            sub.add_argument("--lookback-seconds", type=int, default=60, help="One-shot lookback from current UTC time")
    return parser


def main(argv=None):
    parser = _parser()
    options = parser.parse_args(argv)
    reviewer = None
    if options.ai != "off":
        provider = UnavailableMock() if options.ai == "mock-unavailable" else MockReviewProvider(options.mock_advice)
        reviewer = FusionReviewer(provider, mode="mock", max_calls=12)
    try:
        config = FusionConfig(window_seconds=options.window_seconds, prompt_after_windows=options.prompt_after_windows)
        if options.command == "demo":
            from data_fusion.focus_demo import demo_session
            profile, start, end, evidence = demo_session()
            start, end, hashes = _iso(start), _iso(end), {}
        else:
            profile, evidence, hashes = _read_snapshots(options, parser)
            if options.command == "run":
                if not 1 <= options.lookback_seconds <= 3600:
                    raise ValueError("lookback_seconds_out_of_range")
                end_at = datetime.now(timezone.utc)
                start, end = _iso(end_at - timedelta(seconds=options.lookback_seconds)), _iso(end_at)
            else:
                start, end = options.start_utc, options.end_utc
        rows = infer_focus(evidence, profile=profile, start_utc=start, end_utc=end, config=config, reviewer=reviewer)
        folder = local_path(Path(options.output_parent)) / ("focus_" + uuid4().hex[:16])
        folder.mkdir(parents=True, exist_ok=False)
        (folder / ".gitignore").write_text("*\n", encoding="utf-8")
        with (folder / "decisions.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        summary = {
            "mode": options.command, "data_kind": "synthetic" if options.command == "demo" else "local_snapshots",
            "task_id": profile.task_id, "rule_version": RULE_VERSION, "window_config": asdict(config),
            "start_utc": rows[0]["window_start_utc"], "end_utc": rows[-1]["window_end_utc"],
            "input_sha256": hashes, "source_event_counts": dict(Counter(item.source for item in evidence)),
            "windows": len(rows), "relation_windows": dict(Counter(row["relation"] for row in rows)),
            "review_statuses": dict(Counter(row["review"]["status"] for row in rows)),
            "alert_windows": sum(row["alert"] for row in rows),
            "mock_attempts": sum(row["review"].get("request_attempted") is True for row in rows),
            "real_api_requests": 0,
        }
        (folder / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError, csv.Error) as error:
        # File names and parsing details may contain private context. Keep the
        # command-line failure bounded and leave the original files untouched.
        safe_reason = str(error)
        if not safe_reason.isascii() or not safe_reason.replace("_", "").isalnum() or len(safe_reason) > 100:
            safe_reason = type(error).__name__
        parser.exit(2, f"Focus fusion stopped: {safe_reason}\n")
    print(json.dumps({"directory": str(folder), **summary}, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    main()
