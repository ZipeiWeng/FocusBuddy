"""Align explicitly selected Camera study JSONL + PC CSV; no collection/API."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_fusion.sensing_alignment import AlignmentError, analyse_alignment


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-jsonl", required=True, help="Study raw_observations.jsonl, A original full-frame detections")
    parser.add_argument("--pc-csv", required=True, help="Explicit activity_timeline CSV; only source=pc metadata is analysed")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--start-utc", required=True, help="Inclusive timezone-aware ISO timestamp")
    parser.add_argument("--end-utc", required=True, help="Exclusive timezone-aware ISO timestamp")
    parser.add_argument("--data-kind", choices=("unverified", "synthetic", "real-recording"), default="unverified")
    parser.add_argument("--recent-input-seconds", type=float, default=2.)
    parser.add_argument("--max-motion-dt-seconds", type=float, default=3.)
    parser.add_argument("--min-correlation-pairs", type=int, default=20)
    parser.add_argument("--lag-bins", type=int, default=2)
    parser.add_argument("--output-parent", default="data/Camera/comparison_exports")
    args = parser.parse_args(argv)
    try:
        folder, report = analyse_alignment(args.camera_jsonl, args.pc_csv, session_id=args.session_id,
            start_utc=args.start_utc, end_utc=args.end_utc, data_kind=args.data_kind,
            recent_input_seconds=args.recent_input_seconds, max_motion_dt_seconds=args.max_motion_dt_seconds,
            min_correlation_pairs=args.min_correlation_pairs, lag_bins=args.lag_bins, output_parent=args.output_parent)
    except AlignmentError as error:
        parser.exit(2, "Alignment stopped: " + str(error) + "\n")
    print(json.dumps({"directory": str(folder), "bins": report["bin_count"],
        "co_observed_valid_bins": report["co_observed_valid_bins"], "data_kind": args.data_kind,
        "activity_or_attention_inference": False, "new_api_calls": 0}, ensure_ascii=False))
    return folder


if __name__ == "__main__":
    main()
