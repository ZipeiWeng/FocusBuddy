"""Export two local scientific figures from audited aggregate/time metadata.

No camera pixels, private labels, application names, devices or API are used.
Historical candidate review and real engineering timings remain distinct tasks.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path

DEFAULT_RUN = "data/Camera/cameraActivityDataCollection/ai_value_engineering_checks/studies/ai_value_bcecae7b91f04071/captures/run_655ba311409d"


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def stamp(value):
    at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if at.tzinfo is None or at.utcoffset() is None:
        raise ValueError("Timezone-aware source timestamps required")
    return at.astimezone(timezone.utc)


def number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Finite nonnegative audited measurement required")
    return float(value)


def percentile(values, fraction):
    values = sorted(values)
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_metadata(historical_path, run):
    text = historical_path.read_text(encoding="utf-8")
    patterns = {"Local": r"本地原始分类正确(\d+)个（[^）]+）、误分类(\d+)个、UNKNOWN(\d+)个",
        "Offline AI-corrected": r"源帧离线AI纠正正确(\d+)个（[^）]+）、误分类(\d+)个、UNKNOWN(\d+)个"}
    historical = []
    for arm, expression in patterns.items():
        match = re.search(expression, text)
        if not match:
            raise ValueError("Historical aggregate paragraph not recognised; do not invent labels")
        correct, wrong, unknown = map(int, match.groups())
        total = correct + wrong + unknown
        if total != 93:
            raise ValueError("This figure explicitly concerns the historical 93-candidate review")
        historical.append({"arm": arm, "correct": correct, "wrong": wrong, "unknown": unknown,
            "total_evaluable_candidates": total, "correct_share": correct / total,
            "conditional_precision": correct / (correct + wrong), "denominator_scope": "historical_candidate_selected_not_current_class_presence"})
    audit = json.loads((run / "engineering_audit.json").read_text(encoding="utf-8"))
    raw = []
    origin = None
    with (run / "raw_observations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            at = stamp(value["timestamp_utc"])
            if origin is None:
                origin = at
            observation = value["observation"]
            raw.append({"observation_index": len(raw) + 1, "timestamp_utc": at.isoformat(),
                "seconds_from_first_camera_receive": (at - origin).total_seconds(),
                "shared_processing_ms": number(observation["shared_processing_ms"]),
                "phase": "cold_first_observation" if not raw else "steady_observations",
                "camera_status": value.get("camera_status"),
                "yolo_A_status": observation["full_frame"]["A"]["inference_status"],
                "pose_status": observation["common_pose"].get("status", observation["common_pose"].get("pose_status")),
                "hand_roi_A_status": observation["hand_roi"]["A"].get("status")})
    if (len(raw) != 17 or any(row["yolo_A_status"] != "OK" or row["pose_status"] != "NO_POSE"
            or row["hand_roi_A_status"] != "FULL_FRAME_FALLBACK" for row in raw)):
        raise ValueError("Engineering data no longer match the 17-NO_POSE fallback-only scope")
    steady = [row["shared_processing_ms"] for row in raw[1:]]
    expected = audit["steady_shared_processing_ms"]
    if not (expected["samples"] == len(steady) and math.isclose(statistics.median(steady), expected["median"], abs_tol=1e-6)
            and math.isclose(percentile(steady, .95), expected["p95"], abs_tol=1e-6)):
        raise ValueError("Processing summary differs from engineering audit")
    resources = []
    with (run / "runtime_resources.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            value = json.loads(line)
            at = stamp(value["timestamp_utc"])
            cpu = number(value["cpu_percent"]) if value.get("cpu_complete") and value.get("cpu_percent") is not None else None
            rss = number(value["rss_bytes"]) / (1024 ** 2) if value.get("rss_complete") and value.get("rss_bytes") is not None else None
            resources.append({"snapshot_index": len(resources) + 1, "timestamp_utc": at.isoformat(),
                "seconds_from_first_camera_receive": (at - origin).total_seconds(),
                "cpu_percent_one_logical_core_basis": cpu, "cpu_status": "MEASURED" if cpu is not None else "UNAVAILABLE_OR_WARMUP",
                "summed_tree_rss_MiB": rss, "rss_status": "MEASURED" if rss is not None else "UNAVAILABLE"})
    cpus = [row["cpu_percent_one_logical_core_basis"] for row in resources if row["cpu_percent_one_logical_core_basis"] is not None]
    memory = [row["summed_tree_rss_MiB"] for row in resources if row["summed_tree_rss_MiB"] is not None]
    if not (len(resources) == audit["resource_samples"] and
            math.isclose(statistics.median(cpus), audit["cpu_percent_single_core_basis"]["median"], abs_tol=1e-6)
            and math.isclose(max(memory), audit["rss_tree_MiB_shared_pages_may_double_count"]["peak"], abs_tol=1e-6)):
        raise ValueError("Resource aggregates differ from engineering audit")
    return historical, raw, resources, audit


def figures(folder, historical, raw, resources, audit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
        "axes.labelsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
        "legend.fontsize": 10, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False})
    blue, orange, grey = "#0072B2", "#D55E00", "#A3AAB2"
    fig = plt.figure(figsize=(8.4, 5.8))
    grid = fig.add_gridspec(2, 1, height_ratios=[2.1, 1], hspace=1.12,
                          left=.22, right=.98, top=.73, bottom=.24)
    ax = fig.add_subplot(grid[0])
    for index, row in enumerate(historical):
        left = 0
        for field, colour in (("correct", blue), ("wrong", orange), ("unknown", grey)):
            count = row[field]
            ax.barh(index, count, left=left, height=.52, color=colour, edgecolor="white", linewidth=.8,
                    label=field.capitalize() if index == 0 else None)
            ax.text(left + count / 2, index, str(count), ha="center", va="center", color="white" if field != "unknown" else "#17242C", fontweight="bold")
            left += count
    ax.set_yticks([0, 1], ["Local", "Offline AI-corrected"])
    ax.invert_yaxis()
    ax.set_xlim(0, 93)
    ax.set_xlabel("Evaluable historical candidates (n = 93 in each arm)")
    ax.set_title("(a) More correct answers, but also more wrong answers", loc="left", pad=12)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(.60, .87))
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    precision = fig.add_subplot(grid[1])
    values = [row["conditional_precision"] for row in historical]
    precision.plot(values, [0, 0], color="#55616A", linewidth=2, zorder=1)
    for index, (value, row) in enumerate(zip(values, historical)):
        precision.scatter(value, 0, s=90, color=[blue, orange][index], zorder=2)
        label = "Local" if index == 0 else "Offline AI"
        precision.annotate(f"{label}: {value:.2%}\n{row['correct']} / {row['correct'] + row['wrong']} answered",
            (value, 0), xytext=((24 if index == 0 else -25), 14), textcoords="offset points",
            ha="left" if index == 0 else "right", va="bottom", fontsize=10)
    precision.set_xlim(.55, .9)
    precision.set_ylim(-.15, .38)
    precision.set_yticks([])
    precision.xaxis.set_major_formatter(PercentFormatter(1))
    precision.set_xlabel("Conditional precision: correct / (correct + wrong); UNKNOWN excluded")
    precision.set_title("(b) Conditional precision decreases: 74.58% -> 68.83%", loc="left", pad=10)
    precision.spines["left"].set_visible(False)
    fig.suptitle("Historical 93-candidate review\nNot current class-presence scoring", fontsize=13, fontweight="bold", y=.985)
    fig.text(.5, .025, "Candidate-selected repeated observations; jointly missed objects may be absent.\n"
        "Offline source-frame correction, not live accuracy or cross-environment acceptance.", ha="center", va="bottom", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(folder / ("historical_93_candidate_review." + extension), dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig = plt.figure(figsize=(8.6, 8.6))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.25, 1, 1], width_ratios=[1, 4], hspace=.85,
                          wspace=.5, left=.12, right=.98, top=.87, bottom=.15)
    cold, steady = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    value = raw[0]["shared_processing_ms"]
    cold.bar([0], [value], color=grey, width=.45)
    cold.set_xlim(-.5, .5)
    cold.set_xticks([0], ["First observation"])
    cold.set_ylim(0, value * 1.25)
    cold.set_ylabel("Processing (ms)")
    cold.set_title("(a) Cold start", loc="left")
    cold.text(0, value * 1.04, f"{value:,.1f}", ha="center", va="bottom", fontsize=10)
    steady.plot([row["seconds_from_first_camera_receive"] for row in raw[1:]], [row["shared_processing_ms"] for row in raw[1:]],
        marker="o", markersize=4, color=blue, linewidth=1.3)
    summary = audit["steady_shared_processing_ms"]
    steady.axhline(summary["median"], color="#233A48", linestyle="--", linewidth=1, label=f"Median {summary['median']:.2f} ms")
    steady.axhline(summary["p95"], color=orange, linestyle=":", linewidth=1.2, label=f"P95 {summary['p95']:.2f} ms")
    steady.set_ylim(500, 825)
    steady.set_title("(b) After cold first observation (n = 16)", loc="left")
    steady.set_ylabel("Processing (ms)")
    steady_handles, steady_labels = steady.get_legend_handles_labels()
    fig.legend(steady_handles, steady_labels, frameon=False, loc="upper center",
               bbox_to_anchor=(.67, .625), ncol=2, fontsize=10)
    steady.grid(alpha=.2)
    cpu, memory = fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, :])
    times = [row["seconds_from_first_camera_receive"] for row in resources]
    cpus = [row["cpu_percent_one_logical_core_basis"] if row["cpu_percent_one_logical_core_basis"] is not None else float("nan") for row in resources]
    rss = [row["summed_tree_rss_MiB"] if row["summed_tree_rss_MiB"] is not None else float("nan") for row in resources]
    cpu.plot(times, cpus, color=orange, marker="o", markersize=3, linewidth=1.3)
    cpu.axhline(audit["cpu_percent_single_core_basis"]["median"], color="#233A48", linestyle="--", linewidth=1,
        label=f"Median {audit['cpu_percent_single_core_basis']['median']:.1f}% (~7.9 cores)")
    cpu.set_ylim(0, 950)
    cpu.set_ylabel("Python tree CPU (%)")
    cpu.set_title("(c) CPU: one logical core = 100%; first snapshot warmup, not zero", loc="left")
    cpu.legend(frameon=False, loc="lower right")
    cpu.grid(alpha=.2)
    memory.plot(times, rss, color=blue, marker="o", markersize=3, linewidth=1.3)
    peak = audit["rss_tree_MiB_shared_pages_may_double_count"]["peak"]
    memory.axhline(peak, color="#233A48", linestyle="--", linewidth=1, label=f"Peak {peak:.2f} MiB")
    memory.set_ylim(0, 900)
    memory.set_ylabel("Summed tree RSS (MiB)")
    memory.set_title("(d) RSS: shared memory pages may be counted more than once", loc="left")
    memory.legend(frameon=False, loc="lower right")
    memory.grid(alpha=.2)
    for axis in (steady, cpu, memory):
        axis.set_xlabel("Host UTC offset from first camera receive (s)")
    fig.suptitle("Real short engineering run\nNO_POSE / full-frame fallback only", fontsize=13, fontweight="bold", y=.985)
    fig.text(.5, .025, "17 YOLO OK; 17 NO_POSE; no active hand ROI; no verified participant actions.\n"
        "Processing duration is not recognition latency; host timestamps are not hardware synchronisation.", ha="center", va="bottom", fontsize=10)
    for extension in ("png", "pdf"):
        fig.savefig(folder / ("engineering_fallback_timing_resources." + extension), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-doc", default="docs/camera_comparison_experiment.md")
    parser.add_argument("--engineering-run", default=DEFAULT_RUN)
    parser.add_argument("--output-parent", default="data/Camera/comparison_exports")
    args = parser.parse_args(argv)
    historical_path, run = local_path(args.historical_doc), local_path(args.engineering_run)
    inputs = [historical_path, run / "engineering_audit.json", run / "raw_observations.jsonl", run / "runtime_resources.jsonl"]
    hashes = [(path, sha(path)) for path in inputs]
    historical, raw, resources, audit = load_metadata(historical_path, run)
    folder = local_path(args.output_parent) / ("coursework_figures_" + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(prefix="focusbuddy_matplotlib_") as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        figures(folder, historical, raw, resources, audit)
    if any(sha(path) != digest for path, digest in hashes):
        raise ValueError("Source changed during plotting; do not use these outputs")
    write_csv(folder / "historical_candidate_aggregates.csv", historical)
    write_csv(folder / "engineering_processing.csv", raw)
    write_csv(folder / "engineering_resources.csv", resources)
    source_rows = [{"path": path.relative_to(local_path(ROOT)).as_posix(), "sha256": digest} for path, digest in hashes]
    write_csv(folder / "input_sha256.csv", source_rows)
    manifest = {"status": "EVIDENCE_FIGURES_NOT_ACCURACY_ACCEPTANCE", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "historical_scope": "93 selected evaluable candidates, offline AI source-frame correction, not current class presence",
        "historical_aggregates": historical, "engineering_scope": "real short run; all 17 NO_POSE, no active hand ROI or participant-action verification",
        "cold_first_processing_ms": raw[0]["shared_processing_ms"], "engineering_audit": audit,
        "inputs": source_rows, "input_sha256_unchanged": True,
        "images_read": 0, "api_calls": 0, "device_calls": 0, "training_started": False,
        "visual_review": "PENDING_INDIVIDUAL_FIGURE_INSPECTION",
        "figures": [{"file": path.name, "sha256": sha(path)} for path in sorted(folder.iterdir()) if path.suffix in {".png", ".pdf"}]}
    (folder / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (folder / "captions.md").write_text("# Report-ready figure captions\n\n"
        "**Figure A. Historical candidate review.** Local and offline AI-corrected outcomes for the same 93 evaluable candidates. "
        "Correct counts rise from 44 to 53, while wrong counts rise from 15 to 24 and UNKNOWN falls from 34 to 16. "
        "Conditional precision falls from 74.58% to 68.83%. This selected, repeated candidate review is not whole-frame class-presence scoring, live accuracy, or independent generalisation.\n\n"
        "**Figure B. Real short engineering integration.** The first 5,185.08 ms observation is shown separately from 16 subsequent processing observations "
        "(median 681.86 ms; P95 743.31 ms). CPU uses one logical core = 100% (median 789.6%, about 7.9 cores); the first CPU snapshot is warmup, not zero. "
        "Peak summed RSS is 790.63 MiB and may double-count shared pages. All 17 poses were NO_POSE and used full-frame fallback; these are not two-hand-ROI or participant-action performance results. "
        "Host receipt time does not establish hardware synchronisation. Original MediaPipe warnings and shell-status caveat remain in engineering_audit.json.\n", encoding="utf-8")
    print(json.dumps({"directory": str(folder), "figures": [x["file"] for x in manifest["figures"]],
        "visual_review": manifest["visual_review"], "api_calls": 0, "images_read": 0}, ensure_ascii=False))
    return folder


if __name__ == "__main__":
    main()
