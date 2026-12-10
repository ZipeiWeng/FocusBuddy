"""Plot independently reviewed candidate counts, not full-image accuracy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from scripts.export_saved_verification_comparison import _comparison_identity, _read_validated


def plot(reference_review, output, comparison_review=None, third_review=None, *,
         comparison_model_label=None, comparison_model_slug=None, third_model_label=None, third_model_slug=None):
    path = local_path(output)
    if path.exists():
        raise FileExistsError("Choose a new chart filename; existing evidence is preserved")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reference = json.loads((local_path(reference_review)/"scene_evaluation.json").read_text(encoding="utf-8"))
    def sample_signature(evaluation):
        return sorted((row["candidate_id"], row["source_id"], row["source_frame_sha256"],
                       row["human_class"], row["predicted_class"])
                      for row in evaluation["rows"] if row["policy"] == "local_only")
    signature = sample_signature(reference)
    rows = [("Local YOLO\n+ Hand ROI", reference["metrics"]["local_only"]),
            ("GPT-5.4\nsource-frame correction", reference["metrics"]["ai_corrected"])]
    if third_review is not None and comparison_review is None:
        raise ValueError("A third model review requires the preceding comparison review")
    if comparison_review is not None:
        label, slug, _ = _comparison_identity(comparison_model_label, comparison_model_slug)
        _, _, validated, _, _ = _read_validated(reference_review, comparison_review,
            comparison_model_label=label, comparison_model_slug=slug)
        other = validated[1]
        if other["metrics"]["ai_corrected"]["reviewed_count"] != rows[0][1]["reviewed_count"]:
            raise ValueError("Comparison denominators must match")
        if sample_signature(other) != signature or any(other.get(key) != reference.get(key)
                for key in ("class_aliases_version", "match_iou", "classification_matching_rule")):
            raise ValueError("Comparison sources, human labels, local baseline and scoring rules must match")
        shown_label = "GPT-6.1 Terra Max" if comparison_model_label is None and comparison_model_slug is None else label
        rows.append((shown_label+"\nsource-frame correction", other["metrics"]["ai_corrected"]))
    if third_review is not None:
        if third_model_label is None and third_model_slug is None:
            third_model_label, third_model_slug = "Sol Max", "sol_max"
        label, slug, _ = _comparison_identity(third_model_label, third_model_slug)
        _, _, validated, _, _ = _read_validated(reference_review, third_review,
            comparison_model_label=label, comparison_model_slug=slug)
        other = validated[1]
        if sample_signature(other) != signature:
            raise ValueError("Third model must use identical source pixels, human labels and local predictions")
        rows.append((label+"\nsource-frame correction", other["metrics"]["ai_corrected"]))
    total = rows[0][1]["reviewed_count"]
    if not total:
        raise ValueError("Human-reviewed samples are required")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(figsize=(max(10,3*len(rows)), 6.6), layout="constrained")
    bottom = [0.]*len(rows)
    for key, label, color in (("correct", "Correct", "#299b73"),
                              ("wrong_class", "Wrong class", "#df715a"),
                              ("unknown_count", "UNKNOWN / no accepted output", "#bbc3cc")):
        values = [100*values[key]/total for _, values in rows]
        bars = axes.bar(range(len(rows)), values, bottom=bottom, color=color, width=.55, label=label)
        for index, bar in enumerate(bars):
            if values[index] >= 6:
                axes.text(bar.get_x()+bar.get_width()/2, bottom[index]+values[index]/2,
                    f"{rows[index][1][key]} ({values[index]:.1f}%)", ha="center", va="center", fontsize=11)
        bottom = [a+b for a, b in zip(bottom, values)]
    axes.set_xticks(range(len(rows)), [name for name, _ in rows])
    axes.set_ylim(0, 106)
    axes.set_ylabel("Share of the same reviewed candidate observations (%)")
    frame_count = len({row[1] for row in signature})
    axes.set_title(f"FocusBuddy: local vs AI correction\n{total} evaluable observations from {frame_count} original frames", pad=16)
    axes.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncols=3, frameon=False, fontsize=10)
    axes.grid(axis="y", alpha=.14)
    axes.set_axisbelow(True)
    excluded = reference["excluded"]["uncertain_human"]
    figure.supxlabel(f"{excluded} uncertain human labels excluded. Correlated observations; not full-image mAP.\n"
                     "AI bars show offline source-frame interpretation, not original live adoption.", fontsize=9)
    figure.savefig(path, dpi=180, facecolor="white")
    plt.close(figure)
    return str(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_review", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--comparison-review", type=Path)
    parser.add_argument("--third-review", type=Path, help="Optional Sol Max review for Local / GPT-5.4 / Terra Max / Sol Max")
    parser.add_argument("--comparison-model-label", default=None)
    parser.add_argument("--comparison-model-slug", default=None)
    parser.add_argument("--third-model-label", default=None)
    parser.add_argument("--third-model-slug", default=None)
    args = parser.parse_args()
    print(plot(args.reference_review, args.output, args.comparison_review, args.third_review,
        comparison_model_label=args.comparison_model_label, comparison_model_slug=args.comparison_model_slug,
        third_model_label=args.third_model_label, third_model_slug=args.third_model_slug))
