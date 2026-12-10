"""Local-only Terra/Sol packaging and four-way charts on synthetic evidence."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera.verification_scene_review import (
    apply_labels, export_review, reuse_review_targets, score_review)
from scripts.export_saved_verification_comparison import export_comparison, _comparison_identity
from scripts.plot_camera_comparison import plot
from tests.test_verification_scene_review import make_trial


def fixture_reviews(root):
    root = Path(root)
    original = root / "original"; original.mkdir()
    make_trial(original)
    reference = Path(export_review(original)["directory"])
    apply_labels(reference, {"A1": "laptop", "A2": "phone", "A3": "bottle"})
    score_review(reference)
    models = []
    for family in ("terra", "sol"):
        trial = root / family; trial.mkdir()
        _, record = make_trial(trial)
        record["event"]["scene_annotation"]["result"]["model"] = "gpt-6.1-terra" if family == "terra" else "gpt-6.2-sol"
        if family == "sol":
            record["event"]["scene_annotation"]["observed_objects"][1].update(
                object_class="cell phone", candidate_class="cell phone", uncertainty=.1, visibility="visible")
        (trial / "manifest.json").write_text(json.dumps({"records": [record]}))
        models.append(Path(reuse_review_targets(reference, trial)["directory"]))
    return reference, *models


def hashes(directories):
    return {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in directories for path in directory.glob("*.json")}


class ComparisonExportTests(unittest.TestCase):
    def test_default_terra_filenames_and_scope_are_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            reference, terra, sol = fixture_reviews(root)
            before = hashes((reference, terra, sol))
            result = export_comparison(reference, terra, Path(root)/"exports", seconds_per_source=.2, fps=5.)
            output = Path(result["directory"])
            manifest = json.loads(Path(result["manifest"]).read_text())
            self.assertTrue(output.name.startswith("terra_max_"))
            self.assertTrue((output / "terra_max_comparison").is_dir())
            self.assertTrue((output / "local_vs_terra_source_A.png").exists())
            self.assertEqual(Path(result["slideshow"]).name, "local_vs_terra_source_stills_NOT_LIVE.avi")
            self.assertEqual(manifest["comparison_model_label"], "Terra Max")
            self.assertEqual(manifest["comparison_model_family"], "terra")
            self.assertEqual(manifest["slideshow"]["encoded_frames"], 1)
            self.assertFalse(manifest["slideshow"]["live_video"])
            self.assertFalse(manifest["network_or_api_used"])
            self.assertEqual(hashes((reference, terra, sol)), before)

    def test_sol_requires_explicit_role_and_exports_sol_labels_without_terra_mislabel(self):
        with tempfile.TemporaryDirectory() as root:
            reference, terra, sol = fixture_reviews(root)
            parent = Path(root)/"exports"
            self.assertRaises(ValueError, export_comparison, reference, sol, parent)
            self.assertFalse(parent.exists())
            result = export_comparison(reference, sol, parent, seconds_per_source=.2, fps=5.,
                comparison_model_label="Sol Max", comparison_model_slug="sol_max")
            output = Path(result["directory"])
            self.assertTrue(output.name.startswith("sol_max_"))
            self.assertTrue((output / "sol_max_comparison").is_dir())
            self.assertTrue((output / "local_vs_sol_source_A.png").exists())
            self.assertFalse(list(output.glob("local_vs_terra*")))
            self.assertEqual(Path(result["slideshow"]).name, "local_vs_sol_source_stills_NOT_LIVE.avi")
            manifest = json.loads(Path(result["manifest"]).read_text())
            self.assertEqual(manifest["comparison_model_label"], "Sol Max")
            self.assertEqual(manifest["comparison_model_family"], "sol")
            self.assertEqual(manifest["metrics"][-1]["assessable_targets"], 3)
            self.assertEqual(manifest["metrics"][-1]["correct"], 3)
            self.assertIn("Sol Max", (output / "README.txt").read_text())
            with Path(result["metrics_csv"]).open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows[-1]["scheme"].startswith("Sol Max"))
            self.assertEqual(_comparison_identity("Sol Max", None), ("Sol Max", "sol_max", "sol"))
            self.assertRaises(ValueError, _comparison_identity, "Sol Max", "terra_max")
            self.assertRaises(ValueError, _comparison_identity, "Sol Max", "../sol")

    def test_four_way_plot_uses_same_sources_and_denominator(self):
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib.figure import Figure
        with tempfile.TemporaryDirectory() as root:
            reference, terra, sol = fixture_reviews(root)
            before = hashes((reference, terra, sol))
            captured = {}
            savefig = Figure.savefig
            def capture(figure, *args, **kwargs):
                axes = figure.axes[0]
                captured["labels"] = [label.get_text() for label in axes.get_xticklabels()]
                captured["bars"] = len(axes.patches)
                captured["title"] = axes.get_title()
                return savefig(figure, *args, **kwargs)
            path = Path(root)/"four_models.png"
            with patch.object(Figure, "savefig", capture):
                result = plot(reference, path, terra, sol)
            self.assertTrue(Path(result).samefile(path))
            self.assertEqual(len(captured["labels"]), 4)
            self.assertIn("Local YOLO", captured["labels"][0])
            self.assertIn("GPT-5.4", captured["labels"][1])
            self.assertIn("Terra Max", captured["labels"][2])
            self.assertIn("Sol Max", captured["labels"][3])
            self.assertEqual(captured["bars"], 12)
            self.assertIn("3 evaluable observations from 1 original frames", captured["title"])
            self.assertTrue(path.is_file())
            self.assertEqual(hashes((reference, terra, sol)), before)
            self.assertRaises(FileExistsError, plot, reference, path, terra, sol)

    def test_four_way_plot_rejects_mismatched_sol_human_labels_or_source_set(self):
        with tempfile.TemporaryDirectory() as root:
            reference, terra, sol = fixture_reviews(root)
            output = Path(root)/"bad.png"
            evaluation = sol / "scene_evaluation.json"
            initial = evaluation.read_bytes()
            wrong = json.loads(initial); wrong["comparison_source_ids"] = ["H"]
            evaluation.write_text(json.dumps(wrong))
            self.assertRaises(ValueError, plot, reference, output, terra, sol)
            self.assertFalse(output.exists())
            evaluation.write_bytes(initial)
            with (sol / "human_labels.json").open("ab") as stream: stream.write(b"\n")
            self.assertRaises(ValueError, plot, reference, output, terra, sol)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
