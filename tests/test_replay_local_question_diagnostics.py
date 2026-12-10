"""Metadata-only diagnostic replay never needs camera pixels or a device."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.replay_local_question_diagnostics import load_metadata, main, replay, replay_recorded_targets, sha256, write_results


def row(number):
    meta = {"session_id": "test-session", "frame_id": number, "sample_id": f"sample-{number}",
        "timestamp_utc": (datetime(2026, 12, 9, tzinfo=timezone.utc) + timedelta(seconds=number)).isoformat(),
        "source_frame_sha256": f"{number:064x}", "received_monotonic": float(number),
        "frame_width": 320, "frame_height": 240, "camera_status": "CONNECTED"}
    source = {key: meta[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
    return {**meta, "observation": {"common_pose": {"status": "NO_POSE", "landmarks": [], "pose_count": 0},
        "common_motion": {"camera_motion_status": "STABLE"},
        "full_frame": {"B": {"inference_status": "OK", "model_name": "test-model", "raw_detections": []}},
        "hand_roi": {"B": {**source, "status": "FULL_FRAME_FALLBACK", "rois": [], "hand_status": {}}}},
        "verification": {"B": {**source, "backend": "local", "objects": [], "events": [],
            "question_targets": [], "question_interaction": {"decisions": []}}}}


class ReplayMetadataDiagnosticsTests(unittest.TestCase):
    def test_rejects_media_paths_before_opening_any_file(self):
        with patch("builtins.open") as opened:
            for suffix in (".png", ".jpg", ".mp4", ".wav"):
                with self.assertRaises(ValueError):
                    load_metadata(Path("private") / ("frame" + suffix))
            opened.assert_not_called()

    def test_missing_frame_identity_is_not_silently_reconstructed(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "raw_observations.jsonl"
            broken = row(1)
            del broken["source_frame_sha256"]
            path.write_text(json.dumps(broken) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "identity"):
                load_metadata(path)

    def test_metadata_end_to_end_has_new_outputs_and_unchanged_input(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "captures" / "test-run" / "raw_observations.jsonl"
            source.parent.mkdir(parents=True)
            source.write_text("\n".join(json.dumps(row(number)) for number in (1, 2)) + "\n", encoding="utf-8")
            before = source.read_bytes()
            rows = load_metadata(source)
            original = deepcopy(rows)
            directory, result = write_results(source, rows, output_root=root / "diagnostics", sweep_waits=(1., 5.))
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(rows, original)
            self.assertEqual(result["input_sha256"], sha256(source))
            self.assertEqual(result["frames"], 2)
            self.assertEqual(result["pose_status_counts"], {"NO_POSE": 2})
            self.assertEqual(result["counterfactual"]["eligible"], 0)
            for key in ("cloud_api_calls", "audio_playback", "microphone_recording", "media_files_read"):
                self.assertEqual(result[key], 0)
            self.assertFalse(result["training_started"])
            self.assertEqual({path.name for path in directory.iterdir()}, {"summary.json", "frames.csv", "report_zh.md"})
            other, _ = write_results(source, rows, output_root=root / "diagnostics", sweep_waits=(1.,))
            self.assertNotEqual(directory, other)

    def test_replay_keeps_recorded_actual_results_separate(self):
        fixture = row(1)
        fixture["verification"]["B"]["question_targets"] = [{"candidate_class": "old-candidate"}]
        fixture["verification"]["B"]["question_interaction"]["decisions"] = [{"eligible": True, "reason": "recorded-example"}]
        result, _ = replay([fixture])
        self.assertEqual(result["recorded"]["targets"], 1)
        self.assertEqual(result["recorded"]["eligible"], 1)
        self.assertEqual(result["counterfactual"]["targets"], 0)
        self.assertEqual(result["counterfactual"]["eligible"], 0)

    def test_saved_targets_can_replay_both_arms_without_creating_new_candidates(self):
        from tests.test_voice_interaction_gate import visible_cluster_fixture

        rows = []
        for number in (1, 2):
            meta, pose, roi, targets = visible_cluster_fixture(number)
            targets[0]["candidate_class"] = "camera"
            rows.append({**meta, "observation": {"common_pose": pose, "common_motion": {},
                "hand_roi": {arm: deepcopy(roi) for arm in ("B", "C")}},
                "verification": {arm: {"question_targets": deepcopy(targets),
                    "question_interaction": {"decisions": [{"eligible": False, "reason": "original"}]}}
                                 for arm in ("B", "C")}})
        before = deepcopy(rows)
        result = replay_recorded_targets(rows)
        for arm in ("B", "C"):
            self.assertEqual(result[arm]["recorded_reasons"], {"original": 2})
            self.assertEqual(result[arm]["previous_geometry_eligible"], 0)
            self.assertEqual(result[arm]["current_geometry_eligible"], 1)
            self.assertEqual(result[arm]["eligible_candidates"][0]["frame_id"], 2)
        self.assertEqual(rows, before)

    def test_coarse_hand_switch_compares_same_metadata_without_adopting_identity(self):
        from tests.test_voice_interaction_gate import fixture
        rows = []
        box = [122., 156., 137., 168.]
        for number in (1, 2, 3):
            meta, pose, hand, _ = fixture(number, box=box)
            for identifier, x, y in ((17, 125., 158.), (19, 128., 160.), (21, 132., 157.)):
                pose["landmarks"].append({"landmark_id": identifier, "pose_index": 0,
                    "x": x/320, "y": y/240, "analysis_x": x/320, "analysis_y": y/240,
                    "reliable": True, "reliability_status": "RELIABLE", "reliability_reasons": [],
                    "visibility": .9, "presence": .9, "score_qualified": True})
            source = {key: meta[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
            verification = {**source, "backend": "local", "events": [], "objects": [{
                "scope": "object", "session_id": meta["session_id"], "track_id": "track", "generation": "generation",
                "bbox_xyxy": box, "object_identity": {"status": "unknown", "source": "local"},
                "decision": {"action": "pending", "factors": {"local_detection_confidence": .5,
                    "raw_local_class": "bottle", "current_image_quality": {"status": "OK", "score": .9}}}}]}
            rows.append({**meta, "observation": {"common_pose": pose, "hand_roi": {"B": hand},
                "common_motion": {"camera_motion_status": "STABLE"}, "full_frame": {"B": {
                    "inference_status": "OK", "model_name": "test-model", "raw_detections": [{
                        "class_name": "bottle", "confidence": .5, "bbox_xyxy": box}]}}},
                "verification": {"B": verification}})
        before = deepcopy(rows)
        old, _ = replay(rows, wait_seconds=0., use_coarse_hand_points=False)
        new, _ = replay(rows, wait_seconds=0., use_coarse_hand_points=True)
        self.assertEqual(old["counterfactual"]["targets"], new["counterfactual"]["targets"])
        self.assertEqual(old["counterfactual"]["eligible"], 0)
        self.assertEqual(new["counterfactual"]["eligible"], 1)
        self.assertEqual(new["eligible_sources"][0]["reason"], "repeated_coarse_hand_landmark_projection")
        self.assertTrue(new["eligible_sources"][0]["not_proof_of_holding"])
        self.assertEqual(rows, before)

    def test_cli_can_explicitly_replay_legacy_wrist_geometry(self):
        with patch("scripts.replay_local_question_diagnostics.load_metadata", return_value=[row(1)]), \
             patch("scripts.replay_local_question_diagnostics.write_results", return_value=(
                 Path("diagnostic-output"), {"recorded": {}, "counterfactual": {}})) as write, patch("builtins.print"):
            self.assertEqual(main(["raw_observations.jsonl", "--no-coarse-hand-points"]), 0)
        self.assertFalse(write.call_args.kwargs["use_coarse_hand_points"])


if __name__ == "__main__":
    unittest.main()
