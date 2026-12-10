"""Saved-run replay tests: synthetic pixels only; no API/camera/model calls."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.verification_recorded_replay import (
    ProvenanceError, ReplayExecutor, load_observations, load_recording,
    map_capture_provenance, replay_packets, score_replay, write_replay, _working_inputs,
)
from data_collection.Camera.verification_comparison import current_effective_predictions
from tests.test_ai_scene_discovery import Frames, scene


def sha(data):
    return hashlib.sha256(data).hexdigest()


def packets(count=6, arrival=3):
    frames = Frames()
    output = []
    source = None
    for number in range(1, count + 1):
        image, meta = frames.get(number)
        if source is None:
            source = meta
        snapshot = {**meta, "objects": [], "events": [], "operational_policy": "local_then_ai"}
        yolo = {"model_name": "synthetic-only", "inference_status": "OK", "raw_detections": []}
        recorded = current_effective_predictions(image, yolo, {**meta, "visual_observation": {"verification": snapshot}})
        output.append({"identity": {key: meta[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")},
            "image": image, "snapshot": snapshot, "recorded_predictions": recorded,
            "arrived_events": scene(source)["events"] if number == arrival else [],
            "camera": {"camera_status": "CONNECTED", "camera_motion_status": "STABLE", "yolo_model_name": "synthetic-only",
                       "yolo_inference_status": "OK", "yolo_detections_json": "[]", "hand_roi_json": "null"},
            "provenance": {"received_monotonic": meta["received_monotonic"], "pixel_source": "native_exact_png",
                           "replay_pixels_sha256": meta["source_frame_sha256"], "capture_id": str(number), "video_frame_index": number-1}})
    return output


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evidence_rows(source):
    return [{"schema_version": "camera_verification_v1", **{key: item["identity"][key] for key in
             ("session_id", "frame_id", "sample_id", "timestamp_utc")}, "event_type": "observation", "status": "OK",
             "evidence_json": json.dumps({**item["snapshot"], "current_predictions": item["recorded_predictions"],
                                          "events": item["arrived_events"]})} for item in source]


class ReplayTests(unittest.TestCase):
    def test_arrival_not_source_timestamp_and_duplicates_do_not_rearrive(self):
        source = packets()
        rows = evidence_rows(source)
        event = deepcopy(source[2]["arrived_events"][0])
        rows.insert(0, {**rows[0], "event_type": "verification_result", "evidence_json": json.dumps(event)})
        last = json.loads(rows[-1]["evidence_json"])
        last["events"] = [event]
        rows[-1]["evidence_json"] = json.dumps(last)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.csv"
            write_csv(path, rows)
            loaded, arrivals = load_observations(path)
        self.assertEqual(len(loaded), 6)
        self.assertEqual(len(arrivals), 1)
        self.assertEqual(arrivals[0]["source_identity"]["frame_id"], 1)
        self.assertEqual(arrivals[0]["arrival_frame_id"], 3)
        self.assertEqual([len(item["arrived_events"]) for item in loaded], [0, 0, 1, 0, 0, 0])

    def test_future_event_and_missing_historical_predictions_fail_closed(self):
        for mode in ("future", "missing"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                source = packets()
                if mode == "future":
                    source[0]["arrived_events"] = scene(source[-1]["identity"])["events"]
                rows = evidence_rows(source)
                if mode == "missing":
                    value = json.loads(rows[0]["evidence_json"])
                    value.pop("current_predictions")
                    rows[0]["evidence_json"] = json.dumps(value)
                path = Path(directory) / "events.csv"
                write_csv(path, rows)
                with self.assertRaises(ProvenanceError):
                    load_observations(path)

    def test_emission_must_follow_explicit_source_index_not_containing_row(self):
        source = packets(3, arrival=99)
        captures = []
        media = []
        for index, item in enumerate(source):
            identity = item["identity"]
            captures.append({**identity, "pixels_sha256": identity["source_frame_sha256"], "capture_id": "capture-"+str(index),
                             "media_source_record_index": index, "received_monotonic": index+1})
            media.append({**identity, "record_index": index, "video_source": "original",
                          "original_pixels_sha256": identity["source_frame_sha256"],
                          "video_input_pixels_sha256": identity["source_frame_sha256"], "video_emissions": []})
        media[1]["video_emissions"] = [{"source_record_index": 0, "first_video_frame_index": 0, "last_video_frame_index": 2}]
        media[2]["video_emissions"] = [{"source_record_index": 1, "first_video_frame_index": 3, "last_video_frame_index": 3}]
        mapped = map_capture_provenance(source, captures, media)
        self.assertEqual([item["video_frame_index"] for item in mapped], [0, 3, None])
        corrupt = deepcopy(media)
        corrupt[1]["original_pixels_sha256"] = "0"*64
        with self.assertRaises(ProvenanceError):
            map_capture_provenance(source, captures, corrupt)
        with self.assertRaises(ProvenanceError):
            map_capture_provenance(source, captures + [captures[0]], media)

    def test_codec_projection_never_rewrites_native_identity_or_old_event(self):
        packet = packets()[2]
        before = deepcopy(packet)
        packet["image"] = np.full_like(packet["image"], 83)
        meta, snapshot, *_ = _working_inputs(packet)
        self.assertNotEqual(meta["source_frame_sha256"], packet["identity"]["source_frame_sha256"])
        self.assertEqual(meta["source_frame_sha256"], sha(packet["image"].tobytes()))
        self.assertEqual(snapshot["events"], before["arrived_events"])
        self.assertEqual(packet["identity"], before["identity"])
        self.assertIsNone(snapshot["scene_annotation"])

    def test_real_registry_only_uses_ai_after_arrival_and_keeps_baseline(self):
        source = packets()
        before = deepcopy([item["recorded_predictions"] for item in source])
        result, stats = replay_packets(source)
        self.assertTrue(all(not row["replay_current_predictions"]["effective_predictions"] for row in result[:3]))
        accepted = [item for row in result[3:] for item in row["replay_current_predictions"]["effective_predictions"]]
        self.assertTrue(any(item.get("class_name") == "speaker" for item in accepted), result[-1]["discovery"])
        self.assertTrue(all(row["recorded_local_predictions"] == [] for row in result))
        self.assertEqual([item["recorded_predictions"] for item in source], before)
        self.assertIn("measured_local_worker_duration", stats["worker_clock_policy"])

    def test_missing_pixels_reset_chain_without_using_neighbour_frame(self):
        source = packets()
        source[1]["image"] = None
        source[1]["provenance"].update(pixel_source="pixels_unavailable", replay_pixels_sha256=None)
        result, stats = replay_packets(source)
        self.assertEqual(result[1]["discovery"]["status"], "PIXELS_UNAVAILABLE")
        self.assertEqual(result[1]["replay_current_predictions"]["replay_fallback"], "recorded_operational_predictions_only")
        self.assertFalse(any(row["discovery"].get("objects") for row in result))
        self.assertGreater(stats["discovery_event_reasons"].get("source_history_missing", 0), 0)

    def test_virtual_worker_does_not_complete_instantly_or_after_shutdown(self):
        worker = ReplayExecutor()
        worker.advance(10.)
        future = worker.submit(lambda: "done")
        self.assertFalse(future.done())
        worker.advance(11.)
        self.assertEqual(future.result(), "done")
        other = worker.submit(lambda: "cancel")
        worker.shutdown(cancel_futures=True)
        self.assertTrue(other.cancelled())

    def test_scoring_only_pairs_separate_human_references_not_ai_labels(self):
        source = packets()
        result, _ = replay_packets(source)
        identity = source[-1]["identity"]
        references = {"schema_version": "independent_object_ground_truth_v1", "sources": [{**identity,
            "source_id": "human-F6", "complete": True, "completeness_reviewer": "human_test",
            "objects": [{"class_name": "speaker", "visibility": "visible", "bbox_xyxy": [70, 75, 130, 125]}]}]}
        score = score_replay(result, references)
        self.assertEqual(score["counterfactual_proxy_replay"]["labelled_observation_count"], 1)
        self.assertEqual(score["counterfactual_proxy_replay"]["unlabelled_observation_count"], 5)
        self.assertEqual(score["historical_recorded"]["metrics"]["local_only"]["false_negative"], 1)
        self.assertEqual(score["counterfactual_proxy_replay"]["metrics"]["hybrid_actual"]["true_positive"], 1)

    def _fixture_recording(self, root):
        source = packets(3, arrival=99)
        evidence = root / "verification/controlled_trials/test/camera_verification_v1_2026-12-08.csv"
        write_csv(evidence, evidence_rows(source))
        rows = []
        for item in source:
            rows.append({**item["identity"], **item["camera"], "frame_width": 320, "frame_height": 240})
        write_csv(root / "camera_observations_v4_2026-12-08.csv", rows)
        capture = root / "capture_video/test"
        media = capture / "media/test"
        media.mkdir(parents=True)
        captures, records = [], []
        writer = cv2.VideoWriter(str(media / "original.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 2., (320, 240))
        if not writer.isOpened():
            self.skipTest("MJPG encoder unavailable in this environment")
        for index, item in enumerate(source):
            identity = item["identity"]
            writer.write(item["image"])
            captures.append({**identity, "capture_id": str(index), "media_source_record_index": index,
                             "received_monotonic": index+1, "pixels_sha256": identity["source_frame_sha256"]})
            records.append({**identity, "record_index": index, "video_source": "original",
                            "original_pixels_sha256": identity["source_frame_sha256"], "video_input_pixels_sha256": identity["source_frame_sha256"],
                            "video_emissions": [{"source_record_index": index, "first_video_frame_index": index, "last_video_frame_index": index}]})
        writer.release()
        (capture / "capture_frames.jsonl").write_text("\n".join(map(json.dumps, captures)), encoding="utf-8")
        (media / "frames.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        (media / "manifest.json").write_text(json.dumps({"video_source": "original", "video_content": "unannotated_sampled_source_frames",
            "video_failed": False, "video_size": [320, 240], "video_path": "original.avi"}), encoding="utf-8")
        preview = root / "camera_test_media/test"
        preview.mkdir(parents=True)
        ok, encoded = cv2.imencode(".png", source[0]["image"])
        self.assertTrue(ok)
        png = encoded.tobytes()
        (preview / "original.png").write_bytes(png)
        (preview / "manifest.json").write_text(json.dumps({"snapshots": [{**source[0]["identity"], "status": "OK",
            "original": {"path": "original.png", "png_sha256": sha(png), "pixels_sha256": source[0]["identity"]["source_frame_sha256"]}}]}), encoding="utf-8")
        return source

    def test_small_file_replay_uses_exact_png_and_labels_lossy_proxy_preserves_all_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "original"
            source = self._fixture_recording(root)
            before = {str(path): sha(path.read_bytes()) for path in root.rglob("*") if path.is_file()}
            loaded, arrivals, _, _ = load_recording(root)
            self.assertEqual(arrivals, [])
            self.assertEqual(loaded[0]["provenance"]["pixel_source"], "native_exact_png")
            self.assertEqual(loaded[1]["provenance"]["pixel_source"], "codec_proxy_mjpg")
            np.testing.assert_array_equal(loaded[0]["image"], source[0]["image"])
            self.assertNotEqual(loaded[1]["provenance"]["replay_pixels_sha256"], source[1]["identity"]["source_frame_sha256"])
            directory, report = write_replay(root, Path(temporary) / "new")
            self.assertEqual(report["status"], "COMPLETE", report)
            self.assertEqual(report["new_api_calls"], 0)
            self.assertTrue(report["input_files_unchanged"])
            with (directory / "replay_frames.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)
            self.assertEqual(before, {str(path): sha(path.read_bytes()) for path in root.rglob("*") if path.is_file()})
            self.assertFalse(any(path.suffix.casefold() in (".png", ".jpg", ".avi") for path in directory.iterdir()))

    def test_incomplete_source_writes_explicit_failure_report_not_invented_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory, report = write_replay(Path(temporary) / "missing", Path(temporary) / "new")
            self.assertEqual(report["status"], "PROVENANCE_OR_REPLAY_FAILED")
            self.assertFalse((directory / "replay_frames.csv").exists())
            self.assertEqual(report["new_model_inferences"], 0)


if __name__ == "__main__":
    unittest.main()
