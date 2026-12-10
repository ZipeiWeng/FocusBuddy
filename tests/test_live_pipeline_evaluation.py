"""Synthetic full-timeline evaluation: no device, image model or API access."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from data_collection.Camera.evaluate_live_pipeline import (
    EVIDENCE_FIELDS, OPERATIONAL_CONTRACT, VERSION, evaluate_manifest,
    manifest_from_evidence_csv, write_evaluation,
)


BOX = [10, 20, 40, 60]
OTHER_BOX = [90, 20, 120, 60]


def prediction(name, *, source="local", box=None, state="not_reviewed", **kwargs):
    return {"class_name": name, "bbox_xyxy": BOX if box is None else box,
        "source": source, "accepted": name is not None, "provisional": source == "local",
        "verification_state": state, **kwargs}


def observation(frame, local=None, effective=None, **kwargs):
    local = [] if local is None else local
    return {"contract": OPERATIONAL_CONTRACT, "session_id": "session", "frame_id": frame,
        "sample_id": "sample-" + str(frame), "timestamp_utc": f"2026-12-08T12:00:{frame:02d}Z",
        "source_frame_sha256": f"{frame:064x}", "local_predictions": deepcopy(local),
        "raw_local_predictions": deepcopy(local),
        "effective_predictions": deepcopy(local if effective is None else effective),
        "deduplication": {"rule": "same_geometry_for_both_policies"}, **kwargs}


def reference(obs, objects=None, complete=True, **kwargs):
    return {k: deepcopy(obs[k]) for k in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")} | {
        "source": "human", "annotation_id": "annotation-" + str(obs["frame_id"]),
        "reviewer": "test-human", "frame_complete": complete,
        "objects": [{"class_name": "cell phone", "bbox_xyxy": BOX, "visibility": "visible"}]
            if objects is None else deepcopy(objects), **kwargs}


def manifest(observations):
    return {"schema_version": VERSION, "observations": observations}


def write_csv(path, observations, *, event_rows=(), mutate=None, fieldnames=EVIDENCE_FIELDS):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for obs in observations:
            row = {"schema_version": "camera_verification_v1", "session_id": obs["session_id"],
                "frame_id": obs["frame_id"], "sample_id": obs["sample_id"],
                "timestamp_utc": obs["timestamp_utc"].replace("Z", "+00:00"),
                "event_type": "observation", "status": "ok",
                "evidence_json": json.dumps({"current_predictions": obs, "source_frame_sha256": obs["source_frame_sha256"]})}
            if mutate:
                mutate(row)
            writer.writerow(row)
        for row in event_rows:
            writer.writerow(row)


class FullTimelineEvaluationTests(unittest.TestCase):
    def test_pending_wrong_then_ai_arrival_cache_and_replacement_are_all_scored(self):
        frames = [
            observation(1, [prediction("remote", state="pending")], api_stats={"in_flight": 1}),
            observation(2, [prediction("remote")], [prediction("phone", source="ai", state="accepted", source_frame_id=1)]),
            observation(3, [prediction("remote")], [prediction("phone", source="ai_cache", state="accepted", source_frame_id=1)]),
            observation(4, [prediction("bottle")]),
        ]
        refs = [reference(obs) for obs in frames]
        refs[-1]["objects"][0]["class_name"] = "water bottle"
        result = evaluate_manifest(manifest(frames), refs)
        self.assertEqual(result["observation_count"], 4)
        self.assertEqual(result["metrics"]["local_only"]["true_positive"], 1)
        self.assertEqual(result["metrics"]["hybrid_actual"]["true_positive"], 3)
        self.assertEqual(result["metrics"]["hybrid_actual"]["false_positive"], 1)
        self.assertEqual(result["metrics"]["hybrid_actual"]["false_negative"], 1)
        first = result["frame_rows"][0]["policies"]["hybrid_actual"]
        self.assertEqual(first["predictions"][0]["canonical_class"], "remote control")
        self.assertEqual(first["metrics"]["true_positive"], 0)
        self.assertEqual(result["frame_condition_counts"]["pending"], 1)
        self.assertEqual(result["frame_condition_counts"]["cache_reuse"], 1)
        self.assertEqual(result["prediction_source_counts"]["hybrid_actual"], {"local": 2, "ai": 1, "cache": 1})
        self.assertIsNone(result["first_correct_response_time_seconds"])

    def test_no_predictions_is_miss_and_wrong_class_is_fp_plus_fn(self):
        frames = [observation(1), observation(2, [prediction("bottle")])]
        result = evaluate_manifest(manifest(frames), [reference(o) for o in frames])
        metric = result["metrics"]["local_only"]
        self.assertEqual((metric["true_positive"], metric["false_positive"], metric["false_negative"]), (0, 1, 2))
        self.assertEqual(metric["wrong_class_matches"], 1)

    def test_sparse_references_do_not_become_full_video_accuracy(self):
        frames = [observation(i, [prediction("phone")]) for i in range(1, 5)]
        result = evaluate_manifest(manifest(frames), [reference(frames[1])])
        self.assertEqual(result["labelled_observation_count"], 1)
        self.assertEqual(result["unlabelled_observation_count"], 3)
        self.assertEqual(result["paired_label_coverage"], .25)
        self.assertFalse(result["all_recorded_observations_have_human_references"])
        self.assertIsNone(result["frame_rows"][0]["policies"]["hybrid_actual"]["metrics"])
        self.assertEqual(result["metrics"]["hybrid_actual"]["labelled_frames"], 1)
        self.assertIsNone(result["duration_weighted_metrics"])

    def test_no_human_labels_keep_metrics_null_and_all_failure_states_visible(self):
        frames = [observation(1, [prediction("remote", state="pending")]),
            observation(2, [prediction("remote", state="ambiguous")]),
            observation(3, api_state="network_error"),
            observation(4, api_state="budget_blocked")]
        result = evaluate_manifest(manifest(frames))
        for policy in result["metrics"].values():
            self.assertIsNone(policy["true_positive"])
            self.assertIsNone(policy["precision"])
        self.assertEqual(result["frame_condition_counts"]["ai_unknown"], 1)
        self.assertEqual(result["frame_condition_counts"]["api_error"], 1)
        self.assertEqual(result["frame_condition_counts"]["budget_blocked"], 1)
        self.assertEqual(result["operational_output_frame_counts"]["hybrid_actual"]["frames_without_known_output"], 2)

    def test_extra_predictions_only_fp_for_complete_labels(self):
        frames = [observation(i, [prediction("phone"), prediction("bowl", box=OTHER_BOX)]) for i in (1, 2)]
        refs = [reference(frames[0], complete=False), reference(frames[1], complete=True)]
        result = evaluate_manifest(manifest(frames), refs)
        first, second = [row["policies"]["local_only"]["metrics"] for row in result["frame_rows"]]
        self.assertEqual(first["false_positive"], 0)
        self.assertEqual(first["unassessed_extra_predictions_partial_frame"], 1)
        self.assertEqual(second["false_positive"], 1)

    def test_uncertain_region_is_not_negative_ground_truth(self):
        obs = observation(1, [prediction("phone"), prediction("bottle", box=OTHER_BOX)])
        objects = reference(obs)["objects"] + [{"class_name": None, "bbox_xyxy": OTHER_BOX, "visibility": "uncertain"}]
        metric = evaluate_manifest(manifest([obs]), [reference(obs, objects)])["metrics"]["local_only"]
        self.assertEqual(metric["false_positive"], 0)
        self.assertEqual(metric["predictions_ignored_by_uncertain_regions"], 1)

    def test_one_to_one_matching_and_taxonomy(self):
        obs = observation(1, [prediction("laptop"), prediction("tablet", box=OTHER_BOX)])
        objects = [{"class_name": "television", "bbox_xyxy": BOX, "visibility": "visible"},
            {"class_name": "monitor", "bbox_xyxy": BOX, "visibility": "visible"},
            {"class_name": "phone", "bbox_xyxy": OTHER_BOX, "visibility": "visible"}]
        metric = evaluate_manifest(manifest([obs]), [reference(obs, objects)])["metrics"]["local_only"]
        self.assertEqual((metric["true_positive"], metric["false_positive"], metric["false_negative"]), (1, 1, 2))

    def test_raw_duplicates_only_audit_and_unknown_not_candidate_promotion(self):
        obs = observation(1, [prediction("phone")], [prediction(None, candidate_class="phone", bbox_xyxy=None)])
        obs["raw_local_predictions"] *= 4
        result = evaluate_manifest(manifest([obs]), [reference(obs)])
        self.assertEqual(result["metrics"]["local_only"]["true_positive"], 1)
        self.assertEqual(result["metrics"]["local_only"]["false_positive"], 0)
        self.assertEqual(result["metrics"]["hybrid_actual"]["true_positive"], 0)
        self.assertEqual(len(result["frame_rows"][0]["raw_local_predictions"]), 4)

    def test_ai_labels_rejected_and_identity_not_matched_by_frame_id(self):
        obs = observation(1, [prediction("phone")])
        for changes in ({"source": "ai"}, {"label_status": "PSEUDO_LABEL"}, {"reviewer": ""}):
            with self.assertRaises(ValueError):
                evaluate_manifest(manifest([obs]), [reference(obs, **changes)])
        wrong = reference(obs, source_frame_sha256="f" * 64)
        result = evaluate_manifest(manifest([obs]), [wrong])
        self.assertEqual(result["unmatched_reference_count"], 1)
        self.assertIsNone(result["metrics"]["local_only"]["precision"])
        with self.assertRaises(ValueError):
            evaluate_manifest(manifest([obs, obs]))


class EvidenceCsvEvaluationTests(unittest.TestCase):
    def test_evidence_binding_requires_same_candidate_on_every_observation(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)/"evidence.csv"
            frames=[observation(1,[prediction("phone")]),observation(2,[prediction("phone")])]
            for frame in frames:
                frame.update(candidate_freeze_sha256="a"*64,candidate_freeze_frozen_at_utc="2026-12-08T10:00:00Z")
                frame['test_environment_id']='synthetic_room_b'
            write_csv(path,frames)
            value=manifest_from_evidence_csv(path)
            self.assertEqual(value["candidate_freeze_sha256"],"a"*64)
            scored=evaluate_manifest(value)
            self.assertEqual(scored['frame_rows'][0]['test_environment_id'],'synthetic_room_b')
            self.assertEqual(scored['frame_rows'][0]['candidate_freeze_sha256'],'a'*64)
            frames[1]["candidate_freeze_sha256"]="b"*64
            write_csv(path,frames)
            with self.assertRaisesRegex(ValueError,"different frozen candidates"):
                manifest_from_evidence_csv(path)
            for key in ("candidate_freeze_sha256","candidate_freeze_frozen_at_utc"):
                frames[1].pop(key)
            write_csv(path,frames)
            value=manifest_from_evidence_csv(path)
            self.assertNotIn("candidate_freeze_sha256",value)
            self.assertEqual(value["candidate_binding_status"],"PARTIAL_NOT_FINAL_TEST_ELIGIBLE")

    def test_offline_backend_role_is_not_exported_as_historical_cloud_effect(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "candidate.json"
            value = manifest([observation(1, [prediction("phone")])])
            value.update(comparison_role="offline_new_backend_development",
                         policy_labels={"local_predictions":"frozen_yolo", "effective_predictions":"local_visual_reference"},
                         candidate_provider_origin="local_yoloe_visual_reference",
                         cross_backend_confidences_calibrated=False,candidate_freeze_sha256="a"*64,
                         candidate_freeze_frozen_at_utc="2026-12-08T10:00:00Z")
            source.write_text(json.dumps(value), encoding="utf-8")
            result = write_evaluation(source, parent / "outputs")
            saved = json.loads(Path(result["summary"]).read_text(encoding="utf-8"))
            self.assertEqual(saved["comparison_provenance"]["policy_labels"],value["policy_labels"])
            self.assertEqual(saved["comparison_provenance"]["candidate_provider_origin"],"local_yoloe_visual_reference")
            self.assertEqual(saved["comparison_provenance"]["candidate_freeze_sha256"],"a"*64)
            report = (Path(result["directory"]) / "report_zh.md").read_text(encoding="utf-8")
            self.assertIn("派生方案的离线开发评价",report)
            self.assertIn("不能把本地新模型称为云端 AI",report)
            self.assertEqual(saved["metrics"]["hybrid_actual"],result["metrics"]["hybrid_actual"])

    def test_realistic_large_evidence_json_and_field_limit_restored(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.csv"
            obs = observation(1, [prediction("phone")])
            # Real source rows include Pose/ROI/raw detections and easily exceed
            # Python csv's default 131072-character field ceiling.
            obs["raw_local_predictions"][0]["audit_padding"] = "x" * 180000
            write_csv(path, [obs])
            before = csv.field_size_limit()
            result = evaluate_manifest(manifest_from_evidence_csv(path))
            self.assertEqual(result["observation_count"], 1)
            self.assertEqual(csv.field_size_limit(), before)
            write_csv(path, [obs], mutate=lambda row: row.update(frame_id=99))
            with self.assertRaises(ValueError):
                manifest_from_evidence_csv(path)
            self.assertEqual(csv.field_size_limit(), before)

    def test_modern_and_legacy_rows_and_events_are_distinguished(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.csv"
            obs = observation(1, [prediction("remote", state="pending")])
            legacy = {"schema_version": "camera_verification_v1", "session_id": "session", "frame_id": 2,
                "sample_id": "sample-2", "timestamp_utc": "2026-12-08T12:00:02Z",
                "event_type": "observation", "status": "ok", "evidence_json": json.dumps({"status": "ok", "events": []})}
            late = {**legacy, "event_type": "verification_result", "evidence_json": json.dumps({"object_class": "phone"})}
            write_csv(path, [obs], event_rows=[legacy, late])
            data = manifest_from_evidence_csv([path])
            result = evaluate_manifest(data)
            self.assertEqual(result["observation_count"], 2)
            self.assertEqual(result["legacy_missing_operational_predictions_count"], 1)
            self.assertEqual(data["non_observation_rows_excluded"], 1)
            self.assertIsNone(result["frame_rows"][1]["policies"]["hybrid_actual"]["predictions"])
            self.assertEqual(result["frame_rows"][0]["policies"]["hybrid_actual"]["predictions"][0]["class_name"], "remote")

    def test_header_source_and_hash_mismatches_rejected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "evidence.csv"
            obs = observation(1)
            path.write_text("bad,header\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                manifest_from_evidence_csv(path)
            write_csv(path, [obs], mutate=lambda row: row.update(frame_id=99))
            with self.assertRaises(ValueError):
                manifest_from_evidence_csv(path)
            def bad_hash(row):
                value = json.loads(row["evidence_json"])
                value["source_frame_sha256"] = "f" * 64
                row["evidence_json"] = json.dumps(value)
            write_csv(path, [obs], mutate=bad_hash)
            with self.assertRaises(ValueError):
                manifest_from_evidence_csv(path)

    def test_output_unique_non_destructive_and_keeps_null_and_audit(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            source = parent / "manifest.json"
            source.write_text(json.dumps(manifest([observation(1, [prediction("phone")])])), encoding="utf-8")
            before = source.read_bytes()
            first = write_evaluation(source, parent / "outputs")
            second = write_evaluation(source, parent / "outputs")
            self.assertNotEqual(first["directory"], second["directory"])
            self.assertEqual(before, source.read_bytes())
            summary = json.loads(Path(first["summary"]).read_text(encoding="utf-8"))
            self.assertIsNone(summary["metrics"]["hybrid_actual"]["precision"])
            self.assertEqual(summary["new_api_calls"], 0)
            self.assertFalse(summary["images_written"])
            with (Path(first["directory"]) / "frame_predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["hybrid_actual_metrics_json"], "null")
            self.assertEqual(len(json.loads(rows[0]["raw_local_predictions_audit_json"])), 1)
            self.assertFalse(any(p.suffix.casefold() in (".png", ".jpg", ".avi") for p in (parent / "outputs").rglob("*")))


if __name__ == "__main__":
    unittest.main()
