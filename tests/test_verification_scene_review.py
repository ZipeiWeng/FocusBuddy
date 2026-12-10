"""Offline human scene review: synthetic PNGs, temporary directories, no API."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.verification_scene_review import (
    add_object, apply_labels, export_review, mark_complete, normalize_class,
    render_contact_sheets, render_source_comparison, reuse_review_targets, score_review)


def make_trial(root, *, duplicate_source=False):
    root = Path(root)
    pixels = np.random.default_rng(8).integers(0, 256, (240, 320, 3), np.uint8)
    ok, encoded = cv2.imencode(".png", pixels)
    assert ok
    data = encoded.tobytes()
    (root / "original.png").write_bytes(data)
    identity = {"session_id": "test-session", "frame_id": 17, "sample_id": "sample-17",
                "timestamp_utc": "2099-01-01T00:00:17Z", "source_frame_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
    local = [{"class_name": "tv", "confidence": .95, "bbox_xyxy": [10, 20, 110, 100]},
             {"class_name": "bottle", "confidence": .9, "bbox_xyxy": [210, 40, 240, 130]}]
    ai = [{"object_class": "laptop", "candidate_class": "laptop", "uncertainty": .1,
           "visibility": "visible", "source_bbox_xyxy": [10, 20, 110, 100]},
          {"object_class": None, "candidate_class": "cell phone", "uncertainty": .6,
           "visibility": "uncertain", "source_bbox_xyxy": [140, 110, 190, 190]},
          {"object_class": "bottle", "candidate_class": "bottle", "uncertainty": .1,
           "visibility": "visible", "source_bbox_xyxy": [210, 40, 240, 130]}]
    source = {**identity, "image_path": "original.png", "image_sha256": hashlib.sha256(data).hexdigest(),
              "raw_yolo": {"raw_detections": local}, "all_local_detections": local + [deepcopy(local[-1])]}
    annotation = {**identity, "image_scope": "full_frame", "observed_objects": ai,
                  "result": {"status": "confirmed_candidate", "observed_objects": ai}}
    event = {**identity, "request_id": "request-17", "scene_annotation": annotation, "stage_id": 2}
    record = {"source_status": "AVAILABLE", "source": source, "event": event}
    records = [record, deepcopy(record)] if duplicate_source else [record]
    (root / "manifest.json").write_text(json.dumps({"records": records}), encoding="utf-8")
    return pixels, record


class SceneReviewTests(unittest.TestCase):
    def test_export_is_unique_hash_checked_class_blind_and_deduplicates_sources_and_boxes(self):
        with tempfile.TemporaryDirectory() as root:
            pixels, _ = make_trial(root, duplicate_source=True)
            raw_manifest = (Path(root) / "manifest.json").read_bytes()
            raw_png = (Path(root) / "original.png").read_bytes()
            result = export_review(root)
            directory = Path(result["directory"])
            self.assertEqual((result["sources"], result["candidates"]), (1, 3))
            review = json.loads((directory / "review_manifest.json").read_text())
            self.assertEqual([item["candidate_id"] for item in review["candidates"]], ["A1", "A2", "A3"])
            self.assertEqual(review["sources"][0]["stage_id"], 2)
            shown = cv2.imdecode(np.fromfile(result["contact_sheets"][0], np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(shown.shape, (1140, 1600, 3))
            texts = []
            real_text = cv2.putText
            def spy(image, text, *args, **kwargs):
                texts.append(text)
                return real_text(image, text, *args, **kwargs)
            with patch.object(cv2, "putText", side_effect=spy):
                render_contact_sheets(directory)
            self.assertNotIn("laptop", " ".join(texts))
            self.assertNotIn("bottle", " ".join(texts))
            self.assertNotIn("cell phone", " ".join(texts))
            self.assertTrue(any(text.startswith("A1 | source frame 17") for text in texts))
            second = export_review(root)
            self.assertNotEqual(second["directory"], result["directory"])
            self.assertEqual((Path(root) / "manifest.json").read_bytes(), raw_manifest)
            self.assertEqual((Path(root) / "original.png").read_bytes(), raw_png)
            np.testing.assert_array_equal(cv2.imdecode(np.fromfile(directory / "originals/source_A.png", np.uint8), cv2.IMREAD_COLOR), pixels)

    def test_explicit_labels_do_not_propagate_and_unknown_is_not_forced_to_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            make_trial(root)
            directory = Path(export_review(root)["directory"])
            apply_labels(directory, {"A1": "laptop"}, reviewer="human-test")
            first = score_review(directory)
            self.assertEqual(first["metrics"]["local_only"]["reviewed_count"], 1)
            self.assertEqual(first["metrics"]["local_only"]["correct"], 0)
            self.assertEqual(first["metrics"]["ai_corrected"]["correct"], 1)
            self.assertEqual(first["excluded"]["not_reviewed"], 2)
            apply_labels(directory, {"A2": "phone", "A3": "water bottle"}, reviewer="human-test")
            result = score_review(directory)
            self.assertEqual(result["metrics"]["local_only"]["correct"], 1)
            self.assertEqual(result["metrics"]["ai_corrected"]["correct"], 2)
            self.assertEqual(result["metrics"]["ai_corrected"]["unknown_count"], 1)
            self.assertAlmostEqual(result["accuracy_change_percentage_points"], 100/3)
            phone = next(row for row in result["rows"] if row["candidate_id"] == "A2" and row["policy"] == "ai_corrected")
            self.assertIsNone(phone["predicted_class"])
            self.assertEqual(phone["ai_candidate_class"], "cell phone")
            self.assertEqual(result["metrics"]["ai_corrected"]["false_negative"], 1)
            self.assertEqual(result["full_scene_detection_metrics"]["frame_count"], 0)
            self.assertIsNone(result["full_scene_detection_metrics"]["mAP"])
            self.assertIn("missed by both", result["full_scene_detection_metrics"]["reason"])
            self.assertTrue((directory / "scene_predictions.csv").exists())
            self.assertIn("not full-scene", (directory / "scene_report.md").read_text())

    def test_uncertain_human_and_no_object_are_distinct_from_correct_absence(self):
        with tempfile.TemporaryDirectory() as root:
            make_trial(root)
            directory = Path(export_review(root)["directory"])
            apply_labels(directory, {"A1": "uncertain", "A2": "no_object"})
            result = score_review(directory)
            self.assertEqual(result["excluded"]["uncertain_human"], 1)
            self.assertEqual(result["metrics"]["ai_corrected"]["reviewed_count"], 1)
            self.assertEqual(result["metrics"]["ai_corrected"]["correct"], 0)
            self.assertEqual(result["metrics"]["ai_corrected"]["unknown_count"], 1)

    def test_manual_missed_objects_and_explicit_completeness_enable_scoped_detection_recall(self):
        with tempfile.TemporaryDirectory() as root:
            make_trial(root)
            directory = Path(export_review(root)["directory"])
            self.assertRaises(ValueError, mark_complete, directory, "A")
            added = add_object(directory, "A", [10, 20, 110, 100], "laptop", reviewer="human")
            self.assertEqual(added["candidate_id"], "A4")
            self.assertRaises(ValueError, add_object, directory, "A", [10, 20, 110, 100], "laptop")
            add_object(directory, "A", [250, 170, 300, 220], "mouse", reviewer="human")
            # All three manually added objects are independent manual GT. The
            # second was missed by both models, so full-scene FN can count it.
            mark_complete(directory, "A", confirmed=True, reviewer="human")
            result = score_review(directory, match_iou=.5)
            scene = result["full_scene_detection_metrics"]
            self.assertEqual(scene["frame_count"], 1)
            self.assertEqual(scene["ai_corrected"]["true_positive"], 1)
            self.assertEqual(scene["ai_corrected"]["false_negative"], 1)
            self.assertEqual(scene["ai_corrected"]["recall"], .5)
            self.assertEqual(scene["local_only"]["recall"], 0.)  # TV is not laptop.
            self.assertEqual(scene["local_only"]["false_positive"], 2)  # One bottle, not duplicate ROI bottle twice.
            add_object(directory, "A", [50, 170, 100, 220], "cup")
            self.assertEqual(score_review(directory)["full_scene_detection_metrics"]["frame_count"], 0)

    def test_hash_and_provenance_fail_closed_without_changing_trial(self):
        with tempfile.TemporaryDirectory() as root:
            _, record = make_trial(root)
            path = Path(root) / "manifest.json"
            record["event"]["scene_annotation"]["frame_id"] = 18
            path.write_text(json.dumps({"records": [record]}))
            self.assertRaises(ValueError, export_review, root)
            make_trial(root)
            directory = Path(export_review(root)["directory"])
            (directory / "originals/source_A.png").write_bytes(b"tampered")
            self.assertRaises(ValueError, apply_labels, directory, {"A1": "laptop"})
            self.assertRaises(ValueError, score_review, directory)
            labels = json.loads((directory / "human_labels.json").read_text())
            self.assertEqual(labels["labels"], {})

    def test_class_matching_does_not_use_human_answer_and_exact_names_remain_distinct(self):
        self.assertEqual(normalize_class("smartphone"), "cell phone")
        self.assertEqual(normalize_class("water_bottle"), "bottle")
        self.assertNotEqual(normalize_class("tv"), normalize_class("laptop"))
        self.assertNotEqual(normalize_class("monitor"), normalize_class("laptop"))
        self.assertEqual(normalize_class("computer monitor"), "monitor")
        self.assertEqual(normalize_class("computer mouse"), "mouse")
        self.assertEqual(normalize_class("mug"), "cup")
        self.assertNotEqual(normalize_class("desk"), normalize_class("dining table"))
        with tempfile.TemporaryDirectory() as root:
            _, record = make_trial(root)
            # The high-score overlapping TV must be used even though a lower
            # scored laptop matches the human answer. No GT-guided selection.
            record["source"]["all_local_detections"].append({"class_name": "laptop", "confidence": .1,
                "bbox_xyxy": [10, 20, 110, 100]})
            (Path(root) / "manifest.json").write_text(json.dumps({"records": [record]}))
            directory = Path(export_review(root)["directory"])
            apply_labels(directory, {"A1": "laptop"})
            result = score_review(directory)
            local = next(row for row in result["rows"] if row["policy"] == "local_only")
            self.assertEqual(local["predicted_class"], "tv")
            self.assertFalse(local["correct"])
            self.assertRaises(ValueError, apply_labels, directory, {"Z99": "laptop"})
            self.assertRaises(ValueError, score_review, directory, match_iou=0.)

    def test_geometry_first_matching_prevents_high_confidence_parent_stealing_nested_target(self):
        with tempfile.TemporaryDirectory() as root:
            _, record = make_trial(root)
            parent, child = [0, 0, 220, 160], [20, 30, 160, 110]
            local = [{"class_name": "laptop", "confidence": .99, "bbox_xyxy": parent},
                     {"class_name": "keyboard", "confidence": .7, "bbox_xyxy": child}]
            observed = [{"object_class": name, "candidate_class": name, "uncertainty": uncertainty,
                         "visibility": "visible", "source_bbox_xyxy": box}
                        for name, uncertainty, box in (("laptop", .01, parent), ("keyboard", .2, child))]
            record["source"]["all_local_detections"] = local
            record["source"]["raw_yolo"]["raw_detections"] = local
            record["event"]["scene_annotation"]["observed_objects"] = observed
            record["event"]["scene_annotation"]["result"]["observed_objects"] = observed
            (Path(root) / "manifest.json").write_text(json.dumps({"records": [record]}))
            directory = Path(export_review(root)["directory"])
            review_path = directory / "review_manifest.json"
            review = json.loads(review_path.read_text())
            child_id = next(candidate["candidate_id"] for candidate in review["candidates"] if candidate["bbox_xyxy"] == child)
            apply_labels(directory, {child_id: "keyboard"})
            labels_before = (directory / "human_labels.json").read_bytes()
            result = score_review(directory, match_iou=.3)
            for policy in ("local_only", "ai_corrected"):
                row = next(item for item in result["rows"] if item["policy"] == policy)
                self.assertEqual(row["predicted_class"], "keyboard")
                self.assertEqual(row["matched_iou"], 1.)
                self.assertTrue(row["correct"])
            self.assertEqual(result["schema_version"], "verification_scene_evaluation_v2")
            self.assertEqual(result["classification_matching_rule"], "highest_iou_then_confidence_class_independent_v2")
            self.assertEqual(result["metrics"]["local_only"]["reviewed_count"], 1)
            # The exact child now has the WRONG class. It must still win the
            # geometric match, rather than searching a parent for the GT class.
            source = review["sources"][0]
            source["local_detections"][0]["class_name"] = "keyboard"
            source["local_detections"][1]["class_name"] = "bottle"
            source["ai_observed_objects"][0]["object_class"] = "keyboard"
            source["ai_observed_objects"][1]["object_class"] = "bottle"
            review_path.write_text(json.dumps(review))
            wrong = score_review(directory, match_iou=.3)
            for policy in ("local_only", "ai_corrected"):
                row = next(item for item in wrong["rows"] if item["policy"] == policy)
                self.assertEqual(row["predicted_class"], "bottle")
                self.assertEqual(row["matched_iou"], 1.)
                self.assertFalse(row["correct"])
            self.assertEqual((directory / "human_labels.json").read_bytes(), labels_before)

    def test_valid_unknown_global_scene_keeps_clear_individual_offline_labels_separate_from_actual_live(self):
        with tempfile.TemporaryDirectory() as root:
            _, record = make_trial(root)
            result = record["event"]["scene_annotation"]["result"]
            result.update(status="unknown", reason="Phone is occluded; unrelated laptop and bottle remain clear")
            record["event"].pop("stage_id")
            record["event"]["event_id"] = "controlled-slot-7"
            record["event"]["target_results"] = [{"scope": "object", "target_bbox_xyxy": [10, 20, 110, 100],
                "applied_to_current_track": True, "identity_status": "unknown",
                "object_identity": {"status": "unknown", "object_class": None}, "result": {"status": "unknown"}}]
            (Path(root) / "manifest.json").write_text(json.dumps({"records": [record]}))
            exported = export_review(root)
            directory = Path(exported["directory"])
            apply_labels(directory, {"A1": "laptop", "A3": "bottle"})
            score = score_review(directory)
            self.assertEqual(score["metrics"]["ai_corrected"]["correct"], 2)
            self.assertEqual(score["metrics"]["recorded_live"]["correct"], 0)
            self.assertEqual(score["recorded_live_summary"]["applied_targets"], 1)
            self.assertEqual(score["recorded_live_summary"]["accepted_object_targets"], 0)
            self.assertEqual(score["stage_source_counts"], {"4": 1})
            self.assertEqual(score["root_ai_status_counts"], {"unknown": 1})
            self.assertTrue(score["source_frame_correction_is_not_recorded_live_application"])
            self.assertEqual(next(row for row in score["rows"] if row["policy"] == "ai_corrected")["evaluation_interpretation"],
                             "SOURCE_FRAME_OFFLINE_AI_CORRECTION")
            self.assertEqual(len(exported["offline_comparisons"]), 1)
            shown = render_source_comparison(directory, "A")
            self.assertEqual(shown.shape, (688, 1288, 3))
            report = (directory / "scene_report.md").read_text()
            self.assertIn("NOT a claim", report)
            self.assertIn("recorded_live", report)

    def test_failed_refused_and_incomplete_responses_cannot_promote_residual_per_object_labels(self):
        for status, reason, error in (("unknown", "incomplete_response", None), ("unknown", "model_refusal", None),
                                      ("error", "invalid_structured_response", None),
                                      ("unavailable", "network_or_provider_error", "network_error")):
            with self.subTest(status=status, reason=reason), tempfile.TemporaryDirectory() as root:
                _, record = make_trial(root)
                record["event"]["scene_annotation"]["result"].update(status=status, reason=reason, error_code=error)
                (Path(root) / "manifest.json").write_text(json.dumps({"records": [record]}))
                directory = Path(export_review(root)["directory"])
                apply_labels(directory, {"A1": "laptop", "A3": "bottle"})
                score = score_review(directory)
                self.assertEqual(score["metrics"]["ai_corrected"]["correct"], 0)
                self.assertEqual(score["metrics"]["ai_corrected"]["unknown_count"], 2)

    def test_reuse_freezes_ids_labels_baseline_and_denominator_despite_new_model_objects(self):
        with tempfile.TemporaryDirectory() as root:
            reference_trial = Path(root) / "reference_trial"; reference_trial.mkdir()
            new_trial = Path(root) / "new_trial"; new_trial.mkdir()
            make_trial(reference_trial)
            reference = Path(export_review(reference_trial)["directory"])
            apply_labels(reference, {"A1": "laptop", "A2": "phone", "A3": "water bottle"}, reviewer="independent-user")
            original_score = score_review(reference)
            original_labels = (reference / "human_labels.json").read_bytes()
            original_evaluation = (reference / "scene_evaluation.json").read_bytes()
            old_candidates = json.loads((reference / "review_manifest.json").read_text())["candidates"]
            pixels, record = make_trial(new_trial)
            # Lossless re-encoding may change PNG bytes; human labels retain
            # their original-byte provenance by copying reference PNG bytes.
            ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 9]); self.assertTrue(ok)
            (new_trial / "original.png").write_bytes(encoded.tobytes())
            record["source"]["image_sha256"] = hashlib.sha256(encoded.tobytes()).hexdigest()
            record["source"]["all_local_detections"][0]["class_name"] = "train"  # ignored; baseline is frozen.
            observed = record["event"]["scene_annotation"]["observed_objects"]
            observed[1].update(object_class="cell phone", uncertainty=.1, visibility="visible")
            observed.append({"object_class": "mouse", "candidate_class": "mouse", "uncertainty": .1,
                             "visibility": "visible", "source_bbox_xyxy": [0, 210, 20, 239]})
            record["event"]["scene_annotation"]["result"]["model"] = "new-fixture-model"
            record["event"]["request_id"] = "new-model-request"
            (new_trial / "manifest.json").write_text(json.dumps({"records": [record]}))
            new_manifest_bytes = (new_trial / "manifest.json").read_bytes()
            result = reuse_review_targets(reference, new_trial)
            directory = Path(result["directory"])
            transferred = json.loads((directory / "review_manifest.json").read_text())
            self.assertEqual(transferred["candidates"], old_candidates)
            self.assertEqual((directory / "human_labels.json").read_bytes(), original_labels)
            self.assertEqual((reference / "human_labels.json").read_bytes(), original_labels)
            self.assertEqual((reference / "scene_evaluation.json").read_bytes(), original_evaluation)
            self.assertEqual((new_trial / "manifest.json").read_bytes(), new_manifest_bytes)
            self.assertEqual(result["metrics"]["local_only"], original_score["metrics"]["local_only"])
            self.assertEqual(result["metrics"]["ai_corrected"]["correct"], 3)
            self.assertEqual(result["metrics"]["ai_corrected"]["reviewed_count"], 3)
            self.assertEqual(result["new_ai_predictions_outside_frozen_target_count"], 1)
            audit = json.loads((directory / "label_transfer_audit.json").read_text())
            self.assertTrue(audit["labels_copied_byte_identically"])
            self.assertEqual(audit["reference_human_labels_sha256"], hashlib.sha256(original_labels).hexdigest())
            self.assertFalse(audit["source_identity_audit"][0]["same_png_encoding"])
            self.assertEqual(transferred["sources"][0]["ai_model"], "new-fixture-model")
            self.assertIn("NOT claimed to be false positives", (directory / "scene_report.md").read_text())
            # Frozen labels cannot drift silently after their transfer.
            with (directory / "human_labels.json").open("ab") as stream: stream.write(b"\n")
            self.assertRaises(ValueError, score_review, directory)

    def test_reuse_rejects_new_pixels_or_changed_original_session_frame_sample(self):
        for changed in ("pixels", "session_id", "frame_id", "sample_id"):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory() as root:
                reference_trial = Path(root) / "reference_trial"; reference_trial.mkdir()
                new_trial = Path(root) / "new_trial"; new_trial.mkdir()
                make_trial(reference_trial)
                reference = Path(export_review(reference_trial)["directory"])
                apply_labels(reference, {"A1": "laptop"})
                pixels, record = make_trial(new_trial)
                if changed == "pixels":
                    pixels[0, 0] ^= 255
                    ok, encoded = cv2.imencode(".png", pixels); self.assertTrue(ok)
                    (new_trial / "original.png").write_bytes(encoded.tobytes())
                    byte_hash = hashlib.sha256(encoded.tobytes()).hexdigest()
                    pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
                    record["source"].update(image_sha256=byte_hash, source_frame_sha256=pixel_hash)
                    record["event"]["source_frame_sha256"] = pixel_hash
                    record["event"]["scene_annotation"]["source_frame_sha256"] = pixel_hash
                else:
                    value = 999 if changed == "frame_id" else "different-identity"
                    for target in (record["source"], record["event"], record["event"]["scene_annotation"]): target[changed] = value
                (new_trial / "manifest.json").write_text(json.dumps({"records": [record]}))
                labels_before = (reference / "human_labels.json").read_bytes()
                self.assertRaises(ValueError, reuse_review_targets, reference, new_trial)
                self.assertEqual((reference / "human_labels.json").read_bytes(), labels_before)
                self.assertFalse((new_trial / "scene_review").exists())

    def test_predeclared_specific_name_aliases_apply_equally_without_rewriting_human_labels(self):
        aliases = {"laptop computer": "laptop", "notebook computer": "laptop", "television": "tv",
            "television set": "tv", "computer keyboard": "keyboard", "plastic water bottle": "bottle", "plastic bottle": "bottle",
            "person hand": "hand", "office chair": "chair", "desk lamp": "lamp",
            "cardboard box": "box", "cardboard boxes": "box", "纸箱": "box"}
        for alias, canonical in aliases.items():
            with self.subTest(alias=alias): self.assertEqual(normalize_class(alias), canonical)
        self.assertEqual(len({normalize_class(name) for name in ("monitor", "television", "laptop computer")}), 3)
        self.assertNotEqual(normalize_class("desk"), normalize_class("dining table"))
        self.assertNotEqual(normalize_class("wall calendar"), normalize_class("calendar"))
        self.assertNotEqual(normalize_class("notebook"), normalize_class("laptop"))
        self.assertNotEqual(normalize_class("cardboard"), normalize_class("box"))
        with tempfile.TemporaryDirectory() as root:
            make_trial(root)
            directory = Path(export_review(root)["directory"])
            apply_labels(directory, {"A1": "notebook computer"})
            path = directory / "human_labels.json"
            payload = json.loads(path.read_text())
            # Simulate a human file created before the alias was declared.
            payload["labels"]["A1"]["label"] = "notebook computer"
            path.write_text(json.dumps(payload))
            before = path.read_bytes()
            result = score_review(directory)
            self.assertEqual(result["metrics"]["ai_corrected"]["correct"], 1)
            self.assertEqual(result["metrics"]["ai_corrected"]["reviewed_count"], 1)
            self.assertEqual(result["class_aliases_version"], "camera_object_aliases_v4")
            for alias, canonical in aliases.items(): self.assertEqual(result["declared_class_aliases"][alias], canonical)
            self.assertEqual(path.read_bytes(), before)

    def test_explicit_partial_sources_keep_all_labels_and_score_models_on_identical_subset(self):
        with tempfile.TemporaryDirectory() as root:
            reference_trial = Path(root) / "reference_trial"; reference_trial.mkdir()
            partial_trial = Path(root) / "partial_trial"; partial_trial.mkdir()
            _, original = make_trial(reference_trial)
            records = []
            for index in range(8):
                record = deepcopy(original)
                for identity in (record["source"], record["event"], record["event"]["scene_annotation"]):
                    identity.update(frame_id=17+index, sample_id=f"sample-{17+index}")
                record["event"].update(request_id=f"request-{index}", stage_id=index//2+1)
                records.append(record)
            (reference_trial / "manifest.json").write_text(json.dumps({"records": records}))
            reference = Path(export_review(reference_trial)["directory"])
            labels = {f"{letter}{number}": name for letter in "ABCDEFGH"
                      for number, name in ((1, "laptop"), (2, "phone"), (3, "bottle"))}
            labels["H2"] = "uncertain"
            apply_labels(reference, labels)
            all_label_bytes = (reference / "human_labels.json").read_bytes()
            (partial_trial / "original.png").write_bytes((reference_trial / "original.png").read_bytes())
            completed = deepcopy(records[2:])
            # Included failure must remain counted, not be silently removed as
            # an inconvenient result. A genuinely uncertain image is distinct.
            completed[0]["event"]["scene_annotation"]["result"].update(
                status="unavailable", reason="api_timeout", error_code="api_timeout")
            completed[1]["event"]["scene_annotation"]["result"]["status"] = "ambiguous"
            (partial_trial / "manifest.json").write_text(json.dumps({"records": completed}))
            self.assertRaises(ValueError, reuse_review_targets, reference, partial_trial)
            result = reuse_review_targets(reference, partial_trial, allow_source_subset=True)
            self.assertEqual(result["comparison_source_ids"], list("CDEFGH"))
            self.assertEqual(result["excluded_source_ids"], list("AB"))
            self.assertEqual(result["sources"], 8)
            self.assertEqual(result["candidates"], 24)
            self.assertEqual(result["copied_labels"], 24)
            directory = Path(result["directory"])
            self.assertEqual((directory / "human_labels.json").read_bytes(), all_label_bytes)
            self.assertEqual((reference / "human_labels.json").read_bytes(), all_label_bytes)
            self.assertTrue((directory / "originals/source_H.png").exists())
            score = score_review(directory)
            self.assertEqual(score["metrics"]["local_only"]["reviewed_count"], 17)
            self.assertEqual(score["metrics"]["ai_corrected"]["reviewed_count"], 17)
            self.assertEqual(score["excluded"]["source_outside_comparison_subset"], 6)
            self.assertEqual(score["excluded"]["uncertain_human"], 1)
            failure_rows = [row for row in score["rows"] if row["source_id"] == "C" and row["policy"] == "ai_corrected"]
            self.assertEqual(len(failure_rows), 3)
            self.assertTrue(all(row["unknown"] for row in failure_rows))
            self.assertEqual(score["source_outcome_counts"]["api_unavailable_or_failed"], 1)
            self.assertEqual(score["source_outcome_counts"]["image_or_object_uncertainty"], 1)
            # Re-score the previous model on exactly the same original IDs.
            baseline = reuse_review_targets(reference, reference_trial, allow_source_subset=True,
                                            source_ids=result["comparison_source_ids"])
            self.assertEqual(baseline["metrics"]["local_only"], result["metrics"]["local_only"])
            self.assertEqual(baseline["human_labels_sha256"], result["human_labels_sha256"])
            self.assertIn("SOURCE SUBSET ONLY", (directory / "scene_report.md").read_text())
            self.assertRaises(ValueError, reuse_review_targets, reference, partial_trial,
                              allow_source_subset=True, source_ids=["A"])


if __name__ == "__main__":
    unittest.main()
