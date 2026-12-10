"""Spatial matching and local capture tests, using synthetic metadata only."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera.yolo_disagreement import (
    AutoCaptureGate, RECORD_FIELDS, SnapshotCapture, SnapshotCaptureError,
    bbox_xyxy, box_iou, find_disagreements,
)


def detection(name="cell phone", box=(10, 20, 40, 70), confidence=0.8):
    return {"class_id": {"cell phone": 67, "bottle": 39, "person": 0}.get(name, 1),
            "class_name": name, "confidence": confidence, "bbox_xyxy": list(box),
            "detection_index": 0, "detection_stage": "full_frame"}


def results(n=(), s=(), m=(), errors=()):
    boxes = dict(n=n, s=s, m=m)
    return {slot: {"model_name": f"yolo26{slot}.pt",
                   "inference_status": "ERROR" if slot in errors else "OK",
                   "raw_detections": None if slot in errors else list(items)}
            for slot, items in boxes.items()}


class MatchingTests(unittest.TestCase):
    def kinds(self, value, **options):
        return {event["disagreement_type"] for event in find_disagreements(value, **options)}

    def test_agreement_and_zero_detection_frames_do_not_trigger(self):
        same = [detection()]
        self.assertEqual(find_disagreements(results(same, same, same)), [])
        self.assertEqual(find_disagreements(results()), [])

    def test_partial_phone_presence_records_all_successful_models(self):
        events = find_disagreements(results([detection()], [detection()], []))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "PHONE_PRESENCE")
        self.assertEqual(set(events[0]["involved_models"]), {"yolo26n.pt", "yolo26s.pt", "yolo26m.pt"})
        self.assertEqual(len(events[0]["involved_detection_boxes"]), 2)

    def test_failed_model_is_unknown_not_a_missing_phone(self):
        self.assertEqual(find_disagreements(results([detection()], [detection()], errors=("m",))), [])
        self.assertEqual(find_disagreements(results([detection()], errors=("s", "m"))), [])
        events = find_disagreements(results([detection()], [], errors=("m",)))
        self.assertEqual(events[0]["involved_models"], ["yolo26n.pt", "yolo26s.pt"])

    def test_matching_phone_bottle_conflict_preserves_original_labels(self):
        value = results([detection()], [detection("bottle")], [detection()])
        before = deepcopy(value)
        events = find_disagreements(value)
        self.assertIn("PHONE_CLASS_CONFLICT", {event["disagreement_type"] for event in events})
        conflict = next(event for event in events if event["disagreement_type"] == "PHONE_CLASS_CONFLICT")
        self.assertEqual({item["class_name"] for item in conflict["involved_detection_boxes"]}, {"cell phone", "bottle"})
        self.assertEqual(value, before)

    def test_far_objects_are_not_mistaken_for_class_conflict(self):
        value = results([detection(box=(0, 0, 20, 20))],
                        [detection("bottle", box=(200, 150, 220, 170))])
        kinds = self.kinds(value)
        self.assertIn("PHONE_PRESENCE", kinds)
        self.assertNotIn("PHONE_CLASS_CONFLICT", kinds)
        self.assertNotIn("CLASS_CONFLICT", kinds)

    def test_non_phone_conflict_requires_spatial_match(self):
        self.assertIn("CLASS_CONFLICT", self.kinds(results([detection("person")], [detection("bottle")], [])))
        self.assertNotIn("CLASS_CONFLICT", self.kinds(results([detection("person", (0, 0, 20, 20))],
                                                                     [detection("bottle", (200, 0, 220, 20))])))

    def test_one_model_cannot_contribute_two_boxes_to_one_matched_object(self):
        first, second = detection(), detection(box=(12, 21, 42, 71))
        value = results([first, second], [detection("bottle")], [detection()])
        for event in find_disagreements(value):
            slots = [box["model_slot"] for box in event["involved_detection_boxes"]]
            self.assertEqual(len(slots), len(set(slots)))

    def test_transitive_overlap_does_not_join_remote_object_ends(self):
        # Adjacent boxes match at .2, but first/last are disjoint; no 3-way
        # matched group may silently bridge this chain.
        value = results([detection("person", (0, 0, 10, 10))],
                        [detection("bottle", (6, 0, 16, 10))],
                        [detection("cell phone", (12, 0, 22, 10))])
        for event in find_disagreements(value, match_iou=0.2):
            if event["disagreement_type"] in ("CLASS_CONFLICT", "PHONE_CLASS_CONFLICT"):
                self.assertLessEqual(len(event["involved_detection_boxes"]), 2)

    def test_confidence_gap_is_optional_and_only_matches_same_class(self):
        value = results([detection(confidence=0.9)], [detection(confidence=0.4)], [detection(confidence=0.8)])
        self.assertEqual(find_disagreements(value), [])
        self.assertIn("CONFIDENCE_GAP", self.kinds(value, confidence_gap=0.3))
        conflict = results([detection(confidence=0.9)], [detection("bottle", confidence=0.1)])
        self.assertNotIn("CONFIDENCE_GAP", self.kinds(conflict, confidence_gap=0.3))

    def test_invalid_geometry_does_not_generate_false_conflict(self):
        value = results([detection("person", (0, 0, 0, 0))], [detection("bottle")])
        self.assertEqual(find_disagreements(value), [])
        self.assertIsNone(bbox_xyxy(detection(box=(0, 0, float("nan"), 1))))
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0)
        legacy = {"bbox_x1": -2.5, "bbox_y1": 1, "bbox_x2": 20, "bbox_y2": 30}
        self.assertEqual(bbox_xyxy(legacy), (-2.5, 1, 20, 30))

    def test_invalid_configuration_is_rejected(self):
        for options in ({"match_iou": 0}, {"match_iou": 2}, {"confidence_gap": -1},
                        {"policy": "unknown"}, {"min_confidence": -0.1},
                        {"min_confidence": float("nan")}, {"min_confidence": 1.1}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                find_disagreements(results(), **options)


class StrictMatchingTests(unittest.TestCase):
    def strict(self, value, **options):
        return find_disagreements(value, policy="strict", **options)

    def test_three_distinct_high_confidence_classes_trigger_one_major_event(self):
        value = results([detection()], [detection("bottle")], [detection("cup")])
        before = deepcopy(value)
        events = self.strict(value)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "MAJOR_CLASS_CONFLICT")
        self.assertEqual(len(events[0]["involved_models"]), 3)
        self.assertEqual({box["class_name"] for box in events[0]["involved_detection_boxes"]},
                         {"cell phone", "bottle", "cup"})
        self.assertIn("confidence >= 0.6", events[0]["trigger_reason"])
        self.assertIn("IoU >= 0.5", events[0]["trigger_reason"])
        self.assertEqual(value, before)

    def test_distinct_pair_and_missing_return_trigger_without_claiming_ground_truth(self):
        for missing_slot in ("n", "s", "m"):
            boxes = {slot: [detection(name)] for slot, name in zip(("n", "s", "m"), ("cup", "bottle", "cell phone"))}
            boxes[missing_slot] = []
            with self.subTest(missing_slot=missing_slot):
                events = self.strict(results(**boxes))
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0]["disagreement_type"], "MAJOR_CLASS_OR_MISSING_CONFLICT")
                self.assertEqual(len(events[0]["involved_detection_boxes"]), 2)
                self.assertIn(missing_slot + " returned no box", events[0]["trigger_reason"])
                self.assertIn("not ground truth absence", events[0]["trigger_reason"])

    def test_two_agreeing_models_or_only_one_return_never_trigger(self):
        cases = (
            results([detection()], [detection()], [detection("bottle")]),
            results([detection()], [], []),
            results([detection()], [detection()], []),
            results(),
        )
        for value in cases:
            with self.subTest(value=value):
                self.assertEqual(self.strict(value), [])

    def test_any_model_failure_not_run_or_missing_result_blocks_strict_capture(self):
        value = results([detection()], [detection("bottle")], [detection("cup")])
        for slot in ("n", "s", "m"):
            for status in ("ERROR", "NOT_RUN"):
                modified = deepcopy(value)
                modified[slot]["inference_status"] = status
                with self.subTest(slot=slot, status=status):
                    self.assertEqual(self.strict(modified), [])
            modified = deepcopy(value)
            modified[slot]["raw_detections"] = None
            self.assertEqual(self.strict(modified), [])
        self.assertEqual(self.strict({key: value[key] for key in ("n", "s")}), [])
        self.assertEqual(self.strict(dict(value, extra=value["n"])), [])

    def test_low_confidence_and_non_finite_scores_do_not_trigger(self):
        for confidence in (-0.1, 0.599, 1.01, float("nan"), float("inf"), None, "invalid"):
            value = results([detection()], [detection("bottle")], [detection("cup", confidence=confidence)])
            with self.subTest(confidence=confidence):
                self.assertEqual(self.strict(value), [])
        value = results([detection(confidence=0.6)], [detection("bottle", confidence=0.6)], [])
        self.assertEqual(len(self.strict(value)), 1)  # inclusive boundary
        self.assertEqual(self.strict(value, min_confidence=0.61), [])

    def test_empty_or_missing_raw_labels_are_not_reliable_outcomes(self):
        for label in ("", " ", None, 1):
            value = results([detection()], [detection("bottle")], [detection("cup")])
            value["m"]["raw_detections"][0]["class_name"] = label
            with self.subTest(label=label):
                before = deepcopy(value)
                self.assertEqual(self.strict(value), [])
                self.assertEqual(value, before)

    def test_nearby_third_box_is_ambiguous_instead_of_missing(self):
        # IoU 0.4: below strict 0.5 matching, above broad 0.3 absence guard.
        value = results([detection(box=(0, 0, 10, 10))],
                        [detection("bottle", box=(0, 0, 10, 10))],
                        [detection("cup", box=(0, 0, 4, 10))])
        self.assertEqual(self.strict(value), [])
        value["m"]["raw_detections"][0]["confidence"] = 0.1
        self.assertEqual(self.strict(value), [])  # low scores cannot become absence

    def test_remote_third_object_is_not_a_class_conflict_with_matched_pair(self):
        value = results([detection(box=(0, 0, 10, 10))],
                        [detection("bottle", box=(0, 0, 10, 10))],
                        [detection("cup", box=(100, 100, 110, 110))])
        events = self.strict(value)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "MAJOR_CLASS_OR_MISSING_CONFLICT")
        self.assertEqual(len(events[0]["involved_detection_boxes"]), 2)
        far = results([detection(box=(0, 0, 10, 10))],
                      [detection("bottle", box=(100, 0, 110, 10))],
                      [detection("cup", box=(200, 0, 210, 10))])
        self.assertEqual(self.strict(far), [])

    def test_pairwise_iou_prevents_chain_match_and_honors_higher_threshold(self):
        # Adjacent pairs meet .5, but endpoints are only 1/3 overlap.
        value = results([detection(box=(0, 0, 12, 12))],
                        [detection("bottle", box=(3, 0, 15, 12))],
                        [detection("cup", box=(6, 0, 18, 12))])
        self.assertEqual(self.strict(value), [])
        jittered = results([detection(box=(0, 0, 10, 10))],
                           [detection("bottle", box=(1, 0, 11, 10))],
                           [detection("cup", box=(2, 0, 12, 10))])
        self.assertEqual(len(self.strict(jittered)), 1)
        self.assertEqual(self.strict(jittered, match_iou=0.9), [])

    def test_confidence_only_differences_and_box_jitter_are_not_major_class_disagreement(self):
        value = results([detection(confidence=0.99)],
                        [detection(box=(11, 20, 41, 70), confidence=0.8)],
                        [detection(confidence=0.6)])
        self.assertEqual(self.strict(value, confidence_gap=0.1), [])

    def test_invalid_geometry_cannot_be_treated_as_absence(self):
        value = results([detection()], [detection("bottle")], [detection("cup", box=(0, 0, 0, 0))])
        self.assertEqual(self.strict(value), [])


class BalancedMatchingTests(unittest.TestCase):
    def balanced(self, value, **options):
        return find_disagreements(value, policy="balanced", min_confidence=0.55, **options)

    def test_two_to_one_class_vote_triggers_once_without_duplicate_phone_presence(self):
        value = results([detection()], [detection()], [detection("bottle")])
        before = deepcopy(value)
        events = self.balanced(value)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "SIGNIFICANT_CLASS_CONFLICT")
        self.assertEqual(len(events[0]["involved_detection_boxes"]), 3)
        self.assertIn("Balanced policy", events[0]["trigger_reason"])
        self.assertIn("confidence >= 0.55", events[0]["trigger_reason"])
        self.assertIn("IoU >= 0.4", events[0]["trigger_reason"])
        self.assertEqual(value, before)

    def test_two_reliable_conflicting_models_are_enough_with_an_uncertain_third(self):
        value = results([detection()], [detection("bottle")], [detection("cup", confidence=0.2)])
        events = self.balanced(value)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "SIGNIFICANT_CLASS_CONFLICT")
        self.assertEqual({box["class_name"] for box in events[0]["involved_detection_boxes"]}, {"cell phone", "bottle"})

    def test_two_reliable_phone_returns_vs_no_nearby_third_box_trigger(self):
        events = self.balanced(results([detection(confidence=0.55)], [detection(confidence=0.55)], []))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "SIGNIFICANT_PHONE_PRESENCE")
        self.assertIn("2 model(s)", events[0]["trigger_reason"])
        self.assertIn("not ground truth absence", events[0]["trigger_reason"])
        self.assertIn("covering >= 0.5 of the smaller box", events[0]["trigger_reason"])
        self.assertEqual(self.balanced(results([detection(confidence=0.549)], [detection(confidence=0.55)], [])), [])

    def test_single_phone_requires_point_seven_confidence_and_two_missing_models(self):
        for confidence in (0.55, 0.699):
            with self.subTest(confidence=confidence):
                self.assertEqual(self.balanced(results([detection(confidence=confidence)], [], [])), [])
        events = self.balanced(results([detection(confidence=0.7)], [], []))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["disagreement_type"], "SIGNIFICANT_PHONE_PRESENCE")
        self.assertIn("confidence >= 0.7", events[0]["trigger_reason"])
        self.assertEqual(find_disagreements(results([detection(confidence=0.7)], [], []),
                                            policy="balanced", min_confidence=0.8), [])

    def test_weak_or_unlabelled_nearby_return_is_ambiguous_instead_of_missing(self):
        for score, name in ((0.1, "bottle"), (float("nan"), "cell phone"), (0.8, ""), (0.8, None)):
            nearby = detection("bottle", confidence=score)
            nearby["class_name"] = name
            for value in (results([detection()], [], [nearby]),
                          results([detection()], [detection()], [nearby])):
                with self.subTest(score=score, name=name):
                    self.assertEqual(self.balanced(value), [])

    def test_same_class_jitter_size_or_confidence_only_differences_do_not_trigger(self):
        value = results([detection(confidence=0.99)],
                        [detection(box=(11, 20, 42, 70), confidence=0.7)],
                        [detection(box=(10, 20, 40, 65), confidence=0.55)])
        self.assertEqual(self.balanced(value, confidence_gap=0.1), [])
        self.assertEqual(self.balanced(results()), [])

    def test_same_class_phone_containment_blocks_size_only_presence_difference(self):
        # IoU is below .3, but these same-class boxes still overlap completely
        # relative to the smaller box; do not report a missing phone return.
        small = detection(box=(50, 50, 60, 60))
        large = detection(box=(0, 0, 100, 100))
        huge = detection(box=(0, 0, 200, 200))
        self.assertEqual(self.balanced(results([small], [large], [huge])), [])
        self.assertEqual(self.balanced(results([small], [large], [])), [])
        large["confidence"] = 0.1  # uncertain nearby same-class return remains ambiguous
        self.assertEqual(self.balanced(results([small], [large], [])), [])

    def test_phone_containment_guard_does_not_join_remote_same_class_objects(self):
        value = results([detection(box=(0, 0, 10, 10))],
                        [detection(box=(100, 100, 110, 110))], [])
        events = self.balanced(value)
        self.assertEqual(len(events), 2)
        self.assertTrue(all(event["disagreement_type"] == "SIGNIFICANT_PHONE_PRESENCE" for event in events))
        self.assertTrue(all(len(event["involved_detection_boxes"]) == 1 for event in events))

    def test_low_or_invalid_confidence_and_labels_are_not_conflict_evidence(self):
        for score in (0.54, -0.1, 1.01, float("nan"), float("inf"), None, "bad"):
            with self.subTest(score=score):
                self.assertEqual(self.balanced(results([detection("person")], [detection("bottle", confidence=score)], [])), [])
        for label in ("", " ", None, 1):
            value = results([detection("person")], [detection("bottle")], [])
            value["s"]["raw_detections"][0]["class_name"] = label
            self.assertEqual(self.balanced(value), [])

    def test_far_objects_and_below_threshold_matches_do_not_become_class_conflicts(self):
        far = results([detection("person", (0, 0, 10, 10))],
                      [detection("bottle", (100, 0, 110, 10))],
                      [detection("cup", (200, 0, 210, 10))])
        self.assertEqual(self.balanced(far), [])
        value = results([detection("person", (0, 0, 10, 10))],
                        [detection("bottle", (0, 0, 3, 10))], [])
        self.assertEqual(self.balanced(value), [])
        value["s"]["raw_detections"][0]["bbox_xyxy"] = [0, 0, 4, 10]
        self.assertEqual(len(self.balanced(value)), 1)  # matching boundary is inclusive
        self.assertEqual(self.balanced(value, match_iou=0.5), [])

    def test_all_models_must_succeed_and_supply_valid_geometry(self):
        value = results([detection()], [detection()], [])
        for slot in ("n", "s", "m"):
            for status in ("ERROR", "NOT_RUN"):
                modified = deepcopy(value)
                modified[slot]["inference_status"] = status
                self.assertEqual(self.balanced(modified), [])
            modified = deepcopy(value)
            modified[slot]["raw_detections"] = None
            self.assertEqual(self.balanced(modified), [])
        for box in ((0, 0, 0, 0), (0, 0, float("nan"), 1)):
            self.assertEqual(self.balanced(results([detection()], [detection()], [detection("bottle", box)])), [])
        self.assertEqual(self.balanced({key: value[key] for key in ("n", "s")}), [])
        self.assertEqual(self.balanced(dict(value, extra=value["n"])), [])


class CooldownTests(unittest.TestCase):
    def test_cooldown_uses_same_type_and_region_and_only_successful_captures(self):
        clock = [0.0]
        gate = AutoCaptureGate(5, 10, clock=lambda: clock[0])
        event = {"disagreement_type": "PHONE_PRESENCE", "region_bbox": [0, 0, 10, 10]}
        self.assertEqual(gate.eligible([event]), [event])
        self.assertEqual(gate.eligible([event]), [event])  # checking is not saving
        gate.mark_saved([event])
        self.assertEqual(gate.saved_count, 1)
        self.assertEqual(gate.eligible([event]), [])
        shifted = dict(event, region_bbox=[100, 100, 110, 110])
        self.assertEqual(gate.eligible([shifted]), [shifted])
        other = dict(event, disagreement_type="CLASS_CONFLICT")
        self.assertEqual(gate.eligible([other]), [other])
        clock[0] = 5
        self.assertEqual(gate.eligible([event]), [event])

    def test_multiple_events_count_as_one_capture_and_limit_is_per_saved_frame(self):
        gate = AutoCaptureGate(0, 1)
        events = [{"disagreement_type": kind, "region_bbox": [0, 0, 10, 10]}
                  for kind in ("PHONE_PRESENCE", "PHONE_CLASS_CONFLICT")]
        gate.mark_saved(events)
        self.assertEqual(gate.saved_count, 1)
        self.assertEqual(gate.eligible(events), [])
        self.assertEqual(AutoCaptureGate(0, 0).eligible(events), [])

    def test_global_interval_blocks_alternating_regions_only_after_success(self):
        clock = [0.0]
        gate = AutoCaptureGate(30, 10, clock=lambda: clock[0], min_interval_seconds=15)
        first = {"disagreement_type": "MAJOR_CLASS_CONFLICT", "region_bbox": [0, 0, 10, 10]}
        other = dict(first, region_bbox=[100, 100, 110, 110])
        self.assertEqual(gate.eligible([first]), [first])
        clock[0] = 1
        self.assertEqual(gate.eligible([other]), [other])  # failed/no save starts no timer
        gate.mark_saved([first])
        clock[0] = 15.9
        self.assertEqual(gate.eligible([other]), [])
        clock[0] = 16
        self.assertEqual(gate.eligible([other]), [other])
        self.assertEqual(gate.eligible([first]), [])  # regional cooldown still applies
        gate.mark_saved([])
        self.assertEqual(gate.saved_count, 1)
        clock[0] = 31
        self.assertEqual(gate.eligible([first]), [first])

    def test_global_interval_rejects_invalid_values(self):
        for interval in (-1, float("inf"), float("nan")):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                AutoCaptureGate(min_interval_seconds=interval)


def fake_image_writer(path, image):
    with Path(path).open("xb") as stream:
        stream.write(b"synthetic-image-fixture:" + str(image).encode())
    return True


class SnapshotTests(unittest.TestCase):
    def save(self, recorder, **options):
        return recorder.save(session_id="session_test", frame_id=7,
                             timestamp_utc="2026-12-07T12:00:00.000Z",
                             comparison="comparison-synthetic", original="original-synthetic", **options)

    def test_ephemeral_disabled_and_empty_auto_calls_have_zero_filesystem_effects(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "not-created"
            disabled = SnapshotCapture(root, enabled=False, image_writer=lambda *_: self.fail("writer called"))
            self.assertIsNone(self.save(disabled, manual=True))
            self.assertFalse(root.exists())
            enabled = SnapshotCapture(root, image_writer=fake_image_writer)
            self.assertIsNone(self.save(enabled))
            self.assertFalse(root.exists())

    def test_pair_and_event_record_share_frame_and_unique_capture_without_overwriting(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = SnapshotCapture(folder, image_writer=fake_image_writer)
            events = find_disagreements(results([detection()], [detection("bottle")], []))
            first = self.save(recorder, events=events)
            before = Path(first["comparison_path"]).read_bytes()
            second = self.save(recorder, events=events)
            self.assertNotEqual(first["comparison_path"], second["comparison_path"])
            self.assertEqual(Path(first["comparison_path"]).name,
                             f"capture_{first['capture_id']}_comparison.png")
            self.assertEqual(Path(first["original_path"]).name,
                             f"capture_{first['capture_id']}_original.png")
            self.assertEqual(Path(first["comparison_path"]).read_bytes(), before)
            self.assertTrue(Path(first["original_path"]).is_file())
            with Path(first["record_path"]).open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), len(events) * 2)
            self.assertTrue(all(row["session_id"] == "session_test" and row["frame_id"] == "7" for row in rows))
            self.assertEqual({row["capture_id"] for row in rows}, {first["capture_id"], second["capture_id"]})
            for row in rows:
                self.assertTrue((Path(folder) / row["comparison_screenshot_path"]).is_file())
                self.assertTrue((Path(folder) / row["original_frame_path"]).is_file())
                self.assertIsInstance(json.loads(row["involved_models"]), list)
                self.assertIsInstance(json.loads(row["involved_detection_boxes"]), list)

    def test_default_png_encoder_saves_only_explicit_synthetic_image_pair(self):
        try:
            import cv2
            import numpy as np
        except ImportError:
            self.skipTest("OpenCV/numpy unavailable; fake-writer behavior remains tested")
        with tempfile.TemporaryDirectory() as folder:
            original = np.full((24, 32, 3), 73, dtype=np.uint8)
            comparison = np.concatenate([original, original, original], axis=1)
            saved = SnapshotCapture(folder).save(
                session_id="synthetic_codec", frame_id=1,
                timestamp_utc="2026-12-07T12:00:00Z", comparison=comparison,
                original=original, manual=True,
            )
            self.assertEqual(cv2.imread(saved["comparison_path"]).shape, (24, 96, 3))
            self.assertEqual(cv2.imread(saved["original_path"]).shape, (24, 32, 3))
            self.assertTrue(np.array_equal(cv2.imread(saved["original_path"]), original))
            self.assertEqual(len(list(Path(folder).rglob("*.png"))), 2)

    def test_compact_names_work_in_a_long_benchmark_directory(self):
        with tempfile.TemporaryDirectory(prefix="fb_snapshot_long_") as folder:
            base = Path(folder).resolve()
            # The real project's data/.../benchmarks root is 171 characters.
            directory = base / ("x" * (171 - len(str(base)) - 1))
            self.assertEqual(len(str(directory)), 171)
            session_id = "a" * 32
            old_name = session_id + "_frame_1_" + "b" * 32 + "_comparison.png"
            self.assertGreaterEqual(len(str(directory / "screenshots" / old_name)), 260)

            def classic_windows_writer(path, image):
                # Exercise the regression on other platforms as well: the old
                # naming layout fails here; the compact complete UUID fits.
                if len(str(path.resolve())) >= 260:
                    raise FileNotFoundError(2, "classic Windows path limit", str(path))
                return fake_image_writer(path, image)

            saved = SnapshotCapture(directory, image_writer=classic_windows_writer).save(
                session_id=session_id, frame_id=1, timestamp_utc="2099-01-01T00:00:00Z",
                comparison="synthetic-comparison", original="synthetic-original", manual=True,
            )
            self.assertLess(len(saved["comparison_path"]), 260)
            self.assertTrue(Path(saved["comparison_path"]).is_file())
            with Path(saved["record_path"]).open(encoding="utf-8", newline="") as stream:
                recorded = next(csv.DictReader(stream))
            self.assertEqual(recorded["session_id"], session_id)
            self.assertEqual(recorded["frame_id"], "1")
            self.assertEqual(recorded["capture_id"], saved["capture_id"])

    def test_underlying_write_error_is_available_in_the_readable_capture_error(self):
        with tempfile.TemporaryDirectory() as folder:
            def denied(path, image):
                raise PermissionError(13, "synthetic image write denied", str(path))
            with self.assertRaises(SnapshotCaptureError) as caught:
                self.save(SnapshotCapture(folder, image_writer=denied), manual=True)
            self.assertIn("PermissionError", str(caught.exception))
            self.assertIn("synthetic image write denied", str(caught.exception))
            self.assertIsInstance(caught.exception.__cause__, PermissionError)
            self.assertEqual(list(Path(folder).rglob("*.png")), [])

    def test_manual_capture_is_recorded_without_disagreement_and_ignores_auto_gate_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            gate = AutoCaptureGate(max_captures=1, min_interval_seconds=15)
            event = {"disagreement_type": "X", "region_bbox": [0, 0, 1, 1]}
            gate.mark_saved([event])
            self.assertEqual(gate.eligible([event]), [])
            saved = self.save(SnapshotCapture(folder, image_writer=fake_image_writer), manual=True)
            with Path(saved["record_path"]).open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["disagreement_type"], "MANUAL")
            self.assertEqual(rows[0]["capture_mode"], "manual")

    def test_failed_first_or_second_image_cleans_new_pair_and_does_not_record_success(self):
        for failed_call in (1, 2):
            with self.subTest(failed_call=failed_call), tempfile.TemporaryDirectory() as folder:
                calls = [0]

                def broken(path, image):
                    calls[0] += 1
                    fake_image_writer(path, image)
                    return calls[0] != failed_call

                with self.assertRaises(SnapshotCaptureError):
                    self.save(SnapshotCapture(folder, image_writer=broken), manual=True)
                self.assertEqual(list(Path(folder).rglob("*.png")), [])
                self.assertEqual(list(Path(folder).glob("yolo_disagreements_*.csv")), [])

    def test_failed_capture_preserves_existing_record_history(self):
        with tempfile.TemporaryDirectory() as folder:
            recorder = SnapshotCapture(folder, image_writer=fake_image_writer)
            first = self.save(recorder, manual=True)
            record = Path(first["record_path"])
            before = record.read_bytes()
            original = Path(first["original_path"]).read_bytes()
            broken = SnapshotCapture(folder, image_writer=lambda *_: False)
            with self.assertRaises(SnapshotCaptureError):
                self.save(broken, manual=True)
            self.assertEqual(record.read_bytes(), before)
            self.assertEqual(Path(first["original_path"]).read_bytes(), original)

    def test_wrong_header_is_rejected_before_media_write(self):
        with tempfile.TemporaryDirectory() as folder:
            record = Path(folder) / "yolo_disagreements_2026-12-07.csv"
            record.write_bytes(b"old,header\nhistorical,data\n")
            recorder = SnapshotCapture(folder, image_writer=lambda *_: self.fail("unexpected media write"))
            with self.assertRaises(SnapshotCaptureError):
                self.save(recorder, manual=True)
            self.assertEqual(record.read_bytes(), b"old,header\nhistorical,data\n")
            self.assertFalse((Path(folder) / "screenshots").exists())

    def test_path_components_are_validated_before_creating_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "not-created"
            recorder = SnapshotCapture(root, image_writer=fake_image_writer)
            with self.assertRaises(ValueError):
                recorder.save(session_id="../escape", frame_id=1,
                              timestamp_utc="2026-12-07T12:00:00Z", comparison=None, original=None, manual=True)
            self.assertFalse(root.exists())

    def test_timestamp_utc_controls_record_partition(self):
        with tempfile.TemporaryDirectory() as folder:
            saved = SnapshotCapture(folder, image_writer=fake_image_writer).save(
                session_id="session", frame_id=1, timestamp_utc="2026-12-08T00:30:00+01:00",
                comparison="synthetic", original="synthetic", manual=True,
            )
            self.assertTrue(Path(saved["record_path"]).name.endswith("2026-12-07.csv"))
            with Path(saved["record_path"]).open(encoding="utf-8", newline="") as stream:
                self.assertEqual(next(csv.reader(stream)), RECORD_FIELDS)


if __name__ == "__main__":
    unittest.main()
