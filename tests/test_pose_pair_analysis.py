"""Controlled-pair differences and reports use synthetic points, never a camera."""
from copy import deepcopy
import math
import unittest

from data_collection.Camera.pose_pair_analysis import (
    CaptureGate, JOINTS, PairSummary, disagreement_metrics, evaluate_pair_ground_truth, render_report,
)


def observation(*, status="OK", identifier=15, x=.25, y=.5, reliable=True, analysis=True):
    points = [] if status != "OK" else [{"pose_index": 0, "landmark_id": identifier,
        "x": x, "y": y, "z": -.1, "visibility": .9, "presence": .95,
        "reliable": reliable, "reliability_status": "RELIABLE" if reliable else "UNKNOWN"}]
    if points and analysis:
        points[0].update(analysis_x=x if reliable else None, analysis_y=y if reliable else None)
    return {"status": status, "model_name": "synthetic.task", "landmarks": points}


def branch(**kwargs):
    value = observation(**kwargs)
    return {"raw": deepcopy(value), "filtered": deepcopy(value),
            "inference_ms": 20., "processing_ms": 22.}


def frame(number=1, *, eligible=True, full=None, heavy=None, scenario="typing"):
    branches = {"full": full or branch(), "heavy": heavy or branch()}
    return {"session_id": "synthetic_session", "frame_id": number,
        "timestamp_utc": f"2026-12-07T12:00:{number % 60:02d}Z", "camera_status": "CONNECTED",
        "comparison_eligible": eligible, "frame_width": 320, "frame_height": 240,
        "branches": branches, "shared_crop": {"fallback_reason": ""},
        "shared_preprocess_ms": 10., "pair_processing_ms": 54., "processing_fps": 5.,
        "config": {"scenario": scenario},
        "disagreement": disagreement_metrics(branches, 320, 240) if eligible else {}}


class PairDisagreementTests(unittest.TestCase):
    def test_distances_are_same_joint_original_pixels_and_do_not_mutate_inputs(self):
        branches = {"full": branch(), "heavy": branch(x=.275)}
        before = deepcopy(branches)
        result = disagreement_metrics(branches, 320, 240, position_threshold_px=7.)
        wrist = next(item for item in result["joints"] if item["landmark_id"] == 15)
        self.assertEqual(wrist["full_raw_xy_px"], [80., 120.])
        self.assertAlmostEqual(wrist["raw_distance_px"], 8.)
        self.assertAlmostEqual(wrist["filtered_distance_px"], 8.)
        self.assertTrue(result["trigger"])
        self.assertFalse(wrist["acceptance_mismatch"])
        self.assertTrue(result["difference_only_not_accuracy"])
        self.assertEqual(branches, before)

    def test_rejected_raw_disagreement_is_kept_separate_from_accepted_positions(self):
        branches = {"full": branch(reliable=False), "heavy": branch(x=.5, reliable=False)}
        result = disagreement_metrics(branches, 320, 240, 20)
        wrist = result["joints"][4]
        self.assertEqual(wrist["raw_distance_px"], 80.)
        self.assertIsNone(wrist["filtered_distance_px"])
        self.assertFalse(wrist["full_accepted"])
        self.assertEqual(wrist["reasons"], ["raw_position_difference"])

    def test_no_pose_is_measured_absence_but_model_failure_is_not_disagreement(self):
        for status in ("NO_POSE", "ERROR", "NOT_RUN", "UNAVAILABLE"):
            with self.subTest(status=status):
                branches = {"full": branch(), "heavy": branch(status=status)}
                result = disagreement_metrics(branches, 320, 240)
                wrist = result["joints"][4]
                self.assertIsNone(wrist["raw_distance_px"])
                self.assertTrue(wrist["acceptance_mismatch"])
                self.assertEqual(result["trigger"], status == "NO_POSE")
                self.assertEqual(result["model_failures"], [] if status == "NO_POSE" else ["heavy"])

    def test_missing_nan_duplicate_ids_and_anatomical_sides_do_not_become_zero_distance(self):
        branches = {"full": branch(identifier=15), "heavy": branch(identifier=16)}
        result = disagreement_metrics(branches, 320, 240)
        self.assertIsNone(result["joints"][4]["raw_distance_px"])
        self.assertIsNone(result["joints"][5]["raw_distance_px"])
        self.assertTrue(result["trigger"])
        branches["heavy"] = branch(x=float("nan"))
        self.assertIsNone(disagreement_metrics(branches, 320, 240)["joints"][4]["raw_distance_px"])
        branches["heavy"] = branch()
        branches["heavy"]["raw"]["landmarks"] *= 2
        self.assertIsNone(disagreement_metrics(branches, 320, 240)["joints"][4]["raw_distance_px"])

    def test_explicit_missing_analysis_does_not_fall_back_to_rejected_raw_coordinate(self):
        branches = {"full": branch(), "heavy": branch()}
        branches["heavy"]["filtered"]["landmarks"][0]["analysis_x"] = None
        result = disagreement_metrics(branches, 320, 240)
        self.assertTrue(result["joints"][4]["acceptance_mismatch"])
        self.assertFalse(result["joints"][4]["heavy_accepted"])

    def test_outside_raw_coordinates_are_not_clamped_and_threshold_is_strict(self):
        branches = {"full": branch(x=1.1), "heavy": branch(x=.1)}
        result = disagreement_metrics(branches, 320, 240, 20)
        self.assertAlmostEqual(result["joints"][4]["raw_distance_px"], 320.)
        self.assertFalse(result["joints"][4]["full_accepted"])
        branches = {"full": branch(x=.25), "heavy": branch(x=.3125)}
        self.assertFalse(disagreement_metrics(branches, 320, 240, 20)["trigger"])

    def test_invalid_dimensions_and_threshold_are_rejected(self):
        for dimensions, threshold in (((320, 0), 20), ((True, 240), 20), ((320, 240), -1),
                                      ((320, 240), math.inf), ((320, 240), True)):
            with self.subTest(dimensions=dimensions, threshold=threshold), self.assertRaises(ValueError):
                disagreement_metrics({}, *dimensions, threshold)


class PairCaptureGateTests(unittest.TestCase):
    def test_failed_attempt_does_not_consume_limit_cooldown_and_success_does(self):
        gate = CaptureGate(interval_seconds=5, max_captures=2, clock=lambda: 0.)
        self.assertTrue(gate.allowed())
        # Failed write calls no mark_saved; retry is still permitted.
        self.assertEqual(gate.saved_count, 0)
        self.assertTrue(gate.allowed(0))
        gate.mark_saved(0)
        self.assertFalse(gate.allowed(4.99))
        self.assertFalse(gate.allowed(-1))
        with self.assertRaises(ValueError):
            gate.mark_saved(4.)
        self.assertTrue(gate.allowed(5.))
        gate.mark_saved(5.)
        self.assertFalse(gate.allowed(1000.))
        self.assertEqual(gate.saved_count, 2)

    def test_zero_cap_and_invalid_settings(self):
        self.assertFalse(CaptureGate(max_captures=0).allowed())
        for options in ({"interval_seconds": -1}, {"interval_seconds": math.nan},
                        {"max_captures": -1}, {"max_captures": 1.5}, {"max_captures": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                CaptureGate(**options)


class PairSummaryTests(unittest.TestCase):
    def test_missing_roi_failure_and_no_pose_keep_both_coverage_denominators(self):
        summary = PairSummary()
        summary.add(frame(1))
        summary.add(frame(2, full=branch(status="ERROR")))
        summary.add(frame(3, eligible=False, full=branch(status="NOT_RUN"), heavy=branch(status="NOT_RUN")))
        report = summary.to_dict(elapsed_seconds=1.)
        self.assertEqual((report["source_frames"], report["eligible_frames"]), (3, 2))
        full = report["branches"]["full"]["joints"]["left_wrist"]
        heavy = report["branches"]["heavy"]["joints"]["left_wrist"]
        self.assertAlmostEqual(full["source_frame_acceptance_rate"], 1 / 3)
        self.assertEqual(full["eligible_frame_acceptance_rate"], .5)
        self.assertEqual(heavy["eligible_frame_acceptance_rate"], 1.)
        self.assertEqual(report["model_fault_frames"], 1)
        self.assertEqual(report["overall_fps"], 3.)
        self.assertEqual(report["source_loop_fps"], 3.)
        self.assertEqual(report["eligible_output_fps"], 2.)
        self.assertEqual(report["paired_success_frames"], 1)
        self.assertEqual(report["paired_success_output_fps"], 1.)
        self.assertEqual(report["scenario_counts"], {"typing": 3})
        self.assertEqual(report["eligible_scenario_counts"], {"typing": 2})

    def test_exact_percentiles_complete_cost_and_output_fps_are_distinct(self):
        summary = PairSummary()
        for number in range(1, 101):
            value = frame(number)
            for branch_value in value["branches"].values():
                branch_value.update(inference_ms=float(number), processing_ms=float(number))
            summary.add(value)
        result = summary.to_dict()
        latency = result["branches"]["full"]["latency_ms"]
        self.assertEqual(latency["inference"], {"count": 100, "mean": 50.5, "median": 50.5, "p95": 95., "p99": 99.})
        self.assertEqual(latency["complete"]["mean"], 60.5)
        self.assertEqual(result["overall_fps"], 5.)
        self.assertEqual(result["joints"]["left_wrist"]["raw_distance_px"]["mean"], 0.)

    def test_disconnected_frames_and_missing_timings_are_not_fabricated_zeros(self):
        summary = PairSummary()
        value = {"session_id": "s", "frame_id": None, "camera_status": "DISCONNECTED"}
        summary.add(value)
        result = summary.to_dict()
        self.assertEqual((result["total_samples"], result["source_frames"], result["eligible_frames"]), (1, 0, 0))
        self.assertIsNone(result["branches"]["full"]["latency_ms"]["inference"]["mean"])
        self.assertIsNone(result["branches"]["full"]["joints"]["left_wrist"]["source_frame_acceptance_rate"])
        self.assertIsNone(result["overall_fps"])

    def test_no_roi_placeholder_costs_cannot_dilute_pose_latency_and_errors_are_separate(self):
        summary = PairSummary()
        real = frame(1)
        real["branches"]["full"].update(inference_ms=80., processing_ms=82.)
        real["branches"]["heavy"].update(inference_ms=100., processing_ms=102.)
        summary.add(real)
        no_roi = frame(2, eligible=False, full=branch(status="NOT_RUN"), heavy=branch(status="NOT_RUN"))
        for value in no_roi["branches"].values():
            value.update(inference_ms=None, processing_ms=.01, complete_ms=15.)
        summary.add(no_roi)
        failed = frame(3, full=branch(status="ERROR"))
        failed["branches"]["full"].update(inference_ms=5., processing_ms=6.)
        failed["branches"]["heavy"].update(inference_ms=100., processing_ms=102.)
        summary.add(failed)
        result = summary.to_dict()
        full, heavy = result["branches"]["full"], result["branches"]["heavy"]
        self.assertEqual(full["latency_ms"]["inference"]["count"], 1)
        self.assertEqual(full["latency_ms"]["inference"]["mean"], 80.)
        self.assertEqual(full["latency_ms"]["complete"]["mean"], 92.)
        self.assertEqual(heavy["latency_ms"]["inference"]["count"], 2)
        self.assertEqual(heavy["latency_ms"]["inference"]["mean"], 100.)
        self.assertEqual(full["attempt_latency_ms"]["inference"]["count"], 2)
        self.assertEqual(full["attempt_latency_ms"]["inference"]["mean"], 42.5)
        for value in (full, heavy):
            self.assertEqual(value["paired_success_latency_ms"]["processing"]["count"], 1)
        self.assertEqual(full["paired_success_latency_ms"]["complete"]["mean"], 92.)
        self.assertEqual(heavy["paired_success_latency_ms"]["complete"]["mean"], 112.)

    def test_no_pose_is_real_inference_and_remains_in_matched_latency_sample(self):
        summary = PairSummary()
        summary.add(frame(full=branch(status="NO_POSE"), heavy=branch(status="NO_POSE")))
        result = summary.to_dict()
        for value in result["branches"].values():
            self.assertEqual(value["latency_ms"]["inference"]["count"], 1)
            self.assertEqual(value["paired_success_latency_ms"]["inference"]["count"], 1)

    def test_duplicate_frame_rejected_and_multiple_sessions_do_not_fake_combined_fps(self):
        summary = PairSummary()
        summary.add(frame())
        with self.assertRaises(ValueError):
            summary.add(frame())
        other = frame()
        other["session_id"] = "second_session"
        summary.add(other)
        self.assertIsNone(summary.to_dict()["overall_fps"])
        self.assertEqual(summary.to_dict()["recorded_session_fps"], {"synthetic_session": 5., "second_session": 5.})

    def test_reports_no_accuracy_without_gt_and_separates_gt_policies_when_present(self):
        summary = PairSummary()
        summary.add(frame())
        values = summary.to_dict()
        report = render_report(values)
        self.assertIn("没有 Ground Truth", report)
        self.assertIn("定位误差、可见关节覆盖率和遮挡错误接受率均未测量", report)
        self.assertIn("不是各方案单独运行的 FPS", report)
        self.assertIn("提示标签不等于人工确认动作已经完成", report)
        rows = [{"variant": "full_crop_reliability", "policy": "reliable", "landmark_name": "left_wrist",
                 "coverage": .5, "mean_pixel_error": 3., "p95_pixel_error": 5., "invisible_output_rate": 0.}]
        report = render_report(values, rows)
        self.assertIn("50.0%", report)
        self.assertIn("3.00／5.00", report)
        self.assertNotIn("未取得匹配的人工标注", report)


class PairGroundTruthTests(unittest.TestCase):
    @staticmethod
    def gt(number=1, *, visibility="visible", x=80, y=120, revision=1):
        return {"session_id": "synthetic_session", "frame_id": number, "landmark_id": 15,
                "frame_width": 320, "frame_height": 240, "visibility": visibility,
                "x_px": x if visibility == "visible" else None,
                "y_px": y if visibility == "visible" else None, "revision": revision}

    @staticmethod
    def aggregate(rows, *, variant="full_crop_reliability", policy="reliable"):
        return next(row for row in rows if row["variant"] == variant and row["policy"] == policy and row["landmark_id"] == -1)

    def test_false_acceptance_combines_visible_large_errors_and_occluded_outside_gt(self):
        frames = [frame(number) for number in range(1, 6)]
        labels = [self.gt(1), self.gt(2, x=0), self.gt(3, visibility="occluded"),
                  self.gt(4, visibility="out_of_frame"), self.gt(5, visibility="uncertain")]
        rows = evaluate_pair_ground_truth(frames, labels, error_threshold_px=20.)
        result = self.aggregate(rows)
        self.assertEqual(result["accepted_certain_gt_count"], 4)
        self.assertEqual(result["accepted_visible_count"], 2)
        self.assertEqual(result["accepted_visible_large_error_count"], 1)
        self.assertEqual(result["false_accepted_count"], 3)
        self.assertEqual(result["false_acceptance_rate"], .75)
        self.assertEqual(result["visible_large_error_acceptance_rate"], .5)
        self.assertEqual(result["occluded_acceptance_rate"], 1.)
        self.assertEqual(result["out_of_frame_acceptance_rate"], 1.)
        self.assertEqual(result["coverage"], 1.)
        joint = next(row for row in rows if row["variant"] == "full_crop_reliability" and
                     row["policy"] == "reliable" and row["landmark_id"] == 15)
        self.assertEqual(joint["false_acceptance_rate"], result["false_acceptance_rate"])

    def test_rejection_reduces_coverage_and_never_changes_raw_error_evidence(self):
        frames = [frame(1), frame(2, full=branch(reliable=False))]
        rows = evaluate_pair_ground_truth(frames, [self.gt(1), self.gt(2, x=0)], error_threshold_px=20.)
        accepted, raw = self.aggregate(rows), self.aggregate(rows, policy="raw")
        self.assertEqual((accepted["coverage"], accepted["false_acceptance_rate"]), (.5, 0.))
        self.assertEqual((raw["coverage"], raw["false_acceptance_rate"]), (1., .5))
        self.assertEqual(raw["mean_pixel_error"], 40.)
        self.assertEqual(accepted["mean_pixel_error"], 0.)

    def test_no_gt_no_accepted_gt_and_uncertain_gt_are_not_zero_error_claims(self):
        self.assertEqual(evaluate_pair_ground_truth([frame()], []), [])
        self.assertEqual(evaluate_pair_ground_truth([frame()], [self.gt(visibility="uncertain")]), [])
        rows = evaluate_pair_ground_truth([frame(full=branch(status="NO_POSE"))], [self.gt()])
        value = self.aggregate(rows)
        self.assertEqual(value["coverage"], 0.)
        self.assertIsNone(value["false_acceptance_rate"])
        self.assertIsNone(value["visible_large_error_acceptance_rate"])
        self.assertIsNone(value["occluded_acceptance_rate"])

    def test_latest_revision_duplicate_prediction_and_strict_tolerance(self):
        value = frame()
        labels = [self.gt(visibility="occluded"), self.gt(x=60, revision=2)]
        rows = evaluate_pair_ground_truth([value, deepcopy(value)], labels, error_threshold_px=20.)
        result = self.aggregate(rows)
        self.assertEqual(result["visible_gt_count"], 1)
        self.assertEqual(result["invisible_gt_count"], 0)
        self.assertEqual(result["accepted_certain_gt_count"], 1)
        self.assertEqual(result["false_acceptance_rate"], 0.)  # Exactly 20 px is within the stated tolerance.
        conflict = deepcopy(value)
        conflict["branches"]["full"]["filtered"]["landmarks"][0]["x"] = .5
        with self.assertRaises(ValueError):
            evaluate_pair_ground_truth([value, conflict], labels)

    def test_invalid_threshold_rejected(self):
        for threshold in (-1, math.nan, True):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                evaluate_pair_ground_truth([], [], threshold)

    def test_nonfinite_or_fractional_external_gt_cannot_create_false_zero_error(self):
        for changes in ({"x_px": math.nan}, {"x_px": 321}, {"landmark_id": 15.9}, {"frame_id": 1.2}):
            label = self.gt()
            label.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate_pair_ground_truth([frame()], [label])


if __name__ == "__main__":
    unittest.main()
