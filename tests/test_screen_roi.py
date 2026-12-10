"""Synthetic screen-candidate ROI tests; no camera, model, API or media I/O."""
from copy import deepcopy
import hashlib
import json
import unittest

import numpy as np

from data_collection.Camera.screen_roi import ScreenROISelector


def inputs(direction="left"):
    frame = np.zeros((240, 320, 3), np.uint8)
    digest = hashlib.sha256(frame.tobytes()).hexdigest()
    meta = {"session_id": "session", "frame_id": 4, "sample_id": "sample4", "timestamp_utc": "2026-12-07T00:00:00Z",
            "camera_status": "CONNECTED", "source_frame_sha256": digest, "frame_width": 320, "frame_height": 240}
    nose_x = .56 if direction == "left" else .76
    points = [(0, nose_x, .35), (7, .65, .35), (8, .67, .35)]
    pose = {"status": "OK", "pose_count": 1, "config": {"source_frame_id": 4, "source_session_id": "session",
            "source_frame_sha256": digest, "reliability_enabled": True, "pose_input": {"source_size": [320, 240]}},
            "landmarks": [{"landmark_id": identifier, "pose_index": 0, "x": x, "y": y,
                           "analysis_x": x, "analysis_y": y, "reliable": True,
                           "reliability_status": "RELIABLE", "reliability_reasons": [], "score_qualified": True}
                          for identifier, x, y in points]}
    yolo = {"model_name": "yolo26m.pt", "inference_status": "OK", "raw_detections": [
        {"class_name": "tv", "class_id": 62, "confidence": .79, "bbox_xyxy": [20, 40, 100, 120]},
        {"class_name": "laptop", "class_id": 63, "confidence": .9, "bbox_xyxy": [265, 40, 315, 120]}]}
    return frame, meta, yolo, pose


class ScreenROITests(unittest.TestCase):
    def test_left_direction_prioritizes_screen_on_apparent_forward_side(self):
        result = ScreenROISelector().observe(*inputs())
        self.assertEqual(result["status"], "CANDIDATES")
        self.assertEqual(result["head_direction"]["status"], "APPROXIMATE")
        self.assertLess(result["head_direction"]["vector_xy"][0], 0)
        self.assertEqual(result["rois"][0]["source_class"], "tv")
        self.assertEqual(result["rois"][0]["head_alignment"], "ALIGNED")
        self.assertEqual(result["rois"][1]["head_alignment"], "OPPOSED")
        self.assertFalse(result["head_direction"]["is_eye_gaze"])

    def test_right_direction_uses_same_coordinate_convention_without_side_swap(self):
        result = ScreenROISelector().observe(*inputs("right"))
        self.assertGreater(result["head_direction"]["vector_xy"][0], 0)
        self.assertEqual(result["rois"][0]["class_name"], "laptop")
        self.assertEqual(result["head_direction"]["supporting_landmark_ids"], [0, 7, 8])

    def test_low_confidence_tv_stays_tv_and_requires_review_at_eighty_percent(self):
        result = ScreenROISelector(min_confidence=.8).observe(*inputs())
        tv, laptop = result["rois"]
        self.assertEqual(tv["class_name"], "tv")
        self.assertTrue(tv["requires_ai_review"])
        self.assertFalse(tv["semantic_class_confirmed"])
        self.assertFalse(tv["is_working_area_confirmation"])
        self.assertFalse(laptop["requires_ai_review"])
        values = list(inputs()); values[2]["raw_detections"][0]["confidence"] = .80
        self.assertFalse(ScreenROISelector(min_confidence=.8).observe(*values)["rois"][0]["requires_ai_review"])

    def test_default_review_threshold_is_ninety_percent_with_strict_boundary(self):
        values=list(inputs());values[2]["raw_detections"][0]["confidence"]=.85
        self.assertTrue(ScreenROISelector().observe(*values)["rois"][0]["requires_ai_review"])
        values[2]["raw_detections"][0]["confidence"]=.9
        self.assertFalse(ScreenROISelector().observe(*values)["rois"][0]["requires_ai_review"])

    def test_roi_padding_is_dynamic_and_clipped_to_source_edges(self):
        result = ScreenROISelector(padding=.5).observe(*inputs())
        self.assertEqual(result["rois"][0]["roi_xyxy"], [0, 0, 140, 160])
        self.assertEqual(result["rois"][0]["detection_bbox_xyxy"], [20., 40., 100., 120.])
        for roi in result["rois"]:
            self.assertLessEqual(roi["roi_xyxy"][2], 320)
            self.assertLessEqual(roi["roi_xyxy"][3], 240)

    def test_frontal_nose_between_ears_does_not_invent_downward_gaze(self):
        values = list(inputs()); point = values[3]["landmarks"][0]
        point.update(x=.66, analysis_x=.66, y=.4, analysis_y=.4)
        result = ScreenROISelector().observe(*values)
        self.assertEqual(result["head_direction"]["status"], "UNKNOWN")
        self.assertIsNone(result["head_direction"]["vector_xy"])
        self.assertEqual({roi["head_alignment"] for roi in result["rois"]}, {"UNKNOWN"})

    def test_one_reliable_ear_is_explicitly_approximate_single_support(self):
        values = list(inputs()); values[3]["landmarks"][2]["reliable"] = False
        result = ScreenROISelector().observe(*values)
        self.assertEqual(result["head_direction"]["status"], "APPROXIMATE")
        self.assertEqual(result["head_direction"]["reliability"], "SINGLE_EAR_SUPPORT")

    def test_missing_or_unreliable_head_keeps_current_screen_candidates_unaligned(self):
        for alteration in ("missing", "unreliable", "out_of_bounds", "duplicate"):
            values = list(inputs())
            if alteration == "missing": values[3]["landmarks"] = []
            elif alteration == "unreliable": values[3]["landmarks"][0]["reliability_status"] = "UNKNOWN"
            elif alteration == "out_of_bounds": values[3]["landmarks"][0]["analysis_x"] = -1
            else: values[3]["landmarks"].append(deepcopy(values[3]["landmarks"][0]))
            with self.subTest(alteration=alteration):
                result = ScreenROISelector().observe(*values)
                self.assertEqual(result["head_direction"]["status"], "UNKNOWN")
                self.assertEqual(len(result["rois"]), 2)
                self.assertTrue(next(x for x in result["rois"] if x["source_class"] == "tv")["requires_ai_review"])

    def test_stale_pose_frame_session_pixels_and_dimensions_do_not_guide_roi(self):
        for field, wrong in (("source_frame_id", 3), ("source_frame_id", 4.), ("source_session_id", "other"),
                             ("source_frame_sha256", "bad"), ("reliability_enabled", False)):
            values = list(inputs()); values[3]["config"][field] = wrong
            with self.subTest(field=field):
                result = ScreenROISelector().observe(*values)
                self.assertEqual(result["head_direction"]["status"], "UNKNOWN")
                self.assertTrue(all(x["head_alignment"] == "UNKNOWN" for x in result["rois"]))
        values = list(inputs()); values[3]["config"]["pose_input"]["source_size"] = [640, 480]
        self.assertEqual(ScreenROISelector().observe(*values)["head_direction"]["status"], "UNKNOWN")

    def test_ambiguous_people_or_camera_motion_has_no_direction(self):
        for field in ("pose_count", "scene_ambiguity", "camera_motion_status"):
            values = list(inputs())
            if field == "pose_count": values[3][field] = 2
            elif field == "scene_ambiguity": values[3]["config"][field] = "multiple_people"
            else: values[1][field] = "CAMERA_MOTION_SUSPECTED"
            self.assertEqual(ScreenROISelector().observe(*values)["head_direction"]["status"], "UNKNOWN")

    def test_invalid_boxes_scores_and_non_screen_classes_do_not_create_rois(self):
        values = list(inputs()); values[2]["raw_detections"] = [
            {"class_name": "tv", "confidence": .5, "bbox_xyxy": [5, 5, 4, 20]},
            {"class_name": "tv", "confidence": float("nan"), "bbox_xyxy": [1, 1, 30, 30]},
            {"class_name": "tv", "confidence": .5, "bbox_xyxy": [-1, 1, 30, 30]},
            {"class_name": "bottle", "confidence": .9, "bbox_xyxy": [1, 1, 30, 30]}]
        result = ScreenROISelector().observe(*values)
        self.assertEqual(result["status"], "NO_SCREEN_DETECTIONS")
        self.assertEqual(result["rois"], [])

    def test_invalid_current_frame_camera_or_yolo_source_never_uses_old_boxes(self):
        values = list(inputs()); values[1]["camera_status"] = "DISCONNECTED"
        self.assertEqual(ScreenROISelector().observe(*values)["rois"], [])
        values = list(inputs()); values[2]["frame_id"] = 2
        self.assertEqual(ScreenROISelector().observe(*values)["rois"], [])
        values = list(inputs()); values[2]["inference_status"] = "SKIPPED"
        self.assertEqual(ScreenROISelector().observe(*values)["rois"], [])
        values = list(inputs()); values[1]["source_frame_sha256"] = "wrong"
        self.assertEqual(ScreenROISelector().observe(*values)["rois"], [])
        self.assertEqual(ScreenROISelector().observe(None, {}, {}, {})["status"], "UNAVAILABLE")

    def test_no_detection_does_not_fabricate_projected_screen_region(self):
        values = list(inputs()); values[2]["raw_detections"] = []
        result = ScreenROISelector().observe(*values)
        self.assertEqual(result["rois"], [])
        self.assertEqual(result["status"], "NO_SCREEN_DETECTIONS")
        self.assertEqual(result["head_roi"]["status"], "APPROXIMATE_CONTEXT")
        self.assertNotEqual(result["head_roi"]["roi_xyxy"], None)
        self.assertEqual(result["head_roi"]["scope"], "head_direction_context")

    def test_head_forward_context_is_dynamic_clipped_and_has_current_identity(self):
        left = ScreenROISelector().observe(*inputs("left"))["head_roi"]
        right = ScreenROISelector().observe(*inputs("right"))["head_roi"]
        self.assertEqual(left["status"], "APPROXIMATE_CONTEXT")
        self.assertLess(left["roi_xyxy"][2], right["roi_xyxy"][0])
        for context in (left, right):
            self.assertEqual(context["session_id"], "session")
            self.assertEqual(context["frame_id"], 4)
            self.assertEqual(context["sample_id"], "sample4")
            self.assertTrue(context["source_boundary_clipped"])
            self.assertFalse(context["field_of_view_is_calibrated"])
            self.assertFalse(context["is_working_area_confirmation"])
            self.assertTrue(all(0 <= x <= 320 and 0 <= y <= 240 for x, y in context["polygon_xy"]))

    def test_ambiguous_stale_or_missing_head_has_no_invented_context_region(self):
        for alteration in ("missing", "frontal", "stale"):
            values = list(inputs())
            if alteration == "missing": values[3]["landmarks"] = []
            elif alteration == "frontal": values[3]["landmarks"][0].update(x=.66, analysis_x=.66)
            else: values[3]["config"]["source_frame_id"] = 2
            with self.subTest(alteration=alteration):
                context = ScreenROISelector().observe(*values)["head_roi"]
                self.assertEqual(context["status"], "UNKNOWN")
                self.assertIsNone(context["roi_xyxy"])
                self.assertEqual(context["polygon_xy"], [])

    def test_head_context_extent_and_cone_are_configurable_without_fixed_scene_coordinates(self):
        narrow = ScreenROISelector(head_cone_half_angle_degrees=15, head_extent_fraction=.2).observe(*inputs())["head_roi"]
        wider = ScreenROISelector(head_cone_half_angle_degrees=35, head_extent_fraction=.5).observe(*inputs())["head_roi"]
        self.assertGreater(wider["extent_pixels"], narrow["extent_pixels"])
        self.assertLess(wider["roi_xyxy"][0], narrow["roi_xyxy"][0])
        self.assertEqual(narrow["origin_xy"], wider["origin_xy"])

    def test_all_screen_aliases_and_unknown_direction_are_supported(self):
        for name in ("tv", "laptop", "monitor", "computer monitor", "screen", "display"):
            values = list(inputs()); values[2]["raw_detections"] = [dict(values[2]["raw_detections"][0], class_name=name)]
            values[3] = None
            with self.subTest(name=name):
                result = ScreenROISelector().observe(*values)
                self.assertEqual(result["rois"][0]["class_name"], name)
                self.assertEqual(result["rois"][0]["head_alignment"], "UNKNOWN")

    def test_inputs_preserved_and_output_json_has_current_identity(self):
        values = list(inputs()); before = deepcopy(values[1:])
        pixels = values[0].copy()
        result = ScreenROISelector().observe(*values)
        self.assertEqual(values[1:], before)
        np.testing.assert_array_equal(values[0], pixels)
        json.dumps(result, allow_nan=False)
        for roi in result["rois"]:
            self.assertEqual(roi["frame_id"], 4)
            self.assertEqual(roi["session_id"], "session")
            self.assertEqual(roi["source_frame_sha256"], values[1]["source_frame_sha256"])

    def test_invalid_configuration_is_rejected(self):
        for options in ({"min_confidence": 0}, {"min_confidence": float("nan")}, {"padding": -1},
                        {"max_angle_degrees": 90}, {"min_direction_pixels": 0}, {"frontal_ear_span_ratio": 2},
                        {"head_cone_half_angle_degrees": 90}, {"head_extent_fraction": 0}):
            with self.subTest(options=options), self.assertRaises(ValueError): ScreenROISelector(**options)


if __name__ == "__main__":
    unittest.main()
