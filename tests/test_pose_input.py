"""Synthetic coordinate/crop tests; no camera, model downloads or saved media."""
from copy import deepcopy
import unittest

import numpy as np

from data_collection.Camera.pose_input import prepare_pose_input, map_pose_to_frame


def detection(box=(80, 40, 240, 200), *, confidence=0.9, name="person"):
    return {"class_id": 0 if name == "person" else 39, "class_name": name,
            "confidence": confidence, "bbox_xyxy": list(box)}


def yolo(*boxes, status="OK"):
    return {"inference_status": status, "raw_detections": list(boxes) if status == "OK" else None}


def pose(x=0.5, y=0.5):
    return {"status": "OK", "model_name": "synthetic.task", "config": {},
            "landmarks": [{"landmark_id": 15, "landmark_name": "left_wrist", "pose_index": 0,
                           "x": x, "y": y, "z": -0.1, "world_x": 0.05, "world_y": -0.5,
                           "world_z": 0.25, "visibility": 0.9, "presence": 0.8,
                           "reliable": True, "score_qualified": True, "missing_reason": ""}]}


class PoseInputTests(unittest.TestCase):
    def setUp(self):
        # Different channels and positions prove a crop has not been stretched,
        # transposed or mirrored. No synthetic frame is persisted.
        self.frame = np.arange(240 * 320 * 3, dtype=np.uint32).reshape((240, 320, 3)).astype(np.uint8)

    def test_default_full_frame_is_an_independent_unchanged_copy(self):
        pixels, metadata = prepare_pose_input(self.frame, None)
        np.testing.assert_array_equal(pixels, self.frame)
        pixels[0, 0] = 0
        self.assertFalse(np.array_equal(pixels, self.frame))
        self.assertEqual(metadata["actual_mode"], "full_frame")
        self.assertEqual(metadata["roi_xyxy"], [0, 0, 320, 240])
        self.assertFalse(metadata["input_was_resized"])
        self.assertFalse(metadata["mirrored"])
        self.assertTrue(metadata["no_extra_crop_truncation"])
        self.assertFalse(metadata["extremities_containment_guaranteed"])

    def test_dynamic_non_square_crop_uses_current_pixels_without_resize(self):
        pixels, metadata = prepare_pose_input(self.frame, yolo(detection((100, 80, 220, 180))),
                                               mode="person_crop", padding=0.25)
        self.assertEqual(metadata["roi_xyxy"], [70, 55, 250, 205])
        self.assertEqual(metadata["input_size"], [180, 150])
        np.testing.assert_array_equal(pixels, self.frame[55:205, 70:250])
        self.assertFalse(np.shares_memory(pixels, self.frame))

    def test_non_square_coordinate_mapping_and_round_trip_preserve_raw_fields(self):
        _, metadata = prepare_pose_input(self.frame, yolo(detection((100, 80, 220, 180))),
                                          mode="person_crop", padding=0.25)
        original = pose(0.2, 0.8)
        before = deepcopy(original)
        result = map_pose_to_frame(original, metadata)
        point = result["landmarks"][0]
        self.assertAlmostEqual(point["x"] * 320, 70 + 0.2 * 180)
        self.assertAlmostEqual(point["y"] * 240, 55 + 0.8 * 150)
        self.assertAlmostEqual((point["x"] * 320 - 70) / 180, 0.2)
        self.assertAlmostEqual((point["y"] * 240 - 55) / 150, 0.8)
        self.assertEqual((point["model_x"], point["model_y"], point["model_z"]), (0.2, 0.8, -0.1))
        self.assertEqual(point["z"], -0.1)
        self.assertAlmostEqual(point["image_z"], -0.1 * 180 / 320)
        for key in ("world_x", "world_y", "world_z", "visibility", "presence", "score_qualified", "reliable"):
            self.assertEqual(point[key], before["landmarks"][0][key])
        self.assertEqual(original, before)
        self.assertNotIn("coordinates_mapped", metadata)
        self.assertTrue(result["config"]["pose_input"]["coordinates_mapped"])

    def test_full_frame_mapping_is_identity_even_at_normalized_boundaries(self):
        _, metadata = prepare_pose_input(self.frame, None)
        for x, y in ((0.0, 0.0), (1.0, 1.0), (0.123, 0.789)):
            mapped = map_pose_to_frame(pose(x, y), metadata)["landmarks"][0]
            self.assertAlmostEqual(mapped["x"], x)
            self.assertAlmostEqual(mapped["y"], y)
            self.assertFalse(mapped["crop_boundary_suspected"])

    def test_no_stale_or_ambiguous_box_is_used(self):
        fixtures = ((None, "current_yolo_unavailable"),
                    (yolo(detection(), status="SKIPPED"), "current_yolo_unavailable"),
                    (yolo(detection(), status="ERROR"), "current_yolo_unavailable"),
                    (yolo(), "no_person"),
                    (yolo(detection(), detection((5, 5, 80, 220))), "multiple_people"),
                    (yolo(detection(confidence=0.4)), "person_low_confidence"),
                    (yolo(detection((140, 100, 150, 130))), "person_box_too_small"))
        for output, reason in fixtures:
            with self.subTest(reason=reason):
                pixels, metadata = prepare_pose_input(self.frame, output, mode="person_crop")
                self.assertEqual(metadata["actual_mode"], "full_frame")
                self.assertEqual(metadata["fallback_reason"], reason)
                np.testing.assert_array_equal(pixels, self.frame)

    def test_invalid_box_and_scores_fall_back_without_clamping_fake_evidence(self):
        for box in ((-2, 10, 200, 220), (100, 10, 100, 220), (0, 0, 321, 240),
                    (float("nan"), 10, 200, 220)):
            with self.subTest(box=box):
                _, metadata = prepare_pose_input(self.frame, yolo(detection(box)), mode="person_crop")
                self.assertEqual(metadata["fallback_reason"], "person_box_invalid")
        for confidence in (None, float("inf"), 1.2, True):
            with self.subTest(confidence=confidence):
                _, metadata = prepare_pose_input(self.frame, yolo(detection(confidence=confidence)), mode="person_crop")
                self.assertEqual(metadata["fallback_reason"], "person_low_confidence")

    def test_padding_contains_nearby_extended_hand_but_does_not_claim_guarantee(self):
        _, metadata = prepare_pose_input(self.frame, yolo(detection((100, 80, 220, 180))),
                                          mode="person_crop", padding=0.35)
        left, top, right, bottom = metadata["roi_xyxy"]
        # Synthetic hand 25px beyond the current person box is retained by padding.
        self.assertLess(left, 75)
        self.assertGreater(right, 245)
        self.assertFalse(metadata["extremities_containment_guaranteed"])
        self.assertFalse(metadata["no_extra_crop_truncation"])
        self.assertIn("person_box_padding_cannot_guarantee_extended_or_occluded_hands", metadata["warnings"])
        self.assertEqual((top, bottom), (45, 215))

    def test_clipped_padding_is_reported_and_full_image_fallback_is_explicit(self):
        _, metadata = prepare_pose_input(self.frame, yolo(detection((1, 20, 160, 220))), mode="person_crop")
        self.assertEqual(metadata["actual_mode"], "person_crop")
        self.assertEqual(metadata["clipped_sides"], ["left", "top", "bottom"])
        self.assertIn("person_box_touches_source_boundary", metadata["warnings"])
        _, metadata = prepare_pose_input(self.frame, yolo(detection((20, 10, 300, 230))), mode="person_crop")
        self.assertEqual(metadata["actual_mode"], "full_frame")
        self.assertEqual(metadata["fallback_reason"], "expanded_box_covers_full_frame")

    def test_crop_boundary_and_outside_input_are_exposed_without_coordinate_fabrication(self):
        _, metadata = prepare_pose_input(self.frame, yolo(detection((100, 80, 220, 180))),
                                          mode="person_crop", padding=0.25)
        for x in (0.0, 1.0, -0.2):
            mapped = map_pose_to_frame(pose(x, 0.5), metadata)["landmarks"][0]
            self.assertTrue(mapped["crop_boundary_suspected"])
            self.assertEqual(mapped["model_x"], x)
            self.assertAlmostEqual(mapped["x"], (70 + x * 180) / 320)
        original = pose(None, None)
        original["landmarks"][0]["z"] = None
        mapped = map_pose_to_frame(original, metadata)["landmarks"][0]
        self.assertIsNone(mapped["x"])
        self.assertIsNone(mapped["y"])
        self.assertIsNone(mapped["z"])
        self.assertIsNone(mapped["image_z"])

    def test_not_run_and_zero_pose_states_remain_distinct(self):
        _, metadata = prepare_pose_input(self.frame, None)
        for status, landmarks in (("NO_POSE", []), ("SKIPPED", None), ("ERROR", None)):
            observation = {"status": status, "landmarks": landmarks, "config": {}}
            mapped = map_pose_to_frame(observation, metadata)
            self.assertEqual(mapped["status"], status)
            self.assertEqual(mapped["landmarks"], landmarks)

    def test_second_mapping_rejected_and_invalid_transform_rejected(self):
        _, metadata = prepare_pose_input(self.frame, None)
        mapped = map_pose_to_frame(pose(), metadata)
        with self.assertRaisesRegex(ValueError, "already been mapped"):
            map_pose_to_frame(mapped, metadata)
        for changes in ({"source_size": [0, 240]}, {"roi_xyxy": [5, 5, 3, 3]},
                        {"roi_xyxy": [-1, 0, 320, 240]}, {"input_size": [240, 320]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                map_pose_to_frame(pose(), dict(metadata, **changes))

    def test_legacy_pixel_box_fields_and_class_id_fallback_are_supported(self):
        box = {"class_id": 0, "confidence": 0.8, "bbox_x1": 100, "bbox_y1": 80,
               "bbox_x2": 220, "bbox_y2": 180}
        _, metadata = prepare_pose_input(self.frame, yolo(box), mode="person_crop", padding=0.25)
        self.assertEqual(metadata["actual_mode"], "person_crop")
        self.assertEqual(metadata["roi_xyxy"], [70, 55, 250, 205])
        self.assertEqual(metadata["person_box_confidence"], 0.8)

    def test_parameter_validation(self):
        for kwargs in ({"mode": "hand_roi"}, {"padding": -1}, {"padding": True},
                       {"min_person_confidence": 2}, {"min_crop_fraction": -0.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                prepare_pose_input(self.frame, None, **kwargs)


if __name__ == "__main__":
    unittest.main()
