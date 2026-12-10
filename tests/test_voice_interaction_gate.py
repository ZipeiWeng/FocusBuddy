"""Pure source-grounded hand interaction tests; no pixels, model or audio."""
from copy import deepcopy
import json
import unittest

from data_collection.Camera.voice_interaction_gate import HAND_CLUSTER_REASON, InteractionQuestionGate


def fixture(number=1, *, dx=0., seconds=None, box=None, uncertainty=.7, generation="generation"):
    stamp = (number-1)*.5 if seconds is None else seconds
    meta = {"session_id": "session", "frame_id": number, "sample_id": f"sample-{number}",
        "timestamp_utc": f"2026-12-08T15:00:{stamp:09.6f}Z", "received_monotonic": stamp,
        "source_frame_sha256": f"{number:064x}", "frame_width": 320, "frame_height": 240,
        "camera_status": "CONNECTED"}
    identity = {key: meta[key] for key in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
    positions = {13: [128+dx, 108], 14: [192, 108], 15: [128+dx, 144], 16: [192, 144]}
    pose = {"status": "OK", "pose_count": 1, "reliability_status": "RELIABLE",
        "config": {"reliability_enabled": True, "source_session_id": "session", "source_frame_id": number,
                   "source_frame_sha256": meta["source_frame_sha256"]}, "landmarks": []}
    for identifier, (x, y) in positions.items():
        pose["landmarks"].append({"landmark_id": identifier, "pose_index": 0, "x": x/320, "y": y/240,
            "analysis_x": x/320, "analysis_y": y/240, "reliable": True, "reliability_status": "RELIABLE",
            "visibility": .9, "presence": .9, "reliability_reasons": []})
    hand_roi = {**identity, "status": "ROI_OK", "hand_status": {}, "rois": []}
    for hand, wrist, elbow in (("left", 15, 13), ("right", 16, 14)):
        x, y = positions[wrist]
        hand_roi["hand_status"][hand] = {"status": "RELIABLE", "reasons": []}
        hand_roi["rois"].append({**identity, "hand": hand, "roi_xyxy": [x-28, y-19, x+47, y+56],
            "wrist_xy": [x, y], "reliable_elbow_xy": positions[elbow], "inference_status": "OK", "mapping_status": "OK"})
    item = {**identity, "scope": "object", "track_id": "track", "generation": generation,
        "object_key": "record-1", "bbox_xyxy": box or [125+dx, 140, 145+dx, 166], "uncertainty": uncertainty,
        "object_identity": {"status": "unknown", "object_class": None, "ai_candidate": "speaker"}}
    return meta, pose, hand_roi, [item]


def wrist(pose, identifier=15):
    return next(item for item in pose["landmarks"] if item["landmark_id"] == identifier)


def visible_cluster_fixture(number, **options):
    meta, pose, roi, objects = fixture(number, **options)
    pose["reliability_status"] = "PARTIAL"
    point = wrist(pose)
    point.update(reliable=False, reliability_status="UNKNOWN", analysis_x=None, analysis_y=None,
                 score_qualified=True, reliability_reasons=["arm_chain_incomplete", "same_side_arm_support_unreliable"])
    for identifier, x, y in ((17, 132, 154), (19, 135, 151), (21, 136, 156)):
        pose["landmarks"].append({"landmark_id": identifier, "pose_index": 0, "x": x/320, "y": y/240,
            "reliable": False, "reliability_status": "UNKNOWN", "score_qualified": True,
            "visibility": .88, "presence": .9, "reliability_reasons": ["same_side_wrist_unreliable"]})
    roi.update(status="FULL_FRAME_FALLBACK", fallback_reason="no_current_reliable_wrists", rois=[])
    roi["hand_status"]["left"] = {"status": "UNKNOWN", "landmark_id": 15,
        "reasons": ["same_side_arm_support_unreliable", "current_reliable_wrist_unavailable"]}
    roi["hand_status"]["right"] = {"status": "OCCLUDED", "landmark_id": 16, "reasons": ["low_visibility"]}
    return meta, pose, roi, objects


class VoiceInteractionGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = InteractionQuestionGate()

    def decision(self, *args):
        return self.gate.observe(*args)["decisions"][0]

    def test_immediate_question_requires_contact_even_when_roi_covers_desk_mouse(self):
        hands = {"right": {
            "wrist_xy": [232., 328.], "roi_xyxy": [122., 164., 427., 469.],
            "near_limit_px": 25., "reliable_hand_points": {
                18: [277., 321.], 20: [265., 302.], 22: [247., 299.],
            },
        }}
        desk_mouse = [390., 321., 427., 370.]
        projected_near_wrist = [220., 308., 242., 350.]
        held_box = [243., 293., 282., 326.]
        assess = InteractionQuestionGate._immediate_hand_evidence
        self.assertIsNone(assess(hands, desk_mouse, 640, 480))
        self.assertIsNone(assess(hands, projected_near_wrist, 640, 480))
        self.assertEqual(assess(hands, held_box, 640, 480)["hand"], "right")

    def test_strict_dialogue_rejects_stationary_overlap_but_enables_a_moving_object(self):
        gate = InteractionQuestionGate(require_hand_motion=True)
        self.assertFalse(gate.observe(*fixture(1))["decisions"][0]["eligible"])
        desk_overlap = gate.observe(*fixture(2, dx=10, box=[125, 140, 145, 166]))["decisions"][0]
        self.assertFalse(desk_overlap["eligible"])
        self.assertEqual(desk_overlap["reason"], "awaiting_matched_hand_and_object_motion")
        gate.reset()
        gate.observe(*fixture(1))
        lifted_item = gate.observe(*fixture(2, dx=10))["decisions"][0]
        self.assertTrue(lifted_item["eligible"])
        self.assertEqual(lifted_item["reason"], "hand_object_co_motion")
        self.assertTrue(lifted_item["not_proof_of_holding"])

    def test_visible_hand_without_full_arm_needs_repeated_same_target(self):
        initial = visible_cluster_fixture(1)
        self.assertFalse(self.decision(*initial)["eligible"])
        self.assertFalse(self.decision(*initial)["eligible"])
        later = visible_cluster_fixture(2)
        result = self.decision(*later)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["reason"], HAND_CLUSTER_REASON)
        self.assertEqual(result["evidence"]["supporting_coarse_hand_landmark_ids"], [17, 19, 21])
        self.assertTrue(result["not_proof_of_holding"])
        self.assertFalse(wrist(later[1])["reliable"])
        self.assertIsNone(wrist(later[1])["analysis_x"])
        self.assertEqual(later[2]["rois"], [])
        self.assertFalse(self.decision(*visible_cluster_fixture(3, generation="replacement"))["eligible"])

    def test_visible_cluster_rejects_stale_ambiguous_or_low_quality_evidence(self):
        near_box = [134, 147, 154, 171]
        for defect in ("second_person", "stale", "occluded", "one_point", "background"):
            with self.subTest(defect=defect):
                self.gate.reset()
                self.decision(*visible_cluster_fixture(1, box=near_box))
                meta, pose, roi, objects = visible_cluster_fixture(2, box=near_box)
                if defect == "second_person":
                    pose["config"]["scene_ambiguity"] = "multiple_people"
                elif defect == "stale":
                    roi["source_frame_sha256"] = "0"*64
                elif defect == "occluded":
                    wrist(pose).update(visibility=.4, reliability_reasons=["low_visibility"])
                elif defect == "one_point":
                    for identifier in (17, 21):
                        wrist(pose, identifier).update(x=108/320, y=.66)
                else:
                    objects[0]["bbox_xyxy"] = [150, 174, 169, 201]
                self.assertFalse(self.decision(meta, pose, roi, objects)["eligible"])
                self.assertFalse(self.decision(*visible_cluster_fixture(3, box=near_box))["eligible"])

    def test_repeated_contact_is_question_context_not_holding_or_activity_truth(self):
        first = self.decision(*fixture(1))
        self.assertFalse(first["eligible"])
        current = self.decision(*fixture(2))
        self.assertTrue(current["eligible"])
        self.assertTrue(current["context_trusted"])
        self.assertEqual(current["relation"], "near_hand")
        self.assertEqual(current["reason"], "repeated_contact_projection")
        self.assertEqual(current["evidence"]["hand"], "left")
        self.assertTrue(current["not_proof_of_holding"])
        self.assertIsNone(current["activity_classification"])
        self.assertFalse(current["gaze_inferred"])
        self.assertTrue(current["evidence"]["contact_is_2d_projection_only"])

    def test_non_ok_pose_diagnostics_distinguish_inference_result_skipped_and_failed(self):
        expected={"NO_POSE":"pose_ran_no_pose_detected","NOT_RUN":"pose_not_run_on_current_frame",
            "SKIPPED":"pose_sampling_skipped_on_current_frame","ERROR":"pose_inference_error",
            "UNAVAILABLE":"pose_model_unavailable","DISABLED":"pose_disabled",None:"pose_status_missing",
            "FUTURE_STATUS":"pose_status_unrecognized"}
        for status,reason in expected.items():
            with self.subTest(status=status):
                self.gate.reset();self.decision(*fixture(1))
                values=fixture(2);values[1]["status"]=status;before=deepcopy(values)
                result=self.gate.observe(*values);decision=result["decisions"][0]
                self.assertEqual(result["status"],reason);self.assertEqual(decision["reason"],reason)
                self.assertEqual(result["pose_status"],status);self.assertEqual(decision["pose_status"],status)
                self.assertFalse(decision["eligible"]);self.assertFalse(decision["context_trusted"])
                self.assertEqual(decision["interaction_context"],"unknown");self.assertEqual(decision["evidence"],{})
                self.assertEqual(values,before);self.assertFalse(result["pixels_read"])
                json.dumps(result,allow_nan=False)

    def test_non_string_pose_status_is_unknown_without_changing_gate_safety(self):
        for status in([],{},0,False):
            with self.subTest(status=status):
                values=fixture();values[1]["status"]=status
                result=self.gate.observe(*values)
                self.assertEqual(result["status"],"pose_status_unrecognized")
                self.assertIsNone(result["pose_status"]);self.assertFalse(result["decisions"][0]["eligible"])

    def test_missing_pose_and_hand_roi_keep_their_existing_failure_priority(self):
        values=fixture();values[1]["status"]="NO_POSE"
        result=self.gate.observe(values[0],values[1],None,values[3])
        self.assertEqual(result["status"],"current_pose_or_hand_roi_missing")
        self.assertFalse(result["decisions"][0]["eligible"])

    def test_broad_hand_roi_overlap_without_close_reliable_wrist_is_background(self):
        for number in (1, 2, 3):
            # Inside the hand ROI, but remote from its wrist: broad ROI overlap
            # and engine relation metadata alone must not trigger questions.
            values = fixture(number, box=[153, 175, 170, 195])
            values[3][0]["hand_object_relation"] = {"status": "candidate", "evidence": [
                {"hand": "left", "relation": "near_or_overlapping_region", "not_proof_of_holding": True}]}
            decision = self.decision(*values)
            self.assertFalse(decision["eligible"])
            self.assertEqual(decision["reason"], "background_or_no_strong_hand_relation")

    def test_stationary_nearby_object_without_contact_or_comotion_never_asks(self):
        for number in (1, 2, 3, 4):
            decision = self.decision(*fixture(number, box=[133, 138, 153, 158]))
            self.assertFalse(decision["eligible"])
        self.assertEqual(decision["reason"], "nearby_without_contact_or_coherent_motion")

    def test_nearby_object_requires_temporal_coherent_motion(self):
        self.assertFalse(self.decision(*fixture(1, box=[133, 138, 153, 158]))["eligible"])
        current = self.decision(*fixture(2, dx=4, box=[137, 138, 157, 158]))
        self.assertTrue(current["eligible"])
        self.assertEqual(current["reason"], "hand_object_co_motion")
        self.assertAlmostEqual(current["evidence"]["wrist_displacement_px"], 4)
        self.assertAlmostEqual(current["evidence"]["object_displacement_px"], 4)

    def test_confident_objects_and_verified_records_do_not_get_questions(self):
        for number in (1, 2):
            self.assertEqual(self.decision(*fixture(number, uncertainty=.29))["reason"], "no_uncertain_ai_candidate")
        values = fixture(3)
        values[3][0]["object_identity"].update(label_verification="USER_CONFIRMED")
        self.assertEqual(self.decision(*values)["reason"], "already_user_verified")

    def test_question_only_geometry_can_be_grounded_without_adopting_ai_label(self):
        for number in (1, 2):
            values = fixture(number)
            item = values[3][0]
            item.update(scope="question_only", adopted=False, identity_status="UNRESOLVED",
                tracking_validation={"status": "VALIDATED", "current_frame_id": number,
                    "current_session_id": "session", "current_sample_id": values[0]["sample_id"],
                    "current_source_frame_sha256": values[0]["source_frame_sha256"]})
            item.pop("timestamp_utc")  # Actual engine current tracks omit this.
            decision = self.decision(*values)
        self.assertTrue(decision["eligible"])
        self.assertIsNone(item["object_identity"]["object_class"])
        self.assertFalse(item["adopted"])

    def test_old_async_source_geometry_is_never_treated_as_current_hand_interaction(self):
        self.decision(*fixture(1))
        for field, wrong in (("session_id", "old-session"), ("frame_id", 1), ("sample_id", "old-sample"),
                             ("source_frame_sha256", "a"*64), ("timestamp_utc", "2026-12-08T14:00:00Z")):
            with self.subTest(field=field):
                values = fixture(2)
                values[3][0][field] = wrong
                decision = self.decision(*values)
                self.assertFalse(decision["eligible"])
                self.assertEqual(decision["reason"], "current_object_identity_missing_or_ambiguous")

    def test_old_pose_or_hand_roi_and_spoofed_wrist_cannot_ground_question(self):
        changes = ("pose_frame", "pose_hash", "pose_sample", "roi_sample", "roi_hash", "wrist", "region_sample")
        for change in changes:
            with self.subTest(change=change):
                values = fixture(1)
                meta, pose, hand_roi, _ = values
                if change == "pose_frame": pose["config"]["source_frame_id"] = 0
                if change == "pose_hash": pose["config"]["source_frame_sha256"] = "f"*64
                if change == "pose_sample": pose["config"]["source_sample_id"] = "wrong"
                if change == "roi_sample": hand_roi["sample_id"] = "wrong"
                if change == "roi_hash": hand_roi["source_frame_sha256"] = "f"*64
                if change == "wrist": hand_roi["rois"][0]["wrist_xy"][0] += 20
                if change == "region_sample": hand_roi["rois"][0]["sample_id"] = "wrong"
                self.assertFalse(self.decision(*values)["eligible"])
                values[0].update(frame_id=2, received_monotonic=.5)
                self.assertFalse(self.decision(*values)["eligible"])

    def test_low_confidence_occluded_duplicate_and_missing_wrists_never_reuse_old_position(self):
        for change in ("occluded", "qualified", "reasons", "missing_analysis", "duplicate", "missing"):
            with self.subTest(change=change):
                self.gate.reset()
                self.decision(*fixture(1))
                values = fixture(2)
                point = wrist(values[1])
                if change == "occluded": point.update(reliable=False, reliability_status="OCCLUDED")
                if change == "qualified": point["score_qualified"] = False
                if change == "reasons": point["reliability_reasons"] = ["identity_swap"]
                if change == "missing_analysis": point["analysis_x"] = None
                if change == "duplicate": values[1]["landmarks"].append(deepcopy(point))
                if change == "missing": values[1]["landmarks"].remove(point)
                decision = self.decision(*values)
                self.assertFalse(decision["eligible"])

    def test_duplicate_frame_cannot_fake_temporal_confirmation(self):
        values = fixture(1)
        for _ in range(4):
            result = self.decision(*values)
            self.assertFalse(result["eligible"])
            self.assertEqual(result["evidence"]["reliable_observations"], 1)

    def test_two_record_keys_cannot_duplicate_a_single_current_track_question(self):
        for number in (1, 2):
            values = fixture(number)
            duplicate = deepcopy(values[3][0])
            duplicate["object_key"] = "different-record-same-track"
            values[3].append(duplicate)
            result = self.gate.observe(*values)
            self.assertTrue(all(not item["eligible"] for item in result["decisions"]))
            self.assertTrue(all(item["reason"] == "current_object_identity_missing_or_ambiguous"
                for item in result["decisions"]))

    def test_generation_gap_missing_object_and_camera_reset_require_fresh_confirmation(self):
        for change in ("generation", "gap", "missing", "camera", "motion"):
            with self.subTest(change=change):
                self.gate.reset()
                self.decision(*fixture(1))
                if change == "missing":
                    values = fixture(2)
                    self.gate.observe(*values[:3], [])
                    values = fixture(3)
                else:
                    values = fixture(2, generation="new" if change == "generation" else "generation", seconds=4 if change == "gap" else .5)
                if change == "camera": values[0]["camera_status"] = "DISCONNECTED"
                if change == "motion": values[0]["camera_motion_status"] = "CAMERA_MOTION_SUSPECTED"
                result = self.decision(*values)
                self.assertFalse(result["eligible"])

    def test_person_desk_sized_box_and_multi_person_pose_are_not_question_targets(self):
        for number in (1, 2):
            result = self.decision(*fixture(number, box=[5, 5, 315, 230]))
            self.assertFalse(result["eligible"])
            self.assertEqual(result["reason"], "object_geometry_unavailable_or_too_broad")
        values = fixture(3)
        values[1]["pose_count"] = 2
        self.assertFalse(self.decision(*values)["eligible"])

    def test_left_right_switch_does_not_accumulate_fake_contact_history(self):
        self.decision(*fixture(1))
        values = fixture(2, box=[188, 140, 209, 165])
        result = self.decision(*values)
        self.assertFalse(result["eligible"])

    def test_actual_existing_hand_roi_schema_works_and_detector_failure_does_not_invent_empty_hand(self):
        from tests.test_hand_roi import fixture as source_fixture, Detector
        from data_collection.Camera.hand_roi import HandROIProcessor
        frame, pose, full, meta = source_fixture()
        meta.update(frame_width=320, frame_height=240, received_monotonic=1.)
        roi = HandROIProcessor(Detector(), "yolo26m.pt").process(frame, pose=pose, full_frame=full, meta=meta)
        item = {**meta, "scope": "object", "track_id": "track", "generation": "generation", "uncertainty": .6,
            "bbox_xyxy": [125, 140, 145, 166]}
        first = self.gate.observe(meta, pose, roi, [item])["decisions"][0]
        self.assertFalse(first["eligible"])
        meta.update(frame_id=43, sample_id="sample-43", received_monotonic=1.5)
        pose["config"]["source_frame_id"] = 43
        # Local ROI model failure does not invalidate the independently reliable
        # wrist geometry. It also never becomes evidence of an empty hand.
        roi = HandROIProcessor(Detector(results=[RuntimeError("synthetic"), RuntimeError("synthetic")]),
            "yolo26m.pt").process(frame, pose=pose, full_frame=full, meta=meta)
        item.update(meta)
        second = self.gate.observe(meta, pose, roi, [item])["decisions"][0]
        self.assertTrue(second["eligible"])
        self.assertNotIn("hand_empty", json.dumps(second))

    def test_inputs_immutable_and_invalid_sources_do_not_persist_coordinates(self):
        values = fixture()
        before = deepcopy(values)
        result = self.gate.observe(*values)
        self.assertEqual(values, before)
        self.assertFalse(result["pixels_read"])
        values[0]["source_frame_sha256"] = "not-a-hash"
        result = self.gate.observe(*values)
        self.assertEqual(result["status"], "invalid_current_source")
        self.assertEqual(result["history_objects"], 0)
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
