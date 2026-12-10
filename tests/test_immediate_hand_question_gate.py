"""Explicit opt-in single-frame questions are not labels or training truth."""
from copy import deepcopy
import unittest

from data_collection.Camera.voice_interaction_gate import (InteractionQuestionGate,
    IMMEDIATE_HAND_QUESTION_GEOMETRY, IMMEDIATE_HAND_QUESTION_REASON, valid_hand_projection_contract)
from tests.test_voice_interaction_gate import fixture, visible_cluster_fixture, wrist


def local_fixture(*, cluster=False, box=None, confidence=.55):
    values = (visible_cluster_fixture if cluster else fixture)(1, box=box)
    meta, pose, roi, objects = values
    item = objects[0]
    item.update(scope="question_only", source_kind="local_detection", adopted=False, identity_status="UNRESOLVED",
        local_question_contract="local_question_fallback_v1", local_confidence=confidence,
        local_result={"status":"detected", "confidence":confidence, "class_name":"cell phone"},
        ai_result=None, immediate_hand_question=True,
        tracking_validation={"status":"VALIDATED", "current_frame_id":meta["frame_id"],
            "current_session_id":meta["session_id"], "current_sample_id":meta["sample_id"],
            "current_source_frame_sha256":meta["source_frame_sha256"],
            "algorithm":"local_engine_track_continuity_v1"})
    return values


class ImmediateHandQuestionTests(unittest.TestCase):
    def gate(self, **options):
        return InteractionQuestionGate(min_ai_uncertainty=.1, allow_immediate_hand_question=True, **options)

    def test_one_current_roi_hit_can_ask_only_with_both_explicit_optins(self):
        # Far from wrist but inside a source-verified reliable dynamic ROI:
        # user explicitly chose this wider question-only trigger.
        values = local_fixture(box=[153,175,170,195]); before=deepcopy(values)
        self.assertFalse(InteractionQuestionGate(min_ai_uncertainty=.1).observe(*values)["decisions"][0]["eligible"])
        result = self.gate().observe(*values)["decisions"][0]
        self.assertTrue(result["eligible"])
        self.assertEqual(result["reason"], IMMEDIATE_HAND_QUESTION_REASON)
        self.assertEqual(result["evidence"]["geometry_version"], IMMEDIATE_HAND_QUESTION_GEOMETRY)
        self.assertEqual(result["evidence"]["reliable_observations"],1)
        self.assertTrue(result["not_proof_of_holding"])
        self.assertIsNone(result["activity_classification"])
        self.assertEqual(values,before)
        values[3][0]["immediate_hand_question"]=False
        self.assertFalse(self.gate().observe(*values)["decisions"][0]["eligible"])

    def test_strict_wrist_proximity_can_ask_when_roi_overlap_is_zero(self):
        values=local_fixture(box=[120,138,125,147])
        values[2]["rois"][0]["roi_xyxy"]=[126,142,170,200]
        decision=self.gate().observe(*values)["decisions"][0]
        self.assertTrue(decision["eligible"])
        self.assertEqual(decision["evidence"]["object_in_hand_roi_fraction"],0)

    def test_current_compact_cluster_can_supply_question_context_without_fake_wrist(self):
        values=local_fixture(cluster=True)
        decision=self.gate().observe(*values)["decisions"][0]
        self.assertTrue(decision["eligible"])
        self.assertGreaterEqual(len(decision["evidence"]["supporting_coarse_hand_landmark_ids"]),2)
        self.assertFalse(wrist(values[1])["reliable"])
        self.assertIsNone(wrist(values[1])["analysis_x"])

    def test_stale_ambiguous_large_far_and_unqualified_objects_do_not_bypass(self):
        for defect in("pose_stale","roi_stale","object_stale","tracking_stale","multiple_people", "camera_lost",
                "big","far","confident","ai_candidate","scope","duplicate_track"):
            with self.subTest(defect=defect):
                values=local_fixture();meta,pose,roi,objects=values;item=objects[0]
                if defect=="pose_stale":pose["config"]["source_frame_id"]=0
                elif defect=="roi_stale":roi["sample_id"]="old"
                elif defect=="object_stale":item["sample_id"]="old"
                elif defect=="tracking_stale":item["tracking_validation"]["current_frame_id"]=0
                elif defect=="multiple_people":pose["config"]["scene_ambiguity"]="multiple_people"
                elif defect=="camera_lost":meta["camera_status"]="DISCONNECTED"
                elif defect=="big":item["bbox_xyxy"]=[0,0,320,240]
                elif defect=="far":item["bbox_xyxy"]=[0,0,20,20]
                elif defect=="confident":item["local_confidence"]=.9;item["local_result"]["confidence"]=.9
                elif defect=="ai_candidate":item["source_kind"]="ai_scene"
                elif defect=="scope":item["scope"]="object"
                else:objects.append(deepcopy(item))
                self.assertTrue(all(not d["eligible"] for d in self.gate().observe(*values)["decisions"]))

    def test_frame_bound_predicate_uses_same_geometry_and_is_disabled_by_default(self):
        values=local_fixture(box=[153,175,170,195]);meta,pose,roi,objects=values
        self.assertFalse(InteractionQuestionGate().current_hand_proximity(meta,pose,roi)(objects[0]["bbox_xyxy"]))
        predicate=self.gate().current_hand_proximity(meta,pose,roi)
        self.assertTrue(predicate(objects[0]["bbox_xyxy"]))
        self.assertFalse(predicate([0,0,20,20]));self.assertFalse(predicate([0,0,320,240]))
        roi["source_frame_sha256"]="0"*64
        self.assertFalse(self.gate().current_hand_proximity(meta,pose,roi)(objects[0]["bbox_xyxy"]))

    def test_downstream_contract_requires_exact_immediate_geometry_marker(self):
        context={"interaction_reason":IMMEDIATE_HAND_QUESTION_REASON,"geometry_version":IMMEDIATE_HAND_QUESTION_GEOMETRY}
        self.assertTrue(valid_hand_projection_contract(context))
        context["geometry_version"]="old"
        self.assertFalse(valid_hand_projection_contract(context))


if __name__=="__main__":unittest.main()
