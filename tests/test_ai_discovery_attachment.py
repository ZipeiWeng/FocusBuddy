"""Pure discovery/public-track attachment; no API, camera or file writes."""
from copy import deepcopy
import unittest

from data_collection.Camera.ai_discovery_attachment import merge_discovery_objects
from data_collection.Camera.verification_comparison import current_effective_predictions
from tests.test_ai_discovery_predictions import fixture


def inputs():
    frame, output, meta, candidate = fixture("speaker")
    meta.update(frame_width=frame.shape[1], frame_height=frame.shape[0])
    candidate.update(attachment_status="UNIQUE_LOCAL_MATCH", matched_local_track_id="local-1",
                     matched_local_generation="local-generation", matched_local_detection_indices=[0])
    existing = {"track_id": "local-1", "generation": "local-generation", "scope": "object", "session_id": "session",
        "bbox_xyxy": [31, 41, 81, 111], "object_class": "remote", "status": "confirmed_candidate",
        "object_identity": {"status": "confirmed_candidate", "object_class": "remote", "source": "local",
            "identity_authority": "local", "confidence": .8, "provisional": True},
        "verification_identity": {"status": "unknown", "object_class": None}, "last_ai_result": None,
        "decision": {"action": "pending", "request_id": "new-request"}}
    return frame, output, meta, existing, candidate


class AiDiscoveryAttachmentTests(unittest.TestCase):
    def test_unique_current_track_adopts_ai_preserving_local_alignment_and_provenance(self):
        frame, output, meta, existing, candidate = inputs()
        before = deepcopy((existing, candidate, meta))
        merged = merge_discovery_objects([existing], {"attachment_candidates": [candidate]}, meta)
        self.assertEqual(len(merged), 1)
        item = merged[0]
        self.assertEqual((item["track_id"], item["generation"]), (existing["track_id"], existing["generation"]))
        self.assertEqual(item["discovery_track_id"], candidate["track_id"])
        self.assertEqual(item["discovery_generation"], candidate["generation"])
        self.assertEqual(item["bbox_xyxy"], existing["bbox_xyxy"])
        self.assertEqual(item["discovery_attachment"]["tracked_bbox_xyxy"], candidate["bbox_xyxy"])
        self.assertEqual(item["object_identity"]["object_class"], "speaker")
        self.assertEqual(item["verification_identity"], existing["verification_identity"])
        self.assertEqual(item["model_name"], "gpt-6.2-sol")
        self.assertEqual(item["origin_source"], candidate["origin_source"])
        self.assertEqual((existing, candidate, meta), before)
        output["raw_detections"] = [{"class_name": "remote", "confidence": .8, "bbox_xyxy": existing["bbox_xyxy"]}]
        meta["visual_observation"]["verification"]["objects"] = merged
        result = current_effective_predictions(frame, output, meta)
        self.assertEqual(result["local_predictions"][0]["class_name"], "remote control")
        self.assertEqual(result["effective_predictions"][0]["class_name"], "speaker")
        self.assertEqual(result["effective_predictions"][0]["track_id"], "local-1")
        self.assertEqual(result["effective_predictions"][0]["model_name"], "gpt-6.2-sol")

    def test_human_or_user_verified_is_never_overwritten(self):
        for identity in ({"source": "verified_memory"}, {"identity_authority": "user_or_human"},
                         {"label_verification": "USER_OR_HUMAN_VERIFIED"}, {"label_verification": "USER_CONFIRMED"}):
            with self.subTest(identity=identity):
                _, _, meta, existing, candidate = inputs()
                existing["object_identity"].update(identity)
                self.assertEqual(merge_discovery_objects([existing], {"attachment_candidates": [candidate]}, meta), [existing])

    def test_same_newer_or_unordered_accepted_ai_identity_is_preserved(self):
        for previous in (5, 7, None):
            with self.subTest(previous=previous):
                _, _, meta, existing, candidate = inputs()
                existing["object_identity"].update(source="ai_result", identity_authority="ai", ai_adopted=True)
                if previous is not None:
                    existing["last_ai_result"] = {"frame_id": previous, "model": "old-model"}
                self.assertEqual(merge_discovery_objects([existing], {"attachment_candidates": [candidate]}, meta), [existing])

    def test_newer_valid_discovery_may_supersede_older_accepted_ai(self):
        _, _, meta, existing, candidate = inputs()
        existing["object_identity"].update(source="ai_result", identity_authority="ai", ai_adopted=True)
        existing["last_ai_result"] = {"frame_id": 4, "model": "old-model"}
        result = merge_discovery_objects([existing], {"attachment_candidates": [candidate]}, meta)
        self.assertEqual(result[0]["object_class"], "speaker")

    def test_generation_change_wrong_id_bad_geometry_and_regions_never_attach(self):
        for change in ("generation", "wrong_id", "geometry", "region", "session", "stale_current"):
            with self.subTest(change=change):
                _, _, meta, existing, candidate = inputs()
                if change == "generation": existing["generation"] = "replacement-generation"
                if change == "wrong_id": candidate["matched_local_track_id"] = "other"
                if change == "geometry": existing["bbox_xyxy"] = [180, 40, 230, 110]
                if change == "region": existing["scope"] = "phone_presence_check"
                if change == "session": existing["session_id"] = "old-session"
                if change == "stale_current": existing["frame_id"] = 19
                self.assertEqual(merge_discovery_objects([existing], {"attachment_candidates": [candidate]}, meta), [existing])

    def test_two_candidates_or_two_public_tracks_for_one_entity_refuse_all(self):
        _, _, meta, existing, candidate = inputs()
        other = deepcopy(candidate)
        other["track_id"] = "another-discovery"
        for objects, candidates in (([existing], [candidate, other]), ([existing, deepcopy(existing)], [candidate]),
                                    ([existing, {**existing, "track_id": "different-local"}], [candidate])):
            with self.subTest(objects=len(objects), candidates=len(candidates)):
                result = merge_discovery_objects(objects, {"attachment_candidates": candidates}, meta)
                self.assertEqual(result, objects)

    def test_exact_source_and_current_provenance_gate_is_required(self):
        for change in ("hash", "sample", "frame", "tracking", "origin", "model", "uncertainty", "dimensions"):
            with self.subTest(change=change):
                _, _, meta, existing, candidate = inputs()
                if change == "hash": candidate["source_frame_sha256"] = "f" * 64
                if change == "sample": candidate["sample_id"] = "old-sample"
                if change == "frame": candidate["frame_id"] = 19
                if change == "tracking": candidate["tracking_validation"]["status"] = "SOURCE_ONLY"
                if change == "origin": candidate["origin_source"]["source_frame_sha256"] = None
                if change == "model": candidate["model_name"] = "yolo26m.pt"
                if change == "uncertainty": candidate["object_identity"]["uncertainty"] = .31
                if change == "dimensions": meta.pop("frame_width")
                result = merge_discovery_objects([existing], {"attachment_candidates": [candidate], "objects": [candidate]}, meta)
                self.assertEqual(result, [existing])

    def test_absent_public_local_track_keeps_discovery_id_without_inventing_local_track(self):
        _, _, meta, _, candidate = inputs()
        result = merge_discovery_objects([], {"attachment_candidates": [candidate]}, meta)
        self.assertEqual(result, [candidate])
        self.assertEqual(result[0]["track_id"], "ai_discovery_test")
        self.assertNotIn("discovery_track_id", result[0])
        candidate.update(matched_local_track_id=None, matched_local_generation=None)
        self.assertEqual(merge_discovery_objects([], {"attachment_candidates": [candidate]}, meta), [candidate])

    def test_valid_independent_objects_append_unchanged_but_no_duplicate_or_overlap(self):
        _, _, meta, _, candidate = inputs()
        for key in ("attachment_status", "matched_local_track_id", "matched_local_generation", "matched_local_detection_indices"):
            candidate.pop(key)
        result = merge_discovery_objects([], {"objects": [candidate]}, meta)
        self.assertEqual(result, [candidate])
        result[0]["object_identity"]["object_class"] = "modified copy"
        self.assertEqual(candidate["object_identity"]["object_class"], "speaker")
        self.assertEqual(merge_discovery_objects([candidate], {"objects": [candidate]}, meta), [candidate])
        duplicate = deepcopy(candidate)
        duplicate["track_id"] = "duplicate-box-different-id"
        self.assertEqual(merge_discovery_objects([], {"objects": [candidate, duplicate]}, meta), [])

    def test_idempotent_attachment_and_output_changes_never_mutate_inputs(self):
        _, _, meta, existing, candidate = inputs()
        discoveries = {"attachment_candidates": [candidate]}
        first = merge_discovery_objects([existing], discoveries, meta)
        second = merge_discovery_objects(first, discoveries, meta)
        self.assertEqual(first, second)
        second[0]["origin_source"]["model"] = "changed"
        self.assertEqual(first[0]["origin_source"]["model"], "gpt-6.2-sol")
        self.assertEqual(candidate["origin_source"]["model"], "gpt-6.2-sol")

    def test_malformed_ids_or_empty_discoveries_fail_closed(self):
        _, _, meta, existing, candidate = inputs()
        for key, value in (("track_id", []), ("generation", None), ("matched_local_track_id", [])):
            with self.subTest(key=key):
                broken = deepcopy(candidate)
                broken[key] = value
                self.assertEqual(merge_discovery_objects([existing], {"attachment_candidates": [broken]}, meta), [existing])
        self.assertEqual(merge_discovery_objects([existing], None, meta), [existing])


if __name__ == "__main__":
    unittest.main()
