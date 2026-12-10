"""Derive an auditable oral-parser decision; do not rewrite or admit old GT.

This uses an already retained ASR answer. It opens no devices, sends no API
requests, copies no images, imports no memory and starts no model training.
The old presentation's bookkeeping digest cannot be reproduced; therefore
this receipt is intentionally not a training-admission or presentation ACK.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_learning_feedback import (
    LearningFeedbackBroker, _answer_text, _explicit_yes, META_QUESTION_AMBIGUOUS_YES,
)
from data_collection.Camera.verification_scene_review import _source_pixels


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    experiment = local_path(ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T085842Z_ccf1affc14")
    original = experiment / "supplemental_training_review/source_card_ab17a34045"
    inputs = {name: (original / name).read_bytes() for name in ("result.json", "offered.json", "scope.json")}
    saved = json.loads(inputs["result.json"])
    offered = json.loads(inputs["offered.json"])
    event, = [item for item in saved["events"] if item["event_type"] == "training_review_voice_result"]
    attempts = event["dialogue"]["attempts"]
    assert len(attempts) == 2 and attempts[0]["purpose"] == "whole_image_review"
    assert attempts[1]["purpose"] == "silence_reminder"
    response = attempts[1]["response"]
    assert _explicit_yes(response, allow_cloud=True)
    assert _answer_text(response) not in META_QUESTION_AMBIGUOUS_YES
    identity = offered["source_identity"]
    bundle_path = experiment / "human_reviews/closed_loop_review_8f4db5cb43fd/review_bundle.json"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    found = []
    for round_info in bundle["rounds"]:
        review = local_path(round_info["review_directory"])
        manifest_path = review / "review_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for source in manifest["sources"]:
            if source["sample_id"] == identity["sample_id"] and source["session_id"] == identity["session_id"]:
                found.append((round_info, review, manifest_path, source))
    round_info, review, manifest_path, source = found[0]
    assert len(found) == 1
    assert all(source.get(key) == value for key, value in identity.items())
    pixels = _source_pixels(review, source)
    image_path = review / source["image_path"]
    assert sha(pixels.tobytes()) == identity["source_frame_sha256"]
    assert sha(image_path.read_bytes()) == source["image_sha256"]
    raw_path = local_path(round_info["source_directory"]) / "raw_closed_loop_observations.jsonl"
    matches = [(number, raw, json.loads(raw)) for number, raw in enumerate(raw_path.read_bytes().splitlines(keepends=True), 1)
               if json.loads(raw)["sample_id"] == identity["sample_id"]]
    line_number, raw_line, observation = matches[0]
    assert len(matches) == 1
    text_line = raw_line.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    assert sha(text_line) == source["operational_raw_line_sha256"]
    assert line_number == source["operational_raw_line_number"]
    assert all(observation.get(key) == value for key, value in identity.items())
    # Run the same normalization used to draw the frozen card. Exclude generated
    # timestamps/IDs from the separately named semantic hash, never fake ea0583...
    broker = LearningFeedbackBroker(experiment / "unused_reconstruction_ram_only")
    try:
        stage_id = broker.stage_frame(pixels, identity, observation["enhanced_predictions"])
        record = broker._stage(stage_id)
        semantic = [{key: item[key] for key in ("class_name", "bbox_xyxy", "visibility")}
                    for item in record["annotations"]]
    finally:
        broker.close()
        broker.wait_for_idle(timeout=1.)
    normalized_bytes = json.dumps(semantic, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    now = datetime.now(timezone.utc).isoformat()
    receipt = {
        "schema_version": "historical_voice_reparse_receipt_v1",
        "derived_at_utc": now,
        "evidence_status": "USER_CONFIRMED",
        "evidence_scope": "reconstructed_source_semantics",
        "decision": "explicit_whole_image_confirmation",
        "original_outcome": event["dialogue"]["status"],
        "original_outcome_unchanged": True,
        "original_response_recorded_at_utc": event["timestamp_utc"],
        "original_question": attempts[0]["question_text"],
        "original_reminder": attempts[1]["question_text"],
        "original_response": response,
        "normalized_parser_copy": _answer_text(response),
        "source_identity": identity,
        "reconstructed_annotation_semantics": semantic,
        "reconstruction_semantic_sha256": sha(normalized_bytes),
        "original_annotation_digest": offered["annotation_digest"],
        "historical_presentation_digest_verified": False,
        "new_presentation_acknowledgement_created": False,
        "training_eligible": False,
        "memory_imported": False,
        "current_track_adoption": False,
        "training_started": False,
        "independent_evaluation_ground_truth": False,
        "new_api_requests": 0,
        "new_microphone_capture": False,
        "new_image_or_audio_saved": False,
        "prior_three_round_results_modified": False,
        "limitations": [
            "No contemporaneous array of presented annotations was saved by the old path.",
            "Visible classes and boxes are reconstructed from immutable source predictions and the historical helper path.",
            "The old digest included unretained generated timestamps and cannot be reproduced.",
            "ASR text is retained, original voice audio was not saved.",
            "This receipt records interpretation only; it does not bypass training admission or relabel an evaluation.",
        ],
        "input_artifacts": [
            *[{"path": str(original / name), "sha256": sha(raw)} for name, raw in inputs.items()],
            {"path": str(manifest_path), "sha256": sha(manifest_path.read_bytes())},
            {"path": str(image_path), "encoded_image_sha256": sha(image_path.read_bytes()), "pixel_sha256": sha(pixels.tobytes())},
            {"path": str(raw_path), "raw_line_number": line_number,
             "raw_line_including_original_newline_sha256": sha(raw_line),
             "review_manifest_universal_newline_text_sha256": sha(text_line)},
            {"path": str(ROOT / "data_collection/Camera/camera_learning_feedback.py"),
             "sha256": sha((ROOT / "data_collection/Camera/camera_learning_feedback.py").read_bytes())},
        ],
    }
    output = experiment / "supplemental_training_review" / ("reparsed_reply_" + uuid4().hex[:10])
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "receipt.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    assert all((original / name).read_bytes() == raw for name, raw in inputs.items())
    print(json.dumps({"receipt": str(destination), "decision": receipt["decision"],
        "unchanged_raw_response": response["text"], "new_api_requests": 0,
        "historical_results_unchanged": True, "training_eligible": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
