"""Offline postprocessing AFTER the consented recording process has exited.

Never starts a device, model, API, GUI, training or human-answer operation.
Reads the pinned existing run; writes only fresh review directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_RELATIVE = "data/Camera/cameraActivityDataCollection/verification/learning/recordings/learning_comparison_20261209T071309Z_0d8d2f13c7"
OUTPUT_RELATIVE = "data/Camera/comparison_exports/retake_20261209T071309Z_0d8d2f13c7"
EXPECTED_TARGET_SECONDS = (10, 20, 40, 50, 70, 80, 100, 110)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-finished", action="store_true",
                        help="Confirm the recording process has fully exited; never run while it is live")
    options = parser.parse_args(argv)
    if not options.recording_finished:
        parser.error("Wait for the recording process to exit, then explicitly pass --recording-finished")

    from data_collection.Camera.ai_pose_paths import local_path
    from scripts.prepare_live_pipeline_review import prepare, TARGET_SECONDS
    from data_collection.Camera.verification_quick_review import prepare_review, load_review

    if tuple(TARGET_SECONDS) != EXPECTED_TARGET_SECONDS:
        raise ValueError("The fixed sample plan changed; do not silently choose different evaluation frames")
    run = local_path(ROOT / RUN_RELATIVE)
    if not run.is_dir():
        raise ValueError("The pinned recording directory does not exist")

    # Comparison and acquisition videos close separately. Never prepare a
    # partially finalized copy merely because one preview already closed.
    checked = []
    for name, required in (("camera_test_media", True), ("capture_video", True),
                           ("verification/live_trials", False)):
        paths = sorted((run / name).rglob("manifest.json"))
        if required and not paths:
            raise ValueError("Missing completed recording manifest: " + name)
        for path in paths:
            raw = path.read_bytes()
            value = json.loads(raw.decode("utf-8-sig"))
            if value.get("closed") is not True:
                raise ValueError("Recording is not fully closed: " + str(path))
            if value.get("video_failed") is True or value.get("error_count", 0):
                raise ValueError("Recording has errors; inspect them before preparing a new review: " + str(path))
            checked.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()})

    parent = local_path(ROOT / OUTPUT_RELATIVE)
    sampled = prepare(run, parent / "fixed_samples")
    if sampled["sources"] != 8 or sampled["objects"] != 0 or sampled["complete_sources"] != 0:
        raise ValueError("Expected eight blank fixed-time source frames")
    quick = prepare_review(run, sampled["directory"], parent / "quick_reviews")
    directory, manifest, state = load_review(quick["directory"])
    if (len(manifest["sources"]) != 8 or state["answers"] or state["frames"] or state["audit"]):
        raise ValueError("The new human review must remain blank, with no copied model or human answers")

    result = {
        "schema_version": "camera_retake_quick_review_preparation_v1",
        "source_run": str(run), "recording_exit_confirmed_by_caller": True,
        "closed_source_manifests": checked,
        "fixed_target_elapsed_seconds": list(EXPECTED_TARGET_SECONDS),
        "selection_rule": "Nearest distinct already-saved original PNG within each 30-second stage; no model-outcome selection",
        "sampled_review_directory": sampled["directory"], "quick_review": quick,
        "review_method": "Model-source-hidden assisted human category review; no class-blind or bbox-ground-truth claim",
        "raw_files_modified": False, "human_answers_copied": False,
        "new_api_calls": 0, "camera_connections": 0, "training_started": False,
        "gui_started": False,
        "next_gui_command": f'py -3.12 -X utf8 -B -m data_collection.Camera.verification_quick_review_gui "{directory}"',
        "evaluation_note": "Only evaluate after explicit user target verdicts and whole-frame missed-class confirmation; no automatic answers or scores",
    }
    with (directory / "postprocess_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
