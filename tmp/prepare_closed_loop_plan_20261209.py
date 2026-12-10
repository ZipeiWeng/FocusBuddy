"""Prepare today's complete learning trial; never execute capture/API/training."""
from datetime import datetime, timezone
import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_candidate_training import resolve_training_parent
from data_collection.Camera.camera_closed_loop_benchmark import get_args, prepare_experiment
from data_collection.Camera.camera_learning_batch import RoundBatchTrainer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-url", default="http://192.168.1.190:81/stream")
    args = parser.parse_args()
    candidate = local_path(ROOT / "data/Camera/model_versions/candidates/candidate_20261209T080239Z_bf8a005823/candidate_manifest.json")
    parent = json.loads(candidate.read_text(encoding="utf-8"))
    baseline = local_path(parent["baseline_manifest"])
    preparation = json.loads((candidate.parent / "pilot_preparation.json").read_text(encoding="utf-8"))
    alias_file = local_path(ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/training_pilots/quick_training_20261209T074928Z_0cd8171c/class_alias_confirmation.json")
    aliases = json.loads(alias_file.read_text(encoding="utf-8"))
    if aliases.get("source") != "explicit_user_reply" or aliases.get("class_aliases") != {"mirro": "mirror"}:
        raise ValueError("User's historical category clarification changed")
    resolved = resolve_training_parent(baseline, candidate)
    output = local_path(ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans") / (
        "plan_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    def write(name, value):
        with (output / name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
    seeds = preparation["selections"]
    write("seed_selections.json", seeds); write("class_aliases.json", aliases["class_aliases"])
    # Read-only seed/model integrity checks; constructor does not copy images,
    # load models, train or start external services.
    trainer = RoundBatchTrainer(seeds, baseline, output / "not_executed_learning",
        epochs=10, class_aliases=aliases["class_aliases"])
    arguments = ["--baseline-manifest", str(baseline), "--initial-candidate-manifest", str(candidate),
        "--camera-url", args.camera_url, "--rounds", "3", "--round-seconds", "120",
        "--backend", "openai", "--ai-model", "gpt-6.2-sol", "--reasoning", "medium",
        "--vision-calls", "12", "--vision-usd", "3", "--allow-cloud-vision",
        "--local-voice-feedback", "--voice-language", "zh-CN", "--voice-profile", "c-bright",
        "--voice-backend", "openai", "--allow-cloud-audio", "--voice-daily-usd", ".01",
        "--allow-training-images", "--execute-training", "--training-epochs", "10",
        "--seed-selections", str(output / "seed_selections.json"),
        "--class-aliases", str(output / "class_aliases.json"),
        "--record-video", "--video-source", "both", "--record-capture-video", "--snapshot-interval", "10", "--prepare-only"]
    options = get_args(arguments)
    coordinator, plan = prepare_experiment(options)
    write("proposed_arguments.json", arguments)
    write("readiness.json", {"prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "plan_directory": str(output), "experiment_directory": str(coordinator.directory),
        "baseline_manifest": str(baseline), "initial_candidate_manifest": str(candidate),
        "baseline_sha256": resolved["baseline_sha256"], "initial_candidate_sha256": resolved["parent_model_sha256"],
        "seed_frames": len(trainer.seed_items), "seed_split_counts": {
            split: sum(item["split"] == split for item in trainer.seed_items) for split in ("train", "val", "test")},
        "class_aliases": aliases["class_aliases"], "real_camera_connections": 0,
        "model_inferences": 0, "api_requests": 0, "training_runs": 0,
        "payment_authorized_by_plan": False, "current_token_prices_need_confirmation_before_execution": True,
        "camera_url": args.camera_url,
        "recording": "original_and_same_frame_comparison", "rounds": 3,
        "proposed_vision_total_call_cap": 12, "proposed_vision_total_estimate_usd_cap": 3,
        "proposed_cloud_audio_rolling_usd_cap": .01, "cross_environment_accuracy_claimed": False})
    print(json.dumps({"plan_directory": str(output), "experiment_directory": str(coordinator.directory),
        "seed_frames": len(trainer.seed_items), "state": "PREPARED_NOT_EXECUTED", "api_calls": 0}, ensure_ascii=False))


if __name__ == "__main__": main()
