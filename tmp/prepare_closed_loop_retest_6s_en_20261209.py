"""Prepare a NEW English six-second full-cycle retest, without executing it."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_benchmark import get_args,prepare_experiment
from data_collection.Camera.camera_learning_batch import RoundBatchTrainer
from data_collection.Camera.camera_candidate_training import resolve_training_parent


def main():
    previous=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/plan_20261209T085509Z_09f14d1e")
    old=json.loads((previous/"proposed_arguments.json").read_text(encoding="utf-8"))
    def old_value(flag):return old[old.index(flag)+1]
    baseline,candidate=old_value("--baseline-manifest"),old_value("--initial-candidate-manifest")
    parent=resolve_training_parent(baseline,candidate)
    seeds=json.loads((previous/"seed_selections.json").read_text(encoding="utf-8"))
    aliases=json.loads((previous/"class_aliases.json").read_text(encoding="utf-8"))
    root=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans")
    output=root/("retest_en_6s_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    (output/".gitignore").write_text("*\n",encoding="utf-8")
    def write(name,value):
        with (output/name).open("x",encoding="utf-8") as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    write("seed_selections.json",seeds);write("class_aliases.json",aliases)
    trainer=RoundBatchTrainer(seeds,baseline,output/"not_executed_training",epochs=10,class_aliases=aliases)
    args=["--baseline-manifest",baseline,"--initial-candidate-manifest",candidate,
        "--camera-url","http://192.168.1.190:81/stream","--rounds","3","--round-seconds","120",
        "--backend","openai","--ai-model","gpt-6.2-sol","--reasoning","medium",
        "--vision-calls","12","--vision-usd","3","--allow-cloud-vision",
        "--local-voice-feedback","--voice-language","en-US","--voice-profile","cosyvoice-native",
        "--voice-backend","openai","--allow-cloud-audio","--voice-daily-usd",".01",
        "--voice-energy-threshold",".002","--feedback-grace-seconds","120",
        "--allow-training-images","--execute-training","--training-epochs","10",
        "--seed-selections",str(output/"seed_selections.json"),"--class-aliases",str(output/"class_aliases.json"),
        "--record-video","--video-source","both","--record-capture-video","--snapshot-interval","10",
        "--prepare-only"]
    options=get_args(args)
    coordinator,plan=prepare_experiment(options)
    write("proposed_arguments.json",args)
    write("readiness.json",{"schema_version":"english_six_second_retest_readiness_v1",
        "prepared_at_utc":datetime.now(timezone.utc).isoformat(),"plan_directory":str(output),
        "prepared_experiment_directory":str(coordinator.directory),"state":"PREPARED_NOT_EXECUTED",
        "baseline_sha256":parent["baseline_sha256"],"initial_candidate_sha256":parent["parent_model_sha256"],
        "voice_language":"en-US","speaking_accent":"existing_user_selected_en-GB",
        "voice_profile":"cosyvoice_native_warm_v2","answer_start_wait_seconds":6.,"unclear_retry_wait_seconds":6.,
        "visual_action_prompts":"Chinese, preserving the participant's earlier preference",
        "rounds":3,"capture_seconds_per_round":120,"maximum_boundary_feedback_seconds":120,
        "training_epochs_per_qualified_boundary":10,"seed_frames":len(trainer.seed_items),
        "split_counts":{split:sum(item["split"]==split for item in trainer.seed_items) for split in ("train","val","test")},
        "proposed_vision_new_call_limit":12,"proposed_vision_estimate_usd_limit":3.,
        "proposed_audio_daily_estimate_usd_limit":.01,
        "new_paid_batch_authorization":"REQUIRED_PREVIOUS_12_CALL_BATCH_COMPLETED",
        "new_api_calls":0,"camera_connections":0,"microphone_captures":0,"training_runs":0,
        "continuous_video_and_training_images":"local_only_explicit_user_test_scope",
        "formal_logger_weights_changed":False,"accuracy_claim":None,
        "expected_cycle":"same-frame local -> AI -> voice -> verified memory -> qualified image -> batch training -> validation -> next-round adoption if accepted",
        "cycle_completion_artifact":"learning_cycle_status.json per round; missing stages reported as INCOMPLETE"})
    print(json.dumps({"plan_directory":str(output),"prepared_experiment_directory":str(coordinator.directory),
        "state":"PREPARED_NOT_EXECUTED","seed_frames":len(trainer.seed_items),"api_calls":0},ensure_ascii=False))


if __name__=="__main__":main()
