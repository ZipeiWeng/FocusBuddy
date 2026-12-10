"""Execute the single newly approved six-second English comparison batch."""
import contextlib
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_benchmark import main


def run():
    plan=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/retest_en_6s_20261209T100137Z_d4e76bc7")
    check=json.loads((plan/"preflight_checks.json").read_text(encoding="utf-8"))
    for record in check["code_snapshots"]:
        if hashlib.sha256(local_path(ROOT/record["path"]).read_bytes()).hexdigest()!=record["sha256"]:
            raise ValueError("Prepared implementation changed before the approved retest")
    arguments=json.loads((plan/"proposed_arguments.json").read_text(encoding="utf-8"))
    assert arguments[arguments.index("--voice-language")+1]=="en-US"
    assert arguments[arguments.index("--vision-calls")+1]=="12"
    assert arguments[arguments.index("--vision-usd")+1]=="3"
    assert "--prepare-only" in arguments
    arguments.remove("--prepare-only")
    arguments.extend(("--execute","--input-usd-per-million","2","--output-usd-per-million","10"))
    authorization={"schema_version":"approved_english_six_second_retest_v1",
        "approved_at_utc":datetime.now(timezone.utc).isoformat(),"source":"explicit_user_reply",
        "user_reply":"ok","in_reply_to":"confirm readiness and NEW US$3.01 estimated cap for complete three-round comparison",
        "selected_full_camera_images_destination":"OpenAI","necessary_answer_audio_destination":"OpenAI",
        "vision_total_new_calls":12,"vision_total_estimated_usd_cap":3.,"audio_daily_estimated_usd_cap":.01,
        "camera":"original ESP32-S3","voice_language":"en-US","answer_start_wait_seconds":6.,
        "voice_profile":"existing cosyvoice_native_warm_v2 with en-GB reference",
        "recording_and_training_images":"local only","original_model_and_historical_files_overwritten":False,
        "training":"reviewed local data only; candidate validation before next-round adoption",
        "provider_model":"gpt-6.2-sol","reasoning_effort":"medium",
        "input_usd_per_million":2.,"output_usd_per_million":10.,
        "pricing_source":"https://developers.openai.com/api/docs/pricing",
        "previous_experiment_budget_reset":False}
    with (plan/"execution_authorization.json").open("x",encoding="utf-8") as stream:
        json.dump(authorization,stream,ensure_ascii=False,indent=2)
    log_path=plan/"live_runtime.log"
    print(json.dumps({"state":"STARTING_APPROVED_NEW_BATCH","runtime_log":str(log_path)}),flush=True)
    with log_path.open("x",encoding="utf-8",buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                result=main(arguments)
            with (plan/"execution_result.json").open("x",encoding="utf-8") as stream:
                json.dump(result,stream,ensure_ascii=False,indent=2)
            print(json.dumps({"state":result.get("state"),"directory":result.get("directory")}),flush=True)
        except BaseException as error:
            import traceback
            traceback.print_exc(file=log)
            print(json.dumps({"state":"FAILED","error_type":type(error).__name__,"runtime_log":str(log_path)}),flush=True)
            raise


if __name__=="__main__":run()
