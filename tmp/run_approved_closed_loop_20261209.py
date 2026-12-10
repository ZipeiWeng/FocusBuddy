"""Execute only the explicitly approved ESP32 three-round experiment."""
import contextlib
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_benchmark import main


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attempt",type=int,default=1)
    invocation=parser.parse_args()
    if invocation.attempt not in (1,2):raise ValueError("Only the checked no-request startup retry is supported")
    plan = local_path(ROOT / "data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/plan_20261209T085509Z_09f14d1e")
    suffix="" if invocation.attempt==1 else "_attempt2"
    log_path=plan/("live_runtime"+suffix+".log")
    if invocation.attempt==2:
        previous=json.JSONDecoder().raw_decode((plan/"live_runtime.log").read_text(encoding="utf-8"))[0]
        experiment=local_path(previous["experiment_directory"])
        if not (experiment/"experiment_aborted.json").is_file():raise ValueError("Previous run is not stopped")
        import sqlite3
        for ledger in experiment.rglob("budget_openai.sqlite3"):
            with sqlite3.connect("file:"+str(ledger)+"?mode=ro",uri=True) as db:
                if db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
                    raise ValueError("Previous run spent requests; do not silently reset the approved experiment budget")
    arguments = json.loads((plan / "proposed_arguments.json").read_text(encoding="utf-8"))
    if "--prepare-only" not in arguments or arguments[arguments.index("--camera-url")+1] != "http://192.168.1.190:81/stream":
        raise ValueError("Approved original-camera plan changed")
    arguments.remove("--prepare-only")
    arguments.extend(("--execute", "--input-usd-per-million", "2", "--output-usd-per-million", "10"))
    approval = {"approved_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "explicit_user_reply", "user_answer": "用原摄像头开始，批准上述 US$3.01 上限",
        "vision_total_calls": 12, "vision_estimated_usd_cap": 3., "audio_rolling_usd_cap": .01,
        "camera_url": "http://192.168.1.190:81/stream", "rounds": 3,
        "selected_full_images_and_necessary_answer_audio_to": "OpenAI",
        "training_images_and_video": "local_only", "auto_deployment_to_formal_logger": False,
        "pricing_checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "pricing_source": "https://developers.openai.com/api/docs/pricing",
        "model": "gpt-6.2-sol", "processing": "standard", "input_usd_per_million": 2.,
        "output_usd_per_million": 10., "reasoning_effort": "medium"}
    approval["startup_retry_of_no_request_failed_attempt"]=invocation.attempt==2
    with (plan / ("execution_authorization"+suffix+".json")).open("x", encoding="utf-8") as stream:
        json.dump(approval, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"state": "STARTING_APPROVED_REAL_TRIAL", "runtime_log": str(log_path)}), flush=True)
    with log_path.open("x", encoding="utf-8", buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = main(arguments)
            with (plan / ("execution_result"+suffix+".json")).open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2)
            print(json.dumps({"state": result.get("state"), "directory": result.get("directory")}), flush=True)
        except Exception as error:
            import traceback
            traceback.print_exc(file=log)
            print(json.dumps({"state": "FAILED", "error_code": type(error).__name__, "runtime_log": str(log_path)}), flush=True)
            raise SystemExit(1)


if __name__ == "__main__": run()
