"""One explicitly requested historical-image voice review; zero vision calls.

No old answers/history is rewritten. Whole-image confirmation may create a
new training review; denial/silence never does. Does not itself train YOLO.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_learning_feedback import LearningFeedbackBroker, WINDOW
from data_collection.Camera.recognition_memory import RecognitionMemory
from data_collection.Camera.recognition_voice_preview import LocalVoicePreviewFeedback
from data_collection.Camera.verification_scene_review import _source_pixels


def main():
    import cv2
    experiment=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop/experiments/experiment_20261209T085842Z_ccf1affc14")
    review_root=experiment/"human_reviews/closed_loop_review_8f4db5cb43fd"
    bundle=json.loads((review_root/"review_bundle.json").read_text(encoding="utf-8"))
    output=experiment/"supplemental_training_review"/("source_card_"+uuid4().hex[:10]);output.mkdir(parents=True,exist_ok=False)
    with (output/"scope.json").open("x",encoding="utf-8") as stream:
        json.dump({"phase":"POST_TEST_HISTORICAL_SOURCE_REVIEW_NOT_LIVE", "created_at_utc":datetime.now(timezone.utc).isoformat(),
            "participant_requested":"可以，打开一张补审", "visual_api_calls":0, "new_capture":False,
            "prior_three_round_results_modified":False,"not_independent_evaluation_ground_truth":True},stream,ensure_ascii=False,indent=2)
    memory=RecognitionMemory(experiment/"enhanced_memory",user_id="local",enabled=True)
    voice=LocalVoicePreviewFeedback(memory,enabled=True,voice_language="zh-CN",voice_backend="openai",
        allow_cloud_audio=True,voice_profile="c-bright",voice_daily_usd=.01,voice_hourly_calls=10,voice_daily_calls=20,
        voice_energy_threshold=.002)
    runtime=SimpleNamespace(voice_feedback=voice,discovery_memory_store=memory,drain_user_feedback=lambda:[])
    args=SimpleNamespace(local_voice_feedback=True,no_preview=False,voice_language="zh-CN",allow_cloud_audio=True)
    broker=LearningFeedbackBroker(output,runtime=runtime,round_context={"round_id":"post_test_review_"+uuid4().hex[:8]},
        args=args,allow_training_images=True)
    try:
        # Chronological periodic source PNGs; no selection based on whether
        # one policy was right. Every proposal remains unverified until voice.
        for round_info in bundle["rounds"]:
            directory=local_path(round_info["review_directory"])
            manifest=json.loads((directory/"review_manifest.json").read_text(encoding="utf-8"))
            raw_path=local_path(round_info["source_directory"])/"raw_closed_loop_observations.jsonl"
            indexed={json.loads(line)["sample_id"]:json.loads(line) for line in raw_path.read_text(encoding="utf-8").splitlines()}
            for source in manifest["sources"]:
                row=indexed[source["sample_id"]];pixels=_source_pixels(directory,source)
                broker.stage_frame(pixels,source,row["enhanced_predictions"])
        offered=broker.offer_round_review()
        with (output/"offered.json").open("x",encoding="utf-8") as stream:
            json.dump(offered,stream,ensure_ascii=False,indent=2)
        print(json.dumps({"directory":str(output),"offered":offered["offered"],"reason":offered["reason"],
            "source_identity":offered.get("source_identity"),"visual_api_calls":0}),flush=True)
        if not offered["offered"]:return
        cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL);cv2.resizeWindow(WINDOW,960,1000)
        began=time.monotonic();events=[];stopped=False
        while time.monotonic()-began<150:
            broker.present(cv2)
            if cv2.waitKey(20)&255 in (ord("q"),27):stopped=True;break
            events.extend(broker.drain_events())
            pending=broker.pending_status()
            if not pending["question_pending"] and not pending["worker_jobs"] and not pending["audio_reserved"]:break
        before=broker.pending_status();events.extend(broker.close())
        idle=broker.wait_for_idle(timeout=45.)
        result={"phase":"POST_TEST_HISTORICAL_SOURCE_REVIEW_NOT_LIVE","output_directory":str(output),
            "ready_reviews":broker.export_ready_reviews(),"events":events,"state_before_close":before,
            "shutdown":idle,"stopped_by_user":stopped,"vision_api_calls":0,"training_started":False,
            "prior_round_results_modified":False}
        with (output/"result.json").open("x",encoding="utf-8") as stream:
            json.dump(result,stream,ensure_ascii=False,indent=2)
        print(json.dumps({"result":str(output/"result.json"),"ready_reviews":result["ready_reviews"],
            "question_status":before["question_status"],"visual_api_calls":0}),flush=True)
    finally:
        broker.close();broker.wait_for_idle(timeout=45.);voice.close()
        if callable(getattr(memory,"close",None)):memory.close()
        cv2.destroyAllWindows()


if __name__=="__main__":main()
