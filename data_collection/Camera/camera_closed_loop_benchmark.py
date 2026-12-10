"""Opt-in three-round Camera learning experiment, isolated from formal logging.

Preparation and synthetic smoke are the defaults. One camera reader feeds V0
and the enhanced branch, while only the latter sees AI, memory and feedback.
Each completed observation is immutable; late results become separate events.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_model_versions import verify_baseline
from .camera_candidate_evaluation import SharedHandROIPair, combined_detections, _clean_output
from .camera_object_taxonomy import TAXONOMY_VERSION
from .verification_engine import BudgetLedger


WINDOW="FocusBuddy - V0 ORIGINAL | ADAPTIVE AI + LEARNING"
ACTION_ZH=("正常打字或使用鼠标，让双手和桌面物品入镜", "单手拿起一件物品，缓慢改变角度",
           "双手拿另一件物品，或自然操作桌面上的物品", "放下物品，短暂遮挡或交叉一只手腕")


class AbsoluteExperimentBudgetLedger(BudgetLedger):
    """The same request reservations, counted across ALL rounds/time, not 24 h."""
    def _totals(self,now):
        rows=self.db.execute("SELECT cost FROM requests").fetchall()
        calls=len(rows);cost=round(sum(value[0] for value in rows),8)
        return {"hour_calls":calls,"day_calls":calls,"hour_cost_usd":cost,"day_cost_usd":cost}
    def snapshot(self,now):
        result=super().snapshot(now)
        return {**result,"window_policy":"entire_experiment_no_time_reset",
            "total_calls":result.get("day_calls"),"total_cost_usd":result.get("day_cost_usd")}


def _absolute_budget(runtime,backend):
    engine=getattr(runtime,"engine",None);ledger=getattr(engine,"_ledger",None)
    if engine is None or not hasattr(engine,"config") or not hasattr(engine,"provider"):
        if backend=="openai":raise ValueError("Paid verification requires an enforceable experiment-total ledger")
        return
    if getattr(engine,"_futures",None):raise ValueError("Install total budget enforcement before starting requests")
    # The actual adaptive engine creates its ordinary ledger lazily, on the
    # first process() call. Install the absolute ledger BEFORE that first
    # request; an absent lazy ledger is not a missing budget capability.
    if ledger is not None:ledger.close()
    engine._ledger=AbsoluteExperimentBudgetLedger(engine.config,is_mock=getattr(engine.provider,"is_mock",False))


def _stamp():return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")
def _sha(frame):return hashlib.sha256(frame.tobytes()).hexdigest()


def _json(value):
    def convert(item):
        if hasattr(item,"item"):return item.item()
        if hasattr(item,"tolist"):return item.tolist()
        raise TypeError(type(item).__name__)
    return json.dumps(value,ensure_ascii=False,allow_nan=False,default=convert)


def _write_new(path,value):
    with local_path(path).open("x",encoding="utf-8") as stream:stream.write(_json(value)+"\n")


def _append(path,value):
    with local_path(path).open("a",encoding="utf-8") as stream:stream.write(_json(value)+"\n")


def _append_csv(path,meta,context,baseline,enhanced_local,enhanced,extra):
    path=local_path(path)
    fields=("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256","round_id","round_number",
        "baseline_sha256","enhanced_sha256","baseline_predictions","enhanced_local_predictions","enhanced_predictions","extra_json")
    fresh=not path.exists()
    with path.open("a",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        if fresh:writer.writeheader()
        writer.writerow({**{key:meta[key] for key in fields[:5]},
            **{key:context[key] for key in ("round_id","round_number","baseline_sha256","enhanced_sha256")},
            "baseline_predictions":_json(baseline),"enhanced_local_predictions":_json(enhanced_local),
            "enhanced_predictions":_json(enhanced),"extra_json":_json(extra)})


class _RoundMedia:
    def __init__(self,directory,options):
        from .camera_test_media import CameraTestMediaRecorder
        sources=("comparison","original") if options.video_source=="both" else (options.video_source,)
        self.recorders={source:CameraTestMediaRecorder(Path(directory)/source,record_video=options.record_video,
            snapshot_interval=options.snapshot_interval if index==0 else 0.,fps=10.,video_source=source)
            for index,source in enumerate(sources)}
    def observe(self,frame,view,meta,*,timestamp_seconds=None):
        for recorder in self.recorders.values():recorder.observe(frame,view,meta,timestamp_seconds=timestamp_seconds)
    def close(self):
        return {"sampled_inference_observations_only":True,
            "note":"Presentation repeats are not independent camera frames or inferences",
            "sources":{source:recorder.close() for source,recorder in self.recorders.items()}}


class _CaptureVideoRouter:
    """Subscribe once to decoded camera publications, only during recording.

    This reuses the existing bounded asynchronous recorder. Inference can skip
    publications without freezing this opt-in reception video; queue/drop and
    resampling counters remain explicit, so it is not called lossless footage.
    """
    def __init__(self,recorder_factory=None):
        if recorder_factory is None:
            from .camera_capture_video import CaptureVideoRecorder
            recorder_factory=CaptureVideoRecorder
        self.factory=recorder_factory;self._lock=threading.RLock();self._current=None
    def submit(self,packet):
        with self._lock:recorder=self._current
        return recorder.submit(packet) if recorder is not None else False
    def begin(self,directory,session_id):
        with self._lock:
            if self._current is not None:raise ValueError("A recording round is already active")
            self._current=self.factory(directory,session_id,fps=10,queue_size=32)
    def stop(self):
        with self._lock:recorder=self._current;self._current=None
        return recorder.close(timeout=6.) if recorder is not None else {"enabled":False}


def _round_admission_caps(options,round_number):
    """Every round draws from the same authorised experiment-total pool.

    The ledger retains earlier calls/cost. No artificial 4/8/12 admission
    schedule divides a three-round experiment; events decide when to review.
    """
    if type(round_number) is not int or not 1<=round_number<=options.rounds:
        raise ValueError("Invalid round number for cumulative budget admission")
    return {"round_number":round_number,"round_count":options.rounds,
        "cumulative_call_limit":options.vision_calls,
        "cumulative_cost_limit_usd":options.vision_usd,
        "experiment_call_limit":options.vision_calls,"experiment_cost_limit_usd":options.vision_usd,
        "allocation_policy":"shared_experiment_pool_no_per_round_quota",
        "per_round_call_limit":None,"per_round_cost_limit_usd":None,
        "unused_capacity_rolls_forward":True,"ledger_reset":False}


def _runtime_args(options,context):
    from .live_yolo import get_args
    caps=_round_admission_caps(options,context["round_number"])
    context["round_admission_caps"]=deepcopy(caps)
    context["budget_config"]={**context.get("budget_config",{}),"round_cumulative_admission":deepcopy(caps)}
    arguments=["--recording-mode","development","--ai-verification",options.backend,
        "--verification-operational-policy","local_then_ai","--ai-scene-discovery",
        "--verification-comparison","--no-hand-roi","--no-screen-roi","--pose-fps","0",
        "--camera-url",options.camera_url,"--conf",str(options.conf),"--iou",str(options.iou),"--imgsz",str(options.imgsz),
        "--verification-threshold",str(options.verification_threshold),
        "--verification-track-gap",str(options.verification_track_gap),
        "--verification-dir",str(context["verification_root"]),"--ai-discovery-memory-dir",str(context["memory_root"]),
        "--verification-hourly-calls",str(caps["cumulative_call_limit"]),"--verification-daily-calls",str(caps["cumulative_call_limit"]),
        "--verification-hourly-usd",str(caps["cumulative_cost_limit_usd"]),"--verification-daily-usd",str(caps["cumulative_cost_limit_usd"]),
        "--verification-max-request-usd",str(options.max_request_usd),"--verification-max-concurrent","1",
        "--verification-max-pending","4","--verification-user",options.user_id,
        "--voice-language",options.voice_language,"--voice-backend",options.voice_backend,
        "--ai-auto-training-confidence",str(getattr(options,"ai_auto_training_confidence",.9)),
        "--voice-energy-threshold",str(options.voice_energy_threshold),
        "--voice-ai-wait-seconds",str(options.voice_ai_wait_seconds),
        "--voice-local-fallback" if options.voice_local_fallback else "--no-voice-local-fallback",
        "--voice-daily-usd",str(options.voice_daily_usd),"--ai-model",options.ai_model,
        "--ai-reasoning-effort",options.reasoning,"--ai-max-output-tokens",str(options.ai_max_output_tokens),
        "--ai-timeout-seconds",str(options.ai_timeout_seconds),
        "--ai-response-style",options.ai_response_style,"--ai-context-crops",
        "--ai-max-context-crops",str(options.ai_max_context_crops),"--ai-context-view-policy",options.ai_context_view_policy]
    if options.allow_cloud_vision:arguments.append("--allow-cloud-vision")
    if options.local_voice_feedback:arguments.append("--local-voice-feedback")
    if options.allow_cloud_audio:arguments.append("--allow-cloud-audio")
    if options.no_preview:arguments.append("--no-preview")
    if options.voice_profile:arguments.extend(("--voice-profile",options.voice_profile))
    if options.scene_id:arguments.extend(("--verification-scene",options.scene_id))
    if options.input_usd_per_million is not None:
        arguments.extend(("--ai-input-usd-per-million",str(options.input_usd_per_million)))
    if options.output_usd_per_million is not None:
        arguments.extend(("--ai-output-usd-per-million",str(options.output_usd_per_million)))
    if options.mock_smoke:
        arguments.extend(("--verification-evidence-window","0","--verification-best-frame-window","0"))
    args=get_args(arguments)
    args.model=context["enhanced_model_path"]
    args.legacy_whole_image_review=getattr(options,"legacy_whole_image_review",False)
    # Every round uses the SAME budget ledger and enhanced-only memory roots.
    return args


def prepare_experiment(options):
    from .camera_learning_rounds import RoundCoordinator
    verify_baseline(options.baseline_manifest)
    coordinator=RoundCoordinator(options.output_root,options.baseline_manifest,round_count=options.rounds,
        initial_candidate_manifest=options.initial_candidate_manifest,simulation=options.mock_smoke)
    real=options.execute and options.backend=="openai"
    coordinator.configure_experiment_budget({"backend":options.backend,"real_api_enabled":real,
        "allow_cloud_vision":bool(real and options.allow_cloud_vision),"explicit_cloud_consent":bool(real and options.allow_cloud_vision),
        "total_call_limit":options.vision_calls,"total_cost_limit_usd":options.vision_usd,
        "max_request_usd":options.max_request_usd,"audio_cloud_enabled":bool(real and options.allow_cloud_audio),
        "budget_window":"entire_experiment_no_time_reset",
        "voice_daily_usd":options.voice_daily_usd,"plan_is_payment_authorization":False})
    plan={"schema_version":"camera_closed_loop_plan_v1","created_at_utc":_stamp(),
        "experiment_directory":str(coordinator.directory),"rounds":options.rounds,"round_seconds":options.round_seconds,
        "backend":options.backend,"camera_url":options.camera_url,"camera_opened":False,"model_loaded":False,"api_calls":0,
        "vision_profile":options.profile,"ai_model":options.ai_model,"reasoning_effort":options.reasoning,
        "max_output_tokens":options.ai_max_output_tokens,"timeout_seconds":options.ai_timeout_seconds,
        "response_style":options.ai_response_style,"max_context_crops":options.ai_max_context_crops,
        "context_view_policy":options.ai_context_view_policy,
        "input_usd_per_million":options.input_usd_per_million,"output_usd_per_million":options.output_usd_per_million,
        "shared_budget_root":str(coordinator.verification_root),"shared_memory_root":str(coordinator.memory_root),
        "vision_total_calls_cap":options.vision_calls,"vision_total_usd_cap":options.vision_usd,
        "round_cumulative_admission_caps":[_round_admission_caps(options,number) for number in range(1,options.rounds+1)],
        "cloud_vision_opt_in":options.allow_cloud_vision,"cloud_audio_separate_opt_in":options.allow_cloud_audio,
        "training_images_separate_opt_in":options.allow_training_images,"execute_training":options.execute_training,
        "voice_opt_in":options.local_voice_feedback,"voice_language":options.voice_language,"voice_profile":options.voice_profile or "existing language configuration",
        "voice_energy_threshold":options.voice_energy_threshold,
        "local_question_fallback_enabled":bool(options.local_voice_feedback and options.voice_local_fallback),
        "voice_ai_wait_seconds":options.voice_ai_wait_seconds,
        "verification_track_gap":options.verification_track_gap,
        "voice_answer_start_wait_seconds":6.,
        "voice_unclear_retry_wait_seconds":0.,
        "voice_question_style":"natural_live_object","round_boundary_whole_image_voice_review":getattr(options,"legacy_whole_image_review",False),
        "automatic_training_confidence":getattr(options,"ai_auto_training_confidence",.9),
        "verification_threshold":options.verification_threshold,
        "learning_cycle_audit":"learning_cycle_status.json; actual steps, not enabled flags",
        "comparison_video_opt_in":options.record_video,"video_source":options.video_source,
        "camera_reception_video_opt_in":options.record_capture_video,
        "voice_interaction_required":True,"baseline_uses_ai_memory_or_learning":False,
        "models_use_same_frame_and_shared_roi":True,"no_guaranteed_monotonic_improvement":True,
        "automatic_formal_model_deployment":False,"accuracy":None,
        "capture_and_learning_are_separate_phases":True,"late_answers_do_not_rewrite_observations":True}
    _write_new(coordinator.directory/"closed_loop_plan.json",plan)
    return coordinator,plan


def _local_predictions(frame,full,hand,meta):
    from .verification_comparison import current_effective_predictions
    local={"status":"LOCAL_ONLY","operational_policy":"local_then_ai","taxonomy_version":TAXONOMY_VERSION,
        **{key:meta[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},"objects":[]}
    bound={**meta,"visual_observation":{"verification":local,"hand_roi":hand}}
    return current_effective_predictions(frame,full,bound)["effective_predictions"]


def _effective_predictions(frame,full,hand,meta,verification):
    from .verification_comparison import current_effective_predictions
    contract=verification.get("current_predictions") or {}
    if (all(contract.get(key)==meta.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256"))
            and isinstance(contract.get("effective_predictions"),list)):
        return deepcopy(contract["effective_predictions"])
    # A malformed/unavailable/pending verifier still adopts current local
    # observations. Old identities cannot overwrite the current object.
    value={"operational_policy":"local_then_ai","taxonomy_version":TAXONOMY_VERSION,**verification}
    return current_effective_predictions(frame,full,{**meta,"visual_observation":{
        "verification":value,"hand_roi":hand}})["effective_predictions"]


def _view(frame,baseline,enhanced,*,round_number,round_count,remaining,elapsed,state="RECORDING",enhanced_frame=None,verification=None):
    import cv2
    import numpy as np
    from .verification_comparison import _place_chinese_action_prompt,budget_notice_line
    panels=[]
    for index,(predictions,title) in enumerate(((baseline,"V0 ORIGINAL - NO AI / MEMORY / TRAINING"),
        (enhanced,"ADAPTIVE AI + LEARNING - CURRENT ADOPTED OUTPUT"))):
        image=(enhanced_frame if index==1 and enhanced_frame is not None else frame).copy()
        for prediction in predictions:
            box=prediction.get("bbox_xyxy");name=prediction.get("class_name")
            if not box or not name or prediction.get("accepted") is False:continue
            x1,y1,x2,y2=[int(round(v)) for v in box]
            source=prediction.get("source","local");color=(20,220,80) if source=="local" else (255,200,0)
            cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
            cv2.putText(image,f"{name} [{source}]",(max(0,x1),max(14,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
        header=np.zeros((65,frame.shape[1],3),np.uint8)
        cv2.putText(header,title,(6,23),cv2.FONT_HERSHEY_SIMPLEX,.41,(230,230,230),1)
        warning,color=budget_notice_line(verification) if index==1 else ("",(0,220,255))
        if warning:warning=warning.split(" | ",1)[0]+" | local continues"
        cv2.putText(header,warning or f"ROUND {round_number}/{round_count} | {state} | {max(0,remaining):.0f}s",(6,48),
                    cv2.FONT_HERSHEY_SIMPLEX,.35 if warning else .43,color,1)
        panels.append(np.vstack((header,image)))
    image=np.hstack(panels)
    if state=="RECORDING":
        stage=min(3,int(elapsed/max(.001,(elapsed+remaining)/4)))
        prompt=f"第 {round_number}/{round_count} 轮：{ACTION_ZH[stage]}\n本轮剩余 {max(0,remaining):.0f} 秒；左侧原版始终冻结，右侧先采用本地结果，再结合有效 AI／用户确认。"
    else:prompt=f"第 {round_number}/{round_count} 轮采集已结束，正在完成复核和批次学习。\n数据不足会明确跳过；验证未改善不会切换模型。按 Q 可停止后续轮次。"
    return _place_chinese_action_prompt(image,prompt,image.shape[0],cv2,np)


def _default_pair_factory(args):
    models={}
    def create(context):
        from .camera_candidate_training import _load_yolo
        from .live_yolo import warmup_models
        paths={"baseline":context["baseline_model_path"],"candidate":context["enhanced_model_path"]}
        for path in paths.values():
            if path not in models:models[path]=_load_yolo(path)
        selected={role:models[path] for role,path in paths.items()}
        # Actual warmup is deferred until a current frame is available.
        result=SharedHandROIPair(selected,paths,args,context["round_id"],independent_stills=False)
        result._closed_loop_needs_warmup=True
        return result
    return create


def _default_reader(args,publication_sink=None):
    import cv2
    from .live_camera import LatestFrameReader
    from .live_yolo import _open_capture,timestamp_utc
    return LatestFrameReader(lambda:_open_capture(cv2,args),timestamp=timestamp_utc,publication_sink=publication_sink).start()


def _skip_learning(reason):return {"status":"SKIPPED","reason":reason,"training_started":False,"training_completed":False,"accepted":False}


def _learning_cycle_summary(context,verification_events,feedback_events,frame_reviews,outcome,*,simulation=False,natural=False,adaptive_samples=()):
    """Report observed steps, never call enabled/skipped stages successful."""
    ai_results=[event for event in verification_events if event.get("event_type")=="verification_result"
        and isinstance(event.get("result"),dict) and event["result"].get("status") in
        ("confirmed_candidate","ambiguous","unknown")]
    presented=sum(event.get("event_type")=="training_review_source_presented" for event in feedback_events)
    confirmations=sum(event.get("event_type")=="training_frame_human_confirmed" for event in feedback_events)
    memory=sum(event.get("event_type")=="training_review_memory_import_imported"
        and event.get("memory_persisted") is True for event in feedback_events)
    validation=outcome.get("validation")
    stages={"ai_result_received":bool(ai_results),"training_source_presented":bool(presented),
        "whole_image_human_confirmation":bool(confirmations),"recognition_memory_saved":bool(memory),
        "qualified_training_review_available":bool(frame_reviews),
        "batch_training_completed":outcome.get("training_completed") is True,
        "candidate_validation_finished":isinstance(validation,dict) and type(validation.get("accepted")) is bool}
    if natural:
        stages={"ai_result_received":bool(ai_results),"qualified_object_training_samples":bool(adaptive_samples or frame_reviews),
            "batch_training_completed":outcome.get("training_completed") is True,
            "candidate_validation_finished":isinstance(validation,dict) and type(validation.get("accepted")) is bool}
    complete=all(stages.values())
    return {"schema_version":"camera_learning_cycle_status_v1","created_at_utc":_stamp(),
        "round_id":context["round_id"],"simulation":bool(simulation),
        "dialogue_policy":"natural_live_object" if natural else "explicit_legacy_image_review",
        "voice_confirmation_required_for_every_high_confidence_sample":False if natural else True,
        "admitted_object_samples":len(adaptive_samples),
        "status":"COMPLETED" if complete else "INCOMPLETE", "observed_stages":stages,
        "missing_steps":[key for key,value in stages.items() if not value],
        "whole_image_confirmations":confirmations,"source_presentations":presented,
        "persisted_memory_imports":memory,"qualified_review_count":len(frame_reviews),
        "training_status":outcome.get("status"),"training_reason":outcome.get("reason"),
        "candidate_adopted_for_next_round":outcome.get("accepted") is True,
        "validation_rejection_is_not_training_failure":True,"accuracy":None,
        "configuration_is_not_evidence_of_execution":True,"past_observations_rewritten":False}


def _feedback_shutdown_complete(runtime,broker,*,timeout=90.):
    """Do not start offline training while borrowed recognizers still upload."""
    deadline=time.monotonic()+timeout
    worker=getattr(getattr(runtime,"voice_feedback",None),"worker",None)
    while True:
        voice=worker.close(timeout=.02) if worker is not None else {}
        pending=broker.pending_status() if hasattr(broker,"pending_status") else {}
        if (not voice.get("worker_running") and not pending.get("worker_jobs")
                and not pending.get("audio_reserved")):
            return True
        if time.monotonic()>=deadline:return False
        time.sleep(.03)


def _default_validation(previous_candidate_manifest,output_root):
    """Development non-regression only; never certifies independent accuracy."""
    def validate(candidate_manifest,round_record):
        from .camera_candidate_evaluation import evaluate_candidate
        current=evaluate_candidate(candidate_manifest,output_parent=output_root,save_images=False)
        candidate=current["metrics"]["candidate"]
        if previous_candidate_manifest:
            previous=evaluate_candidate(previous_candidate_manifest,output_parent=output_root,save_images=False)
            # Cumulative training may add train images, but acceptance must use
            # exactly the same independently reviewed test pixels and labels.
            def test_identity(result):
                summary=json.loads(local_path(result["summary"]).read_text(encoding="utf-8"))
                return sorted((row["source_frame_sha256"],row["image_sha256"],tuple(row["truth_classes"]))
                              for row in summary["frame_rows"])
            if test_identity(current)!=test_identity(previous):
                return {"accepted":False,"reason":"validation_test_pixels_or_reference_classes_changed",
                    "validation_scope":"old_exposed_development_test_only_not_generalisation"}
            parent=previous["metrics"]["candidate"]
        else:parent=current["metrics"]["baseline"]
        keys=("precision","recall","f1")
        evaluable=all(candidate.get(k) is not None and parent.get(k) is not None for k in keys)
        accepted=bool(evaluable and candidate["precision"]>=parent["precision"] and candidate["recall"]>=parent["recall"]
                      and candidate["f1"]>parent["f1"])
        return {"accepted":accepted,"reason":"development_non_regression_and_f1_improvement" if accepted else
            "development_validation_did_not_establish_improvement","validation_report":current["report"],
            "validation_scope":"old_exposed_development_test_only_not_generalisation",
            "candidate_metrics":candidate,"parent_metrics":parent}
    return validate


def run_closed_loop(options,*,coordinator=None,reader=None,pair_factory=None,runtime_factory=None,
                    broker_factory=None,learner=None,ui=None,clock=time.monotonic):
    """Run explicit acquisition; every hardware/AI/voice owner is injectable."""
    if not (options.execute or options.mock_smoke):
        raise PermissionError("Execution requires --execute or synthetic --mock-smoke")
    if options.backend=="openai" and not options.allow_cloud_vision:
        raise PermissionError("Real cloud vision requires explicit image-upload consent")
    if options.allow_cloud_audio and (not options.local_voice_feedback or options.voice_backend!="openai"):
        raise PermissionError("Cloud audio needs its separate enabled voice path")
    coordinator=coordinator or prepare_experiment(options)[0]
    first_context=None;active_pair=runtime=broker=media=None
    owned_reader=reader;stop=False;completed=[];last_frame=None
    capture_router=_CaptureVideoRouter() if options.record_capture_video else None
    if owned_reader is not None and capture_router is not None:
        attach=getattr(owned_reader,"set_publication_sink",None)
        if not callable(attach):raise ValueError("Injected capture reader must expose set_publication_sink for reception recording")
        attach(capture_router.submit)
    try:
        for round_number in range(1,options.rounds+1):
            context=coordinator.begin_round(round_number);first_context=first_context or context
            args=_runtime_args(options,context)
            _write_new(Path(context["directory"])/"round_admission_caps.json",context["round_admission_caps"])
            if owned_reader is None:owned_reader=_default_reader(args,capture_router.submit if capture_router is not None else None)
            # Keep the default model cache across boundaries; injected factories
            # own their corresponding lightweight/synthetic lifecycle.
            if pair_factory is None:pair_factory=_default_pair_factory(args)
            active_pair=pair_factory(context)
            if runtime_factory is None:
                from .verification_runtime import VerificationRuntime
                runtime=VerificationRuntime(args,context["directory"])
            else:runtime=runtime_factory(args,context)
            _absolute_budget(runtime,options.backend)
            if hasattr(runtime,"logger"):
                # Budget/memory remain shared; evidence CSVs remain per round.
                runtime.logger.directory=Path(context["directory"])/"verification"
            if broker_factory is None:
                from .camera_learning_feedback import LearningFeedbackBroker
                broker=LearningFeedbackBroker(Path(context["directory"])/"feedback",runtime=runtime,
                    round_context=context,args=args,allow_training_images=options.allow_training_images)
            else:broker=broker_factory(args,context,runtime)
            from .verification_review import ReviewedFrameBuffer
            buffer=ReviewedFrameBuffer(max_frames=128,max_bytes=64*1024*1024)
            media=_RoundMedia(Path(context["directory"])/"media",options)
            if capture_router is not None:capture_router.begin(Path(context["directory"])/"media",context["round_id"])
            began=clock();frame_count=0;camera_failures=0;round_events=[]
            last_packet=None;previous_source_id=None;verification_events=[]
            while clock()-began<options.round_seconds and (not options.frames_per_round or frame_count<options.frames_per_round):
                packet=owned_reader.read(timeout=.05)
                if packet is None:continue
                elapsed=clock()-began;frame=packet.get("frame")
                if frame is None:
                    camera_failures+=1;active_pair.reset("CAMERA_DISCONNECTED");runtime.reset("CAMERA_DISCONNECTED")
                    _append(Path(context["directory"])/"capture_events.jsonl",{"event_type":"camera_unavailable",
                        "at_utc":packet.get("timestamp_utc") or _stamp(),"inference_ran":False,
                        "failure_is_not_empty_detection":True,"error":packet.get("error","")})
                    continue
                frame_count+=1;last_frame=frame
                meta={"session_id":context["round_id"],"frame_id":packet.get("source_frame_id",packet.get("sequence",frame_count)),
                    "sample_id":uuid4().hex,"timestamp_utc":packet.get("timestamp_utc") or _stamp(),
                    "received_monotonic":packet.get("received_monotonic",clock()),"camera_status":"CONNECTED",
                    "frame_width":frame.shape[1],"frame_height":frame.shape[0],"source_frame_sha256":_sha(frame),
                    "config":packet.get("config") or {}}
                if getattr(active_pair,"_closed_loop_needs_warmup",False):
                    from .live_yolo import warmup_models
                    active_pair.warmed=warmup_models(active_pair.models,frame,active_pair.args)
                    active_pair._closed_loop_needs_warmup=False
                observed=active_pair.infer(frame,meta)
                full=observed["full_frame"];hand=observed["hand_roi"]
                verification=runtime.process(frame,meta,full["candidate"],observed["common_pose"],observed["common_motion"],hand["candidate"])
                verification_events.extend(verification.get("events") or [])
                baseline_predictions=_local_predictions(frame,full["baseline"],hand["baseline"],meta)
                enhanced_local=_local_predictions(frame,full["candidate"],hand["candidate"],meta)
                enhanced_effective=_effective_predictions(frame,full["candidate"],hand["candidate"],meta,verification)
                broker.observe(frame,meta,full["candidate"],observed["common_pose"],observed["common_motion"],hand["candidate"],verification)
                visual={"sample_id":meta["sample_id"],"pose":observed["common_pose"],"motion":observed["common_motion"],
                        "hand_roi":hand["candidate"],"verification":verification}
                current_packet={"original":frame,"outputs":{"single":full["candidate"]},"meta":{**meta,"visual_observation":visual}}
                buffer.observe(current_packet);last_packet=current_packet
                view=None
                if ui is not None or not options.no_preview or options.record_video or options.snapshot_interval:
                    view=_view(frame,baseline_predictions,enhanced_effective,round_number=round_number,round_count=options.rounds,
                        remaining=options.round_seconds-elapsed,elapsed=elapsed,verification=verification)
                if ui is not None:
                    if ui(view,{"phase":"RECORDING","round_number":round_number,"meta":meta}) is False:stop=True
                elif not options.no_preview:
                    import cv2
                    cv2.imshow(WINDOW,view)
                    training_review=broker.present(cv2)
                    if not training_review and hasattr(runtime,"present_feedback"):
                        runtime.present_feedback(buffer.select(current_packet,reviewed=True),cv2,current_packet=current_packet,
                            current_frame_displayed=True)
                        voice=getattr(runtime,"voice_feedback",None)
                        if voice is not None and voice.live_question_overlay():
                            view=_view(frame,baseline_predictions,enhanced_effective,round_number=round_number,
                                round_count=options.rounds,remaining=options.round_seconds-elapsed,elapsed=elapsed,
                                enhanced_frame=voice.annotate_live(frame,meta,cv2),verification=verification)
                            cv2.imshow(WINDOW,view)
                    if cv2.waitKey(1)&255 in (ord("q"),27):stop=True
                events=broker.drain_events();round_events.extend(events)
                extra={"round_number":round_number,"raw_full_frame":{role:_clean_output(full[role]) for role in full},
                    "round_admission_caps":context["round_admission_caps"],
                    "raw_hand_roi":hand,"common_pose":observed["common_pose"],"common_motion":observed["common_motion"],
                    "shared_roi_signature":observed["roi_signature"],"verification":verification,"feedback_events":events,
                    "pair_processing_ms":observed["pair_processing_ms"],"baseline_never_reads_memory":True,
                    "source_frame_age_ms":max(0.,(clock()-meta["received_monotonic"])*1000),
                    "actual_processed_fps":frame_count/max(.001,clock()-began),
                    "source_frame_gap":(meta["frame_id"]-previous_source_id if isinstance(meta["frame_id"],int)
                        and isinstance(previous_source_id,int) else None),
                    "continuity_claim":"latest-source observations; video holds are not extra captured frames"}
                previous_source_id=meta["frame_id"]
                coordinator.append_observation(meta,baseline_predictions,enhanced_local,enhanced_effective,extra=extra)
                _append(Path(context["directory"])/"raw_closed_loop_observations.jsonl",{**meta,**extra,
                    "baseline_predictions":baseline_predictions,"enhanced_local_predictions":enhanced_local,"enhanced_predictions":enhanced_effective})
                _append_csv(Path(context["directory"])/"closed_loop_observations.csv",meta,context,
                            baseline_predictions,enhanced_local,enhanced_effective,extra)
                if view is not None:media.observe(frame,view,meta,timestamp_seconds=clock())
                if stop:break
            capture_state=capture_router.stop() if capture_router is not None else {"enabled":False}
            media_state=media.close();media_state["camera_reception_video"]=capture_state;media=None
            if active_pair is not None:active_pair.close();active_pair=None
            round_record=coordinator.finish_round({"valid_frames":frame_count,"camera_failures":camera_failures,
                "round_admission_caps":context["round_admission_caps"],
                "participant_actions_verified":False,"recording_seconds":clock()-began,"media":media_state,
                "stopped_by_user":stop,"accuracy":None})
            if (getattr(options,"legacy_whole_image_review",False) and options.local_voice_feedback and options.allow_training_images and not stop
                    and callable(getattr(broker,"offer_round_review",None))):
                # This explicit experiment review is separate from ordinary
                # live interaction questions. The broker presents one retained
                # historical source card; offering never certifies its boxes.
                offer=broker.offer_round_review()
                event={"event_type":"inter_round_training_review_offer","timestamp_utc":_stamp(),
                    "round_id":context["round_id"],"offer":offer,"automatic_confirmation":False}
                round_events.append(event)
                _write_new(Path(context["directory"])/"inter_round_training_review_offer.json",event)
            # A class answer can finish just after capture ends. Keep its exact
            # frozen source available for a bounded human review grace period;
            # do not append new observations or schedule any new AI request.
            grace_end=clock()+options.feedback_grace_seconds
            while options.local_voice_feedback and last_packet is not None and not stop and clock()<grace_end:
                import cv2
                current_meta=last_packet["meta"];visual=current_meta["visual_observation"]
                broker.observe(last_packet["original"],current_meta,last_packet["outputs"]["single"],
                    visual["pose"],visual["motion"],visual["hand_roi"],visual["verification"])
                active=broker.present(cv2)
                cv2.imshow(WINDOW,_view(last_packet["original"],baseline_predictions,enhanced_effective,
                    round_number=round_number,round_count=options.rounds,remaining=grace_end-clock(),elapsed=0,state="FEEDBACK",
                    verification=visual["verification"]))
                if not active and hasattr(runtime,"present_feedback"):
                    runtime.present_feedback(buffer.select(last_packet,reviewed=True),cv2,current_packet=last_packet,
                        current_frame_displayed=False)
                # present_feedback can just have delivered a class answer;
                # consume it before deciding that no whole-frame review exists.
                broker.observe(last_packet["original"],current_meta,last_packet["outputs"]["single"],
                    visual["pose"],visual["motion"],visual["hand_roi"],visual["verification"])
                round_events.extend(broker.drain_events())
                if hasattr(broker,"pending_status"):
                    pending=broker.pending_status()
                    if not pending.get("question_pending") and not pending.get("worker_jobs") and not pending.get("audio_reserved"):
                        break
                if cv2.waitKey(30)&255 in (ord("q"),27):stop=True
                time.sleep(.02)
            # Close feedback on the UI thread; no answer is invented at timeout.
            if options.local_voice_feedback and clock()>=grace_end and hasattr(broker,"pending_status"):
                pending=broker.pending_status()
                if pending.get("question_pending") or pending.get("worker_jobs") or pending.get("audio_reserved"):
                    round_events.append({"event_type":"incomplete_feedback_unavailable","status":"PENDING_NOT_AUTO_CONFIRMED",
                        "reason":"bounded_feedback_grace_expired","pending":pending,"timestamp_utc":_stamp()})
            round_events.extend(broker.close() or [])
            frame_reviews=broker.export_ready_reviews();closing_broker=broker;broker=None
            snapshot=coordinator.learning_snapshot();round_record.update(snapshot)
            previous=options.initial_candidate_manifest
            enhanced=getattr(coordinator,"current_enhanced",{}) or {}
            previous=enhanced.get("candidate_manifest") or enhanced.get("manifest_path") or previous
            def boundary():
                if hasattr(closing_broker,"wait_for_idle"):
                    idle=closing_broker.wait_for_idle(timeout=45.)
                    if not idle.get("quiescent"):
                        runtime.close()
                        _write_new(Path(context["directory"])/"feedback_shutdown_unavailable.json",
                            {"status":"ABORTED_NO_NEXT_ROUND_OR_TRAINING","pending":idle,"timestamp_utc":_stamp()})
                        return {**_skip_learning("feedback_shutdown_timeout_no_training"),"abort_experiment":True}
                # Explicit human confirmation may have queued a local memory
                # import. Preserve its actual final receipt after quiescence;
                # none of these late events rewrites recorded predictions.
                round_events.extend(closing_broker.drain_events())
                events=runtime.close() or []
                verification_events.extend(events)
                _write_new(Path(context["directory"])/"late_verification_events.json",{"events":events,
                    "applied_to_past_observations":False,"feedback_events":round_events})
                if not _feedback_shutdown_complete(runtime,closing_broker):
                    return {**_skip_learning("feedback_shutdown_timeout_no_training"),"abort_experiment":True}
                if stop:return _skip_learning("user_stopped_no_further_training")
                if learner is None:return _skip_learning("no_reviewed_seed_dataset_or_batch_trainer_configured")
                callback=_default_validation(previous,Path(context["directory"])/"validation")
                adaptive=(closing_broker.export_training_admissions() if callable(getattr(closing_broker,"export_training_admissions",None)) else [])
                _write_new(Path(context["directory"])/"object_training_queue_snapshot.json",{"admission_manifests":adaptive,
                    "training_label_sources_separate":True,"pseudo_labels_are_ground_truth":False})
                return learner.run_boundary(round_record,frame_reviews,previous_candidate_manifest=previous,
                    execute=options.execute_training,validation_callback=callback,adaptive_samples=adaptive)
            with ThreadPoolExecutor(max_workers=1,thread_name_prefix="FocusBuddyRoundLearning") as worker:
                future=worker.submit(boundary)
                while not future.done():
                    packet=owned_reader.read(timeout=.03)
                    if packet is not None and packet.get("frame") is not None:last_frame=packet["frame"]
                    if last_frame is not None and (ui is not None or not options.no_preview):
                        waiting=_view(last_frame,[],[],round_number=round_number,round_count=options.rounds,remaining=0,elapsed=0,state="LEARNING",
                            verification=(last_packet or {}).get("meta",{}).get("visual_observation",{}).get("verification"))
                        if ui is not None:
                            if ui(waiting,{"phase":"LEARNING","round_number":round_number}) is False:stop=True
                        else:
                            import cv2
                            cv2.imshow(WINDOW,waiting)
                            if cv2.waitKey(1)&255 in (ord("q"),27):stop=True
                    time.sleep(.02)
                try:outcome=future.result()
                except Exception as error:outcome={"status":"FAILED","reason":type(error).__name__,"training_started":False,"accepted":False}
            runtime=None
            _write_new(Path(context["directory"])/"learning_cycle_status.json",
                _learning_cycle_summary(context,verification_events,round_events,frame_reviews,outcome,
                    simulation=options.mock_smoke,natural=not getattr(options,"legacy_whole_image_review",False),
                    adaptive_samples=(closing_broker.export_training_admissions() if callable(getattr(closing_broker,"export_training_admissions",None)) else [])))
            if outcome.get("abort_experiment"):stop=True
            if stop and outcome.get("accepted"):
                outcome={**outcome,"status":"REJECTED","accepted":False,"reason":"completed_after_user_stop_not_adopted"}
            status=outcome.get("status","").upper()
            translated=({"status":"completed","candidate_manifest":outcome["candidate_manifest"],
                "accepted":bool(outcome.get("accepted")),"details":outcome}
                if status in ("ACCEPTED","REJECTED","TRAINED_PENDING_VALIDATION") and outcome.get("candidate_manifest") else
                {"status":"skipped","reason":outcome.get("reason",status or "unknown"),"details":outcome})
            completed.append(coordinator.record_learning_outcome(translated))
            if stop:return coordinator.abort_experiment("user_requested_stop")
        return coordinator.finish_experiment()
    except BaseException as error:
        try:coordinator.abort_experiment("runner_failed_"+type(error).__name__)
        except Exception:pass
        raise
    finally:
        if media is not None:media.close()
        if capture_router is not None:capture_router.stop()
        if broker is not None:broker.close()
        if runtime is not None:runtime.close()
        if active_pair is not None:active_pair.close()
        if owned_reader is not None:owned_reader.close(timeout=6.)
        if not options.no_preview:
            import cv2
            cv2.destroyAllWindows()


class _SyntheticReader:
    def __init__(self):self.index=0;self.closed=False
    def read(self,timeout=.05):
        import numpy as np
        self.index+=1;frame=np.arange(80*120*3,dtype=np.uint8).reshape(80,120,3)
        frame=frame.copy();frame[20:65,20:50]=(self.index%100,220,40)
        return {"frame":frame,"source_frame_id":self.index,"timestamp_utc":_stamp(),"received_monotonic":time.monotonic()}
    def close(self,timeout=6.):self.closed=True;return True


class _SyntheticPair:
    def __init__(self,context):self.context=context
    def infer(self,frame,meta):
        output={"model_name":"SIMULATED_NOT_LOADED","inference_status":"OK","inference_ms":0.,
            "raw_detections":[{"class_name":"bottle","class_id":39,"confidence":.5,"bbox_xyxy":[20.,20.,50.,65.]}],"config":{},"error":""}
        hand={"status":"FULL_FRAME_FALLBACK","fallback_reason":"SIMULATED_NO_WRISTS","rois":[],"additional_inference_ms":0.,
              **{key:meta[key] for key in ("session_id","frame_id","sample_id","source_frame_sha256")}}
        return {"full_frame":{role:deepcopy(output) for role in ("baseline","candidate")},
            "hand_roi":{role:deepcopy(hand) for role in ("baseline","candidate")},
            "common_pose":{"status":"SIMULATED","landmarks":[]},"common_motion":{},"roi_signature":[],"pair_processing_ms":0.}
    def reset(self,reason):pass
    def close(self):pass


class _SyntheticBroker:
    def observe(self,*args):return {"status":"SIMULATED_NO_HUMAN_LABELS"}
    def present(self,cv2):return False
    def drain_events(self):return []
    def export_ready_reviews(self):return []
    def close(self):return []


class _SyntheticLearner:
    def run_boundary(self,*args,**kwargs):return _skip_learning("SIMULATED_no_real_training_or_human_frames")


def get_args(argv=None):
    from .verification_profiles import PROFILES,get_profile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-manifest",required=True)
    parser.add_argument("--initial-candidate-manifest")
    parser.add_argument("--output-root",default="data/Camera/cameraActivityDataCollection/verification/learning/closed_loop")
    parser.add_argument("--camera-url",default="http://192.168.1.190:81/stream")
    parser.add_argument("--rounds",type=int,default=3);parser.add_argument("--round-seconds",type=float,default=120.)
    parser.add_argument("--frames-per-round",type=int,default=0)
    parser.add_argument("--backend",choices=("mock","openai"),default="mock")
    parser.add_argument("--prepare-only",action="store_true");parser.add_argument("--execute",action="store_true")
    parser.add_argument("--mock-smoke",action="store_true",help="Synthetic frames and model doubles; no real camera/model/voice/training")
    parser.add_argument("--allow-cloud-vision",action="store_true");parser.add_argument("--allow-cloud-audio",action="store_true")
    parser.add_argument("--allow-training-images",action="store_true");parser.add_argument("--execute-training",action="store_true")
    parser.add_argument("--seed-selections",help="Existing reviewed train/val/test selections JSON; no automatic dataset collection")
    parser.add_argument("--class-aliases",help="Explicit user-confirmed JSON class_aliases/mapping; never inferred from names")
    parser.add_argument("--training-epochs",type=int,default=10)
    parser.add_argument("--feedback-grace-seconds",type=float,default=120.)
    parser.add_argument("--vision-calls",type=int,default=12);parser.add_argument("--vision-usd",type=float,default=3.)
    parser.add_argument("--profile",choices=tuple(PROFILES),default=None,
        help="Vision profile; defaults to live. An explicit older Sol61 max request retains sol61-max bounds")
    parser.add_argument("--max-request-usd",type=float,default=None)
    parser.add_argument("--ai-model",default=None);parser.add_argument("--reasoning",choices=("none","low","medium","high","max"),default=None)
    parser.add_argument("--ai-max-output-tokens",type=int,default=None)
    parser.add_argument("--ai-timeout-seconds",type=float,default=None)
    parser.add_argument("--ai-response-style",choices=("standard","concise","compact"),default=None)
    parser.add_argument("--input-usd-per-million",type=float,help="Explicitly confirmed current provider input-token rate")
    parser.add_argument("--output-usd-per-million",type=float,help="Explicitly confirmed current provider output-token rate")
    parser.add_argument("--local-voice-feedback",action="store_true")
    parser.add_argument("--legacy-whole-image-review",action="store_true",
        help="Explicit historical source-card audit; default uses natural live object dialogue")
    parser.add_argument("--ai-auto-training-confidence",type=float,default=.9)
    parser.add_argument("--verification-threshold",type=float,default=.90,
        help="YOLO low-confidence AI review threshold; independent of automatic training label confidence")
    parser.add_argument("--verification-track-gap",type=float,default=3.)
    parser.add_argument("--voice-language",choices=("zh-CN","en-US"),default="en-US")
    parser.add_argument("--voice-backend",choices=("local","openai"),default="local")
    parser.add_argument("--voice-profile",choices=("system","c-bright","cosyvoice-english","cosyvoice-native"))
    parser.add_argument("--voice-daily-usd",type=float,default=.01)
    parser.add_argument("--voice-energy-threshold",type=float,default=.012,
        help="Explicit microphone energy calibration; existing default is unchanged")
    parser.add_argument("--voice-local-fallback",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--voice-ai-wait-seconds",type=float,default=5.)
    parser.add_argument("--record-video",action="store_true");parser.add_argument("--snapshot-interval",type=float,default=0.)
    parser.add_argument("--video-source",choices=("comparison","original","both"),default="comparison")
    parser.add_argument("--record-capture-video",action="store_true",help="Also record same-reader camera receptions independently of inference, bounded queue/local only")
    parser.add_argument("--no-preview",action="store_true");parser.add_argument("--user-id",default="local");parser.add_argument("--scene-id")
    parser.add_argument("--conf",type=float,default=.25);parser.add_argument("--iou",type=float,default=.5);parser.add_argument("--imgsz",type=int,default=640)
    args=parser.parse_args(argv)
    # Preserve explicitly selected model/effort. In particular, an old explicit
    # Sol61 max launch must not inherit the smaller live response bound.
    args.profile=args.profile or ("sol61-max" if args.reasoning=="max" and args.ai_model in (None,"gpt-6.1-sol") else "live")
    profile=get_profile(args.profile)
    if args.ai_model is None:args.ai_model=profile["model"]
    if args.reasoning is None:args.reasoning=profile["reasoning_effort"]
    if args.max_request_usd is None:args.max_request_usd=profile["max_request_usd"]
    max_override=args.reasoning=="max" and profile["reasoning_effort"]!="max"
    if args.ai_max_output_tokens is None:args.ai_max_output_tokens=32768 if max_override else profile["max_output_tokens"]
    if args.ai_timeout_seconds is None:args.ai_timeout_seconds=180. if max_override else profile["timeout_seconds"]
    if args.ai_response_style is None:args.ai_response_style=profile["response_style"]
    args.ai_max_context_crops=profile["max_context_crops"]
    args.ai_context_view_policy=profile["context_view_policy"]
    if not 128<=args.ai_max_output_tokens<=32768:parser.error("AI output bound must be in [128,32768]")
    if not math.isfinite(args.ai_timeout_seconds) or not 0<args.ai_timeout_seconds<=600:parser.error("AI timeout must be finite in (0,600]")
    if not 1<=args.rounds<=10 or not 0<args.round_seconds<=3600 or args.frames_per_round<0:parser.error("Invalid round limits")
    if not 0<=args.conf<=1 or not 0<args.iou<=1 or args.imgsz<=0:parser.error("Invalid inference parameters")
    if not 0<=args.vision_calls<=1000:parser.error("Explicit experiment-total request cap must be in [0,1000]")
    if not 0<=args.vision_usd<=3 or not 0<args.max_request_usd<=3:parser.error("Experiment estimate remains capped at USD3; request reservation must be in (0,3]")
    if not 0<=args.feedback_grace_seconds<=120:parser.error("Feedback grace period must be bounded to 0..120 seconds")
    if args.execute and args.backend=="openai" and any(value is None or value<=0 for value in (args.input_usd_per_million,args.output_usd_per_million)):
        parser.error("Real API execution requires explicitly confirmed current token prices")
    if args.prepare_only and (args.execute or args.mock_smoke):parser.error("Preparation cannot execute")
    if args.execute and args.backend=="openai" and not args.allow_cloud_vision:parser.error("Real API calls require --allow-cloud-vision")
    if args.execute_training and (not args.allow_training_images or not args.seed_selections):parser.error("Training requires opted-in reviewed image data and explicit seed selections")
    if args.allow_cloud_audio and (not args.local_voice_feedback or args.voice_backend!="openai"):parser.error("Cloud audio requires its separate enabled voice path")
    if args.no_preview and args.local_voice_feedback:parser.error("Voice confirmation requires an actual source preview")
    if not math.isfinite(args.voice_energy_threshold) or not .0005<=args.voice_energy_threshold<=.05:
        parser.error("voice-energy-threshold must be finite in [.0005,.05]")
    if not math.isfinite(args.ai_auto_training_confidence) or not .5<=args.ai_auto_training_confidence<=1:
        parser.error("ai-auto-training-confidence must be finite in [.5,1]")
    if not math.isfinite(args.verification_threshold) or not 0<args.verification_threshold<=1:
        parser.error("verification-threshold must be finite in (0,1]")
    if not math.isfinite(args.verification_track_gap) or args.verification_track_gap<=0:
        parser.error("verification-track-gap must be finite and positive")
    if not math.isfinite(args.voice_ai_wait_seconds) or not 0<=args.voice_ai_wait_seconds<=30:
        parser.error("voice-ai-wait-seconds must be finite in [0,30]")
    if args.record_capture_video and not args.record_video:parser.error("Camera reception video is an additional explicit --record-video opt-in")
    if args.mock_smoke:
        if args.backend!="mock" or args.allow_cloud_vision or args.allow_cloud_audio:parser.error("Synthetic smoke cannot upload media")
        args.no_preview=True;args.local_voice_feedback=False;args.execute_training=False;args.frames_per_round=args.frames_per_round or 3
        args.record_video=False;args.record_capture_video=False;args.snapshot_interval=0.
    return args


def main(argv=None):
    options=get_args(argv)
    coordinator,plan=prepare_experiment(options)
    print(json.dumps(plan,ensure_ascii=False,indent=2),flush=True)
    if not (options.execute or options.mock_smoke):return plan
    if options.execute and options.backend=="openai":
        import os
        from .ai_pose_client import load_api_key
        # Reuse the previously configured credential only in explicit paid
        # execution. Preparation/import/mock never reads or prints a key.
        os.environ["OPENAI_API_KEY"]=load_api_key()
    learner=None
    if options.seed_selections:
        from .camera_learning_batch import RoundBatchTrainer
        seeds=json.loads(local_path(options.seed_selections).read_text(encoding="utf-8"))
        aliases=None
        if options.class_aliases:
            aliases=json.loads(local_path(options.class_aliases).read_text(encoding="utf-8"))
            if isinstance(aliases,dict):aliases=aliases.get("class_aliases",aliases.get("mapping",aliases))
            if not isinstance(aliases,dict) or not all(isinstance(k,str) and isinstance(v,str) for k,v in aliases.items()):
                raise ValueError("Class aliases require an explicit string-to-string JSON mapping")
        learner=RoundBatchTrainer(seeds,options.baseline_manifest,coordinator.directory/"learning",
            epochs=options.training_epochs,min_new_frames=1,class_aliases=aliases)
    if options.mock_smoke:
        result=run_closed_loop(options,coordinator=coordinator,reader=_SyntheticReader(),pair_factory=_SyntheticPair,
            broker_factory=lambda *args:_SyntheticBroker(),learner=_SyntheticLearner())
    else:result=run_closed_loop(options,coordinator=coordinator,learner=learner)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result


if __name__=="__main__":main()
