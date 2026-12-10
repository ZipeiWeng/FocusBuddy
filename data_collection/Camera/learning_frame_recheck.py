"""Bounded offline recheck of one to four immutable saved experiment sources.

Preparation is the default; mock execution stays separate from the paid ledger.
No camera, training or accuracy claims. Cloud execution requires explicit image
consent and a fresh externally authorised budget. Failed attempts are not retried.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import threading
import time
from uuid import uuid4

if __package__:
    from .ai_pose_client import load_api_key
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, annotate_result
    from .verification_engine import BudgetLedger, VerificationConfig, _observed_objects
    from .verification_provider import MockVisionProvider, OpenAIVisionProvider
    from .verification_scene_review import _validated_trial_source
    from .verification_saved_frame_trial import _render, _targets, _usage_cost
    from .verification_trial import VerificationTrialRecorder
else:
    from ai_pose_client import load_api_key
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, annotate_result
    from verification_engine import BudgetLedger, VerificationConfig, _observed_objects
    from verification_provider import MockVisionProvider, OpenAIVisionProvider
    from verification_scene_review import _validated_trial_source
    from verification_saved_frame_trial import _render, _targets, _usage_cost
    from verification_trial import VerificationTrialRecorder


VERSION = "learning_saved_frame_recheck_v1"
SCOPE = "OFFLINE_SAVED_SOURCE_RECHECK_NOT_LIVE_OR_GROUND_TRUTH"
SETTINGS = {"model": "gpt-6.2-sol", "reasoning_effort": "max", "max_output_tokens": 32768,
    "timeout_seconds": 600., "input_usd_per_million": 2., "output_usd_per_million": 10.,
    "input_reservation_factor": 1.25, "max_calls": 4, "lifetime_usd": 2., "max_request_usd": .50,
    "context_crops": True, "max_context_crops": 1, "context_crop_padding": .35,
    "taxonomy_version": TAXONOMY_VERSION}
IDENTITY = ("source_id", "session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")


def _write(path, value):
    with local_path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load_sources(path):
    directory = local_path(path)
    if directory.name == "manifest.json":
        directory = directory.parent
    data = (directory/"manifest.json").read_bytes(); manifest = json.loads(data)
    if manifest.get("schema_version") != "verification_trial_v1":
        raise ValueError("Expected an existing verification trial")
    sources, seen = [], set()
    for record in manifest.get("records", []):
        if record.get("source_status") != "AVAILABLE":
            continue
        source, _, pixels, _ = _validated_trial_source(directory, record)
        event = record.get("event") or {}
        identity = tuple(source.get(k) for k in ("session_id", "frame_id", "sample_id", "source_frame_sha256"))
        if any(v is None for v in identity) or identity in seen:
            raise ValueError("Saved original frame identities must be unique and complete")
        if any(source.get(k) != event.get(k) for k in ("session_id", "frame_id", "sample_id")):
            raise ValueError("Source and event identities disagree")
        if pixels.shape[:2] != (source.get("frame_height"), source.get("frame_width")):
            raise ValueError("Source dimensions disagree")
        source = {**deepcopy(source), "source_id": str(len(sources)+1)}
        sources.append((source, pixels, deepcopy(event))); seen.add(identity)
    if not 1 <= len(sources) <= SETTINGS["max_calls"] or len({s[0]["session_id"] for s in sources}) != 1:
        raise ValueError("Expected one to four original sources from a single experiment session")
    return directory, hashlib.sha256(data).hexdigest(), sources


def prepare(trial, output):
    trial, digest, sources = load_sources(trial)
    directory = local_path(output)
    if directory.is_relative_to(trial):
        raise ValueError("Prepare a separate directory outside the historical trial")
    directory.mkdir(parents=True, exist_ok=False)
    (directory/".gitignore").write_text("*\n", encoding="utf-8")
    reservation = (65536*SETTINGS["input_usd_per_million"]*SETTINGS["input_reservation_factor"]+
                   SETTINGS["max_output_tokens"]*SETTINGS["output_usd_per_million"])/1e6
    plan = {"schema_version": VERSION, "run_id": uuid4().hex, "experiment_scope": SCOPE,
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_trial": str(trial),
        "source_manifest_sha256": digest, "settings": deepcopy(SETTINGS),
        "conservative_provider_reservation_usd": reservation, "api_default": "disabled",
        "source_images_copied": False, "accuracy_computed": False,
        "real_run_requires": ["--mode run", "--ai-verification openai", "--allow-cloud-vision"],
        "sources": [{**{k:s.get(k) for k in (*IDENTITY,"image_path","image_sha256","frame_width","frame_height")},
                     "original_request_id": e.get("request_id")} for s, _, e in sources]}
    _write(directory/"run_plan.json", plan)
    return plan


def _usable(result):
    return (result.get("schema_validated") is True and result.get("response_status") == "completed" and
        result.get("annotation_transport_status") == "valid" and
        result.get("status") in ("confirmed_candidate", "ambiguous", "unknown") and
        isinstance(result.get("observed_objects"), list) and not result.get("error_code") and
        result.get("reason") not in ("incomplete_response", "model_refusal", "invalid_structured_response"))


def _attempts(ledger, directory):
    rows=[]
    for request_id, stamp, cost, known, status in ledger.db.execute(
            "SELECT request_id,stamp,cost,actual_known,status FROM requests ORDER BY stamp,rowid"):
        source_file=directory/"provider_results"/(request_id+"_source_provenance.json")
        result_file=directory/"provider_results"/(request_id+"_provider_result.json")
        source=json.loads(source_file.read_text(encoding="utf-8")) if source_file.exists() else {}
        result=json.loads(result_file.read_text(encoding="utf-8")) if result_file.exists() else {}
        rows.append({**source,"request_id":request_id,"started_unix":stamp,"budget_charge_usd":cost,
            "actual_cost_known":bool(known),"ledger_status":status,"result_available":result_file.exists(),
            "structured_result_usable":_usable(result),"status":result.get("status","RESULT_MISSING"),
            "error_code":result.get("error_code"),"usage":result.get("usage")})
    return rows


def run(args, *, provider=None):
    if args.mode == "run" and args.ai_verification == "openai" and args.allow_cloud_vision is not True:
        raise PermissionError("Explicit consent for this additional saved-image/cloud budget is required")
    output = local_path(args.output)
    if not output.exists():
        prepare(args.trial, output)
    plan = json.loads((output/"run_plan.json").read_text(encoding="utf-8"))
    trial, digest, sources = load_sources(args.trial)
    if (plan.get("schema_version") != VERSION or plan.get("source_trial") != str(trial) or
            plan.get("source_manifest_sha256") != digest or plan.get("settings") != SETTINGS or
            plan.get("sources") != [{**{k:s.get(k) for k in (*IDENTITY,"image_path","image_sha256","frame_width","frame_height")},
                "original_request_id":e.get("request_id")} for s,_,e in sources]):
        raise ValueError("Prepared sources or settings changed; historical data will not be altered")
    if args.mode == "prepare":
        return {"plan":str(output/"run_plan.json"),"source_count":len(sources),"api_calls":0,"images_copied":False}
    if not 1 <= args.max_concurrent <= 3:
        raise ValueError("Concurrency must be in [1,3]")
    if args.ai_verification == "openai" and provider is None:
        # An already-open IDE need not inherit a newly configured Windows User
        # environment variable. Reuse the existing environment-only loader;
        # fail before creating/reserving any paid ledger when it is absent.
        key = load_api_key()
        if not isinstance(key, str) or not key.strip():
            raise ValueError("OPENAI_API_KEY is not configured")
        os.environ["OPENAI_API_KEY"] = key.strip()
    # Mock calls never consume/reset an already-authorised paid run or ledger.
    directory = output if args.ai_verification == "openai" else output/("mock_"+uuid4().hex[:12])
    if directory != output:
        directory.mkdir(exist_ok=False); (directory/".gitignore").write_text("*\n",encoding="utf-8")
    lock = sqlite3.connect(str(directory/"execution_lock.sqlite3"),timeout=0.)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.Error:
        lock.close(); raise ValueError("Another saved-source recheck is already active") from None
    config = VerificationConfig(hourly_call_limit=4,daily_call_limit=4,hourly_cost_limit_usd=2.,
        daily_cost_limit_usd=2.,max_request_cost_usd=.50,budget_path=str(directory/"lifetime_budget.sqlite3"))
    ledger = None; recorder = None; new_results = []; new_started = 0
    try:
        ledger=BudgetLedger(config,is_mock=args.ai_verification=="mock")
        previous=_attempts(ledger,directory)
        if previous and not args.resume:
            raise ValueError("Existing attempts require --resume; the lifetime budget cannot reset")
        if len(previous)>4 or sum(r["budget_charge_usd"] for r in previous)>2.+1e-10:
            raise ValueError("Persisted lifetime budget is exhausted or inconsistent")
        for index, item in enumerate(previous):
            if any(item.get(k)!=sources[index][0].get(k) for k in IDENTITY) or not item["structured_result_usable"]:
                raise ValueError("A previous attempt failed/is incomplete; no automatic retry or later source is allowed")
        if len(previous)==len(sources):
            return {"directory":str(directory),"new_started_calls":0,"attempts":previous,"already_completed":True}
        results_directory=directory/"provider_results"; results_directory.mkdir(exist_ok=True)
        active=threading.local()
        def transport(payload,key,*,timeout):
            if __package__:
                from .ai_pose_client import post_response
            else:
                from ai_pose_client import post_response
            safe=deepcopy(payload)
            for message in safe.get("input",[]):
                for content in message.get("content",[]):
                    if "image_url" in content:
                        content["image_url"]="[same-source image omitted; see provenance hashes]"
            _write(results_directory/(active.request_id+"_request_metadata.json"),safe)
            response=post_response(payload,key,timeout=timeout)
            _write(results_directory/(active.request_id+"_raw_api_response.json"),response)
            return response
        if provider is None:
            provider=(OpenAIVisionProvider(allow_cloud=True,model=SETTINGS["model"],reasoning_effort="max",
                max_output_tokens=32768,timeout=600.,input_usd_per_million=2.,output_usd_per_million=10.,
                context_crops=True,max_context_crops=1,context_crop_padding=.35,
                taxonomy_version=TAXONOMY_VERSION,transport=transport)
                if args.ai_verification=="openai" else MockVisionProvider(taxonomy_version=TAXONOMY_VERSION))
        required=getattr(provider,"required_reservation_usd",None)
        if not isinstance(required,(int,float)) or required<0 or max(required,plan["conservative_provider_reservation_usd"])>.50:
            raise ValueError("Provider reservation exceeds this prepared per-request cap")
        recorder=VerificationTrialRecorder(directory,sources[0][0]["session_id"],max_samples=4,comparison_renderer=_render)
        pending=iter(sources[len(previous):]); first_completed=bool(previous); stopped=False

        def reserve(item):
            nonlocal new_started
            source,image,event=item
            rows=_attempts(ledger,directory)
            if len(rows)>=4 or sum(r["budget_charge_usd"] for r in rows)+.50>2.+1e-10:
                return None
            request_id=uuid4().hex; meta={k:source.get(k) for k in IDENTITY}
            width,height=image.shape[1],image.shape[0]
            pixels=image.copy(); pixels.setflags(write=False)
            request={**meta,"request_id":request_id,"image":pixels,"image_scope":"full_frame","scope":"whole_frame_offline",
                "image_crop_bbox_xyxy":[0,0,width,height],"source_image_size":[width,height],
                "target_bbox_xyxy":[0,0,width,height],"targets":_targets(event,width,height)}
            allowed,reason=ledger.reserve(request_id,time.time(),reservation=.50)
            if not allowed:
                return None
            _write(results_directory/(request_id+"_source_provenance.json"),{**meta,"original_request_id":event.get("request_id"),
                "run_id":plan["run_id"],"source_manifest_sha256":digest,"request_cap_usd":.50})
            new_started+=1
            return source,image,event,request,meta

        def verify(item):
            request=item[3]; active.request_id=request["request_id"]; started=time.monotonic()
            try:
                result=provider.verify(request)
                if not isinstance(result,dict):
                    raise ValueError("Provider returned no structured result")
                result=deepcopy(result)
                result.setdefault("latency_ms",round((time.monotonic()-started)*1000,3))
                cost=_usage_cost(result.get("usage") or {},SETTINGS)
                # Never trust an unsubstantiated estimated cost when usage is missing.
                result.pop("estimated_cost_usd",None)
                if cost is not None:
                    result["estimated_cost_usd"]=cost
                result["observed_objects"]=_observed_objects(result,request)
                result=annotate_result(result,version=TAXONOMY_VERSION)
            except Exception as error:
                result={"status":"error","error_code":"saved_source_provider_or_validation_error", "error_type":type(error).__name__,
                    "object_class":None,"observed_objects":[],"usage":None,"is_mock":args.ai_verification=="mock"}
            _write(results_directory/(request["request_id"]+"_provider_result.json"),result)
            return result

        def record(item,result):
            source,image,old_event,request,meta=item
            ledger.settle(request["request_id"],result)
            width,height=image.shape[1],image.shape[0]
            event={**meta,"event_type":"verification_result","request_id":request["request_id"],
                "event_id":old_event.get("event_id"),"original_request_id":old_event.get("request_id"),
                "experiment_scope":SCOPE,"scope":"whole_frame_offline","image_scope":"full_frame",
                "target_bbox_xyxy":[0,0,width,height],"result":result,"applied_to_current_track":False,"identity_status":"unknown",
                "scene_annotation":{**meta,"request_id":request["request_id"],"image_scope":"full_frame", "is_ground_truth":False,
                    "result":deepcopy(result),"observed_objects":deepcopy(result.get("observed_objects",[]))}}
            yolo=deepcopy(source.get("raw_yolo") or {"model_name":source.get("original_yolo_model"),"inference_status":"NOT_AVAILABLE","raw_detections":[]})
            roi=(source.get("all_local_detections") or [])[len(yolo.get("raw_detections") or []):]
            visual={"sample_id":meta["sample_id"],"pose":{"status":"NOT_RUN_OFFLINE","landmarks":None},"motion":{},
                "hand_roi":{"status":"STORED_SOURCE_DETECTIONS","rois":[{"mapped_detections":deepcopy(roi)}]},
                "verification":{"events":[event],"stats":{"api_calls":len(previous)+new_started,"budget":ledger.snapshot(time.time())}}}
            recorder.observe(image,meta,yolo,visual)
            new_results.append({**meta,"request_id":request["request_id"],"status":result.get("status"),
                "structured_result_usable":_usable(result),"usage":result.get("usage"),"latency_ms":result.get("latency_ms")})

        while not stopped:
            batch=[]
            for _ in range(args.max_concurrent if first_completed else 1):
                source=next(pending,None)
                if source is None:
                    break
                item=reserve(source)
                if item is None:
                    stopped=True; break
                batch.append(item)
            if not batch:
                break
            with ThreadPoolExecutor(max_workers=len(batch),thread_name_prefix="SavedSourceRecheck") as executor:
                futures={executor.submit(verify,item):item for item in batch}
                for future in as_completed(futures):
                    result=future.result(); record(futures[future],result)
                    if not _usable(result):
                        stopped=True
            first_completed=True
        summary={"schema_version":VERSION,"experiment_scope":SCOPE,"run_id":plan["run_id"],
            "directory":str(directory),"backend":args.ai_verification,"new_started_calls":new_started,
            "attempts":_attempts(ledger,directory),"stopped_on_unusable_result":stopped,
            "accuracy_computed":False,"originals_modified":False,"first_source_must_succeed_before_remaining":True,
            "max_concurrent_after_first":args.max_concurrent,"trial":recorder.close(),"budget":ledger.snapshot(time.time())}
        summary["lifetime_cost_or_reservations_usd"]=sum(r["budget_charge_usd"] for r in summary["attempts"])
        _write(directory/("run_summary_"+uuid4().hex[:12]+".json"),summary)
        return summary
    finally:
        if recorder is not None:
            recorder.close()
        if ledger is not None:
            ledger.close()
        lock.close()


def get_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--mode",choices=("prepare","run"),default="prepare")
    parser.add_argument("--ai-verification",choices=("mock","openai"),default="mock")
    parser.add_argument("--allow-cloud-vision",action="store_true")
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--max-concurrent",type=int,default=3)
    return parser.parse_args(argv)


def main(argv=None):
    print(json.dumps(run(get_args(argv)),ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
