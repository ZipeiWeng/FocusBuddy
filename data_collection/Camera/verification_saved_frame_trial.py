"""Separate, opt-in offline AI review of eight immutable experiment sources.

Preparation is the default and never reads credentials or calls an API. This
saved-frame experiment is not a real-time result or a human ground-truth set.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import threading
import time
from types import MappingProxyType
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .verification_engine import BudgetLedger, VerificationConfig, _observed_objects
    from .verification_provider import MockVisionProvider, OpenAIVisionProvider
    from .verification_scene_review import _validated_trial_source
    from .verification_trial import VerificationTrialRecorder
else:
    from ai_pose_paths import local_path
    from verification_engine import BudgetLedger, VerificationConfig, _observed_objects
    from verification_provider import MockVisionProvider, OpenAIVisionProvider
    from verification_scene_review import _validated_trial_source
    from verification_trial import VerificationTrialRecorder


SCOPE = "OFFLINE_SAVED_FRAME_REVIEW_NOT_REAL_TIME"
SETTINGS = MappingProxyType({"model":"gpt-6.2-astra", "reasoning_effort":"high", "max_output_tokens":8192,
    "timeout_seconds":60., "input_usd_per_million":8., "output_usd_per_million":40.,
    "max_calls":8,"hourly_usd":5.,"daily_usd":5.,"max_request_usd":.60})
PROFILES = MappingProxyType({"astra":SETTINGS,"terra":MappingProxyType({"model":"gpt-6.1-terra",
    "reasoning_effort":"max","max_output_tokens":16384,"timeout_seconds":120.,
    "input_usd_per_million":1.,"output_usd_per_million":5.,"max_calls":8,
    "hourly_usd":1.,"daily_usd":1.,"max_request_usd":.12}),"sol":MappingProxyType({
    "model":"gpt-6.2-sol","reasoning_effort":"max","max_output_tokens":32768,"timeout_seconds":600.,
    "input_usd_per_million":2.,"output_usd_per_million":10.,"input_reservation_factor":1.25,
    "max_calls":4,"hourly_usd":2.,"daily_usd":2.,"max_request_usd":.42})})
SOURCE_IDS = tuple("ABCDEFGH")


def settings_for_profile(profile):
    try:return dict(PROFILES[profile])
    except KeyError:raise ValueError("Unknown saved-frame model profile") from None


def _selection(profile,requested=None):
    expected=tuple("DEFG") if profile=="sol" else SOURCE_IDS
    if requested is not None and tuple(requested)!=expected:
        raise ValueError("Sol comparison must use the same original D/E/F/G; legacy profiles keep all eight sources")
    return expected


def _request_cap(settings,requested=None,prepared=None):
    cap=settings["max_request_usd"] if requested is None else requested
    reservation=(32768*settings["input_usd_per_million"]*settings.get("input_reservation_factor",1.)+
        settings["max_output_tokens"]*settings["output_usd_per_million"])/1e6
    if (isinstance(cap,bool) or not isinstance(cap,(int,float)) or not math.isfinite(cap) or
        cap<reservation or cap>settings["max_request_usd"] or (prepared is not None and cap>prepared)):
        raise ValueError("Request cap must cover the selected model reservation without increasing the prepared/profile limit")
    return cap,reservation


def _write(path,value):
    with local_path(path).open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,ensure_ascii=False,allow_nan=False)


def load_sources(path):
    trial=local_path(path)
    if trial.name=="manifest.json":trial=trial.parent
    manifest_bytes=(trial/"manifest.json").read_bytes()
    manifest=json.loads(manifest_bytes)
    sources=[];seen=set()
    for record in manifest.get("records",[]):
        if record.get("source_status")!="AVAILABLE":continue
        source,data,image,_=_validated_trial_source(trial,record)
        if Path(source["image_path"]).suffix.casefold()!=".png":raise ValueError("Original sources must be PNG files")
        origin=tuple(source.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256"))
        if any(value is None for value in origin) or origin in seen:raise ValueError("Source identities must be complete and unique")
        if any(source.get(key)!=(record.get("event") or {}).get(key) for key in ("session_id","frame_id","sample_id")):
            raise ValueError("Source/event identity mismatch")
        copied=deepcopy(source);copied["source_id"]=chr(65+len(sources))
        seen.add(origin);sources.append((copied,image,deepcopy(record.get("event") or {})))
    if len(sources)!=8 or len({source[0]["session_id"] for source in sources})!=1:
        raise ValueError("Exactly eight validated original frames from one session are required")
    return trial,hashlib.sha256(manifest_bytes).hexdigest(),sources


def prepare(trial_path,output,*,profile="terra",max_request_usd=None,source_ids=None):
    settings=settings_for_profile(profile)
    selected_ids=_selection(profile,source_ids)
    cap,reservation=_request_cap(settings,max_request_usd)
    trial,manifest_hash,sources=load_sources(trial_path)
    directory=local_path(output)
    if directory.resolve().is_relative_to(trial.resolve()):raise ValueError("Use a separate output directory, outside the original trial")
    directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    plan={"schema_version":"saved_frame_comparison_v1","comparison_run_id":uuid4().hex,"experiment_scope":SCOPE,
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"source_trial":str(trial),
        "source_manifest_sha256":manifest_hash,"profile":profile,"settings":settings,"api_default":"disabled",
        "request_cap_usd":cap,
        "selected_source_ids":list(selected_ids),
        "selected_sources":[{key:source.get(key) for key in ("source_id","session_id","frame_id","sample_id","source_frame_sha256")}
            for source,_,_ in sources if source["source_id"] in selected_ids],
        "real_run_requires":["--mode run","--ai-verification openai","--allow-cloud-vision"],
        "conservative_provider_reservation_usd":reservation,
        "sources":[{**{key:source.get(key) for key in ("source_id","session_id","frame_id","sample_id","timestamp_utc",
            "image_path","image_sha256","source_frame_sha256","frame_width","frame_height")},
            "selected_for_run":source["source_id"] in selected_ids,"original_request_id":event.get("request_id")} for source,image,event in sources]}
    _write(directory/"run_plan.json",plan)
    return plan


def _targets(event,width,height):
    targets=[]
    for item in event.get("target_results") or [event]:
        box=item.get("target_bbox_xyxy")
        scope=item.get("scope")
        if (scope in ("object","phone_presence_check","hand_key_items_check","head_context_check","unexplained_hand_region") and
            isinstance(box,(list,tuple)) and len(box)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in box) and
            0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height):
            targets.append({"scope":scope,"target_bbox_in_image_xyxy":list(box),
                "verification_tasks":[task for task in item.get("verification_tasks",[]) if task in ("phone_presence","hand_key_items")]})
    return targets


def _render(original,output,meta,visual):
    import cv2
    import numpy as np
    if __package__:
        from .verification_comparison import compose_verification_comparison
    else:
        from verification_comparison import compose_verification_comparison
    return compose_verification_comparison(original,output,{**meta,"visual_observation":visual},
        {"scale":1.,"test_action_prompt":"OFFLINE saved original | source-frame AI review | NOT REAL TIME"},cv2,np)


def _usage_cost(usage,prices):
    if not all(isinstance(usage.get(key),int) and not isinstance(usage[key],bool) and usage[key]>=0 for key in ("input_tokens","output_tokens")):
        return None
    details=usage.get("input_tokens_details") or {}
    written=details.get("cache_write_tokens",0) if isinstance(details,dict) else None
    if not isinstance(written,int) or isinstance(written,bool) or not 0<=written<=usage["input_tokens"]:return None
    # Cached-read discounts are deliberately not assumed. Known cache writes
    # add their configured 25% premium to the standard input-token estimate.
    premium=.25 if prices["model"] in ("gpt-6.1-terra","gpt-6.2-sol") else 0.
    return ((usage["input_tokens"]+written*premium)*prices["input_usd_per_million"]+
            usage["output_tokens"]*prices["output_usd_per_million"])/1e6


def audit_attempts(ledger,directory,sources):
    """Lifetime accounting includes timeouts and requests with no returned result."""
    attempts=[]
    prices=json.loads((directory/"run_plan.json").read_text())["settings"]
    for index,row in enumerate(ledger.db.execute("SELECT request_id,stamp,cost,actual_known,status FROM requests ORDER BY stamp,rowid")):
        if index>=len(sources):raise ValueError("Ledger already exceeds the authorized source/call count")
        request_id,stamp,cost,known,status=row
        path=directory/"provider_results"/(request_id+"_source_provenance.json")
        origin=json.loads(path.read_text()) if path.exists() else {key:sources[index][0].get(key) for key in
            ("source_id","session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
        if not any(all(origin.get(key)==source.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256")) for source,_,_ in sources):
            raise ValueError("Stored request provenance does not match the prepared source set")
        result_path=directory/"provider_results"/(request_id+"_provider_result.json")
        raw=json.loads(result_path.read_text()) if result_path.exists() else {}
        usage=raw.get("usage") or {}
        estimated=_usage_cost(usage,prices)
        attempts.append({**origin,"request_id":request_id,"started_unix":stamp,"ledger_cost_or_reservation_usd":cost,
            "actual_cost_known":bool(known),"ledger_status":status,"status":raw.get("status","RESULT_MISSING"),
            "error_code":raw.get("error_code"),"usage":raw.get("usage"),"result_file_available":result_path.exists(),
            "estimated_cost_usd":estimated,
            "budget_charge_usd":max(cost,estimated if estimated is not None else cost),
            "origin_mapping":"recorded_source_provenance" if path.exists() else "legacy_sequential_order_inferred"})
    return attempts


def run(args,*,provider=None):
    if args.mode=="run" and args.ai_verification=="openai" and args.allow_cloud_vision is not True:
        raise PermissionError("Explicit cloud-image consent is required; the previous experiment budget is exhausted")
    directory=local_path(args.output)
    settings=settings_for_profile(args.profile)
    selected_ids=_selection(args.profile,args.source_ids)
    if not directory.exists():prepare(args.trial,directory,profile=args.profile,max_request_usd=args.max_request_usd,source_ids=selected_ids)
    plan=json.loads((directory/"run_plan.json").read_text(encoding="utf-8"))
    trial,manifest_hash,sources=load_sources(args.trial)
    if (str(trial)!=plan["source_trial"] or manifest_hash!=plan["source_manifest_sha256"] or plan["settings"]!=settings or
            plan.get("profile","astra")!=args.profile):
        raise ValueError("Prepared source provenance or experiment settings changed")
    if tuple(plan.get("selected_source_ids",SOURCE_IDS))!=selected_ids:
        raise ValueError("Prepared original source selection changed")
    sources=[item for item in sources if item[0]["source_id"] in selected_ids]
    expected_sources=[{key:source.get(key) for key in ("source_id","session_id","frame_id","sample_id","source_frame_sha256")} for source,_,_ in sources]
    if plan.get("selected_sources",expected_sources)!=expected_sources or len(sources)!=settings["max_calls"]:
        raise ValueError("Prepared selected source identities do not match their original images")
    prepared_cap=plan.get("request_cap_usd",settings["max_request_usd"])
    effective_settings=deepcopy(settings)
    reallocated=args.reallocate_within_total_cap
    if reallocated != (args.offline_max_output_tokens is not None):
        raise ValueError("Offline token reallocation requires both explicit paired flags")
    if reallocated:
        if args.profile!="terra" or not settings["max_output_tokens"]<=args.offline_max_output_tokens<=32768:
            raise ValueError("Reallocation is Terra-only and bounded to the original token limit through 32768")
        effective_settings.update(max_output_tokens=args.offline_max_output_tokens,max_request_usd=.21,input_reservation_factor=1.25)
        cap,reservation=_request_cap(effective_settings,args.max_request_usd,.21)
    else:
        cap,reservation=_request_cap(settings,prepared_cap if args.max_request_usd is None else args.max_request_usd,prepared_cap)
    if args.max_new_calls is not None and not 1<=args.max_new_calls<=settings["max_calls"]:
        raise ValueError("max-new-calls must stay within the selected profile lifetime call cap")
    if not 1<=args.max_concurrent<=3:raise ValueError("Offline concurrency must be in [1,3]")
    if args.mode=="prepare":return {"plan":str(directory/"run_plan.json"),"network_requests":0}
    if ((directory/"run_metadata.json").exists() or (directory/"provider_results").exists()) and not args.resume:
        raise ValueError("This experiment has already started; its records and budget cannot be reset")
    if any(path.name!="budget_"+args.ai_verification+".sqlite3" for path in directory.glob("budget_*.sqlite3")):
        raise ValueError("Recovery must keep the original backend and billing ledger")
    timeout=settings["timeout_seconds"] if args.offline_timeout is None else args.offline_timeout
    if not math.isfinite(timeout) or not 0<timeout<=600:raise ValueError("Offline timeout must be in (0,600] seconds")
    effective_settings["timeout_seconds"]=timeout
    active=threading.local()
    def transport(payload,key,*,timeout):
        if __package__:
            from .ai_pose_client import post_response
        else:
            from ai_pose_client import post_response
        safe=deepcopy(payload)
        for message in safe.get("input",[]):
            for item in message.get("content",[]):
                if "image_url" in item:item["image_url"]="[original source PNG; see provenance hash]"
        _write(directory/"provider_results"/(active.request_id+"_request_metadata.json"),safe)
        response=post_response(payload,key,timeout=timeout)
        _write(directory/"provider_results"/(active.request_id+"_raw_api_response.json"),response)
        return response
    if provider is None:
        provider=(OpenAIVisionProvider(allow_cloud=True,model=settings["model"],reasoning_effort=settings["reasoning_effort"],
            max_output_tokens=effective_settings["max_output_tokens"],timeout=timeout,
            input_usd_per_million=settings["input_usd_per_million"],output_usd_per_million=settings["output_usd_per_million"],transport=transport)
            if args.ai_verification=="openai" else MockVisionProvider())
    provider_reservation=getattr(provider,"required_reservation_usd",None)
    if not isinstance(provider_reservation,(int,float)) or not math.isfinite(provider_reservation) or provider_reservation>cap:
        raise ValueError("Per-request cap is below the provider's conservative reservation")
    reservation=max(reservation,provider_reservation)
    config=VerificationConfig(hourly_call_limit=settings["max_calls"],daily_call_limit=settings["max_calls"],
        hourly_cost_limit_usd=settings["hourly_usd"],daily_cost_limit_usd=settings["daily_usd"],
        max_request_cost_usd=cap,budget_path=str(directory/("budget_"+args.ai_verification+".sqlite3")))
    # A separate SQLite lock survives no process: OS locks release on crashes,
    # without editing or resetting the actual cost ledger/reservations.
    execution_lock=sqlite3.connect(str(directory/"execution_lock.sqlite3"),timeout=0.)
    try:execution_lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.Error:
        execution_lock.close();raise ValueError("Another saved-frame run is active") from None
    try:
        ledger=BudgetLedger(config,is_mock=getattr(provider,"is_mock",False))
        previous=audit_attempts(ledger,directory,sources)
    except Exception:
        execution_lock.close();raise
    if previous and not args.resume:
        ledger.close();execution_lock.close();raise ValueError("Existing budget entries require explicit --resume; no reset is allowed")
    attempted={tuple(item.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256")) for item in previous}
    remaining=[item for item in sources if tuple(item[0].get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256")) not in attempted]
    (directory/"provider_results").mkdir(exist_ok=args.resume)
    recorder=VerificationTrialRecorder(directory,sources[0][0]["session_id"],max_samples=8,comparison_renderer=_render)
    results=[];new_started=0

    def verify_request(request):
        active.request_id=request["request_id"]
        started=time.monotonic()
        try:raw=provider.verify(request)
        except Exception:raw={"status":"error","error_code":"provider_exception","usage":None}
        if not isinstance(raw,dict):raw={"status":"error","error_code":"invalid_provider_result","usage":None}
        _write(directory/"provider_results"/(request["request_id"]+"_provider_result.json"),raw)
        result=deepcopy(raw);result.setdefault("latency_ms",round((time.monotonic()-started)*1000,3))
        usage=result.get("usage") or {};cost=_usage_cost(usage,settings)
        if cost is not None:result["estimated_cost_usd"]=cost
        try:result["observed_objects"]=_observed_objects(result,request)
        except (ValueError,TypeError,KeyError):result.update(status="error",error_code="invalid_source_annotation",observed_objects=[])
        return result,usage

    def record_result(item,result,usage):
        source,image,old_event,request,meta=item
        request_id=request["request_id"];width,height=request["source_image_size"]
        ledger.settle(request_id,result)
        event={**meta,"event_id":old_event.get("event_id"),"event_type":"verification_result","request_id":request_id,
            "comparison_run_id":plan["comparison_run_id"],"original_request_id":old_event.get("request_id"),
            "experiment_scope":SCOPE,"scope":"whole_frame_offline","image_scope":"full_frame", "target_bbox_xyxy":[0,0,width,height],
            "applied_to_current_track":False,"identity_status":"unknown","status":result["status"],"result":result,
            "scene_annotation":{**meta,"request_id":request_id,"image_scope":"full_frame","result":deepcopy(result),
                "observed_objects":deepcopy(result.get("observed_objects",[])),"is_ground_truth":False}}
        output=deepcopy(source.get("raw_yolo") or {"model_name":source.get("original_yolo_model"),"inference_status":"NOT_AVAILABLE","raw_detections":[]})
        roi=(source.get("all_local_detections") or [])[len(output.get("raw_detections") or []):]
        visual={"sample_id":meta["sample_id"],"pose":{"status":"NOT_RUN_OFFLINE","landmarks":None},"motion":{},
            "hand_roi":{"status":"STORED_SOURCE_DETECTIONS","rois":[{"mapped_detections":deepcopy(roi)}]},
            "verification":{"events":[event],"stats":{"api_calls":len(previous)+new_started,"budget":ledger.snapshot(time.time())}}}
        recorder.observe(image,meta,output,visual);results.append({**meta,"request_id":request_id,"status":result["status"],"usage":usage,
            "estimated_cost_usd":result.get("estimated_cost_usd"),"original_request_id":old_event.get("request_id")})

    try:
        pending_sources=iter(remaining);stop=False
        # Exiting this context joins every started worker before the ledger or
        # execution lock is closed, including exception/interrupt paths.
        with ThreadPoolExecutor(max_workers=args.max_concurrent,thread_name_prefix="SavedFrameVerify") as executor:
            while not stop:
                batch=[]
                for _ in range(args.max_concurrent):
                    if args.max_new_calls is not None and new_started>=args.max_new_calls:break
                    audited=audit_attempts(ledger,directory,sources)
                    count,total=len(audited),sum(item["budget_charge_usd"] for item in audited)
                    if count>=settings["max_calls"] or total+cap>settings["daily_usd"]+1e-10:break
                    item=next(pending_sources,None)
                    if item is None:break
                    source,image,old_event=item;request_id=uuid4().hex
                    meta={key:source.get(key) for key in ("source_id","session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
                    width,height=image.shape[1],image.shape[0];pixels=image.copy();pixels.setflags(write=False)
                    request={**meta,"request_id":request_id,"comparison_run_id":plan["comparison_run_id"],"image":pixels,
                        "image_scope":"full_frame","scope":"whole_frame_offline","targets":_targets(old_event,width,height),
                        "image_crop_bbox_xyxy":[0,0,width,height],"source_image_size":[width,height],"target_bbox_xyxy":[0,0,width,height]}
                    allowed,reason=ledger.reserve(request_id,time.time())
                    if not allowed:results.append({"request_id":request_id,"status":"BUDGET_BLOCKED","reason":reason});stop=True;break
                    new_started+=1
                    _write(directory/"provider_results"/(request_id+"_source_provenance.json"),{**meta,
                        "comparison_run_id":plan["comparison_run_id"],"original_request_id":old_event.get("request_id"),
                        "selected_source_ids":list(selected_ids),"offline_timeout_seconds":timeout,"effective_settings":effective_settings,
                        "bounded_token_reallocation":reallocated,"request_cost_reservation_usd":cap})
                    batch.append((source,image,old_event,request,meta))
                if not batch:break
                # Every call in the batch is reserved before any request starts.
                futures={executor.submit(verify_request,item[3]):item for item in batch}
                for future in as_completed(futures):
                    try:result,usage=future.result()
                    except Exception:result,usage={"status":"error","error_code":"offline_worker_error","usage":None},{}
                    record_result(futures[future],result,usage)
                    # Already-running requests are captured; no later batch or
                    # automatic retry is dispatched after a known failure.
                    if result.get("status") in ("error","unavailable") or result.get("reason")=="incomplete_response":stop=True
    finally:
        state=recorder.close();budget=ledger.snapshot(time.time());aggregate=audit_attempts(ledger,directory,sources)
        lifetime_cost=sum(item["budget_charge_usd"] for item in aggregate)
        ledger.close();execution_lock.close()
        metadata_path=directory/("run_metadata_recovery_"+uuid4().hex+".json" if (directory/"run_metadata.json").exists() else "run_metadata.json")
        _write(metadata_path,{"experiment_scope":SCOPE,"comparison_run_id":plan["comparison_run_id"],
            "backend":args.ai_verification,"profile":args.profile,"settings":settings,"request_cap_usd":cap,
            "selected_source_ids":list(selected_ids),"selected_sources":expected_sources,
            "effective_settings":effective_settings,"bounded_token_reallocation":reallocated,
            "conservative_provider_reservation_usd":reservation,
            "reallocation_reason":"explicit_more_output_capacity_within_unchanged_8_calls_and_1_usd" if reallocated else None,
            "max_new_calls":args.max_new_calls,"new_started_calls":new_started,
            "max_concurrent":args.max_concurrent,
            "effective_offline_timeout_seconds":timeout,"explicit_resume":args.resume,"originals_modified":False,
            "results":aggregate,"new_results":results,"lifetime_started_calls":len(aggregate),
            "lifetime_cost_or_reservations_usd":lifetime_cost,"remaining_authorized_calls":max(0,settings["max_calls"]-len(aggregate)),
            "preserved_previous_trial_directories":[str(path) for path in directory.glob("verification_trial_*") if str(path)!=state.get("directory")],
            "budget":budget,"trial":state})
    return {"experiment_scope":SCOPE,"results":len(results),"lifetime_started_calls":len(aggregate),
        "lifetime_cost_or_reservations_usd":lifetime_cost,"metadata_path":str(metadata_path),"budget":budget,"trial":state}


def get_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",required=True);parser.add_argument("--output",required=True)
    parser.add_argument("--mode",choices=("prepare","run"),default="prepare")
    parser.add_argument("--profile",choices=tuple(PROFILES),default="terra")
    parser.add_argument("--source-ids",nargs="+",choices=SOURCE_IDS,default=None,help="Sol requires original D E F G; all eight originals are still hash-validated")
    parser.add_argument("--ai-verification",choices=("mock","openai"),default="mock")
    parser.add_argument("--resume",action="store_true",help="Preserve all started calls/reservations; skip every attempted source")
    parser.add_argument("--offline-timeout",type=float,default=None,help="Explicit saved-frame-only timeout override, at most 600 seconds")
    parser.add_argument("--offline-max-output-tokens",type=int,default=None)
    parser.add_argument("--reallocate-within-total-cap",action="store_true",help="Explicit Terra-only reallocation; 8 calls/$1 lifetime caps remain unchanged")
    parser.add_argument("--max-new-calls",type=int,default=None,help="Stop after this many new reservations, within the unchanged lifetime cap")
    parser.add_argument("--max-concurrent",type=int,default=1,help="Offline independent-source workers, bounded to 1-3; reservations precede dispatch")
    parser.add_argument("--allow-cloud-vision",action="store_true");parser.add_argument("--max-request-usd",type=float,default=None)
    args=parser.parse_args(argv)
    if args.allow_cloud_vision and args.ai_verification!="openai":parser.error("Cloud opt-in requires explicit openai mode")
    return args


if __name__=="__main__":print(json.dumps(run(get_args()),ensure_ascii=False,indent=2))
