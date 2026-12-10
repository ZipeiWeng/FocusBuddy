"""Offline same-PNG profile comparison with inherited experiment hard limits.

Preparation/mock never upload or alter the original ledger. Real execution
requires explicit consent and a successful atomic reservation in that SAME
ledger. Unknown historical usage always retains its existing reservation.
"""
from copy import deepcopy
from datetime import datetime,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_closed_loop_review import _image
from .camera_object_taxonomy import canonical_class,TAXONOMY_VERSION
from .evaluate_live_pipeline import _identity
from .verification_profiles import get_profile

TOTAL_USD=3.;TOTAL_CALLS=36;INHERITED_RESERVATION_FLOOR_USD=.50


def _sha(data):return hashlib.sha256(data).hexdigest()
def _write(path,value):
    with path.open("x",encoding="utf-8") as stream:json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)
def _totals(db,*,total_usd=TOTAL_USD,total_calls=TOTAL_CALLS):
    rows=db.execute("SELECT cost,actual_known FROM requests").fetchall()
    if any(type(cost) not in (int,float) or not math.isfinite(cost) or cost<0 or known not in (0,1) for cost,known in rows):raise ValueError("Invalid shared ledger accounting")
    cost=round(sum(row[0] for row in rows),8)
    return {"total_calls":len(rows),"total_cost_usd":cost,"remaining_usd":max(0.,round(total_usd-cost,8)),
        "unknown_usage_reserved_usd":round(sum(c for c,k in rows if not k),8),"unknown_usage_requests":sum(not k for _,k in rows),
        "total_call_limit":total_calls,"total_cost_limit_usd":total_usd,"window_policy":"entire_experiment_no_time_reset"}


def ledger_snapshot(path,*,total_usd=TOTAL_USD,total_calls=TOTAL_CALLS):
    """Read an exact short-path copy; never open the source ledger for writes."""
    path=local_path(path)
    if not path.is_file():raise ValueError("An existing shared experiment ledger is required; never reset it")
    originals={target:target.read_bytes() for target in [path,*[local_path(str(path)+s) for s in ("-wal","-shm")]] if target.is_file()}
    with tempfile.TemporaryDirectory(prefix="FocusBuddyLatencyLedger_") as temp:
        target=Path(temp)/"ledger.sqlite3"
        for source,data in originals.items():(target if source==path else Path(str(target)+str(source)[len(str(path)):])).write_bytes(data)
        db=sqlite3.connect(target.as_uri()+"?mode=ro",uri=True)
        try:value=_totals(db,total_usd=total_usd,total_calls=total_calls)
        finally:db.close()
    if any(target.read_bytes()!=data for target,data in originals.items()):raise ValueError("Shared ledger changed during snapshot; retry later")
    return {**value,"ledger_path":str(path),"ledger_sha256":_sha(originals[path]),"costs_include_unknown_usage_reservations":True,
        "not_a_billing_statement":True}


def profile_reservation(profile,*,inherited=True):
    views=1+(profile["max_context_crops"] if profile["context_crops"] else 0)
    required=(32768*views*profile["input_usd_per_million"]+profile["max_output_tokens"]*profile["output_usd_per_million"])/1e6
    floor=INHERITED_RESERVATION_FLOOR_USD if inherited else 0.
    return {"provider_required_usd":required,"reservation_usd":max(floor,profile["max_request_usd"],required),
        "inherited_reservation_floor_usd":floor if inherited else None}


def budget_preflight(snapshot,reservation,*,total_usd=TOTAL_USD,total_calls=TOTAL_CALLS,per_request_cap=INHERITED_RESERVATION_FLOOR_USD):
    reason=("reservation_exceeds_inherited_per_request_cap" if reservation>per_request_cap+1e-10 else
        "experiment_call_limit" if snapshot["total_calls"]>=total_calls else
        "insufficient_experiment_budget_for_reservation" if snapshot["total_cost_usd"]+reservation>total_usd+1e-10 else None)
    return {"status":"BLOCKED" if reason else "AVAILABLE","allowed":reason is None,"reason":reason,"reservation_usd":reservation,**snapshot}


def _reserve(path,identifier,reservation,*,total_usd=TOTAL_USD,total_calls=TOTAL_CALLS,per_request_cap=INHERITED_RESERVATION_FLOOR_USD):
    path=local_path(path)
    if not path.is_file():raise ValueError("Existing ledger disappeared; refusing to create a replacement")
    db=sqlite3.connect(str(path),timeout=0.)
    try:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT 1 FROM requests WHERE request_id=?",(identifier,)).fetchone():
            db.rollback();return {"allowed":False,"status":"BLOCKED","reason":"request_already_recorded"}
        decision=budget_preflight(_totals(db,total_usd=total_usd,total_calls=total_calls),reservation,
            total_usd=total_usd,total_calls=total_calls,per_request_cap=per_request_cap)
        if not decision["allowed"]:db.rollback();return decision
        db.execute("INSERT INTO requests VALUES (?,?,?,0,'reserved')",(identifier,time.time(),reservation));db.commit();return decision
    finally:db.close()


def _settle(path,identifier,result):
    cost=result.get("estimated_cost_usd");known=type(cost) in (int,float) and math.isfinite(cost) and cost>=0
    db=sqlite3.connect(str(local_path(path)),timeout=0.)
    try:
        if known:db.execute("UPDATE requests SET cost=?,actual_known=1,status=? WHERE request_id=?",(cost,str(result.get("status","error")),identifier))
        else:db.execute("UPDATE requests SET status=? WHERE request_id=?",(str(result.get("status","error")),identifier))
        db.commit()
    finally:db.close()


def select_sources(experiment,maximum=3,source_review=None):
    import cv2
    import numpy as np
    if type(maximum) is not int or not 1<=maximum<=3:raise ValueError("Select one to three existing originals")
    candidates=[];seen=set()
    if source_review:
        directory=local_path(source_review);path=directory/"independent_ground_truth.json";review=json.loads(path.read_bytes())
        if (review.get("schema_version")!="independent_object_ground_truth_v1" or review.get("purpose")=="training_box_review" or
                review.get("annotation_method")!="human_drawn_on_original_pixels_without_model_predictions" or
                review.get("eligible_for_independent_test_evaluation") is False):raise ValueError("Independent human-drawn original-image labels required")
        for source in review.get("sources",[]):
            _identity(source)
            if source.get("complete") is not True or not source.get("completeness_reviewer"):continue
            path_image=local_path(directory/source["image_path"])
            if not path_image.resolve().is_relative_to(directory.resolve()):raise ValueError("Source image escaped review")
            data=path_image.read_bytes();pixels=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if pixels is None or _sha(data)!=source["image_sha256"] or _sha(pixels.tobytes())!=source["source_frame_sha256"]:raise ValueError("Human original image hash mismatch")
            objects=source.get("objects") or []
            if any(v.get("label_source")=="AI" or v.get("verification_status")=="PSEUDO_LABEL" or v.get("visibility")!="visible" for v in objects):continue
            truth=sorted({canonical_class(v["class_name"]) for v in objects})
            candidates.append({"source_identity":{k:source[k] for k in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},
                "image_path":str(path_image),"image_sha256":source["image_sha256"],"image":pixels,"human_classes":truth,"reference_scope":"independent_human_drawn_exposed_development"})
    else:
        root=local_path(experiment)
        if not ((root/"experiment_finished.json").is_file() or (root/"experiment_aborted.json").is_file()):raise ValueError("Only a stopped recording can be compared offline")
        manifests=set(root.glob("round_*/media/comparison/*/manifest.json"))|set(root.glob("round_*/media/comparison/manifest.json"))
        for manifest_path in sorted(manifests):
            manifest=json.loads(manifest_path.read_bytes())
            if manifest.get("closed") is not True:raise ValueError("Media is still recording")
            for snapshot in manifest.get("snapshots",[]):
                if snapshot.get("status")!="OK":continue
                item=snapshot["original"];data,pixels=_image(manifest_path,item)
                source={k:snapshot[k] for k in ("session_id","frame_id","sample_id","timestamp_utc")};source["source_frame_sha256"]=item["pixels_sha256"];_identity(source)
                candidates.append({"source_identity":source,"image_path":str(manifest_path.parent/item["path"]),"image_sha256":_sha(data),
                    "image":pixels,"human_classes":None,"reference_scope":"no_independent_human_labels"})
    unique=[]
    for candidate in candidates:
        digest=candidate["source_identity"]["source_frame_sha256"]
        if digest not in seen:seen.add(digest);unique.append(candidate)
    # Deterministic coverage across the recorded sequence, then avoid almost
    # identical thumbnails. No model outcome or predicted class is consulted.
    indices=sorted(range(len(unique)),key=lambda i:min(abs(i-(len(unique)-1)*f) for f in (0.,.5,1.)))
    chosen=[];thumbs=[]
    for index in indices:
        candidate=unique[index];thumb=cv2.resize(candidate["image"],(32,24)).astype(float)
        if any(float(np.abs(thumb-old).mean())<2. for old in thumbs):continue
        chosen.append(candidate);thumbs.append(thumb)
        if len(chosen)==maximum:break
    if not chosen:raise ValueError("No valid distinct original PNG source available")
    return chosen


def _provider(profile,mode):
    from .verification_provider import MockVisionProvider,OpenAIVisionProvider
    if mode=="mock":return MockVisionProvider(taxonomy_version=TAXONOMY_VERSION)
    return OpenAIVisionProvider(allow_cloud=True,model=profile["model"],input_usd_per_million=profile["input_usd_per_million"],
        output_usd_per_million=profile["output_usd_per_million"],max_output_tokens=profile["max_output_tokens"],timeout=profile["timeout_seconds"],
        reasoning_effort=profile["reasoning_effort"],context_crops=profile["context_crops"],max_context_crops=profile["max_context_crops"],
        response_style=profile["response_style"],context_view_policy=profile["context_view_policy"],taxonomy_version=TAXONOMY_VERSION)


def compare_profiles(experiment,output_parent,*,profiles=("live",),ledger_path=None,maximum=3,source_review=None,
        mode="prepare",allow_cloud=False,provider_factory=None):
    if mode not in ("prepare","mock","execute"):raise ValueError("Choose prepare, mock or execute")
    if mode=="execute" and allow_cloud is not True:raise PermissionError("Cloud upload requires --execute and --allow-cloud")
    experiment=local_path(experiment);ledger=local_path(ledger_path) if ledger_path else experiment/"shared_verification/budget_openai.sqlite3"
    sources=select_sources(experiment,maximum,source_review);settings=[get_profile(name) for name in dict.fromkeys(profiles)]
    if not settings or len(settings)>3:raise ValueError("Choose one to three explicit profiles")
    before=ledger_snapshot(ledger);output=local_path(output_parent)/("latency_compare_"+uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    (output/".gitignore").write_bytes(b"*\n")
    public_sources=[{k:deepcopy(v) for k,v in s.items() if k!="image"} for s in sources]
    plan={"schema_version":"camera_vision_latency_plan_v1","mode":mode,"sources":public_sources,"profiles":settings,"original_budget":before,
        "reservations":[{"profile":p["profile"],**profile_reservation(p),"preflight":budget_preflight(before,profile_reservation(p)["reservation_usd"])} for p in settings],
        "execution_authorized":mode=="execute" and allow_cloud,"original_unknown_reservations_preserved":True,"images_copied":False,"new_budget_authorized":False}
    _write(output/"plan.json",plan);rows=[];network_attempts=0;network_unknown=0
    for source in sources:
        for profile in settings:
            reserve=profile_reservation(profile);snapshot=ledger_snapshot(ledger);decision=budget_preflight(snapshot,reserve["reservation_usd"])
            row={"profile":profile["profile"],"model":profile["model"],"source_identity":source["source_identity"],"image_path":source["image_path"],
                "image_sha256":source["image_sha256"],"preflight":decision,"accuracy":None,"reference_scope":source["reference_scope"]}
            if mode=="prepare":rows.append({**row,"status":"PREPARED","provider_called":False});continue
            if mode=="execute" and not decision["allowed"]:rows.append({**row,"status":"BLOCKED","provider_called":False});continue
            if mode=="execute" and provider_factory is None and not os.environ.get("OPENAI_API_KEY","").strip():
                rows.append({**row,"status":"UNAVAILABLE","reason":"OPENAI_API_KEY_not_configured","provider_called":False});continue
            provider=(provider_factory or _provider)(profile,mode);identifier="offline_latency_"+uuid4().hex
            if mode=="execute":
                if provider.required_reservation_usd>reserve["reservation_usd"]+1e-10:raise ValueError("Provider reservation changed; refusing upload")
                atomic=_reserve(ledger,identifier,reserve["reservation_usd"])
                if not atomic["allowed"]:rows.append({**row,"status":"BLOCKED","preflight":atomic,"provider_called":False});continue
            request={**source["source_identity"],"request_id":identifier,"image":source["image"],"image_scope":"full_frame","scope":"object"}
            began=time.perf_counter()
            try:result=provider.verify(request)
            except Exception as error:result={"status":"error","error_code":type(error).__name__,"usage":None,"estimated_cost_usd":None,"network_request_attempted":None}
            elapsed=(time.perf_counter()-began)*1000
            if mode=="execute":_settle(ledger,identifier,result)
            network_attempts+=result.get("network_request_attempted") is True
            network_unknown+=result.get("network_request_attempted") is None
            objects=result.get("observed_objects") or [];predicted={canonical_class(v.get("object_class")) for v in objects};predicted.discard(None)
            truth=source["human_classes"];metrics=None
            if truth is not None:
                actual=set(truth);tp=len(actual&predicted);fp=len(predicted-actual);fn=len(actual-predicted)
                metrics={"scope":"class_presence_on_these_exposed_frames_only","tp":tp,"fp":fp,"fn":fn,
                    "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None}
            rows.append({**row,"status":"MOCK" if mode=="mock" else "EXECUTED","provider_called":True,"wall_latency_ms":elapsed,
                "provider_status":result.get("status"),"schema_validated":result.get("schema_validated",False),"response_status":result.get("response_status"),
                "usage":result.get("usage"),"estimated_cost_usd":result.get("estimated_cost_usd"),"network_request_attempted":result.get("network_request_attempted"),
                "error_code":result.get("error_code"),"observed_objects":objects,"unknown_object_count":sum(not v.get("object_class") for v in objects),
                "class_presence_metrics":metrics,"is_mock":mode=="mock"})
    after=ledger_snapshot(ledger)
    result={"schema_version":"camera_vision_latency_comparison_v1","mode":mode,"records":rows,"real_network_attempts":network_attempts,
        "network_attempts_unknown":network_unknown,"original_budget_before":before,"original_budget_after":after,"accuracy":None,"training_started":False,"model_weights_modified":False,
        "status":"BLOCKED" if mode=="execute" and all(r["status"]=="BLOCKED" for r in rows) else "PREPARED" if mode=="prepare" else "COMPLETE",
        "limitations":["Latency/schema/AI agreement are not recognition accuracy. No independent labels means no accuracy result.",
            "Mock has no visual oracle. Cost figures include unknown-usage reservations and are not billing statements.",
            "The existing USD3/36-call absolute experiment budget and USD0.50 reservation floor are inherited, never reset."]}
    _write(output/"results.json",result)
    return {"directory":str(output),"plan":str(output/"plan.json"),"results":str(output/"results.json"),**result}


# A separate extra-budget plan never releases or reuses the exhausted ledger's
# unknown reservations. The legacy comparison above retains its original cap.
NEW_BUDGET_USD=1.20
NEW_BUDGET_CALLS=6
NEW_PLAN_SCHEMA="camera_saved_image_budget_plan_v1"
NEW_APPROVAL_SCHEMA="camera_saved_image_budget_approval_v1"


def _canonical_sha(value):
    return _sha(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode("utf-8"))


def _frozen_source(public):
    """Validate exact saved PNG bytes and decoded pixels; no detector or API."""
    import cv2
    import numpy as np
    if not isinstance(public,dict):raise ValueError("Frozen source metadata required")
    identity=public.get("source_identity") or {};_identity(identity)
    path=local_path(public.get("image_path", ""));data=path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or _sha(data)!=public.get("image_sha256"):
        raise ValueError("Frozen original PNG file hash mismatch")
    pixels=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if pixels is None or _sha(pixels.tobytes())!=identity.get("source_frame_sha256"):
        raise ValueError("Frozen original PNG pixel hash mismatch")
    return {**deepcopy(public),"image":pixels}


def prepare_new_budget(experiment,output_parent,*,source_plan,ledger_path=None,total_usd=NEW_BUDGET_USD,total_calls=NEW_BUDGET_CALLS):
    """Prepare only: freeze the prior plan's three originals, never a receipt.

    New authorization must name the returned plan SHA. No key, provider, new
    ledger, image copy, device, audio or training is touched by preparation.
    """
    if (type(total_usd) not in (int,float) or not math.isfinite(total_usd) or not 0<total_usd<=NEW_BUDGET_USD
            or type(total_calls)is not int or not 1<=total_calls<=NEW_BUDGET_CALLS):
        raise ValueError("Additional budget must remain within USD1.20 and six calls")
    experiment=local_path(experiment);source_path=local_path(source_plan);source_bytes=source_path.read_bytes()
    previous=json.loads(source_bytes)
    sources=previous.get("sources")
    if (previous.get("schema_version")!="camera_vision_latency_plan_v1" or not isinstance(sources,list) or len(sources)!=3):
        raise ValueError("An existing saved-image comparison plan with exactly three originals is required")
    sources=[{key:deepcopy(value) for key,value in _frozen_source(source).items() if key!="image"} for source in sources]
    if len({s["source_identity"]["source_frame_sha256"] for s in sources})!=3:
        raise ValueError("Three distinct frozen originals are required")
    profiles=[get_profile(name) for name in ("live","live-terra")]
    reservations=[{"profile":p["profile"],**profile_reservation(p,inherited=False)} for p in profiles]
    planned_calls=len(sources)*len(profiles)
    planned_reserve=round(len(sources)*sum(p["reservation_usd"] for p in reservations),8)
    if total_calls<planned_calls or total_usd+1e-10<planned_reserve:
        raise ValueError("Additional cap does not cover all six planned profile reservations")
    ledger=local_path(ledger_path) if ledger_path else experiment/"shared_verification/budget_openai.sqlite3"
    old=ledger_snapshot(ledger)
    output=local_path(output_parent)/("saved_image_budget_"+uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    (output/".gitignore").write_bytes(b"*\n")
    plan={"schema_version":NEW_PLAN_SCHEMA,"created_at_utc":datetime.now(timezone.utc).isoformat(),
        "budget_directory":str(output.resolve()),
        "experiment_directory":str(experiment),"source_plan_path":str(source_path),"source_plan_sha256":_sha(source_bytes),
        "sources":sources,"profiles":profiles,"reservations":reservations,"planned_calls":planned_calls,
        "planned_reservation_total_usd":planned_reserve,"additional_total_calls_cap":total_calls,
        "additional_total_usd_cap":float(total_usd),"original_budget":old,
        "new_ledger_filename":"new_budget_openai.sqlite3","budget_creation_filename":"new_budget_created.json",
        "execution_authorized":False,"approval_required":True,"source_upload_requires_separate_approval":True,
        "images_copied":False,"api_calls":0,"key_loaded":False,"training_started":False,
        "original_unknown_reservations_preserved":True,"reservation_policy":"profile_bound_new_budget_only",
        "limitations":["This plan is not user approval or a billing statement.",
            "Only these three exposed saved originals are compared; no new accuracy or generalisation claim.",
            "Approval timestamps and references are declarations, not cryptographic proof of a human decision."]}
    plan["plan_sha256"]=_canonical_sha(plan)
    _write(output/"plan.json",plan)
    return {"status":"PREPARED_NEW_BUDGET","directory":str(output),"plan":str(output/"plan.json"),
        "plan_sha256":plan["plan_sha256"],"records":[],"real_network_attempts":0,"accuracy":None,
        "additional_total_calls_cap":total_calls,"additional_total_usd_cap":float(total_usd),
        "planned_reservation_total_usd":planned_reserve,"old_budget_unchanged":True}


def _load_new_plan(path):
    path=local_path(path);plan=json.loads(path.read_bytes());signature=plan.get("plan_sha256")
    if (plan.get("schema_version")!=NEW_PLAN_SCHEMA or not isinstance(signature,str)
            or signature!=_canonical_sha({k:v for k,v in plan.items() if k!="plan_sha256"})):
        raise ValueError("Saved-image plan SHA mismatch")
    directory=plan.get("budget_directory")
    if (not isinstance(directory,str) or not directory or
            path.resolve()!=(local_path(directory)/"plan.json").resolve()):
        raise ValueError("This plan is bound to its fixed budget directory; copying or moving it cannot create another ledger")
    usd,calls=plan.get("additional_total_usd_cap"),plan.get("additional_total_calls_cap")
    if (type(usd)not in(int,float) or not math.isfinite(usd) or not 0<usd<=NEW_BUDGET_USD
            or type(calls)is not int or not 1<=calls<=NEW_BUDGET_CALLS):raise ValueError("Invalid frozen additional cap")
    profiles=plan.get("profiles") or [];sources=plan.get("sources") or []
    if (not isinstance(profiles,list) or len(profiles)!=2 or [p.get("profile") for p in profiles]!=["live","live-terra"]
            or profiles!=[get_profile("live"),get_profile("live-terra")] or not isinstance(sources,list) or len(sources)!=3
            or len({s["source_identity"]["source_frame_sha256"] for s in sources})!=3):
        raise ValueError("Frozen source/profile configuration changed; prepare a new reviewable plan")
    reservations=[{"profile":p["profile"],**profile_reservation(p,inherited=False)} for p in profiles]
    required=round(3*sum(v["reservation_usd"] for v in reservations),8)
    if (plan.get("planned_calls")!=6 or calls<6 or usd+1e-10<required or
            plan.get("reservations")!=reservations or plan.get("planned_reservation_total_usd")!=required or
            plan.get("new_ledger_filename")!="new_budget_openai.sqlite3" or
            plan.get("budget_creation_filename")!="new_budget_created.json"):
        raise ValueError("Frozen reservations do not cover the planned calls")
    return path,plan


def _approval(path,plan):
    if path is None:raise PermissionError("A separate explicit user authorization receipt is required")
    data=local_path(path).read_bytes();value=json.loads(data)
    reference=value.get("approval_chat_reference") or value.get("approval_verbatim")
    usd,calls=value.get("approved_usd"),value.get("approved_calls")
    if (value.get("schema_version")!=NEW_APPROVAL_SCHEMA or value.get("explicit_user_approval")is not True
            or value.get("source_upload_approved")is not True or value.get("plan_sha256")!=plan["plan_sha256"]
            or type(usd)not in(int,float) or not math.isfinite(usd)
            or not plan["additional_total_usd_cap"]<=usd<=NEW_BUDGET_USD
            or type(calls)is not int or not plan["additional_total_calls_cap"]<=calls<=NEW_BUDGET_CALLS
            or not isinstance(reference,str) or not reference.strip() or len(reference)>4096):
        raise PermissionError("User approval must bind this exact plan, upload, USD and call caps with a source reference")
    return {"path":str(local_path(path)),"sha256":_sha(data),"receipt":value}


def _new_budget_ledger(directory,plan,approval):
    """Claim once atomically; missing/corrupt initialized files fail closed.

    A process that loses the creation race may fail before initialization is
    complete; it must never replace an empty/old ledger or silently retry work.
    """
    path=directory/plan["new_ledger_filename"];marker=directory/plan["budget_creation_filename"]
    metadata={"plan_sha256":plan["plan_sha256"],"total_calls_cap":plan["additional_total_calls_cap"],
        "total_usd_cap":plan["additional_total_usd_cap"],"authorization_receipt_sha256":approval["sha256"]}
    try:
        with marker.open("x",encoding="utf-8") as stream:json.dump(metadata,stream,sort_keys=True)
        with path.open("xb"):pass
        db=sqlite3.connect(str(path),timeout=0.)
        try:
            db.execute("CREATE TABLE requests(request_id TEXT PRIMARY KEY,stamp REAL NOT NULL,cost REAL NOT NULL,actual_known INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL)")
            db.execute("CREATE TABLE budget_metadata(value TEXT NOT NULL)")
            db.execute("INSERT INTO budget_metadata VALUES(?)",(json.dumps(metadata,sort_keys=True),));db.commit()
        finally:db.close()
    except FileExistsError:
        if not path.is_file():raise ValueError("Initialized additional ledger disappeared; never recreate or reset it")
    try:
        marked=json.loads(marker.read_bytes())
        from .recognition_training_readiness import _open_readonly_memory
        db=_open_readonly_memory(path)
        try:rows=db.execute("SELECT value FROM budget_metadata").fetchall()
        finally:db.close()
        if marked!=metadata or len(rows)!=1 or json.loads(rows[0][0])!=metadata:
            raise ValueError("Additional ledger identity or original authorization changed")
    except (OSError,sqlite3.Error,json.JSONDecodeError) as error:
        raise ValueError("Additional ledger initialization incomplete; refusing to reset it") from error
    return path


def execute_new_budget(plan_path,*,mode="prepare",authorization_receipt=None,allow_cloud=False,provider_factory=None):
    """Execute only the approved frozen six jobs; default is a read-only preview.

    Mock touches no ledger or credentials. Each real source/profile has a
    stable request ID: known and unknown previous attempts are never resent.
    """
    if mode not in("prepare","mock","execute"):raise ValueError("Choose prepare, mock or execute")
    plan_path,plan=_load_new_plan(plan_path)
    approval=None
    if mode=="execute":
        if allow_cloud is not True:raise PermissionError("Real saved-image upload needs explicit --allow-cloud")
        approval=_approval(authorization_receipt,plan)
    sources=[_frozen_source(source) for source in plan["sources"]]
    caps={"total_usd":plan["additional_total_usd_cap"],"total_calls":plan["additional_total_calls_cap"]}
    old_before=ledger_snapshot(plan["original_budget"]["ledger_path"])
    if mode=="prepare":return {"status":"PREPARED_NEW_BUDGET","directory":str(plan_path.parent),"plan":str(plan_path),
        "plan_sha256":plan["plan_sha256"],"records":[],"real_network_attempts":0,"accuracy":None,
        "additional_total_calls_cap":caps["total_calls"],"additional_total_usd_cap":caps["total_usd"],"key_loaded":False}
    ledger=None
    if mode=="execute":
        # Validate consent/source/config first. Never read a credential during
        # prepare/mock, or to compensate for missing/incorrect authorization.
        if provider_factory is None and not os.environ.get("OPENAI_API_KEY","").strip():
            raise ValueError("OPENAI_API_KEY is not configured; no provider or ledger was started")
        ledger=_new_budget_ledger(plan_path.parent,plan,approval)
    output=plan_path.parent/"executions"/("execution_"+uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    rows=[];network_attempts=0;network_unknown=0
    for source in sources:
        for profile in plan["profiles"]:
            reservation=profile_reservation(profile,inherited=False)["reservation_usd"]
            identifier="saved_image_"+_canonical_sha({"plan_sha256":plan["plan_sha256"],
                "source":source["source_identity"],"profile":profile["profile"]})
            row={"profile":profile["profile"],"model":profile["model"],"source_identity":source["source_identity"],
                "image_sha256":source["image_sha256"],"reservation_usd":reservation,"accuracy":None}
            if mode=="execute":
                decision=_reserve(ledger,identifier,reservation,**caps,per_request_cap=profile["max_request_usd"])
                if not decision["allowed"]:
                    rows.append({**row,"status":"BLOCKED","reason":decision["reason"],"provider_called":False});continue
            began=time.perf_counter();dispatched=False
            try:
                provider=(provider_factory or _provider)(deepcopy(profile),"mock" if mode=="mock" else "execute")
                if mode=="execute" and provider.required_reservation_usd>reservation+1e-10:
                    raise ValueError("Provider reservation changed; refusing upload")
                # Re-read immediately before dispatch: private pixels cannot
                # be replaced between plan approval and this particular job.
                current=_frozen_source(source)
                dispatched=True
                result=provider.verify({**deepcopy(source["source_identity"]),"request_id":identifier,
                    "image":current["image"],"image_scope":"full_frame","scope":"object"})
            except Exception as error:
                result={"status":"error","error_code":type(error).__name__,"usage":None,
                    "estimated_cost_usd":None,"network_request_attempted":None if dispatched else False}
            if mode=="execute":_settle(ledger,identifier,result)
            network_attempts+=result.get("network_request_attempted")is True
            network_unknown+=result.get("network_request_attempted")is None
            rows.append({**row,"status":"MOCK" if mode=="mock" else "EXECUTED","provider_called":dispatched,
                "wall_latency_ms":(time.perf_counter()-began)*1000,"provider_status":result.get("status"),
                "schema_validated":result.get("schema_validated",False),"usage":result.get("usage"),
                "estimated_cost_usd":result.get("estimated_cost_usd"),"network_request_attempted":result.get("network_request_attempted"),
                "error_code":result.get("error_code"),"observed_objects":result.get("observed_objects") or [],"is_mock":mode=="mock"})
    old_after=ledger_snapshot(plan["original_budget"]["ledger_path"])
    result={"schema_version":"camera_saved_image_budget_results_v1","mode":mode,"plan_sha256":plan["plan_sha256"],
        "records":rows,"real_network_attempts":network_attempts,"network_attempts_unknown":network_unknown,
        "additional_budget":ledger_snapshot(ledger,**caps) if ledger else None,"original_budget_before":old_before,
        "original_budget_after":old_after,"old_budget_unchanged":old_before==old_after,
        "authorization_receipt":approval,"accuracy":None,"training_started":False,"model_weights_modified":False,
        "status":"BLOCKED" if all(r["status"]=="BLOCKED" for r in rows) else "COMPLETE"}
    _write(output/"results.json",result)
    return {"directory":str(output),"plan":str(plan_path),"results":str(output/"results.json"),**result}
