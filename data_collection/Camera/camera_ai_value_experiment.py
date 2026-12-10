"""Same-source A/B/C value study, with no camera, voice, API or trainer startup.

The live runner supplies its existing shared capture/pose/ROI packets and three
processors. This module freezes the protocol, isolates branch state, records
the outputs actually used, and evaluates class presence against separate human
references. Source-frame AI answers cannot rewrite an earlier live decision.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_learning_rounds import _metadata, _encoded
from .camera_model_versions import verify_baseline, file_hash
from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
from .evaluate_live_pipeline import _identity, IDENTITY


VERSION="camera_ai_value_study_v1"
RECORD_VERSION="camera_ai_value_record_v1"
REFERENCE_VERSION="camera_ai_value_class_references_v1"
ARMS=("A","B","C")
PHASES=("runtime","post_training_local_only")
ROLES=("development","final_test")
CLOUD_BUDGET_AMENDMENT = "camera_ai_value_budget_amendment_v1"


def _sha(value):return hashlib.sha256(_encoded(value)).hexdigest()
def _now():return datetime.now(timezone.utc).isoformat()
def _number(value):return type(value)in(int,float)and math.isfinite(value)
def _write(path,value):
    with local_path(path).open("xb")as stream:stream.write(_encoded(value)+b"\n")
def _read(path):return json.loads(local_path(path).read_text(encoding="utf-8-sig"))


def _open_append(path, mode="ab", **options):
    """Retry a Windows sharing conflict before any event bytes are written."""
    for delay in (.02, .04, .08, .16, .32, None):
        try:
            return local_path(path).open(mode, **options)
        except PermissionError as error:
            if (delay is None or os.name != "nt" or
                    getattr(error, "winerror", None) not in (None, 5, 32, 33)):
                raise
            time.sleep(delay)
def _source(meta):
    key=_identity(meta)
    return dict(zip(IDENTITY,key))
def _name(value):
    if not isinstance(value,str)or not value.strip()or len(value)>100:raise ValueError("A bounded class name is required")
    name=canonical_class(value)
    if name in(None,"uncertain","unknown","no_object"):raise ValueError("Unknown is an abstention, not a positive class")
    return name
def _path(value):return str(local_path(value).resolve())
def _ai_evidence(prediction):
    source=str(prediction.get("source","")).casefold()
    return (source in("ai","openai")or source.startswith("ai_")or source.endswith("_ai")or "openai"in source or
        str(prediction.get("label_source","")).casefold()in("ai","ai_pseudo_label")or
        str(prediction.get("identity_authority","")).casefold()in("ai","ai_result")or prediction.get("ai_adopted")is True)

def _local_evidence(prediction):
    """A model-only decision needs affirmative provenance, not a denylist."""
    return (str(prediction.get("source","")).casefold()in
        ("local","local_fallback","full_frame","left_hand_roi","right_hand_roi")and
        not _ai_evidence(prediction)and str(prediction.get("label_source","Local")).casefold()in("local","yolo")and
        prediction.get("identity_authority","local")in("local","yolo"))


def prepare_study(output_root,baseline_manifest,*,classes,environments,response_deadline_seconds=5.,round_count=3,
                  simulation=False,cloud_profile=None,cloud_calls=0,cloud_usd=0.,questions_per_arm_per_hour=12,
                  include_coco_classes=False,automatic_feedback_only=False):
    """Freeze a new protocol. Preparation reads weights only to verify SHA.

    environments is {environment_id: 'development'|'final_test'}. Cloud caps
    describe a proposal, not permission. No API key or device is inspected.
    """
    baseline=verify_baseline(baseline_manifest)
    if not isinstance(classes,(list,tuple))or type(include_coco_classes)is not bool:raise ValueError("Explicit class names and a boolean COCO inclusion flag are required")
    explicit=list(dict.fromkeys(_name(v)for v in classes));coco=[]
    if include_coco_classes:
        from .camera_candidate_training import COCO_NAMES
        coco=list(COCO_NAMES)
    names=list(dict.fromkeys(_name(v)for v in [*coco,*explicit]))
    if not names:raise ValueError("Predeclare the evaluation classes")
    if (not isinstance(environments,dict)or not environments or any(not isinstance(k,str)or not k.strip()or len(k)>100 or
            v not in ROLES for k,v in environments.items())):raise ValueError("Explicit environment roles are required")
    if not _number(response_deadline_seconds)or not 0<response_deadline_seconds<=120:raise ValueError("Invalid response deadline")
    if type(round_count)is not int or not 1<=round_count<=100:raise ValueError("Invalid round count")
    if type(simulation)is not bool:raise ValueError("Simulation must be explicit")
    if type(automatic_feedback_only)is not bool:raise ValueError("Automatic feedback policy must be explicit boolean")
    if (cloud_calls is not None and(type(cloud_calls)is not int or cloud_calls<0)or not _number(cloud_usd)or cloud_usd<0 or
            type(questions_per_arm_per_hour)is not int or not 0<=questions_per_arm_per_hour<=1000):raise ValueError("Invalid bounded budget")
    cloud_enabled=cloud_calls is None or cloud_calls>0
    if cloud_enabled!=bool(cloud_usd)or cloud_enabled!=bool(cloud_profile):raise ValueError("Cloud model and a positive cost cap must be explicit; call cap is a count or explicit None")
    if simulation and cloud_enabled:raise ValueError("Simulation cannot propose real cloud execution")
    directory=local_path(output_root)/("simulations"if simulation else"studies")/("ai_value_"+uuid4().hex[:16])
    directory.mkdir(parents=True,exist_ok=False);(directory/".gitignore").write_bytes(b"*\n")
    branches={}
    for arm in ARMS:
        root=directory/"arms"/arm;root.mkdir(parents=True)
        branches[arm]={"arm":arm,"initial_model_path":baseline["model_path"],"initial_model_sha256":baseline["sha256"],
            "memory_root":None if arm=="A"else str(root/"memory"),"training_root":None if arm=="A"else str(root/"training"),
            "candidate_root":None if arm=="A"else str(root/"candidates"),"cloud_visual_allowed":arm=="C",
            "user_feedback_allowed":arm!="A","label_sources":["Local"]if arm=="A"else["Local","User"]if arm=="B"else["Local","User","AI_PSEUDO_LABEL"],
            "automatic_training":False,"shares_enhanced_state":False}
    plan={"schema_version":VERSION,"study_id":directory.name,"created_at_utc":_now(),"directory":_path(directory),
        "baseline_manifest":_path(baseline_manifest),"baseline_manifest_sha256":file_hash(baseline_manifest),
        "baseline_sha256":baseline["sha256"],"simulation":simulation,"evidence_kind":"SIMULATED_NOT_REAL_MODEL"if simulation else"RECORDED_RUNTIME_METADATA",
        "taxonomy_version":TAXONOMY_VERSION,"classes":names,"environments":deepcopy(environments),"round_count":round_count,
        "class_universe_policy":"predeclared_all_accepted_labels_v1","include_coco_classes":include_coco_classes,
        "explicit_project_classes":explicit,"coco_source_class_count":len(coco),"coco_source_names_sha256":_sha(coco)if coco else None,
        "metric_protocol":"class_presence_v1","same_class_instances_count_once":True,"bbox_iou_not_a_class_scoring_gate":True,
        "response_deadline_seconds":float(response_deadline_seconds),"questions_per_arm_per_hour":questions_per_arm_per_hour,
        "cloud_proposal":{"profile":deepcopy(cloud_profile),"max_calls":cloud_calls,"max_usd":float(cloud_usd),"authorized":False},
        "arms":branches,"independent_ground_truth_required":True,"development_is_not_final_test":True,
        "frame_grouping":"environment_id/capture_group/event_id; no random adjacent-frame train/test split",
        "api_calls":0,"camera_opened":False,"key_loaded":False,"training_started":False,"images_saved":False}
    if cloud_calls is None:plan["cloud_proposal"]["call_limit_policy"]="cost_only_explicit_null_v1"
    if automatic_feedback_only:plan["automatic_feedback_only"]=True
    plan["plan_sha256"]=_sha(plan);_write(directory/"plan.json",plan)
    return {"directory":str(directory),"plan":str(directory/"plan.json"),**plan}


def load_plan(path):
    path=local_path(path).resolve();plan=_read(path)
    if plan.get("schema_version")!=VERSION or plan.get("plan_sha256")!=_sha({k:v for k,v in plan.items()if k!="plan_sha256"}):raise ValueError("Study plan changed")
    if _path(path.parent)!=plan.get("directory")or path.name!="plan.json":raise ValueError("A study plan cannot be relocated or copied to reset state")
    baseline=verify_baseline(plan["baseline_manifest"])
    if baseline["sha256"]!=plan["baseline_sha256"]or file_hash(plan["baseline_manifest"])!=plan["baseline_manifest_sha256"]:raise ValueError("Frozen baseline changed")
    if plan.get("metric_protocol")!="class_presence_v1"or set(plan.get("arms",{}))!=set(ARMS):raise ValueError("Unsupported study protocol")
    if "automatic_feedback_only"in plan and type(plan["automatic_feedback_only"])is not bool:
        raise ValueError("Invalid automatic feedback policy")
    proposal=plan.get("cloud_proposal")or{}
    if proposal.get("max_calls")is None and("max_calls"not in proposal or
            proposal.get("call_limit_policy")!="cost_only_explicit_null_v1"or
            not _number(proposal.get("max_usd"))or proposal["max_usd"]<=0 or not proposal.get("profile")):
        raise ValueError("Cost-only plans require an explicit null call cap and positive finite money cap")
    roots=[]
    for arm in ARMS:
        branch=plan["arms"][arm]
        if branch.get("initial_model_sha256")!=baseline["sha256"]or branch.get("initial_model_path")!=baseline["model_path"]:raise ValueError("All arms must start from the same baseline")
        for field in("memory_root","training_root","candidate_root"):
            root=branch.get(field)
            if arm=="A":
                if root is not None:raise ValueError("Frozen A cannot read enhanced state")
            else:
                resolved=local_path(root).resolve()
                if not resolved.is_relative_to(path.parent/"arms"/arm):raise ValueError("Branch state escaped its isolated directory")
                roots.append(resolved)
    if len(set(roots))!=len(roots):raise ValueError("B and C state roots must be independent")
    return plan


def _validate_cloud_authorization(plan,approval):
    """Exact explicit caps; missing approved_calls must never mean unlimited."""
    proposal=plan["cloud_proposal"];cap=proposal["max_calls"]
    valid_cap=(cap is None and proposal.get("call_limit_policy")=="cost_only_explicit_null_v1"or
        type(cap)is int and cap>0)
    if (plan["simulation"]or not isinstance(approval,dict)or not valid_cap or
            approval.get("explicit_user_approval")is not True or approval.get("source_upload_approved")is not True or
            approval.get("plan_sha256")!=plan["plan_sha256"]or "approved_calls"not in approval or
            (approval["approved_calls"]is not None if cap is None else
                type(approval["approved_calls"])is not int or approval["approved_calls"]!=cap)or
            not _number(proposal.get("max_usd"))or proposal["max_usd"]<=0 or
            not _number(approval.get("approved_usd"))or approval["approved_usd"]<=0 or
            approval["approved_usd"]!=proposal["max_usd"]or
            not(approval.get("approval_verbatim")or approval.get("approval_chat_reference"))):
        raise PermissionError("Cloud execution needs separate explicit user approval for this frozen plan, uploads and exact caps")
    return True


def _validate_cloud_budget_amendment(plan, approval, amendment, round_number):
    _validate_cloud_authorization(plan, approval)
    if (not isinstance(amendment, dict) or amendment.get("schema_version") != CLOUD_BUDGET_AMENDMENT or
            amendment.get("plan_sha256") != plan["plan_sha256"] or
            type(round_number) is not int or not 1 <= round_number <= plan["round_count"] or
            type(amendment.get("round_number")) is not int or amendment["round_number"] != round_number or
            amendment.get("explicit_user_approval") is not True or amendment.get("source_upload_approved") is not True or
            not isinstance(amendment.get("approval_verbatim"), str) or not amendment["approval_verbatim"].strip() or
            amendment.get("base_approved_usd") != approval["approved_usd"] or
            "approved_calls" not in amendment or
            type(amendment["approved_calls"]) is not type(approval["approved_calls"]) or
            amendment["approved_calls"] != approval["approved_calls"]):
        raise PermissionError("The separate budget amendment must match the original approval, study and current round")
    amounts = [amendment.get(key) for key in ("effective_max_usd","approved_cumulative_usd","prior_study_estimated_usd")]
    if (not all(_number(value) and value >= 0 for value in amounts) or
            amounts[0] <= approval["approved_usd"] or
            Decimal(str(amounts[0])) + Decimal(str(amounts[2])) != Decimal(str(amounts[1]))):
        raise PermissionError("Amendment cap must equal the approved cumulative total minus prior recorded spend")
    return {"max_calls":approval["approved_calls"],"max_usd":amounts[0]}


def _predictions(items):
    if not isinstance(items,list)or len(items)>512:raise ValueError("Bounded actual predictions must be a list, including an actual empty list")
    result=[]
    for raw in items:
        if not isinstance(raw,dict):raise ValueError("Prediction must contain metadata")
        item=deepcopy(raw);name=raw.get("class_name",raw.get("object_class"))
        if name is not None:
            if not isinstance(name,str)or len(name)>100:raise ValueError("Invalid predicted class")
            name=canonical_class(name)
        accepted=raw.get("accepted")is not False and name not in(None,"unknown","uncertain","no_object")
        item.update(canonical_class=name,accepted=bool(accepted));result.append(_metadata(item))
    return result


class ABCStudyRecorder:
    """One writer per study. All frames and late events form an append-only chain."""
    def __init__(self,plan_path,*,cloud_authorization=None,cloud_budget_amendment=None,cloud_budget_round_number=None):
        self.plan_path=local_path(plan_path).resolve();self.plan=load_plan(self.plan_path);self.directory=self.plan_path.parent
        self._lock=threading.RLock();self._closed=False;self._seen=set();self._last_hash=None;self._sequence=0
        self._models={arm:{"path":self.plan["arms"][arm]["initial_model_path"],"sha256":self.plan["baseline_sha256"]}for arm in ARMS}
        self._development_checkpoint_scope = None
        self._development_checkpoints = {}
        self.cloud_allowed=False;self._approval=None
        self._cloud_budget_amendment = None
        self._cloud_budget_round_number = cloud_budget_round_number
        if cloud_authorization is not None:self._authorize(cloud_authorization)
        if cloud_budget_amendment is not None:
            amendment = _read(cloud_budget_amendment) if isinstance(cloud_budget_amendment,(str,Path)) else deepcopy(cloud_budget_amendment)
            _validate_cloud_budget_amendment(self.plan,self._approval,amendment,cloud_budget_round_number)
            self._cloud_budget_amendment = _metadata(amendment)
        self._writer_path=self.directory/"writer.lock"
        try:
            with self._writer_path.open("x",encoding="utf-8")as stream:stream.write(uuid4().hex)
        except FileExistsError:raise ValueError("A study writer is already active or needs explicit recovery")from None
        try:
            for row in read_records(self.plan_path):
                self._last_hash=row["record_sha256"];self._sequence=row["sequence"]
                if row["kind"]=="frame":self._seen.add((row["phase"],row["round_number"],_identity(row["source_identity"])))
                elif row["kind"]=="model_adopted":self._models[row["arm"]]={"path":row["model_path"],"sha256":row["model_sha256"]}
        except Exception:
            self._writer_path.unlink(missing_ok=True);raise

    def _authorize(self,value):
        approval=_read(value)if isinstance(value,(str,Path))else deepcopy(value)
        _validate_cloud_authorization(self.plan,approval)
        self.cloud_allowed=True;self._approval=_metadata(approval)

    def cloud_budget_caps(self):
        if self._cloud_budget_amendment is not None:
            return _validate_cloud_budget_amendment(self.plan,self._approval,self._cloud_budget_amendment,
                                                    self._cloud_budget_round_number)
        return {key:self.plan["cloud_proposal"][key] for key in ("max_calls","max_usd")}

    def context(self,arm,*,development_checkpoints=False):
        if arm not in ARMS:raise ValueError("Unknown study arm")
        checkpoint = self._development_checkpoints.get(arm) if development_checkpoints else None
        model = self._models[arm]
        if checkpoint is not None:
            model = {"path":checkpoint["model_path"],"sha256":checkpoint["model_sha256"]}
        return {**deepcopy(self.plan["arms"][arm]),"study_id":self.plan["study_id"],"plan_sha256":self.plan["plan_sha256"],
            "current_model_path":model["path"],"current_model_sha256":model["sha256"],
            **({"development_checkpoint":deepcopy(checkpoint)} if checkpoint is not None else {}),
            "cloud_execution_authorized":arm=="C"and self.cloud_allowed,"simulation":self.plan["simulation"]}

    def _append(self,value):
        with self._lock:
            if self._closed:raise ValueError("Study recorder is closed")
            row={"schema_version":RECORD_VERSION,"study_id":self.plan["study_id"],"plan_sha256":self.plan["plan_sha256"],
                "simulation":self.plan["simulation"],"sequence":self._sequence+1,"recorded_at_utc":_now(),
                "previous_record_sha256":self._last_hash,**_metadata(value)}
            row["record_sha256"]=_sha(row)
            with _open_append(self.directory/"observations.jsonl") as stream:stream.write(_encoded(row)+b"\n")
            self._last_hash=row["record_sha256"];self._sequence=row["sequence"]
            return deepcopy(row)

    def append_frame(self,meta,arms,*,environment_id,capture_group,event_id,elapsed_seconds,phase="runtime",round_number=1,
                     development_checkpoints=False):
        source=_source(meta)
        if environment_id not in self.plan["environments"]or phase not in PHASES:raise ValueError("Predeclared environment and phase required")
        if any(not isinstance(v,str)or not v.strip()or len(v)>160 for v in(capture_group,event_id)):raise ValueError("Explicit capture and event grouping required")
        if not _number(elapsed_seconds)or elapsed_seconds<0:raise ValueError("Actual event elapsed time required")
        if type(round_number)is not int or not 1<=round_number<=self.plan["round_count"]:raise ValueError("Invalid study round")
        if not isinstance(arms,dict)or set(arms)!=set(ARMS):raise ValueError("All three arms must report the same frame, including failures")
        key=(phase,round_number,_identity(source))
        with self._lock:
            if key in self._seen:raise ValueError("A frame decision cannot be rewritten or counted twice")
            if development_checkpoints and self._development_checkpoint_scope != (environment_id, phase, round_number):
                raise ValueError("Experimental checkpoints are bound to their development trial and round")
            outputs={}
            for arm,raw in arms.items():
                if not isinstance(raw,dict)or _source(raw.get("source_identity")or{})!=source:raise ValueError("Arm predictions must belong to the exact same source pixels")
                context = self.context(arm,development_checkpoints=development_checkpoints)
                if raw.get("model_sha256")!=context["current_model_sha256"]:raise ValueError("Output model differs from the registered branch model")
                if type(raw.get("is_mock"))is not bool or raw["is_mock"]!=self.plan["simulation"]:raise ValueError("Real and simulated evidence cannot be mixed")
                if type(raw.get("cloud_vision_enabled"))is not bool:raise ValueError("Each output must declare cloud state")
                if raw["cloud_vision_enabled"]and(arm!="C"or not self.cloud_allowed):raise PermissionError("Only explicitly approved C may use cloud vision")
                if raw.get("status")not in("OK","ERROR","UNAVAILABLE","SKIPPED"):raise ValueError("Inference failures must be explicit")
                execution=raw.get("execution_status","EXECUTED")
                if execution not in("EXECUTED","NOT_EXECUTED"):raise ValueError("Explicit valid arm execution status required")
                if not _number(raw.get("decision_latency_ms"))or raw["decision_latency_ms"]<0:raise ValueError("Measured decision latency required")
                predictions=_predictions(raw.get("predictions"))
                if raw["status"]!="OK"and any(p["accepted"]for p in predictions):raise ValueError("A failed arm cannot report normal accepted predictions")
                if execution=="NOT_EXECUTED"and(raw["status"]not in("UNAVAILABLE","SKIPPED")or predictions):raise ValueError("A disabled/not-executed arm cannot claim predictions")
                if arm in("A","B")and any(_ai_evidence(p)for p in predictions):raise ValueError("AI answers cannot leak into A or B")
                if arm=="C"and any(_ai_evidence(p)for p in predictions)and not self.cloud_allowed:raise PermissionError("Unapproved C cannot report AI-adopted predictions")
                if arm=="A"and any(p["accepted"]and not _local_evidence(p)for p in predictions):raise ValueError("A must remain a frozen local baseline")
                for field in("memory_root","training_root"):
                    if field in raw and raw[field]!=self.plan["arms"][arm][field]:raise ValueError("Cross-branch state cannot be used")
                if phase=="post_training_local_only"and(raw["cloud_vision_enabled"]or raw.get("memory_enabled")is not False or raw.get("voice_feedback_enabled")is not False):raise ValueError("Post-training model evaluation must disable cloud, memory and voice")
                if phase=="post_training_local_only"and any(p["accepted"]and not _local_evidence(p)for p in predictions):raise ValueError("Post-training model output needs explicit local provenance, without user, memory or cloud labels")
                outputs[arm]={**_metadata(raw),"source_identity":deepcopy(source),"predictions":predictions,"execution_status":execution}
                outputs[arm].pop("development_checkpoint",None)
                if "development_checkpoint" in context:
                    outputs[arm]["development_checkpoint"] = context["development_checkpoint"]
            row=self._append({"kind":"frame","source_identity":source,"environment_id":environment_id,
                "data_role":self.plan["environments"][environment_id],"capture_group":capture_group,"event_id":event_id,
                "elapsed_seconds":float(elapsed_seconds),"phase":phase,"round_number":round_number,"arms":outputs})
            self._seen.add(key);return row

    def record_event(self,arm,kind,*,source_identity=None,phase="runtime",round_number=None,**metadata):
        if arm not in ARMS:raise ValueError("Unknown study arm")
        if kind not in("question_asked","user_answer","api_request","api_result","training_result","capture_unavailable","note"):raise ValueError("Unknown evidence event")
        if phase not in PHASES or(round_number is not None and(type(round_number)is not int or not 1<=round_number<=self.plan["round_count"])):raise ValueError("Explicit valid event phase and round required")
        if set(metadata)&{"schema_version","study_id","plan_sha256","simulation","sequence","recorded_at_utc","previous_record_sha256","record_sha256","event_type"}:raise ValueError("Event metadata cannot overwrite audit identity")
        if phase=="post_training_local_only"and kind in("question_asked","user_answer","api_request","api_result","training_result"):raise ValueError("Post-training local evaluation cannot learn, ask questions, or call API")
        if arm=="A"and kind in("question_asked","user_answer","api_request","api_result","training_result"):raise ValueError("Frozen A cannot learn or use AI")
        if kind in("api_request","api_result")and(arm!="C"or not self.cloud_allowed):raise PermissionError("API evidence requires approved C")
        if kind=="user_answer"and(not _number(metadata.get("user_seconds"))or metadata["user_seconds"]<0):raise ValueError("Actual user answering time is required")
        if kind in("question_asked","user_answer")and not isinstance(metadata.get("question_id"),str):raise ValueError("User interaction needs a question identity")
        if kind in("api_request","api_result"):
            if not isinstance(metadata.get("request_id"),str)or not metadata["request_id"]:raise ValueError("API events need a request identity")
            for field in("estimated_cost_usd","reserved_usd"):
                if metadata.get(field)is not None and(not _number(metadata[field])or metadata[field]<0):raise ValueError("Actual or reserved API costs must be nonnegative")
        if kind == "training_result":
            metadata.pop("development_checkpoint_proof", None)
            if metadata.get("training_completed") is True and metadata.get("execute_requested") is True:
                try:
                    metadata["development_checkpoint_proof"] = self._checkpoint_proof(arm, metadata)
                except (OSError, ValueError, TypeError, KeyError):
                    # Preserve the training event, but do not lend a checkpoint
                    # with incomplete provenance to a later experiment.
                    pass
        source=_source(source_identity)if source_identity is not None else None
        return self._append({"kind":"event","arm":arm,"event_type":kind,"source_identity":source,"phase":phase,"round_number":round_number,**metadata})

    def _checkpoint_proof(self, arm, event):
        batch_root = local_path(self.plan["arms"][arm]["training_root"]) / "study_batches"
        audit_path = local_path(event["audit_path"])
        manifest_path = local_path(event["candidate_manifest"])
        if (audit_path.name != "outcome.json" or not audit_path.is_relative_to(batch_root) or
                manifest_path.name != "candidate_manifest.json" or
                not manifest_path.is_relative_to(audit_path.parent / "models")):
            raise ValueError("Development checkpoint must come from this arm's training batch")
        audit, candidate = _read(audit_path), _read(manifest_path)
        origin = audit["round_record"]
        model = local_path(candidate["candidate_model_path"])
        schema = "camera_simulated_candidate_v1" if self.plan["simulation"] else "camera_trained_candidate_v1"
        if (origin.get("study_id") != self.plan["study_id"] or
                origin.get("study_plan_sha256") != self.plan["plan_sha256"] or
                origin.get("study_arm") != arm or origin.get("data_role") != "development" or
                audit.get("training_started") is not True or audit.get("training_completed") is not True or
                audit.get("status") != event.get("status") or
                local_path(audit["candidate_manifest"]) != manifest_path or
                candidate.get("schema_version") != schema or candidate.get("training_started") is not True or
                candidate.get("training_completed") is not True or candidate.get("baseline_weights_modified") is not False or
                candidate.get("baseline_sha256") != self.plan["baseline_sha256"] or
                local_path(candidate["baseline_manifest"]) != local_path(self.plan["baseline_manifest"]) or
                candidate.get("parent_model_sha256") != audit.get("parent_sha256") or
                audit.get("parent_sha256") != origin.get("enhanced_sha256") or
                model.suffix.casefold() != ".pt" or not model.is_relative_to(manifest_path.parent) or
                not model.is_file() or not model.stat().st_size or
                (not self.plan["simulation"] and (candidate.get("simulation") is True or candidate.get("is_mock") is True))):
            raise ValueError("Development checkpoint training lineage is incomplete")
        model_sha256 = file_hash(model)
        if (model_sha256 != candidate.get("candidate_model_sha256") or model_sha256 != audit.get("candidate_sha256") or
                model_sha256 in (self.plan["baseline_sha256"], candidate["parent_model_sha256"])):
            raise ValueError("Development checkpoint weights changed or were not trained")
        return {"model_path":str(model),"model_sha256":model_sha256,"candidate_manifest":str(manifest_path),
                "candidate_manifest_sha256":file_hash(manifest_path),"training_audit_sha256":file_hash(audit_path)}

    def use_development_checkpoints(self, *, environment_id, round_number, phase="runtime"):
        """Borrow verified prior-round candidates for this trial only."""
        if (self.plan["environments"].get(environment_id) != "development" or phase != "runtime" or
                type(round_number) is not int or not 2 <= round_number <= self.plan["round_count"]):
            raise ValueError("Experimental checkpoints require development runtime in round 2 or later")
        with self._lock:
            rows = read_records(self.plan_path)
            selected = {}
            for arm in ("B", "C"):
                event = next((row for row in reversed(rows) if row["kind"] == "event" and row["arm"] == arm and
                              row["event_type"] == "training_result" and row["phase"] == "runtime" and
                              row["round_number"] == round_number-1), None)
                if event is None or event.get("training_completed") is not True or event.get("candidate_registered") is True:
                    continue
                if (event.get("execute_requested") is not True or event.get("training_started") is not True or
                        event.get("status") not in ("REJECTED", "TRAINED_PENDING_VALIDATION") or
                        not event.get("development_checkpoint_proof")):
                    raise ValueError(f"Arm {arm} has no fresh verified checkpoint receipt")
                proof = self._checkpoint_proof(arm,event)
                if proof != event["development_checkpoint_proof"]:
                    raise ValueError(f"Arm {arm} experimental checkpoint changed after training")
                audit = _read(event["audit_path"])
                prior_sessions = {row["source_identity"]["session_id"] for row in rows[:event["sequence"]-1]
                                  if row["kind"] == "frame" and row["phase"] == "runtime" and
                                  row["data_role"] == "development" and row["round_number"] == round_number-1}
                if (audit["parent_sha256"] != self._models[arm]["sha256"] or
                        not prior_sessions.intersection(audit["round_record"]["session_ids"])):
                    raise ValueError(f"Arm {arm} experimental checkpoint is not from the prior development round")
                selected[arm] = {**proof,"role":"development_prior_round_candidate","training_round_number":round_number-1,
                                 "training_record_sha256":event["record_sha256"],"production_adopted":False}
            self._development_checkpoints = selected
            self._development_checkpoint_scope = (environment_id, phase, round_number)
            return deepcopy(selected)

    def register_candidate(self,arm,manifest_path,validation):
        """Record a validated branch checkpoint; the runner performs adoption."""
        with self._lock:return self._register_candidate(arm,manifest_path,validation)

    def _register_candidate(self,arm,manifest_path,validation):
        if arm not in("B","C"):raise ValueError("A cannot change weights")
        manifest_path=local_path(manifest_path).resolve();candidate=_read(manifest_path)
        model=local_path(candidate.get("candidate_model_path","")).resolve()
        branch_root=self.directory/"arms"/arm
        if not manifest_path.is_relative_to(branch_root)or not model.is_relative_to(branch_root):raise ValueError("A candidate cannot enter from another branch")
        expected="camera_simulated_candidate_v1"if self.plan["simulation"]else"camera_trained_candidate_v1"
        simulated=(candidate.get("simulation")is True or candidate.get("is_mock")is True or
            candidate.get("schema_version")=="camera_simulated_candidate_v1")
        if(candidate.get("schema_version")!=expected or candidate.get("training_completed")is not True or
                candidate.get("training_started")is not True or candidate.get("baseline_weights_modified")is not False or
                simulated!=self.plan["simulation"]or model.suffix.casefold()!=".pt"or
                verify_baseline(candidate["baseline_manifest"])["sha256"]!=self.plan["baseline_sha256"]or
                candidate.get("parent_model_sha256")!=self._models[arm]["sha256"]or
                not isinstance(validation,dict)or validation.get("accepted")is not True or
                not model.is_file()or not model.stat().st_size or file_hash(model)!=candidate.get("candidate_model_sha256")or
                candidate.get("candidate_model_sha256")in(self.plan["baseline_sha256"],self._models[arm]["sha256"])):
            raise ValueError("A completed same-lineage candidate with accepted validation is required")
        row=self._append({"kind":"model_adopted","arm":arm,"model_path":str(model),"model_sha256":candidate["candidate_model_sha256"],
            "candidate_manifest":str(manifest_path),"candidate_manifest_sha256":file_hash(manifest_path),"validation":validation})
        self._models[arm]={"path":str(model),"sha256":candidate["candidate_model_sha256"]};return row

    def close(self):
        with self._lock:
            if not self._closed:self._closed=True;self._writer_path.unlink(missing_ok=True)
    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def read_records(plan_path):
    plan=load_plan(plan_path);path=local_path(plan_path).parent/"observations.jsonl";rows=[];previous=None
    if not path.exists():return rows
    with path.open(encoding="utf-8")as stream:
        for number,line in enumerate(stream,1):
            if len(line)>4*1024*1024:raise ValueError("Oversized study record")
            row=json.loads(line)
            if(row.get("schema_version")!=RECORD_VERSION or row.get("plan_sha256")!=plan["plan_sha256"]or
                    row.get("study_id")!=plan["study_id"]or row.get("simulation")!=plan["simulation"]or
                    row.get("sequence")!=number or row.get("previous_record_sha256")!=previous or
                    row.get("record_sha256")!=_sha({k:v for k,v in row.items()if k!="record_sha256"})):
                raise ValueError("Study evidence was changed, reordered or spliced")
            previous=row["record_sha256"];rows.append(row)
    return rows


def run_shared_source(recorder,packets,processors,*,phase="runtime",round_number=1,on_frame=None):
    """Consume an existing ONE-camera packet stream; this never opens a camera.

    packet: {frame: uint8 HxWx3, meta: exact IDENTITY, environment_id,
             capture_group, event_id, elapsed_seconds, shared: optional RAM data}.
    processor(frame_copy, meta_copy, context) -> append_frame arm payload.
    Context includes isolated state paths and packet.shared (Pose/ROI etc.).
    The root live loop can call append_frame directly to avoid extra copies.
    """
    if set(processors)!=set(ARMS)or not all(callable(v)for v in processors.values()):raise ValueError("Three processors of the same source are required")
    count=failures=0
    for packet in packets:
        frame=packet.get("frame");meta=packet.get("meta")or{}
        if frame is None:
            recorder.record_event("A","capture_unavailable",camera_status=meta.get("camera_status","DISCONNECTED"));failures+=1;continue
        if(type(frame).__name__!="ndarray"or str(frame.dtype)!="uint8"or frame.ndim!=3 or frame.shape[2]!=3 or
                hashlib.sha256(frame.tobytes()).hexdigest()!=meta.get("source_frame_sha256")):
            raise ValueError("Shared processors require exact unannotated BGR pixels")
        source=_source(meta);outputs={};started=time.monotonic()
        for arm in ARMS:
            context={**recorder.context(arm),"phase":phase,"round_number":round_number,"shared":packet.get("shared")}
            try:
                output=processors[arm](frame.copy(),deepcopy(meta),context)
                if not isinstance(output,dict):raise TypeError("A processor must return metadata")
            except Exception as error:
                output={"source_identity":source,"predictions":[],"status":"ERROR","error_code":type(error).__name__,
                    "model_sha256":context["current_model_sha256"],"is_mock":recorder.plan["simulation"],"cloud_vision_enabled":False,
                    "memory_enabled":False,"voice_feedback_enabled":False,"unknown":True}
            output.setdefault("decision_latency_ms",(time.monotonic()-started)*1000)
            outputs[arm]=output
        row=recorder.append_frame(meta,outputs,environment_id=packet["environment_id"],capture_group=packet["capture_group"],
            event_id=packet["event_id"],elapsed_seconds=packet["elapsed_seconds"],phase=phase,round_number=round_number)
        if on_frame is not None:on_frame(packet,deepcopy(row))
        count+=1
    return {"frames":count,"capture_failures":failures,"study_id":recorder.plan["study_id"],"simulation":recorder.plan["simulation"],
        "this_function_opens_camera":False,"this_function_calls_api":False,"this_function_trains":False}


def _percentile(values,q):
    if not values:return None
    v=sorted(values);position=(len(v)-1)*q;left=int(math.floor(position));right=int(math.ceil(position))
    return v[left]+(v[right]-v[left])*(position-left)
def _scores(tp,fp,fn):
    precision=tp/(tp+fp)if tp+fp else None;recall=tp/(tp+fn)if tp+fn else None
    f1=2*tp/(2*tp+fp+fn)if 2*tp+fp+fn else None
    return {"tp":tp,"fp":fp,"fn":fn,"precision":precision,"recall":recall,"f1":f1}


def _used_learning_hashes(rows):
    """Known study admissions are excluded even if a snapshot flag went stale."""
    training=set();assisted=set()
    for row in rows:
        if row.get("kind")!="event":continue
        for field,target in(("training_source_sha256",training),("label_assistance_source_sha256",assisted)):
            values=row.get(field,[])
            if not isinstance(values,list)or any(not isinstance(v,str)or len(v)!=64 for v in values):raise ValueError("Learning exclusions need an explicit list of exact source hashes")
            target.update(values)
    return training,assisted


def _exposed_learning_hashes(rows):
    """Keep eval/preparation exposure excluded without calling it actual training."""
    exposed=set()
    for row in rows:
        if row.get('kind')!='event':continue
        for field in('exposed_source_sha256','evaluation_source_sha256','prepared_training_source_sha256'):
            values=row.get(field,[])
            if not isinstance(values,list)or any(not isinstance(value,str)or len(value)!=64 for value in values):
                raise ValueError('Development exposure exclusions need exact source hash lists')
            exposed.update(values)
    return exposed


def _participant_invalidations(rows):
    """Append-only participant exclusions, never edits to raw or cost evidence."""
    invalid={}
    for row in rows:
        if (row.get("kind")!="event" or row.get("event_type")!="note" or
                row.get("note_type")!="participant_trial_invalidated"):continue
        session=row.get("invalidated_session_id")
        if not isinstance(session,str) or not session.strip():raise ValueError("Participant invalidation requires an explicit session ID")
        reasons=row.get("reason_codes",[])
        if not isinstance(reasons,list) or any(not isinstance(value,str)or not value for value in reasons):
            raise ValueError("Participant invalidation reason_codes must be a list of explicit codes")
        if isinstance(row.get("reason"),str) and row["reason"]:reasons=[*reasons,row["reason"]]
        value=invalid.setdefault(session,{"session_id":session,"reason_codes":[],"capture_groups":[],"note_sequences":[]})
        value["reason_codes"]=sorted(set(value["reason_codes"])|set(reasons))
        group=row.get("capture_group")
        if isinstance(group,str) and group and group not in value["capture_groups"]:value["capture_groups"].append(group)
        value["note_sequences"].append(row["sequence"])
    return invalid


def evaluate_study(plan_path,references=None,*,phase="runtime",round_number=None):
    """No references => metrics remain null. No model or image is loaded."""
    plan=load_plan(plan_path);rows=read_records(plan_path)
    if phase not in PHASES or(round_number is not None and(type(round_number)is not int or not 1<=round_number<=plan["round_count"])):raise ValueError("Invalid evaluation phase or round")
    recorded_frames=[r for r in rows if r["kind"]=="frame"and r["phase"]==phase and(round_number is None or r["round_number"]==round_number)]
    invalidations=_participant_invalidations(rows)
    excluded_frames=[r for r in recorded_frames if r["source_identity"]["session_id"]in invalidations]
    frames=[r for r in recorded_frames if r["source_identity"]["session_id"]not in invalidations]
    reference_value=_read(references)if isinstance(references,(str,Path))else references
    reference_map={};training_hashes,assisted_hashes=_used_learning_hashes(rows);excluded_references=0
    exposed_hashes=_exposed_learning_hashes(rows)
    if reference_value is not None:
        if(not isinstance(reference_value,dict)or reference_value.get("schema_version")!=REFERENCE_VERSION or
                reference_value.get("independent_human_reference")is not True or reference_value.get("plan_sha256")!=plan["plan_sha256"]):
            raise ValueError("Independent human class-presence references bound to this plan are required")
        blocked=(set(reference_value.get("training_source_sha256",[]))|set(reference_value.get("label_assistance_source_sha256",[]))|
            set(reference_value.get('exposed_source_sha256',[]))|training_hashes|assisted_hashes|exposed_hashes)
        group_roles={};pixel_roles={}
        if not isinstance(reference_value.get("sources"),list):raise ValueError("Reference sources must be an explicit list")
        for item in reference_value["sources"]:
            source=_source(item);key=_identity(source);environment=item.get("environment_id");role=plan["environments"].get(environment)
            if source["session_id"]in invalidations:
                excluded_references+=1;continue
            if(item.get("label_source")not in("User","Human Verified")or not item.get("reviewer")or not item.get("annotation_id")or
                    item.get("frame_complete")is not True or item.get("used_for_training")is not False or role is None or
                    source["source_frame_sha256"]in blocked):raise ValueError("Incomplete, assisted or training references cannot establish independent test quality")
            if not isinstance(item.get("classes"),list):raise ValueError("An explicit class-presence list is required, including an actual empty scene")
            truth=set(_name(v)for v in item["classes"])
            if not truth.issubset(set(plan["classes"])):raise ValueError("Ground truth contains undeclared classes: "+", ".join(sorted(truth-set(plan["classes"])))+"; retain the original labels and prepare a revised class protocol")
            if key in reference_map:raise ValueError("Duplicate human reference source")
            group=(source["session_id"],item.get("capture_group"));pixel=source["source_frame_sha256"]
            if not item.get("capture_group"):raise ValueError("Reference capture grouping required")
            if group in group_roles and group_roles[group]!=role or pixel in pixel_roles and pixel_roles[pixel]!=role:
                raise ValueError("Shared capture groups or pixels cannot cross development and final test")
            group_roles[group]=role;pixel_roles[pixel]=role
            reference_map[key]={**deepcopy(item),"truth":truth,"role":role}
    result={"schema_version":"camera_ai_value_evaluation_v1","study_id":plan["study_id"],"plan_sha256":plan["plan_sha256"],
        "simulation":plan["simulation"],"metric_protocol":plan["metric_protocol"],"phase":phase,"round_number":round_number,
        "status":"SIMULATED_NOT_ACCURACY_EVIDENCE"if plan["simulation"]else"NOT_EVALUATED"if not reference_map else"EVALUATED_EXPOSED_DEVELOPMENT",
        "arms":{},"comparisons":{},"accuracy":None,"unscored_frames":0,"independent_cross_environment_acceptance":False,
        "new_api_calls":0,"new_training_calls":0,"limitations":["Class presence counts a class once per source frame; it is not object-detection mAP.",
            "A late AI source-frame annotation never replaces an earlier operational decision.","Repeated frames are grouped by session/environment/event, not independent trials."],
        "human_review_not_class_blind":bool(reference_value and reference_value.get("not_class_blind")),
        "class_universe_policy":plan.get("class_universe_policy","legacy_gt_only_universe_check"),
        "known_training_sources_excluded":len(training_hashes),"known_label_assistance_sources_excluded":len(assisted_hashes),
        "known_development_exposure_sources_excluded":len(exposed_hashes),
        "recorded_frames_before_participant_exclusions":len(recorded_frames),
        "excluded_invalid_sessions":sorted(invalidations),"excluded_invalid_frames":len(excluded_frames),
        "excluded_invalid_reference_sources":excluded_references,
        "participant_invalidations":[{**value,"excluded_frames_in_evaluation":sum(
            row["source_identity"]["session_id"]==session for row in excluded_frames)}
            for session,value in sorted(invalidations.items())],
        "participant_invalidation_is_not_empty_scene_ground_truth":True,
        "actual_event_accounting_includes_invalidated_sessions":True}
    if invalidations:result["limitations"].append("Participant-invalidated sessions are excluded from all frame performance denominators and references; actual API costs, reservations, dialogue events and the audit chain remain recorded.")
    per_source=[];groups=set();roles=set();sources_scored=0
    for arm in ARMS:
        counts=Counter();by_class=defaultdict(Counter);by_environment=defaultdict(Counter);correct_delays={};starts={};latencies=[]
        for row in frames:
            output=row["arms"][arm];reference=reference_map.get(_identity(row["source_identity"]))
            counts["frames"]+=1
            if output.get("execution_status")=="NOT_EXECUTED":counts["not_executed_frames"]+=1;continue
            counts["executed_frames"]+=1;counts["failures"]+=output["status"]!="OK"
            counts["unknown_frames"]+=output.get("unknown")is True or output["status"]!="OK"
            latencies.append(output["decision_latency_ms"])
            if reference is None:continue
            if(reference["environment_id"]!=row["environment_id"]or reference["capture_group"]!=row["capture_group"]):raise ValueError("Reference environment/group differs from recorded evidence")
            truth=reference["truth"];pred={p["canonical_class"]for p in output["predictions"]if p["accepted"]}
            if plan.get("class_universe_policy")=="predeclared_all_accepted_labels_v1"and not pred.issubset(set(plan["classes"])):
                raise ValueError("Accepted predictions contain undeclared classes: "+", ".join(sorted(pred-set(plan["classes"])))+"; retain raw results and revise the protocol instead of marking genuine out-of-universe objects false")
            tp,fp,fn=len(truth&pred),len(pred-truth),len(truth-pred)
            counts.update(tp=tp,fp=fp,fn=fn,scored_frames=1)
            by_environment[row["environment_id"]].update(tp=tp,fp=fp,fn=fn,frames=1)
            for name in truth|pred:
                by_class[name].update(tp=int(name in truth and name in pred),fp=int(name in pred and name not in truth),fn=int(name in truth and name not in pred))
            group=(row["environment_id"],row["capture_group"],row["event_id"],row["round_number"])
            groups.add(group);roles.add(reference["role"])
            for name in truth:
                event=(*group,name);starts.setdefault(event,row["elapsed_seconds"])
                if name in pred and event not in correct_delays:
                    correct_delays[event]=max(0.,row["elapsed_seconds"]-starts[event]+output["decision_latency_ms"]/1000)
            per_source.append({"arm":arm,"source_identity":row["source_identity"],"environment_id":row["environment_id"],
                "capture_group":row["capture_group"],"event_id":row["event_id"],"round_number":row["round_number"],
                "predicted_classes":sorted(pred),"human_classes":sorted(truth),"tp":tp,"fp":fp,"fn":fn})
        metrics=_scores(counts["tp"],counts["fp"],counts["fn"])if counts["scored_frames"]else None
        result["arms"][arm]={"frames":counts["frames"],"scored_frames":counts["scored_frames"],"classification":metrics,
            "executed_frames":counts["executed_frames"],"not_executed_frames":counts["not_executed_frames"],
            "per_class":{name:_scores(c["tp"],c["fp"],c["fn"])for name,c in sorted(by_class.items())},
            "by_environment":{name:{**_scores(c["tp"],c["fp"],c["fn"]),"scored_frames":c["frames"]}for name,c in sorted(by_environment.items())},
            "unknown_frames":counts["unknown_frames"],"unknown_frame_rate":counts["unknown_frames"]/counts["executed_frames"]if counts["executed_frames"]else None,
            "inference_failure_frames":counts["failures"],"decision_latency_ms":{"p50":_percentile(latencies,.5),"p95":_percentile(latencies,.95)},
            "positive_class_events":len(starts),"correct_class_events":len(correct_delays),
            "timely_class_event_success_rate":sum(d<=plan["response_deadline_seconds"]for d in correct_delays.values())/len(starts)if starts else None,
            "first_correct_class_latency_seconds":{"p50":_percentile(list(correct_delays.values()),.5),"p95":_percentile(list(correct_delays.values()),.95)},
            "first_correct_latency_is_conditional_on_success":True}
        all_events=[r for r in rows if r["kind"]=="event"and r["arm"]==arm]
        events=[r for r in all_events if r.get("phase","runtime")==phase and(round_number is None or r.get("round_number")==round_number)]
        api={};asked=set();user_seconds=0.;unanswered=0;manual_requests=set();manual_admitted=set();manual_admission_events=0;manual_admissions_without_source=0
        for event in events:
            if event["event_type"]=="question_asked":asked.add(event.get("question_id")or event["sequence"])
            elif event["event_type"]=="user_answer":
                user_seconds+=event["user_seconds"];unanswered+=event.get("answer_status")not in("confirmed","corrected")
            elif event["event_type"]in("api_request","api_result"):
                request=event.get("request_id")
                if not isinstance(request,str)or not request:raise ValueError("API metrics require request identities")
                if event["event_type"]=="api_result":api[request]={**api.get(request,{}),**event}
                elif request not in api:api[request]=event
            elif event["event_type"]=="note"and event.get("note_type")=="user_initiated_box_review_saved":
                manual_requests.add(event.get("review_id")or event.get("review_directory")or("audit_event",event["sequence"]))
            elif event["event_type"]=="note"and event.get("note_type")=="user_manual_box_review_admitted":
                manual_admission_events+=1
                if event.get("source_identity")is not None:manual_admitted.add(_identity(event["source_identity"]))
                else:manual_admissions_without_source+=1
        known=sum(e["estimated_cost_usd"]for e in api.values()if _number(e.get("estimated_cost_usd"))and e["estimated_cost_usd"]>=0)
        unknown=sum(e.get("reserved_usd",0.)for e in api.values()if not _number(e.get("estimated_cost_usd")))
        api_latencies=[e["latency_ms"]for e in api.values()if _number(e.get("latency_ms"))and e["latency_ms"]>=0]
        result["arms"][arm].update(user_questions=len(asked),user_answer_seconds=user_seconds,unanswered_or_unusable_answers=unanswered,
            user_question_measurement_scope="distinct_dialogue_question_id; retries_and_clarifications_are_not_separate_dialogues",
            user_time_measurement_scope="recognizer_ask_wall_time_only; manual annotation time unmeasured",
            manual_review_requests=len(manual_requests),manual_review_admitted_frames=len(manual_admitted),admitted_frames=len(manual_admitted),
            manual_review_admission_events=manual_admission_events,manual_admission_events_without_source_identity=manual_admissions_without_source,
            manual_annotation_time_seconds=None if manual_requests or manual_admission_events else 0.,
            manual_annotation_burden_unmeasured=bool(manual_requests or manual_admission_events),
            manual_annotation_burden_unmeasured_in_study_history=any(e.get("note_type")in("user_initiated_box_review_saved","user_manual_box_review_admitted")for e in all_events),
            events_without_round_assignment=sum(e.get("round_number")is None for e in all_events if e.get("phase","runtime")==phase),
            api_requests=len(api),api_failures=sum(e.get("status")in("error","unavailable","timeout")for e in api.values()),
            api_known_estimated_usd=known,api_unknown_usage_reserved_usd=unknown,
            api_latency_ms={"p50":_percentile(api_latencies,.5),"p95":_percentile(api_latencies,.95),"measured_results":len(api_latencies)},
            api_usage=[deepcopy(e.get("usage"))for e in api.values()if e.get("usage")is not None])
    for first,second in(("B","A"),("C","B"),("C","A")):
        a,b=result["arms"][first],result["arms"][second]
        result["comparisons"][first+"_minus_"+second]={
            metric:(a["classification"][metric]-b["classification"][metric]if a["classification"]and b["classification"]and
                a["classification"][metric]is not None and b["classification"][metric]is not None else None)for metric in("precision","recall","f1")}
        result["comparisons"][first+"_minus_"+second].update(user_questions=a["user_questions"]-b["user_questions"],
            user_answer_seconds=a["user_answer_seconds"]-b["user_answer_seconds"],
            api_known_estimated_usd=a["api_known_estimated_usd"]-b["api_known_estimated_usd"])
    sources_scored=result["arms"]["A"]["scored_frames"];result.update(unscored_frames=len(frames)-sources_scored,
        scored_sources=sources_scored,independent_event_groups=len(groups),data_roles=sorted(roles),per_source=per_source,
        cloud_component_enabled=any(r["arms"]["C"]["cloud_vision_enabled"]for r in frames),
        cloud_component_exercised=bool(result["arms"]["C"]["api_requests"]or any(_ai_evidence(p)for r in frames for p in r["arms"]["C"]["predictions"])))
    # Keep actual paid execution/accounting visible, but requests attributable
    # only to excluded trials cannot establish a valid visual-AI ablation.
    valid_sessions={r["source_identity"]["session_id"]for r in frames}
    valid_cloud=(result["cloud_component_exercised"]if not invalidations else
        any(_ai_evidence(p)for r in frames for p in r["arms"]["C"]["predictions"])or any(
            row.get("kind")=="event"and row.get("arm")=="C"and row.get("event_type")in("api_request","api_result")and
            row.get("phase","runtime")==phase and(round_number is None or row.get("round_number")==round_number)and
            (row.get("source_identity")or{}).get("session_id")in valid_sessions for row in rows))
    result["cloud_component_exercised_in_valid_trials"]=bool(valid_cloud)
    if sources_scored and not plan["simulation"]:
        result["status"]="EVALUATED_FINAL_TEST_SOURCES"if roles=={"final_test"}else"EVALUATED_EXPOSED_DEVELOPMENT"
    result["visual_ai_increment_status"]=("SIMULATED_NOT_REAL_AI"if plan["simulation"]else"NOT_EXERCISED"if not result["cloud_component_exercised"]
        else"NOT_EXERCISED_IN_VALID_TRIALS"if not valid_cloud
        else"NOT_EVALUATED_WITH_HUMAN_REFERENCES"if not sources_scored else"EVALUATED_ON_THESE_REFERENCES_ONLY")
    result["missing_evidence"]=[name for name,missing in(("independent_human_class_references",not sources_scored),
        ("real_non_simulated_runtime",plan["simulation"]or not frames),("visual_ai_exercised",not valid_cloud),
        ("independent_final_test_environment",roles!={"final_test"}),("independent_repeated_trials_for_uncertainty",len(groups)<2))if missing]
    manual_unmeasured=any(result["arms"][arm]["manual_annotation_burden_unmeasured_in_study_history"]for arm in ARMS)
    if manual_unmeasured:
        result["missing_evidence"].append("manual_annotation_burden_unmeasured")
        result["limitations"].append("Manual review requests/admissions are counted, but complete annotation duration and a matched annotation budget are not measured; differences cannot establish gain at equal human effort.")
    for comparison in result["comparisons"].values():
        comparison.update(missing_evidence=["manual_annotation_burden_unmeasured"]if manual_unmeasured else[],
            equal_human_effort_gain_established=False,
            human_effort_measurement_scope="voice dialogue counts and recognizer.ask wall time; no complete matched manual annotation time/budget contract")
    result["confidence_intervals"]=None
    result["confidence_interval_note"]="No independent-trial resampling is inferred from adjacent video frames. Collect prespecified independent repeated capture groups."
    api=result["arms"]["C"];proposal=plan["cloud_proposal"]
    effective = next((row["effective_caps"] for row in reversed(rows) if row.get("kind") == "event" and
                      row.get("arm") == "C" and row.get("note_type") == CLOUD_BUDGET_AMENDMENT and
                      (round_number is None or row.get("round_number") == round_number)),proposal)
    result["declared_cloud_budget"]={"max_calls":effective["max_calls"],"max_usd":effective["max_usd"],"base_max_usd":proposal["max_usd"],
        "overrun_observed":(effective["max_calls"]is not None and api["api_requests"]>effective["max_calls"])or api["api_known_estimated_usd"]>effective["max_usd"],
        "provider_billing_reconciled":False,"unknown_reserved_usd":api["api_unknown_usage_reserved_usd"]}
    result["undeclared_predicted_classes"]=sorted({p["canonical_class"]for row in frames for arm in ARMS
        for p in row["arms"][arm]["predictions"]if p["accepted"]and p["canonical_class"]not in plan["classes"]})
    if "class_universe_policy"not in plan:result["limitations"].append("Legacy protocol checked the human class universe only; its class coverage needs separate audit before whole-frame accuracy claims.")
    return result


def write_evaluation(plan_path,references=None,**options):
    result=evaluate_study(plan_path,references,**options);directory=local_path(plan_path).parent/"evaluations"/("evaluation_"+uuid4().hex[:12])
    directory.mkdir(parents=True,exist_ok=False);_write(directory/"results.json",result)
    with(directory/"class_presence.csv").open("x",encoding="utf-8-sig",newline="")as stream:
        fields=("arm","environment_id","capture_group","event_id","round_number","source_identity","predicted_classes","human_classes","tp","fp","fn")
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in result["per_source"]:writer.writerow({k:json.dumps(row[k],ensure_ascii=False)if isinstance(row[k],(dict,list))else row[k]for k in fields})
    lines=["# Camera A B C value study","",f"Status: {result['status']}","","Class presence; same-class instances count once. No IoU scoring gate.","",
        "| Arm | Precision | Recall | F1 | Dialogues | Voice ask seconds | Manual requests | Manual admitted frames | Known estimated API USD |","| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm,value in result["arms"].items():
        score=value["classification"]or{};values=[score.get(k)for k in("precision","recall","f1")]
        lines.append("| "+arm+" | "+" | ".join("not evaluated"if v is None else f"{v:.4f}"for v in values)+f" | {value['user_questions']} | {value['user_answer_seconds']:.2f} | {value['manual_review_requests']} | {value['manual_review_admitted_frames']} | {value['api_known_estimated_usd']:.6f} |")
    lines.extend(["","B minus A estimates the user-learning system contribution; C minus B is a visual-AI ablation only when cloud evidence was actually exercised.",
        "No accuracy or cross-environment acceptance is inferred from simulation, absent human labels, or development data.",
        "Latency percentiles for successful correct answers are conditional; timely success also counts failures.",
        "Dialogues count distinct question IDs, not retry utterances. Voice time measures recognizer.ask wall time only; manual annotation time remains unmeasured.",
        "Manual additions require separate effort controls before claiming improvements at equal human effort.",
        "AI costs include separate unknown-use reservations and are not provider billing statements."])
    if result["excluded_invalid_sessions"]:
        lines.extend(["",f"Participant-invalidated sessions: {', '.join(result['excluded_invalid_sessions'])}.",
            f"Excluded performance frames: {result['excluded_invalid_frames']}; excluded reference sources: {result['excluded_invalid_reference_sources']}.",
            "These exclusions are not empty-scene labels or inference failures. Actual event costs and reservations remain included.",
            "Reasons: "+json.dumps(result["participant_invalidations"],ensure_ascii=False)])
    (directory/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(directory),"results":str(directory/"results.json"),"report":str(directory/"report.md"),**result}


def prepare_human_review(plan_path,saved_sources_manifest):
    """Adapt existing, explicitly saved originals to the established local GUI.

    This copies only the user's selected existing local PNGs. It never captures
    a new image. Model-source-hidden suggestions are not class-blind labels.
    """
    from .verification_quick_review import VERSION as REVIEW_VERSION, METHOD, label_zh
    from .verification_scene_review import _source_pixels, _box
    plan=load_plan(plan_path)
    requested=saved_sources_manifest if isinstance(saved_sources_manifest,(list,tuple)) else [saved_sources_manifest]
    manifest_paths=[local_path(path).resolve() for path in requested]
    if not manifest_paths or len(manifest_paths)!=len(set(manifest_paths)):
        raise ValueError("Choose distinct saved-source manifests")
    originals=[]
    for manifest_path in manifest_paths:
        saved=_read(manifest_path)
        if(saved.get("schema_version")!="camera_ai_value_saved_sources_v1"or saved.get("plan_sha256")!=plan["plan_sha256"]or
                not isinstance(saved.get("sources"),list)or not saved["sources"]):raise ValueError("Explicit saved originals bound to this study are required")
        originals.extend((manifest_path,source) for source in saved["sources"])
    frames={}
    rows=read_records(plan_path)
    for row in rows:
        if row["kind"]=="frame":
            key=_identity(row["source_identity"])
            if key in frames:raise ValueError("Select originals from an unambiguous recorded phase/round")
            frames[key]=row
    training, assisted=_used_learning_hashes(rows)
    blocked=training|assisted|_exposed_learning_hashes(rows)
    invalid=_participant_invalidations(rows)
    prepared=[];candidates=[];seen=set();review_policies={"A","B"};excluded=[]
    for manifest_path,source in originals:
        key=_identity(source);row=frames.get(key)
        if key in seen or row is None:raise ValueError("Every saved source needs a unique exact three-arm observation")
        seen.add(key)
        if source.get("used_for_training")is not False or source.get("label_assistance")is not False:raise ValueError("Training or AI-assisted originals are not independent test references")
        if source["source_frame_sha256"] in blocked or source["session_id"] in invalid:
            excluded.append(_source(source));continue
        pixels=_source_pixels(manifest_path.parent,source);height,width=pixels.shape[:2]
        identifier=f"F{len(prepared)+1:04d}";groups=[]
        for arm in ARMS:
            if row["arms"][arm].get("execution_status", "EXECUTED")!="EXECUTED":continue
            review_policies.add(arm)
            for prediction_index,prediction in enumerate(row["arms"][arm]["predictions"]):
                name=prediction["canonical_class"]if prediction["accepted"]else None
                box=_box(prediction.get("bbox_xyxy"),(width,height))
                if box is None and name is None:continue
                existing=next((item for item in groups if box is not None and item["bbox_xyxy"]==box and item["proposed_class_name"]==name),None)
                member={"policy":arm,"prediction_index":prediction_index,"raw_prediction":deepcopy(prediction)}
                if existing is not None:existing["members"].append(member)
                else:groups.append({"candidate_id":identifier+f"_C{len(groups)+1:03d}","source_id":identifier,
                    "bbox_xyxy":box,"proposed_class_name":name,"proposed_label_zh":label_zh(name),"members":[member]})
        candidates.extend(groups)
        data=(manifest_path.parent/source["image_path"]).read_bytes()
        prepared.append(({**_source(source),"source_id":identifier,"frame_width":width,"frame_height":height,
            "image_sha256":hashlib.sha256(data).hexdigest(),"image_path":f"originals/{identifier}.png",
            "environment_id":row["environment_id"],"capture_group":row["capture_group"],"event_id":row["event_id"],
            "round_number":row["round_number"],"data_role":row["data_role"],"used_for_training":False,"label_assistance":False},data))
    if not prepared:
        raise ValueError("No review images remain after excluding known learning or participant-invalidated sources")
    directory=local_path(plan_path).parent/"human_reviews"/("review_"+uuid4().hex[:12]);(directory/"originals").mkdir(parents=True)
    (directory/".gitignore").write_bytes(b"*\n")
    for source,data in prepared:(directory/source["image_path"]).write_bytes(data)
    review={"schema_version":REVIEW_VERSION,"created_at_utc":_now(),"review_method":METHOD,"study_plan_sha256":plan["plan_sha256"],
        "study_plan_path":str(local_path(plan_path).resolve()),"review_policies":[arm for arm in ARMS if arm in review_policies],
        "sources":[item[0]for item in prepared],"candidates":candidates,"input_evidence_files":[str(local_path(plan_path).parent/"observations.jsonl")],
        "source_manifest":str(manifest_paths[0]),"source_manifest_sha256":file_hash(manifest_paths[0]),
        "source_manifests":[{"path":str(path),"sha256":file_hash(path)} for path in manifest_paths],
        "excluded_sources":excluded,"labels_are_model_suggestions_not_ground_truth":True,
        "same_frame_outputs_only":True,"not_class_blind":True,"review_scope":"human category verification plus independent whole-frame missing-class check"}
    _write(directory/"review_manifest.json",review)
    _write(directory/"answers.json",{"schema_version":REVIEW_VERSION,"review_manifest_sha256":file_hash(directory/"review_manifest.json"),"answers":{},"frames":{},"audit":[]})
    return {"directory":str(directory),"frames":len(prepared),"questions":len(candidates),"excluded_frames":len(excluded),"new_camera_images":0,"new_api_calls":0,
        "gui_command":f'py -3.12 scripts/run_camera_ai_value_study.py review --review "{directory}"'}


def export_human_review(plan_path,review_directory):
    """Reuse audited human clicks, corrections and explicit whole-frame checks."""
    from .verification_quick_review import load_review, _summary
    from .verification_scene_review import _source_pixels
    plan=load_plan(plan_path);directory,manifest,state=load_review(review_directory)
    if manifest.get("study_plan_sha256")!=plan["plan_sha256"]:raise ValueError("Human review belongs to another study")
    sources=[];excluded=[];answers_sha=file_hash(directory/"answers.json")
    rows=read_records(plan_path);trained,assisted=_used_learning_hashes(rows);exposed=_exposed_learning_hashes(rows)
    for source in manifest["sources"]:
        _source_pixels(directory,source);summary=_summary(manifest,state,source["source_id"])
        if source["source_frame_sha256"]in exposed:
            excluded.append({'source_id':source['source_id'],'reason':'known_development_evaluation_or_preparation_exposure'});continue
        if source["source_frame_sha256"]in trained|assisted:
            excluded.append({"source_id":source["source_id"],"reason":"known_training_or_label_assistance_source"});continue
        if not summary["complete"]or summary["uncertain_classes"]or summary["unknown_class_uncertainty"]or summary["unresolved_wrong_candidate_ids"]:
            excluded.append({"source_id":source["source_id"],"reason":"human_completion_or_certain_class_corrections_missing"});continue
        sources.append({**_source(source),"environment_id":source["environment_id"],"capture_group":source["capture_group"],
            "classes":summary["confirmed_classes"],"label_source":"User","reviewer":summary["reviewer"],
            "annotation_id":source["source_id"]+"_"+answers_sha[:16],"frame_complete":True,"used_for_training":False,
            "review_method":manifest["review_method"],"not_class_blind":True,"human_audit":[e for e in state["audit"]if e.get("source_id")==source["source_id"]]})
    value={"schema_version":REFERENCE_VERSION,"plan_sha256":plan["plan_sha256"],"independent_human_reference":True,
        "review_directory":str(directory),"review_manifest_sha256":file_hash(directory/"review_manifest.json"),"answers_sha256":answers_sha,
        "sources":sources,"excluded_sources":excluded,"training_source_sha256":sorted(trained),"label_assistance_source_sha256":sorted(assisted),
        "exposed_source_sha256":sorted(exposed),
        "not_class_blind":True,"bbox_verified":False}
    evaluate_study(plan_path,value)
    if file_hash(directory/"answers.json")!=answers_sha:raise ValueError("Human answers changed during export")
    output=directory/("study_references_"+uuid4().hex[:12]+".json");_write(output,value)
    return {"references":str(output),"complete_frames":len(sources),"excluded_frames":len(excluded),"new_api_calls":0,"training_started":False}
