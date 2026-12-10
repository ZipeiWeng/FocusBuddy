"""Append-only round orchestration, not a camera, AI client or trainer.

The runner owns real devices, consent, cost enforcement and validation policy.
This module fixes V0, records the answers actually used at each frame, and only
adopts a hash-verified descendant checkpoint between completed recordings.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import threading
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_model_versions import file_hash, verify_baseline


VERSION = "camera_learning_rounds_v1"
SIMULATED = "SIMULATED_NOT_REAL_MODEL"


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _metadata(value, depth=0):
    if depth > 24:raise ValueError("Metadata nesting exceeds its bound")
    if value is None or type(value) in (bool,int):return value
    if type(value) is float:
        if not math.isfinite(value):raise ValueError("Metadata numbers must be finite")
        return value
    if isinstance(value,str):
        if len(value)>65536 or "data:image/" in value.casefold() or "data:audio/" in value.casefold() or value.casefold().lstrip().startswith("data:"):
            raise ValueError("Raw data URLs or oversized text are not metadata")
        return value
    if isinstance(value,(bytes,bytearray,memoryview)) or type(value).__name__=="ndarray":
        raise ValueError("Raw pixel/audio bytes and ndarrays are prohibited")
    if isinstance(value,(list,tuple)):
        if len(value)>10000:raise ValueError("Metadata list exceeds its bound")
        return [_metadata(item,depth+1) for item in value]
    if isinstance(value,dict):
        if len(value)>1000:raise ValueError("Metadata object exceeds its bound")
        forbidden={"api_key","access_key","password","secret","authorization","raw_frame","raw_image",
                   "image_bytes","frame_bytes","wav_bytes","audio_bytes","pixels","encoded_image"}
        if any(not isinstance(key,str) or key.casefold() in forbidden for key in value):
            raise ValueError("Raw payloads/credentials or non-string keys are prohibited")
        return {key:_metadata(item,depth+1) for key,item in value.items()}
    if type(value).__module__=="numpy" and hasattr(value,"item"):
        return _metadata(value.item(),depth+1)
    raise ValueError("Only JSON metadata can be recorded: "+type(value).__name__)


def _encoded(value):
    raw=json.dumps(_metadata(value),sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf-8")
    if len(raw)>4*1024*1024:raise ValueError("Metadata record exceeds 4 MiB")
    return raw


def _write_new(path,value):
    with path.open("xb") as stream:stream.write(_encoded(value)+b"\n")


def _read(path):
    if path.stat().st_size>4*1024*1024:raise ValueError("Manifest exceeds its bound")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _time(value):
    if not isinstance(value,str):raise ValueError("An explicit timestamp is required")
    try:parsed=datetime.fromisoformat(value.replace("Z","+00:00"))
    except ValueError as error:raise ValueError("Invalid timestamp") from error
    if parsed.tzinfo is None:raise ValueError("Timestamps need an explicit timezone")
    return parsed.astimezone(timezone.utc)


class RoundCoordinator:
    def __init__(self,output_root,baseline_manifest,round_count=3,initial_candidate_manifest=None,simulation=False):
        if type(round_count) is not int or not 1<=round_count<=100:raise ValueError("Invalid round count")
        if type(simulation) is not bool:raise ValueError("Simulation must be explicit")
        self._lock=threading.RLock();self.simulation=simulation;self.round_count=round_count
        self.baseline_manifest=local_path(baseline_manifest)
        self._baseline=verify_baseline(self.baseline_manifest);self._baseline_manifest_sha=file_hash(self.baseline_manifest)
        self._enhanced={"model_path":self._baseline["model_path"],"sha256":self._baseline["sha256"],
                        "candidate_manifest":None,"lineage":[],"parent_model_sha256":None}
        if initial_candidate_manifest is not None:self._enhanced=self._candidate(initial_candidate_manifest)
        parent=local_path(output_root)/("simulations" if simulation else "experiments")
        self.experiment_id="experiment_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:10]
        self.directory=parent/self.experiment_id;self.directory.mkdir(parents=True,exist_ok=False)
        (self.directory/".gitignore").write_text("*\n",encoding="utf-8")
        self.memory_root=self.directory/"enhanced_memory"
        self.verification_root=self.directory/"shared_verification"
        self.budget_ledger_path=self.verification_root/"budget_mock.sqlite3"
        self.memory_root.mkdir();self.verification_root.mkdir()
        self.state="READY";self._rounds=[];self._current=None;self._observation_keys=set()
        self._budget={"provider":"mock","real_api_enabled":False,"total_call_limit":0,
                      "total_cost_limit_usd":0.,"explicit_cloud_consent":False}
        self._budget_locked=False
        _write_new(self.directory/"experiment_manifest.json",{"schema_version":VERSION,
            "experiment_id":self.experiment_id,"round_count":round_count,"created_at_utc":_stamp(),
            "baseline_manifest":str(self.baseline_manifest),"baseline_manifest_sha256":self._baseline_manifest_sha,
            "baseline_model_path":self._baseline["model_path"],"baseline_sha256":self._baseline["sha256"],
            "initial_enhanced":self._enhanced,"memory_root":str(self.memory_root),
            "verification_root":str(self.verification_root),"initial_budget_ledger_path":str(self.budget_ledger_path),
            "default_budget_config":self._budget,"simulation":simulation,
            "evidence_kind":SIMULATED if simulation else "RECORDED_RUNTIME_METADATA",
            "baseline_reads_enhanced_memory":False,"this_module_starts_training_or_api":False})

    @property
    def current_enhanced(self):return deepcopy(self._enhanced)

    @property
    def active_round(self):return deepcopy(self._current)

    @property
    def budget_config(self):return deepcopy(self._budget)

    def _candidate(self,path,seen=None):
        path=local_path(path);seen=set() if seen is None else set(seen)
        if path in seen or len(seen)>=64:raise ValueError("Candidate ancestry is cyclic or too deep")
        seen.add(path);value=_read(path)
        if "simulation" in value and type(value["simulation"]) is not bool:raise ValueError("Candidate simulation marker must be boolean")
        simulated=(value.get("simulation") is True or value.get("schema_version")=="camera_simulated_candidate_v1" or
                   value.get("is_mock") is True or value.get("evidence_kind")==SIMULATED)
        expected_schema="camera_simulated_candidate_v1" if self.simulation else "camera_trained_candidate_v1"
        if value.get("schema_version")!=expected_schema or simulated!=self.simulation:
            raise ValueError("Real and simulated candidate manifests cannot be mixed")
        if value.get("training_completed") is not True or value.get("training_started") is not True:
            raise ValueError("A completed actual training manifest is required (or an explicitly simulated fixture)")
        baseline=verify_baseline(value["baseline_manifest"])
        if baseline["sha256"]!=self._baseline["sha256"] or value.get("baseline_weights_modified") is not False:
            raise ValueError("Candidate does not preserve this frozen V0 ancestor")
        model=local_path(value["candidate_model_path"])
        digest=value.get("candidate_model_sha256")
        if (model.suffix.casefold()!=".pt" or not model.is_file() or model.stat().st_size==0 or
                file_hash(model)!=digest or digest==self._baseline["sha256"] or
                model.is_relative_to(self.baseline_manifest.parent)):
            raise ValueError("Candidate checkpoint is missing, changed, identical to V0 or inside protected V0")
        parent=value.get("parent_model_sha256");lineage=[]
        if parent!=self._baseline["sha256"]:
            if not value.get("parent_candidate_manifest"):raise ValueError("A non-V0 parent needs its candidate manifest chain")
            previous=self._candidate(value["parent_candidate_manifest"],seen)
            if previous["sha256"]!=parent:raise ValueError("Candidate parent checkpoint does not match its declared chain")
            if (value.get("parent_candidate_manifest_sha256") is not None and
                    value["parent_candidate_manifest_sha256"]!=file_hash(local_path(value["parent_candidate_manifest"]))):
                raise ValueError("Parent candidate manifest changed")
            lineage=previous["lineage"]
        elif value.get("parent_candidate_manifest"):
            raise ValueError("V0 parent must not be relabelled as another candidate")
        lineage=lineage+[{"path":str(path),"sha256":file_hash(path),"model_path":str(model),"model_sha256":digest}]
        return {"model_path":str(model),"sha256":digest,"candidate_manifest":str(path),
                "candidate_manifest_sha256":file_hash(path),"parent_model_sha256":parent,"lineage":lineage}

    def _check_models(self):
        value=verify_baseline(self.baseline_manifest)
        if value["sha256"]!=self._baseline["sha256"] or file_hash(self.baseline_manifest)!=self._baseline_manifest_sha:
            raise ValueError("Frozen V0 identity changed")
        for item in self._enhanced["lineage"]:
            if file_hash(local_path(item["path"]))!=item["sha256"] or file_hash(local_path(item["model_path"]))!=item["model_sha256"]:
                raise ValueError("An adopted enhanced checkpoint or its ancestor manifest changed")

    def _event(self,kind,metadata):
        with (self.directory/"events.jsonl").open("ab") as stream:
            stream.write(_encoded({"event_type":kind,"at_utc":_stamp(),"simulation":self.simulation,
                "evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA",**metadata})+b"\n")

    def configure_experiment_budget(self,configuration):
        with self._lock:
            if self._budget_locked or self._rounds:raise ValueError("The experiment budget is frozen before round 1")
            if not isinstance(configuration,dict):raise ValueError("Budget configuration must be metadata")
            value=_metadata(configuration)
            backend=value.get("backend",value.get("provider","mock"))
            if backend not in ("mock","openai","off"):raise ValueError("Unknown verification budget backend")
            enabled=value.get("real_api_enabled") is True or value.get("allow_cloud_vision") is True
            if enabled and (self.simulation or not(value.get("explicit_cloud_consent") is True or value.get("authorized") is True)):
                raise ValueError("A plan is not cloud permission; simulation cannot enable paid API")
            for name in ("total_call_limit","hourly_call_limit","daily_call_limit","total_cost_limit_usd","hourly_cost_limit_usd","daily_cost_limit_usd"):
                if name in value and (type(value[name]) not in (int,float) or not math.isfinite(value[name]) or value[name]<0):
                    raise ValueError("Budget limits must be finite and nonnegative")
            self._budget=value;self.budget_ledger_path=self.verification_root/f"budget_{backend}.sqlite3"
            self._freeze_budget()
            return deepcopy(self._budget)

    def _freeze_budget(self):
        _write_new(self.directory/"experiment_budget.json",{"configuration":self._budget,
            "verification_root":str(self.verification_root),"budget_ledger_path":str(self.budget_ledger_path),
            "simulation":self.simulation,"evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA",
            "one_ledger_for_all_rounds":True,"enforcement_owner":"runner verification engine; this coordinator makes no requests"})
        self._budget_locked=True

    def begin_round(self,number):
        with self._lock:
            if self.state not in ("READY",) or self._current is not None:
                raise ValueError("Only one round can record or learn at a time")
            if type(number) is not int or number!=len(self._rounds)+1 or number>self.round_count:
                raise ValueError("Rounds must begin in configured sequential order")
            self._check_models()
            if not self._budget_locked:self._freeze_budget()
            identifier=f"round_{number:02d}_"+uuid4().hex[:8]
            directory=self.directory/identifier;directory.mkdir(exist_ok=False)
            observations=directory/"observations.jsonl";observations.open("xb").close()
            self._current={"round_number":number,"round_id":identifier,"directory":str(directory),
                "state":"RECORDING","started_at_utc":_stamp(),"finished_at_utc":None,
                "baseline_model_path":self._baseline["model_path"],"baseline_sha256":self._baseline["sha256"],
                "enhanced_model_path":self._enhanced["model_path"],"enhanced_sha256":self._enhanced["sha256"],
                "enhanced_candidate_manifest":self._enhanced.get("candidate_manifest"),
                "memory_root":str(self.memory_root),"verification_root":str(self.verification_root),
                "budget_ledger_path":str(self.budget_ledger_path),"budget_config":deepcopy(self._budget),
                "observations_path":str(observations),"observation_count":0,"session_ids":[],
                "timestamp_start_utc":None,"timestamp_end_utc":None,"simulation":self.simulation,
                "evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA",
                "prediction_source_occurrences":{},"feedback_event_count":None}
            self._last_hash=None;self._expected_bytes=0;self._feedback_events=set();self._round_observation_keys=set()
            _write_new(directory/"round_started.json",self._current)
            self._rounds.append(self._current);self.state="RECORDING"
            self._event("round_started",{"round_id":identifier,"round_number":number})
            return deepcopy(self._current)

    def append_observation(self,meta,baseline_predictions,enhanced_local_predictions,enhanced_predictions,extra=None):
        with self._lock:
            if self.state!="RECORDING":raise ValueError("Observations are append-only while RECORDING")
            metadata=_metadata(meta)
            if not isinstance(metadata,dict):raise ValueError("Frame metadata must be an object")
            for name in ("session_id","sample_id","timestamp_utc"):
                if not isinstance(metadata.get(name),str) or not metadata[name]:raise ValueError("Source identity is incomplete")
            if type(metadata.get("frame_id")) is not int or metadata["frame_id"]<0:raise ValueError("Invalid source frame ID")
            instant=_time(metadata["timestamp_utc"])
            digest=metadata.get("source_frame_sha256")
            if metadata.get("camera_status","CONNECTED")=="CONNECTED" and (not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest)):
                raise ValueError("Connected observations require an exact source pixel SHA256")
            identity=(metadata["session_id"],metadata["frame_id"])
            if identity in self._observation_keys:raise ValueError("An old frame cannot be rewritten with a later AI answer")
            predictions={"baseline_predictions":_metadata(baseline_predictions),
                "enhanced_local_predictions":_metadata(enhanced_local_predictions),"enhanced_predictions":_metadata(enhanced_predictions)}
            if any(not isinstance(items,list) or any(not isinstance(item,dict) for item in items) for items in predictions.values()):
                raise ValueError("Each policy requires its actual prediction list, including empty lists")
            extras=_metadata({} if extra is None else extra)
            if not isinstance(extras,dict):raise ValueError("Extra evidence must be metadata")
            record={"schema_version":VERSION,"experiment_id":self.experiment_id,"round_id":self._current["round_id"],
                "round_number":self._current["round_number"],"observation_index":self._current["observation_count"]+1,
                "recorded_at_utc":_stamp(),"meta":metadata,**predictions,"extra":extras,
                "baseline_sha256":self._current["baseline_sha256"],"enhanced_sha256":self._current["enhanced_sha256"],
                "simulation":self.simulation,"evidence_kind":self._current["evidence_kind"],
                "previous_record_sha256":self._last_hash}
            record["record_sha256"]=hashlib.sha256(_encoded(record)).hexdigest();raw=_encoded(record)+b"\n"
            path=local_path(self._current["observations_path"])
            if path.stat().st_size!=self._expected_bytes:raise ValueError("Observation history changed outside its append interface")
            with path.open("ab") as stream:stream.write(raw)
            self._expected_bytes+=len(raw);self._last_hash=record["record_sha256"]
            self._observation_keys.add(identity);self._round_observation_keys.add(identity)
            self._current["observation_count"]+=1
            sessions=set(self._current["session_ids"]);sessions.add(metadata["session_id"]);self._current["session_ids"]=sorted(sessions)
            for field,choose in (("timestamp_start_utc",min),("timestamp_end_utc",max)):
                old=self._current[field]
                self._current[field]=metadata["timestamp_utc"] if old is None else choose((old,metadata["timestamp_utc"]),key=_time)
            counts=Counter(self._current["prediction_source_occurrences"])
            counts.update(str(item.get("source") or item.get("identity_authority") or "unspecified") for item in predictions["enhanced_predictions"])
            self._current["prediction_source_occurrences"]=dict(counts)
            if isinstance(extras.get("feedback_events"),list):
                for event in extras["feedback_events"]:self._feedback_events.add(hashlib.sha256(_encoded(event)).hexdigest())
                self._current["feedback_event_count"]=len(self._feedback_events)
            return deepcopy(record)

    def _check_observations(self):
        path=local_path(self._current["observations_path"]);previous=None;count=0
        with path.open("rb") as stream:
            for raw in stream:
                item=json.loads(raw);digest=item.pop("record_sha256")
                if item.get("previous_record_sha256")!=previous or hashlib.sha256(_encoded(item)).hexdigest()!=digest:
                    raise ValueError("Recorded observation history was changed")
                previous=digest;count+=1
        if count!=self._current["observation_count"] or previous!=self._last_hash or path.stat().st_size!=self._expected_bytes:
            raise ValueError("Recorded observation history was truncated or changed")

    def finish_round(self,summary=None):
        with self._lock:
            if self.state!="RECORDING":raise ValueError("Only the active recording can finish")
            self._check_models();self._check_observations()
            self._current.update(state="LEARNING",finished_at_utc=_stamp(),
                caller_summary=_metadata({} if summary is None else summary),accuracy=None,
                summary_is_not_automatic_ground_truth=True,
                observations_sha256=file_hash(local_path(self._current["observations_path"])))
            _write_new(local_path(self._current["directory"])/"round_finished.json",self._current)
            self.state="LEARNING";self._event("round_finished",{"round_id":self._current["round_id"]})
            return deepcopy(self._current)

    def learning_snapshot(self):
        with self._lock:
            if self.state!="LEARNING":raise ValueError("Learning snapshots are only available at a round boundary")
            result=deepcopy(self._current);result["review_cutoff_utc"]=_stamp()
            result["eligible_capture_session_ids"]=sorted({session for item in self._rounds for session in item["session_ids"]})
            result["capture_history"]=[{key:item[key] for key in ("round_id","session_ids","timestamp_start_utc","timestamp_end_utc")} for item in self._rounds]
            return result

    def record_learning_outcome(self,outcome):
        with self._lock:
            if self.state!="LEARNING":raise ValueError("Weights may be adopted only after recording has stopped")
            value=_metadata(outcome)
            if not isinstance(value,dict):raise ValueError("An explicit learning outcome is required")
            original_status=str(value.get("status","")).casefold()
            status=("completed" if original_status in ("completed","accepted","rejected","trained_pending_validation") else
                    "skipped" if original_status in ("skipped","prepared","failed") else None)
            if status is None:raise ValueError("Unknown learning outcome status")
            accepted=value.get("accepted",False)
            if type(accepted) is not bool:raise ValueError("Adoption requires an explicit boolean")
            if accepted and original_status in ("rejected","trained_pending_validation"):
                raise ValueError("Rejected or still-pending validation cannot be marked adopted")
            self._check_models();self._check_observations();candidate=None
            if status=="skipped":
                if accepted or not isinstance(value.get("reason"),str) or not value["reason"].strip():
                    raise ValueError("Skipped learning needs a reason and cannot adopt weights")
            else:
                if not value.get("candidate_manifest"):raise ValueError("Completed learning needs its checkpoint manifest")
                candidate=self._candidate(value["candidate_manifest"])
                if candidate["parent_model_sha256"]!=self._current["enhanced_sha256"]:
                    raise ValueError("Learning must descend from this round's actual enhanced checkpoint")
                if candidate["sha256"]==self._current["enhanced_sha256"]:raise ValueError("Reusing an old checkpoint is not a new learning outcome")
            # Persist the immutable decision before changing the next round's model.
            decision={"status":status,"original_status":original_status,"accepted":accepted,
                "recorded_at_utc":_stamp(),"outcome":value,"candidate":candidate,
                "enhanced_sha256_before":self._current["enhanced_sha256"],
                "enhanced_sha256_after":candidate["sha256"] if accepted else self._current["enhanced_sha256"],
                "simulation":self.simulation,"evidence_kind":self._current["evidence_kind"]}
            _write_new(local_path(self._current["directory"])/"learning_outcome.json",decision)
            self._current.update(state="COMPLETE",learning=decision)
            if accepted:self._enhanced=candidate
            result=deepcopy(self._current);self._current=None
            self.state="READY" if len(self._rounds)<self.round_count else "READY_TO_FINISH"
            self._event("learning_outcome",{"round_id":result["round_id"],"status":status,"accepted":accepted})
            return result

    def finish_experiment(self):
        with self._lock:
            if self.state!="READY_TO_FINISH" or len(self._rounds)!=self.round_count or self._current is not None:
                raise ValueError("All configured recording and learning rounds must complete")
            self._check_models();table=[]
            for item in self._rounds:
                if file_hash(local_path(item["observations_path"]))!=item["observations_sha256"]:
                    raise ValueError("A completed round's recorded history changed")
                decision=item["learning"]
                table.append({"round_number":item["round_number"],"round_id":item["round_id"],
                    "baseline_sha256":item["baseline_sha256"],"enhanced_sha256_before":item["enhanced_sha256"],
                    "enhanced_sha256_after":decision["enhanced_sha256_after"],"observations":item["observation_count"],
                    "prediction_source_occurrences":item["prediction_source_occurrences"],
                    "feedback_event_count":item["feedback_event_count"],"learning_status":decision["status"],
                    "accepted":decision["accepted"],"training_completed":decision["status"]=="completed",
                    "skip_reason":decision["outcome"].get("reason") if decision["status"]=="skipped" else None,
                    "accuracy":None,"simulation":self.simulation,
                    "evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA"})
            result={"schema_version":VERSION,"state":"FINISHED","experiment_id":self.experiment_id,
                "simulation":self.simulation,"evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA",
                "round_table":table,"budget_configuration":self._budget,"verification_root":str(self.verification_root),
                "budget_ledger_path":str(self.budget_ledger_path),"memory_root":str(self.memory_root),
                "final_enhanced":self._enhanced,"accuracy":None,"monotonic_improvement_assumed":False,
                "independent_human_ground_truth_required_for_accuracy":True,
                "this_module_api_calls":0,"this_module_training_calls":0,
                "limitations":["Hash/provenance checks do not certify recognition quality or monitor in-memory model mutation.",
                    "Caller admission decisions and source occurrences are not independently verified accuracy or numbers of human corrections.",
                    "Shared budget path/configuration is provided to the runner; the verification engine must enforce it, never reset it per round.",
                    "Simulation is fixture orchestration only, not real model learning or a paid API experiment."]}
            _write_new(self.directory/"experiment_finished.json",result)
            table_path=self.directory/"rounds.csv"
            with table_path.open("x",encoding="utf-8-sig",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader()
                for item in table:writer.writerow(dict(item,prediction_source_occurrences=json.dumps(item["prediction_source_occurrences"],ensure_ascii=False)))
            self.state="FINISHED"
            self._event("experiment_finished",{"rounds":len(table)})
            return {"state":"FINISHED","directory":str(self.directory),"report":str(self.directory/"experiment_finished.json"),
                    "table_path":str(table_path),"round_table":table,"simulation":self.simulation,"accuracy":None}

    def abort_experiment(self,reason):
        """Record cancellation without manufacturing missing rounds/results.

        The runner must close its own reader, API futures and models; this
        metadata-only coordinator owns no such hardware or background resources.
        """
        with self._lock:
            if self.state in ("FINISHED","CANCELLED"):raise ValueError("The experiment has already ended")
            if not isinstance(reason,str) or not reason.strip():raise ValueError("Cancellation needs an explicit reason")
            result={"schema_version":VERSION,"state":"CANCELLED","reason":_metadata(reason),
                "at_utc":_stamp(),"configured_rounds":self.round_count,
                "completed_rounds":sum(item.get("state")=="COMPLETE" for item in self._rounds),
                "unfinished_round":deepcopy(self._current),"accuracy":None,"simulation":self.simulation,
                "evidence_kind":SIMULATED if self.simulation else "RECORDED_RUNTIME_METADATA",
                "missing_rounds_are_not_completed":True,"runner_owns_resource_cleanup":True}
            _write_new(self.directory/"experiment_aborted.json",result)
            self.state="CANCELLED";self._event("experiment_cancelled",{"reason":reason})
            return {"state":"CANCELLED","directory":str(self.directory),"report":str(self.directory/"experiment_aborted.json"),
                    "completed_rounds":result["completed_rounds"],"accuracy":None}
