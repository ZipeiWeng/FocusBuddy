"""Opt-in live collection plus isolated batch candidate training.

observe()/record_feedback() only hand RAM evidence to the collector. Dataset
reads, batching and polling run on one supervisor thread; actual training and
validation run in a separate owned process, never in the vision/API process.
No weights are overwritten or loaded here. Adoption needs an explicit frame-
boundary acknowledgement from the caller after its own successful model load.
"""
from collections import deque
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .evaluate_live_pipeline import _identity


VERSION="continuous_learning_service_v1"
PROJECT=Path(__file__).resolve().parents[2]


def _stamp():return datetime.now(timezone.utc).isoformat(timespec="microseconds")
def _read(path):return json.loads(local_path(path).read_bytes())
def _write(path,value):
    with path.open("x",encoding="utf-8") as stream:json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)
def _file_sha(path):return hashlib.sha256(local_path(path).read_bytes()).hexdigest()


def _worker_environment():
    env={key:value for key,value in os.environ.items() if not any(marker in key.upper() for marker in
        ("API_KEY","TOKEN","SECRET","PASSWORD","CREDENTIAL")) and key.upper() not in
        ("HF_TOKEN","HUGGING_FACE_HUB_TOKEN","AWS_ACCESS_KEY_ID")}
    env.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",YOLO_OFFLINE="true",YOLO_AUTOINSTALL="false",
        WANDB_MODE="disabled",COMET_MODE="DISABLED",CLEARML_OFFLINE_MODE="1")
    return env


def _launch_worker(spec_path,directory):
    output=(directory/"worker.log").open("x",encoding="utf-8")
    try:
        process=subprocess.Popen([sys.executable,"-X","utf8","-u","-B","-m",
            "data_collection.Camera.camera_continuous_learning","--worker",str(spec_path)],
            cwd=str(PROJECT),env=_worker_environment(),shell=False,stdout=output,stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    finally:output.close()
    return process


def _seed_configuration(value):
    value=_read(value) if isinstance(value,(str,Path)) else deepcopy(value)
    if isinstance(value,dict):return value.get("selections"),value.get("class_aliases")
    return value,None


def _validate_learning_lineage(parent, batch_root, policy, scope):
    """Read-only branch audit before a private source-scoped worker can train.

    Immutable human-reviewed seeds are shared fairly; adaptive object evidence
    and inherited checkpoints must belong to this branch, including old batches.
    """
    from .camera_adaptive_training_export import _read_admissions
    from .camera_learning_admission import validate_learning_source
    seen=set()
    while parent:
        path=local_path(parent)
        if str(path)in seen or len(seen)>=64:raise ValueError("Learning parent lineage cycle or depth limit")
        seen.add(str(path));candidate=_read(path);dataset=candidate.get("dataset")or {}
        manifest=local_path(dataset["dataset_root"])/"manifest.json"
        if _file_sha(manifest)!=dataset.get("manifest_sha256"):raise ValueError("Learning parent dataset provenance changed")
        for sample in _read(manifest).get("samples",[]):
            evidence=sample.get("admission_evidence")
            if evidence is not None:
                validate_learning_source(evidence,source_policy=policy,collection_scope=scope)
            elif (sample.get("verification_status")!="HUMAN_VERIFIED" or sample.get("bbox_verified")is not True or
                    sample.get("annotation_complete")is not True):
                raise ValueError("Learning parent lacks adaptive source provenance")
        parent=candidate.get("parent_candidate_manifest")
    state=local_path(batch_root)/"batch_state.json"
    if state.is_file():
        previous=list((_read(state).get("adaptive_samples")or {}).values())
        _read_admissions([item["manifest_path"]for item in previous],source_policy=policy,collection_scope=scope)


def run_worker(spec_path):
    """Worker-only entry point; never called by the live supervisor thread."""
    from .camera_learning_batch import RoundBatchTrainer
    from .camera_candidate_training import _offline_runtime
    from .camera_closed_loop_benchmark import _default_validation
    path=local_path(spec_path);spec=_read(path);directory=path.parent
    result={"status":"FAILED","accepted":False,"training_started":False,"reason":"worker_not_completed"}
    try:
        if spec.get("schema_version")!=VERSION or spec.get("execute_training") is not True:
            raise ValueError("Explicit isolated training job required")
        for manifest,expected in spec.get("admission_manifest_sha256",{}).items():
            if _file_sha(manifest)!=expected:raise ValueError("Admission changed after scheduling")
        policy=spec.get("learning_source_policy","ai_and_user")
        if policy not in ("ai_and_user","user_only"):raise ValueError("Unknown isolated worker source policy")
        scope=spec.get("collection_scope")
        if policy=="user_only" or scope is not None:
            from .camera_adaptive_training_export import _read_admissions
            if not isinstance(scope,str) or len(scope)!=64:raise ValueError("Exact private learning scope required")
            _read_admissions(spec["admission_manifests"],source_policy=policy,collection_scope=scope)
            _validate_learning_lineage(spec.get("parent_candidate_manifest"),spec["batch_root"],policy,scope)
        offline=directory/"offline";offline.mkdir(exist_ok=False)
        with _offline_runtime(offline):
            seeds,aliases=_seed_configuration(spec["seed_selections"])
            trainer=RoundBatchTrainer(seeds,spec["baseline_manifest"],spec["batch_root"],epochs=spec["epochs"],
                min_new_frames=1,class_aliases=aliases)
            parent=spec.get("parent_candidate_manifest")
            result=trainer.run_boundary(spec["capture_record"],[],previous_candidate_manifest=parent,execute=True,
                adaptive_samples=spec["admission_manifests"],
                validation_callback=_default_validation(parent,directory/"validation"))
    except Exception as error:
        result={**result,"status":"FAILED","accepted":False,"reason":"isolated_worker_error","error_type":type(error).__name__}
    _write(directory/"result.json",result)
    return 0 if result.get("status")!="FAILED" else 1


class ContinuousLearningService:
    def __init__(self,root,args,collector=None,*,clock=None,worker_launcher=None,start_supervisor=True):
        self.root=local_path(root);self.args=args;self.clock=clock or time.monotonic
        self._launcher=worker_launcher or _launch_worker
        mode=getattr(args,"recording_mode",getattr(args,"logging_mode",getattr(args,"camera_logging_mode","development")))
        backend=getattr(args,"ai_verification","off")
        self.source_policy="user_only" if backend=="local" else "ai_and_user"
        real_evidence=(backend=="local" and getattr(args,"allow_cloud_vision",False)is False or
            backend=="openai" and getattr(args,"allow_cloud_vision",False) is True)
        self.collection_enabled=getattr(args,"allow_training_images",False) is True and mode!="ephemeral" and real_evidence
        if collector is None:
            from .camera_live_learning import LiveLearningCollector
            collector=LiveLearningCollector(self.root/"admissions",user_id=getattr(args,"verification_user","local"),
                allow_training_images=self.collection_enabled,logging_mode=mode,
                automatic_confidence=getattr(args,"ai_auto_training_confidence",.9),source_policy=self.source_policy,
                retain_question_reference=getattr(args,"anchored_question_feedback",False))
        self.collector=collector
        self.collection_scope=getattr(collector,"collection_scope",None)
        if backend=="local" and (getattr(collector,"source_policy",None)!="user_only" or
                not isinstance(self.collection_scope,str) or len(self.collection_scope)!=64):
            raise ValueError("Local learning requires an isolated User-only collector")
        self.minimum=getattr(args,"learning_min_samples",3);self.interval=getattr(args,"learning_batch_seconds",60.)
        self.epochs=getattr(args,"learning_epochs",3)
        if (type(self.minimum) is not int or not 1<=self.minimum<=10000 or type(self.epochs) is not int or not 1<=self.epochs<=1000 or
                type(self.interval) not in (int,float) or not 1<=self.interval<=86400):raise ValueError("Bounded batch settings required")
        self.baseline=getattr(args,"learning_baseline_manifest",None)
        self.seed_selections=getattr(args,"learning_seed_selections",None)
        self._parent=getattr(args,"learning_parent_candidate",None)
        controlled=any(bool(getattr(args,name,False)) for name in ("signed_controlled_comparison","controlled_comparison","comparison_run_id")) or getattr(args,"mode","single")=="benchmark"
        self.training_enabled=(self.collection_enabled and getattr(args,"execute_adaptive_training",False) is True and
            bool(self.baseline) and bool(self.seed_selections) and not controlled)
        self._lock=threading.RLock();self._tick_lock=threading.Lock();self._events=deque(maxlen=256)
        self._stop=threading.Event();self._wake=threading.Event();self._closed=False
        self._sessions={};self._consumed=set();self._last_batch=self.clock();self._child=None;self._job=None
        self._awaiting=None;self._delivered=False;self._pending_receipts=deque();self._thread=None
        self._event("continuous_learning_configured",collection_enabled=self.collection_enabled,training_enabled=self.training_enabled,
            learning_source_policy=self.source_policy,collection_scope=self.collection_scope,
            controlled_comparison_no_automatic_training_or_adoption=controlled,default_only_collects_samples=not self.training_enabled)
        if start_supervisor and self.training_enabled:
            self._thread=threading.Thread(target=self._supervise,name="ContinuousLearningSupervisor",daemon=True);self._thread.start()

    def _event(self,kind,**values):
        with self._lock:self._events.append({"event_type":kind,"timestamp_utc":_stamp(),"this_service_calls_ai":False,**values})

    def observe(self,frame,meta,verification,local_detections=()):
        with self._lock:
            if self._closed or not self.collection_enabled:return
        if self.source_policy=="user_only" and (not isinstance(verification,dict) or
                verification.get("backend")!="local" or verification.get("real_cloud_enabled")is not False or
                verification.get("is_mock")is not False):
            self._event("continuous_learning_source_rejected",reason="user_only_requires_real_local_backend",
                learning_source_policy=self.source_policy,collection_scope=self.collection_scope)
            # Invalidate any old current-object RAM evidence, even if an
            # injected collector implements its own policy incorrectly.
            self.collector.observe(None,meta,verification,())
            return
        try:
            source=_identity(meta)
            if frame is None or hashlib.sha256(frame.tobytes()).hexdigest()!=source[-1]:return
        except (ValueError,TypeError,AttributeError):return
        stamp=source[3]
        with self._lock:
            current=self._sessions.setdefault(source[0],{"session_id":source[0],"timestamp_start_utc":stamp,"timestamp_end_utc":stamp,"observations":0})
            current["timestamp_start_utc"]=min(current["timestamp_start_utc"],stamp)
            current["timestamp_end_utc"]=max(current["timestamp_end_utc"],stamp);current["observations"]+=1
        self.collector.observe(frame,meta,verification,local_detections)
        self._wake.set()

    def record_feedback(self,feedback):
        with self._lock:
            if self._closed:return
        self.collector.record_feedback(feedback);self._wake.set()

    def drain_events(self):
        external=self.collector.drain_events()
        with self._lock:events=list(self._events);self._events.clear()
        return events+list(external or [])

    def _supervise(self):
        while not self._stop.is_set():
            self._wake.wait(.5);self._wake.clear()
            try:self._tick()
            except Exception as error:self._event("continuous_learning_worker_error",error_type=type(error).__name__)

    def _capture_record(self,parent):
        with self._lock:sessions=deepcopy(list(self._sessions.values()))
        if not sessions:return None
        identifier="continuous_"+uuid4().hex
        history=[{"round_id":"observed_"+hashlib.sha256(v["session_id"].encode()).hexdigest()[:16],
            "session_ids":[v["session_id"]],"timestamp_start_utc":v["timestamp_start_utc"],"timestamp_end_utc":v["timestamp_end_utc"]} for v in sessions]
        return {"round_id":identifier,"session_ids":[v["session_id"] for v in sessions],"eligible_capture_session_ids":[v["session_id"] for v in sessions],
            "capture_history":history,"timestamp_start_utc":min(v["timestamp_start_utc"] for v in sessions),
            "timestamp_end_utc":max(v["timestamp_end_utc"] for v in sessions),"review_cutoff_utc":_stamp(),
            "enhanced_sha256":parent["parent_model_sha256"],"continuous_live_capture":True,
            "observed_source_counts":{v["session_id"]:v["observations"] for v in sessions}}

    def _tick(self):
        """Supervisor-only polling, also injectable/deterministic in tests."""
        if not self._tick_lock.acquire(blocking=False):return
        try:
            with self._lock:
                if self._closed:return
                child,job=self._child,self._job
                receipts=list(self._pending_receipts);self._pending_receipts.clear()
            for receipt in receipts:
                destination=self.root/"adoptions";destination.mkdir(parents=True,exist_ok=True)
                _write(destination/(uuid4().hex+".json"),receipt)
            if child is not None:
                code=child.poll()
                if code is None:return
                result_path=job["directory"]/"result.json"
                try:outcome=_read(result_path) if result_path.is_file() else {"status":"FAILED","accepted":False,"reason":"child_exit_without_result"}
                except (OSError,ValueError,TypeError):outcome={"status":"FAILED","accepted":False,"reason":"invalid_or_unreadable_child_result"}
                if not isinstance(outcome,dict):outcome={"status":"FAILED","accepted":False,"reason":"invalid_child_result_contract"}
                with self._lock:
                    self._child=None;self._job=None;self._consumed.update(job["signatures"])
                self._event("continuous_learning_batch_finished",status=outcome.get("status"),accepted=outcome.get("accepted") is True,
                    reason=outcome.get("reason"),exit_code=code,result_path=str(result_path),training_started=outcome.get("training_started",False))
                if code==0 and outcome.get("accepted") is True and outcome.get("training_completed") is True:
                    self._accept_ready(outcome,job)
                return
            with self._lock:
                if not self.training_enabled or self._awaiting is not None or self.clock()-self._last_batch<self.interval:return
            try:
                paths=self.collector.export_manifests()
                if self.source_policy=="user_only" or self.collection_scope is not None:
                    from .camera_adaptive_training_export import _read_admissions
                    _read_admissions(paths,source_policy=self.source_policy,collection_scope=self.collection_scope)
            except (ValueError,KeyError,TypeError,OSError) as error:
                self._event("continuous_learning_source_rejected",reason="training_samples_outside_learning_branch",
                    error_type=type(error).__name__,learning_source_policy=self.source_policy,
                    collection_scope=self.collection_scope)
                return
            signatures={str(path):_file_sha(path) for path in paths}
            with self._lock:new=[(p,h) for p,h in signatures.items() if (p,h) not in self._consumed]
            if len(new)<self.minimum:return
            from .camera_candidate_training import resolve_training_parent
            with self._lock:parent_manifest=self._parent;self._last_batch=self.clock()
            parent=resolve_training_parent(self.baseline,parent_manifest);capture=self._capture_record(parent)
            if capture is None:return
            current_model=getattr(self.args,"model",None)
            if current_model:
                actual=local_path(current_model)
                if not actual.is_file() or _file_sha(actual)!=parent["parent_model_sha256"]:
                    self._event("continuous_learning_parent_mismatch",reason="actual_current_model_does_not_match_training_parent",
                        expected_parent_sha256=parent["parent_model_sha256"],training_started=False)
                    return
            directory=self.root/"jobs"/("job_"+uuid4().hex);directory.mkdir(parents=True,exist_ok=False)
            (directory/".gitignore").write_text("*\n",encoding="utf-8")
            spec={"schema_version":VERSION,"execute_training":True,"baseline_manifest":str(local_path(self.baseline)),
                "learning_source_policy":self.source_policy,"collection_scope":self.collection_scope,
                "parent_candidate_manifest":str(local_path(parent_manifest)) if parent_manifest else None,
                "seed_selections":deepcopy(self.seed_selections),"epochs":self.epochs,"admission_manifests":list(signatures),
                "admission_manifest_sha256":signatures,"batch_root":str(self.root/"batches"),"capture_record":capture,
                "expected_parent_sha256":parent["parent_model_sha256"],"created_at_utc":_stamp(),"api_calls_allowed":False}
            spec_path=directory/"job.json";_write(spec_path,spec)
            with self._lock:
                if self._closed:return
                try:process=self._launcher(spec_path,directory)
                except Exception as error:
                    _write(directory/"service_launch_failed.json",{"status":"FAILED","reason":"child_launch_failed",
                        "error_type":type(error).__name__,"training_started":False,"candidate_adopted":False})
                    self._event("continuous_learning_child_launch_failed",error_type=type(error).__name__,job_path=str(spec_path),training_started=False)
                    return
                self._child=process;self._job={"directory":directory,"spec":spec,"signatures":list(signatures.items())};self._last_batch=self.clock()
            self._event("continuous_learning_batch_started",job_path=str(spec_path),new_samples=len(new),total_samples=len(paths),
                isolated_child=True,worker_started=True,training_requested=True,training_started=False,weights_overwritten=False)
        finally:self._tick_lock.release()

    def _accept_ready(self,outcome,job):
        from .camera_candidate_training import resolve_training_parent
        manifest_path=outcome.get("candidate_manifest")
        if not manifest_path:raise ValueError("Accepted outcome omitted actual candidate manifest")
        value=_read(manifest_path);resolved=resolve_training_parent(self.baseline,manifest_path)
        validation=outcome.get("validation") or {}
        if (value.get("simulation") is True or value.get("training_completed") is not True or
                value.get("parent_model_sha256")!=job["spec"]["expected_parent_sha256"] or validation.get("accepted") is not True or
                validation.get("regression_detected") is True):
            raise ValueError("Actual completed validated child candidate required")
        candidate={"candidate_manifest":str(local_path(manifest_path)),"manifest_path":str(local_path(manifest_path)),
            "candidate_model_path":resolved["parent_model_path"],"path":resolved["parent_model_path"],
            "sha256":resolved["parent_model_sha256"],"parent_sha256":value["parent_model_sha256"],
            "parent_candidate_manifest":value.get("parent_candidate_manifest"),"validation":deepcopy(validation),
            "training_completed":True,"baseline_sha256":resolved["baseline_sha256"],"automatic_model_load":False}
        with self._lock:self._awaiting=candidate;self._delivered=False
        self._event("continuous_learning_candidate_ready",**candidate)

    def take_validated_candidate(self):
        with self._lock:
            if self._closed or not self.training_enabled or self._awaiting is None or self._delivered:return None
            self._delivered=True;return deepcopy(self._awaiting)

    def mark_candidate_adopted(self,manifest_path):
        with self._lock:
            if (self._closed or self._awaiting is None or not self._delivered or
                    str(local_path(manifest_path))!=self._awaiting["candidate_manifest"]):return False
            value=self._awaiting;self._parent=value["candidate_manifest"];self._awaiting=None;self._delivered=False
            self._pending_receipts.append({"schema_version":VERSION,"event_type":"caller_confirmed_candidate_adopted",
                "timestamp_utc":_stamp(),**deepcopy(value)})
        self._event("continuous_learning_candidate_adopted",candidate_manifest=self._parent);self._wake.set();return True

    def reject_candidate(self,reason="caller_model_load_failed"):
        with self._lock:
            if self._awaiting is None:return False
            value=self._awaiting;self._awaiting=None;self._delivered=False
        self._event("continuous_learning_candidate_not_adopted",candidate_manifest=value["candidate_manifest"],reason=str(reason)[:160]);return True

    def close(self):
        with self._lock:
            if self._closed:return {"closed":True,"already_closed":True}
            self._closed=True;self._stop.set();self._wake.set();child,job=self._child,self._job
        cancelled=False
        if child is not None and child.poll() is None:
            cancelled=True;child.terminate()
            try:child.wait(timeout=2.)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=2.)
            _write(job["directory"]/"service_cancelled.json",{"schema_version":VERSION,"cancelled_at_utc":_stamp(),
                "reason":"owning_live_service_closed","candidate_adopted":False,"training_completion_not_assumed":True})
        if self._thread is not None and self._thread is not threading.current_thread():self._thread.join(timeout=2.)
        with self._lock:receipts=list(self._pending_receipts);self._pending_receipts.clear()
        for receipt in receipts:
            destination=self.root/"adoptions";destination.mkdir(parents=True,exist_ok=True)
            _write(destination/(uuid4().hex+".json"),receipt)
        collector_state=self.collector.close()
        self._event("continuous_learning_closed",owned_child_cancelled=cancelled)
        return {"closed":True,"owned_child_cancelled":cancelled,"collector":collector_state,
            "supervisor_alive":bool(self._thread and self._thread.is_alive())}


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--worker",required=True)
    raise SystemExit(run_worker(parser.parse_args().worker))
