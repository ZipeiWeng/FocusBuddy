"""Fail-closed, plan-bound total charging reservations for an approved study C.

No provider, credential or network access is performed here. A durable audit
marker, independent guard and SQLite metadata must agree. Reservation success
is returned only after both guard and transaction are durable. An interrupted
write can require manual reconciliation; it never silently resets allowance.
"""
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_ai_value_experiment import CLOUD_BUDGET_AMENDMENT, load_plan, read_records,_validate_cloud_authorization,_open_append
from .camera_closed_loop_benchmark import AbsoluteExperimentBudgetLedger


VERSION="camera_ai_value_budget_v1"
INITIALIZED="study_budget_initialized_v1"
RESERVED="study_budget_reservation_v1"
FAILURE="study_budget_integrity_failure_v1"


def _encode(value):return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")
def _sha(value):return hashlib.sha256(_encode(value)).hexdigest()
def _finite(value):return type(value)in(int,float)and math.isfinite(value)
def _resolved(path):return str(local_path(path).resolve())

def _invalid(reason,message):
    error=ValueError(message);error.budget_reason=reason;return error


def _approved(recorder):
    # This check intentionally precedes ANY inspection of runtime/provider.
    plan=load_plan(recorder.plan_path)
    if (plan["simulation"]or recorder.cloud_allowed is not True or
            plan["plan_sha256"]!=recorder.plan["plan_sha256"]or not getattr(recorder,"_approval",None)):
        raise PermissionError("A real study C needs explicit plan-specific upload and charging approval")
    proposal=plan["cloud_proposal"]
    _validate_cloud_authorization(plan,recorder._approval)
    return plan


def study_budget_path(plan):
    return local_path(plan["directory"])/"arms"/"C"/"runtime"/"budget_openai.sqlite3"


def _audit(recorder,**metadata):
    recorder.record_event("C","note",**metadata)
    # The recorder closes each append; flush the OS buffer before returning
    # permission for a charge. No image or private audio is included.
    with _open_append(local_path(recorder.plan_path).parent/"observations.jsonl") as stream:
        stream.flush();os.fsync(stream.fileno())


class StudyBudgetLedger(AbsoluteExperimentBudgetLedger):
    """One persistent allowance across all rounds and wall-clock changes.

    Integrity guards detect accidental loss/rollback, not a hostile party able
    to rewrite the database, guard AND study audit together. Estimated amounts
    and reservations do not constitute a reconciled provider billing statement.
    """
    def __init__(self,config,recorder):
        plan=_approved(recorder);self.recorder=recorder;self.plan=plan;self._failed=None;self._closed=False
        self._failure_detail=None;self._verification_stage=None
        self.path=local_path(config.budget_path or "").resolve();expected=study_budget_path(plan).resolve()
        if self.path!=expected:raise ValueError("Study C must use its unique fixed plan budget path")
        self.guard_path=self.path.with_name(self.path.name+".guard.json")
        self._base_caps={"max_calls":plan["cloud_proposal"]["max_calls"],"max_usd":plan["cloud_proposal"]["max_usd"]}
        self._caps=recorder.cloud_budget_caps()
        amendment=deepcopy(recorder._cloud_budget_amendment)
        self.amendment_sha256=_sha(amendment) if amendment is not None else None
        self._check_config(config)
        history=read_records(recorder.plan_path)
        markers=[r for r in history if r.get("kind")=="event"and r.get("arm")=="C"and r.get("note_type")==INITIALIZED]
        observed={r["request_id"]for r in history if r.get("kind")=="event"and r.get("arm")=="C"and
            (r.get("event_type")in("api_request","api_result")or r.get("note_type")==RESERVED)}
        db_exists=self.path.is_file();guard_exists=self.guard_path.is_file()
        if amendment is not None and not (db_exists and guard_exists and markers):
            raise ValueError("A budget amendment requires the intact existing study ledger and guard")
        if db_exists!=guard_exists and(guard_exists or markers or observed):
            raise ValueError("Study budget database/guard missing; explicit reconciliation required")
        if not db_exists and not guard_exists and(markers or observed):
            raise ValueError("A previously initialized study budget cannot be silently recreated")
        initializing=not guard_exists
        if initializing and db_exists:
            # An ordinary lazy ledger may have created its empty schema before
            # installation. Never adopt a nonempty or foreign budget file.
            connection=sqlite3.connect(str(self.path),timeout=0.)
            try:
                tables={r[0]for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if tables-{"requests"}or("requests"in tables and connection.execute("SELECT COUNT(*) FROM requests").fetchone()[0]):
                    raise ValueError("A used ledger without its guard cannot be adopted or reset")
            finally:connection.close()
        if initializing:
            ledger_id=uuid4().hex
            self.binding={"schema_version":VERSION,"plan_sha256":plan["plan_sha256"],"study_id":plan["study_id"],
                "budget_path":str(self.path),"arm":"C","ledger_id":ledger_id,**self._base_caps}
            # Written before DB creation. Losing both DB and guard can still be
            # detected after an interruption, even before an API event is logged.
            _audit(recorder,note_type=INITIALIZED,budget_binding=deepcopy(self.binding),
                new_api_calls=0,manual_reconciliation_if_artifacts_missing=True)
        else:
            guard=self._read_guard();self.binding=guard["binding"]
            required={"schema_version":VERSION,"plan_sha256":plan["plan_sha256"],"study_id":plan["study_id"],
                "budget_path":str(self.path),"arm":"C",**self._base_caps}
            if any(self.binding.get(k)!=v for k,v in required.items())or not self.binding.get("ledger_id"):
                raise ValueError("Study budget guard belongs to another plan/path/cap configuration")
            if not markers or any(r.get("budget_binding")!=self.binding for r in markers):
                raise ValueError("Study budget initialization audit is missing or differs")
        super().__init__(config,is_mock=False)
        self._file_identity=self._identity()
        try:
            self.db.execute("PRAGMA synchronous=FULL")
            if initializing:
                self.db.execute("CREATE TABLE study_budget_meta (binding TEXT NOT NULL)")
                self.db.execute("INSERT INTO study_budget_meta VALUES (?)",(_encode(self.binding).decode("utf-8"),))
                self.db.execute("CREATE TABLE study_budget_reservations (request_id TEXT PRIMARY KEY, initial_reserved_usd REAL NOT NULL)")
                self.db.commit();self._write_guard(self._state())
            self._verify()
            ids={row[0]for row in self.db.execute("SELECT request_id FROM requests")}
            if not observed.issubset(ids):raise ValueError("Recorded study API requests are missing from the budget database")
            if amendment is not None:
                self._audit_amendment(history, amendment)
        except Exception:
            self.db.close();self._closed=True;raise

    def _audit_amendment(self, history, amendment):
        round_number = amendment["round_number"]
        receipt = {"budget_binding":self.binding,"base_caps":self._base_caps,"effective_caps":self._caps,
                   "amendment":amendment,"amendment_sha256":self.amendment_sha256}
        existing = [row for row in history if row.get("kind") == "event" and row.get("arm") == "C" and
                    row.get("note_type") == CLOUD_BUDGET_AMENDMENT and row.get("round_number") == round_number]
        if any(any(row.get(key) != value for key,value in receipt.items()) for row in existing):
            raise ValueError("A different budget amendment is already bound to this round")
        if not existing:
            _audit(self.recorder,note_type=CLOUD_BUDGET_AMENDMENT,round_number=round_number,
                   **receipt,new_api_calls=0,ledger_rows_reset=False)

    def _check_config(self,config):
        if (config.hourly_call_limit!=self._caps["max_calls"]or config.daily_call_limit!=self._caps["max_calls"]or
                config.hourly_cost_limit_usd!=self._caps["max_usd"]or config.daily_cost_limit_usd!=self._caps["max_usd"]or
                not _finite(config.max_request_cost_usd)or not 0<config.max_request_cost_usd<=self._caps["max_usd"]):
            raise _invalid('approved_configuration_mismatch',"Runtime charging limits must exactly match the approved study totals")

    def _identity(self):
        value=self.path.stat();return value.st_dev,value.st_ino

    def _read_guard(self):
        # Cost-only studies have no arbitrary request-count cutoff. Their
        # complete row guard can legitimately exceed the old 1 MiB envelope;
        # bound it against the actual durable DB instead of a number of calls.
        # JSON escaping can expand SQLite text, so allow a conservative factor.
        limit=1024*1024 if self._caps["max_calls"]is not None else max(1024*1024,self.path.stat().st_size*8)
        if self.guard_path.stat().st_size>limit:raise _invalid('guard_size_exceeded',"Oversized study budget guard")
        value=json.loads(self.guard_path.read_text(encoding="utf-8"))
        if value.get("guard_sha256")!=_sha({k:v for k,v in value.items()if k!="guard_sha256"}):raise _invalid('guard_digest_mismatch',"Study budget guard changed")
        return value

    def _state(self):
        rows=self.db.execute("SELECT r.request_id,r.stamp,r.cost,r.actual_known,r.status,s.initial_reserved_usd FROM requests r LEFT JOIN study_budget_reservations s ON s.request_id=r.request_id ORDER BY r.request_id").fetchall()
        if any(row[5]is None or not _finite(row[2])or row[2]<0 for row in rows):raise _invalid('reservation_provenance_missing',"Budget reservation provenance missing")
        if self.db.execute("SELECT COUNT(*) FROM study_budget_reservations").fetchone()[0]!=len(rows):raise _invalid('reservation_row_count_mismatch',"Budget request rows removed")
        return {"rows":[list(row)for row in rows],"high_water_request_count":len(rows),
            "high_water_reserved_usd":round(sum(row[5]for row in rows),8)}

    def _write_guard(self,state):
        value={"binding":self.binding,"state":state};value["guard_sha256"]=_sha(value)
        temporary=self.guard_path.with_name(self.guard_path.name+".tmp_"+uuid4().hex)
        try:
            with temporary.open("xb")as stream:
                stream.write(_encode(value)+b"\n");stream.flush();os.fsync(stream.fileno())
            os.replace(temporary,self.guard_path)
        finally:temporary.unlink(missing_ok=True)

    def _verify(self):
        self._verification_stage='availability'
        if self._failed or self._closed:raise _invalid('previous_failure_latched'if self._failed else'ledger_closed',"Study budget unavailable")
        self._verification_stage='approved_configuration'
        self._check_config(self.config)
        self._verification_stage='database_file_identity'
        if self._identity()!=self._file_identity:raise _invalid('database_file_identity_changed',"Study budget database replaced")
        self._verification_stage='guard_read_and_digest'
        guard=self._read_guard()
        self._verification_stage='sqlite_metadata_read'
        metadata=self.db.execute("SELECT binding FROM study_budget_meta").fetchall()
        if len(metadata)!=1 or json.loads(metadata[0][0])!=self.binding:
            raise _invalid('sqlite_binding_mismatch',"Study budget metadata differs")
        if guard.get('binding')!=self.binding:raise _invalid('guard_binding_mismatch',"Study budget guard binding differs")
        self._verification_stage='guard_and_durable_rows_comparison'
        if guard.get('state')!=self._state():raise _invalid('guard_durable_state_mismatch',"Study budget guard and high-water rows do not agree")
        self._verification_stage=None

    def _latch_failure(self,error,operation,stage):
        # Never replace the original cause with the ValueError wrapper from a
        # later verification. No exception text, file content or credential is
        # persisted; reasons below are a fixed diagnostic vocabulary.
        if self._failure_detail is not None:return
        reasons={'approved_configuration_mismatch','guard_size_exceeded','guard_digest_mismatch',
            'reservation_provenance_missing','reservation_row_count_mismatch','database_file_identity_changed',
            'sqlite_binding_mismatch','guard_binding_mismatch','guard_durable_state_mismatch',
            'unreserved_settlement','conflicting_final_cost','ledger_closed','previous_failure_latched'}
        reason=getattr(error,'budget_reason',None)
        if reason not in reasons:
            reason=('sqlite_busy_or_locked'if isinstance(error,sqlite3.Error)and(getattr(error,'sqlite_errorcode',0)&255)in(sqlite3.SQLITE_BUSY,sqlite3.SQLITE_LOCKED)else
                'sqlite_error'if isinstance(error,sqlite3.Error)else'permission_denied'if isinstance(error,PermissionError)else
                'required_file_missing'if isinstance(error,FileNotFoundError)else'filesystem_error'if isinstance(error,OSError)else
                'invalid_guard_json'if isinstance(error,json.JSONDecodeError)else'unclassified_budget_error')
        self._failed=type(error).__name__
        self._failure_detail={'failure_operation':operation,'failure_stage':stage,
            'failure_verification_stage':self._verification_stage if stage=='verify'else None,
            'failure_exception_type':self._failed,'failure_reason_code':reason,
            'automatic_retry_permitted':False,'ledger_reset':False}
        for attribute in('errno','winerror','sqlite_errorcode'):
            value=getattr(error,attribute,None)
            if type(value)is int:self._failure_detail['failure_'+attribute]=value
        try:self.recorder.record_event('C','note',note_type=FAILURE,**self._failure_detail,new_api_calls=0)
        except Exception:pass # Failure diagnostics cannot authorize or hide a charge.

    def _rollback(self):
        try:self.db.rollback()
        except Exception:pass

    def reserve(self,request_id,now,reservation=None):
        amount=self.config.max_request_cost_usd if reservation is None else reservation
        if (not isinstance(request_id,str)or not request_id or len(request_id)>200 or not _finite(now)or
                not _finite(amount)or not 0<amount<=self.config.max_request_cost_usd):return False,"invalid_study_reservation"
        with self._lock:
            stage='begin_transaction'
            try:
                self.db.execute("BEGIN IMMEDIATE");stage='verify';self._verify();stage='totals';total=self._totals(now)
                if self.db.execute("SELECT 1 FROM requests WHERE request_id=?",(request_id,)).fetchone():
                    self.db.rollback();return False,"duplicate_study_request"
                if self._caps["max_calls"]is not None and total["day_calls"]>=self._caps["max_calls"]:
                    self.db.rollback();return False,"study_total_call_limit"
                if total["day_cost_usd"]+amount>self._caps["max_usd"]+1e-10:
                    self.db.rollback();return False,"study_total_cost_limit"
                stage='insert_reservation'
                self.db.execute("INSERT INTO requests VALUES (?,?,?,0,'reserved')",(request_id,now,amount))
                self.db.execute("INSERT INTO study_budget_reservations VALUES (?,?)",(request_id,amount))
                # Guard first, commit second, and only then return permission.
                # A partial write fails closed instead of replaying the charge.
                stage='durable_reservation_audit'
                _audit(self.recorder,note_type=RESERVED,request_id=request_id,
                    budget_binding=deepcopy(self.binding),reserved_usd=amount,network_request_not_yet_permitted=True,new_api_calls=0,
                    **({"amendment_sha256":self.amendment_sha256,"effective_caps":deepcopy(self._caps)}
                       if self.amendment_sha256 else {}))
                stage='write_guard';self._write_guard(self._state());stage='commit';self.db.commit();return True,"reserved"
            except Exception as error:
                self._rollback();self._latch_failure(error,'reserve',stage);return False,"study_budget_integrity_unavailable"

    def settle(self,request_id,result):
        actual=result.get("estimated_cost_usd");known=_finite(actual)and actual>=0
        with self._lock:
            stage='begin_transaction'
            try:
                self.db.execute("BEGIN IMMEDIATE");stage='verify';self._verify();stage='read_reservation'
                row=self.db.execute("SELECT cost,actual_known FROM requests WHERE request_id=?",(request_id,)).fetchone()
                if row is None:raise _invalid('unreserved_settlement',"Cannot settle an unreserved study request")
                if known and row[1]and abs(row[0]-actual)>1e-10:raise _invalid('conflicting_final_cost',"Conflicting final cost needs explicit reconciliation")
                stage='update_settlement'
                if known:self.db.execute("UPDATE requests SET cost=?,actual_known=1,status=? WHERE request_id=?",(actual,str(result.get("status","error")),request_id))
                else:self.db.execute("UPDATE requests SET status=? WHERE request_id=?",(str(result.get("status","error")),request_id))
                stage='write_guard';self._write_guard(self._state());stage='commit';self.db.commit();return True
            except Exception as error:
                self._rollback();self._latch_failure(error,'settle',stage);return False

    def snapshot(self,now):
        with self._lock:
            try:
                self._verify()
                return {**super().snapshot(now),"study_plan_sha256":self.plan["plan_sha256"],"study_total_caps":deepcopy(self._caps),
                    "study_base_caps":deepcopy(self._base_caps),"amendment_sha256":self.amendment_sha256,
                    "guard_high_water_request_count":self._state()["high_water_request_count"],"integrity_guard":"verified",
                    "provider_billing_reconciled":False}
            except Exception as error:
                self._latch_failure(error,'snapshot','verify')
                return {"status":"unavailable","reason":"study_budget_integrity_unavailable","error_code":self._failed,
                    **deepcopy(self._failure_detail),
                    "costs_include_unknown_usage_reservations":True,"is_mock":False,"integrity_guard":"failed_closed"}

    def close(self):
        with self._lock:
            if not self._closed:self._closed=True;self.db.close()


class _BlockedBudget:
    def reserve(self,*args,**kwargs):return False,"study_budget_installation_failed_closed"
    def settle(self,*args,**kwargs):return False
    def snapshot(self,*args,**kwargs):return {"status":"unavailable","reason":"study_budget_installation_failed_closed","is_mock":False}
    def close(self):pass


def install_study_budget(runtime,recorder):
    """Install before C.process(); never creates a provider or reads a key."""
    _approved(recorder)
    engine=getattr(runtime,"engine",None);args=getattr(runtime,"args",None)
    if (engine is None or not hasattr(engine,"config")or getattr(args,"ai_verification",None)!="openai"or
            getattr(args,"allow_cloud_vision",None)is not True or getattr(getattr(engine,"provider",None),"is_mock",None)is not False):
        raise PermissionError("Only the explicitly approved real OpenAI C runtime may install this ledger")
    if getattr(engine,"_futures",None):raise ValueError("Install the study guard before submitting any paid request")
    previous=getattr(engine,"_ledger",None);engine._ledger=_BlockedBudget()
    if previous is not None:previous.close()
    ledger=StudyBudgetLedger(engine.config,recorder);engine._ledger=ledger
    return ledger
