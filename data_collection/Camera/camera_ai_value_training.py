"""Explicit round-boundary B/C training from the frozen A/B/C study protocol.

Default preparation never trains. This module never captures images, calls a
visual provider, starts voice, or reads API credentials. Actual execution uses
the existing offline trainer and validation; only accepted branch candidates
are registered. Final-test sources are excluded before any dataset export.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_ai_value_experiment import ABCStudyRecorder,load_plan,read_records
from .camera_continuous_learning import _seed_configuration,_validate_learning_lineage
from .camera_learning_admission import AdmissionStore,validate_learning_source
from .camera_live_learning import LiveLearningCollector
from .camera_adaptive_training_export import _read_admissions
from .camera_candidate_training import _offline_runtime,resolve_training_parent
from .camera_closed_loop_benchmark import _default_validation
from .camera_learning_batch import RoundBatchTrainer
from .camera_reviewed_training_export import _load_selected
from .evaluate_live_pipeline import _identity


def _stamp():return datetime.now(timezone.utc).isoformat()


def _source_identities(value):
    """Every referenced original must have been observed in this development run."""
    if isinstance(value,dict):
        if all(key in value for key in("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")):
            yield _identity(value)
        for child in value.values():yield from _source_identities(child)
    elif isinstance(value,list):
        for child in value:yield from _source_identities(child)


def _development_sources(rows):
    final=[row for row in rows if row["kind"]=="frame"and row["data_role"]=="final_test"]
    final_pixels={row["source_identity"]["source_frame_sha256"]for row in final}
    final_sessions={row["source_identity"]["session_id"]for row in final}
    final_groups={row["capture_group"]for row in final}
    development=[row for row in rows if row["kind"]=="frame"and row["phase"]=="runtime"and row["data_role"]=="development"]
    for row in development:
        source=row["source_identity"]
        if source["source_frame_sha256"]in final_pixels or source["session_id"]in final_sessions or row["capture_group"]in final_groups:
            raise ValueError("Development and final-test frames cannot share pixels, a source session or capture group")
    return development,final_pixels,final_sessions


def _capture_record(plan,arm,development,parent):
    by_session={}
    for row in development:
        source=row["source_identity"];by_session.setdefault(source["session_id"],[]).append(source["timestamp_utc"])
    history=[{"round_id":"study_session_"+hashlib.sha256(session.encode()).hexdigest()[:16],"session_ids":[session],
        "timestamp_start_utc":min(stamps),"timestamp_end_utc":max(stamps)}for session,stamps in sorted(by_session.items())]
    return {"round_id":"study_"+arm+"_"+uuid4().hex,"session_ids":sorted(by_session),"eligible_capture_session_ids":sorted(by_session),
        "capture_history":history,"continuous_live_capture":True,"review_cutoff_utc":_stamp(),
        "timestamp_start_utc":min(item["timestamp_start_utc"]for item in history),
        "timestamp_end_utc":max(item["timestamp_end_utc"]for item in history),"enhanced_sha256":parent["parent_model_sha256"],
        "study_id":plan["study_id"],"study_plan_sha256":plan["plan_sha256"],"study_arm":arm,"data_role":"development"}


def train_study_branch(plan_path,arm,seed_selections,execute=False,*,epochs=3,min_new_frames=1):
    """Prepare, or explicitly train+validate, one private branch between live runs.

    `seed_selections` uses the existing reviewed train/val/test selection JSON.
    Local User-only B cannot consume C labels or checkpoints. C may use its own
    AI pseudo-labels and accepted User classes; no new cloud authorization is
    needed to train already-consented local samples, and no API is called here.
    """
    plan=load_plan(plan_path)
    if arm not in("B","C"):raise ValueError("Frozen A cannot learn or change weights")
    if type(execute)is not bool:raise ValueError("Training execution must be explicit")
    if type(epochs)is not int or not 1<=epochs<=1000 or type(min_new_frames)is not int or not 1<=min_new_frames<=10000:
        raise ValueError("Bounded explicit epochs and source-frame threshold are required")
    if plan["simulation"]:raise ValueError("Simulated study records cannot be used for real training")
    rows=read_records(plan_path);development,final_pixels,final_sessions=_development_sources(rows)
    automatic_feedback_only=plan.get("automatic_feedback_only")is True
    if automatic_feedback_only and any(row.get("note_type")=="user_manual_box_review_admitted"for row in rows):
        raise ValueError("Automatic-feedback-only study cannot consume in-study manual admissions")
    round_number=max((row["round_number"]for row in development),default=1)
    with ABCStudyRecorder(plan_path)as recorder:
        context=recorder.context(arm);branch_root=(local_path(plan_path).parent/"arms"/arm).resolve()
        collection_root=local_path(context["training_root"]).resolve()
        training_root=collection_root/"study_batches"
        if not training_root.is_relative_to(branch_root):raise ValueError("Training root escaped this study arm")
        policy="user_only"if arm=="B"else"ai_and_user"
        store=AdmissionStore(collection_root/"admissions",source_policy=policy,allow_training_images=True)
        collector=LiveLearningCollector(collection_root/"admissions",source_policy=policy,
            allow_training_images=True,store=store)
        try:
            paths=collector.export_manifests();manual=store.list_reviewed_frames()
        finally:collector.close()
        if automatic_feedback_only and manual:
            raise ValueError("Automatic-feedback-only study cannot consume manual reviewed frames")
        admissions,_=_read_admissions(paths,source_policy=policy,collection_scope=store.collection_scope)
        allowed={_identity(row["source_identity"])for row in development}
        exposed=set()
        for record,_,_ in admissions:
            if record.get("learning_source_policy")!=policy or record.get("collection_scope")!=store.collection_scope:
                raise ValueError("Study labels must have explicit provenance for this exact branch")
            validate_learning_source(record,source_policy=policy,collection_scope=store.collection_scope)
            if not set(_source_identities(record)).issubset(allowed):raise ValueError("Adaptive label references a non-development study source")
            exposed.update(identity[-1]for identity in _source_identities(record))
        for record in manual:
            if _identity(record["source_identity"])not in allowed:raise ValueError("Manual label is not a recorded development source")
            exposed.add(record["source_identity"]["source_frame_sha256"])
        seeds,aliases=_seed_configuration(seed_selections)
        if not isinstance(seeds,list)or not seeds:raise ValueError("Explicit reviewed seed replay selections are required")
        evaluation_pixels=set();evaluation_sessions=set();evaluation_groups=set()
        for selection in seeds:
            if automatic_feedback_only and selection.get("split")=="train":
                raise ValueError("Automatic-feedback-only study forbids manual train seed selections; historical val/test are evaluation only")
            prepared,_=_load_selected(selection,aliases or {})
            for item in prepared:
                source=item["source"]
                if source["source_frame_sha256"]in final_pixels or source["session_id"]in final_sessions:
                    raise ValueError("Study final-test data cannot enter seed training or candidate validation")
                exposed.add(source["source_frame_sha256"])
                if selection['split']in('val','test'):
                    evaluation_pixels.add(source['source_frame_sha256']);evaluation_sessions.add(source['session_id'])
                    evaluation_groups.add(item['group_id'])
        if automatic_feedback_only:
            for record,_,_ in admissions:
                if(any(identity[0]in evaluation_sessions or identity[-1]in evaluation_pixels for identity in _source_identities(record))or
                        record.get('scene_id')in evaluation_groups):
                    raise ValueError("Adaptive origin/current source/session/group overlaps locked historical evaluation")
        parent_path=next((row["candidate_manifest"]for row in reversed(rows)if row["kind"]=="model_adopted"and row["arm"]==arm),None)
        if parent_path and not local_path(parent_path).resolve().is_relative_to(branch_root):raise ValueError("Parent checkpoint belongs to another study branch")
        parent=resolve_training_parent(plan["baseline_manifest"],parent_path)
        if parent["parent_model_sha256"]!=context["current_model_sha256"]:raise ValueError("Training parent must be the currently registered model")
        _validate_learning_lineage(parent_path,training_root,policy,store.collection_scope)
        state_path=training_root/"batch_state.json"
        if state_path.exists():
            state=json.loads(state_path.read_bytes())
            if automatic_feedback_only and state.get("training_frames"):
                raise ValueError("Automatic-feedback-only study cannot replay prior manual training frames")
            for entry in (state.get("training_frames")or {}).values():
                selected=entry["selection"]
                if not local_path(selected["review_directory"]).resolve().is_relative_to(store.root/"manual_reviews"):
                    raise ValueError("Accumulated manual labels belong to another branch")
                prepared,_=_load_selected(selected,aliases or {})
                if any(_identity(item["source"])not in allowed for item in prepared):raise ValueError("Old human replay source was not observed in development")
        if not development:
            result={"status":"SKIPPED","reason":"no_recorded_development_sources","accepted":False,"training_started":False,"training_completed":False}
        elif not admissions and not manual:
            result={"status":"SKIPPED","reason":"no_qualified_new_training_samples","accepted":False,"training_started":False,"training_completed":False}
        else:
            trainer=RoundBatchTrainer(seeds,plan["baseline_manifest"],training_root,epochs=epochs,
                min_new_frames=min_new_frames,class_aliases=aliases,
                **({"adaptive_only_training":True}if automatic_feedback_only else{}))
            capture=_capture_record(plan,arm,development,parent)
            # Model loading/training is permitted only in the explicitly chosen
            # offline branch. No cloud keys or image provider are accessed.
            if execute:
                offline=training_root/("offline_"+uuid4().hex);offline.mkdir(parents=True,exist_ok=False)
                with _offline_runtime(offline):
                    result=trainer.run_boundary(capture,[item["selection"]for item in manual],previous_candidate_manifest=parent_path,
                        adaptive_samples=paths,execute=True,validation_callback=_default_validation(parent_path,offline/"validation"))
            else:
                result=trainer.run_boundary(capture,[item["selection"]for item in manual],previous_candidate_manifest=parent_path,
                    adaptive_samples=paths,execute=False)
        dataset_directory=result.get("dataset_directory");prepared_training_pixels=set()
        if dataset_directory:
            dataset_path=local_path(dataset_directory).resolve()
            if not dataset_path.is_relative_to(branch_root):raise ValueError("Training dataset escaped this study branch")
            exported=json.loads((dataset_path/"manifest.json").read_bytes())
            exposed.update(sample["source_frame_sha256"]for sample in exported["samples"])
            prepared_training_pixels.update(sample['source_frame_sha256']for sample in exported['samples']if sample['split']=='train')
            evaluation_pixels.update(sample['source_frame_sha256']for sample in exported['samples']if sample['split']in('val','test'))
        registered=False
        if (execute and result.get("accepted")is True and result.get("training_completed")is True and
                (result.get("validation")or {}).get("accepted")is True and (result.get("validation")or {}).get("regression_detected")is not True):
            candidate=result.get("candidate_manifest")
            if not candidate or not local_path(candidate).resolve().is_relative_to(branch_root):raise ValueError("Candidate output escaped its study branch")
            recorder.register_candidate(arm,candidate,result["validation"]);registered=True
        summary={**deepcopy(result),"study_id":plan["study_id"],"study_arm":arm,"execute_requested":execute,
            "learning_source_policy":policy,"collection_scope":store.collection_scope,"candidate_registered":registered,
            "automatic_feedback_only":automatic_feedback_only,
            "api_calls":0,"new_api_calls":0,"camera_opened":False,"baseline_weights_modified":False,
            "training_source_sha256":sorted(exposed),
            "training_root":str(training_root),"requires_runtime_restart_to_load_registered_model":registered}
        source_provenance={}
        if automatic_feedback_only:
            source_provenance={"source_provenance_policy":"actual_prepared_evaluation_exposure_v1",
                "training_source_sha256":sorted(prepared_training_pixels)if result.get('training_started')is True else[],
                "prepared_training_source_sha256":sorted(prepared_training_pixels),
                "evaluation_source_sha256":sorted(evaluation_pixels),"exposed_source_sha256":sorted(exposed)}
            summary.update(source_provenance)
        recorder.record_event(arm,"training_result",phase="runtime",round_number=round_number,
            status=summary["status"],reason=summary.get("reason"),accepted=summary.get("accepted",False),
            training_started=summary.get("training_started",False),training_completed=summary.get("training_completed",False),
            execute_requested=execute,candidate_registered=registered,candidate_manifest=summary.get("candidate_manifest"),
            learning_source_policy=policy,collection_scope=store.collection_scope,api_calls=0,
            automatic_feedback_only=automatic_feedback_only,
            **({"training_source_sha256":summary["training_source_sha256"]}if not automatic_feedback_only else source_provenance),
            audit_path=summary.get("audit_path"))
        return summary
