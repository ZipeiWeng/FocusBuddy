"""Frame-by-frame local versus actual operational output evaluation.

No API/camera/images/training. Late source-frame AI annotations are never used
to rewrite earlier effective predictions. Missing legacy operational evidence is
reported, not guessed from events or counted as an empty/correct prediction.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class


VERSION = "live_pipeline_evaluation_v1"
OPERATIONAL_CONTRACT = "local_then_ai_current_frame_v1"
IDENTITY = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
EVIDENCE_FIELDS = ("schema_version", "session_id", "frame_id", "sample_id", "timestamp_utc", "event_type", "status", "evidence_json")
MAX_EVIDENCE_CSV_FIELD_BYTES = 16 * 1024 * 1024


@contextmanager
def _evidence_csv_field_limit():
    """Structured real-frame observations can exceed csv's 128 KiB default."""
    previous = csv.field_size_limit()
    csv.field_size_limit(MAX_EVIDENCE_CSV_FIELD_BYTES)
    try:
        yield
    finally:
        csv.field_size_limit(previous)


def _read_json(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON number: " + value)
    return json.loads(local_path(path).read_text(encoding="utf-8"), parse_constant=invalid)


def _json_object(text):
    def invalid(value):
        raise ValueError("Nonfinite JSON number: " + value)
    value = json.loads(text, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError("evidence_json must contain an object")
    return value


def _timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Timezone-aware timestamp_utc required")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("Invalid timestamp_utc") from None
    if stamp.tzinfo is None:
        raise ValueError("Timestamp timezone is required")
    return stamp.astimezone(timezone.utc).isoformat()


def _identity(value, *, legacy=False):
    for key in ("session_id", "sample_id"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError("Complete source identity required: " + key)
    if type(value.get("frame_id")) is not int or value["frame_id"] < 0:
        raise ValueError("frame_id must be a nonnegative integer")
    digest = value.get("source_frame_sha256")
    if not legacy or digest is not None:
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Exact source_frame_sha256 required")
    return value["session_id"], value["frame_id"], value["sample_id"], _timestamp(value.get("timestamp_utc")), digest


def _bbox(value, *, nullable=False):
    if nullable and value is None:
        return None
    if (not isinstance(value, (list,tuple)) or len(value) != 4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in value) or
            not 0 <= value[0] < value[2] or not 0 <= value[1] < value[3]):
        raise ValueError("A finite source-pixel xyxy box is required")
    return list(value)


def _iou(a, b):
    intersection=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection
    return intersection/union if union else 0.


def _source(name):
    name=str(name or "unspecified").casefold()
    if "cache" in name:
        return "cache"
    if name in ("ai", "ai_result", "openai"):
        return "ai"
    if name in ("user", "human", "user_confirmed"):
        return "user"
    if name in ("local", "local_fallback", "full_frame", "left_hand_roi", "right_hand_roi"):
        return "local"
    return "other"


def _predictions(items):
    if not isinstance(items, list):
        raise ValueError("Both prediction policies must be lists, including genuine empty lists")
    output=[]
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Predictions must be objects")
        name=item.get("class_name", item.get("object_class"))
        name=canonical_class(name)
        # accepted=True/provisional=True is a real operational local fallback,
        # even while verification_state says pending/uncertain. Do not erase it.
        accepted=item.get("accepted") is not False and name not in (None,"uncertain","no_object")
        box=_bbox(item.get("bbox_xyxy"), nullable=not accepted)
        output.append({**deepcopy(item), "canonical_class":name,"bbox_xyxy":box,
            "evaluation_accepted":bool(accepted and box is not None),"evaluation_source":_source(item.get("source"))})
    return output


def _references(value):
    if value is None:
        return {}
    if isinstance(value, dict) and "references" in value:
        value=value["references"]
    items=list(value.values()) if isinstance(value,dict) else value
    if not isinstance(items, list):
        raise ValueError("Human references must be a separate dictionary or list")
    output={}
    for reference in items:
        if not isinstance(reference,dict) or reference.get("source") not in ("human","user"):
            raise ValueError("AI/pseudo labels are not independent human references")
        if reference.get("label_status") not in (None,"HUMAN_VERIFIED","USER_CONFIRMED"):
            raise ValueError("Unverified labels cannot be scored as human ground truth")
        if any(not isinstance(reference.get(k),str) or not reference[k].strip() for k in ("annotation_id","reviewer")):
            raise ValueError("Human references need annotation_id and reviewer")
        if type(reference.get("frame_complete")) is not bool or not isinstance(reference.get("objects"),list):
            raise ValueError("Explicit frame completeness and object list required")
        key=_identity(reference)
        if key in output:
            raise ValueError("Duplicate human reference identity")
        truth=[]; ignored=[]; unlocalized_ignore=False
        for obj in reference["objects"]:
            visibility=obj.get("visibility")
            if visibility not in ("visible","occluded","uncertain","no_object","out_of_frame"):
                raise ValueError("Reference object visibility is required")
            name=canonical_class(obj.get("class_name"))
            box=_bbox(obj.get("bbox_xyxy"),nullable=visibility!="visible")
            if visibility=="visible":
                if name in (None,"uncertain","no_object"):
                    raise ValueError("Visible human objects need a definite class")
                truth.append({"class_name":name,"bbox_xyxy":box})
            elif visibility in ("occluded","uncertain"):
                if box is None:
                    unlocalized_ignore=True
                else:
                    ignored.append(box)
        output[key]={**deepcopy(reference),"truth":truth,"ignored_regions":ignored,
            "complete_for_extra_false_positives":reference["frame_complete"] and not unlocalized_ignore}
    return output


def _matches(predictions, truth, threshold, *, class_aware=True):
    """Maximum cardinality one-to-one matching; deterministic IoU ordering."""
    edges=[]
    for prediction in predictions:
        edges.append(sorted((i for i,target in enumerate(truth) if
            (not class_aware or prediction["canonical_class"]==target["class_name"]) and
            _iou(prediction["bbox_xyxy"],target["bbox_xyxy"])>=threshold),
            key=lambda i:(-_iou(prediction["bbox_xyxy"],truth[i]["bbox_xyxy"]),i)))
    owners={}
    def assign(index, seen):
        for target in edges[index]:
            if target in seen:
                continue
            seen.add(target)
            if target not in owners or assign(owners[target],seen):
                owners[target]=index
                return True
        return False
    for index in range(len(predictions)):
        assign(index,set())
    return [(index,target) for target,index in sorted(owners.items())]


def _score(predictions, reference, threshold):
    known=[p for p in predictions if p["evaluation_accepted"]]
    truth=reference["truth"]
    pairs=_matches(known,truth,threshold)
    used={p for p,_ in pairs}
    used_gt={g for _,g in pairs}
    rest=[p for i,p in enumerate(known) if i not in used]
    remainder=[g for i,g in enumerate(truth) if i not in used_gt]
    ignored=[];evaluable=[]
    for prediction in rest:
        hit_visible=any(_iou(prediction["bbox_xyxy"],g["bbox_xyxy"])>=threshold for g in truth)
        if not hit_visible and any(_iou(prediction["bbox_xyxy"],region)>=threshold for region in reference["ignored_regions"]):
            ignored.append(prediction)
        else:
            evaluable.append(prediction)
    wrong=_matches(evaluable,remainder,threshold,class_aware=False)
    # Extras are only false positives if the human explicitly completed this
    # frame. A known wrong class on a labelled object is an assessable FP even
    # for partial references; unlabelled extra regions remain unassessed.
    fp=len(evaluable) if reference["complete_for_extra_false_positives"] else len(wrong)
    return {"true_positive":len(pairs),"false_positive":fp,"false_negative":len(truth)-len(pairs),
        "visible_ground_truth":len(truth),"known_predictions":len(known),
        "unknown_prediction_records":sum(not p["evaluation_accepted"] for p in predictions),
        "wrong_class_matches":sum(evaluable[p]["canonical_class"]!=remainder[g]["class_name"] for p,g in wrong),
        "predictions_ignored_by_uncertain_regions":len(ignored),
        "unassessed_extra_predictions_partial_frame":0 if reference["complete_for_extra_false_positives"] else len(evaluable)-len(wrong)}


def _conditions(observation, predictions):
    states=set(str(s).casefold() for s in observation.get("pipeline_states",[]) if s is not None)
    states.update(str(p.get("verification_state","")).casefold() for p in predictions)
    for key in ("status","api_state","verification_status"):
        if observation.get(key) is not None:
            states.add(str(observation[key]).casefold())
    stats=observation.get("api_stats") or {}
    pending=any(isinstance(stats.get(k), (int,float)) and stats[k]>0 for k in ("in_flight","queued"))
    flags={"pending":pending or any("pending" in s or s=="queued" for s in states),
        "ai_unknown":bool(states & {"unknown","uncertain","ambiguous"}),
        "api_error":any(s in ("error","unavailable","request_timeout") or s.endswith("_error") for s in states),
        "budget_blocked":any("budget" in s for s in states),
        "cache_reuse":any(p["evaluation_source"]=="cache" for p in predictions),
        "local_fallback":any(p["evaluation_source"]=="local" and p.get("provisional") is True for p in predictions)}
    return sorted(s for s in states if s),[name for name,value in flags.items() if value]


def evaluate_manifest(manifest, references=None, *, match_iou=.5):
    if type(match_iou) not in (int,float) or not math.isfinite(match_iou) or not 0<match_iou<=1:
        raise ValueError("IoU threshold must be in (0,1]")
    if manifest.get("schema_version")!=VERSION or not isinstance(manifest.get("observations"),list):
        raise ValueError("Unsupported live pipeline evaluation manifest")
    refs=_references(manifest.get("references") if references is None else references)
    totals={policy:Counter() for policy in ("local_only","hybrid_actual")}
    sources={policy:Counter() for policy in totals};alignment_sources={policy:Counter() for policy in totals}
    policy_frames={policy:Counter() for policy in totals}
    conditions=Counter();states=Counter();rows=[];seen=set();matched_refs=set()
    for observation in manifest["observations"]:
        legacy=observation.get("legacy_missing_operational_predictions") is True
        key=_identity(observation,legacy=legacy)
        if key in seen:
            raise ValueError("Duplicate observation source identity; refuse to double-count exports")
        seen.add(key)
        if observation.get("contract") not in (None,OPERATIONAL_CONTRACT):
            raise ValueError("Unsupported operational predictions contract")
        policies={"local_only":None,"hybrid_actual":None} if legacy else {
            "local_only":_predictions(observation.get("local_predictions")),
            "hybrid_actual":_predictions(observation.get("effective_predictions"))}
        reference=refs.get(key) if not legacy else None
        if reference is not None:
            matched_refs.add(key)
        state_values,flags=_conditions(observation,policies["hybrid_actual"] or [])
        states.update(state_values); conditions.update(flags)
        row={**dict(zip(IDENTITY,key)),"operational_predictions_available":not legacy,
            "legacy_missing_operational_predictions":legacy,"human_reference_available":reference is not None,
            "reference_frame_complete":reference.get("frame_complete") if reference else None,
            "annotation_id":reference.get("annotation_id") if reference else None,
            "pipeline_states":state_values,"conditions":flags,"policies":{},
            "raw_local_predictions":deepcopy(observation.get("raw_local_predictions")),
            "deduplication":deepcopy(observation.get("deduplication"))}
        for field in ('test_environment_id','candidate_freeze_sha256','candidate_freeze_frozen_at_utc'):
            row[field]=observation.get(field)
        for policy, predictions in policies.items():
            metric=_score(predictions,reference,match_iou) if predictions is not None and reference is not None else None
            if metric is not None:
                totals[policy].update(metric);totals[policy]["labelled_frames"]+=1
            if predictions is not None:
                # AI-only entities have a paired empty baseline slot solely for
                # geometry alignment. This is an abstention, not a local
                # detection, and must not inflate source/detection counts.
                sources[policy].update(p["evaluation_source"] for p in predictions if p["evaluation_accepted"])
                alignment_sources[policy].update(p["evaluation_source"] for p in predictions if not p["evaluation_accepted"])
                policy_frames[policy]["operational_frames"]+=1
                policy_frames[policy]["frames_with_known_output"]+=int(any(p["evaluation_accepted"] for p in predictions))
                policy_frames[policy]["frames_without_known_output"]+=int(not any(p["evaluation_accepted"] for p in predictions))
                policy_frames[policy]["frames_with_unknown_prediction_records"]+=int(any(not p["evaluation_accepted"] for p in predictions))
            row["policies"][policy]={"predictions":predictions,"metrics":metric}
        rows.append(row)
    metrics={}
    for policy,count in totals.items():
        if not count.get("labelled_frames"):
            metrics[policy]={"true_positive":None,"false_positive":None,"false_negative":None,
                "precision":None,"recall":None,"labelled_frames":0}
        else:
            tp,fp,fn=(count[k] for k in ("true_positive","false_positive","false_negative"))
            metrics[policy]={**dict(count),"precision":tp/(tp+fp) if tp+fp else None,"recall":tp/(tp+fn) if tp+fn else None}
    count=len(rows);labelled=sum(r["human_reference_available"] for r in rows)
    return {"schema_version":VERSION,"created_at_utc":datetime.now(timezone.utc).isoformat(),
        "evaluation_unit":"All recorded current-frame operational observations; never selected AI-success events",
        "taxonomy_version":TAXONOMY_VERSION,"match_iou":match_iou,"observation_count":count,
        "operational_predictions_available_count":sum(r["operational_predictions_available"] for r in rows),
        "legacy_missing_operational_predictions_count":sum(r["legacy_missing_operational_predictions"] for r in rows),
        "labelled_observation_count":labelled,"unlabelled_observation_count":count-labelled,
        "human_reference_count":len(refs),"unmatched_reference_count":len(refs)-len(matched_refs),
        "paired_label_coverage":labelled/count if count else None,
        "all_recorded_observations_have_human_references":bool(count and labelled==count),
        "frame_condition_counts":dict(conditions),"pipeline_state_frame_counts":dict(states),
        "operational_output_frame_counts":{k:dict(v) for k,v in policy_frames.items()},
        "prediction_source_counts":{k:dict(v) for k,v in sources.items()},"metrics":metrics,"frame_rows":rows,
        "prediction_source_count_scope":"Only accepted named operational detections; empty alignment/unknown records are excluded.",
        "alignment_or_unknown_record_source_counts":{k:dict(v) for k,v in alignment_sources.items()},
        "duration_weighted_metrics":None,"first_correct_response_time_seconds":None,
        "time_metrics_note":"Frame-only scoring. No gap/last-frame extrapolation or first-response inference from sparse labels.",
        "limitations":["Sparse references measure only the paired labelled frames, never full-video accuracy.",
            "Both policies use exactly the same human references and fixed category taxonomy.",
            "local_predictions and effective_predictions must use the same spatial deduplication rule; raw_local_predictions are audit evidence only.",
            "Unlabelled/legacy frames remain counted with null metrics, not zero or correct labels.",
            "Extra predictions are FP only for complete references; partial-frame extras remain unassessed.",
            "AI/user/cache predictions are system evidence and never automatically promoted to reference ground truth."],
        "new_api_calls":0,"camera_connections":0,"images_written":False,"training_started":False}


def manifest_from_evidence_csv(paths):
    if isinstance(paths,(str,Path)):
        paths=[paths]
    observations=[];metadata=[];non_observation=0
    for path in paths:
        path=local_path(path)
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        with _evidence_csv_field_limit(), path.open(encoding="utf-8-sig",newline="") as stream:
            reader=csv.DictReader(stream)
            if tuple(reader.fieldnames or ())!=EVIDENCE_FIELDS:
                raise ValueError("Evidence CSV header does not match camera_verification_v1")
            for row in reader:
                if None in row or any(v is None for v in row.values()) or row["schema_version"]!="camera_verification_v1":
                    raise ValueError("Malformed evidence CSV row/schema")
                if row["event_type"]!="observation":
                    non_observation+=1;continue
                value=_json_object(row["evidence_json"])
                identity={k:row[k] for k in ("session_id","frame_id","sample_id","timestamp_utc")}
                try:identity["frame_id"]=int(identity["frame_id"])
                except ValueError:raise ValueError("Invalid evidence frame ID") from None
                current=value.get("current_predictions")
                if current is None:
                    observation={**identity,"source_frame_sha256":value.get("source_frame_sha256"),
                        "legacy_missing_operational_predictions":True,"local_predictions":None,"effective_predictions":None}
                else:
                    if not isinstance(current,dict) or current.get("contract")!=OPERATIONAL_CONTRACT:
                        raise ValueError("Unsupported current_predictions contract")
                    _identity(current)
                    if any(current.get(k)!=identity[k] for k in ("session_id","frame_id","sample_id")) or _timestamp(current.get("timestamp_utc"))!=_timestamp(identity["timestamp_utc"]):
                        raise ValueError("Operational predictions do not match current CSV source identity")
                    if value.get("source_frame_sha256") not in (None,current.get("source_frame_sha256")):
                        raise ValueError("Evidence and operational prediction source hashes disagree")
                    observation=deepcopy(current)
                pipeline_states=[]
                for obj in value.get("objects") or []:
                    for field in (obj,obj.get("object_identity") or {},obj.get("last_ai_result") or {}):
                        pipeline_states.extend(field.get(k) for k in ("status","source","error_code") if field.get(k) is not None)
                for event in value.get("events") or []:
                    pipeline_states.extend(event.get(k) for k in ("event_type","status") if event.get(k) is not None)
                    pipeline_states.extend((event.get("result") or {}).get(k) for k in ("status","error_code") if (event.get("result") or {}).get(k) is not None)
                observation.update(api_state=value.get("status",row["status"]),api_stats=deepcopy(value.get("stats") or {}),pipeline_states=pipeline_states)
                observations.append(observation)
        metadata.append({"path":str(path),"sha256":digest})
    manifest={"schema_version":VERSION,"observations":observations,"input_evidence_files":metadata,
        "non_observation_rows_excluded":non_observation,"no_late_source_frame_reconstruction":True}
    bindings={(item.get("candidate_freeze_sha256"),item.get("candidate_freeze_frozen_at_utc")) for item in observations}
    declared=bindings-{(None,None)}
    if len(declared)>1:
        raise ValueError("Do not combine predictions from different frozen candidates")
    if declared:
        digest,stamp=next(iter(declared))
        if not isinstance(digest,str) or re.fullmatch(r"[0-9a-f]{64}",digest) is None:
            raise ValueError("Invalid candidate identity in operational predictions")
        _timestamp(stamp)
        if (None,None) in bindings:
            manifest["candidate_binding_status"]="PARTIAL_NOT_FINAL_TEST_ELIGIBLE"
        else:
            manifest.update(candidate_freeze_sha256=digest,candidate_freeze_frozen_at_utc=stamp,
                            candidate_binding_status="ALL_OBSERVATIONS_DECLARE_SAME_CANDIDATE")
    return manifest


def write_evaluation(manifest_path=None, output_parent=None, reference_path=None, *, match_iou=.5, evidence_csv=None):
    if (manifest_path is None)==(evidence_csv is None):
        raise ValueError("Choose exactly one manifest or evidence CSV input")
    manifest=manifest_from_evidence_csv(evidence_csv) if evidence_csv is not None else _read_json(manifest_path)
    refs=_read_json(reference_path) if reference_path else None
    result=evaluate_manifest(manifest,refs,match_iou=match_iou)
    # Retain backend/role attribution when the same scorer is used for a new
    # offline candidate. The stable metric key "hybrid_actual" is a schema key,
    # not evidence that this candidate was the historical live/cloud output.
    provenance_keys=("comparison_role","policy_labels","candidate_provider_origin",
                     "candidate_checkpoint","cross_backend_confidences_calibrated",
                     "source_experiment_sha256","fusion_policy",
                     "candidate_freeze_sha256","candidate_freeze_frozen_at_utc")
    result["comparison_provenance"]={key:deepcopy(manifest[key]) for key in provenance_keys if key in manifest}
    result["input_evidence_files"]=manifest.get("input_evidence_files",[])
    result["input_manifest"]={"path":str(local_path(manifest_path)),"sha256":hashlib.sha256(local_path(manifest_path).read_bytes()).hexdigest()} if manifest_path else None
    result["input_references"]={"path":str(local_path(reference_path)),"sha256":hashlib.sha256(local_path(reference_path).read_bytes()).hexdigest()} if reference_path else None
    result["non_observation_rows_excluded"]=manifest.get("non_observation_rows_excluded",0)
    parent=local_path(output_parent or "data/Camera/cameraActivityDataCollection/verification/live_pipeline_evaluations")
    directory=parent/("evaluation_"+uuid4().hex[:12]);directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    rows=[]
    for frame in result["frame_rows"]:
        row={k:frame.get(k) for k in (*IDENTITY,"test_environment_id","candidate_freeze_sha256","candidate_freeze_frozen_at_utc",
            "operational_predictions_available","legacy_missing_operational_predictions","human_reference_available","reference_frame_complete","annotation_id")}
        row.update(conditions_json=json.dumps(frame["conditions"]),pipeline_states_json=json.dumps(frame["pipeline_states"]))
        row["raw_local_predictions_audit_json"]=json.dumps(frame["raw_local_predictions"],ensure_ascii=False,allow_nan=False)
        row["deduplication_json"]=json.dumps(frame["deduplication"],ensure_ascii=False,allow_nan=False)
        for policy,entry in frame["policies"].items():
            row[policy+"_predictions_json"]=json.dumps(entry["predictions"],ensure_ascii=False,allow_nan=False)
            row[policy+"_metrics_json"]=json.dumps(entry["metrics"],ensure_ascii=False,allow_nan=False)
        rows.append(row)
    fields=list(rows[0]) if rows else [*IDENTITY,"human_reference_available"]
    with (directory/"frame_predictions.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
    with (directory/"summary.json").open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    derived=bool(result["comparison_provenance"].get("comparison_role"))
    title="派生方案的离线开发评价" if derived else "当前运行输出的逐帧评价"
    lines=["# "+title, "", f"全部观测 {result['observation_count']}；有结构化预测 {result['operational_predictions_available_count']}；旧格式缺失 {result['legacy_missing_operational_predictions_count']}。",
        f"配对人工标注帧 {result['labelled_observation_count']}；未标注帧 {result['unlabelled_observation_count']}。未标注不计为正确或错误。", "",
        "| 策略 | TP | FP | FN | Precision | Recall |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for policy,metric in result["metrics"].items():
        show=lambda value:"不可计算" if value is None else str(round(value,6))
        lines.append("| "+" | ".join([policy,*[show(metric.get(k)) for k in ("true_positive","false_positive","false_negative","precision","recall")]])+" |")
    if derived:
        lines += ["", "本报告评价派生的离线方案；hybrid_actual 是兼容表结构的字段名，不能据此声称该输出曾在历史实时画面中生效，也不能把本地新模型称为云端 AI。来源如下：",
                  "", "```json", json.dumps(result["comparison_provenance"],ensure_ascii=False,indent=2,allow_nan=False), "```"]
    lines += ["", "全部帧均保留，包括等待、AI未知/错误、预算阻断、缓存与本地回退；不按AI是否成功选取评分帧。两策略使用相同人工参考及空间去重规则，原始未去重本地检测仅用于审计。",
        "稀疏人工标注只能评价对应帧，不能宣称全视频准确率。缺少真实标签时指标为null。没有用迟到AI结果回填旧帧。",
        "未计算时长加权、缺口外推或首次正确响应时间。额外预测仅在人工完整标注帧计FP；部分标注的额外区域不作负例。",
        "没有调用API、摄像头、模型推理或训练，没有保存图片。"]
    (directory/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(directory),"summary":str(directory/"summary.json"),**{k:v for k,v in result.items() if k!="frame_rows"}}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest")
    inputs.add_argument("--evidence-csv",nargs="+",help="One or more existing verification evidence CSVs")
    parser.add_argument("--references")
    parser.add_argument("--output-parent")
    parser.add_argument("--match-iou",type=float,default=.5)
    args=parser.parse_args(argv)
    result=write_evaluation(args.manifest,args.output_parent,args.references,match_iou=args.match_iou,evidence_csv=args.evidence_csv)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
