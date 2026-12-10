"""Independent per-frame category-presence evaluation of recorded output.

Counts which categories occur, not instances or localization. Does not modify
the strict IoU evaluator, references, operational evidence, models or history.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from .evaluate_live_pipeline import (
        VERSION as LIVE_VERSION, OPERATIONAL_CONTRACT, IDENTITY, _identity,
        _references, _source, _timestamp, manifest_from_evidence_csv)
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from evaluate_live_pipeline import (
        VERSION as LIVE_VERSION, OPERATIONAL_CONTRACT, IDENTITY, _identity,
        _references, _source, _timestamp, manifest_from_evidence_csv)


VERSION = "camera_class_presence_evaluation_v1"
POLICIES = ("local_only", "hybrid_actual")
ABSENT_NAMES = (None, "uncertain", "no_object")


def _class_references(value):
    if not isinstance(value,dict) or value.get("schema_version") != "camera_class_presence_human_references_v1":
        return _references(value)
    if not isinstance(value.get("references"),list):
        raise ValueError("Class-only human references need an explicit reference list")
    result = {}
    for reference in value["references"]:
        if (not isinstance(reference,dict) or reference.get("source") not in ("human","user")
                or reference.get("label_status") not in ("USER_CONFIRMED","HUMAN_VERIFIED")
                or any(not isinstance(reference.get(name),str) or not reference[name].strip()
                       for name in ("annotation_id","reviewer"))
                or type(reference.get("frame_complete")) is not bool
                or type(reference.get("unknown_class_uncertainty",False)) is not bool):
            raise ValueError("Class references require explicit human provenance and completeness")
        if reference["frame_complete"] and (reference.get("full_frame_review_confirmed") is not True
                                            or reference.get("unanswered_candidate_ids")):
            raise ValueError("Candidate checks alone do not confirm complete scene classes")
        _timestamp(reference.get("annotated_at_utc"))
        key = _identity(reference)
        if key in result:
            raise ValueError("Duplicate class reference source")
        normalized = {}
        for field in ("confirmed_classes","uncertain_classes"):
            if not isinstance(reference.get(field),list):
                raise ValueError("Confirmed and uncertain category sets must be explicit lists")
            names = {canonical_class(name) for name in reference[field]}
            if any(name in ABSENT_NAMES for name in names):
                raise ValueError("Reference category sets require named categories")
            normalized[field] = sorted(names)
        result[key] = {**deepcopy(reference),**normalized,"class_presence_reference":True}
    return result


def _read(path):
    source = local_path(path)
    if source.stat().st_size > 64*1024*1024:
        raise ValueError("Evaluation JSON input exceeds its bound")
    def invalid(value):
        raise ValueError("Nonfinite JSON number: "+value)
    return json.loads(source.read_text(encoding="utf-8-sig"), parse_constant=invalid)


def _presence(items):
    if not isinstance(items, list):
        raise ValueError("Actual operational predictions must be lists, including real empty lists")
    classes = set(); attribution = {}; unknown = 0; unaccepted = 0; accepted_records = 0
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("An operational prediction must be an object")
        if "accepted" in item and type(item["accepted"]) is not bool:
            raise ValueError("The operational accepted flag must be a boolean")
        name = canonical_class(item.get("class_name", item.get("object_class")))
        if name in ABSENT_NAMES:
            unknown += 1
            continue
        if item.get("accepted") is False:
            unaccepted += 1
            continue
        classes.add(name);accepted_records += 1
        attribution.setdefault(name, set()).add(_source(item.get("source")))
    return {"predicted_classes": sorted(classes),
        "class_source_attribution": {name:sorted(values) for name,values in sorted(attribution.items())},
        "unknown_prediction_records": unknown, "unaccepted_named_prediction_records": unaccepted,
        "accepted_prediction_records": accepted_records,
        "same_class_repeated_records_collapsed": accepted_records-len(classes)}


def _reference_classes(reference):
    if reference.get("class_presence_reference"):
        visible = set(reference["confirmed_classes"])
        uncertain = set(reference["uncertain_classes"])-visible
        unknown = ([{"visibility":"uncertain","bbox_available":False}]
                   if reference.get("unknown_class_uncertainty") else [])
        return visible, uncertain, unknown
    visible = {item["class_name"] for item in reference["truth"]}
    uncertain = set(); unknown = []
    for obj in reference["objects"]:
        if obj["visibility"] not in ("occluded", "uncertain"):
            continue
        name = canonical_class(obj.get("class_name"))
        if name in ABSENT_NAMES:
            unknown.append({"object_id":obj.get("object_id"), "visibility":obj["visibility"],
                            "bbox_available":obj.get("bbox_xyxy") is not None})
        else:
            uncertain.add(name)
    # One visible bottle establishes presence even if another bottle is hidden.
    return visible, uncertain-visible, unknown


def _metric(tp, fp, fn):
    union = tp+fp+fn
    return {"true_positive":tp, "false_positive":fp, "false_negative":fn,
        "precision":tp/(tp+fp) if tp+fp else None,
        "recall":tp/(tp+fn) if tp+fn else None,
        "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        "jaccard":tp/union if union else 1.}


def _score(presence, reference):
    predicted = set(presence["predicted_classes"])
    visible, uncertain, unknown = _reference_classes(reference)
    tp = predicted & visible; fn = visible-predicted
    ignored = predicted & uncertain
    extras = predicted-visible-uncertain
    formal = reference["frame_complete"] is True and not unknown
    status = ("scored_complete_reference" if formal else "partial_reference_not_in_main_metrics"
              if reference["frame_complete"] is not True else "unknown_reference_class_not_in_main_metrics")
    unassessed = ignored if formal else predicted-visible
    metric = _metric(len(tp),len(extras),len(fn)) if formal else None
    if metric is not None:
        metric.update(exact_set_match=not extras and not fn,
            full_scene_exact_set_match=(not extras and not fn) if not uncertain else None)
    return {**presence, "visible_reference_classes":sorted(visible), "uncertain_classes":sorted(uncertain),
        "unknown_reference_class_regions":unknown, "ignored_uncertain_prediction_classes":sorted(ignored),
        "unassessed_predictions":sorted(unassessed), "extra_prediction_classes":sorted(extras),
        "true_positive_classes":sorted(tp), "false_negative_classes":sorted(fn),
        "false_positive_classes":sorted(extras) if formal else None,
        "score_status":status, "metrics":metric,
        "diagnostic_visible_reference":None if formal else {
            "true_positive":len(tp), "false_negative":len(fn), "false_positive":None,
            "visible_reference_recall":len(tp)/len(visible) if visible else None,
            "extras_assessable_as_false_positive":False}}


def _aggregate(rows):
    scored = [row["metrics"] for row in rows if row.get("metrics") is not None]
    if not scored:
        return {"scored_frames":0, "micro":None, "macro_frame":None, "exact_set_rate":None,
                "full_scene_exact_set_rate":None}
    counts = Counter()
    for metric in scored:
        counts.update({key:metric[key] for key in ("true_positive", "false_positive", "false_negative")})
    micro = _metric(counts["true_positive"],counts["false_positive"],counts["false_negative"])
    macro = {}; defined = {}
    for name in ("precision", "recall", "f1", "jaccard"):
        values = [metric[name] for metric in scored if metric[name] is not None]
        macro[name] = sum(values)/len(values) if values else None
        defined[name] = len(values)
    exact = sum(metric["exact_set_match"] for metric in scored)/len(scored)
    certain = [metric["full_scene_exact_set_match"] for metric in scored if metric["full_scene_exact_set_match"] is not None]
    macro.update(exact_set_rate=exact, defined_frame_counts=defined)
    return {"scored_frames":len(scored), "micro":micro, "macro_frame":macro,
        "exact_set_rate":exact, "full_scene_exact_set_rate":sum(certain)/len(certain) if certain else None,
        "full_scene_exact_set_assessable_frames":len(certain)}


def evaluate_manifest(manifest, references=None):
    if not isinstance(manifest,dict) or manifest.get("schema_version") != LIVE_VERSION or not isinstance(manifest.get("observations"),list):
        raise ValueError("Use an existing live-pipeline operational manifest")
    refs = _class_references(manifest.get("references") if references is None else references)
    rows = []; seen = set(); matched = set(); uncertain_counts = Counter()
    source_counts = {policy:Counter() for policy in POLICIES}
    unassessed_counts = {policy:Counter() for policy in POLICIES}
    false_positive_counts = {policy:Counter() for policy in POLICIES}
    for observation in manifest["observations"]:
        legacy = observation.get("legacy_missing_operational_predictions") is True
        key = _identity(observation,legacy=legacy)
        if key in seen:
            raise ValueError("Duplicate source identity; cannot inflate evaluated frame counts")
        seen.add(key)
        if observation.get("contract") not in (None,OPERATIONAL_CONTRACT):
            raise ValueError("Unsupported operational predictions contract")
        reference = refs.get(key) if not legacy else None
        if reference is not None:
            matched.add(key);uncertain_counts.update(_reference_classes(reference)[1])
        row = {**dict(zip(IDENTITY,key)), "human_reference_available":reference is not None,
            "reference_frame_complete":reference.get("frame_complete") if reference else None,
            "operational_predictions_available":not legacy, "policies":{}}
        for field in ("test_environment_id", "candidate_freeze_sha256", "candidate_freeze_frozen_at_utc"):
            row[field] = observation.get(field)
        for policy,field in (("local_only","local_predictions"),("hybrid_actual","effective_predictions")):
            if legacy:
                row["policies"][policy] = {"predicted_classes":None, "metrics":None,
                                           "score_status":"legacy_operational_output_unavailable"}
                continue
            presence = _presence(observation.get(field))
            if reference is not None:
                result = _score(presence,reference)
            else:
                result = {**presence, "metrics":None, "score_status":"unlabelled_frame"}
            row["policies"][policy] = result
            for classes in presence["class_source_attribution"].values():
                source_counts[policy].update(classes)
            unassessed_counts[policy].update(result.get("unassessed_predictions") or [])
            false_positive_counts[policy].update(result.get("false_positive_classes") or [])
        rows.append(row)
    labelled = sum(row["human_reference_available"] for row in rows)
    result = {"schema_version":VERSION, "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "evaluation_role":"development_diagnostic_not_cross_environment_acceptance",
        "evaluation_unit":"one canonical class per recorded frame and policy; repeated objects/boxes count once",
        "spatial_matching_used":False, "iou_threshold":None, "taxonomy_version":TAXONOMY_VERSION,
        "observation_count":len(rows), "labelled_observation_count":labelled,
        "unlabelled_observation_count":len(rows)-labelled, "human_reference_count":len(refs),
        "unmatched_reference_count":len(refs)-len(matched), "paired_label_coverage":labelled/len(rows) if rows else None,
        "metrics":{policy:_aggregate([row["policies"][policy] for row in rows]) for policy in POLICIES},
        "frame_rows":rows, "uncertain_class_frame_counts":dict(uncertain_counts),
        "unassessed_predicted_class_frame_counts":{policy:dict(counts) for policy,counts in unassessed_counts.items()},
        "false_positive_predicted_class_frame_counts":{policy:dict(counts) for policy,counts in false_positive_counts.items()},
        "class_source_frame_counts":{policy:dict(counts) for policy,counts in source_counts.items()},
        "source_count_note":"One class can have local/user/AI/cache evidence simultaneously. Cache evidence is not a new API call.",
        "metric_definitions":{
            "micro":"Sum class-presence TP/FP/FN over formally assessable labelled frames, then compute metrics.",
            "macro_frame":"Unweighted average of each formally assessable frame metric; undefined denominators omitted and counted.",
            "exact_set_rate":"Assessable predicted set equals visible GT set, after excluding known uncertain-only classes.",
            "full_scene_exact_set_rate":"Exact-set rate only on complete frames with no uncertain classes/unknown class regions.",
            "empty_sets":"Both sets empty: Jaccard=1 and exact=True; precision/recall/F1 undefined (null).",
            "partial_or_unknown_reference":"Excluded from all main aggregates; visible TP/FN diagnostic only and extra predictions unassessed."},
        "limitations":["Measures category presence, not object count, bounding-box accuracy, hand interaction or task relevance.",
            "Known-class occlusion/uncertainty is not a negative for that class unless a visible instance already establishes presence.",
            "An unknown-class uncertain region makes extra classes unassessable; such frames are excluded from main metrics.",
            "Sparse development frames cannot establish whole-video or independent cross-environment accuracy.",
            "Uses the actual local/effective output at each frame; no late API result is retroactively filled in.",
            "Predicted classes absent from complete human references remain FP. Suspected omitted labels need explicit human review, never automatic AI correction.",
            "Human and AI/cache outputs are system evidence, never automatically reference ground truth."],
        "new_api_calls":0, "camera_connections":0, "images_written":False, "training_started":False,
        "cross_environment_target_achieved":False}
    return result


def write_evaluation(manifest_path=None, output_parent=None, reference_path=None, *, evidence_csv=None):
    if (manifest_path is None) == (evidence_csv is None):
        raise ValueError("Choose exactly one operational manifest or evidence CSV input")
    manifest = manifest_from_evidence_csv(evidence_csv) if evidence_csv is not None else _read(manifest_path)
    references = _read(reference_path) if reference_path else None
    result = evaluate_manifest(manifest,references)
    result["input_evidence_files"] = deepcopy(manifest.get("input_evidence_files",[]))
    result["input_manifest"] = ({"path":str(local_path(manifest_path)),"sha256":hashlib.sha256(local_path(manifest_path).read_bytes()).hexdigest()}
                                if manifest_path else None)
    result["input_references"] = ({"path":str(local_path(reference_path)),"sha256":hashlib.sha256(local_path(reference_path).read_bytes()).hexdigest()}
                                  if reference_path else None)
    parent = local_path(output_parent or "data/Camera/cameraActivityDataCollection/verification/class_presence_evaluations")
    directory = parent/("class_presence_"+uuid4().hex[:12]);directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    with (directory/"summary.json").open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    fields = [*IDENTITY,"policy","score_status","predicted_classes","visible_reference_classes",
              "uncertain_classes","unassessed_predictions","class_source_attribution","metrics"]
    with (directory/"frame_classes.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for row in result["frame_rows"]:
            for policy,value in row["policies"].items():
                record = {field:row[field] for field in IDENTITY}
                record.update(policy=policy,score_status=value["score_status"])
                for name in fields[len(IDENTITY)+2:]:
                    record[name] = json.dumps(value.get(name),ensure_ascii=False,allow_nan=False)
                writer.writerow(record)
    def percent(value):return "不可评" if value is None else f"{100*value:.2f}%"
    lines = ["# Camera 类别出现评价（独立新口径）", "",
        "同帧同类只计一次；不使用 IoU，不评价框的位置或物体数量。旧定位评价和原始数据没有改变。", "",
        "| 方案 | 正式评分帧 | 微 Precision | 微 Recall | 微 F1 | 微 Jaccard | 可评估集合完全一致 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for policy in POLICIES:
        value = result["metrics"][policy];micro = value["micro"] or {}
        lines.append("| "+" | ".join([policy,str(value["scored_frames"]),
            *(percent(micro.get(name)) for name in ("precision","recall","f1","jaccard")),
            percent(value["exact_set_rate"])])+" |")
    lines += ["",f"人工配对 {result['labelled_observation_count']}/{result['observation_count']} 帧；不是完整视频准确率，也不是跨环境达标结论。",
        "", "已知遮挡/不确定类别单列，不作为负例；未知类别的不确定区域或不完整参考帧不进入主评分。",
        "微指标累计每帧类别 TP/FP/FN；宏指标逐帧平均，详见 summary.json 中分母及定义。AI缓存来源不是新API请求。",
        "", "本脚本未调用 API、摄像头、训练或写入图片。"]
    (directory/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(directory),"summary":str(directory/"summary.json"),
            "report":str(directory/"report_zh.md"),"metrics":result["metrics"],
            "uncertain_class_frame_counts":result["uncertain_class_frame_counts"],
            "new_api_calls":0,"training_started":False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest");inputs.add_argument("--evidence-csv",action="append")
    parser.add_argument("--references",required=True);parser.add_argument("--output-parent")
    args = parser.parse_args(argv)
    result = write_evaluation(args.manifest,args.output_parent,args.references,evidence_csv=args.evidence_csv)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
