"""Offline, source-hidden human review of saved closed-loop observations.

Uses actual recorded answers and periodic source PNGs, never later AI answers.
Known learning images are excluded; remaining samples are development evidence,
not automatically unseen ground truth or whole-video recognition accuracy.
"""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_object_taxonomy import canonical_class
from .evaluate_live_pipeline import _identity
from .verification_quick_review import VERSION as REVIEW_VERSION, METHOD, IDENTITY, label_zh, load_review, frame_summary, evaluate_review
from .verification_scene_review import _box


VERSION="camera_closed_loop_review_v1"


def _stamp():return datetime.now(timezone.utc).isoformat()
def _sha(raw):return hashlib.sha256(raw).hexdigest()
def _read(path):return json.loads(local_path(path).read_text(encoding="utf-8-sig"))
def _write(path,value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")


def _training_sources(experiment):
    """Exclude learning provenance, including post-test training-review answers.

    A human-confirmed semantic reparse is not independent evaluation evidence
    merely because its boxes were not admitted for training. Recognize only the
    dedicated immutable receipt contract at its explicit supplemental location.
    """
    hashes={};visited=set();queue=[experiment/"experiment_manifest.json"]
    queue.extend(experiment.glob("round_*/learning_outcome.json"))
    queue.extend(experiment.rglob("independent_ground_truth.json"))
    def remember(digest,reason,path,**evidence):
        if isinstance(digest,str) and len(digest)==64:
            hashes.setdefault(digest,[]).append({"reason":reason,"manifest":str(path),**evidence})
    def references(value):
        if isinstance(value,dict):
            for key,item in value.items():
                if isinstance(item,str) and item:
                    if key in ("candidate_manifest","parent_candidate_manifest"):queue.append(local_path(item))
                    elif key in ("dataset_directory","dataset_root"):queue.append(local_path(item)/"manifest.json")
                    elif key=="dataset_yaml":queue.append(local_path(item).parent/"manifest.json")
                references(item)
        elif isinstance(value,list):
            for item in value:references(item)
    # Do not recurse into arbitrary JSON or follow references from these
    # receipts. No existing review bundle, answers or historical log is edited.
    for path in sorted(experiment.glob("supplemental_training_review/reparsed_reply_*/receipt.json")):
        value=_read(path)
        if not isinstance(value,dict) or value.get("schema_version")!="historical_voice_reparse_receipt_v1":continue
        if (value.get("evidence_status")!="USER_CONFIRMED" or
                value.get("evidence_scope")!="reconstructed_source_semantics" or
                value.get("decision")!="explicit_whole_image_confirmation"):continue
        source=value.get("source_identity")
        if not isinstance(source,dict):raise ValueError("Confirmed training-review reparse requires its exact source identity")
        try:identity=_identity(source)
        except (TypeError,ValueError) as error:
            raise ValueError("Confirmed training-review reparse has an invalid source identity/hash") from error
        remember(identity[-1],"post_test_training_review_human_confirmation_not_independent_evaluation_truth",path,
            evidence_status=value["evidence_status"],evidence_scope=value["evidence_scope"],
            decision=value["decision"],receipt_sha256=_sha(path.read_bytes()))
    while queue:
        path=local_path(queue.pop())
        if path in visited:continue
        visited.add(path)
        if not path.is_file():raise ValueError("Cannot establish training exclusions; a referenced manifest is missing: "+str(path))
        value=_read(path)
        if not isinstance(value,dict):raise ValueError("Learning provenance manifest must be an object")
        if value.get("purpose")=="training_box_review":
            for source in value.get("sources",[]):remember(source.get("source_frame_sha256"),"designated_training_review_not_evaluation_truth",path)
        if value.get("schema_version")=="recognition_training_export_v1":
            for sample in value.get("samples",[]):
                remember(sample.get("source_frame_sha256"),"learning_dataset_role_"+str(sample.get("split","unknown")),path)
        references(value)
    return hashes


def _operational(directory,header):
    raw_path=directory/"raw_closed_loop_observations.jsonl";csv_path=directory/"closed_loop_observations.csv"
    raw={};conflicts=set()
    with raw_path.open(encoding="utf-8-sig") as stream:
        for number,line in enumerate(stream,1):
            if len(line)>16*1024*1024:raise ValueError("Operational record exceeds its bound")
            value=json.loads(line);key=_identity(value)
            if key in raw:raise ValueError("Duplicate same-frame raw operational identity")
            for field in ("baseline_predictions","enhanced_local_predictions","enhanced_predictions"):
                if not isinstance(value.get(field),list):raise ValueError("Actual recorded prediction lists are required")
            raw[key]={key:value[key] for key in (*IDENTITY,"baseline_predictions","enhanced_local_predictions","enhanced_predictions")}
            raw[key]["raw_line_number"]=number;raw[key]["raw_line_sha256"]=_sha(line.encode("utf-8"))
    csv.field_size_limit(16*1024*1024);csv_keys=set()
    with csv_path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            row["frame_id"]=int(row["frame_id"]);key=_identity(row)
            if key in csv_keys:raise ValueError("Duplicate CSV operational identity")
            csv_keys.add(key);match=raw.get(key)
            if match is None:conflicts.add(key);continue
            for field in ("baseline_predictions","enhanced_local_predictions","enhanced_predictions"):
                if json.loads(row[field])!=match[field]:conflicts.add(key)
            for field in ("baseline_sha256","enhanced_sha256"):
                if header.get(field) is not None and row.get(field)!=header[field]:conflicts.add(key)
    conflicts.update(set(raw)-csv_keys)
    return raw,conflicts,[{"path":str(path),"sha256":_sha(path.read_bytes())} for path in (raw_path,csv_path)]


def _image(path,item):
    import cv2
    import numpy as np
    target=(path.parent/str(item.get("path",""))).resolve()
    if not target.is_relative_to(path.parent.resolve()):raise ValueError("Snapshot path escaped its recording directory")
    data=target.read_bytes()
    if _sha(data)!=item.get("png_sha256"):raise ValueError("Snapshot encoded hash mismatch")
    pixels=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    if pixels is None or _sha(pixels.tobytes())!=item.get("pixels_sha256"):
        raise ValueError("Snapshot pixel hash mismatch")
    return data,pixels


def _candidates(source,observation):
    groups=[]
    for policy,field in (("local_only","baseline_predictions"),("hybrid_actual","enhanced_predictions")):
        for index,prediction in enumerate(observation[field]):
            name=canonical_class(prediction.get("class_name",prediction.get("object_class")))
            box=_box(prediction.get("bbox_xyxy"),(source["frame_width"],source["frame_height"]))
            if prediction.get("alignment_only") is True or (prediction.get("accepted") is False and name is not None):continue
            if name in ("uncertain","no_object"):name=None
            if name is None and box is None:continue
            existing=next((group for group in groups if box is not None and group["proposed_class_name"]==name
                           and group["bbox_xyxy"]==box),None)
            member={"policy":policy,"prediction_index":index,"source_prediction_field":field,"raw_prediction":deepcopy(prediction)}
            if existing is not None:existing["members"].append(member)
            else:groups.append({"candidate_id":source["source_id"]+f"_C{len(groups)+1:03d}",
                "source_id":source["source_id"],"bbox_xyxy":box,"proposed_class_name":name,
                "proposed_label_zh":label_zh(name),"members":[member]})
    return groups


def prepare_round_reviews(experiment_directory,output_parent=None):
    experiment=local_path(experiment_directory);original=_read(experiment/"experiment_manifest.json")
    if not (experiment/"experiment_finished.json").is_file() and not (experiment/"experiment_aborted.json").is_file():
        raise ValueError("Wait until the complete experiment has finished or explicitly aborted")
    excluded=_training_sources(experiment)
    parent=local_path(output_parent) if output_parent else experiment/"human_reviews"
    bundle=parent/("closed_loop_review_"+uuid4().hex[:12]);bundle.mkdir(parents=True,exist_ok=False)
    (bundle/".gitignore").write_text("*\n",encoding="utf-8")
    rounds=[]
    for directory in sorted(experiment.glob("round_*")):
        if not directory.is_dir() or not (directory/"round_started.json").is_file():continue
        header=_read(directory/"round_started.json")
        row={"round_number":header["round_number"],"round_id":header["round_id"],"source_directory":str(directory),
             "review_directory":None,"accuracy":None,"baseline_metrics":None,"enhanced_metrics":None}
        if not (directory/"round_finished.json").is_file() or not (directory/"learning_outcome.json").is_file():
            rounds.append({**row,"status":"round_not_completed"});continue
        operational,conflicts,input_files=_operational(directory,header)
        counts={"raw_observations":len(operational),"snapshot_records":0,"duplicate_snapshot_sources":0,
                "hash_failed":0,"unmatched_or_conflicting":0,"training_excluded":0,"review_sources":0}
        failures=[];selected=[];seen=set();captured=set()
        for path in sorted((directory/"media").rglob("manifest.json")):
            media=_read(path)
            if media.get("schema_version")!="camera_test_media_v1":continue
            if media.get("closed") is not True:raise ValueError("A round media recording is not closed")
            input_files.append({"path":str(path),"sha256":_sha(path.read_bytes())})
            for snapshot in media.get("snapshots",[]):
                counts["snapshot_records"]+=1
                try:
                    if snapshot.get("status")!="OK":raise ValueError("Snapshot was not saved successfully")
                    raw,pixels=_image(path,snapshot.get("original") or {})
                    _image(path,snapshot.get("comparison") or {})
                except (OSError,ValueError) as error:
                    counts["hash_failed"]+=1;failures.append({"reason":"snapshot_hash_or_decode_failure","detail":str(error),"manifest":str(path)})
                    continue
                try:key=_identity({**snapshot,"source_frame_sha256":snapshot["original"]["pixels_sha256"]})
                except (KeyError,ValueError):key=None
                if key is None or key not in operational or key in conflicts:
                    counts["unmatched_or_conflicting"]+=1;failures.append({"reason":"snapshot_not_matched_to_identical_raw_and_csv_predictions","frame_id":snapshot.get("frame_id")});continue
                captured.add(key)
                if key in seen:counts["duplicate_snapshot_sources"]+=1;continue
                seen.add(key)
                if key[-1] in excluded:
                    counts["training_excluded"]+=1;failures.append({"reason":"training_or_learning_dataset_source_excluded",
                        "source_frame_sha256":key[-1],"frame_id":key[1],"provenance":excluded[key[-1]]});continue
                selected.append((operational[key],raw,pixels.shape[:2],path,snapshot))
        counts["observations_without_saved_review_snapshot"]=len(set(operational)-captured)
        counts["review_sources"]=len(selected)
        if not selected:
            rounds.append({**row,"status":"no_eligible_saved_source_images","counts":counts,"exclusions":failures,"input_files":input_files});continue
        review=bundle/f"round_{header['round_number']:02d}_quick";(review/"originals").mkdir(parents=True)
        sources=[];candidates=[]
        for index,(observation,raw,size,path,snapshot) in enumerate(selected,1):
            identifier=f"F{index:02d}";name=f"originals/{identifier}.png";(review/name).write_bytes(raw)
            source={**{key:observation[key] for key in IDENTITY},"source_id":identifier,"image_path":name,
                "image_sha256":_sha(raw),"frame_width":size[1],"frame_height":size[0],
                "operational_raw_line_number":observation["raw_line_number"],"operational_raw_line_sha256":observation["raw_line_sha256"],
                "snapshot_manifest":str(path),"original_snapshot":deepcopy(snapshot)}
            sources.append(source);candidates.extend(_candidates(source,observation))
        manifest={"schema_version":REVIEW_VERSION,"created_at_utc":_stamp(),"review_method":METHOD,
            "sources":sources,"candidates":candidates,"same_frame_outputs_only":True,
            "candidate_deduplication":"same canonical class + exact same non-null source box only",
            "labels_are_model_suggestions_not_ground_truth":True,"input_evidence_files":input_files,
            "closed_loop_round_id":header["round_id"],"simulation":original.get("simulation",False),
            "not_class_blind":True,"sampling_scope":"all valid saved periodic source snapshots, not all video frames"}
        _write(review/"review_manifest.json",manifest)
        _write(review/"answers.json",{"schema_version":REVIEW_VERSION,"review_manifest_sha256":_sha((review/"review_manifest.json").read_bytes()),
                                     "answers":{},"frames":{},"audit":[]})
        load_review(review)
        rounds.append({**row,"status":"awaiting_independent_human_answers","review_directory":str(review),
            "counts":counts,"exclusions":failures,"input_files":input_files,"candidate_count":len(candidates),
            "unique_pixel_hashes":len({source['source_frame_sha256'] for source in sources})})
    result={"schema_version":VERSION,"experiment_directory":str(experiment),"created_at_utc":_stamp(),
        "simulation":original.get("simulation",False),"configured_rounds":original.get("round_count"),
        "sampling_scope":"All valid periodic saved source PNGs with identical actual raw-JSONL/CSV identity and prediction lists; not all video frames.",
        "training_excluded_hashes":excluded,"rounds":rounds,"accuracy":None,
        "human_answers_copied":False,"ground_truth_from_training_feedback":False,
        "new_api_calls":0,"training_started":False,"cross_environment_accuracy_claim":False}
    _write(bundle/"review_bundle.json",result)
    return {"directory":str(bundle),"manifest":str(bundle/"review_bundle.json"),"rounds":rounds,"accuracy":None,"new_api_calls":0}


def compare_completed_reviews(bundle_directory,output_parent=None):
    bundle=local_path(bundle_directory);manifest=_read(bundle/"review_bundle.json")
    if manifest.get("schema_version")!=VERSION:raise ValueError("Unsupported closed-loop review bundle")
    training=_training_sources(local_path(manifest["experiment_directory"]))
    rows=[]
    for item in manifest["rounds"]:
        row={"round_number":item["round_number"],"round_id":item["round_id"],"status":item["status"],
             "baseline_metrics":None,"enhanced_metrics":None,"gap_percentage_points":None,"accuracy":None}
        if not item.get("review_directory"):rows.append(row);continue
        directory,review,state=load_review(item["review_directory"])
        summaries=[frame_summary(directory,source["source_id"]) for source in review["sources"]]
        row.update(review_sources=len(summaries),complete_sources=sum(value["complete"] for value in summaries),
                   unanswered_candidates=sum(len(value["unanswered_candidate_ids"]) for value in summaries))
        newly_excluded=sorted({source["source_frame_sha256"] for source in review["sources"]}&set(training))
        if newly_excluded:
            row.update(status="training_exclusions_changed_reprepare_review",training_overlap_hashes=newly_excluded)
        elif not all(value["complete"] and not value["unanswered_candidate_ids"] for value in summaries):
            row["status"]="awaiting_all_human_target_answers_and_whole_frame_confirmation"
        else:
            scored=evaluate_review(directory,output_parent=local_path(output_parent) if output_parent else bundle/"evaluations")
            metrics=scored["metrics"];baseline=metrics["local_only"]["micro"];enhanced=metrics["hybrid_actual"]["micro"]
            row.update(status="scored_source_hidden_assisted_development_review",baseline_metrics=baseline,
                enhanced_metrics=enhanced,scored_frames={role:metrics[role]["scored_frames"] for role in metrics},evaluation_report=scored["report"],
                gap_percentage_points={key:100*(enhanced[key]-baseline[key]) if baseline and enhanced and baseline[key] is not None and enhanced[key] is not None else None
                                       for key in ("precision","recall","f1")})
        rows.append(row)
    parent=local_path(output_parent) if output_parent else bundle/"comparisons"
    output=parent/("three_round_comparison_"+uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    (output/".gitignore").write_text("*\n",encoding="utf-8")
    result={"schema_version":"camera_closed_loop_human_comparison_v1","review_bundle":str(bundle),
        "simulation":manifest.get("simulation",False),"rounds":rows,"accuracy":None,"monotonic_improvement_assumed":False,
        "all_rounds_scored":len(rows)==manifest.get("configured_rounds") and all(row["baseline_metrics"] is not None and row["enhanced_metrics"] is not None for row in rows),
        "scope":manifest["sampling_scope"],"training_exclusions_checked":True,"new_api_calls":0,"training_started":False,
        "limitations":["Source-hidden model suggestions assist human answers; this is not class-blind ground truth.",
            "A policy needs at least one correctly judged own target per class for TP; false targets cannot borrow another object's true class.",
            "Known learning/feedback sources are excluded. This does not prove remaining scenes or users are independent or unseen.",
            "Only saved and fully human-reviewed snapshots are scored; not the entire video. Uncertain references abstain.",
            "Training on small development data does not guarantee monotonic gains or cross-environment accuracy."]}
    _write(output/"summary.json",result)
    def number(value):return "待人工核对/不可评" if value is None else f"{value:.2f}"
    lines=["# 三轮闭环的人工核对结果","","仅评估保存的原图快照；训练/学习数据不当评估真值；未核对完成时不输出准确率。","",
           "| 轮次 | 状态 | V0 Precision % | 增强 Precision % | 差值 pp | V0 Recall % | 增强 Recall % | 差值 pp |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        base=row["baseline_metrics"] or {};enh=row["enhanced_metrics"] or {};gap=row["gap_percentage_points"] or {}
        values=[str(row["round_number"]),row["status"]]
        for metric in ("precision","recall"):
            values.extend((number(100*base[metric] if base.get(metric) is not None else None),
                           number(100*enh[metric] if enh.get(metric) is not None else None),number(gap.get(metric))))
        lines.append("| "+" | ".join(values)+" |")
    lines.extend(("","没有预设差距逐轮变大，也不能把本表当整个视频或跨环境80%准确率。看不清单列，完整候选与整图补漏确认后才评分。"))
    (output/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(output),"summary":str(output/"summary.json"),"report":str(output/"report_zh.md"),
            "rounds":rows,"accuracy":None,"all_rounds_scored":result["all_rounds_scored"]}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest="command",required=True)
    prepare=commands.add_parser("prepare");prepare.add_argument("experiment_directory");prepare.add_argument("--output-parent")
    compare=commands.add_parser("compare");compare.add_argument("bundle_directory");compare.add_argument("--output-parent")
    args=parser.parse_args(argv)
    value=prepare_round_reviews(args.experiment_directory,args.output_parent) if args.command=="prepare" else compare_completed_reviews(args.bundle_directory,args.output_parent)
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
