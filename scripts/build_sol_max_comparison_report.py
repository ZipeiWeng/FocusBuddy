"""Local-only final report orchestration for frozen-source Sol Max experiments.

Run after the paid worker has stopped. This script never reads a key, contacts
an API, starts a camera or changes the original trials, labels or billing ledger.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import reuse_review_targets
from scripts.aggregate_saved_verification_trial import aggregate_trial, _read_only_connection
from scripts.export_saved_verification_comparison import export_comparison
from scripts.plot_camera_comparison import plot


def _read(path):
    return json.loads(local_path(path).read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(local_path(path).read_bytes()).hexdigest()


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(rows)


def _identity(value):
    return tuple(value.get(k) for k in ("session_id", "frame_id", "sample_id", "source_frame_sha256"))


def _assert_idle(run):
    path = run / "execution_lock.sqlite3"
    if not path.exists():
        return
    connection = _read_only_connection(path)
    try:
        connection.execute("SELECT name FROM sqlite_master LIMIT 1").fetchall()
    except sqlite3.OperationalError as error:
        raise ValueError("The saved-frame worker is still active; finish it before building a final report") from error
    finally:
        connection.close()


def _assert_explicit_selected_provenance(run, plan):
    """A selected-source experiment cannot use legacy A-first inference."""
    ledgers=list(run.glob("budget_*.sqlite3"))
    if len(ledgers)!=1:raise ValueError("Exactly one existing Sol billing ledger is required")
    connection=_read_only_connection(ledgers[0])
    try:requests=connection.execute("SELECT request_id FROM requests").fetchall()
    finally:connection.close()
    allowed={_identity(source) for source in plan.get("selected_sources",[])}
    for (request_id,) in requests:
        path=run/"provider_results"/(request_id+"_source_provenance.json")
        if not path.is_file() or _identity(_read(path)) not in allowed:
            raise ValueError("Every selected-source Sol attempt requires its explicit original-frame provenance")


def _score(review):
    return _read(local_path(review["directory"]) / "scene_evaluation.json")


def _schemes(group):
    return (("Local YOLO + Hand ROI", _score(group["baseline"]), "local_only"),
            ("GPT-5.4", _score(group["baseline"]), "ai_corrected"),
            ("Terra Max", _score(group["terra"]), "ai_corrected"),
            ("Sol Max", _score(group["sol"]), "ai_corrected"))


def _metrics_rows(group, scope):
    rows = []
    local = _score(group["baseline"])["metrics"]["local_only"]["accuracy"]
    for model, score, policy in _schemes(group):
        metric = score["metrics"][policy]
        accuracy = metric["accuracy"]
        rows.append({"scope": scope, "scheme": model, "source_ids": ",".join(score["comparison_source_ids"]),
            "assessable_targets": metric["reviewed_count"], "correct": metric["correct"], "wrong_class": metric["wrong_class"],
            "unknown": metric["unknown_count"], "accuracy_percent": 100*accuracy if accuracy is not None else None,
            "improvement_vs_local_percentage_points": 100*(accuracy-local) if accuracy is not None and local is not None else None})
    return rows


def _per_class_rows(group, scope):
    output = []
    for model, score, policy in _schemes(group):
        rows = [row for row in score["rows"] if row["policy"] == policy]
        names = sorted({row["human_class"] for row in rows} | {row["predicted_class"] for row in rows if row["predicted_class"]})
        for name in names:
            truth_rows = [row for row in rows if row["human_class"] == name]
            output.append({"scope": scope, "scheme": model, "class_name": name,
                "human_targets": len(truth_rows), "correct": sum(row["correct"] for row in truth_rows),
                "wrong_class": sum(not row["correct"] and not row["unknown"] for row in truth_rows),
                "unknown": sum(row["unknown"] for row in truth_rows),
                "predicted_as_false_positive": sum(row["predicted_class"] == name and row["human_class"] != name for row in rows),
                "missed_or_wrong_false_negative": sum(row["false_negative"] for row in truth_rows)})
    return output


def _new_box_rows(group):
    output = []
    for scheme in ("terra", "sol"):
        review = _read(local_path(group[scheme]["directory"]) / "review_manifest.json")
        sources = {source["source_id"]: source for source in review["sources"]}
        for box in (review.get("target_reuse") or {}).get("new_ai_predictions_outside_frozen_targets", []):
            match = next((item for item in sources[box["source_id"]]["ai_observed_objects"]
                          if item.get("source_bbox_xyxy") == box["source_bbox_xyxy"]), {})
            output.append({"scheme": "Terra Max" if scheme == "terra" else "Sol Max", "source_id": box["source_id"],
                "object_class": box.get("object_class"), "candidate_class": box.get("candidate_class"),
                "bbox_xyxy_json": json.dumps(box["source_bbox_xyxy"]), "uncertainty": match.get("uncertainty"),
                "visibility": match.get("visibility"), "human_review_status": "NOT_REVIEWED_NOT_AUTOMATIC_FALSE_POSITIVE",
                "scored_in_frozen_denominator": False})
    return output


def _request_rows(audit, aggregate_directory, scheme):
    by_request = {record["request_id"]: record["event"] for record in _read(local_path(aggregate_directory)/"manifest.json")["records"]}
    source_ids = {_identity(source): source["source_id"] for source in audit["original_source_id_mapping"]}
    concurrency = {}
    for path in sorted(local_path(audit["run_directory"]).glob("run_metadata*.json")):
        metadata = _read(path)
        count = metadata.get("max_concurrent", 1)
        for item in metadata.get("new_results", []):
            if item.get("request_id"):
                concurrency[item["request_id"]] = count
    rows = []
    for attempt in audit["attempts"]:
        event = by_request.get(attempt["request_id"], {})
        result = event.get("result") or {}
        usage = attempt.get("usage") or {}
        usage = usage if isinstance(usage, dict) else {}
        details = usage.get("output_tokens_details") or {}
        input_details = usage.get("input_tokens_details") or {}
        complete = event.get("completed_structured_response") is True
        rows.append({"scheme": scheme, "source_id": source_ids[_identity(attempt)], "request_id": attempt["request_id"],
            "status": result.get("status", attempt["status"]), "original_provider_status": attempt["status"],
            "completed_structured_response": complete,
            "request_concurrency": concurrency.get(attempt["request_id"], 1),
            "outcome_kind": "image_or_object_uncertainty" if complete and result.get("status") in ("unknown", "ambiguous") else
                "completed" if complete else "api_unavailable_or_failed",
            "error_code": result.get("error_code") or attempt.get("error_code"), "latency_ms": result.get("latency_ms"),
            "input_tokens": usage.get("input_tokens"), "output_tokens": usage.get("output_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens") if isinstance(details, dict) else None,
            "cached_input_tokens": input_details.get("cached_tokens") if isinstance(input_details, dict) else None,
            "cache_write_tokens": input_details.get("cache_write_tokens") if isinstance(input_details, dict) else None,
            "cost_or_reservation_usd": attempt["budget_charge_usd"], "usage_cost_known": attempt["actual_cost_known"],
            "available_usage_estimated_cost_usd": attempt.get("estimated_cost_usd"),
            "provider_result_file_available": attempt["result_file_available"], "source_frame_sha256": attempt["source_frame_sha256"]})
    return rows


def _percentile(values, fraction):
    if not values:
        return None
    values = sorted(values); position = (len(values)-1)*fraction
    first = int(position); return values[first]+(values[min(first+1,len(values)-1)]-values[first])*(position-first)


def _latencies(requests, common_completed_sources=None):
    output = {}
    for scheme in ("Terra Max", "Sol Max"):
        rows = [row for row in requests if row["scheme"] == scheme and
            (common_completed_sources is None or row["source_id"] in common_completed_sources and row["completed_structured_response"] is True) and
            isinstance(row["latency_ms"], (int,float)) and not isinstance(row["latency_ms"],bool) and math.isfinite(row["latency_ms"])]
        values = [row["latency_ms"] for row in rows]
        output[scheme] = {"mean_ms":sum(values)/len(values) if values else None,
            "p95_ms":_percentile(values,.95),"available_count":len(values),
            "source_ids":[row["source_id"] for row in rows],
            "request_concurrency_by_source":{row["source_id"]:row.get("request_concurrency",1) for row in rows}}
    return output


def build_report(sol_run_directory, terra_analysis_manifest, output_parent=None, *, seconds_per_source=4., fps=10.):
    """Create all derived artifacts in NEW directories, after API work ends."""
    sol_run = local_path(sol_run_directory); terra_analysis_path = local_path(terra_analysis_manifest)
    _assert_idle(sol_run)
    plan = _read(sol_run / "run_plan.json")
    terra_analysis = _read(terra_analysis_path)
    if plan.get("profile") != "sol" or plan["settings"].get("reasoning_effort") != "max":
        raise ValueError("This report requires an explicitly prepared Sol Max run")
    _assert_explicit_selected_provenance(sol_run,plan)
    reference = local_path(terra_analysis["completed_baseline_review"]["directory"])
    reference_manifest = _read(reference / "review_manifest.json")
    original_trial = local_path(reference_manifest["trial_directory"])
    terra_aggregate = local_path(terra_analysis["aggregate"]["directory"])
    terra_audit = _read(local_path(terra_analysis["aggregate"]["audit"]))
    intended = list(plan.get("selected_source_ids") or [])
    if not intended or intended != terra_analysis["completed_terra_review"]["comparison_source_ids"]:
        raise ValueError("The Sol plan must use the same frozen source set as the Terra comparison")
    if plan["source_manifest_sha256"] != _sha(original_trial / "manifest.json"):
        raise ValueError("Sol and the reference no longer identify the same original trial")
    parent = local_path(output_parent if output_parent is not None else ROOT / "data/Camera/comparison_exports")
    output = parent / ("sol_max_analysis_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False); (output/".gitignore").write_text("*\n",encoding="utf-8")
    sol_aggregate = aggregate_trial(sol_run, output / "derived_trials")
    sol_audit = _read(sol_aggregate["audit"])
    attempted = [identifier for identifier in intended if identifier in sol_aggregate["attempted_source_ids"]]
    if set(attempted) != set(sol_aggregate["attempted_source_ids"]) or not attempted:
        raise ValueError("Sol attempts do not match the prepared frozen source subset")
    # Completion is transport/schema completion, not a confidence/accuracy filter.
    common = [identifier for identifier in intended if identifier in sol_aggregate["complete_source_ids"] and
              identifier in terra_audit["complete_source_ids"]]
    def group(source_ids, name):
        values = {}
        for key, trial in (("baseline",original_trial),("terra",terra_aggregate),("sol",local_path(sol_aggregate["directory"]))):
            values[key] = reuse_review_targets(reference, trial, output / "derived_reviews" / name / key,
                allow_source_subset=True, source_ids=source_ids)
        return values
    system = group(attempted, "all_attempted")
    quality = system if common == attempted else group(common, "common_completed") if common else None
    primary = quality or system
    exported = export_comparison(primary["baseline"]["directory"], primary["sol"]["directory"], output,
        comparison_model_label="Sol Max", comparison_model_slug="sol_max", seconds_per_source=seconds_per_source, fps=fps)
    primary_chart = plot(primary["baseline"]["directory"], output/"comparison_four_way.png",
                         primary["terra"]["directory"],primary["sol"]["directory"])
    system_chart = primary_chart if primary is system else plot(system["baseline"]["directory"],output/"system_all_attempted_four_way.png",
                                                               system["terra"]["directory"],system["sol"]["directory"])
    metric_rows = _metrics_rows(system,"all_sol_attempted_system_coverage")
    if quality is not None:
        metric_rows += _metrics_rows(quality,"common_completed_model_quality")
    _csv(output/"comparison_metrics.csv",list(metric_rows[0]),metric_rows)
    scope = "common_completed_model_quality" if quality else "all_sol_attempted_system_coverage"
    class_rows = _per_class_rows(primary,scope)
    _csv(output/"per_class_counts.csv",["scope","scheme","class_name","human_targets","correct","wrong_class","unknown",
         "predicted_as_false_positive","missed_or_wrong_false_negative"],class_rows)
    boxes = _new_box_rows(primary)
    _csv(output/"new_boxes_pending_review.csv",["scheme","source_id","object_class","candidate_class","bbox_xyxy_json",
         "uncertainty","visibility","human_review_status","scored_in_frozen_denominator"],boxes)
    requests = _request_rows(terra_audit,terra_aggregate,"Terra Max")+_request_rows(sol_audit,sol_aggregate["directory"],"Sol Max")
    _csv(output/"api_requests.csv",list(requests[0]),requests)
    report_copies=[]
    for key in ("baseline","terra","sol"):
        destination=output/("review_"+key);destination.mkdir()
        directory=local_path(primary[key]["directory"])
        for name in ("scene_report.md","scene_predictions.csv","scene_evaluation.json","label_transfer_audit.json"):
            shutil.copyfile(directory/name,destination/name)
            report_copies.append(str(destination/name))
    selected_scores = {name:score["metrics"][policy] for name,score,policy in _schemes(primary)}
    total = selected_scores["Local YOLO + Hand ROI"]["reviewed_count"]
    outcome_counts = {scheme:dict(Counter(row["outcome_kind"] for row in requests if row["scheme"]==scheme)) for scheme in ("Terra Max","Sol Max")}
    latency = _latencies(requests, common)
    lifetime_latency = _latencies(requests)
    control_audits = []
    for name in ("comparison_control_audit.json", "comparison_controls_all_sources.json"):
        source = sol_run/name
        if source.is_file():
            shutil.copyfile(source,output/name)
            control_audits.append({"path":str(output/name),"sha256":_sha(source),"copied_from":str(source)})
    provenance = {"schema_version":"sol_max_four_way_analysis_v1","created_at_utc":datetime.now(timezone.utc).isoformat(),
        "input_sol_run":str(sol_run),"input_sol_plan_sha256":_sha(sol_run/"run_plan.json"),
        "terra_analysis_manifest":str(terra_analysis_path),"terra_analysis_manifest_sha256":_sha(terra_analysis_path),
        "reference_review":str(reference),"human_labels_sha256":_sha(reference/"human_labels.json"),
        "original_candidate_count":len(reference_manifest["candidates"]),"intended_source_ids":intended,
        "common_completed_source_ids":common,"all_sol_attempted_source_ids":attempted,
        "full_intended_common_comparison_complete":common==intended,
        "aggregate":sol_aggregate,"all_attempted_reviews":system,"common_completed_reviews":quality,
        "export":exported,"four_way_chart":primary_chart,"system_chart":system_chart,"metrics":selected_scores,
        "outcome_counts":outcome_counts,"request_latency":latency,"common_completed_request_latency":latency,
        "lifetime_request_latency":lifetime_latency,"pending_new_box_count":len(boxes),
        "concurrency_timing_caveat":"Sol D ran alone; E/F/G may run concurrently with max_concurrent=3, while Terra ran serially. Per-request latency is descriptive; this is not a controlled serial-throughput or model-FPS comparison.",
        "request_payload_control_audits":control_audits,
        "requests_csv":str(output/"api_requests.csv"),"per_class_csv":str(output/"per_class_counts.csv"),
        "requests_csv_scope":"Terra Max and Sol Max lifetime saved-frame calls; original GPT-5.4 request evidence remains in its original trial",
        "review_copies":report_copies,"network_or_api_used_by_report_builder":False,"camera_opened":False,
        "originals_human_labels_and_historical_results_modified":False,"training_authorization":False,
        "scope":"same frozen reviewed targets; source-frame offline interpretation, not real-time adoption or full-scene mAP"}
    _write(output/"analysis_manifest.json",provenance)
    percentage=lambda value:"未评估" if value is None else f"{100*value:.2f}%"
    lines=["# FocusBuddy：Local / GPT-5.4 / Terra Max / Sol Max 对照", "",
        "已按完全相同的原始来源帧、候选框、人工标签和本地基线比较。报告生成器只读取本地已有结果，没有调用 API 或摄像头。", "",
        f"本次预定来源帧：{', '.join(intended)}；共同完整响应帧：{', '.join(common) or '无'}。"+
        ("已完成全部预定帧。" if common==intended else "当前为部分来源帧结果，不能称为完整四帧验收。"),
        f"主要表采用{'共同完整响应帧' if quality else '全部已尝试帧的系统覆盖范围'}，包含 {total} 条可判定的人工候选标注。原有 {len(reference_manifest['candidates'])} 个候选及完整人工标签继续保留。", "",
        "| 方案 | 正确 | 错误类别 | UNKNOWN | 同一候选集分类正确率 |",
        "| --- | ---: | ---: | ---: | ---: |"]
    for name,metric in selected_scores.items():
        lines.append(f"| {name} | {metric['correct']} | {metric['wrong_class']} | {metric['unknown_count']} | {percentage(metric['accuracy'])} |")
    sol_accuracy=selected_scores["Sol Max"]["accuracy"]
    if sol_accuracy is not None:
        for name in ("Local YOLO + Hand ROI","GPT-5.4","Terra Max"):
            other=selected_scores[name]["accuracy"]
            if other is not None:lines.append(f"Sol Max 相比 {name}：{100*(sol_accuracy-other):+.2f} 个百分点（限本表候选范围）。")
    lines += ["", "这里是已人工核对的冻结候选分类对照，不是整幅画面的检测准确率、完整召回率或 mAP。AI 标签仍是候选标签；两种原模型都漏掉的物体无法仅凭候选并集评估。", "",
        "## 系统可用性与模型判断分开报告", "",
        f"Sol 全部已尝试帧：{', '.join(attempted)}。`comparison_metrics.csv` 的 all_sol_attempted_system_coverage 包含失败帧；纳入的 API 失败、无响应或不完整响应保留为 UNKNOWN，没有被当成图像里没有物品。",
        "common_completed_model_quality 仅要求传输及结构化响应完整，不因模型回答 UNKNOWN、置信度低或答案错误而剔除。两者的分母不同，不能混为同一种提升。",
        "API 失败与图像／物体不确定分别统计："+json.dumps(outcome_counts,ensure_ascii=False), ""]
    for scheme,audit in (("Terra Max",terra_audit),("Sol Max",sol_audit)):
        lines.append(f"{scheme} 已启动 {audit['lifetime_started_calls']} 次请求；可获得费用估算／保守预留合计 US${audit['cost_or_conservative_reservations_usd']:.6f}，其中未确认实际用量的请求有 {len(audit['unknown_actual_cost_request_ids'])} 次。这不是账户账单金额。")
    lines += ["", "同一共同完整响应帧的 API 请求耗时（仅 source_id 在共同集合且完整返回的请求，毫秒）："+json.dumps(latency,ensure_ascii=False),
        "本次 Sol 的 D 单独执行，其余 E/F/G 使用最多 3 路并发；Terra 原试验为串行。因此这里只描述每个请求的延迟，不能据并发后的总墙钟时间声称串行吞吐率或模型 FPS 更高。每条请求的并发配置见 api_requests.csv。",
        "次要统计：全部生命周期请求的耗时（可能含网络失败或不完整响应，不作为同帧模型速度主对比）："+json.dumps(lifetime_latency,ensure_ascii=False), "",
        f"额外发现且未进入冻结候选集的框有 {len(boxes)} 条，见 new_boxes_pending_review.csv。它们没有自动当成误检、人工真值或训练样本。",
        "`per_class_counts.csv` 给出每种人工类别的正确、错误与缺失数量。类别归一化与 IoU 匹配规则来自复制的版本化评价 JSON，所有模型使用相同规则。", "",
        "## 保存内容", "",
        "对照 PNG 与 AVI 是同一原始来源帧的离线解释。AVI 每张停留若干秒，是静态轮播，绝不是连续实时录像；原来的实时录制视频保持不变。",
        f"静态轮播：{exported['slideshow']}",f"四方案图：{primary_chart}",
        "Terra Max 和 Sol Max 独立试验的完整请求／用量／错误记录：api_requests.csv；原 GPT-5.4 请求证据继续保留在原试验。同分母指标：comparison_metrics.csv；来源与标签哈希：analysis_manifest.json。", "",
        "没有修改原始 CSV、原始试验、人工标签、模型权重或付款设置，没有启动训练或额外收费调用。"]
    (output/"comparison_report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(output),"report":str(output/"comparison_report_zh.md"),"common_completed_source_ids":common,
        "full_comparison_complete":common==intended,"assessable_targets":total,"four_way_chart":primary_chart,
        "slideshow":exported["slideshow"],"requests_csv":str(output/"api_requests.csv"),"manifest":str(output/"analysis_manifest.json")}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sol-run-directory",required=True,type=Path)
    parser.add_argument("--terra-analysis-manifest",required=True,type=Path)
    parser.add_argument("--output-parent",type=Path)
    parser.add_argument("--seconds-per-source",type=float,default=4.)
    parser.add_argument("--fps",type=float,default=10.)
    args=parser.parse_args(argv)
    print(json.dumps(build_report(args.sol_run_directory,args.terra_analysis_manifest,args.output_parent,
        seconds_per_source=args.seconds_per_source,fps=args.fps),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
