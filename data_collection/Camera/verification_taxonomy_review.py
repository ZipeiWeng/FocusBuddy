"""Versioned category projection of existing human answers and predictions.

Never changes original reviews, images, raw model outputs or model weights.
This is a change of category granularity, not a recognition-training result.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class, label_zh, taxonomy_definition
    from .verification_scene_review import _read_review, _source_pixels, _predictions, _iou, _write, _stamp, normalize_class
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class, label_zh, taxonomy_definition
    from verification_scene_review import _read_review, _source_pixels, _predictions, _iou, _write, _stamp, normalize_class


def _canonical(name):
    if name is None:
        return None
    original = normalize_class(name)
    return original if original in ("uncertain", "no_object") else canonical_class(name)


def _failed(source):
    return bool(source.get("ai_status") in ("error", "unavailable") or source.get("ai_error_code") or
                source.get("ai_response_reason") in ("incomplete_response", "model_refusal", "invalid_structured_response", "request_cancelled"))


def prepare_box_review(reference_review, *, output_parent=None):
    """Prefill USER class answers for training-box review, never test ground truth."""
    if __package__:
        from .verification_independent_review import create_dataset
    else:
        from verification_independent_review import create_dataset
    reference, review = _read_review(reference_review)
    labels = json.loads((reference / "human_labels.json").read_text(encoding="utf-8"))["labels"]
    sources = {s["source_id"]: s for s in review["sources"]}
    candidates = {c["candidate_id"]: c for c in review["candidates"]}
    prepared = []
    # Validate all original answers before creating or copying any images.
    for identifier, label in labels.items():
        target = candidates.get(identifier)
        if target is None:
            raise ValueError("Human answer has no source candidate")
        source = sources[target["source_id"]]
        if (label.get("source") != "human" or label.get("source_image_sha256") != source["image_sha256"] or
                label.get("source_frame_sha256") != source["source_frame_sha256"] or label.get("bbox_xyxy") != target["bbox_xyxy"]):
            raise ValueError("Human label provenance mismatch")
        name = _canonical(label.get("object_name") or label["label"])
        visibility = "uncertain" if name == "uncertain" else "no_object" if name == "no_object" else "visible"
        prepared.append((source["source_id"], {"object_id": "pending_" + identifier,
            "candidate_id": identifier, "bbox_xyxy": list(target["bbox_xyxy"]),
            "class_name": name if visibility == "visible" else None, "visibility": visibility,
            "reviewer": "pending_human_box_review", "bbox_reviewed": False,
            "original_class_reviewer": label.get("reviewer"), "raw_user_name": label.get("object_name") or label["label"],
            "taxonomy_version": TAXONOMY_VERSION, "updated_at_utc": _stamp()}))
    result = create_dataset(reference, source_ids=list(sources), output_parent=output_parent)
    directory = local_path(result["directory"])
    value = json.loads((directory / "independent_ground_truth.json").read_text(encoding="utf-8"))
    for source in value["sources"]:
        source["objects"] = [item for source_id, item in prepared if source_id == source["source_id"]]
    value.update(purpose="training_box_review", taxonomy_version=TAXONOMY_VERSION,
        annotation_method="human_class_answers_on_unverified_candidate_boxes_pending_review",
        bbox_review_required=True, eligible_for_independent_test_evaluation=False)
    _write(directory / "independent_ground_truth.json", value)
    return {"directory": str(directory), "frames": len(sources), "prefilled_user_answers": len(prepared),
            "complete_frames": 0, "training_started": False}


def derive_review(reference_review, models=None, *, output_parent=None, source_ids=None, match_iou=.3):
    """Project both sides equally, with the original class-blind matching rule."""
    if isinstance(match_iou, bool) or not isinstance(match_iou, (int, float)) or not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in (0,1]")
    reference, review = _read_review(reference_review)
    original_bytes = (reference / "human_labels.json").read_bytes()
    original = json.loads(original_bytes)
    sources = {s["source_id"]: s for s in review["sources"]}
    candidates = {c["candidate_id"]: c for c in review["candidates"]}
    selected = list(source_ids or review.get("comparison_source_ids") or sources)
    if not selected or len(set(selected)) != len(selected) or not set(selected).issubset(sources):
        raise ValueError("Select distinct existing source IDs")
    for source in sources.values():
        _source_pixels(reference, source)
    mapped = {}
    for identifier, label in original.get("labels", {}).items():
        target = candidates.get(identifier)
        if target is None:
            raise ValueError("Human label has no original candidate")
        source = sources[target["source_id"]]
        if (label.get("source") != "human" or label.get("source_image_sha256") != source["image_sha256"] or
                label.get("source_frame_sha256") != source["source_frame_sha256"] or label.get("bbox_xyxy") != target["bbox_xyxy"]):
            raise ValueError("Human label provenance mismatch")
        name = label.get("object_name") or label["label"]
        canonical = _canonical(name)
        mapped[identifier] = {**deepcopy(label), "raw_label": label["label"], "raw_object_name": name,
            "label": canonical, "object_name": label_zh(canonical), "taxonomy_version": TAXONOMY_VERSION,
            "source_id": target["source_id"], "session_id": source.get("session_id"),
            "frame_id": source["frame_id"], "sample_id": source.get("sample_id"),
            "bbox_verified": label.get("bbox_verified") is True,
            "annotation_complete": source.get("manual_ground_truth_complete") is True,
            "derivation": "user_requested_category_projection_not_new_box_review"}
    if not mapped:
        raise ValueError("No original human answers to project")
    models = models or {"Local": (reference, "local_only"), "AI": (reference, "ai_corrected")}
    metrics, rows = {}, []
    for model, (model_directory, policy) in models.items():
        if policy not in ("local_only", "ai_corrected", "recorded_live"):
            raise ValueError("Unknown prediction policy")
        model_directory, model_review = _read_review(model_directory)
        model_sources = {s["source_id"]: s for s in model_review["sources"]}
        model_candidates = {c["candidate_id"]: c for c in model_review["candidates"]}
        for source_id in selected:
            left, right = sources[source_id], model_sources.get(source_id, {})
            if any(left.get(key) != right.get(key) for key in ("session_id", "frame_id", "sample_id", "source_frame_sha256", "image_sha256")):
                raise ValueError("Models must use exactly the same original frames")
            _source_pixels(model_directory, right)
        counts = Counter()
        for identifier, label in mapped.items():
            source_id = label["source_id"]
            if source_id not in selected:
                continue
            target = candidates[identifier]
            if model_candidates.get(identifier, {}).get("bbox_xyxy") != target["bbox_xyxy"]:
                raise ValueError("Models must use the same frozen candidate boxes")
            truth = label["label"]
            if truth == "uncertain":
                counts["human_uncertain_excluded"] += 1
                continue
            source = model_sources[source_id]
            predictions = [] if policy != "local_only" and _failed(source) else _predictions(source, policy)
            choices = [(p, _iou(p["bbox_xyxy"], target["bbox_xyxy"])) for p in predictions]
            choices = [(p, overlap) for p, overlap in choices if overlap >= match_iou]
            matched = max(choices, key=lambda item: (item[1], item[0]["score"]), default=None)
            prediction = matched[0] if matched else {}
            raw = prediction.get("class_name") if prediction.get("accepted") else None
            predicted = _canonical(raw)
            correct = predicted is not None and predicted == truth
            positive = truth != "no_object"
            counts["reviewed_candidates"] += 1
            counts["positive_candidates" if positive else "negative_candidates"] += 1
            counts["correct"] += correct
            if positive:
                counts["positive_correct"] += correct
                counts["positive_unknown"] += predicted is None
                counts["positive_wrong"] += predicted is not None and not correct
            else:
                counts["negative_false_positive"] += predicted is not None and not correct
                counts["negative_abstention"] += predicted is None
            rows.append({"model": model, "policy": policy, "candidate_id": identifier, "source_id": source_id,
                "frame_id": label["frame_id"], "raw_human_class": label["raw_object_name"],
                "human_class": truth, "human_label_zh": label["object_name"], "raw_predicted_class": raw,
                "predicted_class": predicted, "predicted_label_zh": label_zh(predicted) if predicted else None,
                "correct": correct, "unknown": predicted is None, "matched_iou": matched[1] if matched else None,
                "taxonomy_version": TAXONOMY_VERSION})
        positives = counts["positive_candidates"]
        accepted = counts["positive_correct"] + counts["positive_wrong"] + counts["negative_false_positive"]
        metrics[model] = {**counts, "policy": policy,
            "positive_candidate_correct_rate": counts["positive_correct"] / positives if positives else None,
            "reviewed_candidate_precision": counts["positive_correct"] / accepted if accepted else None,
            "unknown_positive_rate": counts["positive_unknown"] / positives if positives else None,
            "all_candidate_correct_rate": counts["correct"] / counts["reviewed_candidates"] if counts["reviewed_candidates"] else None}
    parent = local_path(output_parent) if output_parent else reference.parent / "taxonomy_reviews"
    output = parent / ("taxonomy_" + _stamp().replace(":", "").replace("+", "_") + "_" + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    provenance = {"schema_version": "camera_taxonomy_review_v1", "taxonomy_version": TAXONOMY_VERSION,
        "created_at_utc": _stamp(), "reference_review": str(reference),
        "original_human_labels_sha256": hashlib.sha256(original_bytes).hexdigest(),
        "original_review_sha256": hashlib.sha256((reference / "review_manifest.json").read_bytes()).hexdigest(),
        "source_ids": selected, "match_iou": match_iou,
        "classification_matching_rule": "highest_iou_then_confidence_class_independent_v2",
        "metric_scope": "same_frozen_candidate_new_category_granularity_not_new_recognition",
        "trained": False, "new_api_requests": 0, "original_files_modified": False}
    _write(output / "mapped_human_labels.json", {**provenance, "labels": mapped})
    _write(output / "taxonomy.json", taxonomy_definition())
    _write(output / "evaluation.json", {**provenance, "metrics": metrics, "rows": rows})
    if rows:
        with (output / "taxonomy_predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    lines = ["# 固定类别后的同源候选对照", "", "显示器合并电脑、电视及电脑屏幕；手机/平板不合并；相机不区分型号；键盘/鼠标独立。",
        "原始人工答案、框、模型响应和旧报告均保留；本目录是新类别规则的派生结果。", "",
        "**这是类别口径统一，不是训练或新识别结果；分数变化不能称为模型准确率提升。**",
        "原候选来自模型框，并非完整人工真实框；重复候选仍有统计局限。无物品区域上的 UNKNOWN 不计为正确的无物品判断。", "",
        "| 方案 | 有物品候选 | 正确 | 错类 | UNKNOWN | 正确比例 | 负例误报 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, result in metrics.items():
        rate = result["positive_candidate_correct_rate"]
        lines.append(f"| {name} | {result.get('positive_candidates', 0)} | {result.get('positive_correct', 0)} | {result.get('positive_wrong', 0)} | {result.get('positive_unknown', 0)} | {rate:.1%} | {result.get('negative_false_positive', 0)} |" if rate is not None else f"| {name} | 0 | 0 | 0 | 0 | 未评价 | 0 |")
    lines += ["", "人工只确认类别的答案不会自动升级为已验证边框或完整训练图。", "后续新视频应与训练视频按采集时段隔离，并对训练前后两套方案使用完全相同的新帧和同一类别规则。"]
    (output / "report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"directory": str(output), "mapped_labels": len(mapped), **provenance, "metrics": metrics}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_review", type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--source-id", action="append", dest="source_ids")
    parser.add_argument("--model", action="append", help="NAME=POLICY=REVIEW_DIRECTORY")
    parser.add_argument("--match-iou", type=float, default=.3)
    parser.add_argument("--prepare-box-review", action="store_true",
                        help="Copy original frames and prefill existing human class answers for explicit training-box review")
    args = parser.parse_args(argv)
    if args.prepare_box_review:
        print(json.dumps(prepare_box_review(args.reference_review, output_parent=args.output_parent), ensure_ascii=True, indent=2))
        return
    models = None
    if args.model:
        models = {}
        for item in args.model:
            name, policy, path = item.split("=", 2)
            if not name or name in models:
                parser.error("Model labels must be nonempty and unique")
            models[name] = (path, policy)
    result = derive_review(args.reference_review, models, output_parent=args.output_parent,
                           source_ids=args.source_ids, match_iou=args.match_iou)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
