"""Read-only quality checks for explicitly reviewed training bounding boxes.

Overlap flags are requests for human review, not proof of duplicate objects.
This module never removes annotations, confirms a frame, trains or calls AI.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from .verification_scene_review import _box, _iou, _source_pixels, _stamp, _write
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from verification_scene_review import _box, _iou, _source_pixels, _stamp, _write


def _time(value):
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def _human(value):
    return isinstance(value, str) and bool(value.strip()) and not value.startswith("pending_")


def audit_box_review(directory):
    directory = local_path(directory)
    data = (directory / "independent_ground_truth.json").read_bytes()
    review = json.loads(data)
    if (review.get("schema_version") != "independent_object_ground_truth_v1" or
            review.get("purpose") != "training_box_review" or
            review.get("taxonomy_version") != TAXONOMY_VERSION):
        raise ValueError("Expected a versioned, fixed-category human training box review")
    if not isinstance(review.get("sources"), list) or not review["sources"]:
        raise ValueError("Review must contain source images")
    identifiers = [s.get("source_id") for s in review["sources"]]
    if any(not isinstance(s, str) or not s for s in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError("Source identities must be present and unique")
    result = []
    for source in review["sources"]:
        issues = []
        def issue(code, object_ids=(), **details):
            issues.append({"code": code, "object_ids": list(object_ids), **details})
        integrity_valid = True
        try:
            pixels = _source_pixels(directory, source)
            if pixels.shape[:2] != (source["frame_height"], source["frame_width"]):
                raise ValueError("Original pixel dimensions disagree")
            if not source.get("session_id") or source.get("frame_id") is None or not source.get("sample_id"):
                raise ValueError("Original frame/session identity missing")
        except (OSError, KeyError, ValueError) as error:
            integrity_valid = False
            issue("SOURCE_INTEGRITY_ERROR", detail=str(error))
        complete = source.get("complete") is True
        confirmed_at = _time(source.get("completeness_at_utc"))
        if not complete:
            issue("FRAME_NOT_CONFIRMED")
        elif not confirmed_at or not _human(source.get("completeness_reviewer")):
            issue("INVALID_HUMAN_PROVENANCE", detail="Frame confirmation needs reviewer and timezone-aware timestamp")
        objects = source.get("objects", [])
        if not isinstance(objects, list):
            issue("INVALID_BOX", detail="Objects must be a list")
            objects = []
        seen, visible = set(), []
        for obj in objects:
            identifier = obj.get("object_id")
            if not isinstance(identifier, str) or not identifier or identifier in seen:
                issue("INVALID_HUMAN_PROVENANCE", [str(identifier)], detail="Object IDs must be unique")
            seen.add(identifier)
            box = _box(obj.get("bbox_xyxy"), (source.get("frame_width", 0), source.get("frame_height", 0)))
            if box is None:
                issue("INVALID_BOX", [identifier])
            visibility = obj.get("visibility")
            if visibility not in ("visible", "occluded", "uncertain", "no_object"):
                issue("INVALID_HUMAN_PROVENANCE", [identifier], detail="Unsupported visibility")
            if visibility in ("occluded", "uncertain"):
                issue("UNRESOLVED_REGION", [identifier], visibility=visibility)
            if visibility != "visible":
                continue
            try:
                name = canonical_class(obj.get("class_name"))
                if name in (None, "uncertain", "no_object"):
                    raise ValueError("Visible objects need a concrete class")
            except ValueError:
                issue("INVALID_HUMAN_PROVENANCE", [identifier], detail="Invalid visible class")
                name = None
            edited_at, checked_at = _time(obj.get("updated_at_utc")), _time(obj.get("bbox_reviewed_at_utc"))
            if obj.get("bbox_reviewed") is not True or not _human(obj.get("reviewer")):
                issue("UNREVIEWED_VISIBLE_BOX", [identifier])
            elif (not edited_at or not checked_at or checked_at < edited_at or
                  (complete and confirmed_at and (edited_at > confirmed_at or
                   (checked_at-confirmed_at).total_seconds() > 1 or
                   obj.get("reviewer") != source.get("completeness_reviewer")))):
                issue("INVALID_HUMAN_PROVENANCE", [identifier], detail="Confirmation is missing or predates a box edit/review")
            if box and name:
                visible.append((identifier, name, box))
        for index, (first_id, first_name, first_box) in enumerate(visible):
            for second_id, second_name, second_box in visible[index+1:]:
                if first_name != second_name:
                    continue
                overlap = _iou(first_box, second_box)
                intersection = max(0., min(first_box[2], second_box[2])-max(first_box[0], second_box[0])) * max(
                    0., min(first_box[3], second_box[3])-max(first_box[1], second_box[1]))
                smaller = min((first_box[2]-first_box[0])*(first_box[3]-first_box[1]),
                              (second_box[2]-second_box[0])*(second_box[3]-second_box[1]))
                containment = intersection / smaller
                if overlap >= .5 or containment >= .85:
                    issue("POSSIBLE_DUPLICATE_OBJECT", [first_id, second_id], class_name=first_name,
                          iou=overlap, smaller_box_overlap=containment)
        metadata_ok = not any(i["code"] != "UNRESOLVED_REGION" for i in issues)
        result.append({"source_id": source["source_id"], "session_id": source.get("session_id"),
            "frame_id": source.get("frame_id"), "complete": complete, "integrity_valid": integrity_valid,
            "object_count": len(objects), "visible_count": len(visible), "issues": issues,
            "metadata_import_eligible": metadata_ok, "training_export_eligible": metadata_ok and not issues})
    counts = Counter(i["code"] for source in result for i in source["issues"])
    return {"schema_version": "verification_box_audit_v1", "created_at_utc": _stamp(),
        "review_directory": str(directory), "review_sha256": hashlib.sha256(data).hexdigest(),
        "taxonomy_version": TAXONOMY_VERSION, "sources": result,
        "summary": {"frames": len(result), "confirmed_frames": sum(s["complete"] for s in result),
            "metadata_import_eligible_frames": sum(s["metadata_import_eligible"] for s in result),
            "training_export_eligible_frames": sum(s["training_export_eligible"] for s in result),
            "issue_counts": dict(counts)},
        "overlap_rule": {"same_canonical_class": True, "minimum_iou": .5, "minimum_smaller_box_overlap": .85},
        "annotations_modified": False, "training_started": False, "api_calls": 0,
        "limitations": ["Overlap is a review flag, not proof of duplicate physical objects.",
            "Uncertain/occluded regions need a supported ignore policy before YOLO training export.",
            "Human-assisted training labels are not independent held-out test ground truth."]}


def write_report(directory, output_parent=None):
    result = audit_box_review(directory)
    parent = local_path(output_parent) if output_parent else local_path(directory) / "quality_reports"
    output = parent / ("quality_" + uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    _write(output / "box_review_quality.json", result)
    lines = ["人工边框核对检查", "", "检查仅报告问题；没有删除、修正或自动确认任何标注。", "",
        "| 图片 | 完整确认 | 剩余事项 |", "| --- | --- | --- |"]
    translations = {"FRAME_NOT_CONFIRMED": "尚未确认整帧完整", "UNREVIEWED_VISIBLE_BOX": "候选框尚未人工确认",
        "POSSIBLE_DUPLICATE_OBJECT": "疑似重复框", "UNRESOLVED_REGION": "保留的遮挡/不确定区域",
        "INVALID_BOX": "无效边框", "INVALID_HUMAN_PROVENANCE": "审核记录待检查",
        "SOURCE_INTEGRITY_ERROR": "原图完整性异常"}
    for source in result["sources"]:
        summary = Counter(i["code"] for i in source["issues"])
        text = "；".join(f"{translations.get(k,k)} ×{v}" for k,v in summary.items()) or "无"
        lines.append(f"| {source['source_id']} | {'是' if source['complete'] else '否'} | {text} |")
    lines += ["", "疑似重复框（需要看原图判断；不会自动删除）：", ""]
    for source in result["sources"]:
        for issue in source["issues"]:
            if issue["code"] == "POSSIBLE_DUPLICATE_OBJECT":
                lines.append(f"- {source['source_id']}：{' / '.join(issue['object_ids'])}，{issue['class_name']}，IoU={issue['iou']:.3f}。")
    lines += ["", "本批仍需独立采集会话用于验证/测试，不能将相邻帧随机分到训练和测试集。",
        "遮挡/不确定区域保持原状，当前普通 YOLO 导出尚不支持 ignore，相关帧暂不进入训练。"]
    (output / "report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"directory": str(output), **result}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory")
    parser.add_argument("--output-parent")
    args = parser.parse_args(argv)
    print(json.dumps(write_report(args.directory, args.output_parent), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
