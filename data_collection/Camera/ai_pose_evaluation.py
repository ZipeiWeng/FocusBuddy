"""Evaluate paired Pose outputs against independent, UNVERIFIED AI references.

This module never calls an API or reads camera pixels. AI labels are not written
to the human Ground Truth files, and rejected/uncertain references never acquire
fabricated coordinates. Distances are reference disagreements, not verified
localization accuracy. Input records are never mutated.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
import math
from numbers import Integral
from pathlib import Path
import statistics
from typing import Any, Mapping
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


SCHEMA_VERSION = "ai_pose_reference_evaluation_v1"
REFERENCE_SOURCE = "ai_unverified"
JOINTS = {11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
          14: "right_elbow", 15: "left_wrist", 16: "right_wrist"}
MODELS = ("full", "heavy")
POLICIES = ("raw", "filtered")
VISIBILITIES = frozenset(("visible", "occluded", "uncertain", "out_of_frame"))
PROVENANCE_FIELDS = ("annotation_id", "revision", "model", "response_id", "prompt_version",
                     "image_sha256", "annotated_at_utc", "provider")
COMMON_FIELDS = ["schema_version", "reference_source", "not_human_ground_truth"]
METRIC_FIELDS = COMMON_FIELDS + [
    "model_key", "policy", "landmark_id", "landmark_name", "sample_joint_count",
    "eligible_sample_joint_count", "ineligible_pair_joint_count",
    "usable_ai_reference_count", "unusable_ai_reference_count", "covered_reference_count",
    "missing_reference_count", "reference_coverage", "model_missing_visible_count",
    "raw_coordinate_returned_count", "prediction_accepted_count", "out_of_frame_prediction_count",
    "pixel_error_count", "mean_pixel_error", "median_pixel_error", "p95_pixel_error", "max_pixel_error",
    "possible_reasonable_rejection_count", "visible_large_reference_disagreement_count",
    "accepted_against_ai_nonvisible_count", "accepted_certain_ai_reference_count",
    "accepted_reference_disagreement_count", "accepted_reference_disagreement_rate",
]
PER_JOINT_FIELDS = COMMON_FIELDS + [
    "sample_id", "session_id", "frame_id", "timestamp_utc", "scenario_prompt", "comparison_eligible", "model_key", "policy",
    "landmark_id", "landmark_name", "ai_annotation_status", "ai_model", "ai_response_id", "ai_prompt_version",
    "ai_visibility", "ai_confidence", "ai_reference_usable", "ai_reference_reasons_json",
    "reference_x_px", "reference_y_px", "ai_reason", "pose_status", "prediction_returned",
    "prediction_in_frame", "prediction_accepted", "prediction_x_px", "prediction_y_px",
    "raw_x_px", "raw_y_px", "model_visibility", "model_presence", "filtered_status",
    "pixel_error", "missing_visible_reference", "possible_reasonable_rejection",
    "accepted_reference_disagreement", "model_reasons_json",
]
REVIEW_FIELDS = COMMON_FIELDS + [
    "sample_id", "session_id", "frame_id", "timestamp_utc", "scenario_prompt", "comparison_eligible", "image_path", "image_sha256",
    "landmark_id", "landmark_name", "review_reasons_json", "ai_visibility", "ai_confidence",
    "ai_reason", "ai_model", "ai_response_id", "ai_prompt_version", "full_raw_error_px", "heavy_raw_error_px",
    "full_heavy_raw_distance_px", "full_filtered_accepted", "heavy_filtered_accepted",
]


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    number = _number(value)
    if number is None or int(number) != number or number < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))
    return int(number)


def _common() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "reference_source": REFERENCE_SOURCE,
            "not_human_ground_truth": True}


def _point(observation: Mapping[str, Any], identifier: int) -> tuple[dict[str, Any] | None, bool]:
    points = [point for point in observation.get("landmarks") or () if isinstance(point, dict)
              and point.get("pose_index", 0) == 0 and point.get("landmark_id") == identifier]
    return (points[0], False) if len(points) == 1 else (None, len(points) > 1)


def _prediction(observation, identifier, width, height, *, filtered=False):
    point, duplicate = _point(observation, identifier)
    status = observation.get("status", "NOT_RUN")
    x = _number(point.get("x")) if point else None
    y = _number(point.get("y")) if point else None
    raw_returned = status == "OK" and x is not None and y is not None
    # Even an ERROR response may carry coordinates. Preserve those values as
    # source evidence, while the status below forbids using them as predictions.
    raw_xy = [x * width, y * height] if x is not None and y is not None else None
    if filtered:
        axes = ("analysis_x", "analysis_y") if point and (
            "analysis_x" in point or "analysis_y" in point) else ("x", "y")
        px = _number(point.get(axes[0])) if point else None
        py = _number(point.get(axes[1])) if point else None
        returned = status == "OK" and point is not None and px is not None and py is not None
        inside = bool(returned and 0 <= px < 1 and 0 <= py < 1)
        accepted = bool(inside and point.get("reliable", False))
        xy = [px * width, py * height] if accepted else None
    else:
        returned = raw_returned
        inside = bool(returned and 0 <= x < 1 and 0 <= y < 1)
        accepted = inside
        # Keep the distance of a finite out-of-frame hypothesis visible, rather
        # than clamping or hiding a potentially large raw localization error.
        xy = raw_xy if raw_returned else None
    return {"point": point, "duplicate": duplicate, "status": status, "returned": returned,
            "in_frame": inside, "accepted": accepted, "xy": xy, "raw_xy": raw_xy}


def _annotation_reference(annotation, identifier, width, height, min_confidence):
    status = annotation.get("status", "missing")
    candidates = []
    for point in annotation.get("joints") or ():
        if not isinstance(point, dict):
            continue
        value = _number(point.get("landmark_id"))
        if value is not None and int(value) == value and int(value) == identifier:
            candidates.append(point)
    reasons = []
    if status != "ok":
        reasons.append("ai_annotation_" + ("missing" if status == "missing" else "error"))
    if not candidates:
        reasons.append("ai_joint_missing")
    elif len(candidates) > 1:
        reasons.append("ai_duplicate_joint_id")
    point = candidates[0] if len(candidates) == 1 else {}
    visibility = point.get("visibility", "uncertain")
    if visibility not in VISIBILITIES:
        reasons.append("ai_invalid_visibility")
        visibility = "uncertain"
    confidence = _number(point.get("confidence"))
    confidence_valid = confidence is not None and 0 <= confidence <= 1
    if not confidence_valid:
        reasons.append("ai_confidence_missing_or_invalid")
        confidence = None
    elif confidence < min_confidence:
        reasons.append("ai_low_confidence")
    if point.get("landmark_name") not in (None, JOINTS[identifier]):
        reasons.append("ai_landmark_identity_mismatch")
    if (annotation.get("left_right_uncertain") or annotation.get("anatomical_sides_uncertain")
            or annotation.get("anatomical_sides_unambiguous") is False):
        reasons.append("ai_anatomical_identity_uncertain")
    x, y = _number(point.get("x_px")), _number(point.get("y_px"))
    if visibility != "visible":
        reasons.append("ai_" + visibility)
        if point.get("x_px") is not None or point.get("y_px") is not None:
            reasons.append("ai_nonvisible_coordinates_rejected")
    elif x is None or y is None:
        reasons.append("ai_visible_coordinates_missing")
    elif not (0 <= x < width and 0 <= y < height):
        reasons.append("ai_coordinates_out_of_frame")
    usable = not reasons
    # Visibility classification can be an uncertain reference too. It is never
    # used for a coordinate error, and low-confidence classification is excluded
    # from the accepted-reference-disagreement denominator.
    nonvisible_confident = (status == "ok" and len(candidates) == 1 and
        visibility in ("occluded", "out_of_frame") and confidence_valid and
        confidence >= min_confidence and
        not any(reason in reasons for reason in ("ai_landmark_identity_mismatch",
            "ai_anatomical_identity_uncertain", "ai_nonvisible_coordinates_rejected")))
    return {"visibility": visibility, "confidence": confidence, "usable": usable,
            "x": x if usable else None, "y": y if usable else None,
            "reasons": sorted(set(reasons)), "reason": str(point.get("reason", "")),
            "nonvisible_confident": nonvisible_confident}


def _annotations_by_sample(annotations):
    result = {}
    for source in annotations:
        if not isinstance(source, dict) or not isinstance(source.get("sample_id"), str) or not source["sample_id"]:
            raise ValueError("Each AI annotation requires a nonempty sample_id")
        item = deepcopy(source)
        key = item["sample_id"]
        revision = _integer(item.get("revision", 1), "AI annotation revision", 1)
        item["revision"] = revision
        if key in result:
            prior = result[key]
            if revision == prior["revision"] and item != prior:
                raise ValueError("Conflicting AI annotations for the same sample and revision")
            if revision < prior["revision"]:
                continue
        result[key] = item
    return result


def _blank_group(model, policy, identifier):
    return {**_common(), "model_key": model, "policy": policy, "landmark_id": identifier,
        "landmark_name": JOINTS.get(identifier, "all_reference_joints"), "sample_joint_count": 0,
        "eligible_sample_joint_count": 0, "ineligible_pair_joint_count": 0,
        "usable_ai_reference_count": 0, "unusable_ai_reference_count": 0, "covered_reference_count": 0,
        "missing_reference_count": 0, "model_missing_visible_count": 0, "raw_coordinate_returned_count": 0,
        "prediction_accepted_count": 0, "out_of_frame_prediction_count": 0,
        "possible_reasonable_rejection_count": 0, "visible_large_reference_disagreement_count": 0,
        "accepted_against_ai_nonvisible_count": 0, "accepted_certain_ai_reference_count": 0,
        "accepted_reference_disagreement_count": 0, "_errors": []}


def evaluate_samples(samples, annotations, *, pixel_threshold=20, min_ai_confidence=.7) -> dict[str, Any]:
    """Compare independent AI references with raw and accepted paired outputs.

    AI reference coordinates must be visible, confident, finite, in-frame and
    anatomically unambiguous. Raw finite out-of-frame predictions retain their
    distance but do not count as valid output coverage. Filtered distances only
    use accepted analysis coordinates. Nothing is described as human truth.
    """
    threshold, minimum = _number(pixel_threshold), _number(min_ai_confidence)
    if threshold is None or threshold < 0 or minimum is None or not 0 <= minimum <= 1:
        raise ValueError("Pixel threshold must be nonnegative and AI confidence must be in [0,1]")
    samples = list(samples)
    annotation_map = _annotations_by_sample(annotations)
    groups = {(model, policy, identifier): _blank_group(model, policy, identifier)
              for model in MODELS for policy in POLICIES for identifier in (*JOINTS, -1)}
    details, reviews, provenance = [], [], []
    seen, source_ids = set(), set()
    scenarios, annotation_statuses, unavailable_causes = Counter(), Counter(), Counter()
    usable_count = 0
    eligible_reference_count = 0
    ineligible_samples = 0
    for sample in samples:
        sample_id = sample.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError("Samples need unique, nonempty sample_id values")
        seen.add(sample_id)
        width = _integer(sample.get("width", sample.get("frame_width")), "sample width", 1)
        height = _integer(sample.get("height", sample.get("frame_height")), "sample height", 1)
        pair = sample.get("pair_frame") or {}
        if not isinstance(pair, dict):
            raise ValueError("pair_frame must be a dictionary")
        session_id = sample.get("session_id", pair.get("session_id"))
        frame_id = sample.get("frame_id", pair.get("frame_id"))
        if session_id is not None and frame_id is not None:
            source_key = (str(session_id), _integer(frame_id, "source frame_id"))
            if source_key in source_ids:
                raise ValueError("A source session/frame cannot be evaluated twice under different sample IDs")
            source_ids.add(source_key)
        for key, value in (("session_id", session_id), ("frame_id", frame_id)):
            if key in pair and value is not None and pair[key] != value:
                raise ValueError("AI sample and paired prediction disagree on " + key)
        if pair.get("frame_width", width) != width or pair.get("frame_height", height) != height:
            raise ValueError("Sample dimensions do not match paired predictions")
        if (sample.get("timestamp_utc") is not None and pair.get("timestamp_utc") is not None
                and sample["timestamp_utc"] != pair["timestamp_utc"]):
            raise ValueError("AI sample and paired prediction disagree on timestamp_utc")
        comparison_eligible = pair.get("comparison_eligible") is not False
        ineligible_samples += not comparison_eligible
        annotation = annotation_map.get(sample_id, {"sample_id": sample_id, "status": "missing"})
        if annotation.get("image_sha256") and sample.get("image_sha256") and annotation["image_sha256"] != sample["image_sha256"]:
            raise ValueError("AI reference image hash does not match selected raw sample")
        annotation_statuses[str(annotation.get("status", "missing"))] += 1
        scenario = str(sample.get("scenario_prompt") or "unlabelled")
        scenarios[scenario] += 1
        provenance.append({"sample_id": sample_id, "status": annotation.get("status", "missing"),
                           "source_image_sha256": sample.get("image_sha256"),
                           "source_session_id": session_id, "source_frame_id": frame_id,
                           **{field: annotation.get(field) for field in PROVENANCE_FIELDS}})
        context = {"sample_id": sample_id, "session_id": session_id, "frame_id": frame_id,
            "timestamp_utc": sample.get("timestamp_utc", pair.get("timestamp_utc")), "scenario_prompt": scenario,
            "comparison_eligible": comparison_eligible,
            "ai_model": annotation.get("model"), "ai_response_id": annotation.get("response_id"),
            "ai_prompt_version": annotation.get("prompt_version")}
        branches = pair.get("branches") or {}
        for identifier, name in JOINTS.items():
            reference = _annotation_reference(annotation, identifier, width, height, minimum)
            usable_count += reference["usable"]
            eligible_reference_count += bool(comparison_eligible and reference["usable"])
            unavailable_causes.update(reference["reasons"])
            reasons = set(reference["reasons"])
            if not comparison_eligible:
                reasons.add("shared_person_roi_unavailable")
            values = {}
            for model in MODELS:
                branch = branches.get(model) or {}
                raw_observation = branch.get("raw") or {"status": "NOT_RUN", "landmarks": []}
                filtered_observation = branch.get("filtered") or {"status": "NOT_RUN", "landmarks": []}
                raw = _prediction(raw_observation, identifier, width, height)
                filtered = _prediction(filtered_observation, identifier, width, height, filtered=True)
                filtered_source_reasons = []
                if raw["status"] != "OK":
                    filtered_source_reasons.append("filtered_source_raw_not_successful")
                if (raw_observation.get("timestamp_ms") is not None and
                        filtered_observation.get("timestamp_ms") is not None and
                        raw_observation["timestamp_ms"] != filtered_observation["timestamp_ms"]):
                    filtered_source_reasons.append("filtered_source_timestamp_mismatch")
                if filtered_source_reasons:
                    # Do not evaluate a cached/stale successful filter result
                    # against a failed or different-frame raw inference.
                    filtered.update(status="INVALID_SOURCE",returned=False,in_frame=False,accepted=False,xy=None)
                    reasons.update(model + "_" + reason for reason in filtered_source_reasons)
                raw_error = (math.hypot(raw["xy"][0] - reference["x"], raw["xy"][1] - reference["y"])
                             if comparison_eligible and reference["usable"] and raw["xy"] is not None else None)
                possible_rejection = bool(not filtered_source_reasons and comparison_eligible and reference["usable"] and raw["in_frame"] and raw_error is not None
                                          and raw_error <= threshold and not filtered["accepted"])
                values[model] = {"raw": raw, "filtered": filtered, "raw_error": raw_error}
                if raw["duplicate"] or filtered["duplicate"]:
                    reasons.add(model + "_duplicate_landmark_identity")
                if raw["status"] not in ("OK", "NO_POSE"):
                    reasons.add(model + "_model_not_successful")
                if comparison_eligible and reference["usable"] and not raw["returned"]:
                    reasons.add(model + "_missing_visible_ai_reference")
                if raw_error is not None and raw_error > threshold:
                    reasons.add(model + "_raw_far_from_ai_reference")
                if possible_rejection:
                    reasons.add(model + "_possible_reasonable_joint_rejected")
                for policy, prediction in (("raw", raw), ("filtered", filtered)):
                    error = (math.hypot(prediction["xy"][0] - reference["x"], prediction["xy"][1] - reference["y"])
                             if comparison_eligible and reference["usable"] and prediction["xy"] is not None else None)
                    large_accepted = bool(comparison_eligible and reference["usable"] and prediction["accepted"]
                                          and error is not None and error > threshold)
                    against_nonvisible = bool(comparison_eligible and reference["nonvisible_confident"] and prediction["accepted"])
                    accepted_disagreement = large_accepted or against_nonvisible
                    if policy == "filtered" and large_accepted:
                        reasons.add(model + "_filtered_far_from_ai_reference")
                    if policy == "filtered" and against_nonvisible:
                        reasons.add(model + "_accepted_ai_" + reference["visibility"] + "_reference")
                    point = prediction["point"] or {}
                    detail = {**_common(), **context, "model_key": model, "policy": policy,
                        "landmark_id": identifier, "landmark_name": name,
                        "ai_annotation_status": annotation.get("status", "missing"),
                        "ai_visibility": reference["visibility"], "ai_confidence": reference["confidence"],
                        "ai_reference_usable": reference["usable"],
                        "ai_reference_reasons_json": reference["reasons"],
                        "reference_x_px": reference["x"], "reference_y_px": reference["y"], "ai_reason": reference["reason"],
                        "pose_status": prediction["status"], "prediction_returned": prediction["returned"],
                        "prediction_in_frame": prediction["in_frame"], "prediction_accepted": prediction["accepted"],
                        "prediction_x_px": prediction["xy"][0] if prediction["xy"] else None,
                        "prediction_y_px": prediction["xy"][1] if prediction["xy"] else None,
                        "raw_x_px": raw["raw_xy"][0] if raw["raw_xy"] else None,
                        "raw_y_px": raw["raw_xy"][1] if raw["raw_xy"] else None,
                        "model_visibility": _number(point.get("visibility")), "model_presence": _number(point.get("presence")),
                        "filtered_status": ("INVALID_SOURCE" if filtered_source_reasons else
                            (filtered["point"] or {}).get("reliability_status", "UNKNOWN")),
                        "pixel_error": error, "missing_visible_reference": bool(comparison_eligible and reference["usable"] and not prediction["accepted"]),
                        "possible_reasonable_rejection": possible_rejection if policy == "filtered" else False,
                        "accepted_reference_disagreement": accepted_disagreement,
                        "model_reasons_json": list(point.get("reliability_reasons") or ()) +
                            (filtered_source_reasons if policy == "filtered" else [])}
                    details.append(detail)
                    for aggregate_id in (identifier, -1):
                        group = groups[(model, policy, aggregate_id)]
                        group["sample_joint_count"] += 1
                        if not comparison_eligible:
                            group["ineligible_pair_joint_count"] += 1
                            continue
                        group["eligible_sample_joint_count"] += 1
                        group["usable_ai_reference_count"] += reference["usable"]
                        group["unusable_ai_reference_count"] += not reference["usable"]
                        group["covered_reference_count"] += bool(reference["usable"] and prediction["accepted"])
                        group["missing_reference_count"] += detail["missing_visible_reference"]
                        group["model_missing_visible_count"] += bool(reference["usable"] and not raw["returned"])
                        group["raw_coordinate_returned_count"] += raw["returned"]
                        group["prediction_accepted_count"] += prediction["accepted"]
                        group["out_of_frame_prediction_count"] += bool(prediction["returned"] and not prediction["in_frame"])
                        group["possible_reasonable_rejection_count"] += detail["possible_reasonable_rejection"]
                        group["visible_large_reference_disagreement_count"] += large_accepted
                        group["accepted_against_ai_nonvisible_count"] += against_nonvisible
                        group["accepted_certain_ai_reference_count"] += bool(prediction["accepted"] and (
                            reference["usable"] or reference["nonvisible_confident"]))
                        group["accepted_reference_disagreement_count"] += accepted_disagreement
                        if error is not None:
                            group["_errors"].append(error)
            distance = (math.dist(values["full"]["raw"]["xy"], values["heavy"]["raw"]["xy"])
                        if values["full"]["raw"]["xy"] is not None and values["heavy"]["raw"]["xy"] is not None else None)
            if distance is not None and distance > threshold:
                reasons.add("full_heavy_raw_position_disagreement")
            if reasons:
                reviews.append({**_common(), **context, "image_path": str(sample.get("image_path", "")),
                    "image_sha256": sample.get("image_sha256"), "landmark_id": identifier,
                    "landmark_name": name, "review_reasons_json": sorted(reasons),
                    "ai_visibility": reference["visibility"], "ai_confidence": reference["confidence"],
                    "ai_reason": reference["reason"], "full_raw_error_px": values["full"]["raw_error"],
                    "heavy_raw_error_px": values["heavy"]["raw_error"], "full_heavy_raw_distance_px": distance,
                    "full_filtered_accepted": values["full"]["filtered"]["accepted"],
                    "heavy_filtered_accepted": values["heavy"]["filtered"]["accepted"]})
    metrics = []
    for group in groups.values():
        errors = sorted(group.pop("_errors"))
        denominator = group["usable_ai_reference_count"]
        accepted = group["accepted_certain_ai_reference_count"]
        group.update(reference_coverage=group["covered_reference_count"] / denominator if denominator else None,
            pixel_error_count=len(errors), mean_pixel_error=statistics.mean(errors) if errors else None,
            median_pixel_error=statistics.median(errors) if errors else None,
            p95_pixel_error=errors[max(0, math.ceil(.95 * len(errors))-1)] if errors else None,
            max_pixel_error=max(errors) if errors else None,
            accepted_reference_disagreement_rate=group["accepted_reference_disagreement_count"] / accepted if accepted else None)
        metrics.append(group)
    return {**_common(), "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "evaluation_status": ("ai_reference_comparison_only" if eligible_reference_count else
            "not_evaluated_no_eligible_paired_predictions" if usable_count else "not_evaluated_no_usable_ai_coordinates"),
        "config": {"pixel_threshold": threshold, "min_ai_confidence": minimum,
            "coordinate_definition": "original_image_continuous_pixels_x_times_width_y_times_height",
            "raw_error_policy": "all_finite_raw_coordinates_including_out_of_frame_without_clamping",
            "filtered_error_policy": "only_accepted_finite_in_frame_analysis_coordinates",
            "visibility_definition": "AI assessment, not independently verified occlusion ground truth"},
        "sample_count": len(samples), "scenario_prompt_counts": dict(scenarios),
        "ineligible_paired_sample_count": ineligible_samples,
        "eligible_ai_reference_joint_count": eligible_reference_count,
        "representative_sample_range": [20, 30], "sample_count_below_requested_range": len(samples) < 20,
        "usable_ai_reference_joint_count": usable_count,
        "unavailable_ai_reference_joint_count": len(samples) * len(JOINTS) - usable_count,
        "unavailable_ai_reference_reason_counts": dict(unavailable_causes),
        "annotation_status_counts": dict(annotation_statuses), "annotation_provenance": provenance,
        "ignored_annotation_count": len(set(annotation_map) - seen),
        "metrics": metrics, "per_joint": details, "review": reviews,
        "review_sample_count": len({row["sample_id"] for row in reviews}), "review_item_count": len(reviews),
        "limitations": ["AI labels are unverified reference labels, not human Ground Truth.",
            "AI confidence is self-reported and is not a calibrated correctness probability.",
            "Scenario prompts are not automatic confirmation of actions performed.",
            "Frames explicitly marked comparison_eligible=false retain raw evidence but are excluded from metric denominators and errors.",
            "AI-uncertain, low-confidence, occluded or invalid coordinates are excluded from coordinate errors.",
            "A lower reference error with lower coverage does not establish better real-world accuracy."]}


def _display(value, *, rate=False):
    number = _number(value)
    return "未评估" if number is None else (f"{number*100:.1f}%" if rate else f"{number:.2f}")


def render_report(results) -> str:
    lines = ["# AI-Assisted Pose Annotation & Evaluation：未验证 AI 参考标签", "",
        "**AI 标注只是参考，不是经过人工验证的 Ground Truth；本报告不能证明真实定位准确率提高。**", "",
        f"选帧 {results['sample_count']} 张；AI 可见且有效参考 {results['usable_ai_reference_joint_count']} 个；"
        f"其中可比帧参考 {results['eligible_ai_reference_joint_count']} 个；AI 坐标不可用 {results['unavailable_ai_reference_joint_count']} 个。",
        f"不可比帧 {results['ineligible_paired_sample_count']} 张，仅保留原始证据，不计入误差或覆盖率分母。",
        f"待人工复核 {results['review_sample_count']} 张／{results['review_item_count']} 个关节条目。", ""]
    if results.get("sample_count_below_requested_range"):
        lines += ["选帧数少于要求的约20–30张；不能把这组样本描述为已满足代表性覆盖。", ""]
    lines += ["| 方案 | 输出 | AI可见参考数 | 有效覆盖率 | 参考像素距离均值／P95 | 可能合理但被过滤拒绝 | 已接受的AI参考分歧 |",
              "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for metric in results["metrics"]:
        if metric["landmark_id"] != -1:
            continue
        lines.append(f"| {metric['model_key'].title()} | {metric['policy']} | {metric['usable_ai_reference_count']} | "
            f"{_display(metric['reference_coverage'],rate=True)} | {_display(metric['mean_pixel_error'])}／{_display(metric['p95_pixel_error'])} | "
            f"{metric['possible_reasonable_rejection_count']} | {metric['accepted_reference_disagreement_count']} |")
    lines += ["", "覆盖率分母只含可比帧中 AI 标为可见、置信度达标且坐标有效的关节；"
        "明确标记 comparison_eligible=false 的帧不计入定位指标。原始结果保留有限越界坐标的距离，"
        "但越界点不计有效覆盖；过滤后距离只使用已接受的分析坐标。缺失点和过滤拒绝分别保留。",
        "“可能合理但被拒绝”指原始预测距可用AI参考不超过门限却被过滤器拒绝；"
        "“已接受的AI参考分歧”指已接受点与AI可见参考相距超门限，或AI较确定地标为遮挡／画外。"
        "它们都是复核线索，不是已确认的算法错误。", "", "## 分关节参考比较", "",
        "| 方案 | 输出 | 人体自身关节 | 可用AI参考 | 覆盖率 | 距离均值／P95 px | 缺失／拒绝 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for metric in results["metrics"]:
        if metric["landmark_id"] == -1:
            continue
        lines.append(f"| {metric['model_key'].title()} | {metric['policy']} | {metric['landmark_name']} | "
            f"{metric['usable_ai_reference_count']} | {_display(metric['reference_coverage'],rate=True)} | "
            f"{_display(metric['mean_pixel_error'])}／{_display(metric['p95_pixel_error'])} | {metric['missing_reference_count']} |")
    lines += ["", "## 无法评估与待复核", "",
        "AI不可用原因计数：" + json.dumps(results["unavailable_ai_reference_reason_counts"],ensure_ascii=False),
        "场景提示计数：" + json.dumps(results["scenario_prompt_counts"],ensure_ascii=False),
        "场景标签来自采集提示，不独立证明动作已完成；缺少场景或近重复画面仍需要检查。",
        "逐样本／关节的坐标、分数、过滤状态、AI模型／提示版本和response_id见独立CSV与JSON；"
        "review CSV列出不确定标签、较大分歧、缺失结果和疑似合理拒绝。", "",
        "## 方法与限制", "",
        "参数：" + json.dumps(results["config"],ensure_ascii=False),
        "AI遮挡／人体左右判断也可能出错。AI不确定坐标统一保持空，不补零、不按MediaPipe结果修正参考标签。",
        "AI confidence为模型自报分数，并非经校准的正确概率；门限只是保守排除条件。",
        "没有人工复核时，仅可比较与AI参考的一致程度，不能称为严格真实定位准确率。",
        "本模块不调用网络，不读取画面，不写入或修改人工Ground Truth、现有Pose Benchmark或历史CSV。"]
    return "\n".join(lines) + "\n"


def write_evaluation(output_dir, results):
    """Write a unique independent reference report; never append to old GT."""
    if results.get("reference_source") != REFERENCE_SOURCE or results.get("not_human_ground_truth") is not True:
        raise ValueError("Only explicitly unverified AI reference results may be written here")
    payload = json.dumps(results,ensure_ascii=False,allow_nan=False,indent=2)
    directory = local_path(output_dir)
    identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:10]
    prefix = "ai_pose_reference_" + identifier
    paths = {"metrics":directory/(prefix+"_metrics.csv"), "per_joint":directory/(prefix+"_per_joint.csv"),
             "review":directory/(prefix+"_review.csv"), "summary_json":directory/(prefix+"_summary.json"),
             "report":directory/(prefix+"_report.md")}
    directory.mkdir(parents=True,exist_ok=True)
    for name, fields, rows in (("metrics",METRIC_FIELDS,results["metrics"]),
                              ("per_joint",PER_JOINT_FIELDS,results["per_joint"]),
                              ("review",REVIEW_FIELDS,results["review"])):
        with paths[name].open("x",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="raise")
            writer.writeheader()
            for source in rows:
                row={key:(json.dumps(value,ensure_ascii=False,allow_nan=False) if isinstance(value,(list,dict)) else value)
                     for key,value in source.items()}
                writer.writerow(row)
    with paths["summary_json"].open("x",encoding="utf-8") as stream:
        stream.write(payload)
    with paths["report"].open("x",encoding="utf-8") as stream:
        stream.write(render_report(results))
    return paths
