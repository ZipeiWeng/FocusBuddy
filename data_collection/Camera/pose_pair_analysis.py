"""Same-joint disagreement and streaming summaries for the controlled Pose pair.

No camera, media, or filesystem I/O is performed here. Raw model differences,
reliability acceptance, and human-ground-truth accuracy are distinct measures.
Only scalar timing/displacement samples are retained for exact percentiles;
image pixels and complete landmark histories are never accumulated.
"""
from __future__ import annotations

from collections import Counter
import math
from numbers import Integral
import statistics
import time
from typing import Any, Mapping


JOINTS = {11: "left_shoulder", 12: "right_shoulder", 13: "left_elbow",
          14: "right_elbow", 15: "left_wrist", 16: "right_wrist"}
BRANCHES = ("full", "heavy")
SUCCESSFUL_INFERENCE = frozenset(("OK", "NO_POSE"))


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _dimensions(width: int, height: int) -> None:
    if any(not isinstance(value, Integral) or isinstance(value, bool) or value <= 0
           for value in (width, height)):
        raise ValueError("Positive integer source-image dimensions are required")


def _point(observation: Mapping[str, Any], identifier: int) -> Mapping[str, Any] | None:
    matches = [point for point in observation.get("landmarks") or () if
               point.get("pose_index", 0) == 0 and point.get("landmark_id") == identifier]
    # Duplicate IDs are ambiguous, not permission to silently choose one output.
    return matches[0] if len(matches) == 1 else None


def _position(observation: Mapping[str, Any], identifier: int, width: int, height: int,
              *, reliable: bool = False) -> list[float] | None:
    if observation.get("status") != "OK":
        return None
    point = _point(observation, identifier)
    if point is None or (reliable and not point.get("reliable", False)):
        return None
    # Derived analysis coordinates are authoritative when present. An explicit
    # None must never fall back to a rejected raw position.
    axes = ("analysis_x", "analysis_y") if reliable and (
        "analysis_x" in point or "analysis_y" in point) else ("x", "y")
    x, y = (_number(point.get(axis)) for axis in axes)
    if x is None or y is None or (reliable and not (0 <= x <= 1 and 0 <= y <= 1)):
        return None
    return [x * width, y * height]


def _distance(first: list[float] | None, second: list[float] | None) -> float | None:
    return None if first is None or second is None else math.hypot(first[0] - second[0], first[1] - second[1])


def disagreement_metrics(branches: Mapping[str, Any], width: int, height: int,
                         position_threshold_px: float = 20.0) -> dict[str, Any]:
    """Compare the same anatomical joint in original continuous pixel space.

    NO_POSE is a measured non-detection and may disagree with an accepted joint;
    ERROR/NOT_RUN/etc. are faults and never masquerade as model disagreement.
    Raw finite out-of-frame predictions are retained without clamping, while
    accepted filtered points must be in-frame. Raw and accepted distances are
    reported separately, including when both raw positions were rejected.
    """
    _dimensions(width, height)
    threshold = _number(position_threshold_px)
    if threshold is None or threshold < 0:
        raise ValueError("position_threshold_px must be finite and nonnegative")
    raw = {name: branches.get(name, {}).get("raw", {}) for name in BRANCHES}
    filtered = {name: branches.get(name, {}).get("filtered", {}) for name in BRANCHES}
    failures = [name for name in BRANCHES if raw[name].get("status") not in SUCCESSFUL_INFERENCE]
    joints, aggregate_reasons = [], []
    for identifier, name in JOINTS.items():
        positions = {branch: _position(raw[branch], identifier, width, height) for branch in BRANCHES}
        accepted = {branch: _position(filtered[branch], identifier, width, height, reliable=True)
                    for branch in BRANCHES}
        raw_distance = _distance(positions["full"], positions["heavy"])
        filtered_distance = _distance(accepted["full"], accepted["heavy"])
        mismatch = (accepted["full"] is not None) != (accepted["heavy"] is not None)
        raw_exceeded = raw_distance is not None and raw_distance > threshold
        filtered_exceeded = filtered_distance is not None and filtered_distance > threshold
        reasons = []
        if not failures:
            if raw_exceeded:
                reasons.append("raw_position_difference")
            if filtered_exceeded:
                reasons.append("accepted_position_difference")
            if mismatch:
                reasons.append("acceptance_mismatch")
        for reason in reasons:
            aggregate_reasons.append(name + ":" + reason)
        joints.append({"landmark_id": identifier, "landmark_name": name,
                       "full_raw_xy_px": positions["full"], "heavy_raw_xy_px": positions["heavy"],
                       "raw_distance_px": raw_distance, "filtered_distance_px": filtered_distance,
                       "full_accepted": accepted["full"] is not None,
                       "heavy_accepted": accepted["heavy"] is not None,
                       "acceptance_mismatch": mismatch,
                       "raw_threshold_exceeded": raw_exceeded,
                       "filtered_threshold_exceeded": filtered_exceeded,
                       "reasons": reasons})
    return {"position_threshold_px": threshold, "joints": joints,
            "trigger": bool(aggregate_reasons), "reasons": aggregate_reasons,
            "model_failures": failures, "difference_only_not_accuracy": True}


class CaptureGate:
    """A global screenshot cooldown/limit; call mark_saved only after success."""
    def __init__(self, interval_seconds: float = 5.0, max_captures: int = 50, *, clock=time.monotonic):
        interval = _number(interval_seconds)
        if interval is None or interval < 0:
            raise ValueError("interval_seconds must be finite and nonnegative")
        if not isinstance(max_captures, Integral) or isinstance(max_captures, bool) or max_captures < 0:
            raise ValueError("max_captures must be a nonnegative integer")
        self.interval_seconds, self.max_captures = interval, int(max_captures)
        self.saved_count, self._last_saved = 0, None
        self._clock = clock

    def _now(self, now):
        result = _number(self._clock() if now is None else now)
        if result is None:
            raise ValueError("A finite monotonic time is required")
        return result

    def allowed(self, now=None) -> bool:
        stamp = self._now(now)
        return self.saved_count < self.max_captures and (self._last_saved is None or
               stamp - self._last_saved >= self.interval_seconds)

    def mark_saved(self, now=None) -> None:
        stamp = self._now(now)
        if not self.allowed(stamp):
            raise ValueError("Screenshot cooldown or count limit has not cleared")
        self._last_saved = stamp
        self.saved_count += 1


def _distribution(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "mean": None, "median": None, "p95": None, "p99": None}
    return {"count": len(ordered), "mean": statistics.mean(ordered), "median": statistics.median(ordered),
            "p95": ordered[max(0, math.ceil(len(ordered) * .95) - 1)],
            "p99": ordered[max(0, math.ceil(len(ordered) * .99) - 1)]}


class PairSummary:
    """Consume frames without retaining images or complete prediction records.

    Per-joint all-source coverage includes missing ROI/model failures. Eligible
    coverage uses every frame planned for both branches, including failed model
    attempts. Neither is a ground-truth accuracy metric.
    """
    def __init__(self):
        self.total_samples = self.source_frames = self.eligible_frames = 0
        self.paired_success_frames = 0
        self._camera_status = Counter()
        self._roi_reasons = Counter()
        self._scenario_counts, self._eligible_scenarios = Counter(), Counter()
        self._sessions = set()
        self._seen = set()
        self._last_fps = {}
        self._pair_ms, self._shared_ms = [], []
        self._disagreement_frames = self._fault_frames = 0
        self._joint_disagreement = {name: Counter() for name in JOINTS.values()}
        self._raw_distance = {name: [] for name in JOINTS.values()}
        self._filtered_distance = {name: [] for name in JOINTS.values()}
        self._branches = {name: {"raw_status": Counter(), "filtered_status": Counter(),
            "inference_ms": [], "processing_ms": [], "complete_ms": [],
            "attempt_inference_ms": [], "attempt_processing_ms": [], "attempt_complete_ms": [],
            "paired_inference_ms": [], "paired_processing_ms": [], "paired_complete_ms": [],
            "raw_joint_count": Counter(), "accepted_joint_count": Counter(),
            "eligible_accepted_joint_count": Counter()} for name in BRANCHES}

    def add(self, frame: Mapping[str, Any]) -> None:
        session = str(frame.get("session_id", ""))
        frame_id = frame.get("frame_id")
        if frame_id is not None:
            key = (session, frame_id)
            if key in self._seen:
                raise ValueError("A session/frame may be summarized only once")
            self._seen.add(key)
        self._sessions.add(session)
        self.total_samples += 1
        camera_status = frame.get("camera_status", "UNKNOWN")
        self._camera_status[str(camera_status)] += 1
        source = camera_status == "CONNECTED" and frame_id is not None
        self.source_frames += source
        eligible = source and bool(frame.get("comparison_eligible", False))
        self.eligible_frames += eligible
        configuration = frame.get("config") or {}
        scenario = str(configuration.get("scenario") or "unlabelled")
        self._scenario_counts[scenario] += 1
        if eligible:
            self._eligible_scenarios[scenario] += 1
        crop = frame.get("shared_crop") or {}
        self._roi_reasons[str(crop.get("fallback_reason") or "none")] += 1
        fps = _number(frame.get("processing_fps"))
        if fps is not None and fps >= 0:
            self._last_fps[session] = fps
        for field, target in (("pair_processing_ms", self._pair_ms), ("shared_preprocess_ms", self._shared_ms)):
            value = _number(frame.get(field))
            if value is not None and value >= 0:
                target.append(value)
        branches = frame.get("branches") or {}
        paired_success = eligible and all(((branches.get(name) or {}).get("raw") or {}).get("status")
                                         in SUCCESSFUL_INFERENCE for name in BRANCHES)
        self.paired_success_frames += paired_success
        width, height = frame.get("frame_width"), frame.get("frame_height")
        for name, data in self._branches.items():
            branch = branches.get(name) or {}
            raw, filtered = branch.get("raw") or {}, branch.get("filtered") or {}
            data["raw_status"][str(raw.get("status", "NOT_RUN"))] += 1
            data["filtered_status"][str(filtered.get("status", "NOT_RUN"))] += 1
            for field in ("inference_ms", "processing_ms", "complete_ms"):
                value = _number(branch.get(field))
                if field == "complete_ms" and value is None:
                    shared, processing = _number(frame.get("shared_preprocess_ms")), _number(branch.get("processing_ms"))
                    value = shared + processing if shared is not None and processing is not None else None
                if value is not None and value >= 0 and eligible:
                    status = raw.get("status")
                    if status in SUCCESSFUL_INFERENCE:
                        data[field].append(value)
                    if status in SUCCESSFUL_INFERENCE or status == "ERROR":
                        data["attempt_" + field].append(value)
                    if paired_success:
                        data["paired_" + field].append(value)
            if source:
                _dimensions(width, height)
                for identifier, joint in JOINTS.items():
                    raw_xy = _position(raw, identifier, width, height)
                    # A raw in-frame coordinate is a returned hypothesis, not
                    # an accepted measurement or a correct localization.
                    raw_inside = raw_xy is not None and 0 <= raw_xy[0] <= width and 0 <= raw_xy[1] <= height
                    data["raw_joint_count"][joint] += bool(raw_inside)
                    accepted = _position(filtered, identifier, width, height, reliable=True) is not None
                    data["accepted_joint_count"][joint] += accepted
                    data["eligible_accepted_joint_count"][joint] += bool(eligible and accepted)
        disagreement = frame.get("disagreement") or {}
        if eligible:
            self._fault_frames += bool(disagreement.get("model_failures"))
            self._disagreement_frames += bool(disagreement.get("trigger"))
            for joint in disagreement.get("joints") or ():
                name = joint.get("landmark_name")
                if name not in self._joint_disagreement:
                    continue
                for reason in joint.get("reasons") or ():
                    self._joint_disagreement[name][str(reason)] += 1
                for key, target in (("raw_distance_px", self._raw_distance[name]),
                                    ("filtered_distance_px", self._filtered_distance[name])):
                    value = _number(joint.get(key))
                    if value is not None and value >= 0:
                        target.append(value)

    def to_dict(self, elapsed_seconds: float | None = None) -> dict[str, Any]:
        elapsed = _number(elapsed_seconds)
        if elapsed_seconds is not None and (elapsed is None or elapsed <= 0):
            raise ValueError("elapsed_seconds must be positive and finite")
        overall_fps = self.source_frames / elapsed if elapsed is not None else (
            next(iter(self._last_fps.values())) if len(self._sessions) == 1 and self._last_fps else None)
        rate_elapsed = elapsed if elapsed is not None else (
            self.source_frames / overall_fps if self.source_frames and overall_fps is not None and overall_fps > 0 else None)
        result = {"total_samples": self.total_samples, "source_frames": self.source_frames,
                  "eligible_frames": self.eligible_frames, "camera_status_counts": dict(self._camera_status),
                  "paired_success_frames": self.paired_success_frames,
                  "eligible_output_fps": self.eligible_frames / rate_elapsed if rate_elapsed else None,
                  "paired_success_output_fps": self.paired_success_frames / rate_elapsed if rate_elapsed else None,
                  "crop_fallback_counts": dict(self._roi_reasons), "session_count": len(self._sessions),
                  "scenario_counts": dict(self._scenario_counts),
                  "eligible_scenario_counts": dict(self._eligible_scenarios),
                  "overall_fps": overall_fps, "source_loop_fps": overall_fps,
                  "recorded_session_fps": dict(self._last_fps),
                  "fps_method": "source_frames_per_supplied_wall_elapsed" if elapsed is not None else
                                "last_recorded_cumulative_processing_fps_single_session_only",
                  "latency_percentile_method": "exact_nearest_rank",
                  "pair_processing_ms": _distribution(self._pair_ms),
                  "shared_preprocess_ms": _distribution(self._shared_ms),
                  "disagreement_frames": self._disagreement_frames,
                  "model_fault_frames": self._fault_frames, "branches": {}, "joints": {},
                  "ground_truth_accuracy": "not_measured_without_human_ground_truth"}
        for name, data in self._branches.items():
            result["branches"][name] = {"raw_status_counts": dict(data["raw_status"]),
                "filtered_status_counts": dict(data["filtered_status"]),
                "latency_ms": {key: _distribution(data[key + "_ms"]) for key in ("inference", "processing", "complete")},
                "paired_success_latency_ms": {key: _distribution(data["paired_" + key + "_ms"])
                    for key in ("inference", "processing", "complete")},
                "attempt_latency_ms": {key: _distribution(data["attempt_" + key + "_ms"])
                    for key in ("inference", "processing", "complete")},
                "joints": {joint: {
                    "raw_returned_count": data["raw_joint_count"][joint],
                    "accepted_count": data["accepted_joint_count"][joint],
                    "eligible_accepted_count": data["eligible_accepted_joint_count"][joint],
                    "source_frame_denominator": self.source_frames,
                    "eligible_frame_denominator": self.eligible_frames,
                    "source_frame_acceptance_rate": data["accepted_joint_count"][joint] / self.source_frames if self.source_frames else None,
                    "eligible_frame_acceptance_rate": data["eligible_accepted_joint_count"][joint] / self.eligible_frames if self.eligible_frames else None,
                } for joint in JOINTS.values()}}
        for name in JOINTS.values():
            result["joints"][name] = {"disagreement_counts": dict(self._joint_disagreement[name]),
                "raw_distance_px": _distribution(self._raw_distance[name]),
                "both_accepted_distance_px": _distribution(self._filtered_distance[name])}
        return result


def _format(value: Any, *, percent: bool = False) -> str:
    number = _number(value)
    return "未测量" if number is None else f"{number * 100:.1f}%" if percent else f"{number:.2f}"


def evaluate_pair_ground_truth(frames, annotations, error_threshold_px: float = 20.0):
    """Add explicit false-acceptance rates to the existing GT error/coverage.

    A false acceptance is an accepted visible point farther than the configured
    pixel tolerance, or an accepted point explicitly labelled occluded/outside.
    Its denominator is accepted points with certain human GT, not all frames.
    No accepted/certain GT denominator yields None, never a reassuring zero.
    Raw and reliable policies, per-joint/all-joint groups remain separate.
    """
    if __package__:
        from .pose_pair_logging import to_gt_frame
        from .pose_accuracy_benchmark import evaluate_predictions, latest_ground_truth
    else:
        from pose_pair_logging import to_gt_frame
        from pose_accuracy_benchmark import evaluate_predictions, latest_ground_truth
    threshold = _number(error_threshold_px)
    if threshold is None or threshold < 0:
        raise ValueError("error_threshold_px must be finite and nonnegative")
    converted = [to_gt_frame(frame) for frame in frames]
    annotations = list(annotations)
    for gt in annotations:
        for field in ("frame_id", "landmark_id", "revision", "frame_width", "frame_height"):
            value = _number(gt.get(field))
            minimum = 0 if field in ("frame_id", "landmark_id") else 1
            if value is None or int(value) != value or value < minimum:
                raise ValueError("Ground-truth " + field + " must be an integer in its valid range")
        if gt.get("visibility") == "visible":
            x, y = _number(gt.get("x_px")), _number(gt.get("y_px"))
            if x is None or y is None or not (0 <= x < float(gt["frame_width"]) and
                                              0 <= y < float(gt["frame_height"])):
                raise ValueError("Visible human GT requires finite in-frame pixel coordinates")
    rows = evaluate_predictions(converted, annotations)
    if not rows:
        return []
    # evaluate_predictions has already checked conflicting duplicate predictions,
    # per-frame experiment plans, GT revisions, dimensions and visibility labels.
    by_frame = {(str(frame["session_id"]), int(frame["frame_id"])): frame for frame in converted
                if frame.get("camera_status") == "CONNECTED" and frame.get("frame_id") is not None}
    additions = {}
    for gt in latest_ground_truth(annotations):
        if gt["visibility"] == "uncertain":
            continue
        frame = by_frame.get((str(gt["session_id"]), int(gt["frame_id"])))
        if frame is None:
            continue
        width, height, identifier = int(frame["frame_width"]), int(frame["frame_height"]), int(gt["landmark_id"])
        for variant, observation in frame["variants_json"].items():
            point = _point(observation, identifier)
            x = _number(point.get("x")) if point else None
            y = _number(point.get("y")) if point else None
            raw_accepted = (observation.get("status") == "OK" and x is not None and y is not None
                            and 0 <= x <= 1 and 0 <= y <= 1)
            for policy in ("raw", "reliable"):
                accepted = bool(raw_accepted and (policy == "raw" or point.get("reliable", False)))
                visible = gt["visibility"] == "visible"
                bad_visible = bool(accepted and visible and math.hypot(
                    x * width - float(gt["x_px"]), y * height - float(gt["y_px"])) > threshold)
                for joint in (identifier, -1):
                    counter = additions.setdefault((variant, policy, joint), Counter())
                    counter["accepted_certain_gt_count"] += accepted
                    counter["accepted_visible_count"] += bool(accepted and visible)
                    counter["accepted_visible_large_error_count"] += bad_visible
                    counter["false_accepted_count"] += bool(accepted and (not visible or bad_visible))
                    if gt["visibility"] in ("occluded", "out_of_frame"):
                        prefix = "occluded" if gt["visibility"] == "occluded" else "out_of_frame"
                        counter[prefix + "_gt_count"] += 1
                        counter["accepted_" + prefix + "_count"] += accepted
    for row in rows:
        counts = additions.get((row["variant"], row["policy"], row["landmark_id"]), Counter())
        fields = ("accepted_certain_gt_count", "accepted_visible_count", "accepted_visible_large_error_count",
                  "false_accepted_count", "occluded_gt_count", "accepted_occluded_count",
                  "out_of_frame_gt_count", "accepted_out_of_frame_count")
        row.update({field: counts[field] for field in fields})
        row["false_acceptance_error_threshold_px"] = threshold
        row["false_acceptance_rate"] = (counts["false_accepted_count"] / counts["accepted_certain_gt_count"]
                                        if counts["accepted_certain_gt_count"] else None)
        row["visible_large_error_acceptance_rate"] = (
            counts["accepted_visible_large_error_count"] / counts["accepted_visible_count"]
            if counts["accepted_visible_count"] else None)
        row["visible_large_error_per_visible_gt_rate"] = (
            counts["accepted_visible_large_error_count"] / row["visible_gt_count"]
            if row["visible_gt_count"] else None)
        row["occluded_acceptance_rate"] = (counts["accepted_occluded_count"] / counts["occluded_gt_count"]
                                          if counts["occluded_gt_count"] else None)
        row["out_of_frame_acceptance_rate"] = (
            counts["accepted_out_of_frame_count"] / counts["out_of_frame_gt_count"]
            if counts["out_of_frame_gt_count"] else None)
    return rows


def render_report(summary: Mapping[str, Any], gt_results=None) -> str:
    """Render an experiment report; raw differences never establish correctness."""
    lines = ["# Full／Heavy + 同一人物裁剪 + 相同可靠性规则", "",
             f"源图帧 {summary.get('source_frames', 0)}；有有效共享 ROI 的对照帧 {summary.get('eligible_frames', 0)}；"
             f"全部状态记录 {summary.get('total_samples', 0)}。", "",
             f"源帧处理循环 FPS：{_format(summary.get('overall_fps'))}；有效ROI处理输出 FPS："
             f"{_format(summary.get('eligible_output_fps'))}；双方成功匹配输出 FPS："
             f"{_format(summary.get('paired_success_output_fps'))}。两侧依次处理同一帧，"
             "这些是共同实验循环的输出速度，不是各方案单独运行的 FPS；无ROI跳过不算双方模型成功输出，"
             "没有用推理耗时倒数冒充实测速度。", "",
             "| 方案 | 双方成功匹配帧数 | 推理均值 ms | 推理 P95／P99 ms | 分支处理均值 ms | 完整处理均值 ms | 完整 P95／P99 ms |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in BRANCHES:
        latency = summary.get("branches", {}).get(name, {}).get("paired_success_latency_ms", {})
        infer, processing, complete = (latency.get(key, {}) for key in ("inference", "processing", "complete"))
        lines.append(f"| {name.title()} | {processing.get('count', 0)} | {_format(infer.get('mean'))} | {_format(infer.get('p95'))}／{_format(infer.get('p99'))} | "
                     f"{_format(processing.get('mean'))} | {_format(complete.get('mean'))} | "
                     f"{_format(complete.get('p95'))}／{_format(complete.get('p99'))} |")
    lines += ["", "完整处理耗时包含共享 YOLO／裁剪预处理加该分支的 Pose、回映及可靠性检查；"
              "共享部分只在实际双模型循环执行一次。此表只比较有效共享ROI且双方均实际运行返回 OK／NO_POSE 的匹配帧；"
              "NOT_RUN、无ROI和占位耗时不混入模型性能。单侧成功性能另存 latency_ms，含错误尝试另存 attempt_latency_ms。"
              "P95／P99 使用精确 nearest-rank；小样本的高分位不稳定。", "",
              "| 解剖关节 | Full 接受数／共享 ROI 帧 | Heavy 接受数／共享 ROI 帧 | Full 全源帧接受率 | Heavy 全源帧接受率 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for joint in JOINTS.values():
        values = {name: summary.get("branches", {}).get(name, {}).get("joints", {}).get(joint, {}) for name in BRANCHES}
        full, heavy = values["full"], values["heavy"]
        lines.append(f"| {joint} | {full.get('eligible_accepted_count', 0)}／{full.get('eligible_frame_denominator', 0)} | "
                     f"{heavy.get('eligible_accepted_count', 0)}／{heavy.get('eligible_frame_denominator', 0)} | "
                     f"{_format(full.get('source_frame_acceptance_rate'), percent=True)} | "
                     f"{_format(heavy.get('source_frame_acceptance_rate'), percent=True)} |")
    lines += ["", "以上是可靠层接受覆盖率，不是人工确认的定位准确率。无 ROI、未检出和模型失败没有从全部源帧分母中隐藏。", "",
              f"存在原始坐标／接受状态分歧的对照帧：{summary.get('disagreement_frames', 0)}；"
              f"对照中模型故障帧：{summary.get('model_fault_frames', 0)}。", "",
              "| 关节 | 原始坐标差均值／P95 px | 双方均接受时坐标差均值／P95 px | 接受不一致次数 |",
              "| --- | ---: | ---: | ---: |"]
    for name in JOINTS.values():
        values = summary.get("joints", {}).get(name, {})
        raw, accepted = values.get("raw_distance_px", {}), values.get("both_accepted_distance_px", {})
        lines.append(f"| {name} | {_format(raw.get('mean'))}／{_format(raw.get('p95'))} | "
                     f"{_format(accepted.get('mean'))}／{_format(accepted.get('p95'))} | "
                     f"{values.get('disagreement_counts', {}).get('acceptance_mismatch', 0)} |")
    lines += ["", "同一解剖关节的模型间差异仅表示分歧，不能证明哪侧正确。"
              "模型低 visibility 不是人工遮挡标签；没有 Ground Truth 时不判断遮挡点是否错误接受。", ""]
    gt_rows = list(gt_results or ())
    if not gt_rows:
        lines += ["## 人工 Ground Truth", "", "未取得匹配的人工标注：定位误差、可见关节覆盖率和遮挡错误接受率均未测量，不能声称准确率提高。"]
    else:
        lines += ["## 人工 Ground Truth", "", "误差只对人工标为可见且该策略接受的点计算；应与覆盖率同时阅读。"
                  "被遮挡／画外点的错误接受另计，不编造真实坐标。", "",
                  "| 方案 | 策略 | 关节 | 可见覆盖率 | 像素误差均值／P95 | 遮挡接受率 | 可见大误差接受率 | 全部错误接受率 |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in gt_rows:
            lines.append(f"| {row.get('variant', '')} | {row.get('policy', '')} | {row.get('landmark_name', '')} | "
                         f"{_format(row.get('coverage'), percent=True)} | "
                         f"{_format(row.get('mean_pixel_error'))}／{_format(row.get('p95_pixel_error'))} | "
                         f"{_format(row.get('occluded_acceptance_rate'), percent=True)} | "
                         f"{_format(row.get('visible_large_error_acceptance_rate'), percent=True)} | "
                         f"{_format(row.get('false_acceptance_rate'), percent=True)} |")
        thresholds = sorted({_number(row.get("false_acceptance_error_threshold_px")) for row in gt_rows
                             if _number(row.get("false_acceptance_error_threshold_px")) is not None})
        lines += ["", "raw 为原始坐标输出；reliable 为可靠层接受。"
                  f"可见大误差的像素阈值为 {thresholds or '未指定'} px。全部错误接受率="
                  "（接受但可见位置误差超过阈值 + 接受但人工标遮挡／画外）／所有具有确定GT的接受点；"
                  "可见大误差接受率的分母为接受的可见GT点，遮挡接受率的分母为全部遮挡GT点。"
                  "没有相应分母时显示未测量。选帧样本可能有选择偏差，不能据少量有利帧推断普遍准确度。"]
    lines += ["", "## 条件与异常", "", f"摄像头状态：{dict(summary.get('camera_status_counts', {}))}",
              f"共享 ROI 回退／跳过原因：{dict(summary.get('crop_fallback_counts', {}))}", "",
              f"场景提示标签记录数：{dict(summary.get('scenario_counts', {}))}；"
              "提示标签不等于人工确认动作已经完成。", "",
              f"实验配置：{dict(summary.get('experiment_config', {}))}", "",
              "本报告不进行 Activity Recognition、Task Relevance 或行为正确性判断。", ""]
    return "\n".join(lines)
