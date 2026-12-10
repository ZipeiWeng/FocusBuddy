"""Replay recorded metadata through pure question rules; never open media/devices.

Historical candidates are compared with a counterfactual, not with actual new
speech, recognition, labels or training. Model/Pose outputs are not recomputed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.local_question_fallback import LocalQuestionFallback
from data_collection.Camera.voice_interaction_gate import InteractionQuestionGate, SOURCE_FIELDS, _source

VERSION = "local_question_metadata_counterfactual_v3"
META_FIELDS = (*SOURCE_FIELDS, "received_monotonic", "frame_width", "frame_height", "camera_status")


def sha256(path):
    digest = hashlib.sha256()
    with open(local_path(Path(path).resolve()), "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_metadata(path):
    path = Path(path).resolve()
    # Do not accidentally accept an image, video, directory or arbitrary file.
    if path.name != "raw_observations.jsonl":
        raise ValueError("Input must be the existing raw_observations.jsonl metadata file")
    rows = []
    with open(local_path(path), encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or _source(row) is None or any(key not in row for key in META_FIELDS):
                raise ValueError(f"Missing/invalid source identity or frame metadata at line {number}")
            observation = row.get("observation")
            verification = (row.get("verification") or {}).get("B")
            if (not isinstance(observation, dict) or not isinstance(verification, dict) or
                    any(not isinstance(observation.get(key), dict) for key in
                        ("common_pose", "common_motion", "full_frame", "hand_roi")) or
                    not isinstance(observation["full_frame"].get("B"), dict) or
                    not isinstance(observation["hand_roi"].get("B"), dict)):
                raise ValueError(f"Missing recorded B/Pose/ROI metadata at line {number}")
            rows.append(row)
    if not rows:
        raise ValueError("No metadata observations")
    return rows


def _counts(targets, decisions):
    return {
        "targets": len(targets),
        "eligible": sum(decision.get("eligible") is True for decision in decisions),
        "classes": dict(Counter((target.get("local_result") or {}).get("class_name") or
                                 target.get("candidate_class", "unknown") for target in targets)),
        "reasons": dict(Counter(str(decision.get("reason")) for decision in decisions)),
    }


def replay_recorded_targets(rows, *, use_coarse_hand_points=True):
    """Hold recorded local and cloud candidates fixed while comparing hand geometry."""
    comparisons = {}
    for arm in ("B", "C"):
        if not all(arm in row["verification"] and arm in row["observation"]["hand_roi"] for row in rows):
            continue
        recorded = Counter()
        with_cluster = InteractionQuestionGate(min_ai_uncertainty=.1, use_coarse_hand_points=use_coarse_hand_points)
        previous = InteractionQuestionGate(min_ai_uncertainty=.1, use_coarse_hand_points=use_coarse_hand_points,
                                           use_visible_hand_cluster=False)
        previous_eligible, current_eligible = 0, []
        for row in rows:
            verification = row["verification"][arm]
            observation = row["observation"]
            meta = {key: row[key] for key in META_FIELDS}
            meta["camera_motion_status"] = observation["common_motion"].get("camera_motion_status")
            targets = verification.get("question_targets") or []
            recorded.update(str(decision.get("reason")) for decision in
                            (verification.get("question_interaction") or {}).get("decisions") or [])
            payload = meta, observation["common_pose"], observation["hand_roi"][arm], targets
            previous_eligible += sum(decision["eligible"] for decision in previous.observe(*payload)["decisions"])
            for decision in with_cluster.observe(*payload)["decisions"]:
                if decision["eligible"]:
                    target = targets[decision["object_index"]]
                    current_eligible.append({**decision["source_identity"], "track_id": target["track_id"],
                        "generation": target["generation"], "candidate_class": target.get("candidate_class"),
                        "bbox_xyxy": decision["bbox_xyxy"], "reason": decision["reason"],
                        "geometry_version": decision["evidence"].get("geometry_version"),
                        "supporting_coarse_hand_landmark_ids": decision["evidence"]["supporting_coarse_hand_landmark_ids"]})
        comparisons[arm] = {"recorded_reasons": dict(recorded), "previous_geometry_eligible": previous_eligible,
                            "current_geometry_eligible": len(current_eligible), "eligible_candidates": current_eligible}
    return comparisons


def replay(rows, *, wait_seconds=5., low_confidence=.9, track_gap_seconds=3., min_ai_uncertainty=.1,
           use_coarse_hand_points=True):
    fallback = LocalQuestionFallback(wait_seconds=wait_seconds, low_confidence=low_confidence,
                                     max_gap_seconds=track_gap_seconds)
    gate = InteractionQuestionGate(min_ai_uncertainty=min_ai_uncertainty,
                                  use_coarse_hand_points=use_coarse_hand_points)
    totals = {side: {"targets": 0, "eligible": 0, "frames_with_targets": 0,
                     "classes": Counter(), "reasons": Counter()} for side in ("recorded", "counterfactual")}
    pose_statuses, fallback_reasons = Counter(), Counter()
    frames, eligible = [], []
    for row in rows:
        observation, verification = row["observation"], row["verification"]["B"]
        pose, roi = observation["common_pose"], observation["hand_roi"]["B"]
        output = observation["full_frame"]["B"]
        meta = {key: row[key] for key in META_FIELDS}
        meta["camera_motion_status"] = observation["common_motion"].get("camera_motion_status")
        # Match VerificationRuntime's exact Full + current successful Hand ROI input.
        raw = list(output.get("raw_detections") or []) if output.get("inference_status") == "OK" else []
        if all(roi.get(key) == meta[key] for key in ("session_id", "frame_id", "source_frame_sha256")):
            for region in roi.get("rois") or []:
                if region.get("inference_status") == "OK":
                    raw.extend(region.get("mapped_detections") or [])
        raw = [{**item, "model_name": item.get("model_name") or output.get("model_name")} for item in raw]
        result = fallback.observe(meta, verification, pose, roi, raw)
        targets = result["question_targets"]
        assessment = gate.observe(meta, pose, roi, targets)
        current = {"recorded": _counts(verification.get("question_targets") or [],
                                        (verification.get("question_interaction") or {}).get("decisions") or []),
                   "counterfactual": _counts(targets, assessment["decisions"])}
        pose_statuses[str(pose.get("status"))] += 1
        fallback_reasons.update(str(item.get("reason")) for item in result.get("candidate_decisions") or [])
        for side, counts in current.items():
            totals[side]["targets"] += counts["targets"]
            totals[side]["eligible"] += counts["eligible"]
            totals[side]["frames_with_targets"] += bool(counts["targets"])
            totals[side]["classes"].update(counts["classes"])
            totals[side]["reasons"].update(counts["reasons"])
        for decision in assessment["decisions"]:
            if decision["eligible"]:
                target = targets[decision["object_index"]]
                # Export source metadata only, never appearance thumbnails/media.
                eligible.append({**{key: meta[key] for key in SOURCE_FIELDS},
                    "track_id": target["track_id"], "generation": target["generation"],
                    "candidate_class": (target.get("local_result") or {}).get("class_name"),
                    "reason": decision["reason"], "relation": decision["relation"],
                    "not_proof_of_holding": True, "evidence": deepcopy(decision["evidence"]),
                    "supporting_source_identities": [deepcopy(item["source"])
                        for item in gate._history.get(target["object_key"], ())
                        if decision["evidence"].get("hand") in item["hands"]]})
        frames.append({"frame_id": row["frame_id"], "sample_id": row["sample_id"],
            "timestamp_utc": row["timestamp_utc"], "pose_status": pose.get("status"),
            "left_hand_status": (roi.get("hand_status", {}).get("left") or {}).get("status"),
            "right_hand_status": (roi.get("hand_status", {}).get("right") or {}).get("status"),
            **{f"{side}_{key}": value for side, counts in current.items() for key, value in counts.items()}})
    return {"wait_seconds": wait_seconds, "low_confidence": low_confidence,
        "track_gap_seconds": track_gap_seconds, "min_ai_uncertainty": min_ai_uncertainty,
        "coarse_hand_point_context_enabled": use_coarse_hand_points,
        "frames": len(rows), "pose_status_counts": dict(pose_statuses),
        "recorded": totals["recorded"], "counterfactual": totals["counterfactual"],
        "fallback_candidate_reasons": dict(fallback_reasons), "eligible_sources": eligible}, frames


def write_results(source, rows, *, output_root=None, wait_seconds=5., sweep_waits=(.5, 1., 2., 3., 5.),
                  use_coarse_hand_points=True):
    source = Path(source).resolve()
    before = sha256(source)
    result, frames = replay(rows, wait_seconds=wait_seconds, use_coarse_hand_points=use_coarse_hand_points)
    sweeps = [replay(rows, wait_seconds=value, use_coarse_hand_points=use_coarse_hand_points)[0]
              for value in sweep_waits]
    geometry_comparison = {"legacy_wrist_only": replay(rows, wait_seconds=wait_seconds,
        use_coarse_hand_points=False)[0], "reliable_coarse_hand_points": replay(rows, wait_seconds=wait_seconds,
        use_coarse_hand_points=True)[0]}
    if sha256(source) != before:
        raise RuntimeError("Input metadata changed during replay")
    root = Path(output_root).resolve() if output_root else source.parents[2] / "diagnostics"
    now = datetime.now(timezone.utc)
    directory = root / ("local_question_counterfactual_" + now.strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:10])
    Path(local_path(directory)).mkdir(parents=True, exist_ok=False)
    result.update(version=VERSION, created_utc=now.isoformat(), input_path=str(source),
        input_sha256=before, input_unchanged=True,
        code_sha256={str(path.relative_to(PROJECT)): sha256(path) for path in (
            Path(__file__).resolve(), PROJECT / "data_collection/Camera/local_question_fallback.py",
            PROJECT / "data_collection/Camera/voice_interaction_gate.py",
            PROJECT / "data_collection/Camera/verification_engine.py")},
        interpretation="Metadata-only counterfactual eligibility; not actual speech, answers, labels, learning or accuracy.",
        observed_run_recomputed=False, device_access=False, media_files_read=0,
        cloud_api_calls=0, audio_playback=0, microphone_recording=0,
        recognition_memory_writes=0, training_started=False, model_or_pose_inference_recomputed=False,
        wait_sweep=sweeps, geometry_comparison=geometry_comparison,
        fixed_recorded_candidate_comparison=replay_recorded_targets(rows, use_coarse_hand_points=use_coarse_hand_points))
    with open(local_path(directory / "summary.json"), "x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
    with open(local_path(directory / "frames.csv"), "x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(frames[0]))
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, dict) else value
                         for key, value in frame.items()} for frame in frames)
    lines = ["# 本地提问链路：历史 metadata 反事实重放", "",
        "仅重新执行 fallback 与 interaction gate；没有读取画面、播放声音、录音、联网、写入识别记忆或训练。",
        "**反事实 eligible 不代表当时真的提问，不代表识别正确，也不代表训练成功。**", "",
        f"输入：`{source.name}`（{source.parent.name}）；SHA256：`{before}`。", "",
        f"原始记录：{result['recorded']['targets']} 个候选、{result['recorded']['eligible']} 次 eligible；"
        f"当前代码等待 {wait_seconds:g} 秒重放：{result['counterfactual']['targets']} 个候选、"
        f"{result['counterfactual']['eligible']} 次 eligible。", "",
        f"本次主结果的可靠粗手部点辅助：{'开启' if use_coarse_hand_points else '关闭'}。", "",
        "| 同帧同配置的几何规则反事实 | 候选数 | eligible |", "|---|---:|---:|"]
    lines.extend(f"| {name} | {item['counterfactual']['targets']} | {item['counterfactual']['eligible']} |"
                 for name, item in geometry_comparison.items())
    lines.extend(["", "### 固定历史候选，仅重放手部几何规则", "",
        "使用采集时已经生成的候选，保留原来的物体追踪、AI 返回、候选稳定等待和来源记录。", "",
        "| 分支 | 上一版满足提问条件 | 当前版满足提问条件 | 候选帧和原始建议类别 |",
        "| --- | ---: | ---: | --- |"])
    for arm, values in result["fixed_recorded_candidate_comparison"].items():
        candidates = ", ".join(f"{value['frame_id']} `{value['candidate_class']}`"
                               for value in values["eligible_candidates"]) or "无"
        lines.append(f"| {arm} | {values['previous_geometry_eligible']} | "
                     f"{values['current_geometry_eligible']} | {candidates} |")
    lines.extend(["", "固定候选比较只切换手部点簇补充分支。点簇来自同一帧 Pose 的小指、食指、拇指模型估计。",
        "列表按候选观测计数。同一物体可出现于多帧，实时界面仍有去重和问句前的对象绑定。", "",
        "| 候选稳定等待秒数 | 候选数 | 有候选帧数 | 反事实 eligible |", "|---:|---:|---:|---:|"]
    )
    lines.extend(f"| {item['wait_seconds']:g} | {item['counterfactual']['targets']} | "
                 f"{item['counterfactual']['frames_with_targets']} | {item['counterfactual']['eligible']} |" for item in sweeps)
    for item in sweeps:
        for candidate in item["eligible_sources"]:
            identifiers = ", ".join(str(value["frame_id"]) for value in candidate["supporting_source_identities"])
            lines.extend(["", f"等待 {item['wait_seconds']:g} 秒：frame {candidate['frame_id']} 的 "
                f"{candidate['evidence'].get('hand')} 手、原始候选类别 {candidate['candidate_class']}；"
                f"支持帧 {identifiers}；规则 {candidate['reason']}。这只是可提问上下文，不是握持或类别真值。"])
    lines.extend(["", "所有扫描均保留相同 min_observations=2、可靠腕、同帧身份、手物几何及时间连续性规则。",
        "NO_POSE 表示模型实际运行后没有返回人体，不能写成未运行，也不能推断画面实际无人。",
        "候选类别来自原始模型，未经过人工确认；不同框独立原始支持只允许继续提问评估，不证明实体不同或框正确。",
        "历史视频、截图、原始 JSONL 及历史 CSV 均未修改。没有新的人工标签，因此不能报告准确率改善。"])
    with open(local_path(directory / "report_zh.md"), "x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return directory, result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, help="Existing raw_observations.jsonl (metadata only)")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--wait-seconds", type=float, default=5.)
    parser.add_argument("--sweep-waits", type=float, nargs="+", default=[.5, 1., 2., 3., 5.])
    parser.add_argument("--coarse-hand-points", action=argparse.BooleanOptionalAction, default=True,
                        help="Use current reliable Pose coarse hand-point context; --no-coarse-hand-points replays legacy wrist geometry")
    args = parser.parse_args(argv)
    rows = load_metadata(args.metadata)
    directory, result = write_results(args.metadata, rows, output_root=args.output_root,
        wait_seconds=args.wait_seconds, sweep_waits=args.sweep_waits,
        use_coarse_hand_points=args.coarse_hand_points)
    print(json.dumps({"output_directory": str(directory), "recorded": result["recorded"],
                      "counterfactual": result["counterfactual"], "actual_new_questions": 0,
                      "cloud_api_calls": 0}, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
