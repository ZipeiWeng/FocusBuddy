"""Read-only alignment of Camera A raw observations and PC input metadata.

This combines basic evidence in fixed 2-second UTC bins. It performs no activity,
attention or task classification. No state is forward-filled over absent bins.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import threading
import uuid

from data_collection.Camera.ai_pose_paths import local_path

BIN_SECONDS = 2
CSV_LOCK = threading.Lock()
SAFE_STATUSES = {"OK", "CONNECTED", "DISCONNECTED", "ERROR", "FAILED", "UNAVAILABLE", "UNKNOWN",
    "SKIPPED", "NOT_RUN", "WARMUP", "GAP", "STABLE", "CAMERA_MOTION_SUSPECTED", "AMBIGUOUS",
    "PERSON_REGION_CHANGED", "REGION_TOO_SMALL", "NO_PERSON", "OCCLUDED"}


class AlignmentError(ValueError):
    """Reason codes are safe to print without leaking input contents."""


def _time(value):
    if not isinstance(value, str) or not value.strip():
        raise AlignmentError("missing_or_invalid_timestamp")
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise AlignmentError("timestamp_timezone_required")
        return parsed.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise AlignmentError("invalid_timezone_aware_timestamp") from None


def _iso(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _number(value, minimum=0, maximum=None):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number) or number < minimum or (maximum is not None and number > maximum):
        return None
    return number


def _status(value):
    return value if isinstance(value, str) and value in SAFE_STATUSES else "UNKNOWN"


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _input(path, max_bytes):
    path = local_path(path)
    if not path.is_file():
        raise AlignmentError("explicit_input_file_missing")
    if path.stat().st_size > max_bytes:
        raise AlignmentError("input_file_size_limit_exceeded")
    return path, _sha(path)


def _camera(path, start, end, max_motion_dt, max_rows):
    bins = defaultdict(list)
    summary = Counter()
    with path.open("r", encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            summary["input_rows"] += 1
            if summary["input_rows"] > max_rows or len(line) > 16 * 1024 * 1024:
                raise AlignmentError("camera_input_resource_limit_exceeded")
            try:
                original = json.loads(line)
                if not isinstance(original, dict):
                    raise ValueError()
            except (ValueError, TypeError, RecursionError):
                summary["unplaceable_malformed_json_rows"] += 1
                continue
            try:
                stamp = _time(original.get("timestamp_utc"))
            except AlignmentError:
                summary["invalid_utc_rows"] += 1
                continue
            if not start <= stamp < end:
                summary["outside_session_rows"] += 1
                continue
            summary["in_session_rows"] += 1
            observation = original.get("observation")
            observation = observation if isinstance(observation, dict) else {}
            all_full = observation.get("full_frame")
            full = all_full.get("A") if isinstance(all_full, dict) else None
            full = full if isinstance(full, dict) else {}
            camera_state, inference = _status(original.get("camera_status")), _status(full.get("inference_status"))
            detections = full.get("raw_detections")
            valid_detections = isinstance(detections, list) and all(isinstance(item, dict) and
                isinstance(item.get("class_name"), str) and item["class_name"].strip() for item in detections)
            valid = camera_state == "CONNECTED" and inference == "OK" and valid_detections
            if valid:
                state = "VALID"
                person = any(item["class_name"].strip().casefold() == "person" for item in detections)
            else:
                person = None
                state = "SKIPPED" if camera_state == "CONNECTED" and inference in {"SKIPPED", "NOT_RUN"} else "ERROR"
            motion = observation.get("common_motion")
            motion = motion if isinstance(motion, dict) else {}
            camera_motion = _status(motion.get("camera_motion_status"))
            values, motion_states = {}, {}
            for feature, dt_key in (("overall_motion", "motion_dt_seconds"), ("person_motion", "person_dt_seconds")):
                status = _status(motion.get(feature + "_status"))
                score = _number(motion.get(feature + "_score"), maximum=1)
                dt = _number(motion.get(dt_key))
                usable = (valid and status == "OK" and score is not None and dt is not None and 0 < dt <= max_motion_dt
                          and camera_motion not in {"CAMERA_MOTION_SUSPECTED", "ERROR"})
                values[feature] = score if usable else None
                motion_states[feature] = "VALID" if usable else ("SKIPPED" if status in {"SKIPPED", "NOT_RUN"} else "UNAVAILABLE")
            bins[math.floor(stamp.timestamp() / BIN_SECONDS)].append({"state": state, "person": person,
                "camera_status": camera_state, "inference_status": inference, "camera_motion_status": camera_motion,
                "motion": values, "motion_status": motion_states})
    return bins, dict(summary)


def _pc(path, start, end, recent_input_seconds, max_rows):
    bins, summary = defaultdict(list), Counter()
    with CSV_LOCK:
        old_limit = csv.field_size_limit()
        try:
            csv.field_size_limit(16 * 1024 * 1024)
            with path.open("r", encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                fields = reader.fieldnames or []
                if len(fields) != len(set(fields)) or not {"timestamp_utc", "source", "idle_seconds"}.issubset(fields):
                    raise AlignmentError("pc_requires_unambiguous_timestamp_source_idle_columns")
                for row in reader:
                    summary["input_rows"] += 1
                    if summary["input_rows"] > max_rows:
                        raise AlignmentError("pc_input_row_limit_exceeded")
                    if None in row or any(value is None for value in row.values()):
                        raise AlignmentError("malformed_pc_csv_row_width")
                    source = row["source"].strip().casefold()
                    if source != "pc":
                        summary["browser_rows_excluded" if source == "browser" else "unknown_source_rows_excluded"] += 1
                        continue
                    summary["pc_rows"] += 1
                    try:
                        stamp = _time(row["timestamp_utc"])
                    except AlignmentError:
                        summary["invalid_utc_rows"] += 1
                        continue
                    if not start <= stamp < end:
                        summary["outside_session_rows"] += 1
                        continue
                    summary["in_session_rows"] += 1
                    idle = _number(row["idle_seconds"], maximum=1_000_000_000)
                    # New isolated idle samples carry an explicit health field.
                    # A numeric idle value cannot overrule a declared failed or
                    # unknown measurement. Legacy timeline files omit the field.
                    if "pc_status" in fields and row["pc_status"].strip().upper() != "OK":
                        summary["explicit_pc_status_rejected_rows"] += 1
                        idle = None
                    bins[math.floor(stamp.timestamp() / BIN_SECONDS)].append({"idle": idle,
                        "recent_input": idle <= recent_input_seconds if idle is not None else None,
                        "state": "VALID" if idle is not None else "ERROR"})
        except (UnicodeError, csv.Error):
            raise AlignmentError("pc_csv_encoding_or_structure_error") from None
        finally:
            csv.field_size_limit(old_limit)
    return bins, dict(summary)


def _bin_state(records):
    if not records:
        return "MISSING"
    states = {record["state"] for record in records}
    return next(iter(states)) if len(states) == 1 else "MIXED"


def _mean(values):
    return round(statistics.fmean(values), 8) if values else None


def _correlations(rows, min_pairs, lag_bins):
    results = []
    for camera_feature, pc_feature in (("overall_motion_mean", "pc_recent_input_fraction"),
                                      ("person_motion_mean", "pc_idle_seconds_mean")):
        for lag in range(-lag_bins, lag_bins + 1):
            pairs = [(row[camera_feature], rows[index + lag][pc_feature]) for index, row in enumerate(rows)
                if 0 <= index + lag < len(rows) and row[camera_feature] is not None and rows[index + lag][pc_feature] is not None]
            result = {"camera_feature": camera_feature, "pc_feature": pc_feature, "lag_seconds": lag * BIN_SECONDS,
                      "paired_bins": len(pairs), "minimum_pairs_required": min_pairs,
                      "positive_lag_definition": "PC_evidence_later_than_camera_evidence", "pearson_r": None,
                      "interpretation": "descriptive_association_only_autocorrelation_and_multiple_lags_not_controlled"}
            if len(pairs) < min_pairs:
                result["status"] = "UNAVAILABLE_INSUFFICIENT_PAIRED_BINS"
            else:
                xs, ys = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
                mean_x, mean_y = statistics.fmean(xs), statistics.fmean(ys)
                var_x = statistics.fmean((x - mean_x) ** 2 for x in xs)
                var_y = statistics.fmean((y - mean_y) ** 2 for y in ys)
                if min(var_x, var_y) <= 1e-12:
                    result["status"] = "UNAVAILABLE_INSUFFICIENT_VARIANCE"
                else:
                    value = statistics.fmean((x - mean_x) * (y - mean_y) for x, y in pairs) / math.sqrt(var_x * var_y)
                    result.update(status="DESCRIPTIVE_ONLY", pearson_r=round(max(-1., min(1., value)), 8))
            results.append(result)
    return results


def _write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyse_alignment(camera_jsonl, pc_csv, *, session_id, start_utc, end_utc,
                      output_parent="data/Camera/comparison_exports", recent_input_seconds=2.,
                      max_motion_dt_seconds=3., min_correlation_pairs=20, lag_bins=2,
                      data_kind="unverified", max_input_bytes=256 * 1024 * 1024, max_rows=1_000_000):
    """Align explicit session [start,end) without forward-fill or task inference.

    Study camera adapter: timestamp_utc/camera_status and
    observation.full_frame.A.inference_status/raw_detections/common_motion.
    Source timestamps are host-receipt evidence, not hardware synchronisation.
    """
    if not isinstance(session_id, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", session_id):
        raise AlignmentError("bounded_non_private_session_id_required")
    start, end = _time(start_utc), _time(end_utc)
    if not 0 < (end - start).total_seconds() <= 7 * 86400:
        raise AlignmentError("session_must_be_positive_and_no_longer_than_seven_days")
    recent_value = _number(recent_input_seconds, maximum=60)
    motion_dt_value = _number(max_motion_dt_seconds, maximum=60)
    if (recent_value is None or motion_dt_value is None
            or motion_dt_value <= 0 or type(min_correlation_pairs) is not int or min_correlation_pairs < 20
            or type(lag_bins) is not int or not 0 <= lag_bins <= 10 or data_kind not in {"unverified", "synthetic", "real-recording"}
            or type(max_input_bytes) is not int or max_input_bytes < 1 or type(max_rows) is not int or max_rows < 1):
        raise AlignmentError("invalid_predeclared_analysis_configuration")
    recent_input_seconds, max_motion_dt_seconds = recent_value, motion_dt_value
    camera_path, camera_sha = _input(camera_jsonl, max_input_bytes)
    pc_path, pc_sha = _input(pc_csv, max_input_bytes)
    try:
        camera, camera_summary = _camera(camera_path, start, end, max_motion_dt_seconds, max_rows)
    except UnicodeError:
        raise AlignmentError("camera_jsonl_encoding_error") from None
    pc, pc_summary = _pc(pc_path, start, end, recent_input_seconds, max_rows)
    if _sha(camera_path) != camera_sha or _sha(pc_path) != pc_sha:
        raise AlignmentError("input_changed_during_analysis_retry_when_stable")
    first, stop = math.floor(start.timestamp() / BIN_SECONDS), math.ceil(end.timestamp() / BIN_SECONDS)
    rows = []
    for slot in range(first, stop):
        camera_records, pc_records = camera.get(slot, []), pc.get(slot, [])
        valid_camera = [record for record in camera_records if record["state"] == "VALID"]
        valid_pc = [record for record in pc_records if record["state"] == "VALID"]
        person_rows = sum(record["person"] for record in valid_camera)
        recent_rows = sum(record["recent_input"] for record in valid_pc)
        both = bool(valid_camera and valid_pc)
        if both:
            pattern = ("PERSON_DETECTION_RETURNED" if person_rows else "NO_PERSON_DETECTION_RETURNED") + "__" + (
                "RECENT_PC_INPUT_EVIDENCE" if recent_rows else "IDLE_ABOVE_RECENT_INPUT_THRESHOLD")
        else:
            pattern = "UNAVAILABLE_WITHOUT_VALID_BOTH_SOURCE_OBSERVATIONS"
        row = {"session_id": session_id, "bin_start_utc": _iso(max(start, datetime.fromtimestamp(slot * BIN_SECONDS, timezone.utc))),
            "bin_end_utc_exclusive": _iso(min(end, datetime.fromtimestamp((slot + 1) * BIN_SECONDS, timezone.utc))),
            "bin_seconds": BIN_SECONDS, "camera_status": _bin_state(camera_records), "camera_rows": len(camera_records),
            "camera_valid_rows": len(valid_camera), "camera_error_rows": sum(record["state"] == "ERROR" for record in camera_records),
            "camera_skipped_rows": sum(record["state"] == "SKIPPED" for record in camera_records),
            "person_detection_present": bool(person_rows) if valid_camera else None,
            "person_detection_frame_fraction": round(person_rows / len(valid_camera), 8) if valid_camera else None}
        for feature in ("overall_motion", "person_motion"):
            values = [record["motion"][feature] for record in valid_camera if record["motion"][feature] is not None]
            row.update({feature + "_mean": _mean(values), feature + "_valid_rows": len(values),
                        feature + "_status": "VALID" if values else "UNAVAILABLE"})
        row.update({"camera_movement_suspected_rows": sum(record["camera_motion_status"] == "CAMERA_MOTION_SUSPECTED" for record in camera_records),
            "pc_status": _bin_state(pc_records), "pc_rows": len(pc_records), "pc_valid_idle_rows": len(valid_pc),
            "pc_error_rows": len(pc_records) - len(valid_pc), "pc_idle_seconds_mean": _mean([record["idle"] for record in valid_pc]),
            "pc_recent_input_evidence": bool(recent_rows) if valid_pc else None,
            "pc_recent_input_fraction": round(recent_rows / len(valid_pc), 8) if valid_pc else None,
            "co_observed_valid_evidence": both, "co_observed_pattern": pattern})
        rows.append(row)
    correlations = _correlations(rows, min_correlation_pairs, lag_bins)
    config = {"session_id": session_id, "start_utc_inclusive": _iso(start), "end_utc_exclusive": _iso(end),
        "bin_seconds": BIN_SECONDS, "bin_origin": "1970-01-01T00:00:00Z", "data_kind_declared": data_kind,
        "recent_input_threshold_seconds": recent_input_seconds, "maximum_motion_dt_seconds": max_motion_dt_seconds,
        "minimum_correlation_pairs": min_correlation_pairs, "lag_bins": lag_bins,
        "camera_adapter": "study_raw_observations_jsonl_A_only", "pc_adapter": "activity_timeline_csv_source_pc_only"}
    policy = {"forward_fill": False, "same_host_receipt_time_proves_hardware_clock_sync": False,
        "same_bin_proves_exact_acquisition_sync": False, "co_observation_proves_causality_or_activity": False,
        "no_person_detection_means_no_person": False, "pc_idle_means_not_working": False,
        "camera_motion_units": "normalized_intensity_change_0_to_1_only_when_model_status_and_dt_are_valid",
        "positive_lag_means": "PC_evidence_later_than_camera_evidence",
        "correlation_significance_established": False, "causal_or_attention_inference_performed": False,
        "camera_missing_bin": "no_stored_observation_not_proof_of_disconnect",
        "pc_missing_bin": "no_pc_sample_not_proof_of_no_keyboard_mouse_input",
        "human_ground_truth_or_cross_environment_acceptance": False,
        "declared_real_recording_is_not_hardware_provenance_verification": True,
        "private_app_title_url_answer_or_image_exported": False}
    report = {"schema_version": "basic_sensing_alignment_v1", "configuration": config, "interpretation_policy": policy,
        "inputs": [{"kind": "camera", "path_name": camera_path.name, "sha256": camera_sha, **camera_summary},
                   {"kind": "pc", "path_name": pc_path.name, "sha256": pc_sha, **pc_summary}],
        "bin_count": len(rows), "co_observed_valid_bins": sum(row["co_observed_valid_evidence"] for row in rows),
        "camera_bin_status_counts": dict(Counter(row["camera_status"] for row in rows)),
        "pc_bin_status_counts": dict(Counter(row["pc_status"] for row in rows)),
        "co_observed_pattern_counts": dict(Counter(row["co_observed_pattern"] for row in rows)),
        "lag_correlations": correlations, "input_sha256_unchanged": True,
        "new_device_or_network_calls": 0, "training_started": False,
        "limitations": ["A fixed-bin association combines basic observations, not task relevance.",
            "Camera timestamps describe PC-host receipt; clock offset and hardware capture delay are unmeasured.",
            "No forward-fill: gaps remain missing; invalid samples are not converted to negative evidence.",
            "Model-returned person absence is not a physical ground-truth absence.",
            "PC idle reports keyboard/mouse inactivity only, not work, thought, reading or attention.",
            "Correlations are descriptive: correlated time bins and multiple lags do not establish independent statistical evidence.",
            "This analysis does not establish one-week monitoring or coursework/recognition acceptance."]}
    if _sha(camera_path) != camera_sha or _sha(pc_path) != pc_sha:
        raise AlignmentError("input_changed_before_output_retry_when_stable")
    folder = local_path(output_parent) / ("sensing_alignment_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    for filename, value in (("analysis_config.json", config), ("alignment.json", report)):
        with (folder / filename).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    _write_csv(folder / "aligned_bins.csv", rows)
    _write_csv(folder / "lag_correlations.csv", correlations)
    lines = ["# Camera + PC 基础证据对齐", "", f"会话：{session_id}；来源声明：{data_kind}（不等于硬件真实性或独立验收）。",
        f"UTC区间：{_iso(start)} 至 {_iso(end)}，结束点不包含；固定2秒UTC epoch分箱。",
        f"共{len(rows)}箱，其中{report['co_observed_valid_bins']}箱同时存在有效Camera与PC观测。",
        "", "这只是基础视觉／输入证据的同箱组合，不输出行为、专注或任务判断。无人检测不等于真无人，idle不等于不工作。",
        "缺箱不前向填充；断流、推理失败、SKIPPED及无效idle不当作负检测。摄像头移动疑似及无效运动时间间隔不用于运动相关性。",
        "同一电脑的接收UTC时间不证明硬件采样时钟同步；同箱不证明精确同刻或因果。",
        "Camera只取A原始全画面输出与common_motion；PC只取source=pc的UTC/idle，不导出App、标题、URL或问答正文。",
        "", "| 特征对 | PC相对Camera时滞秒 | 有效配对箱 | 状态 | Pearson r |", "| --- | ---: | ---: | --- | ---: |"]
    for item in correlations:
        lines.append(f"| {item['camera_feature']} / {item['pc_feature']} | {item['lag_seconds']} | {item['paired_bins']} | {item['status']} | {item['pearson_r'] if item['pearson_r'] is not None else 'UNAVAILABLE'} |")
    lines += ["", "至少20个有效配对箱且两方方差足够才给描述性相关；未校正时间自相关或多重时滞，不报告显著性或注意力结论。",
        "输入SHA在读取前后及输出前保持一致。此工具未启动采集、API或训练；真实同步采样仍需独立实测。"]
    with (folder / "report_zh.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return folder, report
