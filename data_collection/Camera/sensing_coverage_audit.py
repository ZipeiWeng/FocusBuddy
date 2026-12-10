"""Read-only, metadata-only coverage audit of explicitly selected sensor CSVs.

Interarrival intervals describe stored observations, not activity duration or a
guaranteed sampling period. Fixed UTC bins describe co-occurrence, never causal
fusion or synchronized acquisition. No network, device, image, or model access.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
import threading
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .ai_pose_paths import local_path

_CSV_LOCK = threading.Lock()
_TIME_FIELDS = {
    "pc": ("timestamp_utc", "observed_at_utc", "received_at_utc", "timestamp"),
    "phone": ("received_at_utc", "timestamp_utc", "observed_at_utc", "timestamp"),
    "camera": ("timestamp_utc", "observed_at_utc", "received_at_utc", "timestamp"),
}
_STATUS_VALUES = {
    "CONNECTED", "DISCONNECTED", "CAPTURE_FAILED", "INFERENCE_FAILED", "ERROR",
    "UNAVAILABLE", "WAITING", "SKIPPED", "RECONNECTING", "STREAM_ERROR",
}
_POLICY = {
    "read_scope": "explicit_input_files_timestamp_source_and_camera_status_only",
    "private_content_exported": False,
    "input_files_modified": False,
    "interval_definition": "sorted_distinct_observation_timestamps_interarrival_seconds",
    "interval_is_sampling_period": False,
    "interval_is_activity_duration": False,
    "event_silence_proves_inactivity_or_outage": False,
    "envelope_overlap_proves_synchronization": False,
    "same_bin_proves_exact_synchronization_or_causality": False,
    "same_bin_meaning": "at_least_one_stored_observation_from_each_source_in_same_fixed_utc_bin",
    "camera_usable_time_bin_meaning": "camera_status_CONNECTED_not_model_success_or_accuracy",
    "non_camera_usable_time_bin_meaning": "valid_timestamp_only_no_device_availability_claim",
    "content_identical_input_copies": "listed_per_file_but_counted_once_in_source_aggregates",
    "no_raw_activity_rows_images_audio_or_video_exported": True,
}


class CoverageAuditError(ValueError):
    """Safe reason codes only: exception messages never contain CSV values."""


@dataclass(frozen=True)
class CoverageInput:
    path: str | Path
    kind: str
    timestamp_field: str | None = None


def _iso(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _display_path(path):
    try:
        return path.relative_to(local_path(Path.cwd())).as_posix()
    except ValueError:
        return path.name


def _parse_time(value):
    text = (value or "").strip()
    if not text:
        return None, "missing"
    try:
        value = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
        if value.tzinfo is None or value.utcoffset() is None:
            return None, "timezone_missing"
        return value.astimezone(timezone.utc), None
    except (ValueError, OverflowError):
        return None, "malformed"


def _percentile(values, fraction):
    if not values:
        return None
    position = (len(values) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return round(values[low] + (values[high] - values[low]) * (position - low), 6)


def _summary(records):
    timestamps = sorted(record["at"] for record in records if record["at"] is not None)
    distinct = sorted(set(timestamps))
    intervals = sorted((right - left).total_seconds() for left, right in zip(distinct, distinct[1:]))
    statuses = dict(sorted(Counter(record["status"] for record in records).items()))
    return {
        "rows": len(records), "valid_utc_rows": len(timestamps),
        "invalid_utc_rows": len(records) - len(timestamps),
        "invalid_utc_reasons": dict(sorted(Counter(record["invalid"] for record in records if record["invalid"]).items())),
        "first_timestamp_utc": _iso(distinct[0]) if distinct else None,
        "last_timestamp_utc": _iso(distinct[-1]) if distinct else None,
        "utc_dates": sorted({at.date().isoformat() for at in distinct}),
        "utc_date_count": len({at.date() for at in distinct}),
        "distinct_timestamps": len(distinct), "duplicate_timestamp_rows": len(timestamps) - len(distinct),
        "out_of_order_rows_within_input": sum(record["out_of_order"] for record in records),
        "interarrival_interval_count": len(intervals),
        "interarrival_p50_seconds": _percentile(intervals, .50),
        "interarrival_p95_seconds": _percentile(intervals, .95),
        "maximum_observation_gap_seconds": intervals[-1] if intervals else None,
        "camera_status_counts": statuses,
    }


def _read(spec, max_bytes, max_rows):
    if spec.kind not in _TIME_FIELDS:
        raise CoverageAuditError("unsupported_declared_source_kind")
    path = local_path(spec.path)
    if not path.is_file():
        raise CoverageAuditError("explicit_input_file_missing")
    if path.stat().st_size > max_bytes:
        raise CoverageAuditError("explicit_input_exceeds_size_limit")
    before = _sha(path)
    meta = {"path": _display_path(path), "declared_kind": spec.kind,
            "size_bytes": path.stat().st_size, "sha256": before, "warnings": [],
            "duplicate_of": None, "audit_status": "ok"}
    records = []
    previous = {}
    try:
        with _CSV_LOCK:
            old_limit = csv.field_size_limit()
            try:
                csv.field_size_limit(16 * 1024 * 1024)
                with path.open("r", encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream, strict=True)
                    fields = reader.fieldnames or []
                    if len(fields) != len(set(fields)):
                        raise CoverageAuditError("duplicate_csv_header_ambiguous_metadata")
                    supported = [name for name in _TIME_FIELDS[spec.kind] if name in fields]
                    chosen = spec.timestamp_field or (supported[0] if supported else None)
                    if chosen not in fields or (spec.timestamp_field and chosen not in _TIME_FIELDS[spec.kind]):
                        meta.update(audit_status="unsupported_timestamp_header", timestamp_field=None, rows=None)
                    else:
                        meta["timestamp_field"] = chosen
                        meta["timestamp_semantics"] = ("receiver_receipt_time_not_device_acquisition_time"
                            if chosen == "received_at_utc" else "stored_observation_time_clock_alignment_unverified")
                        if len(supported) > 1:
                            meta["warnings"].append("multiple_supported_timestamp_columns_priority_selected")
                        if spec.kind == "pc" and "source" not in fields:
                            meta["warnings"].append("legacy_missing_source_inferred_pc_from_explicit_argument")
                        if spec.kind == "camera" and "camera_status" not in fields:
                            meta["warnings"].append("camera_status_missing_availability_unknown")
                        for index, row in enumerate(reader, 1):
                            if index > max_rows:
                                raise CoverageAuditError("explicit_input_exceeds_row_limit")
                            if None in row or any(value is None for value in row.values()):
                                raise CoverageAuditError("malformed_csv_row_width")
                            source = spec.kind
                            if source == "pc" and "source" in fields:
                                raw_source = (row.get("source") or "").strip().casefold()
                                source = raw_source if raw_source in {"pc", "browser"} else "pc_unknown_source"
                            status = "NOT_PROVIDED"
                            if spec.kind == "camera":
                                value = (row.get("camera_status") or "").strip().upper()
                                status = value if value in _STATUS_VALUES else "UNKNOWN"
                            at, invalid = _parse_time(row.get(chosen))
                            out_of_order = bool(at is not None and source in previous and at < previous[source])
                            if at is not None:
                                previous[source] = at
                            records.append({"source": source, "at": at, "invalid": invalid,
                                            "status": status, "out_of_order": out_of_order})
            finally:
                csv.field_size_limit(old_limit)
    except (UnicodeError, csv.Error):
        raise CoverageAuditError("csv_encoding_or_structure_error") from None
    if _sha(path) != before:
        raise CoverageAuditError("input_changed_during_read_retry_when_stable")
    if meta["audit_status"] == "ok":
        meta.update(_summary(records))
        meta["logical_sources"] = sorted({record["source"] for record in records})
    return meta, records


def _write_csv(path, rows, fields):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, sort_keys=True)
                             if isinstance(value, (dict, list)) else value for key, value in row.items() if key in fields})


def audit_coverage(inputs, output_parent="data/Camera/comparison_exports", *, bin_seconds=60,
                   max_input_bytes=128 * 1024 * 1024, max_rows=1_000_000):
    """Produce independent metadata artifacts; inputs are never discovered or edited.

    Bins are floor(UTC Unix seconds / bin_seconds), declared before parsing.
    Failures are observations of failed acquisition, not valid empty detections.
    """
    if type(bin_seconds) is not int or not 1 <= bin_seconds <= 86400:
        raise CoverageAuditError("bin_seconds_must_be_integer_1_to_86400")
    if type(max_input_bytes) is not int or max_input_bytes < 1 or type(max_rows) is not int or max_rows < 1:
        raise CoverageAuditError("positive_resource_limits_required")
    inputs = list(inputs)
    if not inputs:
        raise CoverageAuditError("explicit_inputs_required")
    files, groups, seen, hashes = [], defaultdict(list), {}, []
    for spec in inputs:
        meta, records = _read(spec, max_input_bytes, max_rows)
        identity = meta["sha256"]
        if identity in seen:
            meta["duplicate_of"] = seen[identity]["path"]
            if meta["declared_kind"] != seen[identity]["declared_kind"]:
                meta["warnings"].append("same_content_declared_as_different_source_not_independent_evidence")
        else:
            seen[identity] = meta
            for record in records:
                groups[record["source"]].append(record)
        files.append(meta)
        hashes.append((local_path(spec.path), identity))
    sources, bins, bin_sets, usable_sets = [], [], {}, {}
    for source, records in sorted(groups.items()):
        model = "event" if source in {"browser", "phone"} else ("unknown" if source == "pc_unknown_source" else "sample_records")
        summary = {"source": source, "data_model": model,
                   **_summary(records), "sampling_period_inferred": False,
                   "continuous_monitoring_established": False}
        counts, available = Counter(), Counter()
        for record in records:
            if record["at"] is None:
                continue
            slot = math.floor(record["at"].timestamp() / bin_seconds)
            counts[slot] += 1
            if source != "camera" or record["status"] == "CONNECTED":
                available[slot] += 1
        bin_sets[source], usable_sets[source] = set(counts), set(available)
        summary.update(observed_bin_count=len(counts), usable_timestamp_bin_count=len(available))
        sources.append(summary)
        for slot, count in sorted(counts.items()):
            bins.append({"source": source, "bin_start_utc": _iso(datetime.fromtimestamp(slot * bin_seconds, timezone.utc)),
                         "bin_seconds": bin_seconds, "observation_rows": count,
                         "usable_timestamp_rows": available[slot]})
    pairs = []
    for left, right in itertools.combinations(sources, 2):
        a, b = left["source"], right["source"]
        starts = [_parse_time(item["first_timestamp_utc"])[0] for item in (left, right)]
        ends = [_parse_time(item["last_timestamp_utc"])[0] for item in (left, right)]
        start = max(filter(None, starts), default=None)
        end = min(filter(None, ends), default=None)
        # Both sources must contain valid timestamps before an envelope can overlap.
        overlaps = bool(left["valid_utc_rows"] and right["valid_utc_rows"] and start <= end)
        pairs.append({"source_a": a, "source_b": b, "time_envelopes_overlap": overlaps,
                      "envelope_intersection_start_utc": _iso(start) if overlaps else None,
                      "envelope_intersection_end_utc": _iso(end) if overlaps else None,
                      "same_bin_observation_count": len(bin_sets[a] & bin_sets[b]),
                      "same_bin_usable_timestamp_count": len(usable_sets[a] & usable_sets[b]),
                      "synchronized_acquisition_established": False,
                      "causal_or_activity_inference_established": False})
    # Check all explicit inputs again before creating any artifact. Active writers
    # or replacement files must not produce an apparently frozen evidence report.
    if any(_sha(path) != digest for path, digest in hashes):
        raise CoverageAuditError("input_changed_during_audit_retry_when_stable")
    result = {"schema_version": "sensing_coverage_audit_v1", "created_at_utc": _iso(datetime.now(timezone.utc)),
              "bin_seconds": bin_seconds, "bin_origin_utc": "1970-01-01T00:00:00Z", "policy": _POLICY,
              "files": files, "sources": sources, "source_pairs": pairs,
              "input_integrity_rechecked": True,
              "course_week_coverage_or_fusion_acceptance_established": False}
    folder = local_path(output_parent) / ("coverage_audit_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:12])
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    summary_fields = ["rows", "valid_utc_rows", "invalid_utc_rows", "first_timestamp_utc", "last_timestamp_utc",
        "utc_date_count", "utc_dates", "distinct_timestamps", "duplicate_timestamp_rows", "out_of_order_rows_within_input",
        "interarrival_interval_count", "interarrival_p50_seconds", "interarrival_p95_seconds", "maximum_observation_gap_seconds",
        "invalid_utc_reasons", "camera_status_counts"]
    _write_csv(folder / "file_summary.csv", files,
               ["path", "declared_kind", "audit_status", "timestamp_field", "timestamp_semantics", "sha256", "size_bytes", "duplicate_of", "warnings"] + summary_fields)
    _write_csv(folder / "source_summary.csv", sources,
               ["source", "data_model"] + summary_fields + ["observed_bin_count", "usable_timestamp_bin_count", "sampling_period_inferred", "continuous_monitoring_established"])
    _write_csv(folder / "bin_observations.csv", bins,
               ["source", "bin_start_utc", "bin_seconds", "observation_rows", "usable_timestamp_rows"])
    _write_csv(folder / "source_cooccurrence.csv", pairs,
               ["source_a", "source_b", "time_envelopes_overlap", "envelope_intersection_start_utc", "envelope_intersection_end_utc",
                "same_bin_observation_count", "same_bin_usable_timestamp_count", "synchronized_acquisition_established", "causal_or_activity_inference_established"])
    lines = ["# 采样覆盖元数据审计", "", "只读取明确指定文件的时间、固定来源类别及摄像头状态；不导出App、窗口标题、URL或原始行为行。",
        "输入SHA已在读取前后及输出前核对；历史文件未修改。相同内容的副本保留文件清单，但聚合只计算一次。", "",
        f"预声明分箱：{bin_seconds}秒，UTC Unix epoch对齐。相同分箱仅说明有观测共现，不证明同帧、精确同步、因果或活动持续时间。",
        "时间包络不是连续监测时长；相邻观测间隔不是自动推断的采样周期、掉线或未使用时长。Phone／Browser按事件流解释。",
        "CONNECTED仅是摄像头状态；不代表推理成功或分类准确。失败记录不当作无人／无物品。", "",
        "| 来源 | 数据行 | 有效UTC | 无效UTC | UTC日期数 | 观测间隔P50秒 | P95秒 | 最大观测缺口秒 | 有观测分箱 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for source in sources:
        lines.append("| " + " | ".join(str(source[key]) if source[key] is not None else "未知" for key in
            ["source", "rows", "valid_utc_rows", "invalid_utc_rows", "utc_date_count", "interarrival_p50_seconds",
             "interarrival_p95_seconds", "maximum_observation_gap_seconds", "observed_bin_count"]) + " |")
    lines += ["", "| 来源对 | 包络重合 | 同分箱观测数 | 同分箱观测数（Camera限CONNECTED） |", "| --- | --- | ---: | ---: |"]
    for pair in pairs:
        lines.append(f"| {pair['source_a']} / {pair['source_b']} | {'是' if pair['time_envelopes_overlap'] else '否'} | {pair['same_bin_observation_count']} | {pair['same_bin_usable_timestamp_count']} |")
    lines += ["", "完整文件元数据、状态和限制见audit.json；聚合见source_summary.csv、bin_observations.csv和source_cooccurrence.csv。",
        "当前审计不自动授予约一周覆盖、同步融合、活动识别或课程评分达标结论。未列入的实验目录不在本次审计范围内。"]
    with (folder / "report_zh.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")
    return folder, result
