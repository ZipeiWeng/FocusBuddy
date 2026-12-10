"""Build a new local trial from an existing saved-frame run's lifetime audit.

No API, camera, budget reservation or inference is performed. Every attempted
source is retained by default; failed/missing/incomplete replies become explicit
UNAVAILABLE evidence, never borrowed labels from the original model.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_engine import _observed_objects
from data_collection.Camera.verification_saved_frame_trial import audit_attempts, load_sources


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _identity(value):
    return tuple(value.get(key) for key in ("session_id", "frame_id", "sample_id", "source_frame_sha256"))


def _letter(number):
    return chr(65+number)  # The validated original set contains exactly eight frames.


def _read_only_connection(path):
    # URI mode=ro forbids writes or accidental creation. Strip Win32's extended
    # path prefix only for URI construction; all file copies keep local_path.
    value = str(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    connection = sqlite3.connect(Path(value).resolve().as_uri()+"?mode=ro", uri=True, timeout=0.)
    connection.execute("PRAGMA query_only=ON")
    return connection


def _complete(raw):
    return bool(raw.get("status") in ("confirmed_candidate", "ambiguous", "unknown") and
        raw.get("annotation_transport_status") == "valid" and raw.get("response_status") == "completed" and
        raw.get("schema_validated") is True and not raw.get("error_code") and
        raw.get("reason") not in ("incomplete_response", "model_refusal", "invalid_structured_response"))


def _unavailable(raw, *, missing, model):
    if missing:
        code = "api_result_not_returned"
    elif raw.get("reason") == "incomplete_response" or raw.get("response_status") == "incomplete":
        code = "api_response_incomplete"
    elif raw.get("reason") == "model_refusal":
        code = "api_model_refusal"
    else:
        code = raw.get("error_code") or "api_result_not_validated"
    return {"status": "unavailable", "object_class": None, "candidate_class": None, "uncertainty": 1.,
        "phone_presence": "uncertain", "observed_objects": [], "model": raw.get("model", model),
        "usage": deepcopy(raw.get("usage")), "estimated_cost_usd": raw.get("estimated_cost_usd"),
        "latency_ms": raw.get("latency_ms"), "error_code": code, "reason": code,
        "annotation_transport_status": "unavailable", "response_status": raw.get("response_status", "not_returned" if missing else "not_usable"),
        "schema_validated": False, "label_verification": "PSEUDO_LABEL", "is_ground_truth": False,
        "original_provider_status": raw.get("status", "RESULT_MISSING"),
        "original_provider_reason": raw.get("reason"), "network_request_attempted": raw.get("network_request_attempted"),
        "aggregation_placeholder": True, "not_evidence_of_absent_objects": True}


def aggregate_trial(run_directory, output_parent=None, *, ledger_path=None, completed_only=False):
    directory = local_path(run_directory)
    plan_path = directory / "run_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    original, original_manifest_hash, sources = load_sources(plan["source_trial"])
    if original_manifest_hash != plan["source_manifest_sha256"]:
        raise ValueError("The prepared original trial manifest changed")
    planned = plan.get("sources") or []
    if len(planned) != len(sources) or any(_identity(item) != _identity(source) for item, (source, _, _) in zip(planned, sources)):
        raise ValueError("Prepared source order/identity differs from the original trial")
    if ledger_path is None:
        ledgers = list(directory.glob("budget_*.sqlite3"))
        if len(ledgers) != 1:
            raise ValueError("Select exactly one existing billing ledger with --ledger")
        ledger_path = ledgers[0]
    else:
        ledger_path = local_path(ledger_path)
    if not ledger_path.is_file() or not ledger_path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("The existing read-only ledger must be inside this saved-frame run")
    ledger_hash_before = _sha(ledger_path)
    connection = _read_only_connection(ledger_path)
    try:
        connection.execute("BEGIN")
        attempts = audit_attempts(SimpleNamespace(db=connection), directory, sources)
        if connection.total_changes != 0:
            raise RuntimeError("Read-only aggregate unexpectedly changed the ledger")
    finally:
        connection.close()
    if not attempts:
        raise ValueError("The existing run has no attempted calls to aggregate")
    by_origin = {_identity(source): (index, source, image, old_event) for index, (source, image, old_event) in enumerate(sources)}
    prepared, seen, failures, complete_ids, attempted_ids = [], set(), [], [], []
    for attempt in attempts:
        key = _identity(attempt)
        if key not in by_origin or key in seen:
            raise ValueError("Attempt origins must map uniquely to the eight original sources")
        seen.add(key)
        index, source, image, old_event = by_origin[key]
        identifier = _letter(index); attempted_ids.append(identifier)
        request_id = attempt["request_id"]
        result_path = directory / "provider_results" / (request_id+"_provider_result.json")
        raw = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else {}
        if not isinstance(raw, dict):
            raw = {"status": "error", "error_code": "provider_result_not_an_object"}
        width, height = image.shape[1], image.shape[0]
        request = {**{field: source.get(field) for field in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")},
            "request_id": request_id, "image": image, "image_crop_bbox_xyxy": [0, 0, width, height]}
        complete = _complete(raw)
        if complete:
            result = deepcopy(raw)
            try:
                result["observed_objects"] = _observed_objects(result, request)
            except (TypeError, ValueError, KeyError):
                complete = False
                raw = {**raw, "error_code": "invalid_source_annotation"}
        if not complete:
            result = _unavailable(raw, missing=not result_path.exists(), model=plan["settings"]["model"])
            failures.append({"source_id": identifier, "request_id": request_id, "error_code": result["error_code"],
                "original_provider_status": result["original_provider_status"], "result_file_available": result_path.exists()})
        else:
            complete_ids.append(identifier)
        result["label_verification"] = "PSEUDO_LABEL"; result["is_ground_truth"] = False
        result["aggregation_is_offline"] = True
        prepared.append((identifier, source, old_event, result, request_id, complete, result_path))
    selected = [item for item in prepared if item[5]] if completed_only else prepared
    if not selected:
        raise ValueError("No completed sources exist for --completed-only; the all-attempted audit remains available")
    parent = local_path(output_parent) if output_parent is not None else directory / "aggregates"
    output = parent / ("aggregate_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    records = []
    for identifier, source, old_event, result, request_id, complete, result_path in selected:
        name = f"source_{identifier}_frame_{source['frame_id']}.png"
        data = (original / source["image_path"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != source["image_sha256"]:
            raise ValueError("Original PNG changed after validation")
        with (output / name).open("xb") as stream: stream.write(data)
        copied_source = {**deepcopy(source), "image_path": name}
        meta = {field: source.get(field) for field in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")}
        event = {**meta, "event_id": old_event.get("event_id"), "request_id": request_id,
            "comparison_run_id": plan["comparison_run_id"], "original_request_id": old_event.get("request_id"),
            "event_type": "verification_result", "experiment_scope": "AGGREGATED_OFFLINE_SAVED_FRAME_REVIEW_NOT_REAL_TIME",
            "scope": "whole_frame_offline", "image_scope": "full_frame",
            "target_bbox_xyxy": [0, 0, source["frame_width"], source["frame_height"]],
            "status": result["status"], "result": result, "applied_to_current_track": False, "identity_status": "unknown",
            "aggregate_source_id": identifier, "completed_structured_response": complete,
            "provider_result_file_sha256": _sha(result_path) if result_path.exists() else None,
            "scene_annotation": {**meta, "request_id": request_id, "image_scope": "full_frame", "result": deepcopy(result),
                "observed_objects": deepcopy(result.get("observed_objects") or []), "is_ground_truth": False}}
        unknown = {"status": "unknown", "raw_class": None, "class": None}
        records.append({"request_id": request_id, "event": event, "target_bbox_xyxy": event["target_bbox_xyxy"],
            "source_status": "AVAILABLE", "source": copied_source, "scope_is_localized_object": False,
            "local_prediction": {**unknown, "reason": "whole_frame_raw_detections_preserved_in_source"},
            "ai_candidate_prediction": deepcopy(unknown), "adaptive_prediction": deepcopy(unknown), "human_label": None})
    all_ids = [_letter(i) for i in range(len(sources))]
    audit = {"schema_version": "saved_frame_aggregate_audit_v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_directory": str(directory), "original_trial": str(original), "source_manifest_sha256": original_manifest_hash,
        "comparison_run_id": plan["comparison_run_id"], "profile": plan.get("profile"),
        "original_source_id_mapping": [{"source_id": _letter(i), **{k: source.get(k) for k in
            ("session_id", "frame_id", "sample_id", "source_frame_sha256", "image_sha256")}} for i, (source, _, _) in enumerate(sources)],
        "attempts": attempts, "attempted_source_ids": attempted_ids, "complete_source_ids": complete_ids,
        "unattempted_source_ids": [identifier for identifier in all_ids if identifier not in attempted_ids], "failures": failures,
        "selected_source_ids": [item[0] for item in selected], "completed_only_explicitly_selected": bool(completed_only),
        "selection_rule": "all attempted sources including failures" if not completed_only else
            "explicit completed-transport+validated-schema subset; semantic UNKNOWN/ambiguous results are still included",
        "lifetime_started_calls": len(attempts), "cost_or_conservative_reservations_usd": sum(item["budget_charge_usd"] for item in attempts),
        "unknown_actual_cost_request_ids": [item["request_id"] for item in attempts if not item["actual_cost_known"]],
        "ledger_read_only": True, "ledger_file": str(ledger_path), "ledger_sha256_at_start": ledger_hash_before,
        "ledger_unchanged_during_read": ledger_hash_before == _sha(ledger_path),
        "network_or_api_used": False, "new_model_inference_performed": False, "originals_and_existing_trials_modified": False,
        "warning": "Unavailable is not evidence of no objects. Completed-only model quality excludes failed transport and must be reported separately from all-attempted system coverage."}
    manifest = {"schema_version": "verification_trial_v1", "session_id": sources[0][0]["session_id"],
        "created_at_utc": audit["created_at_utc"], "closed": True, "is_aggregate_saved_frame_trial": True,
        "experiment_scope": "OFFLINE_AGGREGATE_NOT_REAL_TIME", "source_frames_saved": len(records), "request_results": len(records),
        "continuous_raw_video_saved": False, "human_ground_truth_available": False, "records": records,
        "aggregate_audit": "aggregate_audit.json", "copied_old_model_comparisons": False}
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output / "aggregate_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (output / "README.txt").write_text(
        "OFFLINE AGGREGATE. No API/camera/inference or ledger write was performed.\n"
        "Source PNG bytes and raw local YOLO predictions come from the validated original trial.\n"
        "All-attempted coverage includes unavailable/incomplete/no-response placeholders with NO AI detections.\n"
        "complete_source_ids selects completed structured model outputs only; compare the previous model on the SAME source IDs.\n"
        "Semantic UNKNOWN is different from an API failure. Original GPT-5.4 labels/comparison PNGs were never borrowed.\n", encoding="utf-8")
    return {"directory": str(output), "records": len(records), "attempted_source_ids": attempted_ids,
        "complete_source_ids": complete_ids, "selected_source_ids": audit["selected_source_ids"],
        "unattempted_source_ids": audit["unattempted_source_ids"], "failures": failures,
        "audit": str(output / "aggregate_audit.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", required=True, type=Path)
    parser.add_argument("--output-parent", type=Path)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--completed-only", action="store_true", help="Explicit model-quality subset; default retains every attempted source")
    args = parser.parse_args(argv)
    print(json.dumps(aggregate_trial(args.run_directory, args.output_parent, ledger_path=args.ledger,
                                     completed_only=args.completed_only), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
