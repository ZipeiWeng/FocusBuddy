"""Package four saved-frame AI rechecks locally; no camera, API or accuracy claims.

The exported AVI is an explicitly labelled OFFLINE STILL SLIDESHOW. The actual
historical live videos are referenced in place, never copied or relabelled.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_scene_review import _validated_trial_source
from scripts.export_saved_verification_comparison import _copy, _json, _sha, _slideshow


IDENTITY = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
SCOPE = "OFFLINE_SOURCE_FRAME_REVIEW_NOT_LIVE_NOT_GROUND_TRUTH"


def _inside(root, path):
    root, path = local_path(root), local_path(path)
    if not path.is_relative_to(root):
        raise ValueError("Referenced input must stay inside its declared experiment directory")
    return path


def _one(paths, label):
    paths = list(paths)
    if len(paths) != 1:
        raise ValueError(f"Expected one {label}; found {len(paths)}")
    return paths[0]


def _same(first, second, fields, label):
    if any(first.get(k) != second.get(k) for k in fields):
        raise ValueError("Source identity/provenance mismatch: " + label)


def validate_inputs(recording, recheck):
    recording, recheck = local_path(recording), local_path(recheck)
    plan_path = recheck / "run_plan.json"
    summary_path = _one(recheck.glob("run_summary_*.json"), "run summary")
    plan, summary = _json(plan_path), _json(summary_path)
    if (plan.get("schema_version") != "learning_saved_frame_recheck_v1" or
            summary.get("schema_version") != plan["schema_version"] or
            summary.get("run_id") != plan.get("run_id")):
        raise ValueError("Recheck plan/summary do not describe the same supported run")
    original_trial = _inside(recording, plan["source_trial"])
    original_manifest_path = original_trial / "manifest.json"
    if _sha(original_manifest_path) != plan["source_manifest_sha256"]:
        raise ValueError("Historical source manifest SHA-256 changed")
    original_manifest = _json(original_manifest_path)
    trial = _inside(recheck, summary["trial"]["directory"])
    manifest_path = trial / "manifest.json"
    if summary["trial"].get("manifest_path") and local_path(summary["trial"]["manifest_path"]) != manifest_path:
        raise ValueError("Trial directory and manifest path disagree")
    manifest = _json(manifest_path)
    sources, attempts, records = plan.get("sources", []), summary.get("attempts", []), manifest.get("records", [])
    if len(sources) != 4 or len(attempts) != 4 or len(records) != 4:
        raise ValueError("This export requires exactly four prepared, completed source frames")
    prepared = {s["source_id"]: s for s in sources}
    attempted = {a["source_id"]: a for a in attempts}
    originals = {r["request_id"]: r for r in original_manifest.get("records", [])}
    if len(prepared) != 4 or len(attempted) != 4 or set(prepared) != set(attempted):
        raise ValueError("Prepared and completed source IDs must be unique and equal")
    validated, seen = [], set()
    for record in records:
        event, source = record.get("event") or {}, record.get("source") or {}
        identifier = event.get("source_id")
        if identifier not in prepared or identifier in seen or record.get("source_status") != "AVAILABLE":
            raise ValueError("Missing, duplicate or unavailable recheck source")
        seen.add(identifier)
        expected, attempt = prepared[identifier], attempted[identifier]
        _same(expected, source, (*IDENTITY, "image_sha256", "frame_width", "frame_height"), identifier)
        _same(expected, event, IDENTITY, identifier)
        _same(expected, attempt, IDENTITY, identifier)
        if event.get("original_request_id") != expected.get("original_request_id"):
            raise ValueError("Offline event is not tied to the prepared historical request")
        if event.get("request_id") != attempt.get("request_id") or record.get("request_id") != attempt.get("request_id"):
            raise ValueError("Attempt and trial request IDs disagree")
        old = originals.get(expected["original_request_id"])
        if old is None:
            raise ValueError("Original live request is missing")
        old_source, _, _, _ = _validated_trial_source(original_trial, old)
        _same(source, old_source, (*IDENTITY, "image_sha256", "raw_yolo", "all_local_detections"), identifier)
        _, _, image, _ = _validated_trial_source(trial, record)
        if image.shape[:2] != (source["frame_height"], source["frame_width"]):
            raise ValueError("Source dimensions disagree with original pixels")
        result, scene = event.get("result") or {}, event.get("scene_annotation") or {}
        if (result.get("annotation_transport_status") != "valid" or result.get("schema_validated") is not True or
                result.get("response_status") != "completed" or result.get("status") not in ("confirmed_candidate", "ambiguous", "unknown") or
                not attempt.get("structured_result_usable")):
            raise ValueError("Recheck has no usable completed structured result")
        _same(source, scene, IDENTITY, identifier)
        if scene.get("source_id") != identifier or scene.get("request_id") != event["request_id"]:
            raise ValueError("Scene annotation belongs to another source/request")
        if scene.get("observed_objects") != result.get("observed_objects"):
            raise ValueError("Scene and result observations differ")
        for obj in result.get("observed_objects", []):
            for child, parent in (("source_session_id", "session_id"), ("source_frame_id", "frame_id"),
                    ("source_sample_id", "sample_id"), ("source_frame_sha256", "source_frame_sha256")):
                if child in obj and obj[child] != source[parent]:
                    raise ValueError("Object annotation belongs to another source frame")
        comparison = record.get("comparison") or {}
        if (comparison.get("source_frame_id") != source["frame_id"] or
                comparison.get("ai_request_source_frame_id") != source["frame_id"]):
            raise ValueError("Stored comparison is not associated with this source frame")
        comparison_path = _inside(trial, trial / comparison["image_path"])
        if _sha(comparison_path) != comparison["image_sha256"]:
            raise ValueError("Comparison PNG SHA-256 changed")
        import cv2
        import numpy as np
        comparison_pixels = cv2.imdecode(np.frombuffer(comparison_path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if comparison_pixels is None:
            raise ValueError("Comparison PNG cannot be decoded")
        validated.append({"source_id": identifier, "source": source, "event": event, "attempt": attempt,
            "record": record, "original_live_result": (old.get("event") or {}).get("result") or {},
            "original_path": trial / source["image_path"], "comparison_path": comparison_path,
            "comparison_pixels": comparison_pixels})
    validated.sort(key=lambda v: (v["source"]["timestamp_utc"], v["source"]["frame_id"]))
    return {"recording": recording, "recheck": recheck, "summary": summary, "plan": plan,
        "trial": trial, "sources": validated, "input_paths": [plan_path, summary_path, manifest_path, original_manifest_path]}


def _video_references(recording):
    refs = []
    for folder in ("camera_test_media", "source_video"):
        root = recording / folder
        for path in root.glob("*/manifest.json") if root.is_dir() else []:
            data = _json(path)
            if not data.get("video_path"):
                continue
            video = _inside(path.parent, path.parent / data["video_path"])
            if not video.is_file():
                raise ValueError("Referenced original recording video is missing")
            refs.append({"manifest_path": str(path), "manifest_sha256": _sha(path), "video_path": str(video),
                "video_size_bytes": video.stat().st_size, "video_content": data.get("video_content"),
                "video_source": data.get("video_source"), "encoded_duration_seconds": data.get("encoded_duration_seconds"),
                "copied": False, "offline_ai_results_present_in_historical_video": False})
    return refs


def export(recording, recheck, output_parent=None, *, seconds_per_source=4., fps=10.):
    if (isinstance(seconds_per_source, bool) or not isinstance(seconds_per_source, (int, float)) or
            not math.isfinite(seconds_per_source) or not 0 < seconds_per_source <= 30 or
            isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 30):
        raise ValueError("Invalid slideshow duration or FPS")
    checked = validate_inputs(recording, recheck)
    references = _video_references(checked["recording"])
    parent = local_path(output_parent if output_parent is not None else ROOT / "data/Camera/comparison_exports")
    output = parent / ("learning_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    rows, evidence, images, files = [], [], [], []
    import cv2
    import numpy as np
    for index, entry in enumerate(checked["sources"], 1):
        source, event, attempt = entry["source"], entry["event"], entry["attempt"]
        result = event["result"]
        original_name, comparison_name = f"{index:02d}_frame_{source['frame_id']}_original.png", f"{index:02d}_frame_{source['frame_id']}_comparison.png"
        for role, path, name in (("original", entry["original_path"], original_name), ("comparison", entry["comparison_path"], comparison_name)):
            files.append({"source_id": entry["source_id"], "frame_id": source["frame_id"], "role": role,
                **_copy(path, output/name)})
        raw = source.get("raw_yolo") or {}
        local = source.get("all_local_detections", raw.get("raw_detections", []))
        objects = result.get("observed_objects", [])
        clear = sum(o.get("visibility") == "visible" and o.get("object_class") is not None and
            o.get("source_bbox_xyxy") is not None and isinstance(o.get("uncertainty"), (int, float)) and
            not isinstance(o["uncertainty"], bool) and o["uncertainty"] <= .3 for o in objects)
        encode = lambda value: json.dumps(value, ensure_ascii=False, allow_nan=False)
        rows.append({"source_id": entry["source_id"], **{k: source[k] for k in IDENTITY},
            "original_request_id": event["original_request_id"], "offline_request_id": event["request_id"],
            "local_model_name": raw.get("model_name", source.get("original_yolo_model")),
            "local_inference_status": raw.get("inference_status"), "local_inference_ms": raw.get("inference_ms"),
            "local_detection_count": len(local), "local_raw_detections_json": encode(local),
            "full_frame_raw_detections_json": encode(raw.get("raw_detections")), "local_inference_config_json": encode(raw.get("config")),
            "ai_model": result.get("model"), "ai_status": result["status"], "ai_latency_ms": result.get("latency_ms"),
            "ai_observation_count": len(objects), "ai_clear_localized_candidate_count": clear,
            "ai_uncertain_or_unlocalized_count": len(objects)-clear, "ai_observations_json": encode(objects),
            "ai_usage_json": encode(result.get("usage")), "estimated_cost_usd": result.get("estimated_cost_usd"),
            "original_png": original_name, "comparison_png": comparison_name, "scope": SCOPE})
        evidence.append({"source_id": entry["source_id"], "source": deepcopy(source), "offline_event": deepcopy(event),
            "original_live_result": deepcopy(entry["original_live_result"]), "attempt": deepcopy(attempt)})
        image = entry["comparison_pixels"]
        height, width = image.shape[:2]
        banner = np.zeros((height+64+(height+64)%2, width+width%2, 3), np.uint8)
        banner[64:64+height, :width] = image
        cv2.putText(banner, "OFFLINE SOURCE-FRAME REVIEW | NOT LIVE", (10,25), cv2.FONT_HERSHEY_SIMPLEX,.55,(0,225,255),1,cv2.LINE_AA)
        cv2.putText(banner, f"Still {index}/4 | original frame {source['frame_id']} | AI labels are unverified", (10,49),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,230,230),1,cv2.LINE_AA)
        images.append(banner)
    csv_path = output/"frame_comparison.csv"
    with csv_path.open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    evidence_path=output/"frame_evidence.json"
    with evidence_path.open("x",encoding="utf-8") as stream:
        json.dump({"schema_version":"learning_recheck_frame_evidence_v1","scope":SCOPE,"frames":evidence},stream,ensure_ascii=False,indent=2,allow_nan=False)
    slideshow=_slideshow(images,output/"offline_source_stills_NOT_LIVE.avi",fps=float(fps),seconds_per_source=float(seconds_per_source))
    errors=[v["original_live_result"].get("error_code") for v in checked["sources"]]
    manifest={"schema_version":"learning_recheck_export_v1","created_at_utc":datetime.now(timezone.utc).isoformat(),
        "recording":str(checked["recording"]),"recheck":str(checked["recheck"]),"scope":SCOPE,
        "source_ids_in_time_order":[v["source_id"] for v in checked["sources"]],"images":files,"slideshow":slideshow,
        "frame_csv":{"path":csv_path.name,"sha256":_sha(csv_path)},"complete_evidence":{"path":evidence_path.name,"sha256":_sha(evidence_path)},
        "historical_video_references":references,"historical_live_ai_error_codes":errors,
        "historical_live_ai_all_unavailable":all(v["original_live_result"].get("status") in ("error","unavailable") for v in checked["sources"]),
        "historical_video_note":"The original live AI requests failed/timed out; original error codes remain unchanged. These offline AI results were not present in that live video.",
        "accuracy_computed":False,"ground_truth_available":False,"ai_labels_are_ground_truth":False,
        "new_api_calls":0,"camera_opened":False,"new_model_inference":False,"original_data_modified":False,
        "offline_estimated_cost_usd":checked["summary"].get("lifetime_cost_or_reservations_usd"),
        "input_file_hashes":[{"path":str(p),"sha256":_sha(p)} for p in checked["input_paths"]]}
    with (output/"export_manifest.json").open("x",encoding="utf-8") as stream:
        json.dump(manifest,stream,ensure_ascii=False,indent=2,allow_nan=False)
    (output/"README.txt").write_text("OFFLINE SOURCE-FRAME REVIEW — NOT LIVE\n"
        "Four original PNGs and their recorded same-frame Local/AI comparisons are copied without modification.\n"
        "The AVI repeats four still comparisons for reading; it is not continuous camera or live AI footage.\n"
        "Historical live videos are referenced in export_manifest.json, never copied or overwritten. Their live AI requests failed/timed out.\n"
        "Raw local detections and complete AI observations remain separate in CSV/JSON. AI labels are unverified; no accuracy is computed.\n"
        "No camera, network, API or new inference was used for this export.\n",encoding="utf-8")
    return {"directory":str(output),"manifest":str(output/"export_manifest.json"),"frames_csv":str(csv_path),
        "slideshow":str(output/slideshow["path"]),"duration_seconds":slideshow["duration_seconds"],
        "original_images":4,"comparison_images":4,"accuracy_computed":False,"new_api_calls":0}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording",required=True);parser.add_argument("--recheck",required=True)
    parser.add_argument("--output-parent",default=str(ROOT/"data/Camera/comparison_exports"))
    parser.add_argument("--seconds-per-source",type=float,choices=(4.,5.),default=4.)
    parser.add_argument("--fps",type=float,default=10.)
    args=parser.parse_args(argv)
    print(json.dumps(export(args.recording,args.recheck,args.output_parent,seconds_per_source=args.seconds_per_source,fps=args.fps),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
