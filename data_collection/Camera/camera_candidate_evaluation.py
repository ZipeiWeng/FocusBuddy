"""Local, same-frame development evaluation of frozen V0 and trained V1.

Only the candidate export's test split is read. No camera, cloud, training,
deployment or model loading happens on import. Shared Pose/ROI inference is
also available to an explicitly selected live comparison owner.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_model_versions import file_hash, verify_baseline
from .camera_candidate_training import validate_dataset, _offline_runtime, _load_yolo
from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
from .hand_roi import HandROIProcessor


ROLES = ("baseline", "candidate")
VERSION = "camera_candidate_development_evaluation_v1"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _json(value):
    def converted(item):
        if hasattr(item, "item"):
            return item.item()
        if hasattr(item, "tolist"):
            return item.tolist()
        raise TypeError(type(item).__name__)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=converted)


def _write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(_json(value) + "\n")


def _verify_candidate_lineage(path, baseline, *, seen=None):
    path=local_path(path)
    seen=set() if seen is None else set(seen)
    if str(path) in seen or len(seen)>=20:raise ValueError("Candidate ancestry is cyclic or exceeds its bound")
    seen.add(str(path));value=json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version")!="camera_trained_candidate_v1" or value.get("training_completed") is not True:
        raise ValueError("Candidate ancestry requires completed actual training manifests")
    declared_baseline=verify_baseline(value["baseline_manifest"])
    if declared_baseline["sha256"]!=baseline["sha256"]:raise ValueError("Candidate ancestry changed its frozen V0")
    checkpoint=local_path(value["candidate_model_path"])
    if (file_hash(checkpoint)!=value.get("candidate_model_sha256") or
            value.get("candidate_model_sha256")==baseline["sha256"]):
        raise ValueError("Candidate ancestry checkpoint changed or equals frozen V0")
    if value.get("parent_model_sha256")!=baseline["sha256"]:
        parent=value.get("parent_candidate_manifest")
        if not parent:raise ValueError("A non-V0 training parent requires its manifest chain")
        parent=local_path(parent)
        if file_hash(parent)!=value.get("parent_candidate_manifest_sha256"):
            raise ValueError("Parent candidate manifest identity changed")
        previous=_verify_candidate_lineage(parent,baseline,seen=seen)
        if previous["candidate_model_sha256"]!=value["parent_model_sha256"]:
            raise ValueError("Candidate ancestry does not match the actual training parent")
    return value


def default_args():
    """Reuse formal Single-mode Pose defaults, without its camera/logging loop."""
    from .live_yolo import get_args
    return get_args(["--recording-mode", "ephemeral", "--ai-verification", "off",
        "--pose-fps", "0", "--no-hand-roi", "--no-screen-roi", "--no-preview",
        "--conf", ".25", "--iou", ".5", "--imgsz", "640", "--device", "cpu"])


class SharedHandROIPair:
    """Two loaded detectors with one current-frame Pose and common ROI geometry.

    ``inference`` has the existing infer_frame(model,name,pixels,args,warmed=)
    signature. ``pose_pipeline`` can be an injected process/close test double.
    The caller owns models and camera; this helper owns only the Pose pipeline.
    """
    def __init__(self, models, model_names, args, session_id, *, inference=None,
                 pose_pipeline=None, independent_stills=True, warmed=None):
        from .live_yolo import infer_frame
        from .single_camera_observation import SingleObservationPipeline
        if set(models) != set(ROLES) or set(model_names) != set(ROLES):
            raise ValueError("Exactly baseline and candidate model objects/names are required")
        self.models, self.model_names = dict(models), dict(model_names)
        self.args = deepcopy(args)
        self.args.hand_roi = False; self.args.screen_roi = False
        self.args.ai_verification = "off"; self.args.recording_mode = "ephemeral"
        self.args.pose_fps = 0.; self.args.yolo_fps = 0.
        self.args.no_preview = True; self.args.auto_screenshots = False
        self.inference = inference or infer_frame
        self.session_id, self.independent_stills = session_id, independent_stills
        self.warmed = warmed or {role: False for role in ROLES}
        self.pipeline = pose_pipeline or SingleObservationPipeline(self.args, Path("."), session_id)
        self._roi_pixels = {role: [] for role in ROLES}
        self.processors = {role: HandROIProcessor(self._callback(role), model_names[role],
            size_multiplier=getattr(args, "hand_roi_size_multiplier", 2.4),
            min_fraction=getattr(args, "hand_roi_min_fraction", .20),
            max_fraction=getattr(args, "hand_roi_max_fraction", .65)) for role in ROLES}

    def _callback(self, role):
        def infer(pixels):
            self._roi_pixels[role].append(_sha(pixels.tobytes()))
            return self.inference(self.models[role], self.model_names[role], pixels.copy(), self.args,
                                  warmed=self.warmed.get(role, False))
        return infer

    def reset(self, reason="CAMERA_DISCONNECTED"):
        for attribute in ("motion", "reliability"):
            component = getattr(self.pipeline, attribute, None)
            if component is not None:
                component.reset(reason)
        for attribute in ("_last_pose", "_previous_sample"):
            if hasattr(self.pipeline, attribute):
                setattr(self.pipeline, attribute, None)
        if hasattr(self.pipeline, "reset"):
            self.pipeline.reset(reason)

    def infer(self, frame, meta):
        began = time.perf_counter(); digest = _sha(frame.tobytes())
        common_meta = deepcopy(meta)
        if common_meta.get("source_frame_sha256", digest) != digest:
            raise ValueError("The input image does not match its shared source identity")
        common_meta.update(session_id=self.session_id, source_frame_sha256=digest,
            camera_status="CONNECTED", frame_width=frame.shape[1], frame_height=frame.shape[0])
        if self.independent_stills:
            self.reset("INDEPENDENT_SAVED_FRAME")
        full = {role: self.inference(self.models[role], self.model_names[role], frame.copy(), self.args,
                                    warmed=self.warmed.get(role, False)) for role in ROLES}
        # Pose is deliberately run once on V0's person boxes. V1 never gets a
        # different crop, even when its person predictions differ from V0.
        visual = self.pipeline.process(frame.copy(), deepcopy(common_meta), deepcopy(full["baseline"]))
        pose = visual["pose"]; motion = visual.get("motion") or {}
        common_meta["camera_motion_status"] = motion.get("camera_motion_status")
        self._roi_pixels = {role: [] for role in ROLES}
        hand = {role: self.processors[role].process(frame.copy(), pose=deepcopy(pose),
                    full_frame=deepcopy(full["baseline"]), meta=deepcopy(common_meta)) for role in ROLES}
        signatures = {}
        for role in ROLES:
            signatures[role] = [{"hand": roi["hand"], "roi_xyxy": roi["roi_xyxy"],
                "crop_pixel_sha256": pixel_hash} for roi, pixel_hash in zip(hand[role]["rois"], self._roi_pixels[role])]
            if len(signatures[role]) != len(hand[role]["rois"]):
                raise ValueError("A shared hand crop was not passed to its detector")
        if signatures["baseline"] != signatures["candidate"]:
            raise ValueError("Baseline and candidate did not analyze identical hand ROI pixels/bounds")
        if _sha(frame.tobytes()) != digest:
            raise ValueError("An inference callback changed the common source image")
        return {"full_frame": full, "hand_roi": hand, "common_pose": deepcopy(pose),
            "common_motion": deepcopy(motion), "roi_signature": signatures["baseline"],
            "same_source_frame_sha256": digest, "pair_processing_ms": (time.perf_counter()-began)*1000,
            "pose_and_roi_geometry_source": "baseline_full_frame_only_shared_by_both"}

    def close(self):
        return self.pipeline.close()


def _clean_output(output):
    return {key: deepcopy(value) for key, value in output.items() if key != "annotated_frame"}


def category_set(detections):
    values = {canonical_class(item.get("class_name")) for item in detections if isinstance(item, dict)}
    return sorted(value for value in values if value not in (None, "unknown", "uncertain", "no_object"))


def category_metric(predicted, truth):
    predicted, truth = set(predicted), set(truth)
    tp, fp, fn = len(predicted & truth), len(predicted-truth), len(truth-predicted)
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        "correct_classes": sorted(predicted & truth), "wrong_classes": sorted(predicted-truth),
        "missed_classes": sorted(truth-predicted)}


def combined_detections(pair, role):
    full = pair["full_frame"][role]
    values = deepcopy(full.get("raw_detections") or []) if full.get("inference_status") == "OK" else []
    for roi in pair["hand_roi"][role]["rois"]:
        if roi.get("inference_status") == "OK" and roi.get("mapping_status") == "OK":
            values.extend(deepcopy(roi.get("mapped_detections") or []))
    return values


def _summarize(rows, role):
    scored = [row for row in rows if row["paired_score_valid"]]
    tp = fp = fn = 0
    for row in scored:
        metric = row["policies"][role]["metrics"]
        tp += metric["true_positive"]; fp += metric["false_positive"]; fn += metric["false_negative"]
    times = [row["policies"][role]["detector_inference_ms"] for row in rows]
    times = sorted(value for value in times if value is not None)
    p95 = None
    if times:
        index = (len(times)-1)*.95; lower = int(index)
        p95 = times[lower] + (times[min(lower+1, len(times)-1)]-times[lower])*(index-lower)
    return {"scored_frames": len(scored), "unscored_frames": len(rows)-len(scored),
        "true_positive": tp, "false_positive": fp, "false_negative": fn,
        "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
        "f1": 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
        "mean_detector_inference_ms": statistics.mean(times) if times else None,
        "p95_detector_inference_ms": p95}


def _comparison_image(frame, pair, identity):
    import cv2
    import numpy as np
    panels = []
    for role, title in (("baseline", "V0 ORIGINAL + SHARED HAND ROI | NO AI"),
                        ("candidate", "V1 TRAINED + SHARED HAND ROI | NO AI")):
        panel = frame.copy()
        for roi in pair["roi_signature"]:
            cv2.rectangle(panel, tuple(roi["roi_xyxy"][:2]), tuple(roi["roi_xyxy"][2:]), (255, 180, 0), 1)
        for detection in combined_detections(pair, role):
            box = detection.get("bbox_xyxy")
            if not box:
                box = [detection.get("bbox_"+axis) for axis in ("x1", "y1", "x2", "y2")]
            if any(value is None for value in box):
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            roi_detection = detection.get("detection_source", "").endswith("hand_roi")
            color = (0, 170, 255) if roi_detection else (20, 220, 80)
            cv2.rectangle(panel, (x1,y1), (x2,y2), color, 2)
            text = f"{canonical_class(detection.get('class_name'))} {detection.get('confidence',0):.2f}"
            cv2.putText(panel, text, (max(0,x1), max(14,y1-3)), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1)
        header = np.zeros((90, frame.shape[1], 3), np.uint8)
        cv2.putText(header, title, (8,23), cv2.FONT_HERSHEY_SIMPLEX, .43, (230,230,230), 1)
        cv2.putText(header, "OFFLINE SAME-FRAME STILL - NOT LIVE", (8,45), cv2.FONT_HERSHEY_SIMPLEX, .44, (0,220,255), 1)
        cv2.putText(header, f"source frame {identity['frame_id']} | {pair['hand_roi'][role]['status']}", (8,68),
                    cv2.FONT_HERSHEY_SIMPLEX, .4, (230,230,230), 1)
        panels.append(np.vstack((header,panel)))
    return np.hstack(panels)


def evaluate_candidate(candidate_manifest, *, output_parent="data/Camera/comparison_exports/trained_candidates",
                       save_images=False, model_factory=None, inference=None, pose_factory=None):
    """Explicitly run saved test frames only, never a live camera or AI API."""
    manifest_path = local_path(candidate_manifest)
    if manifest_path.is_dir():
        manifest_path = manifest_path / "candidate_manifest.json"
    raw_manifest = manifest_path.read_bytes(); candidate = json.loads(raw_manifest)
    if (candidate.get("schema_version") != "camera_trained_candidate_v1"
            or candidate.get("training_completed") is not True):
        raise ValueError("A completed actual trained candidate manifest is required")
    baseline = verify_baseline(candidate["baseline_manifest"])
    _verify_candidate_lineage(manifest_path,baseline)
    checkpoint = local_path(candidate["candidate_model_path"])
    if (file_hash(checkpoint) != candidate.get("candidate_model_sha256")
            or candidate["candidate_model_sha256"] == baseline["sha256"]):
        raise ValueError("Baseline/candidate weight identities changed or are identical")
    dataset = validate_dataset(candidate["dataset"]["dataset_yaml"], pilot=True)
    if dataset["manifest_sha256"] != candidate["dataset"]["manifest_sha256"]:
        raise ValueError("Reviewed dataset changed since actual candidate training")
    data_root = local_path(dataset["dataset_root"])
    data_manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    selected = [sample for sample in data_manifest["samples"] if sample["split"] == "test"]
    if not selected:
        raise ValueError("There are no untouched-by-training test-split originals")
    output = local_path(output_parent) / ("candidate_evaluation_"+_stamp().replace(":", "").replace(".", "_")+"_"+uuid4().hex[:8])
    for protected in (manifest_path.parent, local_path(candidate["baseline_manifest"]).parent, data_root):
        if output.is_relative_to(protected):
            raise ValueError("Evaluation outputs must remain outside weights and reviewed inputs")
    output.mkdir(parents=True, exist_ok=False)
    (output / ".gitignore").write_text("*\n", encoding="utf-8")
    args = default_args(); session_id = uuid4().hex
    weights = {"baseline": baseline["model_path"], "candidate": str(checkpoint)}
    rows = []; image_artifacts = []; pair = None
    with _offline_runtime(output):
        import cv2
        import numpy as np
        models = {role: (model_factory or _load_yolo)(path) for role, path in weights.items()}
        pose = pose_factory(args, session_id) if pose_factory else None
        pair = SharedHandROIPair(models, weights, args, session_id, inference=inference, pose_pipeline=pose)
        try:
            for index, sample in enumerate(selected):
                image_path = data_root / "images" / "test" / (sample["sample_id"]+".png")
                encoded = image_path.read_bytes()
                if _sha(encoded) != sample["image_sha256"]:
                    raise ValueError("A selected test original changed")
                frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
                if frame is None or _sha(frame.tobytes()) != sample["source_frame_sha256"]:
                    raise ValueError("Selected test pixels do not match human annotation")
                if index == 0 and inference is None:
                    from .live_yolo import warmup_models
                    pair.warmed = warmup_models(models, frame, args)
                meta = {"session_id": session_id, "frame_id": sample["frame_id"], "sample_id": sample["sample_id"],
                    "timestamp_utc": sample.get("timestamp_utc"), "received_monotonic": time.monotonic(),
                    "source_frame_sha256": sample["source_frame_sha256"], "config": {}}
                observed = pair.infer(frame, meta)
                truth = category_set(sample["annotations"])
                valid = all(observed["full_frame"][role].get("inference_status") == "OK" and
                    observed["hand_roi"][role]["status"] in ("ROI_OK", "FULL_FRAME_FALLBACK") for role in ROLES)
                row = {"session_id": sample["session_id"], "evaluation_session_id": session_id,
                    "frame_id": sample["frame_id"], "sample_id": sample["sample_id"],
                    "timestamp_utc": sample.get("timestamp_utc"), "evaluated_at_utc": _stamp(),
                    "source_frame_sha256": sample["source_frame_sha256"], "image_sha256": sample["image_sha256"],
                    "source_image_path": str(image_path), "source_split": "test", "truth_classes": truth,
                    "paired_score_valid": valid, "pose": observed["common_pose"], "motion": observed["common_motion"],
                    "shared_roi_signature": observed["roi_signature"], "pair_processing_ms": observed["pair_processing_ms"],
                    "policies": {}}
                for role in ROLES:
                    full = observed["full_frame"][role]; hand = observed["hand_roi"][role]
                    predicted = category_set(combined_detections(observed, role))
                    row["policies"][role] = {"full_frame": _clean_output(full), "hand_roi": hand,
                        "predicted_classes": predicted, "full_frame_only_classes": category_set(full.get("raw_detections") or []),
                        "metrics": category_metric(predicted, truth) if valid else None,
                        "score_status": "scored_category_presence" if valid else "not_scored_paired_inference_failure",
                        "detector_inference_ms": (full.get("inference_ms") or 0)+(hand.get("additional_inference_ms") or 0)}
                rows.append(row)
                if save_images:
                    images = output / "images"; images.mkdir(exist_ok=True)
                    original_path = images / f"test_{index+1:02d}_original.png"
                    comparison_path = images / f"test_{index+1:02d}_comparison_NOT_LIVE.png"
                    with original_path.open("xb") as stream: stream.write(encoded)
                    ok, comparison = cv2.imencode(".png", _comparison_image(frame, observed, sample))
                    if not ok: raise ValueError("Could not encode comparison image")
                    with comparison_path.open("xb") as stream: stream.write(comparison.tobytes())
                    image_artifacts.append({"original":str(original_path),"comparison":str(comparison_path),
                        "original_sha256":file_hash(original_path),"comparison_sha256":file_hash(comparison_path)})
        finally:
            if pair is not None: pair.close()
    verify_baseline(candidate["baseline_manifest"])
    if (file_hash(checkpoint) != candidate["candidate_model_sha256"]
            or manifest_path.read_bytes() != raw_manifest
            or validate_dataset(candidate["dataset"]["dataset_yaml"], pilot=True) != dataset):
        raise ValueError("A protected evaluation input changed")
    summary = {"schema_version": VERSION, "created_at_utc": _stamp(), "candidate_manifest_sha256": _sha(raw_manifest),
        "baseline_model_sha256": baseline["sha256"], "candidate_model_sha256": candidate["candidate_model_sha256"],
        "model_paths": weights, "test_frames":len(rows), "only_test_split_processed": True,
        "metrics":{role:_summarize(rows,role) for role in ROLES}, "frame_rows":rows,
        "inference_parameters":{"conf":args.conf,"iou":args.iou,"imgsz":args.imgsz,"device":args.device},
        "pose_model":args.pose_model,"pose_input":args.pose_input,"shared_pose_and_roi":True,
        "roi_geometry_source":"baseline full-frame person boxes, same Pose/reliability and crop pixels for both",
        "metric_scope":"per-frame canonical class-set presence, not IoU and not explicit per-proposal checkmarks",
        "development_exposed":True,"final_acceptance_eligible":False,"cross_environment_80_percent_validated":False,
        "api_calls":0,"camera_connections":0,"training_started":False,"original_files_modified":False,
        "images_opt_in":bool(save_images),"images":image_artifacts,"live_video_recorded":False,
        "limitations":["Only a tiny previously exposed development test split; cannot establish generalisation or 80% achievement.",
            "This category-set metric differs from the earlier explicit-target 62.26%/63.64% quick-review metric.",
            "AI is disabled; this isolates the trained local detector contribution. No claim of V1+AI performance.",
            "Missing or unreliable wrists cause shared full-frame fallback, not an empty-hand inference."]}
    _write_new(output / "summary.json", summary)
    with (output / "same_frame_predictions.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256",
            "truth_classes","pose","shared_roi_signature","baseline_full_frame","baseline_hand_roi","candidate_full_frame",
            "candidate_hand_roi","baseline_metrics","candidate_metrics","pair_processing_ms"));writer.writeheader()
        for row in rows:
            record={key:row[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256","pair_processing_ms")}
            for key in ("truth_classes","pose","shared_roi_signature"):record[key]=_json(row[key])
            for role in ROLES:
                for key in ("full_frame","hand_roi","metrics"):record[role+"_"+key]=_json(row["policies"][role][key])
            writer.writerow(record)
    pct=lambda value:"不可评" if value is None else f"{100*value:.2f}%"
    lines=["# 已训练 V1 与冻结 V0：同帧本地开发测试","",
        "仅使用导出数据的 test 集；两侧共同使用 V0 人物框、Pose Heavy、安全人物裁剪、可靠性过滤及同一手部 ROI。没有调用 AI。","",
        "| 方案 | 可评帧 | 类别正确率 Precision | 类别覆盖率 Recall | F1 | 误认 | 漏认 |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for role,title in (("baseline","V0 原版＋共享 Hand ROI"),("candidate","V1 已训练＋共享 Hand ROI")):
        metric=summary["metrics"][role]
        lines.append("| "+" | ".join((title,str(metric["scored_frames"]),*(pct(metric[key]) for key in ("precision","recall","f1")),
            str(metric["false_positive"]),str(metric["false_negative"])))+" |")
    lines.extend(["","同帧同类只计一次，以人工真实框的类别集合为参考；零可靠手腕时双方均保留全画面检测。",
        "模型及 ROI 原始结果、阈值、耗时、UTC、帧号和像素哈希保留在 CSV 与 summary.json。",
        "本测试仅是少量已经展示/用于开发的旧画面，不是未暴露的泛化验收，不能宣称跨环境达到 80%。",
        "类别集合口径与上轮逐候选勾叉的 62.26% 不同，两组百分比不能直接比较；本报告也不评价 V1＋AI。",
        "如保存对照 PNG，均标为 OFFLINE / NOT LIVE，不是新录制的实时视频。"])
    (output/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(output),"report":str(output/"report_zh.md"),"summary":str(output/"summary.json"),
        "metrics":summary["metrics"],"test_frames":len(rows),"api_calls":0,"camera_connections":0}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest",required=True)
    parser.add_argument("--output-parent",default="data/Camera/comparison_exports/trained_candidates")
    parser.add_argument("--save-images",action="store_true",help="Explicit local original/comparison PNG copies, no video")
    args=parser.parse_args(argv)
    result=evaluate_candidate(args.candidate_manifest,output_parent=args.output_parent,save_images=args.save_images)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


if __name__=="__main__":main()
