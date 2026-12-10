"""Local baseline/candidate YOLO comparison on exactly the same camera frame.

Two explicit local weight files are required; no downloads, AI API, training or
deployment. Video and periodic image persistence are separate opt-in flags.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_motion_logger import DEFAULT_CAMERA_URL
from .camera_test_media import CameraTestMediaRecorder
from .live_camera import LatestFrameReader
from .live_yolo import _open_capture, compose_display, infer_frame, predict_options, timestamp_utc, warmup_models
from .verification_scene_review import _write
from .yolo_disagreement import SnapshotCapture


FIELDS=("session_id","frame_id","sample_id","timestamp_utc","camera_status","source_frame_sha256",
    "frame_width","frame_height","overall_fps","baseline_model_sha256","candidate_model_sha256",
    "baseline_model_name","candidate_model_name","baseline_effective_config","candidate_effective_config",
    "baseline_inference_status","candidate_inference_status","baseline_inference_ms","candidate_inference_ms",
    "baseline_raw_detections","candidate_raw_detections","baseline_canonical_detections","candidate_canonical_detections",
    "baseline_error","candidate_error","inference_config","taxonomy_version",
    "shared_hand_roi","shared_source_frame_sha256","shared_pose","shared_motion","shared_roi_signature",
    "pair_processing_ms","baseline_full_frame_output","candidate_full_frame_output",
    "baseline_hand_roi_output","candidate_hand_roi_output")


def validate_weights(baseline, candidate):
    result={}
    for role, path in (("baseline",baseline),("candidate",candidate)):
        path=local_path(path)
        if not path.is_file() or path.suffix.lower()!=".pt":
            raise ValueError(f"{role}: an existing local .pt file is required; downloads are disabled")
        result[role]={"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    if result["baseline"]["sha256"]==result["candidate"]["sha256"]:
        raise ValueError("Baseline and candidate weights are identical; this is not a before/after model comparison")
    return result


def infer_pair(frame, models, args, *, warmed=None, inference=None):
    """Copy identical source pixels per model; canonical names never replace raw."""
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class, label_zh
    inference=inference or infer_frame
    outputs={}
    for role in ("baseline","candidate"):
        output=inference(models[role],str(getattr(args,role)),frame.copy(),args,warmed=bool((warmed or {}).get(role)))
        output=deepcopy(output)
        canonical=[]
        for detection in output.get("raw_detections") or []:
            item=deepcopy(detection); raw=detection.get("class_name")
            name=canonical_class(raw)
            item.update(raw_class_name=raw,canonical_class=name,label_zh=label_zh(name),taxonomy_version=TAXONOMY_VERSION)
            canonical.append(item)
        output["canonical_detections"]=canonical if output.get("raw_detections") is not None else None
        output["taxonomy_version"]=TAXONOMY_VERSION
        outputs[role]=output
    return outputs


def display_outputs(outputs):
    display=deepcopy(outputs)
    for item in display.values():
        item["annotated_frame"]=None
        item["raw_detections"]=[dict(d,class_name=d["canonical_class"] or "UNKNOWN")
            for d in item.get("canonical_detections") or []]
    return display


def _shared_pose_args(args):
    """Reuse production defaults without logging, AI, another reader or weights."""
    from .live_yolo import get_args as live_args
    options=["--recording-mode","ephemeral","--ai-verification","off","--pose-fps","0",
             "--no-hand-roi","--no-screen-roi","--no-preview"]
    if getattr(args,"pose_model",None):options.extend(("--pose-model",args.pose_model))
    result=live_args(options)
    for name in ("conf","iou","imgsz","max_det","device","warmup"):
        setattr(result,name,getattr(args,name))
    result.model=args.baseline
    return result


def _shared_outputs(frame, meta, pair):
    """Validate common source/crops and merge only each weight's own detections."""
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class, label_zh
    digest=hashlib.sha256(frame.tobytes()).hexdigest()
    if pair.get("same_source_frame_sha256")!=digest or meta.get("source_frame_sha256")!=digest:
        raise ValueError("Shared ROI pair does not belong to this exact source frame")
    signatures=pair.get("roi_signature")
    if not isinstance(signatures,list):raise ValueError("Shared ROI signature list is required")
    height,width=frame.shape[:2]
    geometry=[]
    for signature in signatures:
        bounds=signature.get("roi_xyxy")
        if (not isinstance(bounds,(list,tuple)) or len(bounds)!=4 or
                any(type(value) is not int for value in bounds)):
            raise ValueError("Shared crop bounds must be exact integer source coordinates")
        x1,y1,x2,y2=bounds
        if not(0<=x1<x2<=width and 0<=y1<y2<=height):raise ValueError("Shared crop is outside source pixels")
        if hashlib.sha256(frame[y1:y2,x1:x2].copy().tobytes()).hexdigest()!=signature.get("crop_pixel_sha256"):
            raise ValueError("Shared crop pixel hash disagrees with this frame")
        geometry.append((signature.get("hand"),list(bounds)))
    outputs={}
    for role in ("baseline","candidate"):
        full=pair["full_frame"][role];hand=pair["hand_roi"][role]
        if [(roi.get("hand"),list(roi.get("roi_xyxy") or [])) for roi in hand.get("rois",[])]!=geometry:
            raise ValueError("Both weights must infer exactly the same shared hand crops")
        if hand.get("source_frame_sha256",digest)!=digest:
            raise ValueError("Hand observations belong to another source frame")
        detections=deepcopy(full.get("raw_detections"))
        roi_detections=[deepcopy(item) for roi in hand.get("rois",[])
                        if roi.get("inference_status")=="OK" and roi.get("mapping_status")=="OK"
                        for item in roi.get("mapped_detections") or []]
        for detection in roi_detections:
            for field in ("session_id","frame_id","sample_id"):
                if detection.get(field,meta.get(field))!=meta.get(field):
                    raise ValueError("Mapped ROI detection has a different source identity")
        if detections is not None:detections.extend(roi_detections)
        elif roi_detections:detections=roi_detections
        canonical=[]
        for detection in detections or []:
            name=canonical_class(detection.get("class_name"))
            canonical.append(dict(detection,raw_class_name=detection.get("class_name"),canonical_class=name,
                                  label_zh=label_zh(name),taxonomy_version=TAXONOMY_VERSION))
        output={key:deepcopy(value) for key,value in full.items() if key!="annotated_frame"}
        output.update(raw_detections=detections,canonical_detections=canonical if detections is not None else None,
                      annotated_frame=None,taxonomy_version=TAXONOMY_VERSION,
                      inference_ms=(full["inference_ms"]+(hand.get("additional_inference_ms") or 0))
                      if full.get("inference_ms") is not None else None)
        if full.get("inference_status")!="OK":output["inference_status"]="FULL_FRAME_ERROR"
        elif hand.get("status") in ("ROI_PARTIAL","ROI_ERROR"):output["inference_status"]="PARTIAL_ROI_FAILURE"
        outputs[role]=output
    return outputs


def _shared_display(frame,outputs,meta,state,pair,cv2,np):
    original=frame.copy()
    for signature in pair["roi_signature"]:
        x1,y1,x2,y2=signature["roi_xyxy"]
        cv2.rectangle(original,(x1,y1),(x2-1,y2-1),(0,190,255),1)
        cv2.putText(original,"COMMON "+str(signature["hand"])+" ROI",(x1,max(12,y1-3)),
                    cv2.FONT_HERSHEY_SIMPLEX,.35,(0,190,255),1,cv2.LINE_AA)
    shown=display_outputs(outputs)
    for role,item in shown.items():
        for detection in item["raw_detections"]:
            if detection.get("detection_stage","").startswith("hand_roi") or detection.get("bbox_roi_xyxy") is not None:
                detection["class_name"]="ROI "+detection["class_name"]
    labeled={"V0 BASELINE":shown["baseline"],"V1 TRAINED":shown["candidate"]}
    image=compose_display(original,labeled,meta,state,cv2,np)
    footer=np.zeros((54,image.shape[1],3),np.uint8)
    pose=pair.get("common_pose") or {};statuses=[]
    for role in ("baseline","candidate"):
        hand=pair["hand_roi"][role]
        statuses.append(role+": "+str(hand.get("status"))+" "+str(hand.get("fallback_reason") or ""))
    for line,text in enumerate((f"SHARED Pose: {pose.get('status','UNKNOWN')} | ROI count {len(pair['roi_signature'])} | pair {pair.get('pair_processing_ms')} ms",
                                " | ".join(statuses))):
        cv2.putText(footer,text[:max(40,image.shape[1]//6)],(7,19+line*24),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,210,255),1,cv2.LINE_AA)
    return np.vstack((image,footer))


def csv_row(meta, outputs, weights, args, *, pair=None):
    row={k:meta.get(k) for k in FIELDS if k in meta}
    row["inference_config"]=json.dumps(predict_options(args),sort_keys=True)
    for role in ("baseline","candidate"):
        item=outputs.get(role) or {}
        row[role+"_model_sha256"]=weights[role]["sha256"]
        row[role+"_model_name"]=item.get("model_name",weights[role]["path"] if "path" in weights[role] else None)
        row[role+"_effective_config"]=json.dumps(item.get("config"),ensure_ascii=False,allow_nan=False)
        row[role+"_inference_status"]=item.get("inference_status","NOT_RUN_CAMERA_UNAVAILABLE")
        row[role+"_inference_ms"]=item.get("inference_ms")
        row[role+"_error"]=item.get("error")
        row[role+"_raw_detections"]=json.dumps(item.get("raw_detections"),ensure_ascii=False,allow_nan=False)
        row[role+"_canonical_detections"]=json.dumps(item.get("canonical_detections"),ensure_ascii=False,allow_nan=False)
        if item.get("taxonomy_version"):row["taxonomy_version"]=item["taxonomy_version"]
    row["shared_hand_roi"]=getattr(args,"shared_hand_roi",False)
    if pair is not None:
        def numeric(value):
            if hasattr(value,"item"):return value.item()
            if hasattr(value,"tolist"):return value.tolist()
            raise TypeError("Unsupported structured ROI metadata: "+type(value).__name__)
        def packed(value):return json.dumps(value,ensure_ascii=False,allow_nan=False,default=numeric)
        row.update(shared_source_frame_sha256=pair["same_source_frame_sha256"],pair_processing_ms=pair.get("pair_processing_ms"))
        for field,key in (("shared_pose","common_pose"),("shared_motion","common_motion"),("shared_roi_signature","roi_signature")):
            row[field]=packed(pair.get(key))
        for role in ("baseline","candidate"):
            full={key:value for key,value in pair["full_frame"][role].items() if key!="annotated_frame"}
            row[role+"_full_frame_output"]=packed(full)
            row[role+"_hand_roi_output"]=packed(pair["hand_roi"][role])
    return row


def run(args):
    # Validate *before* importing/loading Ultralytics or opening any camera.
    weights=validate_weights(args.baseline,args.candidate)
    from .camera_object_taxonomy import TAXONOMY_VERSION
    import cv2
    import numpy as np
    import ultralytics
    models={role:ultralytics.YOLO(info["path"]) for role,info in weights.items()}
    session=uuid4().hex
    directory=local_path(args.output_parent)/("paired_"+session[:12]);directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    media=CameraTestMediaRecorder(directory/"media",record_video=args.record_video,snapshot_interval=args.snapshot_interval,fps=args.video_fps)
    snapshots=SnapshotCapture(directory,enabled=True)
    reader=LatestFrameReader(lambda:_open_capture(cv2,args),timestamp=timestamp_utc).start()
    manifest={"schema_version":"paired_local_yolo_comparison_v1","session_id":session,"models":weights,
        "taxonomy_version":TAXONOMY_VERSION,"inference_config":predict_options(args),"same_source_pixels_per_pair":True,
        "image_resolution_policy":"original camera pixels, no requested resolution increase",
        "ai_api_calls":0,"third_model_loaded":False,"training_started":False,"candidate_automatically_deployed":False,
        "candidate_training_provenance":"User-supplied candidate checkpoint; this tool does not certify training or accuracy",
        "record_video_opt_in":args.record_video,"periodic_snapshots_opt_in":args.snapshot_interval>0,"closed":False,
        "shared_hand_roi":getattr(args,"shared_hand_roi",False),
        "shared_roi_policy":"one baseline person geometry + one Pose/reliability pass; same crop pixels for both weights" if getattr(args,"shared_hand_roi",False) else None,
        "roi_internal_full_frame_reference":("Both HandROI processors use baseline full-frame geometry and phone-comparison reference. "
            "Use each role's separately recorded full_frame_output for its own detector counts.") if getattr(args,"shared_hand_roi",False) else None}
    _write(directory/"manifest.json",manifest)
    state={"auto":False,"auto_count":0,"max_auto":0,"snapshot_status":"S: save one explicit source/comparison pair",
           "paused":False,"scale":args.scale}
    started=time.monotonic();count=0;valid_count=0;warmed=None;last=None;shared=None
    try:
        with (directory/"paired_detections.csv").open("x",encoding="utf-8-sig",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=FIELDS);writer.writeheader()
            while not args.max_seconds or time.monotonic()-started<args.max_seconds:
                packet=reader.read(timeout=.05)
                if packet is None:
                    if not args.no_preview and cv2.waitKey(1)&255 in (27,ord('q')):break
                    continue
                frame=packet["frame"];count+=1
                meta={"session_id":session,"frame_id":count,"sample_id":uuid4().hex,"timestamp_utc":packet["timestamp_utc"],
                    "camera_status":packet["camera_status"],"received_monotonic":packet["received_monotonic"],"overall_fps":0.}
                if frame is None:
                    if shared is not None:shared.reset(reason="CAMERA_DISCONNECTED")
                    writer.writerow(csv_row(meta,{},weights,args));stream.flush()
                    if not args.no_preview and last is not None:
                        view=last.copy();cv2.rectangle(view,(0,0),(view.shape[1],60),(0,0,0),-1)
                        cv2.putText(view,"CAMERA DISCONNECTED - old preview; no inference",(8,30),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
                        cv2.imshow("FocusBuddy Baseline | Candidate (same frame)",view)
                    if args.max_frames and count>=args.max_frames:break
                    continue
                valid_count+=1
                meta.update(source_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),frame_width=frame.shape[1],frame_height=frame.shape[0])
                if warmed is None:warmed=warmup_models(models,frame,args)
                pair=None
                if getattr(args,"shared_hand_roi",False):
                    if shared is None:
                        from .camera_candidate_evaluation import SharedHandROIPair
                        shared=SharedHandROIPair(models,{role:weights[role]["path"] for role in models},
                            _shared_pose_args(args),session,inference=infer_frame,warmed=warmed,independent_stills=False)
                    pair=shared.infer(frame,meta)
                    outputs=_shared_outputs(frame,meta,pair)
                else:outputs=infer_pair(frame,models,args,warmed=warmed)
                meta["overall_fps"]=valid_count/max(time.monotonic()-started,1e-9)
                writer.writerow(csv_row(meta,outputs,weights,args,pair=pair));stream.flush()
                view=(_shared_display(frame,outputs,meta,state,pair,cv2,np) if pair is not None else
                      compose_display(frame,display_outputs(outputs),meta,state,cv2,np))
                media.observe(frame,view,meta,timestamp_seconds=time.monotonic())
                if not args.no_preview:cv2.imshow("FocusBuddy Baseline | Candidate (same frame)",view)
                last=view
                key=cv2.waitKey(1)&255 if not args.no_preview else -1
                if key in (27,ord('q')):break
                if key==ord('s'):
                    saved=snapshots.save(session_id=session,frame_id=count,timestamp_utc=meta["timestamp_utc"],comparison=view,original=frame,manual=True)
                    state["snapshot_status"]=str(saved["capture_id"])
                if args.max_frames and count>=args.max_frames:break
    finally:
        closed=reader.close(timeout=6.)
        if shared is not None:
            try:shared.close()
            except Exception as error:manifest["shared_pose_cleanup_error"]=type(error).__name__
        media_state=media.close()
        if not args.no_preview:cv2.destroyAllWindows()
        manifest.update(closed=True,camera_reader_closed=closed,record_count=count,valid_frame_count=valid_count,media=media_state,
                        baseline_sha256_after=hashlib.sha256(local_path(args.baseline).read_bytes()).hexdigest(),
                        candidate_sha256_after=hashlib.sha256(local_path(args.candidate).read_bytes()).hexdigest())
        _write(directory/"manifest.json",manifest)
    print(json.dumps({"directory":str(directory),"records":count,"media":media_state},ensure_ascii=False))
    return directory


def get_args(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",required=True);parser.add_argument("--candidate",required=True)
    parser.add_argument("--camera-url",default=DEFAULT_CAMERA_URL);parser.add_argument("--camera-timeout",type=float,default=5.)
    parser.add_argument("--output-parent",default="data/Camera/cameraActivityDataCollection/verification/learning/paired_comparisons")
    parser.add_argument("--conf",type=float,default=.25);parser.add_argument("--iou",type=float,default=.5)
    parser.add_argument("--imgsz",type=int,default=640);parser.add_argument("--max-det",type=int,default=1000)
    parser.add_argument("--device",default=None);parser.add_argument("--warmup",type=int,default=1)
    parser.add_argument("--max-seconds",type=float,default=120.);parser.add_argument("--max-frames",type=int,default=0)
    parser.add_argument("--record-video",action="store_true");parser.add_argument("--snapshot-interval",type=float,default=0.)
    parser.add_argument("--video-fps",type=float,default=10.);parser.add_argument("--no-preview",action="store_true")
    parser.add_argument("--scale",type=float,default=1.5)
    parser.add_argument("--shared-hand-roi",action="store_true",
                        help="Opt in to shared Heavy Pose/reliable-wrist crops for both weights; no AI or second camera")
    parser.add_argument("--pose-model",default=None,help="Optional local Pose .task; shared ROI defaults to production Heavy")
    args=parser.parse_args(argv)
    if not(0<=args.conf<=1 and 0<args.iou<=1 and args.imgsz>0 and args.max_det>0 and args.warmup>=0 and
           args.max_seconds>=0 and args.max_frames>=0 and args.camera_timeout>0 and args.scale>0 and args.snapshot_interval>=0):
        parser.error("Invalid thresholds, dimensions, limits or timeouts")
    args.recording_mode="development";args.auto_screenshots=False
    return args


def main(argv=None):run(get_args(argv))
if __name__=="__main__":main()
