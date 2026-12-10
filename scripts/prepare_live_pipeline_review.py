"""Prepare/export sparse, independent human review of existing live PNGs.

No model, camera, API, credentials, GUI launch or training action is performed.
Use the existing verification_independent_review.py gui command when ready.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.evaluate_live_pipeline import manifest_from_evidence_csv,_identity,_timestamp,_references
from data_collection.Camera.verification_independent_review import VERSION,_read,VISIBILITIES
from data_collection.Camera.verification_scene_review import _source_pixels,_box

TARGET_SECONDS=(10,20,40,50,70,80,100,110)
LEGACY_COMPLETION_TIMESTAMP_TOLERANCE_SECONDS=.05


def _json(path):return json.loads(path.read_text(encoding="utf-8"))
def _sha(data):return hashlib.sha256(data).hexdigest()
def _write_new(path,value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")


def _completion_audit(value,source):
    """Check human provenance, allowing only the old adjacent-stamp defect.

    Older already-running GUIs call the clock twice for one confirmation.
    Accept a <=50ms forward delta only with ordered audit events, the same
    frame/reviewer, and preceding saved-object evidence. Never rewrite labels.
    """
    reviewer,stamp=source.get("completeness_reviewer"),source.get("completeness_at_utc")
    if not isinstance(reviewer,str) or not reviewer.strip():raise ValueError("Completed frame needs human reviewer")
    completed=datetime.fromisoformat(_timestamp(stamp))
    audit=value.get("audit",[])
    if not isinstance(audit,list):raise ValueError("Invalid human completeness audit")
    times=[]
    for event in audit:
        if not isinstance(event,dict):raise ValueError("Invalid human audit event")
        times.append(datetime.fromisoformat(_timestamp(event.get("at_utc"))))
    if any(left>right for left,right in zip(times,times[1:])):
        raise ValueError("Human completeness audit chronology is invalid")
    source_id=source["source_id"]
    def belongs(event):
        return (event.get("source_id")==source_id or any(
            isinstance(event.get(key),dict) and str(event[key].get("object_id","")).startswith(source_id+"_")
            for key in ("before","after")))
    related=[index for index,event in enumerate(audit) if belongs(event)]
    if not related:raise ValueError("Missing explicit human completeness audit")
    index=related[-1];event=audit[index]
    delta=(times[index]-completed).total_seconds()
    if (event.get("action")!="mark_complete" or event.get("source_id")!=source_id or
            event.get("reviewer")!=reviewer or not 0<=delta<=LEGACY_COMPLETION_TIMESTAMP_TOLERANCE_SECONDS or
            any(time>completed for time in times[:index])):
        raise ValueError("Missing explicit human completeness audit")
    for item in source["objects"]:
        updated=datetime.fromisoformat(_timestamp(item.get("updated_at_utc")))
        if updated>completed:raise ValueError("Object was edited after human completeness confirmation")
        if delta and not any(previous.get("action")=="save_object" and previous.get("after")==item
                             for previous in audit[:index]):
            raise ValueError("Legacy completeness needs matching saved-object audit")
    return {"method":"exact_timestamp" if delta==0 else "legacy_successive_timestamp_compatibility",
        "event_at_utc":event["at_utc"],"delta_seconds":delta}


def prepare(run,output_parent):
    import cv2,numpy as np
    run=local_path(run)
    paths=sorted(run.rglob("camera_verification_v1_*.csv"))
    if not paths:raise ValueError("Run has no verification evidence CSV")
    evidence=manifest_from_evidence_csv(paths)
    observations=[item for item in evidence["observations"] if not item.get("legacy_missing_operational_predictions")]
    if not observations:raise ValueError("Run has no exact current_predictions evidence")
    indexed={}
    for item in observations:
        key=_identity(item)
        if key in indexed:raise ValueError("Duplicate current prediction identity in this run")
        indexed[key]=item
    sessions={key[0] for key in indexed}
    if len(sessions)!=1:raise ValueError("Select one camera session, not a combined run")
    origin=min(datetime.fromisoformat(_timestamp(item["timestamp_utc"])) for item in observations)
    candidates=[]
    for manifest_path in sorted((run/"camera_test_media").rglob("manifest.json")):
        manifest=_json(manifest_path)
        if manifest.get("closed") is not True:raise ValueError("Wait until the recording is closed")
        for snapshot in manifest.get("snapshots",[]):
            if snapshot.get("status")!="OK":continue
            original=snapshot.get("original") or {}
            key=_identity({**snapshot,"source_frame_sha256":original.get("pixels_sha256")})
            if key not in indexed:raise ValueError("Saved PNG does not match a current CSV source identity/hash")
            path=(manifest_path.parent/str(original.get("path",""))).resolve()
            if not path.is_relative_to(manifest_path.parent.resolve()):raise ValueError("PNG must stay within its media directory")
            data=path.read_bytes()
            if _sha(data)!=original.get("png_sha256"):raise ValueError("Saved PNG file hash mismatch")
            pixels=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            if pixels is None or _sha(pixels.tobytes())!=key[-1]:raise ValueError("Saved PNG pixel hash mismatch")
            elapsed=(datetime.fromisoformat(key[3])-origin).total_seconds()
            candidates.append({"key":key,"elapsed":elapsed,"path":path,"data":data,"pixels":pixels,
                               "media_manifest":str(manifest_path)})
    selected=[];used=set()
    for target in TARGET_SECONDS:
        stage=int(target//30)
        eligible=[item for item in candidates if item["key"] not in used and stage*30<=item["elapsed"]<(stage+1)*30]
        if not eligible:raise ValueError("Each action stage needs two distinct already-saved PNGs")
        chosen=min(eligible,key=lambda item:(abs(item["elapsed"]-target),item["elapsed"],item["key"][1]))
        selected.append((target,chosen));used.add(chosen["key"])
    directory=local_path(output_parent)/("live_review_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    (directory/"originals").mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    sources=[];plan=[]
    contact=np.full((60+4*290,960,3),22,np.uint8)
    cv2.putText(contact,"8 PREPLANNED SAMPLES | ORIGINALS ONLY | NO MODEL BOXES",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.58,(240,240,240),1)
    cv2.putText(contact,"Sparse manual review; not full-video accuracy",(10,48),cv2.FONT_HERSHEY_SIMPLEX,.5,(180,205,240),1)
    for index,(target,item) in enumerate(selected):
        session,frame,sample,stamp,digest=item["key"];identifier=f"F{index+1:02d}"
        name=f"originals/{identifier}.png";pixels=item["pixels"];height,width=pixels.shape[:2]
        (directory/name).write_bytes(item["data"])
        sources.append({"source_id":identifier,"session_id":session,"frame_id":frame,"sample_id":sample,
            "timestamp_utc":indexed[item["key"]]["timestamp_utc"],"source_frame_sha256":digest,
            "image_path":name,"image_sha256":_sha(item["data"]),"frame_width":width,"frame_height":height,
            "objects":[],"complete":False})
        plan.append({"source_id":identifier,"target_elapsed_seconds":target,"actual_elapsed_seconds":item["elapsed"],
            "frame_id":frame,"original_png":str(item["path"]),"media_manifest":item["media_manifest"],
            "png_sha256":_sha(item["data"]),"source_frame_sha256":digest})
        x=(index%2)*480;y=60+(index//2)*290
        scale=min(480/width,240/height);shown=cv2.resize(pixels,(round(width*scale),round(height*scale)))
        sx=x+(480-shown.shape[1])//2;sy=y+(240-shown.shape[0])//2
        contact[sy:sy+shown.shape[0],sx:sx+shown.shape[1]]=shown
        cv2.putText(contact,f"{identifier} | source #{frame} | {item['elapsed']:.2f}s",(x+8,y+261),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,235,255),1)
        cv2.putText(contact,stamp,(x+8,y+282),cv2.FONT_HERSHEY_SIMPLEX,.38,(225,225,225),1)
    _write_new(directory/"independent_ground_truth.json",{"schema_version":VERSION,"purpose":"live_pipeline_evaluation",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"class_scope":None,"sources":sources,"audit":[],
        "annotation_method":"human_drawn_on_original_pixels_without_model_predictions"})
    _write_new(directory/"selection_plan.json",{"schema_version":"live_pipeline_sparse_selection_v1","run":str(run),
        "first_processed_timestamp_utc":origin.isoformat(),"predeclared_target_seconds":list(TARGET_SECONDS),
        "selection_rule":"nearest distinct saved PNG in the same 30-second stage; never inspect AI success or object predictions",
        "scope":"only these eight sampled frames, not whole-video accuracy","new_api_calls":0,
        "existing_local_media_authorization_only":True,"evidence_files":evidence["input_evidence_files"],"sources":plan})
    ok,encoded=cv2.imencode(".png",contact)
    if not ok:raise ValueError("Cannot encode originals contact sheet")
    (directory/"originals_contact_sheet.png").write_bytes(encoded.tobytes())
    return {"directory":str(directory),"sources":len(sources),"objects":0,"complete_sources":0,
        "gui_command":f'py -3.12 data_collection/Camera/verification_independent_review.py gui "{directory}"'}


def export(review,output):
    directory,value=_read(review)
    if value.get("purpose")!="live_pipeline_evaluation" or value.get("class_scope") is not None:
        raise ValueError("Only independent all-class live-pipeline reviews may be exported")
    references=[];excluded=[]
    for source in value["sources"]:
        _source_pixels(directory,source)
        if source.get("complete") is not True:
            excluded.append({"source_id":source["source_id"],"reason":"not_complete"})
            continue
        if not isinstance(source.get("objects"),list):
            raise ValueError("A complete human review requires an explicit object list, including an empty list")
        reviewer=source.get("completeness_reviewer");stamp=source.get("completeness_at_utc")
        completion_audit=_completion_audit(value,source)
        objects=[]
        for item in source["objects"]:
            if item.get("visibility") not in VISIBILITIES:raise ValueError("Invalid human visibility")
            if not isinstance(item.get("reviewer"),str) or not item["reviewer"].strip():raise ValueError("Object needs human reviewer")
            _timestamp(item.get("updated_at_utc"))
            if item.get("bbox_xyxy") is not None and _box(item["bbox_xyxy"],(source["frame_width"],source["frame_height"])) is None:
                raise ValueError("Human object box must stay within source pixels")
            objects.append({key:item.get(key) for key in ("object_id","class_name","bbox_xyxy","visibility","reviewer","updated_at_utc")})
        references.append({**{key:source[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},
            "annotation_id":source["source_id"]+"_"+_sha((directory/"independent_ground_truth.json").read_bytes())[:16],
            "source":"human","label_status":"HUMAN_VERIFIED","reviewer":reviewer,"annotated_at_utc":stamp,
            "frame_complete":True,"objects":objects,"image_sha256":source["image_sha256"],
            "completeness_audit_validation":completion_audit})
    _references(references)
    target=local_path(output);target.parent.mkdir(parents=True,exist_ok=True)
    _write_new(target,{"schema_version":"live_pipeline_human_references_v1","purpose":"live_pipeline_evaluation",
        "scope":"only independently human-completed selected frames, not whole-video accuracy",
        "review_directory":str(directory),"ground_truth_sha256":_sha((directory/"independent_ground_truth.json").read_bytes()),
        "references":references,"excluded_sources":excluded})
    return {"output":str(target),"reference_count":len(references),"excluded_count":len(excluded)}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);commands=parser.add_subparsers(dest="command",required=True)
    item=commands.add_parser("prepare");item.add_argument("--run",required=True);item.add_argument("--output-parent",required=True)
    item=commands.add_parser("export");item.add_argument("--review",required=True);item.add_argument("--output",required=True)
    args=parser.parse_args(argv)
    result=prepare(args.run,args.output_parent) if args.command=="prepare" else export(args.review,args.output)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
