"""Explicit user-drawn missed-object route, independent of YOLO boxes and AI.

The caller supplies one actual original frame only after a user asks to label it.
The existing independent review GUI draws real boxes and confirms the complete
frame. No hand ROI, detector output, class-only answer or AI pseudo-label can
stand in for this review. Nothing here opens hardware, calls AI or trains.
"""
from copy import deepcopy
import hashlib
import json
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_learning_admission import _json, _stamp, _sha
from .camera_reviewed_training_export import _load_selected
from .evaluate_live_pipeline import _identity


VERSION="camera_user_review_admission_v1"
METHOD="human_drawn_on_original_pixels_without_model_predictions"


def _consent(store,user_initiated):
    if not store.allow_training_images or store.logging_mode=="ephemeral" or user_initiated is not True:
        raise PermissionError("Explicit user initiation and local training-image consent are required")


def create_user_review(store,frame,source,*,user_initiated=False,environment_id="unverified_local_capture"):
    """Save one explicitly requested original; return the existing drawing GUI command."""
    _consent(store,user_initiated)
    import cv2
    import numpy as np
    key=_identity(source)
    if source.get("is_mock")is True or source.get("simulation")is True or source.get("backend")=="mock":
        raise ValueError("Simulated frames cannot be saved as real user training evidence")
    if (not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or
            hashlib.sha256(frame.tobytes()).hexdigest()!=key[-1]):raise ValueError("Exact original BGR source pixels required")
    if not isinstance(environment_id,str)or not environment_id.strip():raise ValueError("Explicit environment required")
    ok,encoded=cv2.imencode(".png",frame)
    if not ok:raise ValueError("Original encoding failed")
    directory=store.root/"manual_reviews"/("manual_"+uuid4().hex)
    directory.mkdir(parents=True,exist_ok=False);(directory/".gitignore").write_bytes(b"*\n")
    raw=encoded.tobytes();(directory/"original.png").write_bytes(raw)
    metadata={"schema_version":"independent_object_ground_truth_v1","class_scope":None,"annotation_method":METHOD,
        "purpose":"user_initiated_training_review","user_initiated":True,"training_image_consent":True,
        "learning_source_policy":store.source_policy,"collection_scope":store.collection_scope,"created_at_utc":_stamp(),"audit":[],
        "sources":[{**dict(zip(("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256"),key)),
            "source_id":"F0001","frame_width":frame.shape[1],"frame_height":frame.shape[0],"image_path":"original.png",
            "image_sha256":_sha(raw),"environment_id":environment_id.strip(),"objects":[],"complete":False,
            "used_for_training":True,"final_acceptance_eligible":False}]}
    (directory/"independent_ground_truth.json").write_bytes(_json(metadata))
    return {"review_directory":str(directory),"source_ids":["F0001"],"environment_id":environment_id.strip(),
        "training_started":False,"new_api_calls":0,"user_initiated":True,
        "gui_command":f'py -3.12 -m data_collection.Camera.verification_independent_review gui "{directory}"'}


def _load_user_selection(store,selection):
    directory=local_path(selection["review_directory"]).resolve()
    if not directory.is_relative_to((store.root/"manual_reviews").resolve()):raise ValueError("Manual review belongs to another private collection")
    metadata=json.loads((directory/"independent_ground_truth.json").read_bytes())
    if (metadata.get("purpose")!="user_initiated_training_review"or metadata.get("annotation_method")!=METHOD or
            metadata.get("user_initiated")is not True or metadata.get("training_image_consent")is not True or
            metadata.get("learning_source_policy")!=store.source_policy or metadata.get("collection_scope")!=store.collection_scope):
        raise ValueError("User review must retain its original explicit local collection provenance")
    if selection.get("split")!="train" or not isinstance(selection.get("source_ids"),list)or len(selection["source_ids"])!=1:
        raise ValueError("Choose exactly one explicitly reviewed training source")
    prepared,snapshot=_load_selected(selection,{})
    item=prepared[0];source=item["source"]
    if source.get("used_for_training")is not True or source.get("final_acceptance_eligible")is not False:
        raise ValueError("A final-test source cannot enter manual training")
    if any(obj.get("source")in("AI","ai","hand_roi")or obj.get("label_source")in("AI","AI_PSEUDO_LABEL")or
            obj.get("verification_status")=="PSEUDO_LABEL"for obj in source["objects"]):
        raise ValueError("An AI suggestion or hand ROI is not a user-drawn object box")
    return item,snapshot


def admit_user_review(store,selection,*,user_initiated=False):
    """Admit fully human-reviewed originals separately from automatic crop labels."""
    _consent(store,user_initiated)
    item,(review_path,raw)=_load_user_selection(store,selection)
    source=item["source"];identity={key:source[key]for key in
        ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
    if identity["source_frame_sha256"]in store.reserved_source_hashes or (identity["session_id"],item["group_id"])in store.reserved_groups:
        raise ValueError("Reserved validation/test original cannot become training data")
    token=_sha(_json({"selection":selection,"review_sha256":_sha(raw),"collection_scope":store.collection_scope}))
    record={"schema_version":VERSION,"status":"ADMITTED_REVIEWED_FRAME","created_at_utc":_stamp(),
        "learning_source_policy":store.source_policy,"collection_scope":store.collection_scope,"user_id":store.user_id,
        "source_kind":"human_reviewed_original","label_source":"User","verification_status":"HUMAN_VERIFIED",
        "source_identity":identity,"selection":deepcopy(selection),"review_path":str(review_path),"review_sha256":_sha(raw),
        "annotations":item["annotations"],"annotation_complete":True,"human_bbox_verified":True,"sample_consent":True,
        "user_initiated":True,"split":"train","exclude_from_independent_evaluation":True,"ai_evidence":None,
        "training_started":False,"model_weights_modified":False,"cloud_requests_enabled":False}
    directory=store.root/"reviewed_frames";path=directory/(token+".json")
    directory.mkdir(parents=True,exist_ok=True)
    if not (directory/".gitignore").exists():(directory/".gitignore").write_bytes(b"*\n")
    if not path.exists():
        with path.open("xb")as stream:stream.write(_json(record))
    else:
        previous=json.loads(path.read_bytes())
        if previous.get("review_sha256")!=record["review_sha256"]:raise ValueError("Prior manual admission changed")
        record=previous
    return {**record,"manifest_path":str(path)}


def read_user_review_admissions(store):
    """Revalidate every original pixel, human box and immutable source receipt."""
    records=[];groups={}
    for path in sorted((store.root/"reviewed_frames").glob("*.json")):
        value=json.loads(path.read_bytes())
        if (value.get("schema_version")!=VERSION or value.get("status")!="ADMITTED_REVIEWED_FRAME"or
                value.get("learning_source_policy")!=store.source_policy or value.get("collection_scope")!=store.collection_scope or
                value.get("user_id")!=store.user_id or value.get("source_kind")!="human_reviewed_original"or
                value.get("verification_status")!="HUMAN_VERIFIED"or value.get("ai_evidence")is not None or
                any(value.get(key)is not True for key in("human_bbox_verified","annotation_complete","user_initiated","sample_consent"))or
                value.get("split")!="train"or value.get("exclude_from_independent_evaluation")is not True):
            raise ValueError("Invalid manual User-only admission provenance")
        group=(value["review_path"],tuple(value["selection"]["source_ids"]))
        groups.setdefault(group,[]).append((value,path))
    for revisions in groups.values():
        current_raw=local_path(revisions[0][0]["review_path"]).read_bytes()
        matching=[(value,path)for value,path in revisions if value.get("review_sha256")==_sha(current_raw)]
        if not matching:raise ValueError("Manual review changed after admission; submit a new explicit reviewed revision")
        value,path=max(matching,key=lambda pair:(pair[0]["created_at_utc"],str(pair[1])))
        item,(review_path,raw)=_load_user_selection(store,value["selection"])
        if (_sha(raw)!=value.get("review_sha256")or str(review_path)!=value.get("review_path")or
                _identity(item["source"])!=_identity(value["source_identity"])or item["annotations"]!=value.get("annotations")):
            raise ValueError("Manual review changed after admission; submit a new explicit reviewed revision")
        records.append({**value,"manifest_path":str(path)})
    return records
