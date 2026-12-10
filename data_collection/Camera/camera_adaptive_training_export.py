"""Separate user-authorised pseudo-crop train export; human val/test stay intact.

Never invokes training, models, devices or APIs. The historical v1 human-only
exporter and its label requirements remain unchanged.
"""
from copy import deepcopy
import json
import math
import shutil
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_learning_admission import (VERSION as ADMISSION_VERSION, AdmissionConfig, _sha, _json, _box, _iou,
    _intersection, _class, _time, candidate_token, LOCAL_QUESTION_CONTRACT, _local_learning_evidence, validate_learning_source)
from .camera_reviewed_training_export import export_reviewed_dataset, _aliases
from .evaluate_live_pipeline import _identity


VERSION = "recognition_training_export_v2_mixed"


def _read_admissions(paths, *, source_policy=None, collection_scope=None):
    import cv2
    import numpy as np
    watched = {}; records = []; queue = []
    def read(path):
        path=local_path(path);raw=path.read_bytes();watched[path]=raw
        return json.loads(raw)
    for path in paths:
        value=read(path)
        if not isinstance(value,dict):raise ValueError("Admission manifest must be an object")
        if value.get("schema_version")=="object_training_admission_snapshot_v1":
            for sample in value.get("samples",[]):
                target=local_path(sample["manifest_path"])
                if _sha(target.read_bytes()) != sample.get("manifest_sha256"):raise ValueError("Admission snapshot changed")
                queue.append(target)
        else:queue.append(local_path(path))
    seen=set()
    for path in queue:
        if path in seen:continue
        seen.add(path);v=read(path)
        if not isinstance(v,dict):raise ValueError("Admission record must be an object")
        validate_learning_source(v,source_policy=source_policy,collection_scope=collection_scope)
        if (v.get("schema_version")!=ADMISSION_VERSION or v.get("status")!="ADMITTED" or
                v.get("label_state") not in ("AI_PSEUDO_LABEL","USER_CLASS_CONFIRMED") or v.get("split")!="train" or
                any(v.get(k) is not False for k in ("human_bbox_verified","bbox_verified","full_image_complete","annotation_complete","is_ground_truth")) or
                v.get("sample_consent") is not True or v.get("source_pixel_integrity_verified_at_admission") is not True or
                v.get("visibility")!="visible" or
                v.get("context_overlap_checked") is not True or v.get("image_path")!="crop.png" or
                v.get("crop_policy")!="tight_source_bbox_floor_ceil_pixel_rounding_only_no_margin"):
            raise ValueError("Only explicitly admitted automatic-box train crops qualify")
        source=v["source_identity"];key=_identity(source);config=AdmissionConfig(**v["admission_config"])
        box=_box(v["source_bbox_xyxy"],v["source_width"],v["source_height"])
        bounds=[math.floor(box[0]),math.floor(box[1]),math.ceil(box[2]),math.ceil(box[3])]
        target=[box[0]-bounds[0],box[1]-bounds[1],box[2]-bounds[0],box[3]-bounds[1]]
        if bounds!=v["crop_bounds_xyxy"] or target!=v["target_bbox_in_crop"]:raise ValueError("Exact crop coordinate mapping changed")
        data=(path.parent/"crop.png").read_bytes();watched[path.parent/"crop.png"]=data
        pixels=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        if (pixels is None or _sha(data)!=v["image_sha256"] or _sha(pixels.tobytes())!=v["exact_crop_pixel_hash"] or
                pixels.shape[1]!=bounds[2]-bounds[0] or pixels.shape[0]!=bounds[3]-bounds[1] or
                pixels.shape[1]!=v["crop_width"] or pixels.shape[0]!=v["crop_height"]):raise ValueError("Admission crop hash/dimensions changed")
        gray=cv2.cvtColor(pixels,cv2.COLOR_BGR2GRAY)
        measured={"sharpness_laplacian_variance":float(cv2.Laplacian(gray,cv2.CV_64F).var()),"contrast_stddev":float(gray.std()),
            "clipped_fraction":float(((gray<=2)|(gray>=253)).mean())}
        if (any(abs(measured[k]-v["quality"][k])>1e-6 for k in measured) or
                measured["sharpness_laplacian_variance"]<config.min_sharpness or measured["contrast_stddev"]<config.min_contrast or
                measured["clipped_fraction"]>config.max_clipped_fraction or min(pixels.shape[:2])<config.min_crop_side_pixels):raise ValueError("Crop quality gate failed")
        for other in v["context_objects"]:
            if _intersection(bounds,_box(other["bbox_xyxy"],v["source_width"],v["source_height"]))>0:raise ValueError("Other object intersects crop")
        history=v["temporal_observations"];previous=None;unique=set();classes=set()
        if not config.min_temporal_frames<=len(history)<=60:raise ValueError("Temporal evidence missing")
        for item in history:
            identity=_identity(item["source_identity"]);current=_box(item["bbox_xyxy"],v["source_width"],v["source_height"])
            if (identity[0]!=key[0] or item["track_id"]!=v["track_id"] or item["scene_id"]!=v["scene_id"] or
                    identity[-1] in unique or item.get("appearance_changed") is not False or item.get("occluded") is not False):raise ValueError("Temporal source/track conflict")
            if previous and (identity[1]<=previous[0][1] or _time(identity[3])<=_time(previous[0][3]) or _iou(previous[1],current)<config.min_temporal_iou):raise ValueError("Temporal continuity failed")
            unique.add(identity[-1]);previous=(identity,current)
            if _class(item.get("class_name")):classes.add(_class(item["class_name"]))
        if previous[0]!=key or _iou(previous[1],box)<.95 or not 0<(_time(key[3])-_time(history[0]["source_identity"]["timestamp_utc"])).total_seconds()<=config.max_temporal_span_seconds:
            raise ValueError("Temporal source window failed")
        local_route=v.get("source_kind")=="local_detection" or v.get("local_question_contract") is not None
        ai=v["ai_evidence"];track=v["track_evidence"]
        if local_route:
            from .verification_engine import extract_visual_features
            evidence=v.get("local_evidence") or {}
            if (v.get("label_state")!="USER_CLASS_CONFIRMED" or ai is not None or v.get("ai_origin_source_identity") is not None or
                    v.get("origin")!="local_question_fallback" or v.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT):
                raise ValueError("Local user class must not manufacture AI evidence")
            _box(evidence.get("source_bbox_xyxy"),v["source_width"],v["source_height"])
            candidate={**evidence,"ai_result":None,"track_id":v["track_id"],"generation":v["candidate_generation"],"temporal_observations":history}
            _local_learning_evidence(candidate,source,box,{**track,"tracking_validation":v.get("current_track_mapping")},extract_visual_features(pixels))
            origin=_identity(evidence["origin_source"])
        else:
            origin=_identity(ai["source_identity"])
        if not local_route and (ai.get("response_status")!="completed" or ai.get("schema_validated") is not True or ai.get("annotation_transport_status")!="valid" or
                ai.get("status") not in ("confirmed_candidate","ambiguous","unknown") or not ai.get("request_id") or not ai.get("model")):raise ValueError("AI transport provenance failed")
        if (_identity(track["source_identity"])!=key or track["track_id"]!=v["track_id"] or track["scene_id"]!=v["scene_id"] or
                track.get("continuity_valid") is not True or track.get("appearance_changed") is not False or track.get("occluded") is not False):raise ValueError("Track provenance failed")
        if track.get("state") not in ("TRACKED","SOURCE_MATCHED") or (track.get("state")=="SOURCE_MATCHED" and v.get("track_identity_scope")!="training_source_sequence"):
            raise ValueError("Explicit source-bound identity scope required")
        if origin!=key:
            mapping=v.get("current_track_mapping") or {}
            mapped={k:mapping.get("current_"+k) for k in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")}
            if (_identity(track["origin_source"])!=origin or _identity(mapped)!=key or mapping.get("status")!="VALIDATED" or
                    mapping.get("observed_frame_steps",0)<2 or not .8<=mapping.get("appearance_similarity",0)<=1 or
                    track.get("generation")!=v.get("candidate_generation")):raise ValueError("Late AI mapping failed")
        token=candidate_token(source,{"candidate_id":v["candidate_id"],"track_id":v["track_id"],"scene_id":v["scene_id"],"bbox_xyxy":v["token_bbox_xyxy"]})
        if token!=v["candidate_token"] or _class(v["class_name"])!=v["class_name"]:raise ValueError("Candidate class/token changed")
        if v["label_state"]=="AI_PSEUDO_LABEL":
            uncertainty=ai.get("uncertainty")
            conflict=(len(classes)>1 if config.allow_stable_local_class_disagreement else any(c!=v["class_name"] for c in classes))
            if (v.get("label_source")!="AI" or v.get("verification_status")!="PSEUDO_LABEL" or type(uncertainty) not in (int,float) or
                    not math.isfinite(uncertainty) or not 0<=uncertainty<=config.max_ai_uncertainty or
                    _class(ai.get("object_class"))!=v["class_name"] or conflict):raise ValueError("Pseudo class eligibility failed")
        else:
            confirmation=v.get("user_class_confirmation") or {}
            if (v.get("label_source")!="User" or v.get("verification_status")!="USER_CLASS_CONFIRMED" or confirmation.get("label_source")!="User" or
                    confirmation.get("explicit") is not True or confirmation.get("scope")!="object_class_only" or confirmation.get("candidate_token")!=token or
                    confirmation.get("track_id")!=v["track_id"] or confirmation.get("generation")!=track.get("generation") or
                    confirmation.get("generation")!=v.get("candidate_generation") or not confirmation.get("target_id") or
                    confirmation.get("target_id")!=v.get("candidate_target_id") or
                    confirmation.get("status") not in ("confirmed","corrected") or not confirmation.get("confirmation_id") or
                    confirmation.get("presentation_acknowledged") is not True or _class(confirmation.get("class_name"))!=v["class_name"]):raise ValueError("User class provenance failed")
            original_reply=confirmation.get("confirmed_origin_source_identity")
            shown=confirmation.get("presentation_source_identity") or confirmation.get("source_identity")
            if original_reply is not None:
                original_key=_identity(original_reply)
                if (confirmation.get("live_context_verified") is not True or original_key[0]!=key[0] or _time(original_key[3])>_time(key[3]) or
                        _identity(shown)!=original_key or _identity(confirmation["source_identity"])!=key):raise ValueError("Derived user class binding failed")
            elif _identity(shown)!=key or _identity(confirmation["source_identity"]) not in (key,origin):raise ValueError("User shown source changed")
            if local_route:
                question=confirmation.get("original_question_source_identity") or {}
                displayed=confirmation.get("presentation_track_observation")or {}
                if (_identity(question)!=origin or question.get("bbox_xyxy")!=v["local_evidence"]["source_bbox_xyxy"] or
                        confirmation.get("evidence_source")!="local_detection" or
                        confirmation.get("local_question_contract")!=LOCAL_QUESTION_CONTRACT or
                        _identity(displayed.get("source_identity")or {})!=_identity(shown)or
                        displayed.get("track_id")!=v["track_id"]or displayed.get("generation")!=v["candidate_generation"]or
                        displayed.get("scene_id")!=v["scene_id"]or
                        _box(displayed.get("bbox_xyxy"),v["source_width"],v["source_height"])!=confirmation.get("presentation_bbox_xyxy")):
                    raise ValueError("Local user answer original source changed")
        object_key=_sha(_json({"source_frame_sha256":source["source_frame_sha256"],"source_bbox_xyxy":box}))
        admission_key=_sha(_json({"object_key":object_key,"class_name":v["class_name"],"state":v["label_state"]}))
        if v["object_key"]!=object_key or v["admission_key"]!=admission_key:raise ValueError("Admission identity changed")
        records.append((v,data,path))
    # Explicit class corrections supersede same-source automatic evidence;
    # preserve every original manifest rather than rewriting older labels.
    def continuous_object(record):
        generation=(record.get("track_evidence") or {}).get("generation")
        if generation is None:return None
        return (record.get("user_id"),record["source_identity"]["session_id"],record.get("scene_id"),record.get("track_id"),generation)
    verified={}
    for record,_,_ in sorted(records,key=lambda row:(row[0]["created_at_utc"],row[0]["sample_id"])):
        key=continuous_object(record)
        if key is not None and record["label_state"]=="USER_CLASS_CONFIRMED":verified[key]=record
    selected={}
    for record,data,path in sorted(records,key=lambda row:(row[0]["label_state"]=="USER_CLASS_CONFIRMED",row[0]["created_at_utc"],row[0]["sample_id"])):
        confirmed=verified.get(continuous_object(record))
        if (record["label_state"]=="AI_PSEUDO_LABEL" and confirmed and record["class_name"]!=confirmed["class_name"]
                and _time(record["created_at_utc"])<=_time(confirmed["created_at_utc"])):continue
        selected[record["object_key"]]=(record,data,path)
    return list(selected.values()),watched


def export_adaptive_dataset(seed_selections,parent_class_names,admission_manifests,output_parent,consent=False,class_aliases=None,adaptive_only_training=False):
    if consent is not True:raise PermissionError("Separate local pseudo-training image consent required")
    if not isinstance(admission_manifests,list):raise ValueError("Explicit admission manifest list required")
    aliases=_aliases(class_aliases);admissions,watched=_read_admissions(admission_manifests)
    if type(adaptive_only_training)is not bool:raise ValueError("Adaptive-only training must be explicit boolean")
    if adaptive_only_training and not admissions:raise ValueError("Adaptive-only training requires a valid admitted object sample")
    if any(aliases.get(record["class_name"],record["class_name"])!=record["class_name"] for record,_,_ in admissions):
        raise ValueError("Admission classes must already be canonical; aliases cannot relabel admitted evidence")
    seed=export_reviewed_dataset(seed_selections,parent_class_names,output_parent=output_parent,consent=True,class_aliases=aliases,
        **({"evaluation_only":True}if adaptive_only_training else{}))
    seed_dir=local_path(seed["directory"]);seed_raw=local_path(seed["manifest"]).read_bytes();manifest=json.loads(seed_raw)
    if any(record["user_id"]!=manifest["user_id"] for record,_,_ in admissions):raise ValueError("Cross-user training is not authorized by local image consent")
    reserved_hashes={s["source_frame_sha256"] for s in manifest["samples"] if s["split"]!="train"}
    reserved_sessions={s["session_id"] for s in manifest["samples"] if s["split"]!="train"}
    reserved_groups={s["group_id"] for s in manifest["samples"] if s["split"]!="train"}
    for record,_,_ in admissions:
        if (record["source_identity"]["source_frame_sha256"] in reserved_hashes or record["source_identity"]["session_id"] in reserved_sessions or
                record["scene_id"] in reserved_groups):raise ValueError("Pseudo source/session/group overlaps human validation or test")
    names=[name for name,index in sorted(manifest["class_map"].items(),key=lambda item:item[1])]
    names+=sorted({aliases.get(v["class_name"],v["class_name"]) for v,_,_ in admissions}-set(names));class_map={name:i for i,name in enumerate(names)}
    output=local_path(output_parent)/("mixed_dataset_"+uuid4().hex[:12]);output.mkdir(parents=True,exist_ok=False)
    (output/".gitignore").write_bytes(b"*\n")
    for role in ("images","labels"):shutil.copytree(seed_dir/role,output/role)
    samples=deepcopy(manifest["samples"])
    for record,image,path in admissions:
        identifier=uuid4().hex;name=aliases.get(record["class_name"],record["class_name"]);width,height=record["crop_width"],record["crop_height"]
        box=record["target_bbox_in_crop"];x1,y1,x2,y2=box
        label=(f"{class_map[name]} {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n").encode()
        image_rel=f"images/train/{identifier}.png";label_rel=f"labels/train/{identifier}.txt"
        (output/image_rel).write_bytes(image);(output/label_rel).write_bytes(label)
        source=record["source_identity"]
        samples.append({"schema_version":"recognition_training_sample_v2_object_crop","sample_id":identifier,"split":"train","user_id":record["user_id"],
            "session_id":source["session_id"],"group_id":record["scene_id"],"environment_id":record["scene_id"],"environment_verified":False,
            "frame_id":source["frame_id"],"source_sample_id":source["sample_id"],"timestamp_utc":source["timestamp_utc"],
            "image_path":image_rel,"label_path":label_rel,"image_sha256":_sha(image),"label_sha256":_sha(label),"width":width,"height":height,
            "annotations":[{"class_name":name,"original_class_name":record["class_name"],"bbox_xyxy":box,"human_verified":False}],
            "crop_target_bbox":box,"source_frame_sha256":source["source_frame_sha256"],"parent_source_frame_sha256":source["source_frame_sha256"],
            "crop_pixel_hash":record["exact_crop_pixel_hash"],"source_bbox_xyxy":record["source_bbox_xyxy"],"crop_bounds_xyxy":record["crop_bounds_xyxy"],
            "label_source":record["label_source"],"verification_status":record["verification_status"],"human_bbox_verified":False,"bbox_verified":False,
            "learning_source_policy":record.get("learning_source_policy"),"collection_scope":record.get("collection_scope"),
            "annotation_complete":False,"full_image_complete":False,"is_ground_truth":False,"supervision_scope":"exact_object_crop",
            "pseudo_label_training_authorized":True,"sample_consent":True,"valid":True,"export_eligible":True,"development_exposed":True,"final_acceptance_eligible":False,
            "admission_manifest":str(path),"admission_manifest_path":str(path),"admission_manifest_sha256":_sha(path.read_bytes()),"admission_evidence":record})
    dataset={"path":str(output),"train":"images/train","val":"images/val","test":"images/test","names":dict(enumerate(names))}
    yaml=_json(dataset);(output/"dataset.yaml").write_bytes(yaml)
    mixed={**manifest,"schema_version":VERSION,"training_label_policy":"user_authorised_pseudo_train_only","class_map":class_map,"samples":samples,
        "split_counts":{split:sum(s["split"]==split for s in samples) for split in ("train","val","test")},"dataset_yaml_sha256":_sha(yaml),
        "human_seed_export_manifest":seed["manifest"],"human_seed_export_manifest_sha256":_sha(seed_raw),"pseudo_label_training_authorized":True,
        "human_validation_test_unchanged":True,"admission_input_sha256":{str(p):_sha(raw) for p,raw in watched.items()}}
    if adaptive_only_training:
        if not all(mixed['split_counts'].values()):raise ValueError("Combined adaptive dataset requires nonempty train/val/test")
        mixed.update(ready_for_training=True,automatic_feedback_only=True,manual_training_frames=0)
    if any(p.read_bytes()!=raw for p,raw in watched.items()):raise ValueError("Admission source changed during export")
    if local_path(seed["manifest"]).read_bytes()!=seed_raw:raise ValueError("Human seed export changed during copy")
    for sample in manifest["samples"]:
        if _sha((output/sample["image_path"]).read_bytes())!=sample["image_sha256"] or _sha((output/sample["label_path"]).read_bytes())!=sample["label_sha256"]:
            raise ValueError("Human seed artifacts changed")
    (output/"manifest.json").write_bytes(_json(mixed))
    return {"directory":str(output),"dataset_yaml":str(output/"dataset.yaml"),"manifest":str(output/"manifest.json"),"manifest_sha256":_sha((output/"manifest.json").read_bytes()),
        "split_counts":mixed["split_counts"],"classes":len(names),"images":len(samples),"pseudo_samples":len(admissions),"training_started":False,"api_calls":0,"final_acceptance_eligible":False}
