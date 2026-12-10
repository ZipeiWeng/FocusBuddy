"""Local-only, bounded propagation of newly discovered full-scene AI objects.

No API/model/camera/file access is performed. Only complete trusted source
annotations may seed a track. Long source-to-current replay runs on one worker;
observe() may perform a bounded one-pair catch-up. Failed continuity is never
turned into a current identity. This MVP targets static/slow textured objects,
not arbitrary motion or proof of physical identity through invisible swaps.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime
import hashlib
import math
import re
import time
from uuid import uuid4

import cv2
import numpy as np

if __package__:
    from .verification_engine import extract_visual_features,appearance_similarity,box_iou,valid_per_object_annotations
    from .camera_object_taxonomy import canonical_class,is_unspecific_object_name,TAXONOMY_VERSION
else:
    from verification_engine import extract_visual_features,appearance_similarity,box_iou,valid_per_object_annotations
    from camera_object_taxonomy import canonical_class,is_unspecific_object_name,TAXONOMY_VERSION

CONTRACT="ai_scene_discovery_v1"
# Only for a bbox computed by the local LK/affine step, never API/source boxes.
# A quarter pixel is below input pixel resolution and is deliberately fixed,
# independent of this experiment. Larger exits still invalidate continuity.
PROPAGATED_BOX_SUBPIXEL_TOLERANCE_PX=.25


def _same_class(first,second,version=TAXONOMY_VERSION):
    """Compare the shared taxonomy projection, preserving all raw labels."""
    if version is None:return first==second
    try:return canonical_class(first,version=version)==canonical_class(second,version=version)
    except (ValueError,TypeError):return False


def _box(value,shape=None):
    if (not isinstance(value,(tuple,list)) or len(value)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in value)):
        return None
    box=list(map(float,value))
    if not (0<=box[0]<box[2] and 0<=box[1]<box[3]):return None
    if shape and not (box[2]<=shape[1] and box[3]<=shape[0]):return None
    return box


def _identity(meta):
    digest=meta.get("source_frame_sha256")
    if (not isinstance(meta.get("session_id"),str) or not meta["session_id"] or
            type(meta.get("frame_id")) is not int or meta["frame_id"]<0 or
            not isinstance(meta.get("sample_id"),str) or not meta["sample_id"] or
            not isinstance(digest,str) or re.fullmatch(r"[0-9a-f]{64}",digest) is None):
        return None
    return (meta["session_id"],meta["frame_id"],meta["sample_id"],digest)


def _review_box(result,objects,index,source):
    """Unverified box for a HUMAN source-card question, never live tracking.

    Provider reliability filtering deliberately nulls uncertain class boxes.
    Its separately audited raw proposal can identify a question target without
    promoting those coordinates or that class to accepted model evidence.
    """
    if source is None or result.get("raw_observation_contract")!="provider_schema_objects_before_reliability_filter_v1" or result.get("raw_observed_coordinate_space")!="api_reference_image_pixels":
        return None
    raw=result.get("raw_observed_objects");size=result.get("raw_observed_image_size")
    if not isinstance(raw,list) or len(raw)!=len(objects) or index>=len(raw):return None
    height,width=source["image"].shape[:2];scale=min(1.,512/max(width,height))
    expected=[max(8,round(width*scale)),max(8,round(height*scale))]
    if size!=expected or not isinstance(raw[index],dict):return None
    item,audit=objects[index],raw[index]
    name=lambda value: value.strip().casefold() if isinstance(value,str) else None
    if (audit.get("visibility")!="visible" or item.get("visibility")!="visible" or
            audit.get("uncertainty")!=item.get("uncertainty") or
            name(audit.get("candidate_class") or audit.get("object_class"))!=name(item.get("candidate_class") or item.get("object_class"))):
        return None
    box=_box(audit.get("bbox_xyxy"),(size[1],size[0]))
    if box is None:return None
    return [box[0]*width/size[0],box[1]*height/size[1],box[2]*width/size[0],box[3]*height/size[1]]


def _time(meta):
    value=meta.get("received_monotonic")
    if type(value) in (int,float) and math.isfinite(value):return float(value)
    try:
        stamp=datetime.fromisoformat(meta["timestamp_utc"].replace("Z","+00:00"))
        return stamp.timestamp() if stamp.tzinfo is not None else None
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError):return None


def _patch(frame,box):
    return frame[max(0,int(box[1])):math.ceil(box[3]),max(0,int(box[0])):math.ceil(box[2])]


def _points(gray,box,minimum):
    mask=np.zeros_like(gray);x1,y1,x2,y2=map(int,box)
    mask[y1+1:y2-1,x1+1:x2-1]=255
    points=cv2.goodFeaturesToTrack(gray,80,.02,3,mask=mask)
    if points is None or len(points)<minimum:raise ValueError("insufficient_object_texture")
    span=np.ptp(points[:,0],axis=0)
    if span[0]*span[1]<.15*(box[2]-box[0])*(box[3]-box[1]):
        raise ValueError("features_do_not_cover_object")
    return points


def _propagated_visible_box(value,shape):
    """Clip strictly subpixel affine overshoot, with an explicit audit trail.

    An object whose visible source extent touches the image edge can acquire a
    tiny negative/overshooting bound from a floating affine estimate. This is
    not evidence that the physical object left view. External/source boxes use
    the unchanged strict _box() check; they never pass through this helper.
    """
    if (not isinstance(value,(list,tuple)) or len(value)!=4 or
            any(type(v) not in (int,float) or not math.isfinite(v) for v in value) or
            not value[0]<value[2] or not value[1]<value[3]):
        raise ValueError("propagated_box_invalid")
    height,width=shape[:2]
    overflow={"left":max(0.,-value[0]),"top":max(0.,-value[1]),
              "right":max(0.,value[2]-width),"bottom":max(0.,value[3]-height)}
    if max(overflow.values())>=PROPAGATED_BOX_SUBPIXEL_TOLERANCE_PX:
        raise ValueError("propagated_box_outside_visible_frame")
    clipped=[min(float(width),max(0.,float(value[0]))),min(float(height),max(0.,float(value[1]))),
             min(float(width),max(0.,float(value[2]))),min(float(height),max(0.,float(value[3])))]
    box=_box(clipped,shape)
    if box is None:raise ValueError("propagated_box_has_no_visible_area")
    return box,{"policy":"local_affine_subpixel_visible_extent_v1",
        "tolerance_px":PROPAGATED_BOX_SUBPIXEL_TOLERANCE_PX,"comparison":"strictly_less_than",
        "preclip_bbox_xyxy":list(map(float,value)),"overflow_pixels":overflow,
        "clipped":any(v>0 for v in overflow.values()),"visible_bbox_xyxy":list(box)}


def _advance(state,previous,current,config):
    if (current["order"]!=previous["order"]+1 or current["time"]<=previous["time"] or
            current["time"]-previous["time"]>config["max_gap_seconds"]):
        raise ValueError("history_gap")
    first,second=previous["image"],current["image"]
    if first.shape!=second.shape:raise ValueError("image_size_changed")
    gray=cv2.cvtColor(first,cv2.COLOR_BGR2GRAY);next_gray=cv2.cvtColor(second,cv2.COLOR_BGR2GRAY)
    points=_points(gray,state["bbox"],config["min_features"])
    forward,ok,_=cv2.calcOpticalFlowPyrLK(gray,next_gray,points,None,winSize=(15,15),maxLevel=2)
    if forward is None:raise ValueError("optical_flow_failed")
    backward,back_ok,_=cv2.calcOpticalFlowPyrLK(next_gray,gray,forward,None,winSize=(15,15),maxLevel=2)
    if backward is None:raise ValueError("backward_flow_failed")
    fb=np.linalg.norm(backward[:,0]-points[:,0],axis=1)
    valid=(ok[:,0]==1)&(back_ok[:,0]==1)&np.isfinite(forward[:,0]).all(axis=1)&(fb<1.)
    if valid.sum()<config["min_features"] or valid.mean()<.7:raise ValueError("flow_inliers_insufficient")
    transform,inliers=cv2.estimateAffinePartial2D(points[valid,0],forward[valid,0],method=cv2.RANSAC,
        ransacReprojThreshold=1.5,maxIters=200,confidence=.99)
    if transform is None or inliers is None or inliers.sum()<config["min_features"] or inliers.mean()<.75:
        raise ValueError("affine_geometry_unreliable")
    scale=float(np.linalg.norm(transform[:,0]))
    if not .85<=scale<=1.18:raise ValueError("scale_changed_too_much")
    x1,y1,x2,y2=state["bbox"]
    corners=np.array([[x1,y1,1],[x2,y1,1],[x1,y2,1],[x2,y2,1]],float)@transform.T
    box,boundary=_propagated_visible_box([float(corners[:,0].min()),float(corners[:,1].min()),
              float(corners[:,0].max()),float(corners[:,1].max())],second.shape)
    if min(box[2]-box[0],box[3]-box[1])<8:raise ValueError("propagated_box_below_min_size")
    shift=math.dist(((x1+x2)/2,(y1+y2)/2),((box[0]+box[2])/2,(box[1]+box[3])/2))
    if shift>.6*math.hypot(x2-x1,y2-y1):raise ValueError("motion_too_large_for_mvp")
    features=extract_visual_features(_patch(second,box))
    similarity=appearance_similarity(state["anchor"],features)
    adjacent=appearance_similarity(extract_visual_features(_patch(first,state["bbox"])),features)
    if min(similarity,adjacent)<config["appearance_threshold"]:raise ValueError("object_appearance_changed")
    state.update(bbox=box,last_key=current["key"],last_order=current["order"],updates=state["updates"]+1,
        metrics={"forward_backward_error_px":round(float(np.median(fb[valid])),5),
            "inlier_count":int(inliers.sum()),"inlier_fraction":float(inliers.mean()),
            "anchor_appearance_similarity":round(similarity,6),"adjacent_appearance_similarity":round(adjacent,6),
            "max_gap_seconds":current["time"]-previous["time"],"scale":scale,
            "boundary_handling":boundary})
    return state


def _propagate(state,records,config):
    state=deepcopy(state)
    if not records:raise ValueError("source_history_missing")
    if state.get("anchor") is None:
        source=records[0]
        _points(cv2.cvtColor(source["image"],cv2.COLOR_BGR2GRAY),state["bbox"],config["min_features"])
        state.update(anchor=extract_visual_features(_patch(source["image"],state["bbox"])),
            last_key=source["key"],last_order=source["order"],updates=0,metrics={"source_texture_validated":True})
    for previous,current in zip(records,records[1:]):state=_advance(state,previous,current,config)
    return state


def _work(job,config):
    started=time.perf_counter();states=[];failures=[]
    for state,records in job["plans"]:
        try:states.append(_propagate(state,records,config))
        except (ValueError,cv2.error) as error:
            failures.append({"track_id":state["track_id"],"reason":str(error)[:120]})
    return {"epoch":job["epoch"],"target_order":job["target_order"],"states":states,"failures":failures,
            "processing_ms":round((time.perf_counter()-started)*1000,3)}


class AiSceneDiscoveryRegistry:
    def __init__(self,*,max_frames=128,max_bytes=32*1024*1024,max_gap_seconds=3.,max_pending=2,
                 max_objects=16,min_features=8,appearance_threshold=.94,max_sync_ms=20.,executor=None,
                 track_question_candidates=False,taxonomy_version=TAXONOMY_VERSION,question_min_uncertainty=.3,
                 local_correction_threshold=.90):
        for name,value in (("max_frames",max_frames),("max_bytes",max_bytes),("max_pending",max_pending),
                           ("max_objects",max_objects),("min_features",min_features)):
            if type(value) is not int or value<1:raise ValueError(name+" must be positive")
        safety=(appearance_threshold,max_gap_seconds,max_sync_ms)
        if (any(type(value) not in (int,float) or not math.isfinite(value) for value in safety) or
                min_features<8 or not .94<=appearance_threshold<=1 or max_gap_seconds<=0 or max_sync_ms<0):
            raise ValueError("Tracking safety bounds cannot be relaxed")
        self.max_frames,self.max_bytes=max_frames,max_bytes
        if taxonomy_version not in (None,TAXONOMY_VERSION):raise ValueError("Unknown discovery taxonomy version")
        self.taxonomy_version=taxonomy_version
        self.max_pending,self.max_objects=max_pending,max_objects
        self.track_question_candidates=track_question_candidates is True
        if type(question_min_uncertainty) not in (int,float) or not math.isfinite(question_min_uncertainty) or not 0<=question_min_uncertainty<=1:
            raise ValueError("Question uncertainty threshold must be finite in [0,1]")
        self.question_min_uncertainty=float(question_min_uncertainty)
        if (type(local_correction_threshold) not in (int,float) or not math.isfinite(local_correction_threshold)
                or not 0<=local_correction_threshold<=1):
            raise ValueError("Local correction threshold must be finite in [0,1]")
        self.local_correction_threshold=float(local_correction_threshold)
        self.config={"max_gap_seconds":float(max_gap_seconds),"min_features":min_features,
                     "appearance_threshold":float(appearance_threshold)}
        self.max_sync_ms=float(max_sync_ms)
        self._executor=executor;self._inflight=None;self._closed=False;self._epoch=0
        self._history=OrderedDict();self._pending=OrderedDict();self._states={};self._seen=OrderedDict()
        self._session=None;self._order=0;self._retired=set();self._events=[];self._proposals=[]
        self._stats={"worker_processing_ms":0.,"sync_processing_ms":0.,"rejected_objects":0,
                     "history_dropped_frames":0,"discovered_objects":0,"worker_jobs":0}

    def _emit(self,reason,**values):self._events.append({"event_type":"ai_discovery_evidence","reason":reason,**values})

    def _retire(self,track):
        # Only the one live worker can return a retired ID. Do not accumulate a
        # session-long graveyard of old metadata.
        self._states.pop(track,None);self._pending.pop(track,None)
        if self._inflight and any(state["track_id"]==track for state,_ in self._inflight[1]["plans"]):
            self._retired.add(track)

    def _has_tracking_slot(self, *, reassociation=False):
        tracks={**self._states,**self._pending}
        if self._inflight:
            for state,_ in self._inflight[1]["plans"]:
                tracks.setdefault(state["track_id"],state)
        if len(tracks)>=self.max_objects:
            return False
        if reassociation or self.max_objects==1:
            return True
        # General discovery cannot fill the last slot needed to correct a
        # uniquely matched object. All tracks still share the same hard cap.
        return sum(not state.get("reassociation_only") for state in tracks.values()) < self.max_objects-1

    def _retained(self):
        records={id(record["image"]):record for record in self._history.values()}
        if self._inflight:
            for _,chain in self._inflight[1]["plans"]:
                records.update((id(record["image"]),record) for record in chain)
        return records

    def _append(self,frame,meta,key,stamp,local,snapshot):
        if key in self._history:return self._history[key]
        self._order+=1
        while self._history and (len(self._retained())>=self.max_frames or
                sum(record["image"].nbytes for record in self._retained().values())+frame.nbytes>self.max_bytes):
            self._history.popitem(last=False)
        retained=self._retained()
        if len(retained)>=self.max_frames or sum(record["image"].nbytes for record in retained.values())+frame.nbytes>self.max_bytes:
            self._stats["history_dropped_frames"]+=1;self._emit("history_memory_pressure");return None
        owned=frame.copy();owned.setflags(write=False)
        source_detections=[]
        for item in local:
            if not isinstance(item,dict):continue
            box=_box(item.get("bbox_xyxy"),frame.shape)
            if box is not None:
                source_detections.append((box,item.get("class_name"),item.get("confidence")))
        source_boxes=[box for box,_,_ in source_detections]
        source_boxes += [_box(item.get("bbox_xyxy"),frame.shape) for item in snapshot.get("objects") or []
                         if isinstance(item,dict) and item.get("scope") in (None,"object")]
        record={"key":key,"time":stamp,"order":self._order,"image":owned,"meta":{
            name:meta.get(name) for name in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},
            "local_boxes":[box for box in source_boxes if box is not None],"local_detections":source_detections}
        self._history[key]=record;return record

    def _unclaimed_local_correction(self,source,box,label):
        matches=[item for item in source["local_detections"] if box_iou(box,item[0])>=.65]
        if not matches:
            return None
        detector_box,detector_label,_=max(matches,key=lambda item:box_iou(box,item[0]))
        if (not isinstance(detector_label,str) or not detector_label.strip() or
                is_unspecific_object_name(detector_label) or _same_class(detector_label,label,self.taxonomy_version)):
            return None
        # Exact repeats from full-frame and ROI may describe one detection.
        # Multiple plausible boxes/labels or high confidence stay ambiguous.
        for other_box,other_label,confidence in matches:
            if (box_iou(detector_box,other_box)<.95 or not _same_class(detector_label,other_label,self.taxonomy_version)
                    or type(confidence) not in (int,float) or not math.isfinite(confidence)
                    or not 0<=confidence<self.local_correction_threshold):
                return None
        if any(box_iou(box,other)>=.65 and box_iou(detector_box,other)<.65 for other in source["local_boxes"]):
            return None
        return {"source_local_bbox_xyxy":list(detector_box),"source_local_class":detector_label,
                "source_local_confidence":max(item[2] for item in matches),
                "source_overlap_iou":box_iou(box,detector_box)}

    def _chain(self,key,current):
        records=list(self._history.values())
        start=next((i for i,record in enumerate(records) if record["key"]==key),None)
        if start is None:return None
        chain=records[start:]
        return chain if chain and chain[-1]["key"]==current["key"] else None

    def _consume(self):
        if not self._inflight or not self._inflight[0].done():return
        future,job=self._inflight;self._inflight=None
        if future.cancelled():return
        try:result=future.result()
        except Exception:self._emit("tracking_worker_error");return
        self._stats["worker_processing_ms"]+=result["processing_ms"]
        if result["epoch"]!=self._epoch:return
        for failure in result["failures"]:
            track=failure["track_id"]
            if self._states.get(track,{}).get("last_order",0)<=result["target_order"]:
                self._states.pop(track,None);self._emit(failure["reason"],track_id=track)
                self._stats["rejected_objects"]+=1
        for state in result["states"]:
            if state["track_id"] not in self._retired and self._states.get(state["track_id"],{}).get("last_order",-1)<=state["last_order"]:
                newly_discovered=state["track_id"] not in self._states
                self._states[state["track_id"]]=state
                self._stats["discovered_objects"]+=int(newly_discovered and not state.get("question_only"))
        self._retired.clear()

    def _ingest(self,snapshot,current):
        scenes=[]
        for event in snapshot.get("events") or []:
            if isinstance(event,dict) and event.get("event_type")=="verification_result":
                scene=event.get("scene_annotation")
                scenes.append((scene if isinstance(scene,dict) else event,event))
        if isinstance(snapshot.get("scene_annotation"),dict):scenes.append((snapshot["scene_annotation"],{}))
        for scene,event in scenes:
            request_id=scene.get("request_id") or event.get("request_id")
            if not isinstance(request_id,str) or not request_id or request_id in self._seen:continue
            self._seen[request_id]=None
            while len(self._seen)>256:self._seen.popitem(last=False)
            result=scene.get("result") or event.get("result") or {}
            key=_identity(scene)
            source=self._history.get(key) if key else None
            if scene.get("image_scope")!="full_frame" or not isinstance(result,dict) or not valid_per_object_annotations(result):
                self._emit("untrusted_or_non_scene_annotation",request_id=request_id);continue
            if key is None:self._emit("invalid_source_identity",request_id=request_id);continue
            if source is None:self._emit("source_history_missing",request_id=request_id)
            if key[0]!=current["key"][0]:self._emit("source_session_mismatch",request_id=request_id);continue
            pending_requests={state["origin_source"]["request_id"] for state in self._pending.values()}
            queue_full=request_id not in pending_requests and len(pending_requests)>=self.max_pending
            objects=scene.get("observed_objects",result.get("observed_objects")) or []
            if not isinstance(objects,list):continue
            source_claimed=[]
            stale_object_targets=[]
            for target in event.get("target_results") or []:
                if isinstance(target,dict) and target.get("scope")=="object" and isinstance(target.get("result"),dict):
                    source_claimed += [item.get("source_bbox_xyxy") for item in target["result"].get("observed_objects") or []
                                       if isinstance(item,dict)]
                    if target.get("applied_to_current_track") is False:
                        stale_object_targets.append(target)
            model=result.get("model") or scene.get("model")
            if not isinstance(model,str) or not model.strip():
                self._emit("source_model_provenance_missing",request_id=request_id);continue
            # Provider validation is the first bound; this independent consumer
            # also bounds diagnostic proposals/processing for external snapshots.
            capacity_reported=False
            for object_index,item in enumerate(objects[:128]):
                if len(self._proposals)>=128:break
                if not isinstance(item,dict):continue
                raw_box=item.get("source_bbox_xyxy")
                box=_box(raw_box,source["image"].shape if source else None)
                name=item.get("object_class") or item.get("candidate_class");uncertainty=item.get("uncertainty")
                if ((raw_box is not None and box is None) or not isinstance(name,str) or not name.strip() or len(name)>100 or
                        name.strip().casefold() in ("unknown","uncertain","none","null") or
                        type(uncertainty) not in (int,float) or
                        not math.isfinite(uncertainty) or not 0<=uncertainty<=1):
                    continue
                if any(item.get(field,parent)!=parent for field,parent in (("source_session_id",key[0]),
                    ("source_frame_id",key[1]),("source_sample_id",key[2]),("source_frame_sha256",key[3]))):continue
                label = item.get("object_class")
                if is_unspecific_object_name(label):
                    label = None
                origin={"session_id":key[0],"frame_id":key[1],"sample_id":key[2],
                    "source_frame_sha256":key[3],"request_id":request_id,"model":model,
                    "timestamp_utc":source["meta"].get("timestamp_utc") if source else scene.get("timestamp_utc"),
                    "uncertainty":float(uncertainty),"object_class":label,
                    "candidate_class":item.get("candidate_class") or (name if label is None else None)}
                live_eligible=bool(label is not None and source is not None and box is not None and
                    item.get("visibility")=="visible" and uncertainty<=.3)
                claimed_by_target=box is not None and any(
                    _box(other) is not None and box_iou(box,other)>=.95 for other in source_claimed)
                source_locally_represented=None if box is None or source is None else bool(
                    claimed_by_target or any(box_iou(box,other)>=.65 for other in source["local_boxes"]))
                # A stale engine ID does not make a reliable source annotation
                # unusable forever. Reassociation still needs an exact source
                # object, the full strict image-continuity replay, and a unique
                # current detector track. Never seed it from unknown/raw boxes.
                retry_target=None
                if live_eligible and source_locally_represented and isinstance(item.get("object_class"),str):
                    for target in stale_object_targets:
                        scoped=target["result"];observed=scoped.get("observed_objects") or []
                        target_box=_box(target.get("target_bbox_xyxy"),source["image"].shape)
                        if (valid_per_object_annotations(scoped) and scoped.get("status")=="confirmed_candidate" and
                                scoped.get("object_class")==item.get("object_class") and
                                len(observed)==1 and observed[0]==item and target_box is not None and
                                box_iou(box,target_box)>=.65 and
                                all(isinstance(target.get(field),str) and target[field] for field in ("track_id","generation"))):
                            retry_target=target;break
                local_correction=None
                if live_eligible and source_locally_represented and not claimed_by_target and retry_target is None:
                    local_correction=self._unclaimed_local_correction(source,box,label)
                reassociation=retry_target is not None or local_correction is not None
                reason=("source_history_missing" if source is None else "unlocalized" if box is None else
                        "category_unresolved" if label is None else "visible_low_uncertainty" if live_eligible else
                        "uncertain_or_not_visible")
                proposal={"origin_source":deepcopy(origin),"source_bbox_xyxy":list(box) if box is not None else None,
                    "object_class":label,"candidate_class":origin["candidate_class"],
                    "visibility":item.get("visibility"),"uncertainty":float(uncertainty),
                    "label_source":"AI","label_verification":"PSEUDO_LABEL","is_ground_truth":False,
                    "source_locally_represented":source_locally_represented,
                    "live_eligible":live_eligible,"eligibility_reason":reason}
                if box is None:
                    review_box=_review_box(result,objects,object_index,source)
                    if review_box is not None:
                        proposal.update(review_bbox_xyxy=review_box,
                            review_bbox_status="UNVERIFIED_MODEL_PROPOSAL",review_bbox_usage="human_source_review_only")
                self._proposals.append(proposal)
                if (self._needs_question(uncertainty) and source is not None and
                        (not live_eligible or source_locally_represented is True) and
                        item.get("visibility")=="visible" and not queue_full):
                    question_box=box or _box(proposal.get("review_bbox_xyxy"),source["image"].shape)
                    # A review-only model box is never upgraded to a tracking
                    # seed. It may associate with ONE actual local detection;
                    # only that detector's geometry is propagated for questions.
                    matches=[other for other in source["local_boxes"] if question_box is not None and box_iou(question_box,other)>=.65]
                    unique=[]
                    for other in matches:
                        if not any(box_iou(other,prior)>=.95 for prior in unique):unique.append(other)
                    question_count=sum(state.get("question_only",False) for state in
                        [*self._states.values(),*self._pending.values()])
                    if len(unique)==1 and question_count<3 and not reassociation and self._has_tracking_slot():
                        track_id="question_geometry_"+uuid4().hex
                        self._pending[track_id]={"track_id":track_id,"generation":uuid4().hex,
                            "question_only":True,"bbox":list(unique[0]),"last_key":key,"anchor":None,"updates":0,
                            "origin_source":deepcopy(origin),"source_bbox":list(unique[0]),
                            "question_source_bbox":list(question_box),
                            "question_source_box_kind":"source" if box is not None else "review",
                            "question_association_iou":box_iou(question_box,unique[0])}
                if not live_eligible:continue
                if queue_full:
                    proposal.update(live_eligible=False,eligibility_reason="proposal_queue_full")
                    self._emit("proposal_queue_full",request_id=request_id);continue
                if any(other is not item and isinstance(other,dict) and
                        _box(other.get("source_bbox_xyxy")) is not None and
                        box_iou(box,other["source_bbox_xyxy"])>=.4 and
                        not is_unspecific_object_name(other.get("object_class") or other.get("candidate_class")) and
                        not _same_class(other.get("object_class") or other.get("candidate_class"),name,self.taxonomy_version)
                        for other in objects[:128]):
                    proposal.update(live_eligible=False,eligibility_reason="ambiguous_source_overlap")
                    self._emit("ambiguous_source_overlap",request_id=request_id);continue
                if source_locally_represented and not reassociation:
                    proposal.update(live_eligible=False,eligibility_reason="already_locally_represented")
                    self._emit("source_object_already_locally_represented",request_id=request_id);continue
                if not self._has_tracking_slot(reassociation=reassociation):
                    proposal.update(live_eligible=False,eligibility_reason="object_capacity_reached")
                    if not capacity_reported:
                        self._emit("object_capacity_reached",request_id=request_id)
                        capacity_reported=True
                    continue
                if any(state["last_key"]==key and box_iou(box,state["bbox"])>=.65 for state in self._pending.values()):
                    self._emit("duplicate_source_candidate",request_id=request_id);continue
                track_id="ai_discovery_"+uuid4().hex
                self._pending[track_id]={"track_id":track_id,"generation":uuid4().hex,"bbox":box,"last_key":key,
                    "anchor":None,"updates":0,"origin_source":{**origin,"object_class":name.strip()},"source_bbox":list(box),
                    "reassociation_only":reassociation}
                if retry_target is not None:
                    proof={"policy":"stale_source_object_strict_continuity_unique_current_track_v1",
                        "source_track_id":retry_target["track_id"],"source_generation":retry_target["generation"],
                        "source_target_bbox_xyxy":list(retry_target["target_bbox_xyxy"])}
                    self._pending[track_id]["origin_source"]["stale_target_reassociation"]=proof
                    proposal.update(live_eligible=True,eligibility_reason="stale_source_object_reassociation")
                elif local_correction is not None:
                    self._pending[track_id]["origin_source"]["unclaimed_local_class_correction"]=local_correction
                    proposal.update(eligibility_reason="unclaimed_local_class_correction")
                self._emit("source_candidate_queued",request_id=request_id,track_id=track_id)

    def _dispatch(self,current):
        if self._inflight:return
        plans=[]
        for track,state in [*self._states.items(),*self._pending.items()]:
            if state.get("last_key")==current["key"] and state.get("anchor") is not None:continue
            chain=self._chain(state["last_key"],current)
            if chain is None:
                self._retire(track)
                self._emit("source_history_missing",track_id=track);continue
            plans.append((deepcopy(state),chain));self._pending.pop(track,None)
        if not plans:return
        if self._executor is None:self._executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix="FocusBuddyAiDiscovery")
        job={"epoch":self._epoch,"target_order":current["order"],"plans":plans}
        self._inflight=(self._executor.submit(_work,job,dict(self.config)),job)
        self._stats["worker_jobs"]+=1

    def _catch_up(self,current):
        started=time.perf_counter()
        # A completed correction must reach the frame being drawn before
        # background tracks consume the existing one-frame catch-up budget.
        states=sorted(self._states.items(),key=lambda item:not item[1].get("reassociation_only"))
        for track,state in states:
            if (time.perf_counter()-started)*1000>=self.max_sync_ms:break
            if state["last_key"]==current["key"]:continue
            chain=self._chain(state["last_key"],current)
            if chain is not None and len(chain)==2:
                try:self._states[track]=_propagate(state,chain,self.config)
                except (ValueError,cv2.error) as error:
                    self._retire(track);self._emit(str(error)[:120],track_id=track)
                    self._stats["rejected_objects"]+=1
        self._stats["sync_processing_ms"]=round((time.perf_counter()-started)*1000,3)

    def _needs_question(self,uncertainty):
        # The automatic-training confidence boundary itself remains the
        # high-confidence path, including .1 versus 1-.9 floating arithmetic.
        return (self.track_question_candidates and type(uncertainty) in (int,float)
            and math.isfinite(uncertainty) and uncertainty>self.question_min_uncertainty
            and not math.isclose(uncertainty,self.question_min_uncertainty,rel_tol=0.,abs_tol=1e-12))

    def _public(self,current,snapshot,local):
        objects=[];attachments=[];questions=[]
        ready=[state for state in self._states.values() if state["last_key"]==current["key"]]
        bad=set()
        for i,state in enumerate(ready):
            for other in ready[i+1:]:
                if bool(state.get("question_only"))!=bool(other.get("question_only")):continue
                if box_iou(state["bbox"],other["bbox"])>=.4:
                    if _same_class(state["origin_source"]["object_class"],other["origin_source"]["object_class"],self.taxonomy_version) and box_iou(state["bbox"],other["bbox"])>=.65:
                        bad.add(other["track_id"])
                    else:bad.update((state["track_id"],other["track_id"]))
        for state in ready:
            track=state["track_id"]
            if track in bad:
                self._retire(track);self._emit("discovery_objects_overlap_or_duplicate",track_id=track);continue
            origin=state["origin_source"];cached=state.get("published",False)
            if state.get("question_only"):
                questions.append({**current["meta"],"track_id":track,"generation":state["generation"],
                    "scope":"question_only","question_only":True,"identity_status":"UNRESOLVED","adopted":False,
                    "bbox_xyxy":list(state["bbox"]),"uncertainty":origin["uncertainty"],
                    "candidate_class":origin.get("candidate_class") or origin.get("object_class"),
                    "origin_source":deepcopy(origin),"source_bbox_xyxy":deepcopy(state["question_source_bbox"]),
                    "source_box_kind":state["question_source_box_kind"],"tracking_seed_bbox_xyxy":deepcopy(state["source_bbox"]),
                    "geometry_seed_basis":"unique_source_local_detection","source_association_iou":state["question_association_iou"],
                    "tracking_validation":{"status":"VALIDATED","current_frame_id":current["key"][1],
                        "current_session_id":current["key"][0],"current_sample_id":current["key"][2],
                        "current_source_frame_sha256":current["key"][3],"algorithm":"sparse_lk_fb_ransac_anchor_v1",
                        "observed_frame_steps":state["updates"],**deepcopy(state.get("metrics",{}))},"is_ground_truth":False})
                continue
            item={**current["meta"],"track_id":track,"generation":state["generation"],"scope":"object",
                "detection_source":"ai_discovery","bbox_xyxy":list(state["bbox"]),"model_name":origin["model"],
                "origin_source":deepcopy(origin),"cache_used":cached,"cache_frame_id":origin["frame_id"],
                "object_identity":{"status":"confirmed_candidate","object_class":origin["object_class"],
                    "raw_object_class":origin["object_class"],"source":"ai_track_cache" if cached else "ai_result",
                    "identity_authority":"ai","decision_authority":"ai","ai_adopted":True,
                    "uncertainty":origin["uncertainty"],"label_verification":"PSEUDO_LABEL","is_ground_truth":False},
                "last_ai_result":{"status":"confirmed_candidate","object_class":origin["object_class"],
                    "frame_id":origin["frame_id"],"model":origin["model"],"uncertainty":origin["uncertainty"]},
                "tracking_validation":{"status":"VALIDATED","current_frame_id":current["key"][1],
                    "current_session_id":current["key"][0],"current_sample_id":current["key"][2],
                    "current_source_frame_sha256":current["key"][3],
                    "algorithm":"sparse_lk_fb_ransac_anchor_v1","observed_frame_steps":state["updates"],**deepcopy(state.get("metrics",{}))},
                "is_ground_truth":False}
            local_matches=[index for index,value in enumerate(local) if isinstance(value,dict) and
                _box(value.get("bbox_xyxy")) is not None and box_iou(state["bbox"],value["bbox_xyxy"])>=.65]
            tracks=[value for value in snapshot.get("objects") or [] if isinstance(value,dict) and value.get("scope") in (None,"object") and
                _box(value.get("bbox_xyxy")) is not None and box_iou(state["bbox"],value["bbox_xyxy"])>=.65]
            ambiguous_boxes=any(box_iou(local[a]["bbox_xyxy"],local[b]["bbox_xyxy"])<.65
                                for n,a in enumerate(local_matches) for b in local_matches[n+1:])
            if len(tracks)>1 or ambiguous_boxes:
                self._retire(track);self._emit("ambiguous_current_local_match",track_id=track);continue
            if state.get("reassociation_only") and (len(tracks)!=1 or not local_matches):
                self._retire(track);self._emit("reassociation_requires_unique_current_detector_track",track_id=track);continue
            if tracks or local_matches:
                item.update(attachment_status="UNIQUE_LOCAL_MATCH",matched_local_track_id=tracks[0].get("track_id") if tracks else None,
                    matched_local_generation=tracks[0].get("generation") if tracks else None,
                    matched_local_detection_indices=local_matches)
                attachments.append(item)
            else:objects.append(item)
            # A directly localized AI object with uncertainty between the
            # training threshold and the normal live-adoption bound already
            # has a strictly propagated source/current track. Offer a separate
            # non-adopted question VIEW of that same track, rather than seed a
            # duplicate track or require YOLO to have detected this new class.
            # The existing interaction gate and display/source ACK still
            # decide whether a question may actually be spoken.
            source_box=_box(state.get("source_bbox"))
            if (self._needs_question(origin["uncertainty"]) and source_box is not None
                    and origin["uncertainty"]<=.3):
                questions.append({**current["meta"],"track_id":track,"generation":state["generation"],
                    "scope":"question_only","question_only":True,"identity_status":"UNRESOLVED","adopted":False,
                    "bbox_xyxy":list(state["bbox"]),"uncertainty":origin["uncertainty"],
                    "candidate_class":origin.get("candidate_class") or origin.get("object_class"),
                    "origin_source":deepcopy(origin),"source_bbox_xyxy":list(source_box),"source_box_kind":"source",
                    "tracking_seed_bbox_xyxy":list(source_box),"geometry_seed_basis":"existing_validated_ai_source_track",
                    "tracking_validation":deepcopy(item["tracking_validation"]),"is_ground_truth":False})
            state["published"]=True
        return objects,attachments,questions

    def observe(self,frame,meta,verification_snapshot,local_detections=None):
        started=time.perf_counter();self._events=[];self._proposals=[]
        if self._closed:return self._result([],[],started,"CLOSED")
        meta=meta if isinstance(meta,dict) else {}
        snapshot=verification_snapshot if isinstance(verification_snapshot,dict) else {}
        local=list(local_detections or [])
        self._consume()
        key=_identity(meta);stamp=_time(meta)
        valid=isinstance(frame,np.ndarray) and frame.dtype==np.uint8 and frame.ndim==3 and frame.shape[2]==3 and min(frame.shape[:2])>=2
        reset=(meta.get("camera_status","CONNECTED")!="CONNECTED" or
            meta.get("camera_motion_status")=="CAMERA_MOTION_SUSPECTED" or any(
                isinstance(event,dict) and event.get("event_type")=="reset" for event in snapshot.get("events") or []))
        if reset or not valid or key is None or stamp is None or key[3]!=hashlib.sha256(frame.tobytes()).hexdigest():
            self.reset("camera_motion_or_invalid_source");return self._result([],[],started,"SOURCE_ONLY")
        if self._session not in (None,key[0]):self.reset("session_changed")
        self._session=key[0]
        if self._history:
            previous=next(reversed(self._history.values()))
            if key!=previous["key"] and (key[1]<=previous["key"][1] or stamp<=previous["time"] or
                    stamp-previous["time"]>self.config["max_gap_seconds"]):
                self.reset("history_time_gap");self._session=key[0]
        current=self._append(frame,meta,key,stamp,local,snapshot)
        if current is None:return self._result([],[],started,"MEMORY_PRESSURE_SOURCE_ONLY")
        self._ingest(snapshot,current);self._catch_up(current);self._dispatch(current)
        objects,attachments,questions=self._public(current,snapshot,local)
        return self._result(objects,attachments,started,"CURRENT_VALIDATED" if objects or attachments else "SOURCE_ONLY_OR_PENDING",questions)

    def _result(self,objects,attachments,started,status,question_targets=None):
        retained=self._retained()
        stats={**self._stats,"history_frames":len(self._history),"retained_frame_count":len(retained),
            "memory_bytes":sum(record["image"].nbytes for record in retained.values()),"pending_proposals":len(self._pending),
            "in_flight":int(self._inflight is not None),"processing_ms":round((time.perf_counter()-started)*1000,3),
            "max_frames":self.max_frames,"max_bytes":self.max_bytes}
        return {"contract":CONTRACT,"objects":objects,"attachment_candidates":attachments,"question_targets":question_targets or [],"events":list(self._events),
            "source_proposals":deepcopy(self._proposals),
            "status":status,"stats":stats,"new_api_requests":0,"writes_images":False,"is_ground_truth":False}

    def record_completed(self,events):
        """Import shutdown completions as source metadata, never live boxes.

        Camera capture may already have stopped while bounded API calls finish.
        Reuse retained source identities but do not replay, advance or publish
        any track onto the last displayed frame.
        """
        started=time.perf_counter();self._events=[];self._proposals=[]
        if self._closed:return self._result([],[],started,"CLOSED")
        current=next(reversed(self._history.values())) if self._history else None
        if current is None:
            first=next((item.get("scene_annotation") for item in events or []
                if isinstance(item,dict) and isinstance(item.get("scene_annotation"),dict)),None)
            key=_identity(first or {})
            if key is None:return self._result([],[],started,"NO_SOURCE_METADATA")
            current={"key":key}
        self._ingest({"events":events or []},current)
        return self._result([],[],started,"FINAL_SOURCE_ONLY")

    def reset(self,reason="scene_reset"):
        self._epoch+=1;self._history.clear();self._pending.clear();self._states.clear();self._seen.clear();self._retired.clear()
        self._session=None;self._emit("registry_reset",reset_reason=str(reason)[:120])

    def close(self):
        if self._closed:return
        self._closed=True;self._pending.clear()
        if self._executor:self._executor.shutdown(wait=True,cancel_futures=True)
        self._inflight=None;self._history.clear();self._states.clear()
