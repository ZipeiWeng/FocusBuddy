"""Conservative two-frame relative wording from local detection geometry only.

No held/in-use/gaze inference, tracking, model, image, audio or network access.
The caller supplies source/current detections and already-associated targets.
"""
from __future__ import annotations

import math
from numbers import Real

if __package__:
    from .camera_object_taxonomy import canonical_class
else:
    from camera_object_taxonomy import canonical_class


def _number(value):
    return isinstance(value,Real) and not isinstance(value,bool) and math.isfinite(value)


def _box(value,depth=0):
    if depth>2:return None
    if isinstance(value,dict):
        if any(key in value for key in ("bbox_xyxy","box","bbox")):
            value=value.get("bbox_xyxy",value.get("box",value.get("bbox")))
        elif all("bbox_"+key in value for key in ("x1","y1","x2","y2")):
            value=[value["bbox_"+key] for key in ("x1","y1","x2","y2")]
        elif all(key in value for key in ("x1","y1","x2","y2")):
            value=[value[key] for key in ("x1","y1","x2","y2")]
        else:return None
    if isinstance(value,dict):return _box(value,depth+1)
    if (not isinstance(value,(list,tuple)) or len(value)!=4 or not all(_number(v) for v in value) or
            not 0<=value[0]<value[2] or not 0<=value[1]<value[3]):return None
    return list(map(float,value))


def _anchor(detections):
    if not isinstance(detections,(list,tuple)):return None
    found=[]
    for item in detections:
        if not isinstance(item,dict):continue
        name=item.get("class_name",item.get("label",item.get("class")))
        try:category=canonical_class(name)
        except ValueError:continue
        if category!="monitor":continue  # taxonomy groups computer/display, never phone/tablet.
        confidence=item.get("confidence",item.get("score",item.get("conf")))
        if not _number(confidence) or not .7<=confidence<=1:continue
        box=_box(item)
        if box is None:return None  # do not hide a malformed competing anchor.
        raw=item.get("raw_class_name") or name
        raw=str(raw).strip().casefold().replace("_"," ")
        computer=raw in ("laptop","laptop computer","computer","desktop","desktop computer","pc",
            "notebook","notebook computer","电脑","笔记本电脑","笔记本","台式电脑")
        found.append((box,"computer" if computer else "screen"))
    # Even duplicate high-scoring boxes are conservative ambiguity here; the
    # caller may supply its existing deduplicated local detections instead.
    return found[0] if len(found)==1 else None


def _relation(target,anchor):
    if target[2]+2<=anchor[0]:return "left_of"
    if target[0]>=anchor[2]+2:return "right_of"
    return None


def relative_reference(source_bbox,source_detections,current_bbox,current_detections):
    """Return wording only with one >=.70 computer/display anchor at BOTH times.

    Horizontal boxes must be separated by at least two pixels and agree on the
    side. No camera-specific coordinates or missing/low-score fallback applies.
    """
    source,current=_box(source_bbox),_box(current_bbox)
    if source is None or current is None:return None
    first,second=_anchor(source_detections),_anchor(current_detections)
    if first is None or second is None:return None
    relation=_relation(source,first[0])
    if relation is None or _relation(current,second[0])!=relation:return None
    return {"trusted":True,"relation":relation,
        "reference":"computer" if first[1]==second[1]=="computer" else "screen",
        "basis":"source_and_current_detection_geometry"}
