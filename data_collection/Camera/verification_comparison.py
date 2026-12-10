"""Same-frame local versus adaptive-AI preview, without capture or network I/O.

Raw detections remain raw. Clear AI results can supply the operational identity;
uncertain candidates remain separate and no AI label becomes human ground truth.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from functools import lru_cache


HEADER_HEIGHT = 92
FOOTER_HEIGHT = 256
DIVIDER_WIDTH = 8
MIN_PANEL_WIDTH = 480


def _needs_unicode_prompt(text):
    return any(ord(character) > 127 for character in str(text))


@lru_cache(maxsize=8)
def _chinese_prompt_font(size):
    """Use an existing local CJK font; never download a font or touch images."""
    try:
        from PIL import ImageFont
    except ImportError:
        return None
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc"):
        path = Path("C:/Windows/Fonts")/name
        try:
            if path.is_file():
                return ImageFont.truetype(str(path), size)
        except OSError:
            continue
    return None


def _wrap_action_prompt(text, measure, max_width):
    """Preserve explicit line breaks and wrap CJK using measured glyph widths."""
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    if len(value) > 2000:
        value = value[:1980]+" [truncated]"
    lines = []
    for paragraph in value.split("\n"):
        line = ""
        for character in paragraph:
            if line and measure(line+character) > max_width:
                lines.append(line);line = character
            else:
                line += character
        lines.append(line)
    if len(lines) > 16:
        suffix = "[truncated; see terminal]"
        while len(suffix) > 1 and measure(suffix) > max_width:
            suffix = suffix[:-1]
        lines = lines[:15]+[suffix]
    return lines


def _chinese_action_prompt_block(text, width, cv2, np):
    """Render only action instructions onto a NEW uint8 BGR panel.

    Other UI and all ASCII prompts retain their legacy OpenCV rendering.
    Return layout metadata for local tests, never a persisted image.
    """
    padding = min(10,max(1,width//8))
    size = min(28,max(1,width-2*padding))
    line_height = size+12
    font = _chinese_prompt_font(size)
    if font is not None:
        try:
            from PIL import Image, ImageDraw
            measure = lambda value: font.getlength(value)
            lines = _wrap_action_prompt(text, measure, max(1, width-2*padding))
            block = np.zeros((max(200,2*padding+line_height*len(lines)), width, 3), dtype=np.uint8)
            canvas = Image.fromarray(block[:, :, ::-1])
            draw = ImageDraw.Draw(canvas)
            for index, line in enumerate(lines):
                draw.text((padding,padding+index*line_height), line, font=font,
                          fill=(255,230,0), anchor="lt")
            return np.asarray(canvas)[:, :, ::-1].copy(), {"renderer":"pillow", "lines":lines}
        except (ImportError, OSError, AttributeError, ValueError):
            # A platform without a usable CJK font must not show fake glyphs.
            pass
    ascii_context = " ".join(str(text).encode("ascii", "ignore").decode("ascii").split())
    fallback = "Chinese font unavailable - see terminal instructions"
    if ascii_context:
        fallback += " | "+ascii_context
    measure = lambda value: cv2.getTextSize(value,cv2.FONT_HERSHEY_SIMPLEX,.5,1)[0][0]
    lines = _wrap_action_prompt(fallback, measure, max(1,width-2*padding))
    block = np.zeros((max(200,2*padding+line_height*len(lines)),width,3),dtype=np.uint8)
    for index,line in enumerate(lines):
        cv2.putText(block,line,(padding,padding+21+index*line_height),cv2.FONT_HERSHEY_SIMPLEX,
                    .5,(0,230,255),1,cv2.LINE_AA)
    return block, {"renderer":"ascii_fallback", "lines":lines}


def _place_chinese_action_prompt(image, text, top, cv2, np):
    block, _ = _chinese_action_prompt_block(text,image.shape[1],cv2,np)
    result = np.zeros((max(image.shape[0],top+block.shape[0]),image.shape[1],3),dtype=np.uint8)
    result[:image.shape[0]] = image
    result[top:top+block.shape[0]] = block
    return result


def _number(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _label(value):
    # OpenCV's built-in font is ASCII-only. Do not render unknown glyphs or
    # control characters, and never accept an unbounded model-generated line.
    return str(value).replace("\n", " ").replace("\r", " ").encode("ascii", "replace").decode("ascii")[:240]


def _text(cv2, image, text, xy, *, color=(235, 235, 235), scale=.43, max_width=None):
    text = _label(text)
    if max_width is not None:
        while len(text) > 3 and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] > max_width:
            text = text[:-4] + "..."
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _box(item):
    raw = item.get("bbox_xyxy")
    if not isinstance(raw, (tuple, list)) or len(raw) != 4:
        return None
    values = [_number(value) for value in raw]
    if any(value is None for value in values) or values[2] <= values[0] or values[3] <= values[1]:
        return None
    return values


def _draw_box(cv2, image, box, label, color, *, scale=.32, thickness=1, offset=0, fit_label=False):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    left, right = max(0, round(x1)), min(width-1, round(x2))
    top, bottom = max(0, round(y1)), min(height-1, round(y2))
    if right <= left or bottom <= top:
        return
    cv2.rectangle(image, (left, top), (right, bottom), color, thickness)
    baseline = max(12, min(height-4, top-4+offset))
    label_left = min(left, max(0, width-45))
    if fit_label:
        text_width = cv2.getTextSize(_label(label), cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0]
        label_left = max(0, min(left, width-text_width-2))
    _text(cv2, image, label, (label_left, baseline), color=color,
          scale=scale, max_width=max(35, width-label_left-2))


def _is_current(artifact, meta, digest):
    if not isinstance(artifact, dict):
        return False
    return (artifact.get("frame_id") == meta.get("frame_id") and
            artifact.get("session_id") == meta.get("session_id") and
            artifact.get("source_frame_sha256") == digest)


def _scene_annotation(verification):
    """Keep the full-scene evidence attached to its original source identity."""
    scene = verification.get("scene_annotation")
    if isinstance(scene, dict) and scene.get("image_scope") == "full_frame":
        return scene
    for event in reversed(verification.get("events") or []):
        if not isinstance(event, dict):
            continue
        scene = event.get("scene_annotation")
        if isinstance(scene, dict) and scene.get("image_scope") == "full_frame":
            return scene
    return None


def _scene_is_current(scene, meta, digest):
    # Scene boxes cannot borrow current pixels just because an old track still
    # exists. Sample identity is mandatory here, unlike older local artifacts.
    return (isinstance(scene, dict) and scene.get("image_scope") == "full_frame" and
            scene.get("sample_id") is not None and meta.get("sample_id") is not None and
            scene.get("sample_id") == meta.get("sample_id") and
            _is_current(scene, meta, digest))


def _scene_objects(scene):
    if not isinstance(scene, dict):
        return []
    result = scene.get("result") or {}
    values = scene.get("observed_objects", result.get("observed_objects", []))
    return [item for item in values if isinstance(item, dict)] if isinstance(values, list) else []


def _scene_item_box(item, scene, width, height):
    if any(key in item and item[key] != scene.get(parent)
           for key, parent in (("source_session_id", "session_id"),
                               ("source_frame_id", "frame_id"),
                               ("source_sample_id", "sample_id"),
                               ("source_frame_sha256", "source_frame_sha256"))):
        return None
    box = _box({"bbox_xyxy": item.get("source_bbox_xyxy")})
    if box is None or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        return None
    return box


def _scene_item_adopted(item, scene):
    """An accepted source-frame label, not a claim of human-verified truth."""
    result = scene.get("result") or {}
    status = result.get("status", scene.get("status"))
    failures = {"incomplete_response", "model_refusal", "invalid_structured_response",
                "provider_worker_error", "provider_or_result_error", "request_cancelled"}
    explicitly_failed = (bool(result.get("error_code")) or result.get("reason") in failures or
                         result.get("response_status", "completed") != "completed" or
                         result.get("annotation_transport_status", "valid") != "valid" or
                         result.get("schema_validated") is False)
    # A root UNKNOWN can summarize an occluded phone while other objects are
    # clear. Only the provider's trusted completion/schema contract permits
    # those independent labels to be adopted; legacy UNKNOWN stays fail-closed.
    trusted_unknown = (status == "unknown" and result.get("annotation_transport_status") == "valid" and
                       result.get("response_status") == "completed" and result.get("schema_validated") is True)
    uncertainty = _number(item.get("uncertainty"))
    name = item.get("object_class")
    return bool(not explicitly_failed and (status in ("confirmed_candidate", "ambiguous") or trusted_unknown) and
                isinstance(name, str) and name.strip() and
                item.get("visibility") == "visible" and uncertainty is not None and 0 <= uncertainty <= .3)


def _draw_scene_annotation(image, scene, meta, digest, cv2):
    """Draw all localized AI objects only on the unannotated source they saw.

    These are independent, fallible AI observations, including objects outside
    the triggering ROIs. They never overwrite the original YOLO detections.
    """
    if not _scene_is_current(scene, meta, digest):
        return 0
    if (scene.get("result") or {}).get("status") in ("error", "unavailable"):
        return 0
    height, width = image.shape[:2]
    count = 0
    for item in _scene_objects(scene):
        # Per-object origin, when provided, must agree with its parent scene.
        box = _scene_item_box(item, scene, width, height)
        if box is None:
            continue
        name = item.get("canonical_object_class") or item.get("canonical_candidate_class") or item.get("object_class") or item.get("candidate_class")
        if not isinstance(name, str) or not name.strip():
            continue
        uncertainty = _number(item.get("uncertainty"))
        uncertain = not _scene_item_adopted(item, scene)
        label = ("AI? " if uncertain else "AI adopted: ") + name.strip() + " (unverified)"
        if uncertainty is not None:
            label += f" u={uncertainty:.2f}"
        _draw_box(cv2, image, box, label, (0, 200, 255) if uncertain else (255, 210, 100), thickness=2, fit_label=True)
        count += 1
    return count


def _raw_overlay(image, output, hand, cv2, *, subtle=False):
    for detection in output.get("raw_detections") or []:
        box = _box(detection)
        if box is None:
            continue
        score = _number(detection.get("confidence"))
        label = f"{detection.get('class_name', '?')} {score:.2f}" if score is not None else str(detection.get("class_name", "?"))
        _draw_box(cv2, image, box, label, (100, 115, 100) if subtle else (70, 220, 80))
    for roi in (hand or {}).get("rois") or []:
        raw = roi.get("roi_xyxy")
        box = _box({"bbox_xyxy": raw})
        if box is None:
            continue
        side = str(roi.get("hand", "unknown"))
        color = (90, 105, 110) if subtle else (0, 180, 255) if side == "left" else (255, 160, 30)
        _draw_box(cv2, image, box, side + " hand ROI", color)
        for detection in roi.get("mapped_detections") or []:
            detected = _box(detection)
            if detected is None:
                continue
            score = _number(detection.get("confidence"))
            label = "ROI " + str(detection.get("class_name", "?"))
            if score is not None:
                label += f" {score:.2f}"
            _draw_box(cv2, image, detected, label, color, offset=12)


def _ms(value):
    number = _number(value)
    return "-" if number is None else f"{number:.1f}"


def _candidate_names(ai, identity=None):
    """Names remain independent AI suggestions, including an ambiguous best guess."""
    identity = identity or {}
    raw = [identity.get("canonical_candidate_class") or identity.get("ai_candidate"),
           ai.get("canonical_candidate_class") or ai.get("candidate_class"),
           ai.get("canonical_object_class") or ai.get("object_class")]
    for item in ai.get("observed_objects") or []:
        if isinstance(item, dict):
            raw.extend((item.get("canonical_object_class") or item.get("object_class"),
                        item.get("canonical_candidate_class") or item.get("candidate_class")))
    names = []
    for value in raw:
        if isinstance(value, str) and value.strip():
            value = _label(value.strip())[:70]
            if value.casefold() not in {name.casefold() for name in names}:
                names.append(value)
    # Display priority only: never reorder the stored provider observations.
    return sorted(names,key=lambda name:0 if _key_family(name)=="phone" else 1 if _key_family(name)=="camera" else 2)[:5]


def _key_family(name):
    name=str(name or "").casefold().replace("_"," ").strip()
    if name in ("phone","cell phone","mobile phone","smartphone","cellphone"):
        return "phone"
    if name=="camera" or name.endswith(" camera"):
        return "camera"
    return None


def _scene_key_summary(scene):
    """Summarize fallible source-frame evidence, never current-frame absence."""
    result=(scene or {}).get("result") or {}
    failed=(result.get("status",(scene or {}).get("status")) in ("error","unavailable") or
            bool(result.get("error_code")) or result.get("response_status","completed")!="completed" or
            result.get("schema_validated") is False or
            result.get("annotation_transport_status","valid")!="valid")
    parts=[]
    for family in ("phone","camera"):
        matches=[item for item in _scene_objects(scene) if family in (
            _key_family(item.get("canonical_object_class") or item.get("object_class")),
            _key_family(item.get("canonical_candidate_class") or item.get("candidate_class")))]
        accepted=[item for item in matches if _scene_item_adopted(item,scene)] if scene else []
        status=("not reviewed" if scene is None else "unavailable" if failed else
                "AI candidate" if accepted else
                "AI uncertain" if matches else "not confirmed")
        if accepted and not failed:
            status+=f" u={min(_number(item.get('uncertainty')) for item in accepted):.2f}"
        parts.append(f"{family}: {status}")
    return " | ".join(parts)


def _local_candidate_name(item, output, hand):
    factors=(item.get("decision") or {}).get("factors") or {}
    name=factors.get("raw_local_class") or factors.get("local_class")
    if name:return str(name)
    box=_box(item)
    if box is None or item.get("scope") not in (None,"object"):
        return "region" if item.get("scope") not in (None,"object") else "?"
    candidates=list(output.get("raw_detections") or [])
    for roi in (hand or {}).get("rois") or []:candidates.extend(roi.get("mapped_detections") or [])
    matches=[]
    for candidate in candidates:
        other=_box(candidate)
        if other is None:continue
        overlap=max(0,min(box[2],other[2])-max(box[0],other[0]))*max(0,min(box[3],other[3])-max(box[1],other[1]))
        union=(box[2]-box[0])*(box[3]-box[1])+(other[2]-other[0])*(other[3]-other[1])-overlap
        iou=overlap/union if union else 0.
        if iou>=.65 and candidate.get("class_name"):
            matches.append((iou,_number(candidate.get("confidence")) or 0.,str(candidate["class_name"])))
    return max(matches,default=(0.,0.,"?"))[2]


def track_display_status(item, verification):
    """Read-only UI state; unresolved data does not mean AI rejected a target."""
    identity=item.get("object_identity") or {}
    if _identity_accepted(item) and _identity_authority(identity) in ("ai","verified"):
        return "accepted"
    decision=item.get("decision") or {}
    request_ids={request.get("request_id") for request in verification.get("active_requests") or []
                 if isinstance(request,dict)}
    request_id=decision.get("request_id")
    if (decision.get("action")=="pending" and request_id and
            ("active_requests" not in verification or request_id in request_ids)):
        return "pending"
    for summary in (verification.get("phone_check") or {},verification.get("key_items_check") or {}):
        checks=[summary,*summary.get("checks",[])]
        if isinstance(summary.get("scene_check"),dict):checks.append(summary["scene_check"])
        for check in checks:
            if (check.get("track_id")==item.get("track_id") and
                    check.get("generation",item.get("generation"))==item.get("generation") and
                    check.get("status")=="pending" and check.get("pending_request_id") and
                    ("active_requests" not in verification or check["pending_request_id"] in request_ids)):
                return "pending"
    if decision.get("action") in ("selecting_best_frame","controlled_selecting"):
        return "selecting"
    evidence_item=({**item,"object_identity":item["verification_identity"]}
                   if isinstance(item.get("verification_identity"),dict) else item)
    reason=_unknown_reason(evidence_item,verification) or ""
    if reason=="stale result not applied":return "prior_not_applied"
    ai=item.get("last_ai_result") or {}
    if ai.get("status") in ("ambiguous","unknown"):return "uncertain"
    if identity.get("local_conflict") or identity.get("source")=="conflicting_visual_evidence":
        return "conflict"
    if ai.get("status") in ("error","unavailable"):return "unavailable"
    if ai.get("status")=="confirmed_candidate":return "candidate_not_adopted"
    return "not_reviewed"


def _overlap_iou(first, second):
    overlap=max(0,min(first[2],second[2])-max(first[0],second[0]))*max(0,min(first[3],second[3])-max(first[1],second[1]))
    union=(first[2]-first[0])*(first[3]-first[1])+(second[2]-second[0])*(second[3]-second[1])-overlap
    return overlap/union if union>0 else 0.


def _is_ai_discovery(item):
    return item.get("detection_source") in ("ai_discovery", "ai_scene_discovery") or item.get("origin") == "ai_scene_discovery"


def _current_ai_discovery(item, meta, digest, sample_id, width, height):
    """Only registry-validated CURRENT geometry may become a new live object.

    origin_source is historical provenance, never a substitute for the current
    frame identity/tracking validation. Legacy engine tracks use their existing
    contract and are deliberately not forced through this new registry gate.
    """
    if item.get("scope") != "object" or sample_id is None or type(meta.get("frame_id")) is not int:
        return False
    expected={"session_id":meta.get("session_id"),"frame_id":meta.get("frame_id"),
              "sample_id":sample_id,"source_frame_sha256":digest}
    if any(item.get(key) != value for key,value in expected.items()):
        return False
    validation=item.get("tracking_validation") or {}
    if validation.get("status") != "VALIDATED" or validation.get("current_frame_id") != meta.get("frame_id"):
        return False
    for key,value in (("current_session_id",meta.get("session_id")),("current_sample_id",sample_id),
                      ("current_source_frame_sha256",digest)):
        if key in validation and validation[key] != value:
            return False
    box=_box(item)
    if box is None or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        return False
    identity=item.get("object_identity") or {}
    if not _identity_accepted(item) or _identity_authority(identity) != "ai":
        return False
    origin=item.get("origin_source") or {}
    origin_frame=origin.get("frame_id")
    origin_hash=origin.get("source_frame_sha256")
    if (origin.get("session_id") != meta.get("session_id") or type(origin_frame) is not int or
            origin_frame < 0 or origin_frame > meta.get("frame_id") or
            not isinstance(origin.get("sample_id"),str) or not origin["sample_id"] or
            not isinstance(origin_hash,str) or len(origin_hash) != 64 or
            any(character not in "0123456789abcdef" for character in origin_hash) or
            not isinstance(origin.get("request_id"),str) or not origin["request_id"] or
            not isinstance(origin.get("model"),str) or not origin["model"]):
        return False
    # Contradictory model provenance is rejected rather than silently labelled
    # with the current YOLO model or a different AI request's model.
    ai=item.get("last_ai_result") or {}
    if any(model is not None and model != origin["model"]
           for model in (item.get("model_name"),ai.get("model"),identity.get("model"),identity.get("model_name"))):
        return False
    if item.get("cache_frame_id") is not None and item["cache_frame_id"] != origin_frame:
        return False
    return ai.get("frame_id",origin_frame) == origin_frame


def current_effective_predictions(original, output, meta):
    """Current operational predictions shared by the UI and offline scoring.

    Local entities are merged before reading adopted AI classes. Both baseline
    and hybrid therefore use the SAME entity geometry and deduplication. The
    function never establishes a new track or propagates a historical AI box.
    A provisional local answer is an operational candidate, never Ground Truth.
    """
    shape=getattr(original,"shape",())
    if len(shape)!=3 or shape[2]!=3 or min(shape[:2])<1:
        raise ValueError("Current predictions require an unannotated BGR source frame")
    height,width=shape[:2]
    digest=hashlib.sha256(original.tobytes()).hexdigest()
    visual=meta.get("visual_observation") or {}
    verification=visual.get("verification") or {}
    sample_id=meta.get("sample_id") or visual.get("sample_id")
    local_then_ai=verification.get("operational_policy")=="local_then_ai"
    current=(verification.get("session_id")==meta.get("session_id") and
             verification.get("frame_id")==meta.get("frame_id") and
             ((sample_id is not None and verification.get("sample_id")==sample_id) if local_then_ai else
              verification.get("sample_id") is None or verification.get("sample_id")==sample_id) and
             meta.get("source_frame_sha256",digest)==digest and
             verification.get("source_frame_sha256",digest)==digest)
    taxonomy=verification.get("taxonomy_version")
    def canonical(name):
        if not name:return None
        if taxonomy:
            if __package__:
                from .camera_object_taxonomy import canonical_class,TAXONOMY_VERSION
            else:
                from camera_object_taxonomy import canonical_class,TAXONOMY_VERSION
            if taxonomy==TAXONOMY_VERSION:return canonical_class(name,version=taxonomy)
        return str(name)
    hand=visual.get("hand_roi")
    if not _is_current(hand,meta,digest):hand=None
    raw=[]
    def add_local(detections,source,model_name):
        for detection in detections or []:
            if not isinstance(detection,dict):continue
            box=_box(detection)
            name=detection.get("class_name")
            if (box is None or not isinstance(name,str) or not name.strip() or
                    not (0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height)):
                continue
            raw.append({"local_detection_index":len(raw),"class_name":name,"raw_class_name":name,
                "canonical_class_name":canonical(name),
                "class_id":detection.get("class_id"),"bbox_xyxy":list(box),
                "confidence":_number(detection.get("confidence")),"source":"local",
                "detection_source":source,"model_name":detection.get("model_name",model_name),
                "source_frame_id":meta.get("frame_id"),"provisional":True,"accepted":True,
                "status":"provisional","is_ground_truth":False})
    if output.get("inference_status","OK")=="OK":
        add_local(output.get("raw_detections"),"full_frame",output.get("model_name"))
    for roi in (hand or {}).get("rois") or []:
        if (roi.get("inference_status","OK")=="OK" and roi.get("mapping_status","OK")=="OK"):
            add_local(roi.get("mapped_detections"),str(roi.get("hand","unknown"))+"_hand_roi",roi.get("model_name"))
    groups=[]
    for prediction in sorted(raw,key=lambda item:-(item["confidence"] if item["confidence"] is not None else -1.)):
        group=next((group for group in groups if _overlap_iou(group["representative"]["bbox_xyxy"],prediction["bbox_xyxy"])>=.65),None)
        if group is None:
            groups.append({"representative":prediction,"local_detection_indices":[prediction["local_detection_index"]]})
        else:group["local_detection_indices"].append(prediction["local_detection_index"])
    tracks=[item for item in verification.get("objects") or [] if isinstance(item,dict) and
        item.get("scope") in (None,"object") and item.get("session_id",meta.get("session_id"))==meta.get("session_id") and
        _box(item) is not None and (not _is_ai_discovery(item) or
        _current_ai_discovery(item,meta,digest,sample_id,width,height))] if current else []
    used=set()
    for group in groups:
        box=group["representative"]["bbox_xyxy"]
        matches=sorted(((i,_overlap_iou(box,_box(track))) for i,track in enumerate(tracks) if i not in used),
                       key=lambda pair:pair[1],reverse=True)
        if matches and matches[0][1]>=.65 and (len(matches)==1 or matches[0][1]-matches[1][1]>.05):
            index=matches[0][0];used.add(index);group["track"]=tracks[index]
    # Current engine tracks and strictly validated AI discoveries form a union
    # of entity geometry. An empty baseline slot is alignment only: it never
    # invents a local detection/name or a baseline FP for an AI-discovered object.
    for index,track in enumerate(tracks):
        if index not in used and not any(_overlap_iou(_box(track),group["representative"]["bbox_xyxy"])>=.65 for group in groups):
            groups.append({"representative":{"class_name":None,"raw_class_name":None,
                "bbox_xyxy":_box(track),"confidence":None,"model_name":None,
                "detection_source":"current_track_without_local_detection"},
                "local_detection_indices":[],"track":track})
    baseline=[];effective=[]
    for index,group in enumerate(groups):
        representative=group["representative"];track=group.get("track") or {}
        state=track_display_status(track,verification) if track else "not_reviewed"
        box=_box(track) or representative["bbox_xyxy"]
        base={key:representative.get(key) for key in ("class_name","raw_class_name","confidence","model_name","detection_source")}
        base["class_name"]=canonical(base["class_name"])
        base.update(entity_id=f"entity-{index+1}",bbox_xyxy=list(box),source="local",provisional=True,
            accepted=bool(base["class_name"]),status="provisional" if base["class_name"] else "unknown",
            track_id=track.get("track_id"),generation=track.get("generation"),verification_state=state,
            source_frame_id=meta.get("frame_id"),uncertainty=None,
            local_detection_indices=list(group["local_detection_indices"]),is_ground_truth=False)
        discovery=_is_ai_discovery(track)
        base.update(local_model_name=base["model_name"],local_detection_present=bool(group["local_detection_indices"]),
            alignment_only=not bool(base["class_name"]),origin="ai_scene_discovery" if discovery else "local_observation")
        if discovery:
            base["detection_source"]="ai_scene_discovery_alignment" if base["alignment_only"] else base["detection_source"]
        baseline.append(base)
        adopted=dict(base)
        identity=track.get("object_identity") or {}
        authority=_identity_authority(identity)
        if track and _identity_accepted(track) and authority in ("ai","verified"):
            ai=track.get("last_ai_result") or {}
            label=identity.get("canonical_object_class") or identity.get("object_class",track.get("object_class"))
            source=("user" if authority=="verified" else "ai_cache" if track.get("cache_used") or
                    identity.get("source")=="ai_track_cache" else "ai")
            adopted.update(class_name=canonical(label),raw_class_name=identity.get("raw_object_class") or label,
                confidence=None,uncertainty=_number(identity.get("uncertainty")),source=source,
                provisional=False,accepted=True,status="confirmed_candidate",verification_state="accepted",
                source_frame_id=(identity.get("source_frame_id") if source=="user" else track.get("cache_frame_id")
                                 if track.get("cache_frame_id") is not None else ai.get("frame_id")),
                local_confidence=base["confidence"])
            origin=track.get("origin_source") or {}
            adopted["model_name"]=(identity.get("model_name") or identity.get("model") or
                origin.get("model") or ai.get("model") or (track.get("model_name") if discovery else None))
            adopted["alignment_only"]=False
            adopted["ai_model_name"]=adopted["model_name"]
            adopted["request_id"]=origin.get("request_id") or identity.get("request_id") or ai.get("request_id")
            if source == "user":
                # A human correction is not the preceding AI model's output.
                # Keep proposal provenance separately from label authority.
                adopted.update(preceding_ai_model_name=adopted["ai_model_name"],
                    model_name=None, ai_model_name=None, confidence=None, uncertainty=None,
                    label_verification=identity.get("label_verification"),
                    memory_record_id=identity.get("memory_record_id") or track.get("memory_record_id"),
                    memory_revision=identity.get("memory_revision", track.get("memory_revision")),
                    confirmed_at_utc=identity.get("confirmed_at_utc"))
            if discovery:
                adopted["detection_source"]="ai_scene_discovery"
                adopted["origin_source"]=dict(origin)
                adopted["tracking_validation"]=dict(track.get("tracking_validation") or {})
        elif base["class_name"] and identity.get("source") in ("local","local_fallback") and identity.get("object_class"):
            local_confidence=_number(identity.get("confidence"))
            # A track may represent a lower-scoring overlapping local class.
            # It has no verified authority to demote the shared local winner.
            # Accepted AI/user identities are handled separately above.
            if local_confidence is not None and (base["confidence"] is None or local_confidence>=base["confidence"]):
                adopted.update(class_name=canonical(identity["object_class"]),
                    raw_class_name=identity.get("raw_object_class") or base["raw_class_name"],
                    confidence=local_confidence)
        effective.append(adopted)
    return {"contract":"local_then_ai_current_frame_v1","session_id":meta.get("session_id"),
        "frame_id":meta.get("frame_id"),"sample_id":sample_id,"timestamp_utc":meta.get("timestamp_utc"),
        "source_frame_sha256":digest,"verification_snapshot_current":current,
        "operational_policy":verification.get("operational_policy","conservative"),
        "deduplication":{"rule":"class_independent_iou_then_highest_local_confidence_v1","iou_threshold":.65,
            "same_entity_geometry_for_local_and_effective":True,"classes_do_not_change_entity_partition":True,
            "includes_validated_ai_discovery_union":True,"empty_local_alignment_is_detection":False},
        "local_detection_count":sum(bool(item.get("accepted") and item.get("class_name")) for item in baseline),
        "effective_detection_count":sum(bool(item.get("accepted") and item.get("class_name")) for item in effective),
        "alignment_entity_count":len(baseline),
        "raw_local_predictions":raw,"local_predictions":baseline,"effective_predictions":effective,
        "is_ground_truth":False}


def _identity_authority(identity):
    authority = identity.get("identity_authority", identity.get("authority"))
    source = identity.get("source")
    if authority in ("user_or_human", "human_verified", "user") or source == "verified_memory":
        return "verified"
    if (authority in ("ai", "ai_preferred") or identity.get("ai_adopted") is True or
            source in ("ai_result", "ai_track_cache")):
        return "ai"
    return None


def _identity_accepted(item):
    identity = item.get("object_identity") or {}
    return bool(identity.get("status", item.get("status")) == "confirmed_candidate" and
                identity.get("object_class", item.get("object_class")) and
                (not identity.get("local_conflict") or _identity_authority(identity) is not None))


def _unknown_reason(item, verification):
    identity = item.get("object_identity") or {}
    ai, decision = item.get("last_ai_result") or {}, item.get("decision") or {}
    if _identity_accepted(item):
        return None
    reason = str(decision.get("reason") or identity.get("inference_reason") or identity.get("reason") or "")
    source = str(identity.get("source", ""))
    if identity.get("local_conflict") or source == "conflicting_visual_evidence":
        return "YOLO / AI conflict"
    if "budget" in reason or "limit" in reason or source == "budget_fallback":
        return "budget limit; not AI rejection"
    if "image_quality" in reason or source == "unreliable_current_image":
        return "image quality too low"
    for event in verification.get("events") or []:
        if (isinstance(event, dict) and event.get("track_id") == item.get("track_id") and
                event.get("event_type") == "verification_result" and event.get("applied_to_current_track") is False):
            return "stale result not applied"
    if "stale" in reason or "unapplied" in source:
        return "stale result not applied"
    if decision.get("action") == "pending":
        return "AI request pending" + ("; local class conflict" if reason == "class_conflict" else "")
    if decision.get("action") == "selecting_best_frame":
        return "selecting clearer frame"
    if ai.get("status") == "ambiguous":
        return "AI uncertain" + ((": " + str(ai["reason"])[:95]) if ai.get("reason") else "")
    if ai.get("status") == "unknown":
        return "AI could not identify target" + ((": " + str(ai["reason"])[:95]) if ai.get("reason") else "")
    if ai.get("status") in ("error", "unavailable"):
        return "AI unavailable: " + str(ai.get("error_code") or ai.get("reason") or ai["status"])[:75]
    if reason == "class_conflict":
        return "local class conflict; awaiting reliable AI evidence"
    if item.get("scope") not in (None, "object") or source == "unlocalized_visual_change":
        return "region evidence; no single object identity"
    if _candidate_names(ai, identity):
        return "AI candidate not accepted"
    if reason in ("collecting_temporal_evidence", "bounded_best_frame_window"):
        return "collecting short-term evidence"
    return reason.replace("_", " ")[:100] if reason else "no reliable identification yet"


def _phone_summary(phone, *, current=True):
    if not isinstance(phone, dict):
        return None
    if not current:
        return "Phone check: UNKNOWN - stale snapshot ignored"
    presence = phone.get("phone_presence")
    status, reason = str(phone.get("status", "unknown")), str(phone.get("reason", ""))
    if status.lower() == "local_detected" or phone.get("local_phone_detected") is True:
        text = "Phone check: LOCAL phone detection (not AI-confirmed)"
    elif presence == "present":
        text = "Phone check: AI reports PRESENT (candidate)"
    elif presence == "not_visible":
        text = "Phone check: AI did not see phone in checked view"
    elif status.lower() in ("pending", "queued", "selecting_best_frame"):
        text = "Phone check: " + status.upper()
    else:
        text = "Phone check: UNKNOWN"
    if reason:
        text += " - " + reason.replace("_", " ")[:95]
    frame = phone.get("source_frame_id", phone.get("frame_id"))
    if frame is not None:
        text += f" | AI source #{frame}"
    return text


def _key_items_summary(check, *, current=True):
    if not isinstance(check, dict):
        return None
    if not current:
        return "Hand key check: UNKNOWN - stale snapshot"
    status = str(check.get("status", "unknown")).casefold()
    reason = str(check.get("reason", ""))
    if status == "disabled":
        text = "Hand key check: OFF"
    elif status in ("pending", "queued", "selecting_best_frame"):
        text = "Hand key check: PENDING"
    elif status in ("local_detected", "local_items_present", "local_evidence_sufficient"):
        text = "Hand key check: LOCAL listed item(s)"
    elif status in ("candidate_items_observed", "verified_candidate"):
        text = "Hand key check: AI evidence (unverified)"
    elif "budget" in reason or "limit" in reason:
        text = "Hand key check: UNKNOWN - budget limit"
    else:
        text = "Hand key check: UNKNOWN"
    if reason and "budget limit" not in text:
        text += " - " + reason.replace("_", " ")[:95]
    return text


def _draw_head_context(image, head, meta, digest, cv2, np, *, subtle=False):
    """Draw the helper's same-frame approximate context, never a gaze ray."""
    if (not _is_current(head, meta, digest) or
            str(head.get("status", "UNKNOWN")).upper() not in ("OK", "APPROXIMATE", "APPROXIMATE_CONTEXT", "AVAILABLE", "CANDIDATE")):
        return False
    box = _box({"bbox_xyxy": head.get("roi_xyxy")})
    if box is None:
        return False
    height, width = image.shape[:2]
    raw = head.get("polygon_xy")
    polygon = None
    if isinstance(raw, (list, tuple)) and 3 <= len(raw) <= 16:
        points = []
        for point in raw:
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                points = []
                break
            x, y = (_number(value) for value in point)
            if x is None or y is None or not (0 <= x <= width and 0 <= y <= height):
                points = []
                break
            points.append([min(width-1, round(x)), min(height-1, round(y))])
        if points:
            polygon = np.asarray(points, dtype=np.int32)
    color = (140, 120, 80) if subtle else (255, 200, 80)
    if polygon is None:
        return False
    cv2.polylines(image, [polygon], True, color, 1, cv2.LINE_AA)
    _draw_box(cv2, image, box, "head direction context (approx)", color, offset=36)
    return True


def draw_context_regions(image, screen_artifact, meta, digest, cv2, np, *, subtle=False):
    """Shared same-source overlay for normal Single and comparison previews."""
    screen = screen_artifact if _is_current(screen_artifact, meta, digest) else None
    visible = _draw_head_context(image, (screen or {}).get("head_roi"), meta, digest, cv2, np, subtle=subtle)
    for region in (screen or {}).get("rois") or []:
        if not isinstance(region, dict) or not _is_current(region, meta, digest):
            continue
        box = _box({"bbox_xyxy": region.get("roi_xyxy")})
        if box is None:
            continue
        source = region.get("source_class", region.get("class_name", "?"))
        label = f"screen candidate ({source}) | head {region.get('head_alignment', 'UNKNOWN')}"
        _draw_box(cv2, image, box, label, (155, 110, 155) if subtle else (230, 150, 235), offset=24)
    return visible


def budget_notice_line(verification):
    """Short persistent warning for an existing preview row, no layout change."""
    notice=(verification or {}).get("budget_notice") or {}
    if notice.get("state")=="blocked":
        label={"cost_limit":"AI COST LIMIT", "call_limit":"AI CALL LIMIT",
            "reservation_insufficient":"AI BUDGET LOW", "ledger_error":"AI BUDGET LEDGER ERROR",
            "configuration_error":"AI BUDGET CONFIG ERROR"}.get(notice.get("kind"),"AI BUDGET PAUSED")
        return label+" | new requests paused; local continues",(40,90,255)
    if notice.get("state")=="recovered":return "AI budget available again",(70,220,90)
    return "",(235,235,235)


def compose_verification_comparison(original, output, meta, state, cv2, np):
    """Return fixed-layout before/after panels of exactly the same source frame.

    ``output`` is the current Single-mode YOLO output, not the slot dictionary.
    ``meta.visual_observation.verification`` contains the runtime snapshot.
    Cached labels can be rendered only as evidence on a current track from a
    current snapshot. Old boxes or skeletons never attach to a new live frame.
    There is no camera/model/API call, image write, or input mutation here.
    """
    if (not isinstance(original, np.ndarray) or original.ndim != 3 or original.shape[2] != 3
            or original.dtype != np.uint8 or min(original.shape[:2]) < 1):
        raise ValueError("Comparison requires an unannotated uint8 BGR source frame")
    height, width = original.shape[:2]
    panel_width = max(width, MIN_PANEL_WIDTH)
    view_height = round(height*panel_width/width)
    digest = hashlib.sha256(original.tobytes()).hexdigest()
    visual = meta.get("visual_observation") or {}
    hand = visual.get("hand_roi")
    if not _is_current(hand, meta, digest):
        hand = None
    verification = visual.get("verification") or {}
    scene = _scene_annotation(verification)
    current_scene = _scene_is_current(scene, meta, digest)
    current_verification = (verification.get("frame_id") == meta.get("frame_id") and
                            verification.get("session_id") == meta.get("session_id"))
    objects = [item for item in verification.get("objects", []) if isinstance(item, dict) and
               item.get("session_id", meta.get("session_id")) == meta.get("session_id")] if current_verification else []
    screen_artifact = visual.get("screen_roi") or verification.get("screen_roi")
    screen = screen_artifact if _is_current(screen_artifact, meta, digest) else None
    screen_regions = [region for region in (screen or {}).get("rois") or []
                      if isinstance(region, dict) and _is_current(region, meta, digest)]
    left, right = original.copy(), original.copy()
    _raw_overlay(left, output, hand, cv2)
    source_review=current_scene or bool(meta.get("reviewed_source_frame"))
    if source_review:
        _raw_overlay(right, output, hand, cv2, subtle=True)
    current_predictions=current_effective_predictions(original,output,meta)
    head_context_visible = draw_context_regions(left, screen, meta, digest, cv2, np)
    draw_context_regions(right, screen, meta, digest, cv2, np, subtle=True)

    pose = visual.get("pose") or {}
    pose_config = pose.get("config") or {}
    pose_current = (pose_config.get("source_frame_id") == meta.get("frame_id") and
                    pose_config.get("source_session_id") == meta.get("session_id") and
                    pose_config.get("source_frame_sha256") == digest)
    if state.get("pose_overlay", True) and pose_current:
        if __package__:
            from .pose_observation import draw_pose_overlay
        else:
            from pose_observation import draw_pose_overlay
        left = draw_pose_overlay(left, pose, cv2, labels=False, show_unreliable=False)
        right = draw_pose_overlay(right, pose, cv2, labels=False, show_unreliable=False)

    # Regional review tasks are context, never physical-object identities.
    for item in ([] if source_review else objects):
        if item.get("scope") in (None,"object"):continue
        box = _box(item)
        if box is None:
            continue
        display_state=track_display_status(item,verification)
        region_name="SCENE REGION" if item.get("region_scope")=="full_frame" else "HAND REGION"
        display=region_name+" | "+{"pending":"review pending","selecting":"selecting frame",
            "uncertain":"AI uncertain","prior_not_applied":"prior result not applied",
            "accepted":"AI evidence available","unavailable":"AI unavailable",
            "candidate_not_adopted":"source evidence, not current"}.get(display_state,"no current result")
        _text(cv2,right,display,(max(1,round(box[0])),max(12,round(box[1])-3)),
            color=(180,185,170),scale=.30,max_width=width-max(1,round(box[0]))-2)

    # Draw exactly the shared operational predictions used for evaluation:
    # current local candidates first, then already-valid adopted AI/user labels.
    object_by_id={item.get("track_id"):item for item in objects if item.get("scope") in (None,"object")}
    for prediction in ([] if source_review else current_predictions["effective_predictions"]):
        box=prediction["bbox_xyxy"]
        item=object_by_id.get(prediction.get("track_id")) or {}
        identity=item.get("object_identity") or {}
        label=prediction.get("class_name")
        source=prediction["source"]
        track=("T"+str(prediction["track_id"])[:6]+" ") if prediction.get("track_id") else ""
        state_name=prediction["verification_state"]
        if source in ("ai","ai_cache","user"):
            display=("FINAL (verified): " if source=="user" else "FINAL (AI): ")+str(label)
        elif label:
            display="LOCAL candidate: "+str(label)+" | "+{"pending":"AI pending","selecting":"selecting frame",
                "uncertain":"AI uncertain","prior_not_applied":"prior AI not applied","conflict":"AI conflict",
                "unavailable":"AI unavailable","candidate_not_adopted":"AI candidate not adopted"}.get(state_name,"not reviewed")
        else:
            display="UNKNOWN | AI uncertain" if state_name=="uncertain" else "LOCAL candidate: ? | "+{
                "conflict":"AI conflict","pending":"AI pending","selecting":"selecting frame"}.get(state_name,"no local detection")
        _draw_box(cv2,right,box,track+display,(70,235,150) if source!="local" else (0,200,255),thickness=2,fit_label=True)
        if source=="local" and label:
            _text(cv2,right,"LOCAL adopted (provisional)",(max(1,min(round(box[0]),width-135)),max(12,min(height-4,round(box[3])-3))),
                color=(0,200,255),scale=.27,max_width=width-2)
        ai=item.get("last_ai_result") or {}
        candidates=_candidate_names(ai,identity)
        if candidates and (source in ("ai","ai_cache","user") or not label):
            qualifier="AI uncertain" if ai.get("status") in ("ambiguous","unknown") else "unverified"
            prefix="AI adopted: " if source in ("ai","ai_cache") else "AI CANDIDATE: "
            _draw_box(cv2,right,box,prefix+", ".join(candidates)+" ("+qualifier+")",(255,210,100),offset=13)
        source_frame=prediction.get("source_frame_id") if source!="local" else ai.get("frame_id") if not label else None
        if source_frame is not None and (source!="local" or not label):
            mode="same-track cache" if source=="ai_cache" or item.get("cache_used") else "async evidence"
            _draw_box(cv2,right,box,f"AI source #{source_frame} | {mode}",(220,200,155),offset=26,scale=.29)

    scene_box_count = _draw_scene_annotation(right, scene, meta, digest, cv2)

    total_width = panel_width*2 + DIVIDER_WIDTH
    image = np.zeros((HEADER_HEIGHT+view_height+FOOTER_HEIGHT, total_width, 3), dtype=np.uint8)
    for index, pixels in enumerate((left, right)):
        x = index*(panel_width+DIVIDER_WIDTH)
        view = cv2.resize(pixels, (panel_width, view_height)) if panel_width != width else pixels
        image[HEADER_HEIGHT:HEADER_HEIGHT+view_height, x:x+panel_width] = view
        local_user=verification.get("backend")=="local"
        title = "LOCAL YOLO + Hand ROI" if index == 0 else ("LOCAL + USER LEARNING" if local_user else
            "AI WHOLE-FRAME ANNOTATION" if current_scene else "LOCAL + ADAPTIVE AI")
        _text(cv2, image, title, (x+9, 23), color=(120, 235, 180) if index == 0 else (255, 210, 100),
              scale=.54, max_width=panel_width-18)
        model = Path(str(output.get("model_name", "YOLO"))).name
        _text(cv2, image, f"Same source frame #{meta.get('frame_id', '?')} | {model}", (x+9, 44),
              max_width=panel_width-18)
        source_line=(str(meta.get("timestamp_utc", "UTC unavailable")) if index==0 else
            f"AI source #{scene.get('frame_id')} | {scene_box_count} localized AI objects" if current_scene else
            f"PAST SOURCE AI #{scene.get('frame_id')} | scene boxes not overlaid on live" if scene is not None else
            "Current local observations + verified User answers; no visual API" if local_user else
            "No completed AI source yet; current local observations")
        _text(cv2, image, source_line, (x+9, 64), scale=.34,
              max_width=panel_width-18)
        subtitle = "Original model classes; no AI correction" if index == 0 else (
            "Real User feedback; AI pseudo-labels disabled" if local_user else _scene_key_summary(scene))
        _text(cv2, image, subtitle, (x+9, 83), scale=.37, max_width=panel_width-18)
    image[:, panel_width:panel_width+DIVIDER_WIDTH] = (48, 48, 48)

    y = HEADER_HEIGHT+view_height
    xright = panel_width+DIVIDER_WIDTH+9
    stats = verification.get("stats") or {}
    camera_line = (f"Camera: {state.get('camera_status', meta.get('camera_status', 'UNKNOWN'))} | "
                   f"FPS: {_ms(meta.get('overall_fps'))}")
    capture_video = state.get("capture_video_status") or {}
    if capture_video:
        camera_line += (f" | RX rec: {capture_video.get('processed_source_frames', 0)}"
                        f" | drop: {capture_video.get('queue_dropped_frames', 0)}")
    _text(cv2, image, camera_line, (9, y+20), max_width=panel_width-18)
    _text(cv2, image, f"YOLO {_ms(output.get('inference_ms'))} ms | ROI {_ms((hand or {}).get('additional_inference_ms'))} ms"
          f" | Pose {_ms(pose.get('inference_ms'))} ms", (9, y+40), scale=.39, max_width=panel_width-18)
    raw_count = len(output.get("raw_detections") or [])
    roi_count = sum(len(roi.get("mapped_detections") or []) for roi in (hand or {}).get("rois") or [])
    boxes_summary = f"Raw FF / ROI boxes: {raw_count} / {roi_count} (overlap possible)"
    if screen_artifact is not None:
        head_status = (screen or {}).get("head_direction", {}).get("status", "UNKNOWN")
        screen_count = str(len(screen_regions)) if screen is not None else "stale ignored"
        boxes_summary = f"FF/ROI {raw_count}/{roi_count} | screen {screen_count} | head cue {head_status} (not gaze)"
        if head_context_visible:
            boxes_summary = f"FF/ROI {raw_count}/{roi_count} | screen {screen_count} | head ROI approx (not gaze)"
    _text(cv2, image, boxes_summary,
          (9, y+60), scale=.38, max_width=panel_width-18)
    backend = verification.get("backend", "off")
    api_config = verification.get("api_configuration") or {}
    profile = "/".join(str(api_config[key]) for key in ("reasoning_effort", "response_style")
                       if api_config.get(key))
    provider_summary = f"Provider: {backend}" + (f" | {profile}" if profile else "")
    budget_line,budget_color=budget_notice_line(verification)
    _text(cv2, image, budget_line or provider_summary + f" | scheduled calls: {stats.get('api_calls', 0)}", (xright, y+20),
          color=budget_color,max_width=panel_width-18)
    effective=current_predictions["effective_predictions"]
    local_count=sum(item["source"]=="local" and item.get("class_name") is not None for item in effective)
    ai_count=sum(item["source"]=="ai" for item in effective)
    user_count=sum(item["source"]=="user" for item in effective)
    cache_count=sum(item["source"]=="ai_cache" for item in effective)
    unknown=sum(item.get("class_name") is None for item in effective)
    object_summary=f"LOCAL adopted: {local_count} | AI: {ai_count} | CACHE: {cache_count} | UNKNOWN: {unknown}"
    if user_count:object_summary+=f" | USER: {user_count}"
    if source_review and current_scene:
        scene_items = _scene_objects(scene)
        adopted = sum(_scene_item_adopted(item, scene) and _scene_item_box(item, scene, width, height) is not None
                      for item in scene_items)
        object_summary = f"AI scene: {len(scene_items)} | adopted: {adopted} | UNKNOWN: {len(scene_items)-adopted}"
    _text(cv2, image, object_summary + f" | in flight: {stats.get('in_flight', 0)}"
          f" | queued: {stats.get('queued', 0)}", (xright, y+40), scale=.38, max_width=panel_width-18)
    latencies = [_number((item.get("last_ai_result") or {}).get("latency_ms")) for item in objects]
    latencies = [value for value in latencies if value is not None]
    last_ms = max(latencies) if latencies else None
    scene_result = (scene or {}).get("result") or {}
    if scene_result.get("latency_ms") is not None:
        last_ms = scene_result.get("latency_ms")
    scene_status = (f"whole frame #{scene.get('frame_id')} ({scene_box_count} boxes)" if current_scene else
                    f"past whole frame #{scene.get('frame_id')}; boxes not overlaid" if scene is not None else
                    "current snapshot" if current_verification else "no current snapshot")
    pending_prefix=f"AI PENDING ({stats.get('in_flight')} in flight) | " if stats.get("in_flight") else ""
    _text(cv2, image, pending_prefix + f"AI evidence latency: {_ms(last_ms)} ms | " + scene_status,
          (xright, y+60), scale=.38, max_width=panel_width-18)
    candidate_rows, reason_rows = [], []
    for item in objects:
        ai = item.get("last_ai_result") or {}
        names = _candidate_names(ai, item.get("object_identity"))
        if names:
            source = item.get("cache_frame_id")
            if source is None:
                source = ai.get("frame_id", "?")
            candidate_rows.append(f"AI source #{source}: " + ", ".join(names))
        reason = _unknown_reason(item, verification)
        if reason and reason not in reason_rows:
            reason_rows.append(reason)
    for event in verification.get("events") or []:
        if (not isinstance(event, dict) or event.get("event_type") != "verification_result" or
                event.get("session_id", meta.get("session_id")) != meta.get("session_id")):
            continue
        names = _candidate_names(event.get("result") or {})
        if names and event.get("applied_to_current_track") is False:
            candidate_rows.append(f"#{event.get('frame_id', '?')} (past/stale): " + ", ".join(names))
            if "stale result not applied" not in reason_rows:
                reason_rows.append("stale result not applied")
    phone_summary = _phone_summary(verification.get("phone_check"), current=current_verification)
    phone_names = _candidate_names(verification.get("phone_check") or {})
    key_summary = _key_items_summary(verification.get("key_items_check"), current=current_verification)
    key_names = _candidate_names(verification.get("key_items_check") or {})
    if key_names and current_verification:
        candidate_rows.insert(0, "hand-key-check: " + ", ".join(key_names))
    if phone_names and current_verification:
        candidate_rows.insert(0, "phone-check: " + ", ".join(phone_names))
    if scene is not None:
        scene_names = _candidate_names({"observed_objects": _scene_objects(scene)})
        if scene_names:
            candidate_rows.insert(0, f"whole frame #{scene.get('frame_id', '?')}" +
                                  (": " if current_scene else " (past; no overlay): ") + ", ".join(scene_names))
        if current_scene and any(not _scene_item_adopted(item, scene) or
                                 _scene_item_box(item, scene, width, height) is None for item in _scene_objects(scene)):
            reason_rows.append("AI uncertain or unlocalized scene label(s)")
    candidate_summary = "AI RESULTS (unverified): " + (" | ".join(candidate_rows[:3]) or "none yet")
    adopted_ai = (any(_identity_accepted(item) and _identity_authority(item.get("object_identity") or {}) == "ai"
                      for item in objects) or current_scene and any(_scene_item_adopted(item, scene) and
                      _scene_item_box(item, scene, width, height) is not None for item in _scene_objects(scene)))
    operational_live = verification.get("operational_policy") == "local_then_ai" and not source_review
    reason_prefix = "Verification notes: " if operational_live else "Final UNKNOWN reasons: "
    reason_summary = reason_prefix + ("; ".join(reason_rows[:3]) or
                     ("none; clear AI labels adopted" if adopted_ai else
                      "stale snapshot ignored" if not current_verification else
                      "current local result adopted; awaiting usable AI" if operational_live and any(
                          pred.get("class_name") and pred.get("source")=="local"
                          for pred in current_predictions["effective_predictions"]) else "none / still collecting evidence"))
    if phone_summary:
        reason_summary=phone_summary+" | "+reason_summary
    controls = "L: source/live | SPACE: freeze | S: screenshot | P: pose | Q/Esc: finish"
    prompt = str(state.get("test_action_prompt", "LIVE" if not state.get("paused") else "FROZEN VIEW"))
    source_summary = f"LIVE capture #{meta.get('frame_id', '?')}"
    if meta.get("reviewed_source_frame"):
        source_summary = (f"REVIEW source #{meta.get('frame_id', '?')} | LIVE capture #{meta.get('live_frame_id', '?')}"
                          f" | source age {_ms(meta.get('source_age_seconds'))} s")
    elif meta.get("review_buffer_status") in ("pending_source_unavailable_within_memory_cap",
            "source_evicted_or_hash_mismatch", "reviewed_source_expired_from_bounded_buffer"):
        source_summary = "AI source unavailable in RAM; showing live"
    rows = [
        (candidate_summary, (255, 210, 100)),
        (reason_summary, (0, 210, 255)),
        ("Accuracy: pending HUMAN review. AI is NOT Ground Truth.", (235, 210, 120)),
        ("Cloud opt-in; full original frame | Video: " + str(state.get("test_media_status", "OFF")) +
         " | Screenshot: " + str(state.get("snapshot_status", "none")) + " (local)", (185, 195, 205)),
        (source_summary + " | " + controls, (220, 220, 220)),
        (prompt, (0, 230, 255)),
    ]
    for index, (text, color) in enumerate(rows):
        if index == 5 and state.get("test_action_prompt") and _needs_unicode_prompt(text):
            continue
        split_accuracy_row = index == 2 and key_summary is not None
        _text(cv2, image, text, (9, y+91+index*27), color=color,
              scale=.58 if index == 5 and state.get("test_action_prompt") else .33 if index == 4 else .43,
              max_width=panel_width-18 if split_accuracy_row else total_width-18)
        if split_accuracy_row:
            _text(cv2, image, key_summary, (xright, y+91+index*27), color=(255, 210, 100),
                  scale=.36, max_width=panel_width-18)
    if state.get("test_action_prompt") and _needs_unicode_prompt(prompt):
        image = _place_chinese_action_prompt(image,prompt,y+211,cv2,np)
    scale = _number(state.get("scale", 1.))
    if scale is not None and scale > 0 and scale != 1:
        image = cv2.resize(image, (max(1, round(image.shape[1]*scale)), max(1, round(image.shape[0]*scale))))
    return image
