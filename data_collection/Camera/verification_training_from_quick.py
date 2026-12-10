"""Prepare pending training-box review from human quick category answers.

No training, camera, API, GUI launch or automatic bounding-box confirmation.
Class answers are reused; every copied model target still needs human box review.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from .verification_independent_review import VERSION as REVIEW_VERSION
    from .verification_quick_review import load_review, frame_summary, IDENTITY
    from .verification_scene_review import _source_pixels, _box, _write, _stamp
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
    from verification_independent_review import VERSION as REVIEW_VERSION
    from verification_quick_review import load_review, frame_summary, IDENTITY
    from verification_scene_review import _source_pixels, _box, _write, _stamp


VERSION = "training_box_review_from_quick_v1"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def prepare_training_review(quick_directory, source_ids=None, output_parent=None):
    quick, manifest, state = load_review(quick_directory)
    manifest_path, answers_path = quick/"review_manifest.json", quick/"answers.json"
    manifest_raw, answers_raw = manifest_path.read_bytes(), answers_path.read_bytes()
    if (json.loads(manifest_raw.decode("utf-8-sig")) != manifest or
            json.loads(answers_raw.decode("utf-8-sig")) != state):
        raise ValueError("Quick review changed while reading; retry after human editing has stopped")
    available = {source["source_id"]:source for source in manifest["sources"]}
    selected = list(available) if source_ids is None else source_ids
    if (not isinstance(selected,(list,tuple)) or not selected or
            any(not isinstance(identifier,str) or identifier not in available for identifier in selected)
            or len(set(selected)) != len(selected)):
        raise ValueError("Select distinct existing source IDs")
    selected = list(selected)
    answers_sha = _sha(answers_raw); stamp = _stamp()
    prepared = []; input_images = []
    for identifier in selected:
        source = available[identifier]
        summary = frame_summary(quick,identifier)
        if not summary["complete"] or summary["unanswered_candidate_ids"]:
            raise ValueError("Every selected frame requires all human answers and explicit whole-frame confirmation")
        pixels = _source_pixels(quick,source)
        if pixels.shape[:2] != (source["frame_height"],source["frame_width"]):
            raise ValueError("Original image dimensions do not match the frozen source")
        image_path = (quick/source["image_path"]).resolve(); data = image_path.read_bytes()
        if _sha(data) != source["image_sha256"]:
            raise ValueError("Original image changed during preparation")
        input_images.append((image_path,source["image_sha256"]))
        objects = []; no_object_judgments = []; positive_classes = set(); uncertain_hints = set()
        for candidate in manifest["candidates"]:
            if candidate["source_id"] != identifier:
                continue
            answer = state["answers"][candidate["candidate_id"]]
            verdict = answer.get("verdict")
            if verdict not in ("correct","wrong","uncertain","no_object"):
                raise ValueError("An explicit human verdict is required")
            proposal = candidate.get("proposed_class_name")
            actual = proposal if verdict == "correct" else answer.get("corrected_class") if verdict == "wrong" else None
            actual = canonical_class(actual) if actual is not None else None
            if (actual in ("uncertain","no_object") or
                    (verdict == "correct" and actual is None) or answer.get("confirmed_class") != actual):
                raise ValueError("Human verdict and confirmed category disagree")
            raw_box = candidate.get("bbox_xyxy")
            box = _box(raw_box,(source["frame_width"],source["frame_height"]))
            if raw_box is not None and box is None:
                raise ValueError("A proposed target box must be valid or explicitly unlocalized")
            proof = {"candidate_id":candidate["candidate_id"],"verdict":verdict,
                "proposed_class_name":proposal,"corrected_class":answer.get("corrected_class"),
                "reviewer":answer["reviewer"],"reviewed_at_utc":answer["reviewed_at_utc"],
                "source_identity":deepcopy(answer["source_identity"]),
                "source_image_sha256":answer["source_image_sha256"],
                "original_bbox_xyxy":deepcopy(raw_box),"answers_sha256":answers_sha,
                "original_human_action":deepcopy(answer)}
            if verdict == "no_object":
                # A category-review no-object vote is not a verified negative box.
                no_object_judgments.append(proof)
                continue
            if actual is not None:
                positive_classes.add(actual)
            else:
                uncertain_hints.add(proposal)
            visibility = "visible" if actual is not None and box is not None else "uncertain"
            reason = ("confirmed_category_on_unverified_target_box" if visibility == "visible" else
                "confirmed_category_requires_localization" if actual is not None else
                "wrong_category_without_actual_label_pending_review" if verdict == "wrong" else
                "quick_review_uncertain_target_pending_training_review")
            # Null class/location does not establish the same physical object.
            existing = next((obj for obj in objects if actual is not None and box is not None and
                obj["class_name"] == actual and obj["bbox_xyxy"] == box and obj["visibility"] == visibility),None)
            if existing is not None:
                existing["source_candidate_ids"].append(candidate["candidate_id"])
                existing["original_human_judgments"].append(proof)
                continue
            objects.append({"object_id":"pending_"+candidate["candidate_id"],
                "bbox_xyxy":box,"class_name":actual,"visibility":visibility,
                "reviewer":"pending_human_box_review","bbox_reviewed":False,
                "updated_at_utc":stamp,"unlocalized_pending":box is None,
                "pending_reason":reason,"not_physical_occlusion_claim":visibility == "uncertain",
                "source_candidate_ids":[candidate["candidate_id"]],"original_human_judgments":[proof],
                "taxonomy_version":TAXONOMY_VERSION})
        frame = state["frames"][identifier]
        # Category-only additions have no human localization. Never fabricate a
        # full-frame/zero box; retain a blocking row for later drawing in the GUI.
        for field, names in (("missing_classes",set(frame.get("missing_classes") or [])-positive_classes),
                             ("uncertain_classes",set(frame.get("uncertain_classes") or [])-uncertain_hints)):
            for index,name in enumerate(sorted(names),1):
                objects.append({"object_id":f"pending_{identifier}_{field}_{index}","bbox_xyxy":None,
                    "class_name":None,"visibility":"uncertain","reviewer":"pending_human_box_review",
                    "bbox_reviewed":False,"updated_at_utc":stamp,"unlocalized_pending":True,
                    "pending_reason":"human_category_only_requires_localization",
                    "not_physical_occlusion_claim":True,"suggested_class_name":name,
                    "source_candidate_ids":[],"original_frame_review_field":field,
                    "original_frame_review":deepcopy(frame),"answers_sha256":answers_sha,
                    "taxonomy_version":TAXONOMY_VERSION})
        prepared.append((source,data,objects,no_object_judgments,summary))
    if (manifest_path.read_bytes() != manifest_raw or answers_path.read_bytes() != answers_raw or
            any(_sha(path.read_bytes()) != digest for path,digest in input_images)):
        raise ValueError("Original source or human answers changed; no training review was written")
    parent = local_path(output_parent) if output_parent is not None else quick.parent/"training_box_reviews"
    directory = parent/("quick_training_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    (directory/"originals").mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    sources=[]
    for source,data,objects,negatives,summary in prepared:
        name="originals/"+source["source_id"]+".png";(directory/name).write_bytes(data)
        sources.append({**{key:source[key] for key in (*IDENTITY,"source_id","image_sha256","frame_width","frame_height")},
            "image_path":name,"environment_id":source.get("environment_id"),
            "objects":objects,"complete":False,"quick_no_object_judgments":negatives,
            "original_category_frame_review":summary,
            "initial_unlocalized_pending_object_ids":[obj["object_id"] for obj in objects if obj["unlocalized_pending"]]})
    value={"schema_version":REVIEW_VERSION,"purpose":"training_box_review",
        "taxonomy_version":TAXONOMY_VERSION,"created_at_utc":stamp,"class_scope":None,
        "annotation_method":"human_quick_category_answers_on_unverified_target_boxes_pending_training_review",
        "bbox_review_required":True,"eligible_for_independent_test_evaluation":False,
        "original_quick_review":str(quick),"original_quick_manifest_sha256":_sha(manifest_raw),
        "original_quick_answers_sha256":answers_sha,"sources":sources,"audit":[],
        "preparation_is_not_human_box_confirmation":True,"training_started":False}
    _write(directory/"independent_ground_truth.json",value)
    proof={"schema_version":VERSION,"quick_directory":str(quick),
        "quick_manifest_sha256":_sha(manifest_raw),"answers_sha256":answers_sha,
        "selected_source_ids":selected,"source_snapshots":deepcopy(sources),
        "original_quick_audit":deepcopy(state["audit"]),
        "source_classes_confirmed_but_boxes_unverified":True,
        "no_object_votes_are_not_verified_negative_boxes":True,
        "new_api_calls":0,"camera_connections":0,"training_started":False,
        "training_export_requires_new_complete_human_box_review":True}
    _write(directory/"training_preparation.json",proof)
    (directory/"README_zh.txt").write_text(
        "这是训练框核对副本，不是训练结果，也不是独立测试集。\n"
        "原来打勾/纠正只确认类别，所有框仍未验证。逐张检查位置、删除重复/错误区域，并补上漏掉的物品。\n"
        "uncertain在本副本中可表示待核对，不能据此声称物品真的遮挡。错误但未纠正的框保留为待判断区域。\n"
        "未定位条目必须画真实框后设为visible并保存，或人工确认不适用后删除；没有假坐标。\n"
        "类别补漏和原始‘无物体’判断保留在元数据，不是已验证训练框。每张完成后仍须确认整帧完整。\n"
        "遮挡/无法判断条目当前阻止普通YOLO训练导出，不要为凑数据随意删除。原图和旧答案没有修改。\n",
        encoding="utf-8")
    return {"directory":str(directory),"frames":len(sources),
        "prefilled_objects":sum(len(source["objects"]) for source in sources),
        "unlocalized_pending":sum(obj["unlocalized_pending"] for source in sources for obj in source["objects"]),
        "original_no_object_judgments":sum(len(source["quick_no_object_judgments"]) for source in sources),
        "complete_frames":0,"bbox_verified":False,"new_api_calls":0,"training_started":False,
        "gui_command":f'py -3.12 -X utf8 -B -m data_collection.Camera.verification_independent_review gui "{directory}"'}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quick_directory");parser.add_argument("--source-id",action="append",dest="source_ids")
    parser.add_argument("--output-parent")
    args=parser.parse_args(argv)
    print(json.dumps(prepare_training_review(args.quick_directory,args.source_ids,args.output_parent),ensure_ascii=False,indent=2))


if __name__=="__main__":main()
