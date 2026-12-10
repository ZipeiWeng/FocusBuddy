"""Read-only historical review audit; writes only a new local audit/config directory."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_reviewed_training_export import _load_selected
from data_collection.Camera.camera_candidate_training import validate_dataset


root=local_path("data/Camera")
aliases={"mirro":"mirror"}
base=root/"cameraActivityDataCollection"/"verification"/"learning"
paths=sorted(set(list((root/"comparison_exports").rglob("independent_ground_truth.json"))+list(base.rglob("independent_ground_truth.json"))))
reports=[]
for path in paths:
    raw=path.read_bytes();value=json.loads(raw);sources=[]
    for source in value.get("sources",[]):
        result={"source_id":source.get("source_id"),"session_id":source.get("session_id"),"sample_id":source.get("sample_id"),
            "frame_id":source.get("frame_id"),"source_frame_sha256":source.get("source_frame_sha256"),
            "timestamp_utc":source.get("timestamp_utc"),"complete":source.get("complete"),
            "claimed_objects":len(source.get("objects",[])),"eligible":False}
        try:
            prepared,_=_load_selected({"review_directory":str(path.parent),"source_ids":[source["source_id"]],
                "split":"train","environment_id":"physical_environment_unverified_historical"},aliases)
            item=prepared[0];result.update(eligible=True,annotations=len(item["annotations"]),
                classes=dict(Counter(a["class_name"]for a in item["annotations"])),reviewer=source.get("completeness_reviewer"),
                confirmed_at_utc=source.get("completeness_at_utc"))
        except (ValueError,OSError,TypeError,KeyError)as error:result.update(reason=str(error),error_type=type(error).__name__)
        sources.append(result)
    reports.append({"review_directory":str(path.parent),"sha256":hashlib.sha256(raw).hexdigest(),"purpose":value.get("purpose"),
        "annotation_method":value.get("annotation_method"),"sources":sources,"eligible_frames":sum(s["eligible"]for s in sources)})

old_seed=base/"closed_loop_plans"/"sol61_max_20261209T142445Z_fa78850f"/"seed_selections.json"
config={"selections":json.loads(old_seed.read_bytes()),"class_aliases":aliases}
selected=[];splits=defaultdict(int);classes=Counter();owners={};hash_owners={}
for selection in config["selections"]:
    items,_=_load_selected(selection,aliases)
    for item in items:
        source=item["source"];role=item["split"];splits[role]+=1
        for marker in(("session",source["session_id"]),("group",item["group_id"])):
            if marker in owners and owners[marker]!=role:raise ValueError("Historical seed group overlaps across splits")
            owners[marker]=role
        pixel=source["source_frame_sha256"]
        if pixel in hash_owners:raise ValueError("Duplicate seed source pixels")
        hash_owners[pixel]=role
        counts=Counter(a["class_name"]for a in item["annotations"]);classes.update(counts)
        selected.append({"split":role,"source_id":source["source_id"],"source_frame_sha256":pixel,"session_id":source["session_id"],
            "frame_id":source["frame_id"],"sample_id":source["sample_id"],"timestamp_utc":source["timestamp_utc"],"group_id":item["group_id"],
            "environment_id":item["environment_id"],"review_directory":item["review_directory"],"review_sha256":item["review_sha256"],
            "annotation_count":len(item["annotations"]),"classes":dict(counts),"human_whole_frame_reviewer":source["completeness_reviewer"],
            "confirmed_at_utc":source["completeness_at_utc"],"development_exposed":True,"final_acceptance_eligible":False})

old_manifest=root/"model_versions"/"candidates"/"candidate_20261209T080239Z_bf8a005823"/"candidate_manifest.json"
candidate=json.loads(old_manifest.read_bytes());dataset=candidate["dataset"];validated=validate_dataset(dataset["dataset_yaml"],pilot=True)
old_dataset=json.loads((local_path(dataset["dataset_root"])/"manifest.json").read_bytes())
historical_seed_matches=sorted((s["split"],s["source_frame_sha256"],sorted((a["class_name"],a["bbox_xyxy"])for a in s["annotations"]))for s in old_dataset["samples"])
current_matches=sorted((s["split"],s["source_frame_sha256"],sorted((a["class_name"],a["bbox_xyxy"])for a in item["annotations"]))for selection in config["selections"]for item in _load_selected(selection,aliases)[0]for s in [{**item["source"],"split":item["split"]}])
if historical_seed_matches!=current_matches:raise ValueError("Current six-frame seed differs from the successful historical export")

out=root/"learning_seed_audits"/("audit_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8])
out.mkdir(parents=True,exist_ok=False);(out/".gitignore").write_bytes(b"*\n")
seed_raw=(json.dumps(config,ensure_ascii=False,indent=2)+"\n").encode("utf-8");(out/"seed_selections.json").write_bytes(seed_raw)
summary={"schema_version":"camera_reviewed_seed_audit_v1","created_at_utc":datetime.now(timezone.utc).isoformat(),
    "read_only_historical_inputs":True,"new_images_copied":0,"historical_labels_modified":False,"training_started":False,"api_calls":0,
    "seed_selections":str(out/"seed_selections.json"),"seed_selections_sha256":hashlib.sha256(seed_raw).hexdigest(),
    "reused_selection_source":str(old_seed),"reused_selection_source_sha256":hashlib.sha256(old_seed.read_bytes()).hexdigest(),
    "class_aliases":aliases,"historical_candidate_manifest":str(old_manifest),"historical_candidate_manifest_sha256":hashlib.sha256(old_manifest.read_bytes()).hexdigest(),
    "historical_export_revalidated":True,"matches_successfully_trained_six_frame_export":True,"split_counts":dict(splits),
    "selected_frames":selected,"selected_annotation_count":sum(s["annotation_count"]for s in selected),"selected_class_counts":dict(classes),
    "review_inventory":reports,"review_count":len(reports),"eligible_historical_frames_including_duplicates":sum(r["eligible_frames"]for r in reports),
    "test_scope":"development_only_not_unseen_generalisation","physical_environment_independence_verified":False,
    "limitations":["The six images and three capture sessions have already been exposed in development; test means development replay only.",
        "Different capture session IDs and ESP32/DroidCam sources do not prove different physical environments.",
        "Human class-only clicks and accepted voice answers are not human-verified bounding boxes or independent ground truth.",
        "The historical real training completed, but its two-frame development comparison did not show recognition improvement.",
        "The mirro-to-mirror alias affects only this new export configuration; historical labels remain unchanged."]}
(out/"audit.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
lines=["# 已审核 Camera 训练 seed 盘点","",f"配置：`{out/'seed_selections.json'}`",f"SHA-256：`{summary['seed_selections_sha256']}`","",
    "复用曾实际完成训练的同一六帧分组，已重新核验原图像素、人工框、类别与整帧确认。仅新建引用配置及审计，未复制原图、修改历史标签、训练或调用 API。","",
    "| 分组 | 帧数 | 会话 |","|---|---:|---|"]
for role in("train","val","test"):
    sessions=sorted({s["session_id"]for s in selected if s["split"]==role})
    lines.append(f"| {role if role!='test'else 'test（已暴露 development replay）'} | {splits[role]} | {'; '.join(sessions)} |")
lines +=["",f"共 {len(selected)} 帧、{summary['selected_annotation_count']} 个物体框、{len(classes)} 个出现类别；保留原 COCO 类别编号。",f"新增配置仅使用明确获确认的别名 `mirro → mirror`，旧文件不改。","",
    "这些帧、场景及标签已被查看/开发使用，不能作新环境 final_test，也不能证明 80%/90% 泛化准确率。成功训练只表示流程完成，不表示精度提升。","",
    "## 完整人工审核库存（含同图旧副本）","","| Review | 合格帧 / 总帧 |","|---|---:|"]
for item in reports:lines.append(f"| `{Path(item['review_directory']).name}` | {item['eligible_frames']} / {len(item['sources'])} |")
lines +=["","逐帧合格原因/拒绝原因、原始 review SHA、session、像素 SHA、类别数见 `audit.json`。库存包含同图副本，不应把合格帧总和当独立样本数。","",
    "完全漏检入口仍需用户真实画框并确认整帧；不会把语音类别答案、AI 标签或 Hand ROI 当作 Ground Truth。"]
(out/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(json.dumps({key:summary[key]for key in("seed_selections","seed_selections_sha256","split_counts","selected_annotation_count","selected_class_counts","review_count","eligible_historical_frames_including_duplicates","matches_successfully_trained_six_frame_export")},ensure_ascii=False,indent=2))
print("REPORT",out/"report_zh.md")
