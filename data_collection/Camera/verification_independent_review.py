"""Independent, local-only object ground truth on existing unannotated frames.

The annotation window never loads a model's boxes or suggested classes. Images
are copied only by the explicit create command. Evaluation reads predictions
after annotation and writes a new, versioned report; it does not call an API.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .verification_scene_review import (
        CLASS_ALIASES, CLASS_ALIASES_VERSION, _box, _iou, _predictions,
        _read_review, _source_pixels, _stamp, _write, normalize_class)
else:
    from ai_pose_paths import local_path
    from verification_scene_review import (
        CLASS_ALIASES, CLASS_ALIASES_VERSION, _box, _iou, _predictions,
        _read_review, _source_pixels, _stamp, _write, normalize_class)


VERSION = "independent_object_ground_truth_v1"
VISIBILITIES = ("visible", "occluded", "uncertain", "no_object")
CLASSES = ("cell phone", "camera", "laptop", "monitor", "tv", "keyboard", "mouse",
           "bottle", "cup", "bowl", "box", "person", "hand", "chair", "desk", "lamp",
           "wall calendar", "curtain", "paper", "wire", "plastic bag", "remote control")
IDENTITY_FIELDS = ("session_id", "frame_id", "sample_id", "source_frame_sha256")


def display_box_to_source(start, end, source_size, display_size):
    """Invert the actual displayed dimensions, including integer resize rounding."""
    points = [[min(source_size[axis], max(0., point[axis]*source_size[axis]/display_size[axis]))
               for axis in (0, 1)] for point in (start, end)]
    return [min(points[0][0], points[1][0]), min(points[0][1], points[1][1]),
            max(points[0][0], points[1][0]), max(points[0][1], points[1][1])]


def _read(directory):
    directory = local_path(directory)
    value = json.loads((directory / "independent_ground_truth.json").read_text(encoding="utf-8"))
    if value.get("schema_version") != VERSION:
        raise ValueError("Unsupported independent ground-truth schema")
    return directory, value


def create_dataset(reference_review, *, source_ids=None, output_parent=None, classes=None):
    """Explicitly create a blank review, without copying any prediction anchors."""
    reference, review = _read_review(reference_review)
    available = {source["source_id"]: source for source in review["sources"]}
    selected = list(source_ids) if source_ids else list(review.get("comparison_source_ids") or available)
    if not selected or len(selected) != len(set(selected)) or any(s not in available for s in selected):
        raise ValueError("Choose distinct existing source IDs")
    scope = sorted(set(normalize_class(name) for name in classes)) if classes else None
    if scope and any(name in ("uncertain", "no_object") for name in scope):
        raise ValueError("Class scope must contain real object classes")
    prepared = []
    for identifier in selected:
        source = available[identifier]
        pixels = _source_pixels(reference, source)
        if pixels.shape[:2] != (source["frame_height"], source["frame_width"]):
            raise ValueError("Source dimensions disagree with original pixels")
        prepared.append((source, (reference / source["image_path"]).read_bytes()))
    parent = local_path(output_parent) if output_parent else reference.parent / "independent_ground_truth"
    directory = parent / ("manual_" + _stamp().replace(":", "").replace("+", "_") + "_" + uuid4().hex[:8])
    (directory / "originals").mkdir(parents=True, exist_ok=False)
    (directory / ".gitignore").write_text("*\n", encoding="utf-8")
    sources = []
    for index, (source, data) in enumerate(prepared):
        name = f"originals/frame_{index:04d}.png"
        (directory / name).write_bytes(data)
        sources.append({key: deepcopy(source.get(key)) for key in
            ("source_id", *IDENTITY_FIELDS, "timestamp_utc", "image_sha256", "frame_width", "frame_height")})
        sources[-1].update(image_path=name, objects=[], complete=False)
    payload = {"schema_version": VERSION, "created_at_utc": _stamp(), "class_scope": scope,
        "sources": sources, "audit": [], "annotation_method": "human_drawn_on_original_pixels_without_model_predictions",
        "original_review": str(reference), "original_review_manifest_sha256": hashlib.sha256(
            (reference / "review_manifest.json").read_bytes()).hexdigest()}
    _write(directory / "independent_ground_truth.json", payload)
    return {"directory": str(directory), "source_ids": selected, "objects": 0}


def save_object(directory, source_id, bbox_xyxy, class_name=None, *, visibility="visible", object_id=None,
                reviewer="local-user"):
    directory, value = _read(directory)
    source = next((s for s in value["sources"] if s["source_id"] == source_id), None)
    if source is None or visibility not in VISIBILITIES or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Valid source, visibility and reviewer are required")
    _source_pixels(directory, source)
    box = _box(bbox_xyxy, (source["frame_width"], source["frame_height"]))
    if box is None:
        raise ValueError("Draw a nonempty box inside the original image")
    name = normalize_class(class_name) if class_name else None
    if visibility == "visible" and (not name or name in ("no_object", "uncertain")):
        raise ValueError("A visible object needs a specific human class")
    if visibility == "no_object":
        name = None
    if name in ("no_object", "uncertain"):
        name = None
    previous = next((o for o in source["objects"] if o["object_id"] == object_id), None)
    if object_id is not None and previous is None:
        raise ValueError("Cannot edit an unknown object")
    item = {"object_id": object_id or source_id + "_" + uuid4().hex[:10], "bbox_xyxy": box,
            "class_name": name, "visibility": visibility, "reviewer": reviewer, "updated_at_utc": _stamp()}
    if previous is None:
        source["objects"].append(item)
    else:
        source["objects"][source["objects"].index(previous)] = item
    source["complete"] = False
    value["audit"].append({"action": "save_object", "before": previous, "after": deepcopy(item), "at_utc": _stamp()})
    _write(directory / "independent_ground_truth.json", value)
    return item


def delete_object(directory, source_id, object_id):
    directory, value = _read(directory)
    source = next(s for s in value["sources"] if s["source_id"] == source_id)
    item = next((o for o in source["objects"] if o["object_id"] == object_id), None)
    if item is None:
        raise ValueError("Unknown object")
    source["objects"].remove(item)
    source["complete"] = False
    value["audit"].append({"action": "delete_object", "before": item, "at_utc": _stamp()})
    _write(directory / "independent_ground_truth.json", value)


def mark_complete(directory, source_id, *, confirmed=False, reviewer="local-user"):
    if confirmed is not True or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("Explicit human confirmation is required")
    directory, value = _read(directory)
    source = next(s for s in value["sources"] if s["source_id"] == source_id)
    _source_pixels(directory, source)
    confirmed_at = _stamp()
    source.update(complete=True, completeness_reviewer=reviewer, completeness_at_utc=confirmed_at)
    if value.get("purpose") == "training_box_review":
        for item in source["objects"]:
            item.update(bbox_reviewed=True, reviewer=reviewer, bbox_reviewed_at_utc=confirmed_at)
    value["audit"].append({"action": "mark_complete", "source_id": source_id, "at_utc": confirmed_at, "reviewer": reviewer})
    _write(directory / "independent_ground_truth.json", value)


def _pairs(predictions, truth, threshold, *, class_aware=False):
    possible = sorted(((_iou(pred["bbox_xyxy"], gt["bbox_xyxy"]), pi, gi)
        for pi, pred in enumerate(predictions) for gi, gt in enumerate(truth)
        if not class_aware or normalize_class(pred["class_name"]) == normalize_class(gt["class_name"])), reverse=True)
    pairs, used_p, used_g = [], set(), set()
    for overlap, pi, gi in possible:
        if overlap >= threshold and pi not in used_p and gi not in used_g:
            pairs.append((pi, gi, overlap)); used_p.add(pi); used_g.add(gi)
    return pairs


def _api_unavailable(source):
    return bool(source.get("ai_status") in ("error", "unavailable") or source.get("ai_error_code") or
        source.get("ai_response_reason") in
        ("incomplete_response", "model_refusal", "invalid_structured_response", "request_cancelled"))


def evaluate(directory, models, *, match_iou=.5):
    """Compare MODEL=(review directory, policy), using fixed human-drawn boxes.

    Localization matching is class-independent, then semantic labels are checked.
    Detection precision/recall instead uses class-aware one-to-one IoU matching.
    Neither metric treats UNKNOWN as a correct class or discards unmatched truth.
    """
    if not isinstance(match_iou, (float, int)) or isinstance(match_iou, bool) or not 0 < match_iou <= 1:
        raise ValueError("match_iou must be in (0,1]")
    directory, value = _read(directory)
    if value.get("purpose") == "training_box_review":
        raise ValueError("Prefilled training boxes are not independent test ground truth; use fresh independently drawn test frames")
    complete = [s for s in value["sources"] if s["complete"]]
    if not complete or not models:
        raise ValueError("At least one explicitly complete frame and one model are required")
    for source in complete:
        _source_pixels(directory, source)
    results, rows = {}, []
    scope = set(value["class_scope"]) if value.get("class_scope") else None
    for model, (review_directory, policy) in models.items():
        if policy not in ("local_only", "ai_corrected", "recorded_live"):
            raise ValueError("Unsupported prediction policy")
        review_directory, review = _read_review(review_directory)
        sources = {s["source_id"]: s for s in review["sources"]}
        counts, overlaps = Counter(), []
        for gt_source in complete:
            pred_source = sources.get(gt_source["source_id"])
            if pred_source is None or any(pred_source.get(k) != gt_source.get(k) for k in IDENTITY_FIELDS):
                raise ValueError("Every model must use the exact annotated source identity and pixels")
            _source_pixels(review_directory, pred_source)
            predictions = _predictions(pred_source, policy)
            if policy == "ai_corrected":
                if _api_unavailable(pred_source):
                    predictions = [dict(p, accepted=False, class_name=None) for p in predictions]
                counts["ai_unlocalized_observations"] += sum(_box(item.get("source_bbox_xyxy")) is None
                    for item in pred_source.get("ai_observed_objects", []))
                counts["ai_unavailable_source_frames"] += _api_unavailable(pred_source)
            accepted, unknown = [], []
            for prediction in sorted(predictions, key=lambda p: p["score"], reverse=True):
                if not prediction["accepted"] or not prediction["class_name"]:
                    unknown.append(prediction); continue
                if scope and normalize_class(prediction["class_name"]) not in scope:
                    counts["out_of_scope_predictions"] += 1; continue
                if not any(normalize_class(p["class_name"]) == normalize_class(prediction["class_name"]) and
                           _iou(p["bbox_xyxy"], prediction["bbox_xyxy"]) >= .95 for p in accepted):
                    accepted.append(prediction)
                else:
                    counts["duplicate_predictions_collapsed"] += 1
            truth = [o for o in gt_source["objects"] if o["visibility"] == "visible" and
                     (not scope or o["class_name"] in scope)]
            ignored = [o for o in gt_source["objects"] if o["visibility"] in ("occluded", "uncertain")]
            negatives = [o for o in gt_source["objects"] if o["visibility"] == "no_object"]
            counts["visible_ground_truth"] += len(truth)
            counts["occluded_regions"] += sum(o["visibility"] == "occluded" for o in ignored)
            counts["uncertain_regions"] += sum(o["visibility"] == "uncertain" for o in ignored)
            counts["out_of_scope_ground_truth"] += sum(o["visibility"] == "visible" and o not in truth for o in gt_source["objects"])
            counts["localized_unknown_predictions"] += len(unknown)
            counts["accepted_predictions_on_no_object_regions"] += sum(any(
                _iou(p["bbox_xyxy"], o["bbox_xyxy"]) >= match_iou for o in negatives) for p in accepted)
            # Uncertain human regions are explicitly counted, never guessed.
            # Clear predictions there remain in an audit count but do not become
            # arbitrary false positives when the human cannot establish truth.
            evaluable = []
            for prediction in accepted:
                ignore_hits = [o for o in ignored if _iou(prediction["bbox_xyxy"], o["bbox_xyxy"]) >= match_iou]
                visible_hit = any(_iou(prediction["bbox_xyxy"], o["bbox_xyxy"]) >= match_iou for o in truth)
                if ignore_hits:
                    for state in ("occluded", "uncertain"):
                        counts["accepted_predictions_on_" + state + "_regions"] += any(o["visibility"] == state for o in ignore_hits)
                if ignore_hits and not visible_hit:
                    counts["predictions_excluded_by_human_uncertainty"] += 1
                else:
                    evaluable.append(prediction)
            geometry = _pairs(evaluable, truth, match_iou)
            semantic_correct = sum(normalize_class(evaluable[pi]["class_name"]) == truth[gi]["class_name"] for pi, gi, _ in geometry)
            class_pairs = _pairs(evaluable, truth, match_iou, class_aware=True)
            counts["geometry_matched"] += len(geometry)
            counts["semantic_correct_on_geometry_matches"] += semantic_correct
            counts["semantic_wrong_on_geometry_matches"] += len(geometry)-semantic_correct
            counts["true_positive"] += len(class_pairs)
            counts["false_positive"] += len(evaluable)-len(class_pairs)
            counts["false_negative"] += len(truth)-len(class_pairs)
            counts["accepted_evaluable_predictions"] += len(evaluable)
            overlaps.extend(overlap for _, _, overlap in geometry)
            matched = {gi: (pi, overlap) for pi, gi, overlap in geometry}
            for gi, gt in enumerate(truth):
                pi, overlap = matched.get(gi, (None, None))
                pred = evaluable[pi] if pi is not None else None
                unknown_hit = any(_iou(p["bbox_xyxy"], gt["bbox_xyxy"]) >= match_iou for p in unknown)
                outcome = "correct" if pred and normalize_class(pred["class_name"]) == gt["class_name"] else "wrong_class" if pred else "unknown" if unknown_hit else "unlocalized_or_missed"
                counts["ground_truth_" + outcome] += 1
                rows.append({"model": model, "source_id": gt_source["source_id"], "frame_id": gt_source["frame_id"],
                    "object_id": gt["object_id"], "human_class": gt["class_name"], "predicted_class": pred["class_name"] if pred else None,
                    "outcome": outcome, "geometry_iou": overlap, "human_bbox_json": json.dumps(gt["bbox_xyxy"])})
        total, geo = counts["visible_ground_truth"], counts["geometry_matched"]
        tp, fp, fn = counts["true_positive"], counts["false_positive"], counts["false_negative"]
        results[model] = {**counts, "policy": policy, "review_directory": str(review_directory),
            "precision": tp/(tp+fp) if tp+fp else None, "recall": tp/(tp+fn) if tp+fn else None,
            "localization_coverage": geo/total if total else None,
            "semantic_accuracy_given_localization": counts["semantic_correct_on_geometry_matches"]/geo if geo else None,
            "correctly_localized_and_classified_rate": counts["ground_truth_correct"]/total if total else None,
            "unknown_or_missed_rate": (total-geo)/total if total else None,
            "mean_geometry_iou": sum(overlaps)/len(overlaps) if overlaps else None}
    output = directory / ("evaluation_" + uuid4().hex[:12]); output.mkdir(exist_ok=False)
    result = {"schema_version": VERSION, "generated_at_utc": _stamp(), "ground_truth_sha256": hashlib.sha256(
        (directory / "independent_ground_truth.json").read_bytes()).hexdigest(), "ground_truth_directory": str(directory),
        "complete_source_ids": [s["source_id"] for s in complete], "incomplete_source_ids": [s["source_id"] for s in value["sources"] if not s["complete"]],
        "class_scope": value["class_scope"], "match_iou": match_iou,
        "matching_rule": "class-independent descending-IoU one-to-one for localization/semantics; class-aware descending-IoU one-to-one for detection",
        "declared_class_aliases": CLASS_ALIASES, "class_aliases_version": CLASS_ALIASES_VERSION,
        "metrics": results, "mAP": None, "image_uploads": 0, "api_calls": 0,
        "limitations": ["A few correlated frames do not establish deployment accuracy or guarantee 90%.",
            "UNKNOWN and missed visible truth remain false negatives; semantic accuracy is conditional on localization and must be read with coverage.",
            "Occluded/uncertain human regions are disclosed exclusions, not confirmed negatives. Accepted predictions there are separately audited.",
            "No-object regions represent explicit human negatives; accepted predictions there remain false positives.",
            "Existing AI predictions are offline source-frame evidence, not proof of recorded live correction."]}
    _write(output / "evaluation.json", result)
    with (output / "objects.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("model", "source_id", "frame_id", "object_id", "human_class", "predicted_class", "outcome", "geometry_iou", "human_bbox_json"))
        writer.writeheader(); writer.writerows(rows)
    lines = ["# 独立人工框评价", "", f"完整人工标注原图：{', '.join(result['complete_source_ids'])}；IoU 阈值：{match_iou}。", "",
        "| 方案 | 可见人工物体 | 定位覆盖率 | 已定位后的语义正确率 | 定位与类别均正确 | Precision | Recall | FP / FN |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    percent = lambda v: f"{v:.1%}" if v is not None else "不可计算"
    for name, item in results.items():
        lines.append(f"| {name} | {item.get('visible_ground_truth',0)} | {percent(item['localization_coverage'])} | {percent(item['semantic_accuracy_given_localization'])} | {percent(item['correctly_localized_and_classified_rate'])} | {percent(item['precision'])} | {percent(item['recall'])} | {item.get('false_positive',0)} / {item.get('false_negative',0)} |")
    lines += ["", "原 47 项候选评价没有改变；本报告使用独立手画框，不继承模型候选框。", "",
        "遮挡／不确定区域的数量、接受坐标及排除数量详见 evaluation.json；这些区域不被假装成可验证真值。", "",
        *["- " + message for message in result["limitations"]]]
    (output / "report.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return {"directory": str(output), **result}


class AnnotationApp:
    """Small Tk UI: draw/edit only human boxes on the unannotated source image."""
    def __init__(self, directory, *, source_id=None):
        import tkinter as tk
        from tkinter import messagebox, ttk
        from PIL import Image, ImageTk
        self.tk, self.messagebox, self.Image, self.ImageTk = tk, messagebox, Image, ImageTk
        self.directory, self.value = _read(directory)
        self.index = 0; self.selection = None; self.drag_start = None; self.draft = None
        if source_id is not None:
            found = [i for i,s in enumerate(self.value["sources"]) if s["source_id"] == source_id]
            if not found:
                raise ValueError("Unknown source ID")
            self.index = found[0]
        self.training_review = self.value.get("purpose") == "training_box_review"
        self.root = tk.Tk(); self.root.title("FocusBuddy · 训练框核对（保留已有人工类别）" if self.value.get("purpose") == "training_box_review" else "FocusBuddy · 独立人工框（无模型提示）")
        self.root.geometry("1200x850+30+30"); self.root.minsize(900, 650)
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.heading = tk.StringVar(); tk.Label(self.root, textvariable=self.heading).pack(pady=7)
        self.quality_message = tk.StringVar()
        tk.Label(self.root, textvariable=self.quality_message, fg="#a54e00", wraplength=1150).pack()
        tk.Label(self.root, text="拖动鼠标画框 → 选择类别与可见性 → 保存。只画真实可辨物品；遮挡/不确定请单独标区域。所有坐标保存为原始像素。").pack()
        body = tk.Frame(self.root); body.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(body, bg="#181c24", width=960, height=650); self.canvas.pack(side="left", fill="both", expand=True)
        self.listbox = tk.Listbox(body, width=32); self.listbox.pack(side="right", fill="y")
        self.listbox.bind("<<ListboxSelect>>", self.select)
        controls = tk.Frame(self.root); controls.pack(fill="x", pady=7)
        self.name = tk.StringVar(value="cell phone"); self.visibility = tk.StringVar(value="visible")
        tk.Label(controls, text="类别").pack(side="left")
        ttk.Combobox(controls, textvariable=self.name, values=CLASSES, width=20).pack(side="left")
        ttk.Combobox(controls, textvariable=self.visibility, values=VISIBILITIES, state="readonly", width=14).pack(side="left", padx=8)
        for title, callback in (("保存新框／修改", self.save), ("新建框", self.new), ("删除选中框", self.delete),
                                ("← 上一张", lambda: self.move(-1)), ("下一张 →", lambda: self.move(1)),
                                ("确认完整并下一张" if self.training_review else "确认本帧已标完整", self.complete)):
            tk.Button(controls, text=title, command=callback).pack(side="left", padx=3)
        tk.Label(self.root, text="visible=可辨且可定位；occluded=被挡而无法可靠定位；uncertain=无法判断；no_object=明确无物品的负例区域。\n选右侧列表可修改；重新拖框后保存。编辑后需重新确认本帧完整。关闭窗口即保存退出，不调用任何 API。").pack(pady=5)
        self.canvas.bind("<ButtonPress-1>", self.press); self.canvas.bind("<B1-Motion>", self.drag); self.canvas.bind("<ButtonRelease-1>", self.release)
        self.canvas.bind("<Configure>", lambda _: self.show())
        self.root.after(100, self.show)

    def source(self):
        self.directory, self.value = _read(self.directory)
        return self.value["sources"][self.index]

    def show(self):
        source = self.source(); pixels = _source_pixels(self.directory, source)
        self.scale = min(max(1, self.canvas.winfo_width()-10)/pixels.shape[1], max(1, self.canvas.winfo_height()-10)/pixels.shape[0])
        self.display_size = (round(pixels.shape[1]*self.scale), round(pixels.shape[0]*self.scale))
        self.source_size = (pixels.shape[1], pixels.shape[0])
        image = self.Image.fromarray(pixels[:, :, ::-1]).resize(self.display_size, self.Image.Resampling.LANCZOS)
        self.photo = self.ImageTk.PhotoImage(image); self.canvas.delete("all"); self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.listbox.delete(0, "end")
        for item in source["objects"]:
            pending_note = ("原来判错/类别待确认 · " if self.training_review and
                item.get("pending_reason") == "wrong_category_without_actual_label_pending_review" else "")
            valid_box = _box(item.get("bbox_xyxy"), self.source_size)
            if valid_box is None:
                identifier = item["object_id"].removeprefix("pending_")
                self.listbox.insert("end", pending_note+f"{identifier} · {item.get('class_name') or item.get('suggested_class_name') or '—'} | 未定位/需画框")
                continue
            box = [v*self.display_size[index%2]/self.source_size[index%2]
                   for index, v in enumerate(valid_box)]
            color = "#55e89b" if item["visibility"] == "visible" else "#ffb653"
            identifier = item["object_id"].removeprefix("pending_")
            self.canvas.create_rectangle(*box, outline=color, width=2, tags=("object-box", "object:"+item["object_id"]))
            title = item["class_name"] or item["visibility"]
            if self.training_review:
                title = f"{identifier}: {title}"
            self.canvas.create_text(box[0]+3, box[1]+3, text=title, anchor="nw", fill=color)
            self.listbox.insert("end", pending_note+f"{identifier} · {item['class_name'] or '—'} | {item['visibility']}")
        count = sum(s.get("complete") is True for s in self.value["sources"])
        self.heading.set(f"原图 {source['source_id']} · frame {source['frame_id']} · {self.index+1}/{len(self.value['sources'])} · 人工框 {len(source['objects'])} · {'已确认完整' if source['complete'] else '尚未确认完整'} · 完整确认 {count}/{len(self.value['sources'])}")
        if self.training_review:
            if __package__:
                from .verification_box_audit import audit_box_review
            else:
                from verification_box_audit import audit_box_review
            current = next(s for s in audit_box_review(self.directory)["sources"] if s["source_id"] == source["source_id"])
            pairs = [" / ".join(i["object_ids"]).replace("pending_", "") for i in current["issues"] if i["code"] == "POSSIBLE_DUPLICATE_OBJECT"]
            warning = "疑似重复框："+"；".join(pairs)+"。同一物体只保留一个框；重叠不一定表示同一物体，请看原图判断。" if pairs else "本帧没有触发重复框检查。修改均自动保存；完成后仍需点击整帧确认。"
            counts = Counter(issue["code"] for issue in current["issues"])
            warning += (f" 待判断/不确定区域 {counts['UNRESOLVED_REGION']}，无效/未定位框 {counts['INVALID_BOX']}。"
                        "类别正确≠框已确认；保留不确定区域的帧不会进入训练。真实看不清请保留不确定，不要猜位置。")
            self.quality_message.set(warning)
        self.draft = None

    def _point(self, event):
        return (min(self.display_size[0], max(0, event.x)), min(self.display_size[1], max(0, event.y)))

    def press(self, event):
        self.drag_start = self._point(event)

    def drag(self, event):
        if self.drag_start is not None:
            self.canvas.delete("draft"); self.canvas.create_rectangle(*self.drag_start, *self._point(event), outline="white", width=2, tags="draft")

    def release(self, event):
        if self.drag_start is None: return
        x1, y1 = self.drag_start; x2, y2 = self._point(event); self.drag_start = None
        self.draft = display_box_to_source((x1,y1), (x2,y2), self.source_size, self.display_size)

    def select(self, _=None):
        if not self.listbox.curselection(): return
        item = self.source()["objects"][self.listbox.curselection()[0]]
        self.selection = item["object_id"]; self.name.set(item["class_name"] or ""); self.visibility.set(item["visibility"])
        box = _box(item.get("bbox_xyxy"), self.source_size)
        self.draft = box[:] if box is not None else None
        self.canvas.itemconfigure("object-box", width=2)
        self.canvas.itemconfigure("object:"+self.selection, outline="#ff7b00", width=5)

    def new(self):
        self.selection = None; self.listbox.selection_clear(0, "end"); self.draft = None

    def save(self):
        try:
            if self.draft is None: raise ValueError("请先在原图拖动鼠标画框，或从列表选择已有框")
            save_object(self.directory, self.source()["source_id"], self.draft, self.name.get(),
                visibility=self.visibility.get(), object_id=self.selection, reviewer="human_independent_gui")
            self.selection = None; self.show()
        except Exception as error: self.messagebox.showerror("未保存", str(error), parent=self.root)

    def delete(self):
        if self.selection:
            delete_object(self.directory, self.source()["source_id"], self.selection); self.selection = None; self.show()

    def move(self, step):
        self.index = min(len(self.value["sources"])-1, max(0, self.index+step)); self.selection = None; self.show()

    def complete(self):
        if self.messagebox.askyesno("完整性确认", "是否已标出此帧所有范围内可辨认物品，并标出无法判断/遮挡区域？未保存的新框不会自动保存。", parent=self.root):
            mark_complete(self.directory, self.source()["source_id"], confirmed=True, reviewer="human_independent_gui")
            self.selection = None
            if self.training_review:
                self.index = min(self.index+1, len(self.value["sources"])-1)
            self.show()

    def run(self):
        self.root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create"); create.add_argument("reference_review", type=Path)
    create.add_argument("--source-id", action="append", dest="source_ids"); create.add_argument("--output-parent", type=Path)
    create.add_argument("--class", action="append", dest="classes", help="Optional fixed class scope, repeated; default all visible classes")
    gui = commands.add_parser("gui"); gui.add_argument("directory", type=Path)
    gui.add_argument("--source-id", help="Start at an existing frame without changing saved annotations")
    score = commands.add_parser("evaluate"); score.add_argument("directory", type=Path)
    score.add_argument("--model", action="append", required=True, help="LABEL=POLICY=REVIEW_DIRECTORY; policy local_only or ai_corrected")
    score.add_argument("--match-iou", type=float, default=.5)
    args = parser.parse_args(argv)
    if args.command == "gui":
        AnnotationApp(args.directory, source_id=args.source_id).run(); return
    if args.command == "create":
        result = create_dataset(args.reference_review, source_ids=args.source_ids, output_parent=args.output_parent, classes=args.classes)
    else:
        models = {}
        for item in args.model:
            parts = item.split("=", 2)
            if len(parts) != 3 or not parts[0].strip() or parts[0] in models:
                parser.error("Use distinct LABEL=POLICY=REVIEW_DIRECTORY arguments")
            models[parts[0]] = (parts[2], parts[1])
        result = evaluate(args.directory, models, match_iou=args.match_iou)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
