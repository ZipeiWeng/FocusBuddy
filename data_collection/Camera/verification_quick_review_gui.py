"""Local Chinese candidate questions followed by explicit whole-frame review.

This interface never opens a camera, calls an API, loads a model, invents an
answer, or scores an incomplete review. Existing backend APIs save every choice.
Candidate prompts help locate objects; they are not independent box ground truth.
"""
from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import re


KEY_VERDICTS = {"y": "correct", "1": "correct", "n": "wrong", "2": "wrong",
                "u": "uncertain", "3": "uncertain", "0": "no_object", "kp_0": "no_object",
                "kp_1": "correct", "kp_2": "wrong", "kp_3": "uncertain"}
SHORTCUT_KEYS = frozenset(KEY_VERDICTS) | {"left", "right"}
TEXT_WIDGET_CLASSES = frozenset({"Entry", "TEntry", "Text", "TCombobox", "Spinbox", "TSpinbox"})
REVIEWER = "human_quick_review_gui"


def _backend():
    name = ".verification_quick_review" if __package__ else "verification_quick_review"
    return importlib.import_module(name, package=__package__ or None)


def editing_widget(widget):
    """Typing in any text-like widget must never answer, navigate or quit."""
    if widget is None:
        return False
    try:
        return widget.winfo_class() in TEXT_WIDGET_CLASSES
    except Exception:
        # A destroyed/unknown focus owner is not safe to use as a shortcut.
        return True


class ReleaseShortcutGate:
    """Consume only a settled release; immediate autorepeat presses cancel it.

    The GUI settles releases after 35 ms. X11-style release/press autorepeat
    pairs cannot answer multiple questions, and Windows repeated KeyPress
    events remain held until the actual release. No key choice is automatic.
    """
    def __init__(self):
        self.held = {}
        self.pending = {}
        self.serial = 0

    def press(self, key, *, editing=False):
        if key not in SHORTCUT_KEYS:
            return
        self.pending.pop(key, None)
        self.held[key] = self.held.get(key, False) or editing

    def release(self, key, *, editing=False):
        if key not in self.held:
            return None
        if editing or self.held[key]:
            self.held.pop(key, None)
            self.pending.pop(key, None)
            return None
        self.serial += 1
        self.pending[key] = self.serial
        return self.serial

    def consume(self, key, token):
        if token is None or self.pending.get(key) != token or key not in self.held:
            return False
        self.pending.pop(key, None)
        self.held.pop(key, None)
        return True

    def clear(self):
        self.held.clear()
        self.pending.clear()


def review_targets(manifest):
    """Each frame has a mandatory whole-frame page, even with zero candidates."""
    grouped = {source["source_id"]: [] for source in manifest["sources"]}
    for candidate in manifest["candidates"]:
        grouped[candidate["source_id"]].append(candidate)
    targets = []
    for source in manifest["sources"]:
        identifier = source["source_id"]
        targets.extend({"kind": "candidate", "source_id": identifier,
                        "candidate_id": item["candidate_id"]} for item in grouped[identifier])
        targets.append({"kind": "frame", "source_id": identifier})
    return targets


def next_review_target(targets, state, start=0):
    if not targets:
        return None
    for offset in range(len(targets)):
        index = (start + offset) % len(targets)
        target = targets[index]
        if target["kind"] == "candidate":
            if target["candidate_id"] not in state.get("answers", {}):
                return index
        elif not state.get("frames", {}).get(target["source_id"], {}).get("complete"):
            return index
    return None


def progress_summary(manifest, state):
    candidates = {item["candidate_id"] for item in manifest["candidates"]}
    sources = {item["source_id"] for item in manifest["sources"]}
    answered = candidates.intersection(state.get("answers", {}))
    complete = {key for key in sources if state.get("frames", {}).get(key, {}).get("complete")}
    return {"candidate_count": len(candidates), "answered_count": len(answered),
            "remaining_count": len(candidates - answered), "frame_count": len(sources),
            "completed_frame_count": len(complete),
            "complete": bool(sources) and len(answered) == len(candidates) and len(complete) == len(sources)}


def parse_class_names(text, normalizer):
    """Accept Chinese/English comma-separated names, without fabricating labels."""
    output = []
    for word in re.split(r"[,，、;；\n\r]+", text):
        if not word.strip():
            continue
        name = normalizer(word.strip())
        if name and name not in output:
            output.append(name)
    return output


class ReviewSession:
    """Testable navigation/save controller; GUI construction is optional."""
    def __init__(self, directory, backend=None):
        self.backend = backend or _backend()
        self.directory, self.manifest, self.state = self.backend.load_review(directory)
        self.sources = {item["source_id"]: item for item in self.manifest["sources"]}
        self.candidates = {item["candidate_id"]: item for item in self.manifest["candidates"]}
        self.targets = review_targets(self.manifest)
        if not self.targets:
            raise ValueError("没有可审核的原图")
        self.index = next_review_target(self.targets, self.state) or 0

    @property
    def target(self):
        return self.targets[self.index]

    def refresh(self):
        _, _, self.state = self.backend.load_review(self.directory)

    def move(self, delta):
        self.index = max(0, min(len(self.targets) - 1, self.index + delta))

    def resume(self):
        self.refresh()
        following = next_review_target(self.targets, self.state, self.index + 1)
        if following is not None:
            self.index = following

    def answer(self, verdict, corrected_text=""):
        target = self.target
        if target["kind"] != "candidate":
            return False
        category = (self.backend.normalize_review_class(corrected_text.strip())
                    if verdict in ("correct", "wrong") and corrected_text.strip() else None)
        wording = {"equivalent_class": category} if verdict == "correct" and category else {}
        self.backend.record_answer(self.directory, target["candidate_id"], verdict,
                                   corrected_class=category if verdict == "wrong" else None, reviewer=REVIEWER, **wording)
        self.refresh()
        source_id = target["source_id"]
        remaining = [i for i, item in enumerate(self.targets) if item["source_id"] == source_id and
                     item["kind"] == "candidate" and item["candidate_id"] not in self.state["answers"]]
        self.index = next((i for i in remaining if i > self.index), remaining[0] if remaining else
                          next(i for i, item in enumerate(self.targets)
                               if item["source_id"] == source_id and item["kind"] == "frame"))
        return True

    def frame_summary(self):
        return self.backend.frame_summary(self.directory, self.target["source_id"])

    def save_frame(self, missing_text, uncertain_text, *, complete):
        source_id = self.target["source_id"]
        summary = self.backend.frame_summary(self.directory, source_id)
        if complete and summary["unanswered_candidate_ids"]:
            raise ValueError("本帧还有未回答的候选，请先回答或选择“看不清”")
        self.backend.save_frame_review(self.directory, source_id,
            missing_classes=parse_class_names(missing_text, self.backend.normalize_review_class),
            uncertain_classes=parse_class_names(uncertain_text, self.backend.normalize_review_class),
            confirmed_complete=complete, reviewer=REVIEWER)
        self.refresh()
        if complete:
            source_ids = list(self.sources)
            start = source_ids.index(source_id)
            for offset in range(1, len(source_ids) + 1):
                next_id = source_ids[(start + offset) % len(source_ids)]
                if not self.state.get("frames", {}).get(next_id, {}).get("complete"):
                    self.index = next(i for i, item in enumerate(self.targets) if item["source_id"] == next_id)
                    break

    def evaluate(self):
        self.refresh()
        if not progress_summary(self.manifest, self.state)["complete"]:
            raise ValueError("请先回答全部候选，并明确确认每一张整图已补齐类别")
        return self.backend.evaluate_review(self.directory)


class ReviewApp:
    def __init__(self, directory):
        import tkinter as tk
        from tkinter import messagebox
        from PIL import Image, ImageDraw, ImageTk
        self.tk, self.messagebox = tk, messagebox
        self.Image, self.ImageDraw, self.ImageTk = Image, ImageDraw, ImageTk
        self.session = ReviewSession(directory)
        self.backend = self.session.backend
        self.photos, self.pixels = [], {}
        self._busy = False
        self._closing = False
        self._gate = ReleaseShortcutGate()
        self._release_jobs = set()
        self._resize_job = None
        self._frame_loaded_entries = None
        self.root = tk.Tk()
        self.root.title("FocusBuddy · 轻量核对（每次选择立即保存）")
        self.bg, self.fg = "#17202a", "#f1f5f9"
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width, height = min(1220, max(640, sw - 40)), min(870, max(520, sh - 80))
        self.root.geometry(f"{width}x{height}+10+10")
        self.root.minsize(min(720, width), min(560, height))
        self.root.configure(bg=self.bg)
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.title, self.question, self.status = tk.StringVar(), tk.StringVar(), tk.StringVar()
        tk.Label(self.root, textvariable=self.title, bg=self.bg, fg="#b9d4e8").grid(row=0, column=0, pady=(7, 1))
        tk.Label(self.root, textvariable=self.question, bg=self.bg, fg=self.fg,
                 font=("Microsoft YaHei UI", 17, "bold"), wraplength=width - 40).grid(row=1, column=0, pady=(0, 5))
        self.views = tk.Frame(self.root, bg=self.bg)
        self.views.grid(row=2, column=0, sticky="nsew", padx=10)
        self.views.columnconfigure(0, weight=1, uniform="pictures")
        self.views.columnconfigure(1, weight=1, uniform="pictures")
        self.views.rowconfigure(1, weight=1)
        self.context_caption = tk.Label(self.views, text="完整原图：结合上下文判断", bg=self.bg, fg=self.fg)
        self.crop_caption = tk.Label(self.views, text="当前白框放大（不是新照片）", bg=self.bg, fg=self.fg)
        self.context_caption.grid(row=0, column=0)
        self.crop_caption.grid(row=0, column=1)
        self.context_label = tk.Label(self.views, bg="#0b1119")
        self.crop_label = tk.Label(self.views, bg="#0b1119")
        self.context_label.grid(row=1, column=0, sticky="nsew", padx=(0, 4))
        self.crop_label.grid(row=1, column=1, sticky="nsew", padx=(4, 0))

        self.candidate_controls = tk.Frame(self.root, bg=self.bg)
        self.candidate_controls.grid(row=3, column=0, sticky="ew", padx=10, pady=5)
        self.candidate_controls.columnconfigure(1, weight=1)
        tk.Label(self.candidate_controls, text="实际类别（选填，可统一同义名称）", bg=self.bg,
                 fg=self.fg).grid(row=0, column=0, sticky="w")
        self.correction = tk.Entry(self.candidate_controls)
        self.correction.grid(row=0, column=1, sticky="ew", padx=5, pady=(0, 5))
        buttons = tk.Frame(self.candidate_controls, bg=self.bg)
        buttons.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.answer_buttons = {}
        choices = (("correct", "✓ 正确\nY / 1", "#bce7ca"), ("wrong", "✗ 错误\nN / 2", "#f2c2b9"),
                   ("uncertain", "看不清\nU / 3", "#ead8a3"), ("no_object", "框里没物品\n0", "#c4d3e8"))
        for col, (value, title, color) in enumerate(choices):
            buttons.columnconfigure(col, weight=1)
            button = tk.Button(buttons, text=title, command=lambda v=value: self.choose(v),
                bg=color, font=("Microsoft YaHei UI", 12, "bold"), height=2, takefocus=False)
            button.grid(row=0, column=col, sticky="ew", padx=3)
            self.answer_buttons[value] = button

        self.frame_controls = tk.Frame(self.root, bg=self.bg)
        self.frame_controls.columnconfigure(1, weight=1)
        self.confirmed_text, self.uncertain_text, self.frame_warning = tk.StringVar(), tk.StringVar(), tk.StringVar()
        tk.Label(self.frame_controls, textvariable=self.confirmed_text, bg=self.bg, fg="#9de0ae",
                 anchor="w", wraplength=width - 40).grid(row=0, column=0, columnspan=2, sticky="ew")
        tk.Label(self.frame_controls, textvariable=self.uncertain_text, bg=self.bg, fg="#ecd59a",
                 anchor="w", wraplength=width - 40).grid(row=1, column=0, columnspan=2, sticky="ew")
        tk.Label(self.frame_controls, text="补漏类别（中英文逗号分隔）：", bg=self.bg,
                 fg=self.fg).grid(row=2, column=0, sticky="w")
        self.missing = tk.Entry(self.frame_controls)
        self.missing.grid(row=2, column=1, sticky="ew", padx=4, pady=3)
        tk.Label(self.frame_controls, text="另有看不清的类别（选填）：", bg=self.bg,
                 fg=self.fg).grid(row=3, column=0, sticky="w")
        self.extra_uncertain = tk.Entry(self.frame_controls)
        self.extra_uncertain.grid(row=3, column=1, sticky="ew", padx=4, pady=3)
        tk.Label(self.frame_controls, textvariable=self.frame_warning, bg=self.bg, fg="#f2d2bd",
                 anchor="w", wraplength=width - 40).grid(row=4, column=0, columnspan=2, sticky="ew")
        actions = tk.Frame(self.frame_controls, bg=self.bg)
        actions.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        actions.columnconfigure(1, weight=1)
        tk.Button(actions, text="保存补充，暂不完成", command=lambda: self.save_frame(False),
                  takefocus=False).grid(row=0, column=0, sticky="w", padx=3)
        self.complete_button = tk.Button(actions, text="已检查整帧，类别已补齐 → 下一帧",
            command=lambda: self.save_frame(True), bg="#bce7ca", font=("Microsoft YaHei UI", 11, "bold"),
            takefocus=False)
        self.complete_button.grid(row=0, column=1, sticky="ew", padx=3)

        nav = tk.Frame(self.root, bg=self.bg)
        nav.grid(row=4, column=0, sticky="ew", padx=10, pady=(3, 2))
        for col, (label, command) in enumerate((("← 上一个 / 修改", lambda: self.move(-1)),
                ("下一个 →", lambda: self.move(1)), ("下一未审核 / 继续", self.resume))):
            tk.Button(nav, text=label, command=command, takefocus=False).grid(row=0, column=col, padx=3)
        nav.columnconfigure(3, weight=1)
        self.evaluate_button = tk.Button(nav, text="生成对比结果", command=self.evaluate,
            state="disabled", takefocus=False)
        self.evaluate_button.grid(row=0, column=3, sticky="e", padx=3)
        tk.Button(nav, text="保存并退出", command=self.close, takefocus=False).grid(row=0, column=4, padx=3)
        tk.Label(self.root, textvariable=self.status, bg=self.bg, fg="#d1e2ee", wraplength=width - 30,
                 justify="left").grid(row=5, column=0, sticky="ew", padx=10, pady=(2, 7))
        self.root.bind("<KeyPress>", self.key_press)
        self.root.bind("<KeyRelease>", self.key_release)
        self.views.bind("<Configure>", self._schedule_redraw)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(60, self.show)

    def _class_text(self, names):
        return "、".join(self.backend.label_zh(name) or name for name in names) or "暂无"

    def _set_entry(self, widget, text):
        widget.delete(0, "end")
        widget.insert(0, text)

    def _image(self, source):
        key = source["source_id"]
        if key not in self.pixels:
            if __package__:
                from .verification_scene_review import _source_pixels
            else:
                from verification_scene_review import _source_pixels
            bgr = _source_pixels(self.session.directory, source)
            self.pixels[key] = self.Image.fromarray(bgr[:, :, ::-1].copy())
        return self.pixels[key].copy()

    def _schedule_redraw(self, event=None):
        if self._closing:
            return
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(80, self._redraw)

    def _redraw(self):
        self._resize_job = None
        if self._closing:
            return
        try:
            self.draw_images()
        except Exception as error:
            self.status.set("原图校验或显示失败，未保存任何答案：" + str(error))

    def draw_images(self):
        target = self.session.target
        source = self.session.sources[target["source_id"]]
        image = self._image(source)
        context, crop = image.copy(), image.copy()
        boxed = False
        if target["kind"] == "candidate":
            box = self.session.candidates[target["candidate_id"]].get("bbox_xyxy")
            if box is not None:
                x1, y1, x2, y2 = box
                margin = max(8, round(.18 * max(x2 - x1, y2 - y1)))
                bounds = (max(0, int(x1 - margin)), max(0, int(y1 - margin)),
                          min(image.width, int(x2 + margin + 1)), min(image.height, int(y2 + margin + 1)))
                self.ImageDraw.Draw(context).rectangle((x1, y1, min(image.width - 1, x2),
                                                        min(image.height - 1, y2)), outline="white", width=3)
                crop = image.crop(bounds)
                self.ImageDraw.Draw(crop).rectangle((x1 - bounds[0], y1 - bounds[1],
                    min(crop.width - 1, x2 - bounds[0]), min(crop.height - 1, y2 - bounds[1])), outline="white", width=3)
                boxed = True
            self.context_label.grid_configure(columnspan=1)
            self.context_caption.grid_configure(columnspan=1)
            self.crop_caption.configure(text="当前白框放大" if boxed else "此候选没有定位框，请结合整图判断")
            self.crop_caption.grid()
            self.crop_label.grid()
            pairs = ((context, self.context_label), (crop, self.crop_label))
        else:
            self.crop_caption.grid_remove()
            self.crop_label.grid_remove()
            self.context_caption.grid_configure(columnspan=2)
            self.context_label.grid_configure(columnspan=2)
            pairs = ((context, self.context_label),)
        self.photos = []
        for pixels, widget in pairs:
            available = (max(80, widget.winfo_width() - 12), max(80, widget.winfo_height() - 8))
            factor = min(available[0] / pixels.width, available[1] / pixels.height)
            shown = pixels.resize((max(1, round(pixels.width * factor)), max(1, round(pixels.height * factor))),
                                  self.Image.Resampling.LANCZOS)
            photo = self.ImageTk.PhotoImage(shown)
            widget.configure(image=photo)
            self.photos.append(photo)

    def show(self):
        self.session.refresh()
        target = self.session.target
        source_id = target["source_id"]
        counts = progress_summary(self.session.manifest, self.session.state)
        self.evaluate_button.configure(state="normal" if counts["complete"] else "disabled")
        frame_number = list(self.session.sources).index(source_id) + 1
        self.title.set(f"第 {frame_number}/{counts['frame_count']} 张原图  ·  候选已答 {counts['answered_count']}/{counts['candidate_count']}"
                       f"  ·  整帧已确认 {counts['completed_frame_count']}/{counts['frame_count']}")
        if target["kind"] == "candidate":
            self.frame_controls.grid_remove()
            self.candidate_controls.grid()
            candidate = self.session.candidates[target["candidate_id"]]
            proposed = ((candidate.get("proposed_label_zh") or self.backend.label_zh(candidate["proposed_class_name"]))
                        if candidate.get("proposed_class_name") else None)
            self.question.set(f"这是【{proposed}】吗？" if proposed else "这个目标是什么？可填写类别，或选择“看不清”")
            self.answer_buttons["correct"].configure(state="normal" if candidate.get("proposed_class_name") else "disabled")
            answer = self.session.state.get("answers", {}).get(target["candidate_id"])
            self._set_entry(self.correction, (answer.get("corrected_class") or answer.get("accepted_equivalent_class") or "") if answer else "")
            previous = {"correct": "正确", "wrong": "错误", "uncertain": "看不清", "no_object": "框里没物品"}
            self.status.set(("已保存：" + previous.get(answer.get("verdict"), "") + "，可以修改。" if answer else "尚未回答；每次选择立即保存。") +
                            " 白框物品的描述意思相同即可选正确，也可填统一名称。输入时快捷键暂停。")
        else:
            self.candidate_controls.grid_remove()
            self.frame_controls.grid(row=3, column=0, sticky="ew", padx=10, pady=5)
            self.question.set("再看一遍整张图：还有漏掉的物品类别吗？")
            summary = self.session.frame_summary()
            self.confirmed_text.set("已确认类别：" + self._class_text(summary["confirmed_classes"]))
            uncertainty = self._class_text(summary["uncertain_classes"])
            if summary.get("unknown_class_uncertainty"):
                uncertainty += "；另有无法命名的目标"
            self.uncertain_text.set("看不清 / 不确定（不算错误）：" + uncertainty)
            saved = self.session.state.get("frames", {}).get(source_id, {})
            self._set_entry(self.missing, "，".join(summary.get("missing_classes", [])))
            self._set_entry(self.extra_uncertain, "，".join(saved.get("uncertain_classes", [])))
            self._frame_loaded_entries = (source_id, self.missing.get(), self.extra_uncertain.get())
            unanswered = summary["unanswered_candidate_ids"]
            unresolved = summary.get("unresolved_wrong_candidate_ids", [])
            warning = (f"还有 {len(unanswered)} 个候选未回答，暂不能确认整帧。" if unanswered else
                       f"有 {len(unresolved)} 个错误候选未填写真类别，请在上面的补漏栏补齐实际类别。" if unresolved else
                       "没有更多物品可留空；整帧无物品时保持类别为空，再明确确认。")
            self.frame_warning.set(warning)
            self.complete_button.configure(state="disabled" if unanswered else "normal")
            self.status.set("候选全答完 ≠ 整帧没有遗漏。请补齐实际类别，再点击绿色确认按钮；不会自动评分。")
        if counts["complete"]:
            self.status.set("全部原图已明确确认，答案已保存。可点击“生成对比结果”，也可返回修改；未自动评分。")
        self.root.after_idle(self._redraw)

    def choose(self, verdict):
        if self._busy or self.session.target["kind"] != "candidate":
            return
        candidate = self.session.candidates[self.session.target["candidate_id"]]
        if verdict == "correct" and not candidate.get("proposed_class_name"):
            self.status.set("此目标没有建议类别，请填写真实类别并选“错误”，或选择“看不清”。")
            return
        self._busy = True
        self._gate.clear()
        try:
            self.session.answer(verdict, self.correction.get())
            self.show()
            self.root.focus_set()
        except Exception as error:
            self.messagebox.showerror("未保存", "答案未保存，请重试。\n" + str(error), parent=self.root)
        finally:
            self._busy = False

    def save_frame(self, complete):
        if self._busy:
            return
        self._busy = True
        try:
            self.session.save_frame(self.missing.get(), self.extra_uncertain.get(), complete=complete)
            self.show()
            self.root.focus_set()
        except Exception as error:
            self.messagebox.showerror("未保存", "整帧核对未保存。\n" + str(error), parent=self.root)
        finally:
            self._busy = False

    def move(self, delta):
        if not self._busy and self._persist_frame_draft():
            self._gate.clear()
            self.session.move(delta)
            self.show()
            self.root.focus_set()

    def resume(self):
        if not self._busy and self._persist_frame_draft():
            self._gate.clear()
            self.session.resume()
            self.show()
            self.root.focus_set()

    def _persist_frame_draft(self):
        if self.session.target["kind"] != "frame":
            return True
        current = (self.session.target["source_id"], self.missing.get(), self.extra_uncertain.get())
        if current == self._frame_loaded_entries:
            return True
        try:
            self.session.save_frame(current[1], current[2], complete=False)
            self._frame_loaded_entries = current
            return True
        except Exception as error:
            self.messagebox.showerror("补充内容未保存", str(error), parent=self.root)
            return False

    def evaluate(self):
        if self._busy or not self._persist_frame_draft():
            return
        self._busy = True
        try:
            result = self.session.evaluate()
            self.show()
            location = (result.get("report_path") or result.get("report") or result.get("directory") or
                        result.get("output_directory") or result.get("output") or str(result))
            self.status.set("已生成对比结果：" + str(location) + "（当前人工核对结果，旧报告保持不变）")
        except Exception as error:
            self.messagebox.showerror("未生成对比", str(error), parent=self.root)
        finally:
            self._busy = False

    def key_press(self, event):
        key = event.keysym.casefold()
        modified = bool(getattr(event, "state", 0) & 0xC)
        self._gate.press(key, editing=modified or editing_widget(self.root.focus_get()))

    def key_release(self, event):
        key = event.keysym.casefold()
        token = self._gate.release(key, editing=editing_widget(self.root.focus_get()))
        if token is None:
            return
        job = None
        def settled():
            self._release_jobs.discard(job)
            if self._closing or not self._gate.consume(key, token) or editing_widget(self.root.focus_get()):
                return
            if key in KEY_VERDICTS:
                self.choose(KEY_VERDICTS[key])
            elif key == "left":
                self.move(-1)
            elif key == "right":
                self.move(1)
        job = self.root.after(35, settled)
        self._release_jobs.add(job)

    def close(self):
        if self._closing or self._busy or not self._persist_frame_draft():
            return
        self._closing = True
        self._gate.clear()
        for job in self._release_jobs:
            self.root.after_cancel(job)
        if self._resize_job is not None:
            self.root.after_cancel(self._resize_job)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="已经准备好的轻量核对目录（不接受摄像头 URL）")
    args = parser.parse_args(argv)
    ReviewApp(args.review).run()


if __name__ == "__main__":
    main()
