"""Fast local, class-blind human review of existing scene-union candidates.

No API, camera, model predictions on screen, or automatic labels. Each button
or key choice saves one explicit human label through the existing review API.
Reviewing every union candidate does not certify complete scene ground truth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

if __package__:
    from .verification_scene_review import _read_review, _source_pixels, apply_labels, normalize_class, score_review
else:
    from verification_scene_review import _read_review, _source_pixels, apply_labels, normalize_class, score_review


CHOICES = (
    ("1", "手机", "cell phone"), ("2", "相机", "camera"), ("3", "水瓶", "bottle"),
    ("4", "笔记本电脑", "laptop"), ("5", "显示器", "monitor"), ("6", "电视", "tv"),
    ("7", "键盘", "keyboard"), ("8", "碗", "bowl"), ("9", "杯子", "cup"),
    ("0", "没有物体", "no_object"), ("p", "人物", "person"), ("c", "椅子", "chair"),
    ("d", "桌子", "desk"), ("l", "台灯", "lamp"), ("w", "墙上日历", "wall calendar"),
    ("u", "看不清／不确定", "uncertain"), (None, "窗帘", "curtain"), (None, "手", "hand"),
    (None, "纸张", "paper"), (None, "电线", "wire"), (None, "鼠标", "mouse"),
    (None, "塑料袋", "plastic bag"), (None, "遥控器", "remote control"),
)
KEY_LABELS = {key: label for key, _, label in CHOICES if key}


def progress_summary(candidates, labels):
    """Count explicit choices only; uncertain is reviewed, never guessed."""
    identifiers = {candidate["candidate_id"] for candidate in candidates}
    reviewed = identifiers.intersection(labels)
    return {"total": len(identifiers), "reviewed": len(reviewed), "remaining": len(identifiers - reviewed),
            "complete": bool(identifiers) and len(reviewed) == len(identifiers)}


def next_unreviewed(candidates, labels, start=0):
    """Resume in manifest order, wrapping without copying labels to peers."""
    if not candidates:
        return None
    for offset in range(len(candidates)):
        index = (start + offset) % len(candidates)
        if candidates[index]["candidate_id"] not in labels:
            return index
    return None


class ReviewApp:
    def __init__(self, directory):
        import tkinter as tk
        from tkinter import messagebox, simpledialog
        from PIL import Image, ImageDraw, ImageTk
        self.tk, self.messagebox, self.simpledialog = tk, messagebox, simpledialog
        self.Image, self.ImageDraw, self.ImageTk = Image, ImageDraw, ImageTk
        self.directory, self.review = _read_review(directory)
        self.candidates = self.review["candidates"]
        if not self.candidates:
            raise ValueError("Review has no candidates")
        self.sources = {source["source_id"]: source for source in self.review["sources"]}
        self.pixels, self.photos = {}, []
        self.labels = self._labels()
        self.index = next_unreviewed(self.candidates, self.labels) or 0
        self._busy = False
        self._scored = False
        self.root = tk.Tk()
        self.root.title("FocusBuddy · 人工标注（原图盲审）")
        width = min(1320, self.root.winfo_screenwidth() - 60)
        height = min(960, self.root.winfo_screenheight() - 90)
        self.root.geometry(f"{width}x{height}+20+20")
        self.root.minsize(900, 650)
        self.root.configure(bg="#191d24")
        self.root.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.title = tk.StringVar()
        self.status = tk.StringVar()
        self.note = tk.StringVar()
        tk.Label(self.root, textvariable=self.title, font=("Microsoft YaHei UI", 17, "bold"),
                 bg="#191d24", fg="white").pack(pady=(10, 3))
        tk.Label(self.root, text="只判断白框里的实际物体；数字／字母快捷键或点击按钮。看不清请选择 U，不要猜。",
                 bg="#191d24", fg="#e2e8f0").pack()
        views = tk.Frame(self.root, bg="#191d24")
        views.pack(fill="both", expand=True, padx=12, pady=8)
        views.columnconfigure(0, weight=1); views.columnconfigure(1, weight=1); views.rowconfigure(1, weight=1)
        tk.Label(views, text="完整原图（白框为当前目标）", bg="#191d24", fg="white").grid(row=0, column=0)
        tk.Label(views, text="目标放大（保留少量上下文）", bg="#191d24", fg="white").grid(row=0, column=1)
        self.context_label = tk.Label(views, bg="#101318")
        self.crop_label = tk.Label(views, bg="#101318")
        self.context_label.grid(row=1, column=0, sticky="nsew", padx=(0, 5))
        self.crop_label.grid(row=1, column=1, sticky="nsew", padx=(5, 0))
        buttons = tk.Frame(self.root, bg="#191d24")
        buttons.pack(fill="x", padx=12)
        for index, (key, title, label) in enumerate(CHOICES):
            text = (key.upper() + "  " if key else "") + title
            button = tk.Button(buttons, text=text, command=lambda value=label: self.choose(value),
                               height=1, padx=2, pady=5, takefocus=False)
            button.grid(row=index // 6, column=index % 6, sticky="ew", padx=3, pady=3)
        tk.Button(buttons, text="O  其他名称…", command=self.custom, padx=2, pady=5,
                  takefocus=False).grid(row=3, column=5, sticky="ew", padx=3, pady=3)
        for column in range(6):
            buttons.columnconfigure(column, weight=1)
        navigation = tk.Frame(self.root, bg="#191d24")
        navigation.pack(fill="x", padx=15, pady=7)
        tk.Button(navigation, text="← 上一个／修改", command=lambda: self.move(-1), takefocus=False).pack(side="left")
        tk.Button(navigation, text="下一个 →", command=lambda: self.move(1), takefocus=False).pack(side="left", padx=6)
        tk.Button(navigation, text="转到未标注", command=self.resume, takefocus=False).pack(side="left")
        tk.Button(navigation, text="保存并退出", command=self.close, takefocus=False).pack(side="right")
        tk.Label(self.root, textvariable=self.status, bg="#191d24", fg="#8de0a8").pack()
        tk.Label(self.root, textvariable=self.note, bg="#191d24", fg="#d3dbe8", wraplength=1200).pack(pady=(3, 10))
        # A held key cannot label a long sequence through key-repeat events.
        self.root.bind("<KeyRelease>", self.key)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(100, self.show)

    def _labels(self):
        return json.loads((self.directory / "human_labels.json").read_text(encoding="utf-8"))["labels"]

    def _image(self, source):
        key = source["source_id"]
        if key not in self.pixels:
            # Existing API validates path confinement, PNG hash and pixel hash.
            bgr = _source_pixels(self.directory, source)
            self.pixels[key] = self.Image.fromarray(bgr[:, :, ::-1].copy())
        return self.pixels[key].copy()

    def show(self):
        self.labels = self._labels()
        candidate = self.candidates[self.index]
        source = self.sources[candidate["source_id"]]
        counts = progress_summary(self.candidates, self.labels)
        self.title.set(f"{candidate['candidate_id']}　|　第 {self.index+1}/{counts['total']} 个目标　|　已完成 {counts['reviewed']}，剩余 {counts['remaining']}")
        image = self._image(source)
        x1, y1, x2, y2 = candidate["bbox_xyxy"]
        margin = max(8, round(.15 * max(x2-x1, y2-y1)))
        bounds = (max(0, int(x1-margin)), max(0, int(y1-margin)),
                  min(image.width, int(x2+margin+1)), min(image.height, int(y2+margin+1)))
        context = image.copy()
        self.ImageDraw.Draw(context).rectangle((x1, y1, min(image.width-1, x2), min(image.height-1, y2)), outline="white", width=2)
        crop = image.crop(bounds)
        self.ImageDraw.Draw(crop).rectangle((x1-bounds[0], y1-bounds[1], min(crop.width-1, x2-bounds[0]),
                                             min(crop.height-1, y2-bounds[1])), outline="white", width=2)
        self.photos = []
        for pixels, widget in ((context, self.context_label), (crop, self.crop_label)):
            available = (max(250, widget.winfo_width()-12), max(200, widget.winfo_height()-12))
            factor = min(available[0]/pixels.width, available[1]/pixels.height)
            shown = pixels.resize((max(1, round(pixels.width*factor)), max(1, round(pixels.height*factor))), self.Image.Resampling.LANCZOS)
            photo = self.ImageTk.PhotoImage(shown)
            widget.configure(image=photo)
            self.photos.append(photo)
        current = self.labels.get(candidate["candidate_id"])
        self.status.set("当前人工标签：" + current["object_name"] + "（可重新选择修改）" if current else "当前目标尚未标注；每次选择立即保存")
        self.note.set(f"原图 {source['source_id']} · frame {source['frame_id']}。未显示任何模型预测。全部候选标完也不等于完整场景 Ground Truth。")
        self.root.focus_set()
        if counts["complete"] and not self._scored:
            self.finish()

    def choose(self, label):
        if self._busy:
            return
        self._busy = True
        try:
            candidate = self.candidates[self.index]
            apply_labels(self.directory, {candidate["candidate_id"]: normalize_class(label)}, reviewer="user_gui")
            self.labels = self._labels()
            self._scored = False
            following = next_unreviewed(self.candidates, self.labels, self.index + 1)
            if following is not None:
                self.index = following
            self.show()
        except Exception as error:
            self.messagebox.showerror("未保存", "标注未保存，请重试。\n" + str(error), parent=self.root)
        finally:
            self._busy = False

    def custom(self):
        name = self.simpledialog.askstring("其他物品", "请输入白框中实际物体名称（建议英文类别名）：", parent=self.root)
        if name and name.strip():
            self.choose(name)

    def key(self, event):
        key = event.keysym.casefold()
        if key in KEY_LABELS:
            self.choose(KEY_LABELS[key])
        elif key == "o":
            self.custom()
        elif key == "left":
            self.move(-1)
        elif key == "right":
            self.move(1)

    def move(self, delta):
        self.index = max(0, min(len(self.candidates)-1, self.index + delta))
        self.show()

    def resume(self):
        self.labels = self._labels()
        following = next_unreviewed(self.candidates, self.labels)
        if following is not None:
            self.index = following
        self.show()

    def finish(self):
        self._scored = True
        try:
            score_review(self.directory)
            self.status.set(f"全部 {len(self.candidates)} 个候选已由你逐个标注并保存，比较报告已生成。可返回修改或关闭。")
            print(json.dumps({"event": "human_review_complete", **progress_summary(self.candidates, self.labels),
                              "report": str(self.directory / "scene_report.md")}, ensure_ascii=False), flush=True)
        except Exception as error:
            self._scored = False
            self.status.set("标签已完整保存；报告生成失败，可关闭后单独运行 score。")
            self.messagebox.showerror("报告生成失败", str(error), parent=self.root)

    def close(self):
        self.labels = self._labels()
        print(json.dumps({"event": "human_review_closed", **progress_summary(self.candidates, self.labels)}, ensure_ascii=False), flush=True)
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path, help="Existing scene review directory, not a trial or camera URL")
    args = parser.parse_args(argv)
    ReviewApp(args.review).run()


if __name__ == "__main__":
    main()
