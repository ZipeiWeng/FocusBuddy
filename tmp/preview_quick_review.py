"""Non-interactive preview of our review UI, using a disposable local copy."""
from pathlib import Path
from uuid import uuid4
import json
import shutil

from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.verification_quick_review_gui import ReviewApp

source = local_path(Path("data/Camera/comparison_exports/quick_category_reviews/quick_review_20261209T063028Z_056f9500"))
target = local_path(Path("tmp") / ("quick_review_preview_" + uuid4().hex[:8]))
shutil.copytree(source, target)
app = ReviewApp(target)
app.root.title("FocusBuddy - PREVIEW ONLY - no answers recorded")

def disable_input(widget):
    if widget.winfo_class() in ("Button", "Entry"):
        widget.configure(state="disabled")
    for child in widget.winfo_children():
        disable_input(child)

disable_input(app.root)
app.root.unbind("<KeyPress>")
app.root.unbind("<KeyRelease>")
app.root.after(60000, app.root.destroy)
app.run()
state = json.loads((target / "answers.json").read_text(encoding="utf-8"))
print(json.dumps({"preview_only": True, "answers": len(state["answers"]), "frames_reviewed": len(state["frames"])}))
