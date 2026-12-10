"""Read-only dataset audit; write a new readiness report, never train or relabel.

Exported overlays and repeated human-label files are not independent training
samples. A class confirmation does not verify its box or complete an image.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from uuid import uuid4
from urllib.parse import quote

from .ai_pose_paths import local_path
from .verification_scene_review import _box, _source_pixels, _stamp, _write


def _open_readonly_memory(path):
    """Keep Win32 extended paths intact and escape URI query characters.

    Path.as_uri() treats the ``\\\\?\\`` prefix as a URI authority, while
    removing that prefix can make long paths inaccessible to SQLite on Windows.
    The file: URI accepts the native path with its question mark percent-escaped.
    """
    path = local_path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect("file:" + quote(str(path), safe="/:\\") + "?mode=ro",
                                 uri=True, timeout=0.)
    try:
        connection.execute("PRAGMA query_only=ON")
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def audit(root, *, minimum_independent_sessions=3):
    root = local_path(root)
    files = [Path(folder)/name for folder, _, names in os.walk(root) for name in names]
    formats = Counter(path.suffix.lower() for path in files)
    label_sets, originals, source_sessions, independent_sets, memory_sets, warnings = {}, {}, set(), [], [], []
    eligible, classes = {}, Counter()
    def remember(source):
        pixel_hash = source.get("source_frame_sha256")
        if pixel_hash:
            originals.setdefault(pixel_hash, {"session_id": source.get("session_id"), "frame_id": source.get("frame_id")})
        if source.get("session_id"): source_sessions.add(source["session_id"])
    for path in files:
        if path.name not in ("human_labels.json", "review_manifest.json", "independent_ground_truth.json", "manifest.json", "recognition_memory.sqlite3"):
            continue
        try:
            if path.name == "recognition_memory.sqlite3":
                db = _open_readonly_memory(path)
                try:
                    records = {r[0]: json.loads(r[1]) for r in db.execute("SELECT id,payload FROM records")}
                    samples = [json.loads(r[0]) for r in db.execute("SELECT payload FROM training_samples")]
                    entry = {"path": str(path), "records": len(records), "statuses": dict(Counter(
                        r.get("verification_status", "UNKNOWN") for r in records.values())),
                        "training_samples": len(samples), "eligible_samples": 0}
                    for sample in samples:
                        record = records.get(sample.get("record_id"))
                        if not (sample.get("valid") and sample.get("export_eligible") and sample.get("annotation_complete") and
                                sample.get("bbox_verified") and record and record.get("valid") and
                                record.get("verification_status") in ("USER_CONFIRMED", "HUMAN_VERIFIED") and
                                sample.get("record_revision") == record.get("revision")):
                            continue
                        image = (path.parent / sample["image_path"]).resolve()
                        if not image.is_relative_to((path.parent / "training_samples").resolve()):
                            raise ValueError("Training image escaped its sample directory")
                        if hashlib.sha256(image.read_bytes()).hexdigest() != sample["image_sha256"]:
                            raise ValueError("Training image changed")
                        if not all(_box(a.get("bbox_xyxy"), (sample["width"],sample["height"])) for a in sample["annotations"]):
                            raise ValueError("Invalid training bounding box")
                        key = sample.get("source_frame_sha256") or sample["image_sha256"]
                        if key not in eligible:
                            eligible[key] = {"session_id": sample.get("session_id"), "origin": "verified_memory_sample"}
                            classes.update(a["class_name"] for a in sample["annotations"])
                        entry["eligible_samples"] += 1
                    memory_sets.append(entry)
                finally: db.close()
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            # Camera also contains unrelated voice/download experiment manifests.
            # A list in one of those is not a camera source dataset. Relevant
            # annotation files still fail visibly rather than being ignored.
            if not isinstance(payload, dict):
                if path.name == "manifest.json":
                    continue
                raise ValueError("Annotation metadata must contain an object")
            if path.name == "human_labels.json":
                sha = hashlib.sha256(path.read_bytes()).hexdigest()
                label_sets.setdefault(sha, {"example_path": str(path), "count": len(payload.get("labels",{})),
                    "classes": dict(Counter(v.get("object_name", "UNKNOWN") if isinstance(v,dict) else str(v)
                        for v in payload.get("labels",{}).values())), "bbox_human_verified": False})
            elif path.name == "review_manifest.json":
                for source in payload.get("sources",[]): remember(source)
            elif path.name == "independent_ground_truth.json":
                entry = {"path": str(path), "sources": len(payload.get("sources",[])), "complete_sources": 0, "eligible_sources": 0}
                training_quality = None
                if payload.get("purpose") == "training_box_review":
                    from .verification_box_audit import audit_box_review
                    quality = audit_box_review(path.parent)
                    training_quality = {s["source_id"]: s for s in quality["sources"]}
                    entry["training_box_quality_summary"] = quality["summary"]
                for source in payload.get("sources",[]):
                    remember(source)
                    if not source.get("complete"): continue
                    entry["complete_sources"] += 1
                    if training_quality is not None and not training_quality[source["source_id"]]["training_export_eligible"]:
                        continue
                    # Ordinary YOLO labels cannot encode unknown/ignore regions.
                    # Such frames need an explicit supported ignore policy before
                    # becoming training backgrounds; do not silently drop them.
                    if any(o.get("visibility") in ("occluded","uncertain") for o in source.get("objects",[])):
                        continue
                    _source_pixels(path.parent, source)
                    visible = [o for o in source.get("objects",[]) if o.get("visibility") == "visible"]
                    if not all(o.get("reviewer") and o.get("class_name") and
                               _box(o.get("bbox_xyxy"),(source["frame_width"],source["frame_height"])) for o in visible):
                        raise ValueError("Incomplete independent human box")
                    key = source["source_frame_sha256"]
                    if key not in eligible:
                        eligible[key] = {"session_id": source.get("session_id"), "origin": "independent_human_boxes"}
                        classes.update(o["class_name"] for o in visible)
                    entry["eligible_sources"] += 1
                independent_sets.append(entry)
            else:
                for item in payload.get("snapshots",[]):
                    original = item.get("original") or {}
                    image = (path.parent / original.get("path","")).resolve()
                    if original.get("pixels_sha256") and image.is_relative_to(path.parent.resolve()) and image.is_file():
                        if hashlib.sha256(image.read_bytes()).hexdigest() != original.get("png_sha256"):
                            raise ValueError("Saved original snapshot hash changed")
                        remember({"source_frame_sha256": original["pixels_sha256"], **{k:item.get(k) for k in ("session_id","frame_id")}})
        except (OSError, ValueError, KeyError, sqlite3.Error) as error:
            warnings.append({"path": str(path), "error": type(error).__name__+": "+str(error)[:180]})
    independent_sessions = {v["session_id"] for v in eligible.values() if v.get("session_id")}
    blockers = []
    if not eligible: blockers.append("NO_COMPLETE_HUMAN_VERIFIED_BBOX_IMAGES")
    if len(independent_sessions) < minimum_independent_sessions: blockers.append("INSUFFICIENT_INDEPENDENT_SESSIONS_FOR_TRAIN_VALIDATION_TEST")
    if warnings: blockers.append("AUDIT_ERRORS_REQUIRE_REVIEW")
    return {"schema_version":"recognition_training_readiness_v1", "audited_at_utc":_stamp(), "root":str(root),
        "status":"NOT_READY" if blockers else "READY_FOR_EXPORT_REVIEW", "ready_for_training":False,
        "training_started":False,"weights_modified":False,"api_calls":0,
        "file_counts":{"all":len(files),"png":formats[".png"],"jpg":formats[".jpg"],"avi":formats[".avi"],"mp4":formats[".mp4"]},
        "unique_known_original_pixel_hashes":len(originals),"known_original_sessions":len(source_sessions),
        "original_count_scope":"Hash-verified saved snapshot manifests and review source provenance; excludes inferred counts from arbitrary PNGs/overlays and video frames not saved as originals.",
        "unique_human_label_documents":list(label_sets.values()),"independent_human_box_datasets":independent_sets,
        "recognition_memory_stores":memory_sets,"eligible_unique_images":len(eligible),
        "eligible_independent_sessions":len(independent_sessions),"eligible_class_box_counts":dict(classes),
        "minimum_independent_sessions":minimum_independent_sessions,"blockers":blockers,"audit_errors":warnings,
        "required_next_gate":"Export verified complete boxes using fixed taxonomy; require nonempty session-separated train/val/test and independent holdout evaluation before accepting any candidate model.",
        "limitations":["Existing class-name confirmations are not verified bounding boxes.",
            "Repeated exports and adjacent frames cannot be treated as independent sessions.",
            "Few images or sessions do not guarantee accuracy, including a 90% target.",
            "This audit does not start training, alter weights, relabel history or grant image-sharing consent."]}


def write_report(root, output_parent, *, minimum_independent_sessions=3):
    result = audit(root,minimum_independent_sessions=minimum_independent_sessions)
    directory = local_path(output_parent)/("readiness_"+uuid4().hex[:12]); directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    _write(directory/"readiness.json",result)
    return {"report":str(directory/"readiness.json"),**result}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",default="data/Camera")
    parser.add_argument("--output-parent",default="data/Camera/cameraActivityDataCollection/verification/learning")
    parser.add_argument("--minimum-independent-sessions",type=int,default=3)
    args=parser.parse_args(argv)
    if args.minimum_independent_sessions<3: parser.error("At least three independent sessions are required")
    print(json.dumps(write_report(args.root,args.output_parent,minimum_independent_sessions=args.minimum_independent_sessions),ensure_ascii=False,indent=2))


if __name__=="__main__": main()
