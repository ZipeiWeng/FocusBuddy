"""Local memory review/dataset operations. Never calls AI or starts training."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data/Camera/cameraActivityDataCollection/verification/recognition_memory"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(DEFAULT_ROOT))
    parser.add_argument("--user", default="local")
    parser.add_argument("--retention-days", type=float, default=30.)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list"); listing.add_argument("--status"); listing.add_argument("--limit", type=int, default=50)
    show = commands.add_parser("show"); show.add_argument("record_id")
    review_import = commands.add_parser("import-review",aliases=["import-scene-review"],
        help="Import existing human scene answers as metadata; no image copying or training")
    review_import.add_argument("review_directory")
    review_import.add_argument("--taxonomy-version",default=None)
    box_import = commands.add_parser("import-box-review",
        help="Import complete human-verified training boxes as metadata; no image saving or training")
    box_import.add_argument("review_directory")
    box_import.add_argument("--taxonomy-version", default="focusbuddy_camera_objects_v1")
    correct = commands.add_parser("correct"); correct.add_argument("record_id"); correct.add_argument("object_class")
    correct.add_argument("--reviewer", default="user")
    correct.add_argument("--human-verified", action="store_true")
    correct.add_argument("--bbox-verified", action="store_true")
    correct.add_argument("--taxonomy-version", default="focusbuddy_camera_objects_v1")
    delete = commands.add_parser("delete"); delete.add_argument("record_id")
    delete.add_argument("--delete-samples", action="store_true")
    sample_delete = commands.add_parser("delete-sample"); sample_delete.add_argument("sample_id")
    cleanup = commands.add_parser("cleanup"); cleanup.add_argument("--apply", action="store_true")
    cleanup.add_argument("--include-training", action="store_true")
    save = commands.add_parser("save-sample"); save.add_argument("record_id"); save.add_argument("--image", required=True)
    save.add_argument("--bbox", nargs=4, type=float, required=True)
    save.add_argument("--consent-save-training-images", action="store_true")
    save.add_argument("--bbox-verified", action="store_true")
    save.add_argument("--annotation-complete", action="store_true")
    save.add_argument("--group-id", required=True); save.add_argument("--environment", required=True)
    export = commands.add_parser("export-training"); export.add_argument("destination")
    export.add_argument("--class-map", required=True, help="JSON class-name to integer-ID map; explicitly retain COCO IDs")
    export.add_argument("--base-class-names", required=True,
                        help="JSON ordered class-name list from the original model, used to protect existing IDs")
    args = parser.parse_args(argv)
    if __package__:
        from .recognition_memory import RecognitionMemory
        from .ai_pose_paths import local_path
    else:
        from recognition_memory import RecognitionMemory
        from ai_pose_paths import local_path
    try:
        memory = RecognitionMemory(args.root, user_id=args.user, retention_days=args.retention_days)
        if args.command == "list":
            result = memory.list_records(status=args.status, limit=args.limit)
        elif args.command == "show":
            result = memory.get(args.record_id)
        elif args.command in ("import-review","import-scene-review"):
            result = memory.import_scene_review(args.review_directory,taxonomy=args.taxonomy_version)
        elif args.command == "import-box-review":
            result = memory.import_box_review(args.review_directory, taxonomy=args.taxonomy_version)
        elif args.command == "correct":
            result = memory.correct(args.record_id, args.object_class, reviewer=args.reviewer,
                                    human_verified=args.human_verified, bbox_verified=args.bbox_verified,
                                    taxonomy_version=args.taxonomy_version)
        elif args.command == "delete":
            result = memory.delete(args.record_id, delete_samples=args.delete_samples)
        elif args.command == "delete-sample":
            result = memory.delete_training_sample(args.sample_id)
        elif args.command == "cleanup":
            result = memory.cleanup(dry_run=not args.apply, include_training=args.include_training)
        elif args.command == "save-sample":
            if not args.consent_save_training_images:
                parser.error("Saving training images requires separate --consent-save-training-images consent")
            import cv2
            import numpy as np
            image = cv2.imdecode(np.frombuffer(local_path(args.image).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Cannot decode selected local image")
            result = memory.save_training_sample(args.record_id, image, args.bbox, consent=True,
                bbox_verified=args.bbox_verified, annotation_complete=args.annotation_complete,
                group_id=args.group_id, environment_id=args.environment)
        else:
            class_map = json.loads(local_path(args.class_map).read_text(encoding="utf-8"))
            base_names = json.loads(local_path(args.base_class_names).read_text(encoding="utf-8"))
            if not isinstance(base_names, list) or not base_names or not all(isinstance(name, str) for name in base_names):
                raise ValueError("base-class-names must contain the original model's ordered name list")
            result = memory.export_training(args.destination, class_map=class_map, base_class_names=base_names)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if hasattr(memory, "close"):
            memory.close()
    except (ValueError, PermissionError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
