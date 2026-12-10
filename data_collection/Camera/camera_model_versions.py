"""Local immutable baseline snapshots and separate enhanced-model workspaces.

This module copies existing weights and records hashes. It never trains, loads a
model, reads recognition memory, calls AI, or replaces an existing weight file.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


VERSION="camera_model_versions_v1"


def file_hash(path):
    digest=hashlib.sha256()
    with local_path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""): digest.update(chunk)
    return digest.hexdigest()


def _write_new(path,value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def verify_baseline(manifest_path):
    path=local_path(manifest_path)
    value=json.loads(path.read_text(encoding="utf-8"))
    if value.get("schema_version")!=VERSION or value.get("role")!="frozen_local_baseline":
        raise ValueError("A frozen local baseline manifest is required")
    model=local_path(value["model_path"])
    if not model.is_relative_to(path.parent) or not model.is_file() or file_hash(model)!=value.get("sha256"):
        raise ValueError("Baseline weight identity changed; do not use this comparison")
    if any(value.get(key) is not False for key in ("ai_enabled","recognition_memory_enabled","new_training_data_enabled","weight_updates_enabled")):
        raise ValueError("Baseline must remain isolated from the enhanced learning branch")
    return value


def freeze_baseline(model_path, output_root="data/Camera/model_versions"):
    source=local_path(model_path)
    if not source.is_file() or source.stat().st_size==0: raise ValueError("Existing nonempty model weights required")
    digest=file_hash(source)
    directory=local_path(output_root)/"baseline"/digest
    directory.mkdir(parents=True,exist_ok=True)
    destination=directory/source.name
    manifest=directory/"baseline_manifest.json"
    if manifest.exists():
        value=verify_baseline(manifest)
        if value["sha256"]!=digest: raise ValueError("Frozen baseline differs")
        return {**value,"manifest_path":str(manifest),"created":False}
    if destination.exists():
        if file_hash(destination)!=digest: raise ValueError("Never overwrite existing baseline weights")
    else:
        with source.open("rb") as reader,destination.open("xb") as writer:
            for chunk in iter(lambda:reader.read(1024*1024),b""): writer.write(chunk)
    if file_hash(destination)!=digest or file_hash(source)!=digest:
        raise ValueError("Weights changed during baseline snapshot; no training was started")
    value={"schema_version":VERSION,"role":"frozen_local_baseline","baseline_id":digest,
        "created_at_utc":datetime.now(timezone.utc).isoformat(),"source_model_path":str(source),
        "model_path":str(destination),"sha256":digest,"ai_enabled":False,
        "recognition_memory_enabled":False,"new_training_data_enabled":False,"weight_updates_enabled":False,
        "training_started":False}
    _write_new(manifest,value)
    return {**value,"manifest_path":str(manifest),"created":True}


def prepare_enhanced(manifest_path, output_root="data/Camera/model_versions"):
    baseline=verify_baseline(manifest_path)
    directory=local_path(output_root)/"enhanced"/uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    value={"schema_version":VERSION,"role":"enhanced_candidate_workspace",
        "created_at_utc":datetime.now(timezone.utc).isoformat(),
        "baseline_manifest":str(local_path(manifest_path)),"base_model_sha256":baseline["sha256"],
        "initialization_model_path":baseline["model_path"],"candidate_model_path":None,
        "memory_root":str(directory/"recognition_memory"),"dataset_root":str(directory/"reviewed_dataset"),
        "candidate_weights_root":str(directory/"candidate_weights"),"validation_root":str(directory/"validation"),
        "training_started":False,"baseline_weights_modified":False,"training_images_consent":False,
        "deployment_requires_independent_validation":True,"automatic_weight_updates":False}
    _write_new(directory/"enhanced_manifest.json",value)
    return {**value,"manifest_path":str(directory/"enhanced_manifest.json")}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    frozen=commands.add_parser("freeze");frozen.add_argument("--model",required=True)
    frozen.add_argument("--output-root",default="data/Camera/model_versions")
    enhanced=commands.add_parser("prepare-enhanced");enhanced.add_argument("--baseline-manifest",required=True)
    enhanced.add_argument("--output-root",default="data/Camera/model_versions")
    verify=commands.add_parser("verify");verify.add_argument("manifest")
    args=parser.parse_args(argv)
    result=(freeze_baseline(args.model,args.output_root) if args.command=="freeze" else
        prepare_enhanced(args.baseline_manifest,args.output_root) if args.command=="prepare-enhanced" else
        verify_baseline(args.manifest))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
