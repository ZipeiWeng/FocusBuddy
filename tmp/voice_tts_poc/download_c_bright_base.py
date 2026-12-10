"""Download the official public Qwen Base checkpoint; reuse verified tokenizer bytes."""
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from uuid import uuid4

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

REPOSITORY = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
PROJECT = Path(__file__).resolve().parents[2]
ROOT = local_path(PROJECT / "data/Camera/voice_profiles/c_bright")
MODEL = ROOT / "model"
PREVIOUS = local_path(PROJECT / "data/Camera/voice_demos/local_monster/model")
MODEL.mkdir(parents=True, exist_ok=True)
started = time.monotonic()


def digests(path, size):
    sha256, git = hashlib.sha256(), hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 ** 2), b""):
            sha256.update(block)
            git.update(block)
    return sha256.hexdigest(), git.hexdigest()


response = requests.get("https://huggingface.co/api/models/" + REPOSITORY + "/tree/main?recursive=true", timeout=30)
response.raise_for_status()
files = [entry for entry in response.json() if entry.get("type") == "file" and (
    entry["path"].endswith((".json", ".safetensors")) or entry["path"] in ("README.md", "merges.txt"))]
required = {"config.json", "generation_config.json", "model.safetensors", "preprocessor_config.json",
            "tokenizer_config.json", "merges.txt", "vocab.json", "speech_tokenizer/config.json",
            "speech_tokenizer/configuration.json", "speech_tokenizer/model.safetensors",
            "speech_tokenizer/preprocessor_config.json", "README.md"}
if {entry["path"] for entry in files} != required:
    raise RuntimeError("Unexpected official model file layout; inspect before downloading")
total = sum(entry["size"] for entry in files)
if shutil.disk_usage(MODEL).free < total + 2 * 1024 ** 3:
    raise RuntimeError("Insufficient disk room for Base model plus 2 GiB reserve")


def verified(path, entry):
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return None
    sha, git = digests(path, entry["size"])
    correct = sha == entry["lfs"]["oid"] if entry.get("lfs") else git == entry["oid"]
    return sha if correct else None


def fetch(entry):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Invalid repository path")
    target = MODEL / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        checksum = verified(target, entry)
        if checksum is None:
            raise RuntimeError("Existing file differs; refusing to overwrite: " + entry["path"])
        return {"file": entry["path"], "method": "already_verified", "bytes": entry["size"], "sha256": checksum}
    previous = PREVIOUS / relative
    checksum = verified(previous, entry)
    if checksum is not None:
        os.link(previous, target)
        record = {"file": entry["path"], "method": "verified_same_volume_hardlink", "bytes": entry["size"], "sha256": checksum}
        print(json.dumps(record), flush=True)
        return record
    temporary = target.with_name(target.name + ".partial_" + uuid4().hex[:8])
    count, sha, git = 0, hashlib.sha256(), hashlib.sha1(b"blob " + str(entry["size"]).encode() + b"\0")
    next_report = 256 * 1024 ** 2
    with requests.get("https://huggingface.co/" + REPOSITORY + "/resolve/main/" + entry["path"],
                      params={"download": "true"}, stream=True, timeout=(30, 60)) as download:
        download.raise_for_status()
        with temporary.open("xb") as output:
            for block in download.iter_content(4 * 1024 ** 2):
                if time.monotonic() - started > 900:
                    raise TimeoutError("Model download deadline exceeded")
                count += len(block)
                if count > entry["size"]:
                    raise ValueError("Unexpected model size")
                output.write(block)
                sha.update(block)
                git.update(block)
                if count >= next_report:
                    print(json.dumps({"file": entry["path"], "downloaded_mib": round(count / 1024 ** 2),
                                      "total_mib": round(entry["size"] / 1024 ** 2)}), flush=True)
                    next_report += 256 * 1024 ** 2
    correct = sha.hexdigest() == entry["lfs"]["oid"] if entry.get("lfs") else git.hexdigest() == entry["oid"]
    if count != entry["size"] or not correct:
        raise RuntimeError("Official model integrity verification failed: " + entry["path"])
    if target.exists():
        raise RuntimeError("Model target appeared while downloading; preserving both files")
    temporary.rename(target)
    record = {"file": entry["path"], "method": "official_https_download", "bytes": count, "sha256": sha.hexdigest()}
    print(json.dumps(record), flush=True)
    return record


print(json.dumps({"repository": REPOSITORY, "bytes_in_model": total,
                  "free_bytes": shutil.disk_usage(MODEL).free}), flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    records = list(pool.map(fetch, files))

# Transformers joins tokenizer paths with '/', which fails with this workspace's
# long Windows paths. Hardlinks give it a short, local-only, byte-identical path.
runtime_path = ROOT / "runtime_model_path.json"
short_model = None
if runtime_path.is_file():
    old = json.loads(runtime_path.read_text(encoding="utf-8"))
    candidate = Path(old["model_path"])
    if candidate.is_dir() and all((candidate / entry["path"]).is_file() for entry in files):
        short_model = candidate
if short_model is None:
    short_model = Path(tempfile.mkdtemp(prefix="fb_cbright_base_"))
    for entry in files:
        target = short_model / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        os.link(MODEL / entry["path"], target)
    runtime_path.write_text(json.dumps({"repository": REPOSITORY, "model_path": str(short_model),
        "method": "same_volume_hardlinks_no_duplicate_weights", "file_count": len(files)}, indent=2), encoding="utf-8")
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
manifest_path = ROOT / ("download_manifest_" + stamp + ".json")
manifest_path.write_text(json.dumps({"repository": REPOSITORY, "files": records,
    "total_model_bytes": total, "seconds": round(time.monotonic() - started, 2),
    "runtime_model_path": str(short_model), "paid_api_calls": 0,
    "audio_uploaded": False, "original_voicedesign_model_unchanged": True}, indent=2), encoding="utf-8")
print(json.dumps({"download_complete": True, "runtime_model_path": str(short_model), "manifest": str(manifest_path)}), flush=True)
