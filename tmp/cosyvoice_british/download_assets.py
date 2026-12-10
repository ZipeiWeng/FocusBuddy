"""Fetch pinned, public official CosyVoice3 CPU experiment assets, never inference."""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import threading
import time
from uuid import uuid4

import requests

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path

ROOT = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice_british")
MODEL = ROOT / "model"
SOURCE_SHA = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"
MATCHA_SHA = "dd9105b34bf2be2230f4aa1e4769fb586a3c824e"
MODEL_SHA = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
REPOSITORY = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
REQUIRED = {"CosyVoice-BlankEN/config.json", "CosyVoice-BlankEN/generation_config.json",
    "CosyVoice-BlankEN/merges.txt", "CosyVoice-BlankEN/model.safetensors",
    "CosyVoice-BlankEN/tokenizer_config.json", "CosyVoice-BlankEN/vocab.json",
    "README.md", "campplus.onnx", "cosyvoice3.yaml", "flow.pt", "hift.pt", "llm.pt",
    "speech_tokenizer_v3.onnx"}


def json_get(url):
    result = requests.get(url, timeout=30)
    result.raise_for_status()
    return result.json()


def hashes(path, size):
    sha, git = hashlib.sha256(), hashlib.sha1(b"blob " + str(size).encode() + b"\0")
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            sha.update(block)
            git.update(block)
    return sha.hexdigest(), git.hexdigest()


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    audit = ROOT / ("download_" + stamp + ".json")
    report = {"source_repository": "https://github.com/FunAudioLLM/CosyVoice", "source_commit": SOURCE_SHA,
        "matcha_repository": "https://github.com/shivammehta25/Matcha-TTS", "matcha_commit": MATCHA_SHA,
        "model_repository": REPOSITORY, "model_commit": MODEL_SHA, "status": "inspecting",
        "api_calls": 0, "private_data_uploaded": False, "audio_generated": False, "files": []}
    lock, started = threading.Lock(), time.monotonic()

    def save():
        audit.write_text(json.dumps(report, indent=2), encoding="utf-8")

    save()
    meta = json_get("https://huggingface.co/api/models/" + REPOSITORY)
    if meta.get("gated"):
        raise RuntimeError("Model gating changed; refuse to download")
    entries = json_get("https://huggingface.co/api/models/" + REPOSITORY + "/tree/" + MODEL_SHA + "?recursive=true")
    files = [entry for entry in entries if entry.get("type") == "file" and entry["path"] in REQUIRED]
    if {entry["path"] for entry in files} != REQUIRED:
        raise RuntimeError("Pinned model layout differs")
    total = sum(entry["size"] for entry in files)
    report.update(total_model_bytes=total, free_bytes_before=shutil.disk_usage(ROOT).free)
    if shutil.disk_usage(ROOT).free < total + 5 * 1024**3:
        raise RuntimeError("Need model size plus 5 GiB reserve")
    report["status"] = "downloading_model"
    save()
    print(json.dumps({"status": report["status"], "bytes": total, "audit": str(audit)}), flush=True)

    def fetch(entry):
        target = MODEL / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            sha, git = hashes(target, entry["size"])
            if target.stat().st_size != entry["size"] or (sha != entry["lfs"]["oid"] if entry.get("lfs") else git != entry["oid"]):
                raise RuntimeError("Existing file differs, refusing overwrite: " + entry["path"])
            return {"file": entry["path"], "bytes": entry["size"], "sha256": sha, "status": "existing_verified"}
        temporary = target.with_name(target.name + ".partial_" + stamp)
        sha, git = hashlib.sha256(), hashlib.sha1(b"blob " + str(entry["size"]).encode() + b"\0")
        count, next_report = 0, 256 * 1024**2
        url = "https://huggingface.co/" + REPOSITORY + "/resolve/" + MODEL_SHA + "/" + entry["path"]
        with requests.get(url, params={"download": "true"}, stream=True, timeout=(30, 90)) as response:
            response.raise_for_status()
            with temporary.open("xb") as output:
                for block in response.iter_content(4 * 1024**2):
                    if time.monotonic() - started > 1500:
                        raise TimeoutError("Bounded download deadline exceeded")
                    count += len(block)
                    if count > entry["size"]:
                        raise RuntimeError("Unexpected file size")
                    output.write(block)
                    sha.update(block)
                    git.update(block)
                    if count >= next_report:
                        print(json.dumps({"file": entry["path"], "downloaded_MiB": count // 1024**2, "total_MiB": entry["size"] // 1024**2}), flush=True)
                        next_report += 256 * 1024**2
        if count != entry["size"] or (sha.hexdigest() != entry["lfs"]["oid"] if entry.get("lfs") else git.hexdigest() != entry["oid"]):
            raise RuntimeError("Pinned official hash mismatch: " + entry["path"])
        if target.exists():
            raise RuntimeError("Target appeared, keeping existing and partial separately")
        temporary.rename(target)
        return {"file": entry["path"], "bytes": count, "sha256": sha.hexdigest(), "status": "downloaded_verified"}

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for result in pool.map(fetch, files):
                with lock:
                    report["files"].append(result)
                    save()
                print(json.dumps(result), flush=True)
        report["status"] = "fetching_pinned_sources"
        save()
        sources = (("FunAudioLLM/CosyVoice", SOURCE_SHA, ROOT / "vendor/CosyVoice"),
                   ("shivammehta25/Matcha-TTS", MATCHA_SHA, ROOT / "vendor/CosyVoice/third_party/Matcha-TTS"))
        for repo, commit, destination in sources:
            marker = destination / ".focusbuddy_source.json"
            if marker.is_file():
                if json.loads(marker.read_bytes()).get("commit") != commit:
                    raise RuntimeError("Existing source pin differs")
                continue
            response = requests.get("https://codeload.github.com/" + repo + "/tar.gz/" + commit, timeout=(30, 120))
            response.raise_for_status()
            if len(response.content) > 128 * 1024**2:
                raise RuntimeError("Unexpected source archive size")
            destination.mkdir(parents=True, exist_ok=True)
            skipped_links = []
            with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as archive:
                for member in archive.getmembers():
                    parts = Path(member.name).parts[1:]
                    if not parts or member.isdir():
                        continue
                    if member.issym() or member.islnk():
                        # Training examples/TRT helpers contain relative links.
                        # Do not materialise links in this CPU experiment.
                        skipped_links.append({"path": member.name, "target": member.linkname})
                        continue
                    if not member.isfile() or ".." in parts:
                        raise RuntimeError("Unsafe source archive entry")
                    target = destination.joinpath(*parts)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    contents = archive.extractfile(member).read()
                    if target.exists():
                        if target.read_bytes() != contents:
                            raise RuntimeError("Existing source differs; refusing overwrite")
                        continue
                    with target.open("xb") as output:
                        output.write(contents)
            marker.write_text(json.dumps({"repository": repo, "commit": commit,
                "archive_sha256": hashlib.sha256(response.content).hexdigest(), "archive_bytes": len(response.content),
                "nonmaterialized_links": skipped_links}, indent=2), encoding="utf-8")
        report.update(status="complete", elapsed_seconds=round(time.monotonic() - started, 3), free_bytes_after=shutil.disk_usage(ROOT).free)
        save()
        print(json.dumps({"status": "complete", "audit": str(audit), "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    except Exception as error:
        report.update(status="error", error_type=type(error).__name__, error=str(error))
        save()
        raise


if __name__ == "__main__":
    main()
