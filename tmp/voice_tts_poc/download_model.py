"""Fetch only the official, public VoiceDesign model for local voice auditions."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import requests

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

REPO="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
ROOT=local_path(Path(__file__).resolve().parents[2]/"data/Camera/voice_demos/local_monster/model")
ROOT.mkdir(parents=True,exist_ok=True)
started=time.monotonic()
print(json.dumps({"pid":os.getpid(),"repository":REPO,"destination":str(ROOT)}),flush=True)
response=requests.get(f"https://huggingface.co/api/models/{REPO}/tree/main?recursive=true",timeout=20)
response.raise_for_status()
files=[entry for entry in response.json() if entry.get("type")=="file" and
       (entry["path"].endswith((".json",".safetensors")) or entry["path"]in("merges.txt","vocab.json","README.md"))]
total=sum(entry["size"] for entry in files)
if shutil.disk_usage(ROOT).free<total+2*1024**3:raise RuntimeError("Insufficient room for the isolated voice audition")

def sha(path):
    digest=hashlib.sha256()
    with path.open("rb")as stream:
        for block in iter(lambda:stream.read(8*1024**2),b""):digest.update(block)
    return digest.hexdigest()

def fetch(entry):
    relative=Path(entry["path"])
    if relative.is_absolute()or".."in relative.parts:raise ValueError("Invalid repository path")
    target=ROOT/relative;target.parent.mkdir(parents=True,exist_ok=True)
    expected=entry.get("lfs",{}).get("oid")
    if target.exists()and target.stat().st_size==entry["size"]and(not expected or sha(target)==expected):
        return {"file":entry["path"],"status":"already_verified","bytes":entry["size"]}
    partial=target.with_name(target.name+".partial")
    digest=hashlib.sha256();count=0;next_report=256*1024**2
    with requests.get(f"https://huggingface.co/{REPO}/resolve/main/{entry['path']}",
                      params={"download":"true"},stream=True,timeout=(20,40))as download:
        download.raise_for_status()
        with partial.open("wb")as output:
            for block in download.iter_content(4*1024**2):
                if time.monotonic()-started>600:raise TimeoutError("Model download deadline")
                count+=len(block)
                if count>entry["size"]:raise ValueError("Unexpected model size")
                output.write(block);digest.update(block)
                if count>=next_report:
                    print(json.dumps({"file":entry["path"],"mib":round(count/1024**2),"total_mib":round(entry['size']/1024**2)}),flush=True)
                    next_report+=256*1024**2
    if count!=entry["size"]or(expected and digest.hexdigest()!=expected):raise ValueError("Model integrity check failed")
    partial.replace(target)
    result={"file":entry["path"],"status":"verified","bytes":count,"sha256":digest.hexdigest()}
    print(json.dumps(result),flush=True)
    return result

with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:
    results=list(pool.map(fetch,files))
(ROOT.parent/"download_manifest.json").write_text(json.dumps({"repository":REPO,"bytes":total,
    "paid_api_calls":0,"files":results,"seconds":round(time.monotonic()-started,1)},indent=2),encoding="utf-8")
print(json.dumps({"download_complete":True,"gib":round(total/1024**3,3)}),flush=True)
