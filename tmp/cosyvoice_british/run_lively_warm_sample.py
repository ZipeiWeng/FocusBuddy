"""One livelier native zero-shot audition with the same long text and reference.

Long audition audio may exceed the formal-cache eight-second limit. This tool
does not publish, play, record, download or call any external inference API.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from uuid import uuid4
import wave

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from tmp.cosyvoice_british.run_experiment import alias_runtime, ROOT, PYTHON, REFERENCE, REFERENCE_SHA

TEXT = "Oh, what are you working on today? That looks interesting! Take your time — I’m right here if you need a little help."
SYSTEM_PREFIX = "You are a helpful assistant. Speak warmly and playfully, with a relaxed conversational rhythm and expressive intonation."
REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
PROMPT_TEXT = SYSTEM_PREFIX+"<|endofprompt|>"+REFERENCE_TEXT


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    destination = local_path(Path(spec["destination"]))
    paths = spec["runtime_paths"]
    result_path = destination/"result.json"
    result = {"status": "initializing", "method": "native_CosyVoice3_inference_zero_shot",
        "comparison_baseline": "20261208T212513Z_long_warm_2078ff75/b_warm_prefix_long.wav",
        "rendered_text": TEXT, "system_prefix": SYSTEM_PREFIX, "prompt_text": PROMPT_TEXT,
        "reference_text": REFERENCE_TEXT, "reference_sha256": REFERENCE_SHA,
        "llm_reference_speech_tokens_retained": True, "instruct2_used": False,
        "reference_accent": "British_user_confirmed", "accent_instruction": None,
        "global_tempo_or_pitch_shift": False, "seed_reset_after_model_init": 303, "threads": 4,
        "api_calls": 0, "new_downloads": False, "played": False, "microphone_used": False,
        "production_cache_published": False, "output_requires_user_review": True,
        "purpose": "longer_audition_not_formal_cache"}
    def save():
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    save()
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    sys.path[:0] = [paths["source"], str(Path(paths["source"])/"third_party/Matcha-TTS")]
    try:
        import numpy as np
        import torch
        from cosyvoice.cli.cosyvoice import AutoModel
        torch.set_num_threads(4)
        if hashlib.sha256(Path(paths["reference"]).read_bytes()).hexdigest() != REFERENCE_SHA:
            raise ValueError("Selected reference changed")
        began = time.monotonic()
        model = AutoModel(model_dir=paths["model"], load_trt=False, load_vllm=False, fp16=False)
        result.update(status="generating", model_load_seconds=round(time.monotonic()-began, 3), device=str(model.model.device))
        save()
        torch.manual_seed(303)
        np.random.seed(303)
        random.seed(303)
        began = time.monotonic()
        with torch.inference_mode():
            chunks = [item["tts_speech"].detach().cpu().numpy().reshape(-1)
                for item in model.inference_zero_shot(TEXT, PROMPT_TEXT, paths["reference"],
                    stream=False, speed=1.0, text_frontend=False)]
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
            raise RuntimeError("Native zero-shot returned invalid/silent audition audio")
        duration = len(audio)/model.sample_rate
        if model.sample_rate != 24000 or not .3 <= duration <= 25:
            raise RuntimeError("Audition output exceeds its 25-second bound or has an invalid format")
        path = destination/"lively_warm_long.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            output.writeframes((np.clip(audio, -.999, .999)*32767).astype("<i2").tobytes())
        result.update(status="complete_audio_not_reviewed", audio_path=str(path),
            duration_seconds=round(duration, 3), generation_seconds=round(time.monotonic()-began, 3),
            audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), finite_samples=True,
            nonsilent=True, pcm_format="PCM16_mono_24000Hz")
        save()
        print(json.dumps(result), flush=True)
        return 0
    except Exception as error:
        result.update(status="error", error_type=type(error).__name__, error=str(error))
        save()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if not PYTHON.is_file() or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise RuntimeError("Existing local environment/unchanged original reference is unavailable")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_lively_warm_"+uuid4().hex[:8]
    destination = ROOT/"experiments"/stamp
    destination.mkdir(parents=True, exist_ok=False)
    paths = alias_runtime(destination, inference_yaml=True)
    spec_path = destination/"spec.json"
    spec_path.write_text(json.dumps({"destination": str(destination), "runtime_paths": paths}, indent=2), encoding="utf-8")
    manifest = {"trial": "one_lively_warm_same_text_reference_audition",
        "rendered_text": TEXT, "system_prefix": SYSTEM_PREFIX, "prompt_text": PROMPT_TEXT,
        "reference_text": REFERENCE_TEXT, "reference_sha256": REFERENCE_SHA,
        "source_commit": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "model_commit": "29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
        "runtime_paths": paths, "status": "running", "api_calls": 0, "played": False,
        "microphone_used": False, "new_downloads": False, "production_cache_published": False}
    manifest_path = destination/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "lively_warm_audition_started", "manifest": str(manifest_path)}), flush=True)
    began = time.monotonic()
    with (destination/"runtime.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([str(PYTHON), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()), "--worker", str(spec_path)],
            stdout=output, stderr=subprocess.STDOUT, cwd=str(PROJECT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            code = process.wait(timeout=300)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            code = -1
    manifest.update(exit_code=code, elapsed_seconds=round(time.monotonic()-began, 3))
    result_path = destination/"result.json"
    if result_path.is_file():
        manifest["result"] = json.loads(result_path.read_bytes())
    manifest["status"] = "complete_audio_not_reviewed" if code == 0 else ("timeout" if code == -1 else "error")
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Original reference changed during audition")
    manifest["reference_unchanged"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path), "result": manifest.get("result")}), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
