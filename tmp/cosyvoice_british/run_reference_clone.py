"""One native CosyVoice3 zero-shot clone retaining selected text and speech.

The user confirms the original selected reference is British. No accent/style
conversion is applied. The new generated voice still needs their review.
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

TEXT = "Is that a speaker?"
REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>" + REFERENCE_TEXT


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    result_path = local_path(Path(spec["result_path"]))
    result = {"status": "initializing", "method": "native_CosyVoice3_inference_zero_shot",
        "text": TEXT, "reference_text": REFERENCE_TEXT, "prompt_text": PROMPT_TEXT,
        "reference_sha256": REFERENCE_SHA, "reference_accent": "British_confirmed_by_user",
        "reference_text_and_llm_speech_tokens_retained": True,
        "accent_or_style_conversion_applied": False, "output_accent_verified": False,
        "output_identity_verified": False, "seed": 303, "threads": 4, "api_calls": 0,
        "microphone_used": False, "audio_uploaded": False, "played": False,
        "production_cache_published": False}
    def save():
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    save()
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    sys.path[:0] = [spec["source"], str(Path(spec["source"]) / "third_party/Matcha-TTS")]
    try:
        import numpy as np
        import torch
        from cosyvoice.cli.cosyvoice import AutoModel
        torch.set_num_threads(4)
        torch.manual_seed(303)
        np.random.seed(303)
        random.seed(303)
        if hashlib.sha256(Path(spec["reference"]).read_bytes()).hexdigest() != REFERENCE_SHA:
            raise ValueError("Original selected reference differs")
        began = time.monotonic()
        model = AutoModel(model_dir=spec["model"], load_trt=False, load_vllm=False, fp16=False)
        result.update(status="generating", model_load_seconds=round(time.monotonic()-began, 3),
            device=str(model.model.device), model_sample_rate=model.sample_rate)
        save()
        began = time.monotonic()
        with torch.inference_mode():
            chunks = [item["tts_speech"].detach().cpu().numpy().reshape(-1)
                for item in model.inference_zero_shot(TEXT, PROMPT_TEXT, spec["reference"],
                    stream=False, speed=1.0, text_frontend=False)]
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
            raise RuntimeError("Native zero-shot returned invalid or silent audio")
        duration = len(audio)/model.sample_rate
        if model.sample_rate != 24000 or not .3 <= duration <= 10:
            raise RuntimeError("Unexpected output format or duration")
        encoded = (np.clip(audio, -.999, .999)*32767).astype("<i2")
        output = local_path(Path(spec["audio_path"]))
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
            stream.writeframes(encoded.tobytes())
        result.update(status="complete_audio_not_reviewed", audio_path=str(output),
            duration_seconds=round(duration, 3), generation_seconds=round(time.monotonic()-began, 3),
            output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), finite_samples=True,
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
    options = parser.parse_args()
    if options.worker:
        return worker(options.worker)
    if not PYTHON.is_file() or hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise RuntimeError("Existing environment or unchanged reference is unavailable")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_reference_clone_"+uuid4().hex[:8]
    destination = ROOT / "experiments" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    runtime = alias_runtime(destination, inference_yaml=True)
    spec = {**runtime, "result_path": str(destination/"result.json"),
        "audio_path": str(destination/"original_reference_speaker_question.wav")}
    spec_path = destination/"spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    manifest = {"trial": "native_zero_shot_preserve_original_selected_reference",
        "method": "inference_zero_shot_with_reference_text_and_speech", "text": TEXT,
        "reference_audio": str(REFERENCE), "reference_sha256": REFERENCE_SHA,
        "reference_text": REFERENCE_TEXT, "prompt_text": PROMPT_TEXT,
        "reference_accent": "British_confirmed_by_user", "output_requires_user_review": True,
        "accent_conversion": False, "style_instruction": None, "runtime_paths": runtime,
        "source_commit": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "model_commit": "29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
        "api_calls": 0, "new_downloads": False, "played": False,
        "production_cache_published": False, "status": "running"}
    manifest_path = destination/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "native_reference_clone_started", "manifest": str(manifest_path)}), flush=True)
    began = time.monotonic()
    with (destination/"runtime.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([str(PYTHON), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()),
            "--worker", str(spec_path)], stdout=output, stderr=subprocess.STDOUT, cwd=str(PROJECT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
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
        raise ValueError("Original reference changed during trial")
    manifest["original_reference_unchanged"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path), "result": manifest.get("result")}), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
