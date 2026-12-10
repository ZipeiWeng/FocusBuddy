"""Bounded native zero-shot prosody trials, preserving reference text and speech.

No instruct2, accent conversion, global tempo/pitch shift, playback or cache
publication. Only the model's textual prosody conditioning is varied.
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
import threading
import time
from uuid import uuid4
import wave

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from tmp.cosyvoice_british.run_experiment import alias_runtime, ROOT, PYTHON, REFERENCE, REFERENCE_SHA

REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
SPOKEN_WORDS = "Is that a speaker?"
CANDIDATES = (
    {"name": "b_warm_prefix", "rendered_text": SPOKEN_WORDS,
     "system_prefix": "You are a helpful assistant. Speak in a warm, cheerful, playfully curious tone.",
     "variation": "brief_happy_warm_prefix_with_original_reference_text_and_speech"},
    {"name": "a_punctuation", "rendered_text": "Is that… a speaker?!",
     "system_prefix": "You are a helpful assistant.",
     "variation": "punctuation_only_words_unchanged"},
)


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    destination = local_path(Path(spec["destination"]))
    paths = spec["runtime_paths"]
    result_path = destination/"result.json"
    result = {"status": "initializing", "method": "native_CosyVoice3_inference_zero_shot",
        "reference_text": REFERENCE_TEXT, "reference_sha256": REFERENCE_SHA,
        "reference_accent": "British_user_confirmed", "llm_reference_speech_tokens_retained": True,
        "instruct2_used": False, "global_tempo_or_pitch_shift": False,
        "api_calls": 0, "new_downloads": False, "played": False,
        "production_cache_published": False, "perceived_prosody_requires_user_review": True, "samples": []}
    def save():
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    save()
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[name] = "1"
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
            raise ValueError("Original reference checksum differs")
        began = time.monotonic()
        model = AutoModel(model_dir=paths["model"], load_trt=False, load_vllm=False, fp16=False)
        result.update(status="generating", model_load_seconds=round(time.monotonic()-began, 3), device=str(model.model.device))
        save()
        for candidate in CANDIDATES:
            torch.manual_seed(303)
            np.random.seed(303)
            random.seed(303)
            prompt_text = candidate["system_prefix"]+"<|endofprompt|>"+REFERENCE_TEXT
            sample = {**candidate, "spoken_words": SPOKEN_WORDS, "prompt_text": prompt_text,
                "status": "generating", "seed_reset_after_model_init": 303, "threads": 4}
            result["samples"].append(sample)
            save()
            def timed_out():
                sample.update(status="timeout", timeout_seconds=300)
                result["status"] = "stopped_after_sample_timeout"
                save()
                os._exit(124)
            timer = threading.Timer(300, timed_out)
            timer.daemon = True
            timer.start()
            began = time.monotonic()
            try:
                with torch.inference_mode():
                    chunks = [part["tts_speech"].detach().cpu().numpy().reshape(-1)
                        for part in model.inference_zero_shot(candidate["rendered_text"], prompt_text, paths["reference"],
                            stream=False, speed=1.0, text_frontend=False)]
            finally:
                timer.cancel()
            audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
            if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
                raise RuntimeError("Native zero-shot returned invalid/silent audio")
            duration = len(audio)/model.sample_rate
            if model.sample_rate != 24000 or not .3 <= duration <= 10:
                raise RuntimeError("Unexpected native prosody WAV duration/format")
            path = destination/(candidate["name"]+".wav")
            with wave.open(str(path), "wb") as output:
                output.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
                output.writeframes((np.clip(audio, -.999, .999)*32767).astype("<i2").tobytes())
            sample.update(status="complete_not_reviewed", audio_path=str(path),
                duration_seconds=round(duration, 3), generation_seconds=round(time.monotonic()-began, 3),
                audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                pcm_format="PCM16_mono_24000Hz", finite_samples=True, nonsilent=True,
                accent_verified_for_this_output=False, voice_identity_verified_for_this_output=False)
            save()
            print(json.dumps({"sample_ready": sample}), flush=True)
        result["status"] = "complete_audio_not_reviewed"
        save()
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
        raise RuntimeError("Existing isolated environment/unchanged reference is unavailable")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_prosody_"+uuid4().hex[:8]
    destination = ROOT/"experiments"/stamp
    destination.mkdir(parents=True, exist_ok=False)
    paths = alias_runtime(destination, inference_yaml=True)
    spec_path = destination/"spec.json"
    spec_path.write_text(json.dumps({"destination": str(destination), "runtime_paths": paths}, indent=2), encoding="utf-8")
    manifest = {"trial": "native_zero_shot_prosody_preserving_reference", "runtime_paths": paths,
        "reference_sha256": REFERENCE_SHA, "reference_text": REFERENCE_TEXT, "spoken_words": SPOKEN_WORDS,
        "candidates": CANDIDATES, "source_commit": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "model_commit": "29e01c4e8d000f4bcd70751be16fa94bf3d85a18", "status": "running",
        "api_calls": 0, "new_downloads": False, "played": False, "production_cache_published": False}
    manifest_path = destination/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "native_prosody_started", "manifest": str(manifest_path)}), flush=True)
    began = time.monotonic()
    with (destination/"runtime.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([str(PYTHON), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()), "--worker", str(spec_path)],
            stdout=output, stderr=subprocess.STDOUT, cwd=str(PROJECT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            code = process.wait(timeout=600)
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
    manifest["reference_unchanged"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path), "result": manifest.get("result")}), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
