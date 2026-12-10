"""One offline native CosyVoice3 voice-conversion audition; never publication.

Use the existing British Lily speech as the source phonetic/prosodic signal,
and the user's selected CosyVoice sample as the target speaker reference.
The output's accent and identity must still be judged by the user.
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

SOURCE = local_path(PROJECT / "data/Camera/voice_demos/kokoro_british/bf_lily_sample.wav")
SOURCE_SHA = "e0919d477f68b4fda1b3bff51295f2becec8548a1426335f77afe2bb8c31ad1c"
SOURCE_TEXT = "Life is like a box of chocolates. You never know what you're gonna get."


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    result_path = local_path(Path(spec["result_path"]))
    result = {"status": "initializing", "method": "native_CosyVoice3_inference_vc",
        "source_text": SOURCE_TEXT, "source_sha256": SOURCE_SHA,
        "target_reference_sha256": REFERENCE_SHA, "source_accent": "British_Kokoro_bf_lily",
        "output_accent_verified": False, "target_identity_verified": False,
        "seed": 303, "threads": 4, "api_calls": 0, "microphone_used": False,
        "audio_uploaded": False, "played": False, "production_cache_published": False}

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
        for filename, expected in ((spec["source_audio"], SOURCE_SHA), (spec["reference"], REFERENCE_SHA)):
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != expected:
                raise ValueError("Audition input checksum differs")
        began = time.monotonic()
        model = AutoModel(model_dir=spec["model"], load_trt=False, load_vllm=False, fp16=False)
        result.update(status="converting", model_load_seconds=round(time.monotonic()-began, 3),
            device=str(model.model.device), model_sample_rate=model.sample_rate,
            llm_bypassed_by_native_vc=True)
        save()
        began = time.monotonic()
        with torch.inference_mode():
            chunks = [item["tts_speech"].detach().cpu().numpy().reshape(-1)
                for item in model.inference_vc(spec["source_audio"], spec["reference"], stream=False, speed=1.0)]
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
            raise RuntimeError("Native voice conversion returned invalid or silent audio")
        duration = len(audio)/model.sample_rate
        if model.sample_rate != 24000 or not .5 <= duration <= 15:
            raise RuntimeError("Unexpected output format or duration")
        encoded = (np.clip(audio, -.999, .999)*32767).astype("<i2")
        output = local_path(Path(spec["audio_path"]))
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
            stream.writeframes(encoded.tobytes())
        result.update(status="complete_audio_not_reviewed", audio_path=str(output),
            duration_seconds=round(duration, 3), conversion_seconds=round(time.monotonic()-began, 3),
            output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
            finite_samples=True, nonsilent=True, pcm_format="PCM16_mono_24000Hz",
            peak_normalized=round(float(np.max(np.abs(audio))), 6))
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
    if not PYTHON.is_file():
        raise RuntimeError("Existing isolated CosyVoice3 environment is missing")
    for path, expected in ((SOURCE, SOURCE_SHA), (REFERENCE, REFERENCE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Original source/reference checksum differs")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_vc_"+uuid4().hex[:8]
    destination = ROOT / "experiments" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    runtime = alias_runtime(destination, inference_yaml=True)
    source_alias = Path(runtime["source"]).parent / "british_source_lily.wav"
    os.link(SOURCE, source_alias)
    spec = {**runtime, "source_audio": str(source_alias), "result_path": str(destination/"result.json"),
        "audio_path": str(destination/"cosyvoice_lily_vc.wav")}
    spec_path = destination/"spec.json"
    spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    manifest = {"trial": "one_native_voice_conversion_British_source_to_selected_Cosy_reference",
        "source_audio": str(SOURCE), "source_sha256": SOURCE_SHA, "source_text": SOURCE_TEXT,
        "target_reference": str(REFERENCE), "target_reference_sha256": REFERENCE_SHA,
        "not_same_text_as_previous_glass_water_trial": True, "runtime_paths": runtime,
        "source_commit": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "model_commit": "29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
        "source_and_target_identity_require_user_review": True, "api_calls": 0, "new_downloads": False,
        "played": False, "production_cache_published": False, "status": "running"}
    manifest_path = destination/"manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "native_vc_started", "manifest": str(manifest_path)}), flush=True)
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
    for path, expected in ((SOURCE, SOURCE_SHA), (REFERENCE, REFERENCE_SHA)):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Original input changed during the trial")
    manifest["original_inputs_unchanged"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": manifest["status"], "manifest": str(manifest_path), "result": manifest.get("result")}), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
