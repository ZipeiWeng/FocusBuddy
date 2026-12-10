"""Bounded offline CosyVoice3 reference-conditioned British-instruction audition.

No playback, recording, cloud calls, or production-cache publication. The
accent and similarity remain unverified until a person listens to the outputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import difflib
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import wave

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path

ROOT = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice_british")
PYTHON = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "focusbuddy_cosyvoice3_british_20261208/Scripts/python.exe"
REFERENCE = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice/cosyvoice3_05b_en_natural_official.wav")
REFERENCE_SHA = "d61637c1c59c1c926e31d8b2a6be8bdcdbfa72488d57b4d5ee60492bda94ae2c"
TEXT = "Could you pass the glass of water? The camera is beside the computer."
INSTRUCTIONS = {
    "control": "You are a helpful assistant.<|endofprompt|>",
    "british": "You are a helpful assistant. Speak with a natural standard British English accent, with non-rhotic pronunciation and British vowels. Keep the reference speaker's vocal identity and speak conversationally.<|endofprompt|>",
}


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "control", "british"), default="both")
    parser.add_argument("--timeout", type=int, default=300, choices=range(30, 301), metavar="30..300")
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--inference-yaml", action="store_true", help="Remove unused training config only, saving a diff")
    parser.add_argument("--prepare-only", action="store_true", help="Create local aliases; do not import models")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def alias_runtime(destination, inference_yaml):
    vendor = ROOT / "vendor/CosyVoice"
    if not (vendor / ".focusbuddy_source.json").is_file():
        raise RuntimeError("Pinned official source download is incomplete")
    if not (vendor / "third_party/Matcha-TTS/.focusbuddy_source.json").is_file():
        raise RuntimeError("Pinned official Matcha source is incomplete")
    runtime = Path(tempfile.mkdtemp(prefix="fb_cosy3_british_"))
    runtime_source = runtime / "CosyVoice"
    # A separate code copy permits recorded CPU compatibility patches without
    # modifying the downloaded official source or any Camera implementation.
    shutil.copytree(str(vendor), runtime_source)
    load_helper = runtime_source / "cosyvoice/utils/file_utils.py"
    original_helper = load_helper.read_text(encoding="utf-8")
    expected = "    speech, sample_rate = torchaudio.load(wav, backend='soundfile')"
    if original_helper.count(expected) != 1:
        raise RuntimeError("Unexpected original audio loading helper")
    adjusted_helper = original_helper.replace(expected,
        "    import soundfile as sf\n"
        "    waveform, sample_rate = sf.read(wav, dtype='float32', always_2d=True)\n"
        "    speech = torch.from_numpy(waveform.T.copy())")
    load_helper.write_text(adjusted_helper, encoding="utf-8")
    (destination / "audio_loading_compatibility.diff").write_text("".join(difflib.unified_diff(
        original_helper.splitlines(True), adjusted_helper.splitlines(True),
        fromfile="official/cosyvoice/utils/file_utils.py", tofile="experiment/cosyvoice/utils/file_utils.py")), encoding="utf-8")
    matcha_init = runtime_source / "third_party/Matcha-TTS/matcha/utils/__init__.py"
    matcha_logger = runtime_source / "third_party/Matcha-TTS/matcha/utils/pylogger.py"
    logger_old = matcha_logger.read_text(encoding="utf-8")
    logger_import = "from lightning.pytorch.utilities import rank_zero_only"
    if logger_old.count(logger_import) != 1:
        raise RuntimeError("Unexpected original Matcha logging import")
    logger_new = logger_old.replace(logger_import,
        "# Single-process CPU inference: retain standard Python logging.\n"
        "def rank_zero_only(function):\n    return function")
    logging_diffs = []
    for target, revised in ((matcha_init, "from matcha.utils.pylogger import get_pylogger\n"),
                            (matcha_logger, logger_new)):
        previous = target.read_text(encoding="utf-8")
        target.write_text(revised, encoding="utf-8")
        relative = str(target.relative_to(runtime_source)).replace("\\", "/")
        logging_diffs.append("".join(difflib.unified_diff(previous.splitlines(True), revised.splitlines(True),
            fromfile="official/"+relative, tofile="experiment/"+relative)))
    (destination / "training_logging_import_compatibility.diff").write_text("\n".join(logging_diffs), encoding="utf-8")
    runtime_reference = runtime / "reference.wav"
    os.link(REFERENCE, runtime_reference)
    runtime_model = runtime / "model"
    runtime_model.mkdir()
    for source in (ROOT / "model").rglob("*"):
        if source.is_file() and ".partial_" not in source.name:
            target = runtime_model / source.relative_to(ROOT / "model")
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.name == "cosyvoice3.yaml":
                original = source.read_text(encoding="utf-8")
                prepared = original
                if inference_yaml:
                    def block(begin, end):
                        return original[original.index(begin):original.index(end)]
                    prepared = (original[:original.index("# gan related module")]
                        + "\n# Inference-only aliases: model definitions above are unchanged.\n"
                        + block("get_tokenizer:", "tokenize:")
                        + block("feat_extractor:", "compute_fbank:"))
                    patch = "".join(difflib.unified_diff(original.splitlines(True), prepared.splitlines(True),
                        fromfile="official/cosyvoice3.yaml", tofile="experiment/cosyvoice3.yaml"))
                    (destination / "inference_yaml.diff").write_text(patch, encoding="utf-8")
                target.write_text(prepared, encoding="utf-8")
            else:
                os.link(source, target)
    result = {"source": str(runtime_source), "model": str(runtime_model), "reference": str(runtime_reference),
        "method": "copied_source_and_same_volume_model_hardlinks", "inference_only_yaml": inference_yaml}
    (destination / "runtime_paths.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    result_path = local_path(Path(spec["result_path"]))
    result = {"mode": spec["mode"], "text": spec["text"], "instruction": spec["instruction"],
        "reference_sha256": REFERENCE_SHA, "seed": 303, "threads": spec["threads"],
        "british_accent_verified": False, "reference_similarity_verified": False,
        "api_calls": 0, "audio_uploaded": False, "microphone_used": False, "played": False,
        "production_cache_published": False, "status": "initializing"}
    def save():
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    save()
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(spec["threads"])
    os.environ["MKL_NUM_THREADS"] = str(spec["threads"])
    sys.path[:0] = [spec["source"], str(Path(spec["source"]) / "third_party/Matcha-TTS")]
    try:
        import numpy as np
        import torch
        torch.set_num_threads(spec["threads"])
        from cosyvoice.cli.cosyvoice import AutoModel
        began = time.monotonic()
        model = AutoModel(model_dir=spec["model"], load_trt=False, load_vllm=False, fp16=False)
        result.update(status="generating", model_load_seconds=round(time.monotonic()-began, 3),
            device=str(model.model.device), model_sample_rate=model.sample_rate)
        save()
        torch.manual_seed(303)
        np.random.seed(303)
        random.seed(303)
        began = time.monotonic()
        with torch.inference_mode():
            chunks = [output["tts_speech"].detach().cpu().numpy().reshape(-1)
                for output in model.inference_instruct2(spec["text"], spec["instruction"], spec["reference"],
                    stream=False, speed=1.0, text_frontend=False)]
        audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
        if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
            raise RuntimeError("No valid nonsilent audio returned")
        encoded = (np.clip(audio, -.999, .999)*32767).astype("<i2")
        output_path = local_path(Path(spec["audio_path"]))
        with wave.open(str(output_path), "wb") as stream:
            stream.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
            stream.writeframes(encoded.tobytes())
        result.update(status="complete", audio_path=str(output_path), duration_seconds=round(len(audio)/model.sample_rate, 3),
            generation_seconds=round(time.monotonic()-began, 3), audio_sha256=hashlib.sha256(output_path.read_bytes()).hexdigest())
        save()
        print(json.dumps(result), flush=True)
        return 0
    except Exception as error:
        result.update(status="error", error_type=type(error).__name__, error=str(error))
        save()
        raise


def main():
    options = arguments()
    if options.worker:
        return worker(options.worker)
    if not PYTHON.is_file():
        raise RuntimeError("Isolated CosyVoice3 CPU environment is not ready")
    if hashlib.sha256(REFERENCE.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError("Selected original voice reference has changed")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    destination = ROOT / "experiments" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    paths = alias_runtime(destination, options.inference_yaml)
    manifest = {"experiment": "same_reference_same_text_control_vs_british_instruction",
        "reference_sha256": REFERENCE_SHA, "text": TEXT, "source_commit": "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc",
        "model_repository": "FunAudioLLM/Fun-CosyVoice3-0.5B-2512", "model_commit": "29e01c4e8d000f4bcd70751be16fa94bf3d85a18",
        "runtime_paths": paths, "api_calls": 0, "private_uploads": False, "played": False,
        "accent_verified": False, "voice_similarity_requires_user_review": True,
        "commercial_reference_rights_asserted": False, "samples": [], "status": "prepared"}
    environment_report = PYTHON.parent.parent / "environment_report.json"
    if environment_report.is_file():
        manifest["environment"] = json.loads(environment_report.read_bytes())
    manifest_path = destination / "manifest.json"
    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save()
    if options.prepare_only:
        print(json.dumps({"status": "prepared_no_model_loaded", "manifest": str(manifest_path), "paths": paths}))
        return 0
    modes = ("control", "british") if options.mode == "both" else (options.mode,)
    for mode in modes:
        spec = {**paths, "threads": options.threads, "text": TEXT, "instruction": INSTRUCTIONS[mode], "mode": mode,
            "result_path": str(destination / (mode+"_result.json")), "audio_path": str(destination / (mode+".wav"))}
        spec_path = destination / (mode+"_spec.json")
        spec_path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
        started = time.monotonic()
        log = destination / (mode+"_runtime.log")
        with log.open("w", encoding="utf-8") as output:
            process = subprocess.Popen([str(PYTHON), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()), "--worker", str(spec_path)],
                stdout=output, stderr=subprocess.STDOUT, cwd=str(PROJECT), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                code = process.wait(timeout=options.timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code = -1
        sample = {"mode": mode, "exit_code": code, "elapsed_seconds": round(time.monotonic()-started, 3), "runtime_log": str(log)}
        result_path = local_path(Path(spec["result_path"]))
        if result_path.is_file():
            sample.update(json.loads(result_path.read_bytes()))
        if code == -1:
            sample.update(status="timeout", timeout_seconds=options.timeout)
        manifest["samples"].append(sample)
        save()
        print(json.dumps({"sample": sample, "manifest": str(manifest_path)}), flush=True)
        if code != 0:
            manifest["status"] = "stopped_after_failure"
            save()
            return 1
    manifest["status"] = "complete_audio_not_reviewed"
    save()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
