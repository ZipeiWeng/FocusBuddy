"""Prepare the user's final warm-B native voice, without replacing active profile.

v2 keeps original reference text/speech and the accepted warm system prefix.
No DSP/tempo change, downloads, playback, microphone or external inference.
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

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from scripts.prepare_cosyvoice_native import check_wav

NATIVE_ROOT = PROJECT/"data/Camera/voice_profiles/cosyvoice_native"
ROOT = NATIVE_ROOT/"warm_v2"
PROFILE_ID = "cosyvoice-native"
PROFILE_VERSION = "cosyvoice_native_warm_v2"
REFERENCE = PROJECT/"data/Camera/voice_demos/cosyvoice/cosyvoice3_05b_en_natural_official.wav"
REFERENCE_SHA = "d61637c1c59c1c926e31d8b2a6be8bdcdbfa72488d57b4d5ee60492bda94ae2c"
REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
SYSTEM_PREFIX = "You are a helpful assistant. Speak in a warm, cheerful, playfully curious tone."
PROMPT_TEXT = SYSTEM_PREFIX+"<|endofprompt|>"+REFERENCE_TEXT
MODEL_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
MODEL_COMMIT = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
SOURCE_COMMIT = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"
STYLE_EXAMPLE = PROJECT/"data/Camera/voice_demos/cosyvoice_british/experiments/20261208T212513Z_long_warm_2078ff75/b_warm_prefix_long.wav"
STYLE_SHA = "f539a89689774c94b90b9a67c941b1482b6f217b27a5ee7ee495a5478376e8bb"
SHORT_BASELINE = PROJECT/"data/Camera/voice_demos/cosyvoice_british/experiments/20261208T212031Z_prosody_799e2df4/b_warm_prefix.wav"
SHORT_SHA = "f61ccff3ff27f06834fee8f8f160d64c6183a36d9896e943a921df2de0d98d0d"
PHRASES = ("Is that a speaker?", "Is that a phone?", "Is that a camera?", "Is that a monitor?",
    "Is that a circuit board?", "Which one do you mean?", "I mean the one in the yellow box. Is that a speaker?")
RHYTHM = {"method": "none", "tempo": 1.0, "preserve_pitch": True}


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]


def initialize(root):
    for source, expected in ((REFERENCE, REFERENCE_SHA), (STYLE_EXAMPLE, STYLE_SHA), (SHORT_BASELINE, SHORT_SHA)):
        if hashlib.sha256(local_path(source).read_bytes()).hexdigest() != expected:
            raise ValueError("Final selected voice source checksum differs")
    profile = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION, "display_name": "CosyVoice Native Warm B",
        "reference_audio": "reference.wav", "reference_sha256": REFERENCE_SHA, "reference_text": REFERENCE_TEXT,
        "system_prefix": SYSTEM_PREFIX, "prompt_text": PROMPT_TEXT, "supported_languages": ["en-US"],
        "spoken_accent": "en-GB", "reference_accent": "en-GB", "locale_key_is_not_accent_instruction": True,
        "british_accent_verified": True, "accent_verification_source": "user_final_accepted_warm_B_original_reference",
        "accepted_style_example": str(STYLE_EXAMPLE.relative_to(PROJECT)), "accepted_style_example_sha256": STYLE_SHA,
        "accepted_style_sha256": STYLE_SHA, "user_final_choice": "就这个旧版本吧，英文版就定这个",
        "matching_short_baseline": str(SHORT_BASELINE.relative_to(PROJECT)), "matching_short_baseline_sha256": SHORT_SHA,
        "new_phrases_individually_reviewed": False, "cache_directory": "cache", "generation_model": MODEL_REPO,
        "generation_model_commit": MODEL_COMMIT, "generation_engine": "native_CosyVoice3_inference_zero_shot",
        "reference_text_and_speech_tokens_preserved": True, "rhythm_postprocess": RHYTHM,
        "creature_calls_enabled": False, "reference_commercial_rights_asserted": False}
    root.mkdir(parents=True, exist_ok=True)
    profile_path = root/"profile.json"
    if profile_path.exists():
        existing = json.loads(profile_path.read_bytes())
        for key in ("profile_id", "profile_version", "reference_sha256", "system_prefix", "prompt_text", "rhythm_postprocess", "accepted_style_example_sha256"):
            if existing.get(key) != profile[key]:
                raise ValueError("Existing warm-v2 recipe differs: "+key)
        profile = existing
    else:
        with profile_path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(profile, ensure_ascii=False, indent=2))
    reference = root/"reference.wav"
    if reference.exists():
        if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_SHA:
            raise ValueError("Existing staged reference differs")
    else:
        with reference.open("xb") as output:
            output.write(local_path(REFERENCE).read_bytes())
    return profile


def key_for(text):
    return hashlib.sha256(json.dumps({"text": text, "profile_id": PROFILE_ID, "version": PROFILE_VERSION,
        "reference_sha256": REFERENCE_SHA, "actual_prompt": PROMPT_TEXT, "model_commit": MODEL_COMMIT,
        "speed": 1.0, "rhythm": RHYTHM, "seed_after_model_init": 303}, sort_keys=True).encode()).hexdigest()


def read_raw(root, text):
    folder = root/"raw"/key_for(text)
    if not (folder/"metadata.json").is_file():
        return None
    record = json.loads((folder/"metadata.json").read_bytes())
    data = (folder/"audio.wav").read_bytes()
    expected = {"text": text, "profile_version": PROFILE_VERSION, "prompt_text": PROMPT_TEXT,
        "reference_sha256": REFERENCE_SHA, "model_commit": MODEL_COMMIT, "rhythm_postprocess": RHYTHM}
    if any(record.get(k) != v for k, v in expected.items()) or hashlib.sha256(data).hexdigest() != record.get("audio_sha256"):
        raise ValueError("Existing warm raw voice identity/hash differs")
    check_wav(data)
    return record, data


def save_raw(root, text, data, provenance):
    duration = check_wav(data)
    folder = root/"raw"/key_for(text)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"audio.wav").open("xb") as output:
        output.write(data)
    record = {"text": text, "language": "en-US", "spoken_accent": "en-GB", "profile_id": PROFILE_ID,
        "profile_version": PROFILE_VERSION, "reference_sha256": REFERENCE_SHA, "system_prefix": SYSTEM_PREFIX,
        "prompt_text": PROMPT_TEXT, "model_commit": MODEL_COMMIT, "audio_path": str(folder/"audio.wav"),
        "audio_sha256": hashlib.sha256(data).hexdigest(), "duration_seconds": duration,
        "rhythm_postprocess": RHYTHM, "speed": 1.0, "status": "raw_ready", "api_calls": 0,
        "method": "native_CosyVoice3_inference_zero_shot", "reference_text_and_speech_tokens_preserved": True,
        "played": False, **provenance}
    (folder/"metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    root, manifest_path = local_path(Path(spec["root"])), local_path(Path(spec["manifest"]))
    report, paths = json.loads(manifest_path.read_bytes()), spec["runtime_paths"]
    def save():
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    sys.path[:0] = [paths["source"], str(Path(paths["source"])/"third_party/Matcha-TTS")]
    try:
        import io
        import numpy as np
        import torch
        from cosyvoice.cli.cosyvoice import AutoModel
        torch.set_num_threads(4)
        began = time.monotonic()
        model = AutoModel(model_dir=paths["model"], load_trt=False, load_vllm=False, fp16=False)
        report.update(status="generating", model_load_seconds=round(time.monotonic()-began, 3))
        save()
        for text in spec["pending"]:
            torch.manual_seed(303)
            np.random.seed(303)
            random.seed(303)
            began = time.monotonic()
            with torch.inference_mode():
                chunks = [part["tts_speech"].detach().cpu().numpy().reshape(-1)
                    for part in model.inference_zero_shot(text, PROMPT_TEXT, paths["reference"],
                        stream=False, speed=1.0, text_frontend=False)]
            audio = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)
            if not audio.size or not np.isfinite(audio).all() or float(np.max(np.abs(audio))) < .0001:
                raise RuntimeError("Warm native synthesis returned invalid/silent audio")
            payload = io.BytesIO()
            with wave.open(payload, "wb") as output:
                output.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
                output.writeframes((np.clip(audio, -.999, .999)*32767).astype("<i2").tobytes())
            record = save_raw(root, text, payload.getvalue(), {"generation_seconds": round(time.monotonic()-began, 3),
                "matching_short_baseline_reused": False, "new_phrase_audition_pending": True,
                "seed_reset_after_model_init": 303, "threads": 4, "finite_samples": True, "nonsilent": True})
            report["phrases"].append(record)
            save()
            print(json.dumps({"warm_raw_ready": record}), flush=True)
        report["status"] = "raw_ready"
        save()
        return 0
    except Exception as error:
        report.update(status="error", error_type=type(error).__name__, error=str(error))
        save()
        raise


def publish(root, profile, manifest_path):
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    speaker = CachedVoiceSpeaker(cache_root=local_path(NATIVE_ROOT)/"cache", profile_id=PROFILE_ID,
        profile_root=local_path(NATIVE_ROOT), profile=profile)
    encoded = manifest_path.read_bytes()
    report = json.loads(encoded)
    if report.get("status") != "raw_ready" or report.get("profile_version") != PROFILE_VERSION or report.get("prompt_text") != PROMPT_TEXT:
        raise ValueError("Warm native staging recipe is incomplete/different")
    records = [read_raw(root, row["text"]) for row in report["phrases"]]
    if not records or any(row is None for row in records):
        raise ValueError("Complete warm raw audio is required")
    results = []
    for record, data in records:
        result = speaker.publish(record["text"], "en-US", data, provenance={"method": record["method"],
            "model_repository": MODEL_REPO, "model_commit": MODEL_COMMIT, "source_commit": SOURCE_COMMIT,
            "prompt_text": PROMPT_TEXT, "system_prefix": SYSTEM_PREFIX, "reference_sha256": REFERENCE_SHA,
            "reference_text_and_speech_tokens_preserved": True, "speed": 1.0, "rhythm_postprocess": RHYTHM,
            "raw_audio_sha256": record["audio_sha256"], "raw_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
            "accepted_style_example": profile["accepted_style_example"], "accepted_style_example_sha256": STYLE_SHA,
            "new_phrase_audition_pending": record.get("new_phrase_audition_pending", True),
            "api_calls": 0, "played": False, "reference_commercial_rights_asserted": False})
        results.append({"text": record["text"], "publication": result})
    complete = all(row["publication"].get("status") in ("published", "already_published") for row in results)
    audit = {"status": "complete" if complete else "partial_failure", "profile_version": PROFILE_VERSION,
        "staged_profile_path": str(root/"profile.json"), "source_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "results": results, "raw_audio_preserved": True, "active_profile_replaced": False,
        "model_loaded_by_publication": False, "api_calls": 0, "played": False}
    path = manifest_path.parent/("publication_"+stamp()+".json")
    path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps({"status": audit["status"], "audit": str(path), "ready": sum(row["publication"].get("status") in ("published", "already_published") for row in results),
        "staged_profile": str(root/"profile.json"), "active_profile_replaced": False}), flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", default=[])
    parser.add_argument("--preset", choices=("common",))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    phrases = list(dict.fromkeys(list(PHRASES if args.preset == "common" else ())+args.text))
    if not phrases or len(phrases)>128 or any(not isinstance(t,str) or not 1<=len(t)<=240 or t!=t.strip() or any(ord(c)<32 for c in t) for t in phrases):
        raise ValueError("Select common preset or exact printable --text phrases")
    if args.dry_run:
        print(json.dumps({"profile_version": PROFILE_VERSION, "phrases": phrases, "prompt_text": PROMPT_TEXT,
            "rhythm_postprocess": RHYTHM, "loads_model": False, "writes_audio": False, "api_calls": 0}))
        return 0
    root = local_path(ROOT)
    profile = initialize(root)
    active_profile = local_path(NATIVE_ROOT)/"profile.json"
    active_before = hashlib.sha256(active_profile.read_bytes()).hexdigest()
    destination = root/"preparations"/stamp()
    destination.mkdir(parents=True, exist_ok=False)
    with (destination/"previous_active_profile.json").open("xb") as output:
        output.write(active_profile.read_bytes())
    manifest_path = destination/"manifest.json"
    report = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION, "prompt_text": PROMPT_TEXT,
        "system_prefix": SYSTEM_PREFIX, "reference_sha256": REFERENCE_SHA, "model_commit": MODEL_COMMIT,
        "accepted_style_example_sha256": STYLE_SHA, "rhythm_postprocess": RHYTHM,
        "active_profile_sha256_before": active_before, "status": "preparing", "api_calls": 0, "played": False,
        "new_downloads": False, "phrases": []}
    pending = []
    for text in phrases:
        found = read_raw(root,text)
        if found:
            report["phrases"].append({**found[0], "reused_existing_raw": True})
        elif text==PHRASES[0]:
            report["phrases"].append(save_raw(root,text,local_path(SHORT_BASELINE).read_bytes(),
                {"matching_short_baseline_reused": True, "matching_short_baseline_sha256": SHORT_SHA,
                 "generation_seconds": 0, "new_phrase_audition_pending": False}))
        else:
            pending.append(text)
    manifest_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    if pending:
        helper = PROJECT/"tmp/cosyvoice_british/run_experiment.py"
        if not helper.is_file():
            raise RuntimeError("Existing local native CosyVoice helper missing; no automatic download")
        from tmp.cosyvoice_british.run_experiment import alias_runtime, PYTHON
        if not PYTHON.is_file():
            raise RuntimeError("Existing native CosyVoice environment missing; no automatic install")
        paths = alias_runtime(destination,inference_yaml=True)
        spec_path = destination/"spec.json"
        spec_path.write_text(json.dumps({"root":str(root),"manifest":str(manifest_path),"pending":pending,"runtime_paths":paths},indent=2),encoding="utf-8")
        print(json.dumps({"status":"warm_v2_generation_started","pending":len(pending),"manifest":str(manifest_path),"active_profile_replaced":False}),flush=True)
        began=time.monotonic()
        with (destination/"runtime.log").open("w",encoding="utf-8") as output:
            process=subprocess.Popen([str(PYTHON),"-X","utf8","-u","-B",str(Path(__file__).resolve()),"--worker",str(spec_path)],stdout=output,stderr=subprocess.STDOUT,
                cwd=str(PROJECT),creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            try:
                code=process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                process.kill(); process.wait(); code=-1
        report=json.loads(manifest_path.read_bytes())
        report.update(exit_code=code,elapsed_seconds=round(time.monotonic()-began,3))
        if code!=0:
            report["status"]="timeout" if code==-1 else "error"
        manifest_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
        if code!=0:
            return 1
    else:
        report.update(status="raw_ready",model_loaded=False)
        manifest_path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    result=publish(root,profile,manifest_path)
    if hashlib.sha256(active_profile.read_bytes()).hexdigest()!=active_before:
        raise RuntimeError("Active profile changed during staging; inspect before activating")
    return result


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError,RuntimeError,ValueError,KeyError,ImportError) as error:
        print("Warm native voice preparation failed: "+str(error),file=sys.stderr,flush=True)
        raise SystemExit(1)
