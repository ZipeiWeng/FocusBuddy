"""Prepare raw native CosyVoice3 phrases offline, without playback/publication.

The accepted baseline uses native zero-shot reference text AND reference speech.
ASR/cache locale en-US is only an interoperability key; spoken accent is en-GB.
The 1.04 pitch-preserving rhythm transform is applied separately at publication.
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

ROOT = PROJECT / "data/Camera/voice_profiles/cosyvoice_native"
PROFILE_ID = "cosyvoice-native"
PROFILE_VERSION = "cosyvoice_native_reference_v1"
REFERENCE_SOURCE = PROJECT / "data/Camera/voice_demos/cosyvoice/cosyvoice3_05b_en_natural_official.wav"
REFERENCE_SHA = "d61637c1c59c1c926e31d8b2a6be8bdcdbfa72488d57b4d5ee60492bda94ae2c"
REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
PROMPT_TEXT = "You are a helpful assistant.<|endofprompt|>" + REFERENCE_TEXT
MODEL_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
MODEL_COMMIT = "29e01c4e8d000f4bcd70751be16fa94bf3d85a18"
SOURCE_COMMIT = "074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc"
BASELINE = PROJECT / "data/Camera/voice_demos/cosyvoice_british/experiments/20261208T205309Z_reference_clone_a02359fd/original_reference_speaker_question.wav"
BASELINE_SHA = "49987886a6296e958fa8b87bf0c097751fd2c168fe35d2d98569979d53df137e"
PHRASES = ("Is that a speaker?", "Is that a phone?", "Is that a camera?", "Is that a monitor?",
    "Is that a circuit board?", "Which one do you mean?",
    "I mean the one in the yellow box. Is that a speaker?")
RHYTHM = {"method": "ffmpeg_atempo", "tempo": 1.04, "preserve_pitch": True}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", default=[])
    parser.add_argument("--preset", choices=("common",))
    parser.add_argument("--phrases-file", type=Path)
    parser.add_argument("--publish-staging", type=Path, help="Publish existing raw phrases with fixed 1.04 rhythm; no synthesis")
    parser.add_argument("--ffmpeg", type=Path, help="Explicit existing local FFmpeg executable for publication")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def selected_phrases(args):
    values = list(PHRASES if args.preset == "common" else ()) + args.text
    if args.phrases_file:
        content = local_path(args.phrases_file.resolve()).read_text(encoding="utf-8-sig")
        additional = json.loads(content) if content.lstrip().startswith("[") else content.splitlines()
        if not isinstance(additional, list):
            raise ValueError("Phrases file must be a JSON list or one phrase per line")
        values += additional
    if not values or len(values) > 128:
        raise ValueError("Select --preset common or provide 1–128 --text/file phrases")
    for value in values:
        if (not isinstance(value, str) or not 1 <= len(value) <= 240 or value != value.strip()
                or any(ord(character) < 32 for character in value)):
            raise ValueError("Each exact phrase must contain 1–240 printable characters")
    return list(dict.fromkeys(values))


def check_wav(data):
    import io
    with wave.open(io.BytesIO(data), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
            raise ValueError("Raw voice must be PCM16 mono 24 kHz")
        duration = audio.getnframes()/audio.getframerate()
        if not .2 <= duration <= 7.5:
            raise ValueError("Raw voice duration exceeds the 7.5-second runtime limit")
    return duration


def initialize(root):
    source = local_path(REFERENCE_SOURCE)
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA:
        raise ValueError("Original user-selected reference differs")
    profile = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION,
        "display_name": "CosyVoice Native original reference", "reference_audio": "reference.wav",
        "reference_sha256": REFERENCE_SHA, "reference_text": REFERENCE_TEXT,
        "supported_languages": ["en-US"], "spoken_accent": "en-GB", "reference_accent": "en-GB",
        "locale_key_is_not_accent_instruction": True, "british_accent_verified": True,
        "accent_verification_source": "user_confirmed_original_reference_and_accepted_native_zero_shot_baseline",
        "user_accepted_baseline": str(BASELINE.relative_to(PROJECT)), "baseline_sha256": BASELINE_SHA,
        "new_phrases_individually_reviewed": False, "cache_directory": "cache",
        "generation_model": MODEL_REPO, "generation_model_commit": MODEL_COMMIT,
        "generation_engine": "native_CosyVoice3_inference_zero_shot",
        "reference_text_and_speech_tokens_preserved": True, "rhythm_postprocess": RHYTHM,
        "creature_calls_enabled": False, "reference_commercial_rights_asserted": False}
    root.mkdir(parents=True, exist_ok=True)
    target = root/"reference.wav"
    if target.exists():
        if hashlib.sha256(target.read_bytes()).hexdigest() != REFERENCE_SHA:
            raise ValueError("Existing native reference differs; refusing overwrite")
    else:
        with target.open("xb") as output:
            output.write(raw)
    profile_path = root/"profile.json"
    if profile_path.is_file():
        existing = json.loads(profile_path.read_bytes())
        for key in ("profile_id", "profile_version", "reference_sha256", "supported_languages", "rhythm_postprocess"):
            if existing.get(key) != profile[key]:
                raise ValueError("Existing native profile identity differs: "+key)
    else:
        with profile_path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(profile, indent=2))


def raw_key(text):
    identity = {"text": text, "profile": PROFILE_ID, "version": PROFILE_VERSION,
        "reference_sha256": REFERENCE_SHA, "prompt_text": PROMPT_TEXT,
        "model_commit": MODEL_COMMIT, "method": "native_zero_shot", "seed": 303}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_raw(root, text):
    folder = root/"raw"/raw_key(text)
    metadata_path = folder/"metadata.json"
    if not metadata_path.is_file():
        return None
    record = json.loads(metadata_path.read_bytes())
    data = (folder/"audio.wav").read_bytes()
    if record.get("text") != text or record.get("reference_sha256") != REFERENCE_SHA or hashlib.sha256(data).hexdigest() != record.get("audio_sha256"):
        raise ValueError("Existing raw native audio identity/hash differs")
    check_wav(data)
    return record


def save_raw(root, text, data, provenance):
    duration = check_wav(data)
    folder = root/"raw"/raw_key(text)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/"audio.wav").open("xb") as output:
        output.write(data)
    record = {"text": text, "language": "en-US", "spoken_accent": "en-GB", "raw_key": raw_key(text),
        "audio_path": str(folder/"audio.wav"), "duration_seconds": duration,
        "audio_sha256": hashlib.sha256(data).hexdigest(), "reference_sha256": REFERENCE_SHA,
        "prompt_text": PROMPT_TEXT, "method": "native_CosyVoice3_inference_zero_shot",
        "model_commit": MODEL_COMMIT, "profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION,
        "status": "raw_ready_not_published", "rhythm_applied": False, "published": False,
        "api_calls": 0, "played": False, **provenance}
    (folder/"metadata.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def worker(spec_path):
    spec = json.loads(local_path(spec_path.resolve()).read_bytes())
    root = local_path(Path(spec["profile_root"]))
    manifest_path = local_path(Path(spec["manifest_path"]))
    report = json.loads(manifest_path.read_bytes())
    paths = spec["runtime_paths"]
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "MODELSCOPE_OFFLINE"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    sys.path[:0] = [paths["source"], str(Path(paths["source"])/"third_party/Matcha-TTS")]
    def save():
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        import io
        import numpy as np
        import torch
        from cosyvoice.cli.cosyvoice import AutoModel
        torch.set_num_threads(4)
        began = time.monotonic()
        model = AutoModel(model_dir=paths["model"], load_trt=False, load_vllm=False, fp16=False)
        report.update(model_load_seconds=round(time.monotonic()-began, 3), status="generating")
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
                raise RuntimeError("Native zero-shot returned invalid/silent audio")
            buffer = io.BytesIO()
            with wave.open(buffer, "wb") as output:
                output.setparams((1, 2, model.sample_rate, 0, "NONE", "not compressed"))
                output.writeframes((np.clip(audio, -.999, .999)*32767).astype("<i2").tobytes())
            record = save_raw(root, text, buffer.getvalue(), {"generation_seconds": round(time.monotonic()-began, 3),
                "baseline_reused": False, "phrase_individually_user_reviewed": False,
                "finite_samples": True, "nonsilent": True, "seed": 303, "threads": 4})
            report["phrases"].append(record)
            save()
            print(json.dumps({"raw_phrase_ready": record}), flush=True)
        report["status"] = "raw_ready_awaiting_separate_rhythm_publication"
        save()
        return 0
    except Exception as error:
        report.update(status="error", error_type=type(error).__name__, error=str(error))
        save()
        raise


def publish_staging(args):
    if args.text or args.preset or args.phrases_file or args.dry_run or not args.ffmpeg:
        raise ValueError("Use --publish-staging PATH --ffmpeg PATH without generation/dry-run options")
    root = local_path(ROOT)
    initialize(root)
    manifest_path = local_path(args.publish_staging.resolve())
    if manifest_path.is_dir():
        manifest_path = manifest_path/"manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    staged = json.loads(manifest_bytes)
    identity = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION, "reference_sha256": REFERENCE_SHA,
        "model_repository": MODEL_REPO, "model_commit": MODEL_COMMIT, "prompt_text": PROMPT_TEXT,
        "language": "en-US", "rhythm_postprocess": RHYTHM}
    for key, expected in identity.items():
        if staged.get(key) != expected:
            raise ValueError("Native preparation identity differs: "+key)
    if staged.get("status") not in ("raw_ready_awaiting_separate_rhythm_publication", "all_raw_phrases_already_ready"):
        raise ValueError("Raw preparation is incomplete; refusing publication")
    records, seen = [], set()
    for entry in staged.get("phrases", []):
        text = entry.get("text")
        if not isinstance(text, str) or text in seen:
            raise ValueError("Unique exact raw phrase required")
        seen.add(text)
        record = read_raw(root, text)
        if record is None or record.get("audio_sha256") != entry.get("audio_sha256"):
            raise ValueError("Raw staging audio identity/hash differs")
        raw_identity = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION, "reference_sha256": REFERENCE_SHA,
            "model_commit": MODEL_COMMIT, "prompt_text": PROMPT_TEXT, "method": "native_CosyVoice3_inference_zero_shot"}
        if any(record.get(key) != expected for key, expected in raw_identity.items()):
            raise ValueError("Raw audio is not the selected native zero-shot recipe")
        data = (root/"raw"/raw_key(text)/"audio.wav").read_bytes()
        check_wav(data)
        records.append((record, data))
    if not records:
        raise ValueError("No raw phrases to publish")
    ffmpeg = args.ffmpeg.resolve()
    if not ffmpeg.is_file():
        raise ValueError("Existing local FFmpeg executable required; no automatic download")
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    from data_collection.Camera.voice_rhythm import prepare_question_rhythm
    speaker = CachedVoiceSpeaker(profile_id=PROFILE_ID, profile_root=root)
    results = []
    for record, data in records:
        text = record["text"]
        cached = speaker.resolve(text, "en-US", enable=True, max_duration_seconds=7.5)
        if cached.get("status") == "ready":
            results.append({"text": text, "status": "already_published", "cache_key": cached["cache_key"],
                "duration_seconds": cached["duration_seconds"], "raw_sha256": record["audio_sha256"]})
            continue
        prepared = prepare_question_rhythm(data, tempo=1.04, ffmpeg_path=ffmpeg, timeout_seconds=10.)
        if prepared.get("status") != "prepared":
            results.append({"text": text, "status": "not_published", "reason": prepared.get("reason"),
                "raw_sha256": record["audio_sha256"]})
            continue
        publication = speaker.publish(text, "en-US", prepared["wav_bytes"], provenance={
            "generation_engine": "native_CosyVoice3_inference_zero_shot", "model": MODEL_REPO,
            "model_commit": MODEL_COMMIT, "source_commit": SOURCE_COMMIT, "prompt_text": PROMPT_TEXT,
            "reference_text_and_speech_tokens_preserved": True, "reference_sha256": REFERENCE_SHA,
            "reference_accent": "en-GB", "spoken_accent": "en-GB", "locale_key_is_not_accent_instruction": True,
            "raw_audio_sha256": record["audio_sha256"], "raw_generation_seconds": record.get("generation_seconds"),
            "raw_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "rhythm": prepared["metadata"],
            "phrase_individually_user_reviewed_before_rhythm": record.get("phrase_individually_user_reviewed", False),
            "reference_baseline_user_accepted": True, "rhythm_style_requires_listening": True,
            "api_calls": 0, "new_downloads": False, "demo_commercial_rights_asserted": False})
        results.append({"text": text, "status": publication.get("status"), "publication": publication,
            "rhythm": prepared["metadata"], "raw_sha256": record["audio_sha256"]})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    audit_path = manifest_path.parent/("publication_"+stamp+".json")
    complete = all(row.get("status") in ("published", "already_published") for row in results)
    report = {"status": "complete" if complete else "partial_failure", "profile_id": PROFILE_ID,
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "rhythm_postprocess": RHYTHM,
        "results": results, "raw_audio_preserved": True, "raw_manifest_preserved": True,
        "model_loaded": False, "api_calls": 0, "played": False}
    audit_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "audit": str(audit_path), "phrases": len(results),
        "results": [{key: row[key] for key in ("text", "status", "cache_key", "duration_seconds", "reason") if key in row} for row in results],
        "model_loaded": False, "api_calls": 0, "played": False}), flush=True)
    return 0 if complete else 1


def main():
    args = options()
    if args.worker:
        return worker(args.worker)
    if args.publish_staging:
        return publish_staging(args)
    if args.ffmpeg:
        raise ValueError("--ffmpeg is only used with --publish-staging")
    phrases = selected_phrases(args)
    if args.dry_run:
        print(json.dumps({"phrases": phrases, "profile_id": PROFILE_ID, "language": "en-US", "spoken_accent": "en-GB",
            "model": MODEL_REPO, "raw_only": True, "rhythm_postprocess": RHYTHM, "api_calls": 0,
            "writes_audio": False, "loads_model": False, "production_cache_published": False}))
        return 0
    root = local_path(ROOT)
    initialize(root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid4().hex[:8]
    destination = root/"preparations"/stamp
    destination.mkdir(parents=True, exist_ok=False)
    manifest_path = destination/"manifest.json"
    report = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION, "reference_sha256": REFERENCE_SHA,
        "model_repository": MODEL_REPO, "model_commit": MODEL_COMMIT, "source_commit": SOURCE_COMMIT,
        "prompt_text": PROMPT_TEXT, "language": "en-US", "spoken_accent": "en-GB",
        "status": "preparing_raw", "rhythm_postprocess": RHYTHM, "rhythm_applied": False,
        "api_calls": 0, "new_downloads": False, "played": False, "published": False, "phrases": []}
    pending = []
    for text in phrases:
        cached = read_raw(root, text)
        if cached:
            report["phrases"].append({**cached, "reused_existing_raw": True})
        elif text == PHRASES[0]:
            accepted = local_path(BASELINE).read_bytes()
            if hashlib.sha256(accepted).hexdigest() != BASELINE_SHA:
                raise ValueError("User-accepted native baseline differs")
            report["phrases"].append(save_raw(root, text, accepted, {"baseline_reused": True,
                "phrase_individually_user_reviewed": True, "generation_seconds": 0,
                "accepted_source": str(BASELINE.relative_to(PROJECT))}))
        else:
            pending.append(text)
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not pending:
        report.update(status="all_raw_phrases_already_ready", model_loaded=False)
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "manifest": str(manifest_path), "model_loaded": False}))
        return 0
    helper_path = PROJECT/"tmp/cosyvoice_british/run_experiment.py"
    if not helper_path.is_file():
        raise RuntimeError("Existing local CosyVoice runtime helper is missing; run setup explicitly, no automatic downloads")
    from tmp.cosyvoice_british.run_experiment import alias_runtime, PYTHON
    if not PYTHON.is_file():
        raise RuntimeError("Existing isolated native CosyVoice environment is missing; no automatic install")
    paths = alias_runtime(destination, inference_yaml=True)
    spec_path = destination/"spec.json"
    spec_path.write_text(json.dumps({"runtime_paths": paths, "pending": pending,
        "profile_root": str(root), "manifest_path": str(manifest_path)}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "raw_native_batch_started", "pending_phrases": len(pending), "baseline_reused": PHRASES[0] in phrases,
        "manifest": str(manifest_path), "timeout_seconds": 900}), flush=True)
    began = time.monotonic()
    with (destination/"runtime.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([str(PYTHON), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()),
            "--worker", str(spec_path)], stdout=output, stderr=subprocess.STDOUT, cwd=str(PROJECT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            code = process.wait(timeout=900)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            code = -1
    report = json.loads(manifest_path.read_bytes())
    report.update(exit_code=code, elapsed_seconds=round(time.monotonic()-began, 3))
    if code != 0:
        report["status"] = "timeout" if code == -1 else report.get("status", "error")
    manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "manifest": str(manifest_path), "exit_code": code,
        "raw_phrases_ready": len(report["phrases"]), "api_calls": 0, "published": False}), flush=True)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print("Native CosyVoice preparation failed: "+str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
