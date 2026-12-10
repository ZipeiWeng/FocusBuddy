"""Prepare local English audio conditioned on the selected CosyVoice demo sample.

The synthesis engine is the already installed Qwen Base model, not CosyVoice.
The reference is an official academic-demo sample. This tool makes no claim
about commercial redistribution rights, exact timbre matching or British accent.
It never records, uploads audio, calls a paid API or loads a model at playback.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import wave

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from scripts.prepare_c_bright_voice import encode_wave

PROFILE_ID = "cosyvoice-english"
PROFILE_VERSION = "cosyvoice_05b_en_reference_v1"
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
REFERENCE_SHA256 = "d61637c1c59c1c926e31d8b2a6be8bdcdbfa72488d57b4d5ee60492bda94ae2c"
REFERENCE_TEXT = "Butler tranquilizes Holly with a hypodermic dart gun."
REFERENCE_SOURCE = "https://qwenaudio.github.io/cosyvoice3/audio/c3_base/zero-shot/en/uttid_2.wav"
DEFAULT_ROOT = PROJECT / "data/Camera/voice_profiles/cosyvoice_english"
MAX_AUDIO_SECONDS = 7.5
COMMON_PHRASES = (
    "Is that a speaker?", "Is that a phone?", "Is that a camera?", "Is that a monitor?",
    "Is that a circuit board?", "Which one do you mean?",
    "I mean the one in the yellow box. Is that a speaker?",
)


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", action="append", default=[], help="Exact English phrase; repeat as needed")
    parser.add_argument("--phrases-file", type=Path, help="UTF-8 JSON list or one exact phrase per line")
    parser.add_argument("--preset", choices=("common",))
    parser.add_argument("--profile-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--staging-only", action="store_true", help="Generate local WAVs without publishing")
    parser.add_argument("--publish-staging", type=Path, help="Publish existing exact WAVs; no model loaded")
    parser.add_argument("--dry-run", action="store_true", help="List phrases without writing or generating audio")
    return parser.parse_args()


def phrases_for(options):
    phrases = list(COMMON_PHRASES if options.preset == "common" else ()) + options.text
    if options.phrases_file:
        content = options.phrases_file.read_text(encoding="utf-8-sig")
        value = json.loads(content) if content.lstrip().startswith("[") else [line.strip() for line in content.splitlines() if line.strip()]
        if not isinstance(value, list):
            raise ValueError("Phrases JSON must be a list")
        phrases.extend(value)
    if not phrases or len(phrases) > 128:
        raise ValueError("Select --preset common or 1–128 exact --text/file phrases")
    for text in phrases:
        if (not isinstance(text, str) or not 1 <= len(text) <= 240 or text != text.strip()
                or any(ord(character) < 32 for character in text)):
            raise ValueError("Each exact phrase must contain 1–240 printable characters")
    return list(dict.fromkeys(phrases))


def ensure_environment():
    if importlib.util.find_spec("qwen_tts") is not None:
        return None
    environment = local_path(PROJECT / "data/Camera/voice_demos/local_monster/environment.json")
    if environment.is_file():
        executable = Path(json.loads(environment.read_text(encoding="utf-8-sig"))["python"])
        if executable.is_file() and executable.resolve() != Path(sys.executable).resolve():
            return subprocess.run([str(executable), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()), *sys.argv[1:]], check=False).returncode
    raise RuntimeError("The isolated qwen-tts environment is unavailable; do not change Camera dependencies")


def initialize_profile(root):
    source = local_path(PROJECT / "data/Camera/voice_demos/cosyvoice/cosyvoice3_05b_en_natural_official.wav")
    reference_bytes = source.read_bytes()
    if hashlib.sha256(reference_bytes).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Selected English reference checksum differs")
    with wave.open(str(source), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 24000):
            raise ValueError("Selected reference must be PCM16 mono 24 kHz")
    profile = {"profile_id": PROFILE_ID, "profile_version": PROFILE_VERSION,
        "display_name": "CosyVoice English reference", "reference_sha256": REFERENCE_SHA256,
        "reference_audio": "reference.wav", "reference_text": REFERENCE_TEXT,
        "reference_source": "official_CosyVoice3_0.5B_English_demo_selected_by_user",
        "reference_source_url": REFERENCE_SOURCE,
        "reference_rights_notice": "Official academic demonstration sample; commercial redistribution and voice rights are not asserted.",
        "usage_scope": "local_course_project_evaluation", "supported_languages": ["en-US"],
        "cache_directory": "cache", "generation_model": MODEL_NAME,
        "generation_engine": "Qwen3-TTS Base reference-audio conditioning",
        "cosyvoice_engine_installed": False, "british_accent_verified": False,
        "new_cache_timbre_reviewed_by_user": False, "creature_calls_enabled": False}
    root.mkdir(parents=True, exist_ok=True)
    reference = root / "reference.wav"
    if reference.exists():
        if hashlib.sha256(reference.read_bytes()).hexdigest() != REFERENCE_SHA256:
            raise ValueError("Existing English profile reference differs; refusing to overwrite")
    else:
        with reference.open("xb") as output:
            output.write(reference_bytes)
    profile_path = root / "profile.json"
    if profile_path.exists():
        existing = json.loads(profile_path.read_text(encoding="utf-8-sig"))
        for key in ("profile_id", "profile_version", "reference_sha256", "generation_model", "supported_languages"):
            if existing.get(key) != profile[key]:
                raise ValueError("Existing English profile identity differs: " + key)
        profile = existing
    else:
        with profile_path.open("x", encoding="utf-8") as output:
            output.write(json.dumps(profile, ensure_ascii=False, indent=2))
    return profile, reference


def shared_model_path(root):
    c_root = local_path(PROJECT / "data/Camera/voice_profiles/c_bright")
    required = ("config.json", "model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors")
    runtime_path = c_root / "runtime_model_path.json"
    if runtime_path.is_file():
        runtime = json.loads(runtime_path.read_text(encoding="utf-8-sig"))
        candidate = Path(runtime["model_path"])
        if runtime.get("repository") == MODEL_NAME and candidate.is_dir() and all((candidate / name).is_file() for name in required):
            return candidate
    # Rebuild only short hardlinks if a temporary path expired. Never download
    # another model or write to the C profile from this English preparer.
    original = c_root / "model"
    if not all((original / name).is_file() for name in required):
        raise RuntimeError("The previously prepared shared Qwen Base model is unavailable")
    candidate = Path(tempfile.mkdtemp(prefix="fb_english_base_"))
    for source in original.rglob("*"):
        if source.is_file() and ".partial_" not in source.name and not source.name.startswith("."):
            target = candidate / source.relative_to(original)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, target)
    (root / "runtime_model_path.json").write_text(json.dumps({"repository": MODEL_NAME,
        "model_path": str(candidate), "method": "same_volume_hardlinks_shared_C_Base_weights"}, indent=2), encoding="utf-8")
    return candidate


def publish_staging(options, root, profile):
    if options.text or options.preset or options.phrases_file or options.staging_only or options.dry_run:
        raise ValueError("--publish-staging cannot be combined with generation options")
    source = local_path(options.publish_staging.resolve())
    source_manifest = source / "manifest.json" if source.is_dir() else source
    encoded = source_manifest.read_bytes()
    saved = json.loads(encoded)
    if (saved.get("profile_id") != PROFILE_ID or saved.get("model") != MODEL_NAME
            or saved.get("profile_version") != profile["profile_version"]
            or saved.get("reference_sha256") != REFERENCE_SHA256 or saved.get("language") != "en-US"):
        raise ValueError("Staged audio does not match this English reference/profile")
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    speaker = CachedVoiceSpeaker(profile_root=root, profile_id=PROFILE_ID)
    results = []
    for record in saved.get("phrases", []):
        filename = record.get("file")
        if filename is None and record.get("status") == "already_cached":
            current = speaker.resolve(record["text"], language="en-US", enable=True)
            if current.get("status") != "ready" or current.get("cache_key") != record.get("cache_key"):
                raise ValueError("Previously cached phrase is no longer available")
            results.append({"text": record["text"], "publication": {"status": "already_published", "cache_key": current["cache_key"]}})
            continue
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("Safe staged audio filename required")
        audio_bytes = (source_manifest.parent / filename).read_bytes()
        if hashlib.sha256(audio_bytes).hexdigest() != record.get("wav_sha256"):
            raise ValueError("Staged WAV checksum differs")
        if record.get("duration_seconds", MAX_AUDIO_SECONDS + 1) > MAX_AUDIO_SECONDS:
            raise ValueError("Staged audio exceeds the 7.5-second playback bound")
        publication = speaker.publish(record["text"], "en-US", audio_bytes, provenance={
            "model": MODEL_NAME, "reference_sha256": REFERENCE_SHA256, "reference_audio_conditioning": True,
            "reference_source_url": REFERENCE_SOURCE, "demo_commercial_rights_asserted": False,
            "cosyvoice_engine_used": False, "british_accent_verified": False,
            "staging_manifest_sha256": hashlib.sha256(encoded).hexdigest(), "seed": 303,
            "generation_seconds": record.get("generation_seconds"), "api_calls": 0,
            "voice_similarity_requires_audition": True})
        results.append({"text": record["text"], "publication": publication})
    if not results:
        raise ValueError("No staged phrases to publish")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    report_path = source_manifest.parent / ("publication_" + stamp + ".json")
    report_path.write_text(json.dumps({"source_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "results": results, "model_loaded": False, "api_calls": 0}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "staged_publication_finished", "results": results, "report": str(report_path), "model_loaded": False}), flush=True)
    return 0 if all(item["publication"].get("status") in ("published", "already_published") for item in results) else 1


def main():
    options = parse_options()
    root = local_path(options.profile_root.resolve())
    if options.dry_run:
        if options.publish_staging:
            raise ValueError("--dry-run lists generation phrases, not a publication")
        print(json.dumps({"profile": PROFILE_ID, "language": "en-US", "phrases": phrases_for(options),
            "model": MODEL_NAME, "loads_model": False, "writes_audio": False,
            "british_accent_verified": False, "api_calls": 0}))
        return 0
    profile, reference = initialize_profile(root)
    if options.publish_staging:
        return publish_staging(options, root, profile)
    phrases = phrases_for(options)
    reexecuted = ensure_environment()
    if reexecuted is not None:
        return reexecuted
    speaker = None
    if not options.staging_only:
        from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
        speaker = CachedVoiceSpeaker(profile_root=root, profile_id=PROFILE_ID)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    destination = root / "preparations" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    report = {"profile_id": PROFILE_ID, "profile_version": profile["profile_version"],
        "reference_sha256": REFERENCE_SHA256, "model": MODEL_NAME, "language": "en-US",
        "source": "local_Qwen_Base_conditioned_on_selected_official_CosyVoice_demo",
        "reference_source_url": REFERENCE_SOURCE, "reference_voice_similarity": "requires_user_audition",
        "reference_demo_commercial_rights_asserted": False, "cosyvoice_engine_used": False,
        "british_accent_verified": False, "api_calls": 0, "audio_uploaded": False,
        "microphone_used": False, "training_started": False, "new_model_downloaded": False,
        "staging_only": options.staging_only, "phrases": []}
    manifest_path = destination / "manifest.json"

    def save():
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    remaining = []
    for text in phrases:
        cached = speaker.resolve(text, language="en-US", enable=True, max_duration_seconds=MAX_AUDIO_SECONDS) if speaker else {}
        if cached.get("status") == "ready":
            report["phrases"].append({"text": text, "status": "already_cached", "cache_key": cached["cache_key"]})
        else:
            remaining.append(text)
    save()
    if not remaining:
        print(json.dumps({"status": "all_phrases_already_cached", "manifest": str(manifest_path), "model_loaded": False}), flush=True)
        return 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(options.threads)
    model_path = shared_model_path(root)
    print(json.dumps({"status": "loading_shared_local_base_model", "phrases_to_generate": len(remaining),
                      "threads": options.threads, "manifest": str(manifest_path)}), flush=True)
    started = time.monotonic()
    model = Qwen3TTSModel.from_pretrained(str(model_path), device_map="cpu", dtype=torch.float32,
                                        attn_implementation="sdpa", local_files_only=True)
    reference_wave, reference_rate = sf.read(str(reference), dtype="float32")
    if reference_wave.ndim != 1:
        raise ValueError("English reference must be mono")
    with torch.inference_mode():
        voice_prompt = model.create_voice_clone_prompt(ref_audio=(np.asarray(reference_wave), reference_rate),
            ref_text=REFERENCE_TEXT, x_vector_only_mode=False)
    report["model_and_prompt_load_seconds"] = round(time.monotonic() - started, 3)
    save()
    for index, text in enumerate(remaining, 1):
        torch.manual_seed(303)
        began = time.monotonic()
        print(json.dumps({"generating": index, "total": len(remaining), "text": text}), flush=True)
        with torch.inference_mode():
            waves, rate = model.generate_voice_clone(text=text, language="English", voice_clone_prompt=voice_prompt,
                max_new_tokens=192, non_streaming_mode=True, temperature=.8, top_p=.9)
        wav_bytes, duration = encode_wave(waves[0], int(rate))
        filename = "phrase_" + str(index).zfill(4) + ".wav"
        (destination / filename).write_bytes(wav_bytes)
        record = {"text": text, "file": filename, "duration_seconds": round(duration, 3),
            "generation_seconds": round(time.monotonic() - began, 3),
            "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(), "status": "staged"}
        if not math.isfinite(duration) or duration > MAX_AUDIO_SECONDS:
            record.update(status="not_published", reason="audio_exceeds_runtime_playback_bound")
        elif speaker is not None:
            publication = speaker.publish(text, "en-US", wav_bytes, provenance={
                "model": MODEL_NAME, "reference_sha256": REFERENCE_SHA256, "reference_audio_conditioning": True,
                "reference_source_url": REFERENCE_SOURCE, "demo_commercial_rights_asserted": False,
                "cosyvoice_engine_used": False, "british_accent_verified": False, "seed": 303,
                "generation_seconds": record["generation_seconds"], "api_calls": 0,
                "voice_similarity_requires_audition": True})
            record.update(status=publication.get("status", "not_published"), publication=publication)
            if publication.get("status") not in ("published", "already_published"):
                record.update(status="not_published", reason=publication.get("reason", "cache_publication_unavailable"))
        report["phrases"].append(record)
        save()
        print(json.dumps({"phrase_ready": record}), flush=True)
    allowed = {"staged"} if options.staging_only else {"published", "already_published", "already_cached"}
    complete = all(record.get("status") in allowed for record in report["phrases"])
    report["status"] = "complete" if complete else "partial_failure"
    save()
    print(json.dumps({"status": "preparation_finished" if complete else "preparation_partial_failure",
                      "manifest": str(manifest_path), "generated_phrases": len(remaining), "api_calls": 0}), flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print("English voice preparation failed: " + str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
