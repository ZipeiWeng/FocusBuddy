"""Offline, local-only C Bright phrase preparation; runtime playback never loads a model.

This uses the selected synthetic C recording as a Base-model reference. It does
not recreate a voice from the old VoiceDesign description. Similarity still
needs a human audition; no assertion of a perfect voice match is made.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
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

DEFAULT_ROOT = PROJECT / "data/Camera/voice_profiles/c_bright"
MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"
COMMON_PHRASES = (
    "那是扬声器吗？", "那是手机吗？", "那是相机吗？", "那是显示器吗？", "那是电路板吗？",
    "我指黄色框里的那个，是扬声器吗？",
)
VALIDATION_PHRASES = ("那是扬声器吗？", "你指的是哪一个？")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--text", action="append", default=[], help="Exact Chinese phrase; repeat for several phrases")
    result.add_argument("--phrases-file", type=Path, help="UTF-8 JSON string list or one phrase per line")
    result.add_argument("--preset", choices=("common", "validation"))
    result.add_argument("--profile-root", type=Path, default=DEFAULT_ROOT)
    result.add_argument("--threads", type=int, choices=range(1, 5), default=4)
    result.add_argument("--staging-only", action="store_true", help="Save auditable generated WAVs without publishing a cache entry")
    result.add_argument("--publish-staging", type=Path, help="Publish previously generated exact WAVs without loading a model")
    result.add_argument("--dry-run", action="store_true", help="List exact phrases without loading a model or writing audio")
    return result


def phrases_for(options):
    phrases = list(COMMON_PHRASES if options.preset == "common" else
                   VALIDATION_PHRASES if options.preset == "validation" else ())
    phrases.extend(options.text)
    if options.phrases_file:
        content = options.phrases_file.read_text(encoding="utf-8-sig")
        if content.lstrip().startswith("["):
            loaded = json.loads(content)
            if not isinstance(loaded, list):
                raise ValueError("Phrases JSON must be a list")
            phrases.extend(loaded)
        else:
            phrases.extend(line.strip() for line in content.splitlines() if line.strip())
    if not phrases:
        raise ValueError("Select --preset common, --text, or --phrases-file")
    if len(phrases) > 128:
        raise ValueError("Prepare at most 128 phrases in one explicit batch")
    for phrase in phrases:
        if (not isinstance(phrase, str) or not 1 <= len(phrase) <= 240 or phrase != phrase.strip()
                or any(ord(character) < 32 for character in phrase)):
            raise ValueError("Each exact phrase must contain 1–240 printable characters")
    return list(dict.fromkeys(phrases))


def ensure_environment():
    if importlib.util.find_spec("qwen_tts") is not None:
        return None
    environment = local_path(PROJECT / "data/Camera/voice_demos/local_monster/environment.json")
    if environment.is_file():
        executable = Path(json.loads(environment.read_text(encoding="utf-8-sig"))["python"])
        if executable.is_file() and executable.resolve() != Path(sys.executable).resolve():
            command = [str(executable), "-X", "utf8", "-u", "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
            return subprocess.run(command, check=False).returncode
    raise RuntimeError("The isolated qwen-tts environment is unavailable. Install qwen-tts in a separate Python environment; do not alter Camera dependencies.")


def read_profile(root):
    profile = json.loads((root / "profile.json").read_text(encoding="utf-8-sig"))
    if profile.get("profile_id") != "c-bright" or profile.get("generation_model") != MODEL_NAME:
        raise ValueError("This tool only prepares the selected C Bright Base-model profile")
    if "zh-CN" not in profile.get("supported_languages", []):
        raise ValueError("Chinese C Bright has not been enabled in this profile")
    relative = Path(profile["reference_audio"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Reference audio must be inside the selected profile")
    reference = root / relative
    checksum = hashlib.sha256(reference.read_bytes()).hexdigest()
    if checksum != profile.get("reference_sha256"):
        raise ValueError("Selected reference audio checksum changed")
    if not isinstance(profile.get("reference_text"), str) or not profile["reference_text"]:
        raise ValueError("An exact reference transcript is required")
    return profile, reference


def local_model_path(root):
    runtime_path = root / "runtime_model_path.json"
    runtime = json.loads(runtime_path.read_text(encoding="utf-8-sig"))
    if runtime.get("repository") != MODEL_NAME:
        raise ValueError("Unexpected model repository")
    candidate = Path(runtime["model_path"])
    required = ("config.json", "model.safetensors", "speech_tokenizer/config.json", "speech_tokenizer/model.safetensors")
    if candidate.is_dir() and all((candidate / name).is_file() for name in required):
        return candidate
    original = root / "model"
    if not all((original / name).is_file() for name in required):
        raise RuntimeError("Base weights are not prepared. Run tmp/voice_tts_poc/download_c_bright_base.py explicitly first.")
    candidate = Path(tempfile.mkdtemp(prefix="fb_cbright_base_"))
    for source in original.rglob("*"):
        if source.is_file() and not source.name.startswith(".") and ".partial_" not in source.name:
            destination = candidate / source.relative_to(original)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.link(source, destination)
    runtime["model_path"] = str(candidate)
    runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    return candidate


def encode_wave(audio, rate):
    import numpy as np
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if rate != 24000 or not len(audio) or not np.isfinite(audio).all() or np.max(np.abs(audio)) <= 0:
        raise ValueError("Generated audio is not a valid non-silent 24 kHz mono signal")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(np.round(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue(), len(audio) / rate


def publish_staging(options, root):
    if options.text or options.preset or options.phrases_file or options.staging_only or options.dry_run:
        raise ValueError("--publish-staging cannot be combined with phrase generation options")
    profile, _ = read_profile(root)
    source = local_path(options.publish_staging.resolve())
    source_manifest = source / "manifest.json" if source.is_dir() else source
    encoded = source_manifest.read_bytes()
    saved = json.loads(encoded)
    if (saved.get("profile_id") != "c-bright" or saved.get("model") != MODEL_NAME
            or saved.get("profile_version") != profile["profile_version"]
            or saved.get("reference_sha256") != profile["reference_sha256"]
            or saved.get("language") != "zh-CN"):
        raise ValueError("Staged audio does not match the current reference/profile")
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    speaker = CachedVoiceSpeaker(profile_root=root)
    results = []
    for record in saved.get("phrases", []):
        filename = record.get("file")
        if filename is None and record.get("status") == "already_cached":
            current = speaker.resolve(record["text"], language="zh-CN", enable=True)
            if current.get("status") != "ready" or current.get("cache_key") != record.get("cache_key"):
                raise ValueError("Previously cached phrase is no longer available")
            results.append({"text": record["text"], "publication": {
                "status": "already_published", "cache_key": current["cache_key"]}})
            continue
        if not isinstance(filename, str) or Path(filename).name != filename:
            raise ValueError("A safe staged audio filename is required")
        audio = (source_manifest.parent / filename).read_bytes()
        if hashlib.sha256(audio).hexdigest() != record.get("wav_sha256"):
            raise ValueError("Staged WAV checksum differs")
        publication = speaker.publish(record["text"], "zh-CN", audio, provenance={
            "model": MODEL_NAME, "reference_sha256": profile["reference_sha256"],
            "reference_audio_conditioning": True, "seed": 303,
            "staging_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
            "generation_seconds": record.get("generation_seconds"), "api_calls": 0,
            "voice_similarity_requires_audition": True})
        results.append({"text": record["text"], "publication": publication})
    if not results:
        raise ValueError("No staged phrases to publish")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    report_path = source_manifest.parent / ("publication_" + stamp + ".json")
    report_path.write_text(json.dumps({"source_manifest_sha256": hashlib.sha256(encoded).hexdigest(),
        "results": results, "model_loaded": False, "api_calls": 0}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "staged_publication_finished", "results": results,
                      "report": str(report_path), "model_loaded": False}, ensure_ascii=True), flush=True)
    return 0 if all(result["publication"].get("status") in ("published", "already_published") for result in results) else 1


def main():
    options = parser().parse_args()
    root = local_path(options.profile_root.resolve())
    if options.publish_staging:
        return publish_staging(options, root)
    phrases = phrases_for(options)
    if options.dry_run:
        print(json.dumps({"profile": "c-bright", "language": "zh-CN", "phrases": phrases,
                          "model": MODEL_NAME, "loads_model": False, "writes_audio": False,
                          "api_calls": 0}, ensure_ascii=True))
        return 0
    reexecuted = ensure_environment()
    if reexecuted is not None:
        return reexecuted
    profile, reference = read_profile(root)
    speaker = None
    if not options.staging_only:
        from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
        speaker = CachedVoiceSpeaker(profile_root=root)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    destination = root / "preparations" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    report = {"profile_id": "c-bright", "profile_version": profile["profile_version"],
              "reference_sha256": profile["reference_sha256"], "model": MODEL_NAME,
              "source": "local_base_model_reference_audio", "language": "zh-CN",
              "reference_voice_similarity": "requires_user_audition", "english_accent_verified": False,
              "api_calls": 0, "audio_uploaded": False, "microphone_used": False,
              "training_started": False, "staging_only": options.staging_only, "phrases": []}
    manifest_path = destination / "manifest.json"

    def save():
        manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    remaining = []
    for text in phrases:
        cached = speaker.resolve(text, language="zh-CN", enable=True) if speaker else {}
        if cached.get("status") == "ready":
            report["phrases"].append({"text": text, "status": "already_cached", "cache_key": cached.get("cache_key")})
        else:
            remaining.append(text)
    save()
    if not remaining:
        print(json.dumps({"status": "all_phrases_already_cached", "manifest": str(manifest_path)}), flush=True)
        return 0
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel
    torch.set_num_threads(options.threads)
    model_path = local_model_path(root)
    print(json.dumps({"status": "loading_local_base_model", "phrases_to_generate": len(remaining),
                      "threads": options.threads, "manifest": str(manifest_path)}), flush=True)
    started = time.monotonic()
    model = Qwen3TTSModel.from_pretrained(str(model_path), device_map="cpu", dtype=torch.float32,
                                        attn_implementation="sdpa", local_files_only=True)
    reference_wave, reference_rate = sf.read(str(reference), dtype="float32")
    if reference_wave.ndim != 1:
        raise ValueError("Selected C reference must be mono")
    with torch.inference_mode():
        voice_prompt = model.create_voice_clone_prompt(ref_audio=(np.asarray(reference_wave), reference_rate),
            ref_text=profile["reference_text"], x_vector_only_mode=False)
    report["model_and_prompt_load_seconds"] = round(time.monotonic() - started, 3)
    save()
    for index, text in enumerate(remaining, 1):
        torch.manual_seed(303)
        began = time.monotonic()
        print(json.dumps({"generating": index, "total": len(remaining), "text": text}, ensure_ascii=True), flush=True)
        with torch.inference_mode():
            waves, rate = model.generate_voice_clone(text=text, language="Chinese", voice_clone_prompt=voice_prompt,
                max_new_tokens=192, non_streaming_mode=True, temperature=.8, top_p=.9)
        wav_bytes, duration = encode_wave(waves[0], int(rate))
        filename = "phrase_" + str(index).zfill(4) + ".wav"
        (destination / filename).write_bytes(wav_bytes)
        record = {"text": text, "file": filename, "duration_seconds": round(duration, 3),
                  "generation_seconds": round(time.monotonic() - began, 3),
                  "wav_sha256": hashlib.sha256(wav_bytes).hexdigest(), "status": "staged"}
        if not math.isfinite(duration) or duration > 8:
            record.update(status="not_published", reason="audio_exceeds_runtime_playback_bound")
        elif speaker is not None:
            publication = speaker.publish(text, "zh-CN", wav_bytes, provenance={
                "model": MODEL_NAME, "reference_sha256": profile["reference_sha256"],
                "reference_audio_conditioning": True, "seed": 303,
                "generation_seconds": record["generation_seconds"], "api_calls": 0,
                "voice_similarity_requires_audition": True})
            record.update(status=publication.get("status", "not_published"), publication=publication)
            if publication.get("status") not in ("published", "already_published"):
                record.update(status="not_published", reason=publication.get("reason", "cache_publication_unavailable"))
        report["phrases"].append(record)
        save()
        print(json.dumps({"phrase_ready": record}, ensure_ascii=True), flush=True)
    allowed_statuses = {"staged"} if options.staging_only else {"published", "already_published", "already_cached"}
    complete = all(record.get("status") in allowed_statuses for record in report["phrases"])
    report["status"] = "complete" if complete else "partial_failure"
    save()
    print(json.dumps({"status": "preparation_finished" if complete else "preparation_partial_failure",
                      "manifest": str(manifest_path), "generated_phrases": len(remaining), "api_calls": 0}), flush=True)
    return 0 if complete else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as error:
        print("C Bright preparation failed: " + str(error), file=sys.stderr, flush=True)
        raise SystemExit(1)
