"""Measure the approved local Loopy voices using synthetic replies in memory."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_collection.Camera.dynamic_speech import JsonLineSpeechWorker, wav_duration
from data_collection.Camera.voice_profiles import dynamic_voice_profile


SAMPLES = {
    "en-US": (
        "Right, let's get started.",
        "Is that the speaker you're holding?",
        "I'll give you a nudge when it's time to take a break.",
    ),
    "zh-CN": (
        "好呀，我们开始吧。",
        "你手上拿的是扬声器吗？",
        "到休息时间的时候，我会轻轻提醒你。",
    ),
}


def emit(event, **fields):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    print(json.dumps({"event": event, "timestamp_utc": timestamp, **fields}, ensure_ascii=True), flush=True)


def benchmark(language, device, torch_package_dir, sample_count, timeout, *, mixed_precision=False):
    profile = dynamic_voice_profile(language)
    profile["device"] = device
    profile["cuda_mixed_precision"] = mixed_precision
    if torch_package_dir is not None:
        profile["torch_package_dir"] = str(torch_package_dir)

    voice = profile.get("profile_version", profile["profile_id"])
    worker = JsonLineSpeechWorker(language, profile)
    timings = []
    try:
        emit("model_loading", language=language, voice=voice, requested_device=device)
        started = perf_counter()
        worker.prewarm(timeout_seconds=timeout)
        model_ready = perf_counter() - started
        emit("model_ready", language=language, voice=voice, requested_device=device,
             runtime=getattr(worker, "runtime_info", None), seconds=round(model_ready, 3))

        for sample, sentence in enumerate(SAMPLES[language][:sample_count], start=1):
            started = perf_counter()
            wav = worker.synthesize(sentence, language, max_duration_seconds=12.,
                                    timeout_seconds=timeout)
            elapsed = perf_counter() - started
            playback_duration = wav_duration(wav, maximum=12.)
            timings.append(elapsed)
            emit("sample", language=language, sample=sample, characters=len(sentence),
                 request_to_complete_wav_seconds=round(elapsed, 3),
                 pcm_seconds=round(playback_duration, 3), pcm_rate_hz=24000,
                 real_time_factor=round(elapsed / playback_duration, 3))

        emit("summary", language=language, voice=voice, device=device,
             cold_to_first_complete_wav_seconds=round(model_ready + timings[0], 3),
             warmed_request_median_seconds=round(median(timings[1:]), 3) if len(timings) > 1 else None,
             first_audio_delivery="complete_wav_only", playback_measured=False)
    finally:
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--torch-package-dir", type=Path)
    parser.add_argument("--mixed-precision", action="store_true", help="Test CosyVoice FP16 and Qwen BF16 on CUDA.")
    parser.add_argument("--language", choices=tuple(SAMPLES), action="append")
    parser.add_argument("--samples", type=int, choices=range(1, 4), default=3)
    parser.add_argument("--timeout", type=int, default=180,
                        help="Separate time limit for initialization and for each reply, in seconds.")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 180:
        parser.error("--timeout must be between 1 and 180 seconds")
    if args.mixed_precision and args.device != "cuda":
        parser.error("--mixed-precision requires --device cuda")
    if args.torch_package_dir is not None:
        args.torch_package_dir = args.torch_package_dir.resolve()
        if args.device != "cuda" or not args.torch_package_dir.is_dir():
            parser.error("--torch-package-dir needs an existing directory and --device cuda")

    status = 0
    for language in dict.fromkeys(args.language or SAMPLES):
        try:
            benchmark(language, args.device, args.torch_package_dir, args.samples, args.timeout,
                      mixed_precision=args.mixed_precision)
        except (OSError, RuntimeError, ValueError) as error:
            status = 1
            emit("failed", language=language, device=args.device, error_type=type(error).__name__)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
