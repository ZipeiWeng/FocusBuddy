"""Prepare or explicitly play arbitrary AI-generated text using local voices.

Input text and generated speech stay in RAM; this command does not generate an
LLM reply, open a microphone/camera, call an API, or save a speech history.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def main(argv=None):
    from data_collection.Camera.dynamic_speech import DynamicSpeechService, MAX_TEXT_CHARACTERS
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text", help="Exact existing AI-generated reply; use --stdin to avoid shell history")
    source.add_argument("--stdin", action="store_true", help="Read bounded UTF-8 text from standard input")
    parser.add_argument("--language", choices=("zh-CN", "en-US"), required=True)
    parser.add_argument("--purpose", choices=("answer", "question"), default="answer")
    parser.add_argument("--speak", action="store_true", help="Explicit local speaker playback after preparation")
    parser.add_argument("--timeout", type=float, default=300., help="Preparation deadline in seconds, 1..300")
    args = parser.parse_args(argv)
    if not 1 <= args.timeout <= 300:
        parser.error("--timeout must be between 1 and 300 seconds")
    text = sys.stdin.read(MAX_TEXT_CHARACTERS + 1) if args.stdin else args.text
    if len(text) > MAX_TEXT_CHARACTERS:
        parser.error("Text exceeds the bounded assistant reply limit")
    def report(value):
        print(json.dumps({**value, "microphone_opened": False, "camera_opened": False,
            "no_audio_saved": True, "api_calls": 0}, ensure_ascii=True), flush=True)
    with DynamicSpeechService(enabled=True, worker_timeout_seconds=args.timeout) as speech:
        request = speech.request(text, args.language, purpose=args.purpose)
        report({"status": "preparing", "language": args.language, "purpose": args.purpose,
                "play_requested": args.speak})
        deadline, last_report = time.monotonic() + args.timeout, time.monotonic()
        while True:
            result = speech.wait(request, timeout=min(1., max(0., deadline - time.monotonic())))
            if result.state not in ("queued", "preparing") or time.monotonic() >= deadline:
                break
            if time.monotonic() - last_report >= 15:
                report({"status": "preparing", "language": args.language})
                last_report = time.monotonic()
        if result.state != "ready":
            speech.cancel(request)
            report({"status": "unavailable", "reason": result.error or "speech_preparation_timeout"})
            return 2
        report({"status": "ready", "audio_chunks": len(result.audio_chunks), **dict(result.metadata)})
        if args.speak:
            played = speech.speak(request, enable=True)
            report(played)
            return 0 if played.get("status") == "completed" else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
