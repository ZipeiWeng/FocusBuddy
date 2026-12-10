"""One anonymous, free public-demo SFX request. No TTS, tokens or user uploads."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from urllib.parse import urlparse
from urllib.request import Request, urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

HOST = "https://stabilityai-stable-audio-3.hf.space"
destination = local_path(Path(__file__).resolve().parents[2] / "data/Camera/voice_demos/sfx_generation" / (
    datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
))
destination.mkdir(parents=True, exist_ok=False)
params = {
    "variant_key": "small-sfx",
    "prompt": "Isolated vocalizations of a tiny friendly fantasy creature: three short, soft, rounded coos, "
              "curious at first and then happy. Warm middle register, playful pitch bends, gentle animal-like "
              "throat resonance, a clean dry recording with quiet gaps. Nonverbal character sound effects.",
    "duration": 4, "steps": 8, "cfg_scale": 1.0, "sampler_type": "pingpong", "seed": 303,
}
manifest = {
    "provider": "Stability AI official Hugging Face public demo",
    "source_page": "https://huggingface.co/spaces/stabilityai/stable-audio-3",
    "model": "stable-audio-3-small-sfx", "request": params,
    "status": "prepared", "generation_request_count": 0,
    "paid_api_calls": 0, "hf_token_used": False, "tts_used": False,
    "user_audio_uploaded": False, "camera_images_uploaded": False,
    "microphone_used": False, "existing_character_audio_used": False,
    "production_voice_replaced": False, "review_status": "not_auditioned",
}


def save():
    (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def audio_files(value):
    if isinstance(value, dict):
        if isinstance(value.get("url"), str) and (
                str(value.get("mime_type", "")).startswith("audio/")
                or str(value.get("path", "")).lower().endswith((".wav", ".mp3", ".ogg", ".flac"))):
            yield value
        for child in value.values():
            yield from audio_files(child)
    elif isinstance(value, list):
        for child in value:
            yield from audio_files(child)


save()
started = time.monotonic()
print(json.dumps({"requesting": "one_free_small_sfx_generation", "output": str(destination)}), flush=True)
try:
    request = Request(HOST + "/gradio_api/call/v2/infer", data=json.dumps(params).encode(),
                      headers={"Content-Type": "application/json"}, method="POST")
    # Exactly one generation POST. Errors do not trigger a retry or another Space/account.
    manifest["generation_request_count"] = 1
    with urlopen(request, timeout=30) as response:
        queued = json.load(response)
    event_id = queued.get("event_id")
    if not isinstance(event_id, str) or not event_id:
        raise RuntimeError("No event ID returned by the public endpoint")
    manifest.update(status="queued", event_id=event_id)
    save()
    print(json.dumps({"status": "queued", "event_id": event_id}), flush=True)
    event, lines, result = None, [], None
    with urlopen(HOST + "/gradio_api/call/infer/" + event_id, timeout=180) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                lines.append(line[5:].lstrip())
            elif not line and event:
                payload = json.loads("\n".join(lines)) if lines else None
                if event == "error":
                    manifest["public_demo_error"] = payload
                    raise RuntimeError("Public demo returned an error; no retry or paid fallback")
                if event == "complete":
                    result = payload
                    break
                event, lines = None, []
    if result is None:
        raise RuntimeError("No completed generation returned")
    candidates = list(audio_files(result))
    if not candidates:
        (destination / "response.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        raise RuntimeError("No audio file found in completed result")
    candidate = candidates[0]
    audio_url = candidate["url"]
    if audio_url.startswith("/"):
        audio_url = HOST + audio_url
    # Official Space only: do not follow a returned URL to another host.
    if urlparse(audio_url).hostname != urlparse(HOST).hostname:
        raise RuntimeError("Audio URL is outside the official demo host")
    with urlopen(audio_url, timeout=30) as response:
        audio = response.read(12 * 1024 * 1024 + 1)
    if len(audio) > 12 * 1024 * 1024:
        raise RuntimeError("Unexpectedly large audio file")
    extension = Path(str(candidate.get("path", "audio.wav"))).suffix.lower()
    if extension not in (".wav", ".mp3", ".ogg", ".flac"):
        extension = ".wav"
    filename = "creature_sfx" + extension
    (destination / filename).write_bytes(audio)
    manifest.update(status="audio_downloaded", audio_file=filename, audio_bytes=len(audio),
                    elapsed_seconds=round(time.monotonic() - started, 2),
                    review_status="pending_user_audition")
    save()
    print(json.dumps({"status": manifest["status"], "file": str(destination / filename),
                      "bytes": len(audio), "elapsed_seconds": manifest["elapsed_seconds"]}), flush=True)
except Exception as error:
    manifest.update(status="unavailable", error_type=type(error).__name__, error=str(error),
                    elapsed_seconds=round(time.monotonic() - started, 2))
    save()
    print(json.dumps({"status": "unavailable", "error_type": type(error).__name__,
                      "error": str(error), "paid_fallback": False}), flush=True)
    raise SystemExit(1)
