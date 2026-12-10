"""Measure local Loopy keyword spotting with synthetic audio held in memory."""

from argparse import ArgumentParser
import base64
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RATE = 16000
CHUNK = 320
_SAPI = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$requests = [Console]::In.ReadToEnd() | ConvertFrom-Json
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
$rows = @()
try {
    $voices = @($speaker.GetInstalledVoices() | Where-Object Enabled)
    $format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
        16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
        [System.Speech.AudioFormat.AudioChannel]::Mono)
    foreach ($lang in @('en', 'zh')) {
        $limit = if ($lang -eq 'en') { 2 } else { 1 }
        $targets = $voices | Where-Object { $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq $lang } |
            Sort-Object { $_.VoiceInfo.Name } | Select-Object -First $limit
        foreach ($voice in $targets) {
            $speaker.SelectVoice($voice.VoiceInfo.Name)
            foreach ($request in $requests | Where-Object { $_.language -eq $lang }) {
                $audio = [System.IO.MemoryStream]::new()
                try {
                    $speaker.SetOutputToAudioStream($audio, $format)
                    $speaker.Speak([string]$request.text)
                    $speaker.SetOutputToNull()
                    $rows += @{
                        voice = $voice.VoiceInfo.Name; locale = $voice.VoiceInfo.Culture.Name
                        id = $request.id; expected = $request.expected
                        pcm = [Convert]::ToBase64String($audio.ToArray())
                    }
                } finally { $audio.Dispose() }
            }
        }
    }
    [Console]::Out.Write((ConvertTo-Json -InputObject $rows -Depth 3 -Compress))
} finally { $speaker.Dispose() }
"""

_PHRASES = (
    ("en", "loopy", "Loopy.", True),
    ("en", "hey_loopy", "Hey Loopy.", True),
    ("en", "inline", "Loopy, start a timer.", True),
    ("en", "looping", "Looping.", False),
    ("en", "lumpy", "Lumpy.", False),
    ("en", "loony", "Loony.", False),
    ("en", "lucy", "Lucy.", False),
    ("en", "ordinary_english", "Would you like to start a timer?", False),
    ("zh", "mandarin_name", "露皮。", True),
    ("zh", "mandarin_inline", "露皮，帮我计时。", True),
    ("zh", "mandarin_record_screen", "录屏。", False),
    ("zh", "ordinary_mandarin", "我想开始写报告了。", False),
)


def synthetic_speech():
    requests = [dict(language=lang, id=name, text=text, expected=expected)
                for lang, name, text, expected in _PHRASES]
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", _SAPI],
        input=json.dumps(requests, ensure_ascii=True), encoding="utf-8", stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, timeout=50, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if len(result.stdout) > 16_000_000:
        raise ValueError("Synthetic fixture output exceeds its limit")
    rows = json.loads(result.stdout)
    if not isinstance(rows, list):
        raise ValueError("Invalid local speech fixture payload")
    for row in rows:
        data = base64.b64decode(row.pop("pcm"), validate=True)
        if not 0 < len(data) <= RATE * 2 * 8 or len(data) % 2:
            raise ValueError("Invalid synthetic PCM")
        samples = np.frombuffer(data, dtype="<i2")
        audible = np.flatnonzero(np.abs(samples.astype(np.int32)) >= 130)
        if not audible.size:
            raise ValueError("Synthetic fixture produced silence")
        row["samples"] = samples[max(0, audible[0] - 160):audible[-1] + 161]
    return rows


def probe(spotter, row, *, lead_seconds=.4):
    samples = row["samples"]
    lead = int(RATE * lead_seconds)
    buffer = np.concatenate((np.zeros(lead, np.int16), samples, np.zeros(RATE, np.int16)))
    stream = spotter.new_stream()
    started = time.perf_counter()
    keyword, audio_end = "", None
    for offset in range(0, len(buffer), CHUNK):
        chunk = buffer[offset:offset + CHUNK]
        keyword = spotter.feed(stream, chunk)
        if keyword:
            audio_end = offset + len(chunk)
            break
    details = {key: value for key, value in row.items() if key != "samples"}
    return {**details, "lead_in_seconds": lead_seconds, "detected": keyword or None,
            "offset_from_fixture_end_ms": round((audio_end - lead - len(samples)) * 1000 / RATE, 1)
            if audio_end is not None else None,
            "replay_wall_ms": round((time.perf_counter() - started) * 1000, 1)}


def calibrate(speech, runtime_dir, *, threshold):
    from data_fusion.loopy_wake_word import LoopyKeywordSpotter

    english = sorted({row["voice"] for row in speech if row["locale"].startswith("en-")})
    mandarin = sorted({row["voice"] for row in speech if row["locale"].startswith("zh-")})
    if not english:
        raise ValueError("At least one local English speech fixture voice is required")
    spotter = LoopyKeywordSpotter(runtime_dir, threshold=threshold)
    rng = np.random.default_rng(303)
    silence = {"id": "silence_12s", "expected": False, "samples": np.zeros(RATE * 12, np.int16)}
    background = {"id": "synthetic_noise_12s", "expected": False,
                  "samples": rng.normal(0, 350, RATE * 12).astype(np.int16)}
    rows = [probe(spotter, row) for row in (*speech, silence, background)]
    for row in speech:
        if row["id"] not in ("loopy", "mandarin_name"):
            continue
        for lead in (1.35, 1.50, 1.65):
            rows.append(probe(spotter, row, lead_seconds=lead))
        noise = rng.normal(0, 180, len(row["samples"]))
        quiet = (row["samples"].astype(np.float32) * .23 + noise).clip(-32768, 32767).astype(np.int16)
        rows.append(probe(spotter, {**row, "id": row["id"] + "_quiet_with_noise", "samples": quiet}))
    positives = [row for row in rows if row["expected"]]
    negatives = [row for row in rows if not row["expected"]]
    return {
        "synthetic_sapi_audio": True, "microphone_opened": False, "audio_saved": False,
        "english_voices": english, "mandarin_voices": mandarin, "threshold": threshold,
        "correct_activations": sum(bool(row["detected"]) for row in positives), "positives": len(positives),
        "false_activations": sum(bool(row["detected"]) for row in negatives), "negatives": len(negatives),
        "cases": rows,
    }


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, action="append", help="Detector threshold, repeat to compare")
    args = parser.parse_args(argv)
    speech = synthetic_speech()
    runs = [calibrate(speech, args.runtime_dir, threshold=threshold)
            for threshold in (args.threshold or [0.25])]
    print(json.dumps(runs[0] if len(runs) == 1 else runs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
