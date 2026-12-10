"""Validate, combine and play local voice auditions. No audio capture."""
import argparse
import io
import json
from pathlib import Path
import sys
import wave
import winsound

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

parser = argparse.ArgumentParser()
parser.add_argument("folder", help="A generated folder beneath local_monster")
parser.add_argument("--group", choices=("creature_trio", "c_round_hums", "mulu_character"), default="creature_trio")
args = parser.parse_args()
assert Path(args.folder).name == args.folder
root = local_path(Path(__file__).resolve().parents[2] / "data/Camera/voice_demos")
folder = root / "local_monster" / args.folder
records = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
profiles = {
    "creature_trio": (["a_round_sleepy_zh", "b_soft_sprite_zh", "c_bright_playful_zh"], "abc_audition.wav"),
    "c_round_hums": (["c1_round_cheek_hums_zh", "c2_soft_springy_hums_zh"], "c_revisions_audition.wav"),
    "mulu_character": (["monster_mulu_zh"], "mulu_audition.wav"),
}
expected, combined_name = profiles[args.group]
assert [record["name"] for record in records] == expected
parts = []
lengths = []
rate = None
for record in records:
    assert record["paid_api_calls"] == 0 and not record["microphone_used"]
    with wave.open(str(folder / (record["name"] + ".wav")), "rb") as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        assert source.getnframes() > 0
        if rate is None:
            rate = source.getframerate()
        assert source.getframerate() == rate
        pcm = source.readframes(source.getnframes())
        lengths.append(source.getnframes() / rate)
        assert any(pcm), "Silent audio"
        parts.append(pcm)
stream = io.BytesIO()
with wave.open(stream, "wb") as output:
    output.setnchannels(1)
    output.setsampwidth(2)
    output.setframerate(rate)
    output.writeframes(bytes(2 * rate).join(parts))
combined = stream.getvalue()
(folder / combined_name).write_bytes(combined)
(folder / "playlist.json").write_text(json.dumps({
    "order": expected, "individual_durations_seconds": lengths, "gap_seconds": 1,
    "combined_file": combined_name, "review_status": "pending_user_audition",
    "original_character_voices": True, "existing_character_audio_used": False,
    "procedural_gurgle_added": False, "english_accent_evaluated": False,
    "production_voice_replaced": False, "microphone_used": False, "paid_api_calls": 0
}, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"validated_clips": len(expected), "durations_seconds": lengths,
                  "playing_order": expected, "combined": str(folder / combined_name)}), flush=True)
winsound.PlaySound(combined, winsound.SND_MEMORY)
print("All auditions finished playing.", flush=True)
