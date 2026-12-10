"""Play the newly created auditions, not previously rejected voices."""
from pathlib import Path
import json
import sys
import time
import wave
import winsound

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data_collection.Camera.ai_pose_paths import local_path

folder = local_path(Path(__file__).resolve().parents[2] / (
    "data/Camera/voice_demos/creature_reactions/20261208T183742Z_6ea7913a"
))
for name in ("soft_hum", "little_gurgle", "curious_hum", "rounded_speech_with_reactions"):
    path = folder / (name + ".wav")
    with wave.open(str(path), "rb") as source:
        assert source.getnchannels() == 1 and source.getsampwidth() == 2
        assert source.getnframes() > 0 and source.getframerate() == 24000
    print(json.dumps({"playing": name}), flush=True)
    winsound.PlaySound(path.read_bytes(), winsound.SND_MEMORY)
    time.sleep(0.45)
print("Audition playback completed.", flush=True)
