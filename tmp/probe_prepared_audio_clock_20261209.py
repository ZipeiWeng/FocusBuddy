"""RAM-only driver-clock preflight, no user answer/upload/audio persistence."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.voice_audio_capture import prepare_capture_bounded
source=prepare_capture_bounded(enable=True,max_seconds=1,start_wait_seconds=1,energy_threshold=.002,ready_tone=False)
try:
    print(json.dumps({"ready":source.wait_ready(timeout_seconds=3)},ensure_ascii=False),flush=True)
    time.sleep(.4)
    result=source.capture();result["wav_bytes"]=None
    print(json.dumps(result,ensure_ascii=False),flush=True)
finally:source.close()
