"""One explicitly announced RAM-only acoustic diagnostic; no transcription."""
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.voice_audio_capture import capture_bounded
print("Local microphone diagnostic: one cue after five seconds; no upload/no audio file",flush=True)
time.sleep(5)
result=capture_bounded(enable=True,max_seconds=5,start_wait_seconds=3,ready_tone=True)
result["wav_bytes"]=None
print(json.dumps(result,ensure_ascii=False),flush=True)
