"""Explicit, free local question/answer diagnostic, with no image or cloud API."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_profiles import configured_local_recognizer

question='Is that a speaker?'
voice=configured_local_recognizer(enable=True,language='en-US',profile='cosyvoice-native')
ready=voice.question_audio_ready(question)
if ready.get('status')!='ready':
    print(json.dumps({'status':'NOT_READY','reason':ready.get('reason'),'api_calls':0}));raise SystemExit(2)
print(json.dumps({'status':'ASKING_NOW','question':question,'api_calls':0,'purpose':'audio diagnostic only; not object evidence'}),flush=True)
try:
    result=voice.ask(question,timeout_seconds=15.)
finally:
    close=getattr(voice.selected_speaker,'close',None)
    if callable(close):close()
result={'schema_version':'local_voice_preflight_v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'question':question,'result':result,'api_calls':0,'camera_opened':False,'audio_saved':False,
    'training_started':False,'not_object_ground_truth':True}
directory=local_path(ROOT/'data/Camera/voice_diagnostics')
directory.mkdir(parents=True,exist_ok=True)
path=directory/('local_preflight_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8]+'.json')
with path.open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
print(json.dumps({'report':str(path),**result},ensure_ascii=False),flush=True)
