"""Activate selected warm-v2 metadata after validating all seven exact caches."""
import hashlib
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
root = local_path(PROJECT / 'data/Camera/voice_profiles/cosyvoice_native')
staged = root / 'warm_v2/profile.json'
value = json.loads(staged.read_bytes())
phrases = ('Is that a speaker?', 'Is that a phone?', 'Is that a camera?',
           'Is that a monitor?', 'Is that a circuit board?', 'Which one do you mean?',
           'I mean the one in the yellow box. Is that a speaker?')
speaker = CachedVoiceSpeaker(profile_root=root, profile_id='cosyvoice-native', profile=value)
checks = [speaker.resolve(text, 'en-US', max_duration_seconds=7.5) for text in phrases]
assert all(item['status']=='ready' for item in checks)
assert value['profile_version']=='cosyvoice_native_warm_v2'
assert value['rhythm_postprocess']=={'method':'none','tempo':1.0,'preserve_pitch':True}
old = root / 'profile.json'
old_bytes = old.read_bytes()
backup = root / 'warm_v2/previous_active_profile.json'
if not backup.exists():
    backup.write_bytes(old_bytes)
new = root / 'profile.next.json'
new.write_bytes(staged.read_bytes())
os.replace(new, old)
print(json.dumps({'profile_version': value['profile_version'], 'cached_phrases':len(checks),
    'durations':[x['duration_seconds'] for x in checks],
    'prior_profile_sha256':hashlib.sha256(old_bytes).hexdigest(),
    'new_profile_sha256':hashlib.sha256(old.read_bytes()).hexdigest(), 'api_calls':0}))
