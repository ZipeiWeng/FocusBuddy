"""Record the real-data blocker after revalidating current authoritative files."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path

parent=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/improvement_runs')
registry_path=parent/'improvement_20261208T230649Z_b396b97b/source_registry.json'
raw=registry_path.read_bytes();registry=json.loads(raw)
tests_path=parent/'regression_20261208T233921Z_230b714b/test_result.json'
tests=json.loads(tests_path.read_bytes())
assert tests['passed'] and tests['tests_run']==525 and not tests['failures'] and not tests['errors']
assert len(registry['sources'])==16 and all(s['role']=='development' and s['development_exposed'] for s in registry['sources'])
assert all(s.get('environment_id') is None for s in registry['sources'])
baseline=hashlib.sha256((ROOT/'yolo26m.pt').read_bytes()).hexdigest()
assert baseline=='401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7'
stamp=datetime.now(timezone.utc)
directory=parent/('external_data_blocker_'+stamp.strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
directory.mkdir(parents=True,exist_ok=False)
(directory/'.gitignore').write_text('*\n',encoding='utf-8')
value={'schema_version':'camera_goal_blocked_audit_v1','recorded_at_utc':stamp.isoformat(),
 'goal_achieved':False,'audit_outcome':'BLOCKED_AUDIT_PASSED_PENDING_GOAL_STATUS_UPDATE',
 'previous_goal_turn':'progress: intake, candidate binding and independent evaluation checks implemented',
 'current_goal_turn':'progress: automatic runtime attribution and launcher configuration flow implemented/tested',
 'same_external_blocker_observed_in_consecutive_goal_turns':3,
 'blocking_condition':'No new independent physical-environment samples and complete human labels; existing reviews are development-exposed and lack verified environment provenance.',
 'registry':{'path':str(registry_path),'sha256':hashlib.sha256(raw).hexdigest(),'development_frames':16,'final_test_frames':0,'physical_environment_ids_known':False},
 'regression':{'path':str(tests_path),'tests_run':525,'passed':True,'actual_accuracy_validation':False},
 'baseline_sha256':baseline,'new_real_cloud_calls':0,'new_private_uploads':0,'actual_camera_connections':0,
 'new_real_test_frames':0,'weights_trained_or_replaced':False,
 'completion_requirements':{
    'frozen_original_baseline':'verified unchanged',
    'annotation_memory_feedback':'implemented; normal pathway tested with synthetic evidence',
    'independent_cross_environment_precision_and_recall_at_least_80_percent':'missing and unproven',
    'historical_development_scores':'below target; cannot substitute for final test',
    'final_test_data':'absent',
    'signed_persisted_memory_and_online_human_feedback':'unsupported, not claimed complete'},
 'required_external_input':['truthful provenance for old development environment(s)',
    'cooperative new physical-environment sampling after candidate freeze',
    'complete independent human labels under the fixed rules'],
 'cannot_substitute':['AI/pseudo labels as human ground truth','reusing development frames as unseen test','invented environments','further threshold tuning on the same eight frames'],
 'next_action_after_input':'Freeze the chosen actual candidate, collect and review independent scenes, evaluate all predeclared frames, and continue model improvement if P/R are below target.'}
(directory/'blocker_audit.json').write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
print(json.dumps({'audit':str(directory/'blocker_audit.json'),'goal_achieved':False,'final_test_frames':0,'baseline_unchanged':True,'tests_passed':525},ensure_ascii=False))
