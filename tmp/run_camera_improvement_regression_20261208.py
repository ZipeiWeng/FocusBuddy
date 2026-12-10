"""Run the Camera suites with the tests-directory import path they expect."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import unittest
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path[0:0]=[str(ROOT),str(ROOT/'tests')]
from data_collection.Camera.ai_pose_paths import local_path

MODULES='''test_verification_engine test_verification_tracking_lifecycle test_verification_slow_sampling
test_verification_request_state test_verification_accuracy test_verification_full_frame
test_verification_integration test_verification_operational_policy test_verification_operational_runtime
test_verification_comparison test_verification_profiles test_ai_scene_discovery
test_ai_discovery_reassociation test_ai_discovery_runtime test_ai_discovery_memory
test_ai_discovery_attachment test_ai_discovery_predictions test_verified_feedback_bridge
test_camera_learning_baseline_launcher test_recognition_memory test_recognition_memory_import
test_recognition_box_review_import test_recognition_training_readiness test_recognition_improvement_protocol
test_camera_visual_prompt_experiment test_camera_text_prompt_experiment test_verification_recorded_replay
test_prepare_camera_improvement test_prepare_live_pipeline_review test_live_pipeline_evaluation
test_camera_phase3_live test_camera_live_view test_camera_live_profile_probe
test_register_camera_final_test test_assess_camera_improvement
test_candidate_runtime_binding test_camera_candidate_launchers'''.split()

def main():
    suite=unittest.defaultTestLoader.loadTestsFromNames(['tests.'+name for name in MODULES])
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    directory=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/improvement_runs')/('regression_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False)
    (directory/'.gitignore').write_text('*\n',encoding='utf-8')
    payload={'schema_version':'camera_improvement_regression_v1','passed':result.wasSuccessful(),
        'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
        'skipped':len(result.skipped),'modules':MODULES,'python_executable':sys.executable,
        'test_type':'synthetic_local_regression_not_real_camera_or_cloud_validation',
        'test_file_sha256':{name:hashlib.sha256((ROOT/'tests'/(name+'.py')).read_bytes()).hexdigest() for name in MODULES},
        'invocation_note':'Tests directory added explicitly because legacy camera_live_view imports sibling test_camera_phase2_live by top-level name.'}
    (directory/'test_result.json').write_text(json.dumps(payload,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(directory/'test_result.json'),**{k:payload[k] for k in ('passed','tests_run','failures','errors','skipped')}},ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1

if __name__=='__main__':raise SystemExit(main())
