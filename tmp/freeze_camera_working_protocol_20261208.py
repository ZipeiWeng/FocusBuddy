"""Save the explicit working metric in a new plan, preserving the old draft."""
from pathlib import Path
import json
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.recognition_improvement_protocol import assess
from scripts.prepare_camera_improvement import prepare

parent=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/improvement_runs')
previous=parent/'improvement_20261208T224947Z_160aefdd'
old=(previous/'source_registry.json').read_bytes()
registry=json.loads(old)
baseline=json.loads((previous/'run_plan.json').read_bytes())['baseline']
prepared=prepare([value['review'] for value in registry['review_snapshots']],
                 output_root=parent,baseline_manifest=ROOT/'data/Camera/model_versions/baseline/401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7/baseline_manifest.json')
folder=local_path(prepared['directory'])
protocol=json.loads((folder/'protocol.json').read_bytes())
registered=json.loads((folder/'source_registry.json').read_bytes())
evaluation=local_path(parent/'visual_reference_20261208T224958Z_ee6deadd/evaluations/evaluation_2a3e396ce82b/summary.json')
result=assess(json.loads(evaluation.read_bytes()),registered,protocol)
report=folder/('acceptance_'+uuid4().hex[:12]+'.json')
with report.open('x',encoding='utf-8') as stream:
    json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
assert (previous/'source_registry.json').read_bytes()==old
assert protocol['proposal_pending_user_metric_confirmation'] is False
assert not result['achieved']
print(json.dumps({**prepared,'acceptance_report':str(report),'status':result['status'],
                  'reasons':result['reasons'],'metric_definition_source':protocol['metric_definition_source'],
                  'old_draft_unchanged':True},ensure_ascii=False,indent=2))
