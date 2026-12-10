"""Freeze an offline improvement plan and register already-exposed dev data.

No training/inference/API/camera/credential access. Registering old samples as
development prevents reporting their tuned scores as unseen generalisation.
"""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_model_versions import freeze_baseline,verify_baseline
from data_collection.Camera.recognition_improvement_protocol import DEFAULT_PROTOCOL,canonical_protocol_sha256
from data_collection.Camera.verification_scene_review import _source_pixels


def prepare(reviews, *, output_root, baseline_manifest=None, model=None):
    if not reviews:raise ValueError('Register at least one exposed development review')
    frozen=(verify_baseline(baseline_manifest) if baseline_manifest else
            freeze_baseline(model or PROJECT/'yolo26m.pt'))
    sources=[];seen=set();snapshots=[];counts=Counter()
    for input_path in reviews:
        directory=local_path(input_path)
        path=directory/'independent_ground_truth.json'
        raw=path.read_bytes();value=json.loads(raw)
        if value.get('schema_version')!='independent_object_ground_truth_v1':
            raise ValueError('Expected a human bounding-box review')
        snapshots.append({'review':str(directory),'sha256':hashlib.sha256(raw).hexdigest(),
                          'purpose':value.get('purpose'),'annotation_method':value.get('annotation_method')})
        for source in value['sources']:
            _source_pixels(directory,source)
            key=tuple(source[k] for k in ('session_id','frame_id','sample_id','source_frame_sha256'))
            if key in seen:continue
            seen.add(key)
            sources.append({**{k:source[k] for k in ('session_id','frame_id','sample_id','source_frame_sha256','timestamp_utc')},
                'source_id':source['source_id'],'role':'development','development_exposed':True,
                'environment_id':source.get('environment_id'),
                'image_sha256':source['image_sha256'],'complete':source.get('complete') is True,
                'review_sha256':snapshots[-1]['sha256'],'review_directory':str(directory),
                'final_test_eligible':False})
            counts.update(obj.get('visibility','missing') for obj in source.get('objects',[]))
        if path.read_bytes()!=raw:raise ValueError('Review changed during registration')
    identity=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid4().hex[:8]
    output=local_path(output_root)/('improvement_'+identity)
    output.mkdir(parents=True,exist_ok=False)
    (output/'.gitignore').write_text('*\n',encoding='utf-8')
    protocol=dict(DEFAULT_PROTOCOL)
    protocol_sha=canonical_protocol_sha256(protocol)
    frozen_at=datetime.now(timezone.utc).isoformat()
    registry={'schema_version':'camera_improvement_source_registry_v1','sources':sources,'review_snapshots':snapshots,
              'protocol_sha256':protocol_sha,'frozen_at_utc':frozen_at}
    manifest={'schema_version':'camera_improvement_run_v1','run_id':identity,'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'status':'IN_PROGRESS_NOT_80_PERCENT_VALIDATED','baseline':frozen,'protocol':protocol,
        'protocol_sha256':protocol_sha,'protocol_frozen_at_utc':frozen_at,
        'development_frames':len(sources),'development_sessions':len({s['session_id'] for s in sources}),
        'development_visibility_counts':dict(counts),'registered_unseen_final_test_frames':0,
        'physical_environment_ids_verified':False,'current_cloud_budget_usd':0,
        'new_cloud_calls_require_budget_and_upload_authorization':True,
        'training_started':False,'weights_replaced':False,'baseline_uses_learning_data':False,
        'pipeline_code_sha256':{name:hashlib.sha256((PROJECT/'data_collection/Camera'/name).read_bytes()).hexdigest()
            for name in ('verification_engine.py','ai_scene_discovery.py','ai_discovery_attachment.py','verification_runtime.py')},
        'next_steps':['Fix demonstrated stale/request-association defects without reducing identity safeguards.',
                      'Replay saved responses at their recorded arrival times; mark MJPG proxy pixels explicitly.',
                      'Evaluate an isolated local human-reference visual-recognition candidate using old-session references.',
                      'Collect separate human-labelled new environments for frozen final acceptance; old development frames cannot satisfy it.']}
    for name,value in (('source_registry.json',registry),('protocol.json',protocol),('run_plan.json',manifest)):
        with (output/name).open('x',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return {'directory':str(output),'registered_development_frames':len(sources),'visibility_counts':dict(counts),
            'baseline_sha256':frozen['sha256'],'final_test_frames':0,'api_calls':0,'training_started':False}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development-review',action='append',required=True)
    parser.add_argument('--baseline-manifest')
    parser.add_argument('--model',default=str(PROJECT/'yolo26m.pt'))
    parser.add_argument('--output-root',default=str(PROJECT/'data/Camera/cameraActivityDataCollection/verification/improvement_runs'))
    args=parser.parse_args(argv)
    print(json.dumps(prepare(args.development_review,output_root=args.output_root,
        baseline_manifest=args.baseline_manifest,model=args.model),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
