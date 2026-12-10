"""Reproduce the study's data plumbing without a camera, key, images or model.

All checkpoint bytes and detections are fabricated SOFTWARE TEST FIXTURES,
never measurements or accuracy evidence. No human reference labels are created.
"""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def run_demo(output_parent='data/Camera/comparison_exports'):
    import numpy as np
    from data_collection.Camera.ai_pose_paths import local_path
    from data_collection.Camera.camera_model_versions import freeze_baseline
    from data_collection.Camera.camera_ai_value_experiment import prepare_study,ABCStudyRecorder,run_shared_source,write_evaluation
    root=local_path(output_parent)/('synthetic_reproduction_'+uuid4().hex[:12]);root.mkdir(parents=True,exist_ok=False)
    (root/'.gitignore').write_bytes(b'*\n')
    checkpoint=root/'SYNTHETIC_FIXTURE_NOT_A_REAL_MODEL.pt'
    checkpoint.write_bytes(b'SYNTHETIC SOFTWARE FIXTURE ONLY - NOT YOLO WEIGHTS - NEVER LOAD AS A MODEL')
    baseline=freeze_baseline(checkpoint,root/'synthetic_versions')
    plan=prepare_study(root/'fixture_study',baseline['manifest_path'],classes=['bottle','keyboard'],
        environments={'fixture_only':'development'},round_count=1,simulation=True)
    start=datetime(2026,1,1,tzinfo=timezone.utc);packets=[]
    for number in range(1,9):
        frame=np.zeros((24,32,3),np.uint8);frame[2:12,number:number+6]=(number*20,80,140)
        meta={'session_id':'SYNTHETIC_SESSION','frame_id':number,'sample_id':'SYNTHETIC_SAMPLE_'+str(number),
            'timestamp_utc':(start+timedelta(seconds=number)).isoformat(),'source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()}
        packets.append({'frame':frame,'meta':meta,'environment_id':'fixture_only','capture_group':'SYNTHETIC_GROUP',
            'event_id':'SYNTHETIC_EVENT_'+str((number-1)//4),'elapsed_seconds':float(number-1)})
    def processor(arm):
        def process(frame,meta,context):
            disabled=arm=='C'
            return {'source_identity':meta,'model_sha256':context['current_model_sha256'],'is_mock':True,
                'execution_status':'NOT_EXECUTED'if disabled else'EXECUTED','status':'UNAVAILABLE'if disabled else'OK',
                'predictions':[]if disabled else[{'class_name':'bottle','confidence':.5,'bbox_xyxy':[2,2,10,12],
                    'source':'local','accepted':True,'fixture_not_real_detection':True}],
                'cloud_vision_enabled':False,'memory_enabled':False,'voice_feedback_enabled':False,'decision_latency_ms':0.,
                'latency_is_fixture_not_measurement':True}
        return process
    with ABCStudyRecorder(plan['plan'])as recorder:
        state=run_shared_source(recorder,packets,{arm:processor(arm)for arm in('A','B','C')})
    evaluation=write_evaluation(plan['plan'])
    (root/'README_SYNTHETIC_ONLY.txt').write_text(
        'SOFTWARE TEST FIXTURE ONLY. All model bytes, pixels and predictions are fabricated.\n'
        'No camera, microphone, vision API, trained detector or human Ground Truth was used.\n'
        'No recognition gain can be computed. Evaluation deliberately leaves accuracy null.\n'
        'The .pt file is a byte-hash fixture, NOT loadable model weights.\n',encoding='utf-8')
    result={'status':'SYNTHETIC_SOFTWARE_REPRODUCTION_ONLY','directory':str(root),'plan':plan['plan'],
        'recorded_fixture_frames':state['frames'],'evaluation_report':evaluation['report'],'accuracy':None,
        'camera_opened':False,'microphone_opened':False,'api_calls':0,'model_inference_calls':0,'training_started':False,
        'private_images_copied':False,'human_reference_created':False}
    (root/'reproduction_summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output-parent',default='data/Camera/comparison_exports')
    options=parser.parse_args(argv);result=run_demo(options.output_parent)
    print(json.dumps(result,ensure_ascii=False));return result


if __name__=='__main__':main()
