"""Prepare the requested NEW live-dialogue trial; no paid request or capture persistence."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_closed_loop_benchmark import get_args,prepare_experiment
from data_collection.Camera.camera_candidate_training import resolve_training_parent
from data_collection.Camera.camera_learning_batch import RoundBatchTrainer


def main():
    old=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/retest_en_6s_20261209T100137Z_d4e76bc7')
    arguments=json.loads((old/'proposed_arguments.json').read_bytes())
    output=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans')/('natural_live_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    output.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        with (output/name).open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
    (output/'.gitignore').write_bytes(b'*\n')
    for name in ('seed_selections.json','class_aliases.json'):write(name,json.loads((old/name).read_bytes()))
    for flag,value in (('--seed-selections',str(output/'seed_selections.json')),('--class-aliases',str(output/'class_aliases.json')),
            ('--training-epochs','3'),('--feedback-grace-seconds','30')):
        arguments[arguments.index(flag)+1]=value
    arguments.extend(('--ai-auto-training-confidence','.9'))
    options=get_args(arguments)
    parent=resolve_training_parent(options.baseline_manifest,options.initial_candidate_manifest)
    seeds=json.loads((output/'seed_selections.json').read_bytes());aliases=json.loads((output/'class_aliases.json').read_bytes())
    trainer=RoundBatchTrainer(seeds,options.baseline_manifest,output/'not_executed_training',epochs=3,class_aliases=aliases)
    coordinator,plan=prepare_experiment(options)
    write('proposed_arguments.json',arguments)
    paths=['data_collection/Camera/'+name for name in ('camera_closed_loop_benchmark.py','camera_learning_feedback.py',
        'camera_live_learning.py','camera_learning_admission.py','camera_learning_batch.py','camera_adaptive_training_export.py',
        'verification_runtime.py','recognition_voice_preview.py','recognition_voice_feedback.py','voice_question_templates.py','voice_short_answers.py')]
    checks={'schema_version':'natural_live_retest_preflight_v1','prepared_at_utc':datetime.now(timezone.utc).isoformat(),
        'plan_directory':str(output),'prepared_experiment_directory':str(coordinator.directory),'status':'PREPARED_NOT_EXECUTED',
        'baseline_sha256':parent['baseline_sha256'],'initial_candidate_sha256':parent['parent_model_sha256'],
        'seed_frames':len(trainer.seed_items),'rounds':3,'seconds_per_round':120,'training_epochs':3,
        'legacy_whole_image_review':False,'voice_language':'en-US','spoken_accent':'en-GB','voice_profile':'cosyvoice_native_warm_v2',
        'answer_start_wait_seconds':6,'action_prompts':'Chinese','vision_new_call_cap':12,'vision_estimate_usd_cap':3.,'audio_estimate_usd_cap':.01,
        'cloud_consent_for_new_batch':'PENDING','media_and_training_crops':'local_only','api_calls':0,'actual_training_runs':0,
        'pricing_source':'https://developers.openai.com/api/docs/pricing','input_usd_per_million':2.,'output_usd_per_million':10.,
        'code_snapshots':[{'path':name,'sha256':hashlib.sha256(local_path(ROOT/name).read_bytes()).hexdigest()} for name in paths]}
    write('preflight_checks.json',checks)
    with local_path(ROOT/'tmp/natural_live_retest_current.json').open('w',encoding='utf-8') as stream:
        json.dump({'plan_directory':str(output)},stream)
    print(json.dumps({k:checks[k] for k in ('plan_directory','prepared_experiment_directory','status','seed_frames','legacy_whole_image_review','api_calls')},ensure_ascii=False))


if __name__=='__main__':main()
