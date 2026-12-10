"""Prepare or execute a new Sol Max retest with explicit, continuous budgets."""
import contextlib
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from uuid import uuid4

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera import camera_closed_loop_benchmark as benchmark
from data_collection.Camera.recognition_training_readiness import _open_readonly_memory

PRIOR=ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/astra_medium_20261209T141453Z_910a02f7'
POINTER=ROOT/'tmp/sol_max_retest_current.json'

def write(path,value):
    with local_path(path).open('x',encoding='utf-8') as stream:json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)

def snapshots():
    return [{'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(local_path(path).read_bytes()).hexdigest()}
        for path in sorted((ROOT/'data_collection/Camera').rglob('*.py'))]

def prepare():
    previous=local_path(PRIOR)
    directory=local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans')/(
        'sol61_max_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:8])
    directory.mkdir(parents=True,exist_ok=False);(directory/'.gitignore').write_bytes(b'*\n')
    args=json.loads((previous/'proposed_arguments.json').read_bytes())
    for name in ('seed_selections.json','class_aliases.json'):write(directory/name,json.loads((previous/name).read_bytes()))
    for flag,value in {'--seed-selections':str(directory/'seed_selections.json'),'--class-aliases':str(directory/'class_aliases.json'),
            '--ai-model':'gpt-6.1-sol','--reasoning':'max','--vision-calls':'36','--vision-usd':'3',
            '--max-request-usd':'.5','--input-usd-per-million':'2','--output-usd-per-million':'10'}.items():
        if flag in args:args[args.index(flag)+1]=value
        else:args.extend((flag,value))
    assert '--prepare-only' in args and '--execute' not in args
    options=benchmark.get_args(args);coordinator,plan=benchmark.prepare_experiment(options)
    prior_experiment=local_path(json.JSONDecoder().raw_decode((previous/'live_runtime.log').read_text(encoding='utf-8'))[0]['experiment_directory'])
    ledger=prior_experiment/'shared_verification/budget_openai.sqlite3'
    with _open_readonly_memory(ledger) as db:
        calls,cost=db.execute('SELECT COUNT(*),COALESCE(SUM(cost),0) FROM requests').fetchone()
    continuity={'prior_plan':str(previous),'prior_experiment':str(prior_experiment),'source_ledger':str(ledger),
        'carried_calls':calls,'carried_estimated_or_reserved_usd':cost,'combined_call_cap':36,'combined_vision_usd_cap':3,
        'unknown_usage_reservations_preserved':True,'new_budget_amount':0,'additional_call_capacity':36-calls}
    write(directory/'budget_continuity.json',continuity)
    write(directory/'proposed_arguments.json',args)
    write(directory/'preflight_checks.json',{'status':'PREPARED_NOT_AUTHORISED','at_utc':datetime.now(timezone.utc).isoformat(),
        'experiment_plan':plan,'code_snapshots':snapshots(),'model':'gpt-6.1-sol','reasoning':'max',
        'vision_usd_total_including_cancelled_attempts':3,'audio_daily_usd_cap':.01,'code_change_requires_reprepare':True,
        'question_pipeline_fix':'validated current uncertain AI tracks now reach interaction-gated questions',
        'camera_opened':False,'api_calls':0,'training_started':False})
    with local_path(POINTER).open('w',encoding='utf-8') as stream:json.dump({'plan_directory':str(directory)},stream)
    print(json.dumps({'status':'PREPARED_NOT_AUTHORISED','plan_directory':str(directory),'continuity':continuity},ensure_ascii=False),flush=True)

def run():
    directory=local_path(json.loads(local_path(POINTER).read_bytes())['plan_directory'])
    auth=json.loads((directory/'execution_authorization.json').read_bytes())
    if not (auth.get('explicit_user_approval')is True and auth.get('model')=='gpt-6.1-sol' and auth.get('reasoning')=='max'
            and auth.get('combined_call_cap')==36 and auth.get('combined_vision_usd_cap')==3 and auth.get('audio_usd_cap')==.01):
        raise PermissionError('Explicit approval for extra call capacity within the unchanged total budget is required')
    checks=json.loads((directory/'preflight_checks.json').read_bytes())
    if snapshots()!=checks['code_snapshots']:raise ValueError('Prepared Camera code changed; reprepare before execution')
    continuity=json.loads((directory/'budget_continuity.json').read_bytes())
    original_prepare=benchmark.prepare_experiment
    def carry_budget(options):
        coordinator,plan=original_prepare(options)
        target=local_path(coordinator.verification_root)/'budget_openai.sqlite3'
        if target.exists():raise ValueError('Refuse overwriting budget')
        target.parent.mkdir(parents=True,exist_ok=True)
        with _open_readonly_memory(continuity['source_ledger']) as source,sqlite3.connect(str(target)) as dest:
            source.backup(dest);actual=dest.execute('SELECT COUNT(*),COALESCE(SUM(cost),0) FROM requests').fetchone()
        if actual[0]!=continuity['carried_calls'] or abs(actual[1]-continuity['carried_estimated_or_reserved_usd'])>1e-8:
            raise ValueError('Budget continuity mismatch')
        write(coordinator.directory/'budget_continuity.json',continuity)
        return coordinator,plan
    benchmark.prepare_experiment=carry_budget
    args=json.loads((directory/'proposed_arguments.json').read_bytes());args.remove('--prepare-only');args.append('--execute')
    benchmark.ACTION_ZH=('双手自然打字或使用鼠标，让手腕和桌面入镜',
        '单手拿起手机放在胸前，缓慢转动，让手机和手腕入镜',
        '双手拿相机缓慢转动；没有相机就换拿水瓶',
        '放下物品，交叉双臂遮挡一只手腕，再恢复打字')
    write(directory/'execution_started.json',{'at_utc':datetime.now(timezone.utc).isoformat(),'single_use':True})
    write(directory/'participant_action_prompts.json',{'actions':benchmark.ACTION_ZH,'language':'zh-CN','seconds_per_stage':30})
    print(json.dumps({'status':'STARTING_SOL61_MAX','plan_directory':str(directory),'runtime_log':str(directory/'live_runtime.log')},ensure_ascii=False),flush=True)
    with (directory/'live_runtime.log').open('x',encoding='utf-8',buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):result=benchmark.main(args)
            write(directory/'execution_result.json',result)
            print(json.dumps({'status':result.get('state'),'directory':result.get('directory')},ensure_ascii=False),flush=True)
        except BaseException as error:
            import traceback
            traceback.print_exc(file=log)
            print(json.dumps({'status':'FAILED','error_type':type(error).__name__},ensure_ascii=False),flush=True)
            raise

if __name__=='__main__':
    run() if '--execute' in sys.argv else prepare()
