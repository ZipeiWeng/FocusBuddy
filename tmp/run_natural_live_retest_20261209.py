"""Execute exactly one newly authorised natural-live trial, preserving all older runs."""
import contextlib
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera import camera_closed_loop_benchmark as benchmark


def run():
    pointer=json.loads(local_path(ROOT/'tmp/natural_live_retest_current.json').read_bytes())
    plan=local_path(pointer['plan_directory'])
    checks=json.loads((plan/'preflight_checks.json').read_bytes())
    authorization=json.loads((plan/'execution_authorization.json').read_bytes())
    if (authorization.get('explicit_user_approval') is not True or authorization.get('vision_call_cap')!=12 or
            authorization.get('vision_estimate_usd_cap')!=3. or authorization.get('audio_estimate_usd_cap')!=.01):
        raise PermissionError('This new trial needs its own bounded explicit approval')
    for record in checks['code_snapshots']:
        if hashlib.sha256(local_path(ROOT/record['path']).read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('Prepared implementation changed before execution')
    arguments=json.loads((plan/'proposed_arguments.json').read_bytes())
    assert '--legacy-whole-image-review' not in arguments and '--prepare-only' in arguments
    arguments.remove('--prepare-only')
    arguments.extend(('--execute','--input-usd-per-million','2','--output-usd-per-million','10'))
    # Trial instructions only; recognition, thresholds and old recordings stay intact.
    benchmark.ACTION_ZH=(
        '双手自然打字或使用鼠标，让手腕和桌面入镜',
        '单手拿起手机放在胸前，缓慢转动，让手机和手腕入镜',
        '双手拿相机缓慢转动；没有相机就换拿水瓶',
        '放下物品，交叉双臂遮挡一只手腕，再恢复打字')
    with (plan/'participant_action_prompts.json').open('x',encoding='utf-8') as stream:
        json.dump({'language':'zh-CN','same_four_stages_each_round':True,'seconds_per_stage':30,
            'actions':benchmark.ACTION_ZH,'changes_detection_algorithms':False},stream,ensure_ascii=False,indent=2)
    with (plan/'execution_started.json').open('x',encoding='utf-8') as stream:
        json.dump({'started_at_utc':datetime.now(timezone.utc).isoformat(),'new_batch':True},stream)
    print(json.dumps({'status':'STARTING_AUTHORISED_NATURAL_LIVE_TRIAL','plan_directory':str(plan),'runtime_log':str(plan/'live_runtime.log')}),flush=True)
    with (plan/'live_runtime.log').open('x',encoding='utf-8',buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):result=benchmark.main(arguments)
            with (plan/'execution_result.json').open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
            print(json.dumps({'status':result.get('state'),'directory':result.get('directory')}),flush=True)
        except BaseException as error:
            import traceback
            traceback.print_exc(file=log)
            print(json.dumps({'status':'FAILED','error_type':type(error).__name__,'runtime_log':str(plan/'live_runtime.log')}),flush=True)
            raise


if __name__=='__main__':run()
