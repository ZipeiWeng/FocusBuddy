"""One explicitly authorised Astra medium live trial; preserve previous batches."""
from datetime import datetime, timezone
import contextlib
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera import camera_closed_loop_benchmark as benchmark
from data_collection.Camera.camera_candidate_training import resolve_training_parent
from data_collection.Camera.camera_learning_batch import RoundBatchTrainer
from data_collection.Camera.recognition_training_readiness import _open_readonly_memory


def write_new(path, value):
    with local_path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def prepare():
    previous = local_path(json.loads(local_path(ROOT/'tmp/natural_live_retest_current.json').read_bytes())['plan_directory'])
    arguments = json.loads((previous/'proposed_arguments.json').read_bytes())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_') + uuid4().hex[:8]
    directory = local_path(ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans')/('astra_medium_' + stamp)
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'.gitignore').write_bytes(b'*\n')
    for name in ('seed_selections.json', 'class_aliases.json'):
        write_new(directory/name, json.loads((previous/name).read_bytes()))
    settings = {'--seed-selections': str(directory/'seed_selections.json'), '--class-aliases': str(directory/'class_aliases.json'),
        '--ai-model': 'gpt-6.2-astra', '--reasoning': 'medium', '--verification-threshold': '.9',
        '--vision-calls': '12', '--vision-usd': '3', '--max-request-usd': '1',
        '--input-usd-per-million': '8', '--output-usd-per-million': '40',
        '--training-epochs': '3', '--rounds': '3', '--round-seconds': '120', '--feedback-grace-seconds': '30',
        '--voice-daily-usd': '.01', '--ai-auto-training-confidence': '.9'}
    for flag, value in settings.items():
        if flag in arguments: arguments[arguments.index(flag)+1] = value
        else: arguments.extend((flag, value))
    assert '--prepare-only' in arguments and '--execute' not in arguments and '--legacy-whole-image-review' not in arguments
    options = benchmark.get_args(arguments)
    parent = resolve_training_parent(options.baseline_manifest, options.initial_candidate_manifest)
    trainer = RoundBatchTrainer(json.loads((directory/'seed_selections.json').read_bytes()), options.baseline_manifest,
        directory/'not_executed_training', epochs=3, class_aliases=json.loads((directory/'class_aliases.json').read_bytes()))
    coordinator, plan = benchmark.prepare_experiment(options)
    write_new(directory/'proposed_arguments.json', arguments)
    snapshots = [{'path': str(path.relative_to(ROOT)), 'sha256': hashlib.sha256(local_path(path).read_bytes()).hexdigest()}
        for path in sorted((ROOT/'data_collection/Camera').rglob('*.py'))]
    write_new(directory/'preflight_checks.json', {'state': 'PREPARED_NOT_EXECUTED', 'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
        'prepared_experiment_directory': str(coordinator.directory), 'seed_frames': len(trainer.seed_items),
        'baseline_sha256': parent['baseline_sha256'], 'candidate_sha256': parent['parent_model_sha256'],
        'model': options.ai_model, 'reasoning': options.reasoning, 'verification_threshold': options.verification_threshold,
        'vision_calls_total': 12, 'vision_usd_total': 3, 'audio_usd_total': .01,
        'per_round_quota': None, 'code_snapshots': snapshots, 'api_calls': 0, 'camera_connections': 0})
    write_new(directory/'execution_authorization.json', {'explicit_user_approval': True,
        'user_answer': '已就绪，按 US$3.01 总上限开始', 'recorded_at_utc': datetime.now(timezone.utc).isoformat(),
        'model': 'gpt-6.2-astra', 'reasoning': 'medium', 'vision_calls_total': 12, 'vision_usd_total': 3,
        'audio_usd_total': .01, 'selected_full_images_to_openai': True, 'necessary_answer_audio_to_openai': True,
        'video_screenshots_training_crops': 'local_only', 'training_scope': 'existing_opted_in_candidate_batch_and_validation_only',
        'automatic_formal_weight_replacement': False})
    if '--carry-budget-plan' in sys.argv:
        prior = local_path(sys.argv[sys.argv.index('--carry-budget-plan')+1])
        prior_log = (prior/'live_runtime.log').read_text(encoding='utf-8')
        prior_experiment = local_path(json.JSONDecoder().raw_decode(prior_log)[0]['experiment_directory'])
        ledger = prior_experiment/'shared_verification/budget_openai.sqlite3'
        with _open_readonly_memory(ledger) as db:
            calls, cost = db.execute('SELECT COUNT(*), COALESCE(SUM(cost),0) FROM requests').fetchone()
        write_new(directory/'budget_continuity.json', {'prior_plan': str(prior), 'prior_experiment': str(prior_experiment),
            'source_ledger': str(ledger), 'carried_calls': calls, 'carried_estimated_or_reserved_usd': cost,
            'combined_call_cap':12, 'combined_vision_usd_cap':3, 'unknown_usage_reservations_preserved':True,
            'user_restart_request':'重来一下吧，我刚刚离开了', 'new_spending_authorization':False})
        if not (prior/'participant_abort_notice.json').exists():
            write_new(prior/'participant_abort_notice.json', {'status':'PARTICIPANT_ABORTED_NOT_VALID_ACTION_TRIAL',
                'at_utc':datetime.now(timezone.utc).isoformat(), 'raw_observations_unchanged':True,
                'reason':'User was away and requested a new action trial', 'restart_plan':str(directory),
                'costs_and_reserved_calls_carried_forward':True})
    print(json.dumps({'status': 'PREPARED', 'plan_directory': str(directory), 'api_calls': 0}, ensure_ascii=False), flush=True)
    return directory


def run(directory):
    checks = json.loads((directory/'preflight_checks.json').read_bytes())
    auth = json.loads((directory/'execution_authorization.json').read_bytes())
    assert auth['explicit_user_approval'] and auth['model'] == 'gpt-6.2-astra'
    assert (auth['vision_calls_total'], auth['vision_usd_total'], auth['audio_usd_total']) == (12, 3, .01)
    for item in checks['code_snapshots']:
        if hashlib.sha256(local_path(ROOT/item['path']).read_bytes()).hexdigest() != item['sha256']:
            raise ValueError('Prepared implementation changed before execution')
    arguments = json.loads((directory/'proposed_arguments.json').read_bytes())
    arguments.remove('--prepare-only'); arguments.append('--execute')
    continuity_path=directory/'budget_continuity.json'
    if continuity_path.exists():
        continuity=json.loads(continuity_path.read_bytes())
        original_prepare=benchmark.prepare_experiment
        def prepare_with_prior_budget(options):
            coordinator,plan=original_prepare(options)
            target=local_path(coordinator.verification_root)/'budget_openai.sqlite3'
            if target.exists():raise ValueError('Refuse overwriting an existing budget ledger')
            target.parent.mkdir(parents=True,exist_ok=True)
            with _open_readonly_memory(continuity['source_ledger']) as source, sqlite3.connect(str(target)) as destination:
                source.backup(destination)
                copied=destination.execute('SELECT COUNT(*),COALESCE(SUM(cost),0) FROM requests').fetchone()
            if copied[0]!=continuity['carried_calls'] or abs(copied[1]-continuity['carried_estimated_or_reserved_usd'])>1e-8:
                raise ValueError('Budget carry-forward mismatch')
            write_new(coordinator.directory/'budget_continuity.json',continuity)
            return coordinator,plan
        benchmark.prepare_experiment=prepare_with_prior_budget
    benchmark.ACTION_ZH = ('双手自然打字或使用鼠标，让手腕和桌面入镜',
        '单手拿起手机放在胸前，缓慢转动，让手机和手腕入镜',
        '双手拿相机缓慢转动；没有相机就换拿水瓶',
        '放下物品，交叉双臂遮挡一只手腕，再恢复打字')
    write_new(directory/'participant_action_prompts.json', {'language': 'zh-CN', 'seconds_per_stage': 30, 'actions': benchmark.ACTION_ZH})
    write_new(directory/'execution_started.json', {'started_at_utc': datetime.now(timezone.utc).isoformat(), 'single_use': True})
    print(json.dumps({'status': 'STARTING_ASTRA_MEDIUM', 'plan_directory': str(directory), 'runtime_log': str(directory/'live_runtime.log')}, ensure_ascii=False), flush=True)
    with (directory/'live_runtime.log').open('x', encoding='utf-8', buffering=1) as log:
        try:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                result = benchmark.main(arguments)
            write_new(directory/'execution_result.json', result)
            print(json.dumps({'status': result.get('state'), 'directory': result.get('directory')}, ensure_ascii=False), flush=True)
        except BaseException as error:
            import traceback
            traceback.print_exc(file=log)
            print(json.dumps({'status': 'FAILED', 'error_type': type(error).__name__, 'runtime_log': str(directory/'live_runtime.log')}, ensure_ascii=False), flush=True)
            raise


if __name__ == '__main__':
    plan_directory = prepare()
    if '--prepare-only' not in sys.argv: run(plan_directory)
