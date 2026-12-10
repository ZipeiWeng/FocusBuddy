"""Explicitly consented, four-source Local/AI experiment; no key in arguments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configured_args(profile='live', *, reviewed_source=False, max_concurrent=None, cost_cap_usd=None,verification_track_gap=3.):
    from data_collection.Camera.verification_profiles import get_profile, profile_arguments
    # A larger safe per-request reservation must not silently multiply the
    # experiment's previously approved total allowance.
    total_cost_cap = get_profile(profile)['default_total_cap_usd']
    if cost_cap_usd is not None:
        if (isinstance(cost_cap_usd,bool) or not math.isfinite(cost_cap_usd) or
                not 0 < cost_cap_usd <= total_cost_cap):
            raise ValueError('Cost override must lower the profile experiment cap')
        total_cost_cap = cost_cap_usd
    concurrent = max_concurrent if max_concurrent is not None else (4 if profile=='offline-max' else 1)
    result = [
        '--controlled-samples-per-stage','1','--controlled-max-concurrent',str(concurrent),
        '--controlled-selection','best',
        '--controlled-finish-when-results-ready',
        '--model','yolo26m.pt','--imgsz','640','--display-scale','1',
        '--ai-verification','openai','--allow-cloud-vision',
        '--verification-hourly-calls','4','--verification-daily-calls','4',
        '--verification-hourly-usd',str(total_cost_cap),'--verification-daily-usd',str(total_cost_cap),
        '--verification-max-pending','4' if profile=='offline-max' else '2',
        '--verification-track-gap',str(verification_track_gap),
        '--verification-operational-policy','local_then_ai',
        '--ai-scene-discovery',
        '--camera-taxonomy','fixed_v1','--verification-trial',
        '--record-test-video','--record-source-video','--source-video-mode','capture',
        '--test-snapshot-interval','10',
        '--test-media-fps','10','--close-preview-on-finish']
    if reviewed_source:
        result.append('--controlled-reviewed-source')
    return result + profile_arguments(profile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-cloud-vision', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--profile', choices=('live','live-compact','live-terra','live-luna','live-fast','live-scene','sol61-max','offline-max'), default='live')
    parser.add_argument('--camera-url',default=None,
                        help='Explicit current camera address; defaults to the existing source')
    parser.add_argument('--prompt-language', choices=('zh','en'), default='zh',
                        help='Action instructions/countdown; Chinese by default, independent of AI prompt language')
    parser.add_argument('--reviewed-source', action='store_true', help='Opt in to matched older-frame review display')
    parser.add_argument('--baseline-manifest', default=None,
                        help='Optional frozen baseline manifest; verified before camera/API starts')
    parser.add_argument('--local-voice-feedback',action='store_true',
                        help='Opt in to local speech/microphone with a separate source-review card')
    parser.add_argument('--voice-language',choices=('zh-CN','en-US'),default='zh-CN')
    parser.add_argument('--voice-backend',choices=('local','openai'),default='local')
    parser.add_argument('--voice-profile',choices=('system','c-bright','cosyvoice-english','cosyvoice-native'),default=None)
    parser.add_argument('--allow-cloud-audio',action='store_true')
    parser.add_argument('--voice-daily-usd',type=float,default=.01)
    parser.add_argument('--voice-local-fallback',action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument('--voice-ai-wait-seconds',type=float,default=5.)
    parser.add_argument('--verification-track-gap',type=float,default=3.)
    parser.add_argument('--enhanced-memory-dir',default=None,
                        help='Explicit stable enhanced memory root; frozen local baseline stays separate')
    parser.add_argument('--max-concurrent', type=int, choices=(1,2,3,4), default=None,
                        help='Controlled experiment only; total request/cost caps stay unchanged')
    parser.add_argument('--cost-cap-usd', type=float, default=None,
                        help='Lower this experiment cap, for example to preserve a shared retest budget')
    from scripts.camera_candidate_options import add_candidate_options,handle_candidate_options
    add_candidate_options(parser)
    options = parser.parse_args(argv)
    if not options.allow_cloud_vision:
        parser.error('Explicit consent is required to send up to four complete camera frames to OpenAI')
    os.chdir(ROOT)
    from data_collection.Camera.verification_trial_live import get_args, run
    args = get_args(configured_args(options.profile, reviewed_source=options.reviewed_source,
                                    max_concurrent=options.max_concurrent,cost_cap_usd=options.cost_cap_usd,
                                    verification_track_gap=options.verification_track_gap)+
                    ["--prompt-language", options.prompt_language]+
                    ["--voice-language",options.voice_language,"--voice-backend",options.voice_backend,
                     "--voice-daily-usd",str(options.voice_daily_usd),
                     "--voice-ai-wait-seconds",str(options.voice_ai_wait_seconds),
                     "--voice-local-fallback" if options.voice_local_fallback else "--no-voice-local-fallback"]+
                    (["--enhanced-memory-dir",options.enhanced_memory_dir] if options.enhanced_memory_dir else [])+
                    (["--camera-url",options.camera_url] if options.camera_url else [])+
                    (["--voice-profile",options.voice_profile] if options.voice_profile else [])+
                    (["--allow-cloud-audio"] if options.allow_cloud_audio else [])+
                    (["--local-voice-feedback"] if options.local_voice_feedback else []))
    if options.baseline_manifest:
        from data_collection.Camera.camera_model_versions import verify_baseline
        frozen=verify_baseline(options.baseline_manifest)
        args.model=frozen['model_path']
    if options.verification_candidate_freeze and not options.baseline_manifest:
        parser.error('Signed comparison requires an already existing --baseline-manifest; no weights are copied during verification')
    try:
        candidate=handle_candidate_options(options,args)
    except (ValueError,OSError) as error:
        parser.error(str(error))
    if candidate['export'] is not None:
        print(json.dumps(candidate['export']))
        return
    if options.prepare_only:
        print(json.dumps({'prepared_only':True,'model':args.ai_model,'reasoning':args.ai_reasoning_effort,
            'prompt_language':args.controlled_prompt_language,
            'max_calls':4,'estimated_cost_cap_usd':args.verification_daily_usd,'max_request_usd':args.verification_max_request_usd,
            'profile':options.profile,'response_style':args.ai_response_style,'timeout_seconds':args.ai_timeout_seconds,
            'operational_policy':args.verification_operational_policy,
            'ai_scene_discovery':args.ai_scene_discovery,'context_view_policy':args.ai_context_view_policy,
            'local_voice_feedback':args.local_voice_feedback,
            'voice_language':args.voice_language,
            'voice_backend':args.voice_backend,'cloud_audio_enabled':args.allow_cloud_audio,
            'voice_profile':args.voice_profile or 'configured',
            'voice_daily_usd':args.voice_daily_usd,
            'local_question_fallback_enabled':bool(args.local_voice_feedback and args.voice_local_fallback),
            'voice_ai_wait_seconds':args.voice_ai_wait_seconds,
            'verification_track_gap':args.verification_track_gap,
            'enhanced_memory_dir':args.ai_discovery_memory_dir,
            'source_view':args.verification_source_view,'source_video_mode':args.source_video_mode,
            'selection_policy':args.controlled_selection,
            'max_output_tokens':args.ai_max_output_tokens,'camera_opened':False,'api_calls':0,
            'candidate_freeze_sha256':(candidate['binding'] or {}).get('candidate_freeze_sha256')}))
        return
    if not os.environ.get('OPENAI_API_KEY') and os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
                secret, _ = winreg.QueryValueEx(key, 'OPENAI_API_KEY')
            if isinstance(secret, str) and secret.strip():
                os.environ['OPENAI_API_KEY'] = secret
            secret = None
        except OSError:
            pass
    if not os.environ.get('OPENAI_API_KEY'):
        parser.error('No configured API credential; nothing was started')
    directory = ROOT/'data/Camera/cameraActivityDataCollection/verification/learning/recordings'/(
        'learning_comparison_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ_')+uuid4().hex[:10])
    directory.mkdir(parents=True, exist_ok=False)
    (directory/'.gitignore').write_text('*\n', encoding='utf-8')
    args.output_dir = str(directory)
    from data_collection.Camera.camera_model_versions import freeze_baseline,verify_baseline
    frozen=(verify_baseline(options.baseline_manifest) if options.baseline_manifest else
            freeze_baseline(ROOT/'yolo26m.pt'))
    args.model=frozen['model_path']
    (directory/'model_isolation.json').write_text(json.dumps({
        'baseline':frozen,'enhanced_initial_weights_sha256':frozen['sha256'],
        'baseline_uses_ai':False,'baseline_reads_recognition_memory':False,
        'baseline_uses_new_training_data':False,'training_started':False,
        'comparison':'same local YOLO + hand ROI, with independent enhanced AI evidence'},indent=2),encoding='utf-8')
    print('Output: '+str(directory), flush=True)
    print('Four 30-second action stages. Later AI results use their own original source frames.', flush=True)
    print('Current view: '+args.verification_source_view+'. Use live for continuous actions; L manually reviews past AI frames.',flush=True)
    print(f'Local vs AI, not trained weights. Maximum four calls / USD {args.verification_daily_usd:g} estimated cap.', flush=True)
    run(args)


if __name__ == '__main__':
    main()
