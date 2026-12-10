"""Run local PC, browser, phone and camera collection with the Loopy bridge."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from getpass import getpass
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
import json
import os
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_decision import TaskProfile
from data_fusion.loopy_robot import LoopyClient, RobotError
from scripts.run_loopy import _bridge
from scripts.start_camera_live import configured_args


OUTPUT = ROOT / 'data/Fusion/loopy_system'


def _args(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True, help='Private address of the Loopy ESP32')
    parser.add_argument('--profile', required=True, type=Path, help='Existing FocusBuddy task profile JSON')
    parser.add_argument('--camera-url', help='Optional override for the separate workspace camera')
    parser.add_argument('--duration-seconds', type=int, default=3600,
                        help='Bridge run time in seconds (1 to 14400). Use 0 to run until stopped.')
    parser.add_argument('--start-task', action='store_true', help='Begin the configured task immediately')
    parser.add_argument('--focus-demo', action='store_true', help='Use the opt-in 5+5 second focus demonstration')
    parser.add_argument('--cloud-topic-review', choices=('web', 'all'),
                        help='Allow filtered foreground text review when local focus classification abstains')
    parser.add_argument('--topic-max-usd', help='Estimated USD limit for this run, separate from chat')
    parser.add_argument('--audio', action='store_true', help='Allow Loopy voice and cues; requires --voice-input for reply windows')
    parser.add_argument('--voice-input', action='store_true', help='Transcribe Loopy microphone clips locally')
    parser.add_argument('--pc-wake', action='store_true', help='Enable Loopy wake detection using the PC microphone')
    parser.add_argument('--pc-reply', action='store_true', help='Use the PC microphone in explicitly opened reply windows')
    parser.add_argument('--wake-word-runtime', type=Path, help='Optional isolated Sherpa-ONNX wake-word runtime')
    parser.add_argument('--whisper-model', type=Path, help='Optional path to a local Whisper model')
    parser.add_argument('--sensevoice-model', type=Path, help='Optional local Sherpa-ONNX SenseVoice int8 model directory')
    parser.add_argument('--speech-cuda-packages', type=Path, help='Optional isolated CUDA PyTorch directory for the selected local voices')
    parser.add_argument('--qwen-graph-packages', type=Path, help='Optional CUDA graph acceleration for the local C Bright voice')
    parser.add_argument('--fast-english', action='store_true', help='Use the approved fast local English voice with Warm B fallback')
    parser.add_argument('--original-chinese', action='store_true', help='Render C Bright with its original synthesis backend')
    parser.add_argument('--language', choices=('en-US', 'zh-CN'), default='en-US', help='Initial reply voice')
    parser.add_argument('--zone', default='Europe/London', help='Time zone used for spoken reminders')
    parser.add_argument('--clear-arm', action='store_true', help='Allow only verified, calibrated non-contact motion in a cleared area')
    parser.add_argument('--voice-wave', action='store_true',
                        help='Compatibility flag only. Daily voice gestures use the eyes and audio.')
    parser.add_argument('--allow-cloud-chat', action='store_true', help='Opt in to daily-mode OpenAI text chat')
    parser.add_argument('--local-chat-model', type=Path, help='Local GGUF model for offline chat and budget fallback')
    parser.add_argument('--chat-vulkan-device', type=int, help='Optional local llama.cpp Vulkan device index')
    parser.add_argument('--allow-focus-chat', action='store_true', help='Also allow chat after a user wake in focus mode')
    parser.add_argument('--chat-max-usd', help='Positive maximum estimated chat spend for this run')
    parser.add_argument('--existing-browser-timeline', type=Path, help='CSV or daily directory from an already running browser receiver')
    parser.add_argument('--existing-phone', type=Path, help='CSV or daily directory from an already running phone receiver')
    args = parser.parse_args(argv)
    if not 0 <= args.duration_seconds <= 14400:
        parser.error('--duration-seconds must be between 0 and 14400')
    if args.cloud_topic_review or args.topic_max_usd is not None:
        try:
            limit = Decimal(args.topic_max_usd or '0')
        except InvalidOperation:
            parser.error('--topic-max-usd must be a positive amount')
        if not args.cloud_topic_review or not limit.is_finite() or limit <= 0:
            parser.error('specify --cloud-topic-review and a positive --topic-max-usd together')
    if args.allow_focus_chat and not ((args.allow_cloud_chat or args.local_chat_model) and args.pc_wake):
        parser.error('--allow-focus-chat requires chat and --pc-wake')
    if args.local_chat_model and not args.audio:
        parser.error('--local-chat-model requires --audio')
    if args.allow_cloud_chat:
        try:
            amount = Decimal(args.chat_max_usd or '0')
        except InvalidOperation:
            parser.error('--chat-max-usd must be a positive amount')
        if not args.audio or not amount.is_finite() or amount <= 0:
            parser.error('cloud chat requires --audio and a positive --chat-max-usd')
    if args.pc_wake and not args.voice_input:
        parser.error('--pc-wake requires --voice-input')
    if args.pc_reply and not args.pc_wake:
        parser.error('--pc-reply requires --pc-wake')
    if args.wake_word_runtime is not None and not args.pc_wake:
        parser.error('--wake-word-runtime requires --pc-wake')
    if args.audio and not args.voice_input:
        parser.error('Loopy speech can open its reply microphone window; --audio requires --voice-input')
    if args.focus_demo and not (args.audio and args.voice_input):
        parser.error('--focus-demo requires --audio and --voice-input')
    if args.voice_wave and not args.voice_input:
        parser.error('--voice-wave requires --voice-input')
    if args.speech_cuda_packages is not None and not args.audio:
        parser.error('--speech-cuda-packages requires --audio')
    if args.qwen_graph_packages is not None and args.speech_cuda_packages is None:
        parser.error('--qwen-graph-packages requires --speech-cuda-packages')
    if args.fast_english and args.qwen_graph_packages is None:
        parser.error('--fast-english requires --qwen-graph-packages')
    if args.sensevoice_model is not None and not args.voice_input:
        parser.error('--sensevoice-model requires --voice-input')
    try:
        ZoneInfo(args.zone)
    except ZoneInfoNotFoundError:
        parser.error('--zone must name an installed IANA time zone')
    args.profile = local_path(args.profile)
    args.no_asr = not args.voice_input
    for name in ('existing_browser_timeline', 'existing_phone', 'whisper_model', 'sensevoice_model',
                 'speech_cuda_packages', 'qwen_graph_packages', 'wake_word_runtime', 'local_chat_model'):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, local_path(path))
    return parser, args


@contextmanager
def _single_instance(base):
    import msvcrt

    with (base / 'system.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'\0')
            lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError('a Loopy system launcher already owns this data directory') from exc
        try:
            yield
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def _own_receiver(stack, server):
    worker = Thread(target=server.serve_forever, kwargs={'poll_interval': .2}, daemon=True)
    stack.callback(server.server_close)
    worker.start()
    stack.callback(server.shutdown)


def _stop_pc(stop, worker):
    stop.set()
    worker.join(timeout=3)


def _start_sources(stack, args, run, status):
    sys.path.insert(0, str(ROOT / 'data_collection/PC/browser'))
    from data_collection.PC import focusbuddy_pc_logger as pc
    from data_collection.PC.browser import receiver as browser
    from data_collection.Phone import phone_event_server as phone

    timeline = run / 'timeline'
    timeline.mkdir()
    pc.DATA_FOLDER = timeline
    stop = Event()
    worker = Thread(target=pc.main, kwargs={'stop_event': stop}, daemon=True)
    worker.start()
    stack.callback(_stop_pc, stop, worker)
    args.timeline = [timeline]
    if args.existing_browser_timeline:
        args.timeline.append(args.existing_browser_timeline)
        status['browser'] = 'reading_existing'
    else:
        browser.STORE = browser.UnifiedActivityStore(timeline)
        try:
            server = browser.ReceiverServer((browser.HOST, browser.PORT), browser.Handler)
        except OSError:
            status['browser'] = 'unavailable'
            print('Browser receiver unavailable. Use --existing-browser-timeline to read its current logs.', flush=True)
        else:
            from data_fusion.focus_content import LivePageContent
            args.focus_content = LivePageContent()
            server.focus_content = args.focus_content
            stack.callback(args.focus_content.clear)
            _own_receiver(stack, server)
            status['browser'] = 'listening'

    args.phone = []
    if args.existing_phone:
        args.phone.append(args.existing_phone)
        status['phone'] = 'reading_existing'
        return
    try:
        key = phone.KEY_FILE.read_text(encoding='utf-8').strip()
    except OSError:
        key = ''
    if not key:
        status['phone'] = 'existing_key_unavailable'
        print('Phone receiver needs the existing phone access key. Other sources remain available.', flush=True)
        return
    phone_dir = run / 'phone'
    phone_dir.mkdir()
    try:
        server = phone.PhoneEventServer((phone.HOST, phone.PORT), access_key=key, data_folder=phone_dir)
    except OSError:
        status['phone'] = 'unavailable'
        print('Phone receiver unavailable. Use --existing-phone to read its current logs.', flush=True)
    else:
        _own_receiver(stack, server)
        args.phone.append(phone_dir)
        status['phone'] = 'listening'


def _camera_args(args, camera):
    camera_limit = args.duration_seconds + 75 if args.duration_seconds else 0
    options = configured_args('local', camera_url=args.camera_url, max_seconds=camera_limit)
    options[options.index('--output-dir') + 1] = str(camera)
    options[options.index('--verification-dir') + 1] = str(camera / 'verification')
    return ['-m', 'data_collection.Camera.live_yolo', *options, '--no-preview', '--no-recognition-memory']


def _stop_child(child, status):
    if child.poll() is None:
        status['camera_stopped_by_launcher'] = True
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)


def _restore_audio(client, stream_id):
    try:
        state = client.state()
        if state.get('stream_id') == stream_id and state.get('audio', {}).get('enabled') is False:
            # The quiet collector owns its last presence heartbeat. Clear it
            # before restoring audio so an old absence does not start purring.
            client.event('presence', value='unknown')
            client.form('/api/audio/mute', muted=0)
    except RobotError:
        print('Could not restore the previous Loopy speaker setting after disconnect.', file=sys.stderr)


def _run(client, args, base):
    state = client.state()
    if (state.get('voice_pack') not in ('cosyvoice-native', 'c-bright') or
            set(state.get('voice_languages') or ()) != {'en-GB', 'zh-CN'} or
            state.get('auto_motion_guarded') is not True):
        raise RobotError('A verified bilingual Loopy firmware with the motion guard is required.')
    if args.focus_demo and state.get('focus_demo_supported') is not True:
        raise RobotError('The connected Loopy firmware has no focus demonstration support.')
    run = base / ('collection_' + uuid4().hex[:12])
    run.mkdir()
    args.output_parent = base
    args.camera_observations = run / 'camera'
    args.camera = args.camera_observations / 'verification'
    status = {'started_utc': datetime.now(timezone.utc).isoformat(), 'phase': 'starting',
              'duration_seconds': args.duration_seconds}

    def save_status():
        (run / 'status.json').write_text(json.dumps(status, indent=2) + '\n', encoding='utf-8')

    print(f'Local collection: {run}', flush=True)
    if args.duration_seconds:
        print(f'Bridge will stop after {args.duration_seconds} seconds. Use --duration-seconds 0 for continuous use.', flush=True)
    else:
        print(f'Continuous collection. Press Ctrl+C or create {base / "stop"} to stop.', flush=True)
    save_status()
    child = None
    try:
        with ExitStack() as stack:
            if not args.audio and state.get('audio', {}).get('enabled') is True:
                client.form('/api/audio/mute', muted=1)
                stack.callback(_restore_audio, client, state.get('stream_id'))
            _start_sources(stack, args, run, status)
            # Camera is local-only and never receives either application secret.
            child_env = dict(os.environ)
            child_env.pop('LOOPY_CONTROL_TOKEN', None)
            child_env.pop('OPENAI_API_KEY', None)
            with (run / 'camera.log').open('ab') as log:
                child = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-B', *_camera_args(args, args.camera_observations)],
                                         cwd=ROOT, env=child_env, stdin=subprocess.DEVNULL,
                                         stdout=log, stderr=subprocess.STDOUT,
                                         creationflags=subprocess.CREATE_NO_WINDOW)
            stack.callback(_stop_child, child, status)
            status['camera'] = 'starting'
            save_status()
            deadline = time.monotonic() + 40
            while child.poll() is None and time.monotonic() < deadline and not (base / 'stop').exists():
                if any(args.camera.glob('camera_verification_v1_*.csv')):
                    status['camera'] = 'writing'
                    break
                if any(args.camera_observations.glob('camera_observations_v4_*.csv')):
                    # A disconnected camera already writes heartbeat rows.
                    # Voice and the other three sources can start immediately.
                    status['camera'] = 'waiting_for_frames'
                    break
                time.sleep(.25)
            if (base / 'stop').exists():
                status['phase'] = 'stopped'
                return
            if child.poll() is not None:
                status['camera'] = 'exited'
                print('Camera stream ended. PC/phone/browser collection can continue; see camera.log.', flush=True)
            elif status['camera'] != 'writing':
                print('Waiting for camera frames. Voice and other sources can continue.', flush=True)
            status['phase'] = 'bridge_running'
            save_status()
            if status['camera'] in ('starting', 'waiting_for_frames'):
                finished = Event()

                def watch_first_frame():
                    while not finished.wait(1):
                        if child.poll() is not None:
                            status['camera'] = 'exited'
                        elif any(args.camera.glob('camera_verification_v1_*.csv')):
                            status['camera'] = 'writing'
                        else:
                            continue
                        save_status()
                        return

                watcher = Thread(target=watch_first_frame, daemon=True)
                watcher.start()
                stack.callback(watcher.join)
                stack.callback(finished.set)
            _bridge(client, args)
            status['phase'] = 'stopped' if (base / 'stop').exists() else 'finished'
    except KeyboardInterrupt:
        status['phase'] = 'interrupted'
    except Exception:
        status['phase'] = 'failed'
        raise
    finally:
        if child is not None:
            status['camera_exit_code'] = child.poll()
        status['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save_status()


def main(argv=None):
    parser, args = _args(argv)
    if sys.platform != 'win32':
        parser.error('the PC collector requires Windows')
    try:
        profile = TaskProfile.from_dict(json.loads(args.profile.read_text(encoding='utf-8-sig')))
        if args.start_task and not profile.goal:
            parser.error('--start-task needs a goal in the profile')
        base = local_path(OUTPUT)
        base.mkdir(parents=True, exist_ok=True)
        with _single_instance(base):
            if (base / 'stop').exists():
                parser.error(f'An old stop marker is present at {base / "stop"}. Remove it before starting again.')
            token = os.environ.get('LOOPY_CONTROL_TOKEN')
            if not token:
                if not sys.stdin.isatty():
                    parser.error('use an interactive terminal for hidden token input or set LOOPY_CONTROL_TOKEN privately')
                token = getpass('Loopy control token: ')
            if not token:
                parser.error('a Loopy control token is required')
            os.chdir(ROOT)
            _run(LoopyClient(args.address, token), args, base)
    except (OSError, ValueError, RobotError, RuntimeError) as exc:
        parser.exit(2, f'Loopy system stopped: {exc}\n')


if __name__ == '__main__':
    main()
