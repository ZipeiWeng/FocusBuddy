from argparse import Namespace
from contextlib import redirect_stderr
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from data_fusion.loopy_robot import RobotError
from scripts import start_loopy_system as launcher


class StartLoopySystemTest(TestCase):
    def test_local_only_chat_does_not_request_cloud_access(self):
        _, args = launcher._args(['--address', '192.168.1.10', '--profile', 'task.json',
                                  '--voice-input', '--audio', '--pc-wake', '--allow-focus-chat',
                                  '--local-chat-model', 'model.gguf'])
        self.assertFalse(args.allow_cloud_chat)
        self.assertTrue(args.allow_focus_chat)
        self.assertIsNone(args.chat_max_usd)
        self.assertEqual(args.language, 'en-US')

    def test_continuous_mode_keeps_both_camera_and_bridge_running(self):
        base = ['--address', '192.168.1.10', '--profile', 'task.json']
        for flags, expected, camera_limit in (([], 3600, '3675'), (['--duration-seconds', '0'], 0, '0')):
            with self.subTest(flags=flags):
                _, args = launcher._args(base + flags)
                self.assertEqual(args.duration_seconds, expected)
                options = launcher._camera_args(args, Path('trial/camera'))
                self.assertEqual(options[options.index('--max-seconds') + 1], camera_limit)
        for value in ('-1', '14401'):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                launcher._args(base + ['--duration-seconds', value])

    def test_voice_wave_does_not_enable_automatic_motion(self):
        _, args = launcher._args(['--address', '192.168.1.10', '--profile', 'task.json',
                                  '--voice-input', '--voice-wave'])
        self.assertTrue(args.voice_wave)
        self.assertFalse(args.clear_arm)

    def test_fast_english_requires_the_existing_accelerator(self):
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as result:
            launcher._args(['--address', '192.168.1.10', '--profile', 'task.json', '--fast-english'])
        self.assertEqual(result.exception.code, 2)
        self.assertIn('--fast-english requires --qwen-graph-packages', errors.getvalue())

    def test_original_chinese_can_be_selected_with_fast_english(self):
        _, args = launcher._args(['--address', '192.168.1.10', '--profile', 'task.json',
                                  '--audio', '--voice-input', '--fast-english', '--original-chinese',
                                  '--speech-cuda-packages', '.', '--qwen-graph-packages', '.'])
        self.assertTrue(args.original_chinese)
        self.assertTrue(args.fast_english)

    def test_speaker_opt_in_requires_device_reply_microphone_consent(self):
        errors = StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit) as result:
            launcher._args(['--address', '192.168.1.10', '--profile', 'task.json', '--audio'])
        self.assertEqual(result.exception.code, 2)
        self.assertIn('--audio requires --voice-input', errors.getvalue())

    def test_camera_arguments_keep_collection_local_and_headless(self):
        options = launcher._camera_args(Namespace(camera_url=None, duration_seconds=180), Path('trial/camera'))
        self.assertEqual(options[options.index('--ai-verification') + 1], 'local')
        self.assertEqual(options[options.index('--output-dir') + 1], str(Path('trial/camera')))
        self.assertEqual(options[options.index('--verification-dir') + 1], str(Path('trial/camera/verification')))
        self.assertIn('--no-preview', options)
        self.assertNotIn('--record-test-video', options)
        self.assertNotIn('--record-source-video', options)
        self.assertNotIn('--allow-cloud-vision', options)

    def test_boot_requires_guarded_bilingual_board_before_starting_sensors(self):
        class Client:
            def state(self):
                return {'voice_pack': 'cosyvoice-native', 'voice_languages': ['en-GB', 'zh-CN']}

        with patch.object(launcher, '_start_sources') as sources, self.assertRaises(RobotError):
            launcher._run(Client(), Namespace(), Path('unused'))
        sources.assert_not_called()

    def test_camera_heartbeat_starts_bridge_before_any_frame_and_recovery_updates_status(self):
        args = Namespace(audio=True, camera_url=None, duration_seconds=0, focus_demo=False)
        client = Mock()
        client.state.return_value = {'voice_pack': 'c-bright', 'voice_languages': ['en-GB', 'zh-CN'],
                                     'auto_motion_guarded': True}
        child = Mock()
        child.poll.return_value = None
        recovered = Event()

        def start_camera(*args_, **kwargs):
            args.camera_observations.mkdir()
            (args.camera_observations / 'camera_observations_v4_2026-12-10.csv').touch()
            return child

        def bridge(client, args):
            path = args.camera_observations.parent / 'status.json'
            initial = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(initial['phase'], 'bridge_running')
            self.assertEqual(initial['camera'], 'waiting_for_frames')
            args.camera.mkdir()
            (args.camera / 'camera_verification_v1_2026-12-10.csv').touch()
            self.assertTrue(recovered.wait(timeout=3))

        original_write = Path.write_text

        def watch_status(path, data, **kwargs):
            result = original_write(path, data, **kwargs)
            if json.loads(data).get('camera') == 'writing':
                recovered.set()
            return result

        with TemporaryDirectory() as folder, patch.object(launcher, '_start_sources'), \
                patch.object(launcher.subprocess, 'Popen', start_camera), patch.object(launcher, '_bridge', bridge), \
                patch.object(Path, 'write_text', watch_status), patch.object(launcher.time, 'sleep') as sleep:
            launcher._run(client, args, Path(folder))
            sleep.assert_not_called()

    def test_silent_collection_removes_child_secrets_and_restores_speaker(self):
        calls = []

        class Client:
            enabled = True

            def state(self):
                return {'stream_id': 'device-kept', 'audio': {'enabled': self.enabled},
                        'voice_pack': 'cosyvoice-native', 'voice_languages': ['en-GB', 'zh-CN'],
                        'auto_motion_guarded': True}

            def form(self, path, *, muted):
                calls.append((path, muted))
                self.enabled = not muted

            def event(self, event, *, value):
                calls.append((event, value))

        class CameraProcess:
            exit_code = None

            def __init__(self, command, **kwargs):
                self_test.assertNotIn('LOOPY_CONTROL_TOKEN', kwargs['env'])
                self_test.assertNotIn('OPENAI_API_KEY', kwargs['env'])
                ready = args.camera / 'camera_verification_v1_2026-12-10.csv'
                ready.parent.mkdir(parents=True)
                ready.touch()
                calls.append('camera-started')

            def poll(self):
                return self.exit_code

            def terminate(self):
                self.exit_code = 0
                calls.append('camera-stopped')

            def wait(self, timeout):
                return self.exit_code

        self_test = self
        args = Namespace(audio=False, camera_url=None, duration_seconds=180, focus_demo=False)
        with TemporaryDirectory() as folder, patch.object(launcher, '_start_sources'), \
                patch.object(launcher.subprocess, 'Popen', CameraProcess), \
                patch.object(launcher, '_bridge', side_effect=lambda *_: calls.append('bridge')), \
                patch.dict(launcher.os.environ, {'LOOPY_CONTROL_TOKEN': 'fake-token', 'OPENAI_API_KEY': 'fake-key'}):
            base = Path(folder)
            launcher._run(Client(), args, base)
            receipt = json.loads(next(base.glob('collection_*/status.json')).read_text(encoding='utf-8'))
        self.assertEqual(calls, [('/api/audio/mute', 1), 'camera-started', 'bridge', 'camera-stopped',
                                 ('presence', 'unknown'), ('/api/audio/mute', 0)])
        self.assertEqual(receipt['phase'], 'finished')
        self.assertEqual(receipt['camera'], 'writing')
        self.assertEqual(receipt['camera_exit_code'], 0)
        self.assertTrue(receipt['camera_stopped_by_launcher'])
