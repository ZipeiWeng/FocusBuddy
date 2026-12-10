"""Single-terminal lifecycle checks; no real sampling, sockets or native hooks."""

import csv
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, current_thread
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import urllib.request


PC_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'PC'
LAUNCHER_PATH = PC_DIR / 'start_focusbuddy.py'


class FakeServer:
    def __init__(self, tracking, failure=None):
        self.tracking = tracking
        self.failure = failure
        self.ready = Event()
        self.stop = Event()
        self.closed = False
        self.shutdown_calls = 0
        self.worker = None

    def serve_forever(self, *args, **kwargs):
        self.worker = current_thread()
        self.ready.set()
        if self.failure:
            raise self.failure
        if not self.stop.wait(3):
            raise RuntimeError('Synthetic receiver was not shut down')

    def shutdown(self):
        self.shutdown_calls += 1
        self.stop.set()

    def server_close(self):
        self.closed = True
        self.stop.set()
        self.tracking.close()


class SingleStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('focusbuddy_single_start_test', LAUNCHER_PATH)
        cls.launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.launcher)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_single_start_test_')
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name) / 'activityTimeline'
        self.tracking = SimpleNamespace(close=Mock())
        self.server = FakeServer(self.tracking)
        self.receiver = SimpleNamespace(
            HOST='127.0.0.1', PORT=8766, Handler=object(),
            ReceiverServer=Mock(return_value=self.server),
            prepare_sidebar_support=Mock(), TRACKING=self.tracking,
            DATA_DIR=self.directory, log=Mock(),
        )
        self.pc = SimpleNamespace(main=Mock(), DATA_FOLDER=self.directory, log=Mock())

    def assert_cleaned_up(self):
        self.assertTrue(self.server.closed)
        self.tracking.close.assert_called()
        if self.server.worker is not None:
            self.assertFalse(self.server.worker.is_alive(), 'Receiver thread must finish before return')
        self.assertFalse(self.directory.exists(), 'Lifecycle tests must never write activity data')

    def test_one_call_runs_receiver_with_pc_and_cleans_up_on_normal_return(self):
        seen = {}

        def collect(*, stop_event):
            seen['stop_event'] = stop_event
            self.assertTrue(self.server.ready.wait(1))
            self.assertFalse(stop_event.is_set())

        self.pc.main.side_effect = collect
        result = self.launcher.run_collection(self.pc, self.receiver)
        self.assertEqual(result, 0)
        self.pc.main.assert_called_once()
        self.receiver.ReceiverServer.assert_called_once_with(
            ('127.0.0.1', 8766), self.receiver.Handler)
        self.assertTrue(seen['stop_event'].is_set())
        self.assertGreaterEqual(self.server.shutdown_calls, 1)
        self.assert_cleaned_up()

    def test_occupied_port_does_not_start_pc_or_background_preparation(self):
        self.receiver.ReceiverServer.side_effect = OSError('Synthetic occupied port')
        result = self.launcher.run_collection(self.pc, self.receiver)
        self.assertNotEqual(result, 0)
        self.pc.main.assert_not_called()
        self.receiver.prepare_sidebar_support.assert_not_called()
        self.assertIsNone(self.server.worker)
        self.assertFalse(self.directory.exists())

    def test_ctrl_c_stops_both_components_and_native_tracking(self):
        def collect(*, stop_event):
            self.assertTrue(self.server.ready.wait(1))
            raise KeyboardInterrupt

        self.pc.main.side_effect = collect
        self.assertEqual(self.launcher.run_collection(self.pc, self.receiver), 0)
        self.assert_cleaned_up()

    def test_pc_failure_is_visible_and_still_closes_receiver(self):
        def collect(*, stop_event):
            self.assertTrue(self.server.ready.wait(1))
            raise RuntimeError('Synthetic PC failure')

        self.pc.main.side_effect = collect
        try:
            result = self.launcher.run_collection(self.pc, self.receiver)
        except RuntimeError as error:
            self.assertIn('Synthetic PC failure', str(error))
        else:
            self.assertNotEqual(result, 0, 'PC failure cannot be reported as successful collection')
        self.assert_cleaned_up()

    def test_receiver_failure_wakes_pc_and_reports_failure(self):
        self.server.failure = RuntimeError('Synthetic receiver failure')
        observed = {}

        def collect(*, stop_event):
            observed['stopped'] = stop_event.wait(1)

        self.pc.main.side_effect = collect
        result = self.launcher.run_collection(self.pc, self.receiver)
        self.assertNotEqual(result, 0)
        if self.pc.main.called:
            self.assertTrue(observed['stopped'], 'Receiver failure must promptly wake the PC collector')
        self.assert_cleaned_up()

    def test_default_entry_runs_both_with_the_existing_pc_module(self):
        with patch.object(sys, 'argv', ['focusbuddy_pc_logger.py']), \
                patch.object(sys, 'path', list(sys.path)), \
                patch.object(self.launcher.importlib, 'import_module', return_value=self.receiver) as load, \
                patch.object(self.launcher, 'run_collection', return_value=0) as run:
            self.assertEqual(self.launcher.main(pc_logger=self.pc), 0)
        load.assert_called_once_with('receiver')
        run.assert_called_once_with(self.pc, self.receiver)
        self.pc.main.assert_not_called()

    def test_explicit_pc_only_diagnostics_does_not_import_or_start_receiver(self):
        with patch.object(sys, 'argv', ['focusbuddy_pc_logger.py', '--pc-only']), \
                patch.object(self.launcher.importlib, 'import_module') as load, \
                patch.object(self.launcher, 'run_collection') as run:
            self.assertEqual(self.launcher.main(pc_logger=self.pc), 0)
        self.pc.main.assert_called_once_with()
        load.assert_not_called()
        run.assert_not_called()

    def load_windows_logger(self):
        if sys.platform != 'win32' or importlib.util.find_spec('psutil') is None:
            self.skipTest('The existing Windows sampler requires psutil')
        spec = importlib.util.spec_from_file_location('focusbuddy_start_logger_test', PC_DIR / 'focusbuddy_pc_logger.py')
        module = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', [str(PC_DIR), str(PC_DIR / 'browser'), *sys.path]):
            spec.loader.exec_module(module)
        return module

    def test_single_entry_receives_browser_and_pc_into_one_real_temporary_csv(self):
        logger = self.load_windows_logger()
        with patch.object(sys, 'path', [str(PC_DIR / 'browser'), str(PC_DIR), *sys.path]):
            receiver = importlib.import_module('receiver')
        original_server = receiver.ReceiverServer
        servers = []
        tracking = SimpleNamespace(close=Mock(), sweep=Mock())
        tracking.append_page_event = lambda row, append: (*append(row), None)

        def bind(address, handler):
            server = original_server(address, handler)
            servers.append(server)
            return server

        def collect(*, stop_event):
            self.assertFalse(stop_event.is_set())
            logger.save_row(datetime(2026, 11, 9, 10, 0, 3, tzinfo=timezone.utc),
                            'code.exe', 0, 'Synthetic project - editor', 'collected')
            payload = {'source': 'browser_extension', 'browser': 'chrome', 'event_type': 'manual',
                       'event_at_utc': '2026-11-09T10:00:01.000Z', 'domain': 'example.com',
                       'path': '/lesson', 'url': 'https://example.com/lesson',
                       'page_title': 'Synthetic lesson', 'content_allowed': False}
            request = urllib.request.Request(
                f'http://127.0.0.1:{servers[0].server_port}/event',
                data=json.dumps(payload).encode(),
                headers={'Content-Type': 'application/json', 'X-FocusBuddy-Source': 'browser-extension-v1'})
            with urllib.request.urlopen(request, timeout=2) as response:
                self.assertEqual(json.load(response), {'ok': True, 'saved': True})

        pc = SimpleNamespace(main=collect, DATA_FOLDER=self.directory, log=Mock())
        with patch.object(logger, 'DATA_FOLDER', self.directory), \
                patch.object(receiver, 'STORE', receiver.UnifiedActivityStore(self.directory)), \
                patch.object(receiver, 'TRACKING', tracking), \
                patch.object(receiver, 'PORT', 0), \
                patch.object(receiver, 'ReceiverServer', side_effect=bind), \
                patch.object(receiver, 'prepare_sidebar_support'), \
                patch.object(receiver, 'log'):
            self.assertEqual(self.launcher.run_collection(pc, receiver), 0)

        paths = list(self.directory.glob('*.csv'))
        self.assertEqual(len(paths), 1)
        self.assertEqual(paths[0].name, 'activity_timeline_2026-11-09.csv')
        with paths[0].open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row['source'] for row in rows], ['browser', 'pc'])
        self.assertEqual([row['event_type'] for row in rows], ['manual', 'pc_sample'])
        self.assertEqual([row['app_process'] for row in rows], ['chrome.exe', 'code.exe'])
        self.assertEqual([row['activity_title'] for row in rows],
                         ['Synthetic lesson', 'Synthetic project - editor'])
        tracking.close.assert_called()
        self.assertEqual(servers[0].socket.fileno(), -1)

    def test_pc_sampler_stop_event_uses_interruptible_wait(self):
        logger = self.load_windows_logger()
        stop = Event()
        with patch.object(logger, 'sample_foreground', return_value=('code.exe', 'Synthetic file', 'collected')) as sample, \
                patch.object(logger, 'idle_seconds', return_value=0), \
                patch.object(logger, 'save_row', side_effect=lambda *args: stop.set()) as save, \
                patch.object(logger.time, 'sleep', side_effect=AssertionError('Use stop_event.wait in combined mode')), \
                patch.object(logger, 'log'), \
                patch.object(stop, 'wait', wraps=stop.wait) as wait:
            logger.main(stop_event=stop)
        sample.assert_called_once_with()
        save.assert_called_once()
        wait.assert_called_once_with(logger.SAMPLE_INTERVAL_SECONDS)
        self.assertFalse(self.directory.exists())


if __name__ == '__main__':
    unittest.main()
