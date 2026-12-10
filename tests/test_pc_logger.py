"""Verify PC logging independently of browser data, using temporary files only."""

import csv
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from threading import Event
from types import ModuleType
import unittest
from unittest.mock import Mock, call, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOGGER_PATH = PROJECT_ROOT / 'data_collection' / 'PC' / 'focusbuddy_pc_logger.py'


@unittest.skipUnless(sys.platform == 'win32', 'The PC collector uses Windows APIs')
class PCLoggerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec('psutil') is None:
            raise unittest.SkipTest('Install the existing PC collector dependency: psutil')
        spec = importlib.util.spec_from_file_location('focusbuddy_pc_logger_test', LOGGER_PATH)
        cls.logger = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', [str(LOGGER_PATH.parent), *sys.path]):
            spec.loader.exec_module(cls.logger)
        cls.storage = sys.modules[cls.logger.append_pc_row.__module__]
        cls.unified = sys.modules[cls.logger.UnifiedActivityStore.__module__]

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_pc_test_')
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'data' / 'PC' / 'activityTimeline'
        self.config_path = Path(self.temporary.name) / 'pc_logger_config.json'

    def config(self, *, enabled=True, default=False, processes=None):
        settings = {'window_title': {'enabled':enabled, 'default':default,
                                    'processes':processes if processes is not None else {'code.exe':True}},
                    'timeline': {'enabled':True, 'interval_seconds':30}}
        self.config_path.write_text(json.dumps(settings), encoding='utf-8')
        return self.logger.PCLoggerConfig(self.config_path, on_warning=lambda _:None)

    @staticmethod
    def read_rows(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.reader(stream))

    @staticmethod
    def read_records(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def save_legacy(self, timestamp, app, idle, title='', status='disabled'):
        row = dict(zip(self.storage.PC_FIELDS, [timestamp.isoformat(timespec='seconds'),
                   int(timestamp.timestamp() * 1000), 'pc', app, '' if idle is None else idle,
                   title if status == 'collected' else '', status]))
        return self.storage.append_pc_row(self.output, timestamp.strftime('%Y-%m-%d'), row)

    def test_default_destination_is_shared_with_browser_collector(self):
        self.assertEqual(
            self.logger.DATA_FOLDER,
            PROJECT_ROOT / 'data' / 'PC' / 'activityTimeline',
        )
        self.assertEqual(self.logger.DATA_FOLDER, self.unified.DEFAULT_DIR)

    def test_same_day_appends_with_one_header_and_preserves_fields(self):
        stamp = datetime(2026, 11, 8, 10, 20, 30, tzinfo=timezone.utc)
        with patch.object(self.logger, 'DATA_FOLDER', self.output):
            first_path = self.logger.save_row(stamp, 'code.exe', 1.2)
            second_path = self.logger.save_row(stamp + timedelta(seconds=2), 'browser.exe', None)

        self.assertEqual(first_path, second_path)
        self.assertEqual(first_path.name, 'activity_timeline_2026-11-08.csv')
        rows = self.read_rows(first_path)
        self.assertEqual(rows[0], self.unified.FIELDS)
        records = self.read_records(first_path)
        self.assertEqual([row['app_process'] for row in records], ['code.exe', 'browser.exe'])
        self.assertEqual([row['idle_seconds'] for row in records], ['1.2', ''])
        self.assertEqual([row['event_type'] for row in records], ['pc_sample', 'pc_sample'])
        self.assertEqual([row['source'] for row in records], ['pc', 'pc'])
        self.assertTrue(all(not row['activity_title'] for row in records))
        self.assertTrue(all('title_status' not in row for row in records))
        self.assertEqual(datetime.fromisoformat(records[0]['timestamp_utc']), stamp)
        self.assertEqual(list(self.output.glob('*.csv')), [first_path])

    def test_local_midnight_uses_the_shared_utc_day(self):
        local_zone = timezone(timedelta(hours=5, minutes=30))
        before_midnight = datetime(2026, 11, 8, 23, 59, 59, tzinfo=local_zone)
        after_midnight = before_midnight + timedelta(seconds=2)
        # Local midnight must not split the UTC day shared with browser events.
        self.assertEqual(after_midnight.astimezone(timezone.utc).date(), before_midnight.date())
        with patch.object(self.logger, 'DATA_FOLDER', self.output):
            old_path = self.logger.save_row(before_midnight, 'first.exe', 0)
            new_path = self.logger.save_row(after_midnight, 'second.exe', 0.5)

        self.assertEqual(old_path, new_path)
        self.assertEqual(old_path.name, 'activity_timeline_2026-11-08.csv')
        self.assertEqual(datetime.fromisoformat(self.read_records(new_path)[1]['timestamp_utc']),
                         after_midnight.astimezone(timezone.utc))
        self.assertEqual(len(list(self.output.glob('*.csv'))), 1)

    def test_unchanged_activity_keeps_every_two_second_sample(self):
        stamp = datetime(2026, 11, 9, 10, tzinfo=timezone.utc)
        with patch.object(self.logger, 'DATA_FOLDER', self.output):
            for offset in (0, 2, 4):
                path = self.logger.save_row(stamp + timedelta(seconds=offset), 'code.exe', 0,
                                            'Same project - editor', 'collected')
        records = self.read_records(path)
        self.assertEqual(len(records), 3)
        self.assertTrue(all(row['activity_title'] == 'Same project - editor' for row in records))
        self.assertEqual([datetime.fromisoformat(row['timestamp_utc']) for row in records],
                         [stamp + timedelta(seconds=offset) for offset in (0, 2, 4)])
        self.assertEqual(list(records[0]), ['timestamp_utc', 'source', 'app_process', 'activity_title',
                                           'domain', 'activity_surface', 'idle_seconds', 'event_type'])

    def test_utc_midnight_rotates_without_changing_previous_file(self):
        before = datetime(2026, 11, 8, 23, 59, 59, tzinfo=timezone.utc)
        with patch.object(self.logger, 'DATA_FOLDER', self.output):
            old_path = self.logger.save_row(before, 'first.exe', 0)
            original = old_path.read_bytes()
            new_path = self.logger.save_row(before + timedelta(seconds=2), 'second.exe', 0.5)
        self.assertEqual(old_path.name, 'activity_timeline_2026-11-08.csv')
        self.assertEqual(new_path.name, 'activity_timeline_2026-11-09.csv')
        self.assertEqual(old_path.read_bytes(), original)

    def test_windows_sampling_apis_return_supported_values(self):
        app = self.logger.foreground_app_name()
        idle = self.logger.idle_seconds()
        self.assertIsInstance(app, str)
        self.assertTrue(app)
        if idle is not None:
            self.assertIsInstance(idle, (int, float))
            self.assertGreaterEqual(idle, 0)

    def test_disabled_browser_chat_and_unknown_processes_never_read_window_title(self):
        config = self.config(processes={'code.exe':True,'firefox.exe':False,'wechat.exe':False})
        for app in ('firefox.exe', 'wechat.exe', 'unknown-app.exe'):
            with self.subTest(app=app), patch.object(self.logger.user32, 'GetForegroundWindow', return_value=100), patch.object(self.logger, '_window_pid', return_value=42), patch.object(self.logger, '_process_name', return_value=app), patch.object(self.logger.user32, 'GetWindowTextW') as title_api:
                self.assertEqual(self.logger.sample_foreground(config), (app, '', 'disabled'))
                title_api.assert_not_called()
        config = self.config(enabled=False)
        with patch.object(self.logger.user32, 'GetForegroundWindow', return_value=100), patch.object(self.logger, '_window_pid', return_value=42), patch.object(self.logger, '_process_name', return_value='code.exe'), patch.object(self.logger.user32, 'GetWindowTextW') as title_api:
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','','disabled'))
            title_api.assert_not_called()

    def test_enabled_process_title_uses_verified_same_window_and_pid(self):
        config = self.config()
        def read_title(hwnd, buffer, length):
            self.assertEqual(hwnd, 100)
            buffer.value = '工程笔记 - Visual Studio Code'
            return len(buffer.value)
        with patch.object(self.logger.user32, 'GetForegroundWindow', return_value=100), patch.object(self.logger, '_window_pid', return_value=42), patch.object(self.logger, '_process_name', return_value='code.exe'), patch.object(self.logger.user32, 'GetWindowTextW', side_effect=read_title) as title_api:
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','工程笔记 - Visual Studio Code','collected'))
            title_api.assert_called_once()

    def test_foreground_races_discard_title_and_pre_read_race_does_not_call_api(self):
        config = self.config()
        with patch.object(self.logger.user32, 'GetForegroundWindow', side_effect=[100,200]), patch.object(self.logger, '_window_pid', return_value=42), patch.object(self.logger, '_process_name', return_value='code.exe'), patch.object(self.logger.user32, 'GetWindowTextW') as title_api:
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','','foreground_changed'))
            title_api.assert_not_called()
        def read_title(hwnd, buffer, length):
            buffer.value = 'do not attribute after focus changes'
            return len(buffer.value)
        with patch.object(self.logger.user32, 'GetForegroundWindow', side_effect=[100,100,200]), patch.object(self.logger, '_window_pid', return_value=42), patch.object(self.logger, '_process_name', return_value='code.exe'), patch.object(self.logger.user32, 'GetWindowTextW', side_effect=read_title):
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','','foreground_changed'))
        with patch.object(self.logger.user32, 'GetForegroundWindow', return_value=100), patch.object(self.logger, '_window_pid', side_effect=[42,42,99]), patch.object(self.logger, '_process_name', return_value='code.exe'), patch.object(self.logger.user32, 'GetWindowTextW', side_effect=read_title):
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','','foreground_changed'))

    def test_config_hot_reload_corruption_and_recovery_fail_closed(self):
        warnings = []
        config = self.config()
        config.on_warning = warnings.append
        self.assertTrue(config.title_allowed('CODE.EXE'))
        self.config_path.write_text('{broken', encoding='utf-8')
        self.assertFalse(config.title_allowed('code.exe'))
        self.assertFalse(config.timeline_settings()['enabled'])
        self.assertFalse(config.title_allowed('code.exe'))
        self.assertEqual(len(warnings), 1)
        self.assertNotIn('{broken', warnings[0])
        self.config(enabled=True, processes={'code.exe':False,'winword.exe':True})
        self.assertFalse(config.title_allowed('code.exe'))
        self.assertTrue(config.title_allowed('WINWORD.EXE'))
        self.assertIsNone(config.reason)
        snapshot = config.current()
        snapshot['window_title']['processes']['code.exe'] = True
        self.assertFalse(config.title_allowed('code.exe'))
        self.config_path.unlink()
        self.assertFalse(config.title_allowed('winword.exe'))

    def test_oversized_json_interval_fails_closed_and_recovers_on_reload(self):
        config = self.config()
        self.assertTrue(config.title_allowed('code.exe'))
        settings = config.current()
        settings['timeline']['interval_seconds'] = 10 ** 400
        self.config_path.write_text(json.dumps(settings), encoding='utf-8')

        self.assertFalse(config.title_allowed('code.exe'))
        self.assertEqual(config.timeline_settings(), {'enabled':False, 'interval_seconds':30})
        self.assertEqual(config.reason, 'invalid configuration structure or values')

        settings['timeline']['interval_seconds'] = 60
        self.config_path.write_text(json.dumps(settings), encoding='utf-8')
        self.assertTrue(config.title_allowed('code.exe'))
        self.assertEqual(config.timeline_settings(), {'enabled':True, 'interval_seconds':60})
        self.assertIsNone(config.reason)

    def test_main_writes_each_sample_directly_without_a_timeline_refresher(self):
        stamps = [datetime(2026, 11, 9, 10, tzinfo=timezone.utc) + timedelta(seconds=2 * index)
                  for index in range(3)]
        samples = [('code.exe', 'Project plan', 'collected'),
                   ('firefox.exe', '', 'disabled'),
                   ('winword.exe', 'Draft report', 'collected')]
        config = Mock()
        config.timeline_settings.side_effect = AssertionError('The old derived refresher must not run')
        clock = Mock()
        clock.sleep.side_effect = [None, None, KeyboardInterrupt()]
        dates = Mock()
        dates.now.return_value.astimezone.side_effect = stamps
        forbidden_module = ModuleType('build_activity_timeline')
        forbidden_module.TimelineRefresher = Mock(side_effect=AssertionError('No background rebuilder'))
        with patch.object(self.logger, 'CONFIG', config), patch.object(self.logger, 'datetime', dates), patch.object(self.logger, 'time', clock), patch.object(self.logger, 'sample_foreground', side_effect=samples), patch.object(self.logger, 'idle_seconds', return_value=0), patch.object(self.logger, 'save_row') as save, patch.object(self.logger, 'log') as log, patch.dict(sys.modules, {'build_activity_timeline':forbidden_module}):
            self.logger.main()
        self.assertEqual(save.call_args_list,
                         [call(stamp, app, 0, title, status)
                          for stamp, (app, title, status) in zip(stamps, samples)])
        self.assertEqual(clock.sleep.call_args_list, [call(2.0)] * 3)
        config.timeline_settings.assert_not_called()
        forbidden_module.TimelineRefresher.assert_not_called()
        self.assertTrue(any('Stopped. Data is saved in:' in item.args[0] for item in log.call_args_list))
        self.assertFalse(self.output.exists())

    def test_main_storage_failure_reports_and_continues_to_next_sample(self):
        stamp = datetime(2026, 11, 9, 10, tzinfo=timezone.utc)
        clock = Mock()
        clock.sleep.side_effect = [None, None, KeyboardInterrupt()]
        dates = Mock()
        dates.now.return_value.astimezone.return_value = stamp
        with patch.object(self.logger, 'datetime', dates), patch.object(self.logger, 'time', clock), patch.object(self.logger, 'sample_foreground', return_value=('code.exe', 'Saved title', 'collected')), patch.object(self.logger, 'idle_seconds', return_value=0), patch.object(self.logger, 'save_row', side_effect=[OSError('synthetic locked file'), ValueError('synthetic schema'), self.output]) as save, patch.object(self.logger, 'log') as log:
            self.logger.main()
        self.assertEqual(save.call_count, 3)
        self.assertEqual(sum('[storage]' in item.args[0] for item in log.call_args_list), 2)
        self.assertFalse(self.output.exists())

    def test_hot_disable_during_title_read_discards_observed_title(self):
        config = self.config()
        def read_title(hwnd, buffer, length):
            buffer.value = 'must not survive a hot disable'
            self.config(enabled=False)
            return len(buffer.value)
        with patch.object(self.logger.user32,'GetForegroundWindow',return_value=100), patch.object(self.logger,'_window_pid',return_value=42), patch.object(self.logger,'_process_name',return_value='code.exe'), patch.object(self.logger.user32,'GetWindowTextW',side_effect=read_title):
            self.assertEqual(self.logger.sample_foreground(config), ('code.exe','','disabled'))

    def test_concurrent_config_reload_never_exposes_previous_allowed_state(self):
        config = self.config()
        self.assertTrue(config.title_allowed('code.exe'))
        self.config_path.write_text(json.dumps({'window_title':{'enabled':'invalid','default':False,'processes':{'code.exe':True}}}),encoding='utf-8')
        entered, release, second_started = Event(), Event(), Event()
        original_validate = config._validate
        def delayed_validate(value):
            entered.set()
            if not release.wait(timeout=3):
                raise RuntimeError('test barrier timed out')
            return original_validate(value)
        def second_read():
            second_started.set()
            return config.title_allowed('code.exe')
        with patch.object(config,'_validate',side_effect=delayed_validate), ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(config.title_allowed,'code.exe')
            self.assertTrue(entered.wait(timeout=2))
            second = pool.submit(second_read)
            try:
                self.assertTrue(second_started.wait(timeout=2))
                time.sleep(0.02)
                self.assertFalse(second.done())
            finally:
                release.set()
            self.assertFalse(first.result(timeout=3))
            self.assertFalse(second.result(timeout=3))

    def test_invalid_switch_types_duplicate_keys_and_timeline_are_disabled(self):
        invalid_values = [
            {'window_title':{'enabled':'true','default':False,'processes':{}}},
            {'window_title':{'enabled':True,'default':False,'processes':{'code.exe':'true'}}},
            {'window_title':{'enabled':True,'default':False,'processes':{'../code.exe':True}}},
            {'window_title':{'enabled':True,'default':False,'processes':{'Code.exe':True,'code.exe':False}}},
            {'window_title':{'enabled':True,'default':False,'processes':{'code.exe':True}},
             'timeline':{'enabled':True,'interval_seconds':False}},
        ]
        for settings in invalid_values:
            with self.subTest(settings=settings):
                self.config_path.write_text(json.dumps(settings), encoding='utf-8')
                config = self.logger.PCLoggerConfig(self.config_path, on_warning=lambda _:None)
                self.assertFalse(config.title_allowed('code.exe'))
        self.config_path.write_text('{"window_title":{"enabled":false,"enabled":true,"default":false,"processes":{"code.exe":true}}}', encoding='utf-8')
        self.assertFalse(self.logger.PCLoggerConfig(self.config_path, on_warning=lambda _:None).title_allowed('code.exe'))

    def test_title_csv_is_unicode_bounded_control_and_formula_safe(self):
        stamp = datetime(2026, 11, 8, tzinfo=timezone.utc)
        with patch.object(self.logger, 'DATA_FOLDER', self.output):
            path = self.logger.save_row(stamp, 'code.exe', 0, '  =SUM(1,2)\r\n\t中文😀\x00' + 'x'*600, 'collected')
            self.logger.save_row(stamp+timedelta(seconds=2), 'firefox.exe', 0, 'must never survive disabled', 'disabled')
        rows = self.read_records(path)
        self.assertTrue(rows[0]['activity_title'].startswith("'=SUM(1,2)"))
        self.assertIn('中文😀', rows[0]['activity_title'])
        self.assertLessEqual(len(rows[0]['activity_title']), self.logger.MAX_TITLE_CHARACTERS)
        self.assertFalse(any(character in rows[0]['activity_title'] for character in '\r\n\t\x00'))
        self.assertEqual(rows[1]['activity_title'], '')
        self.assertNotIn('must never survive disabled', str(rows))

    def test_legacy_upgrade_backs_up_exact_bytes_and_preserves_every_old_value(self):
        self.output.mkdir(parents=True)
        path = self.output / 'pc_activity_2026-11-08.csv'
        old_rows = [self.storage.LEGACY_FIELDS,
                    ['2026-11-08T10:00:00+00:00','1794132000000','pc','旧程序.exe',''],
                    ['2026-11-08T10:00:02+00:00','1794132002000','pc','code.exe','0.0']]
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            csv.writer(stream).writerows(old_rows)
        before = path.read_bytes()
        self.save_legacy(datetime(2026,11,8,11,tzinfo=timezone.utc),'code.exe',0,'New title','collected')
        backups = list((self.output / 'backups').rglob('original.csv'))
        self.assertEqual(len(backups), 1)
        self.assertEqual(backups[0].read_bytes(), before)
        manifest = json.loads(backups[0].with_name('manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['original_file'],path.name)
        self.assertEqual(manifest['original_sha256'],hashlib.sha256(before).hexdigest())
        self.assertEqual(len(backups[0].parent.name),17)
        upgraded = self.read_rows(path)
        self.assertEqual(upgraded[0], self.logger.PC_FIELDS)
        self.assertEqual([row[:5] for row in upgraded[1:3]], old_rows[1:])
        self.assertEqual([row[5:] for row in upgraded[1:3]], [['','legacy'],['','legacy']])
        self.assertEqual(upgraded[-1][-2:], ['New title','collected'])

    def test_unknown_or_malformed_schema_refuses_append_without_modification(self):
        self.output.mkdir(parents=True)
        path = self.output / 'pc_activity_2026-11-08.csv'
        for invalid in (b'unknown,header\r\nvalue,value\r\n',
                        (','.join(self.storage.LEGACY_FIELDS)+'\nonly,two\n').encode(),
                        (','.join(self.storage.LEGACY_FIELDS)+'\n'+','.join(self.storage.LEGACY_FIELDS)+'\n').encode()):
            with self.subTest(invalid=invalid):
                path.write_bytes(invalid)
                with self.assertRaises(self.logger.PCSchemaError):
                    self.save_legacy(datetime(2026,11,8,tzinfo=timezone.utc),'code.exe',0)
                self.assertEqual(path.read_bytes(), invalid)
                self.assertFalse((self.output / 'backups').exists())

    def test_failed_atomic_upgrade_keeps_original_and_verified_backup(self):
        self.output.mkdir(parents=True)
        path = self.output / 'pc_activity_2026-11-08.csv'
        with path.open('w',encoding='utf-8',newline='') as stream:
            csv.writer(stream).writerows([self.storage.LEGACY_FIELDS,
                ['2026-11-08T10:00:00+00:00','1794132000000','pc','code.exe','0']])
        before = path.read_bytes()
        with patch.object(self.storage.os,'replace',side_effect=OSError('synthetic replace failure')):
            with self.assertRaises(OSError):
                self.save_legacy(datetime(2026,11,8,tzinfo=timezone.utc),'code.exe',0)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual([backup.read_bytes() for backup in (self.output/'backups').rglob('*.csv')], [before])
        self.assertEqual(list(self.output.glob('.pc_upgrade_*.csv')), [])

    def test_concurrent_pc_writers_keep_one_header_and_all_samples(self):
        stamp = datetime(2026,11,8,tzinfo=timezone.utc)
        def write(number):
            return self.logger.save_row(stamp+timedelta(seconds=number), 'code.exe', number, f'File {number}', 'collected')
        with patch.object(self.logger, 'DATA_FOLDER', self.output), ThreadPoolExecutor(max_workers=6) as pool:
            paths = list(pool.map(write,range(36)))
        self.assertEqual(len(set(paths)),1)
        rows = self.read_rows(paths[0])
        self.assertEqual(rows.count(self.unified.FIELDS),1)
        self.assertEqual(len(rows),37)
        self.assertEqual({row['activity_title'] for row in self.read_records(paths[0])}, {f'File {number}' for number in range(36)})

    def test_independent_processes_upgrade_once_and_append_without_lost_samples(self):
        self.output.mkdir(parents=True)
        path = self.output / 'pc_activity_2026-11-08.csv'
        with path.open('w',encoding='utf-8',newline='') as stream:
            csv.writer(stream).writerows([self.storage.LEGACY_FIELDS,
                ['2026-11-08T10:00:00+00:00','1794132000000','pc','old.exe','0']])
        original = path.read_bytes()
        helper = r'''
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys, time
sys.path.insert(0, sys.argv[1])
from pc_storage import append_pc_row
output, worker = Path(sys.argv[2]), int(sys.argv[3])
(output / ('ready-' + str(worker))).write_text('ready')
deadline = time.monotonic() + 15
while not (output / 'start').exists():
    if time.monotonic() > deadline: raise RuntimeError('process barrier timed out')
    time.sleep(0.01)
for number in range(10):
    stamp = datetime(2026,11,8,12,tzinfo=timezone.utc) + timedelta(seconds=worker*100+number)
    row = {'timestamp_local':stamp.isoformat(), 'timestamp_unix_ms':int(stamp.timestamp()*1000),
           'source':'pc','app_process':'code.exe','idle_seconds':0,
           'window_title':f'worker-{worker}-{number}', 'title_status':'collected'}
    append_pc_row(output, '2026-11-08', row)
'''
        workers = []
        try:
            for number in range(3):
                workers.append(subprocess.Popen([sys.executable,'-B','-c',helper,str(LOGGER_PATH.parent),str(self.output),str(number)],
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',errors='replace',
                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0)))
            deadline = time.monotonic() + 15
            while len(list(self.output.glob('ready-*'))) < 3:
                if time.monotonic() > deadline or any(worker.poll() is not None for worker in workers):
                    self.fail('PC writer processes failed before barrier')
                time.sleep(0.01)
            (self.output/'start').write_text('start')
            for worker in workers:
                stdout, stderr = worker.communicate(timeout=20)
                self.assertEqual(worker.returncode,0,stdout+stderr)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                worker.communicate(timeout=5)
        rows = self.read_rows(path)
        self.assertEqual(rows.count(self.logger.PC_FIELDS),1)
        self.assertEqual(len(rows),32)
        self.assertEqual(rows[1][-2:],['','legacy'])
        self.assertEqual({row[-2] for row in rows[2:]}, {f'worker-{worker}-{number}' for worker in range(3) for number in range(10)})
        backups = list((self.output/'backups').rglob('original.csv'))
        self.assertEqual(len(backups),1)
        self.assertEqual(backups[0].read_bytes(),original)


if __name__ == '__main__':
    unittest.main()
