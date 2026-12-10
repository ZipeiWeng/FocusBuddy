"""Phone HTTP checks with fake credentials, ephemeral ports and temporary CSVs."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import time
import unittest
from unittest.mock import patch
import urllib.error
from urllib.parse import quote, urlencode
import urllib.request


PHONE_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'Phone'
TEST_KEY = 'SYNTHETIC_PHONE_KEY_ONLY_FOR_TESTS'
BASE = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)


class PhoneEventServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('focusbuddy_phone_server_test', PHONE_DIR / 'phone_event_server.py')
        cls.module = importlib.util.module_from_spec(spec)
        # Importing the receiver must never read or create the real key file.
        with patch.object(sys, 'path', [str(PHONE_DIR), *sys.path]), \
                patch.object(Path, 'read_text', side_effect=AssertionError('Import must not read a key')), \
                patch.object(Path, 'write_text', side_effect=AssertionError('Import must not create a key')):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_phone_http_test_')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / 'phone_data'
        self.clock = [0.0]
        # Buffered cases remain explicit regression coverage; production's
        # default immediate mode is exercised independently below.
        self.state = self.module.PhoneActivityState(buffer_seconds=2, clock=lambda: self.clock[0])
        self.print_patch = patch('builtins.print')
        self.print_mock = self.print_patch.start()
        self.addCleanup(self.print_patch.stop)
        self.server = self.module.PhoneEventServer(
            ('127.0.0.1', 0), self.module.Handler,
            access_key=TEST_KEY, state=self.state, data_folder=self.directory, debug=True,
        )
        self.thread = Thread(target=self.server.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def use_tracker(self, ttl=None, buffer=2):
        self.state = self.module.PhoneActivityState(
            ttl_seconds=ttl, buffer_seconds=buffer, clock=lambda: self.clock[0])
        self.server.state = self.state

    def use_default_tracker(self):
        self.state = self.module.PhoneActivityState(clock=lambda: self.clock[0])
        self.server.state = self.state

    def use_quiet_default_tracker(self):
        self.use_default_tracker()
        with self.server._state_log_lock:
            self.server.debug = False
            self.server._last_logged_state = None
            self.print_mock.reset_mock()
        self.server.log_state_if_changed()

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())

    def request(self, route='/state', *, params=None, key=TEST_KEY, bearer=True):
        values = dict(params or {})
        headers = {}
        if key is not None:
            if bearer:
                headers['Authorization'] = 'Bearer ' + key
            else:
                values['key'] = key
        query = '?' + urlencode(values) if values else ''
        request = urllib.request.Request(
            f'http://127.0.0.1:{self.server.server_port}{route}{query}', headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, dict(response.headers), response.read().decode('utf-8')
        except urllib.error.HTTPError as error:
            try:
                return error.code, dict(error.headers), error.read().decode('utf-8')
            finally:
                error.close()

    def query_state(self, **options):
        status, headers, body = self.request('/state', **options)
        self.assertEqual(status, 200, body)
        self.assertTrue(headers['Content-Type'].startswith('application/json'))
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertNotIn(TEST_KEY, body)
        result = json.loads(body)
        active = result['current_app'] is not None
        expected_status = 'ACTIVE' if active else 'INACTIVE'
        self.assertEqual(result['status'], expected_status)
        self.assertEqual(result['app_state'], expected_status)
        self.assertIs(result['is_using_app'], active)
        self.assertEqual(result['status_scope'], 'app')
        self.assertEqual(result['state_label'],
                         '\u6b63\u5728\u4f7f\u7528\uff1a' + result['current_app'] if active else '\u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App')
        self.assertIsNone(result['ttl_seconds'])
        self.assertIsNone(result['expires_at'])
        self.assertFalse(result['is_stale'])
        return result

    def send_event(self, app, event='opened', *, observed_app=None, device_locked=None, **options):
        params = {'app': app, 'event': event}
        if observed_app is not None:
            params['observed_app'] = observed_app
        if device_locked is not None:
            params['device_locked'] = device_locked
        return self.request('/event', params=params, **options)

    def settle(self, elapsed=2):
        self.clock[0] += elapsed
        return self.query_state()

    def csv_rows(self):
        rows = []
        paths = sorted(self.directory.glob('phone_activity_*.csv'))
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, self.module.FIELDS)
                rows.extend(reader)
        return paths, rows

    def printed_lines(self):
        return [' '.join(str(value) for value in call.args)
                for call in self.print_mock.call_args_list]

    def printed_states(self):
        return [json.loads(line[len('[state] '):]) for line in self.printed_lines()
                if line.startswith('[state] ')]

    def test_initial_inactive_query_never_creates_csv_or_leaks_credentials(self):
        result = self.query_state()
        for field in ('current_app', 'last_event', 'last_updated', 'state_updated_at',
                      'expires_at', 'source', 'last_known_app'):
            self.assertIsNone(result[field])
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertEqual(result['app_state'], 'INACTIVE')
        self.assertEqual(result['confidence'], 'none')
        self.assertEqual(result['inference_reason'], 'no_events')
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertIsNone(result['ttl_seconds'])
        self.assertEqual(result['buffer_seconds'], 2)
        self.assertFalse(result['pending'])
        self.assertTrue(result['is_inferred'])
        self.assertFalse(self.directory.exists())
        self.assertNotIn('key', result)

    def test_constructor_defaults_to_simple_output(self):
        with self.module.PhoneEventServer(
                ('127.0.0.1', 0), access_key=TEST_KEY, data_folder=self.directory) as server:
            self.assertFalse(server.debug)
            with patch.object(self.module, 'utc_now', return_value=BASE):
                server.log_state_if_changed()
            self.assertIn('12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App', self.printed_lines())

    def test_simple_output_shows_only_chinese_app_changes_and_keeps_complete_api_and_csv(self):
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.use_quiet_default_tracker()
            self.assertEqual(self.send_event('\u5c0f\u7ea2\u4e66')[0], 200)
            active = self.query_state()
            self.assertEqual(active['current_app'], '\u5c0f\u7ea2\u4e66')
            self.assertEqual(active['confidence'], 'inferred')
            self.assertEqual(active['last_event'], 'opened')
            self.assertEqual(active['status_scope'], 'app')
            self.assertEqual(active['buffer_seconds'], 0)
            self.assertTrue(active['inference_reason'])
            self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
            self.assertEqual(self.query_state()['status'], 'INACTIVE')
        self.assertEqual(self.printed_lines(), [
            '12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App',
            '12:00:00 | \u6b63\u5728\u4f7f\u7528\uff1a\u5c0f\u7ea2\u4e66',
            '12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App'])
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('\u5c0f\u7ea2\u4e66', 'opened'), ('unknown', 'closed')])
        self.assertFalse(any('[state]' in line or '[received HTTP]' in line for line in self.printed_lines()))

    def test_simple_output_does_not_repeat_for_observations_duplicates_or_pending_metadata(self):
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.use_quiet_default_tracker()
            self.assertEqual(self.send_event('Books')[0], 200)
            before = self.printed_lines()
            self.assertEqual(self.send_event('Books')[0], 200)
            self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
            self.clock[0] = 10
            self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
            self.server.service_actions()
            self.query_state()
            self.assertEqual(self.printed_lines(), before)
            self.assertEqual([row['event'] for row in self.csv_rows()[1]],
                             ['opened', 'opened', 'closed', 'foreground_observed',
                              'closed', 'foreground_observed'])
            # Explicit buffering is still available; metadata transitions do
            # not count as app display changes in simple terminal mode.
            with patch.object(self.server, 'service_actions'):
                self.use_tracker(buffer=2)
                self.assertEqual(self.send_event('Books')[0], 200)
                pending = self.query_state()
                self.assertTrue(pending['pending'])
                self.assertEqual(self.printed_lines(), before)
            self.clock[0] += 2
            self.server.service_actions()
            self.assertFalse(self.query_state()['pending'])
            self.assertEqual(self.printed_lines(), before)

    def test_simple_output_errors_are_brief_and_do_not_echo_request_data_or_key(self):
        self.use_quiet_default_tracker()
        self.print_mock.reset_mock()
        sensitive_payload = 'PRIVATE_TEST_PAYLOAD_' + TEST_KEY
        status, _, _ = self.request('/event', bearer=False, params={
            'app': '', 'event': 'opened', 'diagnostic': sensitive_payload})
        self.assertEqual(status, 400)
        self.assertEqual(self.printed_lines(), [
            '[\u9519\u8bef] \u6253\u5f00\u4e8b\u4ef6\u7f3a\u5c11 App \u540d\u79f0'])
        self.assertNotIn(TEST_KEY, '\n'.join(self.printed_lines()))
        self.assertNotIn(sensitive_payload, '\n'.join(self.printed_lines()))
        self.assertFalse(self.directory.exists())
        self.assertEqual(self.query_state()['status'], 'INACTIVE')
        self.print_mock.reset_mock()
        blocked = Path(self.temporary.name) / 'not_a_directory'
        blocked.write_bytes(b'Synthetic path collision')
        self.server.data_folder = blocked
        self.assertEqual(self.send_event(sensitive_payload, bearer=False)[0], 500)
        self.assertEqual(self.printed_lines(), [
            '[\u9519\u8bef] \u4e8b\u4ef6\u4fdd\u5b58\u5931\u8d25\uff0c\u8bf7\u68c0\u67e5\u6570\u636e\u76ee\u5f55'])
        self.assertEqual(self.query_state()['status'], 'INACTIVE')
        self.assertFalse(self.directory.exists())
        logs = '\n'.join(self.printed_lines())
        for private_text in (sensitive_payload, TEST_KEY, '/event?', '?key=', 'FileExistsError'):
            self.assertNotIn(private_text, logs)

    def test_health_remains_public_but_state_and_events_require_authentication(self):
        self.assertEqual(self.request('/health', key=None)[0], 200)
        before = self.query_state()
        for route, params in (('/state', None), ('/event', {'app': 'WeChat', 'event': 'opened'})):
            for key in (None, 'wrong-test-key'):
                with self.subTest(route=route, key=key):
                    status, _, body = self.request(route, params=params, key=key)
                    self.assertEqual(status, 403)
                    self.assertNotIn(TEST_KEY, body)
        self.assertEqual(self.query_state(), before)
        self.assertFalse(self.directory.exists())

    def test_without_device_lock_input_existing_events_and_unknown_lock_metadata_are_unchanged(self):
        self.use_default_tracker()
        initial = self.query_state()
        for name in ('device_locked', 'lock_state_updated_at', 'lock_state_source', 'lock_state_age_seconds'):
            self.assertIsNone(initial[name])
        self.assertEqual(self.send_event('Books')[0], 200)
        active = self.query_state()
        self.assertEqual((active['status'], active['current_app']), ('ACTIVE', 'Books'))
        self.assertIsNone(active['device_locked'])
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        inactive = self.query_state()
        self.assertEqual(inactive['status'], 'INACTIVE')
        for name in ('device_locked', 'lock_state_updated_at', 'lock_state_source', 'lock_state_age_seconds'):
            self.assertIsNone(inactive[name])
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['opened', 'closed'])

    def test_device_lock_boolean_values_are_normalized_and_recorded_with_receipt_metadata(self):
        cases = (('true', True), (' TRUE ', True), ('1', True), ('yes', True), (' YeS ', True),
                 ('\u662f', True), (True, True), ('false', False), (' FALSE ', False), ('0', False),
                 ('no', False), (' No ', False), ('\u5426', False), (False, False))
        for index, (value, expected) in enumerate(cases):
            with self.subTest(value=value):
                self.clock[0] = 0
                self.use_default_tracker()
                received = BASE + timedelta(seconds=index)
                with patch.object(self.module, 'utc_now', return_value=received), \
                        patch.object(self.state, 'record_event', wraps=self.state.record_event) as record:
                    status, _, body = self.send_event('unknown', 'closed', device_locked=value)
                self.assertEqual(status, 200, body)
                record.assert_called_once_with('unknown', 'closed', received,
                                               observed_app=None, device_locked=expected)
                result = self.query_state()
                self.assertIs(result['device_locked'], expected)
                self.assertEqual(result['lock_state_updated_at'], received.isoformat(timespec='milliseconds'))
                self.assertEqual(result['lock_state_source'], 'iphone_shortcuts_device_details')
                self.assertEqual(result['lock_state_age_seconds'], 0)
                self.assertEqual(result['screen_state'], 'UNKNOWN')
                rows = self.csv_rows()[1][-2:]
                self.assertEqual([(row['app'], row['event']) for row in rows],
                                 [('unknown', 'closed'), ('unknown', 'device_locked' if expected else 'device_unlocked')])
                self.assertTrue(all(row['received_at_utc'] == result['lock_state_updated_at'] for row in rows))
                self.assertTrue(all(row['source'] == 'iphone_shortcuts' for row in rows))
                self.clock[0] = 7.5
                aged = self.query_state()
                self.assertEqual(aged['lock_state_age_seconds'], 7.5)
                self.assertEqual(aged['lock_state_updated_at'], result['lock_state_updated_at'])

    def test_true_device_lock_overrides_opened_and_observation_even_with_explicit_buffer(self):
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event('Books')[0], 200)
        self.assertEqual(self.query_state()['current_app'], 'Books')
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event('Maps', device_locked=True)[0], 200)
        opened_while_locked = self.query_state()
        self.assertEqual((opened_while_locked['status'], opened_while_locked['current_app']), ('INACTIVE', None))
        self.assertIs(opened_while_locked['device_locked'], True)
        received = BASE + timedelta(seconds=5)
        with patch.object(self.module, 'utc_now', return_value=received), \
                patch.object(self.state, 'record_event', wraps=self.state.record_event) as record:
            self.assertEqual(self.send_event('unknown', 'closed', observed_app='Maps', device_locked=True)[0], 200)
        record.assert_called_once_with('unknown', 'closed', received, observed_app='Maps', device_locked=True)
        locked = self.query_state()
        self.assertEqual((locked['status'], locked['current_app']), ('INACTIVE', None))
        self.assertIs(locked['device_locked'], True)
        self.assertEqual(locked['screen_state'], 'UNKNOWN')
        rows = self.csv_rows()[1][-3:]
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [('unknown', 'closed'), ('Maps', 'foreground_observed'), ('unknown', 'device_locked')])
        self.assertTrue(all(row['received_at_utc'] == received.isoformat(timespec='milliseconds') for row in rows))
        self.clock[0] = 2
        self.server.service_actions()
        self.assertEqual(self.query_state()['status'], 'INACTIVE')
        self.assertTrue(any('device_locked=True' in line for line in self.printed_lines()
                            if '[received HTTP]' in line))
        expected_fields = {'status', 'current_app', 'pending', 'inference_reason', 'state_updated_at',
                           'state_label', 'is_using_app', 'status_scope', 'expiry_enabled'}
        self.assertTrue(all(set(state) == expected_fields for state in self.printed_states()))

    def test_device_lock_latches_until_explicit_false_and_unlock_does_not_restore_historical_app(self):
        self.use_default_tracker()
        self.assertEqual(self.send_event('Books')[0], 200)
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books', device_locked=True)[0], 200)
        locked = self.query_state()
        self.assertIs(locked['device_locked'], True)
        self.clock[0] = 10
        for app, event, observation in (('Maps', 'opened', None), ('unknown', 'closed', 'Maps')):
            self.assertEqual(self.send_event(app, event, observed_app=observation)[0], 200)
            still_locked = self.query_state()
            self.assertEqual((still_locked['status'], still_locked['current_app']), ('INACTIVE', None))
            self.assertIs(still_locked['device_locked'], True)
            self.assertEqual(still_locked['lock_state_updated_at'], locked['lock_state_updated_at'])
            self.assertEqual(still_locked['lock_state_source'], locked['lock_state_source'])
            self.assertEqual(still_locked['lock_state_age_seconds'], 10)
        self.clock[0] = 20
        self.assertEqual(self.send_event('unknown', 'closed', device_locked=False)[0], 200)
        unlocked = self.query_state()
        self.assertIs(unlocked['device_locked'], False)
        self.assertEqual((unlocked['status'], unlocked['current_app']), ('INACTIVE', None))
        self.clock[0] = 21
        self.assertEqual(self.send_event('Maps', device_locked=False)[0], 200)
        reopened = self.query_state()
        self.assertIs(reopened['device_locked'], False)
        self.assertEqual((reopened['status'], reopened['current_app']), ('ACTIVE', 'Maps'))
        self.assertEqual(self.csv_rows()[1][-1]['event'], 'device_unlocked')

    def test_invalid_or_repeated_device_lock_values_do_not_update_state_or_csv(self):
        self.use_quiet_default_tracker()
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.query_state()
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        for value in ('', '   ', 'maybe', '2', '-1', 'null', '\u662f\u7684', '%74rue', '%E6%98%AF'):
            with self.subTest(value=value):
                status, _, body = self.send_event('Maps', device_locked=value)
                self.assertEqual(status, 400, body)
                self.assertEqual(self.query_state(), before)
                self.assertEqual(paths[0].read_bytes(), original)
        for values in (('true', 'true'), ('true', 'false'), ('false', ''), ('', '')):
            with self.subTest(duplicate_values=values):
                query = urlencode([('app', 'Maps'), ('event', 'opened'),
                                   ('device_locked', values[0]), ('device_locked', values[1])])
                status, _, body = self.request('/event?' + query)
                self.assertEqual(status, 400, body)
                self.assertEqual(self.query_state(), before)
                self.assertEqual(paths[0].read_bytes(), original)
        self.assertEqual(self.csv_rows()[1], rows)
        logs = '\n'.join(self.printed_lines())
        self.assertNotIn(TEST_KEY, logs)
        self.assertNotIn('/event?', logs)

    def test_device_lock_input_still_requires_authentication_and_other_lock_claims_are_ignored(self):
        self.use_default_tracker()
        before = self.query_state()
        for key in (None, 'wrong-test-key'):
            self.assertEqual(self.send_event('Books', device_locked=True, key=key)[0], 403)
            self.assertEqual(self.query_state(), before)
            self.assertFalse(self.directory.exists())
        status, _, body = self.request('/state', params={'device_locked': 'true', 'screen_state': 'OFF'})
        self.assertEqual(status, 200, body)
        self.assertIsNone(json.loads(body)['device_locked'])
        self.assertEqual(self.query_state(), before)
        self.assertEqual(self.request('/event', params={
            'app': 'Maps', 'event': 'opened', 'DeviceIsLocked': 'true',
            'is_locked': 'true', 'screen_state': 'OFF', 'status': 'INACTIVE'})[0], 200)
        result = self.query_state()
        self.assertEqual((result['status'], result['current_app']), ('ACTIVE', 'Maps'))
        self.assertIsNone(result['device_locked'])
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['opened'])

    def test_device_lock_storage_failure_does_not_change_latched_state_or_metadata(self):
        self.use_default_tracker()
        self.assertEqual(self.send_event('Books', device_locked=False)[0], 200)
        before = self.query_state()
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        blocked = Path(self.temporary.name) / 'not_a_directory'
        blocked.write_bytes(b'Synthetic path collision')
        self.server.data_folder = blocked
        self.assertEqual(self.send_event('Maps', device_locked=True)[0], 500)
        self.assertEqual(self.query_state(), before)
        self.assertEqual(paths[0].read_bytes(), original)

    def test_device_lock_rows_append_without_changing_existing_header_or_csv_bytes(self):
        self.use_default_tracker()
        self.directory.mkdir()
        path = self.directory / 'phone_activity_2026-11-09.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.module.FIELDS)
            writer.writerow(['2026-11-09T10:00:00.000+00:00', 'iphone_shortcuts', 'Old App', 'opened'])
        original = path.read_bytes()
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books', device_locked=True)[0], 200)
        self.assertTrue(path.read_bytes().startswith(original))
        rows = self.csv_rows()[1]
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [('Old App', 'opened'), ('unknown', 'closed'),
                          ('Books', 'foreground_observed'), ('unknown', 'device_locked')])
        self.assertTrue(all(row['received_at_utc'] == BASE.isoformat(timespec='milliseconds') for row in rows[1:]))
        with path.open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)

    def test_device_lock_metadata_does_not_add_simple_terminal_lines_when_app_display_is_unchanged(self):
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.use_quiet_default_tracker()
            initial = self.printed_lines()
            self.assertEqual(self.send_event('unknown', 'closed', device_locked=True)[0], 200)
            self.assertEqual(self.send_event('unknown', 'closed', device_locked=False)[0], 200)
            self.assertEqual(self.printed_lines(), initial)
            self.assertIs(self.query_state()['device_locked'], False)
        self.assertEqual([row['event'] for row in self.csv_rows()[1]],
                         ['closed', 'device_locked', 'closed', 'device_unlocked'])

    def test_default_http_events_resolve_during_request_without_queries_or_service_ticks(self):
        self.use_default_tracker()
        self.assertEqual(self.state.buffer_seconds, 0)
        # Disable the two other ways to advance inference. The HTTP handler
        # must complete state reconciliation before any snapshot or tick.
        with patch.object(self.server, 'service_actions'), \
                patch.object(self.server, 'log_state_if_changed'):
            for app, event, expected_app in (
                    ('Books', 'opened', 'Books'),
                    ('unknown', 'closed', None),
                    ('Maps', 'opened', 'Maps'),
                    ('unknown', 'closed', None),
                    ('Books', 'opened', 'Books')):
                status, _, body = self.send_event(app, event)
                self.assertEqual(status, 200, body)
                self.assertEqual(self.clock[0], 0)
                self.assertEqual(self.state._current_app, expected_app)
                self.assertEqual(self.state._pending, [])
                self.assertIsNone(self.state._deadline)
                self.assertIsNone(self.state._pending_until)
        result = self.query_state()
        self.assertEqual((result['status'], result['current_app']), ('ACTIVE', 'Books'))
        self.assertEqual(result['buffer_seconds'], 0)
        self.assertFalse(result['pending'])
        self.assertIsNone(result['pending_until'])
        self.assertEqual(result['buffer_remaining_seconds'], 0)
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('Books', 'opened'), ('unknown', 'closed'), ('Maps', 'opened'),
                          ('unknown', 'closed'), ('Books', 'opened')])

    def test_default_compound_observation_is_immediate_and_preserves_raw_csv_pair(self):
        self.use_default_tracker()
        with patch.object(self.server, 'service_actions'), \
                patch.object(self.server, 'log_state_if_changed'), \
                patch.object(self.module, 'utc_now', return_value=BASE):
            status, _, body = self.send_event('unknown', 'closed', observed_app='\u5c0f\u7ea2\u4e66')
            self.assertEqual(status, 200, body)
            self.assertEqual(self.state._current_app, '\u5c0f\u7ea2\u4e66')
            self.assertEqual(self.state._pending, [])
            self.assertIsNone(self.state._deadline)
        result = self.query_state()
        self.assertEqual((result['status'], result['current_app']), ('ACTIVE', '\u5c0f\u7ea2\u4e66'))
        self.assertFalse(result['pending'])
        self.assertEqual(result['buffer_seconds'], 0)
        self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
        self.assertEqual(result['confidence'], 'inferred')
        rows = self.csv_rows()[1]
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [('unknown', 'closed'), ('\u5c0f\u7ea2\u4e66', 'foreground_observed')])
        self.assertTrue(all(row['received_at_utc'] == BASE.isoformat(timespec='milliseconds') for row in rows))

    def test_default_close_with_no_concrete_observation_immediately_clears_same_clock_open(self):
        self.use_default_tracker()
        for observation in (None, '', 'unknown', ' UnKnOwN '):
            with self.subTest(observation=observation):
                self.assertEqual(self.send_event('Books')[0], 200)
                opened = self.query_state()
                self.assertEqual((opened['status'], opened['current_app']), ('ACTIVE', 'Books'))
                self.assertFalse(opened['pending'])
                self.assertEqual(self.send_event('unknown', 'closed', observed_app=observation)[0], 200)
                closed = self.query_state()
                self.assertEqual((closed['status'], closed['current_app']), ('INACTIVE', None))
                self.assertFalse(closed['pending'])
                self.assertIsNone(closed['pending_until'])
                self.assertEqual(closed['buffer_remaining_seconds'], 0)
                self.assertEqual(self.clock[0], 0)
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['opened', 'closed'] * 4)

    def test_open_is_saved_and_published_immediately_while_internal_buffer_remains_nonblocking(self):
        status, _, body = self.send_event('\u5fae\u4fe1')
        self.assertEqual(status, 200, body)
        pending = self.query_state()
        self.assertEqual(pending['status'], 'ACTIVE')
        self.assertTrue(pending['pending'])
        self.assertEqual(pending['current_app'], '\u5fae\u4fe1')
        paths, rows = self.csv_rows()
        self.assertEqual(self.module.FIELDS, ['received_at_utc', 'source', 'app', 'event'])
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['source'], 'iphone_shortcuts')
        self.assertEqual((rows[0]['app'], rows[0]['event']), ('\u5fae\u4fe1', 'opened'))
        self.assertEqual(rows[0]['received_at_utc'], pending['last_updated'])
        self.assertIsNotNone(datetime.fromisoformat(rows[0]['received_at_utc']).utcoffset())
        result = self.settle()
        self.assertEqual(result['current_app'], '\u5fae\u4fe1')
        self.assertEqual(result['status'], 'ACTIVE')
        self.assertEqual(result['app_state'], 'ACTIVE')
        self.assertEqual(result['last_known_app'], result['current_app'])
        self.assertEqual(result['state_updated_at'], pending['last_updated'])
        self.assertIsNone(result['expires_at'])
        self.assertEqual(result['source'], 'iphone_shortcuts')
        self.assertEqual(result['confidence'], 'inferred')
        self.assertTrue(result['inference_reason'])
        self.assertTrue(result['is_inferred'])
        self.assertNotIn(TEST_KEY, paths[0].read_text(encoding='utf-8-sig'))

    def test_two_app_states_update_immediately_and_keep_previous_app_during_close_buffer(self):
        self.assertEqual(self.query_state()['state_label'], '\u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App')
        self.assertEqual(self.send_event('\u5c0f\u7ea2\u4e66')[0], 200)
        opened = self.query_state()
        self.assertEqual((opened['status'], opened['current_app']), ('ACTIVE', '\u5c0f\u7ea2\u4e66'))
        self.assertEqual(opened['state_label'], '\u6b63\u5728\u4f7f\u7528\uff1a\u5c0f\u7ea2\u4e66')
        self.assertTrue(opened['pending'])
        self.settle()
        self.clock[0] = 10
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        closing = self.query_state()
        self.assertTrue(closing['pending'])
        self.assertEqual((closing['status'], closing['current_app']), ('ACTIVE', '\u5c0f\u7ea2\u4e66'))
        self.clock[0] = 10.5
        self.assertEqual(self.send_event('Maps')[0], 200)
        switching = self.query_state()
        self.assertEqual((switching['status'], switching['current_app']), ('ACTIVE', 'Maps'))
        self.clock[0] = 12
        self.assertEqual(self.query_state()['current_app'], 'Maps')
        self.clock[0] = 20
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        self.assertEqual(self.query_state()['current_app'], 'Maps')
        closed = self.settle()
        self.assertEqual((closed['status'], closed['current_app']), ('INACTIVE', None))
        self.assertEqual(closed['state_label'], '\u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App')
        self.assertFalse(closed['is_using_app'])
        self.assertEqual(closed['status_scope'], 'app')
        self.assertEqual(closed['screen_state'], 'UNKNOWN')
        self.assertTrue(all(state['status'] in ('ACTIVE', 'INACTIVE') for state in self.printed_states()))

    def test_close_buffer_without_previous_app_keeps_inactive_display(self):
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        pending = self.query_state()
        self.assertTrue(pending['pending'])
        self.assertEqual((pending['status'], pending['current_app']), ('INACTIVE', None))
        self.assertFalse(pending['is_using_app'])
        self.assertEqual(self.settle()['status'], 'INACTIVE')

    def test_ambiguous_observations_keep_previous_display_and_mark_confidence_none(self):
        for previous_app in (None, 'Books'):
            with self.subTest(previous_app=previous_app):
                self.clock[0] = 0
                self.use_tracker()
                if previous_app is not None:
                    self.assertEqual(self.send_event(previous_app)[0], 200)
                    self.settle()
                self.clock[0] = 10
                with patch.object(self.module, 'utc_now', return_value=BASE + timedelta(seconds=10)):
                    self.assertEqual(self.send_event('unknown', 'closed', observed_app='Maps')[0], 200)
                    self.assertEqual(self.send_event('unknown', 'closed', observed_app='Safari')[0], 200)
                pending = self.query_state()
                self.assertEqual(pending['current_app'], previous_app)
                result = self.settle()
                self.assertEqual(result['current_app'], previous_app)
                self.assertEqual(result['status'], 'ACTIVE' if previous_app is not None else 'INACTIVE')
                self.assertEqual(result['confidence'], 'none')
                self.assertEqual(result['inference_reason'], 'ambiguous_foreground_observation')

    def test_event_and_state_requests_do_not_wait_for_the_buffer_deadline(self):
        self.use_tracker(buffer=10)
        started = time.perf_counter()
        with patch('time.sleep', side_effect=AssertionError('Requests must not sleep for the event buffer')):
            self.assertEqual(self.send_event('Books')[0], 200)
            pending = self.query_state()
        self.assertLess(time.perf_counter() - started, 2)
        self.assertEqual(self.clock[0], 0)
        self.assertEqual(pending['status'], 'ACTIVE')
        self.assertEqual(pending['current_app'], 'Books')
        self.assertTrue(pending['pending'])
        self.assertEqual(len(self.csv_rows()[1]), 1)

    def test_service_loop_advances_without_a_state_query_or_another_event(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        called = Event()
        original = self.state.advance

        def advance():
            original()
            if self.clock[0] >= 2:
                called.set()

        with patch.object(self.state, 'advance', side_effect=advance):
            self.clock[0] = 2
            self.assertTrue(called.wait(timeout=1), 'HTTP service loop did not advance pending events')
        self.assertEqual(self.query_state()['current_app'], 'Books')

    def test_rapid_switch_and_later_unknown_close_keep_latest_open(self):
        for at, app, event in ((0, 'WeChat', 'opened'), (0.2, 'unknown', 'closed'),
                               (0.4, 'Safari', 'opened'), (0.6, 'unknown', 'closed')):
            self.clock[0] = at
            self.assertEqual(self.send_event(app, event)[0], 200)
        result = self.settle()
        self.assertEqual(result['current_app'], 'Safari')
        self.assertEqual(result['status'], 'ACTIVE')
        self.assertEqual(result['last_app'], 'unknown')
        self.assertEqual(result['last_event'], 'closed')
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('WeChat', 'opened'), ('unknown', 'closed'),
                          ('Safari', 'opened'), ('unknown', 'closed')])

    def test_unknown_close_only_is_raw_preserved_and_becomes_app_inactive_after_buffer(self):
        self.assertEqual(self.send_event('WeChat')[0], 200)
        self.settle()
        self.clock[0] = 10
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        pending = self.query_state()
        self.assertEqual(pending['status'], 'ACTIVE')
        self.assertEqual(pending['current_app'], 'WeChat')
        self.assertTrue(pending['pending'])
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'WeChat')
        self.assertEqual(result['app_state'], 'INACTIVE')
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertTrue(result['is_inferred'])
        self.assertEqual(result['confidence'], 'inferred')
        self.assertEqual(self.csv_rows()[1][-1]['app'], 'unknown')

    def test_explicit_close_with_missing_empty_or_blank_app_normalizes_to_unknown(self):
        self.use_default_tracker()
        for values in ({'event': 'closed'}, {'app': '', 'event': 'closed'},
                       {'app': ' \t ', 'event': 'closed'}):
            with self.subTest(values=values):
                self.assertEqual(self.send_event('Books')[0], 200)
                self.assertEqual(self.query_state()['current_app'], 'Books')
                status, _, body = self.request('/event', params=values, bearer=False)
                self.assertEqual(status, 200, body)
                self.assertEqual(body.strip(), 'Recorded unknown: closed')
                result = self.query_state()
                self.assertEqual((result['status'], result['current_app']), ('INACTIVE', None))
                self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
                self.assertFalse(result['pending'])
                self.assertEqual((self.csv_rows()[1][-1]['app'], self.csv_rows()[1][-1]['event']),
                                 ('unknown', 'closed'))
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('Books', 'opened'), ('unknown', 'closed')] * 3)
        logs = '\n'.join(self.printed_lines())
        self.assertNotIn('[rejected HTTP]', logs)
        self.assertNotIn(TEST_KEY, logs)
        self.assertNotIn('/event?', logs)

    def test_missing_empty_or_blank_closed_app_can_include_explicit_observation(self):
        self.use_default_tracker()
        for values in ({'event': 'closed'}, {'app': '', 'event': 'closed'},
                       {'app': '   ', 'event': 'closed'}):
            with self.subTest(values=values):
                status, _, body = self.request('/event', params={**values, 'observed_app': '\u5c0f\u7ea2\u4e66'})
                self.assertEqual(status, 200, body)
                self.assertEqual(body.strip(), 'Recorded unknown: closed')
                result = self.query_state()
                self.assertEqual((result['status'], result['current_app']), ('ACTIVE', '\u5c0f\u7ea2\u4e66'))
                self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
                self.assertFalse(result['pending'])
        rows = self.csv_rows()[1]
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [('unknown', 'closed'), ('\u5c0f\u7ea2\u4e66', 'foreground_observed')] * 3)
        for index in range(0, len(rows), 2):
            self.assertEqual(rows[index]['received_at_utc'], rows[index + 1]['received_at_utc'])

    def test_legacy_encoded_named_close_matches_normal_unicode_open_and_becomes_inactive(self):
        self.use_default_tracker()
        app = '\u5c0f\u7ea2\u4e66'
        encoded_app = quote(app, safe='')
        self.assertEqual(self.send_event(app)[0], 200)
        self.assertEqual(self.query_state()['current_app'], app)
        self.assertEqual(self.send_event(encoded_app, 'closed')[0], 200)
        result = self.query_state()
        self.assertEqual((result['status'], result['current_app']), ('INACTIVE', None))
        self.assertEqual((result['last_app'], result['last_event']), (app, 'closed'))
        self.assertNotEqual(result['inference_reason'], 'unrelated_named_close_ignored')
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [(app, 'opened'), (app, 'closed')])
        decoded = [line for line in self.printed_lines() if line.startswith('[name decoded] ')]
        self.assertTrue(decoded)
        self.assertIn(encoded_app, '\n'.join(decoded))
        self.assertIn(app, '\n'.join(decoded))
        self.assertNotIn(TEST_KEY, '\n'.join(decoded))
        self.assertNotIn('/event?', '\n'.join(decoded))

    def test_legacy_encoded_closed_app_and_observation_are_normalized_before_csv_and_tracker(self):
        self.use_default_tracker()
        app = '\u5c0f\u7ea2\u4e66'
        encoded_app = quote(app, safe='')
        received = BASE + timedelta(seconds=10)
        with patch.object(self.module, 'utc_now', return_value=received), \
                patch.object(self.state, 'record_event', wraps=self.state.record_event) as record:
            status, _, body = self.send_event(encoded_app, 'closed', observed_app=encoded_app)
        self.assertEqual(status, 200, body)
        record.assert_called_once_with(app, 'closed', received, observed_app=app)
        result = self.query_state()
        self.assertEqual((result['status'], result['current_app']), ('ACTIVE', app))
        self.assertFalse(result['pending'])
        self.assertEqual((result['last_app'], result['last_event']), (app, 'closed'))
        rows = self.csv_rows()[1]
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [(app, 'closed'), (app, 'foreground_observed')])
        self.assertTrue(all(row['received_at_utc'] == received.isoformat(timespec='milliseconds') for row in rows))

    def test_legacy_name_decoding_is_one_strict_layer_and_preserves_literal_ascii_and_percent_names(self):
        app = '\u5c0f\u7ea2\u4e66'
        cases = ((quote(app, safe=''), app),
                 ('Safari' + quote('\u6d4f\u89c8\u5668', safe=''), 'Safari\u6d4f\u89c8\u5668'),
                 (app, app), ('C++', 'C++'), ('100%', '100%'),
                 ('value%20text', 'value%20text'), ('value%25', 'value%25'),
                 ('value%2Fpath', 'value%2Fpath'), ('100% ready', '100% ready'),
                 ('%E5%B0', '%E5%B0'), ('%FF', '%FF'), ('%C3%28', '%C3%28'),
                 ('%E5%B0%8F%', '%E5%B0%8F%'), ('%E5%B0%8F%G1', '%E5%B0%8F%G1'),
                 ('\u4e2d%E5%B0%8F', '\u4e2d%E5%B0%8F'),
                 (quote(quote(app, safe=''), safe=''), quote(quote(app, safe=''), safe='')))
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(self.module.decode_legacy_app_name(raw), expected)

    def test_decoded_app_names_are_validated_after_decoding_without_touching_state_or_csv(self):
        self.use_quiet_default_tracker()
        before = self.query_state()
        for app, event, observation in (
                (quote('\u5c0f\u7ea2\u4e66\n', safe=''), 'closed', None),
                (quote('\r\u5c0f\u7ea2\u4e66', safe=''), 'closed', None),
                (quote('\u5c0f\u7ea2\u4e66\x00', safe=''), 'closed', None),
                (quote('\u4e2d' * 81, safe=''), 'closed', None),
                ('unknown', 'closed', quote('\u5c0f\u7ea2\u4e66\n', safe='')),
                ('unknown', 'closed', quote('\u4e2d' * 81, safe='')),
                ('Maps', 'opened', quote('\u5c0f\u7ea2\u4e66', safe=''))):
            with self.subTest(app=app, event=event, observation=observation):
                self.assertEqual(self.send_event(app, event, observed_app=observation)[0], 400)
                self.assertEqual(self.query_state(), before)
                self.assertFalse(self.directory.exists())

    def test_long_encoded_name_is_checked_by_decoded_length_and_old_csv_bytes_are_preserved(self):
        self.use_default_tracker()
        app = '\u4e2d\u6587' * 30
        encoded_app = quote(app, safe='')
        self.assertGreater(len(encoded_app), 80)
        self.directory.mkdir()
        old_path = self.directory / 'phone_activity_2026-11-09.csv'
        with old_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.module.FIELDS)
            writer.writerow(['2026-11-09T10:00:00.000+00:00', 'iphone_shortcuts', encoded_app, 'opened'])
        original = old_path.read_bytes()
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event(encoded_app)[0], 200)
        self.assertEqual(self.query_state()['current_app'], app)
        self.assertTrue(old_path.read_bytes().startswith(original))
        self.assertEqual([row['app'] for row in self.csv_rows()[1]], [encoded_app, app])

    def test_default_output_does_not_add_name_decoding_diagnostics(self):
        app = '\u5c0f\u7ea2\u4e66'
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.use_quiet_default_tracker()
            self.assertEqual(self.send_event(quote(app, safe=''))[0], 200)
            self.assertEqual(self.send_event(quote(app, safe=''), 'closed')[0], 200)
        self.assertEqual(self.printed_lines(), [
            '12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App',
            '12:00:00 | \u6b63\u5728\u4f7f\u7528\uff1a\u5c0f\u7ea2\u4e66',
            '12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App'])
        self.assertEqual(self.query_state()['status'], 'INACTIVE')
        self.assertEqual([row['app'] for row in self.csv_rows()[1]], [app, app])

    def test_legacy_name_compatibility_does_not_extra_decode_access_key_or_event(self):
        self.use_quiet_default_tracker()
        synthetic_unicode_key = TEST_KEY + '_\u5bc6\u94a5'
        self.server.access_key = synthetic_unicode_key
        before = self.query_state(key=synthetic_unicode_key, bearer=False)
        status, _, body = self.request('/event', params={'app': 'Maps', 'event': 'opened'},
                                       key=quote(synthetic_unicode_key, safe=''), bearer=False)
        self.assertEqual(status, 403)
        self.assertNotIn(synthetic_unicode_key, body)
        self.assertEqual(self.query_state(key=synthetic_unicode_key, bearer=False), before)
        self.assertEqual(self.send_event('Maps', '%6Fpened', key=synthetic_unicode_key, bearer=False)[0], 400)
        self.assertEqual(self.query_state(key=synthetic_unicode_key, bearer=False), before)
        self.assertFalse(self.directory.exists())
        logs = '\n'.join(self.printed_lines())
        self.assertNotIn(TEST_KEY, logs)
        self.assertNotIn(synthetic_unicode_key, logs)
        self.assertNotIn('/event?', logs)

    def test_missing_or_invalid_event_is_not_guessed_as_close_and_preserves_state_and_csv(self):
        self.use_quiet_default_tracker()
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.query_state()
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        invalid = ({}, {'app': ''}, {'app': '   '}, {'app': '', 'event': ''},
                   {'event': 'close'}, {'app': '', 'event': 'unknown'},
                   {'app': '', 'event': TEST_KEY})
        for values in invalid:
            with self.subTest(values=values):
                self.print_mock.reset_mock()
                status, _, body = self.request('/event', params=values, bearer=False)
                self.assertEqual(status, 400)
                self.assertEqual(self.printed_lines(), ['[\u9519\u8bef] event \u5fc5\u987b\u4e3a opened \u6216 closed'])
                self.assertEqual(self.query_state(), before)
                self.assertEqual(paths[0].read_bytes(), original)
                self.assertEqual(self.csv_rows()[1], rows)
                self.assertNotIn(TEST_KEY, body)
                for private_text in (TEST_KEY, '/event?', '?key='):
                    self.assertNotIn(private_text, '\n'.join(self.printed_lines()))

    def test_simple_rejection_log_identifies_invalid_field_without_echoing_payload(self):
        self.use_quiet_default_tracker()
        cases = (({'app': '', 'event': 'opened'}, '[\u9519\u8bef] \u6253\u5f00\u4e8b\u4ef6\u7f3a\u5c11 App \u540d\u79f0'),
                 ({'app': 'Bad\nName', 'event': 'closed'}, '[\u9519\u8bef] App \u540d\u79f0\u65e0\u6548'),
                 ({'app': '\r\n', 'event': 'closed'}, '[\u9519\u8bef] App \u540d\u79f0\u65e0\u6548'),
                 ({'app': '\nBooks', 'event': 'closed'}, '[\u9519\u8bef] App \u540d\u79f0\u65e0\u6548'),
                 ({'app': 'Books\n', 'event': 'closed'}, '[\u9519\u8bef] App \u540d\u79f0\u65e0\u6548'),
                 ({'app': 'A' * 81, 'event': 'closed'}, '[\u9519\u8bef] App \u540d\u79f0\u65e0\u6548'),
                 ({'app': 'unknown', 'event': 'closed', 'observed_app': 'Bad\x00Name'},
                  '[\u9519\u8bef] \u89c2\u6d4b App \u540d\u79f0\u65e0\u6548'),
                 ({'app': 'Books', 'event': 'opened', 'observed_app': 'Maps'},
                  '[\u9519\u8bef] observed_app \u53ea\u80fd\u7528\u4e8e closed'))
        before = self.query_state()
        for values, expected in cases:
            with self.subTest(values=values):
                self.print_mock.reset_mock()
                status, _, body = self.request('/event', params=values, bearer=False)
                self.assertEqual(status, 400)
                self.assertEqual(self.printed_lines(), [expected])
                self.assertEqual(self.query_state(), before)
                self.assertFalse(self.directory.exists())
                self.assertNotIn(TEST_KEY, body)
                for private_text in (TEST_KEY, '/event?', '?key=', values.get('observed_app', 'Bad\nName')):
                    self.assertNotIn(private_text, '\n'.join(self.printed_lines()))

    def test_named_close_of_previous_app_does_not_clear_or_refresh_new_app(self):
        self.assertEqual(self.send_event('Safari')[0], 200)
        opened = self.settle()
        self.clock[0] = 10
        self.assertEqual(self.send_event('WeChat', 'closed')[0], 200)
        result = self.settle()
        self.assertEqual(result['current_app'], 'Safari')
        self.assertEqual(result['status'], 'ACTIVE')
        self.assertEqual(result['last_app'], 'WeChat')
        self.assertEqual(result['state_updated_at'], opened['state_updated_at'])
        self.assertEqual(result['expires_at'], opened['expires_at'])

    def test_no_ttl_app_usage_remains_active_without_adding_synthetic_csv_events(self):
        for ttl in ('default', None, 0):
            with self.subTest(ttl=ttl):
                self.clock[0] = 0
                if ttl == 'default':
                    self.state = self.module.PhoneActivityState(clock=lambda: self.clock[0])
                    self.server.state = self.state
                else:
                    self.use_tracker(ttl=ttl)
                self.assertEqual(self.send_event('Books')[0], 200)
                opened = self.settle()
                paths, rows = self.csv_rows()
                original = paths[0].read_bytes()
                for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
                    self.clock[0] = elapsed
                    result = self.query_state()
                    self.assertEqual(result['status'], 'ACTIVE')
                    self.assertEqual(result['current_app'], 'Books')
                    self.assertEqual(result['last_known_app'], 'Books')
                    self.assertFalse(result['is_stale'])
                    self.assertIsNone(result['ttl_seconds'])
                    self.assertIsNone(result['expires_at'])
                    self.assertEqual(result['last_updated'], opened['last_updated'])
                    self.assertEqual(result['state_updated_at'], opened['state_updated_at'])
                    self.assertEqual(paths[0].read_bytes(), original)
                    self.assertEqual(len(self.csv_rows()[1]), len(rows))

    def test_app_inactive_remains_inactive_without_adding_csv_rows(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        self.settle()
        self.clock[0] = 10
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        closed = self.settle()
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        self.assertEqual(closed['status'], 'INACTIVE')
        for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
            self.clock[0] = 10 + elapsed
            result = self.query_state()
            self.assertEqual(result['status'], 'INACTIVE')
            self.assertIsNone(result['current_app'])
            self.assertEqual(result['last_known_app'], 'Books')
            self.assertEqual(result['screen_state'], 'UNKNOWN')
            self.assertFalse(result['is_stale'])
            self.assertTrue(result['is_inferred'])
            self.assertIsNone(result['expires_at'])
            self.assertEqual(result['last_updated'], closed['last_updated'])
            self.assertEqual(result['state_updated_at'], closed['state_updated_at'])
            self.assertEqual(paths[0].read_bytes(), original)
        self.assertEqual(len(self.csv_rows()[1]), len(rows))
        self.assertEqual([row['event'] for row in rows], ['opened', 'closed'])

    def test_diagnostic_logs_do_not_invent_expiry_or_close_during_long_app_usage(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        self.clock[0] = 2
        self.server.service_actions()
        states_before = self.printed_states()
        self.assertEqual(states_before[-1]['status'], 'ACTIVE')
        self.assertEqual(states_before[-1]['current_app'], 'Books')
        self.assertFalse(states_before[-1]['expiry_enabled'])
        expected_fields = {'status', 'current_app', 'pending', 'inference_reason',
                           'state_updated_at', 'expiry_enabled', 'state_label',
                           'is_using_app', 'status_scope'}
        self.assertTrue(all(set(state) == expected_fields for state in states_before))
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        raw_before = [line for line in self.printed_lines() if '[received HTTP]' in line]
        self.assertEqual(len(raw_before), 1)
        self.assertIn("app='Books'", raw_before[0])
        self.assertIn('event=opened', raw_before[0])

        for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
            self.clock[0] = elapsed
            self.server.service_actions()
            current = self.query_state()
            self.assertEqual(current['status'], 'ACTIVE')
            self.assertEqual(current['current_app'], 'Books')
            self.assertFalse(current['is_stale'])
            self.assertIsNone(current['expires_at'])
        self.assertEqual(self.printed_states(), states_before)
        self.assertEqual([line for line in self.printed_lines() if '[received HTTP]' in line], raw_before)
        self.assertEqual(paths[0].read_bytes(), original)
        self.assertEqual([(row['app'], row['event']) for row in rows], [('Books', 'opened')])
        self.assertEqual(self.csv_rows()[1], rows)

    def test_diagnostic_raw_unknown_close_is_distinct_from_latest_opened_state(self):
        for at, app, event in ((0, 'WeChat', 'opened'), (0.4, 'Safari', 'opened'),
                               (0.6, 'unknown', 'closed')):
            self.clock[0] = at
            self.assertEqual(self.send_event(app, event)[0], 200)
        self.clock[0] = 2
        self.server.service_actions()
        raw = [line for line in self.printed_lines() if '[received HTTP]' in line]
        self.assertEqual(len(raw), 3)
        closed = [line for line in raw if "app='unknown'" in line and 'event=closed' in line]
        self.assertEqual(len(closed), 1)
        self.assertIn('raw input; not a timeout', closed[0])
        final = self.printed_states()[-1]
        self.assertEqual(final['status'], 'ACTIVE')
        self.assertEqual(final['current_app'], 'Safari')
        self.assertFalse(final['pending'])
        self.assertEqual(final['inference_reason'], 'opened_preferred_in_buffer')
        self.assertFalse(final['expiry_enabled'])
        self.assertIsNotNone(final['state_updated_at'])
        result = self.query_state()
        self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
        self.assertEqual((result['current_app'], result['status']), ('Safari', 'ACTIVE'))
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('WeChat', 'opened'), ('Safari', 'opened'), ('unknown', 'closed')])
        self.assertNotIn(TEST_KEY, '\n'.join(self.printed_lines()))
        self.assertNotIn('?key=', '\n'.join(self.printed_lines()))

    def test_background_logs_settled_app_inactive_once_without_state_queries(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        self.clock[0] = 2
        self.server.service_actions()
        self.clock[0] = 10
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        called = Event()
        original_log = self.server.log_state_if_changed

        def log_state():
            original_log()
            if self.clock[0] >= 12:
                called.set()

        # The actual serving loop must publish the settled result even if no
        # /state request or further phone event arrives to advance the tracker.
        with patch.object(self.server, 'log_state_if_changed', side_effect=log_state):
            self.clock[0] = 12
            self.assertTrue(called.wait(timeout=1), 'Service loop did not log the settled state')
        states = self.printed_states()
        left = [state for state in states if state['status'] == 'INACTIVE' and
                state['inference_reason'] == 'unknown_closed_without_new_open']
        self.assertEqual(len(left), 1)
        self.assertIsNone(left[0]['current_app'])
        self.assertFalse(left[0]['pending'])
        self.assertEqual(left[0]['inference_reason'], 'unknown_closed_without_new_open')
        self.assertFalse(left[0]['expiry_enabled'])
        for at in (12.1, 13, 20, 1800):
            self.clock[0] = at
            self.server.service_actions()
        self.assertEqual(self.printed_states(), states)
        raw = [line for line in self.printed_lines() if '[received HTTP]' in line]
        self.assertEqual(len(raw), 2)
        self.assertEqual(sum('event=closed' in line for line in raw), 1)
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['opened', 'closed'])

    def test_close_with_observed_app_preserves_raw_close_and_explicit_observation(self):
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event('\u5c0f\u7ea2\u4e66')[0], 200)
        self.settle()
        self.clock[0] = 100
        received = BASE + timedelta(seconds=100)
        with patch.object(self.module, 'utc_now', return_value=received), \
                patch.object(self.state, 'record_event', wraps=self.state.record_event) as record:
            status, _, body = self.send_event('unknown', 'closed', observed_app='\u5c0f\u7ea2\u4e66')
        self.assertEqual(status, 200, body)
        self.assertEqual(body.strip(), 'Recorded unknown: closed')
        record.assert_called_once_with('unknown', 'closed', received, observed_app='\u5c0f\u7ea2\u4e66')
        self.assertTrue(self.query_state()['pending'])
        paths, rows = self.csv_rows()
        self.assertEqual(len(paths), 1)
        self.assertEqual([(row['app'], row['event']) for row in rows],
                         [('\u5c0f\u7ea2\u4e66', 'opened'), ('unknown', 'closed'),
                          ('\u5c0f\u7ea2\u4e66', 'foreground_observed')])
        self.assertEqual(rows[-2]['received_at_utc'], rows[-1]['received_at_utc'])
        self.assertEqual(rows[-1]['received_at_utc'], received.isoformat(timespec='milliseconds'))
        self.assertEqual(rows[-1]['source'], 'iphone_shortcuts')
        result = self.settle()
        self.assertEqual((result['status'], result['current_app']), ('ACTIVE', '\u5c0f\u7ea2\u4e66'))
        self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
        self.assertEqual(result['confidence'], 'inferred')
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertIsNone(result['expires_at'])
        self.assertTrue(any("observed_app='\u5c0f\u7ea2\u4e66'" in line for line in self.printed_lines()
                            if '[received HTTP]' in line))
        self.assertNotIn(TEST_KEY, '\n'.join(self.printed_lines()))

    def test_new_open_in_same_window_wins_over_older_app_observation_in_both_orders(self):
        for observation_first in (True, False):
            with self.subTest(observation_first=observation_first):
                self.clock[0] = 0
                self.use_tracker(ttl=None)
                calls = [lambda: self.send_event('unknown', 'closed', observed_app='Old App'),
                         lambda: self.send_event('New App')]
                if not observation_first:
                    calls.reverse()
                self.assertEqual(calls[0]()[0], 200)
                self.clock[0] = 0.5
                self.assertEqual(calls[1]()[0], 200)
                result = self.settle()
                self.assertEqual((result['status'], result['current_app']), ('ACTIVE', 'New App'))
                self.assertEqual(result['confidence'], 'inferred')

    def test_absent_empty_or_unknown_observation_uses_legacy_close_only_behavior(self):
        for observed_app in (None, '', '   ', 'unknown', ' UnKnOwN '):
            with self.subTest(observed_app=observed_app):
                self.clock[0] = 0
                self.use_tracker(ttl=None)
                count_before = len(self.csv_rows()[1])
                self.assertEqual(self.send_event('unknown', 'closed', observed_app=observed_app)[0], 200)
                result = self.settle()
                self.assertEqual(result['status'], 'INACTIVE')
                self.assertIsNone(result['current_app'])
                rows = self.csv_rows()[1]
                self.assertEqual(len(rows), count_before + 1)
                self.assertEqual((rows[-1]['app'], rows[-1]['event']), ('unknown', 'closed'))

    def test_observation_requires_closed_and_a_valid_app_name_before_any_side_effect(self):
        before = self.query_state()
        for app, event, observation in (
                ('Maps', 'opened', 'Maps'),
                ('unknown', 'closed', 'A' * 81),
                ('unknown', 'closed', 'Bad\nName'),
                ('unknown', 'closed', 'Bad\rName'),
                ('unknown', 'closed', 'Bad\x00Name')):
            with self.subTest(event=event, observation=repr(observation)):
                self.assertEqual(self.send_event(app, event, observed_app=observation)[0], 400)
                self.assertEqual(self.query_state(), before)
                self.assertFalse(self.directory.exists())

    def test_observation_requests_keep_existing_authentication_checks(self):
        before = self.query_state()
        for key in (None, 'wrong-test-key'):
            with self.subTest(key=key):
                self.assertEqual(self.send_event('unknown', 'closed', observed_app='Maps', key=key)[0], 403)
                self.assertFalse(self.directory.exists())
                self.assertEqual(self.query_state(), before)

    def test_duplicate_compound_requests_save_each_pair_without_reopening_state_buffer(self):
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
        pending_until = self.query_state()['pending_until']
        self.clock[0] = 0.8
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
        self.assertEqual(self.query_state()['pending_until'], pending_until)
        self.clock[0] = 2
        active = self.query_state()
        self.assertEqual((active['status'], active['current_app']), ('ACTIVE', 'Books'))
        self.clock[0] = 3
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
        result = self.query_state()
        self.assertFalse(result['pending'])
        self.assertEqual(result['state_updated_at'], active['state_updated_at'])
        self.assertEqual(result['current_app'], 'Books')
        self.assertTrue(result['last_event_duplicate'])
        self.assertEqual(result['duplicate_events_ignored_for_state'], 2)
        self.assertEqual([(row['app'], row['event']) for row in self.csv_rows()[1]],
                         [('unknown', 'closed'), ('Books', 'foreground_observed')] * 3)

    def test_compound_request_preserves_existing_bytes_and_keeps_each_pair_on_utc_date(self):
        self.directory.mkdir()
        old_path = self.directory / 'phone_activity_2026-11-09.csv'
        with old_path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.module.FIELDS)
            writer.writerow(['2026-11-09T10:00:00.000+00:00', 'iphone_shortcuts', 'Old App', 'opened'])
        original = old_path.read_bytes()
        stamps = [datetime(2026, 11, 9, 23, 59, 59, 999000, tzinfo=timezone.utc),
                  datetime(2026, 11, 10, tzinfo=timezone.utc)]
        with patch.object(self.module, 'utc_now', side_effect=stamps):
            for observed_app in ('Books', 'Maps'):
                self.assertEqual(self.send_event('unknown', 'closed', observed_app=observed_app)[0], 200)
        paths, rows = self.csv_rows()
        self.assertEqual([path.name for path in paths],
                         ['phone_activity_2026-11-09.csv', 'phone_activity_2026-11-10.csv'])
        self.assertTrue(old_path.read_bytes().startswith(original))
        self.assertEqual(len(rows), 5)
        self.assertEqual([(row['app'], row['event']) for row in rows[1:]],
                         [('unknown', 'closed'), ('Books', 'foreground_observed'),
                          ('unknown', 'closed'), ('Maps', 'foreground_observed')])
        for pair, stamp in ((rows[1:3], stamps[0]), (rows[3:5], stamps[1])):
            self.assertTrue(all(row['received_at_utc'] == stamp.isoformat(timespec='milliseconds') for row in pair))
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)

    def test_compound_storage_failure_does_not_update_state(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.settle()
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        blocked = Path(self.temporary.name) / 'not_a_directory'
        blocked.write_bytes(b'Synthetic path collision')
        self.server.data_folder = blocked
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Maps')[0], 500)
        self.assertEqual(self.query_state(), before)
        self.assertEqual(paths[0].read_bytes(), original)

    def test_concurrent_compound_requests_keep_csv_pairs_adjacent_with_one_header(self):
        apps = ['Synthetic observed App ' + str(index) for index in range(16)]
        sequence = itertools.count()
        with patch.object(self.module, 'utc_now', side_effect=lambda: BASE + timedelta(milliseconds=next(sequence))):
            with ThreadPoolExecutor(max_workers=6) as workers:
                statuses = list(workers.map(
                    lambda app: self.send_event('unknown', 'closed', observed_app=app)[0], apps))
        self.assertEqual(statuses, [200] * len(apps))
        paths, rows = self.csv_rows()
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(rows), 2 * len(apps))
        observed = []
        for index in range(0, len(rows), 2):
            closed, observation = rows[index:index + 2]
            self.assertEqual((closed['app'], closed['event']), ('unknown', 'closed'))
            self.assertEqual(observation['event'], 'foreground_observed')
            self.assertEqual(closed['received_at_utc'], observation['received_at_utc'])
            observed.append(observation['app'])
        self.assertEqual(set(observed), set(apps))
        with paths[0].open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)

    def test_service_loop_publishes_observation_without_state_requests(self):
        self.assertEqual(self.send_event('unknown', 'closed', observed_app='Books')[0], 200)
        called = Event()
        original_log = self.server.log_state_if_changed

        def log_state():
            original_log()
            if self.clock[0] >= 2:
                called.set()

        with patch.object(self.server, 'log_state_if_changed', side_effect=log_state):
            self.clock[0] = 2
            self.assertTrue(called.wait(timeout=1), 'Service loop did not publish the App observation')
        final = self.printed_states()[-1]
        self.assertEqual((final['status'], final['current_app']), ('ACTIVE', 'Books'))
        self.assertFalse(final['pending'])
        self.assertFalse(final['expiry_enabled'])
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['closed', 'foreground_observed'])

    def test_positive_evidence_ttl_is_rejected_and_time_alone_does_not_change_app_state(self):
        for ttl in (0.001, 1, 5, 300, 86400):
            with self.subTest(ttl=ttl):
                with self.assertRaises(ValueError):
                    self.module.PhoneActivityState(ttl_seconds=ttl, clock=lambda: self.clock[0])
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.settle()
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        self.clock[0] = 3 * 86400
        after = self.query_state()
        self.assertEqual(after['current_app'], 'Books')
        self.assertEqual(after['status'], 'ACTIVE')
        self.assertFalse(after['is_stale'])
        self.assertEqual(after['last_event'], 'opened')
        self.assertEqual(after['last_known_app'], 'Books')
        self.assertEqual(after['screen_state'], 'UNKNOWN')
        self.assertEqual(after['last_updated'], before['last_updated'])
        self.assertEqual(after['state_updated_at'], before['state_updated_at'])
        self.assertIsNone(after['expires_at'])
        self.assertEqual(paths[0].read_bytes(), original)
        self.assertEqual(len(rows), 1)

    def test_duplicate_raw_events_all_saved_without_extending_internal_buffer(self):
        self.use_tracker()
        with patch.object(self.module, 'utc_now', side_effect=[BASE, BASE + timedelta(seconds=1.9),
                                                             BASE + timedelta(seconds=3)]):
            self.assertEqual(self.send_event('Maps')[0], 200)
            self.clock[0] = 1.9
            self.assertEqual(self.send_event('Maps')[0], 200)
            self.clock[0] = 2
            opened = self.query_state()
            self.assertEqual(opened['current_app'], 'Maps')
            self.assertFalse(opened['pending'])
            self.clock[0] = 3
            self.assertEqual(self.send_event('Maps')[0], 200)
        duplicate = self.query_state()
        self.assertEqual(duplicate['current_app'], 'Maps')
        self.assertEqual(duplicate['state_updated_at'], opened['state_updated_at'])
        self.assertEqual(duplicate['expires_at'], opened['expires_at'])
        self.assertEqual(duplicate['last_updated'], '2026-11-09T12:00:03.000+00:00')
        self.clock[0] = 5
        self.assertEqual(self.query_state()['status'], 'ACTIVE')
        rows = self.csv_rows()[1]
        self.assertEqual(len(rows), 3)
        self.assertEqual([row['event'] for row in rows], ['opened'] * 3)

    def test_legacy_query_key_still_accepts_shortcuts_events_and_state(self):
        self.assertEqual(self.send_event('Maps', bearer=False)[0], 200)
        self.clock[0] = 2
        self.assertEqual(self.query_state(bearer=False)['current_app'], 'Maps')

    def test_wrong_header_never_falls_back_to_a_correct_query_key(self):
        initial = self.query_state()
        status, _, body = self.request('/state', params={'key': TEST_KEY}, key='wrong-header-key')
        self.assertEqual(status, 403)
        self.assertNotIn(TEST_KEY, body)
        self.assertEqual(self.request('/state', key='\u9519\u8bef\u5bc6\u94a5', bearer=False)[0], 403)
        self.assertEqual(self.query_state(), initial)

    def test_invalid_parameters_do_not_write_or_update_state(self):
        initial = self.query_state()
        invalid = ({'app': '', 'event': 'opened'},
                   {'app': 'A' * 81, 'event': 'opened'},
                   {'app': 'Bad\nName', 'event': 'opened'},
                   {'app': 'Bad\x00Name', 'event': 'closed'},
                   {'app': 'unknown', 'event': 'opened'},
                   {'app': 'UNKNOWN', 'event': 'opened'},
                   {'app': 'WeChat', 'event': 'unknown'},
                   {'app': 'WeChat', 'event': 'inactive'},
                   {'app': 'WeChat', 'event': 'INACTIVE', 'status': 'INACTIVE'},
                   {'status': 'INACTIVE', 'confirmed_by_user': 'true'},
                   {'app': 'WeChat'}, {'event': 'opened'})
        for values in invalid:
            with self.subTest(values=values):
                self.assertEqual(self.request('/event', params=values)[0], 400)
        self.assertEqual(self.query_state(), initial)
        self.assertFalse(self.directory.exists())

    def test_unverified_inactive_inputs_cannot_overwrite_state_or_raw_csv(self):
        self.assertEqual(self.send_event('Maps')[0], 200)
        before = self.settle()
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        for values in ({'app': 'Maps', 'event': 'inactive'},
                       {'app': 'Maps', 'event': 'locked'},
                       {'app': 'Maps', 'event': 'screen_off'},
                       {'app': 'Maps', 'event': 'idle', 'status': 'INACTIVE'},
                       {'status': 'INACTIVE', 'source': 'user_confirmation',
                        'confirmed_by_user': 'true'}):
            with self.subTest(values=values):
                self.assertEqual(self.request('/event', params=values)[0], 400)
                self.assertEqual(self.query_state(), before)
                self.assertEqual(paths[0].read_bytes(), original)
        for route in ('/state', '/inactive', '/confirm_inactive'):
            status, _, body = self.request(route, params={
                'status': 'INACTIVE', 'screen_state': 'OFF', 'app_state': 'APP_LEFT',
                'last_known_app': 'Forged App', 'confirmed_by_user': 'true'})
            self.assertIn(status, (200, 404))
            if status == 200:
                result = json.loads(body)
                self.assertEqual(result['status'], 'ACTIVE')
                self.assertEqual(result['last_known_app'], 'Maps')
                self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertEqual(paths[0].read_bytes(), original)

    def test_extra_status_fields_are_never_trusted_as_phone_inactivity_evidence(self):
        status, _, body = self.request('/event', params={
            'app': 'Maps', 'event': 'opened', 'status': 'INACTIVE',
            'source': 'user_confirmation', 'screen_state': 'OFF',
            'app_state': 'APP_LEFT', 'last_known_app': 'Forged App',
            'is_using_app': 'false', 'state_label': 'Forged label', 'status_scope': 'phone',
            'confirmed_by_user': 'true'})
        self.assertEqual(status, 200, body)
        result = self.settle()
        self.assertEqual(result['status'], 'ACTIVE')
        self.assertEqual(result['source'], 'iphone_shortcuts')
        self.assertEqual(result['app_state'], 'ACTIVE')
        self.assertEqual(result['last_known_app'], 'Maps')
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertTrue(result['is_inferred'])
        self.assertEqual([row['event'] for row in self.csv_rows()[1]], ['opened'])

    def test_every_raw_event_and_receipt_time_remain_in_order_across_utc_dates(self):
        events = [('Maps', 'opened'), ('Maps', 'opened'), ('unknown', 'closed'),
                  ('Safari', 'opened'), ('unknown', 'closed')]
        timestamps = [datetime(2026, 11, 9, 23, 59, 58, tzinfo=timezone.utc)
                      + timedelta(seconds=index) for index in range(len(events))]
        with patch.object(self.module, 'utc_now', side_effect=timestamps):
            for index, (app, event) in enumerate(events):
                self.clock[0] = index * 0.1
                self.assertEqual(self.send_event(app, event)[0], 200)
        paths, rows = self.csv_rows()
        self.assertEqual([path.name for path in paths],
                         ['phone_activity_2026-11-09.csv', 'phone_activity_2026-11-10.csv'])
        self.assertEqual([(row['app'], row['event']) for row in rows], events)
        self.assertEqual([datetime.fromisoformat(row['received_at_utc']) for row in rows], timestamps)
        self.assertTrue(all(row['source'] == 'iphone_shortcuts' for row in rows))
        self.assertEqual(self.settle()['current_app'], 'Safari')

    def test_existing_csv_bytes_and_history_are_preserved_when_appending(self):
        self.directory.mkdir()
        today = self.directory / 'phone_activity_2026-11-09.csv'
        with today.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.module.FIELDS)
            writer.writerow(['2026-11-09T00:00:00.000+00:00', 'iphone_shortcuts', 'Old App', 'opened'])
        original = today.read_bytes()
        history = self.directory / 'phone_activity_2026-11-08.csv'
        history.write_bytes(original)
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.assertEqual(self.send_event('Maps')[0], 200)
        self.assertTrue(today.read_bytes().startswith(original))
        self.assertEqual(history.read_bytes(), original)
        self.assertEqual([row['app'] for row in self.csv_rows()[1]], ['Old App', 'Old App', 'Maps'])

    def test_storage_failure_does_not_publish_an_unrecorded_state(self):
        self.assertEqual(self.send_event('Maps')[0], 200)
        before = self.settle()
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        blocked = Path(self.temporary.name) / 'not_a_directory'
        blocked.write_bytes(b'Synthetic path collision')
        self.server.data_folder = blocked
        self.assertEqual(self.send_event('Unrecorded App')[0], 500)
        self.assertEqual(self.query_state(), before)
        self.assertEqual(paths[0].read_bytes(), original)
        self.assertEqual(len(rows), 1)

    def test_concurrent_events_preserve_one_header_and_match_latest_receipt(self):
        apps = ['Synthetic App ' + str(index) for index in range(24)]
        sequence = itertools.count()
        with patch.object(self.module, 'utc_now', side_effect=lambda: BASE + timedelta(milliseconds=next(sequence))):
            with ThreadPoolExecutor(max_workers=6) as workers:
                statuses = list(workers.map(lambda app: self.send_event(app)[0], apps))
        self.assertEqual(statuses, [200] * len(apps))
        paths, rows = self.csv_rows()
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(rows), len(apps))
        self.assertEqual({row['app'] for row in rows}, set(apps))
        with paths[0].open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)
        result = self.settle()
        self.assertEqual(result['current_app'], rows[-1]['app'])
        self.assertEqual(result['last_app'], rows[-1]['app'])
        self.assertEqual(result['last_updated'], rows[-1]['received_at_utc'])

    def test_queries_neither_renew_state_nor_add_rows_or_echo_request_urls(self):
        self.use_tracker()
        self.assertEqual(self.send_event('Maps', bearer=False)[0], 200)
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        initial = self.settle()
        for age in (2, 3, 4):
            self.clock[0] = age
            result = self.query_state(bearer=False)
            self.assertNotIn('url', result)
            self.assertEqual(result['status'], 'ACTIVE')
            self.assertEqual(result['state_age_seconds'], age)
            self.assertEqual(result['state_updated_at'], initial['state_updated_at'])
            self.assertEqual(result['expires_at'], initial['expires_at'])
            self.assertEqual(result['last_updated'], initial['last_updated'])
        self.clock[0] = 5
        self.assertEqual(self.query_state()['status'], 'ACTIVE')
        self.assertEqual(paths[0].read_bytes(), original)
        logs = ' '.join(str(call) for call in self.print_mock.call_args_list)
        self.assertNotIn(TEST_KEY, logs)
        self.assertNotIn('?key=', logs)
        self.assertNotIn('/state?', logs)

    def test_unknown_route_does_not_mutate_state(self):
        before = self.query_state()
        self.assertEqual(self.request('/not-a-route')[0], 404)
        self.assertEqual(self.query_state(), before)
        self.assertFalse(self.directory.exists())

    def test_key_loader_preserves_existing_key_and_rejects_an_empty_key(self):
        key_file = Path(self.temporary.name) / '.test_phone_key'
        key_file.write_text('  ONLY_A_SYNTHETIC_TEST_KEY  \n', encoding='utf-8')
        original = key_file.read_bytes()
        self.assertEqual(self.module.load_access_key(key_file), 'ONLY_A_SYNTHETIC_TEST_KEY')
        self.assertEqual(key_file.read_bytes(), original)
        key_file.write_text(' \n', encoding='utf-8')
        empty_original = key_file.read_bytes()
        with self.assertRaises(RuntimeError):
            self.module.load_access_key(key_file)
        self.assertEqual(key_file.read_bytes(), empty_original)

    def test_help_exits_before_loading_a_key_or_binding_a_server(self):
        with patch.object(sys, 'argv', ['phone_event_server.py', '--help']), \
                patch.object(self.module, 'load_access_key', side_effect=AssertionError('Help must not read a key')), \
                patch.object(self.module, 'PhoneEventServer', side_effect=AssertionError('Help must not start a server')), \
                patch('sys.stdout', new_callable=io.StringIO) as output:
            with self.assertRaises(SystemExit) as stopped:
                self.module.main()
        self.assertEqual(stopped.exception.code, 0)
        self.assertIn('--state-ttl-seconds', output.getvalue())
        self.assertIn('--event-buffer-seconds', output.getvalue())
        self.assertIn('--debug', output.getvalue())
        self.assertIn('disables expiry', output.getvalue())

    def test_cli_debug_switch_controls_startup_detail_and_forces_initial_state_output(self):
        for arguments, debug in (([], False), (['--debug'], True)):
            with self.subTest(debug=debug):
                with patch.object(self.server, 'service_actions'), \
                        patch.object(sys, 'argv', ['phone_event_server.py', *arguments]), \
                        patch.object(self.module, 'load_access_key', return_value=TEST_KEY), \
                        patch.object(self.module, 'PhoneEventServer') as server_type:
                    self.print_mock.reset_mock()
                    server_type.return_value.serve_forever.side_effect = KeyboardInterrupt
                    self.module.main()
                self.assertIs(server_type.call_args.kwargs['debug'], debug)
                server_type.return_value.log_state_if_changed.assert_called_once_with()
                server_type.return_value.server_close.assert_called_once_with()
                lines = self.printed_lines()
                if debug:
                    self.assertTrue(any('Listening on port' in line for line in lines))
                    self.assertTrue(any('Data folder:' in line for line in lines))
                else:
                    self.assertEqual(lines[0], 'FocusBuddy \u624b\u673a\u91c7\u96c6\u5df2\u542f\u52a8\uff08UTC\uff1bCtrl+C \u505c\u6b62\uff09')
                    self.assertFalse(any('Data folder:' in line or 'Listening on port' in line
                                         or '[state]' in line or '[received HTTP]' in line for line in lines))
                self.assertNotIn(TEST_KEY, '\n'.join(lines))

    def test_cli_disables_default_expiry_and_keeps_configurable_buffer(self):
        for arguments, ttl, buffer in (([], None, 0),
                                       (['--state-ttl-seconds', '0'], None, 0),
                                       (['--event-buffer-seconds', '0'], None, 0),
                                       (['--state-ttl-seconds', '0', '--event-buffer-seconds', '0.5'], None, 0.5),
                                       (['--event-buffer-seconds', '60'], None, 60)):
            with self.subTest(arguments=arguments):
                with patch.object(sys, 'argv', ['phone_event_server.py', *arguments]), \
                        patch.object(self.module, 'load_access_key', return_value=TEST_KEY), \
                        patch.object(self.module, 'PhoneEventServer') as server_type:
                    server_type.return_value.serve_forever.side_effect = KeyboardInterrupt
                    self.module.main()
                tracker = server_type.call_args.kwargs['state']
                self.assertEqual(tracker.snapshot()['ttl_seconds'], ttl)
                self.assertEqual(tracker.snapshot()['buffer_seconds'], buffer)
                self.assertFalse(server_type.call_args.kwargs['debug'])
                server_type.return_value.server_close.assert_called_once_with()

    def test_invalid_cli_configuration_fails_before_reading_key_or_binding(self):
        for flag, values in (('--state-ttl-seconds', ('-1', 'nan', 'inf', '0.001', '1', '5', '300', '86400', '86401')),
                             ('--event-buffer-seconds', ('-1', 'nan', 'inf', '60.001'))):
            for value in values:
                with self.subTest(flag=flag, value=value):
                    with patch.object(sys, 'argv', ['phone_event_server.py', flag, value]), \
                            patch.object(self.module, 'load_access_key', side_effect=AssertionError('Invalid input must not read a key')), \
                            patch.object(self.module, 'PhoneEventServer', side_effect=AssertionError('Invalid input must not bind')), \
                            patch('sys.stderr', new_callable=io.StringIO):
                        with self.assertRaises(SystemExit) as stopped:
                            self.module.main()
                    self.assertEqual(stopped.exception.code, 2)

    def test_missing_key_is_generated_once_and_then_preserved(self):
        key_file = Path(self.temporary.name) / '.new_test_phone_key'
        with patch.object(self.module.secrets, 'token_urlsafe', return_value='NEW_SYNTHETIC_KEY') as generate:
            self.assertEqual(self.module.load_access_key(key_file), 'NEW_SYNTHETIC_KEY')
            original = key_file.read_bytes()
            self.assertEqual(self.module.load_access_key(key_file), 'NEW_SYNTHETIC_KEY')
        generate.assert_called_once_with(24)
        self.assertEqual(key_file.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
