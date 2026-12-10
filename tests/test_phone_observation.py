"""Guarded native observations with synthetic credentials and temporary storage."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from threading import Event, Thread
import unittest
from unittest.mock import patch
import urllib.error
from urllib.parse import urlencode
import urllib.request


PHONE_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'Phone'
TEST_KEY = 'SYNTHETIC_OBSERVATION_TEST_KEY'
BASE = datetime(2026, 11, 9, 12, tzinfo=timezone.utc)
OBSERVATION_SOURCE = 'iphone_shortcuts_observation'
IGNORED_SOURCE = 'iphone_shortcuts_observation_ignored'


class PhoneObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            'focusbuddy_phone_observation_test', PHONE_DIR / 'phone_event_server.py')
        cls.module = importlib.util.module_from_spec(spec)
        with patch.object(sys, 'path', [str(PHONE_DIR), *sys.path]), \
                patch.object(Path, 'read_text', side_effect=AssertionError('Do not read a real key')), \
                patch.object(Path, 'write_text', side_effect=AssertionError('Do not create a real key')):
            spec.loader.exec_module(cls.module)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_observation_test_')
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / 'phone_data'
        self.clock = [0.0]
        self.state = self.module.PhoneActivityState(clock=lambda: self.clock[0])
        self.print_patch = patch('builtins.print')
        self.print_mock = self.print_patch.start()
        self.addCleanup(self.print_patch.stop)
        self.server = self.module.PhoneEventServer(
            ('127.0.0.1', 0), access_key=TEST_KEY, state=self.state, data_folder=self.directory)
        self.thread = Thread(target=self.server.serve_forever,
                             kwargs={'poll_interval': 0.02}, daemon=True)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())

    def request(self, route='/state', *, params=None, key=TEST_KEY, bearer=True):
        values = list(params.items()) if isinstance(params, dict) else list(params or ())
        headers = {}
        if key is not None:
            if bearer:
                headers['Authorization'] = 'Bearer ' + key
            else:
                values.append(('key', key))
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

    def query_state(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200, body)
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertNotIn(TEST_KEY, body)
        return json.loads(body)

    def send_event(self, app='Books', event='opened', **extra):
        return self.request('/event', params={'app': app, 'event': event, **extra})

    def observe(self, app, guard, **options):
        return self.request('/observation', params={
            'app': app, 'device_locked': 'false', 'observation_guard': guard}, **options)

    def accepted_observation(self, app, guard, *, applied=True, **options):
        status, headers, body = self.observe(app, guard, **options)
        self.assertEqual(status, 200, body)
        self.assertTrue(headers['Content-Type'].startswith('application/json'))
        self.assertEqual(headers['Cache-Control'], 'no-store')
        self.assertEqual(json.loads(body), {
            'recorded': True, 'applied': applied,
            'reason': 'foreground_observed' if applied else 'stale_observation_guard'})

    def csv_rows(self):
        paths = sorted(self.directory.glob('phone_activity_*.csv'))
        rows = []
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                reader = csv.DictReader(stream)
                self.assertEqual(reader.fieldnames, self.module.FIELDS)
                rows.extend(reader)
        return paths, rows

    def printed_lines(self):
        return [' '.join(str(value) for value in call.args)
                for call in self.print_mock.call_args_list]

    def assert_observation_rows(self, rows, app, source):
        self.assertEqual([(row['source'], row['app'], row['event']) for row in rows], [
            (source, app, 'foreground_observed'), (source, 'unknown', 'device_unlocked')])
        self.assertEqual(rows[0]['received_at_utc'], rows[1]['received_at_utc'])

    def test_fresh_unlock_observation_recovers_named_app_without_fabricating_events(self):
        self.assertEqual(self.send_event('unknown', 'closed', device_locked='true')[0], 200)
        locked = self.query_state()
        self.assertIs(locked['device_locked'], True)
        self.assertEqual(locked['status'], 'INACTIVE')
        with patch.object(self.state, 'record_event', wraps=self.state.record_event) as raw_event:
            self.accepted_observation('Maps', locked['observation_guard'])
        raw_event.assert_not_called()
        active = self.query_state()
        self.assertEqual((active['status'], active['current_app']), ('ACTIVE', 'Maps'))
        self.assertIs(active['device_locked'], False)
        self.assertEqual(active['source'], OBSERVATION_SOURCE)
        self.assertEqual(active['last_event'], 'foreground_observed')
        self.assertFalse(active['pending'])
        self.assertNotEqual(active['observation_guard'], locked['observation_guard'])
        self.assert_observation_rows(self.csv_rows()[1][-2:], 'Maps', OBSERVATION_SOURCE)

    def test_explicit_no_app_observation_is_immediate_inactive_and_does_not_expire(self):
        self.accepted_observation('Books', self.query_state()['observation_guard'])
        self.accepted_observation('unknown', self.query_state()['observation_guard'])
        inactive = self.query_state()
        self.assertEqual((inactive['status'], inactive['current_app']), ('INACTIVE', None))
        self.assertIs(inactive['device_locked'], False)
        self.assertEqual(inactive['last_event'], 'foreground_observed')
        paths, rows = self.csv_rows()
        original = paths[0].read_bytes()
        self.assert_observation_rows(rows[-2:], 'unknown', OBSERVATION_SOURCE)
        self.clock[0] = 3 * 86400
        later = self.query_state()
        for name in ('status', 'current_app', 'state_updated_at', 'last_updated', 'observation_guard'):
            self.assertEqual(later[name], inactive[name])
        self.assertIsNone(later['ttl_seconds'])
        self.assertIsNone(later['expires_at'])
        self.assertFalse(later['is_stale'])
        self.assertEqual(paths[0].read_bytes(), original)

    def test_active_observation_has_no_ttl_and_state_reads_do_not_consume_guard(self):
        initial = self.query_state()
        self.assertIsInstance(initial['observation_guard'], str)
        self.assertTrue(initial['observation_guard'])
        self.assertEqual(self.query_state()['observation_guard'], initial['observation_guard'])
        self.accepted_observation('Books', initial['observation_guard'])
        before = self.query_state()
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        self.clock[0] = 30 * 86400
        self.server.service_actions()
        after = self.query_state()
        self.assertEqual((after['status'], after['current_app']), ('ACTIVE', 'Books'))
        for name in ('observation_guard', 'state_updated_at', 'last_updated', 'source'):
            self.assertEqual(after[name], before[name])
        self.assertIsNone(after['ttl_seconds'])
        self.assertIsNone(after['expires_at'])
        self.assertFalse(after['is_stale'])
        self.assertEqual(paths[0].read_bytes(), original)

    def test_any_new_raw_event_invalidates_guard_even_duplicates_at_identical_times(self):
        for app, event, extra in (('Books', 'opened', {}), ('Maps', 'opened', {}),
                                  ('unknown', 'closed', {'device_locked': 'true'})):
            with self.subTest(app=app, event=event, extra=extra):
                self.state = self.module.PhoneActivityState(clock=lambda: self.clock[0])
                self.server.state = self.state
                with patch.object(self.module, 'utc_now', return_value=BASE):
                    self.assertEqual(self.send_event('Books')[0], 200)
                    sampled_guard = self.query_state()['observation_guard']
                    self.assertEqual(self.send_event(app, event, **extra)[0], 200)
                    newer = self.query_state()
                    self.assertNotEqual(newer['observation_guard'], sampled_guard)
                    self.accepted_observation('Stale App', sampled_guard, applied=False)
                self.assertEqual(self.query_state(), newer)
                self.assert_observation_rows(self.csv_rows()[1][-2:], 'Stale App', IGNORED_SOURCE)

    def test_guard_is_single_use_and_ignored_observations_do_not_invalidate_fresh_guard(self):
        guard = self.query_state()['observation_guard']
        self.accepted_observation('Books', guard)
        fresh = self.query_state()
        self.accepted_observation('Stale App', guard, applied=False)
        self.accepted_observation('unknown', guard, applied=False)
        self.assertEqual(self.query_state(), fresh)
        self.accepted_observation('Maps', fresh['observation_guard'])
        self.assertEqual(self.query_state()['current_app'], 'Maps')
        rows = self.csv_rows()[1]
        self.assertEqual([row['source'] for row in rows],
                         [OBSERVATION_SOURCE] * 2 + [IGNORED_SOURCE] * 4 + [OBSERVATION_SOURCE] * 2)

    def test_guard_from_before_receiver_restart_never_matches_fresh_tracker(self):
        guard = self.query_state()['observation_guard']
        self.state = self.module.PhoneActivityState(clock=lambda: self.clock[0])
        self.server.state = self.state
        restarted = self.query_state()
        self.assertNotEqual(restarted['observation_guard'], guard)
        self.accepted_observation('Old Session App', guard, applied=False)
        self.assertEqual(self.query_state(), restarted)
        self.assert_observation_rows(self.csv_rows()[1], 'Old Session App', IGNORED_SOURCE)

    def test_observation_clears_pending_events_so_buffer_cannot_restore_old_app(self):
        self.state = self.module.PhoneActivityState(buffer_seconds=2, clock=lambda: self.clock[0])
        self.server.state = self.state
        self.assertEqual(self.send_event('Old App')[0], 200)
        self.assertEqual(self.send_event('unknown', 'closed')[0], 200)
        pending = self.query_state()
        self.assertTrue(pending['pending'])
        self.accepted_observation('Maps', pending['observation_guard'])
        self.assertEqual(self.query_state()['current_app'], 'Maps')
        self.assertFalse(self.query_state()['pending'])
        self.clock[0] = 10
        self.server.service_actions()
        settled = self.query_state()
        self.assertEqual((settled['status'], settled['current_app']), ('ACTIVE', 'Maps'))
        self.assertEqual(settled['source'], OBSERVATION_SOURCE)
        self.assertFalse(settled['pending'])

    def test_observation_authentication_matches_state_including_legacy_query_key(self):
        self.assertEqual(self.request('/health', key=None)[0], 200)
        before = self.query_state()
        values = {'app': 'Maps', 'device_locked': 'false',
                  'observation_guard': before['observation_guard']}
        for key in (None, 'WRONG_SYNTHETIC_KEY'):
            self.assertEqual(self.request('/observation', params=values, key=key)[0], 403)
        self.assertEqual(self.request('/observation', params={**values, 'key': TEST_KEY},
                                      key='WRONG_HEADER')[0], 403)
        self.assertEqual(self.query_state(), before)
        self.assertFalse(self.directory.exists())
        self.accepted_observation('Maps', before['observation_guard'], bearer=False)

    def test_invalid_or_repeated_observation_parameters_cannot_write_or_consume_guard(self):
        before = self.query_state()
        valid = {'app': 'Maps', 'device_locked': 'false',
                 'observation_guard': before['observation_guard']}
        invalid = []
        for name in valid:
            invalid.append({key: value for key, value in valid.items() if key != name})
            invalid.append({**valid, name: ''})
            invalid.append([*valid.items(), (name, valid[name])])
        invalid.extend({**valid, 'app': app} for app in (
            ' ', 'A' * 81, 'Bad\nName', 'Bad\x00Name', 'Bad\tName', 'Bad\x7fName'))
        invalid.extend({**valid, 'device_locked': value} for value in ('true', '1', 'yes', 'nan', 'auto'))
        invalid.extend({**valid, 'observation_guard': guard} for guard in (
            ' ', 'G' * 257, 'Bad\nGuard', 'Bad\tGuard', 'Bad\x7fGuard'))
        for values in invalid:
            with self.subTest(values=values):
                self.assertEqual(self.request('/observation', params=values)[0], 400)
                self.assertEqual(self.query_state(), before)
        self.assertFalse(self.directory.exists())
        self.accepted_observation('Maps', before['observation_guard'])

    def test_invalid_raw_event_does_not_spend_observation_guard(self):
        before = self.query_state()
        self.assertEqual(self.send_event('unknown')[0], 400)
        self.assertEqual(self.query_state(), before)
        self.accepted_observation('Maps', before['observation_guard'])

    def test_storage_failure_preserves_state_and_guard_then_same_guard_can_retry(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.query_state()
        paths, _ = self.csv_rows()
        original = paths[0].read_bytes()
        blocked = Path(self.temporary.name) / 'not_a_directory'
        blocked.write_bytes(b'Synthetic path collision')
        self.server.data_folder = blocked
        status, _, body = self.observe('Unrecorded App', before['observation_guard'])
        self.assertEqual(status, 500, body)
        self.assertEqual(self.query_state(), before)
        self.assertEqual(paths[0].read_bytes(), original)
        self.server.data_folder = self.directory
        self.accepted_observation('Maps', before['observation_guard'])

    def test_csv_is_flushed_and_synced_before_observation_state_is_published(self):
        before = self.query_state()
        real_fsync = self.module.os.fsync
        persisted = []

        def inspect_then_sync(descriptor):
            self.assertEqual(self.state.snapshot(), before)
            rows = self.csv_rows()[1]
            self.assert_observation_rows(rows, 'Maps', OBSERVATION_SOURCE)
            persisted.append(descriptor)
            real_fsync(descriptor)

        with patch.object(self.module.os, 'fsync', side_effect=inspect_then_sync):
            self.accepted_observation('Maps', before['observation_guard'])
        self.assertEqual(len(persisted), 1)
        self.assertEqual(self.query_state()['current_app'], 'Maps')

    def test_fsync_failure_does_not_publish_observation_or_spend_its_guard(self):
        self.assertEqual(self.send_event('Books')[0], 200)
        before = self.query_state()
        with patch.object(self.module.os, 'fsync', side_effect=OSError('Synthetic fsync failure')):
            self.assertEqual(self.observe('Unconfirmed App', before['observation_guard'])[0], 500)
        self.assertEqual(self.query_state(), before)
        self.accepted_observation('Maps', before['observation_guard'])

    def test_persistence_callback_sees_old_state_and_exception_is_atomic(self):
        before = self.state.snapshot()
        calls = []

        def fail_to_persist(source):
            calls.append(source)
            self.assertEqual(self.state.snapshot(), before)
            raise OSError('Synthetic persistence failure')

        with self.assertRaises(OSError):
            self.state.record_observation('Maps', BASE, device_locked=False,
                                          observation_guard=before['observation_guard'],
                                          persist=fail_to_persist)
        self.assertEqual(calls, [OBSERVATION_SOURCE])
        self.assertEqual(self.state.snapshot(), before)
        result = self.state.record_observation('Maps', BASE, device_locked=False,
                                               observation_guard=before['observation_guard'])
        self.assertIs(result['applied'], True)
        self.assertEqual(self.state.snapshot()['current_app'], 'Maps')

    def test_persistence_and_publish_hold_lock_against_newer_raw_event(self):
        before = self.state.snapshot()
        persisting = Event()
        finish_persistence = Event()
        raw_started = Event()
        raw_done = Event()
        outcomes = []

        def persist(source):
            self.assertEqual(source, OBSERVATION_SOURCE)
            self.assertEqual(self.state.snapshot(), before)
            persisting.set()
            if not finish_persistence.wait(timeout=3):
                raise AssertionError('Test did not release persistence callback')

        def observation():
            outcomes.append(self.state.record_observation(
                'Sampled App', BASE, device_locked=False,
                observation_guard=before['observation_guard'], persist=persist))

        def raw_event():
            raw_started.set()
            self.state.record_event('Newer App', 'opened', BASE)
            raw_done.set()

        first = Thread(target=observation, daemon=True)
        second = Thread(target=raw_event, daemon=True)
        try:
            first.start()
            self.assertTrue(persisting.wait(timeout=3))
            second.start()
            self.assertTrue(raw_started.wait(timeout=3))
            self.assertFalse(raw_done.wait(timeout=0.1), 'Raw event bypassed the persistence lock')
        finally:
            finish_persistence.set()
            first.join(timeout=3)
            if second.ident is not None:
                second.join(timeout=3)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        self.assertEqual(len(outcomes), 1)
        self.assertIs(outcomes[0]['applied'], True)
        self.assertTrue(raw_done.is_set())
        self.assertEqual(self.state.snapshot()['current_app'], 'Newer App')

    def test_observations_append_existing_four_column_csv_and_rotate_at_utc_midnight(self):
        self.directory.mkdir()
        today = self.directory / 'phone_activity_2026-11-09.csv'
        with today.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.module.FIELDS)
            writer.writerow(['2026-11-09T00:00:00.000+00:00', 'iphone_shortcuts', 'Old App', 'opened'])
        original = today.read_bytes()
        history = self.directory / 'phone_activity_2026-11-08.csv'
        history.write_bytes(original)
        midnight = datetime(2026, 11, 10, tzinfo=timezone.utc)
        with patch.object(self.module, 'utc_now', return_value=midnight - timedelta(seconds=1)):
            self.accepted_observation('Maps', self.query_state()['observation_guard'])
        with patch.object(self.module, 'utc_now', return_value=midnight):
            self.accepted_observation('unknown', self.query_state()['observation_guard'])
        paths, rows = self.csv_rows()
        self.assertEqual([path.name for path in paths], [
            'phone_activity_2026-11-08.csv', 'phone_activity_2026-11-09.csv',
            'phone_activity_2026-11-10.csv'])
        self.assertTrue(today.read_bytes().startswith(original))
        self.assertEqual(history.read_bytes(), original)
        self.assert_observation_rows(rows[-2:], 'unknown', OBSERVATION_SOURCE)
        self.assertEqual(rows[-2]['received_at_utc'], '2026-11-10T00:00:00.000+00:00')
        for path in paths:
            with path.open(encoding='utf-8-sig', newline='') as stream:
                self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)

    def test_default_logs_show_only_display_changes_and_errors_never_echo_private_data(self):
        self.assertFalse(self.server.debug)
        with patch.object(self.module, 'utc_now', return_value=BASE):
            self.server.log_state_if_changed()
            self.print_mock.reset_mock()
            self.accepted_observation('Maps', self.query_state()['observation_guard'])
            old_guard = self.query_state()['observation_guard']
            self.accepted_observation('Maps', old_guard)
            self.accepted_observation('Stale App', old_guard, applied=False)
            self.accepted_observation('unknown', self.query_state()['observation_guard'])
        self.assertEqual(self.printed_lines(), [
            '12:00:00 | \u6b63\u5728\u4f7f\u7528\uff1aMaps',
            '12:00:00 | \u5f53\u524d\u6ca1\u6709\u4f7f\u7528 App'])
        self.print_mock.reset_mock()
        secret = 'PRIVATE_SYNTHETIC_PAYLOAD_' + TEST_KEY
        status, _, body = self.request('/observation', bearer=False, params={
            'app': secret + '\n', 'device_locked': 'false',
            'observation_guard': self.query_state()['observation_guard'], 'diagnostic': secret})
        self.assertEqual(status, 400, body)
        logs = '\n'.join(self.printed_lines())
        for private in (secret, TEST_KEY, '?key=', '/observation?', 'Traceback'):
            self.assertNotIn(private, logs)

    def test_concurrent_events_and_observations_keep_complete_pairs_and_latest_applied_state(self):
        guard = self.query_state()['observation_guard']
        operations = [operation for index in range(12) for operation in (
            ('observation', f'Observed App {index}'), ('event', f'Raw App {index}'))]

        def send(operation):
            kind, app = operation
            if kind == 'event':
                return self.send_event(app)[0]
            return self.observe(app, guard)[0]

        with patch.object(self.module, 'utc_now', return_value=BASE):
            with ThreadPoolExecutor(max_workers=6) as workers:
                statuses = list(workers.map(send, operations))
        self.assertEqual(statuses, [200] * len(operations))
        paths, rows = self.csv_rows()
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(rows), 36)
        seen = []
        latest_applied = None
        applied_observations = 0
        index = 0
        while index < len(rows):
            row = rows[index]
            seen.append(row['app'])
            if row['event'] == 'opened':
                self.assertEqual(row['source'], 'iphone_shortcuts')
                latest_applied = row
                index += 1
            else:
                self.assertIn(row['source'], (OBSERVATION_SOURCE, IGNORED_SOURCE))
                self.assert_observation_rows(rows[index:index + 2], row['app'], row['source'])
                if row['source'] == OBSERVATION_SOURCE:
                    latest_applied = row
                    applied_observations += 1
                index += 2
        self.assertCountEqual(seen, [app for _, app in operations])
        self.assertLessEqual(applied_observations, 1)
        with paths[0].open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(sum(row == self.module.FIELDS for row in csv.reader(stream)), 1)
        final = self.query_state()
        self.assertEqual((final['status'], final['current_app']), ('ACTIVE', latest_applied['app']))
        self.assertEqual(final['source'], latest_applied['source'])
        self.assertEqual(final['last_updated'], latest_applied['received_at_utc'])


if __name__ == '__main__':
    unittest.main()
