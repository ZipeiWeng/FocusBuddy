"""Buffered phone state checks using synthetic events and a controllable clock."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


STATE_PATH = Path(__file__).resolve().parents[1] / 'data_collection' / 'Phone' / 'phone_state.py'
spec = importlib.util.spec_from_file_location('focusbuddy_phone_state_test', STATE_PATH)
state_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(state_module)
PhoneActivityState = state_module.PhoneActivityState
UTC = timezone.utc
BASE = datetime(2026, 11, 9, 12, tzinfo=UTC)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class PhoneStateTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        # Retain the optional reconciliation-window regression coverage.
        # Dedicated tests below construct the actual zero-buffer default.
        self.state = PhoneActivityState(clock=self.clock, buffer_seconds=2)

    def record(self, app, event='opened', stamp=None, *, observed_app=None, device_locked=None):
        if stamp is None:
            stamp = BASE + timedelta(seconds=self.clock.now - 1000)
        self.state.record_event(app, event, stamp, observed_app=observed_app,
                                device_locked=device_locked)

    def settle(self, elapsed=2):
        self.clock.now += elapsed
        self.state.advance()
        return self.state.snapshot()

    def assert_usage_contract(self, snapshot):
        app = snapshot['current_app']
        expected = 'ACTIVE' if app is not None else 'INACTIVE'
        self.assertEqual(snapshot['status'], expected)
        self.assertEqual(snapshot['app_state'], expected)
        self.assertEqual(snapshot['is_using_app'], app is not None)
        self.assertEqual(snapshot['status_scope'], 'app')
        expected_label = f'正在使用：{app}' if app is not None else '当前没有使用 App'
        self.assertEqual(snapshot['state_label'], expected_label)
        self.assertIsNone(snapshot['ttl_seconds'])
        self.assertIsNone(snapshot['expires_at'])
        self.assertFalse(snapshot['is_stale'])

    def assert_active(self, snapshot, app):
        self.assertEqual(snapshot['status'], 'ACTIVE')
        self.assertEqual(snapshot['current_app'], app)
        self.assert_usage_contract(snapshot)
        self.assertEqual(snapshot['last_known_app'], app)
        self.assertTrue(snapshot['is_inferred'])
        self.assertFalse(snapshot['is_stale'])
        self.assertEqual(snapshot['screen_state'], 'UNKNOWN')
        self.assertTrue(snapshot['inference_reason'])
        self.assertEqual(snapshot['confidence'], 'inferred')

    def test_actual_default_resolves_open_and_close_without_sleep_or_public_advance(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.assertEqual(self.state.snapshot()['buffer_seconds'], 0)
        with patch('time.sleep', side_effect=AssertionError('Default event handling must not sleep')), \
                patch.object(self.state, 'advance', side_effect=AssertionError('No later advance is required')):
            self.record('First App')
            self.assert_active(self.state.snapshot(), 'First App')
            # The clock has not moved: a close must still take effect now,
            # without the optional recent-open protection or a later tick.
            self.record('unknown', 'closed')
            inactive = self.state.snapshot()
            self.assert_usage_contract(inactive)
            self.assertEqual(inactive['status'], 'INACTIVE')
            self.assertEqual((inactive['last_app'], inactive['last_event']), ('unknown', 'closed'))
            self.record('Replacement App')
            self.assert_active(self.state.snapshot(), 'Replacement App')
        current = self.state.snapshot()
        self.assertFalse(current['pending'])
        self.assertIsNone(current['pending_until'])
        self.assertEqual(current['buffer_remaining_seconds'], 0)
        self.assertEqual(self.clock.now, 1000)

    def test_explicit_zero_buffer_follows_received_order_even_at_identical_times(self):
        for seconds in (0, 0.0, -0.0):
            with self.subTest(buffer_seconds=seconds):
                self.state = PhoneActivityState(clock=self.clock, buffer_seconds=seconds)
                self.record('First App')
                self.record('Second App')
                second = self.state.snapshot()
                self.assert_active(second, 'Second App')
                self.assertFalse(second['pending'])
                self.record('Second App', 'closed')
                inactive = self.state.snapshot()
                self.assert_usage_contract(inactive)
                self.assertEqual(inactive['status'], 'INACTIVE')
                self.assertFalse(inactive['pending'])
                self.record('Third App')
                self.assert_active(self.state.snapshot(), 'Third App')
                self.assertFalse(self.state.snapshot()['pending'])

    def test_zero_buffer_close_with_explicit_observation_keeps_usage_active_immediately(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.record('Previous App')
        self.assert_active(self.state.snapshot(), 'Previous App')
        self.record('unknown', 'closed', observed_app='Observed App')
        observed = self.state.snapshot()
        self.assert_active(observed, 'Observed App')
        self.assertFalse(observed['pending'])
        self.assertEqual(observed['inference_reason'], 'shortcuts_foreground_observed_on_close')
        self.assertEqual((observed['last_app'], observed['last_event']), ('unknown', 'closed'))
        self.assertEqual(observed['state_updated_at'], observed['last_updated'])
        self.assertIsNone(observed['pending_until'])
        self.assertEqual(observed['buffer_remaining_seconds'], 0)

    def test_zero_buffer_missing_observation_does_not_keep_the_recently_opened_app(self):
        for observation in (None, '', '  ', 'unknown', ' UnKnOwN '):
            with self.subTest(observation=observation):
                self.state = PhoneActivityState(clock=self.clock)
                self.record('Just Opened App')
                self.record('unknown', 'closed', observed_app=observation)
                current = self.state.snapshot()
                self.assert_usage_contract(current)
                self.assertEqual(current['status'], 'INACTIVE')
                self.assertFalse(current['pending'])
                self.assertEqual(current['last_known_app'], 'Just Opened App')

    def test_zero_buffer_usage_and_inactive_state_persist_without_any_advance(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.record('Long Running App')
        opened = self.state.snapshot()
        for elapsed in (30 * 60, 12 * 60 * 60, 7 * 86400):
            self.clock.now = 1000 + elapsed
            current = self.state.snapshot()
            self.assert_active(current, 'Long Running App')
            self.assertFalse(current['pending'])
            self.assertEqual(current['state_updated_at'], opened['state_updated_at'])
            self.assertEqual(current['last_updated'], opened['last_updated'])
        self.record('unknown', 'closed')
        closed = self.state.snapshot()
        self.assertEqual(closed['status'], 'INACTIVE')
        self.clock.now += 7 * 86400
        current = self.state.snapshot()
        self.assert_usage_contract(current)
        self.assertEqual(current['status'], 'INACTIVE')
        self.assertFalse(current['pending'])
        self.assertEqual(current['state_updated_at'], closed['state_updated_at'])

    def test_zero_buffer_duplicate_observation_does_not_create_a_pending_window(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.record('unknown', 'closed', observed_app='Observed App')
        original = self.state.snapshot()
        self.clock.now += 10
        self.record('unknown', 'closed', observed_app=' Observed App ')
        duplicate = self.state.snapshot()
        self.assert_active(duplicate, 'Observed App')
        self.assertTrue(duplicate['last_event_duplicate'])
        self.assertFalse(duplicate['pending'])
        self.assertIsNone(duplicate['pending_until'])
        self.assertEqual(duplicate['state_updated_at'], original['state_updated_at'])
        self.assertNotEqual(duplicate['last_updated'], original['last_updated'])

    def test_lock_metadata_starts_absent_and_legacy_events_do_not_invent_it(self):
        self.state = PhoneActivityState(clock=self.clock)
        snapshot = self.state.snapshot()
        self.assertIsNone(snapshot['device_locked'])
        self.assertIsNone(snapshot['lock_state_updated_at'])
        self.assertIsNone(snapshot['lock_state_source'])
        self.assertIsNone(snapshot['lock_state_age_seconds'])
        # Exercise the old public call directly, without adding the new field.
        self.state.record_event('Legacy App', 'opened', BASE)
        self.assert_active(self.state.snapshot(), 'Legacy App')
        self.state.record_event('unknown', 'closed', BASE)
        result = self.state.snapshot()
        self.assert_usage_contract(result)
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['device_locked'])
        self.assertIsNone(result['lock_state_updated_at'])
        self.assertIsNone(result['lock_state_source'])
        self.assertIsNone(result['lock_state_age_seconds'])

    def test_explicit_lock_overrides_open_and_foreground_observation_immediately(self):
        cases = (('Trigger App', 'opened', None),
                 ('unknown', 'closed', 'Observed App'))
        for buffer in (0, 2):
            for app, event, observation in cases:
                with self.subTest(buffer=buffer, event=event, observation=observation):
                    self.clock.now = 1000
                    self.state = PhoneActivityState(clock=self.clock, buffer_seconds=buffer)
                    self.record('Previously Recorded App')
                    self.clock.now = 1000.5
                    self.record(app, event, observed_app=observation, device_locked=True)
                    locked = self.state.snapshot()
                    self.assert_usage_contract(locked)
                    self.assertEqual(locked['status'], 'INACTIVE')
                    self.assertIs(locked['device_locked'], True)
                    self.assertFalse(locked['pending'])
                    self.assertIsNone(locked['pending_until'])
                    self.assertEqual(locked['buffer_remaining_seconds'], 0)
                    self.assertEqual(locked['screen_state'], 'UNKNOWN')
                    self.assertEqual((locked['last_app'], locked['last_event']), (app, event))
                    self.assertEqual(locked['last_updated'], '2026-11-09T12:00:00.500+00:00')
                    self.assertEqual(locked['lock_state_updated_at'], locked['last_updated'])
                    self.assertEqual(locked['lock_state_source'], 'iphone_shortcuts_device_details')
                    self.assertEqual(locked['lock_state_age_seconds'], 0)

    def test_lock_clears_pending_events_so_later_advance_cannot_revive_them(self):
        self.record('Pending Open App')
        self.assertTrue(self.state.snapshot()['pending'])
        self.clock.now = 1000.5
        self.record('unknown', 'closed', observed_app='Pending Open App', device_locked=True)
        locked = self.state.snapshot()
        self.assertEqual(locked['status'], 'INACTIVE')
        self.assertFalse(locked['pending'])
        for at in (1002, 1005, 1000 + 7 * 86400):
            self.clock.now = at
            self.state.advance()
            snapshot = self.state.snapshot()
            self.assert_usage_contract(snapshot)
            self.assertEqual(snapshot['status'], 'INACTIVE')
            self.assertIs(snapshot['device_locked'], True)
            self.assertFalse(snapshot['pending'])
            self.assertEqual(snapshot['lock_state_updated_at'], locked['lock_state_updated_at'])

    def test_lock_clears_recent_open_protection_before_an_immediate_unlock_close(self):
        self.record('Old App')
        self.assert_active(self.settle(), 'Old App')
        # The old open is exactly two seconds old. If lock does not clear its
        # protection, the following unlock close could incorrectly revive it.
        self.record('unknown', 'closed', device_locked=True)
        self.assertEqual(self.state.snapshot()['status'], 'INACTIVE')
        self.record('unknown', 'closed', device_locked=False)
        pending = self.state.snapshot()
        self.assertEqual(pending['status'], 'INACTIVE')
        self.assertIs(pending['device_locked'], False)
        result = self.settle()
        self.assert_usage_contract(result)
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertFalse(result['pending'])

    def test_omitted_lock_field_cannot_unlock_or_activate_from_later_app_events(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.record('unknown', 'closed', device_locked=True)
        locked = self.state.snapshot()
        for at, app, event, observation in (
            (1010, 'Later Open App', 'opened', None),
            (1020, 'unknown', 'closed', 'Later Observed App'),
        ):
            self.clock.now = at
            self.record(app, event, observed_app=observation)
            current = self.state.snapshot()
            self.assert_usage_contract(current)
            self.assertEqual(current['status'], 'INACTIVE')
            self.assertIs(current['device_locked'], True)
            self.assertFalse(current['pending'])
            self.assertEqual(current['screen_state'], 'UNKNOWN')
            self.assertEqual((current['last_app'], current['last_event']), (app, event))
            self.assertEqual(current['lock_state_updated_at'], locked['lock_state_updated_at'])
            self.assertEqual(current['lock_state_age_seconds'], at - 1000)
        self.clock.now = 1000 + 7 * 86400
        current = self.state.snapshot()
        self.assertEqual(current['status'], 'INACTIVE')
        self.assertIs(current['device_locked'], True)
        self.assertEqual(current['lock_state_age_seconds'], 7 * 86400)
        self.assertIsNone(current['ttl_seconds'])
        self.assertIsNone(current['expires_at'])

    def test_explicit_unlock_does_not_restore_history_but_a_new_open_can_activate(self):
        self.state = PhoneActivityState(clock=self.clock)
        self.record('Historical App')
        self.clock.now = 1001
        self.record('unknown', 'closed', device_locked=True)
        self.clock.now = 1002
        self.record('unknown', 'closed', device_locked=False)
        unlocked = self.state.snapshot()
        self.assert_usage_contract(unlocked)
        self.assertEqual(unlocked['status'], 'INACTIVE')
        self.assertEqual(unlocked['last_known_app'], 'Historical App')
        self.assertIs(unlocked['device_locked'], False)
        self.assertEqual(unlocked['lock_state_updated_at'], '2026-11-09T12:00:02.000+00:00')
        self.clock.now = 1003
        self.record('New App')
        active = self.state.snapshot()
        self.assert_active(active, 'New App')
        self.assertIs(active['device_locked'], False)
        self.assertEqual(active['lock_state_updated_at'], unlocked['lock_state_updated_at'])
        self.assertEqual(active['lock_state_age_seconds'], 1)
        self.assertEqual(active['screen_state'], 'UNKNOWN')

    def test_changed_lock_flag_is_not_deduplicated_against_the_same_app_payload(self):
        self.state = PhoneActivityState(clock=self.clock)
        for flag, status in ((True, 'INACTIVE'), (False, 'ACTIVE'), (True, 'INACTIVE')):
            self.record('unknown', 'closed', observed_app='Observed App', device_locked=flag)
            current = self.state.snapshot()
            self.assert_usage_contract(current)
            self.assertEqual(current['status'], status)
            self.assertIs(current['device_locked'], flag)
            self.assertFalse(current['last_event_duplicate'])
            self.assertFalse(current['pending'])
            if flag is False:
                self.assertEqual(current['current_app'], 'Observed App')

    def test_repeated_same_lock_payload_does_not_extend_or_reopen_optional_buffer(self):
        self.record('unknown', 'closed', observed_app='Observed App', device_locked=False)
        self.clock.now = 1001.9
        self.record('unknown', 'closed', observed_app='Observed App', device_locked=False)
        self.assertTrue(self.state.snapshot()['last_event_duplicate'])
        self.clock.now = 1002
        active = self.state.snapshot()
        self.assert_active(active, 'Observed App')
        self.assertFalse(active['pending'])
        self.clock.now = 1010
        self.record('unknown', 'closed', observed_app='Observed App', device_locked=False)
        duplicate = self.state.snapshot()
        self.assert_active(duplicate, 'Observed App')
        self.assertTrue(duplicate['last_event_duplicate'])
        self.assertFalse(duplicate['pending'])
        self.assertEqual(duplicate['state_updated_at'], active['state_updated_at'])
        self.assertEqual(duplicate['duplicate_events_ignored_for_state'], 2)
        self.record('unknown', 'closed', observed_app='Observed App', device_locked=True)
        self.record('unknown', 'closed', observed_app='Observed App', device_locked=True)
        locked = self.state.snapshot()
        self.assertEqual(locked['status'], 'INACTIVE')
        self.assertTrue(locked['last_event_duplicate'])
        self.assertFalse(locked['pending'])

    def test_lock_observation_time_is_normalized_and_age_does_not_imply_screen_state(self):
        self.state = PhoneActivityState(clock=self.clock)
        offset = timezone(timedelta(hours=2))
        self.record('unknown', 'closed', datetime(2026, 11, 9, 14, tzinfo=offset),
                    device_locked=True)
        self.clock.now += 2.5
        result = self.state.snapshot()
        self.assertEqual(result['lock_state_updated_at'], '2026-11-09T12:00:00.000+00:00')
        self.assertEqual(result['lock_state_source'], 'iphone_shortcuts_device_details')
        self.assertEqual(result['lock_state_age_seconds'], 2.5)
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertEqual(result['status'], 'INACTIVE')

    def test_invalid_lock_flag_is_rejected_before_any_state_or_metadata_change(self):
        self.record('Existing App')
        self.settle()
        self.record('unknown', 'closed', device_locked=True)
        original = self.state.snapshot()
        for value in (0, 1, 0.0, 1.0, '', 'true', 'false', 'unknown', [], {}, float('nan')):
            with self.subTest(device_locked=value):
                with self.assertRaises(ValueError):
                    self.record('unknown', 'closed', observed_app='Would Activate App',
                                device_locked=value)
                self.assertEqual(self.state.snapshot(), original)

    def test_initial_state_is_inactive_with_no_event_evidence(self):
        snapshot = self.state.snapshot()
        for field in ('current_app', 'last_app', 'last_event', 'last_updated',
                      'age_seconds', 'state_age_seconds', 'state_updated_at', 'expires_at'):
            self.assertIsNone(snapshot[field])
        self.assert_usage_contract(snapshot)
        self.assertEqual(snapshot['status'], 'INACTIVE')
        self.assertEqual(snapshot['confidence'], 'none')
        self.assertEqual(snapshot['inference_reason'], 'no_events')
        self.assertEqual(snapshot['screen_state'], 'UNKNOWN')
        self.assertIsNone(snapshot['last_known_app'])
        self.assertFalse(snapshot['is_stale'])
        self.assertFalse(snapshot['pending'])
        self.assertTrue(snapshot['is_inferred'])
        self.assertIsNone(snapshot['ttl_seconds'])
        self.assertEqual(snapshot['buffer_seconds'], 2)

    def test_open_is_published_immediately_while_reconciliation_remains_buffered(self):
        self.record('\u5fae\u4fe1')
        pending = self.state.snapshot()
        self.assert_active(pending, '\u5fae\u4fe1')
        self.assertTrue(pending['pending'])
        self.assertEqual(pending['last_app'], '\u5fae\u4fe1')
        self.assertEqual(pending['last_event'], 'opened')
        self.assertEqual(pending['last_updated'], '2026-11-09T12:00:00.000+00:00')
        self.clock.now += 1.999
        self.assert_active(self.state.snapshot(), '\u5fae\u4fe1')
        active = self.settle(0.001)
        self.assert_active(active, '\u5fae\u4fe1')
        self.assertFalse(active['pending'])
        self.assertEqual(active['state_updated_at'], pending['last_updated'])
        self.assertIsNone(active['expires_at'])
        self.assertEqual(active['source'], 'iphone_shortcuts')

    def test_default_none_and_zero_ttl_keep_app_active_until_another_event(self):
        for ttl in ('default', None, 0):
            with self.subTest(ttl=ttl):
                self.clock.now = 1000
                options = {} if ttl == 'default' else {'ttl_seconds': ttl}
                self.state = PhoneActivityState(clock=self.clock, buffer_seconds=2, **options)
                self.record('Books')
                opened = self.settle()
                for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
                    self.clock.now = 1000 + elapsed
                    result = self.state.snapshot()
                    self.assert_active(result, 'Books')
                    self.assertIsNone(result['ttl_seconds'])
                    self.assertIsNone(result['expires_at'])
                    self.assertEqual(result['state_updated_at'], opened['state_updated_at'])
                    self.assertEqual(result['last_updated'], opened['last_updated'])
                    self.assertEqual(result['last_event'], 'opened')
                self.record('unknown', 'closed')
                self.assertEqual(self.settle()['status'], 'INACTIVE')

    def test_inactive_inference_is_not_changed_by_silence(self):
        self.record('Books')
        self.settle()
        self.clock.now = 1010
        self.record('unknown', 'closed')
        closed = self.settle()
        self.assertEqual(closed['status'], 'INACTIVE')
        for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
            self.clock.now = 1010 + elapsed
            result = self.state.snapshot()
            self.assertEqual(result['status'], 'INACTIVE')
            self.assert_usage_contract(result)
            self.assertIsNone(result['current_app'])
            self.assertEqual(result['last_known_app'], 'Books')
            self.assertFalse(result['is_stale'])
            self.assertIsNone(result['expires_at'])
            self.assertEqual(result['state_updated_at'], closed['state_updated_at'])
            self.assertEqual(result['last_updated'], closed['last_updated'])

    def test_rapid_switch_chooses_latest_open_from_the_burst(self):
        self.record('WeChat')
        self.clock.now += 0.3
        self.record('unknown', 'closed')
        self.clock.now += 0.3
        self.record('Safari')
        self.clock.now += 0.3
        self.record('Maps')
        result = self.settle(2)
        self.assert_active(result, 'Maps')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:00.900+00:00')

    def test_unknown_close_arriving_after_new_open_in_same_window_cannot_clear_it(self):
        self.record('WeChat')
        self.settle()
        self.clock.now += 8
        self.record('Safari')
        self.clock.now += 0.5
        self.record('unknown', 'closed')
        result = self.settle()
        self.assert_active(result, 'Safari')
        self.assertEqual(result['last_app'], 'unknown')
        self.assertEqual(result['last_event'], 'closed')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:10.000+00:00')
        self.assertEqual(result['last_updated'], '2026-11-09T12:00:10.500+00:00')

    def test_unknown_close_arriving_before_new_open_in_same_window_uses_the_open(self):
        self.record('unknown', 'closed')
        self.clock.now += 0.5
        self.record('Books')
        self.assert_active(self.settle(), 'Books')

    def test_latest_open_uses_monotonic_order_despite_wall_clock_adjustment(self):
        self.record('Safari', stamp=BASE)
        self.clock.now += 0.5
        self.record('Maps', stamp=BASE - timedelta(days=1))
        result = self.settle()
        self.assert_active(result, 'Maps')
        self.assertEqual(result['state_updated_at'], '2026-11-08T12:00:00.000+00:00')

    def test_identical_receipt_times_for_different_opens_stay_ambiguous(self):
        self.record('Safari', stamp=BASE)
        self.record('Maps', stamp=BASE)
        result = self.settle()
        self.assert_usage_contract(result)
        self.assertEqual(result['status'], 'ACTIVE')
        self.assertEqual(result['current_app'], 'Maps')
        self.assertEqual(result['last_known_app'], 'Maps')
        self.assertEqual(result['confidence'], 'none')
        self.assertTrue(result['inference_reason'])

    def test_fixed_window_does_not_slide_for_later_events(self):
        self.record('Safari')
        self.clock.now += 1.9
        self.record('Maps')
        self.clock.now = 1002
        self.assert_active(self.state.snapshot(), 'Maps')
        self.assertFalse(self.state.snapshot()['pending'])

    def test_boundary_unknown_close_is_protected_by_recent_prior_open(self):
        self.record('Safari')
        self.clock.now += 1.9
        self.record('Maps')
        self.clock.now = 1002.1
        self.record('unknown', 'closed')
        result = self.settle()
        self.assert_active(result, 'Maps')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:01.900+00:00')

    def test_latest_unknown_close_outside_protection_is_not_masked_by_an_earlier_close(self):
        self.record('Original App')
        self.clock.now = 1001.9
        self.record('Current App')
        self.clock.now = 1002
        self.state.advance()
        self.assert_active(self.state.snapshot(), 'Current App')
        self.clock.now = 1002.1
        self.record('unknown', 'closed')
        self.clock.now = 1003
        self.record('Unrelated Old App', 'closed')
        self.clock.now = 1004
        self.record('unknown', 'closed')
        self.clock.now = 1004.1
        self.state.advance()
        result = self.state.snapshot()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'Current App')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:04.000+00:00')

    def test_later_real_unknown_close_is_not_deduplicated_against_ignored_switch_close(self):
        self.record('unknown', 'closed')
        self.clock.now = 1001
        self.record('Maps')
        self.clock.now = 1001.5
        self.record('unknown', 'closed')
        self.assert_active(self.settle(0.5), 'Maps')
        # The earlier unknown close was superseded by Maps opening. A new
        # close beyond the reordering allowance must be considered again.
        self.clock.now = 1004
        self.record('unknown', 'closed')
        self.assertTrue(self.state.snapshot()['pending'])
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:04.000+00:00')

    def test_close_waits_without_clearing_usage_then_infers_no_app(self):
        self.record('WeChat')
        self.settle()
        self.clock.now += 8
        self.record('unknown', 'closed')
        pending = self.state.snapshot()
        self.assert_active(pending, 'WeChat')
        self.assertTrue(pending['pending'])
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assert_usage_contract(result)
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'WeChat')
        self.assertEqual(result['last_app'], 'unknown')
        self.assertTrue(result['is_inferred'])
        self.assertEqual(result['confidence'], 'inferred')
        self.assertTrue(result['inference_reason'])
        self.assertEqual(result['screen_state'], 'UNKNOWN')

    def test_close_without_any_prior_open_does_not_guess_home_screen_or_app(self):
        self.record('unknown', 'closed')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assert_usage_contract(result)
        self.assertIsNone(result['current_app'])
        self.assertIsNone(result['last_known_app'])
        self.assertTrue(result['is_inferred'])

    def test_explicit_close_observation_can_infer_an_app_without_rewriting_raw_metadata(self):
        self.record('unknown', 'closed', observed_app='  小红书  ')
        pending = self.state.snapshot()
        self.assertTrue(pending['pending'])
        self.assertEqual(pending['status'], 'INACTIVE')
        self.assert_usage_contract(pending)
        self.assertEqual((pending['last_app'], pending['last_event']), ('unknown', 'closed'))
        result = self.settle()
        self.assert_active(result, '小红书')
        self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))
        self.assertEqual(result['last_updated'], '2026-11-09T12:00:00.000+00:00')
        self.assertEqual(result['state_updated_at'], result['last_updated'])
        self.assertEqual(result['inference_reason'], 'shortcuts_foreground_observed_on_close')
        self.assertEqual(result['source'], 'iphone_shortcuts')
        self.assertIsNone(result['expires_at'])
        self.assertFalse(result['pending'])

    def test_opened_in_the_same_batch_takes_priority_over_observation_in_either_order(self):
        scenarios = (
            (('unknown', 'closed', 'Old App'), ('New App', 'opened', None)),
            (('New App', 'opened', None), ('unknown', 'closed', 'Old App')),
        )
        for events in scenarios:
            with self.subTest(events=events):
                self.clock.now = 1000
                self.state = PhoneActivityState(clock=self.clock, buffer_seconds=2)
                for index, (app, event, observation) in enumerate(events):
                    self.clock.now = 1000 + index * 0.5
                    self.record(app, event, observed_app=observation)
                result = self.settle()
                self.assert_active(result, 'New App')
                self.assertEqual((result['last_app'], result['last_event']), events[-1][:2])

    def test_named_close_with_same_app_observation_is_a_snapshot_not_a_contradiction(self):
        self.record('Safari')
        self.clock.now += 0.5
        self.record('Safari', 'closed', observed_app='Safari')
        self.assert_active(self.settle(), 'Safari')
        # An actual later close without an observation still follows the
        # original close-only rule; the snapshot does not protect it forever.
        self.clock.now = 1010
        self.record('Safari', 'closed')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'Safari')

    def test_latest_close_observation_wins_when_no_open_is_in_the_batch(self):
        self.record('unknown', 'closed', observed_app='Older Snapshot')
        self.clock.now += 0.5
        self.record('unknown', 'closed', observed_app='Newer Snapshot')
        result = self.settle()
        self.assert_active(result, 'Newer Snapshot')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:00.500+00:00')

    def test_latest_close_without_observation_is_not_masked_by_an_earlier_snapshot(self):
        self.record('unknown', 'closed', observed_app='Older Snapshot')
        self.clock.now += 0.5
        self.record('unknown', 'closed')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:00.500+00:00')

    def test_absent_empty_and_unknown_observations_do_not_restore_an_app(self):
        for observation in (None, '', '  ', 'unknown', ' UnKnOwN '):
            with self.subTest(observation=observation):
                self.clock.now = 1000
                self.state = PhoneActivityState(clock=self.clock, buffer_seconds=2)
                self.record('Remembered App')
                self.settle()
                self.clock.now = 1010
                self.record('unknown', 'closed', observed_app=observation)
                result = self.settle()
                self.assertEqual(result['status'], 'INACTIVE')
                self.assertIsNone(result['current_app'])
                self.assertEqual(result['last_known_app'], 'Remembered App')

    def test_observed_app_keeps_inferred_state_without_automatic_expiry(self):
        self.record('unknown', 'closed', observed_app='Observed App')
        observed = self.settle()
        for elapsed in (30 * 60, 12 * 60 * 60, 2 * 86400):
            self.clock.now = 1000 + elapsed
            result = self.state.snapshot()
            self.assert_active(result, 'Observed App')
            self.assertIsNone(result['ttl_seconds'])
            self.assertIsNone(result['expires_at'])
            self.assertEqual(result['state_updated_at'], observed['state_updated_at'])
            self.assertEqual(result['last_updated'], observed['last_updated'])
            self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))

    def test_duplicate_compound_observation_does_not_extend_or_reopen_the_buffer(self):
        self.record('unknown', 'closed', observed_app='Safari')
        self.clock.now = 1001.9
        self.record('unknown', 'closed', observed_app=' Safari ')
        pending = self.state.snapshot()
        self.assertTrue(pending['last_event_duplicate'])
        self.assertEqual(pending['duplicate_events_ignored_for_state'], 1)
        self.clock.now = 1002
        result = self.state.snapshot()
        self.assert_active(result, 'Safari')
        self.assertFalse(result['pending'])
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:00.000+00:00')
        self.assertEqual(result['last_updated'], '2026-11-09T12:00:01.900+00:00')
        self.clock.now = 1010
        self.record('unknown', 'closed', observed_app='Safari')
        duplicate = self.state.snapshot()
        self.assert_active(duplicate, 'Safari')
        self.assertFalse(duplicate['pending'])
        self.assertTrue(duplicate['last_event_duplicate'])
        self.assertEqual(duplicate['duplicate_events_ignored_for_state'], 2)
        self.assertEqual(duplicate['state_updated_at'], result['state_updated_at'])

    def test_deduplication_distinguishes_changed_and_removed_observations(self):
        self.record('unknown', 'closed', observed_app='First App')
        self.assert_active(self.settle(), 'First App')
        self.clock.now = 1010
        self.record('unknown', 'closed', observed_app='Second App')
        self.assertFalse(self.state.snapshot()['last_event_duplicate'])
        self.assert_active(self.settle(), 'Second App')
        self.clock.now = 1020
        self.record('unknown', 'closed')
        self.assertFalse(self.state.snapshot()['last_event_duplicate'])
        self.assertEqual(self.settle()['status'], 'INACTIVE')

    def test_simultaneous_conflicting_observations_remain_ambiguous(self):
        self.record('unknown', 'closed', BASE, observed_app='Safari')
        self.record('unknown', 'closed', BASE, observed_app='Maps')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assert_usage_contract(result)
        self.assertEqual(result['confidence'], 'none')
        self.assertIsNone(result['current_app'])
        self.assertTrue(result['inference_reason'])
        self.assertEqual(result['screen_state'], 'UNKNOWN')
        self.assertTrue(result['is_inferred'])

    def test_simultaneous_observation_and_unobserved_close_remain_ambiguous(self):
        self.record('unknown', 'closed', BASE, observed_app='Safari')
        self.record('unknown', 'closed', BASE)
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assert_usage_contract(result)
        self.assertEqual(result['confidence'], 'none')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['inference_reason'], 'ambiguous_foreground_observation')
        self.assertEqual(result['screen_state'], 'UNKNOWN')

    def test_observation_ambiguity_retains_displayed_app_and_its_evidence(self):
        self.record('Displayed App')
        original = self.settle()
        self.clock.now = 1010
        self.record('unknown', 'closed', observed_app='Conflicting App A')
        self.record('unknown', 'closed', observed_app='Conflicting App B')
        self.assertEqual(self.state.snapshot()['current_app'], 'Displayed App')
        ambiguous = self.settle()
        self.assert_usage_contract(ambiguous)
        self.assertEqual(ambiguous['status'], 'ACTIVE')
        self.assertEqual(ambiguous['current_app'], 'Displayed App')
        self.assertEqual(ambiguous['confidence'], 'none')
        self.assertEqual(ambiguous['inference_reason'], 'ambiguous_foreground_observation')
        self.assertEqual(ambiguous['state_updated_at'], original['state_updated_at'])
        self.assertEqual(ambiguous['last_updated'], '2026-11-09T12:00:10.000+00:00')
        self.assertEqual(ambiguous['state_age_seconds'], 12)

        # Ambiguity must not break named-close matching against the displayed
        # usage: an unrelated old App cannot clear it, but its own close can.
        self.clock.now = 1020
        self.record('Unrelated App', 'closed')
        unrelated = self.settle()
        self.assert_usage_contract(unrelated)
        self.assertEqual(unrelated['current_app'], 'Displayed App')
        self.assertEqual(unrelated['state_updated_at'], original['state_updated_at'])
        self.clock.now = 1030
        self.record('Displayed App', 'closed')
        closed = self.settle()
        self.assert_usage_contract(closed)
        self.assertEqual(closed['status'], 'INACTIVE')
        self.assertIsNone(closed['current_app'])
        self.assertEqual(closed['state_updated_at'], '2026-11-09T12:00:30.000+00:00')

    def test_ambiguity_after_closed_app_does_not_restore_historical_last_known_app(self):
        self.record('Historical App')
        self.settle()
        self.clock.now = 1010
        self.record('unknown', 'closed')
        inactive = self.settle()
        self.assertEqual(inactive['last_known_app'], 'Historical App')
        self.clock.now = 1020
        self.record('unknown', 'closed', observed_app='Conflicting App A')
        self.record('unknown', 'closed', observed_app='Conflicting App B')
        result = self.settle()
        self.assert_usage_contract(result)
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'Historical App')
        self.assertEqual(result['confidence'], 'none')
        self.assertEqual(result['state_updated_at'], inactive['state_updated_at'])

    def test_new_open_immediately_replaces_usage_during_a_pending_close(self):
        self.record('First App')
        self.settle()
        self.clock.now = 1010
        self.record('unknown', 'closed')
        pending = self.state.snapshot()
        self.assert_active(pending, 'First App')
        self.assertTrue(pending['pending'])
        self.clock.now = 1010.5
        self.record('Replacement App')
        replaced = self.state.snapshot()
        self.assert_active(replaced, 'Replacement App')
        self.assertTrue(replaced['pending'])
        self.assertEqual(replaced['state_updated_at'], '2026-11-09T12:00:10.500+00:00')
        final = self.settle(1.5)
        self.assert_active(final, 'Replacement App')
        self.assertFalse(final['pending'])
        self.assertEqual(final['state_updated_at'], replaced['state_updated_at'])

    def test_cross_window_delayed_observation_cannot_recover_unreported_client_order(self):
        self.record('Newly Opened App')
        self.assert_active(self.settle(), 'Newly Opened App')
        # A snapshot sampled earlier on the phone can arrive after the open.
        # The protocol carries no sampling time, so only receipt order is
        # available; this documents a limit rather than claiming a real switch.
        self.clock.now = 1005
        self.record('unknown', 'closed', observed_app='Earlier Phone Snapshot')
        result = self.settle()
        self.assert_active(result, 'Earlier Phone Snapshot')
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:05.000+00:00')
        self.assertEqual((result['last_app'], result['last_event']), ('unknown', 'closed'))

    def test_invalid_observation_does_not_partially_modify_state(self):
        self.record('Safari')
        original = self.settle()
        for observation in (True, False, 1, [], {}, 'x' * 81,
                            'Bad\nName', 'Bad\rName', 'Bad\x00Name'):
            with self.subTest(observation=observation):
                with self.assertRaises(ValueError):
                    self.record('unknown', 'closed', observed_app=observation)
                self.assertEqual(self.state.snapshot(), original)
        with self.assertRaises(ValueError):
            self.record('Maps', 'opened', observed_app='Safari')
        self.assertEqual(self.state.snapshot(), original)

    def test_empty_observation_is_compatible_with_opened_events(self):
        for observation in (None, '', '  ', 'unknown', ' UnKnOwN '):
            with self.subTest(observation=observation):
                self.clock.now = 1000
                self.state = PhoneActivityState(clock=self.clock, buffer_seconds=2)
                self.record('Safari', observed_app=observation)
                self.assert_active(self.settle(), 'Safari')

    def test_named_close_of_current_app_remains_compatible(self):
        self.record('Safari')
        self.settle()
        self.clock.now += 8
        self.record('Safari', 'closed')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_known_app'], 'Safari')

    def test_named_close_after_matching_open_in_same_window_ends_app_usage(self):
        self.record('Safari')
        self.clock.now += 0.5
        self.record('Safari', 'closed')
        result = self.settle()
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['inference_reason'], 'named_app_closed_after_open')
        self.assert_usage_contract(result)

    def test_unrelated_named_close_neither_clears_nor_renews_current_evidence(self):
        self.record('Safari')
        before = self.settle()
        self.clock.now += 8
        self.record('WeChat', 'closed')
        result = self.settle()
        self.assert_active(result, 'Safari')
        self.assertEqual(result['state_updated_at'], before['state_updated_at'])
        self.assertEqual(result['expires_at'], before['expires_at'])
        self.assertEqual(result['last_app'], 'WeChat')
        self.assertEqual(result['state_age_seconds'], 12)

    def test_positive_ttl_cannot_enable_automatic_usage_expiry(self):
        for seconds in (0.001, 1, 300, 86400):
            with self.subTest(seconds=seconds):
                with self.assertRaises(ValueError):
                    PhoneActivityState(ttl_seconds=seconds, clock=self.clock)

    def test_open_usage_evidence_is_not_replaced_when_silence_passes_old_ttl_limits(self):
        self.record('Books')
        before = self.settle()
        for at in (1300, 1000 + 86400, 1000 + 7 * 86400):
            self.clock.now = at
            result = self.state.snapshot()
            self.assert_active(result, 'Books')
            self.assertEqual(result['last_event'], 'opened')
            self.assertEqual(result['last_updated'], before['last_updated'])
            self.assertEqual(result['state_updated_at'], before['state_updated_at'])

    def test_close_usage_evidence_also_remains_without_automatic_expiry(self):
        self.record('unknown', 'closed')
        before = self.settle()
        self.clock.now = 1000 + 7 * 86400
        result = self.state.snapshot()
        self.assert_usage_contract(result)
        self.assertEqual(result['status'], 'INACTIVE')
        self.assertIsNone(result['current_app'])
        self.assertEqual(result['last_event'], 'closed')
        self.assertEqual(result['state_updated_at'], before['state_updated_at'])

    def test_unrelated_close_after_long_usage_does_not_clear_the_current_app(self):
        self.record('Safari')
        before = self.settle()
        self.clock.now = 1301
        self.record('WeChat', 'closed')
        result = self.settle()
        self.assert_active(result, 'Safari')
        self.assertEqual(result['last_event'], 'closed')
        self.assertEqual(result['state_updated_at'], before['state_updated_at'])

    def test_new_open_replaces_a_long_running_app_immediately(self):
        self.record('Safari')
        self.settle()
        self.clock.now = 1301
        self.assert_active(self.state.snapshot(), 'Safari')
        self.record('Maps')
        self.assert_active(self.state.snapshot(), 'Maps')
        self.assertTrue(self.state.snapshot()['pending'])
        result = self.settle()
        self.assert_active(result, 'Maps')
        self.assertEqual(result['state_age_seconds'], 2)

    def test_usage_age_uses_monotonic_clock_and_utc_timestamps_are_normalized(self):
        offset = timezone(timedelta(hours=2))
        self.record('Safari', stamp=datetime(2026, 11, 9, 14, tzinfo=offset))
        active = self.settle()
        self.assertEqual(active['last_updated'], '2026-11-09T12:00:00.000+00:00')
        self.assertIsNone(active['expires_at'])
        self.clock.now = 1100
        self.record('WeChat', 'closed', BASE - timedelta(days=1))
        snapshot = self.settle()
        self.assert_active(snapshot, 'Safari')
        self.assertEqual(snapshot['state_age_seconds'], 102)
        self.assertEqual(snapshot['expires_at'], active['expires_at'])
        self.assertEqual(snapshot['last_updated'], '2026-11-08T12:00:00.000+00:00')

    def test_duplicate_open_does_not_refresh_usage_evidence_or_reopen_the_buffer(self):
        self.record('Safari')
        before = self.settle()
        self.clock.now += 10
        self.record('Safari')
        after = self.settle()
        self.assert_active(after, 'Safari')
        self.assertEqual(after['state_updated_at'], before['state_updated_at'])
        self.assertEqual(after['expires_at'], before['expires_at'])
        self.assertEqual(after['last_updated'], '2026-11-09T12:00:12.000+00:00')
        self.clock.now = 1300
        self.assert_active(self.state.snapshot(), 'Safari')
        self.record('Safari')
        self.assertFalse(self.state.snapshot()['pending'])
        self.assert_active(self.settle(), 'Safari')

    def test_duplicate_pending_event_does_not_extend_the_window(self):
        self.record('Safari')
        self.clock.now += 1.9
        self.record('Safari')
        self.clock.now = 1002
        result = self.state.snapshot()
        self.assert_active(result, 'Safari')
        self.assertFalse(result['pending'])
        self.assertEqual(result['state_updated_at'], '2026-11-09T12:00:00.000+00:00')

    def test_long_reconciliation_window_does_not_delay_or_expire_an_opened_app(self):
        self.state = PhoneActivityState(buffer_seconds=60, clock=self.clock)
        self.record('Safari')
        self.assert_active(self.state.snapshot(), 'Safari')
        self.clock.now = 1059
        self.assert_active(self.state.snapshot(), 'Safari')
        self.assertTrue(self.state.snapshot()['pending'])
        result = self.settle(1)
        self.assert_active(result, 'Safari')
        self.assertFalse(result['pending'])

    def test_record_snapshot_and_advance_never_sleep_for_the_buffer_window(self):
        with patch('time.sleep', side_effect=AssertionError('State updates must be nonblocking')):
            self.record('Safari')
            self.state.advance()
            self.assert_active(self.state.snapshot(), 'Safari')
            self.assert_active(self.settle(), 'Safari')

    def test_state_snapshot_is_detached_and_restart_begins_inactive_without_history(self):
        self.record('Safari')
        snapshot = self.settle()
        snapshot.update(current_app='Modified', last_event='closed', is_stale=True)
        self.assert_active(self.state.snapshot(), 'Safari')
        fresh = PhoneActivityState(clock=self.clock).snapshot()
        self.assert_usage_contract(fresh)
        self.assertEqual(fresh['status'], 'INACTIVE')
        self.assertEqual(fresh['confidence'], 'none')
        self.assertIsNone(fresh['current_app'])
        self.assertIsNone(fresh['last_known_app'])

    def test_invalid_event_does_not_partially_change_state(self):
        self.record('Safari')
        original = self.settle()
        invalid = (('', 'opened', BASE), ('x' * 81, 'opened', BASE),
                   ('App\nName', 'opened', BASE), ('App\x00Name', 'closed', BASE),
                   (None, 'opened', BASE), ('unknown', 'opened', BASE),
                   ('UNKNOWN', 'opened', BASE), ('App', 'updated', BASE),
                   ('App', 'inactive', BASE), ('App', 'INACTIVE', BASE),
                   ('App', 'opened', BASE.replace(tzinfo=None)),
                   ('App', 'opened', '2026-11-09T12:00:00Z'),
                   ('App', 'opened', datetime.max.replace(tzinfo=UTC)))
        for app, event, stamp in invalid:
            with self.subTest(app=app, event=event, stamp=stamp):
                with self.assertRaises(ValueError):
                    self.state.record_event(app, event, stamp)
                self.assertEqual(self.state.snapshot(), original)

    def test_invalid_configuration_rejected_and_custom_buffer_has_no_ttl(self):
        for value in (-1, True, False, '300', float('nan'), float('inf'),
                      0.001, 1, 300, 86400, 86400.001, 86401, 1e308, 10 ** 400):
            with self.subTest(ttl=value):
                with self.assertRaises(ValueError):
                    PhoneActivityState(ttl_seconds=value)
        for value in (None, -1, -0.001, True, False, '2', float('nan'), float('inf'), 60.001):
            with self.subTest(buffer=value):
                with self.assertRaises(ValueError):
                    PhoneActivityState(buffer_seconds=value)
        custom = PhoneActivityState(ttl_seconds=0, buffer_seconds=0.5, clock=self.clock)
        custom.record_event('Safari', 'opened', BASE)
        self.clock.now += 0.5
        self.assert_active(custom.snapshot(), 'Safari')
        self.assertIsNone(custom.snapshot()['ttl_seconds'])
        self.assertEqual(custom.snapshot()['buffer_seconds'], 0.5)
        self.clock.now += 4.5
        self.assert_active(custom.snapshot(), 'Safari')

    def test_concurrent_events_remain_consistent_without_guessing_simultaneous_order(self):
        def worker(number):
            for index in range(20):
                self.state.record_event(f'App-{number}-{index}', 'opened', BASE)
                snapshot = self.state.snapshot()
                self.assert_usage_contract(snapshot)
                self.assertEqual(snapshot['status'], 'ACTIVE')
                self.assertIsNotNone(snapshot['current_app'])
                self.assertEqual(snapshot['last_event'], 'opened')
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(worker, range(8)))
        displayed = self.state.snapshot()['current_app']
        settled = self.settle()
        self.assert_usage_contract(settled)
        self.assertEqual(settled['current_app'], displayed)
        self.assertEqual(settled['confidence'], 'none')
        self.clock.now += 1
        self.record('Clearly Later App')
        self.assert_active(self.settle(), 'Clearly Later App')

    def test_shortcuts_input_never_claims_screen_off_or_confirmed_phone_inactivity(self):
        for app, event in (('Safari', 'opened'), ('unknown', 'closed'),
                           ('Maps', 'closed'), ('WeChat', 'opened')):
            self.record(app, event)
            self.assert_usage_contract(self.state.snapshot())
            snapshot = self.settle()
            self.assert_usage_contract(snapshot)
            self.assertEqual(snapshot['screen_state'], 'UNKNOWN')
            self.assertTrue(snapshot['is_inferred'])
            self.clock.now += 301
            unchanged = self.state.snapshot()
            self.assertEqual(unchanged['status'], snapshot['status'])
            self.assertEqual(unchanged['screen_state'], 'UNKNOWN')
        self.assertIs(state_module.PhoneActivityState, state_module.CurrentStateTracker)
        self.assertFalse(hasattr(self.state, 'confirm_inactive'))


if __name__ == '__main__':
    unittest.main()
