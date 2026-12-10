"""Firefox interaction opt-in/pause lease tests; no native hooks or real CSVs."""

import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data_collection/PC/browser'))
from browser_tracking import FirefoxInteractionTracking


class FakeMonitor:
    def __init__(self, callback):
        self.callback = callback
        self.running = False
        self.starts = 0
        self.stops = 0

    def start(self):
        self.running = True
        self.starts += 1
        return True

    def stop(self):
        self.running = False
        self.stops += 1


class BrowserTrackingTests(unittest.TestCase):
    def setUp(self):
        self.now = 100
        self.saved = []
        self.tracking = FirefoxInteractionTracking(lambda event, version: self.saved.append((event, version)),
                                                   monitor_factory=FakeMonitor, clock=lambda: self.now)
        self.monitor = self.tracking._monitor
        self.addCleanup(self.tracking.close)

    def test_only_opted_in_interactions_are_recorded_and_pause_drops_queued_events(self):
        event = {'service': 'chatgpt', 'interaction_type': 'mouse_wheel'}
        self.monitor.callback(event)
        self.assertEqual(self.saved, [])
        self.assertEqual(self.tracking.update(True, client_version='3.2.0'),
                         {'enabled': True, 'monitor_running': True})
        self.monitor.callback(event)
        self.assertEqual(self.saved, [(event, '3.2.0')])
        self.tracking.update(False)
        self.monitor.callback(event)
        self.assertEqual(len(self.saved), 1)
        self.assertFalse(self.monitor.running)

    def test_expired_lease_drops_events_then_stops_helper(self):
        self.tracking.update(True)
        self.now += 91
        self.monitor.callback({'service': 'chatgpt'})
        self.assertEqual(self.saved, [])
        self.tracking.sweep()
        self.assertFalse(self.monitor.running)
        self.assertFalse(self.tracking.status()['enabled'])

    def test_renewal_does_not_restart_monitor_and_maintains_custom_exclusions(self):
        self.tracking.update(True, 'chatgpt.com, example.com', '3.2.0')
        self.now += 60
        self.tracking.update(True, 'chatgpt.com', '3.2.1')
        self.now += 35
        self.tracking.sweep()
        self.assertTrue(self.monitor.running)
        self.assertEqual(self.monitor.starts, 1)
        self.monitor.callback({'service': 'chatgpt'})
        self.monitor.callback({'service': 'unknown'})
        self.assertEqual(self.saved, [])
        self.monitor.callback({'service': 'claude'})
        self.assertEqual(self.saved[0][1], '3.2.1')

    def test_invalid_settings_do_not_enable_monitor(self):
        for enabled, blocked, version in [('true', '', ''), (True, ['chatgpt.com'], ''),
                                           (True, '', {'version': '3.2.0'}), (True, 'x' * 4001, '')]:
            with self.assertRaises(ValueError):
                self.tracking.update(enabled, blocked, version)
        self.assertFalse(self.monitor.running)

    def test_pause_can_resume_but_receiver_shutdown_permanently_closes_monitor(self):
        self.tracking.update(True)
        self.tracking.update(False)
        self.tracking.update(True)
        self.assertEqual(self.monitor.starts, 2)
        self.tracking.close()
        self.assertEqual(self.tracking.update(True), {'enabled': False, 'monitor_running': False})
        self.monitor.callback({'service': 'chatgpt'})
        self.assertEqual(self.saved, [])
        self.assertEqual(self.monitor.starts, 2, 'Late HTTP handlers must not restart a closed receiver monitor')

    def page(self, kind='heartbeat', stamp='2026-11-09T04:58:26Z', browser='firefox'):
        return {'browser': browser, 'event_type': kind, 'event_at_utc': stamp,
                'received_at_utc': stamp}

    def append(self, row):
        self.saved.append(('page', row))
        return 'temporary.csv', True

    def sidebar(self, stamp='2026-11-09T04:58:25Z'):
        self.monitor.callback({'service': 'chatgpt', 'interaction_type': 'mouse_wheel',
                               'interaction_at_utc': stamp})

    def test_real_sidebar_interaction_wins_over_passive_main_heartbeat_until_main_input(self):
        self.tracking.update(True)
        self.sidebar()
        for kind in ('heartbeat', 'updated', 'window_focused', 'page_focused', 'focus_unverified', 'page_unfocused'):
            self.assertEqual(self.tracking.append_page_event(self.page(kind), self.append),
                             (None, False, 'interaction_priority'))
        self.now += 30
        self.assertEqual(self.tracking.append_page_event(self.page(), self.append)[2], 'interaction_priority',
                         'A fixed short delay must not reinstate an untouched selected tab')
        self.assertEqual(len(self.saved), 1, 'Only the genuine sidebar interaction was saved')
        self.monitor.on_context({'surface': 'main_tab', 'interaction_at_utc': '2026-11-09T04:59:00Z'})
        self.assertEqual(self.tracking.append_page_event(self.page(stamp='2026-11-09T04:59:01Z'), self.append),
                         ('temporary.csv', True, None))

    def test_older_queued_main_clear_cannot_override_newer_sidebar_input(self):
        self.tracking.update(True)
        self.sidebar('2026-11-09T04:58:26Z')
        self.monitor.on_context({'surface': 'main_tab', 'interaction_at_utc': '2026-11-09T04:58:25Z'})
        self.assertEqual(self.tracking.append_page_event(self.page(), self.append)[2], 'interaction_priority')
        self.monitor.on_context({'surface': 'main_tab', 'interaction_at_utc': '2026-11-09T04:58:27Z'})
        self.assertIsNone(self.tracking.append_page_event(self.page(stamp='2026-11-09T04:58:28Z'), self.append)[2])

    def test_explicit_tab_change_manual_or_main_keyboard_input_restores_page(self):
        self.tracking.update(True)
        for index, kind in enumerate(('activated', 'manual', 'page_interaction')):
            second = 25 + index * 10
            self.sidebar(f'2026-11-09T04:58:{second:02d}Z')
            self.assertIsNone(self.tracking.append_page_event(self.page(kind, stamp=f'2026-11-09T04:58:{second + 1:02d}Z'), self.append)[2])
            self.assertIsNone(self.tracking.append_page_event(self.page(stamp=f'2026-11-09T04:58:{second + 2:02d}Z'), self.append)[2])
        self.sidebar('2026-11-09T05:00:00Z')
        self.tracking.append_page_event(self.page('activated', stamp='2026-11-09T04:59:00Z'), self.append)
        self.assertEqual(self.tracking.append_page_event(self.page(stamp='2026-11-09T05:00:01Z'), self.append)[2],
                         'interaction_priority', 'An older delayed tab event must not clear newer input evidence')

    def test_other_browsers_and_allowed_sidebar_samples_are_not_suppressed(self):
        self.tracking.update(True)
        self.sidebar()
        self.assertIsNone(self.tracking.append_page_event(self.page(browser='chrome'), self.append)[2])
        self.assertIsNone(self.tracking.append_page_event(self.page('sidebar_activity'), self.append)[2])
        self.monitor.on_context({'surface': 'main_tab', 'interaction_at_utc': '2026-11-09T04:58:27Z'})
        self.assertEqual(self.tracking.append_page_event(self.page('sidebar_activity'), self.append)[2],
                         'interaction_priority', 'Stale sidebar keyboard focus must not override real main-page input')

    def test_pause_expiry_and_browser_ui_clear_or_limit_surface_priority(self):
        self.tracking.update(True)
        self.sidebar()
        self.tracking.update(False)
        self.tracking.update(True)
        self.assertIsNone(self.tracking.append_page_event(self.page(), self.append)[2])
        self.sidebar('2026-11-09T05:00:00Z')
        self.monitor.on_context({'surface': 'browser_ui', 'interaction_at_utc': '2026-11-09T05:00:01Z'})
        self.assertEqual(self.tracking.append_page_event(self.page(stamp='2026-11-09T05:00:02Z'), self.append)[2],
                         'interaction_priority')
        self.now += 91
        self.tracking.sweep()
        self.tracking.update(True)
        self.assertIsNone(self.tracking.append_page_event(self.page(), self.append)[2])


if __name__ == '__main__':
    unittest.main()
