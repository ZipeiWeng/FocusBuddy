"""HTTP integration checks; all records use temporary output directories."""

import csv
import importlib
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'data_collection/PC/browser'))
receiver = importlib.import_module('receiver')


class BrowserReceiverTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name) / 'browser'
        self.store_patch = patch.object(receiver, 'STORE', receiver.UnifiedActivityStore(self.directory))
        self.store_patch.start()
        self.now = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
        self.clock_patch = patch.object(receiver, 'utc_now', side_effect=lambda: self.now)
        self.clock_patch.start()
        self.log_patch = patch.object(receiver, 'log')
        self.log_patch.start()
        self.server = receiver.ThreadingHTTPServer(('127.0.0.1', 0), receiver.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.log_patch.stop()
        self.clock_patch.stop()
        self.store_patch.stop()
        self.temporary.cleanup()

    def event(self, browser, index=0):
        return {'source': 'browser_extension', 'browser': browser,
                'event_type': 'heartbeat', 'event_at_utc': f'2026-11-08T12:00:{index:02d}.000Z',
                'domain': 'example.com', 'path': '/lesson', 'url': 'https://example.com/lesson',
                'page_title': '课程标题', 'page_h1': 'Lesson', 'meta_description': 'Description',
                'visible_text_excerpt': '网页正文', 'content_allowed': True, 'client_version': '3.0.0'}

    def post(self, payload, route='/event'):
        request = urllib.request.Request(
            f'http://127.0.0.1:{self.server.server_port}{route}',
            data=json.dumps(payload).encode(),
            headers={'Content-Type': 'application/json',
                     'X-FocusBuddy-Source': 'browser-extension-v1'})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return response.status, json.load(response)
        except urllib.error.HTTPError as error:
            status = error.code
            error.close()
            return status, None

    def rows(self, day='2026-11-08'):
        path = self.directory / f'activity_timeline_{day}.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, receiver.UNIFIED_FIELDS)
            self.assertEqual(len(reader.fieldnames), 8)
            self.assertIn('source', reader.fieldnames)
            return list(reader)

    def test_all_browser_labels_share_one_file_with_tab_metadata_only(self):
        browsers = ['chrome', 'edge', 'firefox', 'brave', 'opera', 'vivaldi', 'safari', 'chromium']
        for browser in browsers:
            self.assertEqual(self.post(self.event(browser)), (200, {'ok': True, 'saved': True}))
        rows = self.rows()
        self.assertEqual(sorted(row['app_process'] for row in rows),
                         sorted(['chrome.exe', 'msedge.exe', 'firefox.exe', 'brave.exe',
                                 'opera.exe', 'vivaldi.exe', 'safari.exe', 'chromium.exe']))
        self.assertEqual(len(list(self.directory.glob('*.csv'))), 1)
        self.assertFalse(any(path.is_dir() for path in self.directory.iterdir()))
        for row in rows:
            self.assertEqual(row['source'], 'browser')
            self.assertEqual(row['activity_title'], '课程标题')
            self.assertNotIn('visible_text_excerpt', row)
            self.assertEqual(row['domain'], 'example.com')
            self.assertNotIn('url', row)
            self.assertNotIn('page_title', row)
            self.assertNotIn('content_allowed', row)

    def test_parallel_browser_posts_append_with_one_header_and_no_retries(self):
        events = [self.event(browser, index) for index in range(10)
                  for browser in ('chrome', 'edge', 'firefox')]
        with ThreadPoolExecutor(max_workers=6) as pool:
            outcomes = list(pool.map(self.post, events))
        self.assertTrue(all(status == 200 and result['saved'] for status, result in outcomes))
        self.assertEqual(len(self.rows()), 30)
        self.now = self.now.replace(minute=1)
        self.assertEqual(self.post(events[0]), (200, {'ok': True, 'saved': False}))
        self.assertEqual(len(self.rows()), 30)
        with (self.directory / 'activity_timeline_2026-11-08.csv').open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(sum(row == receiver.UNIFIED_FIELDS for row in csv.reader(stream)), 1)

    def test_utc_midnight_creates_new_file_without_altering_previous_day(self):
        self.now = datetime(2026, 11, 8, 23, 59, 59, tzinfo=timezone.utc)
        self.assertEqual(self.post(dict(self.event('chrome', 0), event_at_utc=self.now.isoformat()))[0], 200)
        old_path = self.directory / 'activity_timeline_2026-11-08.csv'
        original_bytes = old_path.read_bytes()
        self.now = datetime(2026, 11, 9, 0, 0, 1, tzinfo=timezone.utc)
        self.assertEqual(self.post(dict(self.event('firefox', 1), event_at_utc=self.now.isoformat()))[0], 200)
        self.assertEqual(old_path.read_bytes(), original_bytes)
        self.assertEqual(self.rows('2026-11-09')[0]['app_process'], 'firefox.exe')

    @unittest.skipUnless(sys.platform == 'win32', 'The existing PC sampler uses Windows APIs')
    def test_pc_samples_and_browser_posts_are_in_one_chronological_file(self):
        logger = importlib.import_module('focusbuddy_pc_logger')
        with patch.object(logger, 'DATA_FOLDER', self.directory):
            logger.save_row(datetime(2026, 11, 8, 12, 0, 2, tzinfo=timezone.utc),
                            'code.exe', 0, 'Project notes - Visual Studio Code', 'collected')
        # Browser events may arrive after a later PC sample but still sort by occurrence.
        self.assertEqual(self.post(self.event('chrome', 1)), (200, {'ok': True, 'saved': True}))
        rows = self.rows()
        self.assertEqual([row['source'] for row in rows], ['browser', 'pc'])
        self.assertEqual([row['event_type'] for row in rows], ['heartbeat', 'pc_sample'])
        self.assertEqual(rows[0]['app_process'], 'chrome.exe')
        self.assertEqual(rows[0]['activity_title'], self.event('chrome')['page_title'])
        self.assertEqual(rows[1]['app_process'], 'code.exe')
        self.assertEqual(rows[1]['activity_title'], 'Project notes - Visual Studio Code')
        self.assertEqual(len(list(self.directory.glob('*.csv'))), 1)
        self.assertEqual([row['timestamp_utc'] for row in rows], sorted(row['timestamp_utc'] for row in rows))
        self.assertFalse(any(path.name.startswith(('pc_activity_', 'browser_activity_')) for path in self.directory.iterdir()))

    def test_legacy_chrome_payload_and_invalid_browser(self):
        event = self.event('chrome')
        event.pop('browser')
        event['source'] = 'chrome_extension'
        self.assertEqual(self.post(event)[0], 200)
        self.assertEqual(self.rows()[0]['app_process'], 'chrome.exe')
        event['browser'] = '../other'
        self.assertEqual(self.post(event)[0], 400)
        self.assertEqual(len(self.rows()), 1)

    def test_old_schema_is_not_silently_overwritten(self):
        self.directory.mkdir()
        path = self.directory / 'activity_timeline_2026-11-08.csv'
        original = b'received_at_utc,event_type\r\n2026-11-08T10:00:00Z,manual\r\n'
        path.write_bytes(original)
        self.assertEqual(self.post(self.event('chrome'))[0], 409)
        self.assertEqual(path.read_bytes(), original)

    def test_malformed_csv_and_invalid_encoding_report_migration_without_changes(self):
        self.directory.mkdir()
        path = self.directory / 'activity_timeline_2026-11-08.csv'
        header = (','.join(receiver.UNIFIED_FIELDS) + '\r\n').encode()
        for original in (header + b'"unterminated', header + b'\xff\xfe',
                         (','.join(receiver.UNIFIED_FIELDS) + ',\r\n').encode()):
            with self.subTest(original=original[:20]):
                path.write_bytes(original)
                self.assertEqual(self.post(self.event('chrome'))[0], 409)
                self.assertEqual(path.read_bytes(), original)

    def test_main_page_focus_loss_is_a_content_free_boundary(self):
        payload = self.event('firefox')
        payload['event_type'] = 'page_unfocused'
        self.assertEqual(self.post(payload)[0], 200)
        row = self.rows()[0]
        self.assertEqual(row['event_type'], 'page_unfocused')
        for field in receiver.WEBPAGE_FIELDS:
            self.assertEqual(row.get(field, ''), '')
        self.assertEqual(row['activity_title'], '')
        self.assertEqual(row['activity_surface'], 'unknown')
        self.assertNotIn('content_allowed', row)

    def test_unverified_focus_retains_only_selected_tab_metadata(self):
        payload = self.event('firefox')
        payload['event_type'] = 'focus_unverified'
        self.assertEqual(self.post(payload)[0], 200)
        row = self.rows()[0]
        self.assertEqual(row['domain'], 'example.com')
        self.assertEqual(row['activity_title'], payload['page_title'])
        self.assertEqual(row['activity_surface'], 'unknown')
        self.assertNotIn('visible_text_excerpt', row)
        self.assertNotIn('content_allowed', row)

    def test_sidebar_metadata_never_preserves_chat_text_or_conversation_urls(self):
        payload = self.event('firefox')
        payload.update(event_type='sidebar_activity', domain='chatgpt.com',
                       path='/c/synthetic-conversation', url='https://chatgpt.com/c/synthetic-conversation',
                       page_title='课程规划 - ChatGPT')
        self.assertEqual(self.post(payload)[0], 200)
        row = self.rows()[0]
        self.assertEqual(row['activity_title'], '课程规划 - ChatGPT')
        self.assertEqual(row['domain'], 'chatgpt.com')
        self.assertEqual(row['activity_surface'], 'sidebar')
        self.assertNotIn('url', row)
        self.assertNotIn('path', row)
        self.assertNotIn('synthetic-conversation', str(row))
        for field in ('page_h1', 'meta_description', 'visible_text_excerpt'):
            self.assertEqual(row.get(field, ''), '')
        self.assertNotIn('content_allowed', row)
        payload['domain'] = 'example.com'
        self.assertEqual(self.post(payload)[0], 400)
        self.assertEqual(len(self.rows()), 1)

    def test_sidebar_missing_or_malformed_title_uses_service_fallback(self):
        for index, title in enumerate(('', None, {'body': 'Synthetic body that must not become a title'})):
            payload = self.event('firefox', index)
            payload.update(event_type='sidebar_activity', domain='chatgpt.com', page_title=title)
            self.assertEqual(self.post(payload)[0], 200)
        rows = self.rows()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row['activity_title'] == 'ChatGPT (Firefox sidebar)' for row in rows))
        self.assertTrue(all('visible_text_excerpt' not in row for row in rows))

    def test_chrome_ai_tab_title_is_saved_without_chat_body_or_private_url(self):
        for index, domain in enumerate(('chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com')):
            payload = self.event('chrome', index)
            payload.update(domain=domain, path='/c/synthetic-conversation',
                           url=f'https://{domain}/c/synthetic-conversation?private=query#fragment',
                           page_title='课程研究与规划 - ChatGPT')
            self.assertEqual(self.post(payload)[0], 200)
        rows = self.rows()
        self.assertEqual(len(rows), 4)
        for row in rows:
            self.assertEqual(row['app_process'], 'chrome.exe')
            self.assertEqual(row['activity_title'], '课程研究与规划 - ChatGPT')
            self.assertIn(row['domain'], ('chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com'))
            self.assertNotIn('path', row)
            self.assertNotIn('url', row)
            self.assertNotIn('synthetic-conversation', str(row))
            self.assertNotIn('content_allowed', row)
            for field in ('page_h1', 'meta_description', 'visible_text_excerpt'):
                self.assertEqual(row.get(field, ''), '')

    def test_native_sidebar_context_requires_extension_header(self):
        url = f'http://127.0.0.1:{self.server.server_port}/focus-context'
        with patch.object(receiver, 'probe_firefox_sidebar') as probe:
            with self.assertRaises(urllib.error.HTTPError) as result:
                urllib.request.urlopen(url, timeout=5)
            self.assertEqual(result.exception.code, 403)
            result.exception.close()
            probe.assert_not_called()
            probe.return_value = {'surface': 'sidebar', 'service': 'chatgpt',
                                  'evidence': 'focused_sidebar_web_area'}
            request = urllib.request.Request(url, headers={'X-FocusBuddy-Source': 'browser-extension-v1'})
            with urllib.request.urlopen(request, timeout=5) as response:
                context = json.load(response)
            self.assertEqual(context['service'], 'chatgpt')
            self.assertIn('sampled_at_utc', context)
            self.assertFalse(self.directory.exists(), 'Context checks must not create CSVs')

    def test_native_mouse_interactions_write_without_any_textbox_focus_probe(self):
        event = {'surface': 'sidebar', 'service': 'chatgpt', 'evidence': 'mouse_sidebar_web_area',
                 'conversation_title': '课程规划 - ChatGPT', 'interaction_type': 'mouse_wheel',
                 'interaction_at_utc': '2026-11-08T12:00:00.000Z'}
        with patch.object(receiver, 'probe_firefox_sidebar') as focus_probe:
            receiver.record_sidebar_interaction(event, '3.2.0')
            receiver.record_sidebar_interaction(event, '3.2.0')
            event = dict(event, interaction_type='mouse_click', interaction_at_utc='2026-11-08T12:00:01.000Z')
            receiver.record_sidebar_interaction(event, '3.2.0')
            focus_probe.assert_not_called()
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual([row['event_type'] for row in rows], ['sidebar_scroll', 'sidebar_click'])
        for row in rows:
            self.assertEqual(row['app_process'], 'firefox.exe')
            self.assertEqual(row['activity_title'], '课程规划 - ChatGPT')
            self.assertEqual(row['activity_surface'], 'sidebar')
            self.assertEqual(row['domain'], 'chatgpt.com')
            self.assertEqual(row['source'], 'browser')
            self.assertNotIn('collector_source', row)
            self.assertNotIn('visible_text_excerpt', row)
            self.assertNotIn('content_allowed', row)
            self.assertNotIn('url', row)

    def test_firefox_opt_in_lease_endpoint_does_not_write_a_csv(self):
        payload = {'source': 'browser_extension', 'browser': 'firefox', 'enabled': True,
                   'extra_blocked': '', 'client_version': '3.2.0'}
        with patch.object(receiver, 'TRACKING') as tracking:
            tracking.update.return_value = {'enabled': True, 'monitor_running': True}
            status, reply = self.post(payload, route='/tracking-status')
            self.assertEqual(status, 200)
            self.assertTrue(reply['monitor_running'])
            tracking.update.assert_called_once_with(True, '', '3.2.0')
            tracking.update.reset_mock()
            self.assertEqual(self.post(dict(payload, browser='chrome'), route='/tracking-status')[0], 400)
            tracking.update.assert_not_called()
            self.assertFalse(self.directory.exists())

    def test_receiver_shutdown_and_idle_tick_manage_interaction_monitor(self):
        with patch.object(receiver, 'TRACKING') as tracking:
            server = receiver.ReceiverServer(('127.0.0.1', 0), receiver.Handler)
            server.service_actions()
            tracking.sweep.assert_called_once()
            server.server_close()
            tracking.close.assert_called_once()

    def test_replayed_sidebar_scroll_then_shopping_heartbeat_keeps_real_interaction(self):
        class Monitor:
            def __init__(self, callback):
                self.callback = callback
                self.running = False

            def start(self):
                self.running = True
                return True

            def stop(self):
                self.running = False

        self.now = datetime(2026, 11, 9, 4, 58, 26, tzinfo=timezone.utc)
        tracking = receiver.FirefoxInteractionTracking(receiver.record_sidebar_interaction,
                                                       monitor_factory=Monitor, clock=lambda: 0)
        self.addCleanup(tracking.close)
        tracking.update(True, client_version='3.2.1')
        with patch.object(receiver, 'TRACKING', tracking):
            tracking._monitor.callback({'surface': 'sidebar', 'service': 'chatgpt',
                                        'evidence': 'mouse_sidebar_web_area',
                                        'conversation_title': 'Synthetic course conversation',
                                        'interaction_type': 'mouse_wheel',
                                        'interaction_at_utc': '2026-11-09T04:58:25Z'})
            candidate = self.event('firefox')
            candidate.update(event_type='heartbeat', domain='www.sainsburys.co.uk',
                             event_at_utc='2026-11-09T04:58:26Z')
            status, receipt = self.post(candidate)
            self.assertEqual(status, 200)
            self.assertEqual(receipt, {'ok': True, 'saved': False, 'reason': 'interaction_priority'})
            self.assertEqual([row['event_type'] for row in self.rows('2026-11-09')], ['sidebar_scroll'])
            tracking._monitor.on_context({'surface': 'main_tab', 'interaction_at_utc': '2026-11-09T04:58:27Z'})
            candidate['event_at_utc'] = '2026-11-09T04:58:28Z'
            self.assertEqual(self.post(candidate), (200, {'ok': True, 'saved': True}))
            self.assertEqual([row['event_type'] for row in self.rows('2026-11-09')],
                             ['sidebar_scroll', 'heartbeat'])


if __name__ == '__main__':
    unittest.main()
