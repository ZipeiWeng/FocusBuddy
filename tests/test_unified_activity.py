"""One chronological CSV for PC samples and browser events; synthetic data only."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


PC_MODULE_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'PC'
if str(PC_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(PC_MODULE_DIR))
import unified_activity as unified


UTC = timezone.utc
BASE = datetime(2026, 11, 9, 10, tzinfo=UTC)
COMPACT_FIELDS = ['timestamp_utc', 'source', 'app_process', 'activity_title', 'domain',
                  'activity_surface', 'idle_seconds', 'event_type']
WIDE_FIELDS = ['timestamp_utc', 'timestamp_local', 'timestamp_unix_ms', 'source',
               'event_type', 'app_process', 'window_title', 'title_status', 'idle_seconds',
               'browser', 'activity_surface', 'activity_title', 'domain', 'path', 'url',
               'page_title', 'received_at_utc', 'event_at_utc', 'time_basis',
               'collector_source', 'client_version']


def at(seconds=0):
    return BASE + timedelta(seconds=seconds)


def browser_row(seconds=0, browser='chrome', **values):
    row = dict(received_at_utc=at(seconds + 0.25).isoformat(timespec='milliseconds'),
               event_at_utc=at(seconds).isoformat(timespec='milliseconds'),
               source='browser_extension', browser=browser, event_type='activated',
               domain='www.youtube.com', path='/watch', url='https://www.youtube.com/watch',
               page_title=f'Synthetic video {seconds}', content_allowed=1,
               page_h1='BODY_SENTINEL_H1', meta_description='BODY_SENTINEL_META',
               visible_text_excerpt='BODY_SENTINEL_EXCERPT', client_version='test')
    row.update(values)
    return row


def wide_row(seconds=0, **values):
    stamp = at(seconds)
    row = dict.fromkeys(WIDE_FIELDS, '')
    row.update(timestamp_utc=stamp.isoformat(timespec='microseconds'),
               timestamp_local=stamp.isoformat(timespec='microseconds'),
               timestamp_unix_ms=str(int(stamp.timestamp() * 1000)), source='browser',
               event_type='activated', app_process='chrome.exe', browser='chrome',
               activity_surface='main_tab', activity_title='Synthetic video',
               domain='www.youtube.com', path='/watch', url='https://www.youtube.com/watch?v=one',
               page_title='Synthetic video', received_at_utc=stamp.isoformat(timespec='microseconds'),
               event_at_utc=stamp.isoformat(timespec='microseconds'), time_basis='event_at_utc',
               collector_source='browser_extension', client_version='test')
    row.update(values)
    return row


class UnifiedActivityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_unified_')
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'activityTimeline'
        self.store = unified.UnifiedActivityStore(self.output)

    def read(self, path=None):
        path = path or self.output / 'activity_timeline_2026-11-09.csv'
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            self.assertEqual(reader.fieldnames, unified.FIELDS)
            rows = list(reader)
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        self.assertEqual(path.read_bytes().count(b'\xef\xbb\xbf'), 1)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            self.assertEqual(list(csv.reader(stream)).count(unified.FIELDS), 1)
        self.assertEqual([row['timestamp_utc'] for row in rows], sorted(row['timestamp_utc'] for row in rows))
        return rows

    def write_wide(self, rows):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / 'activity_timeline_2026-11-09.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, WIDE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def assert_verified_backup(self, original):
        originals = list(self.output.glob('backups/*/original.csv'))
        matches = [path for path in originals if path.read_bytes() == original]
        self.assertTrue(matches, 'The complete old CSV must remain as a byte-for-byte backup')
        manifest_path = matches[0].with_name('manifest.json')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertIn(hashlib.sha256(original).hexdigest(), json.dumps(manifest))
        return matches[0]

    def test_pc_and_three_browsers_are_complete_in_one_chronological_file(self):
        first = self.store.append_pc_sample(at(0), 'code.exe', 0.5, 'report.py - VS Code', 'collected')
        paths = [self.store.append_browser_event(browser_row(second, browser))[0]
                 for second, browser in ((1, 'chrome'), (2, 'edge'), (3, 'firefox'))]
        last = self.store.append_pc_sample(at(4), 'winword.exe', None, 'Report.docx - Word', 'collected')
        self.assertEqual(set([first, last, *paths]), {first})
        self.assertEqual(first.name, 'activity_timeline_2026-11-09.csv')
        self.assertEqual(list(self.output.glob('*.csv')), [first])
        rows = self.read(first)
        self.assertEqual(len(rows), 5)
        self.assertEqual(unified.FIELDS, COMPACT_FIELDS)
        self.assertEqual([row['source'] for row in rows], ['pc', 'browser', 'browser', 'browser', 'pc'])
        self.assertEqual([row['event_type'] for row in rows],
                         ['pc_sample', 'activated', 'activated', 'activated', 'pc_sample'])
        self.assertEqual([row['app_process'] for row in rows[1:4]], ['chrome.exe', 'msedge.exe', 'firefox.exe'])
        self.assertEqual(rows[0]['activity_title'], 'report.py - VS Code')
        self.assertEqual(rows[4]['activity_title'], 'Report.docx - Word')
        self.assertEqual(rows[4]['idle_seconds'], '')
        self.assertEqual(rows[1]['activity_title'], 'Synthetic video 1')

    def test_browser_without_pc_coverage_is_still_saved(self):
        path, saved = self.store.append(browser_row())
        self.assertTrue(saved)
        rows = self.read(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['source'], 'browser')
        self.assertEqual(rows[0]['app_process'], 'chrome.exe')
        self.assertEqual(rows[0]['activity_title'], 'Synthetic video 0')

    def test_late_event_inserts_at_event_time_without_losing_other_software(self):
        self.store.append_pc_sample(at(0), 'code.exe', 0, 'First editor', 'collected')
        self.store.append_pc_sample(at(10), 'winword.exe', 0, 'Later document', 'collected')
        row = browser_row(5, received_at_utc=at(20).isoformat())
        path, _ = self.store.append_browser_event(row)
        rows = self.read(path)
        self.assertEqual([record['app_process'] for record in rows], ['code.exe', 'chrome.exe', 'winword.exe'])
        self.assertEqual(datetime.fromisoformat(rows[1]['timestamp_utc']), datetime.fromisoformat(row['event_at_utc']))

    def test_invalid_event_time_falls_back_to_receipt_and_keeps_row(self):
        row = browser_row(0, event_at_utc='invalid-client-time')
        path, _ = self.store.append_browser_event(row)
        saved = self.read(path)[0]
        self.assertEqual(datetime.fromisoformat(saved['timestamp_utc']), datetime.fromisoformat(row['received_at_utc']))

    def test_sidebar_and_unknown_focus_are_not_relabelled_as_main_page(self):
        self.store.append_browser_event(browser_row(0, 'firefox', event_type='sidebar_scroll',
                                                   source='native_sidebar', domain='chatgpt.com',
                                                   path='/c/private-id', url='https://chatgpt.com/c/private-id',
                                                   page_title='Conversation title'))
        self.store.append_browser_event(browser_row(1, 'firefox', event_type='focus_unverified'))
        self.store.append_browser_event(browser_row(2, 'firefox', event_type='page_unfocused',
                                                   domain='', path='', url='', page_title=''))
        rows = self.read()
        self.assertEqual(rows[0]['activity_surface'], 'sidebar')
        self.assertEqual(rows[0]['activity_title'], 'Conversation title')
        self.assertEqual(rows[0]['event_type'], 'sidebar_scroll')
        self.assertNotEqual(rows[1]['activity_surface'], 'main_tab')
        self.assertNotEqual(rows[2]['activity_surface'], 'main_tab')

    def test_no_page_body_or_ai_conversation_id_is_copied(self):
        path, _ = self.store.append_browser_event(browser_row(
            domain='chatgpt.com', path='/c/PRIVATE_CONVERSATION_ID',
            url='https://chatgpt.com/c/PRIVATE_CONVERSATION_ID', page_title='Course discussion'))
        text = path.read_text(encoding='utf-8-sig')
        for value in ('BODY_SENTINEL', 'PRIVATE_CONVERSATION_ID', 'visible_text_excerpt',
                      'page_h1', 'meta_description'):
            self.assertNotIn(value, text)
        row = self.read(path)[0]
        self.assertEqual(row['domain'], 'chatgpt.com')
        self.assertEqual(row['activity_title'], 'Course discussion')
        self.assertEqual(set(row), set(COMPACT_FIELDS))

    def test_disabled_title_is_never_written_and_collected_title_is_csv_safe(self):
        self.store.append_pc_sample(at(0), 'wechat.exe', 0, 'UNAUTHORIZED_TITLE', 'disabled')
        path = self.store.append_pc_sample(at(1), 'code.exe', 0, '=SUM(1,2)\n第二行\x00', 'collected')
        rows = self.read(path)
        self.assertEqual(rows[0]['activity_title'], '')
        self.assertNotIn('UNAUTHORIZED_TITLE', path.read_text(encoding='utf-8-sig'))
        self.assertTrue(rows[1]['activity_title'].startswith("'="))
        self.assertIn('第二行', rows[1]['activity_title'])
        self.assertNotIn('\n', rows[1]['activity_title'])
        self.assertNotIn('\x00', rows[1]['activity_title'])

    def test_utc_day_rotation_handles_local_pc_date_and_browser_event_date(self):
        local = timezone(timedelta(hours=14))
        early = datetime(2026, 11, 10, 0, 0, tzinfo=local)
        first = self.store.append_pc_sample(early, 'code.exe', 0)
        before = first.read_bytes()
        boundary = datetime(2026, 11, 10, 0, 0, tzinfo=UTC)
        row = browser_row(event_at_utc=boundary.isoformat(), received_at_utc=(boundary + timedelta(seconds=1)).isoformat())
        second, _ = self.store.append_browser_event(row)
        self.assertEqual(first.name, 'activity_timeline_2026-11-09.csv')
        self.assertEqual(second.name, 'activity_timeline_2026-11-10.csv')
        self.assertEqual(first.read_bytes(), before)
        self.assertEqual(datetime.fromisoformat(self.read(first)[0]['timestamp_utc']), early)
        self.assertEqual(len(self.read(second)), 1)

    def test_browser_retry_deduplicates_across_store_instances_but_pc_title_changes_survive(self):
        path, first = self.store.append_browser_event(browser_row())
        retry = browser_row(received_at_utc=at(20).isoformat(), client_version='new-version')
        _, second = unified.UnifiedActivityStore(self.output).append_browser_event(retry)
        self.assertTrue(first)
        self.assertFalse(second)
        self.store.append_pc_sample(at(1), 'code.exe', 0, 'First file', 'collected')
        self.store.append_pc_sample(at(1), 'code.exe', 0, 'Second file', 'collected')
        self.assertEqual(len(self.read(path)), 3)

    def test_same_time_title_and_domain_with_distinct_urls_both_append(self):
        first_event = browser_row(0, url='https://www.youtube.com/watch?v=FIRST')
        second_event = browser_row(0, url='https://www.youtube.com/watch?v=SECOND')
        path, first_saved = self.store.append_browser_event(first_event)
        _, second_saved = self.store.append_browser_event(second_event)
        self.assertTrue(first_saved)
        self.assertTrue(second_saved, 'Removing the URL column must not drop a distinct original event')
        rows = self.read(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], rows[1], 'The public compact values may be identical for distinct URLs')
        retry = dict(first_event, received_at_utc=at(20).isoformat(), client_version='later-version')
        _, retry_saved = unified.UnifiedActivityStore(self.output).append_browser_event(retry)
        self.assertFalse(retry_saved, 'A retry of the first URL must still be recognized in the running process')
        self.assertEqual(len(self.read(path)), 2)

    def test_history_merge_keeps_distinct_urls_with_equal_compact_values(self):
        events = [browser_row(0, url='https://www.youtube.com/watch?v=FIRST'),
                  browser_row(0, url='https://www.youtube.com/watch?v=SECOND')]
        records = [unified.make_browser_record(event) for event in events]
        report = self.store.merge_records(records)
        self.assertEqual(report['records_added'], 2)
        path = self.output / 'activity_timeline_2026-11-09.csv'
        rows = self.read(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], rows[1])
        original = path.read_bytes()
        repeated = self.store.merge_records([unified.make_browser_record(event) for event in events])
        self.assertEqual(repeated['records_added'], 0)
        self.assertEqual(path.read_bytes(), original)

    def test_unchanged_activity_still_keeps_every_two_second_sample(self):
        for second in range(0, 20, 2):
            self.store.append_pc_sample(at(second), 'code.exe', 0, 'Same file', 'collected')
        rows = self.read()
        self.assertEqual(len(rows), 10)
        self.assertEqual([datetime.fromisoformat(row['timestamp_utc']) for row in rows],
                         [at(second) for second in range(0, 20, 2)])
        self.assertTrue(all(row['activity_title'] == 'Same file' for row in rows))

    def test_wide_conversion_keeps_every_row_and_equal_time_order(self):
        old_rows = [wide_row(0, activity_title='Z first', page_title='Z first'),
                    wide_row(0, activity_title='A second', page_title='A second', url='https://example.com/one'),
                    wide_row(0, activity_title='A second', page_title='A second', url='https://example.com/two'),
                    wide_row(2, source='pc', event_type='pc_sample', app_process='code.exe', activity_surface='application',
                             activity_title='Same editor', domain='', idle_seconds='0')]
        path = self.write_wide(old_rows)
        original = path.read_bytes()
        self.store.migrate_existing_files()
        rows = self.read(path)
        self.assertEqual(rows, [{field: old[field] for field in COMPACT_FIELDS} for old in old_rows])
        self.assertEqual(len(rows), len(old_rows))
        self.assertEqual(rows[1], rows[2], 'Dropping URL must not collapse formerly distinct rows')
        self.assert_verified_backup(original)
        before_second_run = path.read_bytes()
        backup_count = len(list(self.output.glob('backups/*/original.csv')))
        self.store.migrate_existing_files()
        self.assertEqual(path.read_bytes(), before_second_run)
        self.assertEqual(len(list(self.output.glob('backups/*/original.csv'))), backup_count)

    def test_append_automatically_converts_wide_schema_without_reducing_rows(self):
        old_rows = [wide_row(0, url='https://example.com/one'), wide_row(0, url='https://example.com/two')]
        path = self.write_wide(old_rows)
        original = path.read_bytes()
        self.store.append_pc_sample(at(2), 'code.exe', 0, 'New editor', 'collected')
        rows = self.read(path)
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0], rows[1])
        self.assertEqual(rows[-1]['activity_title'], 'New editor')
        self.assert_verified_backup(original)

    def test_failed_compact_conversion_keeps_original_and_verified_backup(self):
        path = self.write_wide([wide_row(0), wide_row(2)])
        original = path.read_bytes()
        with patch.object(unified.os, 'replace', side_effect=OSError('Synthetic conversion failure')):
            with self.assertRaises(OSError):
                self.store.migrate_existing_files()
        self.assertEqual(path.read_bytes(), original)
        self.assert_verified_backup(original)

    def test_existing_duplicate_compact_rows_survive_merge_and_late_insert(self):
        row = unified.make_pc_record(at(0), 'code.exe', 0, 'Same editor', 'collected')
        self.output.mkdir(parents=True)
        path = self.output / 'activity_timeline_2026-11-09.csv'
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, COMPACT_FIELDS)
            writer.writeheader()
            writer.writerows([row, row])
        new = unified.make_pc_record(at(2), 'winword.exe', 0, 'Next document', 'collected')
        self.store.merge_records([row, new])
        self.assertEqual(len(self.read(path)), 3)
        self.assertEqual(sum(item == row for item in self.read(path)), 2)
        self.store.append_browser_event(browser_row(-1))
        self.assertEqual(len(self.read(path)), 4)
        self.assertEqual(sum(item == row for item in self.read(path)), 2)
        unchanged = path.read_bytes()
        self.store.merge_records([row, new])
        self.assertEqual(path.read_bytes(), unchanged)

    def test_concurrent_threads_share_one_ordered_file_and_one_header(self):
        stores = [unified.UnifiedActivityStore(self.output) for _ in range(6)]
        def append(number):
            store = stores[number % len(stores)]
            if number % 2:
                store.append_pc_sample(at(number / 10), 'code.exe', number, f'File {number}', 'collected')
            else:
                store.append_browser_event(browser_row(number / 10, ['chrome', 'edge', 'firefox'][number % 3]))
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(append, reversed(range(60))))
        self.assertEqual(len(self.read()), 60)
        self.assertEqual(len(list(self.output.glob('*.csv'))), 1)

    def test_independent_processes_preserve_all_mixed_events_in_order(self):
        worker = """
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from unified_activity import UnifiedActivityStore
store = UnifiedActivityStore(Path(sys.argv[2]))
base = datetime(2026, 11, 9, 10, tzinfo=timezone.utc)
number = int(sys.argv[3])
for item in reversed(range(10)):
    stamp = base + timedelta(milliseconds=number * 10 + item)
    if number % 2:
        store.append_pc_sample(stamp, 'code.exe', 0, 'File ' + str(item), 'collected')
    else:
        store.append_browser_event({'event_at_utc': stamp.isoformat(), 'received_at_utc': stamp.isoformat(), 'source': 'browser_extension', 'browser': 'firefox', 'event_type': 'manual', 'domain': 'example.com', 'path': '/', 'url': 'https://example.com/', 'page_title': 'Page ' + str(item), 'client_version': 'test'})
"""
        workers = [subprocess.Popen([sys.executable, '-B', '-c', worker, str(PC_MODULE_DIR), str(self.output), str(number)],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                   for number in range(3)]
        try:
            for process in workers:
                stdout, stderr = process.communicate(timeout=30)
                self.assertEqual(process.returncode, 0, stdout + stderr)
        finally:
            for process in workers:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
        self.assertEqual(len(self.read()), 30)

    def test_legacy_duration_output_is_backed_up_byte_for_byte(self):
        self.output.mkdir(parents=True)
        path = self.output / 'activity_timeline_2026-11-09.csv'
        fields = ['start_at_utc', 'end_at_utc', 'duration_seconds', 'app_process',
                  'window_title', 'title_status', 'browser', 'activity_surface',
                  'activity_title', 'domain', 'url', 'input_state', 'context_status',
                  'evidence', 'last_browser_event_at_utc', 'last_browser_event_type',
                  'browser_time_basis', 'pc_sample_count']
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            writer.writerow(dict.fromkeys(fields, 'OLD_SUMMARY_SENTINEL'))
        original = path.read_bytes()
        self.store.append_pc_sample(at(0), 'code.exe', 0, 'New file', 'collected')
        backups = [candidate for candidate in self.output.rglob('*.csv') if candidate != path]
        self.assertTrue(any(candidate.read_bytes() == original for candidate in backups))
        self.assertEqual(len(self.read(path)), 1)
        self.assertNotIn('OLD_SUMMARY_SENTINEL', path.read_text(encoding='utf-8-sig'))

    def test_unknown_header_refuses_append_without_changing_file(self):
        self.output.mkdir(parents=True)
        path = self.output / 'activity_timeline_2026-11-09.csv'
        original = b'unknown,user_data\r\nkeep,all\r\n'
        path.write_bytes(original)
        with self.assertRaises(unified.UnifiedSchemaError):
            self.store.append_pc_sample(at(), 'code.exe', 0)
        self.assertEqual(path.read_bytes(), original)

    def test_historical_merge_preserves_live_events_and_is_idempotent(self):
        self.store.append_browser_event(browser_row(1))
        records = [
            unified.make_pc_record(at(0), 'code.exe', 1.2, '', 'legacy'),
            unified.make_browser_record(browser_row(1)),
            unified.make_pc_record(at(2), 'winword.exe', 0, 'Historical document', 'collected'),
        ]
        first = self.store.merge_records(records)
        self.assertEqual(first['records_added'], 2)
        self.assertEqual(len(self.read()), 3)
        original = (self.output / 'activity_timeline_2026-11-09.csv').read_bytes()
        second = self.store.merge_records(records)
        self.assertEqual(second['records_added'], 0)
        self.assertEqual((self.output / 'activity_timeline_2026-11-09.csv').read_bytes(), original)

    def test_failed_out_of_order_atomic_insert_preserves_existing_file(self):
        path = self.store.append_pc_sample(at(10), 'code.exe', 0)
        original = path.read_bytes()
        with patch.object(unified.os, 'replace', side_effect=OSError('Synthetic replace failure')):
            with self.assertRaises(OSError):
                self.store.append_browser_event(browser_row(5))
        self.assertEqual(path.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
