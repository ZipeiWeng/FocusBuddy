"""Historical imports preserve every PC/browser observation in one sorted CSV."""

import csv
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

PC_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'PC'
if str(PC_DIR) not in sys.path:
    sys.path.insert(0, str(PC_DIR))
import build_activity_timeline as timeline
from unified_activity import FIELDS, UnifiedActivityStore, make_pc_record
from browser.browser_storage import FIELDS as BROWSER_FIELDS
from pc_storage import LEGACY_FIELDS, PC_FIELDS

UTC = timezone.utc
BASE = datetime(2026, 11, 8, 12, tzinfo=UTC)


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def pc_row(seconds=0, app='code.exe', **values):
    stamp = BASE + timedelta(seconds=seconds)
    row = dict(timestamp_local=stamp.isoformat(), timestamp_unix_ms=str(int(stamp.timestamp() * 1000)),
               source='pc', app_process=app, idle_seconds='0', window_title='', title_status='disabled')
    row.update(values)
    return row


def browser_row(seconds=0, **values):
    stamp = BASE + timedelta(seconds=seconds)
    row = dict.fromkeys(BROWSER_FIELDS, '')
    row.update(received_at_utc=stamp.isoformat(), event_at_utc=stamp.isoformat(),
               source='browser_extension', browser='firefox', event_type='activated',
               domain='example.com', path='/', url='https://example.com/',
               page_title='Synthetic webpage', content_allowed='0', client_version='3.2.1')
    row.update(values)
    return row


class HistoricalUnifiedImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='focusbuddy_unified_history_')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pc = self.root / 'pc_old'
        self.browser = self.root / 'browser_old'
        self.output = self.root / 'shared'

    def generate(self, **settings):
        return timeline.generate_timeline(self.pc, self.browser, self.output, **settings)

    def rows(self, day='2026-11-08'):
        with (self.output / f'activity_timeline_{day}.csv').open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            self.assertEqual(reader.fieldnames, FIELDS)
            return list(reader)

    def original_csv_bytes(self):
        return {str(path): path.read_bytes() for root in (self.pc, self.browser) for path in root.rglob('*.csv')}

    def test_pc_and_browser_rows_remain_independent_and_sort_by_actual_time(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', PC_FIELDS, [
            pc_row(2, 'winword.exe', window_title='Course report.docx', title_status='collected'),
            pc_row(0, 'code.exe', window_title='FocusBuddy - editor', title_status='collected'),
        ])
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [browser_row(1)])
        originals = self.original_csv_bytes()
        report = self.generate()
        rows = self.rows()
        self.assertEqual(report['pc_samples'], 2)
        self.assertEqual(report['browser_events'], 1)
        self.assertEqual([row['source'] for row in rows], ['pc', 'browser', 'pc'])
        self.assertEqual([row['event_type'] for row in rows], ['pc_sample', 'activated', 'pc_sample'])
        self.assertEqual([row['app_process'] for row in rows], ['code.exe', 'firefox.exe', 'winword.exe'])
        self.assertEqual([row['activity_title'] for row in rows], ['FocusBuddy - editor', 'Synthetic webpage', 'Course report.docx'])
        self.assertEqual([row['timestamp_utc'] for row in rows], sorted(row['timestamp_utc'] for row in rows))
        self.assertNotIn('duration_seconds', FIELDS)
        self.assertEqual(self.original_csv_bytes(), originals)

    def test_browser_without_any_pc_sample_is_imported(self):
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [browser_row(0), browser_row(2)])
        self.generate()
        self.assertEqual(len(self.rows()), 2)
        self.assertTrue(all(row['app_process'] == 'firefox.exe' and row['event_type'] == 'activated'
                            for row in self.rows()))
        self.assertTrue(all(row['source'] == 'browser' for row in self.rows()))

    def test_pc_without_browser_and_legacy_five_columns_are_imported(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [pc_row(0), pc_row(2)])
        self.generate()
        self.assertEqual(len(self.rows()), 2)
        self.assertTrue(all(row['event_type'] == 'pc_sample' for row in self.rows()))
        self.assertTrue(all(row['activity_title'] == '' for row in self.rows()))
        self.assertTrue(all('title_status' not in row and 'window_title' not in row for row in self.rows()))

    def test_existing_live_records_remain_when_importing_history(self):
        UnifiedActivityStore(self.output).merge_records([make_pc_record(BASE + timedelta(seconds=3), 'live.exe', 0)])
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [pc_row(0)])
        self.generate()
        self.assertEqual([row['app_process'] for row in self.rows()], ['code.exe', 'live.exe'])

    def test_repeat_import_has_no_duplicate_events_and_no_raw_edits(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [pc_row(0), pc_row(0)])
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [browser_row(1), browser_row(1)])
        originals = self.original_csv_bytes()
        self.generate()
        first = (self.output / 'activity_timeline_2026-11-08.csv').read_bytes()
        self.generate()
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual((self.output / 'activity_timeline_2026-11-08.csv').read_bytes(), first)
        self.assertEqual(self.original_csv_bytes(), originals)

    def test_only_standard_root_daily_files_are_imported(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [pc_row(0)])
        for path in (self.pc / 'pc_activity_2026-11-08_origin.csv',
                     self.pc / 'backups' / 'pc_activity_2026-11-08.csv'):
            write_csv(path, LEGACY_FIELDS, [pc_row(50, 'DO_NOT_IMPORT.exe')])
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [browser_row(1)])
        for path in (self.browser / 'browser_activity_2026-11-08_origin.csv',
                     self.browser / 'migration_backups' / 'browser_activity_2026-11-08.csv'):
            write_csv(path, BROWSER_FIELDS, [browser_row(50, page_title='DO_NOT_IMPORT')])
        self.generate()
        self.assertEqual(len(self.rows()), 2)
        self.assertNotIn('DO_NOT_IMPORT', str(self.rows()))

    def test_selected_date_uses_event_time_not_browser_reception_filename(self):
        write_csv(self.browser / 'browser_activity_2026-11-09.csv', BROWSER_FIELDS, [
            browser_row(0, received_at_utc='2026-11-09T01:00:00+00:00'),
            browser_row(86400, page_title='Next day'),
        ])
        report = self.generate(dates={date(2026, 11, 8)})
        self.assertEqual(report['records_selected'], 1)
        self.assertEqual(len(self.rows()), 1)
        self.assertFalse((self.output / 'activity_timeline_2026-11-09.csv').exists())

    def test_pc_uses_millisecond_epoch_and_only_falls_back_to_aware_local_time(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [
            pc_row(0.125, timestamp_local='2026-11-08T12:00:00+00:00'),
            pc_row(2, timestamp_unix_ms='bad', timestamp_local='2026-11-08T14:00:02+02:00'),
        ])
        self.generate()
        self.assertEqual([datetime.fromisoformat(row['timestamp_utc']) for row in self.rows()],
                         [BASE + timedelta(seconds=offset) for offset in (0.125, 2)])
        self.assertTrue(all('timestamp_local' not in row and 'timestamp_unix_ms' not in row
                            for row in self.rows()))

    def test_body_excerpts_and_ai_conversation_paths_are_not_copied(self):
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [browser_row(
            domain='chatgpt.com', path='/c/PRIVATE_ID', url='https://chatgpt.com/c/PRIVATE_ID',
            page_title='Course discussion', content_allowed='1', page_h1='PRIVATE_H1',
            meta_description='PRIVATE_META', visible_text_excerpt='PRIVATE_BODY')])
        self.generate()
        text = (self.output / 'activity_timeline_2026-11-08.csv').read_text(encoding='utf-8-sig')
        self.assertIn('Course discussion', text)
        for value in ('PRIVATE_ID', 'PRIVATE_H1', 'PRIVATE_META', 'PRIVATE_BODY'):
            self.assertNotIn(value, text)

    def test_invalid_rows_and_files_are_counted_without_changing_originals(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [
            pc_row(0), pc_row(2, timestamp_unix_ms='bad', timestamp_local='bad')])
        write_csv(self.browser / 'browser_activity_2026-11-08.csv', BROWSER_FIELDS, [
            browser_row(1), browser_row(2, event_at_utc='bad', received_at_utc='bad')])
        write_csv(self.browser / 'browser_activity_2026-11-09.csv', ['wrong'], [{'wrong': 'KEEP_ORIGINAL'}])
        originals = self.original_csv_bytes()
        report = self.generate()
        self.assertEqual(report['invalid_rows'], 2)
        self.assertEqual(report['invalid_files'], 1)
        self.assertEqual(len(self.rows()), 2)
        self.assertEqual(self.original_csv_bytes(), originals)

    def test_dry_run_creates_no_files_and_preserves_sources(self):
        write_csv(self.pc / 'pc_activity_2026-11-08.csv', LEGACY_FIELDS, [pc_row()])
        before = {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        report = self.generate(dry_run=True)
        after = {str(path): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        self.assertTrue(report['dry_run'])
        self.assertEqual(report['records_selected'], 1)
        self.assertEqual(before, after)
        self.assertFalse(self.output.exists())

    def test_output_directory_cannot_be_a_legacy_source(self):
        for output in (self.pc, self.browser):
            with self.assertRaisesRegex(ValueError, 'legacy source'):
                timeline.generate_timeline(self.pc, self.browser, output)


if __name__ == '__main__':
    unittest.main()
