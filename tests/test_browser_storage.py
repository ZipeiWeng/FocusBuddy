"""Exercise shared browser CSV storage with temporary files and real workers."""

from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORAGE_PATH = PROJECT_ROOT / 'data_collection' / 'PC' / 'browser' / 'browser_storage.py'
SPEC = importlib.util.spec_from_file_location('focusbuddy_browser_storage_test', STORAGE_PATH)
storage = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(storage)


def make_row(number=0, browser='chrome', received=None):
    stamp = datetime(2026, 11, 8, 13, tzinfo=timezone.utc) + timedelta(milliseconds=number)
    row = dict.fromkeys(storage.FIELDS, '')
    row.update(
        received_at_utc=received or stamp.isoformat(timespec='milliseconds'),
        event_at_utc=stamp.isoformat(timespec='milliseconds'),
        source='browser_extension', browser=browser, event_type='manual',
        domain='example.com', path=f'/event/{number}', url=f'https://example.com/event/{number}',
        page_title='页面 "内容" 😀\n第二行', content_allowed='1',
        visible_text_excerpt='Unicode 测试, commas and "quotes"', client_version='test',
    )
    return row


class BrowserStorageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_browser_store_test_')
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'output'
        self.store = storage.BrowserCSVStore(self.output)

    def write_csv(self, name, fields, rows):
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / name
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def assert_single_header(self, path, expected_rows):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            table = list(csv.reader(stream, strict=True))
        self.assertEqual(table.count(list(storage.FIELDS)), 1)
        self.assertEqual(len(table), expected_rows + 1)
        self.assertTrue(all(len(row) == len(storage.FIELDS) for row in table))
        self.assertEqual(path.read_bytes().count(b'\xef\xbb\xbf'), 1)

    def test_concurrent_threads_share_one_csv_without_losing_unicode_or_rows(self):
        browsers = ('chrome', 'edge', 'firefox')
        rows = [make_row(number, browsers[number % 3]) for number in range(60)]
        # Separate instances must share the directory lock, not just an instance lock.
        stores = [storage.BrowserCSVStore(self.output) for _ in range(6)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda item: stores[item[0] % 6].append(item[1]), enumerate(rows)))
        paths = {path for path, written in results if written}
        self.assertEqual(len(paths), 1)
        path = paths.pop()
        fields, saved = storage.read_csv(path)
        self.assertEqual(fields, storage.FIELDS)
        self.assertEqual(len(saved), 60)
        self.assertEqual({row['browser'] for row in saved}, set(browsers))
        self.assertEqual({row['path'] for row in saved}, {row['path'] for row in rows})
        self.assertTrue(all(row['page_title'] == rows[0]['page_title'] for row in saved))
        self.assert_single_header(path, 60)

    def test_retry_deduplicates_after_restart_and_equivalent_timestamp_formats(self):
        row = make_row()
        path, written = self.store.append(row)
        self.assertTrue(written)
        before = path.read_bytes()
        retry = dict(row, received_at_utc='2026-11-08T13:01:00Z', event_at_utc='2026-11-08T14:00:00.000000+01:00')
        reopened = storage.BrowserCSVStore(self.output)
        self.assertEqual(reopened.append(retry), (path, False))
        self.assertEqual(path.read_bytes(), before)
        self.assert_single_header(path, 1)

    def test_simultaneous_retries_are_written_once(self):
        row = make_row()
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(lambda _: storage.BrowserCSVStore(self.output).append(row), range(24)))
        self.assertEqual(sum(written for _, written in results), 1)
        self.assert_single_header(results[0][0], 1)

    def test_utc_midnight_creates_next_day_csv_and_preserves_old_bytes(self):
        first = make_row(1, received='2026-11-08T23:59:59.999Z')
        second = make_row(2, received='2026-11-09T01:00:00+01:00')
        old_path, _ = self.store.append(first)
        old_bytes = old_path.read_bytes()
        next_path, _ = self.store.append(second)
        self.assertEqual(old_path.name, 'browser_activity_2026-11-08.csv')
        self.assertEqual(next_path.name, 'browser_activity_2026-11-09.csv')
        self.assertEqual(old_path.read_bytes(), old_bytes)
        self.assert_single_header(old_path, 1)
        self.assert_single_header(next_path, 1)
        self.assertEqual(len(list(self.output.glob('browser_activity_*.csv'))), 2)

    def test_legacy_schema_is_rejected_without_mutating_history(self):
        old_fields = [field for field in storage.FIELDS if field not in ('browser', 'url', 'client_version')]
        old_row = {field: make_row()[field] for field in old_fields}
        path = self.write_csv('browser_activity_2026-11-08.csv', old_fields, [old_row])
        before = path.read_bytes()
        with self.assertRaises(storage.SchemaMigrationRequired):
            self.store.append(make_row(1))
        self.assertEqual(path.read_bytes(), before)

    def test_unknown_extra_columns_and_values_survive_append(self):
        fields = storage.FIELDS + ['research_note', 'custom_sensor']
        initial = dict(make_row(), research_note='保留原文', custom_sensor='sensor-a')
        path = self.write_csv('browser_activity_2026-11-08.csv', fields, [initial])
        self.store.append(dict(make_row(1, 'edge'), research_note='new note', custom_sensor='sensor-b'))
        self.store.append(make_row(2, 'firefox'))
        actual_fields, rows = storage.read_csv(path)
        self.assertEqual(actual_fields, fields)
        self.assertEqual(rows[0], initial)
        self.assertEqual(rows[1]['research_note'], 'new note')
        self.assertEqual(rows[1]['custom_sensor'], 'sensor-b')
        self.assertEqual(rows[2]['research_note'], '')
        self.assertEqual(len(rows), 3)

    def test_independent_processes_serialize_appends_and_preserve_one_header(self):
        self.output.mkdir(parents=True)
        worker_source = r'''
import pathlib, sys, time
from datetime import datetime, timedelta, timezone
sys.path.insert(0, sys.argv[1])
from browser_storage import BrowserCSVStore, FIELDS
output, worker = pathlib.Path(sys.argv[2]), int(sys.argv[3])
(output / ('ready-' + str(worker))).write_text('ready')
deadline = time.monotonic() + 15
while not (output / 'start').exists():
    if time.monotonic() > deadline:
        raise RuntimeError('Parent did not release process barrier')
    time.sleep(0.01)
store = BrowserCSVStore(output)
browser = ('chrome', 'edge', 'firefox')[worker]
for number in range(12):
    stamp = datetime(2026, 11, 8, 13, tzinfo=timezone.utc) + timedelta(milliseconds=worker * 100 + number)
    row = dict.fromkeys(FIELDS, '')
    row.update(received_at_utc=stamp.isoformat(), event_at_utc=stamp.isoformat(),
               source='browser_extension', browser=browser, event_type='manual',
               domain='example.com', path=f'/{worker}/{number}', page_title='Unicode \u4e2d\u6587', content_allowed='0')
    assert store.append(row)[1]
'''
        workers = []
        try:
            for number in range(3):
                workers.append(subprocess.Popen(
                    [sys.executable, '-B', '-c', worker_source, str(STORAGE_PATH.parent), str(self.output), str(number)],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                ))
            deadline = time.monotonic() + 15
            while len(list(self.output.glob('ready-*'))) < 3:
                if time.monotonic() > deadline or any(worker.poll() is not None for worker in workers):
                    self.fail('Subprocess workers failed before the simultaneous-write barrier')
                time.sleep(0.01)
            (self.output / 'start').write_text('start')
            for worker in workers:
                stdout, stderr = worker.communicate(timeout=20)
                self.assertEqual(worker.returncode, 0, stdout + stderr)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.terminate()
                worker.communicate(timeout=5)

        path = self.output / 'browser_activity_2026-11-08.csv'
        _, rows = storage.read_csv(path)
        self.assertEqual(len(rows), 36)
        for browser in ('chrome', 'edge', 'firefox'):
            self.assertEqual(sum(row['browser'] == browser for row in rows), 12)
        self.assertEqual(len({row['path'] for row in rows}), 36)
        self.assert_single_header(path, 36)


if __name__ == '__main__':
    unittest.main()
