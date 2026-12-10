"""Historical migration checks, using synthetic data in temporary projects."""

import csv
import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock


BROWSER_DIR = pathlib.Path(__file__).resolve().parents[1] / 'data_collection' / 'PC' / 'browser'
if str(BROWSER_DIR) not in sys.path:
    sys.path.insert(0, str(BROWSER_DIR))
import browser_storage as storage
import migrate_browser_data as migration


LEGACY_FIELDS = [field for field in storage.FIELDS if field not in ('browser', 'url', 'client_version')]


def event(browser='chrome', timestamp='2026-11-08T13:00:00.000+00:00', **changes):
    row = {field: '' for field in storage.FIELDS}
    row.update({
        'received_at_utc': timestamp,
        'event_at_utc': timestamp,
        'source': 'browser_extension',
        'browser': browser,
        'event_type': 'heartbeat',
        'domain': 'example.com',
        'path': '/article',
        'page_title': 'Synthetic page, with comma',
        'content_allowed': '1',
        'page_h1': 'Heading',
        'visible_text_excerpt': 'First line\nSecond line: 中文',
        'client_version': '3.0.0',
    })
    row.update(changes)
    return row


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(storage.FIELDS)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        return reader.fieldnames, rows


def original_backup(backup_dir, source, project_root):
    manifest = json.loads((backup_dir / 'manifest.json').read_text(encoding='utf-8'))
    source_relative = source.relative_to(project_root).as_posix()
    entry = next(item for item in manifest if item['file'] == source_relative)
    return backup_dir / entry['backup']


class BrowserMigrationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='focusbuddy_migration_test_')
        self.addCleanup(self.temporary.cleanup)
        self.root = pathlib.Path(self.temporary.name)
        self.output = self.root / 'data/PC/pcBrowserDataCollection'

    def legacy(self, browser='chrome', name='browser_activity_2026-11-08.csv'):
        return self.root / 'data/PC/browser' / browser / name

    def target(self, day='2026-11-08'):
        return self.output / f'browser_activity_{day}.csv'

    def test_browsers_share_one_file_and_originals_are_backed_up(self):
        originals = {}
        for browser in ('chrome', 'edge', 'firefox'):
            path = self.legacy(browser)
            write_csv(path, [event(browser)])
            originals[path] = path.read_bytes()
        legacy_chrome = event(source='chrome_extension', client_version='')
        write_csv(self.target(), [legacy_chrome], LEGACY_FIELDS)
        originals[self.target()] = self.target().read_bytes()
        report = migration.migrate(self.root)
        fields, rows = read_csv(self.target())
        self.assertEqual(fields, list(storage.FIELDS))
        self.assertEqual({row['browser'] for row in rows}, {'chrome', 'edge', 'firefox'})
        self.assertEqual(len(rows), 4)
        self.assertEqual(report['duplicate_records'], 0)
        backup = self.root / report['backup_directory']
        for path, content in originals.items():
            saved = original_backup(backup, path, self.root)
            self.assertEqual(saved.read_bytes(), content)
            if path != self.target():
                self.assertEqual(path.read_bytes(), content)
        self.assertEqual(report['status'], 'complete')

    def test_rerun_deduplicates_origin_copies_without_new_backup(self):
        write_csv(self.legacy(), [event()])
        origin = self.output / 'browser_activity_2026-11-08_origin.csv'
        write_csv(origin, [event()])
        migration.migrate(self.root)
        first_bytes = self.target().read_bytes()
        report = migration.migrate(self.root)
        self.assertEqual(report['unique_records'], 1)
        self.assertEqual(report['status'], 'unchanged')
        self.assertIsNone(report['backup_directory'])
        self.assertEqual(self.target().read_bytes(), first_bytes)
        self.assertTrue(origin.exists())

    def test_conflicting_source_or_client_version_is_not_discarded(self):
        rows = [
            event(source='chrome_extension', client_version=''),
            event(source='browser_extension', client_version=''),
            event(source='browser_extension', client_version='3.0.0'),
            event(source='browser_extension', client_version='3.1.0'),
        ]
        write_csv(self.legacy(), rows)
        report = migration.migrate(self.root)
        migrated = read_csv(self.target())[1]
        self.assertEqual(report['unique_records'], 4)
        self.assertEqual(report['duplicate_records'], 0)
        self.assertEqual(
            {(row['source'], row['client_version']) for row in migrated},
            {(row['source'], row['client_version']) for row in rows},
        )

    def test_utc_day_partition_and_distinct_heartbeat_events(self):
        rows = [
            event(timestamp='2026-11-08T23:59:59+00:00'),
            event(timestamp='2026-11-09T00:00:00+00:00'),
            event(timestamp='2026-11-09T00:01:00+00:00'),
            event(timestamp='2026-11-09T00:30:00+01:00'),
        ]
        write_csv(self.legacy(), rows)
        report = migration.migrate(self.root)
        self.assertEqual(report['days'], {'2026-11-08': 2, '2026-11-09': 2})
        self.assertEqual(len(read_csv(self.target('2026-11-08'))[1]), 2)
        self.assertEqual(len(read_csv(self.target('2026-11-09'))[1]), 2)

    def test_rejected_fragments_preserved_without_losing_valid_rows(self):
        bad = event(received_at_utc='null', source='null', browser='null')
        path = self.legacy('edge')
        write_csv(path, [event('edge'), bad])
        original = path.read_bytes()
        report = migration.migrate(self.root)
        self.assertEqual(report['unique_records'], 1)
        self.assertEqual(report['rejected_records'], 1)
        backup = self.root / report['backup_directory']
        rejects = [json.loads(line) for line in (backup / 'rejected_rows.jsonl').read_text().splitlines()]
        self.assertEqual(rejects[0]['record']['received_at_utc'], 'null')
        self.assertEqual(path.read_bytes(), original)
        self.assertEqual(original_backup(backup, path, self.root).read_bytes(), original)

    def test_unknown_columns_and_quoted_multiline_text_survive(self):
        path = self.legacy('firefox')
        row = event('firefox', full_url='https://example.com/article', custom_measurement='保持原值')
        write_csv(path, [row], list(storage.FIELDS) + ['full_url', 'custom_measurement'])
        migration.migrate(self.root)
        fields, rows = read_csv(self.target())
        self.assertIn('custom_measurement', fields)
        self.assertEqual(rows[0]['custom_measurement'], '保持原值')
        self.assertEqual(rows[0]['visible_text_excerpt'], row['visible_text_excerpt'])
        self.assertEqual(rows[0]['full_url'], row['full_url'])

    def test_missing_browser_inferred_from_legacy_folder(self):
        row = event('firefox')
        write_csv(self.legacy('firefox'), [row], [field for field in storage.FIELDS if field != 'browser'])
        migration.migrate(self.root)
        self.assertEqual(read_csv(self.target())[1][0]['browser'], 'firefox')

    def test_incomplete_headers_are_rejected_with_original_bytes_retained(self):
        path = self.legacy()
        missing_field = 'page_title'
        write_csv(path, [event()], [field for field in storage.FIELDS if field != missing_field])
        original = path.read_bytes()
        report = migration.migrate(self.root, dry_run=True)
        self.assertEqual(report['unique_records'], 0)
        self.assertEqual(report['rejected_records'], 1)
        self.assertEqual(path.read_bytes(), original)
        self.assertFalse(self.target().exists())

    def test_repeated_header_is_quarantined_not_a_data_record(self):
        path = self.legacy()
        write_csv(path, [event()])
        with path.open('a', encoding='utf-8', newline='') as stream:
            csv.writer(stream).writerow(storage.FIELDS)
        report = migration.migrate(self.root)
        self.assertEqual(report['unique_records'], 1)
        self.assertEqual(report['rejected_records'], 1)
        self.assertEqual(len(read_csv(self.target())[1]), 1)

    def test_dry_run_changes_no_files(self):
        write_csv(self.legacy(), [event()])
        before = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        report = migration.migrate(self.root, dry_run=True)
        after = {path.relative_to(self.root): path.read_bytes() for path in self.root.rglob('*') if path.is_file()}
        self.assertEqual(before, after)
        self.assertFalse(self.output.exists())
        self.assertEqual(report['status'], 'dry_run')

    def test_changed_source_aborts_before_replacing_canonical(self):
        legacy = self.legacy()
        write_csv(legacy, [event()])
        write_csv(self.target(), [event(source='chrome_extension')], LEGACY_FIELDS)
        original_target = self.target().read_bytes()
        actual_write_backups = migration._write_backups

        def change_after_backup(*args, **kwargs):
            result = actual_write_backups(*args, **kwargs)
            with legacy.open('ab') as stream:
                stream.write(b'\n')
            return result

        with mock.patch.object(migration, '_write_backups', side_effect=change_after_backup):
            with self.assertRaisesRegex(RuntimeError, 'Source changed'):
                migration.migrate(self.root)
        self.assertEqual(self.target().read_bytes(), original_target)
        self.assertTrue(list((self.output / 'migration_backups').glob('*/manifest.json')))

    def test_archive_and_migration_backups_are_not_reimported(self):
        write_csv(self.legacy(), [event()])
        write_csv(self.output / 'archive_old' / 'browser_activity_2026-11-08.csv', [event('edge')])
        write_csv(self.output / 'migration_backups' / 'old' / 'browser_activity_2026-11-08.csv', [event('firefox')])
        report = migration.migrate(self.root)
        self.assertEqual(report['source_files'], 1)
        self.assertEqual(report['unique_records'], 1)

    def test_long_workspace_uses_short_backup_paths_with_manifest_mapping(self):
        # The old mirrored backup tree exceeded MAX_PATH for this workspace,
        # while both original source names and flattened backup names fit.
        padding = max(1, 145 - len(str(self.root)) - 1)
        long_root = self.root / ('workspace_' + 'x' * max(1, padding - len('workspace_')))
        source = long_root / 'data/PC/browser/chrome/browser_activity_2026-11-08.csv'
        write_csv(source, [event()])
        original = source.read_bytes()
        report = migration.migrate(long_root)
        backup_dir = long_root / report['backup_directory']
        backup = original_backup(backup_dir, source, long_root)
        self.assertEqual(backup.read_bytes(), original)
        self.assertEqual(source.read_bytes(), original)
        self.assertLess(len(str(backup)), 260)
        self.assertEqual(backup.parent.name, 'originals')
        self.assertEqual(backup.name, 'source_0001.csv')


if __name__ == '__main__':
    unittest.main()
