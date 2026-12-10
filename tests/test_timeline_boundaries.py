"""UTC event-day boundaries for the shared chronological observation CSV."""

import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

PC_DIR = Path(__file__).resolve().parents[1] / 'data_collection' / 'PC'
if str(PC_DIR) not in sys.path:
    sys.path.insert(0, str(PC_DIR))
from unified_activity import UnifiedActivityStore, make_pc_record, make_browser_record


class UnifiedTimelineBoundaryTests(unittest.TestCase):
    def test_pc_local_date_and_late_browser_event_use_the_same_utc_day(self):
        with tempfile.TemporaryDirectory(prefix='focusbuddy_unified_boundary_') as directory:
            store = UnifiedActivityStore(directory)
            local = datetime(2026, 11, 9, 0, 0, tzinfo=timezone(timedelta(hours=14)))
            pc = make_pc_record(local, 'code.exe', 0, 'Project', 'collected')
            browser = make_browser_record(dict(source='browser_extension', browser='chrome', event_type='activated',
                                                event_at_utc='2026-11-08T10:00:01Z', received_at_utc='2026-11-09T01:00:00Z',
                                                domain='youtube.com', url='https://youtube.com/', page_title='Course video'))
            store.merge_records([browser, pc])
            files = list(Path(directory).glob('*.csv'))
            self.assertEqual([path.name for path in files], ['activity_timeline_2026-11-08.csv'])
            with files[0].open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row['source'] for row in rows], ['pc', 'browser'])
            self.assertEqual([row['event_type'] for row in rows], ['pc_sample', 'activated'])
            self.assertEqual([row['app_process'] for row in rows], ['code.exe', 'chrome.exe'])
            self.assertEqual([row['activity_title'] for row in rows], ['Project', 'Course video'])

    def test_london_repeated_local_hour_is_two_different_ordered_events(self):
        with tempfile.TemporaryDirectory(prefix='focusbuddy_unified_dst_') as directory:
            before = datetime(2026, 10, 25, 1, 30, tzinfo=timezone(timedelta(hours=1)))
            after = datetime(2026, 10, 25, 1, 30, tzinfo=timezone.utc)
            store = UnifiedActivityStore(directory)
            store.merge_records([make_pc_record(after, 'code.exe', 0), make_pc_record(before, 'code.exe', 0)])
            with (Path(directory) / 'activity_timeline_2026-10-25.csv').open(encoding='utf-8-sig', newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 2)
            stamps = [datetime.fromisoformat(row['timestamp_utc']) for row in rows]
            self.assertEqual(stamps[1] - stamps[0], timedelta(hours=1))


if __name__ == '__main__':
    unittest.main()
