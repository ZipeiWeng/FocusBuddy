"""Merge historical PC samples and browser events into the shared daily CSV.

Live collectors already write directly to that same file. This one-time tool
imports the old separate daily files without changing them. Every observation
remains a timestamped row; no durations, attention labels or joins are inferred.

Run: py data_collection/PC/build_activity_timeline.py
Preview: py data_collection/PC/build_activity_timeline.py --dry-run
"""

import argparse
from contextlib import nullcontext
import csv
from datetime import date, datetime, timezone
import io
import math
from pathlib import Path
import re

if __package__:
    from .pc_storage import LEGACY_FIELDS, output_lock as pc_lock
    from .browser.browser_storage import output_lock as browser_lock
    from .unified_activity import DEFAULT_DIR, UnifiedActivityStore, make_browser_record, make_pc_record
else:
    from pc_storage import LEGACY_FIELDS, output_lock as pc_lock
    from browser.browser_storage import output_lock as browser_lock
    from unified_activity import DEFAULT_DIR, UnifiedActivityStore, make_browser_record, make_pc_record


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PC = PROJECT_ROOT / 'data' / 'PC' / 'pcActivityDataCollection'
DEFAULT_BROWSER = PROJECT_ROOT / 'data' / 'PC' / 'pcBrowserDataCollection'
DEFAULT_OUTPUT = DEFAULT_DIR
UTC = timezone.utc


def _timestamp(value):
    parsed = datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('A timestamp must include its timezone')
    return parsed.astimezone(UTC)


def _pc_record(row):
    local = None
    try:
        local = datetime.fromisoformat(str(row.get('timestamp_local', '')).strip().replace('Z', '+00:00'))
        if local.tzinfo is None or local.utcoffset() is None:
            local = None
    except (ValueError, TypeError):
        pass
    try:
        milliseconds = float(row.get('timestamp_unix_ms', ''))
        if not math.isfinite(milliseconds):
            raise ValueError('Invalid epoch')
        stamp = datetime.fromtimestamp(milliseconds / 1000, UTC)
        if local is not None:
            stamp = stamp.astimezone(local.tzinfo)
    except (ValueError, TypeError, OverflowError, OSError):
        if local is None:
            raise ValueError('PC sample has no valid timestamp') from None
        stamp = local
    try:
        idle = float(row.get('idle_seconds', ''))
        if not math.isfinite(idle) or idle < 0:
            idle = None
    except (ValueError, TypeError):
        idle = None
    status = row.get('title_status') or 'legacy'
    title = row.get('window_title', '') if status == 'collected' else ''
    return make_pc_record(stamp, row.get('app_process', '') or 'unknown', idle, title, status)


def _snapshot(directory, prefix, lock, required, parser, report, dry_run=False):
    directory = Path(directory)
    if not directory.exists():
        return []
    pattern = re.compile(re.escape(prefix) + r'_\d{4}-\d{2}-\d{2}\.csv')
    # Preview does not create lock files or output directories. A real import
    # takes the same directory lock as the corresponding legacy writer.
    with nullcontext() if dry_run else lock(directory):
        snapshots = [(path.name, path.read_bytes()) for path in sorted(directory.glob(prefix + '_*.csv'))
                     if path.is_file() and pattern.fullmatch(path.name)]
    records = []
    for name, data in snapshots:
        try:
            reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
            fields = reader.fieldnames
            if (not fields or len(fields) != len(set(fields)) or any(not field for field in fields)
                    or not set(required).issubset(fields)):
                report['invalid_files'] += 1
                continue
            for row in reader:
                try:
                    if None in row or any(value is None for value in row.values()):
                        raise ValueError('Incomplete CSV row')
                    records.append(parser(row))
                except (ValueError, TypeError, OverflowError, OSError):
                    report['invalid_rows'] += 1
        except (UnicodeError, csv.Error):
            report['invalid_files'] += 1
    return records


def generate_timeline(pc_dir=DEFAULT_PC, browser_dir=DEFAULT_BROWSER, output_dir=DEFAULT_OUTPUT,
                      *, dates=None, dry_run=False):
    """Import valid historical observations without changing source CSVs.

    Existing shared-file records are retained. Browser observations need no PC
    sample. Date selection uses row time, since browser events can arrive late.
    """
    pc_dir, browser_dir, output_dir = map(Path, (pc_dir, browser_dir, output_dir))
    if output_dir.resolve() in (pc_dir.resolve(), browser_dir.resolve()):
        raise ValueError('Shared output must not replace a legacy source directory')
    report = dict(pc_samples=0, browser_events=0, records_selected=0, invalid_rows=0,
                  invalid_files=0, dry_run=bool(dry_run))
    pc_records = _snapshot(pc_dir, 'pc_activity', pc_lock, LEGACY_FIELDS, _pc_record, report, dry_run)
    browser_records = _snapshot(browser_dir, 'browser_activity', browser_lock,
                                {'received_at_utc', 'event_type'}, make_browser_record, report, dry_run)
    report.update(pc_samples=len(pc_records), browser_events=len(browser_records))
    records = pc_records + browser_records
    if dates is not None:
        selected = set(dates)
        records = [row for row in records if _timestamp(row['timestamp_utc']).date() in selected]
    report['records_selected'] = len(records)
    if not dry_run:
        result = UnifiedActivityStore(output_dir).merge_records(records)
        if result:
            report.update(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pc-dir', type=Path, default=DEFAULT_PC)
    parser.add_argument('--browser-dir', type=Path, default=DEFAULT_BROWSER)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--date', type=date.fromisoformat, action='append', help='UTC event date; repeat to select dates')
    parser.add_argument('--dry-run', action='store_true', help='Count valid rows without changing any files')
    args = parser.parse_args()
    report = generate_timeline(args.pc_dir, args.browser_dir, args.output_dir,
                               dates=args.date, dry_run=args.dry_run)
    print('Shared activity import:', ', '.join(f'{key}={value}' for key, value in report.items()))
    print('Output:', args.output_dir.resolve())


if __name__ == '__main__':
    main()
