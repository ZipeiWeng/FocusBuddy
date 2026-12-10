"""One chronological daily CSV for PC samples and browser tab events."""

from collections import Counter, OrderedDict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
from threading import RLock
import unicodedata
import uuid

if __package__:
    from .pc_storage import output_lock
else:
    from pc_storage import output_lock

UTC = timezone.utc
DEFAULT_DIR = Path(__file__).resolve().parents[2] / 'data' / 'PC' / 'activityTimeline'
LEGACY_UNIFIED_FIELDS = ['timestamp_utc', 'timestamp_local', 'timestamp_unix_ms', 'source',
          'event_type', 'app_process', 'window_title', 'title_status', 'idle_seconds',
          'browser', 'activity_surface', 'activity_title', 'domain', 'path', 'url',
          'page_title', 'received_at_utc', 'event_at_utc', 'time_basis',
          'collector_source', 'client_version']
FIELDS = ['timestamp_utc', 'source', 'app_process', 'activity_title', 'domain',
          'activity_surface', 'idle_seconds', 'event_type']
BROWSER_PROCESSES = {'chrome': 'chrome.exe', 'edge': 'msedge.exe', 'firefox': 'firefox.exe',
                     'brave': 'brave.exe', 'opera': 'opera.exe', 'vivaldi': 'vivaldi.exe',
                     'chromium': 'chromium.exe', 'safari': 'safari.exe'}
PROCESS_BROWSERS = {value: key for key, value in BROWSER_PROCESSES.items()}
SIDEBAR_EVENTS = frozenset({'sidebar_activity', 'sidebar_click', 'sidebar_scroll', 'sidebar_drag'})
AI_DOMAINS = frozenset({'chatgpt.com', 'chat.openai.com', 'claude.ai', 'gemini.google.com',
                        'copilot.microsoft.com', 'chat.mistral.ai'})
TITLE_STATUSES = frozenset({'collected', 'disabled', 'unavailable', 'foreground_changed', 'legacy'})
_CACHE = OrderedDict()
_RETRY_CACHE = OrderedDict()
_CACHE_LOCK = RLock()


class UnifiedSchemaError(ValueError):
    """Refuse to overwrite or append into an unrecognized activity file."""


class ActivityRecord(dict):
    """Eight public columns with an in-memory-only exact delivery fingerprint."""


def _with_retry_identity(row, values):
    result = ActivityRecord(row)
    data = json.dumps(values, ensure_ascii=True, separators=(',', ':'))
    result._retry_identity = hashlib.sha256(data.encode('utf-8')).hexdigest()
    return result


def _remember_retry(path, identity):
    with _CACHE_LOCK:
        _RETRY_CACHE.setdefault(path, set()).add(identity)
        _RETRY_CACHE.move_to_end(path)
        while len(_RETRY_CACHE) > 8:
            _RETRY_CACHE.popitem(last=False)


def _seen_retry(path, identity):
    with _CACHE_LOCK:
        return identity in _RETRY_CACHE.get(path, ())


def parse_time(value):
    parsed = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('Activity timestamps must include a timezone')
    return parsed.astimezone(UTC)


def iso(value):
    return value.isoformat(timespec='microseconds')


def clean(value, limit=500):
    result = ''.join(' ' if unicodedata.category(character) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') else character
                     for character in str(value if value is not None else ''))
    result = ' '.join(result.split())[:limit]
    if result.startswith(('=', '+', '-', '@')):
        result = "'" + result[:limit - 1]
    return result


def _base(at, source):
    row = dict.fromkeys(FIELDS, '')
    row.update(timestamp_utc=iso(at), source=source)
    return row


def make_pc_record(timestamp, app, idle, window_title='', title_status='disabled'):
    at = parse_time(timestamp)
    if title_status not in TITLE_STATUSES:
        raise ValueError('Invalid title status')
    row = _base(at, 'pc')
    process = clean(app, 200).lower() or 'unknown'
    title = clean(window_title, 500) if title_status == 'collected' else ''
    idle_text = ''
    if idle is not None and idle != '':
        try:
            number = float(idle)
            if math.isfinite(number) and number >= 0:
                idle_text = format(number, '.12g')
        except (ValueError, TypeError, OverflowError):
            pass
    row.update(event_type='pc_sample', app_process=process, idle_seconds=idle_text,
               activity_surface='browser_window' if process in PROCESS_BROWSERS else 'application',
               activity_title=title)
    return _with_retry_identity(row, ['pc', iso(at), process, title, title_status, idle_text])


def make_browser_record(event):
    received = None
    try:
        received = parse_time(event.get('received_at_utc', ''))
    except (ValueError, TypeError):
        pass
    try:
        at = parse_time(event.get('event_at_utc', ''))
    except (ValueError, TypeError):
        if received is None:
            raise ValueError('Browser event has no valid timestamp')
        at = received
    row = _base(at, 'browser')
    browser = clean(event.get('browser', '') or 'other', 24).lower()
    kind = clean(event.get('event_type', ''), 40)
    if not kind:
        raise ValueError('Browser event type is missing')
    domain = clean(event.get('domain', ''), 200).lower()
    path, url = clean(event.get('path', ''), 250), clean(event.get('url', ''), 2048)
    title = clean(event.get('page_title', ''), 250)
    surface = 'sidebar' if kind in SIDEBAR_EVENTS else 'main_tab'
    if kind == 'page_unfocused':
        surface, domain, title = 'unknown', '', ''
        path, url = '', ''
    elif kind == 'focus_unverified':
        surface = 'unknown'
    row.update(event_type=kind, app_process=BROWSER_PROCESSES.get(browser, 'unknown'),
               activity_surface=surface, activity_title=title, domain=domain)
    if domain in AI_DOMAINS:
        path, url = '/', 'https://' + domain + '/'
    # These extra values never become CSV fields. They only distinguish an
    # exact retry from two observations whose dropped URL/path differ.
    return _with_retry_identity(row, ['browser', iso(at), browser, kind, surface,
                                      domain, path, url, title, event.get('source') or 'browser_extension'])


def _identity(row):
    # This is retry/import identity only, not activity-based row compaction.
    # Different observation times always remain distinct rows.
    data = json.dumps([row[field] for field in FIELDS], ensure_ascii=True, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def _key(row):
    # Sorting by time alone is stable: equal-time observations keep their order.
    return parse_time(row['timestamp_utc'])


def _validate(row):
    if set(row) != set(FIELDS) or any(not isinstance(row[field], str) for field in FIELDS):
        raise UnifiedSchemaError('Invalid unified record fields')
    if row['source'] not in ('pc', 'browser'):
        raise UnifiedSchemaError('Invalid unified record source')
    try:
        parse_time(row['timestamp_utc'])
    except (ValueError, TypeError, OverflowError):
        raise UnifiedSchemaError('Invalid unified record time') from None
    return row


def _read_table(data):
    try:
        reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
        if reader.fieldnames == FIELDS:
            return FIELDS, [_validate(row) for row in reader]
        if reader.fieldnames == LEGACY_UNIFIED_FIELDS:
            rows = []
            for original in reader:
                if set(original) != set(LEGACY_UNIFIED_FIELDS) or any(not isinstance(value, str) for value in original.values()):
                    raise UnifiedSchemaError('Malformed legacy activity row; original file retained')
                # Project one row to one row. Do not deduplicate or sanitize away
                # original retained values when dropping the redundant columns.
                rows.append(_validate({field: original[field] for field in FIELDS}))
            return LEGACY_UNIFIED_FIELDS, rows
        if reader.fieldnames and {'start_at_utc', 'end_at_utc', 'duration_seconds'}.issubset(reader.fieldnames):
            return reader.fieldnames, None  # Previous interval reports are not event rows.
        raise UnifiedSchemaError('Unknown activity CSV header; original file retained')
    except (UnicodeError, csv.Error):
        raise UnifiedSchemaError('Malformed activity CSV; original file retained') from None


def _read_data(data):
    return _read_table(data)[1]


def _backup_legacy(path, data, reason='replace_interval_report_with_unified_events'):
    folder = path.parent / 'backups' / (datetime.now(UTC).strftime('%Y%m%d') + '_' + uuid.uuid4().hex[:8])
    folder.mkdir(parents=True, exist_ok=False)
    backup = folder / 'original.csv'
    with backup.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    digest = hashlib.sha256(data).hexdigest()
    if hashlib.sha256(backup.read_bytes()).hexdigest() != digest:
        raise UnifiedSchemaError('Activity backup verification failed; original retained')
    manifest = {'original_file': path.name, 'backup_file': 'original.csv', 'sha256': digest,
                'reason': reason, 'bytes': len(data)}
    with (folder / 'manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    return backup


def _tail(path, size):
    with path.open('rb') as stream:
        stream.seek(max(0, size - 1024))
        return stream.read(min(size, 1024))


def _cache_put(path, rows=None, state=None):
    stat = path.stat()
    if state is None:
        keys = [_key(row) for row in rows]
        state = {'ids': {_identity(row) for row in rows},
                 'last_key': keys[-1] if keys else None,
                 'sorted': keys == sorted(keys)}
    state.update(size=stat.st_size, mtime=stat.st_mtime_ns, inode=stat.st_ino,
                 tail=_tail(path, stat.st_size))
    with _CACHE_LOCK:
        _CACHE[path] = state
        _CACHE.move_to_end(path)
        while len(_CACHE) > 8:
            _CACHE.popitem(last=False)
    return state


def _state(path):
    if not path.exists() or path.stat().st_size == 0:
        return None, None
    stat = path.stat()
    with _CACHE_LOCK:
        cached = _CACHE.get(path)
    if cached and cached['inode'] == stat.st_ino:
        if (cached['size'], cached['mtime']) == (stat.st_size, stat.st_mtime_ns):
            return cached, None
        if stat.st_size > cached['size'] and cached['tail'][-1:] in (b'\r', b'\n'):
            # Other collector processes append under the same lock. Read only
            # their new suffix; an atomic reorder/replacement invalidates inode.
            if _tail(path, cached['size']) == cached['tail']:
                with path.open('rb') as stream:
                    stream.seek(cached['size'])
                    delta = stream.read()
                try:
                    reader = csv.reader(io.StringIO(delta.decode('utf-8'), newline=''), strict=True)
                    for cells in reader:
                        if len(cells) != len(FIELDS):
                            raise UnifiedSchemaError('Incomplete activity row; original retained')
                        row = _validate(dict(zip(FIELDS, cells)))
                        key = _key(row)
                        if cached['last_key'] is not None and key < cached['last_key']:
                            cached['sorted'] = False
                        cached['last_key'] = key
                        cached['ids'].add(_identity(row))
                except (UnicodeError, csv.Error):
                    raise UnifiedSchemaError('Malformed activity suffix; original retained') from None
                return _cache_put(path, state=cached), None
    data = path.read_bytes()
    fields, rows = _read_table(data)
    if fields != FIELDS:
        return None, data
    return _cache_put(path, rows=rows), None


def _write_sorted(path, rows, *, preserve_order=False):
    rows = list(rows) if preserve_order else sorted(rows, key=_key)
    staged = path.with_name('.activity_' + uuid.uuid4().hex[:10] + '.tmp')
    try:
        with staged.open('x', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        if _read_data(staged.read_bytes()) != rows:
            raise UnifiedSchemaError('Unified CSV verification failed; original retained')
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
    _cache_put(path, rows=rows)


class UnifiedActivityStore:
    def __init__(self, directory=None):
        self.directory = Path(directory) if directory is not None else DEFAULT_DIR

    def _path(self, row):
        return self.directory.resolve() / ('activity_timeline_' + parse_time(row['timestamp_utc']).date().isoformat() + '.csv')

    def append_pc_sample(self, timestamp, app, idle, window_title='', title_status='disabled'):
        row = make_pc_record(timestamp, app, idle, window_title, title_status)
        return self._append(row)[0]

    def append_browser_event(self, row):
        return self._append(make_browser_record(row))

    append = append_browser_event

    def migrate_existing_files(self):
        """Back up and project old 21-column files without removing any rows."""
        report = dict(files_migrated=0, files_unchanged=0, rows_preserved=0, interval_reports_skipped=0)
        with output_lock(self.directory):
            for path in sorted(self.directory.glob('activity_timeline_*.csv')):
                if not path.is_file() or not re.fullmatch(r'activity_timeline_\d{4}-\d{2}-\d{2}\.csv', path.name):
                    continue
                original = path.read_bytes()
                fields, rows = _read_table(original)
                if fields == FIELDS:
                    report['files_unchanged'] += 1
                elif rows is None:
                    report['interval_reports_skipped'] += 1
                else:
                    _backup_legacy(path, original, reason='unified_fields_21_to_8')
                    _write_sorted(path, rows, preserve_order=True)
                    report['files_migrated'] += 1
                    report['rows_preserved'] += len(rows)
        return report

    def _append(self, row):
        _validate(row)
        path = self._path(row)
        with output_lock(path.parent):
            state, legacy = _state(path)
            if legacy is not None:
                fields, existing = _read_table(legacy)
                reason = 'unified_fields_21_to_8' if fields == LEGACY_UNIFIED_FIELDS else 'replace_interval_report_with_unified_events'
                _backup_legacy(path, legacy, reason=reason)
                _write_sorted(path, existing or [], preserve_order=True)
                state, _ = _state(path)
            identity, key = _identity(row), _key(row)
            retry_identity = getattr(row, '_retry_identity', identity)
            if state and identity in state['ids'] and _seen_retry(path, retry_identity):
                return path, False
            if state is None:
                _write_sorted(path, [row])
            elif not state['sorted'] or state['last_key'] is not None and key < state['last_key']:
                existing = _read_data(path.read_bytes())
                _write_sorted(path, existing + [row])
            else:
                with path.open('a', encoding='utf-8', newline='') as stream:
                    if state['tail'] and state['tail'][-1:] not in (b'\r', b'\n'):
                        stream.write('\n')
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    writer.writerow(row)
                    stream.flush()
                    os.fsync(stream.fileno())
                state['ids'].add(identity)
                state['last_key'] = key
                _cache_put(path, state=state)
            _remember_retry(path, retry_identity)
        return path, True

    def merge_records(self, records):
        """Merge historical observations with live rows, retaining every unique event."""
        groups = {}
        for row in records:
            row = _validate(row)
            groups.setdefault(self._path(row), []).append(row)
        report = dict(records_added=0, duplicates=0, files_written=0, files_unchanged=0, legacy_backups=0)
        with output_lock(self.directory):
            for path, incoming in sorted(groups.items()):
                original = path.read_bytes() if path.exists() and path.stat().st_size else None
                fields, existing = _read_table(original) if original is not None else (FIELDS, [])
                upgraded = fields != FIELDS
                if upgraded:
                    reason = 'unified_fields_21_to_8' if fields == LEGACY_UNIFIED_FIELDS else 'replace_interval_report_with_unified_events'
                    _backup_legacy(path, original, reason=reason)
                    report['legacy_backups'] += 1
                if existing is None:
                    existing = []
                # Preserve existing multiplicity: dropping columns can make two
                # different old rows look identical, but neither is deleted.
                existing_counts = Counter(_identity(row) for row in existing)
                combined = list(existing)
                changed = False
                input_seen = set()
                input_counts = Counter()
                for row in incoming:
                    identity = _identity(row)
                    retry_identity = getattr(row, '_retry_identity', identity)
                    if retry_identity in input_seen:
                        report['duplicates'] += 1
                        continue
                    input_seen.add(retry_identity)
                    input_counts[identity] += 1
                    if input_counts[identity] > existing_counts[identity]:
                        combined.append(row)
                        changed = True
                        report['records_added'] += 1
                    else:
                        report['duplicates'] += 1
                ordered = sorted(combined, key=_key)
                if changed or upgraded or original is None or ordered != existing:
                    _write_sorted(path, ordered)
                    report['files_written'] += 1
                else:
                    _cache_put(path, rows=existing)
                    report['files_unchanged'] += 1
                for identity in input_seen:
                    _remember_retry(path, identity)
        return report
