"""Shared CSV schema, record identity and locked browser-data storage."""

import csv
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock

BROWSERS = frozenset({'chrome', 'edge', 'brave', 'opera', 'vivaldi', 'firefox',
                      'safari', 'chromium', 'other'})
EVENTS = frozenset({'activated', 'updated', 'window_focused', 'manual', 'heartbeat',
                    'page_unfocused', 'page_focused', 'focus_unverified', 'sidebar_activity',
                    'sidebar_click', 'sidebar_scroll', 'sidebar_drag', 'page_interaction'})
FIELDS = ['received_at_utc', 'event_at_utc', 'source', 'browser', 'event_type',
          'domain', 'path', 'url', 'page_title', 'content_allowed', 'page_h1',
          'meta_description', 'visible_text_excerpt', 'client_version']
_THREAD_LOCKS = {}
_THREAD_LOCKS_GUARD = Lock()


class SchemaMigrationRequired(ValueError):
    """A historical CSV must be backed up and upgraded before appending."""


def utc_timestamp(value):
    parsed = datetime.fromisoformat(str(value).strip().replace('Z', '+00:00'))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError('received_at_utc must include a timezone')
    return parsed.astimezone(timezone.utc)


def normalize_historical_row(row, browser_hint=None):
    """Map old headers without truncating or re-sanitizing collected values."""
    legacy_required = {'received_at_utc', 'event_at_utc', 'source', 'event_type',
                       'domain', 'path', 'page_title', 'content_allowed'}
    if not legacy_required.issubset(row):
        raise ValueError('CSV is missing required historical browser columns')
    if None in row or any(value is None for value in row.values()):
        raise ValueError('CSV row has missing or surplus cells')
    result = {str(key): str(value) for key, value in row.items()}
    for field in FIELDS:
        result.setdefault(field, '')
    utc_timestamp(result['received_at_utc'])
    if result['event_type'] not in EVENTS:
        raise ValueError('Invalid or missing event_type')
    browser = result['browser'].strip().lower()
    if not browser:
        browser = browser_hint or ('chrome' if result['source'] == 'chrome_extension' else 'other')
    if browser not in BROWSERS:
        raise ValueError('Unknown browser value; manual mapping required')
    result['browser'] = browser
    # Retain the original source and version; legacy records have no URL scheme.
    if not result['source']:
        result['source'] = 'browser_extension'
    return result


def _timestamp_key(value):
    if not value:
        return ''
    try:
        return utc_timestamp(value).isoformat(timespec='microseconds')
    except (TypeError, ValueError):
        return value


def _content_key(row):
    # URL remains an explicit discriminator: never collapse http and https rows.
    fields = ('browser', 'event_type', 'domain', 'path', 'url', 'page_title',
              'content_allowed', 'page_h1', 'meta_description', 'visible_text_excerpt')
    return tuple(str(row.get(field, '')) for field in fields)


def row_identity(row):
    """Deduplicate historical copies, retaining distinct receptions/heartbeats."""
    extras = tuple(sorted((key, str(value)) for key, value in row.items()
                          if key not in FIELDS and value != ''))
    return (_timestamp_key(row.get('received_at_utc', '')),
            _timestamp_key(row.get('event_at_utc', '')), *_content_key(row),
            row.get('source', ''), row.get('client_version', ''), extras)


def event_identity(row):
    """A retry preserves the client event time even if received time changes."""
    if row.get('event_at_utc'):
        return ('client_event', _timestamp_key(row['event_at_utc']), *_content_key(row))
    return ('received_event', *row_identity(row))


def read_csv(path):
    try:
        with Path(path).open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            fields = reader.fieldnames
            if not fields or any(not field for field in fields) or len(fields) != len(set(fields)):
                raise SchemaMigrationRequired('CSV has no valid, unique header')
            rows = []
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise SchemaMigrationRequired('CSV has incomplete rows; run migration first')
                if row.get('received_at_utc') == 'received_at_utc':
                    raise SchemaMigrationRequired('CSV contains a repeated header; run migration first')
                if set(FIELDS).issubset(fields):
                    try:
                        normalize_historical_row(row)
                        if not row['browser'] or not row['source']:
                            raise ValueError('Canonical source and browser must be explicit')
                    except ValueError as error:
                        raise SchemaMigrationRequired('CSV has invalid required values; run migration first') from error
                rows.append(row)
    except (csv.Error, UnicodeError) as error:
        raise SchemaMigrationRequired('CSV parsing failed; back up and run migration first') from error
    return fields, rows


@contextmanager
def output_lock(directory):
    """Serialize threads and processes, including the historical migration CLI."""
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.setdefault(str(directory).casefold(), RLock())
    with lock:
        with (directory / '.browser_activity.lock').open('a+b') as stream:
            stream.seek(0, os.SEEK_END)
            if not stream.tell():
                stream.write(b'0')
                stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class BrowserCSVStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self._cache = {}

    def append(self, row):
        day = utc_timestamp(row['received_at_utc']).date().isoformat()
        path = self.directory / f'browser_activity_{day}.csv'
        with output_lock(self.directory):
            exists = path.exists() and path.stat().st_size > 0
            stamp = (path.stat().st_mtime_ns, path.stat().st_size) if exists else None
            cached = self._cache.get(path)
            if cached is None or cached[0] != stamp:
                fields, rows = read_csv(path) if exists else (list(FIELDS), [])
                if not set(FIELDS).issubset(fields):
                    raise SchemaMigrationRequired('Old CSV schema: run migrate_browser_data.py first')
                identities = {event_identity(item) for item in rows}
            else:
                _, fields, identities = cached
            identity = event_identity(row)
            if identity in identities:
                return path, False
            needs_newline = False
            if exists:
                with path.open('rb') as stream:
                    stream.seek(-1, os.SEEK_END)
                    needs_newline = stream.read(1) not in (b'\n', b'\r')
            with path.open('a', encoding='utf-8-sig', newline='') as stream:
                if needs_newline:
                    stream.write('\n')
                writer = csv.DictWriter(stream, fieldnames=fields)
                if not exists:
                    writer.writeheader()
                writer.writerow({field: row.get(field, '') for field in fields})
                stream.flush()
                os.fsync(stream.fileno())
            identities.add(identity)
            stat = path.stat()
            self._cache[path] = ((stat.st_mtime_ns, stat.st_size), fields, identities)
            return path, True
