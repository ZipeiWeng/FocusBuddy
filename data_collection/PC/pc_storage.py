"""Locked PC CSV appends with verified, backed-up legacy header upgrades."""

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
from threading import Lock, RLock
import uuid


LEGACY_FIELDS = ['timestamp_local', 'timestamp_unix_ms', 'source', 'app_process', 'idle_seconds']
PC_FIELDS = LEGACY_FIELDS + ['window_title', 'title_status']
TITLE_STATUSES = frozenset({'collected', 'disabled', 'unavailable', 'foreground_changed', 'legacy'})
_LOCKS = {}
_LOCKS_GUARD = Lock()
_VALIDATED = {}


class PCSchemaError(ValueError):
    """An existing PC CSV cannot safely accept another sample."""


@contextmanager
def output_lock(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with _LOCKS_GUARD:
        lock = _LOCKS.setdefault(str(directory).casefold(), RLock())
    with lock:
        with (directory / '.pc_activity.lock').open('a+b') as stream:
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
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


def _read_table(data):
    try:
        reader = csv.reader(io.StringIO(data.decode('utf-8-sig'), newline=''), strict=True)
        table = list(reader)
    except (UnicodeError, csv.Error) as error:
        raise PCSchemaError('PC CSV cannot be parsed; original file was not changed') from error
    if not table or table[0] not in (LEGACY_FIELDS, PC_FIELDS):
        raise PCSchemaError('Unknown PC CSV header; original file was not changed')
    fields, rows = table[0], table[1:]
    for row in rows:
        if len(row) != len(fields) or row == fields:
            raise PCSchemaError('Malformed PC CSV rows; original file was not changed')
        if fields == PC_FIELDS:
            if row[-1] not in TITLE_STATUSES or (row[-1] != 'collected' and row[-2] != ''):
                raise PCSchemaError('Invalid PC title status; original file was not changed')
    return fields, rows


def _upgrade_legacy(path, original, rows):
    identifier = datetime.now(timezone.utc).strftime('%Y%m%d') + '_' + uuid.uuid4().hex[:8]
    backup = path.parent / 'backups' / identifier / 'original.csv'
    backup.parent.mkdir(parents=True, exist_ok=False)
    with backup.open('xb') as stream:
        stream.write(original)
        stream.flush()
        os.fsync(stream.fileno())
    digest = hashlib.sha256(original).hexdigest()
    if hashlib.sha256(backup.read_bytes()).hexdigest() != digest:
        raise PCSchemaError('PC backup verification failed; original file was not changed')
    manifest = {'original_file': path.name, 'original_sha256': digest, 'bytes': len(original),
                'backup_file': 'original.csv', 'schema_change': 'legacy_5_to_title_7',
                'backed_up_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds')}
    with backup.with_name('manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=True, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    staged = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                         prefix='.pc_upgrade_', suffix='.csv',
                                         dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerow(PC_FIELDS)
            writer.writerows(row + ['', 'legacy'] for row in rows)
            stream.flush()
            os.fsync(stream.fileno())
        fields, verified = _read_table(staged.read_bytes())
        if fields != PC_FIELDS or verified != [row + ['', 'legacy'] for row in rows]:
            raise PCSchemaError('PC upgrade verification failed; original file was not changed')
        if path.read_bytes() != original:
            raise PCSchemaError('PC CSV changed during upgrade; original and backup retained')
        os.replace(staged, path)
        staged = None
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return backup


def append_pc_row(directory, day, row):
    """Append one new sample; old five-column rows retain every original value."""
    if list(row) != PC_FIELDS or row['title_status'] not in TITLE_STATUSES:
        raise PCSchemaError('Invalid PC sample fields or title status')
    path = Path(directory) / f'pc_activity_{day}.csv'
    with output_lock(path.parent):
        exists = path.exists() and path.stat().st_size > 0
        stamp = (path.stat().st_mtime_ns, path.stat().st_size) if exists else None
        if exists and _VALIDATED.get(path.resolve()) != stamp:
            original = path.read_bytes()
            fields, rows = _read_table(original)
            if fields == LEGACY_FIELDS:
                _upgrade_legacy(path, original, rows)
        needs_newline = False
        if exists:
            with path.open('rb') as stream:
                stream.seek(-1, os.SEEK_END)
                needs_newline = stream.read(1) not in (b'\r', b'\n')
        with path.open('a', encoding='utf-8', newline='') as stream:
            if needs_newline:
                stream.write('\n')
            writer = csv.DictWriter(stream, fieldnames=PC_FIELDS)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            os.fsync(stream.fileno())
        stat = path.stat()
        _VALIDATED[path.resolve()] = (stat.st_mtime_ns, stat.st_size)
    return path
