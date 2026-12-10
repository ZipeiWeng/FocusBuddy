"""Back up and merge historical browser CSVs without deleting source files.

Run from the project root:
    py data_collection/PC/browser/migrate_browser_data.py --dry-run
    py data_collection/PC/browser/migrate_browser_data.py

Only this migration command upgrades historical headers. The live receiver does
not rewrite a CSV with an incompatible header. Original bytes and rejected rows
are retained in a private migration_backups directory before replacing a daily
canonical CSV. Legacy files and *_origin.csv copies are left in place.
"""

import argparse
import csv
import hashlib
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from browser_storage import FIELDS, normalize_historical_row, output_lock, row_identity


@dataclass
class Snapshot:
    path: Path
    relative_path: str
    content: bytes
    sha256: str
    columns: list
    rows: int = 0
    accepted: int = 0
    rejected: int = 0
    duplicates: int = 0


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _sources(project_root, output_dir):
    legacy_dir = project_root / 'data' / 'PC' / 'browser'
    candidates = list(output_dir.glob('browser_activity*.csv')) if output_dir.exists() else []
    if legacy_dir.exists():
        candidates.extend(legacy_dir.rglob('browser_activity*.csv'))
    paths = []
    for path in sorted(set(candidates)):
        resolved = path.resolve()
        if not resolved.is_relative_to(project_root):
            raise ValueError(f'Source resolves outside the project: {path}')
        relative_parts = path.relative_to(project_root).parts
        if any(part.lower().startswith(('archive_', 'migration_backups')) for part in relative_parts):
            continue
        paths.append(path)
    return paths


def _browser_hint(path, project_root):
    relative = path.relative_to(project_root / 'data' / 'PC')
    if len(relative.parts) >= 3 and relative.parts[0].lower() == 'browser':
        return relative.parts[1].lower()
    return None


def _parse_snapshot(snapshot, hint):
    """Yield accepted mapped rows and retain rejected original cells privately."""
    accepted = []
    rejected = []
    try:
        reader = csv.reader(io.StringIO(snapshot.content.decode('utf-8-sig'), newline=''), strict=True)
        header = next(reader, [])
        if not header:
            return accepted, rejected
        if len(set(header)) != len(header) or any(not name for name in header):
            raise ValueError('CSV header has empty or duplicate columns')
        snapshot.columns = header
        for cells in reader:
            if not cells or all(not cell for cell in cells):
                continue
            snapshot.rows += 1
            row = dict(zip(header, cells))
            try:
                if cells == header:
                    raise ValueError('Repeated CSV header inside data')
                if len(cells) != len(header):
                    raise ValueError(f'Expected {len(header)} columns, found {len(cells)}')
                mapped = normalize_historical_row(row, browser_hint=hint)
            except (ValueError, TypeError) as error:
                snapshot.rejected += 1
                rejected.append({
                    'file': snapshot.relative_path,
                    'line': reader.line_num,
                    'reason': str(error),
                    'columns': header,
                    'cells': cells,
                    'record': row,
                })
            else:
                snapshot.accepted += 1
                accepted.append(mapped)
    except (UnicodeDecodeError, csv.Error, ValueError) as error:
        snapshot.rejected += 1
        rejected.append({
            'file': snapshot.relative_path,
            'reason': f'File parsing stopped: {error}',
            'original_file_preserved': True,
        })
    return accepted, rejected


def _utc_date(row):
    timestamp = datetime.fromisoformat(row['received_at_utc'].replace('Z', '+00:00'))
    return timestamp.astimezone(timezone.utc).date().isoformat()


def _serialize(rows, fieldnames):
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode('utf-8-sig')


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + '\n', encoding='utf-8')


def _verify_snapshots(snapshots):
    for snapshot in snapshots:
        if not snapshot.path.exists() or _sha256(snapshot.path.read_bytes()) != snapshot.sha256:
            raise RuntimeError(
                f'Source changed during migration: {snapshot.relative_path}. '
                'Stop old receivers and run migration again; backup snapshots are retained.'
            )


def _write_backups(backup_dir, snapshots, rejected, report):
    backup_dir.mkdir(parents=True, exist_ok=False)
    manifest = []
    for index, snapshot in enumerate(snapshots, start=1):
        # OneDrive workspaces can already approach Windows' 260-character path
        # limit. Keep backup names short; the manifest retains original paths.
        backup = backup_dir / 'originals' / f'source_{index:04d}.csv'
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(snapshot.content)
        if _sha256(backup.read_bytes()) != snapshot.sha256:
            raise RuntimeError(f'Backup verification failed: {snapshot.relative_path}')
        manifest.append({
            'file': snapshot.relative_path,
            'backup': backup.relative_to(backup_dir).as_posix(),
            'sha256': snapshot.sha256,
            'bytes': len(snapshot.content),
            'columns': snapshot.columns,
            'rows': snapshot.rows,
            'accepted': snapshot.accepted,
            'rejected': snapshot.rejected,
            'duplicates': snapshot.duplicates,
        })
    _write_json(backup_dir / 'manifest.json', manifest)
    with (backup_dir / 'rejected_rows.jsonl').open('w', encoding='utf-8') as stream:
        for entry in rejected:
            stream.write(json.dumps(entry, ensure_ascii=True) + '\n')
    _write_json(backup_dir / 'report.json', report)


def _migrate_locked(project_root, output_dir, dry_run):
    snapshots = []
    rejected = []
    records = {}
    extra_fields = []
    for path in _sources(project_root, output_dir):
        content = path.read_bytes()
        snapshot = Snapshot(path, path.relative_to(project_root).as_posix(), content, _sha256(content), [])
        snapshots.append(snapshot)
        rows, bad_rows = _parse_snapshot(snapshot, _browser_hint(path, project_root))
        rejected.extend(bad_rows)
        for row in rows:
            for key in row:
                if key not in FIELDS and key not in extra_fields:
                    extra_fields.append(key)
            identity = row_identity(row)
            if identity in records:
                snapshot.duplicates += 1
                # Retain any extra metadata present only in one duplicate copy.
                for key, value in row.items():
                    if value and not records[identity].get(key):
                        records[identity][key] = value
            else:
                records[identity] = row

    fieldnames = list(FIELDS) + sorted(extra_fields)
    by_day = {}
    for row in records.values():
        by_day.setdefault(_utc_date(row), []).append(row)
    plans = []
    original_targets = {snapshot.path: snapshot for snapshot in snapshots}
    for day, rows in sorted(by_day.items()):
        # Stable ordering makes retries idempotent and keeps true event order.
        rows.sort(key=lambda row: (
            datetime.fromisoformat(row['received_at_utc'].replace('Z', '+00:00')).astimezone(timezone.utc),
            row.get('browser', ''), row.get('event_at_utc', ''),
        ))
        target = output_dir / f'browser_activity_{day}.csv'
        content = _serialize(rows, fieldnames)
        old = original_targets.get(target)
        if old is None or old.content != content:
            plans.append((target, content, old.sha256 if old else None))

    report = {
        'status': 'dry_run' if dry_run else 'unchanged',
        'source_files': len(snapshots),
        'source_records': sum(item.rows for item in snapshots),
        'accepted_records_before_dedup': sum(item.accepted for item in snapshots),
        'duplicate_records': sum(item.duplicates for item in snapshots),
        'unique_records': len(records),
        'rejected_records': len(rejected),
        'rejected_originals_preserved': True,
        'columns': fieldnames,
        'days': {day: len(rows) for day, rows in sorted(by_day.items())},
        'updated_files': [target.relative_to(project_root).as_posix() for target, _, _ in plans],
        'backup_directory': None,
        'legacy_files_deleted': False,
    }
    if dry_run or not plans:
        return report

    run_id = datetime.now(timezone.utc).strftime('%Y%m%d_') + uuid4().hex[:8]
    backup_dir = output_dir / 'migration_backups' / run_id
    report['backup_directory'] = backup_dir.relative_to(project_root).as_posix()
    report['status'] = 'prepared'
    _write_backups(backup_dir, snapshots, rejected, report)
    _verify_snapshots(snapshots)

    staged_dir = backup_dir / 'staged'
    staged_dir.mkdir()
    staged = []
    for target, content, expected_hash in plans:
        staged_path = staged_dir / target.name
        staged_path.write_bytes(content)
        if _sha256(staged_path.read_bytes()) != _sha256(content):
            raise RuntimeError(f'Staged CSV verification failed: {target.name}')
        staged.append((staged_path, target, expected_hash))

    committed = []
    try:
        for staged_path, target, expected_hash in staged:
            if expected_hash is None:
                if target.exists():
                    raise RuntimeError(f'Output appeared during migration: {target.name}')
            elif not target.exists() or _sha256(target.read_bytes()) != expected_hash:
                raise RuntimeError(f'Output changed during migration: {target.name}')
            os.replace(staged_path, target)
            committed.append(target.relative_to(project_root).as_posix())
        report['status'] = 'complete'
    except Exception:
        report['status'] = 'partial' if committed else 'not_committed'
        report['committed_files'] = committed
        _write_json(backup_dir / 'report.json', report)
        raise
    report['committed_files'] = committed
    _write_json(backup_dir / 'report.json', report)
    return report


def migrate(project_root, dry_run=False):
    project_root = Path(project_root).resolve()
    output_dir = project_root / 'data' / 'PC' / 'pcBrowserDataCollection'
    if not output_dir.resolve().is_relative_to(project_root):
        raise ValueError('Output directory resolves outside the project')
    if dry_run:
        # A dry run must not create the output directory or a lock file.
        return _migrate_locked(project_root, output_dir, True)
    with output_lock(output_dir):
        return _migrate_locked(project_root, output_dir, False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--dry-run', action='store_true', help='Inspect and plan without changing any file')
    arguments = parser.parse_args(argv)
    report = migrate(arguments.project_root, dry_run=arguments.dry_run)
    # Counts and paths only; page content appears only in private backup files.
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
