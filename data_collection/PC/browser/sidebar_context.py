"""Optional Firefox focus/service/title metadata; never reads chat bodies or inputs."""

import json
import hashlib
from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Lock, RLock, Thread, current_thread
import uuid
import unicodedata
import argparse
import time


IS_WINDOWS = os.name == 'nt'
PROBE_SOURCE = Path(__file__).resolve().with_name('firefox_sidebar_probe.cs')
_BUILD_LOCK = Lock()
SURFACES = frozenset({'sidebar', 'main_tab', 'browser_ui', 'not_firefox', 'unknown'})
SERVICES = frozenset({'chatgpt', 'claude', 'gemini', 'copilot', 'mistral', 'unknown'})
EVIDENCE = frozenset({
    'focused_sidebar_web_area', 'focused_sidebar_service_unknown',
    'focused_main_tab', 'focused_browser_ui', 'not_firefox_foreground',
    'focus_not_in_foreground', 'structural_markers_unavailable',
    'probe_unavailable', 'probe_timeout', 'unsupported_platform',
    'invalid_probe_response',
})
INTERACTION_TYPES = frozenset({'mouse_click', 'mouse_wheel', 'mouse_drag'})
CONTEXT_EVIDENCE = {
    'main_tab': 'mouse_main_tab_web_area',
    'browser_ui': 'mouse_browser_ui',
    'not_firefox': 'mouse_not_firefox',
}


def _unknown(evidence):
    return {'surface': 'unknown', 'service': 'unknown', 'evidence': evidence, 'conversation_title': ''}


def _title_metadata(value):
    value = ''.join(' ' if unicodedata.category(character) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') else character
                    for character in value)[:250].strip()
    return '' if value.lower().startswith(('http://', 'https://')) else value


def _sanitize(result):
    required = {'surface', 'service', 'evidence'}
    if (not isinstance(result, dict) or not required.issubset(result)
            or not set(result).issubset(required | {'conversation_title'})):
        return _unknown('invalid_probe_response')
    if not all(isinstance(value, str) for value in result.values()):
        return _unknown('invalid_probe_response')
    if (result['surface'] not in SURFACES or result['service'] not in SERVICES
            or result['evidence'] not in EVIDENCE):
        return _unknown('invalid_probe_response')
    expected_surface = {
        'focused_sidebar_web_area': 'sidebar', 'focused_sidebar_service_unknown': 'sidebar',
        'focused_main_tab': 'main_tab', 'focused_browser_ui': 'browser_ui',
        'not_firefox_foreground': 'not_firefox',
    }.get(result['evidence'], 'unknown')
    if result['surface'] != expected_surface:
        return _unknown('invalid_probe_response')
    if result['service'] != 'unknown' and (
            result['surface'] != 'sidebar' or result['evidence'] != 'focused_sidebar_web_area'):
        return _unknown('invalid_probe_response')
    if result['evidence'] == 'focused_sidebar_web_area' and result['service'] == 'unknown':
        return _unknown('invalid_probe_response')
    clean = {key: result[key] for key in ('surface', 'service', 'evidence')}
    confirmed = (clean['surface'] == 'sidebar' and clean['service'] != 'unknown'
                 and clean['evidence'] == 'focused_sidebar_web_area')
    clean['conversation_title'] = _title_metadata(result.get('conversation_title', '')) if confirmed else ''
    return clean


def _compiler_files():
    windows = Path(os.environ.get('SystemRoot', r'C:\Windows'))
    for framework in ('Framework64', 'Framework'):
        directory = windows / 'Microsoft.NET' / framework / 'v4.0.30319'
        files = (directory / 'csc.exe', directory / 'WPF' / 'UIAutomationClient.dll',
                 directory / 'WPF' / 'UIAutomationTypes.dll', directory / 'WPF' / 'WindowsBase.dll')
        if all(path.is_file() for path in files):
            return files
    return None


def _build_probe():
    """Build the fixed local C# source once; no PowerShell/policy changes."""
    if not IS_WINDOWS:
        return None
    try:
        source_hash = hashlib.sha256(PROBE_SOURCE.read_bytes()).hexdigest()
        directory = Path(tempfile.gettempdir()) / 'focusbuddy-sidebar' / source_hash
        executable = directory / 'probe.exe'
        checksum = directory / 'probe.sha256'
        with _BUILD_LOCK:
            if executable.is_file() and checksum.is_file():
                if hashlib.sha256(executable.read_bytes()).hexdigest() == checksum.read_text(encoding='ascii').strip():
                    return executable
            files = _compiler_files()
            if files is None:
                return None
            compiler, *assemblies = files
            directory.mkdir(parents=True, exist_ok=True)
            temporary = directory / ('probe-' + uuid.uuid4().hex + '.exe')
            try:
                result = subprocess.run(
                    [str(compiler), '/nologo', '/target:exe', '/out:' + str(temporary),
                     *('/reference:' + str(path) for path in assemblies), str(PROBE_SOURCE)],
                    capture_output=True, text=True, encoding='utf-8', errors='replace',
                    timeout=15, check=False,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    cwd=str(directory),
                )
                if result.returncode != 0 or not temporary.is_file():
                    return None
                digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
                os.replace(temporary, executable)
                checksum.write_text(digest, encoding='ascii')
                return executable
            finally:
                temporary.unlink(missing_ok=True)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def prepare_sidebar_probe():
    """Compile/cache the helper only; safe to prewarm without querying any UI."""
    return _build_probe() is not None


def probe_firefox_sidebar(timeout=2.5):
    """Return fresh focus/service/title metadata, or conservatively unknown.

    The helper inspects focused ancestors and one browser-owned provider selector.
    It does not change permissions/preferences or enumerate conversation content.
    Missing UIA markers, compilation failure or timeout is conservatively unknown.
    A cold build has a separate 15-second bound; receivers can prewarm it once.
    """
    if not IS_WINDOWS:
        return _unknown('unsupported_platform')
    try:
        executable = _build_probe()
        if executable is None:
            return _unknown('probe_unavailable')
        limit = max(0.1, min(float(timeout), 3.0))
        completed = subprocess.run(
            [str(executable)],
            capture_output=True, text=True, encoding='utf-8', errors='replace',
            timeout=limit, check=False,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            cwd=str(executable.parent),
        )
        if completed.returncode != 0:
            return _unknown('probe_unavailable')
        if len(completed.stdout) > 2048:
            return _unknown('invalid_probe_response')
        return _sanitize(json.loads(completed.stdout.strip().lstrip('\ufeff')))
    except subprocess.TimeoutExpired:
        return _unknown('probe_timeout')
    except (OSError, ValueError, TypeError):
        return _unknown('probe_unavailable')


def _interaction_time(value, now=None):
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if stamp.tzinfo is None or stamp.utcoffset() is None:
            return None
        stamp = stamp.astimezone(timezone.utc)
        age = ((now or datetime.now(timezone.utc)) - stamp).total_seconds()
        return stamp.isoformat(timespec='milliseconds') if -1 <= age <= 2 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _sanitize_interaction(result, now=None):
    """Validate a fresh physical-pointer observation without exposing coordinates."""
    fields = {'surface', 'service', 'evidence', 'conversation_title',
              'interaction_type', 'interaction_at_utc'}
    if not isinstance(result, dict) or set(result) != fields:
        return None
    if (result.get('evidence') != 'mouse_sidebar_web_area'
            or not isinstance(result.get('interaction_type'), str)
            or result.get('interaction_type') not in INTERACTION_TYPES
            or not isinstance(result.get('interaction_at_utc'), str)):
        return None
    base = {field: result[field] for field in ('surface', 'service', 'evidence', 'conversation_title')}
    # Mouse evidence is deliberately not accepted by the one-shot focus protocol.
    base['evidence'] = 'focused_sidebar_web_area'
    clean = _sanitize(base)
    if clean['surface'] != 'sidebar' or clean['service'] == 'unknown':
        return None
    stamp = _interaction_time(result['interaction_at_utc'], now=now)
    if stamp is None:
        return None
    clean.update(evidence='mouse_sidebar_web_area', interaction_type=result['interaction_type'],
                 interaction_at_utc=stamp)
    return clean


def _sanitize_context(result, now=None):
    """Enum-only clearing evidence, routed separately and never a CSV event."""
    fields = {'surface', 'service', 'evidence', 'conversation_title',
              'interaction_type', 'interaction_at_utc'}
    if (not isinstance(result, dict) or set(result) != fields
            or not all(isinstance(value, str) for value in result.values())):
        return None
    if (result['surface'] not in CONTEXT_EVIDENCE
            or result['evidence'] != CONTEXT_EVIDENCE[result['surface']]
            or result['service'] != 'unknown' or result['conversation_title'] != ''
            or result['interaction_type'] not in INTERACTION_TYPES):
        return None
    stamp = _interaction_time(result['interaction_at_utc'], now=now)
    if stamp is None:
        return None
    return dict(result, interaction_at_utc=stamp)


class SidebarInteractionMonitor:
    """Hidden physical mouse monitor, enabled/stopped by the receiver's opt-in gate.

    Only fresh, confirmed sidebar service/title interactions reach ``on_event``.
    Hover, movement, raw coordinates, keys, input values and chat bodies are never
    emitted. The owning receiver must stop this monitor when tracking is paused.
    """

    def __init__(self, on_event, on_context=None):
        self.on_event = on_event
        self.on_context = on_context
        self.last_error = None
        self._process = None
        self._reader = None
        self._lock = RLock()
        self._ready = Event()
        self._stopping = Event()
        self._available = False

    @property
    def running(self):
        with self._lock:
            return self._process is not None and self._process.poll() is None and self._available

    def start(self):
        with self._lock:
            if self.running:
                return True
            self.stop()
            if not IS_WINDOWS:
                self.last_error = 'unsupported_platform'
                return False
            executable = _build_probe()
            if executable is None:
                self.last_error = 'probe_unavailable'
                return False
            self._ready.clear()
            self._stopping.clear()
            self._available = False
            self.last_error = None
            try:
                self._process = subprocess.Popen(
                    [str(executable), '--watch-mouse'], stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    text=True, encoding='utf-8', errors='replace', bufsize=1,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                    cwd=str(executable.parent),
                )
            except OSError:
                self.last_error = 'probe_unavailable'
                return False
            self._reader = Thread(target=self._read_events, args=(self._process,),
                                  name='focusbuddy-sidebar-interactions', daemon=True)
            self._reader.start()
            if not self._ready.wait(timeout=2.5) or not self.running:
                self.last_error = self.last_error or 'probe_unavailable'
                self.stop()
                return False
            return True

    def _handle_line(self, line, now=None):
        if self._stopping.is_set() or len(line) > 4096:
            return False
        try:
            result = json.loads(line)
            if isinstance(result, dict) and set(result) == {'monitor'}:
                if result['monitor'] == 'ready':
                    self._available = True
                    self._ready.set()
                elif result['monitor'] == 'unavailable':
                    self._available = False
                    self.last_error = 'probe_unavailable'
                    self._ready.set()
                return False
            context = _sanitize_context(result, now=now)
            if context is not None:
                if self.on_context is not None:
                    self.on_context(context)
                    return True
                return False
            clean = _sanitize_interaction(result, now=now)
            if clean is None:
                return False
            self.on_event(clean)
            return True
        except (ValueError, TypeError, KeyError):
            return False
        except Exception:
            # Callbacks are application code and can contain private diagnostics.
            self.last_error = 'callback_failed'
            return False

    def _read_events(self, process):
        try:
            while not self._stopping.is_set() and self._process is process:
                line = process.stdout.readline(4097)
                if not line:
                    break
                if self._process is not process:
                    break
                self._handle_line(line)
        except (OSError, ValueError):
            pass
        finally:
            if self._process is process:
                self._available = False
                self._ready.set()

    def stop(self):
        with self._lock:
            self._stopping.set()
            self._available = False
            process, reader = self._process, self._reader
            self._process, self._reader = None, None
            if process is not None:
                try:
                    if process.stdin:
                        process.stdin.close()
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        try:
                            process.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait(timeout=0.5)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
                finally:
                    if process.stdout:
                        process.stdout.close()
            if reader is not None and reader is not current_thread():
                reader.join(timeout=0.5)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Check Firefox focus and sidebar service/title metadata only.')
    parser.add_argument('--watch', action='store_true', help='Sample continuously while you switch to Firefox')
    parser.add_argument('--watch-interactions', action='store_true', help='Check physical sidebar clicks/selection release/scrolls without CSV writes')
    parser.add_argument('--seconds', type=float, default=30, help='Watch duration, from 1 to 300 seconds')
    options = parser.parse_args(argv)
    if not 1 <= options.seconds <= 300:
        parser.error('--seconds must be between 1 and 300')
    if options.watch and options.watch_interactions:
        parser.error('choose either --watch or --watch-interactions')
    if options.watch_interactions:
        report = lambda event: print(json.dumps(event), flush=True)
        monitor = SidebarInteractionMonitor(report, on_context=report)
        if not monitor.start():
            print(json.dumps(_unknown(monitor.last_error or 'probe_unavailable')), flush=True)
            return 1
        print('Click, select, or scroll inside the Firefox sidebar. Only service/title interaction metadata is printed; no chat body or CSV writes.', flush=True)
        deadline = time.monotonic() + options.seconds
        try:
            while time.monotonic() < deadline:
                time.sleep(min(0.25, max(0, deadline - time.monotonic())))
        except KeyboardInterrupt:
            pass
        finally:
            monitor.stop()
        print('Interaction check finished.', flush=True)
        return 0
    if not options.watch:
        print(json.dumps(probe_firefox_sidebar()), flush=True)
        return 0
    if not prepare_sidebar_probe():
        print(json.dumps(_unknown('probe_unavailable')), flush=True)
        return 1
    print('Switch to Firefox and click the sidebar input. Only focus/service metadata and the conversation page title are printed; no chat body.', flush=True)
    deadline = time.monotonic() + options.seconds
    previous = None
    while time.monotonic() < deadline:
        result = probe_firefox_sidebar()
        if result != previous:
            print(json.dumps(result), flush=True)
            previous = result
        time.sleep(min(0.5, max(0, deadline - time.monotonic())))
    print('Focus check finished.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
