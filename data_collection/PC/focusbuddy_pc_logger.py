"""FocusBuddy - Phase 1 PC activity logger (Windows).

Collects foreground application process names and keyboard/mouse idle time.
Window titles are collected only for processes enabled in pc_logger_config.json.
No screenshots, typed text, document bodies or URLs are read. Samples every 2 s.

Run: py -m pip install psutil
     py focusbuddy_pc_logger.py
Starts PC sampling and the browser receiver together. Stop both with Ctrl+C.
Use --pc-only only for separate PC-sampler diagnostics.
Shares data/PC/activityTimeline/activity_timeline_YYYY-MM-DD.csv with browsers.
"""

import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import unicodedata
from threading import RLock

if __package__:
    from .pc_storage import PC_FIELDS, TITLE_STATUSES, PCSchemaError, append_pc_row
    from .unified_activity import UnifiedActivityStore
else:
    from pc_storage import PC_FIELDS, TITLE_STATUSES, PCSchemaError, append_pc_row
    from unified_activity import UnifiedActivityStore

try:
    import psutil
except ImportError:
    raise SystemExit("Missing dependency. Install with: py -m pip install psutil")

SAMPLE_INTERVAL_SECONDS = 2.0
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FOLDER = Path(os.getenv('FOCUSBUDDY_ACTIVITY_DATA_DIR',
                             str(PROJECT_ROOT / 'data' / 'PC' / 'activityTimeline')))
CONFIG_PATH = Path(__file__).resolve().with_name('pc_logger_config.json')
MAX_TITLE_CHARACTERS = 500


def log(message):
    encoding = getattr(sys.stdout, 'encoding', None)
    if encoding:
        message = message.encode(encoding, errors='backslashreplace').decode(encoding)
    print(message, flush=True)


class PCLoggerConfig:
    """Hot-reloaded per-process title switches; invalid configuration fails closed."""

    def __init__(self, path=CONFIG_PATH, on_warning=None):
        self.path = Path(path)
        self.on_warning = on_warning if on_warning is not None else log
        self._fingerprint = None
        self._warned = None
        self.reason = 'not loaded'
        self._config_lock = RLock()
        self._settings = self._closed_settings()

    @staticmethod
    def _closed_settings():
        return {'window_title': {'enabled': False, 'default': False, 'processes': {}},
                'timeline': {'enabled': False, 'interval_seconds': 30}}

    @staticmethod
    def _validate(value):
        if not isinstance(value, dict) or not set(value).issubset({'window_title', 'timeline'}):
            raise ValueError('invalid config')
        title = value.get('window_title')
        if not isinstance(title, dict) or set(title) != {'enabled', 'default', 'processes'}:
            raise ValueError('invalid title settings')
        if type(title['enabled']) is not bool or type(title['default']) is not bool or not isinstance(title['processes'], dict):
            raise ValueError('invalid title switches')
        processes = {}
        for name, enabled in title['processes'].items():
            if (not isinstance(name, str) or not 5 <= len(name) <= 128 or name != name.strip()
                    or not name.lower().endswith('.exe') or any(character in name for character in '\\/:*?"<>|')
                    or any(unicodedata.category(character).startswith('C') for character in name)
                    or type(enabled) is not bool or name.lower() in processes):
                raise ValueError('invalid process switch')
            processes[name.lower()] = enabled
        timeline = value.get('timeline', {'enabled': True, 'interval_seconds': 30})
        if not isinstance(timeline, dict) or set(timeline) != {'enabled', 'interval_seconds'}:
            raise ValueError('invalid timeline settings')
        interval = timeline['interval_seconds']
        if (type(timeline['enabled']) is not bool or type(interval) not in (int, float)
                or not 5 <= interval <= 3600 or not math.isfinite(interval)):
            raise ValueError('invalid timeline interval')
        return {'window_title': {'enabled': title['enabled'], 'default': title['default'], 'processes': processes},
                'timeline': {'enabled': timeline['enabled'], 'interval_seconds': interval}}

    def _disable(self, reason):
        self._settings = self._closed_settings()
        self.reason = reason
        if self._warned != reason:
            self._warned = reason
            try:
                self.on_warning('[config] Window titles disabled: ' + reason)
            except Exception:
                pass

    @staticmethod
    def _unique_json_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('duplicate config key')
            result[key] = value
        return result

    def _current_unlocked(self):
        try:
            raw = self.path.read_bytes()
        except OSError:
            self._fingerprint = None
            self._disable('configuration file unavailable')
        else:
            fingerprint = hashlib.sha256(raw).digest()
            if fingerprint != self._fingerprint:
                self._fingerprint = fingerprint
                try:
                    value = json.loads(raw, object_pairs_hook=self._unique_json_object)
                except (ValueError, UnicodeError):
                    self._disable('invalid JSON or encoding')
                else:
                    try:
                        self._settings = self._validate(value)
                    except (ValueError, TypeError):
                        self._disable('invalid configuration structure or values')
                    else:
                        self.reason = None
                        self._warned = None
        # A caller cannot mutate the cached privacy switches in place.
        return {'window_title': {'enabled': self._settings['window_title']['enabled'],
                                'default': self._settings['window_title']['default'],
                                'processes': dict(self._settings['window_title']['processes'])},
                'timeline': dict(self._settings['timeline'])}

    def current(self):
        with self._config_lock:
            return self._current_unlocked()

    def title_allowed(self, process):
        title = self.current()['window_title']
        return title['enabled'] and title['processes'].get(str(process).lower(), title['default'])

    def timeline_settings(self):
        return self.current()['timeline']


CONFIG = PCLoggerConfig()

if sys.platform != "win32":
    raise SystemExit("This starter script is for Windows 10/11 only.")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

user32.GetForegroundWindow.argtypes = ()
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
user32.GetWindowThreadProcessId.restype = wintypes.DWORD
user32.GetWindowTextW.argtypes = (wintypes.HWND, wintypes.LPWSTR, ctypes.c_int)
user32.GetWindowTextW.restype = ctypes.c_int

class LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

user32.GetLastInputInfo.argtypes = (ctypes.POINTER(LASTINPUTINFO),)
user32.GetLastInputInfo.restype = wintypes.BOOL
kernel32.GetTickCount.argtypes = ()
kernel32.GetTickCount.restype = wintypes.DWORD


def _window_pid(hwnd):
    pid = wintypes.DWORD(0)
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return pid.value


def _process_name(pid):
    try:
        return psutil.Process(pid).name().lower()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return "unavailable"


def foreground_app_name():
    hwnd = user32.GetForegroundWindow()
    pid = _window_pid(hwnd) if hwnd else 0
    return _process_name(pid) if pid else 'unknown'


def _safe_window_title(value):
    title = ''.join(' ' if unicodedata.category(character) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') else character
                    for character in str(value or ''))[:MAX_TITLE_CHARACTERS].strip()
    if title and title[0] in '=+-@':
        title = "'" + title[:MAX_TITLE_CHARACTERS - 1]
    return title


def sample_foreground(config=None):
    """Return (process, title, status) from one verified HWND/PID ownership chain."""
    config = CONFIG if config is None else config
    hwnd = user32.GetForegroundWindow()
    pid = _window_pid(hwnd) if hwnd else 0
    if not pid:
        return 'unknown', '', 'unavailable'
    app = _process_name(pid)
    if app == 'unavailable':
        return app, '', 'unavailable'
    if not config.title_allowed(app):
        # In particular, browsers/chats/unknown processes never reach title APIs
        # under the shipped default:false per-process configuration.
        return app, '', 'disabled'
    if user32.GetForegroundWindow() != hwnd or _window_pid(hwnd) != pid:
        return app, '', 'foreground_changed'
    buffer = ctypes.create_unicode_buffer(MAX_TITLE_CHARACTERS + 1)
    try:
        copied = user32.GetWindowTextW(hwnd, buffer, len(buffer))
    except OSError:
        return app, '', 'unavailable'
    if user32.GetForegroundWindow() != hwnd or _window_pid(hwnd) != pid:
        return app, '', 'foreground_changed'
    if not config.title_allowed(app):
        return app, '', 'disabled'
    title = _safe_window_title(buffer.value) if copied > 0 else ''
    return (app, title, 'collected') if title else (app, '', 'unavailable')


def idle_seconds():
    last = LASTINPUTINFO()
    last.cbSize = ctypes.sizeof(last)
    if not user32.GetLastInputInfo(ctypes.byref(last)):
        return None
    elapsed_ms = (int(kernel32.GetTickCount()) - int(last.dwTime)) & 0xFFFFFFFF
    return round(elapsed_ms / 1000, 1)


def save_row(timestamp, app, idle, window_title='', title_status='disabled'):
    if not isinstance(title_status, str) or title_status not in TITLE_STATUSES:
        raise ValueError('Invalid title_status')
    title = _safe_window_title(window_title) if title_status == 'collected' else ''
    return UnifiedActivityStore(DATA_FOLDER).append_pc_sample(timestamp, app, idle, title, title_status)


def main(stop_event=None):
    log('FocusBuddy PC logger is running. Interval: 2 seconds.')
    log(f'Data folder: {DATA_FOLDER}')
    log(f'Per-process window-title switches (hot reload): {CONFIG_PATH}')
    log('PC and browser events share one UTC daily CSV, sorted by event time.')
    log('No document bodies or typed text. Ctrl+C to stop.\n')
    try:
        while stop_event is None or not stop_event.is_set():
            now = datetime.now().astimezone()
            app, title, status = sample_foreground()
            idle = idle_seconds()
            try:
                save_row(now, app, idle, title, status)
                log(f"{now.strftime('%H:%M:%S')} | app: {app:<24} | idle: {idle}s | title={status}")
            except (ValueError, OSError) as error:
                log(f'[storage] PC sample not saved: {error}')
            if stop_event is None:
                time.sleep(SAMPLE_INTERVAL_SECONDS)
            else:
                stop_event.wait(SAMPLE_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        log(f'\nStopped. Data is saved in: {DATA_FOLDER}')


if __name__ == "__main__":
    if __package__:
        from .start_focusbuddy import main as start
    else:
        from start_focusbuddy import main as start
    raise SystemExit(start(pc_logger=sys.modules[__name__]))
