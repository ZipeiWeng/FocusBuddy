"""FocusBuddy iPhone Shortcuts receiver (multi-app, local-network only).

Place this file at FocusBuddy/data_collection/Phone/phone_event_server.py
Run from FocusBuddy root: py "data_collection/Phone/phone_event_server.py"
Records one UTC-dated CSV per day at data/Phone/phoneAppActivityDataCollection/.
GET /state returns event inference without blocking requests. Events update
state immediately by default; reconciliation is optional. App state never expires. The public
status is ACTIVE or INACTIVE at App scope, inferred from received events.

This is a small research prototype, not a public internet-facing service.
"""
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from threading import Lock
import argparse
import csv
import json
import math
import os
import re
import secrets

if __package__:
    from .phone_state import CurrentStateTracker, PhoneActivityState, PhoneStatus
else:
    from phone_state import CurrentStateTracker, PhoneActivityState, PhoneStatus

HOST = "0.0.0.0"  # Trusted private LAN only; Windows Firewall: private networks only.
PORT = 8765
HERE = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FOLDER = PROJECT_ROOT / "data" / "Phone" / "phoneAppActivityDataCollection"
KEY_FILE = HERE / ".phone_access_key"  # Preserve an existing key if upgrading.
FIELDS = ["received_at_utc", "source", "app", "event"]
WRITE_LOCK = Lock()
INVALID_PERCENT_ESCAPE = re.compile(r'%(?![0-9a-fA-F]{2})')


def load_access_key(path=KEY_FILE):
    """Load the existing credential only at startup, never on module import."""
    path = Path(path)
    try:
        key = path.read_text(encoding='utf-8').strip()
    except FileNotFoundError:
        key = secrets.token_urlsafe(24)
        try:
            with path.open('x', encoding='utf-8') as stream:
                stream.write(key)
        except FileExistsError:
            key = path.read_text(encoding='utf-8').strip()
    if not key:
        raise RuntimeError('.phone_access_key is empty; existing credential was not changed')
    return key


def utc_now():
    return datetime.now(timezone.utc)


def decode_legacy_app_name(value: str | None):
    """Handle one extra encoding layer in legacy Unicode App-name fields.

    parse_qs has already decoded the normal URL layer. Do not recursively
    decode, transform ASCII-only percent names, or interpret '+' as a space.
    """
    if not value or not value.isascii() or '%' not in value or INVALID_PERCENT_ESCAPE.search(value):
        return value
    try:
        decoded = unquote(value, encoding='utf-8', errors='strict')
    except UnicodeDecodeError:
        return value
    return decoded if not decoded.isascii() else value


def parse_device_locked(params):
    """Read one explicit native lock observation, never guess missing data."""
    if 'device_locked' not in params:
        return None
    values = params['device_locked']
    if len(values) != 1:
        raise ValueError('device_locked must be provided exactly once')
    value = values[0].strip().casefold()
    if value in ('true', '1', 'yes', '是'):
        return True
    if value in ('false', '0', 'no', '否'):
        return False
    raise ValueError('device_locked must be true/false, 1/0, yes/no or 是/否')


class Handler(BaseHTTPRequestHandler):
    def reject_event(self, message, brief):
        # Validation messages contain no request URLs, credentials or payloads.
        if self.server.debug:
            print('[rejected HTTP] ' + message, flush=True)
        else:
            print('[错误] ' + brief, flush=True)
        return self.reply(400, message)

    def reply(self, status: int, message: str, content_type='text/plain; charset=utf-8'):
        b = (message + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def authorized(self, params):
        header = self.headers.get('Authorization')
        if header is not None:
            parts = header.split(None, 1)
            if len(parts) != 2 or parts[0].lower() != 'bearer':
                return False
            supplied = parts[1]
        else:
            supplied = params.get('key', [''])[0]
        return secrets.compare_digest(supplied.encode('utf-8'), self.server.access_key.encode('utf-8'))

    def do_GET(self):
        url = urlsplit(self.path)
        if url.path == "/health":
            return self.reply(200, "FocusBuddy phone receiver is running.")
        if url.path not in ('/event', '/state', '/observation'):
            return self.reply(404, "Unknown endpoint")
        try:
            params = parse_qs(url.query, keep_blank_values=True)
            if not self.authorized(params):
                return self.reply(403, "Invalid access key")
            if url.path == '/state':
                payload = json.dumps(self.server.state.snapshot(), ensure_ascii=False, allow_nan=False)
                return self.reply(200, payload, 'application/json; charset=utf-8')
            if url.path == '/observation':
                return self.record_observation(params)
            received_app = params.get("app", [""])[0]
            raw_app = decode_legacy_app_name(received_app)
            app = raw_app.strip()
            event = params.get("event", [""])[0].strip().lower()
            if event not in ("opened", "closed"):
                return self.reject_event("event must be opened or closed", 'event 必须为 opened 或 closed')
            if any(c in raw_app for c in "\r\n\x00"):
                return self.reject_event('App name must not contain control characters', 'App 名称无效')
            if not app:
                if event == 'closed':
                    # A close does not need the identity of the previous App.
                    # Older Shortcuts may send no name after leaving an App.
                    app = 'unknown'
                else:
                    return self.reject_event('opened requires a concrete App name', '打开事件缺少 App 名称')
            # Shortcuts' Get Current App may return localized Unicode app names.
            if not 1 <= len(app) <= 80:
                return self.reject_event("App name must contain 1-80 characters; for an unknown close use app=unknown",
                                         'App 名称无效')
            if event == 'opened' and app.casefold() == 'unknown':
                return self.reject_event('opened requires a concrete App name', '打开事件缺少 App 名称')
            received_observation = params.get('observed_app', [None])[0]
            decoded_observation = decode_legacy_app_name(received_observation)
            try:
                if decoded_observation is not None and any(c in decoded_observation for c in '\r\n\x00'):
                    raise ValueError('observed_app must not contain control characters')
                observed_app = CurrentStateTracker.normalize_observed_app(
                    decoded_observation, event)
            except ValueError as error:
                brief = ('observed_app 只能用于 closed'
                         if str(error) == 'observed_app is only supported with closed'
                         else '观测 App 名称无效')
                return self.reject_event(str(error), brief)
            try:
                device_locked = parse_device_locked(params)
            except ValueError as error:
                return self.reject_event(str(error), '锁定状态无效，请检查 device_locked 参数')
            with self.server.write_lock:
                timestamp = utc_now()
                self.server.data_folder.mkdir(parents=True, exist_ok=True)
                filename = self.server.data_folder / f"phone_activity_{timestamp:%Y-%m-%d}.csv"
                add_header = not filename.exists() or filename.stat().st_size == 0
                with filename.open("a", newline="", encoding="utf-8-sig" if add_header else "utf-8") as f:
                    w = csv.writer(f)
                    if add_header:
                        w.writerow(FIELDS)
                    w.writerow([timestamp.isoformat(timespec="milliseconds"), "iphone_shortcuts", app, event])
                    if observed_app is not None:
                        # A separate row records the explicitly supplied
                        # observation without relabeling the original close.
                        w.writerow([timestamp.isoformat(timespec="milliseconds"), "iphone_shortcuts",
                                    observed_app, 'foreground_observed'])
                    if device_locked is not None:
                        w.writerow([timestamp.isoformat(timespec="milliseconds"), "iphone_shortcuts",
                                    'unknown', 'device_locked' if device_locked else 'device_unlocked'])
                    f.flush()
                    os.fsync(f.fileno())
                # A successful query cannot claim an event that failed to save.
                state_options = {'observed_app': observed_app}
                if device_locked is not None:
                    state_options['device_locked'] = device_locked
                self.server.state.record_event(app, event, timestamp, **state_options)
            if self.server.debug:
                changed_names = {}
                if raw_app != received_app:
                    changed_names['app'] = {'received': received_app, 'normalized': app}
                if decoded_observation != received_observation:
                    changed_names['observed_app'] = {'received': received_observation, 'normalized': observed_app}
                if changed_names:
                    print('[name decoded] ' + json.dumps(changed_names, ensure_ascii=False), flush=True)
                print(f"[{timestamp:%H:%M:%S} UTC] [received HTTP] app={app!r} event={event}"
                      f" observed_app={observed_app!r} device_locked={device_locked!r}"
                      " | raw input; not a timeout", flush=True)
            self.server.log_state_if_changed()
            self.reply(200, f"Recorded {app}: {event}")
        except (OSError, ValueError) as exc:
            if self.server.debug:
                print("Error writing event:", type(exc).__name__, flush=True)
            else:
                print('[错误] 事件保存失败，请检查数据目录', flush=True)
            self.reply(500, "Could not save event")

    def record_observation(self, params):
        """Save a separate foreground report using a freshly fetched guard.

        Fetch /state immediately before native App/lock sampling. Reusing an
        old sample with a new guard defeats the received-event protection.
        """
        try:
            for name in ('app', 'device_locked', 'observation_guard'):
                if name not in params or len(params[name]) != 1:
                    raise ValueError(name + ' must be provided exactly once')
            raw_app = decode_legacy_app_name(params['app'][0])
            device_locked = parse_device_locked(params)
            observation_guard = params['observation_guard'][0]
            app = CurrentStateTracker.validate_observation(
                raw_app, utc_now(), device_locked=device_locked,
                observation_guard=observation_guard)
        except ValueError as error:
            return self.reject_event(str(error), 'Invalid foreground observation')
        with self.server.write_lock:
            timestamp = utc_now()

            def persist(source):
                self.server.data_folder.mkdir(parents=True, exist_ok=True)
                filename = self.server.data_folder / f"phone_activity_{timestamp:%Y-%m-%d}.csv"
                add_header = not filename.exists() or filename.stat().st_size == 0
                with filename.open("a", newline="", encoding="utf-8-sig" if add_header else "utf-8") as stream:
                    writer = csv.writer(stream)
                    if add_header:
                        writer.writerow(FIELDS)
                    stamp = timestamp.isoformat(timespec='milliseconds')
                    writer.writerow([stamp, source, app, 'foreground_observed'])
                    writer.writerow([stamp, source, 'unknown', 'device_unlocked'])
                    stream.flush()
                    os.fsync(stream.fileno())

            result = self.server.state.record_observation(
                app, timestamp, device_locked=device_locked,
                observation_guard=observation_guard, persist=persist)
        if self.server.debug:
            print(f"[{timestamp:%H:%M:%S} UTC] [received observation] app={app!r}"
                  f" device_locked=False applied={result['applied']}", flush=True)
        self.server.log_state_if_changed()
        return self.reply(200, json.dumps(result, allow_nan=False), 'application/json; charset=utf-8')

    def log_message(self, format, *args):
        # Never log request URLs; they contain the access key.
        return


class PhoneEventServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_class=Handler, *, access_key, state=None, data_folder=None,
                 debug=False):
        if not isinstance(access_key, str) or not access_key:
            raise ValueError('A nonempty phone access key is required')
        self.access_key = access_key
        self.debug = debug
        self.state = state if state is not None else CurrentStateTracker()
        self.data_folder = Path(data_folder) if data_folder is not None else DATA_FOLDER
        self.write_lock = WRITE_LOCK
        self._state_log_lock = Lock()
        self._last_logged_state = None
        super().__init__(server_address, handler_class)

    def log_state_if_changed(self):
        """Print only usage changes by default; retain diagnostics on request."""
        with self._state_log_lock:
            state = self.state.snapshot()
            detailed = self.debug
            if detailed:
                summary = {name: state[name] for name in (
                    'status', 'current_app', 'pending', 'inference_reason', 'state_updated_at',
                    'state_label', 'is_using_app', 'status_scope')}
                summary['expiry_enabled'] = state['ttl_seconds'] is not None
                fingerprint = summary
            else:
                fingerprint = (state['status'], state['current_app'])
            if fingerprint != self._last_logged_state:
                line = ('[state] ' + json.dumps(summary, ensure_ascii=False, sort_keys=True)
                        if detailed else f'{utc_now():%H:%M:%S} | {state["state_label"]}')
                print(line, flush=True)
                self._last_logged_state = fingerprint

    def service_actions(self):
        # serve_forever calls this periodically, even without a /state request.
        # No sleeps or per-request timers are needed to settle the buffer.
        self.state.advance()
        self.log_state_if_changed()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--debug', action='store_true', help='Show detailed event and state diagnostics')
    parser.add_argument('--event-buffer-seconds', type=float, default=0,
                        help='Optional reconciliation window, 0 <= value <= 60 (default: 0, immediate)')
    parser.add_argument('--state-ttl-seconds', type=float, default=0,
                        help='Compatibility option: 0 disables expiry; only 0 is accepted (default: 0)')
    args = parser.parse_args()
    if not math.isfinite(args.state_ttl_seconds) or args.state_ttl_seconds != 0:
        parser.error('App state has no expiry; --state-ttl-seconds only accepts 0')
    if not math.isfinite(args.event_buffer_seconds) or not 0 <= args.event_buffer_seconds <= CurrentStateTracker.MAX_BUFFER_SECONDS:
        parser.error('--event-buffer-seconds must be finite and between 0 and 60')
    state = CurrentStateTracker(ttl_seconds=args.state_ttl_seconds, buffer_seconds=args.event_buffer_seconds)
    try:
        server = PhoneEventServer((HOST, PORT), access_key=load_access_key(), state=state, debug=args.debug)
    except OSError as error:
        raise SystemExit(f'Could not start phone receiver on port {PORT}: {type(error).__name__}') from error
    if args.debug:
        print("FocusBuddy multi-app iPhone event receiver")
        print(f"Listening on port {PORT}. Access key file (keep private): {KEY_FILE}")
        print(f"Data folder: {DATA_FOLDER}")
        print(f'Authenticated state endpoint: /state (buffer {state.buffer_seconds:g}s, no automatic expiry).')
        print('App status: ACTIVE = named App; INACTIVE = no App in the event-based state.')
        if state.buffer_seconds == 0:
            print('Opened and closed update immediately in received order; no waiting period.')
        else:
            print('Opened updates immediately. Close-only settles to INACTIVE after the explicit buffer.')
            print('During the buffer or ambiguous input, keep the previous display; new opened wins.')
        print('A closed request may also include observed_app from Shortcuts Get Current App.')
        print('[received HTTP] logs raw input; [state] logs the inferred state separately.')
        print('Optional native device_locked=true overrides App activity; screen power is not measured.')
        print("Run 'ipconfig' in a separate terminal to get your PC's Wi-Fi IPv4 address.")
        print("iPhone test: http://YOUR_PC_IP:8765/health")
        print("Use only on a trusted private Wi-Fi; press Ctrl+C to stop.\n")
    else:
        print('FocusBuddy 手机采集已启动（UTC；Ctrl+C 停止）', flush=True)
    server.log_state_if_changed()
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
