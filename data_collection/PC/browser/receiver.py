"""FocusBuddy Cross-Browser receiver, local-only.

Place in FocusBuddy/data_collection/PC/browser/receiver.py (or under data collection/PC/browser).
Run from anywhere: py path/to/receiver.py
Receives all installed browser extensions at http://127.0.0.1:8766/event.
Shares data/PC/activityTimeline/activity_timeline_YYYY-MM-DD.csv with the PC logger.
Rows are sorted by actual event time, using UTC daily files. Python standard library only.
"""
from hashlib import sha256
import json
import os
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import unquote, urlsplit

PC_MODULE_DIR = Path(__file__).resolve().parents[1]
if str(PC_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(PC_MODULE_DIR))
from unified_activity import (DEFAULT_DIR, FIELDS as UNIFIED_FIELDS, UnifiedActivityStore,
                              UnifiedSchemaError, make_browser_record)
from browser_storage import BROWSERS, EVENTS, FIELDS, SchemaMigrationRequired
from sidebar_context import prepare_sidebar_probe, probe_firefox_sidebar
from browser_tracking import FirefoxInteractionTracking, SERVICE_DOMAINS

HOST = '127.0.0.1'
PORT = 8766
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.getenv('FOCUSBUDDY_ACTIVITY_DATA_DIR', str(DEFAULT_DIR)))
STORE = UnifiedActivityStore(DATA_DIR)
SIDEBAR_SERVICES = {
    'chatgpt.com': 'ChatGPT',
    'claude.ai': 'Claude',
    'gemini.google.com': 'Gemini',
    'copilot.microsoft.com': 'Copilot',
    'chat.mistral.ai': 'Mistral',
}
AI_METADATA_HOSTS = frozenset({'chatgpt.com', 'chat.openai.com', 'claude.ai',
                               'gemini.google.com', 'copilot.microsoft.com', 'chat.mistral.ai'})
WEBPAGE_FIELDS = ('domain', 'path', 'url', 'page_title', 'page_h1',
                  'meta_description', 'visible_text_excerpt')
# Mirror the extensions' built-in exclusions before using any optional text.
NO_TEXT_HOSTS = AI_METADATA_HOSTS | {
    'mail.google.com', 'gmail.com', 'outlook.live.com', 'outlook.office.com',
    'outlook.office365.com', 'login.microsoftonline.com', 'accounts.google.com',
    'web.whatsapp.com', 'web.telegram.org', 'discord.com', 'paypal.com', 'icloud.com',
    'wise.com', 'revolut.com', 'monzo.com', 'login.live.com', 'account.microsoft.com',
    'myaccount.google.com', 'drive.google.com', 'docs.google.com', 'auth.openai.com',
    'auth0.openai.com', 'accounts.openai.com',
}
PRIVATE_PAGE = re.compile(
    r'bank|payment|checkout|sign-?in|password|wallet|billing|oauth|authenticate|'
    r'(?:^|[./_-])(?:auth|log-?in|sign-?up|accounts?|register|registration|inbox|mail|webmail)(?:[./_;-]|$)', re.I)
PRIVATE_REVIEW_HOSTS = {
    'slack.com', 'teams.microsoft.com', 'teams.live.com', 'zoom.us', 'meet.google.com',
    'calendar.google.com', 'photos.google.com', 'notion.so', 'dropbox.com', 'sharepoint.com',
    'onedrive.live.com', 'messenger.com', 'web.wechat.com', 'web.whatsapp.com',
}
PRIVATE_REVIEW_PATH = re.compile(
    r'(?:^|[./_;-])(?:private|personal|messages?|chats?|dm|profile|settings|admin|dashboard|'
    r'orders?|medical|patient|payroll|invoice|session|token|sso|reset|intranet|vpn)(?:[./_;-]|$)', re.I)
PUBLIC_HOST = re.compile(r'(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+(?:[a-z]{2,63}|xn--[a-z0-9-]{2,59})')


def _validated_page(record, payload):
    """Validate the extension's foreground observation independently of its text permission."""
    if (payload.get('incognito')
            or record['activity_surface'] != 'main_tab'
            or record['event_type'] not in ('activated', 'updated', 'window_focused', 'manual',
                                             'page_focused', 'page_interaction', 'heartbeat')):
        return None
    host = record['domain'].rstrip('.')
    url = payload.get('url')
    if (not isinstance(url, str) or '.' not in host or host.endswith(('.local', '.internal', '.localhost'))
            or host.rsplit('.', 1)[-1].isdigit()
            or any(host == site or host.endswith('.' + site) for site in NO_TEXT_HOSTS)):
        return None
    try:
        page = urlsplit(url)
        path = unquote(page.path, errors='strict')
        port = page.port
    except ValueError:
        return None
    if (page.scheme not in ('http', 'https') or (page.hostname or '').rstrip('.') != host
            or page.username is not None or page.query or page.fragment
            or payload.get('path', page.path[:250]) != page.path[:250]
            or PRIVATE_PAGE.search(host + path)):
        return None
    return host, path or '/', port


def _page_context(record, payload):
    """Keep local text separate from the optional, more restrictive review fields."""
    page = _validated_page(record, payload)
    if page is None:
        return '', None, ''
    host, path, port = page
    route = None
    if (PUBLIC_HOST.fullmatch(host)
            and not host.endswith(('.lan', '.home', '.corp', '.private', '.localdomain', '.arpa', '.onion'))
            and not any(host == site or host.endswith('.' + site) for site in PRIVATE_REVIEW_HOSTS)
            and port in (None, 80, 443)
            and not PRIVATE_REVIEW_PATH.search(host + path)
            and not re.search(r'[%?#\\\x00-\x1f\x7f]', path)):
        # Only a local join key. Never pass a URL or path to the reviewer.
        route = sha256((host + path).encode('utf-8')).hexdigest()
    if payload.get('content_allowed') is not True or record['event_type'] == 'heartbeat':
        return '', route, ''
    parts = []
    visible = ''
    for key, limit in (('page_h1', 200), ('meta_description', 300), ('visible_text_excerpt', 600)):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            normalized = ' '.join(value.split())[:limit]
            parts.append(normalized)
            if route and key == 'visible_text_excerpt':
                visible = normalized[:300]
    return ' '.join(parts)[:1100], route, visible


def log(message):
    encoding = getattr(sys.stdout, 'encoding', None)
    if encoding:
        message = message.encode(encoding, errors='backslashreplace').decode(encoding)
    print(message, flush=True)


def utc_now():
    return datetime.now(timezone.utc)


def prepare_sidebar_support():
    if prepare_sidebar_probe():
        log('[sidebar] Windows service-name detector ready (metadata only).')
    else:
        log('[sidebar] Service-name detection unavailable; unknown focus remains explicitly marked.')


def csv_safe(value, maxlen=700):
    value = str(value if value is not None else '').replace('\r', ' ').replace('\n', ' ').strip()[:maxlen]
    # Prevent Excel/Sheets formula injection even if values start with whitespace.
    if value and value[0] in '=+-@':
        value = "'" + value
    return value


def record_sidebar_interaction(event, client_version):
    kinds = {'mouse_click': 'sidebar_click', 'mouse_wheel': 'sidebar_scroll', 'mouse_drag': 'sidebar_drag'}
    domain = SERVICE_DOMAINS.get(event.get('service'))
    event_type = kinds.get(event.get('interaction_type'))
    if not domain or not event_type:
        return
    now = utc_now()
    row = dict.fromkeys(FIELDS, '')
    raw_title = event.get('conversation_title', '')
    title = csv_safe(raw_title, 250) if isinstance(raw_title, str) else ''
    row.update(received_at_utc=now.isoformat(timespec='milliseconds'),
               event_at_utc=event['interaction_at_utc'], source='native_sidebar', browser='firefox',
               event_type=event_type, domain=domain, path='/', url=f'https://{domain}/',
               page_title=title or f'{SIDEBAR_SERVICES[domain]} (Firefox sidebar)',
               content_allowed=0, client_version=csv_safe(client_version, 24))
    try:
        _, saved = STORE.append(row)
        if saved:
            display_title = json.dumps(row['page_title'], ensure_ascii=False)
            log(f"{now.strftime('%H:%M:%S')} | firefox   | {domain:<30} | title={display_title} | text=0 | {event_type} | saved")
    except (OSError, SchemaMigrationRequired, UnifiedSchemaError) as error:
        log(f'Sidebar interaction write failed: {error}')


TRACKING = FirefoxInteractionTracking(record_sidebar_interaction)


class ReceiverServer(ThreadingHTTPServer):
    def service_actions(self):
        TRACKING.sweep()

    def server_close(self):
        TRACKING.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, payload, content_type='text/plain; charset=utf-8'):
        b = payload.encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == '/health':
            return self.respond(200, 'FocusBuddy browser receiver is running.\n')
        if self.path == '/focus-context':
            if self.headers.get('X-FocusBuddy-Source') != 'browser-extension-v1':
                return self.respond(403, 'Not allowed\n')
            context = probe_firefox_sidebar()
            context['sampled_at_utc'] = utc_now().isoformat(timespec='milliseconds')
            return self.respond(200, json.dumps(context), 'application/json')
        self.respond(404, 'Not found\n')

    def do_POST(self):
        if self.path not in ('/event', '/tracking-status', '/focus-content-reset'):
            return self.respond(404, 'Not found\n')
        # Browser webpages can't send the custom header without blocked CORS preflight.
        # This is not a strong authentication mechanism against other local programs.
        if self.headers.get('X-FocusBuddy-Source') != 'browser-extension-v1':
            return self.respond(403, 'Not allowed\n')
        if 'application/json' not in self.headers.get('Content-Type', '').lower():
            return self.respond(415, 'Expected application/json\n')
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= 16000:
                return self.respond(413, 'Invalid event size\n')
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict) or payload.get('source') not in ('browser_extension','chrome_extension'):
                return self.respond(400, 'Invalid source\n')
            if self.path == '/focus-content-reset':
                if payload != {'source': 'browser_extension'}:
                    return self.respond(400, 'Invalid reset\n')
                clear = getattr(getattr(self.server, 'focus_content', None), 'clear', None)
                if callable(clear):
                    clear(before=utc_now())
                return self.respond(200, '{"ok":true}', 'application/json')
            if self.path == '/tracking-status':
                if payload.get('source') != 'browser_extension' or payload.get('browser') != 'firefox':
                    return self.respond(400, 'Invalid tracking browser\n')
                status = TRACKING.update(payload.get('enabled'), payload.get('extra_blocked', ''),
                                         payload.get('client_version', ''))
                log(f"[tracking] Firefox enabled={status['enabled']}; interaction monitor running={status['monitor_running']}")
                return self.respond(200, json.dumps({'ok': True, **status}), 'application/json')
            if payload.get('event_type') not in EVENTS:
                return self.respond(400, 'Invalid event\n')
            browser_name = payload.get('browser') or ('chrome' if payload.get('source') == 'chrome_extension' else 'other')
            if isinstance(browser_name, str):
                browser_name = browser_name.lower()
            if browser_name not in BROWSERS:
                return self.respond(400, 'Invalid browser name\n')
            now = utc_now()
            row = {
                'received_at_utc': now.isoformat(timespec='milliseconds'),
                'event_at_utc': csv_safe(payload.get('event_at_utc'), 45),
                'source': payload['source'],
                'browser': browser_name,
                'event_type': csv_safe(payload.get('event_type'), 32),
                'domain': csv_safe(payload.get('domain'), 200),
                'path': csv_safe(payload.get('path'), 250),
                'url': csv_safe(payload.get('url'), 2048),
                'page_title': csv_safe(payload.get('page_title'), 250),
                # The tracking and storage paths receive only metadata, even in text mode.
                'content_allowed': 0, 'page_h1': '', 'meta_description': '', 'visible_text_excerpt': '',
                'client_version': csv_safe(payload.get('client_version', '2.x'), 24),
            }
            if row['event_type'] == 'page_unfocused':
                # A sidebar, toolbar or address bar can take focus. Do not keep
                # attributing that interval to the selected main webpage.
                for field in WEBPAGE_FIELDS:
                    row[field] = ''
            elif row['event_type'] in ('sidebar_activity', 'sidebar_click', 'sidebar_scroll', 'sidebar_drag'):
                if browser_name != 'firefox' or row['domain'] not in SIDEBAR_SERVICES:
                    return self.respond(400, 'Unknown sidebar service\n')
                # Allow conversation-title metadata, but keep service URLs
                # fixed and never retain input values or message/body excerpts.
                row['path'] = '/'
                row['url'] = f"https://{row['domain']}/"
                supplied_title = payload.get('page_title')
                row['page_title'] = csv_safe(supplied_title, 250) if isinstance(supplied_title, str) else ''
                if not row['page_title']:
                    row['page_title'] = f"{SIDEBAR_SERVICES[row['domain']]} (Firefox sidebar)"
            if row['domain'] in AI_METADATA_HOSTS:
                # All AI-chat observations, including ordinary Chrome tabs,
                # keep title/service metadata without conversation URLs/body.
                row['path'] = '/'
                row['url'] = f"https://{row['domain']}/"
            filepath, saved, reason = TRACKING.append_page_event(row, STORE.append)
            if reason:
                log(f"[interaction] Firefox {row['event_type']} skipped: a confirmed interaction has priority over passive focus.")
                return self.respond(200, json.dumps({'ok': True, 'saved': False, 'reason': reason}), 'application/json')
            consumer = getattr(self.server, 'focus_content', None)
            if saved and callable(consumer):
                try:
                    record = make_browser_record(row)
                    text, route, visible = _page_context(record, payload)
                    if getattr(consumer, 'supports_page_context', False) is True:
                        consumer(record, text, route=route, visible=visible)
                    else:
                        consumer(record, text)
                except Exception:
                    # Metadata is already committed. Never log a callback error containing text.
                    log('[focus] Optional page classification unavailable.')
            action = 'saved' if saved else 'duplicate skipped'
            title = json.dumps(row['page_title'] or '(untitled)', ensure_ascii=False)
            focus_note = {'page_unfocused': ' | focus=outside_main_page; sidebar/browser UI unknown',
                          'focus_unverified': ' | focus=unverified; selected tab metadata only',
                          'page_focused': ' | focus=main_page',
                          'sidebar_activity': ' | focus=sidebar; service/title metadata only'}.get(row['event_type'], '')
            log(f"{now.strftime('%H:%M:%S')} | {browser_name:<9} | {row['domain']:<30} | title={title} | text={row['content_allowed']} | {row['event_type']} | {action}{focus_note}")
            self.respond(200, json.dumps({'ok': True, 'saved': saved}), 'application/json')
        except (SchemaMigrationRequired, UnifiedSchemaError) as exc:
            log(f'CSV schema needs migration: {exc}')
            self.respond(409, 'The unified activity CSV has an unknown schema. Keep the existing file and check the Python terminal before recording.\n')
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as exc:
            self.respond(400, 'Invalid event JSON\n')
        except OSError as exc:
            log(f'Disk write error: {exc}')
            self.respond(500, 'Disk write failed\n')

    def log_message(self, fmt, *args):
        pass  # Avoid logging webpage paths or text in HTTP request logs.


if __name__ == '__main__':
    try:
        server = ReceiverServer((HOST, PORT), Handler)
    except OSError as exc:
        raise SystemExit('Port 8766 is occupied. Stop the old receiver.py first (Ctrl+C).') from exc
    log('FocusBuddy Cross-Browser receiver')
    log(f'Health: http://{HOST}:{PORT}/health')
    log(f'PC and browser events share: {DATA_DIR}')
    log('One CSV per UTC event date, sorted by event time. Tab titles only; no page bodies.')
    log('Local-only. Press Ctrl+C to stop.\n')
    Thread(target=prepare_sidebar_support, daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log('\nStopped')
    finally:
        server.server_close()
