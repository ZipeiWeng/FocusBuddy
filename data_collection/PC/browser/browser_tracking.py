"""Opt-in lease for native Firefox sidebar interaction metadata."""

import re
import time
from threading import Lock, RLock

from sidebar_context import SidebarInteractionMonitor
from browser_storage import utc_timestamp

SERVICE_DOMAINS = {'chatgpt': 'chatgpt.com', 'claude': 'claude.ai',
                   'gemini': 'gemini.google.com', 'copilot': 'copilot.microsoft.com',
                   'mistral': 'chat.mistral.ai'}


class FirefoxInteractionTracking:
    def __init__(self, on_event, monitor_factory=SidebarInteractionMonitor, clock=time.monotonic,
                 lease_seconds=90):
        self._on_event = on_event
        self._clock = clock
        self._lease_seconds = lease_seconds
        self._state_lock = RLock()
        self._lifecycle_lock = Lock()
        self._expires_at = 0
        self._blocked = []
        self._client_version = ''
        self._closed = False
        self._last_surface = 'unknown'
        self._last_interaction_at = None
        self._monitor = monitor_factory(self._receive)
        self._monitor.on_context = self._receive_context

    def status(self):
        with self._state_lock:
            return {'enabled': not self._closed and self._expires_at > self._clock(),
                    'monitor_running': bool(self._monitor.running)}

    def update(self, enabled, extra_blocked='', client_version=''):
        if not isinstance(enabled, bool) or not isinstance(extra_blocked, str):
            raise ValueError('Invalid tracking settings')
        if not isinstance(client_version, str) or len(extra_blocked) > 4000:
            raise ValueError('Invalid tracking settings')
        with self._lifecycle_lock:
            with self._state_lock:
                if self._closed:
                    return self.status()
                self._expires_at = self._clock() + self._lease_seconds if enabled else 0
                if not enabled:
                    self._clear_surface()
                self._blocked = [host for host in re.split(r'[\s,;]+', extra_blocked.lower()) if host]
                self._client_version = client_version[:24]
            if enabled:
                if not self._monitor.running:
                    self._monitor.start()
            else:
                self._monitor.stop()
            return self.status()

    def _receive(self, event):
        # Keep the gate through the write: after a pause response, callbacks
        # cannot append an event that had been queued before the pause.
        with self._state_lock:
            if self._expires_at <= self._clock():
                return
            self._remember_surface('sidebar', event.get('interaction_at_utc'))
            domain = SERVICE_DOMAINS.get(event.get('service'))
            if not domain or any(domain == host or domain.endswith('.' + host) for host in self._blocked):
                return
            self._on_event(event, self._client_version)

    def _clear_surface(self):
        self._last_surface = 'unknown'
        self._last_interaction_at = None

    def _remember_surface(self, surface, timestamp):
        try:
            observed_at = utc_timestamp(timestamp)
        except (ValueError, TypeError):
            return
        if self._last_interaction_at is None or observed_at >= self._last_interaction_at:
            self._last_surface = surface
            self._last_interaction_at = observed_at

    def _receive_context(self, event):
        # This control signal contains no website/title/body and creates no CSV.
        with self._state_lock:
            if self._closed or self._expires_at <= self._clock():
                return
            if event.get('surface') in ('main_tab', 'browser_ui', 'not_firefox'):
                self._remember_surface(event['surface'], event.get('interaction_at_utc'))

    def append_page_event(self, row, append):
        """Apply real-input precedence atomically with a passive CSV append."""
        with self._state_lock:
            if row.get('browser') == 'firefox':
                kind = row.get('event_type')
                if kind in ('activated', 'manual', 'page_interaction'):
                    self._remember_surface('main_tab', row.get('event_at_utc') or row.get('received_at_utc'))
                elif (not self._closed and self._expires_at > self._clock()
                      and self._monitor.running):
                    passive = {'heartbeat', 'updated', 'window_focused', 'page_focused',
                               'page_unfocused', 'focus_unverified', 'sidebar_activity'}
                    if kind in passive:
                        outside_main = self._last_surface in ('sidebar', 'browser_ui', 'not_firefox')
                        if (outside_main and kind != 'sidebar_activity'
                                or self._last_surface in ('main_tab', 'browser_ui', 'not_firefox')
                                and kind == 'sidebar_activity'):
                            return None, False, 'interaction_priority'
            path, saved = append(row)
            return path, saved, None

    def sweep(self):
        with self._lifecycle_lock:
            with self._state_lock:
                expired = self._expires_at > 0 and self._expires_at <= self._clock()
                if expired:
                    self._expires_at = 0
                    self._clear_surface()
            if expired:
                self._monitor.stop()

    def close(self):
        with self._lifecycle_lock:
            with self._state_lock:
                self._closed = True
                self._expires_at = 0
                self._clear_surface()
            self._monitor.stop()
