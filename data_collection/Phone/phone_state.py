"""Non-blocking, bounded reconciliation of received iPhone App events.

Raw event persistence belongs to the HTTP receiver. This tracker only infers
state from receive order; it cannot recover missing client times or prove that
the phone is unused. Queries and background advance() never fabricate events.
"""

from datetime import datetime, timedelta, timezone
from enum import Enum
import math
import secrets
from threading import RLock
import time
from typing import NamedTuple


class PhoneStatus(str, Enum):
    ACTIVE = 'ACTIVE'
    INACTIVE = 'INACTIVE'  # App scope; does not claim device inactivity.


class _EvidenceStatus(str, Enum):
    """Internal reconciliation outcomes, never emitted as public status."""
    ACTIVE = 'ACTIVE'
    APP_LEFT = 'APP_LEFT'
    UNKNOWN = 'UNKNOWN'


class _Event(NamedTuple):
    app: str
    event: str
    received_at: datetime
    monotonic_at: float
    sequence: int
    observed_app: str | None = None
    device_locked: bool | None = None

    @property
    def unknown_app(self):
        return self.app.casefold() == 'unknown'

    @property
    def signature(self):
        return ('unknown' if self.unknown_app else self.app, self.event, self.observed_app, self.device_locked)


class CurrentStateTracker:
    """Two public App states, event-driven updates, and bounded reconciliation."""

    MAX_TTL_SECONDS = 86400
    MAX_BUFFER_SECONDS = 60
    MAX_PENDING_EVENTS = 256
    MAX_OBSERVATION_GUARD_LENGTH = 256

    def __init__(self, ttl_seconds=None, buffer_seconds=0, clock=time.monotonic):
        ttl = None if ttl_seconds is None else self._finite_number(ttl_seconds, 'ttl_seconds')
        self.buffer_seconds = self._finite_number(buffer_seconds, 'buffer_seconds')
        if ttl not in (None, 0):
            raise ValueError('App state has no expiry; ttl_seconds must be None or 0')
        self.ttl_seconds = None
        if not 0 <= self.buffer_seconds <= self.MAX_BUFFER_SECONDS:
            raise ValueError('buffer_seconds must be between 0 and 60')
        if not callable(clock):
            raise TypeError('clock must be callable')
        self._clock = clock
        self._lock = RLock()
        self._current_app = None
        self._last_known_app = None
        self._last_app = None
        self._last_event = None
        self._last_updated = None
        self._last_event_clock = None
        self._last_signature = None
        self._last_event_duplicate = False
        self._duplicate_count = 0
        self._sequence = 0
        self._observation_nonce = secrets.token_urlsafe(24)
        self._observation_revision = 0
        self._status = _EvidenceStatus.UNKNOWN
        self._reason = 'no_events'
        self._source = None
        self._device_locked = None
        self._lock_state_updated_at = None
        self._lock_state_clock = None
        self._confidence = 'none'
        self._state_clock = None
        self._state_updated_at = None
        self._expires_at = None
        self._recent_open = None
        self._pending = []
        self._deadline = None
        self._pending_until = None
        self._overflow = False

    @staticmethod
    def _finite_number(value, field):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(field + ' must be a finite number')
        try:
            number = float(value)
        except OverflowError:
            raise ValueError(field + ' must be a finite number') from None
        if not math.isfinite(number):
            raise ValueError(field + ' must be a finite number')
        return number

    def _now(self):
        return self._finite_number(self._clock(), 'clock value')

    @staticmethod
    def validate_event(app, event, received_at_utc=None):
        if not isinstance(app, str):
            raise ValueError('app must contain 1-80 characters')
        app = app.strip()
        if not 1 <= len(app) <= 80 or any(c in app for c in '\r\n\x00'):
            raise ValueError('app must contain 1-80 characters')
        if event not in ('opened', 'closed'):
            raise ValueError('event must be opened or closed')
        if event == 'opened' and app.casefold() == 'unknown':
            raise ValueError('opened requires a concrete App name')
        if received_at_utc is not None:
            if (not isinstance(received_at_utc, datetime) or received_at_utc.tzinfo is None
                    or received_at_utc.utcoffset() is None):
                raise ValueError('received_at_utc must include a timezone')
        return app

    @staticmethod
    def normalize_observed_app(observed_app, event):
        """An optional Shortcuts observation is distinct from the trigger App."""
        if observed_app is None:
            return None
        if not isinstance(observed_app, str):
            raise ValueError('observed_app must be an App name or empty')
        observed_app = observed_app.strip()
        if not observed_app or observed_app.casefold() == 'unknown':
            return None
        if not 1 <= len(observed_app) <= 80 or any(c in observed_app for c in '\r\n\x00'):
            raise ValueError('observed_app must contain 1-80 characters')
        if event != 'closed':
            raise ValueError('observed_app is only supported with closed')
        return observed_app

    @staticmethod
    def _time_key(event):
        return event.monotonic_at, event.received_at

    @staticmethod
    def _order_key(event):
        return event.monotonic_at, event.received_at, event.sequence

    @staticmethod
    def _iso(value):
        return value.isoformat(timespec='milliseconds')

    def _observation_guard_locked(self):
        return f'{self._observation_nonce}:{self._observation_revision}'

    @classmethod
    def validate_observation(cls, app, received_at_utc, *, device_locked, observation_guard):
        """Validate a separate foreground report, without fabricating an event."""
        if (not isinstance(app, str) or any(ord(c) < 32 or ord(c) == 127 for c in app)
                or not 1 <= len(app.strip()) <= 80):
            raise ValueError('app must contain 1-80 characters without control characters')
        app = app.strip()
        if app.casefold() == 'unknown':
            app = 'unknown'
        if device_locked is not False:
            raise ValueError('device_locked must explicitly be false for an observation')
        if (not isinstance(observation_guard, str)
                or not 1 <= len(observation_guard) <= cls.MAX_OBSERVATION_GUARD_LENGTH
                or not observation_guard.strip()
                or any(ord(c) < 32 or ord(c) == 127 for c in observation_guard)):
            raise ValueError('observation_guard must be a nonempty bounded string without control characters')
        if (not isinstance(received_at_utc, datetime) or received_at_utc.tzinfo is None
                or received_at_utc.utcoffset() is None):
            raise ValueError('received_at_utc must include a timezone')
        return app

    def record_observation(self, app, received_at_utc, *, device_locked, observation_guard, persist=None):
        """Persist then apply a fresh native sample guarded against received events.

        The phone must fetch /state immediately before sampling App and lock;
        a new guard must never be attached to an older sample. This guard only
        detects intervening server arrivals, not events still on the phone.
        persist(source), when supplied, runs under the state lock for both
        accepted and stale reports. A persistence failure leaves state intact.
        """
        app = self.validate_observation(app, received_at_utc, device_locked=device_locked,
                                        observation_guard=observation_guard)
        if persist is not None and not callable(persist):
            raise TypeError('persist must be callable or None')
        received_at = received_at_utc.astimezone(timezone.utc)
        updated_at = self._iso(received_at)
        with self._lock:
            applied = observation_guard == self._observation_guard_locked()
            source = ('iphone_shortcuts_observation' if applied
                      else 'iphone_shortcuts_observation_ignored')
            now = self._now() if applied else None
            if persist is not None:
                persist(source)
            if not applied:
                return {'recorded': True, 'applied': False, 'reason': 'stale_observation_guard'}
            self._pending = []
            self._deadline = None
            self._pending_until = None
            self._overflow = False
            self._recent_open = None
            self._device_locked = False
            self._lock_state_updated_at = updated_at
            self._lock_state_clock = now
            self._current_app = None if app == 'unknown' else app
            if self._current_app is not None:
                self._last_known_app = app
            self._status = (_EvidenceStatus.ACTIVE if self._current_app is not None
                            else _EvidenceStatus.APP_LEFT)
            self._reason = 'foreground_observed'
            self._source = source
            self._confidence = 'reported'
            self._state_clock = now
            self._state_updated_at = updated_at
            self._expires_at = None
            self._last_app = app
            self._last_event = 'foreground_observed'
            self._last_updated = updated_at
            self._last_event_clock = now
            self._last_signature = None
            self._last_event_duplicate = False
            self._observation_revision += 1
            return {'recorded': True, 'applied': True, 'reason': 'foreground_observed'}

    def record_event(self, app, event, received_at_utc, *, observed_app=None, device_locked=None):
        """Apply a persisted event immediately, or use an explicit buffer."""
        app = self.validate_event(app, event, received_at_utc)
        observed_app = self.normalize_observed_app(observed_app, event)
        if device_locked is not None and not isinstance(device_locked, bool):
            raise ValueError('device_locked must be a boolean or None')
        if received_at_utc is None:
            raise ValueError('received_at_utc must include a timezone')
        received_at = received_at_utc.astimezone(timezone.utc)
        try:
            received_at + timedelta(seconds=max(self.ttl_seconds or 0, self.buffer_seconds))
        except OverflowError:
            raise ValueError('received_at_utc is outside the supported validity range') from None
        with self._lock:
            now = self._now()
            # Even duplicate raw arrivals invalidate a previously issued guard.
            self._observation_revision += 1
            if device_locked is not None:
                self._device_locked = device_locked
                self._lock_state_updated_at = self._iso(received_at)
                self._lock_state_clock = now
            if self._device_locked is True:
                # A reported lock must win immediately, including over an
                # older buffered open that would otherwise settle later.
                self._pending = []
                self._deadline = None
                self._pending_until = None
                self._overflow = False
                self._recent_open = None
            else:
                self._advance_locked(now)
            self._last_app = app
            self._last_event = event
            self._last_updated = self._iso(received_at)
            self._last_event_clock = now
            signature = ('unknown' if app.casefold() == 'unknown' else app, event, observed_app, device_locked)
            self._last_event_duplicate = signature == self._last_signature
            if self._last_event_duplicate:
                # With no client event ID, a consecutive identical payload
                # cannot safely renew evidence. Its raw CSV row is still kept.
                self._duplicate_count += 1
                return
            self._last_signature = signature
            self._sequence += 1
            # Trigger and optional observation enter one fixed window together.
            observation = _Event(app, event, received_at, now, self._sequence, observed_app, device_locked)
            if self._device_locked is True:
                self._commit(_EvidenceStatus.APP_LEFT, None, observation, 'device_locked')
                return
            if self.buffer_seconds == 0:
                # Default mode has no timer or cross-request reconciliation.
                # A compound close and App observation still resolve together.
                self._resolve([observation], False, now)
                return
            if self._deadline is None:
                self._deadline = now + self.buffer_seconds
                self._pending_until = self._iso(received_at + timedelta(seconds=self.buffer_seconds))
            if len(self._pending) < self.MAX_PENDING_EVENTS:
                self._pending.append(observation)
            else:
                self._overflow = True
            if event == 'opened':
                # Publish a newly opened App immediately. Only closes wait for
                # reconciliation; polling must not flicker to a third state.
                self._last_known_app = app
                self._commit(_EvidenceStatus.ACTIVE, app, observation, 'app_opened')

    def advance(self):
        """Called by the server's periodic tick as well as reads and arrivals."""
        with self._lock:
            self._advance_locked(self._now())

    def _commit(self, status, app, evidence, reason):
        self._status = status
        self._reason = reason
        self._source = 'iphone_shortcuts'
        self._confidence = 'none' if status == _EvidenceStatus.UNKNOWN else 'inferred'
        if status != _EvidenceStatus.UNKNOWN:
            # Ambiguous evidence keeps the previously displayed usage state.
            # In particular, never revive a closed App from last_known_app.
            self._current_app = app
            self._state_clock = evidence.monotonic_at
            self._state_updated_at = self._iso(evidence.received_at)
        self._expires_at = None
        # A close that lost to a newer open is not a deduplication anchor for
        # all future closes. A later real unknown close can start a new batch.
        self._last_signature = evidence.signature

    def _advance_locked(self, now):
        if self._deadline is None or now < self._deadline:
            return
        events, overflow = self._pending, self._overflow
        self._pending = []
        self._deadline = None
        self._pending_until = None
        self._overflow = False
        self._resolve(events, overflow, now)

    def _resolve(self, events, overflow, now):
        if not events:
            return
        latest = max(events, key=self._order_key)
        if overflow:
            self._recent_open = None
            self._commit(_EvidenceStatus.UNKNOWN, None, latest, 'event_buffer_overflow')
            return
        opens = [event for event in events if event.event == 'opened']
        closes = [event for event in events if event.event == 'closed']
        candidate = None
        reason = 'app_opened'
        if opens:
            newest_time = max(self._time_key(event) for event in opens)
            tied = [event for event in opens if self._time_key(event) == newest_time]
            if len({event.app for event in tied}) > 1:
                self._recent_open = None
                self._commit(_EvidenceStatus.UNKNOWN, None, latest, 'ambiguous_latest_open')
                return
            candidate = max(tied, key=self._order_key)
            reason = 'opened_preferred_in_buffer' if closes else 'latest_opened'
        elif self.buffer_seconds > 0 and self._recent_open is not None:
            # A switching pair can straddle two fixed windows. Compare receive
            # times, not the later time at which this batch happens to settle.
            recent = self._recent_open
            unknown = [event for event in closes if event.unknown_app]
            newest_close = max(unknown, key=self._order_key) if unknown else None
            related = newest_close is not None and 0 <= newest_close.monotonic_at - recent.monotonic_at <= self.buffer_seconds
            if related and (self.ttl_seconds is None or now - recent.monotonic_at < self.ttl_seconds):
                candidate = recent
                reason = 'recent_opened_protected_from_unknown_close'
        if candidate is not None:
            contradictory = any(not event.unknown_app and event.app == candidate.app
                                and event.observed_app != candidate.app
                                and self._order_key(event) > self._order_key(candidate)
                                for event in closes)
            if contradictory:
                self._last_known_app = candidate.app
                self._recent_open = None
                self._commit(_EvidenceStatus.APP_LEFT, None, latest, 'named_app_closed_after_open')
                return
            self._recent_open = candidate
            self._last_known_app = candidate.app
            self._commit(_EvidenceStatus.ACTIVE, candidate.app, candidate, reason)
            return
        # Only the latest close(s) can supply a foreground observation. An
        # earlier snapshot cannot hide a later close that has no observation.
        # Opens above retain priority, including protected cross-window opens.
        newest_time = max(self._time_key(event) for event in closes)
        latest_closes = [event for event in closes if self._time_key(event) == newest_time]
        observed = {event.observed_app for event in latest_closes}
        if observed != {None}:
            self._recent_open = None
            if None in observed or len(observed) != 1:
                self._commit(_EvidenceStatus.UNKNOWN, None, latest, 'ambiguous_foreground_observation')
                return
            evidence = max(latest_closes, key=self._order_key)
            self._last_known_app = evidence.observed_app
            self._commit(_EvidenceStatus.ACTIVE, evidence.observed_app, evidence,
                         'shortcuts_foreground_observed_on_close')
            return
        unknown_closes = [event for event in closes if event.unknown_app]
        matching = [event for event in closes if event.app == self._current_app]
        if not unknown_closes and not matching and self._current_app is not None:
            # A known old App closing does not become new evidence for App B.
            self._reason = 'unrelated_named_close_ignored'
            return
        self._recent_open = None
        evidence = max(unknown_closes or matching or closes, key=self._order_key)
        self._commit(_EvidenceStatus.APP_LEFT, None, evidence,
                     'unknown_closed_without_new_open' if unknown_closes else 'named_app_closed')

    def snapshot(self):
        """Return ACTIVE or INACTIVE at App scope, with evidence metadata."""
        with self._lock:
            now = self._now()
            self._advance_locked(now)
            pending = self._deadline is not None
            event_age = None if self._last_event_clock is None else max(0, now - self._last_event_clock)
            state_age = None if self._state_clock is None else max(0, now - self._state_clock)
            lock_age = None if self._lock_state_clock is None else max(0, now - self._lock_state_clock)
            using_app = self._current_app is not None
            status = PhoneStatus.ACTIVE if using_app else PhoneStatus.INACTIVE
            if pending:
                reason = 'buffering_events'
            else:
                reason = self._reason
            return {
                'current_app': self._current_app,
                'observation_guard': self._observation_guard_locked(),
                'status': status.value,
                'app_state': status.value,
                'is_using_app': using_app,
                'state_label': f'正在使用：{self._current_app}' if using_app else '当前没有使用 App',
                'status_scope': 'app',
                'confidence': self._confidence,
                'inference_reason': reason,
                'reason': reason,
                'source': self._source or ('iphone_shortcuts' if self._last_updated is not None else None),
                'last_known_app': self._last_known_app,
                'screen_state': 'UNKNOWN',
                'device_locked': self._device_locked,
                'lock_state_updated_at': self._lock_state_updated_at,
                'lock_state_source': ('iphone_shortcuts_device_details'
                                      if self._lock_state_updated_at is not None else None),
                'lock_state_age_seconds': None if lock_age is None else round(lock_age, 3),
                'last_app': self._last_app,
                'last_event': self._last_event,
                'last_updated': self._last_updated,
                'state_updated_at': self._state_updated_at,
                'expires_at': self._expires_at,
                'is_stale': False,
                'pending': pending,
                'pending_until': self._pending_until,
                'buffer_seconds': self.buffer_seconds,
                'buffer_remaining_seconds': max(0, self._deadline - now) if pending else 0,
                'age_seconds': None if event_age is None else round(event_age, 3),
                'state_age_seconds': None if state_age is None else round(state_age, 3),
                'ttl_seconds': self.ttl_seconds,
                'state_source': ('iphone_shortcuts_observations'
                                 if self._source == 'iphone_shortcuts_observation'
                                 else 'iphone_shortcuts_events'),
                'is_inferred': True,
                'last_event_duplicate': self._last_event_duplicate,
                'duplicate_events_ignored_for_state': self._duplicate_count,
            }


PhoneActivityState = CurrentStateTracker
