"""One local, in-memory event announcement alongside Loopy's built-in alarm."""

from dataclasses import dataclass
import re

from .loopy_reminder_text import event_message
from .loopy_robot import RobotError


_NATIVE_LABELS = {'', 'timer', 'reminder', 'alarm', 'wake up', '计时', '提醒', '闹钟', '起床'}
_SKIP_RECOVERY = _NATIVE_LABELS | {'十秒闹钟测试', 'serial timer', 'test alarm', 'test timer',
                                    'demo', 'example', '示例', '测试'}


def _valid_utc(value):
    # Same epoch bounds as ReminderPlanner.h.
    return isinstance(value, int) and 1700000000 <= value < 4102444800


@dataclass
class _Event:
    identifier: int
    label: str
    kind: str
    language: str
    due: int | None
    lead: int | None
    recovered: bool = False
    seen: bool = False
    wav: bytes | None = None
    conflicts: int = 0

    def native_covers(self, state):
        # The board speaks this specific phrase only for a ten-minute lead.
        return (self.kind == 'meeting' and self.lead == 600
                and self.label.casefold() in {'meeting', '会议', '开会'}
                and state.get('voice_language', 'en-GB')[:2] == self.language[:2])

    def message(self):
        if self.lead is not None:
            return event_message(self.label, self.lead, self.language)
        # Older firmware exposes the ring time but not the event's start.
        if self.language.startswith('zh'):
            return f'提醒你一下，{self.label}。'
        spoken = re.sub(r'\bmy\b', 'your', self.label, flags=re.I)
        return f'Just a reminder. {spoken}.'

    def current_on_board(self, state, row):
        now = state.get('utc')
        if state.get('demo') or not state.get('clock_ready', True) or not _valid_utc(now):
            return False
        expected = None if self.lead is None else self.due + self.lead
        if (row.get('target_utc') or None) != expected:
            return False
        # The board marks deadlines over 600 seconds late as missed.
        if row['status'] == 'pending':
            return now <= self.due
        return 0 <= now - self.due <= 600


class AlarmAudio:
    """The board owns scheduling, ringing and dismissal. PC audio is optional."""

    def __init__(self):
        self._events = {}
        self._stream = None
        self._known = set()
        self._fired = set()
        self._active = None
        self._render = None

    @property
    def busy(self):
        return self._render is not None and not self._render[1].done()

    def on_confirm(self, timer, identifier, language):
        """Call only after the board acknowledged a confirmed request."""
        if not identifier:
            return
        self._known.add(identifier)
        self._events.pop(identifier, None)
        label = timer.get('label', '').strip()
        if label.casefold() in _NATIVE_LABELS:
            return
        due = timer.get('due_utc')
        lead = max(0, timer.get('target_utc', due) - due) if due else 0
        # Loopy dialogue uses en-US internally for the approved English voice,
        # whereas firmware reports en-GB for the same profile.
        profile = 'zh-CN' if language.startswith('zh') else 'en-US'
        self._events[identifier] = _Event(identifier, label, timer['kind'], profile, due, lead)

    def _recover(self, state, rows):
        """Import pending board events once per boot. Never adopt a ringing row."""
        for i, row in rows.items():
            if i in self._known:
                continue
            if state.get('demo') or row.get('status') not in ('pending', 'queued'):
                self._known.add(i)
                continue
            # A countdown still announcing its start only has a provisional due time.
            if row.get('starting') or not state.get('clock_ready', True) or not _valid_utc(state.get('utc')):
                continue
            self._known.add(i)
            label, kind = row.get('label'), row.get('kind')
            due, target = row.get('due_utc'), row.get('target_utc')
            if (i <= 0 or kind not in ('meeting', 'generic', 'wake')
                    or not isinstance(label, str) or label.strip().casefold() in _SKIP_RECOVERY
                    or not _valid_utc(due)):
                continue
            lead = None
            if target not in (None, 0):
                if not _valid_utc(target) or target < due:
                    continue
                lead = target - due
            language = 'zh-CN' if re.search(r'[\u3400-\u9fff]', label) else 'en-US'
            self._events[i] = _Event(i, label, kind, language, due, lead, recovered=True)

    def _observe(self, state):
        stream = state.get('stream_id')
        if self._stream is not None and self._stream != stream:
            self._events.clear()
            self._known.clear()
            self._fired.clear()
            self._active = None
        self._stream = stream
        rows = {row['id']: row for row in state.get('reminders', ()) if isinstance(row.get('id'), int)}
        self._recover(state, rows)
        # The firmware keeps old fired rows and only exposes the active label.
        # Identify the *transition* so two meetings with the same name can't mix.
        fired = {i for i, row in rows.items() if row.get('status') == 'fired'}
        new = fired - self._fired
        self._fired = fired
        if not state.get('alarm_active'):
            self._active = None
        elif new:
            matching = [i for i in new if rows[i].get('label') == state.get('alarm_label')
                        and state.get('alarm_id', i) == i]
            self._active = matching[0] if len(matching) == 1 else None

        for i, event in list(self._events.items()):
            row = rows.get(i)
            if not row and not event.seen:
                # The host may still be processing the pre-confirmation snapshot.
                event.seen = True
                continue
            event.seen = True
            if (not row or row.get('label') != event.label or row.get('kind') != event.kind
                    or (event.due and row.get('due_utc') != event.due)
                    or row.get('status') not in ('pending', 'queued', 'fired')
                    or (event.recovered and not event.current_on_board(state, row))
                    or (i in fired and (i != self._active or state.get('alarm_id', i) != i
                                        or event.label != state.get('alarm_label')))
                    or (event.lead and state.get('utc', 0) >= event.due + event.lead)):
                del self._events[i]
        return rows

    def tick(self, state, client, chat, executor, log, *, can_render=True):
        rows = self._observe(state)
        if self._render:
            event, future = self._render
            if self._events.get(event.identifier) is not event:
                future.cancel()
            if future.done():
                self._render = None
                if self._events.get(event.identifier) is event:
                    try:
                        event.wav = future.result()
                    except Exception as exc:
                        del self._events[event.identifier]
                        log('alarm_audio_render_failed', id=event.identifier, error=type(exc).__name__)

        if not state.get('audio', {}).get('enabled', True):
            return
        active = self._events.get(self._active)
        if (active and self._active in self._fired and active.wav and not state.get('speaking')
                and not active.native_covers(state)):
            try:
                client.play(active.wav, revision=state['task_revision'], purpose='alarm', reply=False)
            except (RobotError, ValueError) as exc:
                # HTTP 409 means rejected (e.g. built-in speech still queued).
                # A lost acknowledgement is ambiguous, so never replay it.
                if getattr(exc, 'status', None) == 409 and active.conflicts < 3:
                    active.conflicts += 1
                    return
                log('alarm_audio_play_failed', id=active.identifier, error=type(exc).__name__)
            else:
                log('alarm_audio_played', id=active.identifier)
            del self._events[active.identifier]
            return

        if self._render or not can_render or not chat or not executor:
            return
        pending = [event for i, event in self._events.items()
                   if i in rows and event.wav is None and not event.native_covers(state)]
        if pending:
            event = min(pending, key=lambda e: (e.identifier != self._active,
                                                rows[e.identifier].get('remaining_seconds', 0)))
            text = event.message()
            try:
                self._render = event, executor.submit(chat.speak, text, event.language)
            except RuntimeError as exc:
                del self._events[event.identifier]
                log('alarm_audio_render_failed', id=event.identifier, error=type(exc).__name__)
