"""Record selected read-only Loopy state and firmware events during a demo."""

from __future__ import annotations

from argparse import ArgumentParser
from datetime import datetime, timezone
from getpass import GetPassWarning, getpass
import json
import math
from pathlib import Path
import sys
from time import monotonic, sleep
import warnings

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_fusion.loopy_robot import LoopyClient, RobotError


SAMPLE_INTERVAL = 0.2
PRESENCE = frozenset({'unknown', 'present', 'absent'})
EVIDENCE = frozenset({'unknown', 'pending', 'uncertain', 'unverified', 'related', 'unrelated'})
DISPLAY_FACES = frozenset({
    'daily', 'drowsy', 'asleep', 'waking', 'listening', 'thinking', 'suspicious',
    'angry', 'happy', 'alarm', 'sad', 'grumpy',
})
ARM_PHASES = frozenset({'disabled', 'hold', 'jog', 'lift', 'swing_down', 'swing_up', 'return_home'})
EVENT_TYPES = frozenset({
    'focus_demo', 'task_changed', 'mode_changed', 'presence', 'evidence', 'wake_event',
    'input_opened', 'input_closed', 'input_timeout', 'robot_speech_started',
    'robot_speech_finished', 'robot_speech_cancelled', 'speech_error', 'arm_manual',
    'arm_started', 'arm_stopped', 'arm_stopped_by_touch', 'arm_not_started',
    'reminder_gesture', 'auto_motion_guarded', 'timer_fired', 'alarm_stopped',
})
WARNING_LABELS = {
    '喂，你在干嘛呀': 'gentle_warning_1',
    '好好工作啦': 'gentle_warning_2',
    '不可以分心哦': 'gentle_warning_3',
    '快去工作': 'firm_warning_1',
    '分心是不可以的': 'firm_warning_2',
    '喂，回到任务啦': 'firm_warning_3',
    'Go to work!': 'Go to work!',
}


def _enum(value, allowed):
    return value if isinstance(value, str) and value in allowed else None


def _flag(value):
    return value if type(value) is bool else None


def _counter(value):
    return value if type(value) is int and value >= 0 else None


def _state_values(state):
    arm = state.get('arm') if isinstance(state.get('arm'), dict) else {}
    return {
        'run_mode': _enum(state.get('run_mode'), {'daily', 'focus'}),
        'presence': _enum(state.get('presence'), PRESENCE),
        'display_face': _enum(state.get('display_face'), DISPLAY_FACES),
        'evidence': _enum(state.get('evidence'), EVIDENCE),
        'evidence_fresh': _flag(state.get('evidence_fresh')),
        'presence_fresh': _flag(state.get('presence_fresh')),
        'focus_demo': _flag(state.get('focus_demo')),
        'warning_level': _counter(state.get('warning_level')),
        'servo_waving': _flag(state.get('servo_waving')),
        'arm_phase': _enum(arm.get('phase'), ARM_PHASES),
        'completed_swings': _counter(arm.get('completed_swings')),
        'task_revision': _counter(state.get('task_revision')),
        'stream_id': _counter(state.get('stream_id')),
        'event_seq': _counter(state.get('event_seq')),
    }


def _event_values(event):
    kind = _enum(event.get('type'), EVENT_TYPES)
    if kind is None:
        return None
    values = {
        'event': kind,
        'seq': _counter(event.get('seq')),
        'board_at_ms': _counter(event.get('at_ms')),
        'task_revision': _counter(event.get('task_revision')),
    }
    if kind == 'robot_speech_started':
        text = event.get('text')
        values['warning_phrase'] = WARNING_LABELS.get(text) if isinstance(text, str) else None
    return values


def _record(client, output, duration):
    started = monotonic()

    def emit(kind, **values):
        item = {
            'type': kind,
            'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'elapsed_s': round(monotonic() - started, 3),
            **values,
        }
        output.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
        output.flush()

    def journal(cursor, stream_id):
        result = client.events(cursor)
        if result.get('stream_id') != stream_id:
            emit('journal_gap', reason='board_restarted_during_poll')
            return cursor
        latest = _counter(result.get('latest'))
        if latest is None or not isinstance(result.get('events'), list):
            emit('journal_gap', reason='invalid_journal_response')
            return cursor
        if result.get('gap') or latest < cursor:
            emit('journal_gap', reason='firmware_event_history_gap', after=cursor, latest=latest)
        for event in result['events']:
            values = _event_values(event) if isinstance(event, dict) else None
            if values is not None:
                emit('board_event', stream_id=stream_id, **values)
        return latest

    emit('recording_started', sample_interval_s=SAMPLE_INTERVAL)
    print('Loopy device telemetry started.', flush=True)
    stream_id = cursor = None
    index = 0
    end_reason = 'duration_reached'
    try:
        while index * SAMPLE_INTERVAL < duration:
            sample_at = started + index * SAMPLE_INTERVAL
            sleep(max(0, sample_at - monotonic()))
            if monotonic() - started >= duration:
                break
            operation = 'state'
            try:
                state = _state_values(client.state())
                emit('state', **state)
                if state['stream_id'] is not None and state['event_seq'] is not None:
                    if stream_id != state['stream_id']:
                        if stream_id is not None:
                            emit('journal_gap', reason='board_restarted', previous_stream_id=stream_id,
                                 stream_id=state['stream_id'])
                        stream_id, cursor = state['stream_id'], state['event_seq']
                    elif state['event_seq'] < cursor:
                        emit('journal_gap', reason='event_sequence_reset', after=cursor, latest=state['event_seq'])
                        cursor = state['event_seq']
                    elif state['event_seq'] > cursor:
                        operation = 'events'
                        cursor = journal(cursor, stream_id)
            except RobotError as error:
                emit('sample_error', operation=operation, error=str(error), http_status=error.status)
                if error.status in (401, 403):
                    end_reason = 'authentication_failed'
                    return 1
            index += 1
            elapsed = monotonic() - started
            next_open_slot = math.ceil(elapsed / SAMPLE_INTERVAL)
            if next_open_slot > index and index * SAMPLE_INTERVAL < duration:
                missed = min(next_open_slot, math.ceil(duration / SAMPLE_INTERVAL)) - index
                emit('sample_gap', reason='poll_overrun', missed_intervals=missed)
                index = next_open_slot
    except KeyboardInterrupt:
        end_reason = 'interrupted'
    finally:
        emit('recording_ended', reason=end_reason)
    return 0


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True, help='The ESP32 private LAN address')
    parser.add_argument('--output', required=True, type=Path, help='New JSONL file in an existing local directory')
    parser.add_argument('--duration-seconds', required=True, type=float, help='Duration to sample at 5 Hz')
    args = parser.parse_args(argv)
    if not math.isfinite(args.duration_seconds) or args.duration_seconds <= 0:
        parser.error('--duration-seconds must be finite and greater than zero')
    if not args.output.parent.is_dir():
        parser.error('The output directory must already exist')
    if args.output.exists():
        parser.error('The output file already exists')
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', GetPassWarning)
            token = getpass('Loopy control token: ')
        if not token:
            parser.error('The Loopy control token is required')
        client = LoopyClient(args.address, token, timeout=0.75)
        with args.output.open('x', encoding='utf-8', newline='\n') as output:
            return _record(client, output, args.duration_seconds)
    except (EOFError, GetPassWarning):
        parser.error('An interactive terminal with hidden input is required')
    except (OSError, ValueError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
