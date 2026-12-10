"""Read and test the actual bilingual board with audio and arm motion disabled."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from getpass import getpass
import json
from pathlib import Path
import re
import sys
from tempfile import gettempdir
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_fusion.loopy_robot import LoopyClient, RobotError


def _wait(client, predicate, *, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            state = client.state()
        except RobotError:
            time.sleep(.4)
            continue
        if predicate(state):
            return state
        time.sleep(.15)
    raise RuntimeError('board state did not reach the expected value')


def _rejected(client, *, revision, age):
    try:
        client.event('evidence', value='related', task_revision=revision, context='silent_smoke', sample_age_ms=age)
    except RobotError as error:
        return error.status == 409
    return False


def _private_token():
    root = Path(gettempdir()) / 'focusbuddy_loopy_guard_compile_check_v1' / 'Loopy_ESP32_v12_3'
    path = root / 'WiFiSettings.h'
    match = re.search(r'(?m)^const char CONTROL_TOKEN\[\]\s*=\s*("(?:[^"\\\r\n]|\\.)*")\s*;',
                      path.read_text(encoding='utf-8-sig'))
    if not match:
        raise ValueError('The active temporary build does not expose its token declaration')
    return json.loads(match[1])


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--address', required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--active-private-build', action='store_true')
    parser.add_argument('--wait-seconds', type=int, default=480)
    args = parser.parse_args(argv)
    token = _private_token() if args.active_private_build else getpass('Loopy control token: ')
    client = LoopyClient(args.address, token)
    receipt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'test_kind': 'device_silent_injected_inputs',
               'physical_audio_requested': False, 'motion_authorized': False, 'results': {}}

    def save():
        args.receipt.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')

    def check(name, result):
        receipt['results'][name] = result
        save()

    save()
    timer_id = None
    original = None
    test_control_taken = False
    try:
        original = _wait(client, lambda row: row.get('auto_motion_guarded') and
                         set(row.get('voice_languages', ())) == {'en-GB', 'zh-CN'}, timeout=args.wait_seconds)
        check('bilingual_defaults_and_guard', {'english_default': original.get('voice_language') == 'en-GB',
              'wake_mode_default': original.get('voice_mode') == 'wake',
              'language_banks': original['voice_languages'], 'guard_available': original['auto_motion_guarded'],
              'speaker_gain_after_flash': original.get('audio', {}).get('speaker_gain'),
              'mic_ready': original.get('audio', {}).get('mic_ready'), 'eyes_ready': original.get('eyes_ready'),
              'servo_calibration_preserved': original.get('arm', {}).get('calibrated')})
        if original.get('run_mode') != 'daily' or original.get('alarm_active') or original.get('speaking'):
            raise RuntimeError('existing board activity was preserved')
        test_control_taken = True
        client.form('/api/audio/mute', muted=1)
        client.form('/api/bridge', asr=0, wake=0, chat=0, motion=0)
        quiet = _wait(client, lambda row: not row.get('audio', {}).get('enabled') and
                      row.get('pc_connected') and not row.get('servo_waving'), timeout=3)
        check('quiet_bridge', quiet.get('pc_connected') is True)

        client.event('voice_language', value='zh-CN')
        chinese = _wait(client, lambda row: row.get('voice_language') == 'zh-CN', timeout=3)
        client.event('voice_language', value='en-GB')
        english = _wait(client, lambda row: row.get('voice_language') == 'en-GB', timeout=3)
        check('language_switch', {'chinese': chinese.get('voice_pack'), 'english': english.get('voice_pack')})

        client.event('presence', value='absent')
        asleep = _wait(client, lambda row: row.get('presence') == 'absent' and row.get('display_face') == 'asleep', timeout=5)
        client.event('presence', value='present')
        home = _wait(client, lambda row: row.get('presence') == 'present' and row.get('display_face') == 'waking', timeout=5)
        check('presence_transitions', {'away_face': asleep.get('display_face'), 'return_face': home.get('display_face')})

        client.event('focus_start', task='Develop the FocusBuddy prototype')
        focus = _wait(client, lambda row: row.get('run_mode') == 'focus' and bool(row.get('task')), timeout=3)
        rev = focus['task_revision']
        check('stale_evidence_rejected', _rejected(client, revision=rev, age=15000))
        check('wrong_task_revision_rejected', _rejected(client, revision=rev + 1, age=10))
        for evidence, face in (('pending', 'suspicious'), ('related', 'daily'), ('unrelated', 'angry')):
            client.event('evidence', value=evidence, task_revision=rev, context='silent_smoke', sample_age_ms=10)
            state = _wait(client, lambda row: row.get('evidence') == evidence and row.get('evidence_fresh') and
                          row.get('display_face') == face, timeout=8)
            check('evidence_' + evidence, {'accepted': True, 'face': state.get('display_face'),
                  'motion_idle': not state.get('servo_waving')})
        client.event('focus_end')
        _wait(client, lambda row: row.get('run_mode') == 'daily', timeout=3)

        # Refresh the explicit no-motion permission before testing the timer.
        client.form('/api/bridge', asr=0, wake=0, chat=0, motion=0)
        client.form('/api/clock', utc=int(time.time()))
        timer = client.form('/api/timer', seconds=2, kind='wake', label='FocusBuddy silent integration', request_id=uuid4().hex)
        timer_id = timer['id']
        alarm = _wait(client, lambda row: row.get('alarm_active') and row.get('alarm_label') == 'FocusBuddy silent integration' and
                      row.get('display_face') == 'alarm', timeout=8)
        check('timer_fired', {'timer_id': timer_id, 'face': alarm.get('display_face'), 'motion_idle': not alarm.get('servo_waving')})
        client.form('/api/timer/cancel', id=timer_id, request_id=uuid4().hex)
        timer_id = None
        _wait(client, lambda row: not row.get('alarm_active'), timeout=3)
        check('timer_cancelled', True)
        receipt['outcome'] = 'completed'
    except (ValueError, RobotError, RuntimeError, OSError) as exc:
        receipt.update(outcome='incomplete', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if test_control_taken:
            try:
                if timer_id is not None:
                    client.form('/api/timer/cancel', id=timer_id, request_id=uuid4().hex)
                if client.state().get('run_mode') == 'focus' and original['run_mode'] == 'daily':
                    client.event('focus_end')
                client.event('presence', value='unknown')
                client.event('voice_language', value='en-GB')
                client.form('/api/bridge', asr=0, wake=0, chat=0, motion=0)
                client.form('/api/audio/mute', muted=int(not original.get('audio', {}).get('enabled', True)))
                receipt['restored'] = True
            except RobotError:
                receipt['restored'] = False
        receipt['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save()


if __name__ == '__main__':
    main()
