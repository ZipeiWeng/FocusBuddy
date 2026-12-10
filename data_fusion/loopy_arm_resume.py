"""One-shot permission to continue a stationary home output after a warm reboot."""

import math


def _idle(state, arm):
    return (
        state.get('servo_ready') is True and state.get('storage_ok') is True
        and state.get('run_mode') in ('daily', 'focus')
        and state.get('warning_level') == 0 and state.get('evidence') != 'unrelated'
        and state.get('alarm_active') is False and state.get('servo_waving') is False
        and not any(state.get(k) for k in ('demo', 'emergency_stop', 'awaiting_task'))
        and not any(state.get(k, {}).get('active') for k in ('noise_calibration', 'mic_test', 'reaction_test'))
        and not any(t.get('pressed') for t in state.get('touch', ()))
        and arm.get('calibrated') is True and arm.get('last_error') == ''
        and arm.get('moving') is False and arm.get('waving') is False
        and not arm.get('emergency_stop')
    )


class ArmResumeGate:
    """Keep only in-memory evidence from this authorised bridge session.

    A stream is a firmware boot, not a connection or an event cursor. The
    caller must bind the request to the observed stream_id. The firmware
    independently verifies the retained home output and consumes it once.
    """

    def __init__(self):
        self._seen = set()
        self._stream = self._last_home = self._pending_from = self._last_poll = None
        self._stable = False
        self._calibration = None

    def observe(self, state, *, cleared, present, now):
        """Return True once at most, before any request, including failed ones."""
        stream = state.get('stream_id')
        arm = state.get('arm') or {}
        if (type(stream) is not int or not 0 < stream < 2**32
                or type(now) not in (int, float) or not math.isfinite(now)
                or (self._last_poll is not None and now < self._last_poll)):
            self._last_home = self._pending_from = None
            self._stable = False
            return False
        self._last_poll = now

        if stream != self._stream:
            self._pending_from = None
            if (stream not in self._seen and self._stable
                    and 0 < now - self._last_home <= 20):
                self._pending_from = self._last_home
            self._seen.add(stream)
            self._stream = stream
            self._stable = False
            self._last_home = None

        calibration = (arm.get('min_us'), arm.get('max_us'), arm.get('reverse'))
        low, high, reverse = calibration
        ready = (cleared is True and _idle(state, arm) and type(reverse) is bool
                 and type(low) is int and type(high) is int and 0 < low < high)
        occupied = (present is True and state.get('pc_connected') is True
                    and state.get('presence') == 'present' and state.get('presence_fresh') is True)
        if (ready and occupied and arm.get('phase') == 'hold'
                and arm.get('enabled') is True and arm.get('positioned') is True
                and arm.get('angle_deg') == 0 and arm.get('pulse_us') == (high if reverse else low)):
            self._pending_from = None
            self._stable = (self._last_home is not None and 0 < now - self._last_home <= 2
                            and self._calibration == calibration)
            self._last_home = now
            self._calibration = calibration
            return False

        self._last_home = None
        self._stable = False
        if self._pending_from is None:
            return False
        if (not ready or now - self._pending_from > 20
                or calibration != self._calibration or state.get('presence') == 'absent'
                or arm.get('resume_home_available') is not True or arm.get('phase') != 'disabled'
                or arm.get('enabled') is not False or arm.get('positioned') is not False
                or arm.get('pulse_us') != 0 or state.get('touch_feedback', {}).get('down_seq')):
            self._pending_from = None
            return False

        # The first response can precede the first presence heartbeat.
        if not occupied or any(state.get(k) for k in (
                'speaking', 'processing', 'voice_pending', 'input_open', 'reply_preparing')):
            return False
        self._pending_from = None
        return True
