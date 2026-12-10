"""Windows wake-up alarm that runs independently of FocusBuddy sensors."""

from argparse import ArgumentParser
from array import array
from contextlib import ExitStack
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from io import BytesIO
import json
import math
from pathlib import Path
import time
import wave
import winsound

if __package__:
    from .loopy_alarm_volume import alarm_volume, default_output_state
else:
    from loopy_alarm_volume import alarm_volume, default_output_state


SYSTEM_REQUIRED = 0x00000001
CONTINUOUS = 0x80000000


class LastInputInfo(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def _utc_now():
    return datetime.now(timezone.utc)


def _last_input_utc():
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GetTickCount.restype = wintypes.DWORD
    info = LastInputInfo(ctypes.sizeof(LastInputInfo), 0)
    if not user32.GetLastInputInfo(ctypes.byref(info)):
        return None
    tick = kernel32.GetTickCount()
    elapsed = (tick - info.dwTime) & 0xFFFFFFFF
    from datetime import timedelta

    return _utc_now() - timedelta(milliseconds=elapsed)


def _clip(notes, amplitude):
    rate = 16000
    values = array("h")
    for hz, duration in notes:
        count = int(duration * rate)
        ramp = int(.02 * rate)
        for index in range(count):
            envelope = min(1.0, index / ramp, (count - index - 1) / ramp)
            values.append(round(32767 * amplitude * envelope * math.sin(index * math.tau * hz / rate)))
    buffer = BytesIO()
    with wave.open(buffer, "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(values.tobytes())
    return buffer.getvalue()


def _play(data):
    try:
        winsound.PlaySound(data, winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        return True
    except RuntimeError:
        try:
            winsound.Beep(880, 450)
            return True
        except RuntimeError:
            return False


def alarm_phase(now, wake, escalate, last_input, played_count):
    if now < wake:
        return "waiting"
    if last_input is not None and last_input >= wake:
        return "acknowledged_by_keyboard_or_mouse"
    if now >= escalate:
        return "escalated"
    if not played_count or (now - wake).total_seconds() < 90:
        return "wake_alarm"
    return "awaiting_acknowledgement"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--wake-utc", required=True)
    parser.add_argument("--escalate-utc", required=True)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    wake = datetime.fromisoformat(args.wake_utc)
    escalate = datetime.fromisoformat(args.escalate_utc)
    if not (_utc_now() < wake < escalate):
        parser.error("choose two upcoming timestamps with UTC offsets")
    directory = args.directory
    ordinary = _clip([(660, .24), (0, .13), (880, .24), (0, .13), (1040, .30)], .50)
    urgent = _clip([(780, .36), (0, .12), (1040, .36), (0, .12), (880, .39)], .82)
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState.argtypes = [wintypes.DWORD]
    kernel32.SetThreadExecutionState.restype = wintypes.DWORD
    stayed_awake = bool(kernel32.SetThreadExecutionState(CONTINUOUS | SYSTEM_REQUIRED))
    state = {
        "phase": "waiting", "wake_utc": wake.isoformat(), "escalate_utc": escalate.isoformat(),
        "sleep_prevention_active": stayed_awake, "input_sensor_ready": _last_input_utc() is not None,
        "default_output_detected": default_output_state() is not None,
        "minimum_output_volume": {"wake": .60, "escalated": .80},
    }

    def save(**changes):
        state.update(changes)
        tmp = directory / "status.pending"
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        tmp.replace(directory / "status.json")

    save()
    count = 0
    output_level = ExitStack()
    alarm_stage = None

    def prepare_volume(stage, minimum):
        nonlocal alarm_stage
        if alarm_stage != stage:
            output_level.close()
            raised = output_level.enter_context(alarm_volume(minimum))
            alarm_stage = stage
            save(volume_control_available=raised)

    try:
        while not (directory / "stop").exists():
            now = _utc_now()
            phase = alarm_phase(now, wake, escalate, _last_input_utc() if now >= wake else None, count)
            if phase == "waiting":
                time.sleep(min(1, (wake - now).total_seconds()))
                continue
            if phase == "acknowledged_by_keyboard_or_mouse":
                save(phase=phase, ended_utc=now.isoformat())
                return
            if phase == "escalated":
                prepare_volume("escalated", .80)
                count += 1
                saving = _play(urgent)
                save(phase="escalated", played_count=count, last_output_accepted=saving)
                time.sleep(1.8)
            elif phase == "wake_alarm":
                prepare_volume("wake", .60)
                count += 1
                saving = _play(ordinary)
                save(phase="wake_alarm", played_count=count, last_output_accepted=saving)
                time.sleep(3)
            else:
                if state["phase"] != "awaiting_acknowledgement":
                    output_level.close()
                    alarm_stage = None
                    save(phase="awaiting_acknowledgement")
                time.sleep(1)
        save(phase="stopped", ended_utc=_utc_now().isoformat())
    finally:
        output_level.close()
        kernel32.SetThreadExecutionState(CONTINUOUS)


if __name__ == "__main__":
    main()
