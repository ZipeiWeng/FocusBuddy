from datetime import datetime, timedelta, timezone
from io import BytesIO
import unittest
import wave

from scripts.run_loopy_wake_alarm import _clip, alarm_phase


class WakeAlarmTests(unittest.TestCase):
    def test_two_deadlines_and_keyboard_acknowledgement(self):
        requested = datetime(2026, 12, 10, 4, 17, 28, tzinfo=timezone.utc)
        wake = requested + timedelta(hours=2, minutes=30)
        escalation = requested + timedelta(hours=3)
        self.assertEqual(alarm_phase(wake - timedelta(seconds=1), wake, escalation, requested, 0), 'waiting')
        self.assertEqual(alarm_phase(wake, wake, escalation, requested, 0), 'wake_alarm')
        self.assertEqual(alarm_phase(wake + timedelta(seconds=90), wake, escalation, requested, 1), 'awaiting_acknowledgement')
        self.assertEqual(alarm_phase(escalation, wake, escalation, requested, 1), 'escalated')
        self.assertEqual(alarm_phase(escalation, wake, escalation, wake + timedelta(seconds=2), 1),
                         'acknowledged_by_keyboard_or_mouse')
        self.assertEqual(alarm_phase(escalation + timedelta(minutes=25), wake, escalation, None, 15), 'escalated')

    def test_generated_audio_is_valid_pcm_in_memory(self):
        with wave.open(BytesIO(_clip([(780, .36), (0, .12), (1040, .36)], .82)), 'rb') as result:
            self.assertEqual((result.getnchannels(), result.getsampwidth(), result.getframerate()), (1, 2, 16000))
            self.assertEqual(result.getnframes(), 13440)
