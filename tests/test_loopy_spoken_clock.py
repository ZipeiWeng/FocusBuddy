"""Local text-only English alarm normalization tests."""
from datetime import datetime, UTC
import unittest

from data_fusion.loopy_spoken_clock import normalize_clock
from data_fusion.loopy_voice import parse_timer


class EnglishClockTests(unittest.TestCase):
    def test_time(self):
        for phrase, expected in (
            ("five oh five pm", "5:05 pm"), ("five o one p m", "5:01 pm"),
            ("nine zero five a.m.", "9:05 am"), ("5 o'clock pm", "5:00 pm"),
            ("6 o clock in the evening", "6:00 pm"), ("4:56pm", "4:56 pm"),
            ("4 56 p m", "4:56 pm"), ("four fifty-six p. m.", "4:56 pm"),
            ("quarter to six pm", "5:45 pm"), ("half past seven am", "7:30 am"),
            ("tomorrow evening at six", "tomorrow 6:00 pm"),
            ("tomorrow morning at 8:30 am", "tomorrow 8:30 am"),
            ("Sunday at 6 pm", "Sunday at 6:00 pm"),
            ("6 in the evening on Sunday", "6:00 pm on Sunday"),
            ("5:30 in the morning", "5:30 am"),
            ("seventeen thirty", "17:30"), ("17 30", "17:30"),
            ("midnight", "12:00 am"), ("noon", "12:00 pm"),
            ("tomorrow at 6:05", "tomorrow at 06:05"),
            ("five tonight", "today 5:00 pm"),
            ("5:30 tomorrow morning", "tomorrow 5:30 am"),
            ("17:00 this evening", "today 5:00 pm"),
            ("quarter to seventeen", "16:45"),
            ("five oh one pm to start work", "5:01 pm to start work"),
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(normalize_clock("set an alarm for "+phrase), "set an alarm for "+expected)
        self.assertEqual(normalize_clock("wake me up seventeen thirty"), "wake me up 17:30")

    def test_no_inference_or_rewriting_of_durations(self):
        for phrase in ("five", "five thirty", "half past six", "five o'clock", "5",
                       "twenty minutes", "one hour and twenty minutes", "45 seconds", "2026-12-15",
                       "December 15", "the 24th", "21 November", "seventeen minutes"):
            text = "set an alarm for "+phrase
            with self.subTest(phrase=phrase):
                self.assertEqual(normalize_clock(text), text)

    def test_bad_clock(self):
        for phrase in ("tomorrow morning at six pm", "tomorrow evening at 5:30 am",
                       "five oh twenty pm", "6:75 am", "24:30", "seven pm and nine pm"):
            with self.subTest(phrase=phrase), self.assertRaises(ValueError):
                normalize_clock("set an alarm for "+phrase)

    def test_iso_and_lead(self):
        text = normalize_clock("remind me ten minutes before the meeting at quarter to six pm 2026-12-13")
        self.assertEqual(text, "remind me ten minutes before the meeting at 5:45 pm 2026-12-13")
        t = parse_timer(text, now=datetime(2026,12,12,12,tzinfo=UTC))
        self.assertEqual(t["due_utc"],int(datetime(2026,12,13,17,35,tzinfo=UTC).timestamp()))
