import unittest
from unittest.mock import patch

from data_fusion.loopy_moods import LoopyMoods
from data_fusion.loopy_presence import PresenceDebouncer


class PresenceDebouncerTest(unittest.TestCase):
    def setUp(self):
        self.gate = PresenceDebouncer()

    def test_strict_five_second_boundary_and_immediate_return(self):
        with patch("data_fusion.loopy_presence.time.monotonic", side_effect=[0., 2., 5., 5.001]):
            self.assertEqual([self.gate.observe("absent") for _ in range(4)],
                             ["unknown", "unknown", "unknown", "absent"])
        self.assertEqual(self.gate.observe("present", now=5.01), "present")
        self.assertEqual(self.gate.observe("absent", now=5.02), "unknown")

    def test_short_departures_do_not_trigger_sleep_or_return_greetings(self):
        moods = LoopyMoods()
        for now, raw in enumerate(["present"] + ["absent"] * 5 + ["present"] + ["absent"] * 5 + ["present"]):
            value = self.gate.observe(raw, now=now)
            self.assertIsNone(moods.observe(value, now=now))
            self.assertEqual(value, "present" if raw == "present" else "unknown")

    def test_missing_or_uncertain_camera_breaks_the_run(self):
        for status in ("unknown", "missing", None, "error"):
            with self.subTest(status=status):
                self.gate.reset()
                for now, raw in [(0, "absent"), (4, "absent"), (4.5, status), (5, "absent"), (9, "absent")]:
                    self.assertEqual(self.gate.observe(raw, now=now), "unknown")
                self.assertEqual(self.gate.observe("absent", now=11), "absent")
                self.assertEqual(self.gate.observe(status, now=12), "unknown")

    def test_polling_a_frozen_or_replayed_frame_cannot_confirm_or_extend_absence(self):
        for now, frame in [(0, "a"), (3, "b"), (5, "c"), (5.2, "c"), (6, "a")]:
            self.assertEqual(self.gate.observe("absent", now=now, sample_id=frame), "unknown")
        self.assertEqual(self.gate.observe("absent", now=6.1, sample_id="d"), "absent")
        self.assertEqual(self.gate.observe("absent", now=7, sample_id="d"), "absent")
        self.assertEqual(self.gate.observe("absent", now=11, sample_id="d"), "unknown")
        self.assertEqual(self.gate.observe("absent", now=12, sample_id="e"), "unknown")

    def test_gap_clock_reset_and_reconnect_do_not_preserve_elapsed_time(self):
        for now in (10., 13., 18., 19., 17., 20., float("nan"), 21., 24.):
            self.assertEqual(self.gate.observe("absent", now=now), "unknown")
        self.gate.reset()
        self.assertEqual(self.gate.observe("absent", now=27.), "unknown")

    def test_invalid_thresholds(self):
        for bad in (-1., 0, float("inf"), float("nan"), True):
            with self.assertRaises(ValueError):
                PresenceDebouncer(delay_seconds=bad)
            with self.assertRaises(ValueError):
                PresenceDebouncer(max_gap_seconds=bad)
