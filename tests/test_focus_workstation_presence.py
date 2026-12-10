from datetime import datetime, timedelta, timezone
import unittest

from data_fusion.focus_workstation_presence import (
    AT_WORKSTATION,
    UNCALIBRATED,
    UNKNOWN,
    WORKSTATION_EMPTY,
    WorkstationPresence,
)


class WorkstationPresenceTest(unittest.TestCase):
    start = datetime(2026, 12, 10, tzinfo=timezone.utc)
    seated = (.18, .22, .42, .83)
    away = (.66, .11, .87, .9)
    leaned = (.11, .29, .41, .78)

    def setUp(self):
        self.presence = WorkstationPresence()

    def frame(self, seconds, boxes, active=False, *, frame_id=None, **kwargs):
        return self.presence.observe(frame_id or str(seconds), self.start + timedelta(seconds=seconds),
                                     boxes, work_active=active, **kwargs)

    def calibrate(self):
        self.assertEqual(self.frame(1, [self.seated], True), UNCALIBRATED)
        self.assertEqual(self.frame(2, [self.seated], True), UNCALIBRATED)
        self.assertEqual(self.frame(3, [self.leaned], True), AT_WORKSTATION)

    def test_unrelated_person_is_not_the_seat(self):
        self.calibrate()
        self.assertEqual(self.frame(4, [self.seated, self.away]), AT_WORKSTATION)
        self.assertEqual(self.frame(5, [self.away]), UNKNOWN)
        self.assertEqual(self.frame(6, [self.away]), UNKNOWN)
        self.assertEqual(self.frame(7, [self.away]), WORKSTATION_EMPTY)
        self.assertEqual(self.frame(8, [self.leaned, self.away]), AT_WORKSTATION)

    def test_calibration_needs_actual_work_and_one_person(self):
        for seconds in range(1, 5):
            self.assertEqual(self.frame(seconds, [self.seated]), UNCALIBRATED)
        for seconds in range(5, 8):
            self.assertEqual(self.frame(seconds, [self.seated, self.away], True), UNCALIBRATED)
        self.assertEqual(self.frame(8, [self.seated], True), UNCALIBRATED)
        self.assertEqual(self.frame(9, [self.away], True), UNCALIBRATED)
        self.assertEqual(self.frame(10, [], True), UNCALIBRATED)

    def test_transient_loss_and_lean_do_not_establish_vacancy(self):
        self.calibrate()
        self.assertEqual(self.frame(4, []), UNKNOWN)
        self.assertEqual(self.frame(5, [self.leaned]), AT_WORKSTATION)
        self.assertEqual(self.frame(6, []), UNKNOWN)
        self.assertEqual(self.frame(7, []), UNKNOWN)
        self.assertEqual(self.frame(8, []), WORKSTATION_EMPTY)

    def test_inference_failure_is_not_zero_people(self):
        self.calibrate()
        self.frame(4, [])
        self.frame(5, [])
        self.assertEqual(self.frame(6, None), UNKNOWN)
        self.assertEqual(self.frame(7, []), UNKNOWN)
        self.assertEqual(self.frame(8, [(float('nan'), 0, .7, .9)]), UNKNOWN)
        self.assertEqual(self.frame(9, [], camera_status='ERROR'), UNKNOWN)

    def test_partial_person_at_the_anchor_is_unknown(self):
        self.calibrate()
        for seconds in range(4, 9):
            self.assertEqual(self.frame(seconds, [(.29, .55, .32, .64), self.away]), UNKNOWN)

    def test_motion_and_reconnection_revoke_calibration(self):
        self.calibrate()
        self.assertEqual(self.frame(4, [self.seated], True, camera_moved=True), UNKNOWN)
        self.assertEqual(self.frame(5, []), UNCALIBRATED)
        self.frame(6, [self.away], True)
        self.frame(7, [self.away], True)
        self.assertEqual(self.frame(8, [self.away], True), AT_WORKSTATION)
        self.assertEqual(self.frame(9, [], camera_status='reconnected'), UNKNOWN)
        self.assertEqual(self.frame(10, []), UNCALIBRATED)

    def test_frozen_or_out_of_order_frames_cannot_count(self):
        self.calibrate()
        self.assertEqual(self.frame(4, [], frame_id='same'), UNKNOWN)
        self.assertEqual(self.frame(5, [], frame_id='same'), UNKNOWN)
        self.assertEqual(self.frame(6, [], frame_id='other'), UNKNOWN)
        self.assertEqual(self.frame(5.5, [], frame_id='late'), UNKNOWN)
        self.assertEqual(self.frame(7, []), WORKSTATION_EMPTY)
        self.assertEqual(self.presence.status(self.start + timedelta(seconds=12)), UNKNOWN)

    def test_distinct_frames_must_also_span_time(self):
        self.calibrate()
        self.assertEqual(self.frame(4, []), UNKNOWN)
        self.assertEqual(self.frame(4.1, []), UNKNOWN)
        self.assertEqual(self.frame(4.2, []), UNKNOWN)
        self.assertEqual(self.frame(5, []), WORKSTATION_EMPTY)

    def test_long_gap_breaks_the_empty_streak(self):
        self.calibrate()
        self.frame(4, [])
        self.frame(5, [])
        self.assertEqual(self.frame(10, []), UNKNOWN)
        self.assertEqual(self.frame(11, []), UNKNOWN)
        self.assertEqual(self.frame(12, []), WORKSTATION_EMPTY)


if __name__ == '__main__':
    unittest.main()
