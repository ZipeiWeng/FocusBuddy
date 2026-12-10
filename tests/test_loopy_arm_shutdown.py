from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.run_loopy import InteractionEvidence, RobotError, _shutdown_bridge


class ArmShutdownTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.work = InteractionEvidence()
        for age in (.5, .1):
            self.work.camera.append(SimpleNamespace(observed_at=self.now - timedelta(seconds=age),
                                                    values=dict(status='ok', present=True)))
        self.arm = dict(phase='swing_up', moving=True, waving=True, calibrated=True,
                        positioned=True, enabled=True, last_error='')
        self.state = dict(stream_id=17, task_revision=4, run_mode='focus', focus_demo=True, warning_level=2,
                          pc_connected=True, focus_return_home_v1=True, servo_ready=True,
                          presence_fresh=True, presence='present', servo_waving=True, arm=self.arm)
        self.board = Mock()
        self.board.state.return_value = self.state

    def shutdown(self, **changes):
        args = dict(stream_id=17, task_revision=4, demo=True, cleared=True,
                    last_motion=(True, True), work=self.work)
        with patch('scripts.run_loopy.now_utc', return_value=self.now), patch('scripts.run_loopy.time.sleep'):
            _shutdown_bridge(self.board, **{**args, **changes})
        for request in self.board.form.call_args_list:
            self.assertEqual(request.args, ('/api/bridge',))
            self.assertEqual(request.kwargs['motion'], 0)
        return [request.kwargs['park'] for request in self.board.form.call_args_list]

    def test_mid_warning_finish_return_then_revoke_only(self):
        self.board.state.side_effect = [
            self.state, dict(self.state, arm=dict(self.arm, phase='return_home')),
            dict(self.state, servo_waving=False, arm=dict(self.arm, phase='hold',
                 angle_deg=0, moving=False, waving=False))]
        self.assertEqual(self.shutdown(), [1, 0])
        self.assertEqual(self.board.state.call_count, 3)
        self.board.event.assert_called_once_with('focus_demo', value='off', task_revision=4)

    def test_no_start_or_reposition_on_stop_fault_or_missing_clearance(self):
        for arm in (dict(enabled=False), dict(positioned=False), dict(calibrated=False),
                    dict(last_error='fault'), dict(phase='jog'), dict(phase='hold'), dict(waving=False)):
            with self.subTest(arm=arm):
                self.board.reset_mock()
                self.board.state.return_value = dict(self.state, arm=dict(self.arm, **arm))
                self.assertEqual(self.shutdown(), [0])
        self.board.state.return_value = self.state
        for args in (dict(cleared=False), dict(last_motion=(False, False)), dict(last_motion=None)):
            self.board.reset_mock()
            self.assertEqual(self.shutdown(**args), [0])

    def test_missing_or_stale_camera_cannot_authorise_parking(self):
        for key, value in (('presence', 'unknown'), ('presence_fresh', False),
                           ('servo_ready', False), ('pc_connected', False),
                           ('run_mode', 'daily'), ('task_revision', 5), ('warning_level', 1)):
            self.board.reset_mock()
            self.board.state.return_value = {**self.state, key: value}
            self.assertEqual(self.shutdown(), [0])
        self.board.state.return_value = self.state
        self.now += timedelta(seconds=5)
        self.board.reset_mock()
        self.assertEqual(self.shutdown(), [0])
        self.work.camera.clear()
        self.board.reset_mock()
        self.assertEqual(self.shutdown(), [0])

    def test_early_return_may_finish_if_mode_already_changed(self):
        parking = dict(self.state, warning_level=0, run_mode='daily', focus_demo=False,
                       arm=dict(self.arm, phase='return_home'))
        self.board.state.side_effect = [parking, dict(parking, servo_waving=False)]
        self.assertEqual(self.shutdown(last_motion=(False, True)), [1, 0])
        self.board.event.assert_not_called()

    def test_new_stream_is_not_touched(self):
        self.board.state.return_value = dict(self.state, stream_id=18)
        self.assertEqual(self.shutdown(), [])
        self.board.state.side_effect = [self.state, dict(self.state, stream_id=18)]
        self.assertEqual(self.shutdown(), [1])
        self.board.event.assert_not_called()

    def test_stop_or_disconnect_during_return_does_not_retry_parking(self):
        for next_state in (dict(self.state, arm=dict(self.arm, enabled=False)), RobotError('lost')):
            self.board.reset_mock()
            self.board.state.side_effect = [self.state, next_state]
            self.assertEqual(self.shutdown(), [1, 0])
            self.assertEqual(self.board.state.call_count, 2)

    def test_timeout_withdraws_park_even_if_still_reporting_movement(self):
        with patch('scripts.run_loopy.time.monotonic', side_effect=[0, .1, 2]):
            self.assertEqual(self.shutdown(last_motion=(False, True)), [1, 0])
        self.assertEqual(self.board.state.call_count, 2)
