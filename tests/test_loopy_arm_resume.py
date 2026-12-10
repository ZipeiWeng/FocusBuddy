import unittest
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data_fusion.loopy_arm_resume import ArmResumeGate
from data_fusion.loopy_robot import RobotError
from scripts.run_loopy import _resume_held_arm


class BridgeResumeTests(unittest.TestCase):
    def setUp(self):
        self.gate = ArmResumeGate()
        self.client = Mock()
        self.log = Mock()
        self.image = SimpleNamespace(values={'status': 'ok', 'present': True},
                                     observed_at=datetime.now(UTC)-timedelta(seconds=1))
        self.work = SimpleNamespace(camera=[self.image], presence=lambda _: 'present')

    def observe(self, state):
        _resume_held_arm(self.client, self.gate, state, self.work, True, self.log)

    def test_bound_to_new_stream_no_retry_after_uncertain_delivery(self):
        self.client.form.side_effect = RobotError('timeout')
        with patch('scripts.run_loopy.time.monotonic', side_effect=[2,3,8,9]):
            self.observe(sample(9, held=True))
            self.observe(sample(9, held=True))
            self.observe(sample(10))
            self.observe(sample(10))
        self.client.form.assert_called_once()
        self.assertEqual(self.client.form.call_args.args, ('/api/arm',))
        self.assertEqual(self.client.form.call_args.kwargs['action'], 'resume_hold')
        self.assertEqual(self.client.form.call_args.kwargs['stream_id'], 10)
        self.log.assert_called_once_with('arm_hold_unconfirmed')

    def test_fresh_camera_required_even_if_workstation_reports_present(self):
        with patch('scripts.run_loopy.time.monotonic', side_effect=[2,3,8,9]):
            self.observe(sample(9, held=True))
            self.observe(sample(9, held=True))
            self.image.observed_at -= timedelta(seconds=5)
            self.observe(sample(10))
            self.image.observed_at = datetime.now(UTC)
            self.image.values['present'] = False
            self.observe(sample(10))
        self.client.form.assert_not_called()


def sample(stream, *, held=False, arm=None, **fields):
    state = dict(stream_id=stream, run_mode='daily', servo_ready=True, storage_ok=True,
                 pc_connected=True, presence='present', presence_fresh=True,
                 warning_level=0, alarm_active=False, servo_waving=False,
                 arm=dict(calibrated=True, min_us=1000, max_us=2000, reverse=False,
                          enabled=held, positioned=held, moving=False, waving=False,
                          angle_deg=0 if held else 90, pulse_us=1000 if held else 0,
                          phase='hold' if held else 'disabled', last_error='',
                          resume_home_available=not held))
    state.update(fields)
    state['arm'].update(arm or {})
    return state


class ArmResumeTests(unittest.TestCase):
    def poll(self, state, now, *, cleared=True, present=True):
        return self.gate.observe(state, cleared=cleared, present=present, now=now)

    def prime(self, stream=1, start=1, **kwargs):
        self.gate = ArmResumeGate()
        for now in (start, start + .5):
            self.assertFalse(self.poll(sample(stream, held=True, **kwargs), now))

    def test_one_shot_after_real_reboot_and_fresh_camera_heartbeat(self):
        self.prime()
        self.assertFalse(self.poll(sample(2, pc_connected=False, presence='unknown',
                                          presence_fresh=False), 8, present=False))
        self.assertFalse(self.poll(sample(2), 9, present=False))
        self.assertFalse(self.poll(sample(2, input_open=True), 10))
        self.assertTrue(self.poll(sample(2), 11))
        # An API timeout cannot turn into a retry.
        self.assertFalse(self.poll(sample(2), 12))
        self.assertFalse(self.poll(sample(3), 13))

    def test_no_prior_authority_or_same_stream(self):
        self.gate = ArmResumeGate()
        self.assertFalse(self.poll(sample(1), 0))
        self.assertFalse(self.poll(sample(1, held=True), .5))
        self.assertFalse(self.poll(sample(2), 1))
        self.prime()
        self.assertFalse(self.poll(sample(1, gap=True), 2))
        self.assertFalse(self.poll(sample(2), 3))

    def test_old_observations_must_be_continuous_and_stationary(self):
        for changed in (dict(angle_deg=5), dict(pulse_us=1010), dict(enabled=False),
                        dict(positioned=False), dict(moving=True), dict(phase='jog')):
            with self.subTest(changed=changed):
                self.prime()
                self.assertFalse(self.poll(sample(1, held=True, arm=changed), 2))
                self.assertFalse(self.poll(sample(2), 3))
        self.prime()
        self.assertFalse(self.poll(sample(1, held=True), 5))
        self.assertFalse(self.poll(sample(2), 6))

    def test_veto_during_transition_is_final(self):
        for reason in (dict(servo_ready=False), dict(warning_level=1), dict(alarm_active=True),
                       dict(emergency_stop=True), dict(touch=[dict(pressed=True)]),
                       dict(presence='absent'), dict(evidence='unrelated'), dict(demo=True),
                       dict(arm=dict(last_error='fault')), dict(arm=dict(calibrated=False)),
                       dict(arm=dict(resume_home_available=False)), dict(arm=dict(moving=True)),
                       dict(arm=dict(enabled=True)), dict(arm=dict(max_us=2100))):
            with self.subTest(reason=reason):
                self.prime()
                self.assertFalse(self.poll(sample(2, **reason), 3))
                self.assertFalse(self.poll(sample(2), 4))
        self.prime()
        self.assertFalse(self.poll(sample(2), 4, cleared=False))
        self.assertFalse(self.poll(sample(2), 5))

    def test_reboot_window_and_invalid_clock(self):
        for now in (21.51, 1, float('nan')):
            with self.subTest(now=now):
                self.prime()
                self.assertFalse(self.poll(sample(2), 2, present=False))
                self.assertFalse(self.poll(sample(2), now))
                self.assertFalse(self.poll(sample(2), 22))
        self.prime()
        self.assertTrue(self.poll(sample(2), 21.5))

    def test_new_boot_cannot_reuse_another_boot_pending_proof(self):
        self.prime()
        self.assertFalse(self.poll(sample(2), 2, present=False))
        self.assertFalse(self.poll(sample(3), 2.5))
        self.assertFalse(self.poll(sample(2), 3))
        self.assertFalse(self.poll(sample(3, held=True), 4))
        self.assertFalse(self.poll(sample(3, held=True), 5))
        self.assertFalse(self.poll(sample(1), 6))

    def test_reversed_calibration_and_later_qualified_reboot(self):
        self.prime(arm=dict(reverse=True, pulse_us=2000))
        self.assertTrue(self.poll(sample(2, arm=dict(reverse=True)), 2))
        for now in (3, 4):
            self.assertFalse(self.poll(sample(2, held=True, arm=dict(reverse=True, pulse_us=2000)), now))
        self.assertTrue(self.poll(sample(3, arm=dict(reverse=True)), 5))
