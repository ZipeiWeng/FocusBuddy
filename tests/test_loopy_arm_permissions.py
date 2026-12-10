from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
import unittest

from scripts.run_loopy import _arm_permissions


class ArmPermissionsTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime(2026, 12, 12, tzinfo=UTC)
        self.frame = SimpleNamespace(values={'status': 'ok'}, observed_at=self.now)
        self.state = dict(run_mode='focus', focus_demo=True, servo_ready=True,
                          arm=dict(enabled=True, positioned=True, calibrated=True))

    def permissions(self, **overrides):
        args = dict(cleared=True, demo=True, presence='present', basis='camera',
                    camera=[self.frame], observed=self.now)
        return _arm_permissions(self.state, **{**args, **overrides})

    def test_return_only_when_leaving_focus_or_person_steps_away(self):
        self.assertEqual(self.permissions(), (True, True))
        for presence in ('unknown', 'absent'):
            self.assertEqual(self.permissions(presence=presence), (False, True))
        for field, value in (('run_mode', 'daily'), ('awaiting_task', True), ('alarm_active', True)):
            with self.subTest(field=field):
                before = self.state.copy()
                self.state[field] = value
                for demo in (True, False):
                    self.assertEqual(self.permissions(demo=demo), (False, True))
                self.state = before

    def test_stop_cannot_be_undone_by_a_heartbeat(self):
        for field in ('enabled', 'positioned', 'calibrated'):
            self.state['arm'][field] = False
            self.assertEqual(self.permissions(), (False, False))
            self.state['arm'][field] = True
        for params in (dict(cleared=False), dict(basis='desktop_input'), dict(camera=[]),
                       dict(observed=self.now+timedelta(seconds=5))):
            self.assertEqual(self.permissions(**params), (False, False))
        self.frame.values['status'] = 'error'
        self.assertEqual(self.permissions(), (False, False))
