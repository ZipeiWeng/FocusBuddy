"""Simulated snapshots only. No robot, local TTS process or network."""

from concurrent.futures import Future
import unittest
from unittest.mock import Mock

from data_fusion.loopy_alarm_audio import AlarmAudio
from data_fusion.loopy_robot import RobotError


class AlarmAudioTests(unittest.TestCase):
    def setUp(self):
        self.audio = AlarmAudio()
        self.client, self.chat, self.pool, self.log = Mock(), Mock(), Mock(), Mock()
        self.future = Future()
        self.pool.submit.return_value = self.future
        self.state = dict(stream_id=11, task_revision=1, alarm_active=False, alarm_label='',
                          reminders=[], run_mode='daily', speaking=False, voice_language='en-GB')

    def confirm(self, label='team meeting', language='en-GB', *, identifier=1,
                kind='meeting', lead=600, due=1800000000):
        timer = dict(label=label, kind=kind)
        if due:
            timer.update(due_utc=due, target_utc=due + lead)
        else:
            timer['seconds'] = 20
        self.audio.on_confirm(timer, identifier, language)
        row = dict(id=identifier, label=label, kind=kind, status='pending', due_utc=due)
        self.state['reminders'].append(row)
        return row

    def tick(self, **kwargs):
        self.audio.tick(self.state, self.client, self.chat, self.pool, self.log, **kwargs)

    def fire(self, row):
        row['status'] = 'fired'
        self.state.update(alarm_active=True, alarm_label=row['label'])

    def restored(self, **changes):
        self.state.update(utc=1800000000, clock_ready=True)
        row = dict(id=41, label='交报告', kind='generic', status='pending',
                   starting=False, due_utc=1800000120, remaining_seconds=120)
        row.update(changes)
        self.state['reminders'].append(row)
        return row

    def test_reconnect_old_firmware_announces_only_event_during_its_alarm(self):
        row = self.restored()
        self.tick()
        self.pool.submit.assert_called_once_with(self.chat.speak, '提醒你一下，交报告。', 'zh-CN')
        self.future.set_result(b'restored')
        self.tick()
        self.client.play.assert_not_called()
        self.state['utc'] = row['due_utc']
        self.fire(row)
        self.tick()
        self.tick()
        self.client.play.assert_called_once_with(b'restored', revision=1, purpose='alarm', reply=False)
        self.assertNotIn(row['label'], str(self.log.call_args_list))

    def test_reconnect_queued_with_target_and_different_active_meeting(self):
        old = self.restored(id=3, status='fired', label='team meeting', due_utc=1799999700)
        row = self.restored(status='queued', label='team meeting', kind='meeting',
                            due_utc=1800000000, target_utc=1800000600, remaining_seconds=0)
        self.fire(old)
        self.tick()
        self.pool.submit.assert_called_once_with(self.chat.speak, 'Your team meeting is in 10 minutes.', 'en-US')
        self.future.set_result(b'queued')
        self.tick()
        self.client.play.assert_not_called()
        self.fire(row)
        self.tick()
        self.tick()
        self.client.play.assert_called_once()

    def test_recovery_ignores_terminal_rows_samples_and_invalid_or_old_times(self):
        for changes in (
            dict(status='fired'), dict(status='missed'), dict(status='cancelled'),
            dict(status='suspended_no_clock'), dict(label='Timer'), dict(label='起床'),
            dict(label='十秒闹钟测试'), dict(label='Serial timer'), dict(due_utc=0),
            dict(status='queued', due_utc=1799999399), dict(due_utc=1799999999),
            dict(target_utc=1799999900), dict(status='queued', due_utc=1799999960, target_utc=1799999999)
        ):
            with self.subTest(changes=changes):
                self.setUp()
                row = self.restored(**changes)
                self.state.update(alarm_active=True, alarm_label=row['label'])
                self.tick()
                self.tick()
                self.pool.submit.assert_not_called()
                self.client.play.assert_not_called()

    def test_recovery_requires_valid_clock_and_final_deadline(self):
        row = self.restored(starting=True)
        self.tick()
        row.update(starting=False, due_utc=1800000123)
        self.state['clock_ready'] = False
        self.tick()
        self.pool.submit.assert_not_called()
        self.state['clock_ready'] = True
        self.tick()
        self.pool.submit.assert_called_once()

    def test_reconnected_board_cannot_reuse_audio_from_old_boot_even_for_same_id(self):
        row = self.restored()
        self.tick()
        self.future.set_result(b'old')
        self.state['stream_id'] += 1
        row.update(label='call Mum')
        self.pool.submit.return_value = Future()
        self.tick()
        self.assertIn('call Mum', self.pool.submit.call_args.args[1])
        self.pool.submit.return_value.set_result(b'new')
        self.state['utc'] = row['due_utc']
        self.fire(row)
        self.tick()
        self.client.play.assert_called_once_with(b'new', revision=1, purpose='alarm', reply=False)

    def test_recovery_never_plays_early_or_after_clock_loss(self):
        for now in (1800000000, 0, None, 1800000721):
            with self.subTest(now=now):
                self.setUp()
                row = self.restored()
                self.tick()
                self.future.set_result(b'wav')
                self.state['utc'] = now
                self.fire(row)
                self.tick()
                self.client.play.assert_not_called()

    def test_recovery_rejects_cancel_and_ambiguous_or_changed_alarm(self):
        for action in ('cancel', 'ambiguous', 'wrong_id', 'wrong_label', 'new_target', 'missed', 'demo'):
            with self.subTest(action=action):
                self.setUp()
                row = self.restored(target_utc=1800000180)
                self.tick()
                self.future.set_result(b'wav')
                self.fire(row)
                self.state['utc'] = row['due_utc']
                if action == 'cancel':
                    self.state['reminders'].clear()
                elif action == 'ambiguous':
                    self.state['reminders'].append(dict(row, id=42))
                elif action == 'wrong_id':
                    self.state['alarm_id'] = 42
                elif action == 'wrong_label':
                    self.state['alarm_label'] = 'something else'
                elif action == 'new_target':
                    row['target_utc'] += 30
                elif action == 'missed':
                    self.state['utc'] = row['target_utc']
                else:
                    self.state['demo'] = True
                self.tick()
                self.tick()
                self.client.play.assert_not_called()

    def test_recovered_render_failure_never_retries_same_row(self):
        row = self.restored(label='submit my report')
        self.tick()
        self.assertIn('submit your report', self.pool.submit.call_args.args[1])
        self.future.set_exception(RuntimeError(row['label']))
        self.tick()
        self.tick()
        self.pool.submit.assert_called_once()
        self.assertNotIn(row['label'], str(self.log.call_args_list))

    def test_waits_for_free_synth_and_board_then_plays_only_once(self):
        row = self.confirm()
        self.tick(can_render=False)
        self.pool.submit.assert_not_called()
        self.tick()
        self.assertTrue(self.audio.busy)
        self.assertIn('team meeting', self.pool.submit.call_args.args[1])
        self.assertIn('10', self.pool.submit.call_args.args[1])
        self.assertEqual(self.pool.submit.call_args.args[2], 'en-US')
        self.future.set_result(b'wav')
        self.tick()
        self.assertFalse(self.audio.busy)
        self.fire(row)
        self.state.update(speaking=True, task_revision=7, run_mode='focus')
        self.tick()
        self.client.play.assert_not_called()
        self.state['speaking'] = False
        self.tick(can_render=False)
        self.tick()
        self.client.play.assert_called_once_with(b'wav', revision=7, purpose='alarm', reply=False)
        self.assertNotIn(row['label'], str(self.log.call_args_list))

    def test_native_defaults_and_native_meeting_not_duplicated(self):
        for index, label in enumerate(('Timer', 'Reminder', 'Wake up', '计时', '提醒', '起床', 'Meeting'), 1):
            self.confirm(label, identifier=index)
        self.tick()
        self.pool.submit.assert_not_called()

    def test_native_language_must_match(self):
        self.confirm('会议', 'zh-CN')
        self.state['voice_language'] = 'zh-CN'
        self.tick()
        self.pool.submit.assert_not_called()
        self.state['voice_language'] = 'en-GB'
        self.tick()
        self.assertIn('会议', self.pool.submit.call_args.args[1])
        self.assertEqual(self.pool.submit.call_args.args[2], 'zh-CN')

    def test_relative_timer_due_changes_after_board_acknowledgment(self):
        row = self.confirm('喝水', 'zh-CN', kind='generic', due=None)
        self.state['reminders'].clear()
        self.tick()
        self.state['reminders'].append(row)
        self.tick()
        self.future.set_result(b'relative')
        row['due_utc'] = 1800000120
        self.fire(row)
        self.tick()
        self.client.play.assert_called_once()

    def test_cancellation_restart_missed_and_mismatches_discard_rendering(self):
        for change in ('cancel', 'restart', 'missed', 'wrong_label', 'different_due', 'stale_lead'):
            with self.subTest(change=change):
                self.setUp()
                row = self.confirm()
                self.tick()
                self.future.set_result(b'wav')
                self.fire(row)
                if change == 'cancel':
                    self.state['reminders'].clear()
                elif change == 'restart':
                    self.state['stream_id'] += 1
                elif change == 'missed':
                    row['status'] = 'missed'
                elif change == 'wrong_label':
                    self.state['alarm_label'] = 'another event'
                elif change == 'different_due':
                    row['due_utc'] += 60
                else:
                    self.state['utc'] = row['due_utc'] + 600
                self.tick()
                self.client.play.assert_not_called()

    def test_same_label_late_render_cannot_be_delivered_to_next_alarm(self):
        first = self.confirm()
        second = self.confirm(identifier=2, lead=300, due=1800000240)
        self.tick()
        self.future.set_running_or_notify_cancel()
        self.fire(first)
        self.tick()
        self.fire(second)
        self.tick()
        self.future.set_result(b'first')
        self.pool.submit.return_value = Future()
        self.tick()
        self.client.play.assert_not_called()
        self.pool.submit.return_value.set_result(b'second')
        self.tick()
        self.client.play.assert_called_once_with(b'second', revision=1, purpose='alarm', reply=False)

    def test_no_retry_after_ambiguous_transport_failure(self):
        row = self.confirm()
        self.tick()
        self.future.set_result(b'audio')
        self.fire(row)
        self.client.play.side_effect = [RobotError('busy', status=409), RobotError('timeout')]
        for _ in range(5):
            self.tick()
        self.assertEqual(self.client.play.call_count, 2)

    def test_dismissed_while_muted_is_not_played_later(self):
        row = self.confirm()
        self.tick()
        self.future.set_result(b'audio')
        self.fire(row)
        self.state['audio'] = {'enabled': False}
        self.tick()
        self.state.update(alarm_active=False, audio={'enabled': True})
        self.tick()
        self.state['alarm_active'] = True
        self.tick()
        self.client.play.assert_not_called()

    def test_render_failure_keeps_native_alarm_and_private_text(self):
        row = self.confirm()
        self.tick()
        self.future.set_exception(RuntimeError(row['label']))
        self.fire(row)
        self.tick()
        self.tick()
        self.pool.submit.assert_called_once()
        self.client.play.assert_not_called()
        self.assertNotIn(row['label'], str(self.log.call_args_list))
