"""Live bridge checks with a simulated board, scripted activity and an in-memory microphone."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import json
import time

from data_fusion.focus_corrections import WarningLearning
from data_fusion.focus_decision import UNRELATED, UNKNOWN, WORK
from data_fusion.focus_evidence import Evidence
from data_fusion.loopy_bridge import InteractionEvidence
from data_fusion.loopy_chat_server import LocalChatServer
from data_fusion.loopy_focus_policy import LocalReview, WarningPolicy
from scripts.run_loopy import _bridge, _route_spoken_control, _warning_text


def current():
    return dict(task_revision=1, stream_id='s', task='Develop a study robot', run_mode='focus',
                presence='present', evidence='unrelated', evidence_fresh=True, warning_level=1)


class WarningPolicyTest(TestCase):
    def setUp(self):
        self.db = WarningLearning(':memory:')
        self.addCleanup(self.db.close)
        self.policy = WarningPolicy(self.db)
        self.work = InteractionEvidence(focus_demo=True)
        self.state = current()
        self.row = dict(activity="computer_interaction", relation=UNRELATED,
                        alert=True, evidence=[{"evidence_id": "tab"}])
        self.page("Game highlights")
        self.state['context'] = self.work.context(self.row)

    def page(self, title):
        self.work.recent['tab'] = SimpleNamespace(source='browser', values={'domain': 'example.com', 'title': title})

    def vote(self, now=1):
        return self.policy.evaluate(self.work, self.row, self.state, 'present', now)

    def speak(self, text='好好工作啦', cancel=None):
        self.policy.speech_event(dict(type='robot_speech_started', text=text, task_revision=1), self.state)
        if cancel:
            self.policy.speech_event(dict(type=cancel), self.state)
        return self.policy.speech_event(dict(type='robot_speech_finished', task_revision=1), self.state)

    def test_finishing_old_warning_cannot_open_feedback_for_a_new_episode(self):
        self.vote(1)
        self.policy.speech_event(dict(type='robot_speech_started', text='Go to work!', task_revision=1), self.state)
        self.assertIsNotNone(self.policy.speaking)
        self.policy.evaluate(self.work, dict(self.row, relation=WORK), self.state, 'present', 1.3)
        self.vote(1.8)
        self.assertIsNone(self.policy.speech_event(dict(type='robot_speech_finished'), self.state))
        self.assertIsNone(self.policy.last_reply)

    def test_pause_needs_a_live_warning_and_expires_without_training(self):
        self.vote(1)
        self.assertFalse(self.policy.start_answer(self.policy.active, self.state, 1))
        alert = self.speak()
        self.assertTrue(self.policy.start_answer(alert, self.state, 2))
        held = dict(self.state, evidence='unknown', evidence_fresh=False)
        self.assertTrue(self.policy.holding(alert, held, 3))
        self.vote(12)
        self.assertFalse(self.policy.record(alert, held, 'related', 15))
        self.assertIsNone(self.policy.answering)
        self.assertEqual(self.db.db.execute('select count(*) from warning_feedback').fetchone()[0], 0)

    def test_pause_cannot_follow_the_user_to_a_new_tab(self):
        self.vote(1)
        alert = self.speak()
        self.assertTrue(self.policy.start_answer(alert, self.state, 2))
        self.page('Different movie')
        self.vote(3)
        self.assertIsNone(self.policy.answering)
        self.assertFalse(self.policy.record(alert, dict(self.state, evidence='unknown'), 'related', 4))

    def test_two_independent_corrections_are_specific_and_temporary(self):
        for now in [1, 10]:
            self.assertEqual(self.vote(now)['relation'], UNRELATED)
            self.assertTrue(self.policy.record(self.speak(), self.state, 'related', now))
            self.assertFalse(self.vote(now + 1)['alert'])
            self.policy.evaluate(self.work, dict(self.row, relation=WORK), self.state, 'present', now + 2)
        self.assertEqual(self.vote(20)['relation'], UNKNOWN)
        self.page('Another video')
        self.assertEqual(self.vote(22)['relation'], UNRELATED)
        self.page('Game highlights')
        self.assertEqual(self.vote(90000)['relation'], UNRELATED)

    def test_new_page_or_task_cannot_inherit_an_old_answer(self):
        self.vote()
        alert = self.speak()
        self.assertFalse(self.policy.record(alert, dict(self.state, task_revision=2), 'related', 3))
        self.page("Different game")
        self.vote(4)
        self.assertFalse(self.policy.record(alert, self.state, 'related', 5))
        self.assertEqual(self.db.db.execute('select count(*) from warning_feedback').fetchone()[0], 0)

    def test_no_learning_from_other_speech_or_interruptions(self):
        self.vote()
        self.assertIsNone(self.speak('What are you doing?'))
        for cancellation in ('audio_error', 'physical_touch', 'reminder_due', 'speech_start_timeout'):
            self.assertIsNone(self.speak(cancel=cancellation))
        self.state['reaction_test'] = dict(active=True)
        self.assertIsNone(self.speak())

    def test_later_level_can_still_dismiss_without_double_counting(self):
        self.vote()
        self.assertFalse(self.policy.record(self.speak(), self.state, 'unrelated', 1))
        self.assertTrue(self.policy.record(self.speak('Go to work!'), self.state, 'related', 2))
        self.assertEqual(self.db.db.execute('select count(*) from warning_feedback').fetchone()[0], 1)

    def test_truncated_or_unheard_feedback_does_not_train(self):
        outcome = dict(capture_status='captured', transcription=dict(text='我在工作',
                       status='local_ai_transcribed', speech_detected=True))
        self.assertEqual(_warning_text(outcome, self.state, self.state), '我在工作')
        self.assertFalse(_warning_text(dict(outcome, capture_status='truncated'), self.state, self.state))
        self.assertFalse(_warning_text(outcome, self.state, dict(self.state, task_revision=2)))

    def test_voice_task_change_updates_board_only_in_focus(self):
        for text, task in [('把当前任务改成剪视频', '剪视频'), ('Switch my task to editing a video', 'editing a video')]:
            client = Mock()
            _route_spoken_control(client, SimpleNamespace(), self.state, text, Mock(), language='en-US', reply=Mock())
            client.event.assert_called_once_with('task_set', task=task)
            client.reset_mock()
            _route_spoken_control(client, SimpleNamespace(), dict(self.state, run_mode='daily'),
                                  text, Mock(), language='en-US', reply=Mock())
            client.event.assert_not_called()

    def test_local_review_does_not_block_or_mix_goals(self):
        unblock = Event()
        reviewer = Mock(side_effect=lambda *a: WORK if unblock.wait(2) else UNKNOWN)
        review = LocalReview(reviewer)
        self.addCleanup(review.close)
        args = ('Build robot', 'browser', 'Circuits', 'wiring')
        self.assertEqual(review(*args), UNKNOWN)
        self.assertEqual(review(*args), UNKNOWN)
        unblock.set()
        review.pending[1].result(timeout=2)
        self.assertEqual(review(*args), WORK)
        reviewer.assert_called_once()
        self.assertEqual(review('Read poetry', *args[1:]), UNKNOWN)

    def test_local_server_only_accepts_one_label(self):
        server = Mock()
        for text, expected in [('B', UNRELATED), ('C', UNKNOWN), ('A', WORK), ('A or B', UNKNOWN)]:
            server._request.return_value = (200, dict(choices=[dict(finish_reason='stop', message={'content': text})]))
            self.assertEqual(LocalChatServer.review_activity(server, 'robotics', 'browser', 'topic', ''), expected)

    def test_local_app_review_may_identify_category_but_never_invent_contents(self):
        server = Mock()
        for token, expected in [('D', UNKNOWN), ('C', UNKNOWN), ('B', UNRELATED), ('A', WORK)]:
            server._request.return_value = (200, dict(choices=[dict(finish_reason='stop', message={'content': token})]))
            result = LocalChatServer.review_activity(server, 'robotics', 'phone', 'Example', 'private')
            self.assertEqual(result, expected)
            self.assertEqual(json.loads(server._request.call_args.args[1]['messages'][1]['content']),
                             {'app': 'Example', 'task': 'robotics'})


class LiveWarningTest(TestCase):
    def test_bridge_accepts_correction_without_wake_when_warning_finishes_between_polls(self):
        self._exercise_reply('我没有在分心')

    def test_exit_while_answering_does_not_learn_or_rearm_after_next_warning(self):
        self._exercise_reply('我不想和你说话了', exit_requested=True)

    def test_continuous_background_voice_does_not_pause_escalation_or_train(self):
        self._exercise_reply(None)

    def _exercise_reply(self, answer, exit_requested=False):
        with ExitStack() as stack:
            base = Path(stack.enter_context(TemporaryDirectory()))
            profile = base / 'task.json'
            profile.write_text('{"task_id":"demo"}', encoding='utf-8')
            args = SimpleNamespace(profile=profile, output_parent=base, timeline=[], phone=[], camera=None,
                camera_observations=None, pc_wake=True, pc_reply=True, wake_word_runtime=None,
                allow_cloud_chat=False, allow_focus_chat=False, focus_demo=True, start_task=False,
                language='en-US', zone='Europe/London', duration_seconds=2, clear_arm=False)
            board, mic, wake, barge, poller = (Mock() for _ in range(5))
            state = dict(current(), voice_pack='cosyvoice-native', event_seq=0, voice_mode='wake',
                         focus_demo=True, focus_demo_supported=True, speaking=False, input_open=False,
                         audio={'enabled': True}, evidence='unknown', warning_level=0, processing=False)
            board.state.side_effect = lambda: state.copy()
            journal = []
            exited = False
            def request(path, **data):
                nonlocal exited
                if path == '/api/mic/test' and data.get('action') == 'exit':
                    exited = True
                    state.update(input_open=False, speaking=False)
                    journal.extend([dict(seq=3, task_revision=1, type='robot_speech_started', text='快去工作'),
                                    dict(seq=4, task_revision=1, type='robot_speech_finished')])
                    state.update(evidence='unrelated', warning_level=2)
            board.form.side_effect = request
            def evidence(kind, **data):
                if kind != 'evidence':
                    return
                state.update(context=data['context'], evidence=data['value'], evidence_fresh=data['value'] != 'unknown')
                if data['value'] == 'unrelated' and not journal:
                    state.update(warning_level=1, speaking=True)
                    journal.extend([dict(seq=1, task_revision=1, type='robot_speech_started', text='好好工作啦'),
                                    dict(seq=2, task_revision=1, type='robot_speech_finished')])
                if data['value'] == 'related' and journal:
                    (base / 'stop').touch()
            board.event.side_effect = evidence
            def events(cursor):
                if exited and cursor >= 4:
                    (base / 'stop').touch()
                state['speaking'] = False
                return dict(stream_id='s', events=journal[cursor:])
            board.events.side_effect = events
            i = 0
            def samples(now):
                nonlocal i
                i += 1
                def item(kind, **values):
                    return Evidence(f'{kind}{i}', kind, now, now, kind, dict(status='ok', **values))
                return [item('pc', process='chrome.exe', surface='browser_window', idle_seconds=0),
                        item('camera', present=True), item('browser', process='chrome.exe', surface='main_tab',
                             title='Watch movies for entertainment', domain='netflix.com')]
            poller.read.side_effect = samples
            def capture():
                if not mic.speech_in_progress:
                    mic.speech_in_progress = True
                    mic.decoding_reply = answer is not None
                    return None
                when = time.monotonic()
                mic.speech_in_progress = mic.decoding_reply = False
                if answer is None:
                    (base / 'stop').touch()
                    return dict(token=mic.arm.call_args.args[0], capture_status='truncated',
                                captured_at=when, decoded_at=when, transcription=None)
                return dict(token=mic.arm.call_args.args[0], capture_status='captured',
                            captured_at=when, decoded_at=when, transcription=dict(text=answer,
                            speech_detected=True, status='local_ai_transcribed'))
            mic.poll.side_effect = capture
            mic.speech_in_progress, mic.decoding_reply, mic.listen.return_value = False, False, True
            wake.ready, wake.poll_event.return_value, barge.poll.return_value = True, None, None
            wake.wait.side_effect = lambda _: time.sleep(.005)
            for target, result in (
                    ('scripts.run_loopy._voice_backends', (SimpleNamespace(sensevoice_available=True), None)),
                    ('scripts.run_loopy.EvidencePoller', poller),
                    ('data_fusion.loopy_voice.PCWakeListener', wake),
                    ('data_fusion.loopy_bargein.PCBargeInListener', barge),
                    ('data_fusion.loopy_reply_capture.PCReplyCapture', mic),
                    ('data_fusion.loopy_reply_capture.configured_pc_reply_vad', None)):
                stack.enter_context(patch(target, return_value=result))
            _bridge(board, args)
            logs = next(base.glob('loopy_*/bridge_events.jsonl')).read_text(encoding='utf-8')
            self.assertNotIn('focus_question_queued', logs)
            self.assertIn('warning_feedback_open', logs)
            if answer is None:
                self.assertIn('warning_feedback_empty', logs)
                self.assertNotIn('warning_response_started', logs)
                self.assertNotIn('"event": "warning_feedback"', logs)
                self.assertEqual(state['evidence'], 'unrelated')
                return
            self.assertNotIn(answer, logs)
            self.assertIn('warning_response_started', logs)
            if exit_requested:
                self.assertTrue(exited)
                self.assertIn('conversation_ended_by_user', logs)
                self.assertNotIn('warning_feedback_unclear', logs)
                self.assertNotIn('"event": "warning_feedback"', logs)
                self.assertEqual(mic.arm.call_count, 1)
                self.assertEqual(mic.listen.call_count, 1)
                self.assertTrue(wake.set_armed.call_args.args[0])
                return
            self.assertTrue(any(json.loads(s).get('dismissed') for s in logs.splitlines()))
            self.assertEqual(state['evidence'], 'related')
