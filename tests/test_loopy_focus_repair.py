"""Local simulations of the two-microphone focus clarification path."""
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from threading import Event
import time
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data_fusion.focus_decision import TaskProfile, UNKNOWN, UNRELATED, WORK, infer_focus
from data_fusion.focus_evidence import Evidence
from data_fusion.focus_live import LiveFocus
from data_fusion.loopy_bridge import (
    ActivityCheck, ContextMemory, FOCUS_FEEDBACK_PHRASES, InteractionEvidence,
    live_task_defaults, profile_for_task,
)
from data_fusion.loopy_voice import parse_focus_reply
from scripts.run_loopy import (_accept_recorded_text, _bridge, _can_continue_chat, _FOCUS_DEMO_CONFIG, _spoken_language,
                               _answer_mode, _route_spoken_control,
                               _remaining_pc_listen)


class FocusRepairTests(unittest.TestCase):
    def setUp(self):
        self.memory = ContextMemory(':memory:')
        self.addCleanup(self.memory.close)
        self.task = TaskProfile.from_dict({'task_id': 'write', 'goal': '我要写论文'})
        self.board = Mock()
        self.state = dict(stream_id='s', task_revision=1, run_mode='focus', presence='present',
                          task=self.task.goal, context='browser_a', evidence='unknown',
                          voice_language='zh-CN', audio={'enabled': True})
        self.board.state.return_value = self.state
        decision = dict(task_id='write', window_end_utc='2026-12-12T09:30:00Z')
        self.check = ActivityCheck('browser_a', decision, 's', time.monotonic() + 20,
                                   board_evidence='unknown', evidence_until=time.monotonic() + 20)
        self.reply, self.confirmed = Mock(), Mock()
        self.prompt('initial')

    def prompt(self, token):
        self.check.queue('', time.monotonic())
        self.check.desktop_token = token
        self.check.observe('robot_speech_started', {'text': ''})
        self.check.observe('robot_speech_finished', {'at_ms': 100})

    def answer(self, text, token='initial', language='zh-CN'):
        return _accept_recorded_text(
            self.board, SimpleNamespace(language=language, zone='Europe/London'),
            dict(status='local_ai_transcribed', text=text, detected_language=language,
                 capture_device='pc', speech_detected=True), self.state, None, Mock(),
            question=self.check, memory=self.memory, previous_language=language,
            reply=self.reply, confirmed=self.confirmed, configured=self.task, desktop_token=token)

    def test_mode_questions_read_current_board_mode_without_guessing_or_changing_it(self):
        for mode, question, language, phrase in (
                ('daily', 'Am I in focus mode?', 'en-US', "Daily mode is on."),
                ('focus', 'Which mode are we in?', 'en-US', "I'm in focus mode."),
                ('daily', '现在是专注模式吗', 'zh-CN', '现在是日常模式。'),
                ('focus', '现在是什么模式', 'zh-CN', '现在是专注模式。')):
            state = dict(self.state, run_mode=mode)
            self.reply.reset_mock()
            self.assertTrue(_route_spoken_control(self.board, SimpleNamespace(), state, question, Mock(),
                                                  language=language, reply=self.reply))
            self.reply.assert_called_once_with(phrase, language, state)
            self.board.event.assert_not_called()
            self.board.form.assert_not_called()
        self.assertFalse(_answer_mode({}, 'What mode are you in?', 'en-US', self.reply, Mock()))
        self.assertFalse(_answer_mode(self.state, 'Am I distracted?', 'en-US', self.reply, Mock()))

    def test_query_during_clarification_is_not_a_training_answer(self):
        self.answer('你现在是什么模式？')
        self.reply.assert_called_once_with('现在是专注模式。', 'zh-CN', self.state)
        self.confirmed.assert_not_called()
        self.assertEqual(self.check.phase, 'closed')

    def test_local_bridge_answers_mode_from_warm_audio_without_chat_generation(self):
        self._check_warm_prompt('What mode are you in?', 'Daily mode is on.')

    def test_alarm_prompts_share_the_warmed_dialogue_voices(self):
        self._check_warm_prompt('我想设个闹钟', '想让我几点提醒你？')
        self._check_warm_prompt('Set an alarm', 'What time, including A M or P M?')
        self._check_warm_prompt('明天下午三点开会，提前提醒我', '提前多久？也可以说准点。')

    def _check_warm_prompt(self, utterance, expected):
        from data_fusion.loopy_time_intents import CLOCK_PROMPTS, CLOCK_REPAIR_PROMPTS
        prompts = (CLOCK_PROMPTS, *CLOCK_REPAIR_PROMPTS)
        warmed = 4 + sum(map(len, prompts))
        with ExitStack() as stack:
            base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            profile = base / 'task.json'
            profile.write_text('{"task_id":"example"}', encoding='utf-8')
            args = SimpleNamespace(profile=profile, output_parent=base, timeline=[], phone=[], camera=None,
                                   camera_observations=None, pc_wake=True, pc_reply=False, wake_word_runtime=None,
                                   allow_cloud_chat=False, allow_focus_chat=False, focus_demo=False,
                                   start_task=False, language='en-US', zone='Europe/London', clear_arm=False,
                                   duration_seconds=2)
            board, chat, wake = Mock(), Mock(), Mock()
            state = dict(voice_pack='cosyvoice-native', task_revision=0, stream_id='s', event_seq=0,
                         run_mode='daily', voice_mode='wake', speaking=False, input_open=False,
                         audio={'enabled': True}, processing=False, voice_pending=False)
            board.state.side_effect = lambda: state.copy()
            board.events.return_value = dict(stream_id='s', events=[])
            board.play.side_effect = lambda *a, **k: (base / 'stop').touch()
            chat.prepare_voices.return_value = {'en-US':'ready', 'zh-CN':'ready'}
            chat.voice_runtime_info.return_value = {}
            chat.speak.side_effect = lambda text, language: text.encode('utf-8')
            wake.ready = True
            wake.wait.side_effect = lambda _: time.sleep(.004)
            wake.poll_event.side_effect = lambda: (dict(text=utterance)
                if chat.speak.call_count == warmed else None)
            stack.enter_context(patch('scripts.run_loopy._voice_backends',
                                      return_value=(SimpleNamespace(sensevoice_available=True), chat)))
            stack.enter_context(patch('data_fusion.loopy_voice.PCWakeListener', return_value=wake))
            _bridge(board, args)
            chat.generate_turn.assert_not_called()
            self.assertEqual(chat.speak.call_count, warmed)
            calls = [c.args for c in chat.speak.call_args_list]
            for phrases in prompts:
                for lang, prompt in phrases.items():
                    self.assertEqual(calls.count((prompt, lang)), 1)
            self.assertEqual(len(set(calls)), warmed)
            board.play.assert_called_once_with(expected.encode('utf-8'), revision=0, purpose='control', reply=True)

    def test_answer_during_board_mic_cancellation_and_follow_up(self):
        self.check.observe('voice_started', {'at_ms': 150, 'text': '23'})
        self.check.observe('recording_cancelled', {})
        self.answer('我在查资料')
        self.assertEqual((self.check.phase, self.check.stage), ('ready', 'relation'))
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), UNKNOWN)
        self.prompt('followup')
        self.answer('是的，和任务有关。', token='followup')
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), WORK)
        self.assertEqual(self.memory.match(self.task.goal, 'browser_a'), WORK)
        self.confirmed.assert_called_once_with('write')
        self.reply.assert_called_once_with(FOCUS_FEEDBACK_PHRASES['related']['zh-CN'],
                                           'zh-CN', self.state, listen=False)
        self.board.form.assert_not_called()

    def test_same_goal_is_acknowledged_not_trained_as_explicit_feedback(self):
        self.answer('我在写论文。')
        self.assertEqual((self.check.label, self.check.label_source), (WORK, 'inferred'))
        self.assertEqual(self.memory.match_activity('write', '我在写论文'), UNKNOWN)
        self.reply.assert_called_once()
        self.confirmed.assert_not_called()

    def test_stale_token_and_changed_tab_cannot_train(self):
        self.answer('和工作无关', token='old')
        self.reply.assert_not_called()
        self.check.update_evidence('browser_b', True, {'activity': 'computer_interaction'},
                                   InteractionEvidence(), time.monotonic() + 10)
        self.answer('和工作无关')
        self.reply.assert_not_called()
        self.assertEqual(self.check.phase, 'closed')
        self.confirmed.assert_not_called()
        self.assertEqual(self.memory.match(self.task.goal, 'browser_a'), UNKNOWN)
        self.assertEqual(self.memory.db.execute('select count(*) from activity_feedback').fetchone()[0], 0)

    def test_not_a_description(self):
        self.answer('是的。')
        self.assertEqual(self.check.phase, 'listening')
        self.confirmed.assert_not_called()
        self.reply.assert_not_called()

    def test_navigation_after_follow_up_does_not_retarget_the_answer(self):
        self.answer('我在查资料')
        self.prompt('relation')
        self.state.update(context='browser_b', evidence='pending', evidence_fresh=False)
        work = InteractionEvidence(focus_demo=True)
        self.check.update_evidence('browser_b', False, {'activity': 'computer_interaction'},
                                   work, time.monotonic() + 10)
        self.assertTrue(self.check.detached)
        self.answer('跟这次的项目没有什么关系', token='relation')
        work.confirm_current_activity(self.check, datetime.now(timezone.utc))
        self.assertIsNone(work.current_confirmation)
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), UNRELATED)
        self.assertEqual(self.memory.match(self.task.goal, 'browser_a'), UNRELATED)
        self.assertEqual(self.memory.match(self.task.goal, 'browser_b'), UNKNOWN)
        self.confirmed.assert_called_once_with('write')
        self.reply.assert_called_once()

    def test_incomplete_answer_waits_silently_for_explicit_confirmation(self):
        self.answer('我在查资料')
        self.prompt('relation')
        self.answer('对呀，因为', token='relation')
        self.assertEqual(self.check.phase, 'listening')
        self.assertLessEqual(self.check.continuation_until, time.monotonic() + 10.)
        self.assertIsNone(self.check.desktop_token)
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), UNKNOWN)
        self.confirmed.assert_not_called()
        self.reply.assert_not_called()
        self.check.desktop_token = 'next'
        self.answer('无关', token='relation')
        self.reply.assert_not_called()
        self.answer('这也和本次任务有关', token='next')
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), WORK)
        self.reply.assert_called_once()
        self.confirmed.assert_called_once_with('write')

    def test_undecodable_speech_does_not_interrupt_or_label(self):
        self.answer('我在查资料')
        self.prompt('relation')
        _accept_recorded_text(
            self.board, SimpleNamespace(language='zh-CN'), dict(speech_detected=True, status='unusable'),
            self.state, None, Mock(), question=self.check, memory=self.memory, previous_language='zh-CN',
            reply=self.reply, configured=self.task, confirmed=self.confirmed, desktop_token='relation')
        self.assertEqual(self.check.phase, 'listening')
        self.board.play.assert_not_called()
        self.assertEqual(self.memory.match_activity('write', '我在查资料'), UNKNOWN)
        self.reply.assert_not_called()

    def test_relation_anchor_cannot_cross_task_session_or_absence(self):
        self.answer('我在查资料')
        self.prompt('relation')
        for change in (dict(task_revision=2), dict(stream_id='new'), dict(presence='absent'),
                       dict(run_mode='daily'), dict(alarm_active=True), dict(awaiting_task=True)):
            self.assertFalse(self.check.matches(self.state | change, time.monotonic()), change)
        self.assertFalse(self.check.matches(self.state, self.check.expires_at))

    def test_english_unrelated(self):
        self.answer('This is not part of my task.', language='en-US')
        self.assertEqual(self.memory.match(self.task.goal, 'browser_a'), UNRELATED)
        self.reply.assert_called_once_with(FOCUS_FEEDBACK_PHRASES['unrelated']['en-US'],
                                           'en-US', self.state, listen=False)

    def test_ambiguous_labels(self):
        self.assertEqual(parse_focus_reply('跟任务没关系'), UNRELATED)
        self.assertEqual(parse_focus_reply("It's part of my task."), WORK)
        self.assertEqual(parse_focus_reply('对啊。'), WORK)
        self.assertEqual(parse_focus_reply('Nope.'), UNRELATED)
        for text in ('可能和任务有关', '我没有分心', 'not sure if it is part of my task'):
            self.assertIsNone(parse_focus_reply(text))

    def test_repeat_questions(self):
        evidence = InteractionEvidence(focus_demo=True)
        self.assertFalse(evidence.question_due('inactive_present', 1))
        self.assertFalse(evidence.question_due('activity_mixed_device_activity', 1))
        self.assertTrue(evidence.question_due('browser_a', 1))
        evidence.mark_question('browser_a', 1)
        self.assertFalse(evidence.question_due('browser_b', 180))
        self.assertTrue(evidence.question_due('browser_b', 181))
        self.assertFalse(evidence.question_due('browser_a', 500))

    def test_false_onset_keeps_same_question_with_original_deadline(self):
        slot = dict(state=self.state.copy(), question=self.check, listen_until=10.,
                    result={'capture_status': 'no_speech'})
        self.assertEqual(_remaining_pc_listen(slot, self.state, 4.), 6.)
        self.assertEqual(_remaining_pc_listen(slot, self.state, 9.), 1.)
        self.assertEqual(_remaining_pc_listen(slot, self.state, 10.), 0.)
        for changed in (dict(alarm_active=True), dict(speaking=True), dict(task_revision=4)):
            self.assertEqual(_remaining_pc_listen(slot, self.state | changed, 4.), 0.)
        self.check.desktop_token = 'rearmed'
        self.answer('和工作无关', token='rearmed')
        self.assertEqual(self.check.label, UNRELATED)
        self.assertEqual(_remaining_pc_listen(slot, self.state, 5.), 0.)

    def test_no_extra_mic_window_after_speech_or_capture_error(self):
        slot = dict(state=self.state, question=None, listen_until=10.)
        for outcome in (dict(capture_status='capture_error'), dict(capture_status='truncated'),
                        dict(capture_status='captured', transcription={'speech_detected': True})):
            self.assertEqual(_remaining_pc_listen(slot | {'result': outcome}, self.state, 2.), 0.)

    def test_can_continue_before_board_heartbeat_only_for_open_conversation(self):
        kwargs = dict(chatting=True, question=None, playback=None, pending_control=None)
        done = {'done': True}
        for mode in ('daily', 'focus'):
            current = dict(run_mode=mode, input_open=False, processing=False, voice_pending=False)
            self.assertTrue(_can_continue_chat(current, done, **kwargs))
            self.assertFalse(_can_continue_chat(current, {'done': False}, **kwargs))
            for changed in (dict(chatting=False), dict(question=self.check), dict(playback={'started': True}),
                            dict(pending_control=('ok',))):
                self.assertFalse(_can_continue_chat(current, done, **(kwargs | changed)))
            for key in ('awaiting_task', 'alarm_active', 'speaking', 'reply_preparing'):
                self.assertFalse(_can_continue_chat(current | {key: True}, done, **kwargs))

    def test_bridge_keeps_second_half_while_first_reply_is_generating(self):
        """Exercise the polling loop without audio, camera, board or cloud access."""
        with ExitStack() as stack:
            base = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            profile = base / 'task.json'
            profile.write_text('{"task_id":"example"}', encoding='utf-8')
            args = SimpleNamespace(profile=profile, output_parent=base, timeline=[], phone=[], camera=None,
                                   camera_observations=None, pc_wake=True, pc_reply=True, wake_word_runtime=None,
                                   allow_cloud_chat=True, allow_focus_chat=False, focus_demo=False,
                                   start_task=False, language='en-US', zone='Europe/London',
                                   duration_seconds=3, clear_arm=False)
            board, chat, mic, wake, barge = (Mock() for _ in range(5))
            state = dict(voice_pack='cosyvoice-native', task_revision=0, stream_id='s', event_seq=0,
                         run_mode='daily', voice_mode='wake', speaking=False, input_open=True,
                         reply_remaining_ms=9900, audio={'enabled': True}, processing=False, voice_pending=False)
            board.state.side_effect = lambda: state.copy()
            chat.prepare_voices.return_value = []
            chat.voice_runtime_info.return_value = {}
            chat.calls, chat.reserved, chat.last_render_voice, chat.worker.runtime_info = 0, 0, 'local', {}
            events, utterances = [], []
            started, cancelled = Event(), Event()

            def submit(path, **data):
                if path == '/api/text':
                    state.update(input_open=False, reply_remaining_ms=0)
                    events.append(dict(type='chat_text_for_pc', seq=len(events) + 1,
                                       text=data['text'], task_revision=0))

            def generate(text, language, **options):
                utterances.append(text)
                if len(utterances) == 1:
                    started.set()
                    if options['cancelled'].wait(1):
                        cancelled.set()
                    return None
                return SimpleNamespace(audio=b'final', text='a name', timing_ms={})

            def capture():
                if len(events) >= 2 or (events and not started.is_set()):
                    return None
                text = 'Choose a name' if not events else 'for my robot'
                return dict(token=mic.arm.call_args.args[0], capture_status='captured',
                            captured_at=time.monotonic(), decoded_at=time.monotonic(),
                            transcription=dict(text=text, speech_detected=True,
                                               detected_language='en-US', status='local_ai_transcribed'))

            board.events.side_effect = lambda cursor: dict(stream_id='s', events=events[cursor:])
            board.form.side_effect = submit
            board.play.side_effect = lambda *a, **k: (base / 'stop').touch()
            chat.generate_turn.side_effect = generate
            mic.poll.side_effect = capture
            mic.speech_in_progress, mic.listen.return_value = False, True
            wake.ready, wake.poll_event.return_value, barge.poll.return_value = True, None, None
            wake.wait.side_effect = lambda _: time.sleep(.004)
            for target, result in (
                    ('scripts.run_loopy._voice_backends', (SimpleNamespace(sensevoice_available=True), chat)),
                    ('data_fusion.loopy_voice.PCWakeListener', wake),
                    ('data_fusion.loopy_bargein.PCBargeInListener', barge),
                    ('data_fusion.loopy_reply_capture.PCReplyCapture', mic),
                    ('data_fusion.loopy_reply_capture.configured_pc_reply_vad', None)):
                stack.enter_context(patch(target, return_value=result))
            _bridge(board, args)
            self.assertTrue(cancelled.is_set())
            self.assertEqual(utterances, ['Choose a name', 'Choose a name for my robot'])
            board.play.assert_called_once()
            self.assertEqual(board.play.call_args.args[0], b'final')
            log = next(base.glob('loopy_*/bridge_events.jsonl'))
            actions = [json.loads(line)['event'] for line in log.read_text(encoding='utf-8').splitlines()]
            self.assertGreaterEqual(actions[:actions.index('chat_turn_submitted')].count('pc_reply_listening'), 2)

    def test_known_goals_and_custom_exceptions(self):
        configured = live_task_defaults(TaskProfile.from_dict(dict(
            task_id='study_robot_development', goal='开发学习机器人',
            work_pc=[{'process': 'Code.exe', 'title_contains': 'Loopy'}])))
        self.assertEqual(configured.match('pc', 'code.exe', 'Loopy'), WORK)
        self.assertEqual(configured.match('pc', 'code.exe', 'Other'), UNKNOWN)
        self.assertEqual(configured.match('phone', '小红书'), UNRELATED)
        self.assertEqual(configured.match('pc', 'Netflix.exe'), UNRELATED)
        writing = profile_for_task(configured, '我要写论文')
        self.assertEqual(writing.match('pc', 'WINWORD.EXE'), WORK)
        self.assertEqual(writing.match('browser', 'overleaf.com'), WORK)
        self.assertEqual(writing.match('browser', 'www.netflix.com'), UNRELATED)
        self.assertEqual(writing.match('phone', 'Microsoft%20Word'), WORK)
        video = profile_for_task(configured, '写一份短视频报告')
        self.assertEqual(video.match('phone', '抖音'), UNKNOWN)

    def test_short_spoken_goal_selects_project_without_overriding_specific_rules(self):
        configured = live_task_defaults(TaskProfile.from_dict(dict(
            task_id='study_robot_development', goal='开发学习机器人',
            work_pc=[dict(process='code.exe', title_contains='Loopy')])))
        for goal in ('呃做机器人', '嗯，做一个机器人。', 'um, building a robot'):
            active = profile_for_task(configured, goal)
            self.assertIs(active, configured)
            self.assertEqual(active.match('pc', 'Code.exe', 'Loopy'), WORK)
            self.assertEqual(active.match('pc', 'Code.exe', 'Other'), UNKNOWN)
            self.assertEqual(active.match('phone', '抖音'), UNRELATED)
        self.assertIsNot(profile_for_task(configured, '呃，看机器人电影'), configured)

    def test_default_english_and_followup_tracks_current_speech(self):
        self.assertEqual(self.check.language, 'en-US')
        self.assertEqual(_spoken_language(''), 'en-US')
        self.assertEqual(_spoken_language('Can we switch to English?'), 'en-US')
        self.assertEqual(_spoken_language('我在改 Loopy 的代码'), 'zh-CN')
        self.answer('我在查资料', language='en-US')
        self.assertEqual(self.check.language, 'zh-CN')
        self.prompt('next')
        self.answer('Yes, it is.', 'next', language='zh-CN')
        self.assertEqual(self.reply.call_args.args[1], 'en-US')

    def test_mixed_device_cannot_borrow_browser_memory(self):
        work = InteractionEvidence(focus_demo=True)
        now = datetime.now(timezone.utc)
        work.ingest([Evidence('b', 'browser', now, now, 'tab', dict(domain='one.example')),
                     Evidence('p', 'phone', now, now, 'phone', dict(app='chat'))], now)
        row = dict(activity='mixed_device_activity', relation=UNKNOWN, window_end_utc=now.isoformat(),
                   evidence=[{'evidence_id':'b'}, {'evidence_id':'p'}])
        browser = work.context(dict(row, activity='computer_interaction'))
        self.memory.remember('s', 9, self.task.goal, browser, WORK, 'Yes')
        self.assertNotEqual(work.context(row), browser)
        self.assertNotEqual(work.classify(row, now=now, memory=self.memory, task=self.task.goal,
                                          presence='present', firmware_warns=True)[0], 'related')

    def test_short_uncertainty_and_stale_windows_do_not_prompt(self):
        work = InteractionEvidence(focus_demo=True)
        now = datetime.now(timezone.utc)
        work.ingest([Evidence('b', 'browser', now, now, 'tab', dict(domain='one.example'))], now)
        for seconds, expected in ((0,False), (2,False), (4,False), (6,False), (8,False), (10,True), (16,False)):
            t = now + timedelta(seconds=seconds)
            row = dict(activity='computer_interaction', relation=UNKNOWN, window_end_utc=t.isoformat(),
                       evidence=[dict(evidence_id='b')])
            _, context, _ = work.classify(row, now=t, memory=self.memory, task=self.task.goal,
                                          presence='present', firmware_warns=True)
            self.assertEqual(work.sustained_question(context,t), expected, seconds)

    def test_fast_squint_and_recovery_do_not_change_complete_window_evidence(self):
        start = datetime(2026, 12, 12, tzinfo=timezone.utc)
        profile = live_task_defaults(self.task)
        live, control = [LiveFocus(profile, start_utc=start, config=_FOCUS_DEMO_CONFIG, incremental=True)
                         for _ in range(2)]
        work = InteractionEvidence(focus_demo=True)
        active = None
        for n, (domain, expected) in enumerate((('netflix.com','unrelated'), ('overleaf.com','related'))):
            now = start + timedelta(milliseconds=100 + 500 * n)
            batch = [Evidence(f'{source}{n}', source, now, now, source, {'status':'ok', **values})
                     for source, values in (
                         ('pc', dict(process='chrome.exe',surface='browser_window',idle_seconds=0)),
                         ('browser', dict(process='chrome.exe',surface='main_tab',domain=domain)),
                         ('camera', dict(present=True)))]
            for monitor in (live, control):
                monitor.ingest(batch, received_utc=now)
            new = work.ingest(batch, now)
            row = live.preview(now)
            self.assertEqual(row, live.preview(now))
            value, context = work.focus_change(row, new, 'present', active)
            self.assertEqual(value, expected)
            active = context
        end = start + timedelta(seconds=2)
        self.assertEqual(live.advance(end), control.advance(end))
        self.assertIsNone(work.early_squint)

    def test_streaming_redirect_is_one_episode_and_search_is_not(self):
        work = InteractionEvidence(focus_demo=True)
        profile = live_task_defaults(self.task)
        instant = datetime.now(timezone.utc)
        contexts = []
        for host in ('mview.iyf.tv', 'www.kubb.tv'):
            item = Evidence(host, 'browser', instant, instant, 'tab', dict(domain=host))
            work.ingest([item], instant)
            self.assertEqual(profile.match('browser',host), UNRELATED)
            contexts.append(work.context(dict(activity='computer_interaction', relation=UNRELATED,
                                              evidence=[dict(evidence_id=host)])))
        self.assertEqual(contexts[0],contexts[1])
        for other in ('google.com', 'iyf.tv.example.org', 'notkubb.tv'):
            self.assertEqual(profile.match('browser',other,'iyifan'),UNKNOWN)
        video = profile_for_task(profile,'写影视分析报告')
        self.assertEqual(video.match('browser','mview.iyf.tv'), UNKNOWN)

    def test_one_previous_distraction_does_not_disable_project_match(self):
        work = InteractionEvidence(focus_demo=True)
        now = datetime.now(timezone.utc)
        work.ingest([Evidence('pc','pc',now,now,'pc',dict(process='editor.exe',title='Project'))],now)
        row = dict(activity='computer_interaction',relation=WORK,window_end_utc=now.isoformat(),
                   evidence=[dict(evidence_id='pc')])
        self.memory.remember('s',1,self.task.goal,work.context(row),UNRELATED,'No')
        value, _, _ = work.classify(row, now=now, memory=self.memory, task=self.task.goal,
                                    presence='present', firmware_warns=True)
        self.assertEqual(value,'related')

    def test_page_load_does_not_use_up_warning_time(self):
        start = datetime(2026, 12, 12, tzinfo=timezone.utc)
        profile = live_task_defaults(self.task)

        def replay(change=None):
            events = []
            for second in range(1, 23, 2):
                stamp = start + timedelta(seconds=second)
                # Page load consumed six seconds before the first paired window.
                data = {
                    'pc': dict(surface='browser_window', process='chrome.exe', idle_seconds=second + 6),
                    'browser': dict(process='chrome.exe', surface='main_tab', domain='netflix.com'),
                    'camera': dict(present=True),
                }
                if second >= 9:
                    if change == 'domain':
                        data['browser']['domain'] = 'twitch.tv'
                    if change == 'away':
                        data['camera']['present'] = False
                    if change == 'outage':
                        data['camera']['status'] = 'disconnected'
                for source, values in data.items():
                    if change == 'missed_interval' and source == 'pc' and second == 11:
                        continue
                    events.append(Evidence(f'{source}-{second}', source, stamp, stamp, source,
                                           {'status': 'ok', **values}))
            return infer_focus(events, profile=profile, start_utc=start.isoformat(),
                               end_utc=(start + timedelta(seconds=22)).isoformat(),
                               config=_FOCUS_DEMO_CONFIG)

        for change in (None, 'missed_interval'):
            rows = replay(change)
            self.assertEqual([r['unrelated_streak_windows'] for r in rows[:9]], list(range(1, 10)))
            self.assertIn('continued_foreground', {item['reason'] for item in rows[5]['evidence']})
            self.assertEqual(rows[9]['unrelated_streak_windows'], 0)
        for change in ('domain', 'away', 'outage'):
            self.assertEqual(replay(change)[4]['unrelated_streak_windows'], 0, change)
