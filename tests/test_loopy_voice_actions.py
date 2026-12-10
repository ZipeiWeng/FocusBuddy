from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from data_fusion.loopy_robot import RobotError
from data_fusion.loopy_time_intents import TimeQuestion
from scripts.run_loopy import _accept_recorded_text, _route_spoken_control


class VoiceActionTest(unittest.TestCase):
    def setUp(self):
        self.clock = datetime(2026, 12, 12, 12, 34, 15, tzinfo=UTC)
        patcher = patch('scripts.run_loopy.now_utc', return_value=self.clock)
        self.now = patcher.start()
        self.addCleanup(patcher.stop)
        self.board = Mock()
        self.board.form.return_value = {'ok': True, 'id': 7}
        self.state = dict(run_mode='daily', clock_ready=True, utc=int(self.clock.timestamp()),
                          servo_ready=True, auto_motion_guarded=True)
        self.args = SimpleNamespace(time_question=TimeQuestion(), zone='Europe/London', clear_arm=False)
        self.log = Mock()
        self.reply = Mock()

    def say(self, text, lang='zh-CN'):
        return _route_spoken_control(self.board, self.args, self.state, text, self.log,
                                     language=lang, reply=self.reply)

    def readback(self):
        question = self.args.time_question
        self.assertEqual(question.phase, 'rendering')
        question.bind_control(self.reply.call_args.args[0], 'readback')
        question.queued('readback')
        question.observe('robot_speech_started', self.now.return_value)
        self.assertTrue(question.observe('robot_speech_finished', self.now.return_value))

    def test_conversational_timer_asks_for_duration_then_requires_confirmation(self):
        for mode, request, duration, seconds in (
                ('daily', '对了，帮我开个倒计时', '两分半', 150),
                ('focus', '可以给我设定一个倒计时吗', '两分钟后', 120),
                ('daily', '开始计时', '十五秒', 15),
                ('focus', 'I want a timer', 'in ten minutes', 600),
                ('daily', 'Set a countdown', 'one and a half hours', 5400),
                ('daily', 'Start a timer for me', 'for twenty seconds', 20)):
            with self.subTest(request=request):
                self.state['run_mode'] = mode
                self.board.reset_mock()
                language = 'en-US' if request.isascii() else 'zh-CN'
                self.assertTrue(self.say(request, language))
                self.assertIn('long' if request.isascii() else '多久', self.reply.call_args.args[0])
                self.readback()
                self.assertTrue(self.say(duration, language))
                self.assertEqual(self.args.time_question.proposal['seconds'], seconds)
                self.board.form.assert_not_called()
                self.readback()
                self.say('确认')
                self.assertEqual(self.board.form.call_args.kwargs['seconds'], seconds)
                self.assertIsNone(self.args.time_question.request)

    def test_relative_time_can_answer_bare_alarm_but_does_not_set_one_out_of_context(self):
        self.assertFalse(self.say('十分钟后'))
        self.assertTrue(self.say('给我添加一个闹钟'))
        self.readback()
        self.assertTrue(self.say('十分钟后'))
        self.assertEqual(self.args.time_question.proposal['seconds'], 600)
        self.readback()
        self.assertTrue(self.say('不用了'))
        self.board.form.assert_not_called()

    def test_current_time_and_device_state_are_real(self):
        self.assertTrue(self.say('现在几点了'))
        self.assertIn('12点34', self.reply.call_args.args[0])
        self.assertTrue(self.say('你正在干什么呀？'))
        self.assertIn('听', self.reply.call_args.args[0])
        self.state.update(run_mode='focus',task='做机器人')
        self.assertTrue(self.say('你在做什么？'))
        self.assertIn('做机器人',self.reply.call_args.args[0])
        self.assertTrue(self.say('What can you do?', 'en-US'))
        self.assertIn('timers', self.reply.call_args.args[0])
        self.board.form.assert_not_called()

    def test_clock_path_keeps_event_and_only_writes_after_final_confirmation(self):
        for setup, reply, event, expected in (
                ('设个脑中', '我说的是明天下午三点啊', '提醒我交报告', '交报告'),
                ('你能给我设一个闹钟吗', '设置在明天下午三点', '记得提醒我取快递', '取快递'),
                ('I need an alarm clock', 'set it for tomorrow at 3 pm', 'Remind me to call Mum', 'call mum')):
            with self.subTest(setup=setup):
                language = 'en-US' if setup.isascii() else 'zh-CN'
                self.board.reset_mock()
                self.args.alarm_audio = Mock()
                self.assertTrue(self.say(setup, language))
                self.assertTrue(self.args.time_question.request)
                self.readback()
                self.assertTrue(self.say(reply, language))
                self.readback()
                self.assertTrue(self.say(event, language))
                self.assertIn(expected, self.reply.call_args.args[0].casefold())
                self.say('yes', 'en-US')
                self.board.form.assert_not_called()
                self.readback()
                self.say('确认')
                payload = self.board.form.call_args.kwargs
                self.assertEqual(payload['label'].casefold(), expected)
                self.assertEqual(payload['due_utc'], int(datetime(2026,12,13,15,tzinfo=UTC).timestamp()))
                self.args.alarm_audio.on_confirm.assert_called_once()

    def test_unclear_time_stays_with_event_and_reasks_without_chat(self):
        self.assertTrue(self.say('我明天有个小组会议'))
        self.readback()
        self.assertTrue(self.say('嗯，等一下'))
        self.assertIn('几点', self.reply.call_args.args[0])
        self.readback()
        self.assertTrue(self.say('我刚才说的是下午四点'))
        self.assertIn('小组会议', self.reply.call_args.args[0])
        self.assertIn('12月13日16点', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.say('确认')
        self.assertEqual(self.board.form.call_args.kwargs['label'], '小组会议')

    def test_unclear_time_retries_are_bounded_and_never_create_alarm(self):
        self.say('Set an alarm', 'en-US')
        for _ in range(3):
            self.readback()
            self.assertTrue(self.say('Erm', 'en-US'))
        self.assertIsNone(self.args.time_question.request)
        self.assertIn("haven't set", self.reply.call_args.args[0])
        self.board.form.assert_not_called()

    def test_meeting_at_1726_keeps_event_even_when_asr_splits_request(self):
        for turns in (('我今天下午五点26分要开会你提醒我一下',),
                      ('我今天下午五点二十六分要开会', '你提醒我一下')):
            with self.subTest(turns=turns):
                self.reply.reset_mock()
                self.board.reset_mock()
                for turn in turns:
                    self.assertTrue(self.say(turn))
                self.reply.assert_called_once()
                self.assertIn('17点26分', self.reply.call_args.args[0])
                self.assertIn('开会', self.reply.call_args.args[0])
                self.board.form.assert_not_called()
                self.readback()
                self.say('确认')
                self.assertEqual(self.board.form.call_args.kwargs['label'], '开会')
                self.assertEqual(self.board.form.call_args.kwargs['due_utc'], int(self.clock.replace(
                    hour=17, minute=26, second=0).timestamp()))

    def test_past_meeting_keeps_event_until_new_time_and_confirmation(self):
        self.now.return_value = self.clock.replace(hour=18, minute=24)
        for change, day, hour, minute in (('明天', 13, 17, 26), ('那就改到晚上七点', 12, 19, 0),
                                          ('明天下午三点半', 13, 15, 30)):
            with self.subTest(change=change):
                self.board.reset_mock()
                self.say('我今天下午五点26分要开会你提醒我一下')
                self.assertIn('过了', self.reply.call_args.args[0])
                self.assertIsNone(self.args.time_question.proposal)
                self.readback()
                self.assertTrue(self.say(change))
                self.assertIn('开会', self.reply.call_args.args[0])
                self.board.form.assert_not_called()
                self.readback()
                self.say('确认')
                self.assertEqual(self.board.form.call_args.kwargs['due_utc'], int(self.clock.replace(
                    day=day, hour=hour, minute=minute, second=0).timestamp()))

    def test_unspecified_lead_keeps_clock_and_meeting(self):
        for answer, minute in (('十分钟', 16), ('准点', 26)):
            self.board.reset_mock()
            self.assertTrue(self.say('我今天下午五点26分要开会你提前提醒我一下'))
            self.assertIn('提前多久', self.reply.call_args.args[0])
            self.readback()
            self.assertTrue(self.say(answer))
            self.assertIn('开会', self.reply.call_args.args[0])
            self.readback()
            self.board.form.assert_not_called()
            self.say('确认')
            self.assertEqual(self.board.form.call_args.kwargs['due_utc'], int(self.clock.replace(
                hour=17, minute=minute, second=0).timestamp()))

    def test_incomplete_requests_cannot_restart_the_same_question_forever(self):
        for phrase in ('设个闹钟', 'Set an alarm at five'):
            language = 'en-US' if phrase.isascii() else 'zh-CN'
            self.say(phrase, language)
            for _ in range(3):
                self.readback()
                self.assertTrue(self.say(phrase, language))
            self.assertIsNone(self.args.time_question.request)
            self.assertIsNone(self.args.time_question.proposal)
            self.board.form.assert_not_called()

    def test_echo_and_repeated_clock_do_not_restart_or_approve_readback(self):
        for phrase, same, lang in (('设个今天下午五点的闹钟', '下午五点', 'zh-CN'),
                                   ('Set an alarm for 5 pm today', 'five pm', 'en-US')):
            self.reply.reset_mock()
            self.board.reset_mock()
            self.say(phrase, lang)
            self.readback()
            self.assertTrue(self.say(self.args.time_question.prompt, lang))
            self.assertTrue(self.say(same, lang))
            self.reply.assert_called_once()
            self.assertEqual(self.args.time_question.phase, 'ready')
            self.board.form.assert_not_called()
            self.say('改成下午六点')
            self.readback()
            self.say('确认')
            self.assertEqual(self.board.form.call_args.kwargs['due_utc'], int(self.clock.replace(
                hour=18, minute=0, second=0).timestamp()))

    def test_timer_queue_is_scoped_to_reminders(self):
        self.args.timer_reply = Mock()
        self.say('我想定一个闹钟')
        self.assertIn('几点', self.args.timer_reply.call_args.args[0])
        self.say('取消闹钟')
        self.reply.assert_not_called()
        self.board.form.assert_not_called()
        self.assertIsNone(self.args.time_question.request)
        self.assertTrue(self.say('你在做什么？'))
        self.reply.assert_called_once()
        self.assertEqual(self.args.timer_reply.call_count, 2)

    def test_explicit_time_sets_clock_then_one_alarm(self):
        self.assertTrue(self.say('帮我设个明早七点半的闹钟'))
        self.assertIn('2026年12月13日7点30分', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.assertTrue(self.say('确认'))
        first, last = self.board.form.call_args_list
        self.assertEqual(first.args[0], '/api/clock')
        self.assertEqual(first.kwargs['utc'], int(self.clock.timestamp()))
        self.assertEqual(last.args[0], '/api/timer')
        self.assertEqual(last.kwargs['due_utc'], int(datetime(2026,12,13,7,30,tzinfo=UTC).timestamp()))
        self.reply.assert_called_once()  # TimerSet is played by the board
        self.assertEqual(self.log.call_args.args[0],'timer_created')

    def test_focus_desktop_transcript_and_board_reply_create_one_matching_timer(self):
        self.state.update(run_mode='focus', task_revision=2, stream_id='test', recording={'seq':5})
        self.args.language = 'en-US'
        self.board.state.return_value = self.state

        def transcribe(text, seq=None):
            return _accept_recorded_text(
                self.board, self.args, dict(status='local_ai_transcribed', text=text),
                self.state, seq, self.log, question=None, memory=None,
                previous_language='en-US', reply=self.reply)

        self.assertEqual(transcribe('倒计时一分零五秒'), 'zh-CN')
        self.assertIn('1分钟5秒', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.assertEqual(transcribe('Yes, please.', 5), 'en-US')
        calls = self.board.form.call_args_list
        self.assertEqual([c.args[0] for c in calls], ['/api/timer', '/api/mic/ack'])
        self.assertEqual(calls[0].kwargs['seconds'], 65)
        self.board.voice_text.assert_not_called()

    def test_missing_time_asks_once_and_binds_only_next_answer(self):
        self.assertTrue(self.say('帮我设个闹钟'))
        self.assertIn('几点', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.assertTrue(self.say('明早八点半'))
        self.board.form.assert_not_called()
        self.readback()
        self.assertTrue(self.say('是的'))
        self.assertEqual(self.board.form.call_args.kwargs['due_utc'],int(datetime(2026,12,13,8,30,tzinfo=UTC).timestamp()))
        self.assertFalse(self.say('明早九点'))
        self.assertTrue(self.say('Set a timer', 'en-US'))
        self.assertIn('long', self.reply.call_args.args[0])
        self.assertTrue(self.say('五分钟'))
        self.readback()
        self.assertTrue(self.say('Yes, please.', 'en-US'))
        self.assertEqual(self.board.form.call_args.kwargs['seconds'],300)

    def test_meeting_readback_and_playback_are_bound_to_the_confirmed_schedule(self):
        self.args.alarm_audio = Mock()
        self.assertTrue(self.say('我有一个周日晚上6点的会议，开会前十分钟提醒我'))
        for part in ('会议', '12月13日18点整', '提前10分钟', '17点50分'):
            self.assertIn(part, self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.args.alarm_audio.on_confirm.assert_not_called()
        self.readback()
        self.say('yes', 'en-US')
        self.assertEqual([c.args[0] for c in self.board.form.call_args_list], ['/api/clock', '/api/timer'])
        payload = self.board.form.call_args.kwargs.copy()
        payload.pop('request_id')
        self.assertNotIn('seconds', payload)
        self.assertEqual(payload['target_utc'] - payload['due_utc'], 600)
        self.args.alarm_audio.on_confirm.assert_called_once_with(payload, 7, 'zh-CN')
        self.state['reminders'] = [dict(payload, id=7, status='pending')]
        self.say('闹钟几点响')
        self.assertIn('17点50分', self.reply.call_args.args[0])

    def test_time_followup_works_after_playback_with_spoken_english(self):
        for prompt, answer in (('Set an alarm', 'for four fifty six PM'),
                               ('Alarm at four', 'at 16:56'), ('Wake me up', 'four fifty six p m')):
            with self.subTest(prompt=prompt):
                self.assertTrue(self.say(prompt, 'en-US'))
                self.now.return_value += timedelta(seconds=65)
                self.readback()
                self.assertTrue(self.say(answer, 'en-US'))
                self.assertIn('4:56 pm', self.reply.call_args.args[0])
                self.readback()
                self.assertTrue(self.say('No thanks', 'en-US'))
                self.board.form.assert_not_called()

    def test_followup_keeps_event_while_waiting_for_task(self):
        self.state.update(awaiting_task=True)
        self.assertTrue(self.say('Remind me to call Mum', 'en-US'))
        self.readback()
        self.assertTrue(self.say('Sunday at seven pm', 'en-US'))
        self.assertIn('call mum', self.reply.call_args.args[0].lower())
        self.assertIn('7:00 pm', self.reply.call_args.args[0])
        self.readback()
        self.say('Yes', 'en-US')
        self.assertEqual(self.board.form.call_args.kwargs['label'].casefold(), 'call mum')
        self.board.event.assert_not_called()

    def test_conversation_only_proposes_until_the_user_confirms(self):
        for prompt, expected, label in (
                ('我今天下午五点二十要开会，提前一分钟提醒一下', '17点19分', '开会'),
                ('对了，我周日晚上六点有个组会', '18点整', '组会'),
                ('我周日晚上六点有会', '18点整', '开会'),
                ('我周日晚上六点有个会，开会前十分钟提醒一下', '17点50分', '会议'),
                ('明天下午三点开会，帮我设个提醒', '15点整', '开会'),
                ('我下午五点半去图书馆还书', '17点30分', '还书'),
                ('我跟你说，明天下午三点开会，提醒我', '15点整', '开会'),
                ('明天下午三点开会你提醒下我', '15点整', '开会'),
                ('明天上午九点我要去图书馆还书', '9点整', '还书'),
                ('By the way, I have a team meeting on Sunday at 6 pm', '6:00 pm', 'team meeting'),
                ('I have a team meeting at half past five this afternoon', '5:30 pm', 'team meeting'),
                ('I need to call Mum at four fifty six pm', '4:56 pm', 'call Mum'),
                ('My lecture starts at 10 am tomorrow', '10:00 am', 'lecture')):
            with self.subTest(prompt=prompt):
                language = 'en-US' if prompt.isascii() else 'zh-CN'
                self.assertTrue(self.say(prompt, language))
                phrase = self.reply.call_args.args[0]
                self.assertIn(expected, phrase)
                self.assertIn(label, phrase)
                self.readback()
                self.assertTrue(self.say("No", 'en-US'))
                self.board.form.assert_not_called()

    def test_conversational_meeting_missing_time_then_separate_lead(self):
        self.assertTrue(self.say("我明天有个会"))
        self.assertIn('几点', self.reply.call_args.args[0])
        self.readback()
        self.assertTrue(self.say("下午四点"))
        self.assertIn('12月13日16点整', self.reply.call_args.args[0])
        self.readback()
        self.assertTrue(self.say("提前十分钟提醒我"))
        self.assertIn('15点50分', self.reply.call_args.args[0])
        self.assertIn('会议', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.assertTrue(self.say('确认'))
        self.assertEqual(self.board.form.call_args.kwargs['kind'], 'meeting')
        self.assertEqual(self.board.form.call_args.kwargs['due_utc'], int(datetime(2026,12,13,15,50,tzinfo=UTC).timestamp()))

    def test_no_autoscheduling_for_unrelated_conversation(self):
        for prompt in ('昨天晚上六点有个会', '我朋友明天下午三点开会', '我可能明天五点去面试',
                       '我没有明天下午六点的会议', '现在几点了以外你还会什么', '他说明早九点有个会议',
                       '我明早八点有课吗？', 'I had a meeting at 5 pm', 'Do I have a meeting on Monday?',
                       'My friend has class at 8 am', 'What is a deadline?', 'The time is 4:56 pm'):
            with self.subTest(prompt=prompt):
                self.assertFalse(self.say(prompt))
                self.assertIsNone(self.args.time_question.proposal)
        self.board.form.assert_not_called()

    def test_english_pause_before_lead_requires_fresh_readback(self):
        self.assertTrue(self.say("I have a client meeting on Sunday at 6 pm", "en-US"))
        self.readback()
        self.assertTrue(self.say("Remind me ten minutes before", "en-US"))
        self.assertIn('5:50 pm', self.reply.call_args.args[0])
        self.assertIn('client meeting', self.reply.call_args.args[0])
        self.say('Yes', 'en-US')
        self.board.form.assert_not_called()
        self.readback()
        self.say('Yes', 'en-US')
        self.assertEqual(self.board.form.call_args.kwargs["due_utc"], int(datetime(2026,12,13,17,50,tzinfo=UTC).timestamp()))

    def test_split_lead_during_rendering_stays_bound_to_original_event(self):
        for fragment in ('提前一分钟提醒一下我', '一分钟前叫我', '一分钟提醒我', '提前一分钟，提醒我一下',
                         '提前一分钟', '提醒我提前一分钟', 'remind me one minute before'):
            with self.subTest(fragment=fragment):
                self.reply.reset_mock()
                self.board.reset_mock()
                self.assertTrue(self.say('对了，我周日晚上六点有个组会'))
                q = self.args.time_question
                old = dict(q.proposal)
                q.bind_control(q.prompt, 'old')
                self.assertTrue(self.say(fragment, 'en-US' if fragment.isascii() else 'zh-CN'))
                self.assertFalse(q.queued('old'))
                self.assertEqual(q.phase, 'rendering')
                self.assertEqual(q.proposal, dict(old, due_utc=old['target_utc'] - 60))
                self.assertIn('17点59分', q.prompt)
                self.assertEqual(self.reply.call_count, 2)
                self.assertTrue(self.say('确认'))
                self.board.form.assert_not_called()
                self.readback()
                self.assertTrue(self.say('确认'))
                self.assertEqual([c.args[0] for c in self.board.form.call_args_list], ['/api/clock', '/api/timer'])
                payload = self.board.form.call_args.kwargs
                self.assertEqual(payload['label'], old['label'])
                self.assertEqual(payload['target_utc'], old['target_utc'])
                self.assertEqual(payload['due_utc'], old['target_utc'] - 60)

    def test_reminder_fragment_preserves_existing_readback_without_new_speech(self):
        self.say('我明天下午三点有个小组会议')
        q = self.args.time_question
        original = q.proposal
        q.bind_control(q.prompt, 'current')
        for text in ('提醒一下我', '提醒我', '记得提醒一下', 'remind me'):
            self.assertTrue(self.say(text))
            self.assertIs(q.proposal, original)
            self.assertEqual(q.control_id, 'current')
            self.assertEqual(q.phase, 'rendering')
        self.assertTrue(q.queued('current'))
        self.say('提醒我一下')
        q.observe('robot_speech_started', self.clock)
        self.say('提醒我')
        self.assertTrue(q.observe('robot_speech_finished', self.clock))
        self.say('记得提醒一下')
        self.assertEqual(q.phase, 'ready')
        self.reply.assert_called_once()
        self.board.form.assert_not_called()
        self.say('确认')
        self.assertEqual(self.board.form.call_args.kwargs['due_utc'], original['due_utc'])

    def test_lead_fragment_expiry_decline_and_conflict_do_not_schedule(self):
        self.assertTrue(self.say('我今天下午一点有个组会'))
        self.say('提前半小时提醒我')
        self.assertIn('过期', self.reply.call_args.args[0])
        self.assertIsNone(self.args.time_question.proposal)
        self.say('确认')
        for text in ('不要', '取消', '提前一分钟还是两分钟提醒我', '不要提前一分钟提醒我'):
            with self.subTest(text=text):
                self.say('明天下午三点开会，提前十分钟提醒我')
                self.readback()
                self.say(text)
                self.assertIsNone(self.args.time_question.proposal)
                self.say('确认')
        self.board.form.assert_not_called()

    def test_lead_replaces_previous_offset_and_same_lead_does_not_repeat(self):
        self.say('今天下午三点开会，提前十分钟提醒我')
        self.readback()
        self.say('记得提前一分钟提醒我')
        q = self.args.time_question
        self.assertIn('14点59分', q.prompt)
        self.say('一分钟前叫我')
        self.assertEqual(self.reply.call_count, 2)
        self.readback()
        self.now.return_value += timedelta(seconds=26)
        self.say('提前两分钟')
        self.assertIsNone(q.proposal)
        self.assertIn('过期', self.reply.call_args.args[0])
        self.board.form.assert_not_called()

    def test_pc_conversational_transcripts_in_both_modes_reach_the_board_once(self):
        for mode in ('daily', 'focus'):
            for turns in (('我今天下午五点半要开个会', '提前一分钟提醒我', '确认'),
                          ('I have a team meeting at half past five this afternoon', 'one minute early', 'Yes'),
                          ('我下午五点三十有个会，提前一分钟提醒一下', '确认'),
                          ('I have a meeting at 5:30 pm, remind me a minute before', 'yes')):
                with self.subTest(mode=mode, turns=turns):
                    self.board.reset_mock()
                    self.state.update(run_mode=mode, task_revision=2, stream_id='test')
                    self.board.state.return_value = self.state
                    self.args.language = 'en-US'
                    self.args.alarm_audio = Mock()
                    chat = Mock()
                    for i, text in enumerate(turns):
                        _accept_recorded_text(
                            self.board, self.args, dict(status='local_ai_transcribed', text=text, capture_device='pc'),
                            self.state, None, self.log, question=None, memory=None, previous_language='en-US',
                            reply=self.reply, accept_pc_chat=chat)
                        if i < len(turns) - 1:
                            self.board.form.assert_not_called()
                            self.readback()
                    chat.assert_not_called()
                    self.args.alarm_audio.on_confirm.assert_called_once()
                    calls = self.board.form.call_args_list
                    self.assertEqual([c.args[0] for c in calls], ['/api/clock', '/api/timer'])
                    self.assertEqual(calls[-1].kwargs['due_utc'], int(datetime(2026,12,12,17,29,tzinfo=UTC).timestamp()))

    def test_delayed_board_transcript_cannot_replace_desktop_timer_or_confirm_it(self):
        self.state.update(run_mode='focus', task_revision=2, stream_id='test')
        self.board.state.return_value = dict(self.state, recording={'seq':125, 'ready':False})
        self.say('倒计时十五秒')
        self.readback()
        for stale in ('倒计时五秒', '确认'):
            result = _accept_recorded_text(
                self.board, self.args, dict(status='local_ai_transcribed', text=stale),
                dict(self.state, recording={'seq':125, 'ready':True}), 125, self.log,
                question=None, memory=None, previous_language='zh-CN', reply=self.reply)
            self.assertIsNone(result)
        self.board.form.assert_not_called()
        self.reply.assert_called_once()
        self.say('确认')
        self.assertEqual(self.board.form.call_args.kwargs['seconds'], 15)

    def test_relative_timer_waits_for_audio_and_confirmation_even_after_slow_tts(self):
        self.say('倒计时十五秒')
        self.assertIn('确认后倒计时15秒', self.reply.call_args.args[0])
        self.say('好')
        self.board.form.assert_not_called()
        self.now.return_value += timedelta(seconds=80)
        self.readback()
        self.now.return_value += timedelta(seconds=4)
        self.say('确认')
        self.assertEqual(self.board.form.call_args.kwargs['seconds'], 15)
        self.assertFalse(self.say('确认'))
        self.assertEqual(sum(c.args[0] == '/api/timer' for c in self.board.form.call_args_list), 1)

    def test_replacement_requires_another_readback(self):
        self.say('倒计时十五秒')
        self.readback()
        self.say('不对，改成十五分钟')
        self.assertIn('15分钟', self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.say('好，开始吧')
        self.assertEqual(self.board.form.call_args.kwargs['seconds'], 900)

    def test_decline_does_not_cancel_a_previous_alarm(self):
        self.state['reminders'] = [{'status':'pending', 'id':2, 'remaining_seconds':110}]
        for text in ('取消', '不对', '取消闹钟', 'no', 'cancel it', 'No thanks'):
            self.say('Set a timer for two minutes and thirty seconds', 'en-US')
            self.assertIn('2 minutes and 30 seconds', self.reply.call_args.args[0])
            self.readback()
            self.assertTrue(self.say(text))
            self.assertIsNone(self.args.time_question.proposal)
            self.board.form.assert_not_called()

    def test_clock_correction_preserves_meeting_day_and_lead(self):
        self.say('明天下午一点开会，提前十分钟提醒我')
        self.readback()
        self.say('改成下午两点半')
        for part in ('12月13日14点30分', '提前10分钟', '14点20分'):
            self.assertIn(part, self.reply.call_args.args[0])
        self.board.form.assert_not_called()
        self.readback()
        self.say('确认')
        self.assertEqual(self.board.form.call_args.kwargs['due_utc'],
                         int(datetime(2026,12,13,14,20,tzinfo=UTC).timestamp()))

    def test_english_duration_correction_and_stale_playback(self):
        self.say('Set a timer for 12 seconds', 'en-US')
        q = self.args.time_question
        q.bind_control(self.reply.call_args.args[0], 'new')
        self.assertFalse(q.queued('old'))
        q.observe('robot_speech_started', self.clock)
        self.assertFalse(q.observe('robot_speech_finished', self.clock))
        self.say('yes', 'en-US')
        self.board.form.assert_not_called()
        self.readback()
        self.say('No, make it one minute and twenty seconds', 'en-US')
        self.assertIn('1 minute and 20 seconds', self.reply.call_args.args[0])
        self.readback()
        self.say('yes', 'en-US')
        self.assertEqual(self.board.form.call_args.kwargs['seconds'], 80)

    def test_question_or_late_yes_cannot_confirm_timer(self):
        for response in ('可以吗？', '确认吗', 'Yes?'):
            self.say('倒计时五秒')
            self.readback()
            self.say(response)
            self.board.form.assert_not_called()
        self.say('倒计时五秒')
        self.readback()
        self.now.return_value += timedelta(seconds=26)
        self.say('好')
        self.board.form.assert_not_called()

    def test_standalone_permission_is_not_lost_as_polite_request_prefix(self):
        for reply in ('可以。', '可以的', '可以呀！'):
            self.say('可以帮我倒计时十五秒吗？')
            self.readback()
            self.assertTrue(self.say(reply))
            self.assertEqual(self.board.form.call_args.kwargs['seconds'], 15)
            self.board.form.reset_mock()

    def test_readback_of_lead_time_and_expiry_during_confirmation(self):
        self.say('今天下午一点开会，提前十分钟提醒我')
        prompt = self.reply.call_args.args[0]
        for detail in ('13点整','提前10分钟','12点50分'):
            self.assertIn(detail, prompt)
        self.readback()
        self.now.return_value += timedelta(minutes=16)
        self.say('确定')
        self.board.form.assert_not_called()
        self.assertIn('过期', self.reply.call_args.args[0])

    def test_interrupted_or_unrelated_readback_never_obtains_consent(self):
        for signal in ('alarm_stopped','robot_speech_cancelled','speech_error','wake_event','reminder_due'):
            self.say('倒计时十五秒')
            self.readback()
            self.args.time_question.observe(signal, self.clock)
            self.say('好')
            self.board.form.assert_not_called()
        self.say('倒计时十五秒')
        self.readback()
        self.say('确认一下现在几点了')
        self.say('是的')
        self.board.form.assert_not_called()

    def test_remaining_time_never_rounds_to_next_minute_or_hour(self):
        self.state['reminders'] = [{'id': 3, 'status': 'pending', 'remaining_seconds': 3661}]
        self.say('倒计时还有多少时间')
        self.assertIn('1小时1分钟1秒', self.reply.call_args.args[0])
        self.state['reminders'][0]['remaining_seconds'] = 61
        self.say('How much time is left?', 'en-US')
        self.assertIn('1 minute and 1 second', self.reply.call_args.args[0])

    def test_goodbye_discards_pending_followup_not_existing_alarms(self):
        self.assertTrue(self.say('设个闹钟'))
        self.assertTrue(self.say('算了不和你说话了'))
        self.assertFalse(self.say('明早八点'))
        self.assertEqual(self.board.form.call_count,1)
        self.assertEqual(self.board.form.call_args.kwargs['action'],'exit')
        self.board.event.assert_not_called()
        self.assertTrue(self.say('设个闹钟'))
        self.now.return_value = self.clock+timedelta(seconds=61)
        self.assertFalse(self.say('明早八点'))

    def test_no_false_success_or_duplicate_on_timeout(self):
        self.board.form.side_effect = RobotError('robot_unreachable')
        self.assertTrue(self.say('倒计时十秒'))
        self.readback()
        self.say('确认')
        self.board.form.assert_called_once()
        self.assertIn('没能确认', self.reply.call_args.args[0])
        self.assertEqual(self.log.call_args.args[0],'timer_unconfirmed')

    def test_count_from_five_reaches_real_timer_route_after_confirmation(self):
        for text in ('count from 5', 'Count from five.', 'Count down from 5 to zero.',
                     'Can you count backwards from five?', '倒数五秒', '从五开始倒数'):
            with self.subTest(text=text):
                self.board.reset_mock()
                language = 'en-US' if text.isascii() else 'zh-CN'
                self.assertTrue(self.say(text, language))
                self.assertEqual(self.args.time_question.proposal['seconds'], 5)
                self.assertIn('5 seconds' if text.isascii() else '5秒', self.reply.call_args.args[0])
                self.board.form.assert_not_called()
                self.readback()
                self.say('Yes', 'en-US')
                self.board.form.assert_called_once()
                self.assertEqual(self.board.form.call_args.args[0], '/api/timer')
                self.assertEqual(self.board.form.call_args.kwargs['seconds'], 5)
                self.assertEqual(self.log.call_args.args[0], 'timer_created')
                self.assertEqual(self.log.call_args.kwargs['id'], 7)

    def test_timer_needs_an_actual_receipt(self):
        self.board.form.return_value = {'ok': True}
        self.assertTrue(self.say('count from 5', 'en-US'))
        self.readback()
        self.say('yes', 'en-US')
        self.board.form.assert_called_once()
        self.assertIn("couldn't confirm", self.reply.call_args.args[0])
        self.assertEqual(self.log.call_args.args[0], 'timer_unconfirmed')

    def test_no_commands_from_ordinary_chat(self):
        for text in ('我没让你设置闹钟', '我朋友说十分钟后提醒我', 'How do timers work?', '跟我聊一会儿', '为什么天空是蓝色的？',
                     'Count from five to ten', 'How do I count from five?', 'Count the apples', '不要倒数五秒'):
            self.assertFalse(self.say(text),text)
        self.board.form.assert_not_called()
        self.board.event.assert_not_called()
