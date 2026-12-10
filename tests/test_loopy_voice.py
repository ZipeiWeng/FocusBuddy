from datetime import UTC, datetime
import io
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import wave

from data_fusion.loopy_dialogue import ChatTurnBuffer
from data_fusion.loopy_sensevoice import LoopySenseVoiceTranscriber
from data_fusion.loopy_voice import (LoopyTranscriber, PCWakeListener, canonical_robot_command,
                                    is_conversation_end, is_focus_check_request, is_focus_goal_filler,
                                    is_mode_status_request, parse_focus_reply,
                                    parse_focus_start_goal, parse_reminder_control, parse_timer,
                                    spoken_reminder_plan, split_wake_word)
from scripts.run_loopy import _pc_speech_pending, _reply_voice_busy, _route_spoken_control


class LoopyVoiceTest(unittest.TestCase):
    now = datetime(2026, 12, 10, 3, tzinfo=UTC)

    def test_missing_time_does_not_replace_clear_alarm_intent_with_second_language(self):
        recognizer = object.__new__(LoopyTranscriber)
        recognizer._transcriber = Mock()
        for text in ("设个闹钟", "开始计时", "Set an alarm", "Set a countdown"):
            with self.subTest(text=text):
                recognizer._transcriber.reset_mock()
                first = dict(speech_detected=True, text=text, quality={'audio_duration_seconds': 1.5})
                recognizer._transcriber.transcribe.return_value = first
                self.assertIs(recognizer._transcribe_whisper(b'', 'auto'), first)
                recognizer._transcriber.transcribe.assert_called_once()

    def test_mode_questions_are_clear_bilingual_intents_not_attention_checks(self):
        for text in ("What mode are you in?", "Are you in focus mode?", "Am I in focus mode?",
                     "Are we focusing?", "Hey Loopy, which mode are we in right now?",
                     "What's your current status?", "Is focus mode still on?", "Am I in daily mode now?",
                     "Loopy, what model are you in?", "Could you tell me what mode you are in?",
                     "你现在是什么模式？", "现在是专注状态吗", "Loopy，你在什么模式呀？",
                     "你現在是什麼狀態？", "现在是专住模试吗？", "你现在处于什么状态？",
                     "请问，现在是专注模式还是日常模式？", "你是不是在专注模式？",
                     "开启专注模式了吗？", "专注模式开着吗？", "我们 现在 是 日常 模式 吗？"):
            with self.subTest(text=text):
                self.assertTrue(is_mode_status_request(text))
                self.assertTrue(LoopyTranscriber._clear_intent(text))
                self.assertFalse(is_focus_check_request(text))
                self.assertIsNone(parse_focus_start_goal(text))
                self.assertNotIn(canonical_robot_command(text), ("我要工作了", "结束专注"))

    def test_mode_query_does_not_claim_controls_or_general_chat(self):
        for text in ("Start focus mode", "Loopy, end focus mode", "Please turn off focus mode.",
                     "开启专注模式", "切换到专注模式", "关闭专注模式", "回到日常模式",
                     "开启专注模式，我要写论文", "我在专注模式", "你在专注吗",
                     "What is focus mode?", "What mood are you in?", "What model are you?",
                     "Show me what mode you are in on the diagram.", "Are we focusing on work?",
                     "Am I distracted?", "Am I on task?", "我在分心吗？", "检查一下我有没有分心",
                     "现在这个模式怎么样？", "What mode are you in? Start focus mode.", "Loopy", ""):
            with self.subTest(text=text):
                self.assertFalse(is_mode_status_request(text))

    def test_chat_waits_for_two_seconds_and_joins_speech_after_endpoint(self):
        turn = ChatTurnBuffer()
        turn.begin_speech()
        turn.end_speech(1.)
        turn.append('I am writing', 'en-US', 1.5)
        self.assertIsNone(turn.take_ready(2.99))
        turn.begin_speech()
        self.assertIsNone(turn.take_ready(9.))
        turn.end_speech(10.)
        turn.finish_input(10.5, keep_speech_end=True)
        turn.append('an IoT report.', 'en-US', 11.)
        self.assertIsNone(turn.take_ready(11.99))
        revision, text, language = turn.take_ready(12.)
        self.assertEqual((text, language), ('I am writing an IoT report.', 'en-US'))
        self.assertIsNone(turn.take_ready(13.))
        turn.committed(revision)
        self.assertFalse(turn.text)

    def test_continuation_invalidates_an_existing_reply_and_keeps_user_context(self):
        turn = ChatTurnBuffer()
        turn.append('Tell me about sensors', 'en-US', 1.)
        old_revision, _, _ = turn.take_ready(3.)
        turn.begin_speech()
        self.assertNotEqual(turn.revision, old_revision)
        turn.committed(old_revision)
        self.assertEqual(turn.text, 'Tell me about sensors')
        turn.end_speech(4.)
        turn.append('especially infrared ones', 'en-US', 5.)
        fresh_revision, text, _ = turn.take_ready(6.)
        self.assertEqual(text, 'Tell me about sensors especially infrared ones')
        turn.committed(fresh_revision)
        self.assertFalse(turn.text)

    def test_half_second_is_the_turn_endpoint_and_not_an_idle_timeout(self):
        turn = ChatTurnBuffer(quiet_seconds=.5)
        turn.end_speech(20.)
        turn.append('Hi Loopy', 'en-US', 20.42)
        self.assertIsNone(turn.take_ready(20.499))
        revision, _, _ = turn.take_ready(20.5)
        self.assertEqual(revision, turn.revision)
        self.assertEqual(turn.text, 'Hi Loopy')

    def test_pending_board_clip_only_blocks_playback_for_an_accepted_turn(self):
        state = {'input_open': True, 'audio': {'recording': True, 'speech_vad': True}}
        pc_window = {'done': True, 'listening': True, 'result': None}
        microphone = SimpleNamespace(speech_in_progress=False)
        self.assertTrue(_reply_voice_busy(state, pc_window, microphone))
        self.assertFalse(_reply_voice_busy(state, pc_window, microphone, preparing=True))
        self.assertFalse(_reply_voice_busy(state, None, None, preparing=True))

        pc_window['done'] = False
        microphone.speech_in_progress = True
        self.assertTrue(_reply_voice_busy(state, pc_window, microphone, preparing=True))
        microphone.speech_in_progress = False
        pc_window['result'] = {'transcription': {'speech_detected': True}}
        self.assertTrue(_reply_voice_busy(state, pc_window, microphone, preparing=True))
        self.assertTrue(_reply_voice_busy(state, pc_window, microphone))

    def test_board_timeout_must_not_discard_speech_waiting_for_native_tail(self):
        # poll() already consumed the desktop result. The PC listener no
        # longer reports speech while the board finishes its separate clip.
        mic = SimpleNamespace(speech_in_progress=False)
        slot = dict(done=False, listening=True, result=None)
        self.assertFalse(_pc_speech_pending(None, None))
        self.assertFalse(_pc_speech_pending(slot, mic))
        slot['result'] = dict(transcription=dict(speech_detected=False))
        self.assertFalse(_pc_speech_pending(slot, mic))
        slot['result'] = dict(transcription=dict(speech_detected=True))
        self.assertTrue(_pc_speech_pending(slot, mic))
        slot['done'] = True
        self.assertFalse(_pc_speech_pending(slot, mic))
        slot.update(done=False, listening=False)
        self.assertFalse(_pc_speech_pending(slot, mic))

    def test_direct_bilingual_goodbye_stops_input_without_sending_prompt(self):
        for text in ('拜拜！', 'Loopy，不和你聊了', 'Goodbye!', 'Hey Loopy, stop chatting.'):
            with self.subTest(text=text):
                client, reply, close = Mock(), Mock(), Mock()
                self.assertTrue(is_conversation_end(text))
                self.assertTrue(_route_spoken_control(client, Mock(), {}, text, Mock(), language='en-US',
                                                      reply=reply, on_conversation_end=close))
                self.assertEqual(client.form.call_args.args, ('/api/mic/test',))
                self.assertEqual(client.form.call_args.kwargs['action'], 'exit')
                reply.assert_not_called()
                close.assert_called_once()
        self.assertFalse(is_conversation_end('How do you say goodbye?'))
        self.assertFalse(is_conversation_end('帮我念「拜拜」这两个字'))

    def test_board_microphone_without_vad_cannot_hold_the_reply(self):
        from scripts.run_loopy import _active_reply_recording

        state = {'input_open': True, 'audio': {'recording': True, 'rms': 1.}}
        self.assertFalse(_active_reply_recording(state))
        state['audio'].update(speech_detected=True, speech_vad=True)
        self.assertTrue(_active_reply_recording(state))
        state['audio']['recording'] = False
        self.assertFalse(_active_reply_recording(state))

    def test_anchored_wake_word_keeps_the_command(self):
        self.assertEqual(split_wake_word("Hey Loopy, 开启专注模式"), (True, "开启专注模式"))
        self.assertEqual(split_wake_word("Loopy我要工作了"), (True, "我要工作了"))
        self.assertEqual(split_wake_word("Loopy!"), (True, ""))
        self.assertEqual(split_wake_word("This is Loopy."), (False, "This is Loopy."))
        self.assertEqual(split_wake_word("Loopying"), (False, "Loopying"))

    def test_control_aliases_match_the_firmware_text_without_guessing_intent(self):
        self.assertEqual(canonical_robot_command("我要工作了。"), "我要工作了")
        self.assertEqual(canonical_robot_command("Hey Loopy, please start focus mode."), "我要工作了")
        self.assertEqual(canonical_robot_command("Switch to wake mode!"), "唤醒模式")
        self.assertEqual(canonical_robot_command("I'm working on a report."), "I'm working on a report.")

    def test_spoken_focus_exit_uses_local_control_even_during_clarification(self):
        from data_fusion.loopy_bridge import ActivityCheck
        from scripts.run_loopy import _accept_recorded_text

        for text, language in (('Loopy，退出专注模式。', 'zh-CN'), ('Exit focus mode, please.', 'en-US')):
            with self.subTest(text=text):
                client, log, clear, reply = Mock(), Mock(), Mock(), Mock()
                state = {'stream_id': 1, 'task_revision': 3, 'run_mode': 'focus',
                         'recording': {'seq': 8}, 'presence': 'present', 'context': 'activity',
                         'evidence': 'pending', 'evidence_fresh': True}
                client.state.return_value = state
                decoded = {'status': 'local_ai_transcribed', 'text': text, 'detected_language': language}
                question = ActivityCheck('activity', {}, 'test', time.monotonic() + 3., phase='answered', sequence=8)
                _accept_recorded_text(client, Mock(), decoded, state, 8, log, question=question,
                                      memory=Mock(), previous_language=language, reply=reply, action_taken=clear)
                client.event.assert_called_once_with('focus_end')
                client.form.assert_called_once_with('/api/mic/ack', seq=8)
                client.voice_text.assert_not_called()
                reply.assert_not_called()
                clear.assert_called_once()
                self.assertEqual(question.phase, 'closed')
                log.assert_called_once_with('focus_ended_by_voice', seq=8, language=language)
        self.assertEqual(canonical_robot_command('怎么退出专注模式？'), '怎么退出专注模式？')

    def test_confirmed_desktop_conversation_does_not_depend_on_board_microphone_admission(self):
        from data_fusion.loopy_robot import RobotError
        from scripts.run_loopy import _accept_recorded_text

        client = Mock()
        state = {'stream_id': 1, 'task_revision': 3, 'run_mode': 'daily'}
        client.state.return_value = state
        client.form.side_effect = RobotError('device capture busy', status=409)
        accepted = Mock(return_value=True)
        decoded = {'status': 'local_ai_transcribed', 'text': 'Why is the sky blue?', 'detected_language': 'en-US'}
        language = _accept_recorded_text(client, Mock(), decoded, state, None, Mock(), question=None,
                                         memory=Mock(), previous_language='en-US', reply=Mock(), accept_pc_chat=accepted)
        self.assertEqual(language, 'en-US')
        accepted.assert_called_once_with(state, decoded['text'], 'en-US')
        accepted.reset_mock(return_value=True)
        accepted.return_value = False
        with self.assertRaises(RobotError):
            _accept_recorded_text(client, Mock(), decoded, state, None, Mock(), question=None, memory=Mock(),
                                  previous_language='en-US', reply=Mock(), accept_pc_chat=accepted)

    def test_explicit_focus_start_can_include_a_goal_in_either_language(self):
        self.assertEqual(parse_focus_start_goal("Loopy, start focus mode to write the IoT report."),
                         "write the IoT report")
        self.assertEqual(parse_focus_start_goal("开启专注模式，我要改 ESP32 固件"), "我要改 ESP32 固件")
        self.assertIsNone(parse_focus_start_goal("Should I start focus mode to write the report?"))
        self.assertIsNone(parse_focus_start_goal("start focus mode"))

    def test_only_filler_does_not_set_a_focus_goal(self):
        from scripts.run_loopy import _accept_recorded_text

        for text in ('呃…', '嗯，啊', 'Um, uh.', 'hmm'):
            self.assertTrue(is_focus_goal_filler(text))
            self.assertIsNone(parse_focus_start_goal(f'开启专注模式，{text}'))
        for text in ('写文案', 'Coding', '嗯，写论文'):
            self.assertFalse(is_focus_goal_filler(text))
        client, log = Mock(), Mock()
        state = {'stream_id': 8, 'task_revision': 10, 'awaiting_task': True, 'recording': {'seq': 3}}
        client.state.return_value = state
        self.assertIsNone(_accept_recorded_text(
            client, Mock(), {'status': 'local_ai_transcribed', 'text': '呃', 'detected_language': 'zh-CN'},
            state, 3, log, question=None, memory=Mock(), previous_language='en-US', reply=Mock(),
        ))
        client.form.assert_called_once_with('/api/mic/ack', seq=3)
        client.voice_text.assert_not_called()

    def test_spoken_reminder_control_in_both_languages(self):
        examples = {"Hey Loopy, stop the alarm.": ("stop", None), "请关掉闹钟。": ("stop", None),
                    "How much time is left on my timer?": ("query", None), "计时器还剩多久": ("query", None),
                    "Cancel the reminder number three.": ("cancel", 3), "取消三号提醒": ("cancel", 3),
                    "Cancel all timers please.": ("cancel_all", None), "取消所有提醒": ("cancel_all", None)}
        for sentence, expected in examples.items():
            with self.subTest(sentence=sentence):
                self.assertEqual(parse_reminder_control(sentence), expected)
        for sentence in ("Don't cancel my timer.", "Should I cancel the alarm?", "取消所有三号提醒",
                         "Cancel alarm number zero.", "Cancel timer number 4.5.", "I said stop the alarm"):
            with self.subTest(sentence=sentence):
                self.assertIsNone(parse_reminder_control(sentence))

    def test_cancel_never_guesses_among_multiple_pending_reminders(self):
        reminders = [{"id": 7, "status": "pending", "remaining_seconds": 93},
                     {"id": 9, "status": "pending", "remaining_seconds": 15},
                     {"id": 5, "status": "fired", "remaining_seconds": -12}]
        ids, message = spoken_reminder_plan(("query", None), reminders, language="en-US")
        self.assertEqual(ids, ())
        self.assertIn("Reminder 9", message)
        self.assertIn("15 seconds", message)
        self.assertEqual(spoken_reminder_plan(("cancel", None), reminders, language="zh-CN")[0], ())
        self.assertEqual(spoken_reminder_plan(("cancel", 7), reminders, language="zh-CN")[0], (7,))
        self.assertEqual(spoken_reminder_plan(("cancel", 5), reminders, language="en-US")[0], ())
        self.assertEqual(spoken_reminder_plan(("cancel_all", None), reminders, language="en-US")[0], (7, 9))

    def test_bridge_handles_reminder_controls_without_chat_or_hardware(self):
        client, log, reply = Mock(), Mock(), Mock()
        args = SimpleNamespace(zone="Europe/London", clear_arm=False)
        state = {"run_mode": "focus", "reminders": [{"id": 9, "status": "pending", "remaining_seconds": 15}]}
        self.assertTrue(_route_spoken_control(client, args, state, "取消九号提醒", log, language="zh-CN", reply=reply))
        self.assertEqual(client.form.call_args.args, ("/api/timer/cancel",))
        self.assertEqual(client.form.call_args.kwargs["id"], 9)
        reply.assert_called_once_with("那条提醒取消啦。", "zh-CN", state)
        client.reset_mock()
        self.assertFalse(_route_spoken_control(client, args, state | {"alarm_active": True},
                                               "cancel all reminders", log, language="en-US", reply=reply))
        self.assertTrue(_route_spoken_control(client, args, state | {"alarm_active": True},
                                              "Loopy, stop the alarm", log, language="en-US", reply=reply))
        client.event.assert_called_once_with("alarm_stop")
        client.form.assert_not_called()
        self.assertTrue(_route_spoken_control(client, args, state, "start focus mode to read this report", log,
                                              language="en-US", reply=reply))
        self.assertEqual(client.event.call_args.args, ("focus_start",))
        self.assertEqual(client.event.call_args.kwargs["task"], "read this report")

    def test_relative_requests_in_both_languages(self):
        examples = {"帮我计个时，2个小时以后叫我": 7200, "计时15分钟": 900, "计时一个半小时": 5400,
                    "幫我計時五分鐘": 300, "提醒我两小时三十分钟以后": 9000,
                    "Set a timer for fifteen minutes.": 900, "Set a five-minute timer": 300,
                    "Remind me to stretch in two hours and five minutes": 7500,
                    "Set a timer for five minutes, my old timer was one minute": 300}
        for sentence, expected in examples.items():
            with self.subTest(sentence=sentence):
                result = parse_timer(sentence, now=self.now)
                self.assertEqual(result["seconds"], expected)
                self.assertNotIn("due_utc", result)

    def test_calendar_dates_both_languages_and_lead_time(self):
        wake = parse_timer("明天早上8点叫我", now=self.now)
        self.assertEqual(wake["kind"], "wake")
        self.assertEqual(wake["due_utc"], int(datetime(2026, 12, 11, 8, tzinfo=UTC).timestamp()))
        for text in ("8号晚上6点我要开会，提前十分钟提醒我",
                     "Meeting on the 8th at 6 pm, remind me ten minutes before",
                     "Remind me ten minutes before the meeting on January 8 at 6 pm",
                     "Remind me ten minutes before the meeting on 8 January at 6 pm"):
            with self.subTest(text=text):
                target = int(datetime(2027, 1, 8, 18, tzinfo=UTC).timestamp())
                reminder = parse_timer(text, now=self.now)
                self.assertEqual(reminder["kind"], "meeting")
                self.assertEqual(reminder["target_utc"], target)
                self.assertEqual(reminder["due_utc"], target - 600)

    def test_fractional_hour_survives_request_and_clock_parsing(self):
        examples = {"Loopy, 两个半小时以后叫醒我": 9000,
                    "Loopy, wake me up in two and a half hours": 9000,
                    "Set a timer for two hours and a half": 9000,
                    "Set a timer for two hours and half an hour": 9000,
                    "Set a timer for two and a half hours and ten minutes": 9600,
                    "Set a two and a half hour timer": 9000,
                    "Wake me up in an hour and a half": 5400,
                    "Wake me up in half an hour": 1800}
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(parse_timer(text, now=self.now)["seconds"], expected)
        meeting = parse_timer("八点开会，提前一个半小时提醒我", now=self.now)
        self.assertEqual(meeting["target_utc"] - meeting["due_utc"], 5400)

    def test_timer_does_not_infer_a_request_from_casual_or_negated_speech(self):
        for text in ("An hour would be nice", "What's my alarm?", "Don't remind me in ten minutes", "别提醒我明早八点"):
            self.assertIsNone(parse_timer(text, now=self.now))
        for text in ("set a timer", "set a timer for 8 days", "set a timer for -5 minutes", "tomorrow call me", "明天叫我"):
            with self.subTest(text=text):
                if text == "tomorrow call me":
                    self.assertIsNone(parse_timer(text, now=self.now))
                else:
                    with self.assertRaises(ValueError):
                        parse_timer(text, now=self.now)
        for text in ("set a timer for two or three hours", "计时5或10分钟", "Wake me up at 6:30 or 7:00"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "ambiguous_reminder_time"):
                parse_timer(text, now=self.now)

    def test_daylight_saving_and_past_dates_are_checked(self):
        summer = parse_timer("Wake me tomorrow at 8 am", now=datetime(2026, 7, 9, tzinfo=UTC))
        self.assertEqual(summer["due_utc"], int(datetime(2026, 7, 10, 7, tzinfo=UTC).timestamp()))
        for text in ("Remind me on 2027-03-28 at 1:30 am", "Remind me on 2027-10-31 at 1:30 am"):
            with self.assertRaisesRegex(ValueError, "ambiguous_or_nonexistent"):
                parse_timer(text, now=self.now)
        with self.assertRaisesRegex(ValueError, "future"):
            parse_timer("今天凌晨1点叫我", now=self.now)

    def test_feedback_requires_explicit_relation_and_can_abstain(self):
        self.assertEqual(parse_focus_reply("是的，和工作有关，我正在查接口文档。"), "work_related")
        self.assertEqual(parse_focus_reply("不相关，我刚才在摸鱼。"), "possibly_unrelated")
        self.assertEqual(parse_focus_reply("Yes, I'm reading the ESP32 docs."), "work_related")
        self.assertEqual(parse_focus_reply("No, I was on YouTube."), "possibly_unrelated")
        for text in ("我在看视频", "我不确定，可能跟工作有关", "跟工作有关，但我刚才分心了", "不是和工作有关"):
            self.assertIsNone(parse_focus_reply(text))

    def test_feedback_abstains_on_negated_distraction_and_alternatives(self):
        for text in ("我不是在摸鱼", "我没有分心", "我不是分心了", "no I am not distracted",
                     "I am not off-task", "yes or no", "有关还是无关", "对或者不对",
                     "no, it is work related", "yes, it is not work related"):
            with self.subTest(text=text):
                self.assertIsNone(parse_focus_reply(text))

    def test_focus_reply_understands_spoken_confirmation_with_an_explanation(self):
        for text in ("对呀，我在找素材。", "是啊我在查接口", "没错，我在写代码。", "有关系啊！", "嗯嗯，是有关的。",
                     "Yeah, I'm checking the camera manual.", "Yep. I need the pinout."):
            with self.subTest(text=text):
                self.assertEqual(parse_focus_reply(text), "work_related")
                self.assertIsNone(parse_focus_reply(text, allow_relative_answers=False))
        for text in ("不是呀，我在看电影。", "不相关啊我只是休息一下", "没关系，我在追剧。", "嗯，这个不相关。",
                     "Nope, just watching a film.", "No, it's a personal message."):
            with self.subTest(text=text):
                self.assertEqual(parse_focus_reply(text), "possibly_unrelated")
                self.assertIsNone(parse_focus_reply(text, allow_relative_answers=False))

    def test_explicit_project_relation_works_on_either_question(self):
        for text in ("这 个 也 和 本 次 任 务 有 关 。", "跟我正在做的项目是相关的",
                     "这个是用于我的工作的。", "我会用来做我的项目", "这是我当前任务的一部分",
                     "Loopy, it ’ s part of this project.", "That's related to my current task.",
                     "I’m using this for my project.", "It's for work.", "我在为我的项目查资料。"):
            for relative in (True, False):
                with self.subTest(text=text, relative=relative):
                    self.assertEqual(parse_focus_reply(text, allow_relative_answers=relative), "work_related")
        for text in ("不，这个也和本次工作没关系。", "和 我 的 任 务 不 相 关", "跟这次的项目没有什么关系",
                     "这与我的工作完全无关", "It isn’t part of this project.", "This is unrelated to my project.",
                     "It has nothing to do with my current task.", "No, it's not for my work."):
            for relative in (True, False):
                with self.subTest(text=text, relative=relative):
                    self.assertEqual(parse_focus_reply(text, allow_relative_answers=relative), "possibly_unrelated")

    def test_focus_reply_refuses_contradictions_echoes_and_incomplete_phrases(self):
        for text in ("对啊，其实跟这次的项目无关。", "不是的，我是用于我的项目的", "这个和工作有关吗？",
                     "不，这跟本次任务有关。", "对，这和我的工作没啥关系",
                     "是 的 我 在", "是啊，因为", "我不知道和这个任务有没有关系", "不知道，和工作有关。",
                     "我在看一个教程", "这是我的项目", "你是说和本次工作相关？", "Yes, because",
                     "No idea.", "This might be part of my project.", "Is this part of your task too?",
                     "Yeah, it's unrelated to this project.", "No, I’m using this for work.",
                     "Yeah, actually, no.", "I don't know if it is work related.", "I’m looking at a video.",
                     "I'm not using it for my project.", "I don't need this for work.", "嗯，我在看教程。"):
            for relative in (True, False):
                with self.subTest(text=text, relative=relative):
                    self.assertIsNone(parse_focus_reply(text, allow_relative_answers=relative))

    def test_wrapper_uses_whispers_english_language_without_changing_voice_style(self):
        decoder = Mock()
        transcriber = LoopyTranscriber(decoder)
        self.assertIs(transcriber.transcribe(b"wave", language="en-GB"), decoder.transcribe.return_value)
        decoder.transcribe.assert_called_once_with(b"wave", speech_detected=True, language="en-US")
        transcriber.transcribe(b"wave")
        decoder.transcribe.assert_called_with(b"wave", speech_detected=True, language="auto")

    def test_sensevoice_is_used_for_confirmed_speech_but_not_wake_or_barge_in(self):
        whisper = Mock()
        sensevoice = Mock()
        accepted = {"status": "local_ai_transcribed", "text": "Camera", "detected_language": "en-US"}
        sensevoice.transcribe.return_value = accepted
        transcriber = LoopyTranscriber(whisper, sensevoice=sensevoice)
        self.assertIs(transcriber.transcribe(b"wave"), accepted)
        whisper.transcribe.assert_not_called()
        transcriber.transcribe_wake(b"wave")
        transcriber.transcribe_interruption(b"wave")
        self.assertEqual(sensevoice.transcribe.call_count, 1)
        self.assertEqual(whisper.transcribe.call_count, 2)

    def test_sensevoice_requests_whisper_fallback_when_unclear_but_not_on_silence(self):
        whisper = Mock()
        whisper.transcribe.return_value = {"status": "local_ai_transcribed", "text": "Camera"}
        sensevoice = Mock()
        silence = {"status": "unheard", "capture_status": "no_speech", "reason": "local_vad_no_speech"}
        sensevoice.transcribe.side_effect = [
            silence, {"status": "unheard", "reason": "local_language_unsupported"},
        ]
        transcriber = LoopyTranscriber(whisper, sensevoice=sensevoice)
        self.assertIs(transcriber.transcribe(b"wave"), silence)
        whisper.transcribe.assert_not_called()
        result = transcriber.transcribe(b"wave")
        self.assertEqual(result["text"], "Camera")
        self.assertEqual(result["local_asr_fallback_reason"], "local_language_unsupported")
        whisper.transcribe.assert_called_once_with(b"wave", speech_detected=True, language="auto")

    def test_sensevoice_vad_gate_and_bilingual_metadata(self):
        pcm = io.BytesIO()
        with wave.open(pcm, "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(16000))
        recognizer = Mock()
        output = recognizer.create_stream.return_value
        recognizer.reset_mock()
        vad = Mock(side_effect=[[], [{"start": 0, "end": 4000}]] * 4)
        backend = LoopySenseVoiceTranscriber(None, None, recognizer=recognizer, speech_spans=vad)
        for text, language, event, expected_locale in [
            ("camera", "<|en|>", "<|Speech|>", "en-US"),
            ("相机", "<|zh|>", "<|Speech|>", "zh-CN"),
            ("다음", "<|ko|>", "<|Speech|>", None),
            ("camera", "<|en|>", "<|Music|>", None),
        ]:
            with self.subTest(text=text, event=event):
                recognizer.reset_mock()
                output.result = SimpleNamespace(text=text, lang=language, event=event)
                self.assertEqual(backend.transcribe(pcm.getvalue())["capture_status"], "no_speech")
                recognizer.decode_stream.assert_not_called()
                result = backend.transcribe(pcm.getvalue())
                self.assertIsNone(result["confidence"])
                self.assertEqual(result.get("detected_language"), expected_locale)
                self.assertEqual(result["text"], text if expected_locale else "")

    def test_bilingual_check_recovers_a_clear_mandarin_command_from_short_audio(self):
        decoder = Mock()
        first = {"status": "local_ai_transcribed", "text": "Okay, focus.", "speech_detected": True,
                 "detected_language": "en-US", "quality": {"audio_duration_seconds": 2.1}}
        mandarin = {"status": "local_ai_transcribed", "text": "开启专注模式",
                    "quality": {"min_avg_logprob": -.28}}
        decoder.transcribe.side_effect = [first, mandarin]
        result = LoopyTranscriber(decoder).transcribe(b"wave")
        self.assertEqual(result["detected_language"], "zh-CN")
        self.assertEqual(result["text"], "开启专注模式")
        decoder.transcribe.assert_called_with(b"wave", speech_detected=True, language="zh-CN")

    def test_bilingual_check_cannot_promote_a_weak_alternate_command(self):
        decoder = Mock()
        first = {"status": "local_ai_transcribed", "text": "Hi, how are you?", "speech_detected": True,
                 "detected_language": "en-US", "quality": {"audio_duration_seconds": 2.1}}
        decoder.transcribe.side_effect = [first, {"status": "local_ai_transcribed", "text": "开启专注模式",
                                                 "quality": {"min_avg_logprob": -.74}}]
        self.assertIs(LoopyTranscriber(decoder).transcribe(b"wave"), first)

    def test_short_exact_name_uses_one_fast_offline_pass(self):
        decoder = Mock()
        decoder.transcribe.return_value = {"status": "local_ai_transcribed", "text": "Loopy!"}
        decoded = LoopyTranscriber(decoder).transcribe_wake(b"wave", duration=.8)
        self.assertEqual(decoded["detected_language"], "en-US")
        decoder.transcribe.assert_called_once_with(b"wave", speech_detected=True, language="en-US", fast=True)

    def test_wake_and_command_keep_the_multilingual_decode(self):
        decoder = Mock()
        decoder.transcribe.side_effect = [
            {"status": "local_ai_transcribed", "text": "Loopy, hi"},
            {"status": "local_ai_transcribed", "text": "Loopy，帮我计时", "detected_language": "zh-CN"},
        ]
        decoded = LoopyTranscriber(decoder).transcribe_wake(b"wave", duration=1.5)
        self.assertEqual(split_wake_word(decoded["text"]), (True, "帮我计时"))
        decoder.transcribe.assert_called_with(b"wave", speech_detected=True, language="auto", fast=True)

    def test_board_wake_matches_only_the_pending_candidate_in_its_context(self):
        from scripts.run_loopy import _wake_recording_matches

        captured = {"stream_id": 10, "task_revision": 3, "recording": {
            "seq": 12, "ready": True, "wake_candidate": True,
        }}
        self.assertTrue(_wake_recording_matches(captured, captured, 12))
        self.assertFalse(_wake_recording_matches(captured, captured, 11))
        self.assertFalse(_wake_recording_matches(captured | {"stream_id": 11}, captured, 12))
        for field in ("ready", "wake_candidate"):
            recording = captured["recording"] | {field: False}
            self.assertFalse(_wake_recording_matches(captured | {"recording": recording}, captured, 12))

    @patch('data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker')
    def test_double_tap_and_wake_name_play_the_same_ack_with_input(self, speaker):
        from scripts.run_loopy import _wake_with_reply

        speaker.return_value.resolve.return_value = {'status': 'unavailable'}
        state = {'voice_language': 'en-GB', 'task_revision': 7, 'audio': {'enabled': True}}
        for input_already_open in (False, True):
            with self.subTest(input_already_open=input_already_open):
                client = Mock()
                _wake_with_reply(client, state, 'en-US', Mock(), input_already_open=input_already_open)
                if input_already_open:
                    client.event.assert_not_called()
                else:
                    client.event.assert_called_once_with('wake')
                self.assertEqual(client.form.call_args.args, ('/api/phrase',))
                self.assertEqual(client.form.call_args.kwargs['id'], 1)
                self.assertEqual(client.form.call_args.kwargs['reply'], 1)

    def test_late_wake_must_not_dismiss_alarm_or_play_yes(self):
        from scripts.run_loopy import _wake_with_reply

        state = {'alarm_active': True, 'audio': {'enabled': True}, 'task_revision': 7}
        for already_open in (False, True):
            client, log = Mock(), Mock()
            self.assertFalse(_wake_with_reply(client, state, 'en-US', log, input_already_open=already_open))
            self.assertEqual(client.mock_calls, [])
            log.assert_called_once_with('wake_ignored', reason='alarm_active')

    def test_ambient_audio_does_not_open_another_voice_window(self):
        from scripts.run_loopy import _accept_recorded_text

        client, log = Mock(), Mock()
        state = {"stream_id": 10, "task_revision": 7, "run_mode": "daily", "recording": {"seq": 5}}
        client.state.return_value = state
        self.assertIsNone(_accept_recorded_text(
            client, Mock(), {"status": "unheard", "reason": "local_vad_no_speech"}, state, 5, log,
            question=None, memory=Mock(), previous_language="en-US", reply=Mock(),
        ))
        client.form.assert_called_once_with("/api/mic/ack", seq=5)
        client.event.assert_not_called()
        self.assertEqual(log.call_args.kwargs["reason"], "local_vad_no_speech")

    def test_spoken_focus_confirmation_does_not_label_a_changed_context(self):
        from data_fusion.loopy_bridge import ActivityCheck
        from scripts.run_loopy import _accept_recorded_text

        captured = {"stream_id": 10, "task_revision": 7, "run_mode": "focus", "context": "browser_original",
                    "presence": "present", "evidence": "pending", "evidence_fresh": True,
                    "recording": {"seq": 5}, "voice_language": "en-GB"}
        transcript = {"status": "local_ai_transcribed", "text": "Yes, it is part of my work.",
                      "detected_language": "en-US"}
        for changed in ({"context": "browser_changed"}, {"task_revision": 8}, {"stream_id": 11},
                        {"recording": {"seq": 6}}, {"evidence_fresh": False}, {"presence": "absent"}):
            with self.subTest(changed=changed):
                client, memory, confirmed = Mock(), Mock(), Mock()
                client.state.return_value = {**captured, **changed}
                question = ActivityCheck("browser_original", {"task_id": "robot"}, "session",
                                         expires_at=time.monotonic() + 10, stage="relation",
                                         phase="answered", sequence=5)
                _accept_recorded_text(
                    client, Mock(language="en-US", zone="Europe/London"), transcript, captured, 5, Mock(),
                    question=question, memory=memory, previous_language="en-US", reply=Mock(), confirmed=confirmed,
                )
                memory.confirm_activity.assert_not_called()
                memory.remember.assert_not_called()
                confirmed.assert_not_called()

    def test_mandarin_wake_word_keeps_the_following_command(self):
        self.assertEqual(split_wake_word("嘿露皮，计时十分钟"), (True, "计时十分钟"))
        self.assertEqual(split_wake_word("我想到露皮了"), (False, "我想到露皮了"))

    def test_old_chat_mode_phrase_has_no_mode_switch(self):
        self.assertEqual(canonical_robot_command("switch to chat mode"), "switch to chat mode")
        self.assertEqual(canonical_robot_command("开启畅聊模式"), "开启畅聊模式")

    def test_wake_ack_keeps_reply_window_available_without_dynamic_synthesis(self):
        from scripts.run_loopy import _wake_with_reply
        from unittest.mock import patch

        client, log = Mock(), Mock()
        state = {"task_revision": 7, "voice_language": "zh-CN", "audio": {"enabled": True}}
        with patch("data_collection.Camera.voice_audio_cache.CachedVoiceSpeaker") as cache:
            cache.return_value.resolve.return_value = {"status": "unavailable"}
            _wake_with_reply(client, state, "zh-CN", log)
        cache.return_value.resolve.assert_called_once_with("怎么啦？", "zh-CN")
        client.event.assert_called_once_with("wake")
        self.assertEqual(client.form.call_args.args, ("/api/phrase",))
        self.assertEqual(client.form.call_args.kwargs["reply"], 1)
        client.play.assert_not_called()

    def test_pc_wake_is_opt_in_and_ignores_unaddressed_speech(self):
        captured = Event()
        capture = Mock(side_effect=lambda **kwargs: (captured.set() or {"status": "captured", "wav_bytes": b"audio"}))
        decoder = Mock()
        decoder.transcribe.side_effect = [
            {"status": "local_ai_transcribed", "text": "I know Loopy"},
            {"status": "local_ai_transcribed", "text": "Loopy, 帮我计时", "detected_language": "zh-CN",
             "language_confidence": .91},
        ]
        listener = PCWakeListener(decoder, capture=capture)
        listener.set_armed(True)
        listener.start(enabled=False)
        capture.assert_not_called()
        listener.start(enabled=True)
        try:
            self.assertTrue(captured.wait(2))
            limit = time.monotonic() + 2
            event = None
            while event is None and time.monotonic() < limit:
                event = listener.poll_event()
                if event is None:
                    time.sleep(.01)
            self.assertEqual(event, {"text": "帮我计时", "detected_language": "zh-CN", "language_confidence": .91})
            decoder.transcribe.assert_called_with(b"audio", language="auto")
            self.assertTrue(listener.ready)
        finally:
            listener.close()

    def test_dedicated_pc_wake_delivers_the_name_without_waiting_for_transcription(self):
        recognizer = Mock()
        spotter = Mock()
        spotter.feed.return_value = 'LOOPY'
        samples = [0] * 640
        with patch.dict('sys.modules', {'sounddevice': SimpleNamespace(PortAudioError=RuntimeError)}), \
                patch('data_collection.Camera.voice_audio_capture._SoundDeviceFrames') as frames:
            frames.return_value.__enter__.return_value.read.return_value = samples
            listener = PCWakeListener(recognizer, keyword_spotter=spotter)
            listener.start(enabled=True)
            listener.set_armed(True)
            try:
                listener.wait(2)
                self.assertEqual(listener.poll_event(), {'text': '', 'detected_language': 'en-US',
                                                         'wake_detector': 'sherpa-onnx'})
                self.assertTrue(listener.ready)
                spotter.feed.assert_called_once_with(spotter.new_stream.return_value, samples)
                recognizer.transcribe.assert_not_called()
                recognizer.transcribe_wake.assert_not_called()
            finally:
                listener.close()

    def test_pc_wake_discards_clip_if_firmware_disarms_input_during_capture(self):
        entered, release = Event(), Event()
        decoder = Mock()

        def capture(**kwargs):
            entered.set()
            release.wait(2)
            return {"status": "captured", "wav_bytes": b"audio"}

        listener = PCWakeListener(decoder, capture=capture)
        listener.start(enabled=True)
        listener.set_armed(True)
        try:
            self.assertTrue(entered.wait(2))
            listener.set_armed(False)
            release.set()
        finally:
            listener.close()
        self.assertIsNone(listener.poll())
        decoder.transcribe.assert_not_called()
