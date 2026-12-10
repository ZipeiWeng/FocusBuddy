from datetime import datetime, timedelta, timezone
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.parse import parse_qs
import wave

from data_fusion.focus_decision import UNKNOWN, UNRELATED, TaskProfile, infer_focus
from data_fusion.focus_evidence import Evidence
from data_fusion.loopy_bridge import ActivityCheck, ContextMemory, DailyNudge, InteractionEvidence, profile_for_task
from data_fusion.loopy_dialogue import ChatTurnBuffer, DailyDialogue, robot_wav
from data_fusion.loopy_moods import LoopyMoods
from data_fusion.loopy_robot import LoopyClient, RobotError
from scripts.run_loopy import _FOCUS_DEMO_CONFIG, _accept_recorded_text, _active_reply_recording, _route_daily_mood


class WarmVoice:
    def __init__(self, audio=b''):
        self.load = Mock()
        self.synthesize = Mock(return_value=audio)
        self.close = Mock()

    def prewarm(self):
        self.load()


class LoopyRobotTests(unittest.TestCase):
    def test_explicit_daily_gestures_use_only_face_and_spoken_reply_even_with_legacy_flag(self):
        state = {'stream_id': 'board', 'task_revision': 3, 'run_mode': 'daily',
                 'mood_feedback_v1': True, 'audio': {'enabled': True},
                 'alarm_active': False, 'servo_ready': True, 'servo_waving': False,
                 'arm': {'calibrated': True, 'enabled': True, 'positioned': True, 'moving': False}}
        for text in ('Loopy，生气一下！', '挥挥手', 'Please act angry.', 'Loopy, wave your arm, please.'):
            with self.subTest(text=text):
                client, log, reply = Mock(), Mock(), Mock()
                language = 'en-US' if text.isascii() else 'zh-CN'
                state['voice_language'] = language
                client.state.return_value = state
                moods = LoopyMoods()
                args = SimpleNamespace(language=language, voice_wave=True, clear_arm=True)
                def mood(current, command, locale):
                    return _route_daily_mood(client, current, command, locale, moods, log, reply)
                _accept_recorded_text(client, args, {'status': 'local_ai_transcribed', 'text': text},
                                      state, None, log, question=None, memory=None,
                                      previous_language=language, reply=reply, mood=mood)
                client.event.assert_called_once_with('mood', value='angry', reply=0)
                client.form.assert_not_called()
                client.voice_text.assert_not_called()
                reply.assert_called_once()
                self.assertEqual(reply.call_args.args[1], language)
                self.assertIn('face' if text.isascii() else '脸', reply.call_args.args[0])
                self.assertNotRegex(reply.call_args.args[0], 'wave|挥')

    def test_daily_mood_without_speech_keeps_board_cue_and_no_arm_commands(self):
        state = {'run_mode': 'daily', 'mood_feedback_v1': True}
        client = Mock()
        self.assertTrue(_route_daily_mood(client, state, '生气一下', 'zh-CN', LoopyMoods(), Mock(), None))
        client.event.assert_called_once_with('mood', value='angry', reply=1)
        client.form.assert_not_called()

    def test_mood_requests_do_not_interrupt_alarms_or_focus_or_announce_failed_actions(self):
        state = {'run_mode': 'daily', 'mood_feedback_v1': True, 'audio': {'enabled': True}}
        client, reply = Mock(), Mock()
        for changes in ({'run_mode': 'focus'}, {'alarm_active': True}, {'mood_feedback_v1': False}):
            with self.subTest(changes=changes):
                self.assertFalse(_route_daily_mood(client, state | changes, '生气一下', 'zh-CN',
                                                   LoopyMoods(), Mock(), reply))
        client.event.assert_not_called()
        client.event.side_effect = RobotError('busy', status=409)
        self.assertTrue(_route_daily_mood(client, state, '生气一下', 'zh-CN', LoopyMoods(), Mock(), reply))
        reply.assert_not_called()
        client.form.assert_not_called()

    def test_pc_voice_text_routes_once_without_acknowledging_a_missing_board_clip(self):
        state = {'stream_id': 'board', 'task_revision': 3, 'run_mode': 'daily',
                 'voice_language': 'en-GB', 'voice_languages': ['en-GB', 'zh-CN']}
        client = Mock()
        client.state.return_value = state
        text = {'status': 'local_ai_transcribed', 'detected_language': 'en-US',
                'text': 'Why is the sky blue?', 'capture_device': 'pc'}
        args = SimpleNamespace(language='en-US', zone='Europe/London')
        language = _accept_recorded_text(client, args, text, state, None, Mock(),
                                         question=None, memory=None, previous_language='en-US', reply=Mock())
        self.assertEqual(language, 'en-US')
        client.voice_text.assert_not_called()
        path, = client.form.call_args.args
        self.assertEqual(path, '/api/text')
        self.assertEqual(client.form.call_count, 1)
        self.assertEqual(client.form.call_args.kwargs['source'], 'pc_voice')
        self.assertEqual(client.form.call_args.kwargs['task_revision'], 3)

    def test_playback_waits_during_the_silent_tail_of_an_open_input_recording(self):
        audio = {'recording': True, 'speech_vad': True, 'speech_detected': False}
        self.assertTrue(_active_reply_recording({'input_open': True, 'audio': audio}))
        self.assertFalse(_active_reply_recording({'input_open': False, 'audio': audio}))
        self.assertFalse(_active_reply_recording({'input_open': True, 'audio': {'recording': False}}))

    def test_dialogue_can_prepare_early_for_only_one_confirmed_revision(self):
        turn = ChatTurnBuffer()
        turn.append('Tell me about Bluetooth', 'en-US', 5.)
        self.assertIsNone(turn.take_ready(5.49, prepare_seconds=1.5))
        first = turn.take_ready(5.5, prepare_seconds=1.5)
        self.assertEqual(turn.ready_at, 7.)
        self.assertIsNone(turn.take_ready(6., prepare_seconds=1.5))
        turn.append('for an IoT robot', 'en-US', 6.)
        second = turn.take_ready(6.5, prepare_seconds=1.5)
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(second[1], 'Tell me about Bluetooth for an IoT robot')
        self.assertEqual(turn.ready_at, 8.)

    def test_daily_nudge_waits_uses_the_named_task_and_rearms_after_pause(self):
        rng = Mock()
        rng.uniform.side_effect = [330, 520, 390]
        rng.choice.side_effect = lambda choices: choices[-1]
        nudge = DailyNudge(rng)
        context = {'hour': 15, 'language': 'en-US', 'last_task': 'write the IoT report'}
        self.assertIsNone(nudge.take(0., **context))
        self.assertIsNone(nudge.take(329., **context))
        self.assertIn('write the IoT report', nudge.take(330., **context))
        self.assertIsNone(nudge.take(331., **context))
        nudge.pause()
        self.assertIsNone(nudge.take(900., **context))
        self.assertIsNone(nudge.take(1289., **context))

    def test_daily_nudge_changes_topic_and_keeps_chinese(self):
        rng = Mock()
        rng.uniform.return_value = 500
        rng.choice.side_effect = lambda choices: choices[-1]
        nudge = DailyNudge(rng)
        context = {'hour': 23, 'language': 'zh-CN', 'last_task': '开发机器人'}
        self.assertIsNone(nudge.take(0., **context))
        self.assertEqual(nudge.take(500., **context), '已经很晚啦，你想休息一下吗？')
        self.assertEqual(nudge.take(1000., **context), '你上次说要开发机器人，后来顺利吗？')

    def test_auth_form_and_json(self):
        seen = []

        def send(req, timeout):
            seen.append(req)
            return BytesIO(json.dumps({'ok': True, 'queued': True}).encode())

        client = LoopyClient('192.168.1.213', 'test-only', opener=send)
        client.event('evidence', value='related', task_revision=4, context='pc_foo', sample_age_ms=50)
        request = seen[0]
        self.assertEqual(request.get_header('X-focusbuddy-token'), 'test-only')
        fields = parse_qs(request.data.decode())
        self.assertEqual(fields['task_revision'], ['4'])
        self.assertEqual(len(fields['request_id'][0]), 32)
        self.assertNotIn('test-only', request.data.decode())
        for address in ('8.8.8.8', '192.168.1.213@10.0.0.1', 'http://192.168.1.213/api/event', 'localhost'):
            with self.subTest(address=address), self.assertRaises(ValueError):
                LoopyClient(address, 'test-only')

    def test_robot_wav_resamples_to_board_format(self):
        result = BytesIO()
        with wave.open(result, 'wb') as original:
            original.setparams((2, 2, 24000, 0, 'NONE', 'not compressed'))
            original.writeframes(bytes(24000 * 4))
        pcm = robot_wav(result.getvalue())
        with wave.open(BytesIO(pcm), 'rb') as source:
            self.assertEqual((source.getnchannels(), source.getsampwidth(), source.getframerate()), (1, 2, 16000))
            self.assertEqual(source.getnframes(), 16000)

    def test_chat_budget_and_reply_language(self):
        calls = []

        def fake(wire):
            calls.append(wire)
            return {'output': [{'content': [{'type': 'output_text', 'text': '在呢！'}]}]}

        chat = DailyDialogue(language='en-US', transport=fake, max_usd='0.00030')
        self.assertEqual(chat.response('你好', 'zh-CN'), '在呢！')
        self.assertEqual(chat.last_text_source, 'cloud')
        self.assertIn('Mandarin Chinese', calls[0]['instructions'])
        self.assertIn('10–14 Chinese characters', calls[0]['instructions'])
        self.assertEqual(calls[0]['max_output_tokens'], 96)
        self.assertIn('chat budget', chat.response('Hello', 'en-US'))
        self.assertEqual(chat.last_text_source, 'budget_exhausted')
        self.assertEqual(len(calls), 1)

    def test_chat_cannot_announce_a_fictitious_alarm(self):
        chat = DailyDialogue(language='zh-CN', local_chat=Mock(return_value='好的，五点我会提醒你开会。'))
        self.assertIn('还没设置', chat.response('五点', 'zh-CN'))
        fake = Mock(return_value={'output': [{'content': [{'type':'output_text', 'text':"Your alarm is set."}]}]})
        chat = DailyDialogue(language='en-US', transport=fake, max_usd='0.01')
        self.assertIn('Nothing', chat.response('At five', 'en-US'))

    def test_chat_cannot_promise_an_unexecuted_timer(self):
        for answer in ('好的，我来设置。', 'OK，我来设置', '我这就帮你设置闹钟。', '倒计时开始了！',
                       "OK, I’ll set it up.", "Sure, I'll set a timer.", 'Timer started.', "Let me set that."):
            with self.subTest(answer=answer):
                language = 'en-US' if answer.isascii() or 'I’ll' in answer else 'zh-CN'
                chat = DailyDialogue(language=language, local_chat=Mock(return_value=answer))
                self.assertIn("Nothing" if language == 'en-US' else '还没设置', chat.response('count from 5'))

    def test_local_model_when_no_cloud_or_insufficient_budget(self):
        local = Mock(return_value='I am here.')
        for transport in (None, Mock()):
            chat = DailyDialogue(language='en-US', transport=transport, local_chat=local, max_usd='0.000001')
            self.assertEqual(chat.response('Hi', remember=False), 'I am here.')
            self.assertEqual(chat.history, [])
            self.assertEqual(chat.calls, 0)
            self.assertEqual(chat.last_text_source, 'local_model')
            if transport is not None:
                transport.assert_not_called()
            chat.response('你好', 'zh-CN')
            local.assert_called_with('你好', 'zh-CN', [])
            self.assertEqual(len(chat.history), 2)

    def test_unplayed_candidate_never_enters_conversation_history(self):
        from threading import Event

        transport = Mock(return_value={'output': [{'content': [{'type': 'output_text', 'text': 'I heard you.'}]}]})
        chat = DailyDialogue(language='en-US', transport=transport, max_usd='0.01')
        chat.prepare = Mock()
        chat.speak = Mock(return_value=b'board audio')
        stopped = Event()
        stopped.set()
        self.assertIsNone(chat.generate_turn('an abandoned turn', cancelled=stopped))
        transport.assert_not_called()
        generated = chat.generate_turn('writing a report')
        self.assertEqual(generated.audio, b'board audio')
        self.assertEqual(chat.history, [])
        chat.remember_turn('writing a report', generated.text)
        updated = chat.generate_turn('tell me what I was doing')
        self.assertIn({'role': 'assistant', 'content': 'I heard you.'},
                      transport.call_args.args[0]['input'])
        self.assertEqual(updated.text, 'I heard you.')

    def test_novel_text_uses_selected_native_voice_and_extended_deadline(self):
        audio = BytesIO()
        with wave.open(audio, 'wb') as pcm:
            pcm.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            pcm.writeframes(b'\x01\x00' * 2400)
        for language, text, profile in [('en-US', 'What are you building?', 'cosyvoice-native'),
                                        ('zh-CN', '你的机器人做得怎么样？', 'c-bright')]:
            with self.subTest(language=language):
                native = Mock()
                native.synthesize.return_value = audio.getvalue()
                native_factory = Mock(return_value=native)
                chat = DailyDialogue(language=language, voice_factory=native_factory)
                chat.cached_audio = Mock(return_value=None)
                self.assertEqual(chat.speak(text), robot_wav(audio.getvalue()))
                self.assertEqual(chat.last_render_voice, {'backend': 'approved_model', 'profile': profile})
                native_factory.assert_called_once_with(language)
                native.synthesize.assert_called_with(text, language, max_duration_seconds=11.5, timeout_seconds=180.)
                chat.close()

    def test_chat_reports_text_ready_before_audio_render_finishes(self):
        chat = DailyDialogue(language='en-US', transport=Mock(return_value={
            'output': [{'content': [{'type': 'output_text', 'text': 'That sounds useful.'}]}]}),
            max_usd='0.01')
        chat.prepare = Mock()
        progress = Mock()

        def speak(*_):
            progress.assert_called_once()
            self.assertEqual(progress.call_args.args[0]['characters'], len('That sounds useful.'))
            self.assertEqual(progress.call_args.args[0]['text_source'], 'cloud')
            self.assertNotIn('text', progress.call_args.args[0])
            return b'approved audio'

        chat.speak = speak
        result = chat.generate_turn('Test sentence', progress=progress)
        self.assertEqual(result.audio, b'approved audio')
        chat.transport.side_effect = TimeoutError()
        self.assertIn("didn't quite connect", chat.response('Second test'))
        self.assertEqual(chat.last_text_source, 'unavailable')

    @patch('data_fusion.loopy_dialogue.CachedVoiceSpeaker')
    def test_voice_reuses_exact_audio_by_language_without_skipping_chat(self, cached_speaker):
        audio = BytesIO()
        with wave.open(audio, 'wb') as pcm:
            pcm.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
            pcm.writeframes(b'\x01\x00' * 2400)
        worker_en = Mock()
        worker_zh = Mock()
        workers = {'en-US': worker_en, 'zh-CN': worker_zh}
        for worker in workers.values():
            worker.synthesize.return_value = audio.getvalue()
        cached_speaker.return_value.resolve.return_value = {'status': 'unavailable'}
        response = {'output': [{'content': [{'type': 'output_text', 'text': 'Hello there.'}]}]}
        transport = Mock(return_value=response)
        chat = DailyDialogue(language='en-US', transport=transport, max_usd='0.01', voice_factory=workers.__getitem__)

        expected = robot_wav(audio.getvalue())
        self.assertEqual(chat.audio('Hi'), expected)
        self.assertEqual(chat.audio('What are you up to?'), expected)
        self.assertEqual(transport.call_count, 2)
        self.assertEqual(worker_en.synthesize.call_count, 1)

        self.assertEqual(chat.speak('Hello there.', 'zh-CN'), expected)
        self.assertEqual(worker_zh.synthesize.call_count, 2)
        self.assertEqual(chat.audio('Hi again', 'en-US'), expected)
        self.assertEqual(worker_en.synthesize.call_count, 1)
        self.assertEqual(transport.call_count, 3)

        cached_speaker.return_value.resolve.return_value = {'status': 'ready', 'wav_bytes': audio.getvalue()}
        self.assertEqual(chat.speak('What did you say?', 'en-US'), expected)
        self.assertEqual(worker_en.synthesize.call_count, 1)
        chat.close()

    def test_opt_in_bilingual_prewarm_reuses_both_workers(self):
        worker_en, worker_zh = WarmVoice(), WarmVoice()
        factory = Mock(side_effect={'en-US': worker_en, 'zh-CN': worker_zh}.__getitem__)
        chat = DailyDialogue(language='en-US', voice_factory=factory, keep_bilingual_voices=True)
        self.assertEqual(chat.prepare_voices('en-US'), {'en-US': 'ready', 'zh-CN': 'ready'})
        self.assertIs(chat.worker, worker_en)
        chat.prepare('zh-CN')
        self.assertIs(chat.worker, worker_zh)
        chat.prepare('en-US')
        self.assertIs(chat.worker, worker_en)
        self.assertEqual(factory.call_count, 2)
        for worker in (worker_en, worker_zh):
            worker.load.assert_called_once()
            worker.synthesize.assert_not_called()
            worker.close.assert_not_called()
        chat.close()
        worker_en.close.assert_called_once()
        worker_zh.close.assert_called_once()

    def test_second_warmup_failure_keeps_primary_and_reports_text_before_cold_switch(self):
        pcm = BytesIO()
        with wave.open(pcm, 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes(b'\x01\x00' * 320)
        worker_en, failed, recovered = WarmVoice(), WarmVoice(), WarmVoice(pcm.getvalue())
        failed.load.side_effect = RuntimeError('test device capacity')
        progress = Mock()
        recovered.load.side_effect = progress.assert_called_once
        factory = Mock(side_effect=[worker_en, failed, recovered])
        chat = DailyDialogue(language='en-US', voice_factory=factory, keep_bilingual_voices=True)
        chat.cached_audio = Mock(return_value=None)
        self.assertEqual(chat.prepare_voices('en-US'), {'en-US': 'ready', 'zh-CN': 'single_worker_fallback'})
        failed.close.assert_called_once()
        worker_en.close.assert_not_called()
        self.assertIs(chat.worker, worker_en)
        self.assertEqual(chat.generate_turn('你好', 'zh-CN', progress=progress).audio, pcm.getvalue())
        self.assertIs(chat.worker, recovered)
        worker_en.close.assert_called_once()
        chat.close()
        recovered.close.assert_called_once()

    def test_bilingual_render_failure_retries_current_voice_alone(self):
        pcm = BytesIO()
        with wave.open(pcm, 'wb') as output:
            output.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            output.writeframes(b'\x01\x00' * 320)
        worker_en, worker_zh, recovered = WarmVoice(), WarmVoice(), WarmVoice(pcm.getvalue())
        worker_zh.synthesize.side_effect = RuntimeError('test device capacity')
        factory = Mock(side_effect=[worker_en, worker_zh, recovered])
        chat = DailyDialogue(language='en-US', voice_factory=factory, keep_bilingual_voices=True)
        chat.cached_audio = Mock(return_value=None)
        chat.prepare_voices('en-US')
        self.assertEqual(chat.speak('你好', 'zh-CN'), pcm.getvalue())
        self.assertEqual([call.args for call in factory.call_args_list], [('en-US',), ('zh-CN',), ('zh-CN',)])
        worker_en.close.assert_called_once()
        worker_zh.close.assert_called_once()
        recovered.synthesize.assert_called_once()
        chat.close()
        recovered.close.assert_called_once()

    def test_new_task_does_not_inherit_previous_task_rules(self):
        profile = TaskProfile.from_dict({'task_id': 'robot', 'goal': 'Prototype a robot', 'work_pc': [{'process': 'code.exe'}]})
        self.assertIs(profile_for_task(profile, 'prototype a robot'), profile)
        literary = profile_for_task(profile, 'Read a novel')
        self.assertEqual(literary.match('pc', 'code.exe'), 'insufficient_evidence')

    def test_robot_project_spoken_aliases_keep_configured_detection(self):
        profile = TaskProfile.from_dict({'task_id': 'study_robot_development', 'goal': 'Develop Loopy',
                                         'unrelated_browser': [{'domain': 'netflix.com'}]})
        for task in ('我正在开发一个监督我学习的机器人。', '做 FocusBuddy 原型', '我想测试 Loopy 的专注模式',
                     'I’m building a study robot.', 'My task is to test focus mode', 'Develop a study robot'):
            with self.subTest(task=task):
                self.assertIs(profile_for_task(profile, task), profile)
        for task in ('看 FocusBuddy 视频', 'Watch a study robot documentary', 'Prepare a movie review',
                     'Read a novel and test focus mode'):
            with self.subTest(task=task):
                other = profile_for_task(profile, task)
                self.assertNotEqual(other.task_id, profile.task_id)
                self.assertEqual(other.match('browser', 'netflix.com'), 'insufficient_evidence')

    def test_exact_confirmations_are_task_bound_and_conflicts_abstain(self):
        db = ContextMemory(':memory:')
        try:
            self.assertTrue(db.remember(1, 4, 'Read', 'browser_a', 'work_related', 'Yes, source material'))
            self.assertFalse(db.remember(1, 4, 'Read', 'browser_a', 'work_related', 'duplicate'))
            self.assertEqual(db.match('Read', 'browser_a'), 'work_related')
            self.assertEqual(db.match('Robot', 'browser_a'), 'insufficient_evidence')
            db.remember(1, 5, 'Read', 'browser_a', 'possibly_unrelated', 'No, taking a break')
            self.assertEqual(db.match('Read', 'browser_a'), 'insufficient_evidence')
        finally:
            db.close()

    def test_activity_description_then_relevance_confirmation_uses_one_window(self):
        from data_fusion.focus_learning import read_confirmed_loopy_episodes
        from scripts.run_loopy import _record_activity_answer

        profile = TaskProfile.from_dict({'task_id': 'robot', 'goal': 'Build a robot'})
        row = {'task_id': profile.task_id, 'window_end_utc': '2026-12-10T09:00:05Z'}
        question = ActivityCheck('browser_a', row, 'one-session', expires_at=100, phase='answered', sequence=10)
        state = {'task': profile.goal, 'stream_id': 2}
        confirmed, log = Mock(), Mock()
        db = ContextMemory(':memory:')
        self.addCleanup(db.close)

        _record_activity_answer(question, db, profile, state, 'I am watching a demonstration.', log, confirmed)
        self.assertEqual((question.stage, question.phase), ('relation', 'ready'))
        self.assertEqual(db.db.execute('SELECT label, label_source FROM activity_feedback').fetchall(), [(None, None)])
        self.assertEqual(read_confirmed_loopy_episodes(db.db), [])
        confirmed.assert_not_called()

        question.sequence = 11
        _record_activity_answer(question, db, profile, state, 'Yes, it is part of my work.', log, confirmed)
        self.assertEqual((question.label, question.phase), ('work_related', 'closed'))
        self.assertEqual(db.match(profile.goal, question.context), 'work_related')
        self.assertEqual(read_confirmed_loopy_episodes(db.db)[0]['decisions'], [row])
        confirmed.assert_called_once_with('robot')

    def test_clear_description_skips_relevance_question_without_inventing_training_label(self):
        from data_fusion.focus_learning import read_confirmed_loopy_episodes
        from scripts.run_loopy import _record_activity_answer

        profile = TaskProfile.from_dict({'task_id': 'robot', 'goal': 'Build a robot'})
        row = {'task_id': profile.task_id, 'window_end_utc': '2026-12-10T09:00:05Z'}
        question = ActivityCheck('inactive_present', row, 'one-session', expires_at=100, phase='answered', sequence=10)
        db = ContextMemory(':memory:')
        self.addCleanup(db.close)
        confirmed = Mock()
        _record_activity_answer(question, db, profile, {'task': profile.goal, 'stream_id': 2}, 'I am building a robot.',
                                Mock(), confirmed)
        self.assertEqual((question.stage, question.phase), ('activity', 'closed'))
        self.assertEqual(db.db.execute('SELECT label, label_source FROM activity_feedback').fetchall(),
                         [('work_related', 'inferred')])
        self.assertEqual(read_confirmed_loopy_episodes(db.db), [])
        confirmed.assert_not_called()

    def test_answer_must_start_after_the_matching_question_played(self):
        question = ActivityCheck('inactive_present', {}, 'session', expires_at=100)
        question.queue('question', 10)
        question.observe('robot_speech_started', {'at_ms': 40, 'text': 'other'})
        question.observe('robot_speech_finished', {'at_ms': 90})
        question.observe('voice_started', {'at_ms': 94, 'text': '9'})
        self.assertIsNone(question.sequence)
        question.observe('robot_speech_started', {'at_ms': 100, 'text': 'question'})
        question.observe('robot_speech_finished', {'at_ms': 300})
        question.observe('voice_started', {'at_ms': 600, 'text': '10'})
        self.assertEqual(question.sequence, 10)
        question.observe('physical_touch', {})
        self.assertEqual(question.phase, 'closed')

    def test_audible_only_after_a_corroborated_gate_and_no_decision_after_stale_input(self):
        current = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
        worker = InteractionEvidence()
        db = ContextMemory(':memory:')
        try:
            for num in range(2):
                stamp = current - timedelta(seconds=num + 1)
                item = Evidence(str(num), 'camera', stamp, stamp, 'visual', {'status': 'ok', 'present': True})
                worker.ingest([item], current)
            row = {'window_end_utc': current.isoformat(), 'activity': 'computer_interaction',
                   'relation': 'possibly_unrelated', 'evidence': [], 'alert': False}
            self.assertEqual(worker.presence(current), 'present')
            self.assertEqual(worker.classify(row, now=current, memory=db, task='Read', firmware_warns=False)[2], None)
            row['alert'] = True
            self.assertEqual(worker.classify(row, now=current, memory=db, task='Read', firmware_warns=False)[2], 8)
            self.assertEqual(worker.classify(row, now=current, memory=db, task='Read', firmware_warns=False)[2], None)
            self.assertEqual(worker.classify(row, now=current + timedelta(seconds=11), memory=db,
                                             task='Read', firmware_warns=False)[0], 'unknown')
        finally:
            db.close()

    def test_focus_demo_starts_only_from_a_corroborated_current_window(self):
        current = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
        worker = InteractionEvidence(focus_demo=True)
        db = ContextMemory(':memory:')
        try:
            for num in range(2):
                stamp = current - timedelta(seconds=num + 1)
                worker.ingest([Evidence(str(num), 'camera', stamp, stamp, 'visual',
                                        {'status': 'ok', 'present': True})], current)
            row = {'window_end_utc': current.isoformat(), 'activity': 'computer_interaction',
                   'relation': 'possibly_unrelated', 'evidence': [], 'alert': False,
                   'unrelated_streak_windows': 0}
            self.assertEqual(worker.classify(row, now=current, memory=db, task='Read', firmware_warns=True)[0],
                             'pending')
            row['unrelated_streak_windows'] = 1
            self.assertEqual(worker.classify(row, now=current, memory=db, task='Read', firmware_warns=True)[0],
                             'unrelated')
            self.assertEqual(worker.classify(row, now=current + timedelta(seconds=11), memory=db,
                                             task='Read', firmware_warns=True)[0], 'unknown')
        finally:
            db.close()

    def test_demo_sustains_a_known_leisure_page_and_stops_on_return_to_work(self):
        start = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
        profile = TaskProfile.from_dict({'task_id': 'study', 'work_browser': [{'domain': 'work.example'}],
                                         'unrelated_browser': [{'domain': 'leisure.example'}]})
        observations = [Evidence('camera-0', 'camera', start, start, 'camera', {'status': 'ok', 'present': True})]
        for seconds in range(1, 16, 2):
            stamp = start + timedelta(seconds=seconds)
            work = seconds == 15
            data = {
                'pc': {'process': 'chrome.exe', 'surface': 'browser_window', 'idle_seconds': 0. if work else seconds - 1.},
                'browser': {'process': 'chrome.exe', 'surface': 'main_tab', 'title': f'Page {seconds}',
                            'domain': 'work.example' if work else 'leisure.example'},
                'camera': {'present': True},
            }
            observations.extend(Evidence(f'{source}-{seconds}', source, stamp, stamp, source,
                                         {'status': 'ok', **values}) for source, values in data.items())
        rows = infer_focus(observations, profile=profile, start_utc=start.isoformat(),
                           end_utc=(start + timedelta(seconds=16)).isoformat(), config=_FOCUS_DEMO_CONFIG)
        bridge, memory = InteractionEvidence(focus_demo=True), ContextMemory(':memory:')
        self.addCleanup(memory.close)
        results = []
        for row in rows:
            now = datetime.fromisoformat(row['window_end_utc'])
            bridge.ingest([event for event in observations if event.available_at < now], now)
            results.append(bridge.classify(row, now=now, memory=memory, task='study', firmware_warns=True))
        self.assertEqual([entry[0] for entry in results], ['unrelated'] * 7 + ['related'])
        self.assertEqual(len({entry[1] for entry in results[:-1]}), 1)

    def test_demo_clarification_must_be_fresh_and_only_confirms_a_current_named_surface(self):
        now = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)
        bridge, memory = InteractionEvidence(focus_demo=True), ContextMemory(':memory:')
        self.addCleanup(memory.close)
        surface = Evidence('pc', 'pc', now, now, 'pc_sample', {'process': 'game.exe'})
        camera = [Evidence(str(n), 'camera', now - timedelta(seconds=n), now - timedelta(seconds=n), 'visual',
                           {'status': 'ok', 'present': True}) for n in (1, 2)]
        bridge.ingest([surface, *camera], now)
        row = {'window_end_utc': now.isoformat(), 'activity': 'computer_interaction', 'relation': UNKNOWN,
               'evidence': [{'source': 'pc', 'evidence_id': 'pc'}]}
        context = bridge.context(row)
        question = ActivityCheck(context, row, 'run', 100., label=UNRELATED, label_source='user',
                                 board_evidence='unknown', evidence_until=20.)
        board = {'run_mode': 'focus', 'evidence': 'unknown', 'context': context, 'presence': 'present'}
        self.assertTrue(question.matches(board, 19.))
        self.assertFalse(question.matches(board, 20.))
        self.assertFalse(question.matches(board | {'run_mode': 'daily'}, 19.))
        self.assertFalse(question.matches(board | {'context': 'different'}, 19.))
        self.assertTrue(bridge.question_due(context, 5.))
        bridge.last_question = (context, 5.)
        self.assertFalse(bridge.question_due(context, 15.))
        self.assertFalse(bridge.question_due('other', 15.))
        self.assertEqual(bridge.classify(row, now=now, memory=memory, task='study', firmware_warns=True)[0], 'pending')
        bridge.confirm_current_activity(question, now)
        self.assertEqual(bridge.classify(row, now=now, memory=memory, task='study', firmware_warns=True)[0], 'unrelated')
        self.assertEqual(bridge.classify(row | {'evidence': []}, now=now, memory=memory, task='study',
                                        firmware_warns=True)[0], 'pending')
