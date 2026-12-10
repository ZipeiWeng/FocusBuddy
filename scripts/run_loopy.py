"""Run the local FocusBuddy-to-Loopy ESP32 bridge, or inspect a board."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from contextlib import closing
from getpass import getpass
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import sqlite3
import sys
from threading import Event, Lock
import time
from uuid import uuid4
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_decision import FusionConfig, TaskProfile
from data_fusion.focus_live import EvidencePoller, LiveFocus
from data_fusion.loopy_bridge import (
    ActivityCheck, ContextMemory, DailyNudge, InteractionEvidence, assess_activity_description, profile_for_task,
)
from data_fusion.loopy_robot import LoopyClient, RobotError, token_from_firmware_zip
from data_fusion.sensing_alignment import _time


_BOARD_END_SILENCE_SECONDS = .6
_CONVERSATION_IDLE_SECONDS = 10.
_FOCUS_EVIDENCE_SECONDS = 10.
_FOCUS_DEMO_CONFIG = FusionConfig(window_seconds=2, recent_input_seconds=15., idle_reading_max_seconds=45.)


def now_utc():
    return datetime.now(timezone.utc)


def _same_context(state, earlier):
    return (state['stream_id'], state['task_revision']) == (earlier['stream_id'], earlier['task_revision'])


def _wake_recording_matches(current, captured, seq):
    recording = current.get('recording', {})
    return (_same_context(current, captured) and recording.get('seq') == seq and
            recording.get('ready') is True and recording.get('wake_candidate') is True)


def _active_reply_recording(state):
    audio = state.get('audio', {})
    # With board VAD enabled, a recording can only start after detected speech.
    # Keep its final quiet frames so the accepted turn is not cut short.
    return (state.get('input_open') is True and audio.get('recording') is True and
            audio.get('speech_vad') is True)


def _reply_voice_busy(state, pc_input, pc_replies, *, preparing=False):
    if pc_input is not None and not pc_input['done'] and pc_input['listening']:
        outcome = pc_input['result']
        confirmed = outcome and (outcome.get('transcription') or {}).get('speech_detected')
        return bool(confirmed or pc_replies.speech_in_progress)
    # The board can report an entire unconfirmed clip as recording. Only
    # playback needs to wait for that clip once the current text is accepted.
    return not preparing and _active_reply_recording(state)


def _hardware_motion(state, arm_clearance):
    return arm_clearance and state.get('servo_ready') is True and state.get('arm', {}).get('calibrated') is True


def _wave_after_mood(client, current, text, enabled, log):
    from data_fusion.loopy_moods import requests_playful_arm_wave

    if not enabled or not requests_playful_arm_wave(text):
        return
    latest = client.state()
    arm = latest.get('arm', {})
    if (not _same_context(latest, current) or latest.get('run_mode') != 'daily'
            or latest.get('alarm_active') is not False):
        log('voice_wave_skipped', reason='context_changed_or_alarm_active')
        return
    if not _hardware_motion(latest, enabled) or arm.get('enabled') is not True or arm.get('positioned') is not True:
        log('voice_wave_skipped', reason='arm_not_positioned', phase=arm.get('phase'))
        return
    if (arm.get('moving') is not False or latest.get('servo_waving') is not False
            or any(latest.get(test, {}).get('active') for test in ('mic_test', 'reaction_test', 'noise_calibration'))):
        log('voice_wave_skipped', reason='arm_busy_or_test_active')
        return
    try:
        client.form('/api/arm', action='wave', request_id=_mint_request())
    except RobotError as error:
        if error.status not in (409, 503):
            raise
        log('voice_wave_skipped', reason='board_rejected_wave', status=error.status)
    else:
        log('voice_wave_started')


def _mint_request():
    return uuid4().hex


def _snapshot(state):
    audio = state.get('audio') or {}
    return {key: state.get(key) for key in ('firmware', 'run_mode', 'voice_mode', 'presence', 'evidence',
            'display_face', 'eyes_ready', 'servo_ready', 'pc_connected', 'asr_ready', 'task_revision', 'speaking',
            'voice_pack', 'voice_language', 'voice_wake_only', 'board_wake_capture', 'wake_word_ready',
            'voice_feedback_v1', 'mood_feedback_v1')} | {
        'speaker_ready': audio.get('speaker_ready'), 'speaker_gain': audio.get('speaker_gain'),
        'arm_calibrated': state.get('arm', {}).get('calibrated'),
    }


def _check_device(client, args):
    print(json.dumps(client.status(), ensure_ascii=False), flush=True)
    if args.public_only:
        return
    state = client.state()
    print(json.dumps(_snapshot(state), ensure_ascii=False), flush=True)
    if args.speaker_gain is not None:
        client.form('/api/audio/settings', speaker_gain=args.speaker_gain)
        print(json.dumps({'speaker_gain': client.state()['audio']['speaker_gain']}), flush=True)
    if args.speak or args.play_wav:
        from data_fusion.loopy_dialogue import robot_wav

        if args.play_wav:
            wav = local_path(args.play_wav)
            if wav.stat().st_size > 3 * 1024 * 1024:
                raise ValueError('local playback clip too large')
            audio = robot_wav(wav.read_bytes())
        else:
            from data_collection.Camera.dynamic_speech import JsonLineSpeechWorker
            from data_collection.Camera.voice_profiles import dynamic_voice_profile

            voice = JsonLineSpeechWorker(args.language, dynamic_voice_profile(args.language))
            try:
                audio = robot_wav(voice.synthesize(args.speak, args.language, max_duration_seconds=10., timeout_seconds=180.))
            finally:
                voice.close()
        state = client.state()
        after = state['event_seq']
        client.play(audio, revision=state['task_revision'], purpose='control', reply=False)
        until = time.monotonic() + 12
        types = set()
        while time.monotonic() < until:
            types.update(event['type'] for event in client.events(after).get('events', []))
            if 'robot_speech_finished' in types:
                break
            time.sleep(.25)
        print(json.dumps({'local_voice_upload_accepted': True, 'firmware_event_types': sorted(types)}), flush=True)
    if args.mic_check:
        from data_fusion.loopy_voice import configured_loopy_transcriber

        recognizer = configured_loopy_transcriber()
        state = client.state()
        previous_seq = state.get('recording', {}).get('seq')
        client.form('/api/bridge', asr=1, wake=0, chat=0, motion=0)
        client.event('wake')
        print('Mic ready. Please speak now.', flush=True)
        until = time.monotonic() + 22
        while time.monotonic() < until:
            current = client.state()
            recording = current.get('recording', {})
            seq = recording.get('seq')
            if _same_context(current, state) and recording.get('ready') and seq != previous_seq:
                try:
                    outcome = recognizer.transcribe(client.recording(seq), language='auto') if not recording.get('truncated') else {}
                finally:
                    client.form('/api/mic/ack', seq=seq)
                print(json.dumps({'real_esp32_mic': True, 'status': outcome.get('status', 'truncated'),
                                  'language': outcome.get('detected_language'),
                                  'characters': len(outcome.get('text', ''))}), flush=True)
                return
            time.sleep(.25)
        print(json.dumps({'real_esp32_mic': False, 'status': 'no_new_recording'}), flush=True)


def _voice_backends(args):
    from data_fusion.loopy_voice import configured_loopy_transcriber

    if not args.no_asr:
        try:
            asr = configured_loopy_transcriber(args.whisper_model, sensevoice_model=args.sensevoice_model,
                                               sherpa_runtime=args.wake_word_runtime)
        except (RuntimeError, ValueError, OSError, ImportError):
            asr = None
    else:
        asr = None
    if asr is None and not args.allow_cloud_chat:
        return asr, None
    from data_collection.Camera.dynamic_speech import FastEnglishSpeechWorker, JsonLineSpeechWorker
    from data_collection.Camera.voice_profiles import dynamic_voice_profile
    from data_fusion.loopy_dialogue import DailyDialogue

    transport = None
    if args.allow_cloud_chat:
        from data_collection.Camera.ai_pose_client import load_api_key, post_response

        key = load_api_key()
        transport = lambda payload: post_response(payload, key, timeout=8)
    profiles = {language: dynamic_voice_profile(language) for language in ('en-US', 'zh-CN')}
    if args.speech_cuda_packages is not None:
        packages = local_path(args.speech_cuda_packages).resolve(strict=True)
        for profile in profiles.values():
            profile.update(device='cuda', torch_package_dir=str(packages))
    if args.qwen_graph_packages is not None:
        graph_packages = str(local_path(args.qwen_graph_packages).resolve(strict=True))
        chinese = profiles['zh-CN']
        if not args.original_chinese:
            chinese['qwen_graph_package_dir'] = graph_packages
        if args.fast_english:
            profiles['en-US'].update(
                fast_english_qwen=True, qwen_graph_package_dir=graph_packages,
                fast_english_qwen_model_path=chinese.get('runtime_model_path') or str(Path(chinese['profile_root']) / 'model'))
            if chinese.get('python_executable'):
                profiles['en-US']['fast_english_qwen_python_executable'] = chinese['python_executable']

    def voice_worker(language):
        if language == 'en-US' and args.fast_english:
            return FastEnglishSpeechWorker(profiles[language])
        return JsonLineSpeechWorker(language, profiles[language])

    chat = DailyDialogue(language=args.language, transport=transport,
                         voice_factory=voice_worker,
                         max_usd=args.chat_max_usd if transport is not None else '0',
                         keep_bilingual_voices=args.speech_cuda_packages is not None)
    return asr, chat


def _turn_language(client, current, language):
    voice_id = 'zh-CN' if language == 'zh-CN' else 'en-GB'
    if current.get('voice_language') != voice_id and voice_id in (current.get('voice_languages') or ()):
        client.event('voice_language', value=voice_id)


def _route_spoken_control(client, args, current, text, log, *, language, reply, seq=None, mood=None,
                          on_conversation_end=None):
    from data_fusion.loopy_voice import (canonical_robot_command, is_conversation_end, parse_focus_start_goal,
                                         parse_reminder_control, parse_timer, spoken_reminder_plan)

    control = parse_reminder_control(text)
    if control == ('stop', None):
        client.event('alarm_stop')
        log('alarm_stopped_by_voice', seq=seq)
        return True
    if current.get('alarm_active'):
        return False
    if current.get('run_mode') == 'focus' and canonical_robot_command(text) == '结束专注':
        client.event('focus_end')
        log('focus_ended_by_voice', seq=seq, language=language)
        return True
    if is_conversation_end(text):
        if not any(current.get(mode, {}).get('active') for mode in ('mic_test', 'noise_calibration', 'reaction_test')):
            client.form('/api/mic/test', action='exit', request_id=_mint_request())
            if on_conversation_end is not None:
                on_conversation_end()
            log('conversation_ended_by_user', seq=seq, language=language)
        return True
    goal = parse_focus_start_goal(text)
    if goal:
        client.event('focus_start', task=goal)
        log('focus_started_with_spoken_goal', seq=seq)
        return True
    if current.get('awaiting_task'):
        return False
    if mood is not None and mood(current, text, language):
        return True
    if control:
        identifiers, phrase = spoken_reminder_plan(control, current.get('reminders') or (), language=language)
        for identifier in identifiers:
            client.form('/api/timer/cancel', id=identifier, request_id=_mint_request())
        log('reminder_voice_control', seq=seq, action=control[0], cancelled_count=len(identifiers))
        reply(phrase, language, current)
        return True
    try:
        timer = parse_timer(text, now=now_utc(), zone=args.zone)
    except ValueError:
        log('timer_requires_clarification', seq=seq)
        reply('再说一遍，带上时间。比如，五分钟后提醒我。' if language == 'zh-CN' else
              'Say that again with the time, like remind me in five minutes.',
              language, current)
        return True
    if timer is None:
        return False
    if (current.get('servo_ready') and current.get('auto_motion_guarded') is not True and
            not _hardware_motion(current, args.clear_arm)):
        log('timer_requires_clear_arm', seq=seq)
        return True
    if 'due_utc' in timer and not current.get('clock_ready'):
        client.form('/api/clock', utc=int(now_utc().timestamp()))
    result = client.form('/api/timer', **timer, request_id=_mint_request())
    log('timer_created', seq=seq, id=result.get('id'))
    return True


def _repeat_unclear_answer(client, current, language, question):
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    from data_fusion.loopy_dialogue import robot_wav

    profile = 'c-bright' if language == 'zh-CN' else 'cosyvoice-native'
    text = '你说什么？' if language == 'zh-CN' else 'What did you say?'
    cached = CachedVoiceSpeaker(profile_id=profile).resolve(text, language)
    if cached.get('status') != 'ready':
        return False
    client.play(robot_wav(cached['wav_bytes']), revision=current['task_revision'],
                purpose='control', reply=True)
    if question is not None:
        question.queue('', time.monotonic())
        question.retries += 1
    return True


def _speak_activity_check(client, current, question, language, log):
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    from data_fusion.loopy_dialogue import robot_wav

    _turn_language(client, current, language)
    expected_speech = '这个也和工作有关吗'
    if question.stage == 'activity':
        profile, text = ('c-bright', '你在做什么呀？') if language == 'zh-CN' else ('cosyvoice-native', 'What are you doing?')
        cached = CachedVoiceSpeaker(profile_id=profile).resolve(text, language)
        if cached.get('status') == 'ready':
            client.play(robot_wav(cached['wav_bytes']), revision=current['task_revision'], purpose='control', reply=True)
            expected_speech = ''
        else:
            client.form('/api/phrase', id=4, reply=1, request_id=_mint_request())
            expected_speech = '打算干什么呢'
    else:
        client.form('/api/phrase', id=7, reply=1, request_id=_mint_request())
    question.queue(expected_speech, time.monotonic())
    log('focus_question_queued', stage=question.stage, context=question.context,
        window_end_utc=question.decision['window_end_utc'])


def _record_activity_answer(question, memory, configured, current, text, log, confirmed):
    from data_fusion.loopy_voice import parse_focus_reply

    if question.stage == 'activity':
        description, label, source = assess_activity_description(
            text, current['task'], configured, question.decision, memory)
        if not description:
            question.phase = 'closed' if question.retries else 'ready'
            question.retries += 1
            return
        if not memory.record_activity(question.session, question.decision, description, label, source):
            question.phase = 'closed'
            log('focus_activity_window_already_recorded', context=question.context)
            return
        log('focus_activity_recorded', context=question.context, label=label, label_source=source)
        if label is None:
            question.stage, question.phase, question.retries = 'relation', 'ready', 0
            return
    else:
        label, source = parse_focus_reply(text), 'user'
        if not memory.confirm_activity(question.session, question.decision, label):
            log('focus_relation_unresolved', context=question.context)
            question.phase = 'closed'
            return
    question.label, question.label_source, question.phase = label, source, 'closed'
    if source == 'user':
        if question.context != 'inactive_present' and not question.context.startswith('activity_'):
            memory.remember(current['stream_id'], question.sequence, current['task'], question.context, label, text)
        log('focus_relation_confirmed', label=label, context=question.context, seq=question.sequence)
        confirmed(question.decision['task_id'])


def _fit_spoken_feedback(path, task_id, output):
    from data_fusion.focus_learning import fit_activity_model, read_confirmed_loopy_episodes

    with closing(sqlite3.connect(path)) as database:
        episodes = read_confirmed_loopy_episodes(database, task_id=task_id)
    sessions = len({row['session_id'] for row in episodes})
    if sessions < 3:
        return {'status': 'waiting_for_confirmed_sessions', 'sessions': sessions, 'episodes': len(episodes)}
    model = fit_activity_model(episodes)
    path = output / f'focus_activity_candidate_{_mint_request()[:10]}.json'
    with path.open('x', encoding='utf-8') as file:
        json.dump(model, file, ensure_ascii=False, indent=2)
    return {'status': 'candidate_saved', 'sessions': sessions, 'file': path.name}


def _wake_with_reply(client, current, language, log, *, listen=True, input_already_open=False):
    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
    from data_fusion.loopy_dialogue import robot_wav

    _turn_language(client, current, language)
    if listen and not input_already_open:
        client.event('wake')
    if not current.get('audio', {}).get('enabled'):
        return False
    profile, text = ('c-bright', '怎么啦？') if language == 'zh-CN' else ('cosyvoice-native', 'Yes?')
    cached = CachedVoiceSpeaker(profile_id=profile).resolve(text, language)
    try:
        if cached.get('status') == 'ready':
            client.play(robot_wav(cached['wav_bytes']), revision=current['task_revision'],
                        purpose='control', reply=listen)
        else:
            client.form('/api/phrase', id=1, reply=int(listen), request_id=_mint_request())
        log('wake_acknowledgement_queued', language=language, exact_clip=cached.get('status') == 'ready')
        return True
    except RobotError as exc:
        if exc.status != 409:
            raise
        log('wake_acknowledgement_busy', language=language)
        return False


def _accept_recorded_text(client, args, audio_result, captured, seq, log, *, question, memory, previous_language,
                         reply, retry_allowed=True, action_taken=None, configured=None, confirmed=None, mood=None,
                         on_conversation_end=None, accept_pc_chat=None):
    from data_fusion.loopy_voice import canonical_robot_command, is_focus_goal_filler, split_wake_word

    current = client.state()
    if not _same_context(current, captured) or (seq is not None and current.get('recording', {}).get('seq') != seq):
        log('recording_ignored', reason='superseded', seq=seq)
        return None
    def acknowledge():
        if seq is not None:
            client.form('/api/mic/ack', seq=seq)

    bound = (question is not None and question.phase == 'answered' and question.sequence == seq and
             question.matches(current, time.monotonic()))
    text = audio_result.get('text', '').strip()
    if not text or audio_result.get('status') != 'local_ai_transcribed':
        acknowledge()
        log('asr_unusable', seq=seq, status=audio_result.get('status'),
            reason=audio_result.get('reason') or audio_result.get('error_code'),
            speech_detected=bool(audio_result.get('speech_detected')),
            latency_ms=audio_result.get('latency_ms'), source=audio_result.get('source'),
            fallback=audio_result.get('local_asr_fallback_reason'))
        if (retry_allowed and not current.get('speaking') and not current.get('alarm_active') and
                not (bound and question.retries)):
            language = audio_result.get('detected_language') or previous_language
            if audio_result.get('speech_detected') and current.get('audio', {}).get('enabled') and _repeat_unclear_answer(
                    client, current, language, question if bound else None):
                log('asr_repeat_queued', seq=seq, language=language)
                return None
        if bound:
            question.phase = 'closed'
        return None
    matched, command = split_wake_word(text)
    if matched and not command:
        acknowledge()
        language = 'zh-CN' if any('\u3400' <= char <= '\u9fff' for char in text) else previous_language
        _wake_with_reply(client, current, language, log)
        if bound:
            question.phase = 'closed'
        return language
    if matched:
        text = command
    if len(text.encode('utf-8')) > 383:
        acknowledge()
        log('transcript_ignored', seq=seq, reason='firmware_text_limit')
        return None
    language = audio_result.get('detected_language') or args.language
    _turn_language(client, current, language)
    if current.get('awaiting_task') and is_focus_goal_filler(text):
        acknowledge()
        log('focus_goal_waiting_for_words', seq=seq)
        if retry_allowed and current.get('audio', {}).get('enabled') and not current.get('speaking'):
            client.form('/api/phrase', id=4, reply=1, request_id=_mint_request())
            log('asr_repeat_queued', seq=seq, language=language)
        return None
    if _route_spoken_control(client, args, current, text, log, language=language, reply=reply, seq=seq, mood=mood,
                             on_conversation_end=on_conversation_end):
        if action_taken is not None:
            action_taken()
        if bound:
            question.phase = 'closed'
    else:
        command = canonical_robot_command(text)
        mode_command = command in ('我要工作了', '结束专注', '唤醒模式')
        if bound and not mode_command:
            acknowledge()
            _record_activity_answer(question, memory, configured, current, text, log, confirmed)
            return language
        if seq is None:
            try:
                client.form('/api/text', text=command, request_id=_mint_request(),
                            source='pc_voice', task_revision=current['task_revision'])
            except RobotError as exc:
                if (exc.status != 409 or accept_pc_chat is None or mode_command or current.get('awaiting_task') or
                        not accept_pc_chat(current, command, language)):
                    raise
        else:
            client.voice_text(seq, current['task_revision'], command)
        if action_taken is not None and mode_command:
            action_taken()
        log('transcript_accepted', seq=seq, characters=len(text), language=language,
            latency_ms=audio_result.get('latency_ms'),
            source=audio_result.get('source'), fallback=audio_result.get('local_asr_fallback_reason'),
            microphone=audio_result.get('capture_device', 'esp32'),
            bilingual_intent_check=bool(audio_result.get('local_bilingual_intent_check')))
        if bound:
            question.phase = 'closed'
    acknowledge()
    return language


def _bridge(client, args):
    from data_fusion.loopy_dialogue import ChatTurnBuffer
    from data_fusion.loopy_moods import LoopyMoods
    from data_fusion.loopy_voice import (PCWakeListener, canonical_robot_command, is_conversation_end, is_focus_check_request,
                                         is_focus_goal_filler, parse_reminder_control, split_wake_word)

    configured = TaskProfile.from_dict(json.loads(local_path(args.profile).read_text(encoding='utf-8-sig')))
    config = _FOCUS_DEMO_CONFIG if args.focus_demo else (
        FusionConfig(idle_reading_max_seconds=FusionConfig.away_idle_seconds))
    poller = EvidencePoller(timeline=args.timeline, phone=args.phone, camera=args.camera,
                            observations=args.camera_observations)
    base = local_path(args.output_parent)
    base.mkdir(parents=True, exist_ok=True)
    (base / '.gitignore').open('a', encoding='utf-8').close()
    if not (base / '.gitignore').stat().st_size:
        (base / '.gitignore').write_text('*\n', encoding='utf-8')
    output = base / ('loopy_' + uuid4().hex[:12])
    output.mkdir()
    print(str(output), flush=True)
    asr, chat = _voice_backends(args)
    wake = barge_in = keyword_spotter = pc_replies = pc_vad_error = None
    if asr is not None and args.pc_wake:
        microphone = Lock()
        if args.wake_word_runtime is not None:
            from data_fusion.loopy_wake_word import LoopyKeywordSpotter

            keyword_spotter = LoopyKeywordSpotter(local_path(args.wake_word_runtime))
        wake = PCWakeListener(asr, language='auto', microphone_lock=microphone,
                              keyword_spotter=keyword_spotter)
        if args.allow_cloud_chat:
            from data_fusion.loopy_bargein import PCBargeInListener

            barge_in = PCBargeInListener(asr, microphone_lock=microphone)
        if args.pc_reply:
            from data_fusion.loopy_reply_capture import PCReplyCapture, configured_pc_reply_vad

            try:
                detector = configured_pc_reply_vad()
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                pc_vad_error = type(exc).__name__
            else:
                pc_replies = PCReplyCapture(asr, microphone_lock=microphone, speech_detector=detector)
    memory = ContextMemory(base / 'context_memory.sqlite')
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='loopy')
    decision_stream = (output / 'focus_decisions.jsonl').open('x', encoding='utf-8')
    event_stream = (output / 'bridge_events.jsonl').open('x', encoding='utf-8')

    def log(event, **details):
        event_stream.write(json.dumps({'event': event, 'at_utc': now_utc().isoformat(), **details}, ensure_ascii=False) + '\n')
        event_stream.flush()

    def publish_mood(update):
        try:
            client.event('mood', value=update.mood, reply=int(update.explicit))
        except RobotError as error:
            if error.status != 409:
                raise
            log('daily_mood_skipped', reason='board_not_available')
            return False
        log('daily_mood_set', mood=update.mood, reason=update.reason, explicit=update.explicit)
        return True

    def route_mood(current, text, language):
        if current['run_mode'] != 'daily' or current.get('mood_feedback_v1') is not True:
            return False
        update = moods.on_user_text(text, language=language, now=time.monotonic())
        if not update or not publish_mood(update) or not update.explicit:
            return False
        if update.mood == 'angry':
            _wave_after_mood(client, current, text, args.voice_wave, log)
        return True

    last_repair = None

    def log_voice(event, **details):
        nonlocal last_repair
        if event == 'asr_repeat_queued':
            last_repair = time.monotonic()
            if chat_turn.speech_ended is not None:
                details['estimated_after_speech_ms'] = round((last_repair - chat_turn.speech_ended) * 1000)
            if pc_replies is not None and related_question is None:
                prepare_pc_reply(client.state(), after_playback=True)
        log(event, **details)

    def prepare_pc_reply(current, *, after_playback):
        nonlocal pc_input
        if pc_replies is not None and related_question is None:
            token = _mint_request()
            pc_replies.arm(token)
            pc_input = {'token': token, 'state': current, 'after_playback': after_playback, 'heard_start': False,
                        'listening': False, 'done': False, 'result': None}

    def listen_pc_reply(remaining_seconds):
        if pc_input is not None and not (pc_input['done'] or pc_input['listening'] or pc_input['after_playback']):
            pc_input['listening'] = pc_replies.listen(pc_input['token'], remaining_seconds=remaining_seconds)
            if pc_input['listening']:
                log('pc_reply_listening')

    def discard_pending_conversation():
        nonlocal focus_call_until, pending_control, latest_control
        focus_call_until = pending_control = latest_control = None

    def queue_control(phrase, language, captured):
        nonlocal pending_control, latest_control
        if chat is not None and captured.get('audio', {}).get('enabled'):
            latest_control = _mint_request()
            pending_control = (phrase, language, captured, latest_control)

    def queue_feedback_fit(task_id):
        if 'activity_fit' not in jobs:
            future = executor.submit(_fit_spoken_feedback, base / 'context_memory.sqlite', task_id, output)
            jobs['activity_fit'] = (future, None, None)

    def cancel_chat_generation():
        if chat_cancel is not None:
            chat_cancel.set()

    def accept_desktop_chat(captured, text, language):
        latest = client.state()
        if (not _same_context(latest, captured) or latest.get('run_mode') != captured.get('run_mode') or
                latest.get('alarm_active') or latest.get('awaiting_task') or latest.get('speaking') or
                any(latest.get(mode, {}).get('active') for mode in ('mic_test', 'noise_calibration', 'reaction_test'))):
            return False
        cancel_chat_generation()
        chat_turn.append(text, language, time.monotonic())
        log('chat_request_received', language=language, turn_revision=chat_turn.revision, source='confirmed_pc_reply')
        return True

    def clear_chat_turn():
        nonlocal playback, pending_chat_reply, pc_input
        cancel_chat_generation()
        chat_turn.clear()
        playback = None
        pending_chat_reply = None
        if pc_replies is not None:
            pc_replies.disarm()
            pc_input = None
        if barge_in is not None:
            barge_in.disarm()

    def handle_focus_check(text, language, state):
        nonlocal related_question, focus_call_until
        if state['run_mode'] != 'focus' or not is_focus_check_request(text):
            return False
        clear_chat_turn()
        focus_call_until = None
        related_question = current_focus_question(state, time.monotonic())
        if related_question is None:
            related = state.get('evidence_fresh') and state.get('evidence') == 'related'
            if language == 'zh-CN':
                answer = '你现在做的事和任务有关。' if related else '我暂时还无法确认。'
            else:
                answer = 'That looks related to your task.' if related else "I don't have enough evidence yet."
            queue_control(answer, language, state)
        return True

    def current_focus_question(current, cycle):
        if pending_activity is None or asr is None:
            return None
        context, row, fresh_until = pending_activity
        question = ActivityCheck(context, row, output.name, cycle + 45.,
                                 board_evidence='unknown' if args.focus_demo else 'pending',
                                 evidence_until=fresh_until)
        return question if question.matches(current, cycle) else None

    def open_voice_turn(current, language, *, input_already_open=False):
        nonlocal focus_call_until, related_question
        clear_chat_turn()
        daily_nudge.pause()
        related_question = None
        if current['run_mode'] == 'focus':
            focus_call_until = time.monotonic() + 20.
        prepare_pc_reply(current, after_playback=True)
        queued = _wake_with_reply(client, current, language, log, input_already_open=input_already_open)
        if pc_input is not None:
            pc_input['after_playback'] = queued
            if not queued:
                listen_pc_reply(_CONVERSATION_IDLE_SECONDS)

    def handle_wake_event(current, event, source):
        nonlocal focus_call_until, turn_language, last_wake
        command = event['text']
        now = time.monotonic()
        if current.get('alarm_active') and parse_reminder_control(command) != ('stop', None):
            return
        if len(command.encode('utf-8')) > 383:
            return
        normalized = command.rstrip(' .!?。！？').casefold()
        if last_wake and source != last_wake[0] and normalized == last_wake[1] and now - last_wake[2] < 3.:
            return
        last_wake = (source, normalized, now)
        language = (event.get('detected_language') if command else
                    ('zh-CN' if event.get('detected_language') == 'zh-CN' else turn_language)) or turn_language
        if not command or (current.get('awaiting_task') and is_focus_goal_filler(command)):
            open_voice_turn(current, language)
        elif not handle_focus_check(command, language, current):
            _turn_language(client, current, language)
            if _route_spoken_control(client, args, current, command, log, language=language, reply=queue_control,
                                     mood=route_mood, on_conversation_end=discard_pending_conversation):
                clear_chat_turn()
            else:
                if current['run_mode'] == 'focus':
                    focus_call_until = now + 20.
                routed = canonical_robot_command(command)
                client.form('/api/text', text=routed, request_id=_mint_request())
                if routed not in ('我要工作了', '结束专注', '唤醒模式'):
                    _wake_with_reply(client, current, language, log, listen=False)
        turn_language = language
        log(source, has_command=bool(command), decode_ms=event.get('wake_decode_ms'),
            detector=event.get('wake_detector', 'whisper'))

    started = time.monotonic()
    stream_id = cursor = task_revision = recording_seq = monitor = None
    work = InteractionEvidence(focus_demo=args.focus_demo)
    jobs = {}
    chat_text_progress = SimpleQueue()
    next_beat = 0.
    last_voice_pending = None
    last_motion = None
    sent_presence = None
    related_question = None
    pending_activity = None
    warning_display = None
    focus_call_until = None
    turn_language = args.language
    chat_turn = ChatTurnBuffer(quiet_seconds=.5)
    chat_cancel = None
    playback = None
    pc_input = None
    superseded_native_recording = False
    latest_control = None
    pending_control = None
    pending_chat_reply = None
    daily_nudge = DailyNudge()
    moods = LoopyMoods()
    last_wake = None
    consecutive_errors = 0
    try:
        state = client.state()
        log('board_connected', **_snapshot(state))
        if asr is not None:
            log('reply_asr_configured', engine='sensevoice' if asr.sensevoice_available else 'whisper',
                microphone='pc_with_esp32_fallback' if pc_replies else 'esp32',
                pc_speech_gate='silero_onnx' if pc_replies else None, pc_speech_gate_error=pc_vad_error,
                pc_noise_suppression=pc_replies is not None)
        if keyword_spotter is not None:
            log('wake_detector_configured', detector='sherpa-onnx', input='pc_microphone')
        if state.get('voice_pack') not in ('cosyvoice-native', 'c-bright'):
            raise RobotError('selected_voice_pack_required_use_check_speak_for_existing_firmware')
        _turn_language(client, state, args.language)
        if wake is not None:
            wake.start(enabled=True)
        if barge_in is not None:
            barge_in.start()
        if chat is not None and state.get('audio', {}).get('enabled'):
            jobs['voice_warmup'] = (executor.submit(chat.prepare_voices, args.language), state, None)
        if args.start_task:
            client.event('focus_start', task=configured.goal)
        while (not args.duration_seconds or time.monotonic() - started < args.duration_seconds) and not (base / 'stop').exists():
            cycle = time.monotonic()
            try:
                observed = now_utc()
                incoming = poller.read(observed)
                state = client.state()
                if state['stream_id'] != stream_id:
                    stream_id, cursor = state['stream_id'], state['event_seq']
                    task_revision, recording_seq = None, state.get('recording', {}).get('seq')
                    superseded_native_recording = False
                    related_question = None
                    pending_activity = focus_call_until = None
                    clear_chat_turn()
                    latest_control = pending_control = None
                    next_beat = 0.
                    log('stream_sync', stream_id=stream_id, voice_feedback=state.get('voice_feedback_v1') is True,
                        mood_feedback=state.get('mood_feedback_v1') is True)
                if state['task_revision'] != task_revision:
                    task_revision = state['task_revision']
                    task = state.get('task', '')
                    profile = profile_for_task(configured, task) if task else None
                    monitor = LiveFocus(profile, start_utc=observed, config=config) if profile else None
                    work = InteractionEvidence(focus_demo=args.focus_demo)
                    moods = LoopyMoods()
                    related_question = None
                    pending_activity = focus_call_until = None
                    warning_display = None
                    clear_chat_turn()
                    latest_control = pending_control = None
                    log('task_sync', task_revision=task_revision, mode=state['run_mode'], has_task=bool(task),
                        configured_profile=profile is configured)
                if args.focus_demo and state.get('focus_demo_supported') is not True:
                    raise RuntimeError('The connected firmware has no focus demonstration support')
                if (state.get('focus_demo_supported') and state['run_mode'] == 'focus' and state.get('task') and
                        not state.get('awaiting_task') and not state.get('alarm_active') and
                        bool(state.get('focus_demo')) != args.focus_demo):
                    client.event('focus_demo', value='on' if args.focus_demo else 'off', task_revision=task_revision)
                    if args.focus_demo:
                        log('focus_demo_enabled', task_revision=task_revision, gentle_seconds=5, firm_after_seconds=5)
                if args.focus_demo and state.get('focus_demo') and state['run_mode'] == 'focus':
                    phase = (state.get('evidence'), state.get('warning_level'))
                    if phase != warning_display:
                        warning_display = phase
                        log('focus_warning_state', evidence=phase[0], level=phase[1], face=state.get('display_face'))
                work.ingest(incoming, observed)
                presence = work.presence(observed)
                if (state['voice_mode'] == 'chat' and
                        not state.get('speaking') and not state.get('audio', {}).get('recording')):
                    client.event('voice_mode', value='wake', announce=0)
                if barge_in is not None:
                    interruption = barge_in.poll()
                    matching_playback = (playback is not None and state.get('speaking') and
                                         (state['run_mode'] == 'daily' or focus_call_until is not None) and
                                         not state.get('alarm_active'))
                    if interruption and matching_playback and interruption['token'] == playback['revision']:
                        barge_in.disarm()
                        playback = None
                        cancel_chat_generation()
                        _turn_language(client, state, interruption['language'])
                        text = interruption['text']
                        if not is_conversation_end(text):
                            client.event('wake')  # Stop the speaker and allow the user to continue speaking.
                        if _route_spoken_control(client, args, state, text, log, language=interruption['language'],
                                                 reply=queue_control, mood=route_mood,
                                                 on_conversation_end=discard_pending_conversation):
                            clear_chat_turn()
                        else:
                            chat_turn.end_speech(interruption['captured_at'] - .36)
                            chat_turn.append(text, interruption['language'], interruption['captured_at'])
                            prepare_pc_reply(state, after_playback=False)
                            listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                            log('chat_interrupted_by_user', turn_revision=chat_turn.revision,
                                latency_ms=interruption['latency_ms'])
                        state = client.state()
                    elif matching_playback:
                        barge_in.arm(playback['revision'], playback['reply'], playback['audio'])
                    else:
                        barge_in.disarm()
                if wake is not None:
                    wake_event = wake.poll_event()
                    if wake_event is not None:
                        handle_wake_event(state, wake_event, 'pc_wake')
                        state = client.state()
                    mic_clip = state.get('recording') or {}
                    clip_blocks_wake = mic_clip.get('ready') and (keyword_spotter is None or
                                                                  not mic_clip.get('wake_candidate'))
                    asr_blocks_wake = 'asr' in jobs and (keyword_spotter is None or
                        not jobs['asr'][1].get('recording', {}).get('wake_candidate'))
                    wake.set_armed((state['voice_mode'] == 'wake' or state.get('alarm_active')) and
                                   playback is None and not state.get('speaking') and
                                   (pc_input is None or pc_input['done']) and
                                   not state.get('input_open') and
                                   (state.get('board_wake_capture') is True or not state.get('audio', {}).get('recording')) and
                                   not clip_blocks_wake and not asr_blocks_wake,
                                   keyword_only=not state.get('alarm_active'))
                recording = state.get('recording') or {}
                voice_pending = bool(not playback and (
                    chat_turn.text or pending_control or 'chat' in jobs or 'control' in jobs or
                    (recording.get('ready') and not recording.get('wake_candidate'))))
                focus_motion = not args.focus_demo or (state['run_mode'] == 'focus' and state.get('focus_demo') is True)
                motion = _hardware_motion(state, args.clear_arm and focus_motion)
                heartbeat_due = cycle >= next_beat or voice_pending != last_voice_pending or motion != last_motion
                if heartbeat_due:
                    client.form('/api/bridge', asr=int(asr is not None), wake=int(wake is not None and wake.ready),
                                board_wake=int(wake is not None and state.get('board_wake_capture') is True and
                                               not (chat_turn.text or pending_control or 'chat' in jobs or 'control' in jobs)),
                                chat=int(args.allow_cloud_chat and chat is not None), voice_pending=int(voice_pending),
                                motion=int(motion))
                    last_voice_pending = voice_pending
                    last_motion = motion
                    next_beat = cycle + 5
                # A confirmed user question takes precedence over a stale
                # camera absence while its reply is still being delivered.
                addressed_turn = bool(chat_turn.text and (voice_pending or playback))
                board_presence = 'present' if addressed_turn else presence
                if heartbeat_due or (board_presence != sent_presence and board_presence in ('present', 'absent')):
                    client.event('presence', value=board_presence)
                    if board_presence != sent_presence:
                        log('presence_sent', presence=board_presence, addressed_turn=addressed_turn)
                        sent_presence = board_presence
                if (heartbeat_due and state['run_mode'] == 'daily' and state.get('mood_feedback_v1') and
                        not voice_pending and not state.get('input_open') and not state.get('speaking') and
                        not state.get('alarm_active')):
                    pc_sample = max((item for item in work.recent.values()
                                     if item.source == 'pc' and item.values.get('status') == 'ok'),
                                    key=lambda item: item.observed_at, default=None)
                    idle = (pc_sample.values.get('idle_seconds') if pc_sample and
                            (observed - pc_sample.observed_at).total_seconds() < 5. else None)
                    update = moods.observe(presence, idle_seconds=idle, now=cycle)
                    if update is not None:
                        publish_mood(update)

                if monitor is not None and state['run_mode'] == 'focus' and not state.get('awaiting_task'):
                    monitor.ingest(incoming, received_utc=observed)
                    decisions = monitor.advance(observed)
                    for row in decisions:
                        decision_stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    decision_stream.flush()
                    if decisions:
                        fresh_at = now_utc()
                        row = decisions[-1]
                        observed_age = round((fresh_at - _time(row['window_end_utc'])).total_seconds() * 1000)
                        value, context, phrase = work.classify(row, now=fresh_at, memory=memory, task=state['task'],
                                                               firmware_warns=state.get('auto_motion_guarded') is True)
                        if observed_age < _FOCUS_EVIDENCE_SECONDS * 1000:
                            ambiguous = value in ('uncertain', 'unverified')
                            fresh_until = time.monotonic() + _FOCUS_EVIDENCE_SECONDS - observed_age / 1000.
                            if related_question and (context != related_question.context or not ambiguous):
                                related_question = None
                            if related_question is not None:
                                related_question.evidence_until = fresh_until
                            pending_activity = (context, row, fresh_until) if ambiguous else None
                            # The demo's squint is reserved for an actual warning episode.
                            board_value = 'unknown' if args.focus_demo and (ambiguous or value == 'pending') else value
                            if ambiguous and not args.focus_demo:
                                board_value = 'pending'
                            client.event('evidence', value=board_value, task_revision=task_revision, context=context,
                                         sample_age_ms=max(0, observed_age))
                            log('evidence_accepted', value=value, board_value=board_value, context=context, task_revision=task_revision,
                                window_end_utc=row['window_end_utc'], pc_alert=row['alert'], age_ms=observed_age)
                            if phrase is not None:
                                client.form('/api/phrase', id=phrase, reply=0, request_id=_mint_request())
                                log('warning_queued', phrase=phrase, window_end_utc=row['window_end_utc'])

                events = client.events(cursor)
                if events['stream_id'] != stream_id or events.get('gap'):
                    stream_id = None
                    continue
                if any((event['type'] == 'double_tap' or event['type'] == 'physical_touch' and event.get('text') == 'double') and
                       not event.get('demo') and event.get('task_revision') == task_revision
                       for event in events['events']):
                    if state.get('input_open') and not state.get('alarm_active'):
                        open_voice_turn(state, turn_language, input_already_open=True)
                        log('voice_input_gesture', gesture='double')
                        state = client.state()
                focus_addressed = (focus_call_until is not None and
                                   (cycle <= focus_call_until or bool(chat_turn.text or playback)))
                chatting = (args.allow_cloud_chat and chat is not None and
                            (state['run_mode'] == 'daily' or (args.allow_focus_chat and focus_addressed)) and
                            not state.get('alarm_active'))
                if not chatting and (chat_turn.text or (playback and not playback.get('proactive'))):
                    clear_chat_turn()
                for event in events['events']:
                    cursor = max(cursor, event['seq'])
                    if event.get('demo') or event.get('task_revision') != task_revision:
                        continue
                    kind = event['type']
                    if pc_input is not None and pc_input['after_playback']:
                        if kind == 'robot_speech_started':
                            pc_input['heard_start'] = True
                        elif (kind == 'robot_speech_finished' and pc_input['heard_start']) or kind == 'speech_error':
                            pc_input['after_playback'] = False
                            if kind == 'robot_speech_finished':
                                listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                    if kind == 'input_timeout' and not (chat_turn.text or state.get('speaking') or state.get('processing')):
                        if pc_replies is not None:
                            pc_replies.disarm()
                            pc_input = None
                        focus_call_until = None
                    if kind == 'recording_cancelled':
                        superseded_native_recording = False
                    if kind == 'input_opened' and focus_addressed:
                        focus_call_until = max(focus_call_until, cycle + state.get('reply_remaining_ms', 0) / 1000.)
                    if kind in ('robot_speech_finished', 'robot_speech_started', 'speech_error', 'arm_started', 'arm_stopped',
                                'timer_fired', 'physical_touch', 'wake_event', 'input_opened', 'input_timeout',
                                'pc_voice_accepted'):
                        log('firmware_event', kind=kind, seq=cursor)
                    if playback is not None:
                        if kind == 'robot_speech_started':
                            playback['started'] = True
                            if not playback.get('proactive'):
                                log('chat_reply_started', turn_revision=playback['revision'],
                                    estimated_after_speech_ms=round((time.monotonic() - playback['speech_end_at']) * 1000))
                        elif kind == 'robot_speech_finished' and playback['started']:
                            if playback.get('proactive'):
                                chat.remember_opening(playback['reply'])
                                log('daily_nudge_completed')
                            else:
                                chat.remember_turn(playback['text'], playback['reply'])
                                chat_turn.committed(playback['revision'])
                                log('chat_turn_completed')
                            playback = None
                            if barge_in is not None:
                                barge_in.disarm()
                            prepare_pc_reply(state, after_playback=False)
                            listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                            if state['run_mode'] == 'focus':
                                focus_call_until = cycle + _CONVERSATION_IDLE_SECONDS
                        elif kind in ('robot_speech_cancelled', 'stale_speech_cancelled', 'speech_start_timeout',
                                      'audio_error', 'speech_error', 'physical_touch'):
                            playback = None
                    if related_question is not None:
                        related_question.observe(kind, event)
                    if (kind == 'focus_answer_for_pc' and focus_call_until is not None and
                            cycle <= focus_call_until and event.get('text')):
                        text = event['text']
                        language = 'zh-CN' if any('\u3400' <= char <= '\u9fff' for char in text) else 'en-US'
                        if handle_focus_check(text, language, state):
                            continue
                        if chatting:
                            cancel_chat_generation()
                            chat_turn.append(text, language, time.monotonic())
                            log('chat_request_received', seq=cursor, language=language, turn_revision=chat_turn.revision)
                    if not chatting:
                        continue
                    if kind == 'voice_started':
                        if focus_addressed:
                            # The board accepted speech within an open input window.
                            focus_call_until = max(focus_call_until, cycle + 18.)
                        if not chat_turn.text:
                            chat_turn.begin_speech()
                    elif kind == 'utterance_ready' and chat_turn.waiting_for_transcript:
                        # The board has already waited 9,600 quiet samples at 16 kHz.
                        chat_turn.end_speech(time.monotonic() - _BOARD_END_SILENCE_SECONDS)
                    elif kind in ('recording_cancelled', 'utterance_ready_truncated') and chat_turn.waiting_for_transcript:
                        chat_turn.finish_input(time.monotonic())
                    elif kind == 'chat_text_for_pc' and event.get('text'):
                        text = event['text']
                        language = 'zh-CN' if any('\u3400' <= char <= '\u9fff' for char in text) else 'en-US'
                        cancel_chat_generation()
                        chat_turn.append(text, language, time.monotonic())
                        log('chat_request_received', seq=cursor, language=language, turn_revision=chat_turn.revision)
                transcript_forwarded = False
                if pc_replies is not None and related_question is None and not state.get('alarm_active'):
                    remaining = state.get('reply_remaining_ms', 0)
                    waiting_to_reply = (state.get('processing') and state.get('voice_pending') and
                                        state.get('input_open') and not state.get('speaking'))
                    previous = (pc_input.get('result') or {}).get('capture_status') if pc_input else None
                    if (waiting_to_reply and (pc_input is None or pc_input['done']) and 'asr' not in jobs and
                            previous != 'capture_error'):
                        prepare_pc_reply(state, after_playback=False)
                        listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                    open_window = remaining > 0 and state.get('input_open') and not state.get('speaking')
                    if pc_input is None and open_window:
                        prepare_pc_reply(state, after_playback=False)
                    if pc_input is not None and not pc_input['done']:
                        if open_window:
                            if pc_input['heard_start'] and not state.get('speaking') and not state.get('reply_preparing'):
                                pc_input['after_playback'] = False
                            listen_pc_reply(remaining / 1000.)
                        native_clip = state.get('recording') or {}
                        if not pc_input['listening'] and native_clip.get('ready') and not native_clip.get('wake_candidate'):
                            pc_replies.disarm()
                            pc_input['done'] = True
                            log('pc_reply_fallback', status='board_clip_ready')
                        outcome = pc_replies.poll()
                        if outcome is not None and outcome['token'] == pc_input['token']:
                            pc_input['result'] = outcome
                        outcome = pc_input['result']
                        if outcome is not None:
                            current = client.state()
                            native = current.get('recording') or {}
                            decoded = outcome.get('transcription')
                            pc_heard = decoded and decoded.get('speech_detected')
                            native_ready = native.get('ready') and not native.get('wake_candidate')
                            wait_for_native_tail = (_active_reply_recording(current) and not native_ready and
                                                    time.monotonic() - outcome['decoded_at'] < .9)
                            if not wait_for_native_tail:
                                pc_input['done'] = True
                                if (pc_heard and not (native_ready and not decoded.get('text')) and
                                        _same_context(current, pc_input['state'])):
                                    seq = native['seq'] if native_ready else None
                                    recorded_end = outcome['captured_at'] - .5
                                    chat_turn.end_speech(recorded_end)
                                    try:
                                        accepted = _accept_recorded_text(
                                            client, args, dict(decoded, capture_device='pc'), pc_input['state'], seq, log_voice,
                                            question=None, memory=memory, previous_language=turn_language,
                                            reply=queue_control, action_taken=clear_chat_turn, configured=configured,
                                            confirmed=queue_feedback_fit, retry_allowed=not chat_turn.text, mood=route_mood,
                                            on_conversation_end=discard_pending_conversation,
                                            accept_pc_chat=accept_desktop_chat if chatting else None)
                                    except RobotError as exc:
                                        if exc.status != 409:
                                            raise
                                        if time.monotonic() - outcome['decoded_at'] < 1.8:
                                            pc_input['done'] = False
                                        else:
                                            log('pc_reply_fallback', status='native_input_unavailable')
                                            if chat_turn.waiting_for_transcript:
                                                chat_turn.finish_input(time.monotonic(), keep_speech_end=True)
                                    else:
                                        if seq is not None:
                                            recording_seq = seq
                                        if accepted is not None:
                                            superseded_native_recording = seq is None and _active_reply_recording(current)
                                            turn_language = accepted
                                            transcript_forwarded = True
                                            daily_nudge.pause()
                                        if chat_turn.waiting_for_transcript:
                                            chat_turn.finish_input(time.monotonic(), keep_speech_end=True)
                                else:
                                    log('pc_reply_fallback', status=outcome['capture_status'],
                                        error_type=outcome.get('error_type'), stage=outcome.get('failure_stage'),
                                        error_code=outcome.get('numeric_error_code'))
                if related_question and (related_question.phase == 'closed' or cycle >= related_question.expires_at or
                                         presence != 'present' or state.get('run_mode') != 'focus'):
                    if related_question.phase == 'closed':
                        work.confirm_current_activity(related_question, observed)
                    related_question = None
                if ((related_question is None or related_question.phase == 'ready') and
                        presence == 'present' and state.get('audio', {}).get('enabled') and
                        not state.get('speaking') and not state.get('input_open') and not state.get('alarm_active') and
                        not state.get('reply_preparing') and not state.get('processing') and
                        not state.get('audio', {}).get('recording') and
                        not (state.get('recording', {}).get('ready') and not state['recording'].get('wake_candidate')) and
                        not chat_turn.text and playback is None and not pending_control and 'control' not in jobs and
                        'asr' not in jobs):
                    question = related_question
                    if question is None and args.focus_demo and pending_activity is not None and work.question_due(pending_activity[0], cycle):
                        question = current_focus_question(state, cycle)
                    if question is not None and question.matches(state, cycle):
                        try:
                            _speak_activity_check(client, state, question, turn_language, log)
                        except RobotError as exc:
                            if exc.status != 409:
                                raise
                        else:
                            if question.stage == 'activity' and question.retries == 0:
                                work.last_question = (question.context, cycle)
                            related_question = question
                voice_busy = any(kind in jobs for kind in ('chat', 'control', 'daily_nudge', 'voice_warmup'))
                available = (state['run_mode'] == 'daily' and presence == 'present' and chat is not None and
                             state.get('audio', {}).get('enabled') and not state.get('alarm_active'))
                if state['run_mode'] != 'daily' or presence == 'absent':
                    daily_nudge.pause()
                if pending_control and not voice_busy and playback is None and not state.get('alarm_active'):
                    phrase, language, requested_state, sequence = pending_control
                    jobs['control'] = (executor.submit(chat.speak, phrase, language), requested_state, sequence)
                    pending_control = None
                elif (chatting and not voice_busy and playback is None and not state.get('speaking') and
                      pending_chat_reply is None and not transcript_forwarded and
                      not _reply_voice_busy(state, pc_input, pc_replies, preparing=True)):
                    turn = chat_turn.take_ready(time.monotonic())
                    if turn:
                        revision, text, language = turn
                        chat_cancel = Event()
                        jobs['chat'] = (executor.submit(chat.generate_turn, text, language, cancelled=chat_cancel,
                                                       progress=lambda timing, rev=revision: chat_text_progress.put((rev, timing))),
                                        state, revision)
                        elapsed = time.monotonic() - chat_turn.ready_at + chat_turn.quiet_seconds
                        log('chat_turn_submitted', turn_revision=revision, estimated_after_speech_ms=round(elapsed * 1000))
                if (available and not voice_busy and 'control' not in jobs and not pending_control and not chat_turn.text and
                        not chat_turn.waiting_for_transcript and playback is None and not state.get('input_open') and
                        not state.get('speaking') and not state.get('audio', {}).get('recording') and
                        not state.get('recording', {}).get('ready') and 'asr' not in jobs and 'chat' not in jobs):
                    nudge = daily_nudge.take(cycle, hour=observed.astimezone(ZoneInfo(args.zone)).hour,
                                             last_task=state.get('last_task'), language=turn_language)
                    if nudge:
                        job = executor.submit(chat.speak, nudge, turn_language)
                        jobs['daily_nudge'] = (job, state, (chat_turn.revision, nudge))

                while True:
                    try:
                        ready_revision, timing = chat_text_progress.get_nowait()
                    except Empty:
                        break
                    if ready_revision == chat_turn.revision:
                        log('chat_text_ready', turn_revision=ready_revision, **timing)

                recording = state.get('recording') or {}
                seq = recording.get('seq')
                if (asr is not None and recording.get('ready') and seq != recording_seq and 'asr' not in jobs and
                        (pc_input is None or pc_input['done'] or related_question is not None or
                         (chat_turn.text and not pc_replies.speech_in_progress and not recording.get('wake_candidate')))):
                    wake_candidate = recording.get('wake_candidate') is True
                    focus_input_closed = (state['run_mode'] == 'focus' and not state.get('awaiting_task') and
                                          not wake_candidate and
                                          (related_question is None or related_question.sequence != seq) and
                                          (focus_call_until is None or cycle > focus_call_until))
                    if superseded_native_recording and not wake_candidate:
                        client.form('/api/mic/ack', seq=seq)
                        superseded_native_recording = False
                        log('recording_ignored', reason='already_transcribed_on_pc', seq=seq)
                    elif wake_candidate and (wake is None or recording.get('samples', 0) > 16000 * 5):
                        client.form('/api/mic/ack', seq=seq)
                    elif recording.get('truncated') or focus_input_closed:
                        client.form('/api/mic/ack', seq=seq)
                        log('recording_ignored', reason='focus_requires_wake' if focus_input_closed else 'truncated', seq=seq)
                    else:
                        data = client.recording(seq)
                        if wake_candidate:
                            future = executor.submit(asr.transcribe_wake, data, duration=(len(data) - 44) / 32000)
                        else:
                            future = executor.submit(asr.transcribe, data, language='auto')
                        jobs['asr'] = (future, state, seq)
                    recording_seq = seq
                for kind, (future, captured, sequence) in list(jobs.items()):
                    if not future.done():
                        continue
                    del jobs[kind]
                    try:
                        result = future.result()
                        if kind == 'voice_warmup':
                            log('chat_voice_ready', language=args.language,
                                voices=result,
                                runtime=chat.voice_runtime_info())
                        elif kind == 'activity_fit':
                            log('focus_activity_training', **result)
                        elif kind == 'asr':
                            if result.get('error_code') == 'local_decoder_busy':
                                recording_seq = None
                                continue
                            if captured.get('recording', {}).get('wake_candidate') is True:
                                current = client.state()
                                if _wake_recording_matches(current, captured, sequence):
                                    client.form('/api/mic/ack', seq=sequence)
                                    matched, command = split_wake_word(result.get('text', ''))
                                    log('board_wake_candidate', seq=sequence, matched=matched, status=result.get('status'),
                                        decode_ms=result.get('latency_ms'))
                                    if (matched and result.get('status') == 'local_ai_transcribed' and
                                            not current.get('input_open') and not current.get('speaking')):
                                        handle_wake_event(current, {'text': command,
                                                          'detected_language': result.get('detected_language'),
                                                          'wake_decode_ms': result.get('latency_ms')}, 'board_wake')
                                continue
                            asr_ready_at = time.monotonic()
                            accepted_language = _accept_recorded_text(client, args, result, captured, sequence, log_voice,
                                                                  question=related_question, memory=memory,
                                                                  previous_language=turn_language,
                                                                  reply=queue_control,
                                                                  action_taken=clear_chat_turn,
                                                                  configured=configured,
                                                                  confirmed=queue_feedback_fit,
                                                                  mood=route_mood,
                                                                  on_conversation_end=discard_pending_conversation,
                                                                  retry_allowed=related_question is not None or
                                                                  (not chat_turn.text and
                                                                   (captured['run_mode'] == 'daily' or focus_addressed) and
                                                                   (last_repair is None or asr_ready_at - last_repair >= 12.)))
                            if accepted_language is not None:
                                turn_language = accepted_language
                                transcript_forwarded = True
                                daily_nudge.pause()
                            if chat_turn.waiting_for_transcript:
                                chat_turn.finish_input(time.monotonic(), keep_speech_end=True)
                        elif kind == 'control':
                            latest = client.state()
                            if sequence == latest_control and _same_context(latest, captured) and not latest.get('alarm_active'):
                                client.play(result, revision=latest['task_revision'], purpose='control', reply=True)
                                log('local_control_audio_queued')
                        elif kind == 'daily_nudge':
                            latest = client.state()
                            revision, phrase = sequence
                            if (playback is None and pending_control is None and 'control' not in jobs and
                                    revision == chat_turn.revision and _same_context(latest, captured) and
                                    latest['run_mode'] == 'daily' and presence == 'present' and
                                    not latest.get('alarm_active') and not latest.get('input_open') and
                                    not latest.get('speaking') and not latest.get('audio', {}).get('recording') and
                                    not latest.get('recording', {}).get('ready') and 'asr' not in jobs):
                                client.play(result, revision=latest['task_revision'], purpose='chat', reply=True)
                                playback = {'revision': revision, 'reply': phrase, 'audio': result, 'started': False,
                                            'proactive': True}
                                log('daily_nudge_queued')
                        elif kind == 'chat' and result is not None:
                            pending_chat_reply = (result, captured, sequence, 0)
                    except (RobotError, RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
                        log('voice_failed', kind=kind, reason=type(exc).__name__)
                        if kind == 'chat' and sequence == chat_turn.revision:
                            clear_chat_turn()
                            if not state.get('alarm_active') and presence == 'present':
                                client.event('wake')
                # A real continuation updates the revision after transcription. A discarded
                # recording must not cancel an already-rendered response.
                if pending_chat_reply is not None and 'asr' not in jobs and not transcript_forwarded:
                    result, captured, sequence, retries = pending_chat_reply
                    latest = client.state()
                    addressed_focus_reply = latest['run_mode'] == 'focus' and args.allow_focus_chat and focus_addressed
                    if (sequence != chat_turn.revision or not _same_context(latest, captured) or
                            not (latest['run_mode'] == 'daily' or addressed_focus_reply) or latest.get('alarm_active')):
                        pending_chat_reply = None
                        log('chat_reply_superseded', turn_revision=sequence)
                    elif (time.monotonic() >= chat_turn.ready_at and not latest.get('speaking') and
                          (not latest.get('recording', {}).get('ready') or
                           latest.get('recording', {}).get('wake_candidate')) and
                          not _reply_voice_busy(latest, pc_input, pc_replies)):
                        pending_chat_reply = None
                        purpose = 'control' if addressed_focus_reply or latest.get('presence') == 'absent' else 'chat'
                        try:
                            client.play(result.audio, revision=latest['task_revision'], purpose=purpose, reply=True)
                        except RobotError as exc:
                            if exc.status in (409, 503) and retries < 2:
                                pending_chat_reply = (result, captured, sequence, retries + 1)
                                log('chat_playback_retry', turn_revision=sequence, status=exc.status)
                            else:
                                clear_chat_turn()
                                log('voice_failed', kind='chat', reason=str(exc))
                        except (RuntimeError, ValueError, OSError) as exc:
                            clear_chat_turn()
                            log('voice_failed', kind='chat', reason=type(exc).__name__)
                        else:
                            playback = {'revision': sequence, 'text': chat_turn.text,
                                        'reply': result.text, 'audio': result.audio, 'started': False,
                                        'speech_end_at': chat_turn.ready_at - chat_turn.quiet_seconds}
                            if pc_replies is not None:
                                pc_replies.disarm()
                                pc_input = None
                            log('chat_audio_queued', turn_revision=sequence, calls=chat.calls,
                                estimated_usd=str(chat.reserved), voice=chat.last_render_voice,
                                runtime=getattr(chat.worker, 'runtime_info', {}), **result.timing_ms)
                consecutive_errors = 0
            except RobotError as exc:
                consecutive_errors += 1
                if consecutive_errors == 1:
                    log('robot_link_error', reason=str(exc))
                if exc.status == 401 or consecutive_errors >= 30:
                    raise
            if pc_input is not None and not pc_input['done'] and not pc_input['listening']:
                poll_seconds = .1
            else:
                poll_seconds = .25 if (playback is not None or pending_chat_reply is not None or voice_busy or
                                       state.get('input_open') or state.get('recording', {}).get('ready')) else .5
            wait_seconds = max(.1, poll_seconds - (time.monotonic() - cycle))
            if wake is None:
                time.sleep(wait_seconds)
            else:
                wake.wait(wait_seconds)
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        log('bridge_failed', reason=type(exc).__name__)
        raise
    finally:
        log('bridge_closed')
        if stream_id is not None:
            try:
                if args.focus_demo and task_revision is not None:
                    latest = client.state()
                    if latest.get('stream_id') == stream_id and latest.get('focus_demo'):
                        client.event('focus_demo', value='off', task_revision=latest['task_revision'])
            except RobotError:
                pass
            try:
                client.form('/api/bridge', asr=0, wake=0, board_wake=0, chat=0, voice_pending=0, motion=0)
            except RobotError:
                pass
        if wake is not None:
            wake.close()
        if pc_replies is not None:
            pc_replies.close()
        if barge_in is not None:
            barge_in.close()
        cancel_chat_generation()
        executor.shutdown(wait=True, cancel_futures=True)
        if chat is not None:
            chat.close()
        memory.close()
        decision_stream.close()
        event_stream.close()


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    check, run = (sub.add_parser(name) for name in ('check', 'run'))
    for action in (check, run):
        action.add_argument('--address', required=True, help="Loopy's private LAN IP, port 80")
        action.add_argument('--firmware-zip', type=Path, help='Read the local board token from your firmware archive if present')
    check.add_argument('--public-only', action='store_true')
    audio = check.add_mutually_exclusive_group()
    audio.add_argument('--speak', help='Audition one phrase using the selected local voice, never stock speech')
    audio.add_argument('--play-wav', type=Path, help='Play a previously approved local voice clip through the ESP32')
    check.add_argument('--language', choices=('zh-CN', 'en-US'), default='en-US')
    check.add_argument('--mic-check', action='store_true', help='Open one live listening window and identify the language locally')
    check.add_argument('--speaker-gain', type=int, choices=range(100, 501, 25), metavar='100..500')
    run.add_argument('--profile', type=Path, required=True)
    run.add_argument('--timeline', type=Path, action='append', default=[])
    run.add_argument('--phone', type=Path, action='append', default=[])
    run.add_argument('--camera', type=Path)
    run.add_argument('--camera-observations', type=Path)
    run.add_argument('--output-parent', type=Path, default=Path('data/Fusion/loopy_bridge'))
    run.add_argument('--start-task', action='store_true', help='Start the configured task instead of waiting for user input')
    run.add_argument('--focus-demo', action='store_true', help='Use the opt-in 5+5 second focus demonstration')
    run.add_argument('--language', choices=('zh-CN', 'en-US'), default='en-US', help='Initial reply language; voice turns are detected automatically')
    run.add_argument('--zone', default='Europe/London')
    run.add_argument('--no-asr', action='store_true')
    run.add_argument('--pc-wake', action='store_true', help='Use the local PC microphone for in-memory Loopy wake detection')
    run.add_argument('--pc-reply', action='store_true', help='Use the PC microphone in explicitly opened reply windows')
    run.add_argument('--wake-word-runtime', type=Path, help='Use the isolated local Sherpa-ONNX wake-word model')
    run.add_argument('--whisper-model', type=Path)
    run.add_argument('--sensevoice-model', type=Path, help='Optional local Sherpa-ONNX SenseVoice int8 model directory')
    run.add_argument('--speech-cuda-packages', type=Path, help='Use the selected voice models with an isolated CUDA PyTorch directory')
    run.add_argument('--qwen-graph-packages', type=Path, help='Optional CUDA graph acceleration for the local C Bright voice')
    run.add_argument('--fast-english', action='store_true', help='Use the approved fast local English voice with Warm B fallback')
    run.add_argument('--original-chinese', action='store_true', help='Render C Bright with its original synthesis backend')
    run.add_argument('--clear-arm', action='store_true', help='Enable the calibrated gesture only with the stick removed and the movement area clear')
    run.add_argument('--voice-wave', action='store_true',
                     help='Enable the explicit daily-mode arm wave with the stick removed and the movement area clear')
    run.add_argument('--duration-seconds', type=int, default=0)
    run.add_argument('--allow-cloud-chat', action='store_true', help='Send daily-mode utterance text to OpenAI for chat')
    run.add_argument('--allow-focus-chat', action='store_true', help='Extend cloud chat to explicit user wake turns during focus')
    run.add_argument('--chat-max-usd', help='Maximum estimated daily-mode chat spend for this run')
    args = parser.parse_args(argv)
    if args.mode == 'run' and (args.duration_seconds < 0 or (args.allow_cloud_chat and args.chat_max_usd is None)):
        parser.error('specify a nonnegative duration and a chat budget if cloud chat is enabled')
    if args.mode == 'run' and args.allow_focus_chat and not (args.allow_cloud_chat and args.pc_wake):
        parser.error('--allow-focus-chat requires --allow-cloud-chat and --pc-wake')
    if args.mode == 'run' and args.wake_word_runtime is not None and (not args.pc_wake or args.no_asr):
        parser.error('--wake-word-runtime requires --pc-wake and local speech input')
    if args.mode == 'run' and args.pc_reply and (not args.pc_wake or args.no_asr):
        parser.error('--pc-reply requires --pc-wake and local speech input')
    if args.mode == 'run' and args.voice_wave and args.no_asr:
        parser.error('--voice-wave requires local speech input')
    if args.mode == 'run' and args.focus_demo and args.no_asr:
        parser.error('--focus-demo requires local speech input')
    if args.mode == 'run' and args.qwen_graph_packages is not None and args.speech_cuda_packages is None:
        parser.error('--qwen-graph-packages requires --speech-cuda-packages')
    if args.mode == 'run' and args.fast_english and args.qwen_graph_packages is None:
        parser.error('--fast-english requires --qwen-graph-packages')
    if args.mode == 'run' and args.sensevoice_model is not None and args.no_asr:
        parser.error('--sensevoice-model requires local speech input')
    if args.mode == 'check' and args.public_only and (args.speak or args.play_wav or args.mic_check or args.speaker_gain is not None):
        parser.error('audio and gain changes require authentication')
    try:
        if args.mode == 'check' and args.public_only:
            token = None
        elif args.firmware_zip:
            token = token_from_firmware_zip(local_path(args.firmware_zip))
        else:
            token = os.environ.get('LOOPY_CONTROL_TOKEN') or getpass('Loopy control token: ')
        if token == '':
            raise ValueError('A control token is required')
        client = LoopyClient(args.address, token)
        if args.mode == 'check':
            _check_device(client, args)
        else:
            _bridge(client, args)
    except (RobotError, ValueError, OSError) as exc:
        parser.exit(2, f'Loopy stopped: {exc}\n')


if __name__ == '__main__':
    main()
