"""Run the local FocusBuddy-to-Loopy ESP32 bridge, or inspect a board."""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from contextlib import closing
from getpass import getpass
import json
import os
import re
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
from data_fusion.focus_decision import FusionConfig, TaskProfile, WORK
from data_fusion.focus_live import EvidencePoller, LiveFocus
from data_fusion.focus_content import TaskRelevance
from data_fusion.focus_topic_review import configured_cloud
from data_fusion.focus_corrections import WarningLearning, parse_focus_feedback
from data_fusion.loopy_focus_policy import LocalReview, WarningPolicy
from data_fusion.loopy_bridge import (
    FOCUS_FEEDBACK_PHRASES, ActivityCheck, ContextMemory, DailyNudge, InteractionEvidence,
    assess_activity_description, live_task_defaults, profile_for_task,
)
from data_fusion.loopy_robot import LoopyClient, RobotError, token_from_firmware_zip
from data_fusion.sensing_alignment import _time


_BOARD_END_SILENCE_SECONDS = .6
_CONVERSATION_IDLE_SECONDS = 10.
_MODE_REPLIES = {
    'focus': {'en-US': "I'm in focus mode.", 'zh-CN': '现在是专注模式。'},
    'daily': {'en-US': "Daily mode is on.", 'zh-CN': '现在是日常模式。'},
}
_FOCUS_EVIDENCE_SECONDS = 10.
_FOCUS_DEMO_CONFIG = FusionConfig(window_seconds=2, recent_input_seconds=15., idle_reading_max_seconds=45.,
                                  hold_phone_while_corroborated=True, phone_receipt_max_age=16.,
                                  allow_device_activity_without_camera=True, confirmed_desktop_idle_seconds=25.)


def now_utc():
    return datetime.now(timezone.utc)


def _same_context(state, earlier):
    return (state['stream_id'], state['task_revision']) == (earlier['stream_id'], earlier['task_revision'])


def _warning_text(outcome, current, captured):
    """Accept only a complete local utterance tied to the warning's task."""
    decoded = outcome.get('transcription') or {}
    if (not _same_context(current, captured) or current.get('run_mode') != 'focus'
            or current.get('alarm_active') or outcome.get('capture_status') != 'captured'
            or decoded.get('status') != 'local_ai_transcribed' or not decoded.get('speech_detected')):
        return ''
    return (decoded.get('text') or '').strip()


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


def _pc_speech_pending(pc_input, pc_replies):
    """A polled, voice-confirmed reply can still be waiting for the other mic."""
    if pc_input is not None and not pc_input['done'] and pc_input['listening']:
        outcome = pc_input['result']
        confirmed = outcome and (outcome.get('transcription') or {}).get('speech_detected')
        return bool(confirmed or pc_replies.speech_in_progress)
    return False


def _reply_voice_busy(state, pc_input, pc_replies, *, preparing=False):
    if pc_input is not None and not pc_input['done'] and pc_input['listening']:
        return _pc_speech_pending(pc_input, pc_replies)
    # The board can report an entire unconfirmed clip as recording. Only
    # playback needs to wait for that clip once the current text is accepted.
    return not preparing and _active_reply_recording(state)


def _remaining_pc_listen(slot, current, now):
    """A rejected noise segment does not end or extend an authorised reply."""
    outcome = slot.get('result') or {}
    reason = outcome.get('capture_status')
    if reason not in ('timeout', 'no_speech', 'too_short', 'captured'):
        return 0.
    if (outcome.get('transcription') or {}).get('speech_detected'):
        return 0.
    if (current.get('speaking') or current.get('alarm_active') or
            not _same_context(current, slot['state']) or current.get('run_mode') != slot['state'].get('run_mode')):
        return 0.
    question = slot.get('question')
    if question is not None and (question.invalidated or question.phase != 'listening'):
        return 0.
    remaining = slot.get('listen_until', 0.) - now
    return remaining if remaining >= .25 else 0.


def _can_continue_chat(current, slot, *, chatting, question, playback, pending_control):
    """Only a requested conversation may keep the mic during generation."""
    return bool(chatting and question is None and playback is None and not pending_control
                and not current.get('awaiting_task') and not current.get('alarm_active')
                and not current.get('speaking') and not current.get('reply_preparing')
                and (slot is None or slot['done']))


def _late_conversation_end(interruption, playback, state, *, newer_speech):
    """Only a direct exit from the just-finished reply can cross its end boundary."""
    from data_fusion.loopy_voice import is_conversation_end

    if (not interruption or newer_speech or not (state.get('input_open') or state.get('reply_preparing')) or
            state.get('speaking') or state.get('alarm_active')):
        return False
    if playback is not None:
        # The board can finish playback before we consume its finished event.
        same_turn = playback['started'] and interruption['token'] == playback['revision']
    else:
        # Only the listener retains an already captured utterance across that event.
        same_turn = interruption.get('after_playback', False)
    return same_turn and is_conversation_end(interruption['text'])


def _hardware_motion(state, arm_clearance):
    return arm_clearance and state.get('servo_ready') is True and state.get('arm', {}).get('calibrated') is True


def _arm_permissions(state, *, cleared, demo, presence, basis, camera, observed):
    """Separate permission to return an active gesture from permission to start one."""
    arm = state.get('arm') or {}
    if (not _hardware_motion(state, cleared) or not arm.get('enabled') or not arm.get('positioned')
            or basis != 'camera' or not camera):
        return False, False
    latest = camera[-1]
    # A fresh frame during the five-second absence grace period can still
    # authorise parking. Neither stale camera data nor PC activity can do so.
    if (latest.values.get('status') != 'ok' or
            not 0 <= (observed - latest.observed_at).total_seconds() <= 4):
        return False, False
    wave = (state.get('run_mode') == 'focus' and (not demo or state.get('focus_demo') is True)
            and presence == 'present' and not state.get('alarm_active') and not state.get('awaiting_task'))
    return wave, True


def _resume_held_arm(client, gate, state, work, cleared, log):
    """Only restore a known stationary output; never centre or jog on a reconnect."""
    if not cleared:
        return
    now = now_utc()
    recent = work.camera[-1] if work.camera else None
    present = (recent is not None and recent.values.get('status') == 'ok'
               and recent.values.get('present') is True
               and 0 <= (now - recent.observed_at).total_seconds() <= 4
               and work.presence(now) == 'present')
    if not gate.observe(state, cleared=cleared, present=present, now=time.monotonic()):
        return
    try:
        client.form('/api/arm', action='resume_hold', stream_id=state['stream_id'],
                    request_id=uuid4().hex)
        log('arm_hold_requested')
    except RobotError:
        log('arm_hold_unconfirmed')


def _shutdown_bridge(client, *, stream_id, task_revision, demo, cleared, last_motion, work):
    """Let a running focus gesture finish parking before withdrawing its heartbeat."""
    off = dict(asr=0, wake=0, board_wake=0, chat=0, voice_pending=0, motion=0)

    def returning(state):
        arm = state.get('arm') or {}
        if (not cleared or not last_motion or last_motion[1] is not True or
                state.get('pc_connected') is not True or state.get('focus_return_home_v1') is not True or
                state.get('presence_fresh') is not True or state.get('presence') != 'present' or
                state.get('servo_waving') is not True or arm.get('waving') is not True or
                arm.get('moving') is not True or arm.get('last_error') != '' or
                arm.get('phase') not in ('lift', 'swing_down', 'swing_up', 'return_home')):
            return False
        now = now_utc()
        if work.presence(now) != 'present':
            return False
        _, park = _arm_permissions(state, cleared=cleared, demo=demo, presence='present',
                                   basis='camera', camera=work.camera, observed=now)
        return park

    if stream_id is None:
        return
    try:
        latest = client.state()
        if latest.get('stream_id') != stream_id:
            return
        in_warning = (latest.get('run_mode') == 'focus' and latest.get('warning_level') == 2 and
                      latest.get('task_revision') == task_revision and not latest.get('alarm_active'))
        already_parking = (latest.get('arm') or {}).get('phase') == 'return_home'
        if (in_warning or already_parking) and returning(latest):
            # Only finish an existing gesture. Never send a servo command or
            # grant permission to start a new one, even on timeout.
            deadline = time.monotonic() + 1.5
            client.form('/api/bridge', **off, park=1)
            while time.monotonic() < deadline:
                time.sleep(.075)
                latest = client.state()
                if latest.get('stream_id') != stream_id:
                    return
                if not returning(latest):
                    break
    except RobotError:
        latest = None
    try:
        client.form('/api/bridge', **off, park=0)
        if (demo and task_revision is not None and latest and latest.get('focus_demo') and
                latest.get('task_revision') == task_revision):
            client.event('focus_demo', value='off', task_revision=task_revision)
    except RobotError:
        pass


def _publish_mood(client, update, log, *, spoken=False):
    try:
        # A spoken reply opens its own follow-up window after playback.
        client.event('mood', value=update.mood, reply=int(update.explicit and not spoken))
    except RobotError as error:
        if error.status != 409:
            raise
        log('daily_mood_skipped', reason='board_not_available')
        return False
    log('daily_mood_set', mood=update.mood, reason=update.reason, explicit=update.explicit)
    return True


def _route_daily_mood(client, current, text, language, moods, log, reply):
    """Daily mood requests affect the eyes and audio only, even on legacy launchers."""
    if current.get('run_mode') != 'daily' or current.get('mood_feedback_v1') is not True or current.get('alarm_active'):
        return False
    update = moods.on_user_text(text, language=language, now=time.monotonic())
    if not update:
        return False
    spoken = bool(update.explicit and update.mood == 'angry' and reply and current.get('audio', {}).get('enabled'))
    if _publish_mood(client, update, log, spoken=spoken) and spoken:
        phrase = '哼，看看我气鼓鼓的小脸！' if update.language == 'zh-CN' else "Here's my grumpy face!"
        reply(phrase, update.language, current)
    # A rejected expression must not fall through to chat and invent an action.
    return update.explicit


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
    local_model = getattr(args, 'local_chat_model', None)
    if asr is None and not args.allow_cloud_chat and not local_model:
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

    local_chat = None
    if local_model:
        from data_fusion.loopy_local_chat import LocalChat
        path = local_path(local_model).resolve(strict=True)
        if (path.parent / 'llama-b8123' / 'llama-server.exe').is_file():
            from data_fusion.loopy_chat_server import LocalChatServer
            local_chat = LocalChatServer(path, vulkan_device=getattr(args, 'chat_vulkan_device', None))
        else:
            local_chat = LocalChat(path)
    chat = DailyDialogue(language=args.language, transport=transport, local_chat=local_chat,
                         voice_factory=voice_worker,
                         max_usd=args.chat_max_usd if transport is not None else '0',
                         keep_bilingual_voices=args.speech_cuda_packages is not None)
    return asr, chat


def _turn_language(client, current, language):
    voice_id = 'zh-CN' if language == 'zh-CN' else 'en-GB'
    if current.get('voice_language') != voice_id and voice_id in (current.get('voice_languages') or ()):
        client.event('voice_language', value=voice_id)


def _spoken_language(text, default='en-US'):
    """Choose from the actual utterance, before mapping it to a firmware command."""
    if not text.strip():
        return default
    if any('\u3400' <= char <= '\u9fff' for char in text):
        return 'zh-CN'
    return 'en-US' if any(char.isalpha() for char in text) else default


def _answer_mode(current, text, language, reply, log):
    from data_fusion.loopy_voice import is_mode_status_request

    mode = current.get('run_mode')
    if mode not in _MODE_REPLIES or not is_mode_status_request(text):
        return False
    locale = 'zh-CN' if language == 'zh-CN' else 'en-US'
    reply(_MODE_REPLIES[mode][locale], locale, current)
    log('mode_status_requested', mode=mode, language=locale)
    return True


def _device_answer(current, text, language):
    """Only the controller can speak for the robot's actual capabilities and mode."""
    from data_fusion.loopy_voice import split_wake_word
    spoken = split_wake_word(text)[1].strip(' ，。！?？!.').casefold().replace('’', "'")
    spoken = re.sub(r'(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])', '', spoken)
    zh = language == 'zh-CN'
    if re.fullmatch(r'你(?:都)?(?:会|可以|能)(?:帮我)?(?:做|干|聊)?(?:些|点)?什么[呀啊呢]?|你有什么功能[呀啊呢]?|'
                    r'what can you (?:do|help me with)(?: for me)?', spoken):
        return ('我能陪你聊天、设闹钟、计时，还能在专注模式下提醒你。' if zh else
                'I can chat, set alarms and timers, and help you stay focused.')
    if re.fullmatch(r'你(?:现在|这会儿)?(?:正在|在)?(?:干嘛|做什么|干什么|忙什么)[呀啊呢]?|'
                    r"what (?:are you doing|are you up to)(?: right now)?", spoken):
        if current.get('awaiting_task'):
            return '我在等你告诉我，今天打算做什么？' if zh else 'What would you like to focus on?'
        if current.get('run_mode') == 'focus':
            goal = str(current.get('task') or '').strip()
            if goal and len(goal) <= 28:
                return f'我在陪你专心做这件事，{goal}。' if zh else f'I’m helping you focus on {goal}.'
            return '我在陪你专心工作。' if zh else 'I’m helping you stay focused.'
        return '我正听你说话呢。' if zh else 'I’m here, listening to you.'
    return None


def _sync_robot_clock(client, current, log, *, force=False):
    utc = int(now_utc().timestamp())
    stamp = current.get('utc')
    if force or not current.get('clock_ready') or type(stamp) is not int or abs(utc-stamp)>2:
        client.form('/api/clock', utc=utc)
        log('robot_clock_synced', source='pc')


def _retry_clock(followup, waiting, now, reply, current, log):
    context, language, retries, draft, issue = waiting
    if retries < 2:
        phrase = followup.ask_clock(now, language, context, retries + 1, draft=draft, issue=issue)
        log('timer_requires_clarification', reason='clock_answer_unclear', retry=retries + 1)
    else:
        followup.clear()
        phrase = ('没听清时间，这次没设闹钟。' if language == 'zh-CN' else
                  "I missed the time. I haven't set an alarm.")
        log('timer_proposal_closed', reason='clock_answer_unclear')
    reply(phrase, language, current)
    return True


def _route_spoken_control(client, args, current, text, log, *, language, reply, seq=None, mood=None,
                          on_conversation_end=None):
    from data_fusion.loopy_voice import (canonical_robot_command, is_conversation_end, parse_focus_start_goal,
                                         parse_focus_task_change, spoken_reminder_plan)
    from data_fusion.loopy_time_intents import (alarm_query, amend_clock, amend_day, clock_reply, parse_reminder_control,
                                                is_direct_alarm, parse_timer, TimeQuestion)

    now = now_utc()
    followup = getattr(args, 'time_question', None)
    timer_reply = getattr(args, 'timer_reply', reply)
    if not isinstance(followup, TimeQuestion):
        followup = args.time_question = TimeQuestion()
    # A dismissal is never a new goal or an answer to a pending timer question.
    if not current.get('alarm_active') and is_conversation_end(text):
        if not any(current.get(mode, {}).get('active') for mode in ('mic_test', 'noise_calibration', 'reaction_test')):
            client.form('/api/mic/test', action='exit', request_id=_mint_request())
            followup.clear()
            if on_conversation_end is not None:
                on_conversation_end()
            log('conversation_ended_by_user', seq=seq, language=language)
        return True
    if current.get('run_mode') == 'focus' and not current.get('alarm_active'):
        goal = parse_focus_task_change(text)
        if goal:
            followup.clear()
            if goal != current.get('task'):
                client.event('task_set', task=goal)
                log('focus_task_changed_by_voice', seq=seq, language=language)
            else:
                reply('还是同一个任务。' if language == 'zh-CN' else 'That’s already your task.', language, current)
            return True
    if current.get('alarm_active'):
        followup.clear()
    proposal_language = followup.language
    if followup.proposal is not None:
        from copy import copy
        previous_question = copy(followup)
    else:
        previous_question = None
    answer, value = followup.respond(text, now)
    if answer == 'wait':
        return True
    if answer in ('decline', 'expired'):
        if answer == 'decline':
            phrase = '好，这次不设了。' if language == 'zh-CN' else "Okay, I won't set it."
        else:
            phrase = '确认已过期，没设提醒。请重新说时间。' if language == 'zh-CN' else "That expired. Please give me a new time."
        log('timer_proposal_closed', reason=answer)
        timer_reply(phrase, language, current)
        return True
    if answer == 'confirm':
        return _create_confirmed_timer(client, args, current, value, log, proposal_language or language, timer_reply, seq)
    if answer in ('amend_lead', 'amend_event'):
        if value.get('due_utc', float('inf')) <= now.timestamp():
            waiting = followup.waiting_clock(now)
            if waiting:
                return _retry_clock(followup, waiting, now, timer_reply, current, log)
            followup.clear()
            timer_reply('已过期，没设提醒。' if language == 'zh-CN' else "That expired. Nothing was set.", language, current)
            return True
        phrase = followup.propose(value, proposal_language or language, getattr(args, 'zone', 'Europe/London'))
        log('timer_proposed', seq=seq, kind=value['kind'], seconds=value.get('seconds'),
            due_utc=value.get('due_utc'), target_utc=value.get('target_utc'), amendment=answer)
        timer_reply(phrase, proposal_language or language, current)
        return True
    waiting = followup.waiting_clock(now)
    if waiting and not any(c.isalpha() for c in text):
        language = waiting[1]
    if answer == 'amend_clock':
        text = value[0]
    elif answer != 'amend_day':
        text = followup.take(value, now)
    control = parse_reminder_control(text)
    if control == ('stop', None):
        client.event('alarm_stop')
        log('alarm_stopped_by_voice', seq=seq)
        return True
    if current.get('alarm_active'):
        return False
    if _answer_mode(current, text, language, reply, log):
        return True
    if current.get('run_mode') == 'focus' and canonical_robot_command(text) == '结束专注':
        client.event('focus_end')
        log('focus_ended_by_voice', seq=seq, language=language)
        return True
    zone = getattr(args, 'zone', 'Europe/London')
    phrase = _device_answer(current, text, language) or clock_reply(text, now=now, zone=zone, language=language)
    if phrase:
        reply(phrase, language, current)
        log('device_status_requested', language=language)
        return True
    goal = parse_focus_start_goal(text)
    if goal:
        client.event('focus_start', task=goal)
        log('focus_started_with_spoken_goal', seq=seq)
        return True
    if control:
        reminders = current.get('reminders') or ()
        identifiers, phrase = spoken_reminder_plan(control, reminders, language=language)
        if control[0] == 'query':
            phrase = alarm_query(text, reminders, language=language, zone=zone) or phrase
        for identifier in identifiers:
            client.form('/api/timer/cancel', id=identifier, request_id=_mint_request())
        log('reminder_voice_control', seq=seq, action=control[0], cancelled_count=len(identifiers))
        timer_reply(phrase, language, current)
        return True
    try:
        if answer == 'amend_clock':
            timer = amend_clock(text, value[1], now=now, zone=zone)
        elif answer == 'amend_day':
            timer = amend_day(*value, now=now, zone=zone)
        else:
            timer = parse_timer(text, now=now, zone=zone)
    except ValueError as exc:
        reason = str(exc)
        if waiting and reason in ('ambiguous_reminder_time', 'invalid_reminder_time',
                                  'missing_reminder_time', 'missing_reminder_duration'):
            return _retry_clock(followup, waiting, now, timer_reply, current, log)
        log('timer_requires_clarification', seq=seq,
            reason=reason if reason.isascii() and reason.replace('_', '').isalpha() else 'invalid_time')
        draft = getattr(exc, 'draft', None)
        if draft:
            if waiting and waiting[3] and (answer == 'amend_clock' or answer == 'amend_day'):
                draft = waiting[3]
            if waiting and waiting[2] >= 2:
                return _retry_clock(followup, waiting, now, timer_reply, current, log)
            phrase = followup.ask_clock(now, language, '', waiting[2] + 1 if waiting else 0,
                                        draft=draft, issue=reason)
        elif reason == 'unsupported_reminder_date_or_repeat':
            phrase = ('我现在只支持一次性提醒，请说个具体日期和时间。' if language == 'zh-CN' else
                      'Please give me a date and time for a one-off reminder.')
        elif reason == 'reminder_must_be_in_future':
            phrase = ('提醒时间已经过了，还没设置。请再说个晚一点的时间。' if language == 'zh-CN' else
                      "That's already passed. Nothing's been set. Please give me a later time.")
        else:
            phrase = followup.ask(text, now, language) if reason.startswith(('missing_reminder', 'timer_duration_out_of_range')) else None
        timer_reply(phrase or ('几点提醒你？请再说一次完整的时间。' if language == 'zh-CN' else
                               'Please repeat the reminder with one clear time.'), language, current)
        return True
    if timer is None:
        if waiting and canonical_robot_command(text) not in ('我要工作了', '结束专注', '唤醒模式'):
            return _retry_clock(followup, waiting, now, timer_reply, current, log)
        if is_direct_alarm(text):
            phrase = followup.ask(text, now, language)
            timer_reply(phrase or ('几点提醒你？' if language == 'zh-CN' else 'What time?'), language, current)
            log('timer_requires_clarification', seq=seq, reason='missing_reminder_time')
            return True
        return bool(not current.get('awaiting_task') and mood is not None and mood(current, text, language))
    if previous_question and timer == previous_question.proposal:
        # A repeated time is neither a change nor approval. Keep the original
        # readback (including its playback gate and expiry) intact.
        args.time_question = previous_question
        return True
    phrase = followup.propose(timer, language, zone)
    log('timer_proposed', seq=seq, kind=timer['kind'], seconds=timer.get('seconds'),
        due_utc=timer.get('due_utc'), target_utc=timer.get('target_utc'))
    timer_reply(phrase, language, current)
    return True


def _create_confirmed_timer(client, args, current, timer, log, language, reply, seq):
    """Only this path writes a spoken reminder, after explicit approval."""
    if (current.get('servo_ready') and current.get('auto_motion_guarded') is not True and
            not _hardware_motion(current, args.clear_arm)):
        log('timer_requires_clear_arm', seq=seq)
        reply('设备还没准备好，没能设置提醒。' if language == 'zh-CN' else
              "The device isn't ready, so I couldn't set that reminder.", language, current)
        return True
    try:
        _sync_robot_clock(client, current, log, force='due_utc' in timer)
        result = client.form('/api/timer', **timer, request_id=_mint_request())
        # The board returns a positive reminder ID only after accepting the
        # timer. A generic acknowledgement does not prove creation.
        if result.get('ok') is not True or type(result.get('id')) is not int or result['id'] <= 0:
            raise RobotError('timer_receipt_missing')
    except RobotError as exc:
        # Never blindly replay a create request if its acknowledgement was lost.
        log('timer_unconfirmed', seq=seq, status=exc.status)
        reply('我没能确认提醒，请先查一下闹钟。' if language == 'zh-CN' else
              "I couldn't confirm it. Please check your reminders.", language, current)
        return True
    # The firmware plays TimerSet itself once the reminder has been accepted.
    if getattr(args, 'alarm_audio', None) is not None:
        args.alarm_audio.on_confirm(timer, result.get('id'), language)
    log('timer_created', seq=seq, id=result.get('id'), kind=timer['kind'], confirmed=True,
        seconds=timer.get('seconds'), due_utc=timer.get('due_utc'), target_utc=timer.get('target_utc'))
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
            question.continue_listening(time.monotonic())
            log('focus_answer_incomplete', stage=question.stage)
            return
        if not memory.record_activity(question.session, question.decision, description, label, source):
            question.phase = 'closed'
            log('focus_activity_window_already_recorded', context=question.context)
            return
        log('focus_activity_recorded', context=question.context, label=label, label_source=source)
        if label is None:
            question.stage, question.phase, question.retries = 'relation', 'ready', 0
            question.relation_anchor = (current['stream_id'], current.get('task_revision'))
            question.continuation_until = None
            return
    else:
        label, source = parse_focus_reply(text), 'user'
        if label is None:
            question.continue_listening(time.monotonic())
            log('focus_answer_incomplete', stage=question.stage)
            return
        if not memory.confirm_activity(question.session, question.decision, label):
            log('focus_activity_window_already_recorded', context=question.context)
            question.phase = 'closed'
            return
        if current.get('context') != question.context:
            question.detached = True
    question.label, question.label_source, question.phase = label, source, 'closed'
    if source == 'user':
        if question.context != 'inactive_present' and not question.context.startswith('activity_'):
            sequence = question.desktop_token if question.sequence is None else question.sequence
            memory.remember(current['stream_id'], sequence, current['task'], question.context, label, text)
        log('focus_relation_confirmed', label=label, context=question.context, seq=question.sequence)
        confirmed(question.decision['task_id'])
    return 'related' if label == WORK else 'unrelated'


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
    # A previous voice turn can finish transcribing after an alarm starts.
    # Only an explicit stop command or the dedicated touch may dismiss it.
    if current.get('alarm_active'):
        log('wake_ignored', reason='alarm_active')
        return False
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
                         on_conversation_end=None, accept_pc_chat=None, desktop_token=None):
    from data_fusion.loopy_voice import canonical_robot_command, is_conversation_end, is_focus_goal_filler, split_wake_word

    current = client.state()
    # Desktop ASR can consume the board clip while its own decoder is
    # still running. ackRecording clears ready but leaves seq unchanged.
    clip = current.get('recording') or {}
    if not _same_context(current, captured) or (seq is not None and
            (clip.get('seq') != seq or clip.get('ready') is False)):
        log('recording_ignored', reason='superseded', seq=seq)
        return None
    def acknowledge():
        if seq is not None:
            client.form('/api/mic/ack', seq=seq)

    owns_answer = question is not None and question.owns_answer(seq, desktop_token)
    if question is not None and desktop_token is not None and not owns_answer:
        acknowledge()
        log('recording_ignored', reason='superseded_focus_question', seq=seq)
        return None
    bound = owns_answer and question.matches(current, time.monotonic())
    text = audio_result.get('text', '').strip()
    if not text or audio_result.get('status') != 'local_ai_transcribed':
        acknowledge()
        log('asr_unusable', seq=seq, status=audio_result.get('status'),
            reason=audio_result.get('reason') or audio_result.get('error_code'),
            speech_detected=bool(audio_result.get('speech_detected')),
            latency_ms=audio_result.get('latency_ms'), source=audio_result.get('source'),
            fallback=audio_result.get('local_asr_fallback_reason'))
        if owns_answer:
            if bound and audio_result.get('speech_detected'):
                question.continue_listening(time.monotonic())
                log('focus_answer_incomplete', stage=question.stage)
            else:
                question.phase = 'closed'
            return None
        if retry_allowed and not current.get('speaking') and not current.get('alarm_active'):
            language = audio_result.get('detected_language') or previous_language
            followup = getattr(args, 'time_question', None)
            waiting = followup.waiting_clock(now_utc()) if followup is not None else None
            if waiting and audio_result.get('speech_detected') and followup.phase == 'ready':
                _retry_clock(followup, waiting, now_utc(), getattr(args, 'timer_reply', reply), current, log)
                return None
            if audio_result.get('speech_detected') and current.get('audio', {}).get('enabled') and _repeat_unclear_answer(
                    client, current, language, None):
                log('asr_repeat_queued', seq=seq, language=language)
                return None
        return None
    if len(text) > 512:
        acknowledge()
        if bound:
            question.continue_listening(time.monotonic())
        log('transcript_ignored', seq=seq, reason='transcript_too_long')
        return None
    matched, command = split_wake_word(text)
    if matched and not command:
        acknowledge()
        language = args.language
        _wake_with_reply(client, current, language, log)
        if bound:
            question.phase = 'closed'
        return language
    if matched:
        text = command
    if not owns_answer and len(text.encode('utf-8')) > 383:
        acknowledge()
        log('transcript_ignored', seq=seq, reason='firmware_text_limit')
        return None
    from data_fusion.loopy_time_intents import TimeQuestion
    pending_time = getattr(args, 'time_question', None)
    if isinstance(pending_time, TimeQuestion) and pending_time.is_echo(text):
        acknowledge()
        log('transcript_ignored', seq=seq, reason='reminder_prompt_echo')
        # Leave the PC microphone open for the user's actual response.
        return pending_time.language or previous_language
    pending_reply = (pending_time.control_id if isinstance(pending_time, TimeQuestion)
                     and pending_time.phase == 'ready' else None)
    language = _spoken_language(text, args.language)
    if not is_conversation_end(text):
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
        if action_taken is not None and not (pending_reply and args.time_question.control_id == pending_reply):
            action_taken()
        if bound:
            question.phase = 'closed'
    else:
        command = canonical_robot_command(text)
        mode_command = command in ('我要工作了', '结束专注', '唤醒模式')
        if owns_answer and not mode_command:
            acknowledge()
            if bound:
                question.language = language
                outcome = _record_activity_answer(question, memory, configured, current, text, log, confirmed)
            else:
                question.phase = 'closed'
                outcome = None
                log('focus_answer_context_changed', context=question.context)
            if outcome and current.get('run_mode') == 'focus' and not current.get('alarm_active'):
                reply(FOCUS_FEEDBACK_PHRASES[outcome][language], language, current, listen=False)
                log('focus_answer_received', outcome=outcome, microphone=audio_result.get('capture_device', 'esp32'))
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
                                         is_focus_goal_filler, split_wake_word, parse_focus_task_change)
    from data_fusion.loopy_time_intents import is_alarm_request, parse_reminder_control, TimeQuestion
    from data_fusion.loopy_alarm_audio import AlarmAudio
    from data_fusion.loopy_arm_resume import ArmResumeGate
    from data_fusion.loopy_time_intents import CLOCK_PROMPTS, CLOCK_REPAIR_PROMPTS
    args.time_question = TimeQuestion()
    args.alarm_audio = AlarmAudio()

    configured = live_task_defaults(TaskProfile.from_dict(json.loads(local_path(args.profile).read_text(encoding='utf-8-sig'))))
    config = _FOCUS_DEMO_CONFIG if args.focus_demo else (
        FusionConfig(idle_reading_max_seconds=FusionConfig.away_idle_seconds,
                     hold_phone_while_corroborated=True, phone_receipt_max_age=16.,
                     allow_device_activity_without_camera=True))
    config = replace(config, adaptive_devices=True)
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
    chat_enabled = chat is not None and bool(args.allow_cloud_chat or getattr(args, 'local_chat_model', None))
    wake = barge_in = keyword_spotter = pc_replies = pc_vad_error = None
    if asr is not None and args.pc_wake:
        microphone = Lock()
        if args.wake_word_runtime is not None:
            from data_fusion.loopy_wake_word import LoopyKeywordSpotter

            keyword_spotter = LoopyKeywordSpotter(local_path(args.wake_word_runtime))
        wake = PCWakeListener(asr, language='auto', microphone_lock=microphone,
                              keyword_spotter=keyword_spotter)
        if chat_enabled:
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
    learning = WarningLearning(base / 'warning_feedback.sqlite')
    warnings = WarningPolicy(learning)
    review = LocalReview(getattr(getattr(chat, 'local_chat', None), 'review_activity', None))
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix='loopy')
    decision_stream = (output / 'focus_decisions.jsonl').open('x', encoding='utf-8')
    event_stream = (output / 'bridge_events.jsonl').open('x', encoding='utf-8')

    def log(event, **details):
        event_stream.write(json.dumps({'event': event, 'at_utc': now_utc().isoformat(), **details}, ensure_ascii=False) + '\n')
        event_stream.flush()

    pages = getattr(args, 'focus_content', None)
    review.cloud = configured_cloud(args, log)

    def route_mood(current, text, language):
        return _route_daily_mood(client, current, text, language, moods, log,
                                 queue_control if chat is not None else None)

    last_repair = None

    def log_voice(event, **details):
        nonlocal last_repair
        if event == 'asr_repeat_queued':
            last_repair = time.monotonic()
            if chat_turn.speech_ended is not None:
                details['estimated_after_speech_ms'] = round((last_repair - chat_turn.speech_ended) * 1000)
            if pc_replies is not None:
                prepare_pc_reply(client.state(), after_playback=True, question=related_question)
        log(event, **details)

    def prepare_pc_reply(current, *, after_playback, question=None, warning=None):
        nonlocal pc_input
        if not requires_wake and pc_replies is not None and related_question is question:
            token = _mint_request()
            # A short correction uses the normal adaptive endpoint. With the old
            # 1.4 s hold, the second warning could overlap even a brief denial.
            pc_replies.arm(token, focus_reply=question is not None)
            if question is not None:
                question.desktop_token = token
            pc_input = {'token': token, 'state': current, 'after_playback': after_playback, 'heard_start': False,
                        'listening': False, 'done': False, 'result': None, 'question': question, 'warning': warning}

    def listen_pc_reply(remaining_seconds, *, deadline=None):
        if pc_input is not None and not (pc_input['done'] or pc_input['listening'] or pc_input['after_playback']):
            now = time.monotonic()
            if deadline is not None:
                remaining_seconds = min(remaining_seconds, deadline - now)
                if remaining_seconds <= 0:
                    pc_replies.disarm()
                    pc_input['done'] = True
                    return
            pc_input['listening'] = pc_replies.listen(pc_input['token'], remaining_seconds=remaining_seconds)
            if pc_input['listening']:
                pc_input['listen_until'] = now + min(remaining_seconds, _CONVERSATION_IDLE_SECONDS)
                log('pc_reply_listening', focus_question=pc_input['question'] is not None)

    def listen_for_continuation(current):
        if not requires_wake and pc_replies is not None and _can_continue_chat(
                current, pc_input, chatting=chatting, question=related_question, playback=playback,
                pending_control=pending_control):
            prepare_pc_reply(current, after_playback=False)
            listen_pc_reply(_CONVERSATION_IDLE_SECONDS)

    def discard_pending_conversation():
        nonlocal focus_call_until, pending_control, latest_control, related_question, requires_wake
        nonlocal next_beat
        requires_wake = True
        clear_chat_turn()
        if wake is not None:
            wake.set_armed(False, keyword_only=True)  # Invalidate pre-exit wake detections.
        next_beat = 0.
        focus_call_until = pending_control = latest_control = None
        related_question = None
        args.time_question.clear()
        daily_nudge.pause()
        if chat is not None:
            chat.history.clear()

    def queue_control(phrase, language, captured, *, listen=True):
        nonlocal pending_control, latest_control
        if (chat is not None or not listen) and captured.get('audio', {}).get('enabled'):
            latest_control = _mint_request()
            args.time_question.bind_control(phrase, latest_control)
            pending_control = (phrase, language, captured, latest_control, listen)
        else:
            args.time_question.clear()

    timer_control, timer_sent_at, timer_prompt = None, 0., False

    def queue_timer(phrase, language, captured):
        nonlocal timer_control, timer_sent_at, timer_prompt
        queue_control(phrase, language, captured)
        timer_control, timer_sent_at = latest_control, time.monotonic()
        timer_prompt = args.time_question.control_id == latest_control

    args.timer_reply = queue_timer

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
        related_question = None
        evidence = state.get('evidence') if state.get('evidence_fresh') else 'unknown'
        if language == 'zh-CN':
            answer = {'related': '你现在做的事和任务有关。', 'unrelated': '这看起来和任务无关。'}.get(
                evidence, '我暂时还无法确认。')
        else:
            answer = {'related': 'That looks related to your task.', 'unrelated': 'That looks unrelated to your task.'}.get(
                evidence, "I don't have enough evidence yet.")
        queue_control(answer, language, state)
        return True

    def open_voice_turn(current, language, *, input_already_open=False):
        nonlocal focus_call_until, related_question, requires_wake, next_beat
        requires_wake = False
        next_beat = 0.
        clear_chat_turn()
        args.time_question.clear()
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
        nonlocal focus_call_until, turn_language, last_wake, requires_wake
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
        if not current.get('alarm_active'):
            requires_wake = False
        language = _spoken_language(command, args.language)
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
    arm_resume = ArmResumeGate()
    from data_fusion.loopy_presence import PresenceDebouncer

    work = InteractionEvidence(focus_demo=args.focus_demo, pages=pages)
    presence_gate = PresenceDebouncer()
    jobs = {}
    # Keep just four fixed clips in RAM, separate from personal chat history.
    mode_clips = {}
    mode_warmup = []
    chat_text_progress = SimpleQueue()
    next_beat = 0.
    last_voice_pending = None
    last_motion = None
    sent_presence = None
    related_question = None
    warning_display = None
    focus_call_until = None
    requires_wake = False
    turn_language = args.language
    chat_turn = ChatTurnBuffer(quiet_seconds=.5)
    chat_cancel = None
    playback = None
    pc_input = None
    superseded_native_recording = None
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
            if getattr(args, 'local_chat_model', None) and callable(getattr(chat.local_chat, 'warmup', None)):
                jobs['chat_warmup'] = (executor.submit(chat.local_chat.warmup), state, None)
        if args.start_task:
            client.event('focus_start', task=configured.goal)
        while (not args.duration_seconds or time.monotonic() - started < args.duration_seconds) and not (base / 'stop').exists():
            cycle = time.monotonic()
            try:
                observed = now_utc()
                incoming = poller.read(observed)
                state = client.state()
                if state['stream_id'] != stream_id:
                    _sync_robot_clock(client, state, log)
                    presence_gate.reset()
                    sent_presence = None
                    stream_id, cursor = state['stream_id'], state['event_seq']
                    task_revision, recording_seq = None, state.get('recording', {}).get('seq')
                    superseded_native_recording = None
                    related_question = None
                    focus_call_until = None
                    monitor = None
                    warnings.reset()
                    clear_chat_turn()
                    latest_control = pending_control = None
                    next_beat = 0.
                    log('stream_sync', stream_id=stream_id, voice_feedback=state.get('voice_feedback_v1') is True,
                        mood_feedback=state.get('mood_feedback_v1') is True)
                if state['task_revision'] != task_revision:
                    args.time_question.clear()
                    task_revision = state['task_revision']
                    superseded_native_recording = None
                    task = state.get('task', '')
                    profile = profile_for_task(configured, task) if task else None
                    is_configured = profile is configured
                    if profile:
                        profile = replace(profile, content_resolver=TaskRelevance(
                            task, pages, review, topic_review=review.topic))
                    previous_monitor = monitor
                    monitor = LiveFocus(profile, start_utc=observed, config=config, incremental=True) if profile else None
                    if monitor and previous_monitor:
                        monitor.seed_recent(previous_monitor, received_utc=observed)
                    recent = list(work.recent.values())
                    work = InteractionEvidence(focus_demo=args.focus_demo, pages=pages)
                    work.ingest(recent, observed)
                    if monitor and not previous_monitor:
                        monitor.ingest(recent, received_utc=observed)
                    warnings.reset()
                    if chat is not None:
                        chat.history.clear()
                    moods = LoopyMoods()
                    related_question = None
                    focus_call_until = None
                    warning_display = None
                    clear_chat_turn()
                    latest_control = pending_control = None
                    log('task_sync', task_revision=task_revision, mode=state['run_mode'], has_task=bool(task),
                        configured_profile=is_configured,
                        rules_by_source={key: len(getattr(profile, key)) for key in ('pc', 'browser', 'phone')} if profile else {})
                if args.focus_demo and state.get('focus_demo_supported') is not True:
                    raise RuntimeError('The connected firmware has no focus demonstration support')
                if (state.get('focus_demo_supported') and state['run_mode'] == 'focus' and state.get('task') and
                        not state.get('awaiting_task') and not state.get('alarm_active') and
                        bool(state.get('focus_demo')) != args.focus_demo):
                    client.event('focus_demo', value='on' if args.focus_demo else 'off', task_revision=task_revision)
                    if args.focus_demo:
                        log('focus_demo_enabled', task_revision=task_revision, gentle_seconds=5, firm_after_seconds=5)
                if args.focus_demo and state.get('focus_demo') and state['run_mode'] == 'focus':
                    # Earlier firmware clears the timer on expiry but can retain
                    # the angry face. Clear that stale level before a new episode.
                    if state.get('warning_level') and (not state.get('evidence_fresh') or
                                                        state.get('presence') != 'present'):
                        client.event('evidence', value='unknown', task_revision=task_revision,
                                     context='expired', sample_age_ms=0)
                        log('focus_warning_reset', reason='stale_or_absent')
                    phase = (state.get('evidence'), state.get('warning_level'))
                    if phase != warning_display:
                        warning_display = phase
                        log('focus_warning_state', evidence=phase[0], level=phase[1], face=state.get('display_face'))
                digital_updates = work.ingest(incoming, observed, include_camera=True)
                if state['run_mode'] == 'focus':
                    presence, presence_basis = work.focus_presence(observed, config)
                else:
                    presence, presence_basis = work.presence(observed), 'camera'
                # Suppress warnings immediately on loss of presence. Only a
                # continuous series of fresh absence observations can put Loopy to sleep.
                presence = presence_gate.observe(presence, now=cycle,
                    sample_id=work.camera[-1].evidence_id if work.camera else None)
                if (state['voice_mode'] == 'chat' and
                        not state.get('speaking') and not state.get('audio', {}).get('recording')):
                    client.event('voice_mode', value='wake', announce=0)
                if barge_in is not None:
                    interruption = barge_in.poll()
                    matching_playback = (playback is not None and state.get('speaking') and
                                         (state['run_mode'] == 'daily' or focus_call_until is not None) and
                                         not state.get('alarm_active'))
                    late_exit = _late_conversation_end(
                        interruption, playback, state,
                        newer_speech=bool(related_question or (pc_replies and pc_replies.speech_in_progress)
                                          or (playback is None and chat_turn.text)))
                    if late_exit or (interruption and matching_playback and interruption['token'] == playback['revision']):
                        if late_exit:
                            log('conversation_end_at_playback_boundary')
                        barge_in.disarm()
                        playback = None
                        cancel_chat_generation()
                        text = interruption['text']
                        if not is_conversation_end(text):
                            _turn_language(client, state, interruption['language'])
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
                    elif ((state.get('input_open') or state.get('reply_preparing')) and
                          not state.get('speaking') and not state.get('alarm_active')):
                        barge_in.playback_finished()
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
                                   (requires_wake or not state.get('input_open')) and
                                   (state.get('board_wake_capture') is True or not state.get('audio', {}).get('recording')) and
                                   not clip_blocks_wake and not asr_blocks_wake,
                                   keyword_only=not state.get('alarm_active'))
                recording = state.get('recording') or {}
                # The board's voice pack selection persists between turns. Reset
                # only after an exchange, never during a question or its reply.
                if (state.get('voice_language') == 'zh-CN' and args.language == 'en-US' and
                        not (related_question or pending_control or playback or chat_turn.text or
                             state.get('speaking') or state.get('processing') or state.get('awaiting_task') or
                             state.get('input_open') or state.get('reply_preparing') or state.get('alarm_active') or
                             state.get('audio', {}).get('recording') or recording.get('ready') or
                             (pc_input and not pc_input['done']) or 'control' in jobs or 'asr' in jobs)):
                    _turn_language(client, state, args.language)
                    turn_language = args.language
                    state['voice_language'] = 'en-GB'
                waiting_for_focus_reply = (related_question is not None and
                                           related_question.phase == 'listening' and
                                           related_question.continuation_until is not None and
                                           cycle < related_question.continuation_until)
                voice_pending = bool(not requires_wake and not playback and (
                    waiting_for_focus_reply or
                    chat_turn.text or pending_control or 'chat' in jobs or 'control' in jobs or
                    (recording.get('ready') and not recording.get('wake_candidate'))))
                motion, park = _arm_permissions(
                    state, cleared=args.clear_arm, demo=args.focus_demo, presence=presence,
                    basis=presence_basis, camera=work.camera, observed=observed)
                heartbeat_due = cycle >= next_beat or voice_pending != last_voice_pending or (motion, park) != last_motion
                if heartbeat_due:
                    client.form('/api/bridge', asr=int(asr is not None), wake=int(wake is not None and wake.ready),
                                board_wake=int(wake is not None and not requires_wake and state.get('board_wake_capture') is True and
                                               not (chat_turn.text or pending_control or 'chat' in jobs or 'control' in jobs)),
                                chat=int(chat_enabled), voice_pending=int(voice_pending),
                                motion=int(motion), park=int(park))
                    last_voice_pending = voice_pending
                    last_motion = (motion, park)
                    next_beat = cycle + 5
                # A confirmed user question takes precedence over a stale
                # camera absence while its reply is still being delivered.
                addressed_turn = bool(chat_turn.text and (voice_pending or playback))
                board_presence = 'present' if addressed_turn else presence
                if heartbeat_due or board_presence != sent_presence:
                    client.event('presence', value=board_presence)
                    if board_presence != sent_presence:
                        log('presence_sent', presence=board_presence, addressed_turn=addressed_turn, basis=presence_basis)
                        sent_presence = board_presence
                _resume_held_arm(client, arm_resume, state, work, args.clear_arm, log)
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
                        _publish_mood(client, update, log)

                ready_topics = (review.poll(), review.cloud and review.cloud.poll())
                if monitor is not None and state['run_mode'] == 'focus' and not state.get('awaiting_task'):
                    # A warning echo or a continuous soundtrack can activate VAD
                    # for the whole recording. Only pause for a complete, locally
                    # voice-verified utterance while its transcript is pending.
                    alert = (pc_input.get('warning') if pc_input and not pc_input['done']
                             and presence == 'present' and not requires_wake else None)
                    if (not warnings.holding(alert, state, observed.timestamp()) and alert
                            and pc_input['listening'] and pc_replies.decoding_reply
                            and warnings.start_answer(alert, state, observed.timestamp())):
                        try:
                            client.event('evidence', value='unknown', task_revision=task_revision,
                                         context=alert.context, sample_age_ms=0)
                        except RobotError:
                            warnings.answering = None
                            raise
                        log('warning_response_started', level=1)
                    review.paused = bool(voice_pending or state.get('speaking') or state.get('input_open')
                                         or (pc_input and not pc_input['done']) or 'chat_warmup' in jobs)
                    monitor.ingest(incoming, received_utc=observed)
                    decisions = monitor.advance(observed)
                    active_context = state.get('context') if state.get('evidence') == 'unrelated' else None
                    for i, row in enumerate(decisions):
                        if i == len(decisions) - 1:
                            row = decisions[i] = warnings.evaluate(work, row, state, presence, observed.timestamp())
                        decision_stream.write(json.dumps(row, ensure_ascii=False) + '\n')
                    decision_stream.flush()
                    if decisions:
                        fresh_at = now_utc()
                        row = decisions[-1]
                        observed_age = round((fresh_at - _time(row['window_end_utc'])).total_seconds() * 1000)
                        value, context, phrase = work.classify(row, now=fresh_at, memory=memory, task=state['task'],
                                                               firmware_warns=state.get('auto_motion_guarded') is True,
                                                               presence=presence)
                        if observed_age < _FOCUS_EVIDENCE_SECONDS * 1000:
                            ambiguous = value in ('uncertain', 'unverified')
                            # Ambiguity must neither ask a question nor start the demo timer.
                            board_value = 'unknown' if ambiguous or (args.focus_demo and value == 'pending') else value
                            if board_value == 'unrelated' and warnings.answering:
                                board_value = 'unknown'
                            client.event('evidence', value=board_value, task_revision=task_revision, context=context,
                                         sample_age_ms=max(0, observed_age))
                            active_context = context if board_value == 'unrelated' else None
                            log('evidence_accepted', value=value, board_value=board_value, context=context, task_revision=task_revision,
                                window_end_utc=row['window_end_utc'], pc_alert=row['alert'], age_ms=observed_age,
                                sources={key: info['status'] for key, info in row['source_health'].items()},
                                presence_basis=presence_basis, device_reason=row.get('device_reason'),
                                chat_seconds=row.get('chat_seconds'), override=row.get('warning_override'))
                            if phrase is not None and not warnings.answering:
                                client.form('/api/phrase', id=phrase, reply=0, request_id=_mint_request())
                                log('warning_queued', phrase=phrase, window_end_utc=row['window_end_utc'])
                    preview = None
                    if ((args.focus_demo or review.cloud) and
                            (digital_updates or any(ready_topics) or (review.cloud and decisions)
                             or (active_context and presence != 'present'))):
                        preview = monitor.preview(observed)
                        if (review.cloud and presence == 'present' and not review.paused and
                                not state.get('alarm_active') and not warnings.answering):
                            review.cloud.consider(preview, work, pages, task)
                    if args.focus_demo and preview:
                        preview = warnings.evaluate(work, preview, state, presence, observed.timestamp())
                        reviewed = review.ready_for(ready_topics, task, preview, work, pages)
                        change = work.focus_change(preview, digital_updates, presence, active_context, reviewed=reviewed)
                        if change and not (warnings.answering and change[0] == 'unrelated'):
                            value, context = change
                            client.event('evidence', value=value, task_revision=task_revision, context=context,
                                         sample_age_ms=max(0, round((now_utc() - observed).total_seconds() * 1000)))
                            log('focus_live_change', value=value, task_revision=task_revision)

                events = client.events(cursor)
                if events['stream_id'] != stream_id or events.get('gap'):
                    stream_id = None
                    continue
                # The board can finish speaking between the initial state poll and
                # the journal read. Don't discard that edge using a stale busy flag.
                if state['run_mode'] == 'focus' and any(
                        ev['type'] in ('robot_speech_started', 'robot_speech_finished') for ev in events['events']):
                    latest = client.state()
                    if not _same_context(latest, state):
                        continue
                    state = latest
                if any((event['type'] == 'double_tap' or event['type'] == 'physical_touch' and event.get('text') == 'double') and
                       not event.get('demo') and event.get('task_revision') == task_revision
                       for event in events['events']):
                    if state.get('input_open') and not state.get('alarm_active'):
                        turn_language = args.language
                        open_voice_turn(state, turn_language, input_already_open=True)
                        log('voice_input_gesture', gesture='double')
                        state = client.state()
                # Silence expires permission to *start* a turn. If speech
                # started inside the PC gate, let it finish and reach the board
                # event journal, even when the board microphone heard nothing.
                # Never extend the capture deadline or reopen a closed dialogue.
                if (focus_call_until is not None and not requires_wake and state['run_mode'] == 'focus'
                        and not state.get('alarm_active') and pc_input and not pc_input.get('warning')
                        and _same_context(state, pc_input['state']) and _pc_speech_pending(pc_input, pc_replies)):
                    focus_call_until = max(focus_call_until, cycle + 2.)
                focus_addressed = (focus_call_until is not None and
                                   (cycle <= focus_call_until or bool(chat_turn.text or playback)))
                chatting = (not requires_wake and chat_enabled and
                            (state['run_mode'] == 'daily' or (args.allow_focus_chat and focus_addressed)) and
                            not state.get('alarm_active'))
                if not chatting and (chat_turn.text or (playback and not playback.get('proactive'))):
                    clear_chat_turn()
                for event in events['events']:
                    cursor = max(cursor, event['seq'])
                    if event.get('demo') or event.get('task_revision') != task_revision:
                        continue
                    kind = event['type']
                    if args.time_question.observe(kind, now_utc()):
                        log('timer_confirmation_open' if args.time_question.proposal else 'timer_time_input_open')
                        if state['run_mode'] == 'focus':
                            focus_call_until = cycle + _CONVERSATION_IDLE_SECONDS
                    alert = warnings.speech_event(event, state)
                    if (pc_input and pc_input.get('warning') and not pc_input['done'] and
                            (state.get('alarm_active') or (warnings.speaking != pc_input['warning'] and
                             warnings.last_reply != pc_input['warning'].episode))):
                        pc_replies.disarm()
                        pc_input = None
                    if (kind == 'robot_speech_started' and warnings.speaking and pc_replies is not None and not requires_wake
                            and presence == 'present'
                            and not (pc_replies.speech_in_progress or chat_turn.text or playback or pending_control)):
                        # Bind and prepare the stream during playback. PCReplyCapture
                        # discards pre-gate samples until the actual finish event.
                        if wake is not None:
                            wake.set_armed(False, keyword_only=True)
                        prepare_pc_reply(state, after_playback=True, warning=warnings.speaking)
                    if (alert and pc_input and pc_input.get('warning') == alert and pc_input['after_playback']
                            and not state.get('speaking') and presence == 'present'):
                        pc_input['after_playback'] = False
                        listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                        log('warning_feedback_open', listening=bool(pc_input and pc_input['listening']),
                            level=state.get('warning_level'), seconds=_CONVERSATION_IDLE_SECONDS)
                    if related_question is not None:
                        related_question.observe(kind, event)
                    if pc_input is not None and pc_input['after_playback'] and not pc_input.get('warning'):
                        if kind == 'robot_speech_started':
                            pc_input['heard_start'] = (pc_input['question'] is None or
                                                       pc_input['question'].phase == 'speaking')
                        elif (kind == 'robot_speech_finished' and pc_input['heard_start']) or kind == 'speech_error':
                            pc_input['after_playback'] = False
                            if kind == 'robot_speech_finished':
                                listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                    if kind == 'input_timeout' and not (chat_turn.text or state.get('speaking') or state.get('processing') or
                                                        (pc_input and pc_input['question'] and not pc_input['done']) or
                                                        _pc_speech_pending(pc_input, pc_replies)):
                        if pc_replies is not None:
                            pc_replies.disarm()
                            pc_input = None
                        focus_call_until = None
                        if (not pending_control and 'control' not in jobs
                                and args.time_question.phase not in ('queued', 'speaking')):
                            args.time_question.clear()
                    if kind == 'recording_cancelled':
                        superseded_native_recording = None
                    if kind == 'voice_started' and pc_input and pc_input['listening'] and not pc_input['done']:
                        native_id = event.get('text', '')
                        if native_id.isascii() and native_id.isdigit():
                            pc_input['native_start'] = (int(native_id), time.monotonic())
                    if kind == 'input_opened' and focus_addressed:
                        focus_call_until = max(focus_call_until, cycle + state.get('reply_remaining_ms', 0) / 1000.)
                    if kind in ('robot_speech_finished', 'robot_speech_started', 'speech_error', 'arm_started', 'arm_stopped',
                                'robot_speech_cancelled', 'stale_speech_cancelled', 'stale_speech_dropped',
                                'audio_error', 'speech_start_timeout', 'speech_failed', 'utterance_ready_truncated',
                                'arm_returning', 'arm_home', 'arm_not_started', 'arm_stopped_by_touch',
                                'auto_motion_guarded', 'reminder_gesture', 'stale_gesture_dropped',
                                'timer_fired', 'countdown_started', 'reminder_due', 'alarm_stopped', 'physical_touch', 'wake_event', 'input_opened', 'input_timeout',
                                'pc_voice_accepted'):
                        # Log booleans only, never the journal's free-form text.
                        # These are the latest observations, not position feedback.
                        arm_flags = {}
                        if kind in ('auto_motion_guarded', 'arm_stopped', 'arm_not_started'):
                            arm = state.get('arm') or {}
                            arm_flags = dict(arm_positioned=arm.get('positioned'), arm_enabled=arm.get('enabled'),
                                             alarm_active=state.get('alarm_active'), host_motion=motion,
                                             camera_present=presence_basis == 'camera' and presence == 'present')
                        log('firmware_event', kind=kind, seq=cursor, **arm_flags)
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
                                barge_in.playback_finished()
                            prepare_pc_reply(state, after_playback=False)
                            listen_pc_reply(_CONVERSATION_IDLE_SECONDS)
                            if state['run_mode'] == 'focus':
                                focus_call_until = cycle + _CONVERSATION_IDLE_SECONDS
                        elif kind in ('robot_speech_cancelled', 'stale_speech_cancelled', 'speech_start_timeout',
                                      'audio_error', 'speech_error', 'physical_touch'):
                            playback = None
                    if (kind == 'focus_answer_for_pc' and focus_call_until is not None and
                            cycle <= focus_call_until and event.get('text')):
                        text = event['text']
                        language = 'zh-CN' if any('\u3400' <= char <= '\u9fff' for char in text) else 'en-US'
                        if _route_spoken_control(client, args, state, text, log, language=language, reply=queue_control,
                                                 on_conversation_end=discard_pending_conversation):
                            clear_chat_turn()
                            continue
                        if handle_focus_check(text, language, state):
                            continue
                        if chatting:
                            cancel_chat_generation()
                            chat_turn.append(text, language, time.monotonic())
                            listen_for_continuation(state)
                            log('chat_request_received', seq=cursor, language=language, turn_revision=chat_turn.revision)
                    if not chatting or requires_wake:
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
                        if _route_spoken_control(client, args, state, text, log, language=language, reply=queue_control,
                                                 mood=route_mood, on_conversation_end=discard_pending_conversation):
                            clear_chat_turn()
                            continue
                        cancel_chat_generation()
                        chat_turn.append(text, language, time.monotonic())
                        listen_for_continuation(state)
                        log('chat_request_received', seq=cursor, language=language, turn_revision=chat_turn.revision)
                transcript_forwarded = False
                if pc_replies is not None and not requires_wake and not state.get('alarm_active'):
                    remaining = state.get('reply_remaining_ms', 0)
                    open_window = remaining > 0 and state.get('input_open') and not state.get('speaking')
                    if pc_input is None and open_window and related_question is None:
                        prepare_pc_reply(state, after_playback=False)
                    if pc_input is not None and not pc_input['done'] and pc_input['question'] is related_question:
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
                                if pc_input.get('warning'):
                                    alert = pc_input['warning']
                                    text = _warning_text(outcome, current, pc_input['state'])
                                    matched, command = split_wake_word(text) if text else (False, '')
                                    spoken = command if matched else text
                                    label = parse_focus_feedback(text)
                                    # Don't carry a provisional hold into another
                                    # listen window after unrelated/unclear audio.
                                    if not label and warnings.answering == alert:
                                        warnings.answering = None
                                    if spoken and is_conversation_end(spoken):
                                        _route_spoken_control(client, args, current, spoken, log,
                                            language=_spoken_language(spoken, args.language), reply=queue_control,
                                            on_conversation_end=discard_pending_conversation)
                                    elif label:
                                        dismiss = warnings.record(alert, current, label, time.time())
                                        if dismiss:
                                            client.event('evidence', value='related', task_revision=task_revision,
                                                         context=alert.context, sample_age_ms=0)
                                        log('warning_feedback', label=label, dismissed=dismiss)
                                    elif text:
                                        if matched:
                                            handle_wake_event(current, dict(text=command), 'pc_wake')
                                        elif parse_focus_task_change(text) or canonical_robot_command(text) == '结束专注':
                                            _route_spoken_control(client, args, current, text, log,
                                                language=_spoken_language(text, args.language), reply=queue_control,
                                                on_conversation_end=discard_pending_conversation)
                                        else:
                                            log('warning_feedback_unclear', characters=len(text),
                                                language=decoded.get('detected_language'))
                                            deadline = pc_input.get('listen_until', 0.)
                                            if deadline > time.monotonic() + .25 and warnings.active == alert:
                                                prepare_pc_reply(current, after_playback=False, warning=alert)
                                                listen_pc_reply(_CONVERSATION_IDLE_SECONDS, deadline=deadline)
                                    else:
                                        log('warning_feedback_empty', status=outcome.get('capture_status'))
                                        left = _remaining_pc_listen(pc_input, current, time.monotonic())
                                        if left and alert == warnings.active:
                                            deadline = pc_input['listen_until']
                                            prepare_pc_reply(current, after_playback=False, warning=alert)
                                            listen_pc_reply(left, deadline=deadline)
                                elif (related_question and pc_input['question'] is related_question and
                                        outcome['capture_status'] == 'truncated' and
                                        related_question.owns_answer(None, pc_input['token'])):
                                    # A shorter recording from the other mic can contain only the
                                    # beginning (e.g. "yes, but ..."). Never label that fragment.
                                    if native_ready:
                                        client.form('/api/mic/ack', seq=native['seq'])
                                        recording_seq = native['seq']
                                    related_question.continue_listening(time.monotonic())
                                    log('focus_answer_incomplete', stage=related_question.stage, reason='truncated')
                                elif (pc_heard and not (native_ready and not decoded.get('text')) and
                                        _same_context(current, pc_input['state'])):
                                    seq = native['seq'] if native_ready else None
                                    captured_slot = pc_input
                                    recorded_end = outcome.get('speech_ended_at') or (outcome['captured_at'] - .5)
                                    chat_turn.end_speech(recorded_end)
                                    try:
                                        accepted = _accept_recorded_text(
                                            client, args, dict(decoded, capture_device='pc'), pc_input['state'], seq, log_voice,
                                            question=pc_input['question'], memory=memory, previous_language=turn_language,
                                            desktop_token=pc_input['token'],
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
                                            # Suppress only the duplicate board clip which began
                                            # during this PC utterance, never an arbitrary next clip.
                                            native_start = captured_slot.get('native_start')
                                            if (seq is None and _active_reply_recording(current)
                                                    and native_start and native_start[1] <= recorded_end):
                                                superseded_native_recording = native_start[0]
                                            turn_language = accepted
                                            transcript_forwarded = True
                                            daily_nudge.pause()
                                            # Reopen on acceptance, before waiting for a board
                                            # round trip, the next heartbeat or generated audio.
                                            if pc_input is captured_slot:
                                                listen_for_continuation(current)
                                        if chat_turn.waiting_for_transcript:
                                            chat_turn.finish_input(time.monotonic(), keep_speech_end=True)
                                else:
                                    log('pc_reply_fallback', status=outcome['capture_status'],
                                        error_type=outcome.get('error_type'), stage=outcome.get('failure_stage'),
                                        error_code=outcome.get('numeric_error_code'))
                                    left = _remaining_pc_listen(pc_input, current, time.monotonic())
                                    if left and not native_ready and not _active_reply_recording(current):
                                        deadline = pc_input['listen_until']
                                        prepare_pc_reply(current, after_playback=False, question=related_question)
                                        listen_pc_reply(left, deadline=deadline)
                                        log('pc_reply_resumed', focus_question=related_question is not None,
                                            remaining_ms=round(left * 1000))
                                    elif (related_question and related_question.phase == 'listening' and
                                          not (native_ready or _active_reply_recording(current)) and
                                          time.monotonic() >= pc_input.get('listen_until', related_question.expires_at)):
                                        related_question.phase = 'closed'
                if (related_question and related_question.phase == 'listening'
                        and related_question.continuation_until is not None):
                    remaining = related_question.continuation_until - time.monotonic()
                    if remaining <= 0:
                        # A deadline limits the start of speech, not an answer already in progress.
                        if not (_active_reply_recording(state) or 'asr' in jobs or
                                (pc_input and not pc_input['done'] and pc_input['listening'])):
                            related_question.phase = 'closed'
                    elif pc_replies is not None and related_question.desktop_token is None:
                        prepare_pc_reply(state, after_playback=False, question=related_question)
                        listen_pc_reply(remaining, deadline=related_question.continuation_until)
                        log('focus_reply_listening_continued', stage=related_question.stage)
                if related_question and (related_question.phase == 'closed' or cycle >= related_question.expires_at or
                                         presence == 'absent' or state.get('run_mode') != 'focus' or state.get('alarm_active')):
                    if related_question.phase == 'closed':
                        work.confirm_current_activity(related_question, observed)
                    if pc_input is not None and pc_input['question'] is related_question:
                        pc_replies.disarm()
                        pc_input = None
                    related_question = None
                voice_busy = args.alarm_audio.busy or any(
                    kind in jobs for kind in ('chat', 'control', 'daily_nudge', 'voice_warmup', 'mode_clip'))
                available = (not requires_wake and state['run_mode'] == 'daily' and presence == 'present' and chat is not None and
                             state.get('audio', {}).get('enabled') and not state.get('alarm_active'))
                if state['run_mode'] != 'daily' or presence == 'absent':
                    daily_nudge.pause()
                defer_control = False
                # A rephrased request can supersede either a cached prompt or a generated readback.
                if pending_control and pending_control[3] == timer_control:
                    if timer_prompt and args.time_question.control_id != timer_control:
                        pending_control = None
                    defer_control = ('asr' in jobs or
                                     (pc_replies is not None and pc_replies.speech_in_progress) or
                                     (args.time_question.proposal and time.monotonic() - timer_sent_at < .45))
                if (pending_control and not defer_control and pending_control[:2] in mode_clips and playback is None
                        and not state.get('alarm_active') and not state.get('speaking') and not _active_reply_recording(state)):
                    phrase, language, requested_state, sequence, listen = pending_control
                    if (not _same_context(state, requested_state) or
                            state['run_mode'] != requested_state['run_mode'] or sequence != latest_control):
                        pending_control = None
                    else:
                        try:
                            client.play(mode_clips[phrase, language], revision=task_revision, purpose='control', reply=listen)
                        except RobotError as exc:
                            if exc.status != 409:
                                raise
                            defer_control = True
                        else:
                            pending_control = None
                            log('local_control_audio_queued', listen=listen, from_cache=True, mode=state['run_mode'])
                            if sequence == timer_control:
                                log('timer_voice_queued', elapsed_ms=round((time.monotonic()-timer_sent_at)*1000),
                                    from_cache=True)
                                if args.time_question.queued(sequence):
                                    prepare_pc_reply(state, after_playback=True)
                if (pending_control and not pending_control[-1] and playback is None and
                        not state.get('alarm_active') and not state.get('speaking') and not _active_reply_recording(state)):
                    # Serve fixed confirmations even while the dynamic voices are warming up.
                    phrase, language, requested_state, sequence, _ = pending_control
                    from data_collection.Camera.voice_audio_cache import CachedVoiceSpeaker
                    from data_fusion.loopy_dialogue import robot_wav
                    profile_name = 'c-bright' if language == 'zh-CN' else 'cosyvoice-native'
                    cached = CachedVoiceSpeaker(profile_id=profile_name).resolve(phrase, language)
                    if cached.get('status') == 'ready' and _same_context(state, requested_state):
                        try:
                            client.play(robot_wav(cached['wav_bytes']), revision=task_revision, purpose='control', reply=False)
                        except RobotError as exc:
                            if exc.status != 409:
                                raise
                            defer_control = True
                        else:
                            pending_control = None
                            log('local_control_audio_queued', listen=False, from_cache=True)
                if (pending_control and not defer_control and not voice_busy and playback is None
                        and not state.get('alarm_active') and not state.get('speaking') and not _active_reply_recording(state)):
                    phrase, language, requested_state, sequence, listen = pending_control
                    if chat is not None:
                        jobs['control'] = (executor.submit(chat.speak, phrase, language), requested_state, (sequence, listen))
                    else:
                        log('local_control_audio_unavailable', reason='clip_not_cached')
                    pending_control = None
                elif (chatting and not pending_control and not voice_busy and playback is None and not state.get('speaking') and
                      pending_chat_reply is None and not transcript_forwarded and
                      not _reply_voice_busy(state, pc_input, pc_replies, preparing=True)):
                    turn = chat_turn.take_ready(time.monotonic())
                    if turn:
                        revision, text, language = turn
                        # A local command may span two ASR segments.
                        if ((is_conversation_end(text) or is_alarm_request(text)) and
                                _route_spoken_control(client, args, state, text, log, language=language,
                                                      reply=queue_control, on_conversation_end=discard_pending_conversation)):
                            clear_chat_turn()
                            continue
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
                                             last_task=state.get('last_task'), language=args.language)
                    if nudge:
                        job = executor.submit(chat.speak, nudge, args.language)
                        jobs['daily_nudge'] = (job, state, (chat_turn.revision, nudge))

                if (mode_warmup and not jobs and not voice_busy and not pending_control and not related_question
                        and not chat_turn.text and not chat_turn.waiting_for_transcript and not playback
                        and not state.get('input_open') and not state.get('speaking') and not state.get('alarm_active')
                        and not _active_reply_recording(state)):
                    key = mode_warmup.pop(0)
                    jobs['mode_clip'] = (executor.submit(chat.speak, *key), state, key)

                args.alarm_audio.tick(state, client, chat, executor, log, can_render=(
                    not voice_busy and not pending_control and not related_question and not chat_turn.text
                    and not playback and not chat_turn.waiting_for_transcript and not state.get('speaking')
                    and not _active_reply_recording(state) and not any(k in jobs for k in
                    ('chat', 'asr', 'control', 'mode_clip', 'daily_nudge', 'voice_warmup'))))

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
                        (pc_input is None or pc_input['done'] or
                         (chat_turn.text and not pc_replies.speech_in_progress and not recording.get('wake_candidate')))):
                    wake_candidate = recording.get('wake_candidate') is True
                    focus_input_closed = (state['run_mode'] == 'focus' and not state.get('awaiting_task') and
                                          not wake_candidate and
                                          (related_question is None or related_question.sequence != seq) and
                                          (focus_call_until is None or cycle > focus_call_until))
                    if requires_wake:
                        client.form('/api/mic/ack', seq=seq)
                        recording_seq = seq
                        log('recording_ignored', reason='conversation_ended', seq=seq)
                    elif superseded_native_recording is not None and seq == superseded_native_recording and not wake_candidate:
                        client.form('/api/mic/ack', seq=seq)
                        superseded_native_recording = None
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
                        if kind == 'chat_warmup':
                            log('chat_model_ready', ready=bool(result), model=str(chat.local_chat.model.name),
                                backend=str(chat.local_chat.backend))
                        elif kind == 'voice_warmup':
                            log('chat_voice_ready', language=args.language,
                                voices=result,
                                runtime=chat.voice_runtime_info())
                            if isinstance(result, dict):
                                mode_warmup = [(phrases[language], language) for language, status in result.items()
                                               if status == 'ready' for phrases in _MODE_REPLIES.values() if language in phrases]
                                # Only generic prompts are warmed, never personal reminders.
                                mode_warmup[:0] = [(prompt, lang) for lang, prompt in CLOCK_PROMPTS.items()
                                                   if result.get(lang) == 'ready']
                                mode_warmup.extend((prompt, lang) for prompts in CLOCK_REPAIR_PROMPTS
                                                   for lang, prompt in prompts.items() if result.get(lang) == 'ready')
                        elif kind == 'mode_clip':
                            mode_clips[sequence] = result
                            log('mode_clip_ready', language=sequence[1], count=len(mode_clips),
                                runtime=chat.voice_runtime_info().get(sequence[1], {}))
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
                                    if (not requires_wake and matched and result.get('status') == 'local_ai_transcribed' and
                                            not current.get('input_open') and not current.get('speaking')):
                                        handle_wake_event(current, {'text': command,
                                                          'detected_language': result.get('detected_language'),
                                                          'wake_decode_ms': result.get('latency_ms')}, 'board_wake')
                                continue
                            if requires_wake:
                                log('recording_ignored', reason='conversation_ended', seq=sequence)
                                recording_seq = None  # Acknowledge only if still on the board next poll.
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
                            request_id, listen = sequence
                            if request_id == timer_control and timer_prompt and args.time_question.control_id != request_id:
                                continue  # Interrupted or replaced while the clock voice was rendering.
                            if (request_id == latest_control and _same_context(latest, captured) and
                                    latest.get('run_mode') == captured.get('run_mode') and not latest.get('alarm_active')):
                                client.play(result, revision=latest['task_revision'], purpose='control', reply=listen)
                                if request_id == timer_control:
                                    log('timer_voice_queued', elapsed_ms=round((time.monotonic()-timer_sent_at)*1000))
                                if args.time_question.queued(request_id):
                                    # Prime the desktop mic now. Only the matching playback
                                    # finish opens the confirmation window for speech.
                                    prepare_pc_reply(latest, after_playback=True)
                                log('local_control_audio_queued', listen=listen)
                        elif kind == 'daily_nudge' and not requires_wake:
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
                        elif kind == 'chat' and result is not None and not requires_wake:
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
                presence_gate.reset()
                consecutive_errors += 1
                if consecutive_errors == 1:
                    log('robot_link_error', reason=str(exc))
                if exc.status == 401 or consecutive_errors >= 30:
                    raise
            if ((pc_input is not None and not pc_input['done']) or pending_control or
                    pending_chat_reply is not None or 'asr' in jobs or 'control' in jobs or
                    ('chat' in jobs and jobs['chat'][0].done())):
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
        _shutdown_bridge(client, stream_id=stream_id, task_revision=task_revision, demo=args.focus_demo,
                         cleared=args.clear_arm, work=work,
                         last_motion=last_motion if not consecutive_errors and sys.exc_info()[0] is None else None)
        if wake is not None:
            wake.close()
        if pc_replies is not None:
            pc_replies.close()
        if barge_in is not None:
            barge_in.close()
        cancel_chat_generation()
        review.close()
        learning.close()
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
                     help='Compatibility flag only. Daily voice gestures use the eyes and audio.')
    run.add_argument('--duration-seconds', type=int, default=0)
    run.add_argument('--allow-cloud-chat', action='store_true', help='Send daily-mode utterance text to OpenAI for chat')
    run.add_argument('--local-chat-model', type=Path, help='Local GGUF chat model, also used when cloud budget is unavailable')
    run.add_argument('--chat-vulkan-device', type=int, help='Optional local llama.cpp Vulkan device index')
    run.add_argument('--allow-focus-chat', action='store_true', help='Extend chat to explicit user wake turns during focus')
    run.add_argument('--chat-max-usd', help='Maximum estimated daily-mode chat spend for this run')
    args = parser.parse_args(argv)
    if args.mode == 'run' and (args.duration_seconds < 0 or (args.allow_cloud_chat and args.chat_max_usd is None)):
        parser.error('specify a nonnegative duration and a chat budget if cloud chat is enabled')
    if args.mode == 'run' and args.allow_focus_chat and not ((args.allow_cloud_chat or args.local_chat_model) and args.pc_wake):
        parser.error('--allow-focus-chat requires chat and --pc-wake')
    if args.mode == 'run' and args.local_chat_model and args.no_asr:
        parser.error('--local-chat-model requires local speech input')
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
