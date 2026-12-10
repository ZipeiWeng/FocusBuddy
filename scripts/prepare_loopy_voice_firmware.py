"""Stage a private Loopy v12.3 build with newly synthesised offline flash audio."""

from argparse import ArgumentParser
import audioop
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile

import numpy as np
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.dynamic_speech import JsonLineSpeechWorker
from data_collection.Camera.voice_profiles import dynamic_voice_profile


SKETCH = 'Loopy_ESP32_v12_3'
FLASH_RATE = 8000
FQBN = 'esp32:esp32:esp32s3:FlashSize=16M,PSRAM=opi,PartitionScheme=huge_app'
ENGLISH = {
    'Hello': "Oh, hello!",
    'StartWorkQuestion': "Ready to get started?",
    'Startled': "Oh! You made me jump.",
    'AskTask': "What are you working on?",
    'FocusStarted': "Right, let's get started.",
    'FocusEnded': "Well done. Time for a break.",
    'CheckRelevance': "Is this part of your task too?",
    'SoftWarn1': "Hey, what are you up to?",
    'SoftWarn2': "Come on, back to it.",
    'SoftWarn3': "Let's stay focused, shall we?",
    'FirmWarn1': "Right. Back to work!",
    'FirmWarn2': "Oi! Focus, please.",
    'FirmWarn3': "Come on. Back to your task!",
    'AlarmWake': "Up you get. Morning!",
    'AlarmMeeting': "Meeting in ten minutes. Don't forget!",
    'AlarmGeneric': "Time's up. Here's your reminder!",
    'FocusMutter': "Focus. Focus.",
    'GoodNight': "I'll just have a little snooze.",
    'LateWork': "It's getting late. Look after yourself.",
    'PreviousTask': "How did you get on with your last task?",
    'VoiceWakeMode': "Just say Loopy when you need me.",
    'VoiceChatMode': "All right, let's have a chat!",
    'TimerSet': "Got it. I'll remind you.",
    'HmmCue': "Hmm?",
}
CHINESE_PUNCTUATION = frozenset('。？！，、；：……')


def prepare_sources(zipped, output):
    staged = {}
    with ZipFile(zipped) as archive:
        for item in archive.infolist():
            parts = PurePosixPath(item.filename).parts
            if not parts or parts[0] != SKETCH or item.is_dir():
                continue
            if len(parts) < 2 or '..' in parts or any('\\' in part or ':' in part for part in parts):
                raise ValueError('Unexpected path in firmware archive')
            if item.file_size > 2 * 1024 * 1024:
                raise ValueError('Unexpected size in firmware archive')
            staged['/'.join(parts[1:])] = archive.read(item)
    if not {'RobotApp.h', 'VoiceAssets.h', 'WiFiSettings.h', 'LoopyTypes.h', 'ControlPage.h'}.issubset(staged):
        raise ValueError('The supplied v12.3 sketch is incomplete')
    root = output / SKETCH
    root.mkdir()
    for name, data in staged.items():
        if name in {'VoiceAssets.h', 'RobotApp.h'}:
            continue
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root, staged


def phrases_from_source(raw, language):
    original = dict(re.findall(r'case Phrase::(\w+):return "([^"]+)";', raw.decode('utf-8-sig')))
    original['HmmCue'] = '嗯？'
    if set(original) != set(ENGLISH):
        raise ValueError('The supplied phrase table does not match the checked v12.3 assets')
    if language == 'en-GB':
        return {name: ENGLISH[name] for name in original}
    return {name: words if words[-1] in CHINESE_PUNCTUATION else words + '。'
            for name, words in original.items()}


def flash_audio(data):
    with wave.open(BytesIO(data)) as recording:
        if recording.getsampwidth() != 2 or recording.getnchannels() != 1:
            raise ValueError('Expected a mono PCM16 speech clip')
        rate = recording.getframerate()
        source = np.frombuffer(recording.readframes(recording.getnframes()), dtype='<i2').astype(np.float64)
    if rate > FLASH_RATE:
        # Windowed sinc low-pass for antialiasing before 8 kHz interpolation.
        taps = np.arange(-64, 65)
        cutoff = 3500 / rate
        kernel = (2 * cutoff * np.sinc(2 * cutoff * taps)) * np.hamming(taps.size)
        source = np.convolve(source, kernel / kernel.sum(), mode='same')
    count = len(source) * FLASH_RATE // rate
    samples = np.interp(np.arange(count) * rate / FLASH_RATE, np.arange(len(source)), source)
    active = np.flatnonzero(np.abs(samples) > 150)
    if not active.size:
        raise ValueError('Speech clip has no audible content')
    samples = samples[max(0, int(active[0]) - 400):int(active[-1]) + 800]
    # Slightly raise the stock 11,000 sample peak while retaining digital headroom.
    pcm = np.rint(samples * (13000 / float(np.max(np.abs(samples))))).astype('<i2')
    if not 1000 <= pcm.size <= FLASH_RATE * 6:
        raise ValueError('Invalid flash speech duration')
    return audioop.lin2ulaw(pcm.tobytes(), 2)


def write_pack(sketch, assets, profile_id, language, alternate=None):
    header = ['#pragma once', '#include <stdint.h>', '#include "LoopyTypes.h"',
              '// Generated offline by prepare_loopy_voice_firmware.py; 8 kHz mu-law.',
              'namespace LoopyVoices {', 'struct Asset {const uint8_t *data;uint32_t samples;uint32_t rate;};',
              'constexpr bool AVAILABLE=true;', f'constexpr const char *PACK_ID="{profile_id}";',
              f'constexpr const char *LANGUAGE="{language}";']
    encoded_arrays = dict(assets)
    if alternate is not None:
        header.insert(2, '#include <atomic>')
        header.extend(['inline std::atomic<bool> useChinese{false};',
                       'inline void selectLanguage(bool chinese){useChinese.store(chinese);}',
                       'inline const char *voicePack(){return useChinese.load()?"c-bright":PACK_ID;}',
                       'inline const char *voiceLanguage(){return useChinese.load()?"zh-CN":LANGUAGE;}'])
        encoded_arrays.update({f'{name}Zh': encoded for name, encoded in alternate.items()})
    else:
        header.extend(['inline const char *voicePack(){return PACK_ID;}',
                       'inline const char *voiceLanguage(){return LANGUAGE;}'])
    for name, encoded in encoded_arrays.items():
        header.append(f'static const uint8_t k{name}[]={{')
        for offset in range(0, len(encoded), 32):
            header.append(','.join(map(str, encoded[offset:offset + 32])) + ',')
        header.append('};')

    def choice(name):
        default = f'Asset{{k{name},sizeof(k{name}),8000}}'
        return default if alternate is None else f'useChinese.load()?Asset{{k{name}Zh,sizeof(k{name}Zh),8000}}:{default}'

    header.extend([f'inline Asset hmm(){{return {choice("HmmCue")};}}',
                   'inline Asset get(Loopy::Phrase phrase){switch(phrase){'])
    header.extend(f'case Loopy::Phrase::{name}:return {choice(name)};' for name in assets if name != 'HmmCue')
    header.extend(['default:return {nullptr,0,8000};}}', '}'])
    (sketch / 'VoiceAssets.h').write_text('\n'.join(header) + '\n', encoding='utf-8')


def update_capability(sketch, original, bilingual=False):
    text = original.decode('utf-8-sig')
    replacements = (
        (r'out="{\"firmware\":\"Loopy v12.3\",\"stream_id\":"+String(journal.streamId())',
         r'out=String("{\"firmware\":\"Loopy v12.3\",\"voice_pack\":")+jsonQuote(LoopyVoices::voicePack())'
         r'+",\"voice_language\":"+jsonQuote(LoopyVoices::voiceLanguage())+'
         + (r'",\"voice_languages\":[\"en-GB\",\"zh-CN\"],"+' if bilingual else '","+')
         + r'"\"quiet_focus_pending\":true,\"voice_wake_only\":true,\"board_wake_capture\":true,\"auto_motion_guarded\":true,\"auto_motion_enabled\":"+jb(autoMotionAllowed(millis()))+",\"stream_id\":"+String(journal.streamId())'),
        ('bool bridgeSeen=false,pcASR=false,pcWake=false,pcChat=false;uint32_t bridgeAt=0;',
         'bool bridgeSeen=false,pcASR=false,pcWake=false,pcChat=false,hostMotionAllowed=false,boardWake=false;uint32_t bridgeAt=0;\n'
         'inline bool autoMotionAllowed(uint32_t now){return hostMotionAllowed&&bridgeSeen&&uint32_t(now-bridgeAt)<15000;}\n'
         'inline bool boardWakeEnabled(uint32_t now){return boardWake&&pcASR&&bridgeSeen&&uint32_t(now-bridgeAt)<15000;}'),
        ('case Loopy::ActionType::Wave:{',
         'case Loopy::ActionType::Wave:{\n    if(a.value&&!autoMotionAllowed(millis())){log("auto_motion_guarded");break;}'),
        ('case Loopy::ActionType::Sound:if(!audioEnabled)break;',
         'case Loopy::ActionType::Sound:if(!audioEnabled)break;'
         'if(a.cue==Loopy::Cue::Hmm&&state.snapshot(millis()).runMode==Loopy::RunMode::Focus)break;'),
        ('if(uint32_t(now-lastAlarmWave)>=15000)', 'if(autoMotionAllowed(now)&&uint32_t(now-lastAlarmWave)>=15000)'),
        ('if(LoopyHardware::waving&&waveOrigin==WaveOrigin::Focus&&!',
         'if(LoopyHardware::waving&&(waveOrigin==WaveOrigin::Focus||waveOrigin==WaveOrigin::Alarm)&&!autoMotionAllowed(now)){\n'
         '  LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;\n'
         ' }\n if(LoopyHardware::waving&&waveOrigin==WaveOrigin::Focus&&!'),
        ('pcChat=server.arg("chat")=="1";ok();',
         'pcChat=server.arg("chat")=="1";hostMotionAllowed=server.arg("motion")=="1";'
         'boardWake=server.arg("board_wake")=="1";ok();'),
        ('const bool capture=!noiseCalibrationBusy()&&!reactionTestActive&&(micTest.active()?micTest.captureRequested():s.listening)&&!s.alarmActive;',
         'const uint32_t now=millis();const auto a=LoopyAudio::status();\n'
         ' const bool awaitingLocalTranscript=bridgeSeen&&pcASR&&uint32_t(now-bridgeAt)<15000&&LoopyAudio::recordingInfo().ready;\n'
         ' const bool wakeMonitor=boardWakeEnabled(now)&&a.speechVad&&a.vadReady&&!s.listening'
         '&&!micTest.active()&&!speechOutstanding&&!a.speaking&&!s.alarmActive;\n'
         ' const bool purrSlot=wakeMonitor&&s.face==Loopy::Face::Asleep&&now%15000u<800u'
         '&&!a.recording&&!a.speechDetected;\n'
         ' const bool wakeCandidate=wakeMonitor&&!purrSlot;\n'
         ' const bool capture=!noiseCalibrationBusy()&&!reactionTestActive&&!s.alarmActive'
         '&&(micTest.active()?micTest.captureRequested():(s.listening||wakeCandidate)&&!awaitingLocalTranscript);'),
        ('LoopyAudio::setCaptureEnabled(capture);', 'LoopyAudio::setCaptureEnabled(capture,wakeCandidate);'),
        ('case LoopyAudio::EventType::VoiceStart:\n    if(state.onVoiceStart(millis()))',
         'case LoopyAudio::EventType::VoiceStart:\n    if(e.wakeCandidate)break;\n    if(state.onVoiceStart(millis()))'),
        ('case LoopyAudio::EventType::VoiceEnd:state.onVoiceEnd(millis());',
         'case LoopyAudio::EventType::VoiceEnd:if(e.wakeCandidate)break;state.onVoiceEnd(millis());'),
        ('lastHandledRecording=e.seq;log(e.truncated?"utterance_ready_truncated":"utterance_ready",String(e.seq).c_str());break;',
         'if(e.wakeCandidate){log("wake_candidate_ready",String(e.seq).c_str());break;}\n'
         '    lastHandledRecording=e.seq;log(e.truncated?"utterance_ready_truncated":"utterance_ready",String(e.seq).c_str());break;'),
        (r'\"wake_word_ready\":"+jb(pcFresh&&pcWake)',
         r'\"wake_word_ready\":"+jb((pcFresh&&pcWake)||(boardWakeEnabled(now)&&a.micReady&&a.speechVad&&a.vadReady))'),
        (r'\"ready\":"+jb(rec.ready)+",\"seq\":"+String(rec.seq)',
         r'\"ready\":"+jb(rec.ready)+",\"wake_candidate\":"+jb(rec.ready&&rec.wakeCandidate)+",\"seq\":"+String(rec.seq)'),
        ('seq!=lastHandledRecording||seq!=rec.seq',
         '!rec.ready||rec.wakeCandidate||seq!=lastHandledRecording||seq!=rec.seq'),
        ('if(raw&&!r.rawAvailable){error(409,"raw_recording_unavailable");return;}\n const uint32_t bytes=r.sampleCount*2;',
         'if(raw&&(!r.rawAvailable||r.wakeCandidate)){error(409,"raw_recording_unavailable");return;}\n const uint32_t bytes=r.sampleCount*2;'),
        ('text.indexOf("停止闹钟")>=0||text.indexOf("关闭闹钟")>=0',
         'text=="停止闹钟"||text=="关闭闹钟"'),
        ('if(text.indexOf("畅聊模式")>=0){state.setVoiceMode(Loopy::VoiceMode::Chat,now);return;}', ''),
        ('if(text.indexOf("唤醒模式")>=0)',
         'if(text=="唤醒模式"||text=="开启唤醒模式"||text=="切换到唤醒模式")'),
        ('text.indexOf("结束专注")>=0||text.indexOf("停止监督")>=0||text=="工作做完了"||text.indexOf("日常模式")>=0',
         'text=="结束专注"||text=="结束专注模式"||text=="停止监督"||text=="工作做完了"||text=="日常模式"'),
        ('text.indexOf("开启专注模式")>=0||text.indexOf("监督我学习")>=0',
         'text=="开启专注模式"||text=="开始专注模式"||text=="监督我学习"||text=="监督我学习吧"'),
        ('if(twice){state.onDoubleTap(millis());log("double_tap");}', 'if(twice){state.onTap(millis());log("double_tap");}'),
        ('log("physical_touch","single");tap(false);}', 'log("physical_touch","single");}'),
        ('if(v!="wake"&&v!="chat"){error(400,"bad_voice_mode");return;}',
         'if(v!="wake"){error(400,"wake_mode_only");return;}'),
        ('state.setVoiceMode(v=="chat"?Loopy::VoiceMode::Chat:Loopy::VoiceMode::Wake,now);',
         'state.setVoiceMode(Loopy::VoiceMode::Wake,now,server.arg("announce")!="0");'),
    )
    for anchor, replacement in replacements:
        if text.count(anchor) != 1:
            raise ValueError('Firmware v12.3 patch anchor differs')
        text = text.replace(anchor, replacement, 1)
    if bilingual:
        anchor = 'else if(ev=="voice_mode"){'
        replacement = ('else if(ev=="voice_language"){\n'
                       '  const String v=server.arg("value");if(v!="en-GB"&&v!="zh-CN"){error(400,"bad_voice_language");return;}\n'
                       '  if(v!=LoopyVoices::voiceLanguage()){LoopyVoices::selectLanguage(v=="zh-CN");log("voice_language",v.c_str());}\n'
                       ' }else if(ev=="voice_mode"){')
        if text.count(anchor) != 1:
            raise ValueError('Firmware v12.3 language event anchor differs')
        text = text.replace(anchor, replacement, 1)
    (sketch / 'RobotApp.h').write_bytes(text.encode('utf-8'))


def update_recording_metadata(sketch, original):
    text = original.decode('utf-8-sig')
    # Tag the clip in the audio task at speech onset, including if a touch or
    # another input event reaches the network task while recording is active.
    for before, after in (
            ('uint32_t recordingSeq;\n};', 'uint32_t recordingSeq;\n bool wakeCandidate;\n};'),
            ('bool rawAvailable;uint32_t latencySamples;};',
             'bool rawAvailable;uint32_t latencySamples;bool wakeCandidate;};'),
            ('bool purr=false,alarm=false,capture=false;', 'bool purr=false,alarm=false,capture=false,wakeCandidate=false;'),
            ('bool speech=false,pcm=false,draining=false,waitForQuiet=false,echoSuppressed=false;',
             'bool speech=false,pcm=false,draining=false,waitForQuiet=false,echoSuppressed=false,recordWakeCandidate=false;'),
            ('const Event e={type,seq,bytes,phrase,success,cancelled,truncated,error,epoch,recordingSeq};',
             'const bool wakeCandidate=rt.recordWakeCandidate&&(type==EventType::VoiceStart'
             '||type==EventType::VoiceEnd||type==EventType::UtteranceReady);\n'
             ' const Event e={type,seq,bytes,phrase,success,cancelled,truncated,error,epoch,recordingSeq,wakeCandidate};'),
            ('rt.capturing=true;rt.activeRecordSeq=++rt.recordSeq;',
             'rt.capturing=true;rt.recordWakeCandidate=d.wakeCandidate;rt.activeRecordSeq=++rt.recordSeq;'),
            ('rt.recordMode,rt.recordSpeechVad,rt.recordVadMode,true,NoiseReducer::LatencySamples};',
             'rt.recordMode,rt.recordSpeechVad,rt.recordVadMode,!rt.recordWakeCandidate,'
             'NoiseReducer::LatencySamples,rt.recordWakeCandidate};'),
            ('if(!enabled){cancelRecording();return;}',
             'if(!enabled||(rt.capturing&&rt.recordWakeCandidate!=d.wakeCandidate)){cancelRecording();return;}'),
            ('inline void setCaptureEnabled(bool on){portENTER_CRITICAL(&Detail::mux);Detail::desired.capture=on;',
             'inline void setCaptureEnabled(bool on,bool wakeCandidate=false){portENTER_CRITICAL(&Detail::mux);'
             'Detail::desired.capture=on;Detail::desired.wakeCandidate=on&&wakeCandidate;')):
        if text.count(before) != 1:
            raise ValueError('Firmware recording metadata anchor differs')
        text = text.replace(before, after, 1)
    (sketch / 'AudioIO.h').write_bytes(text.encode('utf-8'))


def update_conversation_feedback(sketch):
    """Keep feedback tied to the real, half-duplex reply window."""
    patches = {
        'LoopyTypes.h': (('Alarm,Listen,Confirm};', 'Alarm,Listen,Confirm,ReplyTimeout};'),),
        'AudioSynth.h': (
            ('case Loopy::Cue::Listen:duration=.12f;hz=990; amp=1500;break;',
             'case Loopy::Cue::Listen:duration=.12f;hz=t<.06f?760:1080; amp=1700;break;\n'
             '     case Loopy::Cue::ReplyTimeout:duration=.18f;hz=t<.09f?675:440; amp=1450;break;'),
        ),
        'LoopyState.h': (
            ('InputOpened,InputClosed,StopAudio};', 'InputOpened,InputClosed,StopAudio,InputTimeout};'),
            ('bool inputWindowActive=false;', 'bool inputWindowActive=false,replyPreparing=false,processing=false;'),
            ('speechReply_=false;warningLevel_=0;',
             'speechReply_=false;replyPreparing_=false;hostVoicePending_=false;warningLevel_=0;'),
            ('s.inputRemainingMs=s.inputWindowActive?timing_.inputWindowMs-elapsed(now,inputAt_):0;',
             's.inputRemainingMs=s.inputWindowActive?timing_.inputWindowMs-elapsed(now,inputAt_):0;\n'
             '    s.replyPreparing=replyPreparing_;s.processing=waitingResponse_;'),
            ('humanTalking_=false;waitingResponse_=false;closeInput();waking_=false;',
             'humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();waking_=false;'),
            ('void cancelInput(uint32_t now){updateClock(now);humanTalking_=false;waitingResponse_=false;closeInput();}',
             'void cancelInput(uint32_t now){updateClock(now);humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();}\n'
             '  void setHostVoicePending(bool pending){hostVoicePending_=pending;}'),
            ('humanTalking_=false;waitingResponse_=false;closeInput();\n  }\n  void onSpeechEnd',
             'humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();\n  }\n  void onSpeechEnd'),
            ('speaking_=false;speechReply_=false;waitingResponse_=false;\n    if(shouldReply',
             'speaking_=false;speechReply_=false;waitingResponse_=false;replyPreparing_=false;\n    if(shouldReply'),
            ('if(shouldReply && presence_!=Presence::Absent)openInput(now);',
             'if(shouldReply && presence_!=Presence::Absent && !alarm_){\n'
             '      // End the short ready cue and the audio echo guard before opening the microphone.\n'
             '      replyPreparing_=true;replyReadyAt_=now+450u;\n'
             '      push(ActionType::Sound,Phrase::None,Cue::Listen);\n'
             '    }'),
            ('humanTalking_=false;waitingResponse_=false;closeInput();\n    push(ActionType::StopAudio)',
             'humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();\n'
             '    push(ActionType::StopAudio)'),
            ('if(inputOpen_ && elapsed(now,inputAt_)>=timing_.inputWindowMs)closeInput();',
             'if(replyPreparing_ && int32_t(now-replyReadyAt_)>=0){replyPreparing_=false;openInput(now);}\n'
             '    if(inputOpen_ && elapsed(now,inputAt_)>=timing_.inputWindowMs){\n'
             '      closeInput();push(ActionType::InputTimeout);\n'
             '    }'),
            ('if(waitingResponse_ && elapsed(now,responseAt_)>=timing_.responseWaitMs)',
             'if(waitingResponse_ && !hostVoicePending_ && elapsed(now,responseAt_)>=timing_.responseWaitMs)'),
            ('return voiceMode_==VoiceMode::Chat || (inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs);',
             'return (waitingResponse_ && hostVoicePending_) ||\n'
             '           (inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs);'),
            ('waitingResponse_=false;humanTalking_=false;lastHumanAt_=now;waking_=true;wakeAt_=now;',
             'waitingResponse_=false;replyPreparing_=false;humanTalking_=false;lastHumanAt_=now;waking_=true;wakeAt_=now;'),
            ('!inputOpen_ && !waitingResponse_ && !alarm_;', '!inputOpen_ && !replyPreparing_ && !waitingResponse_ && !alarm_;'),
            ('if(inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs)return Face::Listening;\n'
             '    if(runMode_==RunMode::Focus){',
             'if(inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs)return Face::Listening;\n'
             '    if(waitingResponse_)return Face::Thinking;\n'
             '    if(runMode_==RunMode::Focus){'),
            ('bool episode_=false,warnedEpisode_=',
             'bool replyPreparing_=false,hostVoicePending_=false;uint32_t replyReadyAt_=0;\n'
             '  bool episode_=false,warnedEpisode_='),
        ),
        'RobotApp.h': (
            ('hostMotionAllowed=false,boardWake=false;', 'hostMotionAllowed=false,boardWake=false,hostVoicePending=false;'),
            ('case Loopy::ActionType::InputClosed:log("input_window_closed");break;',
             'case Loopy::ActionType::InputClosed:log("input_window_closed");break;\n'
             '   case Loopy::ActionType::InputTimeout:{\n'
             '    log("input_timeout","wake word or double touch required");\n'
             '    const auto a=LoopyAudio::status();\n'
             '    if(audioEnabled&&!a.recording&&!a.speechDetected&&!a.speaking&&!speechOutstanding)\n'
             '     LoopyAudio::playCue(Loopy::Cue::ReplyTimeout);\n'
             '    break;}'),
            ('const bool wakeMonitor=boardWakeEnabled(now)', 'const bool wakeMonitor=!s.replyPreparing&&boardWakeEnabled(now)'),
            (r'\"voice_wake_only\":true,', r'\"voice_wake_only\":true,\"voice_feedback_v1\":true,'),
            (r'+",\"reply_remaining_ms\":"+String(s.inputRemainingMs)',
             r'+",\"voice_pending\":"+jb(pcFresh&&hostVoicePending)+",\"processing\":"+jb(s.processing)'
             r'+",\"reply_preparing\":"+jb(s.replyPreparing)+",\"reply_remaining_ms\":"+String(s.inputRemainingMs)'),
            ('if(!auth())return;bridgeSeen=true;bridgeAt=millis();pcASR=',
             'if(!auth())return;const String pending=server.arg("voice_pending");'
             'if(server.hasArg("voice_pending")&&pending!="0"&&pending!="1"){error(400,"invalid_voice_pending");return;}'
             'hostVoicePending=pending=="1";bridgeSeen=true;bridgeAt=millis();pcASR='),
            ('}else{tap(false);}\n applyText(text,fromVoice);ok();',
             '}else if(server.arg("source")=="pc_voice"){\n'
             '  const uint32_t now=millis();const auto s=state.snapshot(now);\n'
             '  const auto rec=LoopyAudio::recordingInfo();uint64_t rev;\n'
             '  if(!number(server.arg("task_revision"),rev)||rev!=s.taskVersion){error(409,"stale_task_revision");return;}\n'
             '  if(s.alarmActive||noiseCalibrationBusy()||micTest.active()||reactionTestActive||!s.listening||\n'
             '     s.humanTalking||(rec.ready&&!rec.wakeCandidate)||!state.onVoiceStart(now)){\n'
             '   error(409,"pc_voice_input_not_available");return;\n'
             '  }\n'
             '  state.onVoiceEnd(now);log("pc_voice_accepted");fromVoice=true;\n'
             ' }else{tap(false);}\n applyText(text,fromVoice);ok();'),
            ('updateDemo();processAudio();micTestTick();state.tick(millis());',
             'state.setHostVoicePending(hostVoicePending&&pcASR&&bridgeSeen&&uint32_t(millis()-bridgeAt)<15000);\n'
             ' updateDemo();processAudio();micTestTick();state.tick(millis());'),
        ),
        'Expression.h': (
            ('bool mirrorBrows=false;', 'bool mirrorBrows=false;uint8_t phaseBadge=0;'),
            ('a.touchGlow==b.touchGlow && a.touchStyle==b.touchStyle &&',
             'a.touchGlow==b.touchGlow && a.touchStyle==b.touchStyle && a.phaseBadge==b.phaseBadge &&'),
            ('v.eye.pupilRadiusX*=0.94f;v.eye.pupilRadiusY*=0.98f;',
             'v.phaseBadge=1;v.eye.pupilRadiusX*=1.12f;v.eye.pupilRadiusY*=1.16f;'),
            ('v.eye.pupilX+=17.0f+halfPixel(3.0f*sinf(t*0.85f));',
             'v.phaseBadge=2;v.eye.pupilX+=27.0f+halfPixel(3.0f*sinf(t*0.85f));'),
            ('if(!mask && v.warmTint<=0 && v.sleepLine<=0 && v.touchGlow<=0)return;',
             'if(!mask && v.warmTint<=0 && v.sleepLine<=0 && v.touchGlow<=0 && !v.phaseBadge)return;'),
            ('      output[i]=c;',
             '      if(v.phaseBadge && x>=103 && x<=136 && y>=191 && y<=209){\n'
             '        const int column=(x-103)/7,local=(x-103)%7;\n'
             '        const int dy=y<200?200-y:y-200,dx=column<2?2-column:column-2;\n'
             '        if(v.phaseBadge==1 && local<4 && dy<=8-2*dx)c=0x07FF;\n'
             '        if(v.phaseBadge==2 && (column==0||column==2||column==4) && local<5 && dy<=2)c=0xFD20;\n'
             '      }\n'
             '      output[i]=c;'),
        ),
    }
    return apply_firmware_patches(sketch, patches, 'conversation feedback')


def apply_firmware_patches(sketch, patches, feature):
    for filename, replacements in patches.items():
        path = sketch / filename
        text = path.read_text(encoding='utf-8-sig')
        for anchor, replacement in replacements:
            if text.count(anchor) != 1:
                raise ValueError(f'Firmware {feature} patch differs in {filename}: {anchor!r}')
            text = text.replace(anchor, replacement, 1)
        path.write_bytes(text.encode('utf-8'))
    return set(patches)


def update_daily_moods(sketch):
    """Animate a short daily mood, with an optional addressed reply window."""
    patches = {
        'LoopyTypes.h': (
            ('Suspicious,Angry,Happy,Alarm};', 'Suspicious,Angry,Happy,Alarm,Sad,Grumpy,PlayfulAngry};\n'
             'enum class DailyMood:uint8_t {Neutral,Sleepy,Happy,Sad,Grumpy,Angry};\n'
             'constexpr bool validFace(Face face){return uint8_t(face)<=uint8_t(Face::PlayfulAngry);}'),
            ('Listen,Confirm,ReplyTimeout};', 'Listen,Confirm,ReplyTimeout,MoodSleepy,MoodHappy,MoodSad,MoodGrumpy,MoodAngry};'),
            ('case Face::Alarm:return "alarm";}return "daily";}\n',
             'case Face::Alarm:return "alarm";case Face::Sad:return "sad";case Face::Grumpy:return "grumpy";'
             'case Face::PlayfulAngry:return "angry";}return "daily";}\n'
             'inline const char *moodName(DailyMood mood){switch(mood){\n'
             ' case DailyMood::Sleepy:return "sleepy";case DailyMood::Happy:return "happy";\n'
             ' case DailyMood::Sad:return "sad";case DailyMood::Grumpy:return "grumpy";\n'
             ' case DailyMood::Angry:return "angry";default:return "neutral";}}\n'),
        ),
        'AudioSynth.h': (
            ('case Loopy::Cue::ReplyTimeout:duration=.18f;hz=t<.09f?675:440; amp=1450;break;',
             'case Loopy::Cue::ReplyTimeout:duration=.18f;hz=t<.09f?675:440; amp=1450;break;\n'
             '     case Loopy::Cue::MoodSleepy:duration=.28f;hz=465-330*t; amp=1250;break;\n'
             '     case Loopy::Cue::MoodHappy:duration=.23f;hz=t<.07f?560:t<.14f?745:940; amp=1600;break;\n'
             '     case Loopy::Cue::MoodSad:duration=.32f;hz=445-410*t+26*sinf(55*t); amp=t>.13f&&t<.17f?0:1400;break;\n'
             '     case Loopy::Cue::MoodGrumpy:duration=.19f;hz=275+40*sinf(38*t); amp=1400;break;\n'
             '     case Loopy::Cue::MoodAngry:duration=.24f;hz=t<.11f?430:330; amp=t>.095f&&t<.13f?0:1650;break;'),
        ),
        'LoopyState.h': (
            ('Face face=Face::Daily;', 'Face face=Face::Daily;DailyMood mood=DailyMood::Neutral;'),
            ('speechReply_=false;replyPreparing_=false;hostVoicePending_=false;warningLevel_=0;',
             'speechReply_=false;replyPreparing_=false;hostVoicePending_=false;moodReadyFollow_=false;'
             'clearMood();warningLevel_=0;'),
            ('const Face current=faceAt(now);',
             'const Face current=faceAt(now);\n'
             '    if(moodCuePending_ && canSpeakNow() && !waking_ && presence_==Presence::Present){\n'
             '      moodCuePending_=false;push(ActionType::Sound,Phrase::None,moodCue());\n'
             '    }'),
            ('s.replyPreparing=replyPreparing_;s.processing=waitingResponse_;',
             's.replyPreparing=replyPreparing_;s.processing=waitingResponse_;s.mood=dailyMood_;'),
            ('if(p!=Presence::Present){\n      breakEpisode();',
             'if(p!=Presence::Present){\n      clearMood();breakEpisode();'),
            ('void setHostVoicePending(bool pending){hostVoicePending_=pending;}',
             'void setHostVoicePending(bool pending){hostVoicePending_=pending;}\n'
             '  bool setDailyMood(DailyMood mood,uint32_t now,bool reply){\n'
             '    updateClock(now);\n'
             '    if(runMode_!=RunMode::Daily || alarm_ || presence_!=Presence::Present)return false;\n'
             '    if(reply && (humanTalking_ || speaking_ || (!listening(now) && !waitingResponse_)))return false;\n'
             '    if(mood==DailyMood::Neutral)clearMood();\n'
             '    else if(dailyMood_!=mood){dailyMood_=mood;moodUntil_=now+12000u;moodCuePending_=true;}\n'
             '    if(!reply)return true;\n'
             '    closeInput();waitingResponse_=false;waking_=false;lastHumanAt_=now;\n'
             '    replyPreparing_=true;moodReadyFollow_=mood!=DailyMood::Neutral;\n'
             '    replyReadyAt_=now+(moodReadyFollow_?330u:450u);\n'
             '    moodCuePending_=false;push(ActionType::Sound,Phrase::None,moodReadyFollow_?moodCue():Cue::Listen);\n'
             '    return true;\n'
             '  }'),
            ('replyPreparing_=true;replyReadyAt_=now+450u;', 'replyPreparing_=true;replyReadyAt_=now+450u;moodReadyFollow_=false;'),
            ('runMode_=RunMode::Focus;awaitingTask_=true;', 'clearMood();runMode_=RunMode::Focus;awaitingTask_=true;'),
            ('memcpy(task_,candidate,sizeof(task_));runMode_=RunMode::Focus;',
             'clearMood();memcpy(task_,candidate,sizeof(task_));runMode_=RunMode::Focus;'),
            ('if(alarm_)return;alarm_=true;speaking_=', 'if(alarm_)return;clearMood();alarm_=true;speaking_='),
            ('presence_=Presence::Unknown;hasPresence_=false;breakEpisode();',
             'presence_=Presence::Unknown;hasPresence_=false;clearMood();breakEpisode();'),
            ('if(replyPreparing_ && int32_t(now-replyReadyAt_)>=0){replyPreparing_=false;openInput(now);}',
             'if(dailyMood_!=DailyMood::Neutral && int32_t(now-moodUntil_)>=0)clearMood();\n'
             '    if(replyPreparing_ && int32_t(now-replyReadyAt_)>=0){\n'
             '      if(moodReadyFollow_){\n'
             '        moodReadyFollow_=false;replyReadyAt_=now+450u;push(ActionType::Sound,Phrase::None,Cue::Listen);\n'
             '      }else{replyPreparing_=false;openInput(now);}\n'
             '    }'),
            ('closeInput();push(ActionType::InputTimeout);', 'closeInput();clearMood();push(ActionType::InputTimeout);'),
            ('if(presence_==Presence::Unknown)return Face::Daily;\n    const uint32_t idle=',
             'if(presence_==Presence::Unknown)return Face::Daily;\n'
             '    switch(dailyMood_){\n'
             '      case DailyMood::Sleepy:return Face::Drowsy;case DailyMood::Happy:return Face::Happy;\n'
             '      case DailyMood::Sad:return Face::Sad;case DailyMood::Grumpy:return Face::Grumpy;\n'
             '      case DailyMood::Angry:return Face::PlayfulAngry;default:break;\n'
             '    }\n    const uint32_t idle='),
            ('void breakEpisode(){episode_=false;',
             'void clearMood(){dailyMood_=DailyMood::Neutral;moodCuePending_=false;}\n'
             '  Cue moodCue()const{switch(dailyMood_){\n'
             '    case DailyMood::Sleepy:return Cue::MoodSleepy;case DailyMood::Happy:return Cue::MoodHappy;\n'
             '    case DailyMood::Sad:return Cue::MoodSad;case DailyMood::Grumpy:return Cue::MoodGrumpy;\n'
             '    case DailyMood::Angry:return Cue::MoodAngry;default:return Cue::None;}}\n'
             '  void breakEpisode(){episode_=false;'),
            ('bool replyPreparing_=false,hostVoicePending_=false;uint32_t replyReadyAt_=0;',
             'bool replyPreparing_=false,hostVoicePending_=false,moodCuePending_=false,moodReadyFollow_=false;\n'
             '  uint32_t replyReadyAt_=0,moodUntil_=0;DailyMood dailyMood_=DailyMood::Neutral;'),
        ),
        'RobotApp.h': (
            (r'\"voice_feedback_v1\":true,', r'\"voice_feedback_v1\":true,\"mood_feedback_v1\":true,'),
            (r'+",\"processing\":"+jb(s.processing)',
             r'+",\"processing\":"+jb(s.processing)+",\"mood\":"+jsonQuote(Loopy::moodName(s.mood))'),
            ('else if(ev=="proactive"){',
             'else if(ev=="mood"){\n'
             '  const String value=server.arg("value"),reply=server.arg("reply");Loopy::DailyMood mood;\n'
             '  if(value=="neutral")mood=Loopy::DailyMood::Neutral;else if(value=="sleepy")mood=Loopy::DailyMood::Sleepy;\n'
             '  else if(value=="happy")mood=Loopy::DailyMood::Happy;else if(value=="sad")mood=Loopy::DailyMood::Sad;\n'
             '  else if(value=="grumpy")mood=Loopy::DailyMood::Grumpy;else if(value=="angry")mood=Loopy::DailyMood::Angry;\n'
             '  else{error(400,"invalid_daily_mood");return;}\n'
             '  if(server.hasArg("reply")&&reply!="0"&&reply!="1"){error(400,"invalid_mood_reply");return;}\n'
             '  const auto audio=LoopyAudio::status();\n'
             '  if(micTest.active()||noiseCalibrationBusy()||reactionTestActive||\n'
             '     (reply=="1"&&(speechOutstanding||audio.speaking||audio.recording))||\n'
             '     !state.setDailyMood(mood,now,reply=="1")){error(409,"mood_not_available");return;}\n'
             '  log("daily_mood",Loopy::moodName(mood));\n'
             ' }else if(ev=="proactive"){'),
            ('if(a.cue==Loopy::Cue::Alarm)LoopyAudio::setAlarm(true);else LoopyAudio::playCue(a.cue);break;',
             'if(a.cue>=Loopy::Cue::MoodSleepy){\n'
             '    const auto audio=LoopyAudio::status();\n'
             '    if(audio.recording||audio.speaking||speechOutstanding||state.snapshot(millis()).alarmActive)break;\n'
             '   }\n'
             '   if(a.cue==Loopy::Cue::Alarm)LoopyAudio::setAlarm(true);else LoopyAudio::playCue(a.cue);break;'),
        ),
        'EyeService.h': (
            ('static_cast<uint8_t>(face)>static_cast<uint8_t>(Loopy::Face::Alarm) ||', '!Loopy::validFace(face) ||'),
        ),
        'Expression.h': (
            ('      case Loopy::Face::Angry:',
             '      case Loopy::Face::PlayfulAngry:\n'
             '      case Loopy::Face::Angry:\n'
             '        if(face==Loopy::Face::PlayfulAngry && age<540){\n'
             '          v.phaseBadge=4;v.eye.pupilX+=halfPixel(6.0f*(1.0f-float(age)/540.0f)*sinf(t*49.0f));\n'
             '        }'),
            ('      case Loopy::Face::Alarm:',
             '      case Loopy::Face::Sad:\n'
             '        v.phaseBadge=3;v.eye.pupilY+=26.0f;v.eye.pupilRadiusX*=0.84f;v.eye.pupilRadiusY*=0.88f;\n'
             '        v.upperY=103.0f;v.upperSlope=-0.17f;v.mirrorBrows=true;break;\n'
             '      case Loopy::Face::Grumpy:\n'
             '        v.eye.pupilY+=14.0f;v.eye.pupilX-=12.0f;v.eye.pupilRadiusY*=0.84f;\n'
             '        v.upperY=119.0f;v.upperSlope=0.15f;v.lowerY=180.0f;v.lowerCurve=5.0f;\n'
             '        v.warmTint=0.14f;v.mirrorBrows=true;break;\n'
             '      case Loopy::Face::Alarm:'),
            ('      output[i]=c;',
             '      if(v.phaseBadge==3){\n'
             '        const int dx=x-(rightEye?177:62),dy=y-184;\n'
             '        if(dy>=-17 && dy<=3 && (dx*dx+4*dy*dy<=165 || (dy<0 && dx*dx<=(dy+18)*(dy+18)/6)))\n'
             '          c=dy<-2 && dx<0?0xAFFF:0x05FF;\n'
             '      }\n'
             '      if(v.phaseBadge==4){\n'
             '        const int xmark=rightEye?x-169:70-x,ymark=y-65;\n'
             '        if(xmark>=0 && xmark<=18 && ((2*ymark+xmark>=6 && 2*ymark+xmark<=10) ||\n'
             '           (2*ymark+xmark>=20 && 2*ymark+xmark<=24)))c=0xFD20;\n'
             '      }\n'
             '      output[i]=c;'),
        ),
    }
    return apply_firmware_patches(sketch, patches, 'daily moods')


def update_wave_expression(sketch):
    """Give the active arm sequence priority over transient eye expressions."""
    return apply_firmware_patches(sketch, {
        'LoopyTypes.h': (
            ('constexpr bool validFace(Face face){return uint8_t(face)<=uint8_t(Face::PlayfulAngry);}',
             'constexpr bool validFace(Face face){return uint8_t(face)<=uint8_t(Face::PlayfulAngry);}\n'
             'constexpr Face waveDisplayFace(Face normal,bool waving,bool playful){\n'
             ' return waving?(playful?Face::PlayfulAngry:Face::Angry):normal;\n'
             '}'),
        ),
        'RobotApp.h': (
            (' if(reactionTestActive)wanted=Loopy::Face::Angry;\n',
             ' if(reactionTestActive)wanted=Loopy::Face::Angry;\n'
             ' const bool playfulWave=waveOrigin==WaveOrigin::Manual&&!reactionTestActive;\n'
             ' wanted=Loopy::waveDisplayFace(wanted,LoopyHardware::waving,playfulWave);\n'),
        ),
    }, 'wave expression')


def update_focus_demo(sketch, firm_audio):
    """Add an opt-in 5+5 second demo with its own firm English clip."""
    exact_firm = flash_audio(firm_audio.read_bytes())
    audio_lines = [','.join(map(str, exact_firm[offset:offset + 32])) + ','
                   for offset in range(0, len(exact_firm), 32)]
    audio_array = '\n'.join(['static const uint8_t kDemoFirmWarn[]={', *audio_lines, '};'])
    sources = apply_firmware_patches(sketch, {
        'LoopyTypes.h': (
            ('PreviousTask,VoiceWakeMode,VoiceChatMode,TimerSet',
             'PreviousTask,VoiceWakeMode,VoiceChatMode,TimerSet,DemoFirmWarn'),
            (' case Phrase::FirmWarn1:return',
             ' case Phrase::DemoFirmWarn:return "Go to work!";\n case Phrase::FirmWarn1:return'),
        ),
        'VoiceAssets.h': (
            ('inline Asset get(Loopy::Phrase phrase){switch(phrase){',
             audio_array + '\n'
             'inline Asset get(Loopy::Phrase phrase){switch(phrase){\n'
             'case Loopy::Phrase::DemoFirmWarn:return Asset{kDemoFirmWarn,sizeof(kDemoFirmWarn),8000};'),
        ),
        'SpeechGate.h': (
            ('  case Phrase::FirmWarn1:case Phrase::FirmWarn2:case Phrase::FirmWarn3:',
             '  case Phrase::FirmWarn1:case Phrase::FirmWarn2:case Phrase::FirmWarn3:case Phrase::DemoFirmWarn:'),
        ),
        'LoopyState.h': (
            ('  uint8_t warningLevel=0;', '  uint8_t warningLevel=0;bool focusDemo=false;'),
            ('    s.speechIdleMs=elapsed(now,lastVoiceAt_);s.warningLevel=warningLevel_;',
             '    s.speechIdleMs=elapsed(now,lastVoiceAt_);s.warningLevel=warningLevel_;s.focusDemo=focusDemo_;'),
            ('    hadHmm_=false;clearQuestions();scheduleMutter(now);',
             '    focusDemo_=false;hadHmm_=false;clearQuestions();scheduleMutter(now);'),
            ('  void onEvidence(Evidence e,const char *context,uint32_t now){',
             '  bool setFocusDemo(bool enabled,uint32_t now){\n'
             '    updateClock(now);if(runMode_!=RunMode::Focus || awaitingTask_ || alarm_)return false;\n'
             '    if(focusDemo_!=enabled){resetEvaluation();focusDemo_=enabled;}return true;\n'
             '  }\n'
             '  void onEvidence(Evidence e,const char *context,uint32_t now){'),
            ('    const Evidence old=evidence_;evidence_=e;evidenceAt_=now;hasEvidence_=e!=Evidence::Unknown;',
             '    if(focusDemo_&&(e!=Evidence::Unrelated || !context || strcmp(context_,context))){\n'
             '      breakEpisode();warningLevel_=0;\n'
             '    }\n'
             '    const Evidence old=evidence_;evidence_=e;evidenceAt_=now;hasEvidence_=e!=Evidence::Unknown;'),
            ('      if(evidence_==Evidence::Unrelated && hasEvidence_)return Face::Angry;',
             '      if(evidence_==Evidence::Unrelated && hasEvidence_){\n'
             '        if(!focusDemo_ || warningLevel_>=2)return Face::Angry;\n'
             '        return warningLevel_==1?Face::PlayfulAngry:Face::Suspicious;\n'
             '      }'),
            ('    evidence_=Evidence::Unknown;hasEvidence_=false;context_[0]=0;',
             '    focusDemo_=false;evidence_=Evidence::Unknown;hasEvidence_=false;context_[0]=0;'),
            ('    if(!warnedEpisode_){',
             '    if(focusDemo_){\n'
             '      if(!warnedEpisode_ && elapsed(now,episodeAt_)>=5000u){\n'
             '        if(requestSpeech(Phrase::SoftWarn2,now,false)){warningLevel_=1;warnedEpisode_=true;episodeAt_=now;}\n'
             '      }else if(warnedEpisode_ && warningLevel_==1 && elapsed(now,episodeAt_)>=5000u){\n'
             '        if(requestSpeech(Phrase::DemoFirmWarn,now,false)){\n'
             '          warningLevel_=2;push(ActionType::Wave,Phrase::None,Cue::None,1);\n'
             '        }\n'
             '      }\n'
             '      return;\n'
             '    }\n'
             '    if(!warnedEpisode_){'),
            ('  uint8_t warningLevel_=0;', '  uint8_t warningLevel_=0;bool focusDemo_=false;'),
        ),
        'RobotApp.h': (
            (' else if(ev=="evidence"){',
             ' else if(ev=="focus_demo"){\n'
             '  uint64_t revision;const String v=server.arg("value");\n'
             '  if(v!="on"&&v!="off"){error(400,"bad_focus_demo_value");return;}\n'
             '  if(!number(server.arg("task_revision"),revision)||revision!=state.snapshot(now).taskVersion||\n'
             '     !state.setFocusDemo(v=="on",now)){error(409,"focus_demo_requires_current_task");return;}\n'
             '  log("focus_demo",v.c_str());\n'
             ' }else if(ev=="evidence"){'),
            (r'",\"warning_level\":"+String(s.warningLevel)',
             r'",\"warning_level\":"+String(s.warningLevel)+",\"focus_demo_supported\":true,\"focus_demo\":"+jb(s.focusDemo)'),
        ),
    }, 'focus demonstration')
    return sources, sha256(exact_firm).hexdigest()


def update_control_page(sketch, original):
    text = original.decode('utf-8-sig')
    text, replaced = re.subn(r'<div id="chatCard".*?</div>', '', text)
    if replaced != 1:
        raise ValueError('Firmware continuous-listening panel anchor differs')
    for before, after in (
            ("$('chatCard').classList.toggle('active',s.voice_mode==='chat');", ''),
            ("s.voice_mode==='chat'?'畅聊模式正在持续等待。':", ''),
            ('单击：打开一次语音输入。', '单击：显示触摸反馈。'),
            ('双击：切换听音方式。', '双击：打开一次语音输入。'),
            ('双击成功 ✓  已切换听音方式', '双击成功 ✓  已打开一次输入'),
            ('单击成功 ✓  已打开一次输入', '单击成功 ✓'),
            ('轻点眼睛，再说一句话。', '双击眼睛或说出唤醒词，再说一句话。'),
            ('轻点眼睛或开始录音测试后', '双击眼睛或开始录音测试后'),
            ('轻点眼睛可打断播报并打开输入。', '双击眼睛可打断播报并打开输入。'),
            ('轻点眼睛或听音模式打开的普通输入', '双击眼睛或唤醒后打开的普通输入'),
            ('等待你轻点眼睛', '等待唤醒'),
            ('轻点一次，或说“Loopy”后再开口。', '双击眼睛，或说“Loopy”后再开口。'),
            ('轻点一次眼睛后说话；当前尚未启用“Loopy”唤醒词识别。', '双击眼睛后说话；当前尚未启用“Loopy”唤醒词识别。'),
            ('ready=!!r.ready,cal=', 'ready=!!r.ready&&!r.wake_candidate,cal='),
            ('!latest.recording||!latest.recording.ready)', '!latest.recording||!latest.recording.ready||latest.recording.wake_candidate)'),
            ('。切换模式不会自动获得这些能力。', '。只支持唤醒输入。'),
            ('我要工作了／写论文／开启畅聊模式', '我要工作了／写论文／帮我计时'),
            ('专注中只处理必要提问和控制', '专注中等待你唤醒'),
            ("chat:'畅聊',", '')):
        if text.count(before) != 1:
            raise ValueError('Firmware listening UI anchor differs')
        text = text.replace(before, after, 1)
    (sketch / 'ControlPage.h').write_bytes(text.encode('utf-8'))


def read_ready_pack(directory, requested_language, *, allow_incomplete=False):
    receipt = json.loads((directory / 'voice_build_receipt.json').read_text(encoding='utf-8'))
    actual_profile = 'c-bright' if requested_language == 'zh-CN' else 'cosyvoice-native'
    if ((not receipt['complete'] and not allow_incomplete) or receipt['voice_language'] != requested_language
            or receipt['voice_pack'] != actual_profile):
        raise ValueError('Only a complete selected voice pack can be reused')
    sha_by_name = {entry['name']: entry['mu_law_sha256'] for entry in receipt['assets']}
    source = (directory / SKETCH / 'VoiceAssets.h').read_text(encoding='utf-8')
    arrays = {name: bytes(int(x) for x in numbers.split(',') if x.strip())
              for name, numbers in re.findall(r'static const uint8_t k(\w+)\[\]=\{([\d,\s]+)\};', source)}
    if set(arrays) != set(ENGLISH) or sha_by_name != {name: sha256(value).hexdigest() for name, value in arrays.items()}:
        raise ValueError('The ready pack bytes do not match its checked synthesis receipt')
    return arrays, receipt['assets']


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--source-zip', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--language', choices=('en-GB', 'zh-CN'), default='en-GB')
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument('--reuse-from', type=Path, help='Reuse a complete verified voice bank')
    reuse.add_argument('--resume-from', type=Path, help='Regenerate only unavailable clips in a verified local bank')
    parser.add_argument('--alternate-chinese', type=Path, help='Include this verified C Bright bank alongside default English')
    parser.add_argument('--daily-moods', action='store_true', help='Include expressive daily mood faces and cues')
    parser.add_argument('--demo-firm-audio', type=Path, help='Local approved English Go to work WAV for the opt-in demo')
    args = parser.parse_args(argv)
    if args.alternate_chinese and args.language != 'en-GB':
        parser.error('Bilingual builds start in en-GB')
    if args.demo_firm_audio and not args.daily_moods:
        parser.error('--demo-firm-audio requires --daily-moods')
    profile_id, tts_locale = (('cosyvoice-native', 'en-US') if args.language == 'en-GB' else ('c-bright', 'zh-CN'))
    profile = None
    if args.reuse_from is None:
        profile = dynamic_voice_profile(tts_locale, profile=profile_id)
        if args.language == 'en-GB' and profile.get('british_accent_verified') is not True:
            raise ValueError('The existing British voice profile could not be verified')
    args.output.mkdir(parents=True)
    (args.output / '.gitignore').write_text('*\n', encoding='utf-8')
    sketch, original = prepare_sources(args.source_zip, args.output)
    preview = args.output / 'flash_audio'
    preview.mkdir()
    phrases = phrases_from_source(original['LoopyTypes.h'], args.language)
    if args.reuse_from or args.resume_from:
        assets, checks = read_ready_pack(args.reuse_from or args.resume_from, args.language,
                                         allow_incomplete=args.resume_from is not None)
        if args.resume_from:
            unsettled = {row['name']: phrases[row['name']] for row in checks if row['failure'] is not None}
            retries, repaired = synthesize_bank(unsettled, tts_locale, profile, preview)
            assets.update(retries)
            by_name = {row['name']: row for row in repaired}
            checks = [by_name.get(row['name'], row) for row in checks]
    else:
        assets, checks = synthesize_bank(phrases, tts_locale, profile, preview)
    alternate, chinese_checks = read_ready_pack(args.alternate_chinese, 'zh-CN') if args.alternate_chinese else (None, [])
    write_pack(sketch, assets, profile_id, args.language, alternate)
    update_capability(sketch, original['RobotApp.h'], bilingual=alternate is not None)
    update_recording_metadata(sketch, original['AudioIO.h'])
    update_control_page(sketch, original['ControlPage.h'])
    feedback_sources = update_conversation_feedback(sketch)
    if args.daily_moods:
        feedback_sources |= update_daily_moods(sketch)
        feedback_sources |= update_wave_expression(sketch)
    demo_firm_hash = None
    if args.demo_firm_audio:
        demo_sources, demo_firm_hash = update_focus_demo(sketch, args.demo_firm_audio)
        feedback_sources |= demo_sources
    updated_sources = {'RobotApp.h', 'VoiceAssets.h', 'ControlPage.h', 'AudioIO.h'} | feedback_sources
    unchanged = [name for name, data in original.items()
                 if name not in updated_sources and (sketch / name).read_bytes() == data]
    if len(unchanged) != len(original) - len(updated_sources):
        raise RuntimeError('A non-audio calibrated source file changed')
    receipt = {'fqbn': FQBN, 'voice_pack': profile_id, 'voice_language': args.language,
               'flash_rate_hz': FLASH_RATE, 'encoding': 'mu-law',
               'total_flash_audio_bytes': sum(map(len, assets.values())) + sum(map(len, (alternate or {}).values())),
               'unchanged_sketch_files': len(unchanged), 'assets': checks,
               'alternate_chinese_assets': chinese_checks,
               'demo_firm_audio_sha256': demo_firm_hash,
               'complete': all(row['failure'] is None for row in checks), 'uploaded': False}
    (args.output / 'voice_build_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if not receipt['complete']:
        print('The staged pack uses silence for unavailable phrases. Review the receipt before flashing.', flush=True)
    print(f'Flash pack staged in {sketch}', flush=True)


def synthesize_bank(phrases, tts_locale, profile, preview):
    assets, checks = {}, []
    worker = None
    try:
        for name, text in phrases.items():
            failure = None
            if worker is None:
                worker = JsonLineSpeechWorker(tts_locale, profile)
            try:
                raw = worker.synthesize(text, tts_locale, max_duration_seconds=8.0, timeout_seconds=180.0)
                encoded = flash_audio(raw)
            except Exception as error:
                failure = type(error).__name__
                encoded = b'\xff' * 1000
                worker.close()
                worker = None
            assets[name] = encoded
            with wave.open(str(preview / f'{name}.wav'), 'wb') as audio:
                audio.setparams((1, 2, FLASH_RATE, len(encoded), 'NONE', 'not compressed'))
                audio.writeframes(audioop.ulaw2lin(encoded, 2))
            checks.append({'name': name, 'text': text, 'seconds': len(encoded) / FLASH_RATE,
                           'status': 'synthesised' if failure is None else 'silence', 'failure': failure,
                           'mu_law_sha256': sha256(encoded).hexdigest()})
            print(f"{name}: {checks[-1]['status']} ({checks[-1]['seconds']:.2f}s)", flush=True)
    finally:
        if worker is not None:
            worker.close()
    return assets, checks


if __name__ == '__main__':
    main()
