#pragma once
#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <Preferences.h>
#include <esp_timer.h>
#include <esp_heap_caps.h>
#include <time.h>
#include <sys/time.h>
#include <stdlib.h>
#include <math.h>
#include "WiFiSettings.h"
#include "EyeService.h"
#include "LoopyState.h"
#include "SpeechGate.h"
#include "AudioIO.h"
#include "MicTestSession.h"
#include "RobotHardware.h"
#include "ReminderPlanner.h"
#include "EventJournal.h"
#include "ControlPage.h"

namespace LoopyRobot {
using LoopyBridge::jsonQuote;using LoopyBridge::jb;
WebServer server(80);
Preferences prefs;
Loopy::StateMachine state;
Loopy::ReminderPlanner reminders;
LoopyBridge::Journal journal;
bool prefsReady=false,storageOK=true,networkConfigured=false,webReady=false;
bool audioEnabled=RobotConfig::ENABLE_SPEAKER_TONES;
uint32_t lastWiFiRetry=0,alarmStarted=0,lastAlarmVoice=0;
constexpr uint32_t ALARM_MAX_MS=60000,ALARM_VOICE_GAP_MS=12000;
Loopy::Reminder activeReminder;
Loopy::Phrase pendingAlarmPhrase=Loopy::Phrase::None;
char lastTask[384]={};
Loopy::Face lastFace=Loopy::Face::Daily;
bool faceSent=false,demo=false;
Loopy::Presence demoPresence=Loopy::Presence::Present;
Loopy::Evidence demoEvidence=Loopy::Evidence::Unknown;
uint32_t demoAt=0,demoBeat=0;
constexpr uint32_t DEMO_MAX_MS=20u*60u*1000u;
Loopy::SpeechContext speechQueue[8],currentSpeechContext;uint8_t speechHead=0,speechCount=0;
bool speechOutstanding=false,currentReply=false;
uint32_t submittedAt=0,currentSpeechSeq=0,acceptedSpeechEpoch=0;
uint32_t lastHandledRecording=0;
bool bridgeSeen=false,pcASR=false,pcWake=false,pcChat=false,hostMotionAllowed=false,boardWake=false,hostVoicePending=false;uint32_t bridgeAt=0;
inline bool autoMotionAllowed(uint32_t now){return hostMotionAllowed&&bridgeSeen&&uint32_t(now-bridgeAt)<15000;}
bool hostReturnAllowed=false;
inline Loopy::ArmIntent armIntent(const Loopy::Snapshot &s,uint32_t now){
 const bool canWave=autoMotionAllowed(now);
 const bool canReturn=hostReturnAllowed&&bridgeSeen&&uint32_t(now-bridgeAt)<15000;
 return Loopy::focusArmIntent(s,canWave,canReturn);
}
inline bool boardWakeEnabled(uint32_t now){return boardWake&&pcASR&&bridgeSeen&&uint32_t(now-bridgeAt)<15000;}
String serialLine;
Loopy::MicTestSession micTest;
uint32_t touchDownSeen=0,touchSingleCount=0,touchDoubleCount=0,lastTouchAt=0;
uint8_t lastTouchSide=0;
const char* lastTouchGesture="none";
enum class WaveOrigin:uint8_t {None,Manual,Focus};
WaveOrigin waveOrigin=WaveOrigin::None;
bool reactionTestActive=false;
uint32_t reactionTestAt=0;
const char* reactionTestPhase="idle";
inline void pollHardware();
// Main-loop request guard covers the interval before the audio task sees a
// start/cancel request. A request serial is never mistaken for completion.
bool noiseRequestPending=false,noiseRequestCancel=false,noiseRequestFailed=false;
uint32_t noiseRequestSerial=0,noiseRequestAt=0;
const char* noiseFailureMessage="";
constexpr uint32_t NOISE_REQUEST_TIMEOUT_MS=2000;
inline bool noiseCalibrationBusy();
inline void cancelNoiseCalibration(const char* reason="manual");
inline void noiseCalibrationTick();

inline uint64_t uptimeMs(){return uint64_t(esp_timer_get_time())/1000u;}
inline int64_t utcNow(){return int64_t(time(nullptr));}
inline const char* presenceName(Loopy::Presence p){return p==Loopy::Presence::Present?"present":p==Loopy::Presence::Absent?"absent":"unknown";}
inline void log(const char*kind,const char*text="",const char*context=""){
 const auto s=state.snapshot(millis());journal.add(kind,text,context,s.taskVersion,demo,millis());
 Serial0.printf("[%s] %s\n",kind,text);
}
struct Saved {uint32_t magic=0x4c4f4f50u,version=1;Loopy::Reminder jobs[8];char task[384]={};uint32_t crc=0;};
inline uint32_t checksum(const void*p,size_t n){const auto*b=static_cast<const uint8_t*>(p);uint32_t h=2166136261u;for(size_t i=0;i<n;++i)h=(h^b[i])*16777619u;return h;}
inline void save(){
 if(!prefsReady){storageOK=false;return;}Saved x;memcpy(x.jobs,reminders.entries(),sizeof(x.jobs));Loopy::copyUtf8(x.task,sizeof(x.task),lastTask);
 x.crc=checksum(&x,offsetof(Saved,crc));storageOK=prefs.putBytes("saved",&x,sizeof(x))==sizeof(x);
 if(!storageOK)log("storage_error","NVS save failed; current RAM state still works");
}
inline void restore(){
 prefsReady=prefs.begin("loopy-v12",false);storageOK=prefsReady;if(!prefsReady)return;
 if(prefs.getBytesLength("saved")!=sizeof(Saved))return;Saved x;
 if(prefs.getBytes("saved",&x,sizeof(x))!=sizeof(x)||x.magic!=0x4c4f4f50u||x.version!=1||x.crc!=checksum(&x,offsetof(Saved,crc))){storageOK=false;return;}
 x.task[sizeof(x.task)-1]=0;Loopy::copyUtf8(lastTask,sizeof(lastTask),x.task);state.restoreTask(lastTask);reminders.restore(x.jobs,8);
}
struct SavedHardware {
 uint32_t magic=0x4c485732u,version=1;
 uint16_t speaker=300,microphone=800,vad=180,minUs=1000,maxUs=2000;
 bool reverse=false,calibrated=false;
 uint32_t crc=0;
};
SavedHardware currentHardware{};
inline void saveHardware(){
 if(!prefsReady){storageOK=false;return;}
 SavedHardware x=currentHardware;const auto arm=LoopyHardware::armStatus();
 x.minUs=arm.config.minUs;x.maxUs=arm.config.maxUs;x.reverse=arm.config.reverse;x.calibrated=arm.config.calibrated;
 x.crc=checksum(&x,offsetof(SavedHardware,crc));storageOK=prefs.putBytes("hardware-v122",&x,sizeof(x))==sizeof(x);
 if(!storageOK)log("storage_error","hardware settings could not be saved");
}
inline void restoreHardware(){
 if(!prefsReady||prefs.getBytesLength("hardware-v122")!=sizeof(SavedHardware))return;
 SavedHardware x{};
 if(prefs.getBytes("hardware-v122",&x,sizeof(x))!=sizeof(x)||x.magic!=0x4c485732u||x.version!=1||x.crc!=checksum(&x,offsetof(SavedHardware,crc))){storageOK=false;return;}
 LoopyArm::Config cfg;cfg.minUs=x.minUs;cfg.maxUs=x.maxUs;cfg.reverse=x.reverse;cfg.calibrated=x.calibrated;
 if(x.speaker>500||x.microphone<100||x.microphone>3200||x.vad<30||x.vad>5000||!LoopyArm::Motion::validConfig(cfg)){storageOK=false;return;}
 LoopyAudio::setSpeakerGainPercent(x.speaker);LoopyAudio::setMicGainPercent(x.microphone);LoopyAudio::setVadThreshold(x.vad);
 currentHardware=x;
 LoopyHardware::configureArm(cfg);
}
// Independent blob: upgrading audio processing does not overwrite v12.2
// speaker gain, microphone gain, threshold or servo calibration settings.
struct SavedProcessing {
 uint32_t magic=0x4c445333u,version=1;
 uint8_t mode=uint8_t(LoopyAudio::DenoiseMode::Denoise),speechVad=1,vadMode=2,reserved=0;
 uint32_t crc=0;
};
SavedProcessing currentProcessing{};
inline bool saveProcessing(){
 if(!prefsReady){storageOK=false;return false;}
 SavedProcessing x=currentProcessing;x.crc=checksum(&x,offsetof(SavedProcessing,crc));
 const bool saved=prefs.putBytes("processing-v123",&x,sizeof(x))==sizeof(x);storageOK=saved;
 if(!saved)log("storage_error","audio processing settings could not be saved");return saved;
}
inline void restoreProcessing(){
 SavedProcessing x{};
 if(prefsReady&&prefs.getBytesLength("processing-v123")==sizeof(x)){
  if(prefs.getBytes("processing-v123",&x,sizeof(x))!=sizeof(x)||x.magic!=0x4c445333u||x.version!=1||
     x.crc!=checksum(&x,offsetof(SavedProcessing,crc))||x.mode>2||x.speechVad>1||x.vadMode>3){
   storageOK=false;x=SavedProcessing{};log("storage_error","invalid processing blob; using default mild denoise and VAD");
  }
 }
 currentProcessing=x;
 if(!LoopyAudio::setProcessing(static_cast<LoopyAudio::DenoiseMode>(x.mode),x.speechVad!=0,x.vadMode))log("audio_processing_restore_failed");
}
inline void sendJSON(int code,const String& body){server.sendHeader("Cache-Control","no-store");server.send(code,"application/json; charset=utf-8",body);}
inline void error(int code,const char*why){sendJSON(code,String("{\"ok\":false,\"error\":")+jsonQuote(why)+"}");}
inline bool tokenOK(){
 const char*t=RobotConfig::CONTROL_TOKEN;return t[0]&&strncmp(t,"REPLACE_WITH",12)!=0&&server.header("X-FocusBuddy-Token")==t;
}
inline bool auth(){if(tokenOK())return true;error(401,"control_token_missing_or_invalid");return false;}
inline bool number(const String&s,uint64_t&out){
 if(!s.length()||s.length()>19)return false;uint64_t n=0;
 for(size_t i=0;i<s.length();++i){if(s[i]<'0'||s[i]>'9')return false;const uint8_t v=s[i]-'0';if(n>(UINT64_MAX-v)/10)return false;n=n*10+v;}
 out=n;return true;
}
inline bool boundedArg(const char*name,size_t maxBytes,bool required=false){const String s=server.arg(name);return s.length()<=maxBytes&&(!required||s.length());}
struct RecentRequest{char id[65]={};uint32_t hash=0,at=0;};
RecentRequest recent[12];uint8_t recentAt=0;
inline bool replayCheck(){
 if(!server.hasArg("request_id"))return false;const String id=server.arg("request_id");
 if(!id.length()||id.length()>64){error(400,"bad_request_id");return true;}
 uint32_t h=checksum(server.uri().c_str(),server.uri().length());
 for(int i=0;i<server.args();++i){const String k=server.argName(i),v=server.arg(i);h^=checksum(k.c_str(),k.length());h*=16777619u;h^=checksum(v.c_str(),v.length());h*=16777619u;}
 for(auto&r:recent)if(id==r.id&&uint32_t(millis()-r.at)<60000){if(r.hash!=h)error(409,"request_id_reused_with_different_payload");else sendJSON(200,"{\"ok\":true,\"duplicate\":true}");return true;}
 return false;
}
inline void rememberRequest(){
 if(!server.hasArg("request_id"))return;const String id=server.arg("request_id");if(!id.length()||id.length()>64)return;
 uint32_t h=checksum(server.uri().c_str(),server.uri().length());for(int i=0;i<server.args();++i){const String k=server.argName(i),v=server.arg(i);h^=checksum(k.c_str(),k.length());h*=16777619u;h^=checksum(v.c_str(),v.length());h*=16777619u;}
 auto&r=recent[recentAt++%12];Loopy::copyUtf8(r.id,sizeof(r.id),id.c_str());r.hash=h;r.at=millis();
}
inline void ok(){rememberRequest();sendJSON(200,"{\"ok\":true,\"queued\":true}");}
inline bool queueSpeech(Loopy::Phrase phrase,bool reply,Loopy::SpeechPurpose purpose=Loopy::SpeechPurpose::Fixed,uint32_t countdownId=0){
 if(noiseCalibrationBusy()){log("speech_suppressed","environment-noise calibration");return false;}
 if(!audioEnabled){log("speech_muted",Loopy::phraseText(phrase));return false;}
 if(speechCount>=8){log("speech_dropped","speech queue full");return false;}
 if(purpose==Loopy::SpeechPurpose::Fixed&&(phrase==Loopy::Phrase::AlarmWake||phrase==Loopy::Phrase::AlarmMeeting||phrase==Loopy::Phrase::AlarmGeneric))purpose=Loopy::SpeechPurpose::Alarm;
 auto& request=speechQueue[(speechHead+speechCount)%8];
 request=Loopy::speechContext(state.snapshot(millis()),phrase,reply,purpose);
 request.countdownId=countdownId;++speechCount;return true;
}
inline void cancelPlayback(){
 speechOutstanding=false;currentReply=false;currentSpeechSeq=0;
 acceptedSpeechEpoch=LoopyAudio::stopSpeech();state.onSpeechEnd(millis(),false);
}
inline void stopSpeech(){speechHead=speechCount=0;cancelPlayback();}
inline bool noiseCalibrationBusy(){
 return noiseRequestPending||LoopyAudio::status().calibrationPhase==LoopyAudio::NoiseCalibrationPhase::Running;
}
inline const char* calibrationPhaseName(const LoopyAudio::Status& a){
 if(noiseRequestFailed)return "failed";
 if(noiseRequestPending)return "running";
 return LoopyAudio::noiseCalibrationName(a.calibrationPhase);
}
inline const char* calibrationMessage(const LoopyAudio::Status& a){
 if(noiseRequestFailed)return noiseFailureMessage;
 if(noiseRequestPending)return noiseRequestCancel?"正在停止采集，等待音频任务确认":"正在准备安静采集，等待本机声音和回声结束";
 switch(a.calibrationPhase){
  case LoopyAudio::NoiseCalibrationPhase::Running:return "请保持安静；累计约 3 秒合适片段，说话片段不计入，最多尝试 10 秒";
  case LoopyAudio::NoiseCalibrationPhase::Complete:return "背景噪声参考已更新，可以录同一句话比较处理前后";
  case LoopyAudio::NoiseCalibrationPhase::Cancelled:return "采集已取消";
  case LoopyAudio::NoiseCalibrationPhase::Failed:return "没有取得足够的合适安静片段，或音频检测器尚未就绪；请查看实时状态后重试";
  default:return "尚未开始手动采集";
 }
}
inline void cancelNoiseCalibration(const char* reason){
 if(!noiseCalibrationBusy()||(noiseRequestPending&&noiseRequestCancel))return;
 LoopyAudio::setCaptureEnabled(false);LoopyAudio::setPurr(false);
 noiseRequestSerial=LoopyAudio::cancelNoiseCalibration();noiseRequestAt=millis();
 noiseRequestPending=noiseRequestSerial!=0;noiseRequestCancel=true;
 if(!noiseRequestPending){noiseRequestFailed=true;noiseFailureMessage="取消请求未被音频任务接受";}
 log("noise_calibration_cancel_requested",reason);
}
inline void noiseCalibrationTick(){
 if(!noiseRequestPending)return;
 const auto a=LoopyAudio::status();
 if(a.calibrationSerial==noiseRequestSerial){noiseRequestPending=false;log("noise_calibration_ack",LoopyAudio::noiseCalibrationName(a.calibrationPhase));return;}
 if(uint32_t(millis()-noiseRequestAt)<NOISE_REQUEST_TIMEOUT_MS)return;
 noiseRequestFailed=true;noiseFailureMessage="音频任务未及时确认请求，已请求停止采集；请检查音频状态后重试";
 if(!noiseRequestCancel){
  noiseRequestSerial=LoopyAudio::cancelNoiseCalibration();noiseRequestAt=millis();noiseRequestCancel=true;noiseRequestPending=noiseRequestSerial!=0;
 }else noiseRequestPending=false;
 LoopyAudio::setCaptureEnabled(false);LoopyAudio::setPurr(false);log("noise_calibration_request_timeout");
}
inline void stopAlarm(bool globalStop=false){
 if(state.snapshot(millis()).alarmActive)LoopyHardware::touch.dismissAlarm(millis());
 cancelNoiseCalibration("global stop");
 if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";}
 if(micTest.active())micTest.cancel(millis());
 state.stopAlarm(millis());stopSpeech();LoopyAudio::setAlarm(false);
 // Audio dismissal must not interrupt a return already in progress.
 if(globalStop){LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;}
 activeReminder=Loopy::Reminder{};alarmStarted=0;pendingAlarmPhrase=Loopy::Phrase::None;
 log("alarm_stopped");
}
inline void tap(bool twice){
 cancelNoiseCalibration("touch or wake");
 if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";log("reaction_test_stopped","touch");}
 if(micTest.active())micTest.leave(millis());
 stopSpeech();
 if(LoopyHardware::waving){LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;log("arm_stopped_by_touch");}
 if(state.snapshot(millis()).alarmActive){stopAlarm();return;}
 // An explicit touch ends the held "nobody here" simulation, otherwise its
 // next two-second heartbeat would put the robot back to sleep mid-input.
 if(demo&&demoPresence==Loopy::Presence::Absent){
  demoPresence=Loopy::Presence::Present;demoEvidence=Loopy::Evidence::Unknown;demoBeat=millis();
  log("demo_presence_changed","present after explicit touch");
 }
 if(twice){state.onTap(millis());log("double_tap");}
 else{state.onTap(millis());log("tap");}
}
inline bool startMicTest(bool automatic=true){
 const auto a=LoopyAudio::status();if(noiseCalibrationBusy()||!a.micReady||!a.captureAvailable)return false;
 stopAlarm(true);state.cancelInput(millis());LoopyAudio::setCaptureEnabled(false);LoopyAudio::setPurr(false);
 micTest.start(millis(),a.recordingSeq,automatic);
 if(audioEnabled)LoopyAudio::playCue(Loopy::Cue::Listen);
 log("mic_test_started","wait for the ready indicator, then speak");return true;
}
inline bool replayMic(uint32_t seq,bool raw=false){
 const auto a=LoopyAudio::status();const auto r=LoopyAudio::recordingInfo();
 if(noiseCalibrationBusy()||!audioEnabled||!a.ampReady||a.recording||a.speaking||!r.ready||seq!=r.seq||(raw&&!r.rawAvailable))return false;
 if(micTest.phase==Loopy::MicTestPhase::Preparing||micTest.captureRequested()||micTest.phase==Loopy::MicTestPhase::Replaying)return false;
 stopSpeech();LoopyAudio::setCaptureEnabled(false);LoopyAudio::setPurr(false);
 if(!LoopyAudio::playRecording(seq,raw))return false;
 micTest.replay(seq,millis());log("mic_test_replay",String(seq).c_str());return true;
}
inline void micTestTick(){
 if(!micTest.active())return;const auto before=micTest.phase;micTest.tick(millis());
 if(before!=micTest.phase){log("mic_test_stage",Loopy::micTestPhaseName(micTest.phase));
  if(micTest.terminal())LoopyAudio::setCaptureEnabled(false);
 }
 if(micTest.autoReplayDue(millis())){
  if(!replayMic(micTest.recordingSeq))micTest.fail("cannot_replay_check_speaker_or_recording",millis());
 }
}
inline void disableDemo(){if(demo){
 state.onEvidence(Loopy::Evidence::Unknown,"",millis());
 state.onPresence(Loopy::Presence::Unknown,millis());
 log("demo_ended");demo=false;demoEvidence=Loopy::Evidence::Unknown;
}}
inline void processActions(){
 Loopy::Action a;unsigned count=0;
 while(count++<32&&state.popAction(a)){
  if((noiseCalibrationBusy()||micTest.active()||reactionTestActive)&&(a.type==Loopy::ActionType::Speak||a.type==Loopy::ActionType::Sound||a.type==Loopy::ActionType::Wave||a.type==Loopy::ActionType::StopAudio))continue;
  switch(a.type){
   case Loopy::ActionType::Speak:queueSpeech(a.phrase,a.replyAfter);break;
   case Loopy::ActionType::Sound:if(!audioEnabled)break;if(a.cue==Loopy::Cue::Hmm&&state.snapshot(millis()).runMode==Loopy::RunMode::Focus)break;if(a.cue>=Loopy::Cue::MoodSleepy){
    const auto audio=LoopyAudio::status();
    if(audio.recording||audio.speaking||speechOutstanding||state.snapshot(millis()).alarmActive)break;
   }
   if(a.cue==Loopy::Cue::Alarm)LoopyAudio::setAlarm(true);else LoopyAudio::playCue(a.cue);break;
   case Loopy::ActionType::Wave:{
    if(a.value!=1){log("stale_gesture_dropped");break;}
    if(!autoMotionAllowed(millis())){log("auto_motion_guarded");break;}
    const auto current=state.snapshot(millis());
    const bool valid=armIntent(current,millis())==Loopy::ArmIntent::Wave&&a.waveEpisode==current.episodeId;
    if(valid){
     if(LoopyHardware::waving&&waveOrigin==WaveOrigin::Focus){
      // Rapid relapse during a return stroke. Let the current group reach home first.
      state.deferFocusWave();break;
     }
     if(LoopyHardware::startWave(millis())){
      waveOrigin=WaveOrigin::Focus;
      log("reminder_gesture","configured non-contact waves");
     }else log("arm_not_started",LoopyHardware::armStatus().lastError);
    }
    else log("stale_gesture_dropped");break;
   }
   case Loopy::ActionType::StopAudio:stopSpeech();break;
   case Loopy::ActionType::TaskChanged:{const auto s=state.snapshot(millis());if(s.task[0])Loopy::copyUtf8(lastTask,sizeof(lastTask),s.task);save();log("task_changed",s.task);break;}
   case Loopy::ActionType::ModeChanged:log("mode_changed",String(a.value).c_str());break;
   case Loopy::ActionType::InputOpened:log("input_opened","reply window: 10 seconds to start speaking");break;
   case Loopy::ActionType::InputClosed:log("input_window_closed");break;
   case Loopy::ActionType::InputTimeout:{
    log("input_timeout","wake word or double touch required");
    const auto a=LoopyAudio::status();
    if(audioEnabled&&!a.recording&&!a.speechDetected&&!a.speaking&&!speechOutstanding)
     LoopyAudio::playCue(Loopy::Cue::ReplyTimeout);
    break;}
  }
 }
}
inline void processAudio(){
 if(speechOutstanding&&!Loopy::speechStillRelevant(currentSpeechContext,state.snapshot(millis()),currentSpeechSeq!=0)){cancelPlayback();log("stale_speech_cancelled");}
 LoopyAudio::Event e;unsigned n=0;
 while(n++<32&&LoopyAudio::popEvent(e)){
  if(noiseCalibrationBusy()&&(e.type==LoopyAudio::EventType::VoiceStart||e.type==LoopyAudio::EventType::VoiceEnd||e.type==LoopyAudio::EventType::UtteranceReady))continue;
  if(e.recordingSeq){
   // Replays have an independent identity and never open a conversation window.
   if(e.epoch!=acceptedSpeechEpoch)continue;
   if(e.type==LoopyAudio::EventType::SpeechStarted)log("mic_test_playing",String(e.recordingSeq).c_str());
   if(e.type==LoopyAudio::EventType::SpeechFinished&&micTest.replayFinished(e.recordingSeq,e.success,e.cancelled,millis()))log("mic_test_stage",Loopy::micTestPhaseName(micTest.phase));
   continue;
  }
  if(micTest.active()&&(e.type==LoopyAudio::EventType::VoiceStart||e.type==LoopyAudio::EventType::VoiceEnd||e.type==LoopyAudio::EventType::UtteranceReady)){
   if(e.type==LoopyAudio::EventType::VoiceStart&&micTest.voiceStarted(e.seq,millis()))log("mic_test_recording",String(e.seq).c_str());
   if(e.type==LoopyAudio::EventType::VoiceEnd&&e.cancelled&&micTest.phase==Loopy::MicTestPhase::Recording&&e.seq==micTest.recordingSeq)micTest.fail("recording_cancelled",millis());
   if(e.type==LoopyAudio::EventType::UtteranceReady&&micTest.clipReady(e.seq,e.truncated,millis())){
    LoopyAudio::setCaptureEnabled(false);log("mic_test_ready",String(e.seq).c_str());
   }
   continue;
  }
  switch(e.type){
   case LoopyAudio::EventType::VoiceStart:
    if(e.wakeCandidate)break;
    if(state.onVoiceStart(millis()))log("voice_started",String(e.seq).c_str());else{LoopyAudio::setCaptureEnabled(false);log("voice_ignored","outside input gate");}break;
   case LoopyAudio::EventType::VoiceEnd:if(e.wakeCandidate)break;state.onVoiceEnd(millis());if(e.cancelled)log("recording_cancelled");break;
   case LoopyAudio::EventType::UtteranceReady:
    if(e.wakeCandidate){log("wake_candidate_ready",String(e.seq).c_str());break;}
    lastHandledRecording=e.seq;log(e.truncated?"utterance_ready_truncated":"utterance_ready",String(e.seq).c_str());break;
   case LoopyAudio::EventType::SpeechStarted:
    if(e.epoch!=acceptedSpeechEpoch)break;
    currentSpeechSeq=e.seq;state.onSpeechStart(millis(),currentReply);log("robot_speech_started",Loopy::phraseText(e.phrase));break;
   case LoopyAudio::EventType::SpeechFinished:
    if(e.epoch!=acceptedSpeechEpoch)break;
    if(e.seq==currentSpeechSeq){state.onSpeechEnd(millis(),currentReply&&e.success&&!e.cancelled);currentSpeechSeq=0;speechOutstanding=false;currentReply=false;}
    log(e.cancelled?"robot_speech_cancelled":"robot_speech_finished");break;
   case LoopyAudio::EventType::Fault:
    if(micTest.active()&&!micTest.terminal())micTest.fail("audio_device_error",millis());
    if(!LoopyAudio::status().speaking){speechOutstanding=false;currentSpeechSeq=0;state.onSpeechEnd(millis(),false);}
    log("audio_error",String(e.error).c_str());break;
  }
 }
 const auto a=LoopyAudio::status();
 if(speechOutstanding&&!a.speaking&&!a.queuedSpeech&&uint32_t(millis()-submittedAt)>3000){speechOutstanding=false;currentSpeechSeq=0;state.onSpeechEnd(millis(),false);log("speech_start_timeout");}
 if(!noiseCalibrationBusy()&&!micTest.active()&&!speechOutstanding&&!a.speaking&&!a.queuedSpeech&&speechCount){
  const auto r=speechQueue[speechHead];speechHead=(speechHead+1)%8;--speechCount;
  if(!Loopy::speechStillRelevant(r,state.snapshot(millis()))){log("stale_speech_dropped");return;}
  if(LoopyAudio::playPhrase(r.phrase)){currentSpeechContext=r;currentReply=r.reply;speechOutstanding=true;submittedAt=millis();}
  else log("speech_failed",Loopy::phraseText(r.phrase));
 }
}
inline void updateOutputs(){
 const auto s=state.snapshot(millis());
 uint32_t total=0;
 const uint32_t remaining=s.alarmActive?0:reminders.countdown(uptimeMs(),total);
 FocusBuddyEyes::queueCountdown(remaining,total);
 Loopy::Face wanted=s.face;
 if(micTest.active())wanted=micTest.captureRequested()?Loopy::Face::Listening:
  micTest.phase==Loopy::MicTestPhase::Complete?Loopy::Face::Happy:Loopy::Face::Daily;
 if(reactionTestActive)wanted=Loopy::Face::Angry;
 const bool playfulWave=waveOrigin==WaveOrigin::Manual&&!reactionTestActive;
 wanted=Loopy::waveDisplayFace(wanted,LoopyHardware::waving,playfulWave);
 static Loopy::RunMode displayMode=Loopy::RunMode::Daily;
 static bool displaySpeaking=false;
 if(!faceSent||lastFace!=wanted||displayMode!=s.runMode||displaySpeaking!=s.speaking){
  if(FocusBuddyEyes::queueFace(wanted,s.runMode,s.speaking)){
   lastFace=wanted;displayMode=s.runMode;displaySpeaking=s.speaking;faceSent=true;
  }
 }
 const uint32_t now=millis();const auto a=LoopyAudio::status();
 const bool awaitingLocalTranscript=bridgeSeen&&pcASR&&uint32_t(now-bridgeAt)<15000&&LoopyAudio::recordingInfo().ready;
 const bool wakeMonitor=!s.replyPreparing&&boardWakeEnabled(now)&&a.speechVad&&a.vadReady&&!s.listening&&!micTest.active()&&!speechOutstanding&&!a.speaking&&!s.alarmActive;
 const bool purrSlot=wakeMonitor&&s.face==Loopy::Face::Asleep&&now%15000u<800u&&!a.recording&&!a.speechDetected;
 const bool wakeCandidate=wakeMonitor&&!purrSlot;
 const bool capture=!noiseCalibrationBusy()&&!reactionTestActive&&!s.alarmActive&&(micTest.active()?micTest.captureRequested():(s.listening||wakeCandidate)&&!awaitingLocalTranscript);
 LoopyAudio::setCaptureEnabled(capture,wakeCandidate);
 LoopyAudio::setPurr(audioEnabled&&!noiseCalibrationBusy()&&!micTest.active()&&!reactionTestActive&&s.face==Loopy::Face::Asleep&&!capture&&!s.alarmActive);
 LoopyAudio::setAlarm(audioEnabled&&!noiseCalibrationBusy()&&s.alarmActive);
}
inline bool announcingCountdown(uint32_t id){
 if(speechOutstanding&&currentSpeechContext.countdownId==id)return true;
 for(unsigned j=0;j<speechCount;++j)if(speechQueue[(speechHead+j)%8].countdownId==id)return true;
 return false;
}
inline void updateReminders(){
 // processAudio runs first. Start on the first tick after this timer's own
 // acknowledgement ends. A muted, cancelled or failed clip cannot stall it.
 for(unsigned i=0;i<Loopy::ReminderPlanner::Capacity;++i){
  const auto&r=reminders.entries()[i];
  if(r.status==Loopy::ReminderStatus::Announcing&&!announcingCountdown(r.id)&&
     reminders.startAfterSpeech(r.id,uptimeMs(),utcNow())){
   log("countdown_started",String(r.id).c_str());save();
  }
 }
 if(reminders.tick(uptimeMs(),utcNow()))save();
 const uint32_t now=millis();auto s=state.snapshot(now);
 if(!s.alarmActive){
  Loopy::Reminder r;if(reminders.popDue(r)){
   const bool interruptedCalibration=noiseCalibrationBusy();
   if(interruptedCalibration)cancelNoiseCalibration("alarm due");
   if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;stopSpeech();log("reaction_test_interrupted_by_alarm");}
   if(micTest.active()){micTest.leave(now);stopSpeech();LoopyAudio::setCaptureEnabled(false);log("mic_test_interrupted_by_alarm");}
   activeReminder=r;alarmStarted=now;lastAlarmVoice=interruptedCalibration?now-ALARM_VOICE_GAP_MS:now;state.startAlarm(now);processActions();
   const Loopy::Phrase p=r.kind==Loopy::ReminderKind::Wake?Loopy::Phrase::AlarmWake:
    (r.kind==Loopy::ReminderKind::Meeting&&Loopy::validEpoch(utcNow())&&r.targetUtc-utcNow()>=570&&r.targetUtc-utcNow()<=630?Loopy::Phrase::AlarmMeeting:Loopy::Phrase::AlarmGeneric);
   if(interruptedCalibration)pendingAlarmPhrase=p;else state.requestSpeech(p,now,false);save();log("reminder_due",r.label);
  }
 }else{
  if(uint32_t(now-alarmStarted)>=ALARM_MAX_MS){stopAlarm();return;}
  if(noiseCalibrationBusy())return; // Do not learn the alarm itself as room noise.
  if(pendingAlarmPhrase!=Loopy::Phrase::None&&!s.speaking&&!speechCount&&!speechOutstanding){
   state.requestSpeech(pendingAlarmPhrase,now,false);pendingAlarmPhrase=Loopy::Phrase::None;lastAlarmVoice=now;
  }
  if(uint32_t(now-lastAlarmVoice)>=ALARM_VOICE_GAP_MS&&!s.speaking&&!speechCount&&!speechOutstanding){
   lastAlarmVoice=now;state.requestSpeech(activeReminder.kind==Loopy::ReminderKind::Wake?Loopy::Phrase::AlarmWake:Loopy::Phrase::AlarmGeneric,now,false);
  }
 }
}
inline void updateDemo(){
 if(!demo)return;const uint32_t now=millis();if(uint32_t(now-demoAt)>=DEMO_MAX_MS){disableDemo();state.onPresence(Loopy::Presence::Unknown,now);return;}
 if(uint32_t(now-demoBeat)>=2000){demoBeat=now;state.onPresence(demoPresence,now);
  if(demoPresence==Loopy::Presence::Present&&demoEvidence!=Loopy::Evidence::Unknown)state.onEvidence(demoEvidence,"demo_scene",now);
 }
}
inline String stateJSON(){
 const uint32_t now=millis();const auto s=state.snapshot(now);const auto a=LoopyAudio::status();const auto eyes=FocusBuddyEyes::eyeStatus();const auto rec=LoopyAudio::recordingInfo();const bool pcFresh=bridgeSeen&&uint32_t(now-bridgeAt)<15000;
 const auto arm=LoopyHardware::armStatus();
 String out;out.reserve(4400);
 out=String("{\"firmware\":\"Loopy v12.3\",\"voice_pack\":")+jsonQuote(LoopyVoices::voicePack())+",\"voice_language\":"+jsonQuote(LoopyVoices::voiceLanguage())+",\"voice_languages\":[\"en-GB\",\"zh-CN\"],"+"\"quiet_focus_pending\":true,\"voice_wake_only\":true,\"voice_feedback_v1\":true,\"mood_feedback_v1\":true,\"board_wake_capture\":true,\"auto_motion_guarded\":true,\"auto_motion_enabled\":"+jb(autoMotionAllowed(millis()))+",\"stream_id\":"+String(journal.streamId())+",\"event_seq\":"+String(journal.latest())+
  ",\"run_mode\":"+jsonQuote(s.runMode==Loopy::RunMode::Focus?"focus":"daily")+",\"voice_mode\":"+jsonQuote(s.voiceMode==Loopy::VoiceMode::Chat?"chat":"wake")+
  ",\"presence\":"+jsonQuote(presenceName(s.presence))+",\"presence_fresh\":"+jb(s.presenceFresh)+",\"face\":"+jsonQuote(Loopy::faceName(s.face))+
  ",\"evidence\":"+jsonQuote(Loopy::evidenceName(s.evidence))+",\"evidence_fresh\":"+jb(s.evidenceFresh)+",\"task\":"+jsonQuote(s.task)+",\"last_task\":"+jsonQuote(lastTask)+
  ",\"context\":"+jsonQuote(s.context)+",\"task_revision\":"+String(s.taskVersion)+",\"awaiting_task\":"+jb(s.awaitingTask)+",\"warning_level\":"+String(s.warningLevel)+",\"focus_demo_supported\":true,\"focus_demo\":"+jb(s.focusDemo)+
  ",\"input_open\":"+jb(!noiseCalibrationBusy()&&!s.alarmActive&&!reactionTestActive&&(micTest.active()?micTest.captureRequested():s.listening))+",\"chat_allowed\":"+jb(!noiseCalibrationBusy()&&!s.alarmActive&&!micTest.active()&&!reactionTestActive&&s.chatAllowed)+",\"voice_pending\":"+jb(pcFresh&&hostVoicePending)+",\"processing\":"+jb(s.processing)+",\"mood\":"+jsonQuote(Loopy::moodName(s.mood))+",\"reply_preparing\":"+jb(s.replyPreparing)+",\"reply_remaining_ms\":"+String(s.inputRemainingMs)+",\"speaking\":"+jb(a.speaking)+
  ",\"alarm_active\":"+jb(s.alarmActive)+",\"alarm_label\":"+jsonQuote(activeReminder.label)+",\"demo\":"+jb(demo)+",\"demo_presence\":"+jsonQuote(presenceName(demoPresence))+
  ",\"demo_evidence\":"+jsonQuote(Loopy::evidenceName(demoEvidence))+",\"clock_ready\":"+jb(Loopy::validEpoch(utcNow()))+",\"utc\":"+String((long long)utcNow())+
  ",\"storage_ok\":"+jb(storageOK)+",\"servo_ready\":"+jb(LoopyHardware::servoReady)+",\"servo_waving\":"+jb(LoopyHardware::waving)+
  ",\"focus_return_home_v1\":true,\"mode_visuals_v2\":true,\"alarm_touch_stops_only\":true,\"eyes_ready\":"+jb(eyes.displayReady)+",\"display_face\":"+jsonQuote(Loopy::faceName(static_cast<Loopy::Face>(eyes.face)))+",\"look_around_override\":"+jb(eyes.lookAroundOverride)+",\"frames_drawn\":"+String(eyes.framesDrawn)+",\"frame_last_ms\":"+String(eyes.lastUpdateUs/1000.0f,2)+
  ",\"pc_connected\":"+String(jb(pcFresh))+",\"wake_word_ready\":"+jb((pcFresh&&pcWake)||(boardWakeEnabled(now)&&a.micReady&&a.speechVad&&a.vadReady))+",\"asr_ready\":"+jb(pcFresh&&pcASR)+",\"chat_api_ready\":"+jb(pcFresh&&pcChat)+",\"capability_source\":\"pc_reported\",\"half_duplex\":true,\"audio\":{\"enabled\":"+String(jb(audioEnabled))+",\"mic_ready\":"+jb(a.micReady)+",\"speaker_ready\":"+jb(a.ampReady)+
  ",\"capture_available\":"+jb(a.captureAvailable)+",\"recording\":"+jb(a.recording)+",\"rms\":"+String(a.micRms)+",\"peak\":"+String(a.micPeak)+",\"vad_threshold\":"+String(a.vadThreshold)+
  ",\"vad_floor\":"+String(a.vadFloor)+",\"speaker_gain\":"+String(a.speakerGainPercent)+",\"mic_gain\":"+String(a.micGainPercent)+",\"recording_gain\":"+String(a.recordingGainPercent)+
  ",\"post_gain_rms\":"+String(a.micPostGainRms)+",\"post_gain_peak\":"+String(a.micPostGainPeak)+",\"echo_suppressed\":"+jb(a.echoSuppressed)+",\"capture_ready\":"+jb(a.captureReady)+
  ",\"mic_limited_samples\":"+String(a.micLimitedSamples)+",\"speaker_limited_samples\":"+String(a.speakerLimitedSamples)+
  ",\"purr\":"+jb(a.purrActive)+",\"errors\":"+String(a.ioErrors)+",\"overwritten_recordings\":"+String(a.overwrittenRecordings)+",\"dropped_events\":"+String(a.droppedEvents)+
  ",\"noise_mode\":"+jsonQuote(LoopyAudio::noiseModeName(a.noiseMode))+",\"speech_vad\":"+jb(a.speechVad)+",\"vad_mode\":"+String(a.vadMode)+
  ",\"speech_detected\":"+jb(a.speechDetected)+",\"vad_ready\":"+jb(a.vadReady)+",\"denoise_ready\":"+jb(a.denoiseReady)+",\"vad_errors\":"+String(a.vadErrors)+
  ",\"noise_frames\":"+String(a.noiseFrames)+",\"clean_rms\":"+String(a.cleanRms)+",\"dsp_last_us\":"+String(a.dspLastUs)+",\"dsp_peak_us\":"+String(a.dspPeakUs)+",\"dsp_overruns\":"+String(a.dspOverruns)+
  "},\"noise_calibration\":{\"active\":"+jb(noiseCalibrationBusy())+",\"progress\":"+String(noiseRequestPending&&!noiseRequestCancel?0:a.calibrationProgress)+
  ",\"phase\":"+jsonQuote(calibrationPhaseName(a))+",\"message\":"+jsonQuote(calibrationMessage(a))+",\"request_serial\":"+String(noiseRequestSerial)+",\"ack_serial\":"+String(a.calibrationSerial)+",\"pending\":"+jb(noiseRequestPending)+
  "},\"recording\":{\"ready\":"+jb(rec.ready)+",\"wake_candidate\":"+jb(rec.ready&&rec.wakeCandidate)+",\"seq\":"+String(rec.seq)+",\"samples\":"+String(rec.sampleCount)+",\"sample_rate\":16000,\"truncated\":"+jb(rec.truncated)+
  ",\"gain_percent\":"+String(rec.gainPercent)+",\"limited_samples\":"+String(rec.limitedSamples)+",\"processing_mode\":"+jsonQuote(LoopyAudio::noiseModeName(rec.processingMode))+
  ",\"speech_vad\":"+jb(rec.speechVad)+",\"vad_mode\":"+String(rec.vadMode)+",\"raw_available\":"+jb(rec.rawAvailable)+",\"latency_samples\":"+String(rec.latencySamples)+"},\"touch\":[";
 for(unsigned i=0;i<2;++i){
  const auto&t=LoopyHardware::touch.status(i);if(i)out+=',';
  out+="{\"ack\":"+String(jb(t.acknowledged))+",\"configured\":"+jb(t.configured)+",\"address\":"+String(t.address)+",\"driver\":"+jsonQuote(t.driver())+
   ",\"read_ok\":"+jb(t.lastReadOK)+",\"read_errors\":"+String(t.readErrors)+",\"query_valid\":"+jb(t.queryValid)+",\"query\":"+String(t.query)+
   ",\"contact_known\":"+jb(t.contactKnown)+",\"pressed\":"+(t.contactKnown?String(jb(t.pressed)):String("null"))+
   ",\"x\":"+String(t.x)+",\"y\":"+String(t.y)+",\"pressure\":"+String(t.pressure)+",\"point_mask\":"+String(t.pointMask)+
   ",\"reports_read\":"+String(t.reportsRead)+",\"ignored_reports\":"+String(t.ignoredReports)+",\"last_report_ms\":"+String(t.lastReportMs)+
   ",\"touch_downs\":"+String(t.touchDowns)+",\"last_touch_down_ms\":"+String(t.lastTouchDownMs)+"}";
 }
 out+="],\"touch_feedback\":{\"down_seq\":"+String(touchDownSeen)+",\"single_count\":"+String(touchSingleCount)+",\"double_count\":"+String(touchDoubleCount)+
  ",\"last_side\":"+String(lastTouchSide)+",\"last_gesture\":"+jsonQuote(lastTouchGesture)+",\"last_at_ms\":"+String(lastTouchAt)+"},\"mic_test\":{\"active\":"+jb(micTest.active())+
  ",\"phase\":"+jsonQuote(Loopy::micTestPhaseName(micTest.phase))+",\"id\":"+String(micTest.id)+",\"recording_seq\":"+String(micTest.recordingSeq)+
  ",\"remaining_ms\":"+String(micTest.remainingMs(now))+",\"elapsed_ms\":"+String(uint32_t(now-micTest.phaseAt))+",\"failure\":"+jsonQuote(micTest.failure)+",\"auto_replay\":"+jb(micTest.autoReplay)+
  "},\"arm\":{\"calibrated\":"+jb(arm.config.calibrated)+",\"enabled\":"+jb(arm.enabled)+",\"positioned\":"+jb(arm.positioned)+",\"moving\":"+jb(arm.moving)+",\"waving\":"+jb(arm.waving)+
  ",\"resume_home_available\":"+jb(LoopyHardware::canResumeHome())+",\"phase\":"+jsonQuote(LoopyArm::phaseName(arm.phase))+",\"angle_deg\":"+String(arm.angleDeg,1)+",\"pulse_us\":"+String(arm.pulseUs)+",\"completed_swings\":"+String(arm.completedSwings)+",\"total_swings\":"+String(arm.totalSwings)+
  ",\"min_us\":"+String(arm.config.minUs)+",\"max_us\":"+String(arm.config.maxUs)+",\"reverse\":"+jb(arm.config.reverse)+",\"last_error\":"+jsonQuote(arm.lastError)+
  "},\"reaction_test\":{\"active\":"+jb(reactionTestActive)+",\"elapsed_ms\":"+String(uint32_t(now-reactionTestAt))+",\"phase\":"+jsonQuote(reactionTestPhase)+",\"requires_calibration\":true},\"reminders\":[";bool comma=false;
 for(unsigned i=0;i<Loopy::ReminderPlanner::Capacity;++i){const auto&r=reminders.entries()[i];if(r.status==Loopy::ReminderStatus::Empty)continue;if(comma)out+=',';comma=true;
  const int64_t remain=reminders.remaining(r,uptimeMs(),utcNow());
  out+="{\"id\":"+String(r.id)+",\"kind\":"+jsonQuote(Loopy::reminderKindName(r.kind))+",\"label\":"+jsonQuote(r.label)+",\"status\":"+jsonQuote(Loopy::reminderStatusName(r.status))+
   ",\"starting\":"+jb(r.status==Loopy::ReminderStatus::Announcing)+",\"due_utc\":"+String((long long)r.dueUtc)+",\"remaining_seconds\":"+String((long long)remain)+"}";
 }
 out+="]}";return out;
}
inline void applyText(const String& text,bool fromVoice){
 const uint32_t now=millis();const auto s=state.snapshot(now);log(fromVoice?"asr_text":"typed_text",text.c_str(),s.context);
 if(text=="停止闹钟"||text=="关闭闹钟"||(s.alarmActive&&(text=="我醒了"||text=="知道了"))){stopAlarm();return;}

 if(text=="唤醒模式"||text=="开启唤醒模式"||text=="切换到唤醒模式"){state.setVoiceMode(Loopy::VoiceMode::Wake,now);return;}
 if(text=="结束专注"||text=="结束专注模式"||text=="停止监督"||text=="工作做完了"||text=="日常模式"){state.endFocus(now);return;}
 if(text=="我要工作了"||text=="开启专注模式"||text=="开始专注模式"||text=="监督我学习"||text=="监督我学习吧"||text=="我要学习了"){state.startFocus("",now);return;}
 if(s.awaitingTask){state.setTask(text.c_str(),now);return;}
 if(s.runMode==Loopy::RunMode::Focus){log("focus_answer_for_pc",text.c_str(),s.context);return;}
 log("chat_text_for_pc",text.c_str());
}
inline bool parseEvidence(const String& x,Loopy::Evidence& out){
 if(x=="pending")out=Loopy::Evidence::Pending;else if(x=="uncertain")out=Loopy::Evidence::Uncertain;else if(x=="unverified")out=Loopy::Evidence::Unverified;
 else if(x=="related")out=Loopy::Evidence::Related;else if(x=="unrelated")out=Loopy::Evidence::Unrelated;else if(x=="unknown")out=Loopy::Evidence::Unknown;else return false;return true;
}
inline void handleEvent(){
 if(!auth()||replayCheck())return;const String ev=server.arg("event");const uint32_t now=millis();
 if(ev=="presence"){
  const String value=server.arg("value");Loopy::Presence p;
  if(value=="present")p=Loopy::Presence::Present;else if(value=="absent")p=Loopy::Presence::Absent;else if(value=="unknown")p=Loopy::Presence::Unknown;else{error(400,"bad_presence");return;}
  disableDemo();const auto old=state.snapshot(now).presence;state.onPresence(p,now);if(old!=p)log("presence",presenceName(p));
 }else if(ev=="tap")tap(false);
 else if(ev=="double_tap")tap(true);
 else if(ev=="wake"){
  tap(false);log("wake_event","external wake detector or explicit manual control");
 }else if(ev=="voice_language"){
  const String v=server.arg("value");if(v!="en-GB"&&v!="zh-CN"){error(400,"bad_voice_language");return;}
  if(v!=LoopyVoices::voiceLanguage()){LoopyVoices::selectLanguage(v=="zh-CN");log("voice_language",v.c_str());}
 }else if(ev=="voice_mode"){
  const String v=server.arg("value");if(v!="wake"){error(400,"wake_mode_only");return;}
  if(micTest.active()){micTest.leave(now);stopSpeech();LoopyAudio::setCaptureEnabled(false);state.cancelInput(now);log("mic_test_exited","voice mode selected");}
  state.setVoiceMode(Loopy::VoiceMode::Wake,now,server.arg("announce")!="0");
 }else if(ev=="focus_start"||ev=="work_started"){
  if(!boundedArg("task",383)){error(400,"task_too_long");return;}state.startFocus(server.arg("task").c_str(),now);
 }else if(ev=="task_set"){
  if(!boundedArg("task",383,true)||!state.setTask(server.arg("task").c_str(),now)){error(400,"invalid_task");return;}
 }else if(ev=="focus_end"||ev=="task_completed")state.endFocus(now);
 else if(ev=="focus_demo"){
  uint64_t revision;const String v=server.arg("value");
  if(v!="on"&&v!="off"){error(400,"bad_focus_demo_value");return;}
  if(!number(server.arg("task_revision"),revision)||revision!=state.snapshot(now).taskVersion||
     !state.setFocusDemo(v=="on",now)){error(409,"focus_demo_requires_current_task");return;}
  log("focus_demo",v.c_str());
 }else if(ev=="evidence"){
  uint64_t revision;Loopy::Evidence evidence;const auto s=state.snapshot(now);
  if(!number(server.arg("task_revision"),revision)||revision!=s.taskVersion||s.runMode!=Loopy::RunMode::Focus||s.awaitingTask){error(409,"task_revision_or_focus_state_mismatch");return;}
  if(!parseEvidence(server.arg("value"),evidence)||!boundedArg("context",63,true)){error(400,"invalid_evidence_or_context");return;}
  if(server.hasArg("sample_age_ms")){uint64_t age;if(!number(server.arg("sample_age_ms"),age)||age>=15000){error(409,"observation_too_old");return;}}
  disableDemo();const bool changed=s.evidence!=evidence||strcmp(s.context,server.arg("context").c_str());state.onEvidence(evidence,server.arg("context").c_str(),now);
  if(changed)log("evidence",Loopy::evidenceName(evidence),server.arg("context").c_str());
 }else if(ev=="alarm_stop")stopAlarm();
 else if(ev=="look_around"){if(!FocusBuddyEyes::queueLookAroundOnce()){error(503,"eye_queue_unavailable");return;}}
 else if(ev=="mood"){
  const String value=server.arg("value"),reply=server.arg("reply");Loopy::DailyMood mood;
  if(value=="neutral")mood=Loopy::DailyMood::Neutral;else if(value=="sleepy")mood=Loopy::DailyMood::Sleepy;
  else if(value=="happy")mood=Loopy::DailyMood::Happy;else if(value=="sad")mood=Loopy::DailyMood::Sad;
  else if(value=="grumpy")mood=Loopy::DailyMood::Grumpy;else if(value=="angry")mood=Loopy::DailyMood::Angry;
  else{error(400,"invalid_daily_mood");return;}
  if(server.hasArg("reply")&&reply!="0"&&reply!="1"){error(400,"invalid_mood_reply");return;}
  const auto audio=LoopyAudio::status();
  if(micTest.active()||noiseCalibrationBusy()||reactionTestActive||
     (reply=="1"&&(speechOutstanding||audio.speaking||audio.recording))||
     !state.setDailyMood(mood,now,reply=="1")){error(409,"mood_not_available");return;}
  log("daily_mood",Loopy::moodName(mood));
 }else if(ev=="proactive"){
  const auto s=state.snapshot(now);if(s.runMode!=Loopy::RunMode::Daily||s.presence!=Loopy::Presence::Present){error(409,"proactive_speech_requires_daily_and_present");return;}
  const String value=server.arg("value");Loopy::Phrase p;
  if(value=="late_work")p=Loopy::Phrase::LateWork;else if(value=="previous_task")p=Loopy::Phrase::PreviousTask;else if(value=="mutter")p=Loopy::Phrase::FocusMutter;else{error(400,"bad_proactive_kind");return;}
  state.requestSpeech(p,now,true);
 }else{error(400,"unknown_event");return;}ok();
}
inline void handleText(bool fromVoice){
 if(!auth()||replayCheck())return;String text=server.arg("text");text.trim();if(!text.length()||text.length()>383){error(400,"text_required_max_383_utf8_bytes");return;}
 if(fromVoice){
  uint64_t seq;const auto rec=LoopyAudio::recordingInfo();
  if(!number(server.arg("recording_seq"),seq)||!rec.ready||rec.wakeCandidate||seq!=lastHandledRecording||seq!=rec.seq){error(409,"recording_sequence_mismatch");return;}
  uint64_t rev;if(!number(server.arg("task_revision"),rev)||rev!=state.snapshot(millis()).taskVersion){error(409,"stale_task_revision");return;}
 }else if(server.arg("source")=="pc_voice"){
  const uint32_t now=millis();const auto s=state.snapshot(now);
  const auto rec=LoopyAudio::recordingInfo();uint64_t rev;
  if(!number(server.arg("task_revision"),rev)||rev!=s.taskVersion){error(409,"stale_task_revision");return;}
  if(s.alarmActive||noiseCalibrationBusy()||micTest.active()||reactionTestActive||!s.listening||
     s.humanTalking||(rec.ready&&!rec.wakeCandidate)||!state.onVoiceStart(now)){
   error(409,"pc_voice_input_not_available");return;
  }
  state.onVoiceEnd(now);log("pc_voice_accepted");fromVoice=true;
 }else{tap(false);}
 applyText(text,fromVoice);ok();
}
inline void handleDemo(){
 if(!auth()||replayCheck())return;const String v=server.arg("value");const uint32_t now=millis();
 if(v=="clear"){disableDemo();state.onPresence(Loopy::Presence::Unknown,now);ok();return;}
 if(v=="present"||v=="absent"){demoPresence=v=="present"?Loopy::Presence::Present:Loopy::Presence::Absent;demoEvidence=Loopy::Evidence::Unknown;}
 else{Loopy::Evidence e;if(!parseEvidence(v,e)){error(400,"bad_demo_value");return;}
  const auto s=state.snapshot(now);if(s.runMode!=Loopy::RunMode::Focus||s.awaitingTask){error(409,"set_a_focus_task_first");return;}demoPresence=Loopy::Presence::Present;demoEvidence=e;
 }
 demo=true;demoAt=now;demoBeat=now-2000u;updateDemo();log("demo_started",v.c_str());ok();
}
inline void handlePhrase(){
 if(!auth()||replayCheck())return;
 if(noiseCalibrationBusy()){error(409,"noise_calibration_busy");return;}uint64_t id;if(!number(server.arg("id"),id)||id<1||id>uint8_t(Loopy::Phrase::TimerSet)){error(400,"bad_phrase_id");return;}
 if(micTest.active()){micTest.leave(millis());stopSpeech();LoopyAudio::setCaptureEnabled(false);state.cancelInput(millis());}
 const bool reply=server.arg("reply")!="0";
 if(!queueSpeech(static_cast<Loopy::Phrase>(id),reply,Loopy::SpeechPurpose::Control)){error(audioEnabled?503:409,audioEnabled?"speech_queue_full":"audio_muted");return;}ok();
}
inline void handleTimer(){
 if(!auth()||replayCheck())return;if(!boundedArg("label",127)){error(400,"label_too_long");return;}
 const String kind=server.arg("kind");Loopy::ReminderKind k=Loopy::ReminderKind::Generic;
 if(kind=="wake")k=Loopy::ReminderKind::Wake;else if(kind=="meeting")k=Loopy::ReminderKind::Meeting;else if(kind.length()&&kind!="generic"){error(400,"bad_reminder_kind");return;}
 uint32_t id=0;uint64_t n;
 if(server.hasArg("seconds")){if(!number(server.arg("seconds"),n)||n>Loopy::ReminderPlanner::MaxTimerSeconds||!n){error(400,"timer_seconds_out_of_range");return;}id=reminders.addRelative(uint32_t(n),k,server.arg("label").c_str(),uptimeMs(),utcNow(),true);}
 else{uint64_t target=0;if(!number(server.arg("due_utc"),n)||!Loopy::validEpoch(int64_t(n))){error(400,"bad_due_utc");return;}
  if(server.hasArg("target_utc")&&(!number(server.arg("target_utc"),target)||!Loopy::validEpoch(int64_t(target)))){error(400,"bad_target_utc");return;}
  if(!Loopy::validEpoch(utcNow())){error(409,"clock_not_ready_sync_clock_first");return;}
  if(int64_t(n)<=utcNow()){error(400,"reminder_must_be_in_future");return;}
  id=reminders.addAbsolute(int64_t(n),int64_t(target),k,server.arg("label").c_str());
 }
 if(!id){error(409,"reminder_slots_full");return;}
 if(server.hasArg("seconds"))queueSpeech(Loopy::Phrase::TimerSet,false,Loopy::SpeechPurpose::Fixed,id);
 else state.requestSpeech(Loopy::Phrase::TimerSet,millis(),false);
 save();log("timer_created",server.arg("label").c_str());rememberRequest();sendJSON(200,"{\"ok\":true,\"id\":"+String(id)+"}");
}
inline void handleClock(){
 if(!auth())return;uint64_t n;if(!number(server.arg("utc"),n)||!Loopy::validEpoch(int64_t(n))){error(400,"invalid_epoch");return;}
 timeval tv={time_t(n),0};if(settimeofday(&tv,nullptr)!=0){error(500,"clock_set_failed");return;}log("clock_synced");ok();
}
inline void handleAudioSettings(){
 if(!auth()||replayCheck())return;
 if(!server.hasArg("speaker_gain")&&!server.hasArg("mic_gain")){error(400,"gain_value_required");return;}
 uint64_t speaker=currentHardware.speaker,mic=currentHardware.microphone;
 if(server.hasArg("speaker_gain")&&(!number(server.arg("speaker_gain"),speaker)||speaker>500)){error(400,"speaker_gain_range_0_500");return;}
 if(server.hasArg("mic_gain")&&(!number(server.arg("mic_gain"),mic)||mic<100||mic>3200)){error(400,"mic_gain_range_100_3200");return;}
 currentHardware.speaker=uint16_t(speaker);currentHardware.microphone=uint16_t(mic);
 LoopyAudio::setSpeakerGainPercent(uint16_t(speaker));LoopyAudio::setMicGainPercent(uint16_t(mic));saveHardware();
 log("audio_gain_applied");ok();
}
inline bool recordingVariant(bool& raw){
 const String variant=server.hasArg("variant")?server.arg("variant"):String("clean");
 if(variant!="raw"&&variant!="clean"){error(400,"invalid_recording_variant");return false;}raw=variant=="raw";return true;
}
inline void handleAudioProcessing(){
 if(!auth()||replayCheck())return;
 const String mode=server.arg("noise_mode"),vad=server.arg("speech_vad");uint64_t level=0;
 LoopyAudio::DenoiseMode parsed;
 if(mode=="off")parsed=LoopyAudio::DenoiseMode::Off;else if(mode=="filter")parsed=LoopyAudio::DenoiseMode::Filter;else if(mode=="denoise")parsed=LoopyAudio::DenoiseMode::Denoise;else{error(400,"invalid_noise_mode");return;}
 if(vad!="0"&&vad!="1"){error(400,"invalid_speech_vad_flag");return;}
 if(!number(server.arg("vad_mode"),level)||level>3){error(400,"invalid_vad_mode");return;}
 const auto a=LoopyAudio::status();
 if(noiseCalibrationBusy()||a.recording||a.speaking||a.queuedSpeech||a.playbackRecordingSeq||micTest.phase==Loopy::MicTestPhase::Replaying){error(409,"audio_processing_busy");return;}
 if(!LoopyAudio::setProcessing(parsed,vad=="1",uint8_t(level))){error(409,"audio_processing_busy");return;}
 currentProcessing.mode=uint8_t(parsed);currentProcessing.speechVad=vad=="1"?1:0;currentProcessing.vadMode=uint8_t(level);
 if(!saveProcessing()){error(500,"processing_applied_but_not_saved");return;}
 log("audio_processing_saved",mode.c_str());ok();
}
inline void handleNoiseCalibration(){
 if(!auth()||replayCheck())return;const String action=server.arg("action");
 if(action=="cancel"){cancelNoiseCalibration("web");ok();return;}
 if(action!="start"){error(400,"bad_noise_calibration_action");return;}
 if(noiseCalibrationBusy()){error(409,"noise_calibration_busy");return;}
 if(state.snapshot(millis()).alarmActive){error(409,"stop_alarm_first");return;}
 const auto a=LoopyAudio::status();
 if(!a.micReady||!a.captureAvailable){error(503,"microphone_or_recording_buffer_unavailable");return;}
 if(!a.vadReady){error(503,"vad_unavailable");return;}
 if(micTest.active())micTest.leave(millis());
 if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";}
 LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;
 stopSpeech();state.cancelInput(millis());LoopyAudio::setCaptureEnabled(false);LoopyAudio::setPurr(false);LoopyAudio::setAlarm(false);
 noiseRequestFailed=false;noiseFailureMessage="";noiseRequestCancel=false;
 noiseRequestSerial=LoopyAudio::startNoiseCalibration();noiseRequestAt=millis();noiseRequestPending=noiseRequestSerial!=0;
 if(!noiseRequestPending){noiseRequestFailed=true;noiseFailureMessage="采集请求未被音频任务接受";error(503,"noise_calibration_start_failed");return;}
 log("noise_calibration_start_requested","quiet eligible frames only; no cloud API");ok();
}
inline void handleMicTest(){
 if(!auth()||replayCheck())return;const String action=server.arg("action");
 if(action=="start"){
  if(noiseCalibrationBusy()){error(409,"noise_calibration_busy");return;}
  if(!startMicTest(server.arg("auto_replay")!="0")){error(503,"microphone_or_recording_buffer_unavailable");return;}
 }else if(action=="stop"||action=="exit"){
  cancelNoiseCalibration("microphone test stop");
  LoopyAudio::setCaptureEnabled(false);stopSpeech();state.cancelInput(millis());
  if(action=="exit")micTest.leave(millis());else micTest.cancel(millis());
  log(action=="exit"?"mic_test_exited":"mic_test_cancelled");
 }else if(action=="replay"){
  uint64_t seq=LoopyAudio::recordingInfo().seq;
  if(server.hasArg("seq")&&(!number(server.arg("seq"),seq)||seq>UINT32_MAX)){error(400,"bad_recording_sequence");return;}
  bool raw=false;if(!recordingVariant(raw))return;
  if(raw&&!LoopyAudio::recordingInfo().rawAvailable){error(409,"raw_recording_unavailable");return;}
  if(!replayMic(uint32_t(seq),raw)){error(409,"recording_or_speaker_not_ready");return;}
 }else{error(400,"bad_mic_test_action");return;}ok();
}
inline void handleArm(){
 if(!auth())return;const String action=server.arg("action");const uint32_t now=millis();
 if(action=="stop"){
  cancelNoiseCalibration("arm stop");
  if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";stopSpeech();}
  LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;log("arm_stopped");ok();return;
 }
 if(replayCheck())return;
 if(noiseCalibrationBusy()){error(409,"noise_calibration_busy");return;}
 if(!LoopyHardware::servoReady||!RobotConfig::ENABLE_SERVO_MOVES){error(503,"servo_not_available");return;}
 bool accepted=false;
 if(action=="centre")accepted=LoopyHardware::centreArm(now);
 else if(action=="home")accepted=LoopyHardware::homeArm(now);
 else if(action=="resume_hold"||action=="confirm_home"){
  const auto s=state.snapshot(now);
  if(server.arg("stream_id")!=String(journal.streamId())||s.alarmActive||s.warningLevel||
     s.evidence==Loopy::Evidence::Unrelated||LoopyHardware::armStatus().moving||demo||micTest.active()){
   error(409,"arm_not_idle");return;
  }
  if(action=="resume_hold"){
   if(!bridgeSeen||uint32_t(now-bridgeAt)>=15000||!s.presenceFresh||s.presence!=Loopy::Presence::Present||
      s.speaking||s.processing||s.listening||!LoopyHardware::resumeHome()){
    error(409,"arm_hold_unavailable");return;
   }
   log("arm_hold_restored","retained home output");
  }else if(server.arg("clear")!="1"||!LoopyHardware::confirmAndHome(now)){
   error(409,"arm_home_unavailable");return;
  }
  waveOrigin=WaveOrigin::Manual;ok();return;
 }
 else if(action=="wave"){error(409,"focus_warning_only");return;}
 else if(action=="jog"){
  const String s=server.arg("angle");char* tail=nullptr;const float angle=strtof(s.c_str(),&tail);
  if(!s.length()||s.length()>16||tail==s.c_str()||*tail||!isfinite(angle)||angle<0||angle>180){error(400,"angle_range_0_180");return;}
  accepted=LoopyHardware::jogArm(angle,now);
 }else{error(400,"bad_arm_action");return;}
 if(!accepted){error(409,LoopyHardware::armStatus().lastError);return;}
 waveOrigin=WaveOrigin::Manual;log("arm_manual",action.c_str());ok();
}
inline void handleReactionTest(){
 if(!auth())return;const String action=server.arg("action");
 if(action=="stop"){
  cancelNoiseCalibration("reaction test stop");
  reactionTestActive=false;reactionTestPhase="stopped";LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;stopSpeech();log("reaction_test_stopped","web");ok();return;
 }
 if(replayCheck())return;
 if(action!="start"){error(400,"bad_reaction_test_action");return;}
 error(409,"focus_warning_only");
}
inline void handleArmConfig(){
 if(!auth()||replayCheck())return;uint64_t low,high;
 if(!number(server.arg("min_us"),low)||!number(server.arg("max_us"),high)||low>UINT16_MAX||high>UINT16_MAX){error(400,"invalid_pulse_limits");return;}
 const String reverse=server.arg("reverse"),calibrated=server.arg("calibrated");
 if((reverse!="0"&&reverse!="1")||(calibrated!="0"&&calibrated!="1")){error(400,"invalid_arm_flags");return;}
 LoopyArm::Config cfg;cfg.minUs=uint16_t(low);cfg.maxUs=uint16_t(high);cfg.reverse=reverse=="1";cfg.calibrated=calibrated=="1";
 if(!LoopyHardware::configureArm(cfg)){error(409,LoopyHardware::armStatus().lastError);return;}
 if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";stopSpeech();log("reaction_test_stopped","arm configuration changed");}
 waveOrigin=WaveOrigin::None;saveHardware();log("arm_configuration_saved",cfg.calibrated?"calibrated; centre then home":"calibration in progress");ok();
}
inline void handleTouchRaw(){
 if(!auth())return;uint64_t side=0;if(!number(server.arg("side"),side)||side>1){error(400,"side_must_be_0_or_1");return;}
 uint8_t bytes[16];size_t n=LoopyHardware::touch.readRaw(unsigned(side),bytes,14,millis());
 const auto&t=LoopyHardware::touch.status(unsigned(side));
 String s="{\"protocol\":\"IT7259\",\"cached\":true,\"side\":"+String(unsigned(side))+",\"bytes\":[";
 for(size_t i=0;i<n;++i){if(i)s+=',';s+=bytes[i];}
 s+="],\"query\":"+String(t.query)+",\"query_valid\":"+jb(t.queryValid)+",\"last_report_ms\":"+String(t.lastReportMs)+",\"reports_read\":"+String(t.reportsRead)+"}";sendJSON(200,s);
}
inline void wavHeader(uint8_t*b,uint32_t bytes){
 memset(b,0,44);memcpy(b,"RIFF",4);memcpy(b+8,"WAVEfmt ",8);memcpy(b+36,"data",4);
 auto put16=[&](unsigned i,uint16_t x){b[i]=x&255;b[i+1]=x>>8;};auto put32=[&](unsigned i,uint32_t x){for(unsigned j=0;j<4;++j)b[i+j]=uint8_t(x>>(8*j));};
 put32(4,36+bytes);put32(16,16);put16(20,1);put16(22,1);put32(24,16000);put32(28,32000);put16(32,2);put16(34,16);put32(40,bytes);
}
inline void handleRecording(){
 if(!auth())return;uint64_t seq;if(!number(server.arg("seq"),seq)||seq>UINT32_MAX){error(400,"recording_seq_required");return;}
 const auto r=LoopyAudio::recordingInfo();if(!r.ready||seq!=r.seq){error(409,"recording_expired_or_overwritten");return;}
 bool raw=false;if(!recordingVariant(raw))return;
 if(raw&&(!r.rawAvailable||r.wakeCandidate)){error(409,"raw_recording_unavailable");return;}
 const uint32_t bytes=r.sampleCount*2;uint8_t h[44];wavHeader(h,bytes);
 server.sendHeader("Cache-Control","no-store");server.sendHeader("Content-Disposition",String("attachment; filename=loopy_recording_")+String(uint32_t(seq))+(raw?"_raw.wav":"_clean.wav"));server.setContentLength(bytes+44);server.send(200,"audio/wav","");
 WiFiClient client=server.client();client.write(h,sizeof(h));uint8_t block[1024];uint32_t sent=0;uint32_t deadline=millis()+8000u;
 while(sent<bytes&&client.connected()&&int32_t(millis()-deadline)<0){
  pollHardware();
  const size_t n=LoopyAudio::copyRecording(uint32_t(seq),sent,block,min(uint32_t(sizeof(block)),bytes-sent),raw);if(!n)break;
  const size_t written=client.write(block,n);if(!written)break;sent+=written;delay(1);
 }
 if(sent!=bytes){client.stop();log("recording_transfer_incomplete",String(seq).c_str());}
}
struct AudioUpload {uint8_t* data=nullptr;size_t bytes=0;bool denied=false,failed=false;};
AudioUpload upload;
constexpr size_t UPLOAD_LIMIT=450000;
inline void clearUpload(){if(upload.data)heap_caps_free(upload.data);upload=AudioUpload{};}
inline void receiveAudioUpload(){
 pollHardware();
 auto &u=server.upload();
 if(u.status==UPLOAD_FILE_START){clearUpload();upload.denied=!tokenOK();if(!upload.denied){upload.data=static_cast<uint8_t*>(heap_caps_malloc(UPLOAD_LIMIT,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));upload.failed=!upload.data;}}
 else if(u.status==UPLOAD_FILE_WRITE){if(upload.denied||upload.failed)return;if(upload.bytes+u.currentSize>UPLOAD_LIMIT){upload.failed=true;return;}memcpy(upload.data+upload.bytes,u.buf,u.currentSize);upload.bytes+=u.currentSize;}
 else if(u.status==UPLOAD_FILE_ABORTED){clearUpload();upload.failed=true;}
}
inline uint32_t little32(const uint8_t*p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
inline uint16_t little16(const uint8_t*p){return uint16_t(p[0])|(uint16_t(p[1])<<8);}
inline bool parseWave(const uint8_t*data,size_t length,const int16_t*& pcm,uint32_t& samples){
 if(length<44||memcmp(data,"RIFF",4)||memcmp(data+8,"WAVE",4))return false;
 bool format=false;const uint8_t* audio=nullptr;uint32_t bytes=0;
 for(size_t p=12;p+8<=length;){const uint32_t n=little32(data+p+4);if(n>length-p-8)return false;
  if(!memcmp(data+p,"fmt ",4)){if(n<16)return false;const uint8_t*f=data+p+8;format=little16(f)==1&&little16(f+2)==1&&little32(f+4)==16000&&little16(f+12)==2&&little16(f+14)==16;}
  else if(!memcmp(data+p,"data",4)){audio=data+p+8;bytes=n;}
  p+=8u+size_t(n)+(n&1u);
 }
 if(!format||!audio||!bytes||(bytes&1u)||bytes/2>LoopyAudio::MAX_SAMPLES)return false;
 pcm=reinterpret_cast<const int16_t*>(audio);samples=bytes/2;return true;
}
inline void finishAudioUpload(){
 if(upload.denied||!tokenOK()){clearUpload();error(401,"control_token_missing_or_invalid");return;}
 if(noiseCalibrationBusy()){clearUpload();error(409,"noise_calibration_busy");return;}
 if(!audioEnabled){clearUpload();error(409,"audio_muted");return;}
 if(micTest.active()){clearUpload();error(409,"exit_hardware_mic_test_first");return;}
 if(upload.failed||!upload.data){clearUpload();error(400,"audio_upload_failed_or_too_large");return;}
 uint64_t revision;const auto s=state.snapshot(millis());
 if(!number(server.arg("task_revision"),revision)||revision!=s.taskVersion){clearUpload();error(409,"stale_task_revision");return;}
 const String purpose=server.arg("purpose");
 if(purpose=="chat"&&(s.runMode!=Loopy::RunMode::Daily||s.presence==Loopy::Presence::Absent)){clearUpload();error(409,"chat_requires_daily_mode_and_not_absent");return;}
 if(purpose!="chat"&&purpose!="clarification"&&purpose!="control"&&purpose!="alarm"){clearUpload();error(400,"invalid_speech_purpose");return;}
 if(purpose=="clarification"&&(s.runMode!=Loopy::RunMode::Focus||s.awaitingTask||!s.evidenceFresh||(s.evidence!=Loopy::Evidence::Uncertain&&s.evidence!=Loopy::Evidence::Unverified)||server.arg("context")!=s.context)){clearUpload();error(409,"clarification_context_mismatch");return;}
 if(purpose=="alarm"&&!s.alarmActive){clearUpload();error(409,"no_active_alarm");return;}
 if(s.alarmActive&&purpose!="alarm"){clearUpload();error(409,"alarm_active");return;}
 if(speechOutstanding||LoopyAudio::status().speaking||speechCount){clearUpload();error(409,"speaker_busy");return;}
 const int16_t*pcm=nullptr;uint32_t samples=0;if(!parseWave(upload.data,upload.bytes,pcm,samples)){clearUpload();error(415,"requires_wav_pcm16_mono_16000_max_12_seconds");return;}
 const bool accepted=LoopyAudio::playPCM(pcm,samples);clearUpload();if(!accepted){error(503,"audio_queue_unavailable");return;}
 currentReply=server.arg("reply")!="0";
 const Loopy::SpeechPurpose gatePurpose=purpose=="chat"?Loopy::SpeechPurpose::Chat:purpose=="clarification"?Loopy::SpeechPurpose::Clarification:purpose=="alarm"?Loopy::SpeechPurpose::Alarm:Loopy::SpeechPurpose::Control;
 currentSpeechContext=Loopy::speechContext(s,Loopy::Phrase::None,currentReply,gatePurpose);speechOutstanding=true;submittedAt=millis();ok();
}
inline void handleEyeTest(){
 if(!auth())return;const String x=server.arg("action");using FocusBuddyEyes::EyeAction;EyeAction a;
 if(x=="white")a=EyeAction::White;else if(x=="normal")a=EyeAction::Normal;else if(x=="still")a=EyeAction::Still;else if(x=="look_around"){if(!FocusBuddyEyes::queueLookAroundOnce()){error(503,"eye_queue_unavailable");return;}ok();return;}
 else if(x=="double")a=EyeAction::DoubleBlink;else if(x=="triple")a=EyeAction::TripleBlink;else if(x=="natural")a=EyeAction::Natural;else if(x=="lively")a=EyeAction::Lively;
 else{error(400,"unknown_eye_action");return;}
 if(!FocusBuddyEyes::queueEyeAction(a)){error(503,"eye_queue_unavailable");return;}ok();
}
inline void configureNetwork(){
 const char* headers[]={"X-FocusBuddy-Token"};server.collectHeaders(headers,1);
 server.on("/",HTTP_GET,[]{server.send_P(200,"text/html; charset=utf-8",CONTROL_PAGE);});
 server.on("/status",HTTP_GET,[]{const auto e=FocusBuddyEyes::eyeStatus();sendJSON(200,String("{\"firmware\":\"Loopy v12.3\",\"online\":")+jb(WiFi.status()==WL_CONNECTED)+",\"eyes_ready\":"+jb(e.displayReady)+",\"face\":"+jsonQuote(Loopy::faceName(static_cast<Loopy::Face>(e.face)))+",\"api\":\"/api/state\"}");});
 server.on("/api/state",HTTP_GET,[]{if(auth())sendJSON(200,stateJSON());});
 server.on("/api/events",HTTP_GET,[]{if(!auth())return;uint64_t after=0;if(server.hasArg("after")&&(!number(server.arg("after"),after)||after>UINT32_MAX)){error(400,"bad_after_sequence");return;}sendJSON(200,journal.readAfter(uint32_t(after)));});
 server.on("/api/bridge",HTTP_POST,[]{if(!auth())return;const String pending=server.arg("voice_pending");if(server.hasArg("voice_pending")&&pending!="0"&&pending!="1"){error(400,"invalid_voice_pending");return;}hostVoicePending=pending=="1";bridgeSeen=true;bridgeAt=millis();pcASR=server.arg("asr")=="1";pcWake=server.arg("wake")=="1";pcChat=server.arg("chat")=="1";hostMotionAllowed=server.arg("motion")=="1";hostReturnAllowed=hostMotionAllowed||server.arg("park")=="1";boardWake=server.arg("board_wake")=="1";ok();});
 server.on("/api/event",HTTP_POST,handleEvent);server.on("/event",HTTP_POST,handleEvent);
 server.on("/api/text",HTTP_POST,[]{handleText(false);});server.on("/api/voice/text",HTTP_POST,[]{handleText(true);});
 server.on("/api/demo",HTTP_POST,handleDemo);server.on("/api/phrase",HTTP_POST,handlePhrase);
 server.on("/api/timer",HTTP_POST,handleTimer);
 server.on("/api/timer/cancel",HTTP_POST,[]{if(!auth()||replayCheck())return;uint64_t id;if(!number(server.arg("id"),id)||id>UINT32_MAX||!reminders.cancel(uint32_t(id))){error(404,"timer_not_found");return;}if(activeReminder.id==id)stopAlarm();save();ok();});
 server.on("/api/clock",HTTP_POST,handleClock);
 server.on("/api/touch/raw",HTTP_POST,handleTouchRaw);
 server.on("/api/mic.wav",HTTP_GET,handleRecording);
 server.on("/api/mic/ack",HTTP_POST,[]{if(!auth())return;uint64_t seq;if(!number(server.arg("seq"),seq)||seq>UINT32_MAX||!LoopyAudio::ackRecording(uint32_t(seq))){error(409,"recording_sequence_mismatch");return;}ok();});
 server.on("/api/mic/threshold",HTTP_POST,[]{if(!auth())return;uint64_t n;if(!number(server.arg("value"),n)||n<30||n>5000){error(400,"vad_threshold_range_30_5000");return;}currentHardware.vad=uint16_t(n);LoopyAudio::setVadThreshold(uint16_t(n));saveHardware();ok();});
 server.on("/api/audio/settings",HTTP_POST,handleAudioSettings);
 server.on("/api/audio/processing",HTTP_POST,handleAudioProcessing);
 server.on("/api/mic/noise-calibrate",HTTP_POST,handleNoiseCalibration);
 server.on("/api/mic/test",HTTP_POST,handleMicTest);
 server.on("/api/arm",HTTP_POST,handleArm);server.on("/api/arm/config",HTTP_POST,handleArmConfig);
 server.on("/api/reaction/test",HTTP_POST,handleReactionTest);
 server.on("/api/audio/mute",HTTP_POST,[]{if(!auth())return;audioEnabled=server.arg("muted")!="1";if(!audioEnabled){if(micTest.phase==Loopy::MicTestPhase::Replaying)micTest.cancel(millis());stopSpeech();LoopyAudio::setPurr(false);LoopyAudio::setAlarm(false);}ok();});
 server.on("/api/audio/play",HTTP_POST,finishAudioUpload,receiveAudioUpload);
 server.on("/api/eyes",HTTP_POST,handleEyeTest);server.on("/eyes",HTTP_POST,handleEyeTest);
 server.onNotFound([]{error(404,"not_found");});
 if(!RobotConfig::WIFI_ENABLED||!strlen(RobotConfig::WIFI_SSID)||String(RobotConfig::WIFI_PASSWORD).startsWith("REPLACE_WITH")){Serial0.println("Configure WiFiSettings.h; offline serial demo remains available.");return;}
 WiFi.setHostname("loopy");WiFi.mode(WIFI_STA);WiFi.setSleep(false);WiFi.setAutoReconnect(true);WiFi.begin(RobotConfig::WIFI_SSID,RobotConfig::WIFI_PASSWORD);networkConfigured=true;lastWiFiRetry=millis();
 configTime(0,0,"pool.ntp.org","time.cloudflare.com");Serial0.println("Joining Wi-Fi; eyes/audio remain independent.");
}
inline void networkTick(){
 if(!networkConfigured)return;
 if(WiFi.status()==WL_CONNECTED){if(!webReady){server.begin();webReady=true;Serial0.print("Loopy v12.3 control page: http://");Serial0.print(WiFi.localIP());Serial0.println('/');}server.handleClient();}
 else{if(webReady){server.stop();webReady=false;}if(uint32_t(millis()-lastWiFiRetry)>=RobotConfig::WIFI_RETRY_MS){lastWiFiRetry=millis();WiFi.reconnect();}}
}
inline void help(){
 Serial0.println("\nLoopy v12.3 — enter one command then press Enter, 115200 baud");
 Serial0.println("present / absent / demo off : explicit held demo presence (20 minute limit)");
 Serial0.println("tap / double / wake / chatmode / wakemode");
 Serial0.println("focus / task Your task / daily / pending / uncertain / related / unrelated");
 Serial0.println("say 1..23 / timer 10 / stop / wave / status / i2c / mic test / mic exit");
 Serial0.println("touch : left/right IT7259 query, contact and cached 14-byte report");
 Serial0.println("eyes / white / look / text Chinese or English text");
 Serial0.println("IT7259 touch enabled on both 0x46 buses. Wake-word/ASR/chat and relevance classification require the future PC adapter.");
}
inline void serialCommand(String line){
 line.trim();const uint32_t now=millis();
 if(line=="h"||line=="help"){help();return;}
 if(line=="status"||line=="s"){Serial0.println(stateJSON());return;}
 if(line=="i2c"||line=="i"){LoopyHardware::scan();return;}
 if(line=="touch"){
  for(unsigned side=0;side<2;++side){
   const auto&t=LoopyHardware::touch.status(side);
   Serial0.printf("Touch %s: %s ACK=%u readOK=%u query=0x%02X contact=%s reports=%lu errors=%lu\n",
    side?"right":"left",t.driver(),unsigned(t.acknowledged),unsigned(t.lastReadOK),unsigned(t.query),
    !t.contactKnown?"unknown":t.pressed?"down":"up",(unsigned long)t.reportsRead,(unsigned long)t.readErrors);
   uint8_t raw[16];const size_t n=LoopyHardware::touch.readRaw(side,raw,14,now);
   Serial0.print("Cached report:");for(size_t j=0;j<n;++j)Serial0.printf(" %02X",unsigned(raw[j]));Serial0.println();
  }return;
 }
 if(line=="present"||line=="absent"){demo=true;demoPresence=line=="present"?Loopy::Presence::Present:Loopy::Presence::Absent;demoEvidence=Loopy::Evidence::Unknown;demoAt=now;demoBeat=now-2000u;updateDemo();log("demo_started",line.c_str());return;}
 if(line=="demo off"){disableDemo();state.onPresence(Loopy::Presence::Unknown,now);return;}
 if(line=="tap"||line=="wake"){tap(false);return;}if(line=="double"){tap(true);return;}
 if(line=="chatmode"){state.setVoiceMode(Loopy::VoiceMode::Chat,now);return;}if(line=="wakemode"){state.setVoiceMode(Loopy::VoiceMode::Wake,now);return;}
 if(line=="focus"){state.startFocus("",now);return;}if(line.startsWith("task ")){state.setTask(line.substring(5).c_str(),now);return;}
 if(line=="daily"){state.endFocus(now);return;}if(line=="stop"){stopAlarm(true);stopSpeech();return;}
 if(line=="wave"){Serial0.println("focus_warning_only");return;}
 if(line=="mic test"){if(!startMicTest())Serial0.println("Microphone unavailable");return;}
 if(line=="mic exit"){LoopyAudio::setCaptureEnabled(false);stopSpeech();micTest.leave(now);state.cancelInput(now);return;}
 if(line=="eyes"){FocusBuddyEyes::queueEyeAction(FocusBuddyEyes::EyeAction::Normal);return;}
 if(line=="white"){FocusBuddyEyes::queueEyeAction(FocusBuddyEyes::EyeAction::White);return;}
 if(line=="look"||line=="o"){if(!FocusBuddyEyes::queueLookAroundOnce())Serial0.println("Eye queue unavailable; try again.");return;}
 if(line.startsWith("say ")){const int n=line.substring(4).toInt();if(n>0&&n<=int(Loopy::Phrase::TimerSet))queueSpeech(static_cast<Loopy::Phrase>(n),false,Loopy::SpeechPurpose::Control);return;}
 if(line.startsWith("timer ")){uint64_t seconds;if(number(line.substring(6),seconds)&&seconds&&seconds<=Loopy::ReminderPlanner::MaxTimerSeconds){const auto id=reminders.addRelative(uint32_t(seconds),Loopy::ReminderKind::Generic,"Serial timer",uptimeMs(),utcNow(),true);if(id){save();queueSpeech(Loopy::Phrase::TimerSet,false,Loopy::SpeechPurpose::Fixed,id);}}return;}
 Loopy::Evidence e;if(parseEvidence(line,e)){const auto s=state.snapshot(now);if(s.runMode!=Loopy::RunMode::Focus||s.awaitingTask){Serial0.println("Set a focus task first.");return;}demo=true;demoPresence=Loopy::Presence::Present;demoEvidence=e;demoAt=now;demoBeat=now-2000u;updateDemo();log("demo_evidence",line.c_str());return;}
 if(line.startsWith("text ")){tap(false);applyText(line.substring(5),false);return;}
 Serial0.println("Unknown command; enter help.");
}
inline void serialTick(){
 unsigned n=0;while(n++<128&&Serial0.available()){
  const char c=char(Serial0.read());if(c=='\r'||c=='\n'){if(serialLine.length()){serialCommand(serialLine);serialLine="";}}
  else if(c=='\b'){if(serialLine.length())serialLine.remove(serialLine.length()-1);}
  else if(serialLine.length()<512)serialLine+=c;
 }
}
inline void pollHardware(){
 if(LoopyHardware::retainedHome.valid && LoopyRobot::uptimeMs()>30000u)
  LoopyHardware::retainedHome.valid=false;
 const uint32_t now=millis();auto t=LoopyHardware::touch.poll(now);
 const uint32_t downs=LoopyHardware::touch.feedbackSequence();
 const bool dismiss=(downs!=touchDownSeen||t!=Loopy::TouchEvent::None)&&state.snapshot(now).alarmActive;
 if(downs!=touchDownSeen){
  LoopyHardware::retainedHome.valid=false;
  touchDownSeen=downs;lastTouchSide=LoopyHardware::touch.feedbackSide();lastTouchAt=now;lastTouchGesture="down";
  cancelNoiseCalibration("physical touch down");
  FocusBuddyEyes::touchFeedback(1);log("touch_down",lastTouchSide?"right":"left");
  // Contact acknowledgement must not wait for the single/double decision.
  if(LoopyHardware::armStatus().moving){
   LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;stopSpeech();
   if(reactionTestActive){reactionTestActive=false;reactionTestPhase="stopped";}
   log("arm_stopped_by_touch");
  }
 }
 if(dismiss){
  stopAlarm();lastTouchGesture="dismiss";lastTouchAt=now;
  log("physical_touch","dismiss");t=Loopy::TouchEvent::None;
 }
 if(t==Loopy::TouchEvent::Single){++touchSingleCount;lastTouchAt=now;lastTouchGesture="single";FocusBuddyEyes::touchFeedback(2);log("physical_touch","single");}
 else if(t==Loopy::TouchEvent::Double){++touchDoubleCount;lastTouchAt=now;lastTouchGesture="double";FocusBuddyEyes::touchFeedback(3);log("physical_touch","double");tap(true);}
 const auto s=state.snapshot(now);
 if(LoopyHardware::waving&&waveOrigin==WaveOrigin::Focus){
  const auto intent=armIntent(s,now);
  if(intent==Loopy::ArmIntent::Stop){
   LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;log("arm_stopped","bridge or return permission unavailable");
  }else if(intent==Loopy::ArmIntent::ReturnHome&&LoopyHardware::armStatus().phase!=LoopyArm::Phase::ReturnHome){
   if(LoopyHardware::arm.finishAtHome(now))log("arm_returning","warning cleared");
   else{LoopyHardware::emergencyStop();waveOrigin=WaveOrigin::None;log("arm_stopped","return unavailable");}
  }
 }
 LoopyHardware::tick(now);
 if(reactionTestActive&&!LoopyHardware::waving){
  const auto arm=LoopyHardware::armStatus();
  const bool finished=arm.completedSwings==arm.totalSwings&&arm.phase==LoopyArm::Phase::Hold&&fabsf(arm.angleDeg)<.5f;
  reactionTestActive=false;reactionTestPhase=finished?"finished":"stopped";
  if(!finished)stopSpeech();
  log(finished?"reaction_test_finished":"reaction_test_stopped",finished?"configured cycles complete":"motion interrupted");
 }
 if(!LoopyHardware::armStatus().moving&&!LoopyHardware::waving){
  if(waveOrigin==WaveOrigin::Focus){
   const auto a=LoopyHardware::armStatus();
   const bool home=a.positioned&&a.enabled&&a.phase==LoopyArm::Phase::Hold&&fabsf(a.angleDeg)<.5f;
   log(home?"arm_home":"arm_stopped");
   if(home)state.onFocusWaveHome(millis());
  }
  waveOrigin=WaveOrigin::None;
 }
}
inline void setup(){
 Serial0.begin(115200);delay(300);Serial0.println("\n=== Loopy v12.3 | independent interaction firmware ===");
 const uint32_t seed=esp_random();state.reset(millis(),seed);journal.begin(seed);restore();
 FocusBuddyEyes::beginEyes();const auto prior=LoopyHardware::begin();LoopyAudio::begin();restoreHardware();
 if(storageOK&&prefsReady&&LoopyHardware::armStatus().config.calibrated)
  LoopyHardware::retainedHome=prior;
 restoreProcessing();configureNetwork();serialLine.reserve(512);help();log("boot","daily + wake mode; no AI API calls");
}
inline void loop(){
 noiseCalibrationTick();pollHardware();networkTick();serialTick();pollHardware();
 state.setHostVoicePending(hostVoicePending&&pcASR&&bridgeSeen&&uint32_t(millis()-bridgeAt)<15000);
 updateDemo();processAudio();micTestTick();state.tick(millis());updateReminders();processActions();updateOutputs();pollHardware();delay(2);
}
}
