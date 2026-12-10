#pragma once
#include <stdint.h>

// Hardware-only self test. A captured sentence is never represented as an
// understood command. The root app owns I/O; this class only orders the stages.
namespace Loopy {
enum class MicTestPhase:uint8_t {Idle,Preparing,Waiting,Recording,Ready,Replaying,Complete,TimedOut,Cancelled,Error};
inline const char* micTestPhaseName(MicTestPhase p){
 switch(p){
 case MicTestPhase::Idle:return "idle";case MicTestPhase::Preparing:return "preparing";
 case MicTestPhase::Waiting:return "waiting";case MicTestPhase::Recording:return "recording";
 case MicTestPhase::Ready:return "ready";case MicTestPhase::Replaying:return "replaying";
 case MicTestPhase::Complete:return "complete";case MicTestPhase::TimedOut:return "timed_out";
 case MicTestPhase::Cancelled:return "cancelled";case MicTestPhase::Error:return "error";
 }return "error";
}
class MicTestSession {
 public:
 static constexpr uint32_t PrepareMs=600,WaitMs=10000,RecordWatchdogMs=15000,ReplayWatchdogMs=18000;
 MicTestPhase phase=MicTestPhase::Idle;
 uint32_t id=0,phaseAt=0,baselineSeq=0,recordingSeq=0;
 bool autoReplay=true,truncated=false;
 const char* failure="";
 bool active() const{return phase!=MicTestPhase::Idle;}
 bool captureRequested() const{return phase==MicTestPhase::Waiting||phase==MicTestPhase::Recording;}
 bool terminal() const{return phase==MicTestPhase::Complete||phase==MicTestPhase::TimedOut||phase==MicTestPhase::Cancelled||phase==MicTestPhase::Error;}
 void start(uint32_t now,uint32_t previous,bool replay=true){
  ++id;if(!id)++id;baselineSeq=previous;recordingSeq=0;autoReplay=replay;truncated=false;failure="";set(MicTestPhase::Preparing,now);
 }
 void leave(uint32_t now){set(MicTestPhase::Idle,now);failure="";}
 void cancel(uint32_t now){if(active()){failure="cancelled_by_user";set(MicTestPhase::Cancelled,now);}}
 void fail(const char* why,uint32_t now){failure=why;set(MicTestPhase::Error,now);}
 void tick(uint32_t now){
  const uint32_t elapsed=now-phaseAt;
  if(phase==MicTestPhase::Preparing&&elapsed>=PrepareMs)set(MicTestPhase::Waiting,now);
  else if(phase==MicTestPhase::Waiting&&elapsed>=WaitMs){failure="no_voice_above_threshold";set(MicTestPhase::TimedOut,now);}
  else if(phase==MicTestPhase::Recording&&elapsed>=RecordWatchdogMs)fail("recording_timeout",now);
  else if(phase==MicTestPhase::Replaying&&elapsed>=ReplayWatchdogMs)fail("playback_timeout",now);
 }
 bool voiceStarted(uint32_t seq,uint32_t now){
  if(phase!=MicTestPhase::Waiting||!seq||int32_t(seq-baselineSeq)<=0)return false;
  recordingSeq=seq;set(MicTestPhase::Recording,now);return true;
 }
 bool clipReady(uint32_t seq,bool cut,uint32_t now){
  if(phase!=MicTestPhase::Recording||seq!=recordingSeq)return false;
  truncated=cut;set(MicTestPhase::Ready,now);return true;
 }
 bool autoReplayDue(uint32_t now)const{return phase==MicTestPhase::Ready&&autoReplay&&uint32_t(now-phaseAt)>=500;}
 bool replay(uint32_t seq,uint32_t now){
  if(!seq||phase==MicTestPhase::Preparing||phase==MicTestPhase::Waiting||phase==MicTestPhase::Recording||phase==MicTestPhase::Replaying)return false;
  if(!active()){++id;if(!id)++id;}
  recordingSeq=seq;failure="";set(MicTestPhase::Replaying,now);return true;
 }
 bool replayFinished(uint32_t seq,bool success,bool cancelled,uint32_t now){
  if(phase!=MicTestPhase::Replaying||seq!=recordingSeq)return false;
  if(cancelled)cancel(now);else if(!success)fail("playback_failed",now);else set(MicTestPhase::Complete,now);
  return true;
 }
 uint32_t remainingMs(uint32_t now)const{
  if(phase!=MicTestPhase::Waiting)return 0;
  const uint32_t e=now-phaseAt;
  return e<WaitMs?WaitMs-e:0;
 }
 private:
 void set(MicTestPhase p,uint32_t now){phase=p;phaseAt=now;}
};
}
