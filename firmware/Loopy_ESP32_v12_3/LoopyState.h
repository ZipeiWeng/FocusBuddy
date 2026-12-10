#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "LoopyTypes.h"
#include "BehaviorSettings.h"

namespace Loopy {
enum class Evidence:uint8_t {Unknown,Pending,Uncertain,Unverified,Related,Unrelated};
enum class ActionType:uint8_t {Speak,Sound,Wave,ModeChanged,TaskChanged,InputOpened,InputClosed,StopAudio,InputTimeout};
struct Action {
  ActionType type=ActionType::Sound;
  Phrase phrase=Phrase::None;
  Cue cue=Cue::None;
  uint32_t value=0;
  uint32_t waveEpisode=0;
  bool replyAfter=false;
};
struct Snapshot {
  RunMode runMode=RunMode::Daily;
  VoiceMode voiceMode=VoiceMode::Wake;
  Presence presence=Presence::Unknown;
  Face face=Face::Daily;DailyMood mood=DailyMood::Neutral;
  Evidence evidence=Evidence::Unknown;
  uint32_t episodeId=0;
  bool listening=false,chatAllowed=false,speaking=false,awaitingTask=false;
  bool alarmActive=false,humanTalking=false,evidenceFresh=false,presenceFresh=false;
  bool evidenceMessageFresh=false;  // Includes an explicit UNKNOWN, never silence.
  bool inputWindowActive=false,replyPreparing=false,processing=false;
  uint8_t warningLevel=0;bool focusDemo=false;
  uint32_t inputRemainingMs=0,speechIdleMs=0,taskVersion=0,droppedActions=0;
  char task[384]={};
  char context[64]={};
};
// Parking can finish a previously authorised movement. It never enables a
// released servo or authorises another stroke.
enum class ArmIntent:uint8_t { Stop, ReturnHome, Wave };
inline ArmIntent focusArmIntent(const Snapshot &s,bool allowWave,bool allowReturn){
  if(allowWave && s.runMode==RunMode::Focus && !s.awaitingTask && !s.alarmActive &&
     s.presenceFresh && s.presence==Presence::Present && s.evidenceFresh &&
     s.evidence==Evidence::Unrelated && s.warningLevel==2 && s.episodeId!=0)
    return ArmIntent::Wave;
  return allowReturn ? ArmIntent::ReturnHome : ArmIntent::Stop;
}
inline const char *evidenceName(Evidence e){
  switch(e){case Evidence::Pending:return "pending";case Evidence::Uncertain:return "uncertain";
  case Evidence::Unverified:return "unverified";case Evidence::Related:return "related";
  case Evidence::Unrelated:return "unrelated";default:return "unknown";}
}

// Single-thread-owned coordinator. It produces actions, never performs I/O.
// The bridge supplies classified events. This class does not recognize speech,
// detect presence, evaluate explanations, or turn low-confidence labels into truth.
class StateMachine {
 public:
  explicit StateMachine(const LoopySettings::Timing &t=LoopySettings::Timing()):timing_(t){}
  void reset(uint32_t now,uint32_t seed=1){
    runMode_=RunMode::Daily;voiceMode_=VoiceMode::Wake;presence_=Presence::Unknown;lastKnownPresence_=Presence::Unknown;
    evidence_=Evidence::Unknown;head_=tail_=count_=0;dropped_=0;task_[0]=context_[0]=0;
    taskVersion_=0;rng_=seed?seed:1;lastHumanAt_=lastVoiceAt_=now;
    presenceAt_=evidenceAt_=now;hasPresence_=hasEvidence_=receivedEvidence_=false;
    inputOpen_=speaking_=humanTalking_=awaitingTask_=alarm_=waking_=waitingResponse_=false;
    speechReply_=false;replyPreparing_=false;hostVoicePending_=false;moodReadyFollow_=false;clearMood();
    resetEvaluation();scheduleMutter(now);
  }
  void tick(uint32_t now){
    updateClock(now);
    evaluateEvidence(now);
    const Face current=faceAt(now);
    if(moodCuePending_ && canSpeakNow() && !waking_ && presence_==Presence::Present){
      moodCuePending_=false;push(ActionType::Sound,Phrase::None,moodCue());
    }
    if(runMode_==RunMode::Daily && presence_==Presence::Present &&
       due(now,mutterAt_) && canSpeakNow() && !waking_ &&
       current!=Face::Asleep && elapsed(now,lastHumanAt_)>=timing_.mutterQuietMs){
      requestSpeech(Phrase::FocusMutter,now,true);scheduleMutter(now);
    }
  }
  Snapshot snapshot(uint32_t now) const {
    Snapshot s;s.runMode=runMode_;s.voiceMode=voiceMode_;s.presence=presence_;s.face=faceAt(now);
    s.evidence=evidence_;s.listening=listening(now);s.chatAllowed=s.listening && runMode_==RunMode::Daily;
    s.speaking=speaking_;s.awaitingTask=awaitingTask_;s.alarmActive=alarm_;s.humanTalking=humanTalking_;
    s.presenceFresh=hasPresence_ && elapsed(now,presenceAt_)<timing_.presenceStaleMs;
    s.evidenceFresh=hasEvidence_ && elapsed(now,evidenceAt_)<timing_.evidenceStaleMs;
    s.evidenceMessageFresh=receivedEvidence_ && elapsed(now,evidenceAt_)<timing_.evidenceStaleMs;
    s.inputWindowActive=inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs;
    s.inputRemainingMs=s.inputWindowActive?timing_.inputWindowMs-elapsed(now,inputAt_):0;
    s.replyPreparing=replyPreparing_;s.processing=waitingResponse_;s.mood=dailyMood_;
    s.episodeId=episode_?episodeId_:0;
    s.speechIdleMs=elapsed(now,lastVoiceAt_);s.warningLevel=warningLevel_;s.focusDemo=focusDemo_;
    s.taskVersion=taskVersion_;s.droppedActions=dropped_;
    memcpy(s.task,task_,sizeof(task_));memcpy(s.context,context_,sizeof(context_));return s;
  }
  bool popAction(Action &out){
    if(!count_)return false;
    out=queue_[head_];head_=uint8_t((head_+1)%QUEUE_SIZE);--count_;return true;
  }
  void onPresence(Presence p,uint32_t now){
    updateClock(now);const bool arrival=p==Presence::Present && lastKnownPresence_!=Presence::Present;
    presence_=p;presenceAt_=now;hasPresence_=p!=Presence::Unknown;
    if(p!=Presence::Unknown)lastKnownPresence_=p;
    if(p!=Presence::Present){
      clearMood();breakEpisode();evidence_=Evidence::Unknown;hasEvidence_=receivedEvidence_=false;
      if(p==Presence::Absent){
        humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();waking_=false;
        // An alarm remains audible even if its sleeping owner is not in view.
        if(speaking_ && !alarm_){push(ActionType::StopAudio);speaking_=false;speechReply_=false;}
      }
      return;
    }
    if(arrival){
      wakeAt_=now;waking_=true;lastHumanAt_=now;scheduleMutter(now);
      push(ActionType::Sound,Phrase::None,Cue::Wake);
      if(runMode_==RunMode::Daily && !alarm_){
        const unsigned pick=random()%4;
        if(pick<3)requestSpeech(pick==0?Phrase::Hello:pick==1?Phrase::StartWorkQuestion:Phrase::Startled,now,true);
      }
    }
  }
  void onTap(uint32_t now){
    updateClock(now);
    if(alarm_){stopAlarm(now);return;}
    openListening(now,true);
    push(ActionType::Sound,Phrase::None,Cue::Listen);
  }
  void onWake(uint32_t now){onTap(now);}
  // Hardware recording tests have their own input lifecycle, without ASR or
  // conversation side effects. Clear any prior partial interaction first.
  void cancelInput(uint32_t now){updateClock(now);humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();}
  void setHostVoicePending(bool pending){hostVoicePending_=pending;}
  bool setDailyMood(DailyMood mood,uint32_t now,bool reply){
    updateClock(now);
    if(runMode_!=RunMode::Daily || alarm_ || presence_!=Presence::Present)return false;
    if(reply && (humanTalking_ || speaking_ || (!listening(now) && !waitingResponse_)))return false;
    if(mood==DailyMood::Neutral)clearMood();
    else if(dailyMood_!=mood){dailyMood_=mood;moodUntil_=now+12000u;moodCuePending_=true;}
    if(!reply)return true;
    closeInput();waitingResponse_=false;waking_=false;lastHumanAt_=now;
    replyPreparing_=true;moodReadyFollow_=mood!=DailyMood::Neutral;
    replyReadyAt_=now+(moodReadyFollow_?330u:450u);
    moodCuePending_=false;push(ActionType::Sound,Phrase::None,moodReadyFollow_?moodCue():Cue::Listen);
    return true;
  }
  void onDoubleTap(uint32_t now){
    updateClock(now);openListening(now,true);
    setVoiceMode(voiceMode_==VoiceMode::Wake?VoiceMode::Chat:VoiceMode::Wake,now,true);
  }
  void setVoiceMode(VoiceMode mode,uint32_t now,bool announce=true){
    updateClock(now);const bool changed=voiceMode_!=mode;voiceMode_=mode;
    lastHumanAt_=now;if(mode==VoiceMode::Chat)lastVoiceAt_=now;
    if(changed){push(ActionType::ModeChanged,Phrase::None,Cue::None,mode==VoiceMode::Chat?1u:0u);
      if(announce)requestSpeech(mode==VoiceMode::Chat?Phrase::VoiceChatMode:Phrase::VoiceWakeMode,now,true);}
  }
  bool onVoiceStart(uint32_t now){
    updateClock(now);if(!listening(now))return false;
    humanTalking_=true;voiceStartAt_=now;lastVoiceAt_=lastHumanAt_=now;
    waitingResponse_=false;closeInput();waking_=false;
    // Accepted human speech is direct local evidence, unlike ambient sound levels.
    presence_=Presence::Present;lastKnownPresence_=Presence::Present;presenceAt_=now;hasPresence_=true;return true;
  }
  void onVoiceEnd(uint32_t now){
    updateClock(now);if(!humanTalking_)return;humanTalking_=false;lastVoiceAt_=lastHumanAt_=now;
    presence_=Presence::Present;lastKnownPresence_=Presence::Present;presenceAt_=now;hasPresence_=true;
    waitingResponse_=true;responseAt_=now;
  }
  void onSpeechStart(uint32_t now,bool replyAfter=true){
    updateClock(now);speaking_=true;speechAt_=now;speechReply_=replyAfter;
    humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();
  }
  void onSpeechEnd(uint32_t now,bool replyAfter=true){
    const bool shouldReply=speaking_ && speechReply_ && replyAfter;
    speaking_=false;speechReply_=false;waitingResponse_=false;replyPreparing_=false;
    if(shouldReply && presence_!=Presence::Absent && !alarm_){
      // End the short ready cue and the audio echo guard before opening the microphone.
      replyPreparing_=true;replyReadyAt_=now+450u;moodReadyFollow_=false;
      push(ActionType::Sound,Phrase::None,Cue::Listen);
    }
    updateClock(now);
  }
  bool requestSpeech(Phrase phrase,uint32_t now,bool replyAfter=true){
    (void)now;if(phrase==Phrase::None)return false;
    return push(ActionType::Speak,phrase,Cue::None,0,replyAfter);
  }
  void startFocus(const char *task,uint32_t now){
    updateClock(now);
    if(task && !emptyText(task)){setTask(task,now);return;}
    if(runMode_==RunMode::Focus && (awaitingTask_ || task_[0]))return;
    clearMood();runMode_=RunMode::Focus;awaitingTask_=true;task_[0]=0;++taskVersion_;
    resetEvaluation();push(ActionType::ModeChanged,Phrase::None,Cue::None,2);
    push(ActionType::TaskChanged);requestSpeech(Phrase::AskTask,now,true);
  }
  bool setTask(const char *task,uint32_t now){
    if(!task || emptyText(task))return false;
    char candidate[384]={};copyText(candidate,sizeof(candidate),task);
    if(!candidate[0])return false;
    updateClock(now);
    if(runMode_==RunMode::Focus && !awaitingTask_ && !strcmp(task_,candidate))return true;
    clearMood();memcpy(task_,candidate,sizeof(task_));runMode_=RunMode::Focus;awaitingTask_=false;++taskVersion_;
    resetEvaluation();lastHumanAt_=now;
    push(ActionType::TaskChanged);push(ActionType::ModeChanged,Phrase::None,Cue::None,2);
    requestSpeech(Phrase::FocusStarted,now,true);return true;
  }
  void restoreTask(const char *task){copyText(task_,sizeof(task_),task?task:"");}
  void endFocus(uint32_t now){
    updateClock(now);if(runMode_==RunMode::Daily && !awaitingTask_)return;
    runMode_=RunMode::Daily;awaitingTask_=false;++taskVersion_;
    resetEvaluation();lastHumanAt_=now;scheduleMutter(now);
    push(ActionType::ModeChanged,Phrase::None,Cue::None,3);requestSpeech(Phrase::FocusEnded,now,true);
  }
  bool setFocusDemo(bool enabled,uint32_t now){
    updateClock(now);if(runMode_!=RunMode::Focus || awaitingTask_ || alarm_)return false;
    if(focusDemo_!=enabled){resetEvaluation();focusDemo_=enabled;}return true;
  }
  void onEvidence(Evidence e,const char *context,uint32_t now){
    updateClock(now);if(runMode_!=RunMode::Focus || awaitingTask_)return;
    // Different foreground tabs can still be one continuous distraction.
    // An interruption, stale evidence, or absence breaks the episode instead.
    const Evidence old=evidence_;evidence_=e;evidenceAt_=now;hasEvidence_=e!=Evidence::Unknown;
    receivedEvidence_=true;
    copyText(context_,sizeof(context_),context && context[0]?context:"unspecified");
    if(e!=Evidence::Unrelated){
      const bool present=!alarm_ && hasPresence_ && presence_==Presence::Present;
      // A tab switch can briefly report Unknown before the new title arrives.
      // It ends motion but never counts towards five minutes of work.
      if(present && episode_ && warningLevel_==2){
        recentStop_=true;stoppedAt_=now;
      }
      breakEpisode(present);
      if(e!=Evidence::Related)recovering_=false;
      else if(present && firmHistory_ && !recovering_){recovering_=true;workAt_=now;}
    }
    if(e==Evidence::Pending && old!=Evidence::Pending &&
       (!hadHmm_ || elapsed(now,hmmAt_)>=timing_.hmmCooldownMs) && presence_==Presence::Present && !alarm_){
      push(ActionType::Sound,Phrase::None,Cue::Hmm);hmmAt_=now;hadHmm_=true;
    }
    if(e==Evidence::Unrelated){
      if(alarm_ || !hasPresence_ || presence_!=Presence::Present)return;
      if(!episode_){
        // A fresh demo relapse needs no second countdown. Only continuous
        // confirmed work clears firmHistory_ in updateClock().
        resumeNow_=firmHistory_ && (focusDemo_ || (recentStop_ && elapsed(now,stoppedAt_)<=timing_.relapseWindowMs));
        recentStop_=recovering_=false;
        episode_=true;warnedEpisode_=false;episodeAt_=now;++episodeId_;
      }
      freshForWave_=true;
    }
    evaluateEvidence(now);
  }
  // Only the hardware owner can report a completed return. No open-loop wave timer.
  void deferFocusWave(){
    if(episode_ && warningLevel_==2)freshForWave_=true;
  }
  void onFocusWaveHome(uint32_t now){
    updateClock(now);
    if(recentStop_)stoppedAt_=now;
    if(episode_ && warningLevel_==2 && evidence_==Evidence::Unrelated && !alarm_)
      repeatAtHome_=true;
  }
  void startAlarm(uint32_t now){
    updateClock(now);if(alarm_)return;clearMood();alarm_=true;speaking_=false;speechReply_=false;
    breakEpisode();
    humanTalking_=false;waitingResponse_=false;replyPreparing_=false;closeInput();
    push(ActionType::StopAudio);push(ActionType::Sound,Phrase::None,Cue::Alarm);
    // Alarms use sound and eyes only, even outside demo mode.
  }
  void stopAlarm(uint32_t now){
    (void)now;if(!alarm_)return;alarm_=false;speaking_=false;speechReply_=false;
    push(ActionType::StopAudio);
  }

 private:
  void updateClock(uint32_t now){
    if(hasPresence_ && elapsed(now,presenceAt_)>=timing_.presenceStaleMs){
      presence_=Presence::Unknown;hasPresence_=false;clearMood();breakEpisode();
    }
    if(hasEvidence_ && elapsed(now,evidenceAt_)>=timing_.evidenceStaleMs){
      evidence_=Evidence::Unknown;hasEvidence_=false;breakEpisode();
    }
    if(dailyMood_!=DailyMood::Neutral && int32_t(now-moodUntil_)>=0)clearMood();
    if(replyPreparing_ && int32_t(now-replyReadyAt_)>=0){
      if(moodReadyFollow_){
        moodReadyFollow_=false;replyReadyAt_=now+450u;push(ActionType::Sound,Phrase::None,Cue::Listen);
      }else{replyPreparing_=false;openInput(now);}
    }
    if(inputOpen_ && elapsed(now,inputAt_)>=timing_.inputWindowMs){
      closeInput();clearMood();push(ActionType::InputTimeout);
    }
    if(humanTalking_ && elapsed(now,voiceStartAt_)>=timing_.voiceWatchdogMs){
      humanTalking_=false;lastVoiceAt_=lastHumanAt_=now;waitingResponse_=false;
    }
    if(speaking_ && elapsed(now,speechAt_)>=timing_.speechWatchdogMs){
      speaking_=false;speechReply_=false;push(ActionType::StopAudio);
    }
    if(waitingResponse_ && !hostVoicePending_ && elapsed(now,responseAt_)>=timing_.responseWaitMs)waitingResponse_=false;
    if(waking_ && elapsed(now,wakeAt_)>=timing_.wakeAnimationMs)waking_=false;
    if(voiceMode_==VoiceMode::Chat && !humanTalking_ && elapsed(now,lastVoiceAt_)>=timing_.chatFallbackMs){
      voiceMode_=VoiceMode::Wake;push(ActionType::ModeChanged,Phrase::None,Cue::None,0);
    }
    if(recentStop_ && elapsed(now,stoppedAt_)>timing_.relapseWindowMs)recentStop_=false;
    if(recovering_ && elapsed(now,workAt_)>=timing_.focusRecoveryMs)
      firmHistory_=recovering_=recentStop_=false;
  }
  static constexpr uint8_t QUEUE_SIZE=32,QUESTION_SLOTS=8;
  struct Question {bool used=false;uint32_t at=0;char context[64]={};};
  static uint32_t elapsed(uint32_t now,uint32_t then){return now-then;}
  static bool due(uint32_t now,uint32_t deadline){return int32_t(now-deadline)>=0;}
  uint32_t random(){rng_^=rng_<<13;rng_^=rng_>>17;rng_^=rng_<<5;return rng_;}
  void scheduleMutter(uint32_t now){
    const uint32_t lo=timing_.mutterMinimumMs,hi=timing_.mutterMaximumMs;
    mutterAt_=now+lo+(hi>lo?random()%(hi-lo+1):0);
  }
  bool push(ActionType t,Phrase p=Phrase::None,Cue c=Cue::None,uint32_t v=0,bool reply=false){
    if(count_==QUEUE_SIZE){
      ++dropped_;if(t!=ActionType::StopAudio)return false;
      head_=uint8_t((head_+1)%QUEUE_SIZE);--count_;
    }
    Action &a=queue_[tail_];a.type=t;a.phrase=p;a.cue=c;a.value=v;a.replyAfter=reply;
    a.waveEpisode=(t==ActionType::Wave && v==1)?episodeId_:0;
    tail_=uint8_t((tail_+1)%QUEUE_SIZE);++count_;return true;
  }
  bool listening(uint32_t now) const {
    if(speaking_)return false;
    if(humanTalking_)return true;
    if(presence_==Presence::Absent)return false;
    return (waitingResponse_ && hostVoicePending_) ||
           (inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs);
  }
  void openInput(uint32_t now){inputOpen_=true;inputAt_=now;push(ActionType::InputOpened);}
  void closeInput(){if(inputOpen_){inputOpen_=false;push(ActionType::InputClosed);}}
  void openListening(uint32_t now,bool directInteraction){
    if(speaking_){push(ActionType::StopAudio);speaking_=false;speechReply_=false;}
    waitingResponse_=false;replyPreparing_=false;humanTalking_=false;lastHumanAt_=now;waking_=true;wakeAt_=now;
    if(directInteraction){presence_=Presence::Present;lastKnownPresence_=Presence::Present;presenceAt_=now;hasPresence_=true;}
    openInput(now);
  }
  bool canSpeakNow() const {return !speaking_ && !humanTalking_ && !inputOpen_ && !replyPreparing_ && !waitingResponse_ && !alarm_;}
  Face faceAt(uint32_t now) const {
    if(alarm_)return Face::Alarm;
    if(presence_==Presence::Absent)return Face::Asleep;
    if(humanTalking_)return Face::Listening;
    if(waking_ && elapsed(now,wakeAt_)<timing_.wakeAnimationMs)return Face::Waking;
    if(inputOpen_ && elapsed(now,inputAt_)<timing_.inputWindowMs)return Face::Listening;
    if(waitingResponse_)return Face::Thinking;
    if(runMode_==RunMode::Focus){
      if(presence_==Presence::Unknown)return waitingResponse_||awaitingTask_?Face::Thinking:Face::Daily;
      if(evidence_==Evidence::Unrelated && hasEvidence_){
        if(!focusDemo_ || warningLevel_>=2)return Face::Angry;
        return warningLevel_==1?Face::PlayfulAngry:Face::Suspicious;
      }
      if(evidence_==Evidence::Pending || evidence_==Evidence::Uncertain || evidence_==Evidence::Unverified)return Face::Suspicious;
      if(waitingResponse_ || awaitingTask_)return Face::Thinking;
      return Face::Daily;
    }
    if(speaking_)return Face::Happy;
    if(waitingResponse_)return Face::Thinking;
    if(presence_==Presence::Unknown)return Face::Daily;
    switch(dailyMood_){
      case DailyMood::Sleepy:return Face::Drowsy;case DailyMood::Happy:return Face::Happy;
      case DailyMood::Sad:return Face::Sad;case DailyMood::Grumpy:return Face::Grumpy;
      case DailyMood::Angry:return Face::PlayfulAngry;default:break;
    }
    const uint32_t idle=elapsed(now,lastHumanAt_);
    if(idle>=timing_.dailySleepMs)return Face::Asleep;
    if(idle>=(voiceMode_==VoiceMode::Wake?timing_.wakeDrowsyMs:timing_.chatDrowsyMs))return Face::Drowsy;
    return Face::Daily;
  }
  void clearMood(){dailyMood_=DailyMood::Neutral;moodCuePending_=false;}
  Cue moodCue()const{switch(dailyMood_){
    case DailyMood::Sleepy:return Cue::MoodSleepy;case DailyMood::Happy:return Cue::MoodHappy;
    case DailyMood::Sad:return Cue::MoodSad;case DailyMood::Grumpy:return Cue::MoodGrumpy;
    case DailyMood::Angry:return Cue::MoodAngry;default:return Cue::None;}}
  void breakEpisode(bool stillPresent=false){
    episode_=false;warnedEpisode_=false;
    resumeNow_=repeatAtHome_=freshForWave_=false;
    if(!stillPresent)recovering_=recentStop_=false;
    if(focusDemo_ || warningLevel_==2)warningLevel_=0;
  }
  void clearQuestions(){for(uint8_t i=0;i<QUESTION_SLOTS;++i)questions_[i]=Question{};}
  void resetEvaluation(){
    focusDemo_=false;evidence_=Evidence::Unknown;hasEvidence_=receivedEvidence_=false;context_[0]=0;
    breakEpisode();warningLevel_=0;firmHistory_=false;hadHmm_=false;clearQuestions();
  }
  int questionSlot(uint32_t now) const {
    int reusable=-1;
    for(uint8_t i=0;i<QUESTION_SLOTS;++i){
      if(questions_[i].used && !strcmp(questions_[i].context,context_))
        return elapsed(now,questions_[i].at)>=timing_.clarificationCooldownMs?int(i):-1;
      if(!questions_[i].used || elapsed(now,questions_[i].at)>=timing_.clarificationCooldownMs)reusable=i;
    }
    // Never evict a still-cooling context. If all slots are young, defer.
    return reusable;
  }
  void evaluateEvidence(uint32_t now){
    if(runMode_!=RunMode::Focus || awaitingTask_ || alarm_ || presence_!=Presence::Present ||
       !hasPresence_ || elapsed(now,presenceAt_)>=timing_.presenceStaleMs ||
       !hasEvidence_ || elapsed(now,evidenceAt_)>=timing_.evidenceStaleMs)return;
    if((evidence_==Evidence::Uncertain || evidence_==Evidence::Unverified) && canSpeakNow()){
      const int slot=questionSlot(now);
      if(slot>=0 && requestSpeech(Phrase::CheckRelevance,now,true)){
        questions_[slot].used=true;questions_[slot].at=now;
        memcpy(questions_[slot].context,context_,sizeof(context_));
      }
    }
    if(evidence_!=Evidence::Unrelated || !episode_)return;
    if(warningLevel_==2){
      // Every new group needs both a home acknowledgement and another
      // positive observation since the preceding gesture was requested.
      if(repeatAtHome_ && freshForWave_ && !humanTalking_ && !waitingResponse_ && !hostVoicePending_ &&
         push(ActionType::Wave,Phrase::None,Cue::None,1))repeatAtHome_=freshForWave_=false;
      if(canSpeakNow() && elapsed(now,strongAt_)>=timing_.firmWarningRepeatMs)firmWarning(now);
      return;
    }
    if(!canSpeakNow())return;
    if(firmHistory_){
      if(resumeNow_ || elapsed(now,episodeAt_)>=timing_.relapseWindowMs)firmWarning(now);
      return;
    }
    if(focusDemo_){
      if(!warnedEpisode_ && elapsed(now,episodeAt_)>=5000u){
        if(requestSpeech(Phrase::SoftWarn2,now,false)){warningLevel_=1;warnedEpisode_=true;episodeAt_=now;}
      }else if(warnedEpisode_ && warningLevel_==1 && elapsed(now,episodeAt_)>=5000u){
        firmWarning(now);
      }
      return;
    }
    if(!warnedEpisode_){
      const Phrase p=static_cast<Phrase>(static_cast<unsigned>(Phrase::SoftWarn1)+random()%3);
      if(requestSpeech(p,now,true)){warningLevel_=1;warnedEpisode_=true;episodeAt_=now;}
      return;
    }
    if(elapsed(now,episodeAt_)>=timing_.firmWarningAfterMs)firmWarning(now);
  }
  void firmWarning(uint32_t now){
    const Phrase p=focusDemo_?Phrase::DemoFirmWarn:
      static_cast<Phrase>(static_cast<unsigned>(Phrase::FirmWarn1)+random()%3);
    if(requestSpeech(p,now,!focusDemo_)){
      strongAt_=now;
      if(warningLevel_==2)return; // Speech repeats independently of the arm.
      warningLevel_=2;firmHistory_=true;freshForWave_=false;
      push(ActionType::Wave,Phrase::None,Cue::None,1);
    }
  }
  static bool space(char c){return c==' '||c=='\t'||c=='\n'||c=='\r';}
  static bool emptyText(const char *s){if(!s)return true;while(*s){if(!space(*s))return false;++s;}return true;}
  static void copyText(char *dst,size_t capacity,const char *src){
    if(!capacity)return;
    memset(dst,0,capacity);if(!src)return;
    while(space(*src))++src;
    size_t n=0;
    while(*src && n+1<capacity){
      const unsigned char b=static_cast<unsigned char>(*src);
      const size_t len=b<0x80?1:(b>=0xC2&&b<0xE0?2:(b>=0xE0&&b<0xF0?3:(b>=0xF0&&b<0xF5?4:0)));
      if(!len){++src;continue;}if(n+len>=capacity)break;
      bool valid=true;for(size_t k=1;k<len;++k){const unsigned char t=static_cast<unsigned char>(src[k]);if(!t || (t&0xC0)!=0x80){valid=false;break;}}
      if(!valid){++src;continue;}memcpy(dst+n,src,len);src+=len;n+=len;
    }
    while(n && space(dst[n-1]))--n;
    dst[n]=0;
  }
  uint32_t episodeId_=0;
  LoopySettings::Timing timing_;
  RunMode runMode_=RunMode::Daily;VoiceMode voiceMode_=VoiceMode::Wake;
  Presence presence_=Presence::Unknown,lastKnownPresence_=Presence::Unknown;Evidence evidence_=Evidence::Unknown;
  char task_[384]={},context_[64]={};uint32_t taskVersion_=0;
  Action queue_[QUEUE_SIZE];uint8_t head_=0,tail_=0,count_=0;uint32_t dropped_=0;
  Question questions_[QUESTION_SLOTS];uint32_t rng_=1,mutterAt_=0;
  bool hasPresence_=false,hasEvidence_=false,receivedEvidence_=false,inputOpen_=false,speaking_=false,speechReply_=false;
  bool humanTalking_=false,awaitingTask_=false,alarm_=false,waking_=false,waitingResponse_=false;
  bool replyPreparing_=false,hostVoicePending_=false,moodCuePending_=false,moodReadyFollow_=false;
  uint32_t replyReadyAt_=0,moodUntil_=0;DailyMood dailyMood_=DailyMood::Neutral;
  bool episode_=false,warnedEpisode_=false,hadHmm_=false;
  bool firmHistory_=false,recovering_=false,recentStop_=false,resumeNow_=false;
  bool repeatAtHome_=false,freshForWave_=false;
  uint8_t warningLevel_=0;bool focusDemo_=false;
  uint32_t presenceAt_=0,evidenceAt_=0,inputAt_=0,lastHumanAt_=0,lastVoiceAt_=0,wakeAt_=0;
  uint32_t voiceStartAt_=0,speechAt_=0,responseAt_=0,episodeAt_=0,strongAt_=0,stoppedAt_=0,workAt_=0,hmmAt_=0;
};
}
