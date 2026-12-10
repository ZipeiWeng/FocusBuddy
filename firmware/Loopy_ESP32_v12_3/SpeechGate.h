#pragma once
#include <string.h>
#include "LoopyState.h"
namespace Loopy {
enum class SpeechPurpose:uint8_t {Fixed,Chat,Clarification,Control,Alarm};
struct SpeechContext {
 uint32_t countdownId=0;
 uint32_t taskRevision=0,episodeId=0;RunMode runMode=RunMode::Daily;Phrase phrase=Phrase::None;
 SpeechPurpose purpose=SpeechPurpose::Fixed;bool reply=false;char context[64]={};
};
inline SpeechContext speechContext(const Snapshot&s,Phrase p,bool reply,SpeechPurpose purpose=SpeechPurpose::Fixed){
 SpeechContext c;c.taskRevision=s.taskVersion;c.episodeId=s.episodeId;c.runMode=s.runMode;c.phrase=p;c.reply=reply;c.purpose=purpose;memcpy(c.context,s.context,sizeof(c.context));return c;
}
inline bool speechStillRelevant(const SpeechContext&c,const Snapshot&s,bool started=false){
 if(c.purpose==SpeechPurpose::Alarm)return s.alarmActive;
 if(c.taskRevision!=s.taskVersion||c.runMode!=s.runMode)return false;
 if(c.purpose==SpeechPurpose::Control)return true;
 if(s.presence==Presence::Absent)return false;
 if(c.purpose==SpeechPurpose::Chat)return s.runMode==RunMode::Daily&&!s.alarmActive;
 if(c.purpose==SpeechPurpose::Clarification)return s.runMode==RunMode::Focus&&!s.awaitingTask&&!s.alarmActive&&s.evidenceFresh&&
   (s.evidence==Evidence::Uncertain||s.evidence==Evidence::Unverified)&&strcmp(c.context,s.context)==0;
 if(s.alarmActive)return false;
 switch(c.phrase){
  case Phrase::Hello:case Phrase::StartWorkQuestion:case Phrase::Startled:
  case Phrase::FocusMutter:case Phrase::LateWork:case Phrase::PreviousTask:
   return s.runMode==RunMode::Daily&&s.presence==Presence::Present;
  case Phrase::AskTask:return s.runMode==RunMode::Focus&&s.awaitingTask;
  case Phrase::FocusStarted:return s.runMode==RunMode::Focus&&!s.awaitingTask;
  case Phrase::FocusEnded:return s.runMode==RunMode::Daily;
  case Phrase::CheckRelevance:return s.runMode==RunMode::Focus&&s.evidenceFresh&&
    (s.evidence==Evidence::Uncertain||s.evidence==Evidence::Unverified)&&strcmp(c.context,s.context)==0;
  case Phrase::SoftWarn1:case Phrase::SoftWarn2:case Phrase::SoftWarn3:
  case Phrase::FirmWarn1:case Phrase::FirmWarn2:case Phrase::FirmWarn3:case Phrase::DemoFirmWarn:
   if(s.runMode!=RunMode::Focus||s.presence!=Presence::Present||!s.presenceFresh)return false;
   // Only finish a sentence that actually started. Reclassification still
   // stops the gesture immediately and invalidates any waiting warnings.
   if(started)return true;
   return s.evidenceFresh&&s.evidence==Evidence::Unrelated&&
          (s.focusDemo?(c.episodeId!=0&&c.episodeId==s.episodeId):strcmp(c.context,s.context)==0);
  case Phrase::VoiceWakeMode:return s.voiceMode==VoiceMode::Wake;
  case Phrase::VoiceChatMode:return s.voiceMode==VoiceMode::Chat;
  default:return true;
 }
}
}
