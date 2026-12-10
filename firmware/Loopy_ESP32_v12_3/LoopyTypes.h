#pragma once
#include <stdint.h>
namespace Loopy {
enum class RunMode:uint8_t {Daily,Focus};
enum class VoiceMode:uint8_t {Wake,Chat};
enum class Presence:uint8_t {Unknown,Present,Absent};
enum class Face:uint8_t {Daily,Drowsy,Asleep,Waking,Listening,Thinking,Suspicious,Angry,Happy,Alarm,Sad,Grumpy,PlayfulAngry};
enum class DailyMood:uint8_t {Neutral,Sleepy,Happy,Sad,Grumpy,Angry};
constexpr bool validFace(Face face){return uint8_t(face)<=uint8_t(Face::PlayfulAngry);}
constexpr Face waveDisplayFace(Face normal,bool waving,bool playful){
 return waving?(playful?Face::PlayfulAngry:Face::Angry):normal;
}
enum class Cue:uint8_t {None,Purr,Wake,Hmm,SoftWarning,FirmWarning,Alarm,Listen,Confirm,ReplyTimeout,MoodSleepy,MoodHappy,MoodSad,MoodGrumpy,MoodAngry};
enum class Phrase:uint8_t {
 None,Hello,StartWorkQuestion,Startled,AskTask,FocusStarted,FocusEnded,
 CheckRelevance,SoftWarn1,SoftWarn2,SoftWarn3,FirmWarn1,FirmWarn2,FirmWarn3,
 AlarmWake,AlarmMeeting,AlarmGeneric,FocusMutter,GoodNight,LateWork,
 PreviousTask,VoiceWakeMode,VoiceChatMode,TimerSet,DemoFirmWarn
};
inline const char *phraseText(Phrase p) {
 switch(p) {
 case Phrase::Hello:return "你来啦";
 case Phrase::StartWorkQuestion:return "要开始工作了吗";
 case Phrase::Startled:return "呼，吓我一跳";
 case Phrase::AskTask:return "打算干什么呢";
 case Phrase::FocusStarted:return "好，那我们开始专注吧";
 case Phrase::FocusEnded:return "辛苦啦，休息一下吧";
 case Phrase::CheckRelevance:return "这个也和工作有关吗";
 case Phrase::SoftWarn1:return "喂，你在干嘛呀";
 case Phrase::SoftWarn2:return "好好工作啦";
 case Phrase::SoftWarn3:return "不可以分心哦";
 case Phrase::DemoFirmWarn:return "Go to work!";
 case Phrase::FirmWarn1:return "快去工作";
 case Phrase::FirmWarn2:return "分心是不可以的";
 case Phrase::FirmWarn3:return "喂，回到任务啦";
 case Phrase::AlarmWake:return "起来啦，起来啦";
 case Phrase::AlarmMeeting:return "十分钟后有个会，别忘了哦";
 case Phrase::AlarmGeneric:return "时间到啦，别忘了你的安排";
 case Phrase::FocusMutter:return "专注，专注";
 case Phrase::GoodNight:return "那我先眯一会儿";
 case Phrase::LateWork:return "已经很晚啦，注意身体，早点休息哦";
 case Phrase::PreviousTask:return "之前的工作做得怎么样啦";
 case Phrase::VoiceWakeMode:return "已切换到唤醒模式";
 case Phrase::VoiceChatMode:return "好呀，我们聊聊吧";
 case Phrase::TimerSet:return "好的，已经帮你记下啦";
 default:return "";
 }
}
inline const char* faceName(Face f){switch(f){case Face::Daily:return "daily";case Face::Drowsy:return "drowsy";case Face::Asleep:return "asleep";case Face::Waking:return "waking";case Face::Listening:return "listening";case Face::Thinking:return "thinking";case Face::Suspicious:return "suspicious";case Face::Angry:return "angry";case Face::Happy:return "happy";case Face::Alarm:return "alarm";case Face::Sad:return "sad";case Face::Grumpy:return "grumpy";case Face::PlayfulAngry:return "angry";}return "daily";}
inline const char *moodName(DailyMood mood){switch(mood){
 case DailyMood::Sleepy:return "sleepy";case DailyMood::Happy:return "happy";
 case DailyMood::Sad:return "sad";case DailyMood::Grumpy:return "grumpy";
 case DailyMood::Angry:return "angry";default:return "neutral";}}
}
