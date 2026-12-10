#pragma once
#include <stdint.h>
#include <math.h>
#include "LoopyTypes.h"

// Portable sound renderer, also used by the host WAV verification tool.
namespace LoopyAudio {
constexpr uint32_t SAMPLE_RATE=16000;
inline float audioClamp(float x,float lo,float hi){return x<lo?lo:x>hi?hi:x;}
inline int16_t decodeMuLaw(uint8_t u){
 u=uint8_t(~u);int t=((u&15)<<3)+132;t<<=(u&0x70)>>4;
 return int16_t((u&0x80)?132-t:t-132);
}
class Synth {
 public:
  void setPurr(bool b){purrTarget_=b?1.0f:0.0f;}
  void setAlarm(bool b){alarmTarget_=b?1.0f:0.0f;if(b&&!alarmOn_)alarmFrame_=0;alarmOn_=b;}
  void cue(Loopy::Cue c){cue_=c;cueFrame_=0;}
  bool cueActive() const {return cue_!=Loopy::Cue::None;}
  bool purrAudible()const{return purrGain_>.001f;}
  bool alarmAudible()const{return alarmGain_>.001f;}
  float next(bool speech){
   constexpr float tau=6.28318530718f;
   const float dt=1.0f/SAMPLE_RATE;
   purrGain_+=(purrTarget_-purrGain_)*.00125f;
   alarmGain_+=(alarmTarget_-alarmGain_)*.002f;
   float out=0;
   if(purrGain_>.0001f){
    // Audible harmonics carry a roughly 27 Hz pulse through a small speaker.
    // A 3.4-second inhale/exhale envelope and filtered noise avoid a pure buzz.
    const float breath=.53f+.47f*sinf(tau*breathPhase_);
    const float wobble=.30f*sinf(tau*breathPhase_);
    purrPhase_+=(27.2f+wobble)*dt;purrPhase_-=floorf(purrPhase_);
    carrierPhase_+=139.0f*dt;carrierPhase_-=floorf(carrierPhase_);
    breathPhase_+=(1.0f/3.4f)*dt;breathPhase_-=floorf(breathPhase_);
    rng_^=rng_<<13;rng_^=rng_>>17;rng_^=rng_<<5;
    const float white=float(int32_t(rng_))/2147483648.0f;
    noise_+=.075f*(white-noise_);
    const float pulse=.14f+.86f*powf(.5f+.5f*sinf(tau*purrPhase_),3.0f);
    const float body=.60f*sinf(tau*carrierPhase_)+.25f*sinf(tau*carrierPhase_*2)+.15f*noise_*5;
    out+=680.0f*purrGain_*(.24f+.76f*breath)*pulse*body;
   }
   if(alarmGain_>.0001f){
    static const float notes[]={523.25f,659.25f,783.99f,659.25f,587.33f,698.46f,880.0f,0};
    const uint32_t slot=alarmFrame_/4000u;
    const uint32_t in=alarmFrame_%4000u;
    const float hz=notes[slot%8];
    const float env=audioClamp(float(in)/160,0,1)*audioClamp(float(3100-int(in))/420,0,1);
    alarmPhase_+=hz*dt;alarmPhase_-=floorf(alarmPhase_);
    out+=(speech?700.0f:1800.0f)*alarmGain_*env*sinf(tau*alarmPhase_);
    ++alarmFrame_;
   }
   if(cue_!=Loopy::Cue::None){
    const float t=float(cueFrame_)/SAMPLE_RATE;
    float duration=.25f,hz=600,amp=1800;
    switch(cue_){
     case Loopy::Cue::Wake:duration=.36f;hz=260+850*t;break;
     case Loopy::Cue::Hmm:duration=.43f;hz=155+80*t; amp=1250;break;
     case Loopy::Cue::SoftWarning:duration=.30f;hz=420;break;
     case Loopy::Cue::FirmWarning:duration=.43f;hz=t<.21f?360:270;break;
     case Loopy::Cue::Listen:duration=.12f;hz=t<.06f?760:1080; amp=1700;break;
     case Loopy::Cue::ReplyTimeout:duration=.18f;hz=t<.09f?675:440; amp=1450;break;
     case Loopy::Cue::MoodSleepy:duration=.28f;hz=465-330*t; amp=1250;break;
     case Loopy::Cue::MoodHappy:duration=.23f;hz=t<.07f?560:t<.14f?745:940; amp=1600;break;
     case Loopy::Cue::MoodSad:duration=.32f;hz=445-410*t+26*sinf(55*t); amp=t>.13f&&t<.17f?0:1400;break;
     case Loopy::Cue::MoodGrumpy:duration=.19f;hz=275+40*sinf(38*t); amp=1400;break;
     case Loopy::Cue::MoodAngry:duration=.24f;hz=t<.11f?430:330; amp=t>.095f&&t<.13f?0:1650;break;
     case Loopy::Cue::Confirm:duration=.19f;hz=t<.095f?660:880;break;
     default:duration=.08f;hz=440;break;
    }
    const float env=audioClamp(t/.025f,0,1)*audioClamp((duration-t)/.055f,0,1);
    cuePhase_+=hz*dt;cuePhase_-=floorf(cuePhase_);
    float v=sinf(tau*cuePhase_);
    if(cue_==Loopy::Cue::Hmm)v=.65f*v+.25f*sinf(tau*cuePhase_*2)+.1f*sinf(tau*cuePhase_*3);
    out+=amp*env*v;
    if(++cueFrame_>=uint32_t(duration*SAMPLE_RATE))cue_=Loopy::Cue::None;
   }
   return out;
  }
 private:
  float purrTarget_=0,purrGain_=0,alarmTarget_=0,alarmGain_=0;
  float purrPhase_=0,carrierPhase_=0,breathPhase_=0,noise_=0,alarmPhase_=0,cuePhase_=0;
  uint32_t rng_=0x5a17b21u,alarmFrame_=0,cueFrame_=0;
  bool alarmOn_=false;
  Loopy::Cue cue_=Loopy::Cue::None;
};
}
