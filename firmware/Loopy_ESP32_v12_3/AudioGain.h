#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>

// Portable digital gain. Linear for ordinary speech, a smooth monotonic knee for
// loud peaks, and no int16 wraparound. It is not microphone sensitivity or VAD.
namespace LoopyAudio {
constexpr uint16_t DEFAULT_SPEAKER_GAIN_PERCENT=300;
constexpr uint16_t DEFAULT_MIC_GAIN_PERCENT=800;
constexpr uint16_t MAX_SPEAKER_GAIN_PERCENT=500;
constexpr uint16_t MAX_MIC_GAIN_PERCENT=3200;
constexpr float GAIN_KNEE=24000.0f,GAIN_CEILING=32000.0f;
struct GainBlockStats {uint32_t rms=0,peak=0,limitedSamples=0;};
inline int16_t gainedSample(float raw,uint16_t percent,uint32_t* limited=nullptr){
 const float x=raw*(float(percent)*.01f);
 if(!isfinite(x))return 0;
 const float a=fabsf(x);
 float out=a;
 if(a>GAIN_KNEE){
  if(limited)++*limited;
  const float extra=a-GAIN_KNEE,room=GAIN_CEILING-GAIN_KNEE;
  out=GAIN_KNEE+room*(extra/(room+extra));
 }
 if(out>GAIN_CEILING)out=GAIN_CEILING;
 return int16_t(x<0?-out:out);
}
inline GainBlockStats applyGain(const int16_t* src,int16_t* dst,size_t count,uint16_t percent){
 GainBlockStats stats;
 if(!src||!dst||!count)return stats;
 uint64_t power=0;
 for(size_t i=0;i<count;++i){
  const int16_t sample=gainedSample(src[i],percent,&stats.limitedSamples);
  dst[i]=sample;
  const int32_t v=sample;
  const uint32_t a=v<0?uint32_t(-v):uint32_t(v);
  if(a>stats.peak)stats.peak=a;
  power+=int64_t(v)*v;
 }
 stats.rms=uint32_t(sqrt(double(power)/count));
 return stats;
}
}
