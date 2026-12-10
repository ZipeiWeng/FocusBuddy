#pragma once
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

// Streaming, local DSP at 16 kHz. This reduces stationary noise; it is not a
// source separator and does not identify a speaker. All scratch arrays are
// members so the audio task does not allocate an FFT on its small stack.
namespace LoopyAudio {
enum class DenoiseMode:uint8_t {Off=0,Filter=1,Denoise=2};
inline const char* denoiseModeName(DenoiseMode m){
 return m==DenoiseMode::Off?"off":m==DenoiseMode::Filter?"filter":"denoise";
}
struct NoiseReducerStats {
 uint32_t filteredInputRms=0,cleanRms=0,framesLearned=0,noiseLearningSamples=0;
 bool noiseProfileReady=false;
 uint16_t latencySamples=256;
};
class NoiseReducer {
 public:
 static constexpr unsigned SampleRate=16000,Size=256,Hop=128,Bins=129;
 static constexpr unsigned LatencySamples=256,ProfileFrames=64;
 static constexpr float HighPassHz=120.0f,LowPassHz=6500.0f;
 private:
 struct Biquad {
  float b0=1,b1=0,b2=0,a1=0,a2=0,z1=0,z2=0;
  void reset(){z1=z2=0;}
  void configure(float hz,bool high){
   const float k=tanf(3.14159265358979323846f*hz/SampleRate);
   const float n=1.0f/(1.0f+1.4142135623730951f*k+k*k);
   b0=high?n:k*k*n;b1=high?-2.0f*b0:2.0f*b0;b2=b0;
   a1=2.0f*(k*k-1.0f)*n;a2=(1.0f-1.4142135623730951f*k+k*k)*n;
   reset();
  }
  float process(float x){const float y=b0*x+z1;z1=b1*x-a1*y+z2;z2=b2*x-a2*y;return y;}
 } high_,low_;
 DenoiseMode mode_=DenoiseMode::Denoise;
 NoiseReducerStats stats_{};
 float history_[Size]{},window_[Size]{},re_[Size]{},im_[Size]{};
 float overlap_[Hop]{},queue_[Hop]{};
 float twiddleCos_[Hop]{},twiddleSin_[Hop]{};
 float noisePower_[Bins]{},power_[Bins]{},target_[Bins]{},gain_[Bins]{};
 int16_t rawDelay_[LatencySamples]{},filterDelay_[LatencySamples]{};
 uint8_t bitReverse_[Size]{};
 unsigned historyAt_=0,hopAt_=0,queueAt_=0,queueCount_=0,delayAt_=0;
 unsigned quietSamples_=0,speechHold_=0;
 bool firstFrame_=true;
 static int16_t pcm(float value){
  if(!isfinite(value))return 0;
  if(value>=32767.0f)return 32767;
  if(value<=-32768.0f)return -32768;
  return int16_t(lroundf(value));
 }
 static void increment(uint32_t& x){if(x<UINT32_MAX)++x;}
 void fft(bool inverse){
  for(unsigned i=0;i<Size;++i){const unsigned j=bitReverse_[i];if(j>i){
   float a=re_[i];re_[i]=re_[j];re_[j]=a;a=im_[i];im_[i]=im_[j];im_[j]=a;
  }}
  for(unsigned length=2;length<=Size;length<<=1){
   const unsigned half=length>>1,step=Size/length;
   for(unsigned begin=0;begin<Size;begin+=length){
    for(unsigned j=0;j<half;++j){
     const unsigned a=begin+j,b=a+half,k=j*step;
     const float c=twiddleCos_[k],s=inverse?-twiddleSin_[k]:twiddleSin_[k];
     const float real=c*re_[b]-s*im_[b],imag=c*im_[b]+s*re_[b];
     re_[b]=re_[a]-real;im_[b]=im_[a]-imag;re_[a]+=real;im_[a]+=imag;
    }
   }
  }
  if(inverse)for(unsigned i=0;i<Size;++i){re_[i]/=Size;im_[i]/=Size;}
 }
 void frame(){
  for(unsigned i=0;i<Size;++i){re_[i]=history_[(historyAt_+i)%Size]*window_[i];im_[i]=0;}
  fft(false);
  for(unsigned k=0;k<Bins;++k)power_[k]=re_[k]*re_[k]+im_[k]*im_[k];
  // The complete analysis window must have been approved for learning. A
  // short VAD hold protects the ends of words and windows spanning speech.
  const bool mayLearn=quietSamples_>=Size&&speechHold_==0;
  if(mayLearn){
   increment(stats_.framesLearned);
   const float alpha=stats_.framesLearned<=ProfileFrames?1.0f/float(stats_.framesLearned):0.015f;
   for(unsigned k=0;k<Bins;++k)noisePower_[k]+=alpha*(power_[k]-noisePower_[k]);
  }
  stats_.noiseProfileReady=stats_.framesLearned>=ProfileFrames;
  const bool suppress=mode_==DenoiseMode::Denoise&&stats_.noiseProfileReady;
  const float floorGain=speechHold_?0.45f:0.35f;
  for(unsigned k=0;k<Bins;++k){
   // Mild oversubtraction plus a nonzero floor avoids hard gating consonants.
   const float residual=1.0f-1.10f*noisePower_[k]/fmaxf(power_[k],1.0f);
   target_[k]=suppress?sqrtf(fmaxf(floorGain*floorGain,fminf(1.0f,residual))):1.0f;
  }
  for(unsigned k=0;k<Bins;++k){
   const float neighboring=(target_[k?k-1:k]+2.0f*target_[k]+target_[k+1<Bins?k+1:k])*0.25f;
   const float alpha=neighboring>gain_[k]?0.75f:0.15f;
   gain_[k]+=alpha*(neighboring-gain_[k]);
   const float g=suppress?gain_[k]:1.0f;
   re_[k]*=g;im_[k]*=g;
   if(k&&k<Size/2){re_[Size-k]*=g;im_[Size-k]*=g;}
  }
  fft(true);
  for(unsigned i=0;i<Hop;++i){
   const float sample=overlap_[i]+re_[i]*window_[i];
   overlap_[i]=re_[i+Hop]*window_[i+Hop];
   if(!firstFrame_)queue_[i]=sample;
  }
  if(firstFrame_)firstFrame_=false;
  else {queueAt_=0;queueCount_=Hop;}
 }
 public:
 NoiseReducer(){
  high_.configure(HighPassHz,true);low_.configure(LowPassHz,false);
  for(unsigned i=0;i<Size;++i){
   window_[i]=sinf(3.14159265358979323846f*float(i)/Size);
   unsigned in=i,reverse=0;for(unsigned b=0;b<8;++b){reverse=(reverse<<1)|(in&1u);in>>=1;}
   bitReverse_[i]=uint8_t(reverse);
  }
  for(unsigned i=0;i<Hop;++i){
   const float angle=-6.28318530717958647692f*float(i)/Size;
   twiddleCos_[i]=cosf(angle);twiddleSin_[i]=sinf(angle);
  }
  reset();
 }
 void setMode(DenoiseMode mode){mode_=uint8_t(mode)<=2?mode:DenoiseMode::Denoise;}
 DenoiseMode mode()const{return mode_;}
 NoiseReducerStats stats()const{return stats_;}
 void resetNoiseProfile(){
  memset(noisePower_,0,sizeof(noisePower_));
  for(unsigned i=0;i<Bins;++i)gain_[i]=1.0f;
  stats_.framesLearned=stats_.noiseLearningSamples=0;stats_.noiseProfileReady=false;
  quietSamples_=speechHold_=0;
 }
 void reset(){
  memset(history_,0,sizeof(history_));memset(overlap_,0,sizeof(overlap_));memset(queue_,0,sizeof(queue_));
  memset(rawDelay_,0,sizeof(rawDelay_));memset(filterDelay_,0,sizeof(filterDelay_));
  historyAt_=hopAt_=queueAt_=queueCount_=delayAt_=0;firstFrame_=true;
  high_.reset();low_.reset();stats_=NoiseReducerStats{};resetNoiseProfile();
 }
 // Uniform 256-sample delay in every mode. alignedRaw and clean refer to the
 // same input timeline. Off is bit-exact identity after that delay.
 // speech is an external VAD decision, not an inference by this filter.
 // learnNoise must be false for own playback, uncertain input, or held speech.
 void processBlock(const int16_t* input,int16_t* clean,int16_t* alignedRaw,
                   size_t n,bool speech,bool learnNoise){
  if(!input||!clean||!alignedRaw||!n)return;
  double filteredPower=0,cleanPower=0;
  for(size_t i=0;i<n;++i){
   const int16_t original=input[i];
   const int16_t raw=rawDelay_[delayAt_],filteredDelayed=filterDelay_[delayAt_];
   const float filtered=low_.process(high_.process(float(original)));
   filteredPower+=double(filtered)*filtered;
   rawDelay_[delayAt_]=original;filterDelay_[delayAt_]=pcm(filtered);delayAt_=(delayAt_+1)%LatencySamples;
   // Pop before producing the next FFT block: 256, rather than255, samples.
   float processed=0;if(queueCount_){processed=queue_[queueAt_++];--queueCount_;}
   const int16_t value=mode_==DenoiseMode::Off?raw:mode_==DenoiseMode::Filter?filteredDelayed:pcm(processed);
   alignedRaw[i]=raw;clean[i]=value;cleanPower+=double(value)*value;
   if(speech){speechHold_=SampleRate*150u/1000u;quietSamples_=0;}
   else {
    if(speechHold_)--speechHold_;
    if(learnNoise){if(quietSamples_<Size)++quietSamples_;if(!speechHold_)increment(stats_.noiseLearningSamples);}
    else quietSamples_=0;
   }
   history_[historyAt_]=filtered;historyAt_=(historyAt_+1)%Size;
   if(++hopAt_==Hop){hopAt_=0;frame();}
  }
  stats_.filteredInputRms=uint32_t(sqrt(filteredPower/n));stats_.cleanRms=uint32_t(sqrt(cleanPower/n));
 }
};
}
