#pragma once
#include <stdint.h>
#include <stddef.h>
#include "src/vad/webrtc/common_audio/vad/include/webrtc_vad.h"
#include "src/vad/webrtc/common_audio/vad/vad_core.h"

// Actual WebRTC statistical speech/non-speech detector. It does not identify a
// speaker, recognise words, return a calibrated probability, or remove noise.
// Storage belongs to the audio task: no frame allocation and no shared model.
namespace LoopyAudio {
class SpeechDetector {
 VadInstT storage_{};
 bool ready_=false;
 uint8_t mode_=2;
 uint32_t errors_=0;
 VadInst* handle(){return reinterpret_cast<VadInst*>(&storage_);}
public:
 static constexpr unsigned Rate=16000,FrameSamples=160;
 bool begin(uint8_t mode=2){
  if(mode>3){ready_=false;return false;}
  WebRtcSpl_Init();mode_=mode;
  ready_=WebRtcVad_Init(handle())==0 && WebRtcVad_set_mode(handle(),mode)==0;
  return ready_;
 }
 bool reset(){return begin(mode_);}
 bool setMode(uint8_t mode){
  if(mode>3)return false;
  if(!ready_)return begin(mode);
  if(WebRtcVad_set_mode(handle(),mode)!=0)return false;
  mode_=mode;return true;
 }
 int process(const int16_t* samples,size_t count){
  if(!ready_||!samples||count!=FrameSamples){++errors_;return -1;}
  const int result=WebRtcVad_Process(handle(),Rate,samples,count);
  if(result<0)++errors_;
  return result;
 }
 bool ready()const{return ready_;}
 uint8_t mode()const{return mode_;}
 uint32_t errors()const{return errors_;}
 static size_t stateBytes(){return sizeof(VadInstT);}
};
}
