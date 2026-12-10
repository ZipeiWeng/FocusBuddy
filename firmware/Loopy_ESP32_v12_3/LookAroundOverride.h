#pragma once
#include <stdint.h>
#include "Expression.h"
#include "FirstVideoBehaviors.h"

namespace FocusBuddyEyes {
// Explicit display test: 120ms entry + the complete 97-frame source at 1x.
// It owns no SPI, does not mutate the ambient Motion, and never repeats itself.
class LookAroundOverride {
 public:
  static constexpr uint32_t EntryMs=120;
  static constexpr uint32_t MaximumMs=4500;
  bool start(uint32_t now,const ExpressionVisual& from){
    if(active_)return false;
    active_=true;startedAt_=now;from_=shown_=from;lastIndex_=-1;armed_=true;++starts_;
    update(now);return true;
  }
  bool update(uint32_t now){
    if(!active_)return false;
    elapsed_=uint32_t(now-startedAt_);
    const uint32_t sourceMs=elapsed_>EntryMs?elapsed_-EntryMs:0;
    if(elapsed_>=EntryMs){
      const unsigned last=referenceIndex(FIRST_FULL_SCAN,sourceMs);
      for(int i=lastIndex_+1;i<=int(last);++i){
        const float c=FIRST_FULL_SCAN.samples[i].closure;
        if(c<=0.15f)armed_=true;
        if(armed_&&c>=0.35f){++blinks_;armed_=false;}
      }
      lastIndex_=int(last);
    }
    sample_=sampleReference(FIRST_FULL_SCAN,sourceMs);
    ExpressionVisual target=Expression::neutral();target.eye=stateOf(sample_);
    shown_=elapsed_<EntryMs?Expression::blendVisual(from_,target,smooth(float(elapsed_)/EntryMs)):target;
    if(elapsed_>=EntryMs+referenceDurationMs(FIRST_FULL_SCAN)||elapsed_>=MaximumMs)active_=false;
    return active_;
  }
  void cancel(){active_=false;}
  bool active()const{return active_;}
  bool sourceActive()const{return active_&&elapsed_>=EntryMs;}
  uint32_t starts()const{return starts_;}
  uint32_t blinkCount()const{return blinks_;}
  uint16_t sourceFrame()const{return sourceActive()?FIRST_FULL_SCAN.sourceStartFrame+referenceIndex(FIRST_FULL_SCAN,elapsed_-EntryMs):UINT16_MAX;}
  const ExpressionVisual &visual()const{return shown_;}
  const ReferenceSample &sample()const{return sample_;}
 private:
  static EyeState stateOf(const ReferenceSample&s){
    const float r=EyeConfig::IRIS_RADIUS,c=clampf(s.closure,0,1);
    float lid=CENTER-r+2*r*c-LID_CURVE;
    if(c<=0)lid=CENTER-r-LID_CURVE-2;
    if(c>=1)lid=CENTER+r+2;
    return {CENTER+r*s.x,CENTER+r*s.y,r*s.rx,r*s.ry,lid};
  }
  bool active_=false,armed_=true;
  uint32_t startedAt_=0,elapsed_=0,starts_=0,blinks_=0;
  int lastIndex_=-1;
  ExpressionVisual from_=Expression::neutral(),shown_=from_;
  ReferenceSample sample_=SECOND_NEUTRAL;
};
static_assert(FIRST_FULL_SCAN.count==97&&FIRST_FULL_SCAN.fps==30,"Full look-around requires the audited 97-frame, 30fps source.");
}
