#pragma once
#include <stdint.h>
#include <math.h>
#include "EyeRenderer.h"
#include "CommonBehaviorTypes.h"
#include "SecondVideoDaily.h"
#include "FirstVideoBehaviors.h"
#include "SecondVideoBehaviors.h"
#include "BehaviorTuning.h"

namespace FocusBuddyEyes {
static_assert(DAILY_ENTRY_COUNT>0 && DAILY_ENTRY_COUNT<=32,"1..32 daily clips required");
static_assert(ACCENT_ENTRY_COUNT>0 && ACCENT_ENTRY_COUNT<=32,"1..32 accent clips required");

// Reference-based behavior repertoire. The two source pools are blended into
// ongoing behavior; clips are not mirrored, rotated, time-scaled, or replayed
// in a fixed loop. Only transitions, pauses, choices and multi-blink grouping
// are authored. One logical event clock keeps skipped render frames on time.
class Motion {
 public:
  void reset(uint32_t now,uint32_t seed) {
    initialized_=true;mode_=0;lastUpdate_=now;
    gazeRng_=seed?seed:0xA341316Cu;blinkRng_=gazeRng_^0xC8013EA4u;
    if(!blinkRng_)blinkRng_=0x6B404FC8u;
    blinks_=arcs_=multiGroups_=autoAccents_=manualAccents_=clipSerial_=0;
    usedDaily_=usedAccent_=0;lastDaily_=lastAccent_=255;lastFamily_=255;
    active_=nullptr;stage_=HOLD;stageStart_=now;gaze_=held_=output_=SECOND_NEUTRAL;
    stageEnd_=now+range(BehaviorTuning::INITIAL_HOLD);
    nextAccent_=now+range(BehaviorTuning::FIRST_ACCENT_WAIT);
    blinkStage_=WAIT;blinkDeadline_=now+range(BehaviorTuning::INITIAL_BLINK_WAIT,true);
    blinkClosure_=0;groupCount_=groupIndex_=0;pendingBlink_=0;pendingSlow_=false;
    pendingManual_=false;
    firstAccentPending_=true;manual_=false;lastBlinkGap_=0;
  }

  void update(uint32_t now) {
    if(!initialized_){reset(now,0xA341316Cu);return;}
    if(uint32_t(now-lastUpdate_)>BehaviorTuning::LONG_GAP_MS){recover(now);return;}
    lastUpdate_=now;
    // Process deadlines chronologically so 1ms vs slower redraws select the
    // same clips and blink intervals. No delays or heap allocation are used.
    for(unsigned events=0;events<64;++events){
      const bool blinkAllowed=!ownsEyelids();
      const bool blinkFirst=blinkAllowed && !before(stageEnd_,blinkDeadline_);
      const uint32_t at=blinkFirst?blinkDeadline_:stageEnd_;
      if(!reached(now,at))break;
      evaluateGaze(at);
      if(blinkFirst)onBlinkDeadline(at);else onStageDeadline(at);
    }
    evaluateGaze(now);evaluateBlink(now);compose();
  }

  void setMode(uint8_t mode,uint32_t now){if(mode>2)return;update(now);mode_=mode;}

  void triggerLookAround(uint32_t now) {
    update(now);
    if(isManualSequence())return;
    if(stage_!=HOLD){pendingManual_=true;return;}
    beginManualScan(now);
  }
  void triggerArc(uint32_t now,bool /*half*/){triggerLookAround(now);}

  void triggerBlink(uint32_t now,uint8_t count=1) {
    update(now);if(count<1)count=1;if(count>3)count=3;
    if(ownsEyelids()){pendingBlink_=count;pendingSlow_=false;return;}
    if(blinkStage_==WAIT)beginGroup(now,count,false);
    evaluateBlink(now);compose();
  }
  void triggerSlowBlink(uint32_t now) {
    update(now);
    if(ownsEyelids()){pendingBlink_=1;pendingSlow_=true;return;}
    if(blinkStage_==WAIT)beginGroup(now,1,true);
    evaluateBlink(now);compose();
  }

 private:
  void beginManualScan(uint32_t now) {
    int selected=-1;
    // A button named look-around always receives a complete multi-direction
    // passage, never a random 0.6s single glance. Prefer the real full scan.
    for(unsigned i=0;i<ACCENT_ENTRY_COUNT;++i)
      if(valid(ACCENT_ENTRIES[i]) && ACCENT_ENTRIES[i].family==FAMILY_SCAN){selected=int(i);break;}
    if(selected<0)selected=selectAccent(false);
    if(selected<0)return;
    beginEntry(ACCENT_ENTRIES[selected],true,now,true);
  }
 public:
  EyeState state() const {
    const float r=EyeConfig::IRIS_RADIUS,c=clampf(output_.closure,0,1);
    float lid=CENTER-r+2*r*c-LID_CURVE;
    if(c<=0)lid=CENTER-r-LID_CURVE-2;
    if(c>=1)lid=CENTER+r+2;
    return {CENTER+r*output_.x,CENTER+r*output_.y,r*output_.rx,r*output_.ry,lid};
  }
  const ReferenceSample &sample() const{return output_;}
  float gazeX() const{return output_.x;}
  float gazeY() const{return output_.y;}
  float closure() const{return output_.closure;}
  uint32_t blinkCount() const{return blinks_;}
  uint32_t arcCount() const{return arcs_;}
  uint32_t multiGroupCount() const{return multiGroups_;}
  uint32_t autoAccentCount() const{return autoAccents_;}
  uint32_t manualAccentCount() const{return manualAccents_;}
  uint32_t clipSerial() const{return clipSerial_;}
  const char *currentClipName() const{return active_?active_->clip->name:"none";}
  uint8_t currentClipSourceVideo() const{return active_?active_->sourceVideo:2;}
  const char *phaseName() const{return stage_==ENTRY?"entry":stage_==SOURCE?"source":stage_==RELEASE?"release":"hold";}
  bool isManualSequence() const{return manual_ && stage_!=HOLD;}
  bool manualSequencePending() const{return pendingManual_;}
  uint8_t activeFamily() const{return active_?active_->family:uint8_t(FAMILY_QUIET);}
  bool activeApproximate() const{return active_ && active_->approximate;}
  bool referenceActive() const{return active_ && accent_ && stage_!=HOLD;}
  bool sourcePlaybackActive() const{return stage_==SOURCE;}
  uint8_t sourceVideo() const {
    if(stage_==SOURCE)return active_->sourceVideo;
    if(!ownsEyelids() && blinkStage_==BLINK)return 2;
    return 0;
  }
  uint16_t sourceFrame() const {
    if(stage_==SOURCE)return active_->clip->sourceStartFrame+
        referenceIndex(*active_->clip,lastUpdate_-stageStart_);
    if(!ownsEyelids() && blinkStage_==BLINK)return blinkClip().sourceStartFrame+
        referenceIndex(blinkClip(),lastUpdate_-blinkStart_);
    return UINT16_MAX;
  }
  const char *modeName() const{return mode_==1?"Attentive":mode_==2?"Lively":"Natural";}
  const char *gestureName() const {
    if(stage_==ENTRY)return accent_?"Joining first-video motion":"Joining daily motion";
    if(stage_==SOURCE)return active_->clip->name;
    if(stage_==RELEASE)return "Opening from closed source ending";
    if(blinkStage_==BLINK)return groupCount_>1?"Varied multiple blink":slow_?"Longer blink":"Short blink";
    return "Holding previous gaze";
  }

 private:
  enum Stage:uint8_t{HOLD,ENTRY,SOURCE,RELEASE};
  enum BlinkStage:uint8_t{WAIT,BLINK,GAP};
  static bool reached(uint32_t now,uint32_t deadline){return int32_t(now-deadline)>=0;}
  static bool before(uint32_t a,uint32_t b){return int32_t(a-b)<0;}
  static bool valid(const BehaviorEntry &e){return e.clip && e.clip->samples && e.clip->count && e.clip->fps;}
  static float ease(uint32_t dt,uint32_t duration){float t=clampf(duration?float(dt)/duration:1,0,1);return t*t*(3-2*t);}
  uint32_t range(BehaviorTuning::Range v,bool blink=false){
    uint32_t &s=blink?blinkRng_:gazeRng_;s^=s<<13;s^=s>>17;s^=s<<5;
    return v.lo+s%(v.hi-v.lo+1);
  }
  bool ownsEyelids() const {
    // Every first-video reference owns its entire five-channel timeline.
    // A second-video gaze-only passage can coexist with natural blinking;
    // a passage with observed eyelids owns its complete timeline instead.
    return stage_!=HOLD && active_ && (active_->sourceVideo==1 || sourceHasLids_);
  }
  static bool hasLids(const ReferenceClip &c){
    for(unsigned i=0;i<c.count;++i)if(c.samples[i].closure>.04f)return true;
    return false;
  }
  uint32_t allowedMask(const BehaviorEntry *pool,unsigned count,bool accent,
                       uint32_t maxDuration=UINT32_MAX)const {
    uint32_t mask=0;
    for(unsigned i=0;i<count;++i){
      const auto &e=pool[i];if(!valid(e))continue;
      if(accent && e.family==FAMILY_SCAN)continue; // Full scan belongs to explicit look-around.
      // Whole daily blink scenes keep their observed lead-in and reopening;
      // they own the lids, so the independent blink clock cannot double them.
      if(referenceDurationMs(*e.clip)>maxDuration)continue;
      mask|=uint32_t(1)<<i;
    }
    return mask;
  }
  int choose(const BehaviorEntry *pool,unsigned count,uint32_t allowed,
             uint32_t &used,uint8_t &last){
    // Deadline budgets can leave only the current clip eligible. Exclude it
    // before refilling the shuffled pool, otherwise a refill would replay
    // that same short glance. With no alternative, keep its endpoint until
    // the next scheduled accent instead. Explicit manual replay is separate.
    if(active_)for(unsigned i=0;i<count;++i)
      if(pool[i].clip==active_->clip)allowed&=~(uint32_t(1)<<i);
    if(!allowed)return -1;
    uint32_t mask=allowed&~used;
    if(!mask){used&=~allowed;mask=allowed;}
    const uint32_t noLast=mask&~(last<count?(uint32_t(1)<<last):0);
    if(noLast)mask=noLast;
    uint32_t otherFamily=0;
    for(unsigned i=0;i<count;++i)if((mask&(uint32_t(1)<<i)) && pool[i].family!=lastFamily_)
      otherFamily|=uint32_t(1)<<i;
    if(otherFamily)mask=otherFamily;
    unsigned n=0;for(unsigned i=0;i<count;++i)if(mask&(uint32_t(1)<<i))++n;
    unsigned pick=range({0,n-1});
    for(unsigned i=0;i<count;++i)if(mask&(uint32_t(1)<<i)){
      if(!pick){used|=uint32_t(1)<<i;last=uint8_t(i);lastFamily_=pool[i].family;return int(i);}--pick;
    }
    return -1;
  }
  int selectAccent(bool /*automatic*/){
    return choose(ACCENT_ENTRIES,ACCENT_ENTRY_COUNT,
      allowedMask(ACCENT_ENTRIES,ACCENT_ENTRY_COUNT,true),usedAccent_,lastAccent_);
  }

  void beginEntry(const BehaviorEntry &entry,bool accent,uint32_t at,bool manual=false){
    evaluateGaze(at);evaluateBlink(at);compose();from_=output_;
    active_=&entry;accent_=accent;manual_=manual;sourceHasLids_=hasLids(*entry.clip);
    sourceBlinkArmed_=true;sourceBlinkCount_=0;lastCounted_=-1;
    sourceBaseline_=1.0f;
    for(unsigned i=0;i<entry.clip->count;++i)
      if(entry.clip->samples[i].closure<sourceBaseline_)sourceBaseline_=entry.clip->samples[i].closure;
    if(accent){++arcs_;if(manual)++manualAccents_;else ++autoAccents_;firstAccentPending_=false;}
    ++clipSerial_;lastFamily_=entry.family;
    stage_=ENTRY;stageStart_=at;stageEnd_=at+range(BehaviorTuning::ENTRY);
    if(ownsEyelids()){
      blinkStage_=WAIT;blinkClosure_=0;groupCount_=groupIndex_=0;
      // The due time is rescheduled on release, after observed source blinks.
    }
  }

  void countSourceBlinks(uint32_t elapsed){
    if(!active_)return;
    const auto &c=*active_->clip;const int last=referenceIndex(c,elapsed);
    for(int i=lastCounted_+1;i<=last;++i){
      // Count visible closing excursions relative to this clip's open/half-lid
      // baseline. A steady half-lid is not itself a blink.
      const float v=sourceBaseline_<.999f?
          (c.samples[i].closure-sourceBaseline_)/(1-sourceBaseline_):0.0f;
      if(v<=.15f)sourceBlinkArmed_=true;
      if(sourceBlinkArmed_ && v>=.35f){sourceBlinkArmed_=false;++blinks_;++sourceBlinkCount_;}
    }
    lastCounted_=last;
  }
  void evaluateGaze(uint32_t now){
    if(stage_==HOLD){gaze_=held_;return;}
    if(stage_==ENTRY){gaze_=mixReference(from_,active_->clip->samples[0],ease(now-stageStart_,stageEnd_-stageStart_));return;}
    if(stage_==SOURCE){countSourceBlinks(now-stageStart_);gaze_=sampleReference(*active_->clip,now-stageStart_);return;}
    gaze_=mixReference(from_,held_,ease(now-stageStart_,stageEnd_-stageStart_));
  }

  void onStageDeadline(uint32_t at){
    if(stage_==HOLD){
      // Finish an independent multi-blink before starting a new source clip.
      if(blinkStage_!=WAIT){stageEnd_=blinkDeadline_;return;}
      if(reached(at,nextAccent_)){
        const int i=selectAccent(true);
        if(i>=0){beginEntry(ACCENT_ENTRIES[i],true,at);return;}
        nextAccent_=at+range(BehaviorTuning::LONG_ACCENT_WAIT[mode_]);
      }
      uint32_t budget=UINT32_MAX;
      if(firstAccentPending_){
        const uint32_t remaining=nextAccent_-at;
        if(remaining<=BehaviorTuning::ENTRY.hi+150){stageEnd_=nextAccent_;return;}
        budget=remaining-BehaviorTuning::ENTRY.hi;
      }
      int i=choose(DAILY_ENTRIES,DAILY_ENTRY_COUNT,
          allowedMask(DAILY_ENTRIES,DAILY_ENTRY_COUNT,false,budget),usedDaily_,lastDaily_);
      if(i>=0){beginEntry(DAILY_ENTRIES[i],false,at);return;}
      stageEnd_=firstAccentPending_?nextAccent_:at+range(BehaviorTuning::HOLD[mode_]);return;
    }
    if(stage_==ENTRY){stage_=SOURCE;stageStart_=at;stageEnd_=at+referenceDurationMs(*active_->clip);return;}
    if(stage_==SOURCE){
      countSourceBlinks(referenceDurationMs(*active_->clip));
      held_=active_->clip->samples[active_->clip->count-1];
      if(sourceBlinkCount_>1)++multiGroups_;
      if(held_.closure>.95f){
        from_=held_;held_.closure=0;stage_=RELEASE;stageStart_=at;
        stageEnd_=at+BehaviorTuning::CLOSED_RELEASE_MS;return;
      }
      finishClip(at);return;
    }
    finishClip(at);
  }

  void finishClip(uint32_t at){
    const bool owned=ownsEyelids();
    if(accent_){
      const bool shortClip=referenceDurationMs(*active_->clip)<=800 && !manual_;
      nextAccent_=at+range(shortClip?BehaviorTuning::SHORT_ACCENT_WAIT[mode_]:BehaviorTuning::LONG_ACCENT_WAIT[mode_]);
    }
    const bool quiet=active_ && active_->family==FAMILY_QUIET;
    stage_=HOLD;stageStart_=at;gaze_=held_;
    stageEnd_=at+range(quiet?BehaviorTuning::QUIET_AFTER[mode_]:BehaviorTuning::HOLD[mode_]);
    if(firstAccentPending_ && before(nextAccent_,stageEnd_))stageEnd_=nextAccent_;
    if(owned){
      blinkStage_=WAIT;blinkClosure_=0;
      blinkDeadline_=at+range(sourceBlinkCount_?BehaviorTuning::BLINK_WAIT[mode_]:BehaviorTuning::Range{150,500},true);
    }
    // A click during automatic playback queues one complete manual scan. It
    // neither interrupts the source nor disappears behind a short glance.
    if(pendingManual_){pendingManual_=false;beginManualScan(at);return;}
    if(pendingBlink_){const uint8_t n=pendingBlink_;const bool slow=pendingSlow_;pendingBlink_=0;beginGroup(at,n,slow);}
  }

  const ReferenceClip &blinkClip() const{return slow_ && SECOND_SLOW_BLINK_AVAILABLE?SECOND_SLOW_BLINK:SECOND_FAST_BLINK;}
  void beginGroup(uint32_t at,uint8_t count,bool forceSlow){
    groupCount_=count;groupIndex_=0;forceSlow_=forceSlow;lastBlinkGap_=0;
    if(count>1)++multiGroups_;
    beginBlink(at);
  }
  void beginBlink(uint32_t at){
    ++groupIndex_;++blinks_;blinkStage_=BLINK;blinkStart_=at;
    // Template choice varies, but each selected source timing stays at 1x.
    slow_=SECOND_SLOW_BLINK_AVAILABLE && (forceSlow_ || range({0,99},true)<BehaviorTuning::SLOW_PERCENT);
    blinkDeadline_=at+referenceDurationMs(blinkClip());blinkClosure_=blinkClip().samples[0].closure;
  }
  void onBlinkDeadline(uint32_t at){
    if(blinkStage_==WAIT){
      const unsigned p=range({0,99},true);
      const uint8_t n=p<BehaviorTuning::TRIPLE_PERCENT?3:
          p<BehaviorTuning::TRIPLE_PERCENT+BehaviorTuning::DOUBLE_PERCENT?2:1;
      beginGroup(at,n,false);return;
    }
    if(blinkStage_==GAP){beginBlink(at);return;}
    blinkClosure_=0;
    if(groupIndex_<groupCount_){
      uint32_t gap=range(BehaviorTuning::MULTI_GAP,true);
      if(gap==lastBlinkGap_)gap=gap==BehaviorTuning::MULTI_GAP.hi?gap-1:gap+1;
      lastBlinkGap_=gap;blinkStage_=GAP;blinkDeadline_=at+gap;
    }else{blinkStage_=WAIT;blinkDeadline_=at+range(BehaviorTuning::BLINK_WAIT[mode_],true);}
  }
  void evaluateBlink(uint32_t now){
    blinkClosure_=(!ownsEyelids() && blinkStage_==BLINK)?sampleReference(blinkClip(),now-blinkStart_).closure:0;
  }
  void compose(){
    output_=gaze_;
    // A spontaneous blink closes relative to the current resting lid. Thus a
    // half-lidded gaze can blink, rather than getting stuck under max(.5,c).
    if(!ownsEyelids())output_.closure=clampf(gaze_.closure+(1-gaze_.closure)*blinkClosure_,0,1);
  }
  void recover(uint32_t now){
    lastUpdate_=now;active_=nullptr;stage_=HOLD;stageStart_=now;
    gaze_=held_=output_=SECOND_NEUTRAL;stageEnd_=now+range(BehaviorTuning::INITIAL_HOLD);
    nextAccent_=now+range(BehaviorTuning::FIRST_ACCENT_WAIT);firstAccentPending_=true;
    blinkStage_=WAIT;blinkClosure_=0;blinkDeadline_=now+range(BehaviorTuning::INITIAL_BLINK_WAIT,true);
    pendingBlink_=0;pendingManual_=false;groupCount_=groupIndex_=0;
  }

  bool initialized_=false,accent_=false,manual_=false,sourceHasLids_=false,sourceBlinkArmed_=true;
  bool firstAccentPending_=true,slow_=false,forceSlow_=false,pendingSlow_=false,pendingManual_=false;
  uint8_t mode_=0,lastDaily_=255,lastAccent_=255,lastFamily_=255;
  uint8_t groupCount_=0,groupIndex_=0,pendingBlink_=0;
  Stage stage_=HOLD;BlinkStage blinkStage_=WAIT;
  const BehaviorEntry *active_=nullptr;
  ReferenceSample held_={0,0,.8f,.66f,0},gaze_=held_,output_=held_,from_=held_;
  uint32_t gazeRng_=0xA341316Cu,blinkRng_=0x6B404FC8u,lastUpdate_=0;
  uint32_t stageStart_=0,stageEnd_=0,nextAccent_=0,blinkStart_=0,blinkDeadline_=0,lastBlinkGap_=0;
  uint32_t usedDaily_=0,usedAccent_=0,blinks_=0,arcs_=0,multiGroups_=0,autoAccents_=0,manualAccents_=0,clipSerial_=0;
  uint32_t sourceBlinkCount_=0;int lastCounted_=-1;
  float sourceBaseline_=0.0f,blinkClosure_=0.0f;
};
} // namespace FocusBuddyEyes
