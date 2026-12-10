#pragma once
#include <stdint.h>
namespace Loopy {
enum class TouchEvent:uint8_t {None,Single,Double};
// A ringing alarm owns the entire touch sequence, starting at first contact.
// A held finger, bounce or second tap must be released and quiet before
// another double tap can mean "listen". Other wake sources are unaffected.
class AlarmTouch {
 public:
  static constexpr uint32_t QUIET_MS=700;
  void dismiss(uint32_t now){muted_=true;lastContact_=now;}
  bool consumes(uint32_t now,bool pressed){
    if(!muted_)return false;
    if(uint32_t(now-lastContact_)>=QUIET_MS)muted_=false;
    else if(pressed)lastContact_=now;
    return muted_;
  }
 private:
  bool muted_=false;
  uint32_t lastContact_=0;
};
// One logical surface across both eyes. A valid IT7259 DOWN has already passed
// the controller's contact qualification: acknowledge it without an extra
// press debounce. Release uses a short debounce. A single is committed only
// after the second-DOWN window, so a double cannot first open the microphone.
class TouchGesture {
 public:
  static constexpr uint16_t RELEASE_DEBOUNCE_MS=12,MIN_CONTACT_MS=8;
  static constexpr uint16_t MAX_CONTACT_MS=1200,DOUBLE_GAP_MS=350;
  void reset(){stable_=raw_=pending_=pressedOnce_=second_=false;initialized_=false;}
  TouchEvent feed(bool pressed,bool valid,uint32_t now){
    if(!valid){reset();return TouchEvent::None;}
    if(!initialized_){initialized_=true;raw_=stable_=pressed;changed_=now;
      // Already held at startup/recovery cannot become a fresh tap.
      pressedOnce_=false;return TouchEvent::None;}
    TouchEvent result=TouchEvent::None;
    if(pressed!=raw_){raw_=pressed;changed_=now;
      if(pressed && !stable_){
        // Expire an unrelated earlier tap before accepting this new contact.
        if(pending_ && uint32_t(now-firstUp_)>DOUBLE_GAP_MS){
          pending_=false;result=TouchEvent::Single;
        }
        second_=pending_ && uint32_t(now-firstUp_)<=DOUBLE_GAP_MS;
        stable_=true;downAt_=now;pressedOnce_=true;
      }
    }
    if(!raw_ && stable_ && uint32_t(now-changed_)>=RELEASE_DEBOUNCE_MS){
      stable_=false;
      if(pressedOnce_){
        pressedOnce_=false;
        const uint32_t held=changed_-downAt_; // physical UP, not debounce delay
        if(held<MIN_CONTACT_MS || held>MAX_CONTACT_MS){pending_=second_=false;}
        else if(second_){pending_=second_=false;return TouchEvent::Double;}
        else{pending_=true;firstUp_=changed_;}
      }
    }
    if(pending_ && !stable_ && !raw_ && uint32_t(now-firstUp_)>DOUBLE_GAP_MS){
      pending_=false;return TouchEvent::Single;
    }
    // A held second contact is not a double tap; discard its pending first tap.
    if(stable_ && pressedOnce_ && uint32_t(now-downAt_)>MAX_CONTACT_MS){
      pending_=second_=false;pressedOnce_=false;
    }
    return result;
  }
 private:
  bool stable_=false,raw_=false,pending_=false,pressedOnce_=false,initialized_=false,second_=false;
  uint32_t changed_=0,downAt_=0,firstUp_=0;
};
}
