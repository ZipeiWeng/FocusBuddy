#pragma once
#include <Arduino.h>
#include <Wire.h>
#include <string.h>
#include "TouchGesture.h"
#include "IT7259Protocol.h"

namespace Loopy {
struct TouchPattern {
  // Optional legacy diagnostic override. IT7259 is the default driver.
  // Only enable a raw pattern after independently verifying its packet format.
  bool enabled=false;
  uint8_t address=0x46,length=5,index=0,mask=0x01,pressed=0x01,released=0x00;
};
enum class TouchDriver:uint8_t {IT7259,ExplicitRawPattern,Disabled};
struct TouchSideStatus {
  // configured means enabled, not proof of a successful physical tap.
  bool acknowledged=false,configured=true,lastReadOK=false;
  uint8_t address=IT7259::ADDRESS,rawCount=0;
  uint8_t raw[16]={}; // Last complete report; diagnosis does not consume a packet.
  uint32_t lastReadMs=0,readErrors=0;
  TouchDriver driverKind=TouchDriver::IT7259;
  bool queryValid=false,contactKnown=false,pressed=false,coordinatesValid=false;
  bool reportValid=false,palm=false,finger=false;
  uint8_t query=0,queryClass=0,commandStatus=0,packetTag=0xFF;
  uint8_t gestureId=0xFF,pointMask=0,pressure=0,lastI2CError=0;
  uint16_t x=0,y=0;
  uint32_t lastQueryMs=0,lastReportMs=0,reportsRead=0,ignoredReports=0;
  uint32_t touchDowns=0,lastTouchDownMs=0;
  const char *driver()const{
    return driverKind==TouchDriver::IT7259?"it7259_polling":
      (driverKind==TouchDriver::ExplicitRawPattern?"explicit_raw_pattern":"disabled");
  }
};

// Caller initializes both I2C buses and owns all I2C/PCA9685 access in its loop.
// IT7259 reads use one-byte buffer selectors and repeated START. No controller
// settings, flash, thresholds, sleep commands or reset GPIOs are written.
class TouchInput {
 public:
  void begin(TwoWire &left,TwoWire &right,uint32_t now=0){
    bus_[0]=&left;bus_[1]=&right;lastPoll_=now;gesture_.reset();
    feedbackSeq_=0;feedbackSide_=0;feedbackAt_=now;
    for(unsigned side=0;side<2;++side){
      status_[side]=TouchSideStatus{};profile_[side]=TouchPattern{};
      lastAttempt_[side]=now;retryMs_[side]=POLL_MS;
      haveContact_[side]=armed_[side]=wasDown_[side]=false;probe(side);
    }
  }
  bool probe(unsigned side){
    if(side>1 || !bus_[side])return false;
    auto &s=status_[side];bus_[side]->beginTransmission(s.address);
    s.acknowledged=bus_[side]->endTransmission()==0;
    return s.acknowledged;
  }
  const TouchSideStatus &status(unsigned side)const{return status_[side<2?side:0];}
  bool configured()const{return status_[0].configured||status_[1].configured;}
  // Immediate physical-contact acknowledgement, independent of the delayed
  // single/double decision. A press increments once; a held finger does not.
  uint32_t feedbackSequence()const{return feedbackSeq_;}
  uint8_t feedbackSide()const{return feedbackSide_;}
  uint32_t feedbackAtMs()const{return feedbackAt_;}
  void dismissAlarm(uint32_t now){alarmTouch_.dismiss(now);gesture_.reset();}
  bool configure(unsigned side,const TouchPattern &p){
    if(side>1 || p.address<8 || p.address>=0x78 || p.address==0x40 ||
       !p.length || p.length>16 || p.index>=p.length || !p.mask ||
       (p.pressed&p.mask)==(p.released&p.mask))return false;
    profile_[side]=p;auto &s=status_[side];s=TouchSideStatus{};
    s.address=p.address;s.configured=p.enabled;
    s.driverKind=p.enabled?TouchDriver::ExplicitRawPattern:TouchDriver::Disabled;
    haveContact_[side]=armed_[side]=wasDown_[side]=false;retryMs_[side]=POLL_MS;gesture_.reset();
    if(p.enabled)probe(side);
    return true;
  }
  void disable(unsigned side){
    if(side<2){profile_[side].enabled=false;status_[side].configured=false;
      status_[side].driverKind=TouchDriver::Disabled;
      status_[side].contactKnown=false;haveContact_[side]=armed_[side]=wasDown_[side]=false;gesture_.reset();}
  }
  // Cache-only: opening the debug page cannot swallow a press/release report.
  // now is retained for source compatibility; lastReportMs is the report's time.
  size_t readRaw(unsigned side,uint8_t *out,size_t requested,uint32_t now){
    (void)now;
    if(side>1 || !out || !requested)return 0;
    const auto &s=status_[side];
    const size_t count=requested<s.rawCount?requested:s.rawCount;
    memcpy(out,s.raw,count);return count;
  }
  TouchEvent poll(uint32_t now){
    if(uint32_t(now-lastPoll_)<POLL_MS)return TouchEvent::None;
    lastPoll_=now;if(!configured())return TouchEvent::None;
    bool anyPressed=false,anyUsable=false,cancelCurrent=false;
    for(unsigned side=0;side<2;++side){
      auto &s=status_[side];if(!s.configured)continue;
      if(uint32_t(now-lastAttempt_[side])>=retryMs_[side]){
        lastAttempt_[side]=now;
        const bool ok=s.driverKind==TouchDriver::IT7259?
          pollIT7259(side,now):pollRawPattern(side,now);
        retryMs_[side]=ok?POLL_MS:ERROR_RETRY_MS;
      }
      const bool valid=s.contactKnown&&s.lastReadOK;
      if(!valid){
        // Only cancel a gesture if its actual held contact became unknown.
        // A disconnected second eye must not disable the healthy eye.
        cancelCurrent=cancelCurrent||wasDown_[side];
        armed_[side]=wasDown_[side]=false;
        continue;
      }
      // Recovery/startup must observe a real release before accepting a DOWN.
      if(!armed_[side] && !s.pressed)armed_[side]=true;
      if(!armed_[side])continue;
      anyUsable=true;
      const bool down=s.pressed;
      if(down&&!wasDown_[side]){
        ++feedbackSeq_;feedbackSide_=uint8_t(side);feedbackAt_=now;
        ++s.touchDowns;s.lastTouchDownMs=now;
      }
      wasDown_[side]=down;anyPressed=anyPressed||down;
    }
    if(alarmTouch_.consumes(now,anyPressed)){
      gesture_.reset();
      return TouchEvent::None;
    }
    if(cancelCurrent)gesture_.reset();
    // Unknown is never treated as UP. Unavailable eyes are independently
    // disarmed until release; confirmed contacts on a healthy eye still work.
    return gesture_.feed(anyPressed,anyUsable,now);
  }
 private:
  AlarmTouch alarmTouch_;
  static constexpr uint16_t POLL_MS=10,ERROR_RETRY_MS=200;
  TwoWire *bus_[2]={nullptr,nullptr};
  TouchPattern profile_[2];
  TouchSideStatus status_[2];
  TouchGesture gesture_;
  uint32_t lastPoll_=0,lastAttempt_[2]={0,0};
  uint16_t retryMs_[2]={POLL_MS,POLL_MS};
  bool haveContact_[2]={false,false},armed_[2]={false,false},wasDown_[2]={false,false};
  uint32_t feedbackSeq_=0,feedbackAt_=0;
  uint8_t feedbackSide_=0;

  bool failRead(unsigned side,uint8_t error){
    auto &s=status_[side];s.lastReadOK=false;s.contactKnown=false;
    s.lastI2CError=error;++s.readErrors;haveContact_[side]=false;
    // Keep last pressed/raw values for diagnosis, marked unconfirmed.
    return false;
  }
  bool readBuffer(unsigned side,uint8_t selector,uint8_t *out,uint8_t length){
    if(!bus_[side])return failRead(side,0xFC);
    auto &s=status_[side];TwoWire &bus=*bus_[side];
    bus.beginTransmission(s.address);
    if(bus.write(selector)!=1){bus.endTransmission();return failRead(side,0xFD);}
    const uint8_t error=bus.endTransmission(false);
    if(error){s.acknowledged=false;return failRead(side,error);}
    s.acknowledged=true;
    const size_t got=bus.requestFrom(s.address,length,true);
    size_t count=0;
    while(bus.available() && count<length){out[count++]=uint8_t(bus.read());}
    while(bus.available())bus.read();
    if(got!=length || count!=length)return failRead(side,0xFE);
    return true;
  }
  void cacheReport(unsigned side,const uint8_t *bytes,uint8_t count,uint32_t now){
    auto &s=status_[side];memcpy(s.raw,bytes,count);s.rawCount=count;
    s.lastReportMs=now;++s.reportsRead;
  }
  bool pollIT7259(unsigned side,uint32_t now){
    auto &s=status_[side];s.lastReadMs=now;s.queryValid=false;
    uint8_t query;
    if(!readBuffer(side,IT7259::QUERY_BUFFER,&query,1))return false;
    const auto q=IT7259::decodeQuery(query);
    s.query=query;s.queryClass=q.packetState;s.commandStatus=q.commandState;
    s.queryValid=true;s.lastQueryMs=now;
    if(q.kind==IT7259::QueryKind::Released){
      s.pressed=false;s.contactKnown=true;haveContact_[side]=true;
      s.pointMask=0;s.pressure=0;s.coordinatesValid=false;s.palm=false;
    }else if(q.kind==IT7259::QueryKind::HeldWithoutNewReport){
      // No new coordinates/pressure. Preserve the preceding contact state;
      // starting in 01 remains unknown until an actual point or release.
      s.contactKnown=haveContact_[side];
    }else{
      uint8_t bytes[IT7259::REPORT_BYTES];
      if(!readBuffer(side,IT7259::POINT_BUFFER,bytes,sizeof(bytes)))return false;
      cacheReport(side,bytes,sizeof(bytes),now);
      IT7259::Report r;s.reportValid=IT7259::decodeReport(bytes,sizeof(bytes),r);
      s.packetTag=r.tag;s.gestureId=r.gestureId;
      if(s.reportValid && r.kind==IT7259::ReportKind::Point){
        s.pointMask=r.pointMask;s.pressed=r.pressed;s.palm=r.palm;s.finger=r.finger;
        s.contactKnown=true;haveContact_[side]=true;s.coordinatesValid=false;
        s.pressure=0;
        // First contacting point, otherwise first available hover point.
        int chosen=-1;
        for(unsigned i=0;i<3;++i)if(r.points[i].available){
          if(chosen<0)chosen=int(i);
          if(r.points[i].pressure>=2){chosen=int(i);break;}
        }
        if(chosen>=0){const auto &p=r.points[chosen];
          s.x=p.x;s.y=p.y;s.pressure=p.pressure;s.coordinatesValid=true;}
      }else{
        ++s.ignoredReports;
        // Gestures/events/wakeup do not encode the current contact state.
        // In particular, the chip's TAP then DOUBLE_TAP must not duplicate
        // the host's single/double tap recognizer.
        s.contactKnown=haveContact_[side];
      }
    }
    s.lastReadOK=true;s.lastI2CError=0;return true;
  }
  bool pollRawPattern(unsigned side,uint32_t now){
    auto &s=status_[side];const auto &p=profile_[side];s.lastReadMs=now;
    if(!bus_[side])return failRead(side,0xFC);
    uint8_t bytes[16];const size_t got=bus_[side]->requestFrom(s.address,p.length,true);
    size_t count=0;
    while(bus_[side]->available() && count<p.length)bytes[count++]=uint8_t(bus_[side]->read());
    while(bus_[side]->available())bus_[side]->read();
    if(got!=p.length || count!=p.length)return failRead(side,0xFE);
    cacheReport(side,bytes,uint8_t(count),now);
    const uint8_t value=bytes[p.index]&p.mask;
    if(value==(p.pressed&p.mask))s.pressed=true;
    else if(value==(p.released&p.mask))s.pressed=false;
    else return failRead(side,0xFB);
    s.acknowledged=true;s.contactKnown=true;haveContact_[side]=true;
    s.lastReadOK=true;s.lastI2CError=0;return true;
  }
};
}
