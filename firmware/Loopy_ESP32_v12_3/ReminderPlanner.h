#pragma once
#include <stdint.h>
#include <string.h>
#include <stddef.h>
namespace Loopy {
enum class ReminderKind:uint8_t {Generic,Wake,Meeting};
enum class ReminderStatus:uint8_t {Empty,Pending,Queued,Fired,Missed,Suspended,Announcing};
struct Reminder {
  uint32_t id=0;
  ReminderKind kind=ReminderKind::Generic;
  ReminderStatus status=ReminderStatus::Empty;
  bool wallClock=false;
  uint64_t monotonicDueMs=0;
  int64_t dueUtc=0,targetUtc=0;
  uint32_t lateSeconds=0;
  char label[128]={};
};
inline bool validEpoch(int64_t t){return t>=1700000000LL && t<4102444800LL;}
inline void copyUtf8(char *dst,size_t capacity,const char *src){
 if(!capacity)return;
 if(!src){dst[0]=0;return;}
 size_t n=strlen(src);if(n>=capacity){n=capacity-1;while(n&&((uint8_t(src[n])&0xc0u)==0x80u))--n;}
 memcpy(dst,src,n);dst[n]=0;
}
class ReminderPlanner {
 public:
  static constexpr unsigned Capacity=8;
  static constexpr uint32_t MaxTimerSeconds=7u*24u*3600u;
  uint32_t addRelative(uint32_t seconds,ReminderKind kind,const char*label,uint64_t nowMs,int64_t utc,bool announce=false){
   if(!seconds||seconds>MaxTimerSeconds)return 0;
   Reminder *r=slot();if(!r)return 0;*r=Reminder{};r->id=nextId();r->kind=kind;
   r->status=announce?ReminderStatus::Announcing:ReminderStatus::Pending;
   lengths_[r-items_]=seconds;
   // Provisional UTC is only used to recover an accepted timer after a reboot.
   r->monotonicDueMs=announce?0:nowMs+uint64_t(seconds)*1000u;r->dueUtc=validEpoch(utc)?utc+seconds:0;
   copyUtf8(r->label,sizeof(r->label),label);return r->id;
  }
  bool startAfterSpeech(uint32_t id,uint64_t nowMs,int64_t utc){
   for(auto&r:items_)if(r.id==id&&r.status==ReminderStatus::Announcing){
    const uint32_t seconds=lengths_[&r-items_];
    r.monotonicDueMs=nowMs+uint64_t(seconds)*1000u;
    r.dueUtc=validEpoch(utc)?utc+seconds:0;
    r.status=ReminderStatus::Pending;
    return true;
   }
   return false;
  }
  int64_t remaining(const Reminder&r,uint64_t nowMs,int64_t utc)const{
   if(r.status==ReminderStatus::Announcing){
    for(unsigned i=0;i<Capacity;++i)if(items_[i].id==r.id)return lengths_[i];
    return -1;
   }
   if(r.status!=ReminderStatus::Pending)return 0;
   if(r.wallClock)return validEpoch(utc)?(utc<r.dueUtc?r.dueUtc-utc:0):-1;
   return nowMs<r.monotonicDueMs?int64_t((r.monotonicDueMs-nowMs+999u)/1000u):0;
  }
  // Show only the nearest active countdown. A clock alarm must not displace it.
  uint32_t countdown(uint64_t nowMs,uint32_t& total)const{
   const Reminder* next=nullptr;total=0;
   for(const auto&r:items_)if(!r.wallClock&&r.status==ReminderStatus::Pending&&nowMs<r.monotonicDueMs&&
      (!next||r.monotonicDueMs<next->monotonicDueMs))next=&r;
   if(!next)return 0;
   total=lengths_[next-items_];
   return uint32_t(remaining(*next,nowMs,0));
  }
  uint32_t addAbsolute(int64_t dueUtc,int64_t targetUtc,ReminderKind kind,const char *label){
   if(!validEpoch(dueUtc))return 0;
   Reminder *r=slot();if(!r)return 0;*r=Reminder{};r->id=nextId();r->kind=kind;r->status=ReminderStatus::Pending;
   r->wallClock=true;r->dueUtc=dueUtc;r->targetUtc=validEpoch(targetUtc)?targetUtc:0;
   copyUtf8(r->label,sizeof(r->label),label);return r->id;
  }
  bool cancel(uint32_t id){for(auto &r:items_)if(r.id==id&&r.status!=ReminderStatus::Empty){r=Reminder{};return true;}return false;}
  bool tick(uint64_t nowMs,int64_t utc){
   bool changed=false;
   for(auto &r:items_){
    if(r.status!=ReminderStatus::Pending)continue;
    bool due=false;uint64_t late=0;
    if(r.wallClock){if(!validEpoch(utc))continue;due=utc>=r.dueUtc;if(due)late=uint64_t(utc-r.dueUtc);}
    else{due=nowMs>=r.monotonicDueMs;if(due)late=(nowMs-r.monotonicDueMs)/1000u;
     // A running timer remains monotonic; recording its deadline enables accurate reboot recovery.
     if(!r.dueUtc&&validEpoch(utc)&&!due){r.dueUtc=utc+int64_t((r.monotonicDueMs-nowMs+999u)/1000u);changed=true;}
    }
    if(due){r.lateSeconds=late>UINT32_MAX?UINT32_MAX:uint32_t(late);r.status=late>600u?ReminderStatus::Missed:ReminderStatus::Queued;changed=true;}
   }
   return changed;
  }
  bool popDue(Reminder &out){for(auto &r:items_)if(r.status==ReminderStatus::Queued){r.status=ReminderStatus::Fired;out=r;return true;}return false;}
  const Reminder* entries()const{return items_;}
  unsigned pendingCount()const{unsigned n=0;for(const auto&r:items_)if(r.status==ReminderStatus::Pending||r.status==ReminderStatus::Queued||r.status==ReminderStatus::Announcing)++n;return n;}
  void restore(const Reminder* entries,unsigned count){
   for(auto&r:items_)r=Reminder{};
   lastId_=0;
   for(unsigned i=0;i<count&&i<Capacity;++i){
    Reminder r=entries[i];r.label[sizeof(r.label)-1]=0;
    if(uint8_t(r.kind)>uint8_t(ReminderKind::Meeting)||uint8_t(r.status)>uint8_t(ReminderStatus::Announcing))continue;
    if(r.id>lastId_)lastId_=r.id;
    if(r.status==ReminderStatus::Pending||r.status==ReminderStatus::Queued||r.status==ReminderStatus::Announcing){
     if(validEpoch(r.dueUtc)){r.wallClock=true;r.status=ReminderStatus::Pending;}
     else r.status=ReminderStatus::Suspended;
    }
    r.monotonicDueMs=0;items_[i]=r;
   }
  }
 private:
  Reminder* slot(){for(auto &r:items_)if(r.status==ReminderStatus::Empty)return &r;for(auto&r:items_)if(r.status==ReminderStatus::Fired||r.status==ReminderStatus::Missed||r.status==ReminderStatus::Suspended)return &r;return nullptr;}
  uint32_t nextId(){if(++lastId_==0)++lastId_;return lastId_;}
  // Runtime display data only. Keep the persisted Reminder record layout unchanged.
  uint32_t lengths_[Capacity]={};
  Reminder items_[Capacity]={};uint32_t lastId_=0;
};
inline const char* reminderStatusName(ReminderStatus s){switch(s){case ReminderStatus::Empty:return "empty";case ReminderStatus::Announcing:case ReminderStatus::Pending:return "pending";case ReminderStatus::Queued:return "queued";case ReminderStatus::Fired:return "fired";case ReminderStatus::Missed:return "missed";case ReminderStatus::Suspended:return "suspended_no_clock";}return "empty";}
inline const char* reminderKindName(ReminderKind k){return k==ReminderKind::Wake?"wake":k==ReminderKind::Meeting?"meeting":"generic";}
}
