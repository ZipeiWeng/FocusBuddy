#pragma once
#include <Arduino.h>
#include "ReminderPlanner.h"
namespace LoopyBridge {
inline String jsonQuote(const char* in){
 String out="\"";if(in)for(const unsigned char*p=reinterpret_cast<const unsigned char*>(in);*p;++p){
 switch(*p){case '"':out+="\\\"";break;case '\\':out+="\\\\";break;case '\n':out+="\\n";break;case '\r':out+="\\r";break;case '\t':out+="\\t";break;default:if(*p<32){char b[7];snprintf(b,sizeof(b),"\\u%04x",*p);out+=b;}else out+=char(*p);}
 }out+='"';return out;
}
inline const char* jb(bool x){return x?"true":"false";}
struct JournalEntry {uint32_t sequence=0,atMs=0,taskVersion=0;bool demo=false;char kind[32]={},text[512]={},context[64]={};};
class Journal {
 public:
  static constexpr unsigned Capacity=32;
  void begin(uint32_t boot){boot_=boot?boot:1;}
  uint32_t add(const char*kind,const char*text,const char*context,uint32_t taskVersion,bool demo,uint32_t now){
   JournalEntry &r=entries_[next_%Capacity];r=JournalEntry{};r.sequence=++next_;r.atMs=now;r.taskVersion=taskVersion;r.demo=demo;
   Loopy::copyUtf8(r.kind,sizeof(r.kind),kind);Loopy::copyUtf8(r.text,sizeof(r.text),text);Loopy::copyUtf8(r.context,sizeof(r.context),context);return r.sequence;
  }
  String readAfter(uint32_t after)const{
   String s; s.reserve(1000);const uint32_t first=next_>Capacity?next_-Capacity+1:1;
   s="{\"stream_id\":"+String(boot_)+",\"latest\":"+String(next_)+",\"gap\":"+jb(after>next_||(after&&after+1<first))+",\"events\":[";
   bool comma=false;for(uint32_t n=first;n<=next_;++n){if(n<=after)continue;const auto&r=entries_[(n-1)%Capacity];
    if(comma)s+=',';comma=true;s+="{\"seq\":"+String(r.sequence)+",\"at_ms\":"+String(r.atMs)+",\"task_revision\":"+String(r.taskVersion)+",\"demo\":"+jb(r.demo)+",\"type\":"+jsonQuote(r.kind)+",\"text\":"+jsonQuote(r.text)+",\"context\":"+jsonQuote(r.context)+"}";
   }s+="]}";return s;
  }
  uint32_t latest()const{return next_;}
  uint32_t streamId()const{return boot_;}
 private: JournalEntry entries_[Capacity]={};uint32_t next_=0,boot_=1;
};
}
