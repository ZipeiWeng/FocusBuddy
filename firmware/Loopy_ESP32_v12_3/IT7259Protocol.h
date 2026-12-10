#pragma once
#include <stddef.h>
#include <stdint.h>

// IT7259 User Programming Guide v0.0.0.11, sections 3.1.6, 4.3 and 6.
// Pure decoding only: no bus, controller configuration, or firmware writes.
namespace Loopy { namespace IT7259 {
constexpr uint8_t ADDRESS=0x46;
constexpr uint8_t QUERY_BUFFER=0x80;
constexpr uint8_t POINT_BUFFER=0xE0;
constexpr size_t REPORT_BYTES=14;

enum class QueryKind:uint8_t {Released,HeldWithoutNewReport,NewReport};
struct Query {
  uint8_t raw=0,packetState=0,commandState=0;
  QueryKind kind=QueryKind::Released;
};
inline Query decodeQuery(uint8_t value){
  Query q;q.raw=value;q.packetState=value>>6;q.commandState=value&3;
  q.kind=(value&0x80)?QueryKind::NewReport:
    ((value&0x40)?QueryKind::HeldWithoutNewReport:QueryKind::Released);
  return q;
}

enum class ReportKind:uint8_t {Point,Gesture,TouchEvent,Wakeup,Other};
struct Point {uint16_t x=0,y=0;uint8_t pressure=0;bool available=false;};
struct Report {
  ReportKind kind=ReportKind::Other;
  uint8_t tag=0xFF,pointMask=0,gestureId=0xFF,eventType=0,eventId=0;
  bool finger=false,palm=false,pressed=false;
  Point points[3];
};
inline bool decodeReport(const uint8_t *bytes,size_t count,Report &out){
  out=Report{};
  if(!bytes || count!=REPORT_BYTES)return false;
  out.tag=bytes[0]>>4;
  switch(out.tag){
    case 0:
      out.kind=ReportKind::Point;out.pointMask=bytes[0]&7;
      out.finger=(bytes[0]&8)!=0;out.palm=(bytes[1]&1)!=0;
      for(unsigned i=0;i<3;++i){
        Point &p=out.points[i];const unsigned offset=2+4*i;
        p.available=(out.pointMask&(1u<<i))!=0;
        p.x=uint16_t(bytes[offset])|(uint16_t(bytes[offset+1]&15)<<8);
        p.y=uint16_t(bytes[offset+2])|(uint16_t(bytes[offset+1]&0xF0)<<4);
        p.pressure=bytes[offset+3]&15;
        // Guide p49: 0=no contact, 1=hover, 2=light contact.
        if(p.available && p.pressure>=2)out.pressed=true;
      }
      return true;
    case 8:
      out.kind=ReportKind::Gesture;out.gestureId=bytes[1];return true;
    case 4:
      out.kind=ReportKind::TouchEvent;out.eventType=bytes[0]&15;
      out.eventId=bytes[1];return true;
    case 1:
      out.kind=ReportKind::Wakeup;return true;
    default:return false; // Retain unknown packet for diagnosis, never a tap.
  }
}
}}
