#pragma once
#include "EyeRenderer.h"
#include "LoopyTypes.h"

// Text-free feedback for both round panels. Operate in place, after the
// original lids / brows / touch effects. Keep the pupil and its gaze visible.
namespace FocusBuddyEyes { namespace EyeLabels {

enum class Signal : uint8_t { Quiet, Listen, Think, Speak, Sleep };
inline Signal signal(Loopy::Face face, bool speaking) {
  using Loopy::Face;
  if (face == Face::Asleep) return Signal::Sleep;
  if (face == Face::Listening) return Signal::Listen;
  if (face == Face::Thinking) return Signal::Think;
  if (speaking && face != Face::Angry && face != Face::PlayfulAngry &&
      face != Face::Alarm && face != Face::Suspicious) return Signal::Speak;
  return Signal::Quiet;
}

inline uint8_t phase(Loopy::Face face, bool speaking, uint32_t ms) {
  const auto s=signal(face,speaking);
  if(s==Signal::Quiet || s==Signal::Sleep) return 0;
  return uint8_t((ms/80u)%16u);
}

// Rounded light stroke with an optional soft halo. Only scan its own small tile.
inline void light(uint16_t *buf, int x, int y, int radius, int halfHeight,
                  uint16_t ink, unsigned strength=256, bool star=false) {
  const int span=star?radius*2:radius+3;
  for(int j=imax(0,y-span-halfHeight);j<=imin(PANEL-1,y+span+halfHeight);++j){
    const int dy=imax(0,abs(j-y)-halfHeight);
    for(int i=imax(0,x-span);i<=imin(PANEL-1,x+span);++i){
      const int dx=abs(i-x);
      const int d2=dx*dx+dy*dy+(star?8*dx*dy:0);
      const int size=star?span:radius;
      const int coverage=imin(256,imax(0,128+(size*size-d2)*128/size));
      const int halo=imax(0,48-d2*48/((radius+3)*(radius+3)));
      auto &p=buf[j*PANEL+i];
      p=blend565(p,ink,(strength*unsigned(imax(coverage,halo)))>>8);
    }
  }
}

inline void draw(uint16_t *pixels, Loopy::RunMode mode, Loopy::Face face, bool speaking,
                 const EyeState &eye, uint8_t tick) {
  using Loopy::Face;
  const bool focus=mode==Loopy::RunMode::Focus;
  const auto s=signal(face,speaking);
  if(s==Signal::Sleep) {
    light(pixels,164,96,4,0,focus?0xFEA8:0x7F7E,116,true);
    light(pixels,178,83,2,0,focus?0xFEA8:0x7F7E,82,true);
    return;
  }
  const bool warn=face==Face::Angry || face==Face::Alarm;
  const bool warm=face==Face::PlayfulAngry || face==Face::Grumpy;
  // A sea-glass rim for daily, honey for focus. A 64-entry transfer curve
  // preserves the baked iris shading, without touching fully closed eyelids.
  const uint16_t outer=warn?0xF965:warm?0xFC08:focus?0xFB80:0x04F8;
  const uint16_t inner=warn?0xFD10:warm?0xFE6C:focus?0xFF51:0x97FB;
  uint16_t ramp[64];
  for(int g=0;g<64;++g) {
    const int k=imin(256,imax(0,(g-20)*7));
    ramp[g]=blend565(outer,inner,unsigned(k));
  }
  for(int i=0;i<PANEL*PANEL;++i) {
    const uint16_t c=pixels[i];
    const int g=(c>>5)&63;
    if(g<=10 || c==0xFFFF)continue;
    const int amount=imin(222,(g-10)*9);
    pixels[i]=blend565(c,ramp[g],unsigned(amount));
  }
  // Match the moving reflection in EyeRenderer. Never float on a closed lid.
  const int px=89+int(roundf(.054f*(eye.pupilX-CENTER)));
  const int py=92+int(roundf(.054f*(eye.pupilY-CENTER)));
  if(px>=18 && px<202 && py>eye.lidY+18 && py>=20 && py<210 &&
      pixels[py*PANEL+px] && face!=Face::Suspicious && !warn && !warm) {
    light(pixels,px,py,focus?7:8,0,0xFFFF,237,focus);
    light(pixels,px+15,py-9,3,0,0xFFFF,206);
  }
  // Each stage has its own silhouette and rhythm, independent of colour.
  static constexpr int pulse[16]={0,1,2,4,7,9,11,12,12,11,9,7,4,2,1,0};
  if(s==Signal::Listen){
    for(int i=-2;i<=2;++i){
      const int h=10-4*abs(i)+pulse[(tick+3*i+16)&15]/2;
      light(pixels,120+i*12,157,3,h,0x4FFE);
    }
  } else if(s==Signal::Speak) {
    // Two little expanding sound arcs below the pupil.
    for(int k=0;k<2;++k){
      const int lift=pulse[(tick*2+4*k)&15];
      for(int dx=-17-6*k;dx<=17+6*k;++dx)
        light(pixels,120+dx,156+11*k+lift/3-dx*dx/64,2,0,0xA7ED,96+lift*11);
    }
  } else if(s==Signal::Think) {
    for(int i=-1;i<=1;++i){
      const int lift=pulse[(tick-i*4+16)&15];
      light(pixels,120+i*19,160-lift,5+lift/6,0,0xD55F,136+10*lift);
    }
  }
}

// A single lower-edge countdown, clear of the pupil and the three feedback
// signals. Draw into the existing frame so no clear/redraw flicker is visible.
inline void drawCountdown(uint16_t *pixels,uint32_t seconds,uint32_t total){
  if(!seconds || seconds>7u*24u*3600u)return;
  const unsigned hours=seconds/3600, minutes=seconds/60%60, secs=seconds%60;
  const unsigned hourDigits=hours>=100?3:hours>=10?2:hours?1:0;
  const int cell=hourDigits?16:21, colon=10;
  const int width=(4+hourDigits)*cell+(hours?2:1)*colon;
  const int left=(PANEL-width)/2;
  const uint16_t accent=seconds<=5?0xFE48:0x57BC;
  // Anti-aliased horizontal and vertical round-ended strokes in RGB565.
  auto stroke=[&](int x0,int y0,int x1,int y1,int radius,uint16_t colour){
    for(int y=y0-radius;y<=y1+radius;++y){
      const int dy=imax(0,imax(y0-y,y-y1));
      for(int x=x0-radius;x<=x1+radius;++x){
        const int dx=imax(0,imax(x0-x,x-x1));
        const int d=radius*radius-dx*dx-dy*dy;
        if(d<=-radius)continue;
        auto &p=pixels[y*PANEL+x];
        p=d>=radius?colour:blend565(p,colour,unsigned(128+d*128/radius));
      }
    }
  };
  // The widest 168:00:00 badge stays inside the circular 240-pixel display.
  stroke(left+11,198,PANEL-left-11,198,22,0x0883);
  int cursor=left;
  auto digit=[&](unsigned n){
    static constexpr uint8_t mask[]={0x3f,0x06,0x5b,0x4f,0x66,0x6d,0x7d,0x07,0x7f,0x6f};
    const int l=cursor+3,r=cursor+cell-4;
    const uint8_t bits=mask[n];
    if(bits& 1)stroke(l+1,184,r-1,184,2,0xffff);
    if(bits& 2)stroke(r,185,r,194,2,0xffff);
    if(bits& 4)stroke(r,196,r,205,2,0xffff);
    if(bits& 8)stroke(l+1,206,r-1,206,2,0xffff);
    if(bits&16)stroke(l,196,l,205,2,0xffff);
    if(bits&32)stroke(l,185,l,194,2,0xffff);
    if(bits&64)stroke(l+1,195,r-1,195,2,0xffff);
    cursor+=cell;
  };
  auto separator=[&](){
    const int x=cursor+colon/2-1;
    stroke(x,190,x,190,2,accent);
    stroke(x,200,x,200,2,accent);
    cursor+=colon;
  };
  if(hours){
    if(hours>=100)digit(hours/100);
    if(hours>=10)digit(hours/10%10);
    digit(hours%10);separator();
  }
  digit(minutes/10);digit(minutes%10);separator();digit(secs/10);digit(secs%10);
  if(total>=seconds){
    const int x=left+6,span=width-12;
    stroke(x,213,x+span,213,2,0x2946);
    stroke(x,213,x+int(uint64_t(span)*seconds/total),213,2,accent);
  }
}
}} // namespace FocusBuddyEyes::EyeLabels
