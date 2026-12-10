#include <cassert>
#include <cstring>
#include "Expression.h"
#include "EyeLabels.h"

using namespace FocusBuddyEyes;
using namespace FocusBuddyEyes::EyeLabels;
using Loopy::Face;
using Loopy::RunMode;

// Host test of the same framebuffer and animation phases used on the round LCDs.
int main() {
    assert(signal(Face::Listening,false)==Signal::Listen);
    assert(signal(Face::Thinking,false)==Signal::Think);
    assert(signal(Face::Daily,true)==Signal::Speak);
    assert(signal(Face::Suspicious,false)==Signal::Quiet);
    assert(signal(Face::Angry,true)==Signal::Quiet);
    assert(signal(Face::Asleep,false)==Signal::Sleep);
    assert(phase(Face::Daily,false,800)==0);
    assert(phase(Face::Listening,false,800)!=phase(Face::Listening,false,880));
    static uint16_t frame[240*240+2],old[240*240],daily[240*240];
    Renderer r;
    constexpr uint16_t untouched=0x1234;
    const uint32_t times[]={0,1,2,3,4,5,6,15,59,60,61,3599,3600,3601,35999,36000,360000,604800};
    for (uint32_t left:times) {
      std::memset(frame,0,sizeof(frame));
      frame[0]=frame[240*240+1]=untouched;
      drawCountdown(frame+1,left,left?left:1);
      assert(frame[0]==untouched && frame[240*240+1]==untouched);
      unsigned digits=0, accent=0;
      for(int i=0;i<240*240;++i){
        uint16_t pixel=frame[i+1];
        if(!left || i/240<175 || i/240>221)assert(!pixel);
        digits+=pixel==0xffff;
        accent+=pixel==(left<=5?0xFE48:0x57BC);
      }
      if(left)assert(digits>60 && accent>20);
    }
    for(unsigned f=0;f<=unsigned(Face::PlayfulAngry);++f){
      for(unsigned flags=0;flags<4;++flags){
        const bool focus=flags&1, speaking=flags&2;
        const Face face=Face(f);
        const auto visual=Expression::compute(face,1200,Expression::neutral().eye);
        for(unsigned step=0;step<16;++step) {
          frame[0]=frame[240*240+1]=untouched;
          Expression::render(r,visual,Rect::full(),frame+1,false);
          draw(frame+1,focus?RunMode::Focus:RunMode::Daily,face,speaking,visual.eye,uint8_t(step));
          assert(frame[0]==untouched && frame[240*240+1]==untouched);
          if(step==0){
            std::memcpy(old,frame+1,sizeof(old));
            if(!focus) std::memcpy(daily,frame+1,sizeof(daily));
            if(focus && (face==Face::Daily || face==Face::Drowsy || face==Face::Asleep))
              assert(std::memcmp(frame+1,daily,sizeof(daily))!=0);
          }
          if(step==6) {
            const auto s=signal(face,speaking);
            assert((std::memcmp(old,frame+1,sizeof(old))!=0)==(s==Signal::Think||s==Signal::Listen||s==Signal::Speak));
          }
          // Pure sleep and squint backgrounds have no top or bottom text.
          if(face==Face::Asleep || face==Face::Suspicious){
            for(int y=0;y<240;++y) if(y<30||y>=210)
              for(int x=0;x<240;++x) assert(!frame[1+y*240+x]);
          }
        }
      }
    }
}
