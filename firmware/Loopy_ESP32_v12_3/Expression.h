#pragma once
#include <math.h>
#include <stdint.h>
#include "LoopyTypes.h"
#include "EyeRenderer.h"
#include "SecondVideoDaily.h"

// Presentation overlays are independent of the reference Motion scheduler.
// With Face::Daily and no entry blend, the original v11 renderer is bit-exact.
namespace FocusBuddyEyes {
struct ExpressionVisual {
  EyeState eye;
  float upperY=-500.0f, upperSlope=0.0f;
  float lowerY=500.0f, lowerCurve=0.0f;
  float warmTint=0.0f, sleepLine=0.0f;
  float touchGlow=0.0f;uint8_t touchStyle=0;
  bool mirrorBrows=false;uint8_t phaseBadge=0;
};

class Expression {
 public:
  Expression(){last_=neutral();from_=last_;}
  Loopy::Face face() const{return face_;}
  uint32_t enteredAt() const{return enteredAt_;}
  // Returns false for repeated notifications: the motion is not restarted.
  bool setFace(Loopy::Face face,uint32_t now){
    if(face==face_)return false;
    from_=last_;face_=face;enteredAt_=now;return true;
  }
  ExpressionVisual sample(const EyeState &base,uint32_t now){
    const uint32_t age=now-enteredAt_;
    ExpressionVisual target=compute(face_,age,base);
    const uint32_t fade=face_==Loopy::Face::Waking?70u:220u;
    if(age<fade && changed()){
      const float a=smooth(float(age)/float(fade));
      target.eye=blendEye(from_.eye,target.eye,a);
      target.upperY=mixf(from_.upperY,target.upperY,a);
      target.upperSlope=mixf(from_.upperSlope,target.upperSlope,a);
      target.lowerY=mixf(from_.lowerY,target.lowerY,a);
      target.lowerCurve=mixf(from_.lowerCurve,target.lowerCurve,a);
      target.warmTint=mixf(from_.warmTint,target.warmTint,a);
      target.sleepLine=mixf(from_.sleepLine,target.sleepLine,a);
      target.mirrorBrows=from_.mirrorBrows||target.mirrorBrows;
    }
    last_=target;return target;
  }
  // Used only when a one-shot display override hands control back. Ordinary
  // repeated setFace() notifications still never restart an expression.
  void resumeFrom(const ExpressionVisual& shown,Loopy::Face desired,uint32_t now){
    from_=last_=shown;face_=desired;enteredAt_=now;forcedTransition_=true;
  }
  static ExpressionVisual blendVisual(const ExpressionVisual&a,const ExpressionVisual&b,float t){
    ExpressionVisual v=b;v.eye=blendEye(a.eye,b.eye,t);
    v.upperY=mixf(a.upperY,b.upperY,t);v.upperSlope=mixf(a.upperSlope,b.upperSlope,t);
    v.lowerY=mixf(a.lowerY,b.lowerY,t);v.lowerCurve=mixf(a.lowerCurve,b.lowerCurve,t);
    v.warmTint=mixf(a.warmTint,b.warmTint,t);v.sleepLine=mixf(a.sleepLine,b.sleepLine,t);
    v.mirrorBrows=a.mirrorBrows||b.mirrorBrows;return v;
  }
  static ExpressionVisual neutral(){
    ExpressionVisual v;
    v.eye={CENTER+EyeConfig::IRIS_RADIUS*SECOND_NEUTRAL.x,
      CENTER+EyeConfig::IRIS_RADIUS*SECOND_NEUTRAL.y,
      EyeConfig::IRIS_RADIUS*SECOND_NEUTRAL.rx,
      EyeConfig::IRIS_RADIUS*SECOND_NEUTRAL.ry,
      -10.0f};
    return v;
  }
  static bool same(const ExpressionVisual&a,const ExpressionVisual&b){
    return Renderer::dirty(a.eye,b.eye,true).empty() &&
      a.upperY==b.upperY && a.upperSlope==b.upperSlope &&
      a.lowerY==b.lowerY && a.lowerCurve==b.lowerCurve &&
      a.warmTint==b.warmTint && a.sleepLine==b.sleepLine &&
      a.touchGlow==b.touchGlow && a.touchStyle==b.touchStyle && a.phaseBadge==b.phaseBadge &&
      a.mirrorBrows==b.mirrorBrows;
  }
  static ExpressionVisual compute(Loopy::Face face,uint32_t age,const EyeState &base){
    ExpressionVisual v=neutral();
    const float t=float(age)*0.001f;
    switch(face){
      case Loopy::Face::Daily:v.eye=base;break;
      case Loopy::Face::Drowsy:{
        const float nod=0.5f-0.5f*cosf(t*1.65f);
        v.eye.pupilY+=10.0f+9.0f*nod;
        v.eye.lidY=halfPixel(97.0f+58.0f*nod);
        v.lowerY=236.0f;
        break;
      }
      case Loopy::Face::Asleep:
        v.eye.lidY=240.0f;
        // Quantised, dim respiratory envelope avoids forcing identical frames.
        v.sleepLine=float(int(35.0f+9.0f*(0.5f+0.5f*sinf(t*1.40f))))/255.0f;
        break;
      case Loopy::Face::Waking:{
        const float open=smooth(float(age)/150.0f);
        const float settle=smooth((float(age)-180.0f)/620.0f);
        v.eye.lidY=mixf(240.0f,-10.0f,open);
        const float scale=mixf(0.62f,1.0f,settle);
        v.eye.pupilRadiusX*=scale;v.eye.pupilRadiusY*=scale;
        v.eye.pupilY-=5.0f*(1.0f-settle);
        break;
      }
      case Loopy::Face::Listening:
        v.phaseBadge=1;v.eye.pupilRadiusX*=1.12f;v.eye.pupilRadiusY*=1.16f;
        v.eye.pupilY+=halfPixel(sinf(t*1.1f));break;
      case Loopy::Face::Thinking:
        v.phaseBadge=2;v.eye.pupilX+=27.0f+halfPixel(3.0f*sinf(t*0.85f));
        v.eye.pupilY-=13.0f+halfPixel(2.0f*cosf(t*0.85f));
        v.eye.lidY=8.0f;break;
      case Loopy::Face::Suspicious:
        v.eye.pupilY=143.0f;v.eye.pupilRadiusX*=0.90f;v.eye.pupilRadiusY*=0.90f;
        v.eye.pupilX+=halfPixel(1.8f*sinf(t*0.6f));
        v.upperY=109.0f;v.upperSlope=0.04f;v.lowerY=184.0f;v.lowerCurve=10.0f;
        v.mirrorBrows=true;break;
      case Loopy::Face::PlayfulAngry:
      case Loopy::Face::Angry:
        if(face==Loopy::Face::PlayfulAngry && age<540){
          v.phaseBadge=4;v.eye.pupilX+=halfPixel(6.0f*(1.0f-float(age)/540.0f)*sinf(t*49.0f));
        }
        v.eye.pupilY=144.0f;v.eye.pupilRadiusX*=0.83f;v.eye.pupilRadiusY*=0.98f;
        v.upperY=102.0f;v.upperSlope=0.39f;v.lowerY=221.0f;
        v.warmTint=0.31f;v.mirrorBrows=true;break;
      case Loopy::Face::Happy:{
        v.eye.pupilY=99.0f;v.eye.pupilRadiusX*=0.83f;v.eye.pupilRadiusY*=0.86f;
        const float bounce=0.5f-0.5f*cosf(t*2.3f);
        v.lowerY=174.0f;v.lowerCurve=39.0f+2.0f*bounce;
        v.eye.lidY=age<300?14.0f*(1.0f-smooth(float(age)/300.0f)):-10.0f;
        break;
      }
      case Loopy::Face::Sad:
        v.phaseBadge=3;v.eye.pupilY+=26.0f;v.eye.pupilRadiusX*=0.84f;v.eye.pupilRadiusY*=0.88f;
        v.upperY=103.0f;v.upperSlope=-0.17f;v.mirrorBrows=true;break;
      case Loopy::Face::Grumpy:
        v.eye.pupilY+=14.0f;v.eye.pupilX-=12.0f;v.eye.pupilRadiusY*=0.84f;
        v.upperY=119.0f;v.upperSlope=0.15f;v.lowerY=180.0f;v.lowerCurve=5.0f;
        v.warmTint=0.14f;v.mirrorBrows=true;break;
      case Loopy::Face::Alarm:
        v.eye.pupilRadiusX*=0.70f;v.eye.pupilRadiusY*=0.75f;
        v.eye.pupilX+=halfPixel(4.0f*sinf(t*1.3f));
        v.eye.pupilY-=5.0f;
        v.eye.lidY=-10.0f;break;
    }
    return v;
  }
  static void render(Renderer &renderer,const ExpressionVisual &v,
                     const Rect &area,uint16_t *output,bool rightEye=false){
    renderer.render(v.eye,area,output);
    const bool mask=v.upperY>-400.0f || v.lowerY<400.0f;
    if(!mask && v.warmTint<=0 && v.sleepLine<=0 && v.touchGlow<=0 && !v.phaseBadge)return;
    unsigned i=0;
    const float slope=(v.mirrorBrows && rightEye)?-v.upperSlope:v.upperSlope;
    const unsigned tint=unsigned(clampf(v.warmTint,0,1)*256.0f+0.5f);
    for(int y=area.y0;y<area.y1;++y)for(int x=area.x0;x<area.x1;++x,++i){
      uint16_t c=output[i];const float nx=(float(x)-CENTER)/EyeConfig::IRIS_RADIUS;
      if(mask){
        const float top=v.upperY+slope*(float(x)-CENTER);
        const float bottom=v.lowerY-v.lowerCurve*(1.0f-nx*nx);
        const float coverage=clampf(float(y)-top+0.5f,0,1)*clampf(bottom-float(y)+0.5f,0,1);
        c=scale565(c,unsigned(coverage*256.0f+0.5f));
      }
      if(tint && c){
        const unsigned r=((c>>11)&31)*255/31,g=((c>>5)&63)*255/63,b=(c&31)*255/31;
        const unsigned luminance=(3*r+6*g+b)/10;
        const unsigned wr=imin(255,int(luminance*13/10));
        const unsigned wg=luminance*48/100,wb=luminance*38/100;
        const uint16_t warm=uint16_t((wr>>3)<<11 | (wg>>2)<<5 | (wb>>3));
        c=blend565(c,warm,tint);
      }
      if(v.sleepLine>0){
        // Closed lid arc, faded toward the ends. It is intentionally dim,
        // not a falsely open eye or the LCD backlight being switched off.
        const float horizontal=clampf((72.0f-fabsf(float(x)-CENTER))/8.0f,0,1);
        const float sx=(float(x)-CENTER)/72.0f;
        const float lineY=132.0f+14.0f*(1.0f-sx*sx);
        const float line=horizontal*clampf(2.4f-fabsf(float(y)-lineY),0,1);
        const uint16_t colour=scale565(0xB6FC,unsigned(clampf(v.sleepLine*line,0,1)*256.0f));
        if(colour)c=blend565(c,colour,unsigned(clampf(line,0,1)*256.0f));
      }
      if(v.touchGlow>0){
        // Temporary luminous acknowledgement inside the visible LCD edge.
        // Draw after lids so a tap is visible even when the eyes are asleep.
        // Squared radius avoids an extra sqrt per pixel/frame.
        const float dx=float(x)-CENTER,dy=float(y)-CENTER;
        const float ring=clampf(1.0f-fabsf(dx*dx+dy*dy-11664.0f)/650.0f,0,1);
        const uint16_t glow=v.touchStyle==3?0xF7DFu:0xA7FFu;
        const unsigned amount=unsigned(clampf(ring*v.touchGlow,0,1)*230.0f);
        if(amount)c=blend565(c,glow,amount);
      }
      if(v.phaseBadge && x>=103 && x<=136 && y>=191 && y<=209){
        const int column=(x-103)/7,local=(x-103)%7;
        const int dy=y<200?200-y:y-200,dx=column<2?2-column:column-2;
        if(v.phaseBadge==1 && local<4 && dy<=8-2*dx)c=0x07FF;
        if(v.phaseBadge==2 && (column==0||column==2||column==4) && local<5 && dy<=2)c=0xFD20;
      }
      if(v.phaseBadge==3){
        const int dx=x-(rightEye?177:62),dy=y-184;
        if(dy>=-17 && dy<=3 && (dx*dx+4*dy*dy<=165 || (dy<0 && dx*dx<=(dy+18)*(dy+18)/6)))
          c=dy<-2 && dx<0?0xAFFF:0x05FF;
      }
      if(v.phaseBadge==4){
        const int xmark=rightEye?x-169:70-x,ymark=y-65;
        if(xmark>=0 && xmark<=18 && ((2*ymark+xmark>=6 && 2*ymark+xmark<=10) ||
           (2*ymark+xmark>=20 && 2*ymark+xmark<=24)))c=0xFD20;
      }
      output[i]=c;
    }
  }
 private:
  static EyeState blendEye(const EyeState&a,const EyeState&b,float t){
    return {mixf(a.pupilX,b.pupilX,t),mixf(a.pupilY,b.pupilY,t),
      mixf(a.pupilRadiusX,b.pupilRadiusX,t),mixf(a.pupilRadiusY,b.pupilRadiusY,t),mixf(a.lidY,b.lidY,t)};
  }
  bool changed()const{return forcedTransition_ || enteredAt_!=0 || face_!=Loopy::Face::Daily;}
  bool forcedTransition_=false;
  Loopy::Face face_=Loopy::Face::Daily;
  uint32_t enteredAt_=0;
  ExpressionVisual last_,from_;
};
}
