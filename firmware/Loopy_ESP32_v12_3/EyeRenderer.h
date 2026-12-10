#pragma once
#include <math.h>
#include <stdint.h>
#include "EyeConfig.h"
#include "EyeTextures.h"

// Full 240px panel with a slightly overscanned sphere. The physical circular
// LCD/bezel still defines the visible edge; there is no inset software disc.
// All three material tables are const Flash assets. Only the caller owns an
// RGB565 output buffer; Renderer allocates no frame buffer or geometry LUT.
namespace FocusBuddyEyes {
constexpr int PANEL = 240, PATCH = 240, OFFSET = 0;
constexpr float CENTER = 119.5f, LID_CURVE = 4.0f;
namespace Assets = FocusBuddyEyeTextures;

static_assert(EyeConfig::IRIS_RADIUS > 120.0f && EyeConfig::IRIS_RADIUS <= 126.0f,
              "Full-panel renderer requires slight overscan beyond the physical R120 circle.");
static_assert(Assets::kPanel == PANEL, "Regenerate EyeTextures.h for this panel.");
static_assert(EyeConfig::IRIS_RADIUS == Assets::kBaked_IRIS_RADIUS &&
              EyeConfig::BRIGHTNESS == Assets::kBaked_BRIGHTNESS &&
              EyeConfig::IRIS_R == Assets::kBaked_IRIS_R &&
              EyeConfig::IRIS_G == Assets::kBaked_IRIS_G &&
              EyeConfig::IRIS_B == Assets::kBaked_IRIS_B &&
              EyeConfig::HIGHLIGHT_STRENGTH == Assets::kBaked_HIGHLIGHT_STRENGTH &&
              EyeConfig::PUPIL_DEPTH == Assets::kBaked_PUPIL_DEPTH,
              "Material settings changed: rerun generate_eye_textures.py to rebuild EyeTextures.h.");

inline float clampf(float x, float lo, float hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}
inline float mixf(float a, float b, float t) { return a + (b-a)*t; }
inline float smooth(float t) { t=clampf(t,0,1);return t*t*(3-2*t); }
inline float halfPixel(float x) { return roundf(x*2.0f)*0.5f; }
inline int imin(int a,int b) { return a<b?a:b; }
inline int imax(int a,int b) { return a>b?a:b; }

struct EyeState { float pupilX, pupilY, pupilRadiusX, pupilRadiusY, lidY; };
struct Rect {
  int x0=PATCH,y0=PATCH,x1=0,y1=0;
  bool empty() const { return x1<=x0 || y1<=y0; }
  int width() const { return x1-x0; }
  int height() const { return y1-y0; }
  void include(int x,int y,int right,int bottom) {
    x=imax(0,x);y=imax(0,y);right=imin(PATCH,right);bottom=imin(PATCH,bottom);
    if(right<=x || bottom<=y)return;
    x0=imin(x0,x);y0=imin(y0,y);x1=imax(x1,right);y1=imax(y1,bottom);
  }
  static Rect full(){Rect r;r.include(0,0,PATCH,PATCH);return r;}
};

// RGB565 channel interpolation with an 8-bit fractional weight in [0,256].
// Red/blue are separated by16 bits during multiplication so interpolation
// fractions cannot leak between their packed fields. Intermediate arithmetic
// fits in32 bits; no runtime floating-point colour conversion is required.
inline uint16_t blend565(uint16_t a,uint16_t b,unsigned alpha) {
  if(!alpha)return a;
  if(alpha>=256)return b;
  const unsigned inv=256-alpha;
  const uint32_t ar=((uint32_t(a)&0xf800u)<<5)|(a&31u);
  const uint32_t br=((uint32_t(b)&0xf800u)<<5)|(b&31u);
  const uint32_t rb=(ar*inv+br*alpha+0x00800080u)>>8;
  const uint32_t g=(((a&0x07e0u)*inv+(b&0x07e0u)*alpha+0x1000u)>>8)&0x07e0u;
  return uint16_t(((rb>>5)&0xf800u)|g|(rb&31u));
}
inline uint16_t scale565(uint16_t c,unsigned alpha) {
  if(alpha>=256)return c;
  if(!alpha)return 0;
  const uint32_t rb=((((uint32_t(c)&0xf800u)<<5)|(c&31u))*alpha+0x00800080u)>>8;
  const uint32_t g=(((c&0x07e0u)*alpha+0x1000u)>>8)&0x07e0u;
  return uint16_t(((rb>>5)&0xf800u)|g|(rb&31u));
}

class Renderer {
 public:
  void begin() {} // Material tables are already in Flash.

  static Rect dirty(const EyeState &a,const EyeState &b,bool previousValid) {
    if(!previousValid || a.pupilX!=b.pupilX || a.pupilY!=b.pupilY ||
       a.pupilRadiusX!=b.pupilRadiusX || a.pupilRadiusY!=b.pupilRadiusY || a.lidY!=b.lidY)
      return Rect::full();
    return Rect{};
  }

  // Output uses rect.width() stride. Pupil position/axes remain continuously
  // parameterized; the material lookup does not snap or alter the ellipse.
  void render(const EyeState &s,const Rect &rect,uint16_t *output) const {
    if(rect.empty())return;
    if(s.lidY>=PANEL){
      const int n=rect.width()*rect.height();
      for(int i=0;i<n;++i)output[i]=0;
      return;
    }
    const float radius=EyeConfig::IRIS_RADIUS, invRadius=1.0f/radius;
    const bool valid=s.pupilRadiusX>0.25f && s.pupilRadiusY>0.25f;
    const float invRX=valid?1.0f/s.pupilRadiusX:0.0f;
    const float invRY=valid?1.0f/s.pupilRadiusY:0.0f;
    // One square root per frame, never per pixel. This first-order AA scale
    // affects only edge softness, not the ellipse's exact F=0 boundary.
    const float edgeScale=valid?0.5f*sqrtf(s.pupilRadiusX*s.pupilRadiusY):1.0f;
    const float texScale=float(Assets::kPupilSize-1)*65536.0f/(2*Assets::kPupilExtent);
    const int32_t uStart=int32_t(roundf(((rect.x0-s.pupilX)*invRX+Assets::kPupilExtent)*texScale));
    const int32_t vStart=int32_t(roundf(((rect.y0-s.pupilY)*invRY+Assets::kPupilExtent)*texScale));
    const int32_t uStep=int32_t(roundf(invRX*texScale)),vStep=int32_t(roundf(invRY*texScale));
    // Small aesthetic corneal shift only. Does not modify pupil geometry.
    const int highlightX=int(roundf(0.054f*(s.pupilX-CENTER)));
    const int highlightY=int(roundf(0.054f*(s.pupilY-CENTER)));
    const float outerScale=radius*(1.0f/3.0f);
    const float nxStart=(rect.x0-CENTER)*invRadius;
    const float qxStart=(rect.x0-s.pupilX)*invRX;
    int32_t v=vStart;
    unsigned index=0;
    for(int y=rect.y0;y<rect.y1;++y,v+=vStep){
      const float ny=(y-CENTER)*invRadius;
      const float qy=(y-s.pupilY)*invRY,qy2=qy*qy;
      const float lidRow=y-s.lidY+0.5f-LID_CURVE;
      const float outerRow=0.5f+(1-ny*ny)*outerScale;
      float nx=nxStart,qx=qxStart;
      int32_t u=uStart;
      for(int x=rect.x0;x<rect.x1;++x,nx+=invRadius,qx+=invRX,u+=uStep){
        const uint16_t sphere=Assets::kSphereRGB565[y*PANEL+x];
        const float nx2=nx*nx;
        const float lidCoverage=clampf(lidRow+LID_CURVE*nx2,0,1);
        if(!sphere || lidCoverage<=0){output[index++]=0;continue;}
        const float outerCoverage=clampf(outerRow-nx2*outerScale,0,1);
        if(outerCoverage<=0){output[index++]=0;continue;}
        uint16_t colour=sphere;
        if(valid){
          const float distance=(qx*qx+qy2-1)*edgeScale;
          const unsigned pupilAlpha=unsigned(clampf(0.5f-distance,0,1)*256.0f+0.5f);
          if(distance<3 && pupilAlpha<256){
            const float rim=smooth((3-distance)*(1.0f/3.0f));
            colour=scale565(colour,unsigned((1-0.24f*rim)*256+0.5f));
          }
          if(pupilAlpha){
            uint16_t pupil=pupilBilinear(u,v);
            const int hx=x-highlightX,hy=y-highlightY;
            if(hx>=0 && hx<PANEL && hy>=0 && hy<PANEL){
              const unsigned shine=Assets::kHighlightAlpha[hy*PANEL+hx];
              if(shine)pupil=blend565(pupil,Assets::kHighlightRGB565,shine+(shine==255));
            }
            colour=blend565(colour,pupil,pupilAlpha);
          }
        }
        const unsigned coverage=unsigned(lidCoverage*outerCoverage*256.0f+0.5f);
        output[index++]=scale565(colour,coverage);
      }
    }
  }

 private:
  static uint16_t pupilBilinear(int32_t u,int32_t v){
    constexpr int last=(Assets::kPupilSize-1)*65536-1;
    u=u<0?0:(u>last?last:u);v=v<0?0:(v>last?last:v);
    const unsigned x=unsigned(u)>>16,y=unsigned(v)>>16;
    const unsigned fx=(unsigned(u)>>8)&255u,fy=(unsigned(v)>>8)&255u;
    const unsigned i=y*Assets::kPupilSize+x;
    const uint16_t top=blend565(Assets::kPupilRGB565[i],Assets::kPupilRGB565[i+1],fx);
    const uint16_t bottom=blend565(Assets::kPupilRGB565[i+Assets::kPupilSize],
                                  Assets::kPupilRGB565[i+Assets::kPupilSize+1],fx);
    return blend565(top,bottom,fy);
  }
};
static_assert(sizeof(Renderer)<=4,"Renderer must not allocate per-instance image storage.");
} // namespace FocusBuddyEyes
