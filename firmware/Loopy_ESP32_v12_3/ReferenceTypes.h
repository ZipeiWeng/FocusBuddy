#pragma once
#include <stdint.h>

namespace FocusBuddyEyes {
struct ReferenceSample { float x, y, rx, ry, closure; };
struct ReferenceClip {
  const ReferenceSample *samples;
  uint16_t count;
  uint16_t sourceStartFrame;
  uint16_t fps;
  const char *name;
};

inline uint32_t referenceDurationMs(const ReferenceClip &clip) {
  return (uint32_t(clip.count) * 1000u + clip.fps - 1u) / clip.fps;
}
inline ReferenceSample mixReference(const ReferenceSample &a,
                                    const ReferenceSample &b, float t) {
  return {a.x+(b.x-a.x)*t, a.y+(b.y-a.y)*t,
          a.rx+(b.rx-a.rx)*t, a.ry+(b.ry-a.ry)*t,
          a.closure+(b.closure-a.closure)*t};
}
inline uint16_t referenceIndex(const ReferenceClip &clip, uint32_t elapsedMs) {
  const uint64_t f=uint64_t(elapsedMs)*clip.fps/1000u;
  return uint16_t(f>=clip.count?clip.count-1u:f);
}
// Exact rational frame clock; clamp rather than wrap. Last sample occupies
// its complete source-frame interval. There is no temporal easing/filtering.
inline ReferenceSample sampleReference(const ReferenceClip &clip, uint32_t elapsedMs) {
  const uint64_t numerator=uint64_t(elapsedMs)*clip.fps;
  const uint64_t index=numerator/1000u;
  if(index+1u>=clip.count) return clip.samples[clip.count-1u];
  return mixReference(clip.samples[index],clip.samples[index+1u],
                      float(numerator%1000u)/1000.0f);
}
} // namespace FocusBuddyEyes
