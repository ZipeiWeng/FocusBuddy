#pragma once
#include "ReferenceTypes.h"

namespace FocusBuddyEyes {
// SECOND upload: f79481727b4c84001dceee958853f27f.mp4, 30 FPS.
// Neutral is an IMAGE-APPARENT annulus fit from image-left eye, f987..1076.
// The source has only ~22x24 eye pixels and 4:2:0 chroma blocks. These are
// threshold/radial-fit estimates, not recovered physical pupil dimensions.
// Outer-eye motion is removed before normalizing the inner-hole coordinates.
constexpr ReferenceSample SECOND_NEUTRAL = {
    0.00285033f, 0.00415330f, 0.80224036f, 0.66435270f, 0.0f};
constexpr uint16_t SECOND_NEUTRAL_SOURCE_START_FRAME = 987;
constexpr uint16_t SECOND_NEUTRAL_SOURCE_FRAME_COUNT = 90;
constexpr uint32_t SECOND_QUIET_HOLD_MS = 3000;

// f108 is the open sample immediately before closing, f114 is open again.
// Only the visible aperture-height curve is sampled here. The x/y/rx/ry
// fields use the above neutral template, not measured blink-time pupil fits.
// closure = 1 - cyan visible height / pre-blink visible height, median over
// colour thresholds. It is an aperture proxy with roughly 1 source-pixel
// uncertainty. The observed remaining crescent is retained, not forced black.
constexpr ReferenceSample SECOND_FAST_BLINK_SAMPLES[] = {
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.00000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.50000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.66666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.66666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.66666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.33333333f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.00000000f}
};
constexpr ReferenceClip SECOND_FAST_BLINK = {
 SECOND_FAST_BLINK_SAMPLES, 7, 108, 30, "Second video short blink"};
// The quick glance has lower geometric certainty than the neutral fit.
// Coarse manual contour estimate from f488..492 after housing registration.
// Timing and upward/slightly-right direction are visible; values below are
// deliberately rounded (not subpixel recovery). Source aperture is only
// about 10 px, and motion/colour compression give roughly +/-0.2R uncertainty.
constexpr ReferenceSample SECOND_QUICK_GLANCE_SAMPLES[] = {
 {0.00285f, 0.00415f,0.80224f,0.66435f,0.0f},
 {0.03285f,-0.04585f,0.80224f,0.66435f,0.0f},
 {0.07285f,-0.17585f,0.80224f,0.66435f,0.0f},
 {0.10285f,-0.29585f,0.80224f,0.66435f,0.0f},
 {0.12285f,-0.35585f,0.80224f,0.66435f,0.0f}
};
constexpr ReferenceClip SECOND_QUICK_GLANCE = {
 SECOND_QUICK_GLANCE_SAMPLES,5,488,30,"Second video upward glance (coarse)"};
constexpr bool SECOND_QUICK_GLANCE_AVAILABLE = true;
constexpr bool SECOND_QUICK_GLANCE_LOW_RESOLUTION_ESTIMATE = true;
// Longer source blink f2282..2295 (first sample approximately open).
// Onset f2283 to reopened f2295 spans 400 ms. The stored 14 samples span
// 433.333 ms including the preceding sample. This darker source has only
// roughly 10 pixels across its eye: closure is a colour-height proxy, and
// low/high threshold disagreement is recorded in daily_slow_blink.csv.
// A value of 1 means no above-threshold cyan extent, not proof of zero light.
constexpr ReferenceSample SECOND_SLOW_BLINK_SAMPLES[] = {
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.10000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.18333333f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.55000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.66666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.66666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,1.00000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,1.00000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.91666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.55000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.50000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.55000000f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.26666667f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.28333333f},
 {0.00285033f,0.00415330f,0.80224036f,0.66435270f,0.00000000f}
};
constexpr ReferenceClip SECOND_SLOW_BLINK = {
 SECOND_SLOW_BLINK_SAMPLES,14,2282,30,"Second video longer blink (height proxy)"};
constexpr bool SECOND_SLOW_BLINK_AVAILABLE = true;
} // namespace FocusBuddyEyes
