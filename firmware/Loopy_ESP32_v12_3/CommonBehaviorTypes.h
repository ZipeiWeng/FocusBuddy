#pragma once
#include <stdint.h>
#include "ReferenceTypes.h"

namespace FocusBuddyEyes {
// Describes the dominant visible movement, not the absolute ending position.
// Image-right is +x, image-down is +y. A category is only used for scheduling:
// it never mirrors, rotates, scales, or changes a reference track.
enum BehaviorFamily : uint8_t {
  FAMILY_QUIET = 0,
  FAMILY_LEFT = 1,
  FAMILY_RIGHT = 2,
  FAMILY_UP = 3,
  FAMILY_DOWN = 4,
  FAMILY_ARC_LEFT = 5,
  FAMILY_ARC_RIGHT = 6,
  FAMILY_DIAGONAL = 7,
  FAMILY_BLINK = 8,
  FAMILY_MULTI_BLINK = 9,
  FAMILY_SCAN = 10
};
struct BehaviorEntry {
  const ReferenceClip *clip;
  uint8_t sourceVideo; // 1 = first upload, 2 = second upload
  uint8_t family;      // one of BehaviorFamily; not an angle or gaze coordinate
  bool approximate;   // true for coarse/partly reconstructed source geometry
};
} // namespace FocusBuddyEyes
