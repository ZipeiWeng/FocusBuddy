#pragma once
#include <stdint.h>
namespace LoopySettings {
// Milliseconds; all durations must remain below 2^31 for wrap-safe arithmetic.
struct Timing {
  uint32_t presenceStaleMs=15000;
  uint32_t evidenceStaleMs=15000;
  uint32_t wakeAnimationMs=800;
  uint32_t inputWindowMs=10000;
  uint32_t wakeDrowsyMs=8000;
  uint32_t chatDrowsyMs=30000;
  uint32_t dailySleepMs=120000;
  uint32_t chatFallbackMs=300000;
  uint32_t clarificationCooldownMs=300000;
  uint32_t firmWarningAfterMs=600000;
  uint32_t firmWarningRepeatMs=15000; // Voice only. Each gesture waits for return to home.
  uint32_t relapseWindowMs=5000;
  uint32_t focusRecoveryMs=300000;
  uint32_t hmmCooldownMs=20000;
  uint32_t mutterMinimumMs=480000;
  uint32_t mutterMaximumMs=900000;
  uint32_t mutterQuietMs=30000;
  uint32_t responseWaitMs=15000;
  uint32_t voiceWatchdogMs=30000;
  uint32_t speechWatchdogMs=90000;
};
}
