#pragma once
#include <stdint.h>

namespace FocusBuddyEyes { namespace BehaviorTuning {
struct Range { uint32_t lo,hi; };
// These are authored continuous-operation decisions, not a frequency estimate
// from the edited reference movies. Source clips themselves always run at 1x.
constexpr Range INITIAL_HOLD={300,650};
constexpr Range FIRST_ACCENT_WAIT={2000,3600};
constexpr Range ENTRY={95,165};
constexpr Range HOLD[3]={{450,1250},{800,1900},{250,850}};
constexpr Range QUIET_AFTER[3]={{300,700},{500,1000},{200,500}};
constexpr Range SHORT_ACCENT_WAIT[3]={{3000,5500},{4500,7000},{2200,4200}};
constexpr Range LONG_ACCENT_WAIT[3]={{6000,10500},{7500,12500},{4500,8000}};
constexpr Range BLINK_WAIT[3]={{1200,3000},{1700,3700},{800,2200}};
constexpr Range INITIAL_BLINK_WAIT={800,1300};
constexpr Range MULTI_GAP={85,280};
constexpr uint32_t CLOSED_RELEASE_MS=110,LONG_GAP_MS=2500;
constexpr uint8_t DOUBLE_PERCENT=25,TRIPLE_PERCENT=7,SLOW_PERCENT=18;
} }
