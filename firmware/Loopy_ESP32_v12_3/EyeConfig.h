#pragma once
#include <stdint.h>

namespace EyeConfig {
// Existing wiring. Both panels receive the same eye state.
constexpr int SCK = 12, MOSI = 11;
constexpr int LEFT_CS = 10, LEFT_DC = 13;
constexpr int RIGHT_CS = 4, RIGHT_DC = 5;
constexpr uint8_t LEFT_ROTATION = 0, RIGHT_ROTATION = 0;
constexpr uint32_t SPI_HZ = 40000000;
constexpr uint32_t FRAME_INTERVAL_US = 33333;

// Radius slightly exceeds the 120-pixel visible circle to avoid a software
// black annulus at the screen edge. The real non-emitting bezel remains.
constexpr float IRIS_RADIUS = 122.0f;
constexpr float BRIGHTNESS = 1.0f;
constexpr uint8_t IRIS_R = 190, IRIS_G = 224, IRIS_B = 228;
constexpr float HIGHLIGHT_STRENGTH = 0.85f;
constexpr float PUPIL_DEPTH = 0.10f;

// Both CS pins receive the SAME stream; both DC pins change together.
// Set false only to diagnose a hardware-specific broadcast issue.
constexpr bool BROADCAST_BOTH_PANELS = true;
constexpr uint8_t START_MODE = 0; // 0 Natural, 1 Attentive, 2 Lively
}
