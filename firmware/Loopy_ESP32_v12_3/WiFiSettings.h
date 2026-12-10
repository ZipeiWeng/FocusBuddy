#pragma once

// Copy these values from your previously working Wi-Fi robot sketch.
// Keep the same CONTROL_TOKEN so existing PC requests continue to work.
namespace RobotConfig {
constexpr bool WIFI_ENABLED = true;
const char WIFI_SSID[] = "";
const char WIFI_PASSWORD[] = "";
const char CONTROL_TOKEN[] = "";

constexpr bool ENABLE_SERVO_MOVES = true;
constexpr bool ENABLE_SPEAKER_TONES = true;
constexpr uint32_t WIFI_RETRY_MS = 15000;
}
