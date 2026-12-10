#pragma once
#include <Arduino.h>
#include <esp_system.h>
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include "WiFiSettings.h"
#include "TouchInput.h"
#include "ArmMotion.h"

namespace LoopyHardware {
constexpr int SDA0 = 8, SCL0 = 9, SDA1 = 1, SCL1 = 2;
constexpr uint8_t PCA_ADDRESS = 0x40, SERVO_CHANNEL = 0;
constexpr uint32_t PWM_UPDATE_MS = 20;
constexpr uint32_t MAX_CONTROL_GAP_MS = 500;

TwoWire rightBus(1);
Adafruit_PWMServoDriver servo(PCA_ADDRESS, Wire);
Loopy::TouchInput touch;
LoopyArm::Motion arm;
bool servoReady = false, waving = false;
bool pcaReachable = false;
bool pulseEnabled = false, offPending = false;
uint32_t lastWrite = 0, lastControl = 0;
uint16_t lastPulse = 0;
float microsecondsPerTick = 0;
uint8_t servoPrescale = 0;
LoopyArm::RetainedHome retainedHome;
bool manualHomePending = false;
const char* hardwareError = "";

inline bool deviceAt(TwoWire& b, uint8_t a) {
    b.beginTransmission(a); return b.endTransmission() == 0;
}
inline void scan() {
    for (unsigned k = 0; k < 2; ++k) {
        TwoWire& b = k ? rightBus : Wire;
        Serial0.printf("I2C%u:", k);
        for (uint8_t a = 8; a < 0x78; ++a)
            if (deviceAt(b, a)) Serial0.printf(" 0x%02X", a);
        Serial0.println();
    }
}
inline LoopyArm::Status armStatus() {
    auto s = arm.status();
    if (hardwareError[0]) s.lastError = hardwareError;
    return s;
}

// 关闭输出必须得到 I2C 成功返回；失败时由 tick 继续重试。
inline bool tryFullOff() {
    if (!pcaReachable) return false;
    const bool ok = servo.setPWM(SERVO_CHANNEL, 0, 4096) == 0;
    lastWrite = millis();
    if (ok) {
        offPending = false; pulseEnabled = false; lastPulse = 0;
    }
    return ok;
}
inline void releasePulse() {
    offPending = true; pulseEnabled = false; lastPulse = 0;
    if (!tryFullOff()) hardwareError = "舵机关闭指令未确认，正在重试，请检查接线";
}
inline void emergencyStop() {
    retainedHome.valid = false;
    manualHomePending = false;
    arm.release(); waving = false; hardwareError = "";
    releasePulse();
}
inline void releaseArm() { emergencyStop(); }
inline void fault(const char* reason) {
    emergencyStop();
    hardwareError = reason;
    Serial0.printf("[ARM] %s\n", reason);
}
inline bool configureArm(const LoopyArm::Config& c) {
    if (!LoopyArm::Motion::validConfig(c)) return arm.configure(c);
    emergencyStop(); return arm.configure(c);
}

inline bool writePulse(uint16_t us, bool force = false) {
    if (!servoReady || !RobotConfig::ENABLE_SERVO_MOVES || offPending) return false;
    const auto c = arm.config();
    if (us < c.minUs) us = c.minUs;
    if (us > c.maxUs) us = c.maxUs;
    if (pulseEnabled && us == lastPulse && !force) return true;

    // 与驱动库相同，按预分频值和振荡器设置换算脉宽。
    const uint16_t ticks = uint16_t(float(us) / microsecondsPerTick);
    const bool ok = servo.setPWM(SERVO_CHANNEL, 0, ticks) == 0;
    lastWrite = millis();
    if (!ok) {
        // 通信恢复后不自动续动，必须由用户重新定位。
        fault("舵机通信失败，本次动作已取消，请检查接线后重新居中");
        return false;
    }
    lastPulse = us; pulseEnabled = true;
    arm.outputWritten(us, millis());
    return true;
}
inline bool available() {
    if (!servoReady || !RobotConfig::ENABLE_SERVO_MOVES) {
        hardwareError = "舵机驱动未就绪"; return false;
    }
    if (offPending && !tryFullOff()) {
        hardwareError = "舵机输出尚未确认关闭，请检查接线"; return false;
    }
    return true;
}
inline bool centreArm(uint32_t now) {
    retainedHome.valid = false;
    manualHomePending = false;
    (void)now;
    if (!available()) return false;
    hardwareError = "";
    const uint32_t current = millis();
    if (!arm.centre(current)) return false;
    lastControl = current;
    return writePulse(arm.status().pulseUs, true);
}
inline bool jogArm(float angle, uint32_t now) {
    retainedHome.valid = false;
    manualHomePending = false;
    (void)now;
    if (!available() || hardwareError[0]) return false;
    const uint32_t current = millis();
    if (!arm.jog(angle, current)) return false;
    lastControl = current;
    return writePulse(arm.status().pulseUs);
}
inline bool homeArm(uint32_t now) { return jogArm(0, now); }
inline bool confirmAndHome(uint32_t now) {
    if (!arm.config().calibrated || arm.moving()) return false;
    if (arm.status().positioned) return homeArm(now);
    if (!centreArm(now)) return false;
    manualHomePending = true;
    return true;
}
inline bool startWave(uint32_t now) {
    (void)now;
    if (!available() || hardwareError[0]) return false;
    const uint32_t current = millis();
    if (!arm.start(current)) return false;
    lastControl = current;
    waving = true;
    Serial0.printf("[ARM] start: %s, %.0f <-> %.0f deg, %u cycles\n",
        "focus_warning",
        double(LoopyArm::UP_ANGLE_DEG), double(LoopyArm::DOWN_ANGLE_DEG),
        unsigned(LoopyArm::WAVE_COUNT));
    return true;
}
// Read before servo.begin() resets the PCA9685. No position is inferred
// from the default 'disabled' angle. A cold/cleared driver has no proof.
inline LoopyArm::RetainedHome priorOutput() {
    LoopyArm::RetainedHome prior;
    const auto reason = esp_reset_reason();
    if (reason != ESP_RST_SW && reason != ESP_RST_EXT && reason != ESP_RST_POWERON) return prior;
    auto reg = [](uint8_t address) -> int {
        Wire.beginTransmission(PCA_ADDRESS);
        Wire.write(address);
        if (Wire.endTransmission(false) != 0 ||
            Wire.requestFrom(PCA_ADDRESS, uint8_t(1)) != 1) return -1;
        return Wire.read();
    };
    const int mode = reg(0x00), scale = reg(0xfe);
    if (mode < 0 || (mode & 0x50) || scale < 3) return prior;
    const uint8_t first = 0x06 + 4 * SERVO_CHANNEL;
    const int onL = reg(first), onH = reg(first+1), offL = reg(first+2), offH = reg(first+3);
    if (onL != 0 || onH != 0 || offL < 0 || offH < 0 || offH > 15) return prior;
    prior.prescale = uint8_t(scale);
    prior.off = uint16_t(offL | (offH << 8));
    prior.valid = prior.off != 0;
    return prior;
}
inline bool canResumeHome() {
    const auto s = armStatus();
    return servoReady && RobotConfig::ENABLE_SERVO_MOVES && !offPending && !s.enabled &&
        !s.positioned && !s.lastError[0] && retainedHome.matches(s.config, servoPrescale, microsecondsPerTick);
}
inline bool resumeHome() {
    const bool eligible = canResumeHome();
    const auto prior = retainedHome;
    retainedHome.valid = false;
    if (!eligible || !available()) return false;
    lastControl = millis();
    if (!arm.resumeHome(prior, servoPrescale, microsecondsPerTick, lastControl)) return false;
    return writePulse(arm.status().pulseUs, true);
}
inline bool readServoTiming() {
    Wire.beginTransmission(PCA_ADDRESS);
    Wire.write(uint8_t(0xFE)); // PCA9685 的预分频寄存器
    if (Wire.endTransmission(false) != 0) return false;
    if (Wire.requestFrom(PCA_ADDRESS, uint8_t(1)) != 1) return false;
    const int prescale = Wire.read();
    const uint32_t oscillator = servo.getOscillatorFrequency();
    if (prescale < 3 || !oscillator) return false;
    const float hz = float(oscillator) / (4096.0f * (prescale + 1));
    if (hz < 45 || hz > 55) return false;
    servoPrescale = uint8_t(prescale);
    microsecondsPerTick = 1000000.0f * (prescale + 1) / oscillator;
    return true;
}
inline LoopyArm::RetainedHome begin() {
    Wire.begin(SDA0, SCL0); Wire.setClock(100000); Wire.setTimeOut(25);
    rightBus.begin(SDA1, SCL1); rightBus.setClock(100000); rightBus.setTimeOut(25);
    arm.requireOutputAcknowledgement(true);
    pcaReachable = deviceAt(Wire, PCA_ADDRESS);
    auto prior = pcaReachable ? priorOutput() : LoopyArm::RetainedHome{};
    if (pcaReachable) pcaReachable = servo.begin();
    servoReady = pcaReachable;
    if (servoReady) {
        servo.setPWMFreq(50);
        if (!readServoTiming()) {
            servoReady = false;
            releasePulse(); // 即使时钟配置无效，仍重试关闭输出。
            hardwareError = "无法读取舵机驱动时钟配置，请检查接线后重启";
        } else {
            releasePulse();
        }
    }
    touch.begin(Wire, rightBus, millis()); scan();
    if (!servoReady || offPending || hardwareError[0]) prior.valid = false;
    lastControl = millis();
    Serial0.printf("PCA9685: %s; touch: %s / %s\n",
        servoReady ? "OK" : "missing", touch.status(0).driver(), touch.status(1).driver());
    return prior;
}
inline void tick(uint32_t now) {
    (void)now;
    // 不用触摸读取之前保存的旧时间戳。
    const uint32_t current = millis();
    const uint32_t gap = current - lastControl;
    lastControl = current;
    if (arm.moving() && gap > MAX_CONTROL_GAP_MS) {
        fault("手臂控制更新中断超过 0.5 秒，已取消动作，请重新居中");
        return;
    }
    if (!arm.status().enabled) {
        if ((offPending || pulseEnabled) && uint32_t(current - lastWrite) >= PWM_UPDATE_MS) {
            offPending = true; tryFullOff();
        }
        return;
    }
    // 规划和实际写入使用同一个更新节奏。
    if (uint32_t(current - lastWrite) < PWM_UPDATE_MS) return;
    lastWrite = current;
    arm.tick(current);
    if (manualHomePending && !arm.moving()) {
        manualHomePending = false;
        if (arm.status().positioned && !hardwareError[0]) homeArm(current);
    }
    const auto s = arm.status();
    waving = s.waving;
    writePulse(s.pulseUs, s.awaitingOutput);
}
} // namespace LoopyHardware
