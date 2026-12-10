#pragma once
#include <stdint.h>
#include <math.h>

namespace LoopyArm {

// ===== 以后调整动作，只改这一组参数 =====
constexpr float UP_ANGLE_DEG = 120.0f;       // 上端
constexpr float SWING_RANGE_DEG = 90.0f;    // 幅度；下端 = 120 - 90 = 30
constexpr uint8_t WAVE_COUNT = 4;            // 一次为完整下挥和回抬
constexpr uint32_t LIFT_TIME_MS = 600;       // 第一次抬起
constexpr uint32_t DOWN_TIME_MS = 400;       // 下挥
constexpr uint32_t UP_TIME_MS = DOWN_TIME_MS; // 回抬与下挥等时
constexpr uint32_t RETURN_TIME_MS = 600;     // 最后回到 0
constexpr uint32_t ENDPOINT_HOLD_MS = 100;   // 上下端点保持
constexpr uint32_t HOME_HOLD_MS = 250;       // 回原位后保持，再报告完成
constexpr uint32_t JOG_HOLD_MS = 250;        // 手动定位后保持
constexpr float DOWN_ANGLE_DEG = UP_ANGLE_DEG - SWING_RANGE_DEG;

static_assert(UP_ANGLE_DEG > 0 && UP_ANGLE_DEG <= 180, "Invalid upper angle");
static_assert(SWING_RANGE_DEG > 0 && SWING_RANGE_DEG <= UP_ANGLE_DEG,
              "Invalid swing range");
static_assert(WAVE_COUNT > 0, "Invalid wave count");
static_assert(LIFT_TIME_MS && DOWN_TIME_MS && UP_TIME_MS && RETURN_TIME_MS,
              "Movement times must be positive");

struct Config {
    uint16_t minUs = 1000, maxUs = 2000;
    bool reverse = false, calibrated = false;
};
// Boot observation of the already commanded PWM. No measurement of shaft angle.
struct RetainedHome {
    uint16_t on = 0, off = 0;
    uint8_t prescale = 0;
    bool valid = false;
    bool matches(const Config &c, uint8_t currentPrescale, float usPerTick) const {
        if (!valid || !c.calibrated || on != 0 || !off || off >= 4096 ||
            prescale < 3 || prescale != currentPrescale || !(usPerTick > 0)) return false;
        return off == uint16_t(float(c.reverse ? c.maxUs : c.minUs) / usPerTick);
    }
};
enum class Phase : uint8_t {
    Disabled, Hold, Jog, Lift, SwingDown, SwingUp, ReturnHome
};
inline const char* phaseName(Phase p) {
    switch (p) {
        case Phase::Disabled: return "disabled";
        case Phase::Hold: return "hold";
        case Phase::Jog: return "jog";
        case Phase::Lift: return "lift";
        case Phase::SwingDown: return "swing_down";
        case Phase::SwingUp: return "swing_up";
        case Phase::ReturnHome: return "return_home";
    }
    return "disabled";
}
struct Status {
    Config config{};
    Phase phase = Phase::Disabled;
    bool enabled = false, positioned = false, moving = false, waving = false;
    float angleDeg = 90.0f;
    uint16_t pulseUs = 0;
    uint8_t completedSwings = 0, totalSwings = WAVE_COUNT;
    const char* lastError = "";
    bool awaitingOutput = false, settling = false;
};

class Motion {
    Config cfg_{};
    Phase phase_ = Phase::Disabled;
    bool enabled_ = false, positioned_ = false, waving_ = false;
    bool requireAck_ = false, pending_ = false, settling_ = false;
    float angle_ = 90, from_ = 90, target_ = 90;
    uint32_t segmentStart_ = 0, segmentMs_ = 0, holdAt_ = 0;
    uint8_t completed_ = 0;
    const char* error_ = "";

    static float clampAngle(float a) { return a < 0 ? 0 : a > 180 ? 180 : a; }
    bool fail(const char* reason) { error_ = reason; return false; }
    uint16_t pulse() const {
        const float a = cfg_.reverse ? 180.0f - angle_ : angle_;
        return uint16_t(lroundf(cfg_.minUs + (cfg_.maxUs - cfg_.minUs) * a / 180.0f));
    }
    uint32_t holdDuration() const {
        if (phase_ == Phase::ReturnHome) return HOME_HOLD_MS;
        if (phase_ == Phase::Jog) return JOG_HOLD_MS;
        return ENDPOINT_HOLD_MS;
    }
    void segment(Phase p, float to, uint32_t now, uint32_t ms) {
        phase_ = p; from_ = angle_; target_ = clampAngle(to);
        segmentStart_ = now; segmentMs_ = ms;
        pending_ = false; settling_ = false;
    }
    void nextSegment(uint32_t now) {
        settling_ = false;
        switch (phase_) {
            case Phase::Lift:
                segment(Phase::SwingDown, DOWN_ANGLE_DEG, now, DOWN_TIME_MS);
                break;
            case Phase::SwingDown:
                segment(Phase::SwingUp, UP_ANGLE_DEG, now, UP_TIME_MS);
                break;
            case Phase::SwingUp:
                ++completed_;
                if (completed_ < SWINGS)
                    segment(Phase::SwingDown, DOWN_ANGLE_DEG, now, DOWN_TIME_MS);
                else
                    segment(Phase::ReturnHome, 0, now, RETURN_TIME_MS);
                break;
            case Phase::ReturnHome:
                waving_ = false; phase_ = Phase::Hold;
                break;
            default:
                phase_ = Phase::Hold;
                break;
        }
    }
public:
    static constexpr uint8_t SWINGS = WAVE_COUNT;
    static bool validConfig(const Config& c) {
        return c.minUs >= 500 && c.minUs <= 1500 &&
               c.maxUs >= 1500 && c.maxUs <= 2500 && c.maxUs >= c.minUs + 200;
    }
    bool configure(const Config& c) {
        if (!validConfig(c)) return fail("invalid_pulse_limits");
        release(); cfg_ = c; return true;
    }
    Config config() const { return cfg_; }
    void requireOutputAcknowledgement(bool value) {
        if (!moving()) requireAck_ = value;
    }
    bool moving() const { return phase_ != Phase::Disabled && phase_ != Phase::Hold; }

    bool resumeHome(const RetainedHome &prior, uint8_t prescale, float usPerTick, uint32_t now) {
        if (enabled_ || positioned_ || phase_ != Phase::Disabled || error_[0] ||
            !prior.matches(cfg_, prescale, usPerTick)) return false;
        // Repeat only the previous home output. Never sweep through centre.
        enabled_ = true;
        angle_ = 0;
        segment(Phase::Jog, 0, now, 0);
        pending_ = true;
        return true;
    }
    bool centre(uint32_t now) {
        if (moving()) return fail("arm_busy_stop_first");
        if (enabled_ && positioned_) return jog(90, now);
        enabled_ = true; positioned_ = true; waving_ = false;
        angle_ = 90; completed_ = 0; error_ = "";
        // 首次居中是显式定位命令，不代表测到了真实转轴角度。
        if (requireAck_) {
            segment(Phase::Jog, 90, now, 0);
            pending_ = true;
        } else {
            phase_ = Phase::Hold;
        }
        return true;
    }
    bool jog(float a, uint32_t now) {
        if (!isfinite(a) || a < 0 || a > 180) return fail("angle_range_0_180");
        if (moving()) return fail("arm_busy_stop_first");
        if (!enabled_ || !positioned_) {
            if (fabsf(a - 90) < .01f) return centre(now);
            return fail("centre_first");
        }
        const uint32_t ms = uint32_t(fabsf(a - angle_) * 14.0f) + 250;
        segment(Phase::Jog, a, now, ms); error_ = ""; return true;
    }
    bool home(uint32_t now) { return jog(0, now); }
    bool start(uint32_t now) {
        if (!cfg_.calibrated) return fail("calibration_required");
        if (!enabled_ || !positioned_) return fail("centre_first");
        if (moving()) return fail("arm_busy");
        if (fabsf(angle_) > .5f) return fail("home_first");
        completed_ = 0; waving_ = true; error_ = "";
        segment(Phase::Lift, UP_ANGLE_DEG, now, LIFT_TIME_MS);
        return true;
    }
    // A normal change of activity ends the gesture without losing the
    // known commanded position. A release or a fault must never restart it.
    bool finishAtHome(uint32_t now) {
        if (!waving_ || !positioned_ || !enabled_ || !cfg_.calibrated) return false;
        if (phase_ == Phase::ReturnHome) return true;
        if (pending_) return false;
        segment(Phase::ReturnHome, 0, now, RETURN_TIME_MS);
        return true;
    }
    void release() {
        enabled_ = false; positioned_ = false; waving_ = false;
        pending_ = false; settling_ = false;
        phase_ = Phase::Disabled; segmentMs_ = 0; error_ = "";
    }

    // 确认的是驱动板已接受这条脉宽，不是舵机真实到位反馈。
    void outputWritten(uint16_t sentUs, uint32_t now) {
        if (!enabled_ || !pending_ || sentUs != pulse()) return;
        positioned_ = true;
        pending_ = false; settling_ = true; holdAt_ = now;
    }
    void tick(uint32_t now) {
        if (!moving() || pending_) return;
        if (settling_) {
            // 防止调用方传入比 I2C 写入完成时间更旧的时间戳。
            const uint32_t elapsed = now - holdAt_;
            if (elapsed < 0x80000000u && elapsed >= holdDuration()) nextSegment(now);
            return;
        }
        const uint32_t elapsed = now - segmentStart_;
        if (elapsed >= 0x80000000u) return;
        const float t = segmentMs_ ? fminf(1.0f, float(elapsed) / segmentMs_) : 1.0f;
        const float eased = t * t * (3.0f - 2.0f * t);
        angle_ = clampAngle(from_ + (target_ - from_) * eased);
        if (elapsed < segmentMs_) return;
        angle_ = target_;
        // 端点必须实际下发，之后再计保持时间，不能立即反向。
        pending_ = true;
        if (!requireAck_) outputWritten(pulse(), now);
    }
    Status status() const {
        Status s;
        s.config = cfg_; s.phase = phase_;
        s.enabled = enabled_; s.positioned = positioned_;
        s.moving = moving(); s.waving = waving_; s.angleDeg = angle_;
        s.pulseUs = enabled_ ? pulse() : 0;
        s.completedSwings = completed_; s.totalSwings = SWINGS;
        s.lastError = error_; s.awaitingOutput = pending_; s.settling = settling_;
        return s;
    }
};
} // namespace LoopyArm
