#include <cassert>

#include "LoopyState.h"

using Loopy::Action;
using Loopy::ActionType;
using Loopy::Cue;
using Loopy::Face;
using Loopy::StateMachine;
using Loopy::VoiceMode;

static unsigned drain(StateMachine &state, ActionType type, Cue cue = Cue::None) {
    unsigned matches = 0;
    Action action;
    while (state.popAction(action)) {
        if (action.type == type && (cue == Cue::None || action.cue == cue)) {
            ++matches;
        }
    }
    return matches;
}

#ifdef CHECK_DAILY_MOODS
#include "ArmMotion.h"

static void check_wave_expression() {
    using Loopy::waveDisplayFace;
    using LoopyArm::Motion;
    using LoopyArm::Phase;

    Motion arm;
    LoopyArm::Config calibration;
    calibration.calibrated = true;
    assert(arm.configure(calibration));
    assert(arm.centre(0));
    arm.tick(260);
    assert(arm.home(300));
    for (uint32_t now = 300; now <= 2200; now += 20) arm.tick(now);
    assert(!arm.moving());
    assert(waveDisplayFace(Face::Listening, arm.status().waving, true) == Face::Listening);
    assert(arm.start(2200));

    bool sawDown = false, sawUp = false, sawReturn = false;
    for (uint32_t now = 2200; now <= 12000 && arm.status().waving; now += 20) {
        const auto status = arm.status();
        sawDown |= status.phase == Phase::SwingDown;
        sawUp |= status.phase == Phase::SwingUp;
        sawReturn |= status.phase == Phase::ReturnHome;
        assert(waveDisplayFace(Face::Listening, status.waving, true) == Face::PlayfulAngry);
        assert(waveDisplayFace(Face::Thinking, status.waving, false) == Face::Angry);
        arm.tick(now);
    }
    assert(sawDown && sawUp && sawReturn);
    assert(arm.status().phase == Phase::Hold && arm.status().completedSwings == Motion::SWINGS);
    assert(waveDisplayFace(Face::Listening, arm.status().waving, true) == Face::Listening);

    assert(arm.start(12000));
    arm.release();
    assert(waveDisplayFace(Face::Daily, arm.status().waving, true) == Face::Daily);
}

static void check_daily_moods() {
    using Loopy::DailyMood;
    using Loopy::Presence;
    static_assert(Loopy::validFace(Face::Sad));
    static_assert(Loopy::validFace(Face::Grumpy));
    static_assert(Loopy::validFace(Face::PlayfulAngry));
    static_assert(!Loopy::validFace(static_cast<Face>(255)));

    StateMachine state;
    state.reset(0);
    state.onPresence(Presence::Present, 100);
    drain(state, ActionType::Speak);
    assert(!state.setDailyMood(DailyMood::Happy, 900, true));
    assert(state.setDailyMood(DailyMood::Sad, 950, false));
    state.tick(951);
    assert(state.snapshot(951).face == Face::Sad);
    assert(!state.snapshot(951).listening);
    assert(drain(state, ActionType::Sound, Cue::MoodSad) == 1);

    state.onTap(1000);
    assert(state.onVoiceStart(1040));
    assert(state.snapshot(1100).face == Face::Listening);
    state.onVoiceEnd(1400);
    assert(state.snapshot(1400).face == Face::Thinking);
    drain(state, ActionType::Sound);
    assert(state.setDailyMood(DailyMood::Happy, 1500, true));
    assert(state.snapshot(1500).face == Face::Happy);
    assert(!state.snapshot(1500).listening);
    assert(drain(state, ActionType::Sound, Cue::MoodHappy) == 1);
    state.tick(1830);
    assert(!state.snapshot(1830).listening);
    assert(drain(state, ActionType::Sound, Cue::Listen) == 1);
    state.tick(2280);
    assert(state.snapshot(2280).inputRemainingMs == 10000);
    state.tick(12280);
    assert(!state.snapshot(12280).listening);
    assert(state.snapshot(12280).mood == DailyMood::Neutral);
    assert(state.snapshot(12280).face == Face::Drowsy);
    assert(drain(state, ActionType::InputTimeout) == 1);

    assert(state.setDailyMood(DailyMood::Grumpy, 12300, false));
    assert(state.snapshot(12300).face == Face::Grumpy);
    assert(state.setDailyMood(DailyMood::Angry, 12400, false));
    assert(state.snapshot(12400).face == Face::PlayfulAngry);
    state.tick(12401);
    assert(drain(state, ActionType::Wave) == 0);
    assert(state.setDailyMood(DailyMood::Sleepy, 12500, false));
    assert(state.snapshot(12500).face == Face::Drowsy);
    state.startFocus("study", 12600);
    assert(state.snapshot(12600).mood == DailyMood::Neutral);
    assert(!state.setDailyMood(DailyMood::Sad, 12700, false));
}
#endif

#ifdef CHECK_FOCUS_DEMO
#include "SpeechGate.h"

static void check_focus_demo() {
    using Loopy::Evidence;
    using Loopy::Phrase;
    using Loopy::Presence;

    StateMachine state;
    state.reset(0);
    state.onPresence(Presence::Present, 50);
    state.startFocus("Write the report", 100);
    state.cancelInput(110);
    drain(state, ActionType::Speak);
    assert(state.setFocusDemo(true, 200));
    state.onEvidence(Evidence::Unrelated, "leisure", 1000);
    assert(state.snapshot(1000).face == Face::Suspicious);
    state.tick(5999);
    assert(state.snapshot(5999).warningLevel == 0);
    assert(drain(state, ActionType::Speak) == 0);

    state.tick(6000);
    assert(state.snapshot(6000).face == Face::PlayfulAngry);
    Action action;
    assert(state.popAction(action));
    assert(action.type == ActionType::Speak && action.phrase == Phrase::SoftWarn2 && !action.replyAfter);
    assert(!state.popAction(action));
    state.onPresence(Presence::Present, 8000);
    state.onEvidence(Evidence::Unrelated, "leisure", 8000);
    state.tick(10999);
    assert(state.snapshot(10999).warningLevel == 1);
    assert(!state.popAction(action));
    state.tick(11000);
    assert(state.snapshot(11000).face == Face::Angry);
    assert(state.popAction(action));
    assert(action.type == ActionType::Speak && action.phrase == Phrase::DemoFirmWarn && !action.replyAfter);
    const auto queued_firm_warning = Loopy::speechContext(state.snapshot(11000), action.phrase, action.replyAfter);
    assert(Loopy::speechStillRelevant(queued_firm_warning, state.snapshot(11000)));
    assert(state.popAction(action));
    assert(action.type == ActionType::Wave && action.value == 1);
    assert(!state.popAction(action));

    state.onEvidence(Evidence::Related, "work", 11100);
    assert(state.snapshot(11100).face == Face::Daily);
    assert(!Loopy::speechStillRelevant(queued_firm_warning, state.snapshot(11100)));
    state.onEvidence(Evidence::Unrelated, "second activity", 11400);
    assert(state.snapshot(11400).face == Face::Suspicious);
    assert(!Loopy::speechStillRelevant(queued_firm_warning, state.snapshot(11400)));
    state.onEvidence(Evidence::Unrelated, "different activity", 15000);
    state.tick(19999);
    assert(state.snapshot(19999).warningLevel == 0);
    assert(drain(state, ActionType::Speak) == 0);
    state.tick(20000);
    assert(state.popAction(action) && action.phrase == Phrase::SoftWarn2);
    state.onPresence(Presence::Present, 20100);
    state.onEvidence(Evidence::Related, "work", 20300);
    state.tick(25000);
    assert(state.snapshot(25000).warningLevel == 0);
    assert(state.snapshot(25000).face == Face::Daily);
    assert(drain(state, ActionType::Wave) == 0);
    state.endFocus(25100);
    assert(!state.snapshot(25100).focusDemo);
}
#endif

int main() {
    StateMachine state;
    state.reset(0);
    state.onTap(10);
    assert(state.snapshot(10).voiceMode == VoiceMode::Wake);
    assert(state.snapshot(10).inputRemainingMs == 10000);
    assert(drain(state, ActionType::Sound, Cue::Listen) == 1);
    state.tick(10009);
    assert(state.snapshot(10009).listening);
    state.tick(10010);
    assert(!state.snapshot(10010).listening);
    assert(drain(state, ActionType::InputTimeout) == 1);
    state.tick(11000);
    assert(drain(state, ActionType::InputTimeout) == 0);

    state.onTap(11000);
    assert(state.onVoiceStart(20999));
    state.tick(21100);
    assert(state.snapshot(21100).humanTalking);
    assert(drain(state, ActionType::InputTimeout) == 0);
    state.onVoiceEnd(21400);
    assert(state.snapshot(21400).face == Face::Thinking);
    assert(!state.snapshot(21400).listening);
    state.setHostVoicePending(true);
    state.tick(37000);
    // The genuine turn can stay in progress while the host is rendering audio.
    assert(state.snapshot(37000).processing);
    assert(state.snapshot(37000).listening);
    assert(state.onVoiceStart(37001));
    state.onVoiceEnd(37500);
    assert(drain(state, ActionType::InputTimeout) == 0);

    state.onSpeechStart(39000, true);
    assert(!state.snapshot(39000).listening);
    state.onSpeechEnd(40500, true);
    assert(state.snapshot(40500).replyPreparing);
    assert(!state.snapshot(40500).listening);
    assert(drain(state, ActionType::Sound, Cue::Listen) == 1);
    state.tick(40949);
    assert(!state.snapshot(40949).listening);
    state.tick(40950);
    assert(state.snapshot(40950).face == Face::Listening);
    assert(state.snapshot(40950).inputRemainingMs == 10000);
    assert(state.onVoiceStart(41000));
    state.onVoiceEnd(42000);
    state.setHostVoicePending(false);
    state.tick(57000);
    assert(!state.snapshot(57000).processing);
    assert(!state.snapshot(57000).listening);

    // A heartbeat alone cannot grant admission to ordinary ambient speech.
    state.setHostVoicePending(true);
    assert(!state.onVoiceStart(57001));
    state.onSpeechStart(57500, true);
    state.onSpeechEnd(58000, true);
    state.startAlarm(58100);
    state.tick(58450);
    assert(!state.snapshot(58450).listening);
    assert(!state.snapshot(58450).replyPreparing);
    assert(drain(state, ActionType::InputTimeout) == 0);

#ifdef CHECK_DAILY_MOODS
    check_daily_moods();
    check_wave_expression();
#endif
#ifdef CHECK_FOCUS_DEMO
    check_focus_demo();
#endif
}
