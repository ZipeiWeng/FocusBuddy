#include <cassert>
#include <initializer_list>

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

static void check_resume_stationary_home() {
    LoopyArm::Motion arm;
    LoopyArm::Config cfg;
    LoopyArm::RetainedHome prior;
    prior.valid = true;
    prior.prescale = 121;
    prior.off = 200;
    assert(!prior.matches(cfg,121,5));
    cfg.calibrated = true;
    assert(prior.matches(cfg,121,5));
    assert(!prior.matches(cfg,122,5));
    assert(!prior.matches(cfg,121,0));
    for (auto rejected : {0, 1, 199, 201, 4096, 4296}) {
        prior.off = rejected;
        assert(!prior.matches(cfg,121,5));
    }
    prior.off = 200;
    prior.on = 4096;
    assert(!prior.matches(cfg,121,5));
    prior.on = 0;
    prior.valid = false;
    assert(!prior.matches(cfg,121,5));
    prior.valid = true;
    cfg.reverse = true;
    assert(!prior.matches(cfg,121,5));
    prior.off = 400;
    assert(arm.configure(cfg));
    arm.requireOutputAcknowledgement(true);
    assert(arm.resumeHome(prior,121,5,20));
    assert(!arm.status().positioned && arm.status().awaitingOutput);
    assert(arm.status().pulseUs==2000 && arm.status().angleDeg==0);
    arm.outputWritten(1500,30);
    assert(!arm.status().positioned);
    arm.outputWritten(2000,40);
    arm.tick(400);
    assert(arm.status().positioned && arm.status().phase==LoopyArm::Phase::Hold);
    assert(!arm.status().waving && !arm.moving() && arm.status().angleDeg==0);
    assert(!arm.resumeHome(prior,121,5,401));
}

static void check_wave_expression() {
    using Loopy::waveDisplayFace;
    using Loopy::Presence;
    using Loopy::Evidence;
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

    unsigned downStrokes = 0, upStrokes = 0;
    auto previousPhase = Phase::Lift;
    uint32_t previousDownAt = 0;
    bool sawReturn = false;
    for (uint32_t now = 2200; now <= 12000 && arm.status().waving; now += 20) {
        const auto status = arm.status();
        if (status.phase != previousPhase) {
            if (status.phase == Phase::SwingDown) {
                assert(downStrokes == upStrokes && status.angleDeg == LoopyArm::UP_ANGLE_DEG);
                if (previousDownAt) assert(now - previousDownAt == 1000);
                previousDownAt = now;
                ++downStrokes;
            } else if (status.phase == Phase::SwingUp) {
                assert(downStrokes == upStrokes + 1 && status.angleDeg == LoopyArm::DOWN_ANGLE_DEG);
                assert(now - previousDownAt == 500);
                ++upStrokes;
            }
            previousPhase = status.phase;
        }
        sawReturn |= status.phase == Phase::ReturnHome;
        assert(waveDisplayFace(Face::Listening, status.waving, true) == Face::PlayfulAngry);
        assert(waveDisplayFace(Face::Thinking, status.waving, false) == Face::Angry);
        arm.tick(now);
    }
    assert(downStrokes == 4 && upStrokes == 4 && sawReturn);
    assert(arm.status().totalSwings == 4 && arm.status().angleDeg == 0);
    assert(arm.status().phase == Phase::Hold && arm.status().completedSwings == Motion::SWINGS);
    assert(waveDisplayFace(Face::Listening, arm.status().waving, true) == Face::Listening);

    assert(arm.start(12000));
    // Reproduce the observed sequence where the PC reported an explicit
    // UNKNOWN roughly two seconds into an otherwise healthy wave.
    for (uint32_t now = 12000; now <= 14000; now += 20) arm.tick(now);
    assert(arm.status().completedSwings == 1);
    const float previous = arm.status().angleDeg;
    assert(arm.finishAtHome(14000));
    for (uint32_t now = 14000; now < 15000; now += 20) {
        if (arm.status().waving) assert(arm.finishAtHome(now));
        arm.tick(now);
        assert(arm.status().angleDeg <= previous);
    }
    assert(arm.status().completedSwings == 1 && !arm.status().waving);
    assert(arm.status().positioned && arm.status().enabled && arm.status().angleDeg == 0);
    assert(arm.start(15000));
    for (uint32_t now = 15000; now < 24000; now += 20) arm.tick(now);
    assert(arm.status().completedSwings == Motion::SWINGS && arm.status().phase == Phase::Hold);
    assert(arm.start(24000));
    arm.tick(24200);
    assert(arm.finishAtHome(24200));
    arm.release();
    assert(!arm.finishAtHome(24300) && !arm.start(25000));
    assert(waveDisplayFace(Face::Daily, arm.status().waving, true) == Face::Daily);

    StateMachine state;
    state.reset(0);
    state.startFocus("test", 1);
    state.onPresence(Presence::Present, 2);
    assert(!state.snapshot(3).evidenceMessageFresh);
    state.onEvidence(Evidence::Unrelated, "a", 100);
    assert(state.snapshot(101).evidenceFresh);
    state.onEvidence(Evidence::Unknown, "", 2100);
    assert(state.snapshot(2100).evidenceMessageFresh && !state.snapshot(2100).evidenceFresh);
    assert(!state.snapshot(32100).evidenceMessageFresh);
    state.endFocus(33000);
    assert(!state.snapshot(33001).evidenceMessageFresh);

    // Production hardware waits for each endpoint write to be acknowledged.
    // Cancel during lift, endpoint dwell, both swing directions and return.
    constexpr uint32_t returnAt = LoopyArm::LIFT_TIME_MS + LoopyArm::ENDPOINT_HOLD_MS +
        Motion::SWINGS * (LoopyArm::DOWN_TIME_MS + LoopyArm::UP_TIME_MS + 2 * LoopyArm::ENDPOINT_HOLD_MS);
    for (uint32_t elapsed : {200u, 640u, 900u, 1500u, 2000u, returnAt + 40u,
                             returnAt + LoopyArm::RETURN_TIME_MS + 80u}) {
        Motion physical;
        physical.requireOutputAcknowledgement(true);
        assert(physical.configure(calibration));
        auto tick = [&](uint32_t now) {
            physical.tick(now);
            const auto current = physical.status();
            if (current.awaitingOutput) physical.outputWritten(current.pulseUs, now);
        };
        assert(physical.centre(0));
        for (uint32_t t = 0; t < 400; t += 20) tick(t);
        assert(physical.home(400));
        for (uint32_t t = 400; t < 2400; t += 20) tick(t);
        assert(physical.start(2400));
        const uint32_t stop = 2400 + elapsed;
        for (uint32_t t = 2400; t <= stop; t += 20) tick(t);
        assert(physical.finishAtHome(stop));
        float angle = physical.status().angleDeg;
        for (uint32_t t = stop + 20; t < stop + 1000; t += 20) {
            tick(t);
            assert(physical.status().angleDeg <= angle);
            angle = physical.status().angleDeg;
        }
        assert(physical.status().phase == Phase::Hold && angle == 0);
        assert(physical.start(stop + 1000));
        for (uint32_t t = stop + 1000; t < stop + 9000; t += 20) tick(t);
        assert(physical.status().completedSwings == Motion::SWINGS);
        assert(physical.status().phase == Phase::Hold && physical.status().angleDeg == 0);
    }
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
    Action action;
    state.onEvidence(Evidence::Unrelated, "leisure", 1000);
    assert(state.snapshot(1000).face == Face::Suspicious);
    state.tick(5999);
    assert(state.snapshot(5999).warningLevel == 0);
    assert(!state.popAction(action));  // No beep or speech while squinting.

    state.tick(6000);
    assert(state.snapshot(6000).face == Face::PlayfulAngry);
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

    // A classification change can finish a short spoken warning, but it
    // cannot start a queued one. Presence and context still gate both.
    for (const auto next : {Evidence::Unknown, Evidence::Related}) {
        auto playing = state;
        playing.onSpeechStart(11010, false);
        playing.onEvidence(next, "switch", 11020);
        const auto changed = playing.snapshot(11020);
        assert(!Loopy::speechStillRelevant(queued_firm_warning, changed));
        assert(Loopy::speechStillRelevant(queued_firm_warning, changed, true));
        assert(changed.warningLevel == 0);
        assert(drain(playing, ActionType::Wave) == 0);
    }
    for (int interruption : {0, 1, 2, 3, 4}) {
        auto playing = state;
        playing.onSpeechStart(11010, false);
        switch (interruption) {
            case 0: playing.startAlarm(11020); break;
            case 1: playing.setTask("different task", 11020); break;
            case 2: playing.endFocus(11020); break;
            case 3: playing.onPresence(Presence::Absent, 11020); break;
            case 4: playing.onPresence(Presence::Unknown, 11020); break;
        }
        const auto changed = playing.snapshot(11020);
        assert(!Loopy::speechStillRelevant(queued_firm_warning, changed));
        assert(!Loopy::speechStillRelevant(queued_firm_warning, changed, true));
    }

    state.onEvidence(Evidence::Related, "work", 11100);
    assert(state.snapshot(11100).face == Face::Daily);
    assert(!Loopy::speechStillRelevant(queued_firm_warning, state.snapshot(11100)));
    state.onEvidence(Evidence::Unrelated, "second activity", 11400);
    assert(state.snapshot(11400).face == Face::Angry);
    assert(!Loopy::speechStillRelevant(queued_firm_warning, state.snapshot(11400)));
    assert(state.popAction(action) && action.type == ActionType::Speak && action.phrase == Phrase::DemoFirmWarn);
    assert(state.popAction(action) && action.type == ActionType::Wave);
    assert(action.waveEpisode == state.snapshot(11400).episodeId);
    // The old arm is still returning. Do not queue a second simultaneous move.
    state.deferFocusWave();
    state.tick(11600);
    assert(!state.popAction(action));
    state.onFocusWaveHome(11900);
    state.tick(11901);
    assert(state.popAction(action) && action.type == ActionType::Wave);
    assert(!state.popAction(action));
    state.onEvidence(Evidence::Unrelated, "different activity", 15000);
    state.tick(17300);
    assert(!state.popAction(action));
    state.onFocusWaveHome(17500);
    state.tick(17501);
    assert(state.popAction(action) && action.type == ActionType::Wave);
    assert(!state.popAction(action));
    state.onPresence(Presence::Present, 20100);
    state.onEvidence(Evidence::Related, "work", 20300);
    state.onFocusWaveHome(21200);
    state.tick(25000);
    assert(state.snapshot(25000).warningLevel == 0);
    assert(state.snapshot(25000).face == Face::Daily);
    assert(drain(state, ActionType::Wave) == 0);
    state.endFocus(25100);
    assert(!state.snapshot(25100).focusDemo);
}

static void check_alarm_and_focus_gestures() {
    using Loopy::Evidence;
    using Loopy::Phrase;
    using Loopy::Presence;
    for (bool demo : {false, true}) {
        StateMachine s;
        s.reset(0);
        s.onPresence(Presence::Present, 10);
        if (demo) {
            s.startFocus("study", 20);
            assert(s.setFocusDemo(true, 30));
        }
        drain(s, ActionType::Speak);
        s.startAlarm(100);
        assert(s.snapshot(100).alarmActive);
        Action a;
        unsigned bells = 0, gestures = 0;
        while (s.popAction(a)) {
            if (a.type == ActionType::Sound && a.cue == Cue::Alarm) ++bells;
            if (a.type == ActionType::Wave) {
                assert(a.value == 2);
                ++gestures;
            }
        }
        // Timer and alarm sounds never authorise motion, with or without demo timing.
        assert(bells == 1 && gestures == 0);
        s.stopAlarm(7100);
        assert(!s.snapshot(7100).alarmActive);
        bool audioStopped = false;
        while (s.popAction(a)) {
            assert(a.type != ActionType::Wave); // Wave(0) used to release a parked arm.
            if (a.type == ActionType::StopAudio) audioStopped = true;
        }
        assert(audioStopped);
        if (!demo) continue;

        s.onPresence(Presence::Present, 8000);
        s.onEvidence(Evidence::Unrelated, "video", 8000);
        s.tick(13000);
        assert(s.popAction(a) && a.type == ActionType::Speak && a.phrase == Phrase::SoftWarn2);
        assert(!s.popAction(a));
        s.onPresence(Presence::Present, 18000);
        s.onEvidence(Evidence::Unrelated, "video", 18000);
        assert(s.snapshot(18000).warningLevel == 2);
        assert(s.popAction(a) && a.type == ActionType::Speak && a.phrase == Phrase::DemoFirmWarn);
        assert(s.popAction(a) && a.type == ActionType::Wave && a.value == 1);
        assert(a.waveEpisode == s.snapshot(18000).episodeId);
        assert(!s.popAction(a));
    }
}

static void check_rest_outside_warning() {
    using Loopy::ArmIntent;
    using Loopy::Evidence;
    using Loopy::Presence;
    using Loopy::focusArmIntent;
    for (int change=0; change<10; ++change) {
        StateMachine s;
        s.reset(0);
        s.startFocus("test", 1);
        assert(s.setFocusDemo(true, 2));
        s.onPresence(Presence::Present, 10);
        s.onEvidence(Evidence::Unrelated, "clip", 10);
        s.tick(5010);
        assert(s.snapshot(5010).warningLevel==1);
        assert(focusArmIntent(s.snapshot(5010), true, true)==ArmIntent::ReturnHome);
        s.onPresence(Presence::Present, 10010);
        s.onEvidence(Evidence::Unrelated, "clip", 10010);
        auto firm=s.snapshot(10010);
        assert(focusArmIntent(firm,true,true)==ArmIntent::Wave);
        assert(focusArmIntent(firm,false,true)==ArmIntent::ReturnHome);
        assert(focusArmIntent(firm,false,false)==ArmIntent::Stop);
        switch(change) {
            case 0: s.endFocus(11000); break;
            case 1: s.setTask("other",11000); break;
            case 2: s.startAlarm(11000); break;
            case 3: s.onPresence(Presence::Absent,11000); break;
            case 4: s.onPresence(Presence::Unknown,11000); break;
            case 5: s.onEvidence(Evidence::Unknown,"",11000); break;
            case 6: s.onEvidence(Evidence::Related,"work",11000); break;
            case 7: s.onEvidence(Evidence::Uncertain,"",11000); break;
            case 8: s.onEvidence(Evidence::Pending,"",11000); break;
            case 9: s.startAlarm(11000); s.stopAlarm(11001); break;
        }
        auto after=s.snapshot(11002);
        for (bool wave : {false,true})
            assert(focusArmIntent(after,wave,true)==ArmIntent::ReturnHome);
        assert(focusArmIntent(after,false,false)==ArmIntent::Stop);
#ifdef CHECK_DAILY_MOODS
        LoopyArm::Motion m;
        LoopyArm::Config cfg;
        cfg.calibrated=true;
        assert(m.configure(cfg) && m.centre(0) && m.home(1));
        for(uint32_t t=1; t<3000; t+=20) m.tick(t);
        assert(m.start(10010));
        for(uint32_t t=10010; t<11000; t+=20) m.tick(t);
        assert(m.status().angleDeg>0);
        for(uint32_t t=11002; t<13000; t+=20){
            if (m.status().waving && focusArmIntent(after,false,true)==ArmIntent::ReturnHome)
                assert(m.finishAtHome(t));
            m.tick(t);
        }
        assert(m.status().positioned && m.status().enabled && m.status().angleDeg==0 && !m.moving());
        m.release();
        assert(!m.finishAtHome(13000) && !m.status().enabled);
#endif
    }
}

static void check_focus_recovery() {
    using Loopy::Evidence;
    using Loopy::Phrase;
    using Loopy::Presence;
    auto escalated = [](uint32_t start) {
        StateMachine state;
        state.reset(start);
        state.onPresence(Presence::Present, start);
        state.startFocus("build robot", start);
        assert(state.setFocusDemo(true, start));
        drain(state, ActionType::Speak);
        state.onEvidence(Evidence::Unrelated, "video", start);
        state.tick(start + 5000);
        assert(drain(state, ActionType::Speak) == 1);
        state.onPresence(Presence::Present, start + 10000);
        state.onEvidence(Evidence::Unrelated, "video", start + 10000);
        assert(state.snapshot(start + 10000).warningLevel == 2);
        assert(drain(state, ActionType::Wave) == 1);
        return state;
    };
    Action a;
    auto state = escalated(0);
    // A completed batch alone is insufficient. The PC must still see distraction.
    state.onFocusWaveHome(15700);
    state.tick(15701);
    assert(!state.popAction(a));
    state.onEvidence(Evidence::Unrelated, "another tab", 15900);
    assert(state.popAction(a) && a.type == ActionType::Wave);
    state.onPresence(Presence::Present, 20000);
    state.onEvidence(Evidence::Unrelated, "film", 20000);
    state.onFocusWaveHome(21600);
    state.tick(21601);
    assert(state.popAction(a) && a.type == ActionType::Wave);
    state.tick(24999);
    assert(!state.popAction(a));
    state.tick(25000);
    assert(state.popAction(a) && a.type == ActionType::Speak && a.phrase == Phrase::DemoFirmWarn);
    assert(!state.popAction(a)); // Repeated voice cannot queue another movement.
    state.onEvidence(Evidence::Unknown, "", 25100);
    state.onFocusWaveHome(26000);
    state.tick(26001);
    assert(!state.popAction(a));
    state.onEvidence(Evidence::Related, "new title", 26100);
    state.onEvidence(Evidence::Unrelated, "video", 31000);
    assert(state.popAction(a) && a.phrase == Phrase::DemoFirmWarn);
    assert(state.popAction(a) && a.type == ActionType::Wave);

    for (uint32_t gap : {4999u, 5000u, 5001u, 26000u, 299999u, 300000u}) {
        for (uint32_t start : {0u, 0xffffc000u}) {
            auto s = escalated(start);
            const uint32_t stop = start + 11000;
            for (uint32_t dt = 0; dt < gap; dt += 5000) {
                s.onPresence(Presence::Present, stop + dt);
                s.onEvidence(Evidence::Related, "work", stop + dt);
                assert(s.snapshot(stop + dt).warningLevel == 0);
                assert(!s.popAction(a));
            }
            const uint32_t back = stop + gap;
            s.onPresence(Presence::Present, back);
            s.onEvidence(Evidence::Unrelated, "phone_video", back);
            if (gap >= 300000) {
                assert(s.snapshot(back).face == Face::Suspicious);
                s.tick(back + 4999);
                assert(!s.popAction(a));
                s.tick(back + 5000);
            }
            assert(s.popAction(a) && a.type == ActionType::Speak);
            if (gap < 300000) {
                assert(s.snapshot(back).warningLevel == 2);
                assert(a.phrase == Phrase::DemoFirmWarn);
                assert(s.popAction(a) && a.type == ActionType::Wave);
            } else assert(a.phrase == Phrase::SoftWarn2);
            assert(!s.popAction(a));
        }
    }
    // Time without observations cannot be counted as five minutes of work.
    state = escalated(0);
    state.onEvidence(Evidence::Related, "work", 11000);
    state.onPresence(Presence::Present, 320000);
    assert(!state.popAction(a));
    state.onEvidence(Evidence::Unrelated, "video", 320000);
    assert(state.popAction(a) && a.phrase == Phrase::DemoFirmWarn);
    assert(drain(state, ActionType::Wave) == 1);
    state.setTask("new task", 325500);
    assert(state.setFocusDemo(true, 325501));
    drain(state, ActionType::Speak);
    state.onEvidence(Evidence::Unrelated, "video", 326000);
    state.tick(331000);
    assert(state.popAction(a) && a.phrase == Phrase::SoftWarn2);
    assert(!state.popAction(a));

    for (int interruption : {0, 1, 2}) {
        auto s = escalated(0);
        for (unsigned t = 11000; t <= 311000; t += 5000) {
            if (t == 161000) {
                if (interruption == 0) s.onEvidence(Evidence::Unknown, "", t);
                if (interruption == 1) s.onPresence(Presence::Absent, t);
                if (interruption == 2) { s.startAlarm(t); s.stopAlarm(t + 100); }
                drain(s, ActionType::Speak);
                continue;
            }
            s.onPresence(Presence::Present, t);
            s.onEvidence(Evidence::Related, "work", t);
            assert(drain(s, ActionType::Wave) == 0);
        }
        s.onEvidence(Evidence::Unrelated, "video", 312000);
        assert(s.popAction(a) && a.phrase == Phrase::DemoFirmWarn);
        assert(s.popAction(a) && a.type == ActionType::Wave);
    }

    // A pending relapse cannot interrupt speech or survive a return to work.
    auto busy = escalated(0);
    busy.onEvidence(Evidence::Related, "work", 11000);
    busy.onSpeechStart(17000, false);
    busy.onEvidence(Evidence::Unrelated, "phone_video", 18000);
    assert(!busy.popAction(a));
    busy.onEvidence(Evidence::Related, "work", 18100);
    busy.onSpeechEnd(18200, false);
    busy.tick(18201);
    assert(!busy.popAction(a));

    // Outside demo mode the normal relapse window still applies.
    LoopySettings::Timing timing;
    timing.firmWarningAfterMs = 10000;
    StateMachine normal(timing);
    normal.reset(0);
    normal.onPresence(Presence::Present, 0);
    normal.startFocus("study", 0);
    drain(normal, ActionType::Speak);
    normal.onEvidence(Evidence::Unrelated, "video", 0);
    assert(drain(normal, ActionType::Speak) == 1);
    normal.onPresence(Presence::Present, 10000);
    normal.onEvidence(Evidence::Unrelated, "video", 10000);
    assert(drain(normal, ActionType::Wave) == 1);
    normal.onEvidence(Evidence::Related, "work", 11000);
    normal.onEvidence(Evidence::Unrelated, "video", 17000);
    normal.tick(21999);
    assert(!normal.popAction(a));
    normal.tick(22000);
    assert(drain(normal, ActionType::Wave) == 1);
}

#ifdef CHECK_DAILY_MOODS
static void check_repeated_empty_hand_motion() {
    StateMachine s;
    s.reset(0);
    s.onPresence(Loopy::Presence::Present, 10);
    s.startFocus("study", 20);
    assert(s.setFocusDemo(true, 30));
    drain(s, ActionType::Speak);
    LoopyArm::Motion m;
    LoopyArm::Config cfg;
    cfg.calibrated = true;
    assert(m.configure(cfg) && m.centre(0) && m.home(100));
    unsigned waves = 0, fullGroups = 0, returns = 0, firmVoices = 0;
    for (uint32_t t = 100; t <= 43000; t += 20) {
        if (t % 2000 == 0) {
            s.onPresence(Loopy::Presence::Present, t);
            s.onEvidence(t < 32000 ? Loopy::Evidence::Unrelated : Loopy::Evidence::Related, "tab", t);
        }
        if (t == 32000) assert(m.finishAtHome(t));
        const bool wasMoving = m.status().waving;
        m.tick(t);
        if (wasMoving && !m.status().waving) {
            assert(m.status().angleDeg == 0);
            if (m.status().completedSwings == 4) ++fullGroups;
            s.onFocusWaveHome(t);
            ++returns;
        }
        s.tick(t);
        Action a;
        while (s.popAction(a)) {
            if (a.type == ActionType::Speak && a.phrase == Loopy::Phrase::DemoFirmWarn) ++firmVoices;
            if (a.type != ActionType::Wave) continue;
            assert(t < 32000 && a.waveEpisode == s.snapshot(t).episodeId);
            assert(!m.moving() && m.start(t));
            ++waves;
        }
    }
    assert(waves == 4 && fullGroups == 3 && returns == waves && firmVoices == 2);
    assert(s.snapshot(43000).warningLevel == 0 && !m.moving());
}
#endif

static void check_focus_demo_interruptions() {
    using Loopy::Evidence;
    using Loopy::Phrase;
    using Loopy::Presence;
    StateMachine state;
    state.reset(0);
    state.onPresence(Presence::Present, 50);
    state.startFocus("study", 100);
    drain(state, ActionType::Speak);
    assert(state.setFocusDemo(true, 200));
    Action action;
    state.onEvidence(Evidence::Unrelated, "leisure", 1000);
    state.onEvidence(Evidence::Related, "work", 5990);  // Stop after 4.99 seconds.
    state.tick(6000);
    assert(state.snapshot(6000).face == Face::Daily);
    assert(!state.popAction(action));

    auto restart = [&](uint32_t start) {
        state.onEvidence(Evidence::Unrelated, "leisure", start);
        assert(state.snapshot(start).warningLevel == 0);
        assert(state.snapshot(start).face == Face::Suspicious);
        state.tick(start + 4999);
        assert(!state.popAction(action));
        state.tick(start + 5000);
        assert(state.popAction(action) && action.type == ActionType::Speak && action.phrase == Phrase::SoftWarn2);
        assert(!state.popAction(action));
    };
    restart(6500);
    state.onPresence(Presence::Absent, 11600);
    assert(state.snapshot(11600).warningLevel == 0);
    state.onPresence(Presence::Present, 12000);
    assert(drain(state, ActionType::Sound, Cue::Wake) == 1);
    restart(13000);  // Same context after leaving and returning.
    state.onPresence(Presence::Present, 26000);
    state.tick(28000);  // Evidence has expired, presence is still fresh.
    assert(!state.snapshot(28000).evidenceFresh && state.snapshot(28000).presenceFresh);
    restart(28100);

    assert(state.setFocusDemo(false, 34000));
    state.onEvidence(Evidence::Unrelated, "leisure", 34100);
    assert(state.snapshot(34100).warningLevel == 1);
    state.onPresence(Presence::Absent, 34200);
    assert(state.snapshot(34200).warningLevel == 1);  // Normal mode keeps its escalation history.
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
    check_resume_stationary_home();
    check_wave_expression();
#endif
#ifdef CHECK_FOCUS_DEMO
    check_focus_demo();
    check_alarm_and_focus_gestures();
    check_rest_outside_warning();
    check_focus_recovery();
#ifdef CHECK_DAILY_MOODS
    check_repeated_empty_hand_motion();
#endif
    check_focus_demo_interruptions();
#endif
}
