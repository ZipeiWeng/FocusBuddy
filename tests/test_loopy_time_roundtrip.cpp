// PC-only firmware checks. No board, network, real-time delay or speaker output.
#include <cassert>
#include <cstring>
#include "ReminderPlanner.h"
#include "SpeechGate.h"
#include "AudioSynth.h"
#include "TouchGesture.h"

using namespace Loopy;
constexpr int64_t pcUtc = 1800000000;

static void deadline_and_ring(bool focus) {
    ReminderPlanner planner;
    const auto id = planner.addRelative(5, ReminderKind::Generic, "Break", 100, pcUtc);
    assert(id && planner.pendingCount() == 1);
    // A PC/NTP correction cannot move a running monotonic countdown.
    assert(!planner.tick(5099, pcUtc + 90));
    assert(planner.tick(5100, pcUtc + 91));
    Reminder due;
    assert(planner.popDue(due) && due.id == id && !planner.popDue(due));
    assert(planner.pendingCount() == 0);

    StateMachine state;
    state.reset(0);
    state.onPresence(Presence::Present, 1);
    if (focus) state.startFocus("Study", 2);
    state.onSpeechStart(100, true);
    auto before = state.snapshot(5000);
    assert(before.speaking);
    auto staleChat = speechContext(before, Phrase::None, true, SpeechPurpose::Chat);
    Action event;
    while (state.popAction(event)) {}
    state.startAlarm(5100);
    auto active = state.snapshot(5100);
    assert(active.alarmActive && active.face == Face::Alarm && !active.speaking && !active.listening);
    assert(!speechStillRelevant(staleChat, active));
    auto alarm = speechContext(active, Phrase::AlarmGeneric, false, SpeechPurpose::Alarm);
    assert(speechStillRelevant(alarm, active));

    LoopyAudio::Synth synth;
    bool interrupted = false;
    while (state.popAction(event)) {
        if (event.type == ActionType::StopAudio) interrupted = true;
        if (event.type == ActionType::Sound && event.cue == Cue::Alarm) {
            assert(interrupted);
            synth.setAlarm(true);
        }
    }
    float energy = 0;
    for (unsigned n = 0; n < LoopyAudio::SAMPLE_RATE; ++n) {
        float sample = synth.next(false);
        energy += sample * sample;
    }
    assert(energy > 0 && synth.alarmAudible());
    state.onPresence(Presence::Absent, 6100);
    assert(speechStillRelevant(alarm, state.snapshot(6100)));
    state.onTap(6200);
    assert(!state.snapshot(6200).alarmActive && !state.snapshot(6200).listening);
    while (state.popAction(event))
        assert(event.type != ActionType::Sound || event.cue != Cue::Listen);
    synth.setAlarm(state.snapshot(6200).alarmActive);
    for (unsigned n = 0; n < LoopyAudio::SAMPLE_RATE; ++n) synth.next(false);
    assert(!synth.alarmAudible() && !speechStillRelevant(alarm, state.snapshot(6300)));
    assert(state.snapshot(6300).runMode == before.runMode);
    state.onTap(8000);
    assert(state.snapshot(8000).listening);
}

static void dismissal_owns_touch_sequence(uint32_t base) {
    AlarmTouch alarm;
    TouchGesture gesture;
    auto sample = [&](uint32_t elapsed, bool down) {
        const uint32_t now = base + elapsed;
        if (alarm.consumes(now, down)) {
            gesture.reset();
            return TouchEvent::None;
        }
        return gesture.feed(down, true, now);
    };
    // A tap may already be pending when the alarm sounds.
    assert(sample(0, false) == TouchEvent::None);
    assert(sample(20, true) == TouchEvent::None);
    assert(sample(60, false) == TouchEvent::None);
    assert(sample(80, false) == TouchEvent::None);
    alarm.dismiss(base + 100);
    gesture.reset();
    // Stop, then touch again, hold for longer than the guard and tap once more.
    for (uint32_t t = 100; t <= 1800; t += 10) {
        const bool down = t < 150 || (t >= 260 && t <= 1100) || (t >= 1700 && t <= 1750);
        assert(sample(t, down) == TouchEvent::None);
    }
    assert(alarm.consumes(base + 2449, false));
    assert(!alarm.consumes(base + 2450, false));
    assert(sample(2450, false) == TouchEvent::None);
    // A separate double tap after release must still work exactly once.
    for (uint32_t t = 2460; t <= 3000; t += 10) {
        const bool down = (t >= 2500 && t < 2550) || (t >= 2650 && t < 2700);
        assert(sample(t, down) == (t == 2720 ? TouchEvent::Double : TouchEvent::None));
    }
}

static void restore_and_cancel() {
    ReminderPlanner original, restarted;
    const auto meeting = original.addAbsolute(pcUtc + 300, pcUtc + 900, ReminderKind::Meeting, "Meeting");
    const auto countdown = original.addRelative(30, ReminderKind::Generic, "Check", 100, pcUtc);
    const auto cancelled = original.addRelative(20, ReminderKind::Generic, "Cancel", 100, pcUtc);
    assert(meeting && countdown && cancelled && original.cancel(cancelled) && !original.cancel(cancelled));
    restarted.restore(original.entries(), ReminderPlanner::Capacity);
    assert(restarted.pendingCount() == 2);
    assert(!restarted.tick(500000, 0)); // rebooted, no time source yet
    assert(!restarted.tick(500001, pcUtc + 29));
    Reminder due;
    assert(restarted.tick(500002, pcUtc + 30) && restarted.popDue(due) && due.id == countdown);
    assert(!restarted.tick(500003, pcUtc + 299));
    assert(restarted.tick(500004, pcUtc + 300) && restarted.popDue(due) && due.id == meeting);
    assert(due.targetUtc - due.dueUtc == 600 && std::strcmp(due.label, "Meeting") == 0);
    assert(!restarted.popDue(due));
    ReminderPlanner noClock, after;
    assert(noClock.addRelative(30, ReminderKind::Generic, "Unanchored", 0, 0));
    after.restore(noClock.entries(), ReminderPlanner::Capacity);
    assert(after.entries()[0].status == ReminderStatus::Suspended);
    assert(noClock.tick(1000, pcUtc + 1)); // sync before reboot recovers the absolute deadline
    after.restore(noClock.entries(), ReminderPlanner::Capacity);
    assert(after.tick(0, pcUtc + 631) && !after.popDue(due));
    assert(after.entries()[0].status == ReminderStatus::Missed);
}

static void countdown_after_acknowledgement() {
    ReminderPlanner planner;
    uint32_t total = 0;
    const auto id = planner.addRelative(5, ReminderKind::Generic, "Test", 789, pcUtc, true);
    assert(id && planner.pendingCount()==1);
    // Delay well past the original 5 seconds while audio is being played.
    assert(!planner.tick(7555, pcUtc+7));
    assert(planner.countdown(7555, total)==0 && total==0);
    assert(planner.remaining(planner.entries()[0], 7555, pcUtc+7)==5);
    assert(!planner.startAfterSpeech(id+1, 7555, pcUtc+7));
    assert(planner.startAfterSpeech(id, 7555, pcUtc+7));
    assert(!planner.startAfterSpeech(id, 7800, pcUtc+7));
    assert(planner.entries()[0].dueUtc==pcUtc+12);
    for (uint64_t ms=0;ms<5000;++ms) {
        assert(planner.countdown(7555+ms, total)==5-ms/1000 && total==5);
        assert(planner.remaining(planner.entries()[0],7555+ms,pcUtc+99)==5-int(ms/1000));
        assert(!planner.tick(7555+ms,pcUtc+99));
    }
    assert(planner.tick(12555,pcUtc+12));
    Reminder due;
    assert(planner.popDue(due) && due.id==id && !planner.popDue(due));
    assert(planner.countdown(12555,total)==0 && total==0);
}

static void countdown_overlap_cancel_and_wall_alarm() {
    ReminderPlanner planner;
    uint32_t total=0;
    auto a=planner.addRelative(65,ReminderKind::Generic,"A",0,pcUtc,true);
    auto b=planner.addRelative(15,ReminderKind::Generic,"B",100,pcUtc,true);
    auto c=planner.addAbsolute(pcUtc+1,pcUtc+1,ReminderKind::Wake,"C");
    assert(a&&b&&c);
    assert(planner.tick(1123,pcUtc+1));
    Reminder due;
    assert(planner.popDue(due) && due.id==c);
    assert(planner.startAfterSpeech(a,1200,pcUtc+1));
    assert(planner.countdown(1200,total)==65 && total==65);
    assert(planner.startAfterSpeech(b,2200,pcUtc+2));
    assert(planner.countdown(2200,total)==15 && total==15);
    assert(planner.cancel(b));
    assert(planner.countdown(2200,total)==64 && total==65);
    auto d=planner.addRelative(1,ReminderKind::Generic,"D",3000,pcUtc+3,true);
    assert(planner.cancel(d));
    assert(!planner.startAfterSpeech(d,3300,pcUtc+3));
    assert(planner.cancel(a) && !planner.countdown(3300,total));
}

int main() {
    countdown_after_acknowledgement();
    countdown_overlap_cancel_and_wall_alarm();
    deadline_and_ring(false);
    deadline_and_ring(true);
    dismissal_owns_touch_sequence(0);
    dismissal_owns_touch_sequence(UINT32_MAX - 900);
    restore_and_cancel();
}
