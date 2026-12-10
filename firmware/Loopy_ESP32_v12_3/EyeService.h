#pragma once
#include <Arduino.h>
#include <SPI.h>
#include <esp_random.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <Adafruit_GFX.h>
#include <Adafruit_GC9A01A.h>
#include "EyeConfig.h"
#include "EyeRenderer.h"
#include "EyeMotion.h"
#include "BroadcastDisplay.h"
#include "Expression.h"
#include "EyeLabels.h"
#include "LookAroundOverride.h"

// Include this service from the main sketch translation unit only. One task
// owns every LCD operation, including initialization and solid-colour tests.
// Network/audio handlers submit small commands and never touch SPI or Motion.
namespace FocusBuddyEyes {

enum class EyeAction : uint8_t {
  Natural, Attentive, Lively, QuarterArc, HalfArc, SingleBlink, DoubleBlink,
  TripleBlink, PauseToggle, Reset, White, Red, Green, Blue, Normal, Still
};
enum class RobotMood : uint8_t { Idle, Happy, Angry, Sleepy, Alert };
enum class DisplayView : uint8_t { Animated, White, Red, Green, Blue, Still };
enum class EyeEvent : uint8_t {
  WorkStarted, WorkResumed, NeedsClarification, DistractionConfirmed,
  TaskCompleted, Greeting, LookAround
};

// mode: 0 Natural, 1 Attentive, 2 Lively; mood/view use the enums above.
// paused also becomes true while a solid-colour or Still view is holding.
// displayReady means the initialization sequence completed, not panel ACK.
// framesDrawn counts submitted image pairs, not the LCD refresh frequency.
struct EyeStatus {
  bool taskRunning, displayReady, paused;
  uint8_t mode, mood, view, face, requestedFace;
  bool lookAroundOverride;
  uint32_t framesDrawn, blinkCount, multiGroups, arcCount;
  uint32_t autoAccentCount, manualAccentCount;
  uint32_t lastUpdateUs, maxUpdateUs;
  bool referenceActive, sourcePlaybackActive;
  uint8_t sourceVideo;
  uint16_t sourceFrame;
  uint8_t touchFeedbackKind;
  uint32_t touchFeedbackCount,lastTouchFeedbackMs;
};

namespace EyeServiceDetail {
enum class CommandKind : uint8_t { Action, Mood, Event, Face, TouchFeedback, Countdown };
struct Command {
  CommandKind kind; uint8_t value;
  Loopy::RunMode runMode=Loopy::RunMode::Daily;
  bool speaking=false;
  uint32_t remaining=0, total=0;
};
static QueueHandle_t commandQueue = nullptr;
static TaskHandle_t taskHandle = nullptr;
static bool beginAttempted = false;
static portMUX_TYPE statusMux = portMUX_INITIALIZER_UNLOCKED;
static EyeStatus published = {};
alignas(4) static uint16_t pixels[PATCH * PATCH];

static Adafruit_GC9A01A leftLCD(&SPI, EyeConfig::LEFT_DC, EyeConfig::LEFT_CS, -1);
static Adafruit_GC9A01A rightLCD(&SPI, EyeConfig::RIGHT_DC, EyeConfig::RIGHT_CS, -1);
static BroadcastDisplay pairedLCD(SPI, EyeConfig::SPI_HZ,
    EyeConfig::LEFT_CS, EyeConfig::LEFT_DC, EyeConfig::RIGHT_CS, EyeConfig::RIGHT_DC);

struct Runtime {
  Renderer renderer;
  Motion motion;
  Expression expression;
  LookAroundOverride lookOnce;
  Loopy::Face requestedFace=Loopy::Face::Daily;
  Loopy::RunMode runMode=Loopy::RunMode::Daily;
  bool speaking=false;
  ExpressionVisual previousVisual = {};
  uint32_t countdownSeconds=0, countdownTotal=0;
  uint8_t lastSignalPhase = 0;
  EyeState previous = {};
  bool previousValid = false, forceDraw = true, userPaused = false;
  bool broadcastReady = false;
  uint8_t mode = 0;
  RobotMood mood = RobotMood::Idle;
  DisplayView view = DisplayView::Animated;
  uint32_t animationMs = 0, expressionMs = 0, lastWallMs = 0, lastFrameUs = 0;
  uint32_t touchAtMs=0;uint8_t touchKind=0;
  EyeStatus status = {};
};

inline void publish(const EyeStatus &value) {
  portENTER_CRITICAL(&statusMux);
  published = value;
  portEXIT_CRITICAL(&statusMux);
}

inline void refreshStatus(Runtime &r) {
  r.status.paused = r.userPaused || r.view != DisplayView::Animated;
  r.status.mode = r.mode;
  r.status.mood = static_cast<uint8_t>(r.mood);
  r.status.view = static_cast<uint8_t>(r.view);
  r.status.face = static_cast<uint8_t>(r.lookOnce.active()?Loopy::Face::Daily:r.expression.face());
  r.status.requestedFace=static_cast<uint8_t>(r.requestedFace);
  r.status.lookAroundOverride=r.lookOnce.active();
  r.status.blinkCount = r.motion.blinkCount()+r.lookOnce.blinkCount();
  r.status.multiGroups = r.motion.multiGroupCount();
  r.status.arcCount = r.motion.arcCount();
  r.status.autoAccentCount = r.motion.autoAccentCount();
  r.status.manualAccentCount = r.motion.manualAccentCount()+r.lookOnce.starts();
  const bool ambientVisible=r.view==DisplayView::Animated && r.expression.face()==Loopy::Face::Daily;
  r.status.referenceActive = r.lookOnce.active()||(ambientVisible&&r.motion.referenceActive());
  r.status.sourcePlaybackActive = r.lookOnce.active()?r.lookOnce.sourceActive():(ambientVisible&&r.motion.sourcePlaybackActive());
  r.status.sourceVideo = r.lookOnce.active()?(r.lookOnce.sourceActive()?1:0):(ambientVisible?r.motion.sourceVideo():0);
  r.status.sourceFrame = r.lookOnce.active()?r.lookOnce.sourceFrame():(ambientVisible?r.motion.sourceFrame():UINT16_MAX);
  publish(r.status);
}

inline void setMode(Runtime &r, uint8_t mode) {
  r.mode = mode;
  r.motion.setMode(mode, r.animationMs);
}

inline void setView(Runtime &r, DisplayView view) {
  if(view!=DisplayView::Animated && r.lookOnce.active()){
    r.lookOnce.cancel();r.expression.resumeFrom(r.lookOnce.visual(),r.requestedFace,r.expressionMs);
  }
  r.view = view;
  r.previousValid = false;
  r.forceDraw = true;
}

inline void startLookAroundOnce(Runtime &r){
  if(r.requestedFace==Loopy::Face::Alarm || r.lookOnce.active())return;
  const ExpressionVisual start=r.previousValid?r.previousVisual:r.expression.sample(r.motion.state(),r.expressionMs);
  if(r.lookOnce.start(millis(),start)){
    r.userPaused=false;setView(r,DisplayView::Animated);r.previousValid=false;r.forceDraw=true;
  }
}

inline void resetMotion(Runtime &r) {
  r.motion.reset(r.animationMs, esp_random() ^ micros());
  r.mode = 0;
  r.mood = RobotMood::Idle;
  r.userPaused = false;
  setView(r, DisplayView::Animated);
}

inline void applyMood(Runtime &r, RobotMood mood) {
  // Repeating a mood command does not repeatedly queue the same blink.
  const bool changed = r.mood != mood;
  r.mood = mood;
  switch (mood) {
    case RobotMood::Idle: setMode(r, 0); break;
    case RobotMood::Happy:
      setMode(r, 2);
      if (changed) r.motion.triggerBlink(r.animationMs, 2);
      break;
    case RobotMood::Sleepy:
      setMode(r, 1);
      if (changed) r.motion.triggerSlowBlink(r.animationMs);
      break;
    case RobotMood::Angry:
    case RobotMood::Alert: setMode(r, 1); break;
  }
}

inline void applyEvent(Runtime &r, EyeEvent event) {
  // One queue message applies each complete explicit event. No sensor state
  // or task relevance is inferred by this display service.
  switch (event) {
    case EyeEvent::WorkStarted:
    case EyeEvent::WorkResumed:
      r.mood = RobotMood::Idle; setMode(r, 1); break;
    case EyeEvent::NeedsClarification:
      r.mood = RobotMood::Alert; setMode(r, 1);
      r.motion.triggerLookAround(r.animationMs); break;
    case EyeEvent::DistractionConfirmed:
      r.mood = RobotMood::Angry; setMode(r, 1);
      r.motion.triggerBlink(r.animationMs, 2); break;
    case EyeEvent::TaskCompleted:
      r.mood = RobotMood::Happy; setMode(r, 2);
      r.motion.triggerBlink(r.animationMs, 2); break;
    case EyeEvent::Greeting:
      r.mood = RobotMood::Happy; setMode(r, 2);
      r.motion.triggerBlink(r.animationMs, 1); break;
    case EyeEvent::LookAround:
      startLookAroundOnce(r); break;
  }
}

inline void applyAction(Runtime &r, EyeAction action) {
  switch (action) {
    case EyeAction::Natural: setMode(r, 0); break;
    case EyeAction::Attentive: setMode(r, 1); break;
    case EyeAction::Lively: setMode(r, 2); break;
    case EyeAction::QuarterArc: startLookAroundOnce(r); break;
    case EyeAction::HalfArc: startLookAroundOnce(r); break;
    case EyeAction::SingleBlink: r.motion.triggerBlink(r.animationMs, 1); break;
    case EyeAction::DoubleBlink: r.motion.triggerBlink(r.animationMs, 2); break;
    case EyeAction::TripleBlink: r.motion.triggerBlink(r.animationMs, 3); break;
    case EyeAction::PauseToggle: r.userPaused = !r.userPaused; break;
    case EyeAction::Reset: resetMotion(r); break;
    case EyeAction::White: setView(r, DisplayView::White); break;
    case EyeAction::Red: setView(r, DisplayView::Red); break;
    case EyeAction::Green: setView(r, DisplayView::Green); break;
    case EyeAction::Blue: setView(r, DisplayView::Blue); break;
    case EyeAction::Normal:
      r.userPaused = false; setView(r, DisplayView::Animated); break;
    case EyeAction::Still: setView(r, DisplayView::Still); break;
  }
}

inline void applyCommand(Runtime &r, const Command &command) {
  switch (command.kind) {
    case CommandKind::Action:
      applyAction(r, static_cast<EyeAction>(command.value)); break;
    case CommandKind::Mood:
      applyMood(r, static_cast<RobotMood>(command.value)); break;
    case CommandKind::Event:
      applyEvent(r, static_cast<EyeEvent>(command.value)); break;
    case CommandKind::Countdown:
      if(command.total || command.remaining>r.countdownSeconds || !command.remaining)
        r.countdownTotal=command.total?command.total:command.remaining;
      r.countdownSeconds=command.remaining;
      if(r.view==DisplayView::Animated)r.forceDraw=true;
      break;
    case CommandKind::TouchFeedback:
      r.touchKind=command.value;r.touchAtMs=millis();r.forceDraw=true;
      r.status.touchFeedbackKind=command.value;
      r.status.lastTouchFeedbackMs=r.touchAtMs;++r.status.touchFeedbackCount;
      break;
    case CommandKind::Face: {
      if (r.runMode!=command.runMode || r.speaking!=command.speaking) {
        r.runMode=command.runMode;r.speaking=command.speaking;r.forceDraw=true;
      }
      r.requestedFace=static_cast<Loopy::Face>(command.value);
      if(r.lookOnce.active() && r.requestedFace==Loopy::Face::Alarm){
        r.lookOnce.cancel();
        r.expression.resumeFrom(r.lookOnce.visual(),r.requestedFace,r.expressionMs);
        r.previousValid=false;r.forceDraw=true;
      }else if(!r.lookOnce.active() && r.expression.setFace(r.requestedFace,r.expressionMs)){
        r.previousValid=false;r.forceDraw=true;
      }
      break;
    }
  }
}

inline bool draw(Runtime &r) {
  if (r.view == DisplayView::White || r.view == DisplayView::Red ||
      r.view == DisplayView::Green || r.view == DisplayView::Blue) {
    if (!r.forceDraw) return false;
    const uint16_t colour = r.view == DisplayView::White ? 0xFFFFu :
        (r.view == DisplayView::Red ? 0xF800u :
        (r.view == DisplayView::Green ? 0x07E0u : 0x001Fu));
    // Deliberately bypass the eye shader, disc mask and broadcast helper.
    // Adafruit fills both complete controller address spaces independently.
    leftLCD.fillScreen(colour);
    rightLCD.fillScreen(colour);
    r.forceDraw = false;
    return true;
  }

  const EyeState base = r.view == DisplayView::Still
      ? EyeState{CENTER + EyeConfig::IRIS_RADIUS * SECOND_NEUTRAL.x,
          CENTER + EyeConfig::IRIS_RADIUS * SECOND_NEUTRAL.y,
          EyeConfig::IRIS_RADIUS * SECOND_NEUTRAL.rx,
          EyeConfig::IRIS_RADIUS * SECOND_NEUTRAL.ry,
          CENTER - EyeConfig::IRIS_RADIUS - LID_CURVE - 2.0f}
      : r.motion.state();
  ExpressionVisual visual;
  if(r.view==DisplayView::Still){visual=Expression::neutral();visual.eye=base;}
  else if(r.lookOnce.active())visual=r.lookOnce.visual();
  else visual=r.expression.sample(base,r.expressionMs);
  // Contact acknowledgement uses wall time and never restarts the reference
  // gaze/blink schedule. 1=DOWN pulse, 2=confirmed single, 3=double pulse.
  visual.touchGlow=0;visual.touchStyle=0;
  if(r.touchKind){
    const uint32_t age=millis()-r.touchAtMs;
    const uint32_t duration=r.touchKind==3?400u:(r.touchKind==2?260u:180u);
    if(age<duration){
      float pulse=1.0f-float(age)/float(duration);
      if(r.touchKind==3){
        pulse=age<145?1.0f-float(age)/145.0f:
          (age<190?0.0f:1.0f-float(age-190)/210.0f);
      }
      visual.touchGlow=float(int(clampf(pulse,0,1)*32.0f+0.5f))/32.0f;
      visual.touchStyle=r.touchKind;
    }else r.touchKind=0;
  }
  const EyeState current=visual.eye;
  const uint8_t signalPhase=EyeLabels::phase(r.requestedFace,r.speaking,r.expressionMs);
  const bool sameVisual=r.previousValid && !r.forceDraw && signalPhase==r.lastSignalPhase &&
      Expression::same(r.previousVisual,visual);
  const Rect area=sameVisual?Rect{}:Rect::full();
  if(area.empty()){r.forceDraw=false;return false;}
  static_assert(PATCH==240 && PANEL==240, "Eye labels require a full 240px panel");
  const auto renderEye = [&](bool right) {
    Expression::render(r.renderer,visual,area,pixels,right);
    if(r.view==DisplayView::Animated){
      EyeLabels::draw(pixels,r.runMode,r.requestedFace,r.speaking,current,signalPhase);
      if(r.countdownSeconds && r.requestedFace!=Loopy::Face::Alarm)
        EyeLabels::drawCountdown(pixels,r.countdownSeconds,r.countdownTotal);
    }
  };
  renderEye(false);
  // Mirrored angry/suspicious eyelids need a separately rendered right eye.
  // Normal v11 eyes still use the existing one-stream broadcast path.
  const bool asymmetric=visual.mirrorBrows && fabsf(visual.upperSlope)>0.0001f;
  const bool sent=!asymmetric && r.broadcastReady && pairedLCD.writeRect(
      OFFSET+area.x0,OFFSET+area.y0,area.width(),area.height(),pixels,PATCH*PATCH);
  if(!sent){
    leftLCD.drawRGBBitmap(OFFSET+area.x0,OFFSET+area.y0,pixels,area.width(),area.height());
    if(asymmetric)renderEye(true);
    rightLCD.drawRGBBitmap(OFFSET+area.x0,OFFSET+area.y0,pixels,area.width(),area.height());
  }
  r.previousVisual=visual;
  r.lastSignalPhase=signalPhase;
  r.previous = current;
  r.previousValid = true;
  r.forceDraw = false;
  return true;
}

inline bool initializeDisplays(Runtime &r) {
  pinMode(EyeConfig::LEFT_CS, OUTPUT); pinMode(EyeConfig::RIGHT_CS, OUTPUT);
  pinMode(EyeConfig::LEFT_DC, OUTPUT); pinMode(EyeConfig::RIGHT_DC, OUTPUT);
  digitalWrite(EyeConfig::LEFT_CS, HIGH); digitalWrite(EyeConfig::RIGHT_CS, HIGH);
  SPI.begin(EyeConfig::SCK, -1, EyeConfig::MOSI, -1);
  if (!SPI.bus()) {
    Serial0.println("Eye display initialization failed: SPI bus unavailable.");
    return false;
  }
  // The Adafruit driver has no per-panel hardware acknowledgement to query.
  leftLCD.begin(EyeConfig::SPI_HZ); rightLCD.begin(EyeConfig::SPI_HZ);
  leftLCD.setRotation(EyeConfig::LEFT_ROTATION);
  rightLCD.setRotation(EyeConfig::RIGHT_ROTATION);
  r.broadcastReady = EyeConfig::BROADCAST_BOTH_PANELS &&
      EyeConfig::LEFT_ROTATION == 0 && EyeConfig::RIGHT_ROTATION == 0 &&
      pairedLCD.begin();
  r.renderer.begin();
  Serial0.println(r.broadcastReady ? "Eye task ready: shared pixel transfer." :
                                   "Eye task ready: separate pixel transfers.");
  return true;
}

inline void run(void *) {
  Runtime r;
  r.status.taskRunning = true;
  publish(r.status);
  if (!initializeDisplays(r)) {
    r.status.taskRunning = false;
    publish(r.status);
    vTaskDelete(nullptr);
    return;
  }
  r.lastWallMs = millis();
  resetMotion(r);
  r.motion.update(r.animationMs);
  const uint32_t initialStart = micros();
  if (draw(r)) ++r.status.framesDrawn;
  r.status.lastUpdateUs = micros() - initialStart;
  r.status.maxUpdateUs = r.status.lastUpdateUs;
  r.status.displayReady = true;
  r.lastFrameUs = initialStart;
  refreshStatus(r);

  for (;;) {
    const uint32_t wall = millis();
    if (!r.userPaused && r.view == DisplayView::Animated) {
      const uint32_t elapsed=uint32_t(wall-r.lastWallMs);
      r.expressionMs+=elapsed;
      // Keep the reference clip intact while a long-lived interaction face
      // owns the screen. On return to Daily, its own clock resumes.
      if(r.expression.face()==Loopy::Face::Daily && !r.lookOnce.active())r.animationMs+=elapsed;
    }
    r.lastWallMs = wall; // Always track wall time, also throughout diagnostics.

    // Drain at most the queue capacity; a busy producer cannot monopolize us.
    Command command;
    for (uint8_t n = 0; n < 12 && xQueueReceive(commandQueue, &command, 0) == pdTRUE; ++n)
      applyCommand(r, command);

    if(r.lookOnce.active() && !r.lookOnce.update(millis())){
      r.expression.resumeFrom(r.lookOnce.visual(),r.requestedFace,r.expressionMs);
      r.previousValid=false;r.forceDraw=true;
    }

    const uint32_t nowUs = micros();
    if (r.forceDraw || uint32_t(nowUs - r.lastFrameUs) >= EyeConfig::FRAME_INTERVAL_US) {
      r.lastFrameUs = nowUs;
      r.motion.update(r.animationMs); // Frozen time gives an unchanged pose.
      if (draw(r)) {
        ++r.status.framesDrawn;
        r.status.lastUpdateUs = micros() - nowUs;
        if (r.status.lastUpdateUs > r.status.maxUpdateUs)
          r.status.maxUpdateUs = r.status.lastUpdateUs;
      }
    }
    refreshStatus(r);
    // Always let lower-priority/idle tasks run, including after a long frame.
    // Missed frames are skipped; motion follows elapsed time, not frame count.
    vTaskDelay(1);
  }
}
} // namespace EyeServiceDetail

inline EyeStatus eyeStatus() {
  EyeStatus result;
  portENTER_CRITICAL(&EyeServiceDetail::statusMux);
  result = EyeServiceDetail::published;
  portEXIT_CRITICAL(&EyeServiceDetail::statusMux);
  return result;
}

inline bool beginEyes() {
  using namespace EyeServiceDetail;
  if (beginAttempted) return eyeStatus().taskRunning;
  beginAttempted = true;
  commandQueue = xQueueCreate(12, sizeof(Command));
  if (!commandQueue) {
    Serial0.println("Eye task could not start: command queue allocation failed.");
    return false;
  }
  EyeStatus starting = {};
  starting.taskRunning = true;
  publish(starting);
#if CONFIG_FREERTOS_UNICORE
  constexpr BaseType_t eyeCore = 0;
#else
  constexpr BaseType_t eyeCore = 1;
#endif
  const BaseType_t created = xTaskCreatePinnedToCore(
      run, "FocusBuddyEyes", 12288, nullptr, 1, &taskHandle, eyeCore);
  if (created != pdPASS) {
    starting.taskRunning = false;
    publish(starting);
    vQueueDelete(commandQueue);
    commandQueue = nullptr;
    taskHandle = nullptr;
    Serial0.println("Eye task could not start: task allocation failed.");
    return false;
  }
  return true;
}

inline bool queueEyeAction(EyeAction action) {
  if (static_cast<uint8_t>(action) > static_cast<uint8_t>(EyeAction::Still) ||
      !EyeServiceDetail::commandQueue || !eyeStatus().taskRunning) return false;
  const EyeServiceDetail::Command command = {
      EyeServiceDetail::CommandKind::Action, static_cast<uint8_t>(action)};
  return xQueueSend(EyeServiceDetail::commandQueue, &command, 0) == pdTRUE;
}

inline bool queueMood(RobotMood mood) {
  if (static_cast<uint8_t>(mood) > static_cast<uint8_t>(RobotMood::Alert) ||
      !EyeServiceDetail::commandQueue || !eyeStatus().taskRunning) return false;
  const EyeServiceDetail::Command command = {
      EyeServiceDetail::CommandKind::Mood, static_cast<uint8_t>(mood)};
  return xQueueSend(EyeServiceDetail::commandQueue, &command, 0) == pdTRUE;
}

inline bool queueEyeEvent(EyeEvent event) {
  if (static_cast<uint8_t>(event) > static_cast<uint8_t>(EyeEvent::LookAround) ||
      !EyeServiceDetail::commandQueue || !eyeStatus().taskRunning) return false;
  const EyeServiceDetail::Command command = {
      EyeServiceDetail::CommandKind::Event, static_cast<uint8_t>(event)};
  return xQueueSend(EyeServiceDetail::commandQueue, &command, 0) == pdTRUE;
}
inline bool queueFace(Loopy::Face face,Loopy::RunMode mode=Loopy::RunMode::Daily,bool speaking=false) {
  if(!Loopy::validFace(face) ||
     !EyeServiceDetail::commandQueue || !eyeStatus().taskRunning)return false;
  const EyeServiceDetail::Command command={EyeServiceDetail::CommandKind::Face,static_cast<uint8_t>(face),mode,speaking};
  return xQueueSend(EyeServiceDetail::commandQueue,&command,0)==pdTRUE;
}
// The control task owns the deadline. Send only changes, retrying a full queue
// on its next iteration. Both eyes use the same sample and existing SPI frame.
inline bool queueCountdown(uint32_t remainingSeconds,uint32_t totalSeconds=0){
  static uint32_t lastRemaining=0,lastTotal=0;
  if(!remainingSeconds)totalSeconds=0;
  if(remainingSeconds==lastRemaining && totalSeconds==lastTotal)return true;
  if(!EyeServiceDetail::commandQueue || !eyeStatus().taskRunning)return false;
  EyeServiceDetail::Command command={EyeServiceDetail::CommandKind::Countdown,0};
  command.remaining=remainingSeconds;
  command.total=totalSeconds;
  if(xQueueSend(EyeServiceDetail::commandQueue,&command,0)!=pdTRUE)return false;
  lastRemaining=remainingSeconds;
  lastTotal=totalSeconds;
  return true;
}
// Called from the control task; SPI remains exclusively owned by the eye task.
// 1: immediate physical DOWN, 2: confirmed single, 3: confirmed double.
inline bool touchFeedback(uint8_t kind){
  if(kind<1 || kind>3 || !EyeServiceDetail::commandQueue || !eyeStatus().taskRunning)return false;
  const EyeServiceDetail::Command command={EyeServiceDetail::CommandKind::TouchFeedback,kind};
  return xQueueSend(EyeServiceDetail::commandQueue,&command,0)==pdTRUE;
}
// An explicit display test always runs despite a drowsy/sleeping base face.
// Alarm owns the screen; it can reject or cancel the temporary sequence.
inline bool queueLookAroundOnce(){
  const auto s=eyeStatus();
  if(s.requestedFace==static_cast<uint8_t>(Loopy::Face::Alarm))return false;
  return queueEyeAction(EyeAction::HalfArc);
}
} // namespace FocusBuddyEyes
