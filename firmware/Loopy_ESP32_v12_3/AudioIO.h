#pragma once
#include <Arduino.h>
#include <ESP_I2S.h>
#include <esp_heap_caps.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>
#include <math.h>
#include <string.h>
#include "AudioSynth.h"
#include "AudioGain.h"
#include "AudioDenoise.h"
#include "SpeechDetector.h"
#include "VoiceAssets.h"

// Include once, from the main sketch. This task alone owns both I2S peripherals.
namespace LoopyAudio {
constexpr uint32_t MAX_SAMPLES=SAMPLE_RATE*12u;
constexpr uint32_t RECORD_EXPIRY_MS=120000;
enum class EventType:uint8_t {VoiceStart,VoiceEnd,SpeechStarted,SpeechFinished,UtteranceReady,Fault};
struct Event {
 EventType type;uint32_t seq,bytes;Loopy::Phrase phrase;
 bool success,cancelled,truncated;int32_t error;uint32_t epoch;
 // Nonzero only for local playback of this saved recording (not a robot reply).
 uint32_t recordingSeq;
 bool wakeCandidate;
};
enum class NoiseCalibrationPhase:uint8_t {Idle,Running,Complete,Cancelled,Failed};
inline const char* noiseCalibrationName(NoiseCalibrationPhase p){switch(p){case NoiseCalibrationPhase::Idle:return "idle";case NoiseCalibrationPhase::Running:return "running";case NoiseCalibrationPhase::Complete:return "complete";case NoiseCalibrationPhase::Cancelled:return "cancelled";case NoiseCalibrationPhase::Failed:return "failed";}return "failed";}
inline const char* noiseModeName(DenoiseMode m){return m==DenoiseMode::Off?"off":m==DenoiseMode::Filter?"filter":"denoise";}
struct RecordingInfo {uint32_t seq,sampleCount,capturedAtMs;bool ready,truncated;uint16_t gainPercent;uint32_t limitedSamples;
 DenoiseMode processingMode;bool speechVad;uint8_t vadMode;bool rawAvailable;uint32_t latencySamples;bool wakeCandidate;};
struct Status {
 bool taskRunning,initialized,micReady,ampReady,captureAvailable,captureEnabled;
 bool recording,speaking,purrActive,alarmActive,echoSuppressed,captureReady;
 uint32_t micRms,micPeak,vadThreshold,recordingSeq,overwrittenRecordings,droppedEvents,ioErrors,queuedSpeech;
 uint16_t vadFloor,speakerGainPercent,micGainPercent,recordingGainPercent;
 uint32_t micPostGainRms,micPostGainPeak,micLimitedSamples,speakerLimitedSamples,playbackRecordingSeq;
 DenoiseMode noiseMode;
 bool speechVad,speechDetected,vadReady,denoiseReady;
 uint8_t vadMode,calibrationProgress;
 uint32_t vadErrors,noiseFrames,cleanRms,dspLastUs,dspPeakUs,dspOverruns,calibrationSerial;
 NoiseCalibrationPhase calibrationPhase;
};
namespace Detail {
constexpr unsigned BLOCK=160,PRE_SAMPLES=3200;
enum class Kind:uint8_t {Phrase,PCM,Cue};
struct Command {Kind kind;uint32_t value,epoch;uint32_t recordingSeq=0;};
struct Desired {bool purr=false,alarm=false,capture=false,wakeCandidate=false;uint16_t vadFloor=180;uint32_t stopEpoch=0;
 uint16_t speakerGainPercent=DEFAULT_SPEAKER_GAIN_PERCENT,micGainPercent=DEFAULT_MIC_GAIN_PERCENT;
 DenoiseMode noiseMode=DenoiseMode::Denoise;bool speechVad=true;uint8_t vadMode=2;
 uint32_t calibrationSerial=0;bool calibrationStart=false;};
static QueueHandle_t commands=nullptr,events=nullptr;
static SemaphoreHandle_t recordLock=nullptr,pcmLock=nullptr;
static TaskHandle_t task=nullptr;
static portMUX_TYPE mux=portMUX_INITIALIZER_UNLOCKED;
static Status published={};
static Desired desired;
static RecordingInfo info={};
static int16_t *captureBuffer=nullptr,*savedBuffer=nullptr,*pcmBuffer=nullptr;
static int16_t *rawCaptureBuffer=nullptr,*rawSavedBuffer=nullptr;
static bool pcmReserved=false,started=false;
static uint8_t speechOutstanding=0;
static I2SClass mic(I2S_NUM_0),amp(I2S_NUM_1);

struct Runtime {
 Synth synth;
 NoiseReducer reducer;
 SpeechDetector detector;
 bool processingStarted=false,speechDetected=false,vadHasDecision=false,appliedSpeechVad=true,frameOutput=false;
 uint8_t appliedVadMode=2,calibrationProgress=0;
 uint32_t calibrationSeen=0,calibrationAt=0,dspLastUs=0,dspPeakUs=0,dspOverruns=0,cleanRms=0;
 NoiseCalibrationPhase calibrationPhase=NoiseCalibrationPhase::Idle;
 int16_t vadFrame[160]={};unsigned vadAt=0;
 DenoiseMode recordMode=DenoiseMode::Denoise;bool recordSpeechVad=true;uint8_t recordVadMode=2;
 bool micOK=false,ampOK=false,capturing=false,voiceSeen=false,outputEver=false;
 bool speech=false,pcm=false,draining=false,waitForQuiet=false,echoSuppressed=false,recordWakeCandidate=false;
 uint32_t lastOutputMs=0,speechSeq=0,recordSeq=0,activeRecordSeq=0,activeSpeechEpoch=0;
 uint32_t recordCount=0,quietBlocks=0,hotBlocks=0,stopSeen=0,drainUntil=0;
 uint32_t voiceSamples=0,voiceCursor=0,preAt=0,preCount=0;
 uint32_t ioErrors=0,dropped=0,overwritten=0,peak=0,rms=0;
 uint32_t postRms=0,postPeak=0,micLimited=0,speakerLimited=0,recordLimited=0,playbackRecordingSeq=0;
 uint16_t recordGainPercent=DEFAULT_MIC_GAIN_PERCENT;
 float noiseRms=35;
 int16_t pre[PRE_SAMPLES]={};
 int16_t preRaw[PRE_SAMPLES]={};
 LoopyVoices::Asset asset={nullptr,0,8000},cueAsset={nullptr,0,8000};
 uint32_t cueCursor=0;
 Loopy::Phrase phrase=Loopy::Phrase::None;
 Command pending[12]={};uint8_t head=0,count=0;
};
static Runtime rt;
inline bool reached(uint32_t now,uint32_t at){return int32_t(now-at)>=0;}
inline void pushEvent(EventType type,uint32_t seq=0,uint32_t bytes=0,
                      bool success=true,bool cancelled=false,bool truncated=false,
                      Loopy::Phrase phrase=Loopy::Phrase::None,int32_t error=0,uint32_t epoch=0,uint32_t recordingSeq=0){
 const bool wakeCandidate=rt.recordWakeCandidate&&(type==EventType::VoiceStart||type==EventType::VoiceEnd||type==EventType::UtteranceReady);
 const Event e={type,seq,bytes,phrase,success,cancelled,truncated,error,epoch,recordingSeq,wakeCandidate};
 if(!events||xQueueSend(events,&e,0)!=pdTRUE)++rt.dropped;
}
inline bool reserveSpeech(){
 portENTER_CRITICAL(&mux);const bool ok=speechOutstanding<12;if(ok)++speechOutstanding;portEXIT_CRITICAL(&mux);return ok;
}
inline void releaseSpeech(){portENTER_CRITICAL(&mux);if(speechOutstanding)--speechOutstanding;portEXIT_CRITICAL(&mux);}
inline void releasePCM(){
 if(pcmLock&&xSemaphoreTake(pcmLock,pdMS_TO_TICKS(10))==pdTRUE){pcmReserved=false;xSemaphoreGive(pcmLock);}
}
inline void clearPre(){rt.preAt=rt.preCount=0;rt.hotBlocks=rt.quietBlocks=0;}
inline void cancelRecording(){
 if(rt.capturing){
  if(captureBuffer)memset(captureBuffer,0,rt.recordCount*sizeof(int16_t));
  if(rawCaptureBuffer)memset(rawCaptureBuffer,0,rt.recordCount*sizeof(int16_t));
  pushEvent(EventType::VoiceEnd,rt.activeRecordSeq,0,false,true);
 }
 rt.capturing=false;rt.recordCount=0;clearPre();
}
inline void finishSpeech(bool cancelled){
 if(!rt.speech)return;
 const uint32_t seq=rt.speechSeq,epoch=rt.activeSpeechEpoch,replaySeq=rt.playbackRecordingSeq;const Loopy::Phrase p=rt.phrase;
 if(rt.pcm)releasePCM();
 releaseSpeech();
 rt.speech=false;rt.draining=false;rt.pcm=false;rt.asset={nullptr,0,8000};
 rt.phrase=Loopy::Phrase::None;rt.voiceCursor=rt.voiceSamples=0;rt.playbackRecordingSeq=0;
 pushEvent(EventType::SpeechFinished,seq,0,!cancelled,cancelled,false,p,0,epoch,replaySeq);
}
inline void cancelAllSpeech(){
 finishSpeech(true);
 // Pending commands have no SpeechStarted event, so no false completion is emitted.
 for(unsigned i=0;i<rt.count;++i){if(rt.pending[(rt.head+i)%12].kind==Kind::PCM)releasePCM();releaseSpeech();}
 rt.count=rt.head=0;
 rt.synth.cue(Loopy::Cue::None);rt.cueAsset={nullptr,0,8000};rt.cueCursor=0;
}
inline void publish(const Desired& d){
 Status s={};
 s.taskRunning=true;s.initialized=true;s.micReady=rt.micOK;s.ampReady=rt.ampOK;
 s.captureAvailable=captureBuffer&&savedBuffer&&rawCaptureBuffer&&rawSavedBuffer;s.captureEnabled=d.capture;
 s.recording=rt.capturing;s.speaking=rt.speech;s.purrActive=rt.synth.purrAudible();s.alarmActive=rt.synth.alarmAudible();
 s.micRms=rt.rms;s.micPeak=rt.peak;s.vadThreshold=uint32_t(fmaxf(d.vadFloor,rt.noiseRms*(rt.appliedSpeechVad?1.35f:3.2f)+(rt.appliedSpeechVad?15:35)));
 s.vadFloor=d.vadFloor;s.speakerGainPercent=d.speakerGainPercent;s.micGainPercent=d.micGainPercent;
 s.recordingGainPercent=rt.capturing?rt.recordGainPercent:d.micGainPercent;
 s.echoSuppressed=rt.echoSuppressed;s.captureReady=d.capture&&rt.micOK&&s.captureAvailable&&!rt.echoSuppressed&&!rt.waitForQuiet&&rt.calibrationPhase!=NoiseCalibrationPhase::Running&&(!rt.appliedSpeechVad||rt.detector.ready());
 s.micPostGainRms=rt.postRms;s.micPostGainPeak=rt.postPeak;s.micLimitedSamples=rt.micLimited;
 s.speakerLimitedSamples=rt.speakerLimited;s.playbackRecordingSeq=rt.playbackRecordingSeq;
 const auto ns=rt.reducer.stats();s.noiseMode=rt.reducer.mode();s.speechVad=rt.appliedSpeechVad;s.vadMode=rt.appliedVadMode;
 s.speechDetected=rt.speechDetected&&!rt.echoSuppressed;s.vadReady=rt.detector.ready();s.vadErrors=rt.detector.errors();
 s.denoiseReady=ns.noiseProfileReady;s.noiseFrames=ns.framesLearned;s.cleanRms=rt.cleanRms;
 s.dspLastUs=rt.dspLastUs;s.dspPeakUs=rt.dspPeakUs;s.dspOverruns=rt.dspOverruns;
 s.calibrationSerial=rt.calibrationSeen;s.calibrationPhase=rt.calibrationPhase;s.calibrationProgress=rt.calibrationProgress;
 s.recordingSeq=rt.recordSeq;s.overwrittenRecordings=rt.overwritten;
 s.droppedEvents=rt.dropped;s.ioErrors=rt.ioErrors;
 portENTER_CRITICAL(&mux);s.queuedSpeech=speechOutstanding-(rt.speech&&speechOutstanding?1:0);portEXIT_CRITICAL(&mux);
 portENTER_CRITICAL(&mux);published=s;portEXIT_CRITICAL(&mux);
}
inline void startSpeech(const Command& c){
 if(!rt.ampOK){
  if(c.kind==Kind::PCM)releasePCM();
  releaseSpeech();pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,-20);return;
 }
 rt.pcm=c.kind==Kind::PCM;rt.playbackRecordingSeq=rt.pcm?c.recordingSeq:0;
 rt.phrase=rt.pcm?Loopy::Phrase::None:static_cast<Loopy::Phrase>(c.value);
 rt.asset=rt.pcm?LoopyVoices::Asset{nullptr,c.value,SAMPLE_RATE}:LoopyVoices::get(rt.phrase);
 if(!rt.pcm&&(!rt.asset.data||!rt.asset.samples)){
  releaseSpeech();pushEvent(EventType::Fault,0,0,false,false,false,rt.phrase,-21);return;
 }
 rt.voiceSamples=rt.pcm?c.value:rt.asset.samples*2u;
 rt.voiceCursor=0;rt.draining=false;rt.speech=true;++rt.speechSeq;rt.activeSpeechEpoch=c.epoch;
 rt.cueAsset={nullptr,0,8000};rt.cueCursor=0;
 cancelRecording();rt.waitForQuiet=false;
 pushEvent(EventType::SpeechStarted,rt.speechSeq,rt.voiceSamples*2,true,false,false,rt.phrase,0,rt.activeSpeechEpoch,rt.playbackRecordingSeq);
}
inline void serviceCommands(uint32_t now,const Desired& d){
 if(d.stopEpoch!=rt.stopSeen){rt.stopSeen=d.stopEpoch;cancelAllSpeech();}
 if(rt.draining&&reached(now,rt.drainUntil))finishSpeech(false);
 Command c;
 for(unsigned i=0;i<16&&xQueueReceive(commands,&c,0)==pdTRUE;++i){
  if(c.epoch!=rt.stopSeen){
   if(int32_t(c.epoch-rt.stopSeen)>0){cancelAllSpeech();rt.stopSeen=c.epoch;}
   else{if(c.kind==Kind::PCM)releasePCM();if(c.kind!=Kind::Cue)releaseSpeech();continue;}
  }
  if(c.kind==Kind::Cue){
   if(c.value==uint32_t(Loopy::Cue::Hmm)&&LoopyVoices::AVAILABLE){rt.cueAsset=LoopyVoices::hmm();rt.cueCursor=0;}
   else rt.synth.cue(static_cast<Loopy::Cue>(c.value));
   continue;
  }
  if(rt.count==12){
   if(c.kind==Kind::PCM)releasePCM();
   releaseSpeech();pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,-22);continue;
  }
  rt.pending[(rt.head+rt.count)%12]=c;++rt.count;
 }
 if(!rt.speech&&rt.count){c=rt.pending[rt.head];rt.head=(rt.head+1)%12;--rt.count;startSpeech(c);}
}
inline void addPre(const int16_t *clean,const int16_t *raw,unsigned n){
 for(unsigned i=0;i<n;++i){rt.pre[rt.preAt]=clean[i];rt.preRaw[rt.preAt]=raw[i];rt.preAt=(rt.preAt+1)%PRE_SAMPLES;if(rt.preCount<PRE_SAMPLES)++rt.preCount;}
}
inline void beginRecording(const Desired& d){
 rt.capturing=true;rt.recordWakeCandidate=d.wakeCandidate;rt.activeRecordSeq=++rt.recordSeq;rt.recordCount=0;rt.quietBlocks=0;
 // Freeze processing and gain for this utterance; both variants share the
 // same time axis and gain. The raw variant is pre-DSP, not pre-amplification.
 rt.recordGainPercent=d.micGainPercent;rt.recordLimited=0;
 rt.recordMode=rt.reducer.mode();rt.recordSpeechVad=rt.appliedSpeechVad;rt.recordVadMode=rt.appliedVadMode;
 const unsigned begin=(rt.preAt+PRE_SAMPLES-rt.preCount)%PRE_SAMPLES;
 for(unsigned i=0;i<rt.preCount;++i){const unsigned at=(begin+i)%PRE_SAMPLES;
  captureBuffer[rt.recordCount]=gainedSample(rt.pre[at],rt.recordGainPercent,&rt.recordLimited);
  rawCaptureBuffer[rt.recordCount]=gainedSample(rt.preRaw[at],rt.recordGainPercent);++rt.recordCount;
 }
 pushEvent(EventType::VoiceStart,rt.activeRecordSeq);
}
inline void finishRecording(uint32_t now,bool truncated){
 const uint32_t bytes=rt.recordCount*2;
 pushEvent(EventType::VoiceEnd,rt.activeRecordSeq,bytes,true,false,truncated);
 if(recordLock&&xSemaphoreTake(recordLock,pdMS_TO_TICKS(10))==pdTRUE){
  if(info.ready)++rt.overwritten;
  int16_t *tmp=savedBuffer;savedBuffer=captureBuffer;captureBuffer=tmp;
  tmp=rawSavedBuffer;rawSavedBuffer=rawCaptureBuffer;rawCaptureBuffer=tmp;
  info={rt.activeRecordSeq,rt.recordCount,now,true,truncated,rt.recordGainPercent,rt.recordLimited,
        rt.recordMode,rt.recordSpeechVad,rt.recordVadMode,!rt.recordWakeCandidate,NoiseReducer::LatencySamples,rt.recordWakeCandidate};
  xSemaphoreGive(recordLock);
  pushEvent(EventType::UtteranceReady,rt.activeRecordSeq,bytes,true,false,truncated);
 }else pushEvent(EventType::Fault,rt.activeRecordSeq,0,false,false,truncated,Loopy::Phrase::None,-23);
 rt.capturing=false;rt.recordCount=0;rt.waitForQuiet=truncated;clearPre();
}
inline void expireRecording(uint32_t now){
 if(recordLock&&xSemaphoreTake(recordLock,0)==pdTRUE){
  if(info.ready&&uint32_t(now-info.capturedAtMs)>=RECORD_EXPIRY_MS){
   memset(savedBuffer,0,info.sampleCount*sizeof(int16_t));
   if(rawSavedBuffer)memset(rawSavedBuffer,0,info.sampleCount*sizeof(int16_t));
   info.ready=false;
  }
  xSemaphoreGive(recordLock);
 }
}
// Audio-task ownership: HTTP/UI only changes Desired; DSP/VAD state is never
// mutated from the web task. Timeout is checked even when I2S yields no data.
inline void serviceProcessing(uint32_t now,const Desired& d){
 if(!rt.processingStarted){
  rt.processingStarted=true;rt.detector.begin(d.vadMode);rt.appliedVadMode=d.vadMode;
  rt.appliedSpeechVad=d.speechVad;rt.reducer.setMode(d.noiseMode);
 }
 if(!rt.capturing){
  if(rt.reducer.mode()!=d.noiseMode||rt.appliedSpeechVad!=d.speechVad||rt.appliedVadMode!=d.vadMode)clearPre();
  rt.reducer.setMode(d.noiseMode);rt.appliedSpeechVad=d.speechVad;
  if(d.vadMode!=rt.appliedVadMode){
   rt.detector.setMode(d.vadMode);rt.appliedVadMode=d.vadMode;
   rt.vadAt=0;rt.frameOutput=false;rt.vadHasDecision=false;rt.speechDetected=false;
  }
 }
 if(d.calibrationSerial!=rt.calibrationSeen){
  rt.calibrationSeen=d.calibrationSerial;
  if(d.calibrationStart){
   cancelRecording();rt.waitForQuiet=false;rt.reducer.resetNoiseProfile();
   rt.detector.reset();rt.vadAt=0;rt.frameOutput=false;rt.vadHasDecision=false;rt.speechDetected=false;
   rt.calibrationAt=now;rt.calibrationProgress=0;
   rt.calibrationPhase=rt.detector.ready()?NoiseCalibrationPhase::Running:NoiseCalibrationPhase::Failed;
  }else{
   rt.calibrationPhase=NoiseCalibrationPhase::Cancelled;
  }
 }
 if(rt.calibrationPhase==NoiseCalibrationPhase::Running&&uint32_t(now-rt.calibrationAt)>=10000){
  rt.calibrationPhase=NoiseCalibrationPhase::Failed;
 }
}
inline void processMicFrame(const int16_t *data,unsigned n,uint32_t now,const Desired& d,bool output){
 if(!data||n!=BLOCK)return;
 const uint32_t dspAt=micros();
 uint64_t sum=0;uint32_t peak=0;
 for(unsigned i=0;i<n;++i){const int32_t v=data[i];sum+=int64_t(v)*v;const uint32_t a=v<0?-v:v;if(a>peak)peak=a;}
 rt.peak=peak;rt.rms=n?uint32_t(sqrt(double(sum)/n)):0;
 const bool echo=output||rt.speech||(rt.outputEver&&uint32_t(now-rt.lastOutputMs)<300);
 rt.echoSuppressed=echo;
 // VAD and spectral learning always describe exactly this same 10 ms block.
 // Never silently substitute RMS if requested speech VAD is unavailable.
 if(echo){rt.vadHasDecision=false;rt.speechDetected=false;}
 else{
  const int decision=rt.detector.process(data,n);
  rt.vadHasDecision=decision>=0;rt.speechDetected=decision==1;
 }
 const float threshold=fmaxf(float(d.vadFloor),rt.noiseRms*(rt.appliedSpeechVad?1.35f:3.2f)+(rt.appliedSpeechVad?15.0f:35.0f));
 const bool nonVoice=rt.vadHasDecision&&!rt.speechDetected;
 if(!echo&&!rt.capturing&&(rt.appliedSpeechVad?nonVoice:rt.rms<threshold))rt.noiseRms+=.012f*(rt.rms-rt.noiseRms);
 int16_t clean[BLOCK],alignedRaw[BLOCK],amplified[BLOCK];
 const bool learnNoise=!echo&&!rt.capturing&&rt.detector.ready()&&nonVoice;
 // Keep the delay line and spectral window running with the input gate closed.
 rt.reducer.processBlock(data,clean,alignedRaw,n,rt.speechDetected,learnNoise);
 rt.cleanRms=rt.reducer.stats().cleanRms;
 if(rt.calibrationPhase==NoiseCalibrationPhase::Running){
  const uint32_t samples=rt.reducer.stats().noiseLearningSamples;
  rt.calibrationProgress=uint8_t(samples>=48000?100:samples*100u/48000u);
  if(samples>=48000)rt.calibrationPhase=NoiseCalibrationPhase::Complete;
 }
 const GainBlockStats gain=applyGain(clean,amplified,n,rt.capturing?rt.recordGainPercent:d.micGainPercent);
 rt.postRms=gain.rms;rt.postPeak=gain.peak;rt.micLimited+=gain.limitedSamples;
 rt.dspLastUs=micros()-dspAt;if(rt.dspLastUs>rt.dspPeakUs)rt.dspPeakUs=rt.dspLastUs;
 if(rt.dspLastUs>10000)++rt.dspOverruns;
 const bool enabled=d.capture&&captureBuffer&&savedBuffer&&rawCaptureBuffer&&rawSavedBuffer&&!echo&&
                    rt.calibrationPhase!=NoiseCalibrationPhase::Running&&(!rt.appliedSpeechVad||rt.detector.ready());
 if(!enabled||(rt.capturing&&rt.recordWakeCandidate!=d.wakeCandidate)){cancelRecording();return;}
 const bool hot=rt.rms>=threshold&&(!rt.appliedSpeechVad||(rt.vadHasDecision&&rt.speechDetected));
 // Counters hold samples (not I2S reads), so partial reads keep the same timing.
 if(rt.waitForQuiet){if(!hot){rt.quietBlocks+=n;if(rt.quietBlocks>=4800){rt.waitForQuiet=false;clearPre();}}else rt.quietBlocks=0;return;}
 if(!rt.capturing){
  addPre(clean,alignedRaw,n);
  rt.hotBlocks=hot?rt.hotBlocks+n:0;
  if(rt.hotBlocks>=(rt.appliedSpeechVad?1280u:480u))beginRecording(d);
  return;
 }
 const unsigned room=MAX_SAMPLES-rt.recordCount,copy=n<room?n:room;
 memcpy(captureBuffer+rt.recordCount,amplified,copy*sizeof(int16_t));
 // Count only stored samples, including a possibly partial final block.
 for(unsigned i=0;i<copy;++i){
  rawCaptureBuffer[rt.recordCount+i]=gainedSample(alignedRaw[i],rt.recordGainPercent);
  if(fabsf(float(clean[i])*(rt.recordGainPercent*.01f))>GAIN_KNEE)++rt.recordLimited;
 }
 rt.recordCount+=copy;
 rt.quietBlocks=hot?0:rt.quietBlocks+n;
 if(rt.recordCount>=MAX_SAMPLES){finishRecording(now,true);return;}
 if(rt.quietBlocks>=9600&&rt.recordCount>=4000)finishRecording(now,false);
}
inline void processMic(const int16_t *data,unsigned n,uint32_t now,const Desired& d,bool output){
 serviceProcessing(now,d);
 if(!data||!n||n>BLOCK)return;
 const bool partOutput=output||rt.speech||(rt.outputEver&&uint32_t(now-rt.lastOutputMs)<300);
 for(unsigned i=0;i<n;++i){
  rt.frameOutput=rt.frameOutput||partOutput;
  rt.vadFrame[rt.vadAt++]=data[i];
  if(rt.vadAt==BLOCK){
   const bool frameOutput=rt.frameOutput;rt.vadAt=0;rt.frameOutput=false;
   processMicFrame(rt.vadFrame,BLOCK,now,d,frameOutput);
  }
 }
}
inline void run(void*){
 mic.setPins(14,18,-1,17);mic.setTimeout(20);
 rt.micOK=mic.begin(I2S_MODE_STD,SAMPLE_RATE,I2S_DATA_BIT_WIDTH_32BIT,I2S_SLOT_MODE_STEREO);
 amp.setPins(41,38,42);amp.setTimeout(20);
 rt.ampOK=amp.begin(I2S_MODE_STD,SAMPLE_RATE,I2S_DATA_BIT_WIDTH_16BIT,I2S_SLOT_MODE_STEREO);
 if(!rt.micOK)pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,-10);
 if(!rt.ampOK)pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,-11);
 int32_t input[BLOCK*2];int16_t mono[BLOCK],stereo[BLOCK*2];
 for(;;){
  const uint32_t now=millis();Desired d;
  portENTER_CRITICAL(&mux);d=desired;portEXIT_CRITICAL(&mux);
  serviceProcessing(now,d);
  serviceCommands(now,d);
  // Listening takes priority over purring, otherwise purr would mask its own listener forever.
  rt.synth.setPurr(d.purr&&!d.capture&&!rt.speech&&!d.alarm&&rt.calibrationPhase!=NoiseCalibrationPhase::Running);
  rt.synth.setAlarm(d.alarm);
  size_t received=0;
  if(rt.micOK){
   const esp_err_t e=i2s_channel_read(mic.rxChan(),input,sizeof(input),&received,20);
   if(e!=ESP_OK&&e!=ESP_ERR_TIMEOUT){++rt.ioErrors;if(rt.ioErrors%100==1)pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,e);}
  }
  const unsigned frames=received/(2*sizeof(int32_t));
  for(unsigned i=0;i<frames;++i){int32_t v=input[2*i]>>16;mono[i]=int16_t(v);}
  bool audible=false;
  for(unsigned i=0;i<BLOCK;++i){
   float sample=rt.synth.next(rt.speech);
   if(rt.cueAsset.data&&rt.cueCursor<rt.cueAsset.samples*2u){
    const uint32_t at=rt.cueCursor>>1;
    const int16_t a=decodeMuLaw(rt.cueAsset.data[at]);
    const int16_t b=decodeMuLaw(rt.cueAsset.data[at+1<rt.cueAsset.samples?at+1:at]);
    const float env=fminf(1.0f,fminf(rt.cueCursor/160.0f,(rt.cueAsset.samples*2u-rt.cueCursor)/200.0f));
    sample+=((rt.cueCursor&1)?(int32_t(a)+b)*.5f:float(a))*.5f*env;
    ++rt.cueCursor;
   }
   if(rt.speech&&!rt.draining&&rt.voiceCursor<rt.voiceSamples){
    float speech=0;
    if(rt.pcm)speech=pcmBuffer[rt.voiceCursor]*.65f;
    else{
     const uint32_t at=rt.voiceCursor>>1;
     const int16_t a=decodeMuLaw(rt.asset.data[at]);
     const int16_t b=decodeMuLaw(rt.asset.data[at+1<rt.asset.samples?at+1:at]);
     speech=((rt.voiceCursor&1)?(int32_t(a)+b)*.5f:float(a))*.65f;
    }
    const float edge=fminf(1.0f,fminf(rt.voiceCursor/160.0f,(rt.voiceSamples-rt.voiceCursor)/200.0f));
    sample+=speech*edge;
    if(++rt.voiceCursor>=rt.voiceSamples){rt.draining=true;rt.drainUntil=now+160;}
   }
   const int16_t value=gainedSample(sample,d.speakerGainPercent,&rt.speakerLimited);
   stereo[i*2]=value;stereo[i*2+1]=value;
   if(value>8||value<-8)audible=true;
  }
  if(rt.ampOK){
   size_t written=0;const esp_err_t e=i2s_channel_write(amp.txChan(),stereo,sizeof(stereo),&written,20);
   if(e!=ESP_OK||written!=sizeof(stereo)){
    ++rt.ioErrors;finishSpeech(true);
    if(rt.ioErrors%100==1)pushEvent(EventType::Fault,0,0,false,false,false,Loopy::Phrase::None,e==ESP_OK?-12:e);
   }
  }
  const uint32_t processedAt=millis();
  if(audible&&rt.ampOK){rt.lastOutputMs=processedAt;rt.outputEver=true;}
  if(frames)processMic(mono,frames,processedAt,d,audible&&rt.ampOK);
  else if(rt.capturing)cancelRecording();
  expireRecording(processedAt);publish(d);
  if(!rt.micOK&&!rt.ampOK)vTaskDelay(pdMS_TO_TICKS(10));else vTaskDelay(1);
 }
}
} // namespace Detail

inline bool begin(){
 using namespace Detail;
 if(started)return task!=nullptr;
 started=true;
 commands=xQueueCreate(16,sizeof(Command));events=xQueueCreate(48,sizeof(Event));
 recordLock=xSemaphoreCreateMutex();pcmLock=xSemaphoreCreateMutex();
 if(!commands||!events||!recordLock||!pcmLock)return false;
 captureBuffer=static_cast<int16_t*>(heap_caps_malloc(MAX_SAMPLES*2,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
 savedBuffer=static_cast<int16_t*>(heap_caps_malloc(MAX_SAMPLES*2,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
 rawCaptureBuffer=static_cast<int16_t*>(heap_caps_malloc(MAX_SAMPLES*2,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
 rawSavedBuffer=static_cast<int16_t*>(heap_caps_malloc(MAX_SAMPLES*2,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
 pcmBuffer=static_cast<int16_t*>(heap_caps_malloc(MAX_SAMPLES*2,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
 // A missing PSRAM pool disables capture/PCM upload; fixed Flash phrases still work.
 if(!captureBuffer||!savedBuffer||!rawCaptureBuffer||!rawSavedBuffer){
  if(captureBuffer)heap_caps_free(captureBuffer);
  if(savedBuffer)heap_caps_free(savedBuffer);
  if(rawCaptureBuffer)heap_caps_free(rawCaptureBuffer);
  if(rawSavedBuffer)heap_caps_free(rawSavedBuffer);
  captureBuffer=savedBuffer=rawCaptureBuffer=rawSavedBuffer=nullptr;
 }
 Status s={};s.taskRunning=true;portENTER_CRITICAL(&mux);published=s;portEXIT_CRITICAL(&mux);
 const BaseType_t ok=xTaskCreatePinnedToCore(run,"LoopyAudio",12288,nullptr,1,&task,0);
 if(ok!=pdPASS){task=nullptr;portENTER_CRITICAL(&mux);published.taskRunning=false;portEXIT_CRITICAL(&mux);return false;}
 return true;
}
inline Status status(){Status s;portENTER_CRITICAL(&Detail::mux);s=Detail::published;portEXIT_CRITICAL(&Detail::mux);return s;}
inline bool popEvent(Event& e){return Detail::events&&xQueueReceive(Detail::events,&e,0)==pdTRUE;}
inline void setPurr(bool on){portENTER_CRITICAL(&Detail::mux);Detail::desired.purr=on;portEXIT_CRITICAL(&Detail::mux);}
inline void setAlarm(bool on){portENTER_CRITICAL(&Detail::mux);Detail::desired.alarm=on;portEXIT_CRITICAL(&Detail::mux);}
inline void setCaptureEnabled(bool on,bool wakeCandidate=false){portENTER_CRITICAL(&Detail::mux);Detail::desired.capture=on;Detail::desired.wakeCandidate=on&&wakeCandidate;portEXIT_CRITICAL(&Detail::mux);}
inline void setVadThreshold(uint16_t level){if(level<30)level=30;if(level>5000)level=5000;portENTER_CRITICAL(&Detail::mux);Detail::desired.vadFloor=level;portEXIT_CRITICAL(&Detail::mux);}
inline void setSpeakerGainPercent(uint16_t percent){if(percent>MAX_SPEAKER_GAIN_PERCENT)percent=MAX_SPEAKER_GAIN_PERCENT;portENTER_CRITICAL(&Detail::mux);Detail::desired.speakerGainPercent=percent;portEXIT_CRITICAL(&Detail::mux);}
inline void setMicGainPercent(uint16_t percent){if(percent<100)percent=100;if(percent>MAX_MIC_GAIN_PERCENT)percent=MAX_MIC_GAIN_PERCENT;portENTER_CRITICAL(&Detail::mux);Detail::desired.micGainPercent=percent;portEXIT_CRITICAL(&Detail::mux);}
inline bool setProcessing(DenoiseMode mode,bool speechVad,uint8_t vadMode){
 if(uint8_t(mode)>2||vadMode>3)return false;
 portENTER_CRITICAL(&Detail::mux);Detail::desired.noiseMode=mode;Detail::desired.speechVad=speechVad;Detail::desired.vadMode=vadMode;portEXIT_CRITICAL(&Detail::mux);return true;
}
inline uint32_t startNoiseCalibration(){
 portENTER_CRITICAL(&Detail::mux);Detail::desired.calibrationStart=true;const uint32_t seq=++Detail::desired.calibrationSerial;portEXIT_CRITICAL(&Detail::mux);return seq;
}
inline uint32_t cancelNoiseCalibration(){
 portENTER_CRITICAL(&Detail::mux);Detail::desired.calibrationStart=false;const uint32_t seq=++Detail::desired.calibrationSerial;portEXIT_CRITICAL(&Detail::mux);return seq;
}
inline uint32_t commandEpoch(){uint32_t e;portENTER_CRITICAL(&Detail::mux);e=Detail::desired.stopEpoch;portEXIT_CRITICAL(&Detail::mux);return e;}
inline bool playCue(Loopy::Cue cue){
 if(cue==Loopy::Cue::Purr){setPurr(true);return true;}
 if(cue==Loopy::Cue::Alarm){setAlarm(true);return true;}
 const Detail::Command c={Detail::Kind::Cue,uint32_t(cue),commandEpoch()};
 return Detail::commands&&xQueueSend(Detail::commands,&c,0)==pdTRUE;
}
inline bool playPhrase(Loopy::Phrase phrase){
 if(phrase==Loopy::Phrase::None||!LoopyVoices::get(phrase).data)return false;
 if(!Detail::commands||!Detail::reserveSpeech())return false;
 const Detail::Command c={Detail::Kind::Phrase,uint32_t(phrase),commandEpoch()};
 const bool ok=xQueueSend(Detail::commands,&c,0)==pdTRUE;
 if(!ok)Detail::releaseSpeech();
 return ok;
}
inline bool playPCM(const int16_t* data,uint32_t sampleCount){
 using namespace Detail;
 if(!data||!sampleCount||sampleCount>MAX_SAMPLES||!pcmBuffer||!commands||!pcmLock)return false;
 if(!reserveSpeech())return false;
 if(xSemaphoreTake(pcmLock,pdMS_TO_TICKS(20))!=pdTRUE){releaseSpeech();return false;}
 if(pcmReserved){xSemaphoreGive(pcmLock);releaseSpeech();return false;}
 memcpy(pcmBuffer,data,sampleCount*sizeof(int16_t));pcmReserved=true;
 const Command c={Kind::PCM,sampleCount,commandEpoch()};
 const bool ok=xQueueSend(commands,&c,0)==pdTRUE;
 if(!ok){pcmReserved=false;releaseSpeech();}
 xSemaphoreGive(pcmLock);return ok;
}
// Copy while both buffers are owned. A later recording/ack/expiry cannot change
// queued playback; event.recordingSeq lets the app distinguish test replay from TTS.
inline bool playRecording(uint32_t seq,bool raw=false){
 using namespace Detail;
 if(!seq||!pcmBuffer||!savedBuffer||!commands||!pcmLock||!recordLock)return false;
 if(!reserveSpeech())return false;
 if(xSemaphoreTake(pcmLock,pdMS_TO_TICKS(20))!=pdTRUE){releaseSpeech();return false;}
 if(pcmReserved){xSemaphoreGive(pcmLock);releaseSpeech();return false;}
 if(xSemaphoreTake(recordLock,pdMS_TO_TICKS(20))!=pdTRUE){xSemaphoreGive(pcmLock);releaseSpeech();return false;}
 const bool valid=info.ready&&info.seq==seq&&info.sampleCount&&info.sampleCount<=MAX_SAMPLES&&(!raw||(rawSavedBuffer&&info.rawAvailable));
 const uint32_t count=valid?info.sampleCount:0;
 if(valid)memcpy(pcmBuffer,raw?rawSavedBuffer:savedBuffer,count*sizeof(int16_t));
 xSemaphoreGive(recordLock);
 if(!valid){xSemaphoreGive(pcmLock);releaseSpeech();return false;}
 pcmReserved=true;
 const Command c={Kind::PCM,count,commandEpoch(),seq};
 const bool ok=xQueueSend(commands,&c,0)==pdTRUE;
 if(!ok){pcmReserved=false;releaseSpeech();}
 xSemaphoreGive(pcmLock);return ok;
}
inline uint32_t stopSpeech(){portENTER_CRITICAL(&Detail::mux);const uint32_t epoch=++Detail::desired.stopEpoch;portEXIT_CRITICAL(&Detail::mux);return epoch;}
inline uint32_t speechEpoch(){return commandEpoch();}
inline RecordingInfo recordingInfo(){
 RecordingInfo i={};if(!Detail::recordLock)return i;
 if(xSemaphoreTake(Detail::recordLock,pdMS_TO_TICKS(20))==pdTRUE){i=Detail::info;xSemaphoreGive(Detail::recordLock);}return i;
}
// A zero result means EOF, a changed/expired seq, or a busy buffer. A consumer
// must retain the initial sequence and abort on an unexpected short read.
inline size_t copyRecording(uint32_t seq,size_t offsetBytes,void* dst,size_t maxBytes,bool raw=false){
 using namespace Detail;
 if(!dst||!recordLock||!savedBuffer||xSemaphoreTake(recordLock,pdMS_TO_TICKS(20))!=pdTRUE)return 0;
 size_t n=0;const size_t bytes=info.sampleCount*2;
 if(info.ready&&info.seq==seq&&offsetBytes<bytes&&(!raw||(rawSavedBuffer&&info.rawAvailable))){n=bytes-offsetBytes;if(n>maxBytes)n=maxBytes;memcpy(dst,reinterpret_cast<uint8_t*>(raw?rawSavedBuffer:savedBuffer)+offsetBytes,n);}
 xSemaphoreGive(recordLock);return n;
}
inline bool ackRecording(uint32_t seq){
 using namespace Detail;
 if(!recordLock||xSemaphoreTake(recordLock,pdMS_TO_TICKS(20))!=pdTRUE)return false;
 const bool ok=info.ready&&info.seq==seq;
 if(ok){memset(savedBuffer,0,info.sampleCount*2);if(rawSavedBuffer)memset(rawSavedBuffer,0,info.sampleCount*2);info.ready=false;}
 xSemaphoreGive(recordLock);return ok;
}
}
