"""Opt-in, single-capture A/B/C trial using the existing Camera components.

Nothing opens on import/preparation. One shared Pose and dynamic Hand ROI feed
all branches. Identical checkpoints reuse exact inference output; private
verification/memory never do. Raw reception recording is independent of model
speed. This entry collects only; explicit branch training happens at boundaries.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_ai_value_experiment import ARMS, ABCStudyRecorder, load_plan, read_records, _open_append
from .evaluate_live_pipeline import IDENTITY
from .voice_interaction_gate import HAND_CLUSTER_GEOMETRY

WINDOW = "FocusBuddy | Same-frame A/B/C comparison"
ANCHORED_DIALOGUE_INTERVAL_SECONDS = 18.
ACTIONS = ("正常打字或使用鼠标，让双手和桌面入镜", "单手拿起手机或相机，缓慢改变角度",
           "双手拿另一件物品，保持手腕和物品可见", "放下物品，再遮挡或交叉一只手腕")
QUESTION_CHECK_ACTIONS = ("左手拿水瓶到胸前，露出手腕；手和瓶一起缓慢移动一点",
    "继续稳拿同一水瓶，手腕不要被挡；听到英文问题就回答物品名称",
    "换成手机或相机，露出手腕并稳拿；听到问题后直接回答",
    "继续稳拿物品，等待问题；不要遮住手腕，保持肩膀入镜")


def add_live_arguments(parser):
    import argparse
    parser.add_argument("--plan", required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--capture-group", required=True)
    parser.add_argument("--round-number", type=int, default=1)
    parser.add_argument("--development-prior-round-checkpoints", action="store_true",
                        help="Evaluate verified B/C candidates from the previous round in development, without adopting them")
    parser.add_argument("--round-seconds", type=float, default=90.)
    parser.add_argument("--action-profile", choices=("standard", "local-question-check", "local-question-bottle",
        "local-question-object", "local-question-steady", "camera-training-views", "heldout-objects"), default="standard")
    parser.add_argument("--max-wall-seconds", type=float, default=240.)
    parser.add_argument("--phase", choices=("runtime", "post_training_local_only"), default="runtime")
    parser.add_argument("--camera-url")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--conf", type=float, default=.25)
    parser.add_argument("--iou", type=float, default=.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--participant-start-confirmation",action=argparse.BooleanOptionalAction,default=True,
        help="Require an explicit start in the ready preview; disabling is only for headless engineering without voice/learning")
    parser.add_argument("--local-voice-feedback", action="store_true")
    parser.add_argument("--voice-arm", choices=("both", "B", "C"), default="both",
                        help="Enable automatic dialogue for one arm during component acceptance")
    parser.add_argument("--anchored-question-feedback", action="store_true",
                        help="Use an anchored local question with a shared minimum interval between new dialogues")
    parser.add_argument("--assisted-voice-check", action="store_true",
                        help="Allow V to request one separate live voice check on the currently displayed frame")
    parser.add_argument("--voice-language", choices=("en-US", "zh-CN"), default="en-US")
    parser.add_argument("--voice-backend", choices=("local", "whisper"), default="local",
                        help="Windows speech recognition or offline Whisper; audio stays local")
    parser.add_argument("--voice-whisper-model", help="Existing local multilingual Faster Whisper model directory")
    parser.add_argument("--voice-profile", default=None)
    parser.add_argument("--question-evidence-seconds",type=float,default=1.,
                        help="Stable local-candidate window shared by B and C; repeated current hand–object evidence is required")
    parser.add_argument("--immediate-hand-question", action="store_true",
                        help="During a live trial, permit a single current uncertain detection at the hand to ask")
    parser.add_argument("--voice-require-hand-motion", action="store_true",
                        help="Require matched hand and object movement for automatic voice questions")
    parser.add_argument("--voice-coarse-hand-context", action=argparse.BooleanOptionalAction, default=True,
                        help="Use measured coarse hand points as supplementary question evidence")
    parser.add_argument("--allow-training-images", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--collect-pc-idle", action="store_true",
                        help="Opt in to simultaneous OS idle seconds only; no app names, titles or typed contents")
    parser.add_argument("--save-review-frames", action="store_true",
                        help="Save up to four predeclared raw PNGs plus same-frame comparisons locally")
    parser.add_argument("--manual-review-arm", choices=("B", "C"), default="B",
                        help="M explicitly saves one original for later user-drawn training review in this branch")
    parser.add_argument("--cloud-authorization", help="Explicit approval bound to this exact frozen study plan")
    parser.add_argument("--cloud-budget-amendment", help="Separate approval of a higher cumulative cap for this round and existing ledger")


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _print_start_message(acknowledged):
    message=("已确认开始计时和已启用的录制：现在按窗口底部中文提示完成动作。"if acknowledged else
        "无人值守工程检查已开始；不作为参与者动作或问答验收。")
    try:print(message,flush=True)
    except UnicodeError:
        print("Explicit start confirmed: timing and opted-in recording have started."if acknowledged else
            "Unattended engineering started; participant actions and dialogue are not validated.",flush=True)


def _action_instructions(profile):
    if profile == "heldout-objects":
        return (
            "把本轮两件新物品放在桌面，保持都能看清",
            "拿起其中一件，缓慢改变朝向，另一件留在桌上",
            "放下第一件，拿起另一件并换一个位置",
            "把两件放回桌面，让其中一件部分遮挡后再露出",
        )
    if profile == "camera-training-views":
        return (
            "把相机举到胸前，正面朝向镜头，尽量露出完整机身和一侧手腕",
            "把相机转成斜侧面后保持，手指尽量避开相机边缘",
            "把相机向镜头靠近一点，保持完整机身入镜",
            "把相机移回稍远的位置，换一个角度；听到问题时保持不动并回答",
        )
    if profile == "local-question-steady":
        steady = "保持同一件物品在胸前，腕和肘入镜；听到问题直接回答物品名，回答时保持不动"
        return ("缓慢举起物品，露出手腕和手肘，然后保持物品位置和朝向",
            steady, steady, steady)
    if profile=="local-question-object":
        return ("把物品拿到胸前，露出至少一侧手腕和手肘；手和物品一起缓慢移动",
            "保持同一物品入镜；听到英文问题后，保持静止并回答实际物品名称",
            "回答完再移动；不用换物品，保持手腕和手肘尽量可见",
            "继续保持同一物品入镜，等待程序结束；按实际物品名称回答")
    if profile=="local-question-bottle":
        return (QUESTION_CHECK_ACTIONS[0],QUESTION_CHECK_ACTIONS[1],QUESTION_CHECK_ACTIONS[1],QUESTION_CHECK_ACTIONS[1])
    return QUESTION_CHECK_ACTIONS if profile=="local-question-check" else ACTIONS


def _sha(frame):
    return hashlib.sha256(frame.tobytes()).hexdigest()


def _source(meta):
    return {key: meta[key] for key in IDENTITY}


def _recent_question_history(records, *, wall_seconds=None):
    """Actual dialog attempts persist across process/round boundaries."""
    wall_seconds = time.time() if wall_seconds is None else wall_seconds
    history = {arm: [] for arm in ("B", "C")}; seen = set()
    for record in records:
        arm = record.get("arm"); identifier = record.get("question_id")
        if record.get("kind") != "event" or record.get("event_type") != "question_asked" or arm not in history:
            continue
        key = (arm, identifier)
        if key in seen: continue
        stamp = datetime.fromisoformat(record["recorded_at_utc"].replace("Z", "+00:00")).timestamp()
        seen.add(key)
        if stamp > wall_seconds-3600: history[arm].append(stamp)
    return history


def _clean(value):
    """No image arrays or private audio can enter structured observation data."""
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items() if key != "annotated_frame"}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    if hasattr(value, "shape") and getattr(value, "ndim", 0) > 0:
        raise ValueError("Raw pixels cannot be stored in structured observations")
    if hasattr(value, "item"):
        return value.item()
    return value


def _write_new(path, value):
    with local_path(path).open("x", encoding="utf-8") as stream:
        json.dump(_clean(value), stream, ensure_ascii=False, allow_nan=False, indent=2)


def _append(path, value):
    with _open_append(path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(_clean(value), ensure_ascii=False, allow_nan=False)+"\n")


def runtime_args(options, plan, arm, *, cloud_allowed=False, effective_cloud_caps=None):
    """Build existing validated runtime options, without reading keys/devices."""
    from .live_yolo import get_args
    from .verification_profiles import get_profile, profile_arguments
    branch = plan["arms"][arm]
    backend = "openai" if arm == "C" and cloud_allowed else "local"
    root = Path(plan["directory"])/"arms"/arm/"runtime"
    readonly = plan["environments"][options.environment] == "final_test" or options.phase == "post_training_local_only"
    cloud_budget = {**plan["cloud_proposal"], **(effective_cloud_caps or {})} if backend == "openai" else None
    voice_enabled = options.local_voice_feedback and options.voice_arm in ("both", arm)
    voice_backend = options.voice_backend if voice_enabled else "local"
    args = ["--recording-mode", "development", "--ai-verification", backend,
            "--verification-operational-policy", "local_then_ai", "--verification-comparison",
            "--verification-source-view", "live", "--verification-threshold", ".90",
            "--verification-track-gap", "3", "--verification-dir", str(root),
            "--ai-discovery-memory-dir", str(branch["memory_root"]),
            "--no-hand-roi", "--no-screen-roi", "--pose-fps", "0", "--device", options.device,
            "--conf", str(options.conf), "--iou", str(options.iou), "--imgsz", str(options.imgsz),
            "--voice-language", options.voice_language, "--voice-backend", voice_backend,
            "--voice-ai-wait-seconds",str(options.question_evidence_seconds),
            "--voice-coarse-hand-context" if options.voice_coarse_hand_context else "--no-voice-coarse-hand-context"]
    if options.camera_url:
        args += ["--camera-url", options.camera_url]
    if cloud_budget is not None:
        profile = cloud_budget["profile"]
        if get_profile(profile["profile"]) != profile:
            raise ValueError("The frozen cloud configuration differs from the configured provider profile")
        args += profile_arguments(profile["profile"])
        args += ["--allow-cloud-vision", "--ai-scene-discovery", "--verification-max-concurrent", "1",
                 "--verification-hourly-usd", str(cloud_budget["max_usd"]), "--verification-daily-usd", str(cloud_budget["max_usd"])]
        if cloud_budget["max_calls"] is not None:
            call_limit = str(cloud_budget["max_calls"])
            args += ["--verification-hourly-calls", call_limit, "--verification-daily-calls", call_limit]
    if voice_enabled:
        args += ["--local-voice-feedback"]
        if getattr(options, "anchored_question_feedback", False):
            args += ["--anchored-question-feedback"]
        if getattr(options, "immediate_hand_question", False):
            args += ["--immediate-hand-question"]
        if options.voice_require_hand_motion:
            args += ["--voice-require-hand-motion"]
        if options.voice_profile:
            args += ["--voice-profile", options.voice_profile]
        if getattr(options, "voice_whisper_model", None):
            args += ["--voice-whisper-model", options.voice_whisper_model]
    if options.allow_training_images:
        args += ["--allow-training-images"]
    if readonly:
        # A persistent paid budget ledger remains mandatory. Only learning
        # stores are disabled, rather than disabling accounting via ephemeral.
        args += ["--no-recognition-memory", "--no-ai-discovery-memory"]
    # A formal comparison collects now and trains only at explicit boundaries.
    result = get_args(args)
    if cloud_budget is not None and cloud_budget["max_calls"] is None:
        result.verification_hourly_calls = result.verification_daily_calls = None
    result.controlled_comparison = True
    result.learning_collection_root = branch["training_root"]
    return result


class AskAuditProxy:
    """Observe the actual recognizer.ask boundary, never infer speech from UI.

    A started playback attempt is not proof that a participant heard it. The
    original recognizer still owns playback, microphone, consent and retries.
    """
    def __init__(self, recognizer, worker, on_start, on_finish, *, on_outcome=None):
        self.recognizer, self.worker = recognizer, worker
        self.on_start, self.on_finish = on_start, on_finish
        self.on_outcome = on_outcome

    def __getattr__(self, name):
        return getattr(self.recognizer, name)

    def ask(self, text, **kwargs):
        question = deepcopy(self.worker.active_question() or {})
        began = time.monotonic(); self.on_start(question)
        answer = None
        try:
            answer = self.recognizer.ask(text, **kwargs)
            return answer
        finally:
            self.on_finish(question, max(0., time.monotonic()-began))
            if self.on_outcome is not None:
                self.on_outcome(question, _voice_turn_diagnostics(answer))


def _voice_turn_diagnostics(answer):
    """Persist timing and recognizer outcome without audio, transcripts or prompts."""
    answer = answer if isinstance(answer, dict) else {}
    diagnostics = answer.get("diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    status, stage = answer.get("status"), diagnostics.get("stage")
    confidence = answer.get("confidence")
    result = {
        "recognizer_status": status if status in ("recognized", "local_ai_transcribed", "unheard", "timeout",
                                                  "unavailable", "error", "cancelled") else "unknown",
        "stage": stage if stage in ("startup", "asr_init", "grammar_commands", "grammar_dictation",
            "audio_input", "tts_init", "tts_wait", "recognize", "complete") else None,
        "text_present": bool(isinstance(answer.get("text"), str) and answer["text"].strip()),
        "confidence": confidence if type(confidence) in (int, float) and 0 <= confidence <= 1 else None,
        "transcript_saved": False, "audio_saved": False,
    }
    for key in ("playback_completed", "listening_started", "speech_detected"):
        if type(diagnostics.get(key)) is bool:
            result[key] = diagnostics[key]
    reason = diagnostics.get("reason")
    if reason in ("initial_silence_timeout", "no_recognition_result", "utterance_deadline",
                  "babble_timeout", "sapi_process_timeout", "sapi_runtime_error", "playback_timeout",
                  "listening_deadline_before_start", "listening_turn_deadline", "preparation_deadline",
                  "recognition_cancelled", "input_stream_ended"):
        result["termination_reason"] = reason
    if type(diagnostics.get("dictation_available")) is bool:
        result["dictation_available"] = diagnostics["dictation_available"]
    for key in ("tts_ms", "asr_ms", "listen_ready_delay_ms", "elapsed_ms",
                "speech_detected_at_ms", "listening_started_at_ms", "playback_completed_at_ms"):
        value = diagnostics.get(key)
        if type(value) in (int, float) and 0 <= value <= 180000:
            result[key] = value
    if answer.get("provider_contract") == "bounded_local_whisper_v1" or "capture_status" in answer:
        result["speech_detected"] = answer.get("speech_detected") is True
        kind = answer.get("capture_status")
        if kind in ("no_speech", "too_short", "clipped", "capture_error", "incomplete_utterance",
                    "unreliable_transcript", "timeout"):
            result["capture_status"] = kind
        if answer.get("network_request_attempted") is False:
            result["network_request_attempted"] = False
    if answer.get("provider_contract") == "bounded_local_whisper_v1":
        result["transcription_backend"] = "faster-whisper"
        value = answer.get("latency_ms")
        if type(value) in (int, float) and 0 <= value <= 180000:
            result["transcription_latency_ms"] = value
        quality = answer.get("quality") or {}
        if isinstance(quality, dict):
            result["transcription_quality"] = {k:quality[k] for k in (
                "min_avg_logprob", "max_no_speech_prob", "max_compression_ratio", "vad_duration_seconds")
                if type(quality.get(k)) in (int, float) and math.isfinite(quality[k])}
    return result


def _guard_cloud_runtime(runtime, recorder, *, phase, round_number):
    """A damaged paid ledger disables cloud; local observations keep running."""
    from .camera_ai_value_budget import install_study_budget
    try:
        install_study_budget(runtime, recorder)
        return None
    except Exception as error:
        # This hook runs before the very first process()/request. Removing the
        # provider and choosing local_only is an additional independent barrier
        # even when installation failed before assigning its blocked ledger.
        runtime.engine.provider = None
        runtime.engine.config.policy = "local_only"
        reason = "study_budget_unavailable_"+type(error).__name__
        recorder.record_event("C", "note", phase=phase, round_number=round_number,
            note_type="cloud_disabled_budget_integrity", reason=reason, new_api_calls=0,
            local_inference_continues=True, budget_automatically_reset=False)
        print("AI BUDGET UNAVAILABLE: local continues; accounting requires review.", flush=True)
        return reason


class SharedStudyVision:
    """Reuse formal Pose/Motion/HandROI code with one common ROI geometry."""
    def __init__(self, contexts, args, session_id, *, loader=None, inference=None, pipeline=None, warmup=None):
        from .camera_candidate_training import _load_yolo
        from .live_yolo import infer_frame, warmup_models
        from .single_camera_observation import SingleObservationPipeline
        from .hand_roi import HandROIProcessor
        self.contexts, self.args, self.session_id = deepcopy(contexts), deepcopy(args), session_id
        self.args.ai_verification = "off"; self.args.recording_mode = "ephemeral"
        self.args.hand_roi = False; self.args.screen_roi = False
        self.args.pose_fps = 0.; self.args.yolo_fps = 0.; self.args.no_preview = True
        self.inference = inference or infer_frame
        self.warmup = warmup or warmup_models
        self.models = {}
        for context in contexts.values():
            digest = context["current_model_sha256"]
            if digest not in self.models:
                self.models[digest] = (loader or _load_yolo)(context["current_model_path"])
        self.pipeline = pipeline or SingleObservationPipeline(self.args, Path("."), session_id)
        self.warmed = {}; self.cache = {}; self.signatures = {}
        self.processors = {arm: HandROIProcessor(self._callback(arm), context["current_model_path"],
            size_multiplier=getattr(args, "hand_roi_size_multiplier", 2.4),
            min_fraction=getattr(args, "hand_roi_min_fraction", .2), max_fraction=getattr(args, "hand_roi_max_fraction", .65))
            for arm, context in contexts.items()}

    def _infer(self, arm, pixels):
        context = self.contexts[arm]; digest = context["current_model_sha256"]
        key = (digest, tuple(pixels.shape), _sha(pixels))
        if key not in self.cache:
            self.cache[key] = self.inference(self.models[digest], context["current_model_path"], pixels.copy(),
                self.args, warmed=self.warmed.get(digest, False))
        return deepcopy(self.cache[key])

    def _callback(self, arm):
        def infer(pixels):
            self.signatures[arm].append(_sha(pixels))
            return self._infer(arm, pixels)
        return infer

    def infer(self, frame, meta):
        began = time.perf_counter(); digest = _sha(frame)
        if digest != meta["source_frame_sha256"]:
            raise ValueError("Shared source frame hash changed")
        if not self.warmed:
            self.warmed = self.warmup(self.models, frame, self.args)
        self.cache = {}; self.signatures = {arm: [] for arm in self.contexts}
        full = {arm: self._infer(arm, frame) for arm in self.contexts}
        visual = self.pipeline.process(frame.copy(), deepcopy(meta), deepcopy(full["A"]))
        pose, motion = visual["pose"], visual.get("motion") or {}
        linked = {**meta, "camera_motion_status": motion.get("camera_motion_status")}
        hand = {arm: processor.process(frame.copy(), pose=deepcopy(pose), full_frame=deepcopy(full["A"]),
                                      meta=deepcopy(linked)) for arm, processor in self.processors.items()}
        signatures = {arm: [{"hand": roi["hand"], "roi_xyxy": roi["roi_xyxy"], "crop_pixel_sha256": value}
            for roi, value in zip(hand[arm]["rois"], self.signatures[arm])] for arm in self.contexts}
        if any(len(signatures[arm]) != len(hand[arm]["rois"]) for arm in self.contexts) or any(
                value != signatures["A"] for value in signatures.values()) or _sha(frame) != digest:
            raise ValueError("All study branches must analyze the same source/crop pixels")
        return {"full_frame": full, "hand_roi": hand, "common_pose": pose, "common_motion": motion,
                "roi_signature": signatures["A"], "shared_processing_ms": (time.perf_counter()-began)*1000,
                "unique_model_count": len(self.models), "unique_inference_calls": len(self.cache),
                "geometry_source": "A_frozen_baseline_shared_by_all"}

    def reset(self, reason="CAMERA_DISCONNECTED"):
        for name in ("motion", "reliability"):
            component = getattr(self.pipeline, name, None)
            if component is not None: component.reset(reason)
        for name in ("_last_yolo", "_last_pose", "_previous_sample"):
            if hasattr(self.pipeline, name): setattr(self.pipeline, name, None)
        self.cache.clear()
        if hasattr(self.pipeline, "reset"):
            self.pipeline.reset(reason)

    def close(self):
        return self.pipeline.close()


class ParticipantStartGate:
    """A visible and ready frame plus explicit participant input starts a trial.

    Injected UI acknowledgements are permitted only by run_live's simulated
    owner contract. This records an explicit start, not verified participant
    actions or proof that subsequent speech was heard.
    """
    def __init__(self, clock=time.monotonic, *, required=True):
        self.clock=clock;self.required=required;self.lock=threading.RLock();self.started=threading.Event()
        self.ready_at=None;self.displayed_source=None;self.confirmation=None

    def mark_ready(self):
        with self.lock:
            if self.ready_at is None:self.ready_at=self.clock()

    def mark_displayed(self, meta):
        with self.lock:
            if self.ready_at is not None:self.displayed_source=deepcopy(_source(meta))

    def acknowledge(self, key, *, synthetic=False, clicked=False):
        with self.lock:
            mouse = clicked is True and not synthetic
            key_valid = type(key) is int and key in (10, 13, 32)
            if (not self.required or self.started.is_set() or self.ready_at is None or self.displayed_source is None
                    or not (mouse or key_valid)):
                return False
            self.confirmation={"confirmed_at_utc":_stamp(),"confirmed_monotonic":self.clock(),
                "key":None if mouse else "SPACE" if key==32 else "ENTER", "source_identity":deepcopy(self.displayed_source),
                "acknowledgement_source":"simulated_ui" if synthetic else "native_window_start_click" if mouse else "native_window_key",
                "is_simulated":synthetic is True,"user_confirmation":True}
            self.started.set();return True

    def begin_unattended(self, meta, *, synthetic=False):
        with self.lock:
            if self.required or self.started.is_set() or self.ready_at is None:return False
            self.confirmation={"confirmed_at_utc":None,"confirmed_monotonic":self.clock(),"key":None,
                "source_identity":deepcopy(_source(meta)),"acknowledgement_source":"explicit_unattended_engineering_option",
                "is_simulated":synthetic is True,"user_confirmation":False}
            self.started.set();return True

    def snapshot(self):
        with self.lock:
            return {"required":self.required,"state":("STARTED" if self.required else "UNATTENDED_ENGINEERING_STARTED")if self.started.is_set() else
                "READY_NOT_STARTED" if self.ready_at is not None else "WARMING_UP_NOT_STARTED",
                "model_ready":self.ready_at is not None,"ready_frame_displayed":self.displayed_source is not None,
                "confirmed":self.started.is_set()and self.required,"trial_started":self.started.is_set(),
                "confirmation":deepcopy(self.confirmation)}


class SourceMonitor:
    """Bounded RAM preview and health, plus optional existing capture recorder."""
    def __init__(self, recorder=None, clock=time.monotonic, *, wait_for_participant_start=False):
        self.recorder, self.clock = recorder, clock
        self.wait_for_participant_start=wait_for_participant_start;self.actions_started_at=None
        self.lock = threading.Lock(); self.latest = None; self.newest = 0; self.failures = 0
        self.fresh_seconds = 0.; self.last_tick = clock(); self.last_good = None; self.decoded_bytes = 0
        self.first_good = None
        self.last_digest = None; self.last_content_change = None; self.identical_packets = 0

    def submit(self, packet):
        with self.lock:
            now = self.clock()
            if (self.last_good is not None and now-self.last_good <= 2. and
                    self.last_content_change is not None and now-self.last_content_change <= 4.):
                self.fresh_seconds += max(0., now-self.last_tick)
            self.last_tick = now
            if packet.get("frame") is None:
                self.failures += 1; self.last_good = None
                self.last_digest = None; self.last_content_change = None
            else:
                self.last_good = now; self.latest = packet; self.newest += 1
                if self.first_good is None: self.first_good = now
                self.decoded_bytes += int(packet["frame"].nbytes)
                digest = _sha(packet["frame"])
                if digest != self.last_digest:
                    self.last_digest = digest; self.last_content_change = now
                else: self.identical_packets += 1
        if (self.recorder is not None and (not self.wait_for_participant_start or
                self.actions_started_at is not None and packet.get("received_monotonic",-math.inf)>self.actions_started_at)):
            self.recorder.submit(packet)

    def state(self):
        with self.lock:
            age = None if self.last_good is None else max(0., self.clock()-self.last_good)
            span = self.last_good-self.first_good if self.last_good is not None and self.first_good is not None else None
            unchanged = None if self.last_content_change is None else max(0., self.clock()-self.last_content_change)
            return {"capture_packets": self.newest, "capture_failures": self.failures,
                "fresh_capture_seconds": 0. if self.wait_for_participant_start and self.actions_started_at is None else self.fresh_seconds,
                "source_age_seconds": age,
                "decoded_bgr_bytes_received": self.decoded_bytes, "network_bytes_measured": False,
                "decoded_source_span_seconds": span,
                "decoded_frame_rate_hz": (self.newest-1)/span if span is not None and span > 0 else None,
                "identical_pixel_packets": self.identical_packets, "unchanged_content_seconds": unchanged,
                "actions_clock_paused_content": unchanged is not None and unchanged > 4.,
                "content_unchanged_could_be_static_scene_or_frozen_source": True,
                "camera_status": "CONNECTED" if age is not None and age <= 2 else "STALE_OR_DISCONNECTED",
                "latest": self.latest}

    def begin_actions(self):
        # Model loading/warmup is not participant action time.
        with self.lock:
            self.fresh_seconds = 0.; self.last_tick = self.clock()
            self.actions_started_at=self.last_tick
            if self.last_good is not None: self.last_content_change = self.last_tick


def _voice_worker_busy(voice):
    pending=getattr(voice.worker,"pending_status",None)
    status=pending()if callable(pending)else{}
    counts = (status.get("pending_questions"), status.get("unpolled_results")) if isinstance(status, dict) else ()
    return voice.worker.active_question() is not None or any(type(count) is int and count > 0 for count in counts)


class NativeTrialWindow:
    """A persistent ready view with explicit mouse controls and no key-repeat abort."""

    def __init__(self, cv2, np):
        self.cv2, self.np = cv2, np
        self.created = self.visibility_observed = False
        self.buttons = {}
        self.pressed = self.mouse_action = None

    def _click(self, event, x, y, _flags, _userdata):
        hit = next((name for name, (x0, y0, x1, y1) in self.buttons.items()
                    if x0 <= x < x1 and y0 <= y < y1), None)
        if event == self.cv2.EVENT_LBUTTONDOWN:
            self.pressed = hit
        elif event == self.cv2.EVENT_LBUTTONUP:
            if hit and hit == self.pressed:
                self.mouse_action = hit
            self.pressed = None

    def _closed(self):
        try:
            visible = self.cv2.getWindowProperty(WINDOW, self.cv2.WND_PROP_VISIBLE) > 0
        except self.cv2.error:
            visible = False
        self.visibility_observed |= visible
        return self.visibility_observed and not visible

    def show(self, image, *, started, ready):
        """Return a key, explicit start click, and identifiable exit source."""
        if self.created and self._closed():
            return -1, False, "native_window_close"
        if not started:
            image = self._controls(image, ready)
        else:
            self.buttons.clear()
        self.cv2.imshow(WINDOW, image)
        if not self.created:
            self.cv2.setMouseCallback(WINDOW, self._click)
            self.created = True
        key = self.cv2.waitKey(20) & 255
        action, self.mouse_action = self.mouse_action, None
        if self._closed():
            return key, False, "native_window_close"
        if action == "cancel" and not started:
            return key, False, "native_window_cancel_click"
        if started and key in (27, ord("q")):
            return key, False, "native_window_escape" if key == 27 else "native_window_q"
        return key, ready and not started and action == "start", None

    def _controls(self, image, ready):
        from .verification_comparison import _chinese_prompt_font

        height, width = image.shape[:2]
        bar = self.np.full((56, width, 3), 30, dtype=self.np.uint8)
        button_width = min(188, (width-36)//2)
        self.buttons = {"cancel": (24+button_width, height+7, 24+2*button_width, height+49)}
        if ready:
            self.buttons["start"] = (12, height+7, 12+button_width, height+49)
        for name, (x0, y0, x1, y1) in self.buttons.items():
            color = (75, 126, 31) if name == "start" else (82, 82, 82)
            bar[y0-height:y1-height, x0:x1] = color
        font = _chinese_prompt_font(20)
        if font is not None:
            from PIL import Image, ImageDraw
            canvas = Image.fromarray(bar[:, :, ::-1])
            draw = ImageDraw.Draw(canvas)
            for name, (x0, y0, _, _) in self.buttons.items():
                draw.text((x0+14, y0-height+8), "开始  Start" if name == "start" else "取消  Cancel",
                          font=font, fill="white")
            bar = self.np.asarray(canvas)[:, :, ::-1]
        else:
            for name, (x0, y0, _, _) in self.buttons.items():
                self.cv2.putText(bar, name.title(), (x0+14, y0-height+28), self.cv2.FONT_HERSHEY_SIMPLEX,
                                 .65, (255, 255, 255), 1, self.cv2.LINE_AA)
        return self.np.vstack((image, bar))


def _voice_offer_age(voice):
    value = getattr(voice, "new_offer_max_age_seconds", 2.)
    return float(value) if type(value) in (int, float) and 0 < value <= 4. else 2.


def _voice_ui_policy(voice,verification,meta,state,*,is_owner,now,budget_available):
    """Bound processed-frame age separately from independent camera freshness."""
    age=now-meta["received_monotonic"]
    camera_ok=(meta.get("camera_status","CONNECTED")=="CONNECTED"and
        state.get("camera_status","CONNECTED")=="CONNECTED"and not state.get("actions_clock_paused_content"))
    ready=any(item.get("eligible")is True and item.get("context_trusted")is True
        for item in(verification.get("question_interaction")or{}).get("decisions")or[]if isinstance(item,dict))
    maximum=getattr(voice,"live_max_age_seconds",3.)
    age_limit = _voice_offer_age(voice)
    context_cap = 5. if age_limit > 2. else 3.
    maximum=min(context_cap,maximum)if type(maximum)in(int,float)and math.isfinite(maximum)else 3.
    normal=is_owner and camera_ok and 0<=age<=age_limit
    retained=(is_owner and camera_ok and age_limit<age<=maximum and ready and _voice_worker_busy(voice))
    return normal or retained,normal and budget_available and ready


def _dialogue_interval_available(question_history, wall_now, minimum_interval):
    return minimum_interval <= 0 or not any(stamp > wall_now-minimum_interval
        for timestamps in question_history.values() for stamp in timestamps)


def _select_voice_owner(runtimes, verifications, meta, state, question_history, limit,
                        *, active_owner=None, now=None, wall_now=None, minimum_interval=0.):
    """One audio owner; an unqualified nonempty list cannot starve another arm."""
    now=time.monotonic()if now is None else now
    wall_now=time.time()if wall_now is None else wall_now
    voices={arm:runtime.voice_feedback for arm,runtime in runtimes.items()
            if arm in ("B","C")and getattr(runtime,"voice_feedback",None)is not None}
    busy=[]
    for arm,voice in voices.items():
        if _voice_worker_busy(voice):busy.append(arm)
    # Includes queued/preparing work before active_question is populated. Never
    # admit another owner merely because its targets currently look preferable.
    if active_owner in busy:return active_owner
    if busy:return min(busy)
    if not _dialogue_interval_available(question_history, wall_now, minimum_interval):
        return None
    age = now-meta["received_monotonic"]
    if (age < 0 or state.get("actions_clock_paused_content")or
            state.get("camera_status","CONNECTED")!="CONNECTED"or meta.get("camera_status","CONNECTED")!="CONNECTED"):return None
    eligible=[]
    for arm in voices:
        if age > _voice_offer_age(voices[arm]):
            continue
        verification=verifications.get(arm)or{}
        keys={target.get("object_key")or str(target.get("track_id"))+":"+str(target.get("generation"))
              for target in verification.get("question_targets")or[]if isinstance(target,dict)}
        ready=any(isinstance(item,dict)and item.get("eligible")is True and item.get("context_trusted")is True
            and item.get("object_key")in keys for item in(verification.get("question_interaction")or{}).get("decisions")or[])
        available=getattr(voices[arm],"offerable_target_count",None)
        if ready and callable(available):
            try:ready=available(meta,now=now)>0
            except Exception:ready=False
        count=sum(stamp>wall_now-3600 for stamp in question_history.get(arm,[]))
        if ready and count<limit:eligible.append((count,arm))
    return min(eligible)[1]if eligible else None


def _record_voice_ui_admission(recorder, seen, *, arm, meta, original_verification,
                               remaining_verification, active_owner, now, content_paused,
                               frame_displayed, present_result, phase, round_number, source_age_limit_seconds=2.,
                               dialogue_paced=False):
    """Audit the first post-display admission observation per source and arm.

    This observes the existing UI suppression rules; it grants no permission
    and is never evidence of speech, hearing, an answer or training. Later
    renders of the same source must not create repeated audit events.
    """
    source = _source(meta)
    key = (arm, *(source[field] for field in IDENTITY))
    if key in seen:
        return None
    original = original_verification.get("question_targets") or []
    remaining = remaining_verification.get("question_targets") or []
    decisions = (original_verification.get("question_interaction") or {}).get("decisions") or []
    eligible = sum(item.get("eligible") is True for item in decisions if isinstance(item, dict))
    age = max(0., now-meta["received_monotonic"])
    error_code = None
    if isinstance(present_result, dict) and present_result.get("error_code"):
        value = present_result["error_code"]
        # Persist only a bounded exception identifier, never exception text,
        # a full path, a key or an arbitrary provider response.
        error_code = (value if isinstance(value, str) and value.isascii() and
                      value.isidentifier() and len(value) <= 80 else "REDACTED_ERROR_CODE")
    reasons = []
    if error_code:
        reasons.append("present_feedback_error")
    if arm != active_owner:
        reasons.append("not_audio_owner")
    if dialogue_paced:
        reasons.append("shared_dialogue_interval")
    if age > source_age_limit_seconds:
        reasons.append(f"source_age_exceeds_{source_age_limit_seconds:g}_seconds")
    if content_paused:
        reasons.append("static_or_frozen_content")
    if not frame_displayed:
        reasons.append("current_frame_not_displayed")
    if not original:
        reasons.append("no_question_targets")
    if not eligible:
        reasons.append("no_interaction_eligible_target")
    pipeline = (present_result.get("voice_pipeline") or {}) if isinstance(present_result, dict) else {}
    safe_pipeline = {}
    if isinstance(pipeline, dict):
        for field in ("binding_count", "eligible_binding_count", "pending_questions"):
            value = pipeline.get(field)
            if type(value) is int and 0 <= value <= 1000000:
                safe_pipeline[field] = value
        if type(pipeline.get("worker_running")) is bool:
            safe_pipeline["worker_running"] = pipeline["worker_running"]
        value = pipeline.get("last_worker_result_status")
        if isinstance(value, str) and value.isascii() and value.isidentifier() and len(value) <= 80:
            safe_pipeline["last_worker_result_status"] = value
        offer = pipeline.get("last_offer")
        if isinstance(offer, dict):
            safe_offer = {}
            for field in ("status", "reason"):
                value = offer.get(field)
                if isinstance(value, str) and value.isascii() and value.isidentifier() and len(value) <= 80:
                    safe_offer[field] = value
            value = offer.get("encoded_chars")
            if type(value) is int and 0 <= value <= 1000000:
                safe_offer["encoded_chars"] = value
            safe_pipeline["last_offer"] = safe_offer
    diagnostic = {"note_type": "voice_ui_admission",
        "observation_stage": "after_actual_display_present_feedback",
        "first_post_display_observation_per_source_arm": True,
        "source_age_seconds": age, "source_age_limit_seconds": source_age_limit_seconds,
        "observed_monotonic": now, "audio_owner": active_owner, "is_audio_owner": arm == active_owner,
        "static_or_frozen_content": bool(content_paused), "current_frame_displayed": bool(frame_displayed),
        "original_target_count": len(original), "remaining_target_count": len(remaining),
        "gate_eligible_count": eligible, "suppression_reasons": reasons,
        "status": "UI_OBSERVED_SUPPRESSION_OR_UNAVAILABLE" if reasons else "UI_READY_NOT_PROOF_OF_SPEECH",
        "present_feedback_error_code": error_code,
        "present_feedback_returned_unavailable": isinstance(present_result, dict) and present_result.get("status") == "unavailable",
        "voice_pipeline": safe_pipeline,
        "actual_question_started": None, "participant_hearing_verified": False,
        "training_started": False}
    recorder.record_event(arm, "note", source_identity=source, phase=phase,
        round_number=round_number, **diagnostic)
    seen.add(key)
    return diagnostic


def _question_diagnostic(verification, pose, hand_roi):
    """Current-frame diagnostics, never a claim that speech was played/heard."""
    fallback=(verification or {}).get("local_question_fallback") or {}
    interaction=(verification or {}).get("question_interaction") or {}
    decisions=interaction.get("decisions") or []
    candidates=fallback.get("candidate_decisions") or []
    targets=(verification or {}).get("question_targets") or []
    ready=sum(item.get("eligible") is True for item in decisions)
    wrist_available = any((value or {}).get("status") == "RELIABLE"
                          for value in ((hand_roi or {}).get("hand_status") or {}).values())
    reason=None
    if ready:
        reason="READY_FOR_VOICE_WORKER_NOT_YET_SPOKEN"
    elif (pose or {}).get("status")!="OK":
        reason="POSE_"+str((pose or {}).get("status") or "MISSING")
    elif decisions and (wrist_available or interaction.get("status") == "CURRENT_EVIDENCE_EVALUATED"):
        from collections import Counter
        reason=Counter(str(item.get("reason") or "UNKNOWN") for item in decisions).most_common(1)[0][0]
    elif not wrist_available:
        reason="NO_CURRENT_RELIABLE_WRIST"
    elif any(item.get("reason")=="raw_support_or_track_geometry_ambiguous" for item in candidates):
        reason="RAW_SUPPORT_AMBIGUOUS"
    elif candidates:
        reason="COLLECTING_STABLE_TRACK_EVIDENCE"
    else:
        reason="NO_LOCAL_QUESTION_CANDIDATE"
    return {"pose_status":(pose or {}).get("status"), "candidate_count":len(candidates),
        "target_count":len(targets),"interaction_ready_count":ready,"reason":reason,
        "actual_question_started":None,"meaning":"candidate readiness only; actual recognizer.ask is audited separately"}


def _view(frame, outputs, meta, state, elapsed, duration, cv2, np, *, live_frame=None, live_meta=None, annotated_frames=None,
          actions=None, pose=None, question_reference=None):
    from .verification_comparison import _chinese_action_prompt_block
    panels = []
    titles = {"A": "A | FROZEN LOCAL + HAND ROI", "B": "B | LOCAL + USER LEARNING", "C": "C | LOCAL + USER + CLOUD"}
    if state.get("heldout_evaluation"):
        titles = {"A": "A | FROZEN LOCAL BASELINE", "B": "B | LOCAL / CLOUD OFF",
                  "C": "C | CLOUD REVIEW ENABLED" if state.get("cloud_authorized") else "C | CLOUD NOT RUN"}
    for arm in ARMS:
        image = (annotated_frames or {}).get(arm, frame).copy(); result = outputs[arm]
        if pose is not None:
            from .pose_observation import draw_pose_overlay
            image = draw_pose_overlay(image, pose, cv2, show_unreliable=True)
        for item in result["predictions"]:
            box = item.get("bbox_xyxy")
            if not box or item.get("accepted") is False:
                continue
            x1, y1, x2, y2 = [int(round(value)) for value in box]
            color = (40, 220, 80) if item.get("source", "local") == "local" else (0, 220, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
            cv2.putText(image, f"{item.get('class_name','?')} [{item.get('source','local')}]", (max(0,x1), max(12,y1-3)),
                cv2.FONT_HERSHEY_SIMPLEX, .32, color, 1)
        header = np.zeros((68, frame.shape[1], 3), np.uint8)
        checkpoint = result.get("development_checkpoint")
        model_label = f" | R{checkpoint['training_round_number']} candidate" if checkpoint else ""
        for row, text in enumerate((titles[arm], f"Frame {meta['frame_id']} | {result['status']}{model_label}",
                result.get("status_reason", "same source pixels / no training during capture"))):
            color = (0, 100, 255) if row == 2 and result.get("budget_warning") else (230,230,230)
            cv2.putText(header, text[:66], (5, 17+21*row), cv2.FONT_HERSHEY_SIMPLEX, .35, color, 1)
        panels.append(np.vstack((header, image)))
    view = np.hstack(panels)
    # This is a separate LIVE RAW panel, never stale pose/boxes on new pixels.
    if live_frame is not None:
        thumb = cv2.resize(live_frame, (frame.shape[1], frame.shape[0]))
        strip = np.zeros((frame.shape[0], view.shape[1], 3), np.uint8)
        strip[:, :frame.shape[1]] = thumb
        age = max(0., (time.monotonic()-meta["received_monotonic"])*1000)
        live_id = (live_meta or {}).get("source_frame_id", "?")
        controls = "Q/Esc: stop | S: evaluation snapshot" if state.get("automatic_feedback_only") else "Q/Esc: stop | S: snapshot | M: draw boxes later"
        if not (state.get("participant_start") or {}).get("trial_started", True):
            controls = "Click Start / Cancel | Enter / Space: start"
        for row, text in enumerate((f"LIVE RAW frame {live_id} (no delayed boxes)", f"TOP results frame {meta['frame_id']} | receive age: {age:.0f} ms",
                f"Camera: {state['camera_status']} | received: {state['capture_packets']}",
                controls, "Timing pauses when camera is stale")):
            cv2.putText(strip, text, (frame.shape[1]+10, 28+28*row), cv2.FONT_HERSHEY_SIMPLEX, .48, (220,220,220), 1)
        for index,arm in enumerate(("B","C")):
            diagnostic=outputs[arm].get("question_diagnostic")
            if diagnostic:
                text=f"Question {arm}: {diagnostic['reason']} | targets {diagnostic['target_count']}"
                cv2.putText(strip,text[:88],(frame.shape[1]+10,173+26*index),cv2.FONT_HERSHEY_SIMPLEX,.40,(0,220,255),1)
        if question_reference is not None:
            arm, crop = question_reference
            available_width = min(202, max(1, strip.shape[1]//4))
            scale = min(available_width/crop.shape[1], max(1, strip.shape[0]-55)/crop.shape[0])
            size = max(1, round(crop.shape[1]*scale)), max(1, round(crop.shape[0]*scale))
            left = strip.shape[1]-available_width-8
            cv2.putText(strip, f"{arm} | QUESTION OBJECT", (left, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        .4, (0, 220, 255), 1, cv2.LINE_AA)
            strip[30:30+size[1],left:left+size[0]] = cv2.resize(crop, size)
        view = np.vstack((view, strip))
    stage = min(3, int(4*elapsed/max(.001, duration)))
    prompt = f"第 {stage+1}/4 组：{(actions or ACTIONS)[stage]}\n有效摄像时间剩余 {max(0.,duration-elapsed):.0f} 秒；上排为同帧识别，下方为实时原画。"
    if not (state.get("participant_start") or {}).get("trial_started",True):
        prompt="准备就绪，尚未开始。先拿好本轮要测试的物品。\n点击「开始」或按 Enter／空格；点击「取消」退出。"
        wrist_status = state.get("ready_wrist_status")
        if wrist_status is not None:
            readable = {"RELIABLE": "可靠", "OCCLUDED": "遮挡", "LOW_CONFIDENCE": "置信度低"}
            left = readable.get(wrist_status.get("left"), "未确认")
            right = readable.get(wrist_status.get("right"), "未确认")
            prompt = (f"左腕 {left}／右腕 {right}。让物品和至少一侧手腕、手肘同时入镜。\n"
                      "点击「开始」或按 Enter／空格；点击「取消」退出。")
    elif state.get("actions_clock_paused_content"):
        prompt = "计时暂停：画面像素持续未变，可能静止或图传冻结。\n请轻轻移动手确认画面是否更新；不要继续赶后续动作。"
    if state.get("assisted_voice_prompt") and (state.get("participant_start") or {}).get("trial_started"):
        prompt += "\n" + state["assisted_voice_prompt"]
    if state.get("finishing_voice"):
        prompt = "本轮动作已结束。请答完当前问题，窗口会继续等待。\n可看黄框确认指的是哪件物品。"
    if state.get("voice_result_notice"):
        prompt += "\n" + state["voice_result_notice"]
    prompt_block, _ = _chinese_action_prompt_block(prompt, view.shape[1], cv2, np)
    # A spoken-question status change can wrap onto another line. Keep the
    # video canvas fixed and fit only the prompt, preserving source pixels.
    footer_height = 240
    if prompt_block.shape[0] > footer_height:
        prompt_block = cv2.resize(prompt_block, (view.shape[1], footer_height),
            interpolation=cv2.INTER_AREA)
    footer = np.zeros((footer_height, view.shape[1], 3), dtype=np.uint8)
    footer[:prompt_block.shape[0]] = prompt_block
    return np.vstack((view, footer))


def run_live(options, *, recorder=None, reader=None, vision_factory=None, runtime_factory=None, ui=None):
    """Execute real capture only after preparation and explicit --execute.

    Tests can inject all device/model/UI owners; their plan must be simulated.
    C without authorization is UNAVAILABLE, never counted as zero accuracy.
    """
    plan = load_plan(options.plan)
    if options.environment not in plan["environments"] or not 1 <= options.round_number <= plan["round_count"]:
        raise ValueError("Choose a predeclared environment and valid round")
    if not options.capture_group.strip() or not all(math.isfinite(v) and v > 0 for v in
            (options.round_seconds, options.max_wall_seconds)):
        raise ValueError("Bounded acquisition time and a capture group are required")
    if not math.isfinite(options.question_evidence_seconds) or not .5<=options.question_evidence_seconds<=30:
        raise ValueError("Question evidence window must be finite in [.5,30] seconds")
    final = plan["environments"][options.environment] == "final_test"
    post = options.phase == "post_training_local_only"
    automatic_feedback_only = plan.get("automatic_feedback_only") is True
    anchored_questions = getattr(options, "anchored_question_feedback", False)
    local_whisper = getattr(options, "voice_backend", "local") == "whisper"
    if local_whisper and (not options.local_voice_feedback or options.assisted_voice_check):
        raise ValueError("Offline Whisper requires live automatic voice feedback and does not use the separate V check")
    if anchored_questions and not options.local_voice_feedback:
        raise ValueError("Anchored questions require live voice feedback")
    if options.voice_arm != "both" and not options.local_voice_feedback:
        raise ValueError("Selecting a voice arm requires live voice feedback")
    minimum_dialogue_interval = ANCHORED_DIALOGUE_INTERVAL_SECONDS if anchored_questions else 0.
    if options.cloud_budget_amendment is not None and (post or not options.cloud_authorization):
        raise ValueError("A live cloud budget amendment requires the original cloud approval and a runtime round")
    trial_checkpoints = options.development_prior_round_checkpoints
    if trial_checkpoints and (final or post or options.round_number < 2):
        raise ValueError("Experimental checkpoints require development runtime in round 2 or later")
    if (final or post) and (options.allow_training_images or options.local_voice_feedback):
        raise ValueError("Held-out or post-training evaluation cannot collect labels or train")
    if options.no_preview and options.local_voice_feedback:
        raise ValueError("Live source-confirmed voice requires the visible preview")
    if options.assisted_voice_check and (automatic_feedback_only or not options.local_voice_feedback or options.voice_language != "en-US"):
        raise ValueError("The V voice check requires the visible English local voice feedback option")
    if not options.participant_start_confirmation and (not options.no_preview or
            options.local_voice_feedback or options.allow_training_images or options.action_profile!="standard"):
        raise ValueError("Disabling start confirmation is only for explicit headless engineering without voice, learning or participant action prompts")
    if not options.execute:
        return {"status": "PREPARED", "plan": options.plan, "camera_opened": False, "key_loaded": False,
                "api_calls": 0, "training_started": False, "images_saved": False,
                "participant_start_required":options.participant_start_confirmation,"participant_start_status":"NOT_STARTED",
                "next": "Repeat with --execute, then click Start or press Enter/Space in the ready preview"if options.participant_start_confirmation else
                    "Repeat with --execute for explicitly opted-in unattended engineering; no participant validation"}
    if plan["simulation"] and any(value is None for value in (reader, vision_factory)):
        raise ValueError("A simulated study requires injected synthetic capture and vision")
    if not plan["simulation"] and any(value is not None for value in (reader, vision_factory, runtime_factory, ui)):
        raise ValueError("Injected test owners cannot be recorded as real study evidence")
    if options.no_preview and ui is None and options.participant_start_confirmation:
        raise ValueError("Participant trials require a visible preview and explicit participant start")
    local_transcriber = None
    if local_whisper and not plan["simulation"]:
        from .voice_local_transcription import configured_local_transcriber
        local_transcriber = configured_local_transcriber(getattr(options, "voice_whisper_model", None))
    import cv2
    import numpy as np
    from .camera_closed_loop_benchmark import _default_reader, _local_predictions, _effective_predictions
    from .verification_runtime import VerificationRuntime
    from .camera_test_media import CameraTestMediaRecorder
    from .camera_capture_video import CaptureVideoRecorder
    from .spoken_source_review import SpokenSourceReviewBuffer
    owned_recorder = recorder is None
    recorder = recorder or ABCStudyRecorder(options.plan, cloud_authorization=options.cloud_authorization,
        cloud_budget_amendment=options.cloud_budget_amendment,cloud_budget_round_number=options.round_number)
    effective_cloud_caps = recorder.cloud_budget_caps()
    try:
        if trial_checkpoints:
            recorder.use_development_checkpoints(environment_id=options.environment, round_number=options.round_number,
                                                phase=options.phase)
        contexts = {arm: recorder.context(arm,development_checkpoints=trial_checkpoints) for arm in ARMS}
        directory = local_path(plan["directory"])/"captures"/("run_"+uuid4().hex[:12])
        directory.mkdir(parents=True, exist_ok=False)
    except BaseException:
        if owned_recorder:
            recorder.close()
        raise
    raw_sources = {"schema_version": "camera_ai_value_saved_sources_v1", "plan_sha256": plan["plan_sha256"], "sources": []}
    model_provenance = {arm:{"model_sha256":context["current_model_sha256"],
                             "development_checkpoint":context.get("development_checkpoint")}
                        for arm,context in contexts.items()}
    session_id = directory.name; stop = threading.Event(); lock = threading.RLock()
    participant_start=ParticipantStartGate(required=options.participant_start_confirmation)
    shared = {"latest": None, "error": None, "frames": 0, "stop_reason":None, "first_source_timestamp_utc": None,
              "last_source_timestamp_utc": None,"first_formal_source_received_monotonic":None,
              "last_formal_source_received_monotonic":None,"processed_action_counts":{f"action_{i}":0 for i in range(1,5)},
              "successful_action_counts":{f"action_{i}":0 for i in range(1,5)}}; runtimes = {}; vision = None
    media = None; capture = None; pc_sampler = None; resource_sampler = None
    thread = None; snapshot_events = set(); seen_requests = set(); seen_questions = set()
    spoken_reviews = SpokenSourceReviewBuffer(enabled=options.allow_training_images and not final and not post and not plan["simulation"],
        arm=options.manual_review_arm)
    seen_voice_ui_admissions = set()
    saved_source_ids = set(); asked_audio = set(); ask_durations = {}; close_events = {}; shutdown_safe = True
    owner_started = {}
    voice_result_notice = None
    cloud_disabled = {}; seen_budget_messages = set()
    assisted = None
    assisted_leases = []
    assisted_events = []
    assisted_prompt = "按 V 听问题。请拿相机、手机、水瓶或音箱，听完后说 camera、phone、bottle 或 speaker。"
    question_history = _recent_question_history(read_records(options.plan))
    key_loaded = False; c_not_executed_reason = "cloud arm not authorized / not executed"

    def drain_assisted_voice():
        if assisted is None:
            return
        for event in assisted.poll():
            assisted_events.append(event)
            _append(directory/"assisted_voice_check.jsonl", event)
            details = {key: value for key, value in event.items() if key != "source_identity"}
            recorder.record_event("B", "note", source_identity=event["source_identity"],
                phase=options.phase, round_number=options.round_number,
                note_type="participant_requested_voice_check", **details)
        if not assisted.busy:
            while assisted_leases:
                worker, token = assisted_leases.pop()
                worker.release_audio_lease(token)

    def drain_question_feedback(arm, runtime):
        nonlocal voice_result_notice
        for answer in runtime.drain_user_feedback():
            if not automatic_feedback_only and spoken_reviews.observe_feedback(arm, answer):
                anchored = spoken_reviews.ready(arm)
                if anchored is not None:
                    print("M now saves the ORIGINAL question frame "+str(anchored["meta"]["frame_id"])+
                        " for manual box review, not the current live frame (expires after 120s). No label accepted or training started.", flush=True)
            identifier = answer.get("question_id", "unavailable")
            with lock:
                duration = ask_durations.pop((arm, identifier), 0.)
            now = time.monotonic()
            presented_duration = max(0., now-owner_started.pop(identifier, now))
            recorder.record_event(arm, "user_answer", phase=options.phase, round_number=options.round_number,
                question_id=identifier, user_seconds=duration, timing_scope="actual_recognizer_ask_wall_time_including_playback_asr",
                presented_target_to_feedback_seconds=presented_duration, answer_status=answer.get("status"),
                feedback=_clean(answer), applied=answer.get("applied") is True)
            if answer.get("applied") is True:
                voice_result_notice = f"已收到 {arm} 答复并更新物品类别。"
            elif duration > 0.:
                voice_result_notice = f"{arm} 本次未得到可采纳的物品名称，样本未因这次回答更新。"

    try:
        if options.collect_pc_idle:
            if plan["simulation"]:
                raise ValueError("Synthetic live tests must not start the real PC idle sampler")
        from .runtime_resource_metrics import RuntimeResourceSampler
        resource_sampler = RuntimeResourceSampler()
        base_args = runtime_args(options, plan, "B")
        _write_new(directory/"run_configuration.json", {"plan_sha256":plan["plan_sha256"],
            "environment_id":options.environment, "data_role":plan["environments"][options.environment],
            "capture_group":options.capture_group, "phase":options.phase, "round_number":options.round_number,
            **({"development_prior_round_checkpoints":True,"model_provenance":model_provenance} if trial_checkpoints else {}),
            **({"model_provenance":model_provenance, "heldout_adaptation_disabled":True} if final else {}),
            "yolo_configuration":{"conf":options.conf,"iou":options.iou,"imgsz":options.imgsz,"device":options.device},
            "pose_model":str(base_args.pose_model), "common_pose_roi_source":"frozen_A_full_frame",
            "fresh_packet_limit_seconds":2., "exact_pixel_unchanged_pause_seconds":4.,
            "static_or_frozen_is_ambiguous":True, "round_seconds":options.round_seconds,"max_wall_seconds":options.max_wall_seconds,
            "visual_budget":{"authorized":recorder.cloud_allowed and not post,
                **effective_cloud_caps,"base_max_usd":plan["cloud_proposal"]["max_usd"],
                "amendment_supplied":options.cloud_budget_amendment is not None},
            "question_limit_distinct_dialogues_per_arm_per_hour":plan["questions_per_arm_per_hour"],
            "question_limit_survives_round_restarts":True,"voice_language":options.voice_language,
            "voice_backend":getattr(options, "voice_backend", "local"), "voice_audio_network_enabled":False,
            "voice_arm_selection":options.voice_arm,
            "anchored_question_feedback":anchored_questions,
            "shared_dialogue_minimum_start_interval_seconds":minimum_dialogue_interval,
            "question_evidence_seconds":options.question_evidence_seconds,
            "immediate_hand_question":getattr(options, "immediate_hand_question", False),
            "voice_require_hand_motion":options.voice_require_hand_motion,
            "automatic_feedback_only":automatic_feedback_only,
            "voice_processed_frame_offer_limit_seconds":4. if getattr(options, "immediate_hand_question", False) else 2.,
            "question_evidence_window_shared_by_B_and_C":True,
            "assisted_voice_check_enabled":options.assisted_voice_check,
            "assisted_voice_check_updates_recognition_or_training":False,
            "voice_coarse_hand_context":options.voice_coarse_hand_context,
            "voice_hand_cluster_geometry_version":HAND_CLUSTER_GEOMETRY if options.voice_coarse_hand_context else None,
            "action_profile":options.action_profile,
            "action_instructions":list(_action_instructions(options.action_profile)),
            "participant_start_gate":{"required":options.participant_start_confirmation,"initial_state":"NOT_STARTED",
                "accepted_keys":["ENTER","SPACE"]if options.participant_start_confirmation else [],
                "accepted_mouse_control":"START" if options.participant_start_confirmation else None,
                "ready_exit_controls":["CANCEL_CLICK","WINDOW_CLOSE"],
                "requires_ready_frame_displayed":options.participant_start_confirmation,
                "preconfirmation_voice_actions_and_recording_disabled":True,
                "simulation_ui_requires_explicit_acknowledgement":options.participant_start_confirmation,
                "unattended_engineering_no_participant_validation":not options.participant_start_confirmation},
            "training_at_explicit_boundaries_only":True,"collect_pc_idle_only":options.collect_pc_idle,
            "record_video_opt_in":options.record_video,"save_review_frames_opt_in":options.save_review_frames})
        # No video owner/subscriber exists before the explicit start. The
        # camera still supplies bounded RAM preview and model warmup frames.
        monitor = SourceMonitor(wait_for_participant_start=True)
        if reader is None:
            reader = _default_reader(base_args, monitor.submit)
        elif hasattr(reader, "set_publication_sink"):
            reader.set_publication_sink(monitor.submit)
        vision = (vision_factory or SharedStudyVision)(contexts, base_args, session_id)
        if recorder.cloud_allowed and not post:
            try:
                from .ai_pose_client import load_api_key
                os.environ["OPENAI_API_KEY"] = load_api_key()
                key_loaded = True
            except Exception as error:
                c_not_executed_reason = "visual credential unavailable: "+type(error).__name__
                recorder.record_event("C", "note", phase=options.phase, round_number=options.round_number,
                    note_type="cloud_not_started_credentials_unavailable", error_code=type(error).__name__, new_api_calls=0)
        for arm in ("B", "C"):
            if post or (arm == "C" and (not recorder.cloud_allowed or not key_loaded)):
                continue
            args = runtime_args(options, plan, arm, cloud_allowed=recorder.cloud_allowed,
                                effective_cloud_caps=effective_cloud_caps)
            args.local_voice_transcriber = local_transcriber
            runtimes[arm] = (runtime_factory or VerificationRuntime)(args, directory/arm)
            voice = getattr(runtimes[arm], "voice_feedback", None)
            if voice is not None:
                def started(question, owner=arm):
                    identifier = question.get("question_id")
                    with lock:
                        latest_source = shared["latest"]
                        if latest_source is not None:
                            spoken_reviews.anchor_actual_ask(owner, question, latest_source["frame"], latest_source["meta"])
                        is_new_dialogue = bool(identifier and (owner, identifier) not in asked_audio)
                        if is_new_dialogue:
                            asked_audio.add((owner, identifier))
                            question_history[owner].append(time.time())
                    if is_new_dialogue:
                        recorder.record_event(owner, "question_asked", source_identity=question.get("source_identity"),
                            phase=options.phase, round_number=options.round_number, question_id=identifier,
                            playback_attempt_started=True, participant_hearing_verified=False)
                def finished(question, duration, owner=arm):
                    identifier = question.get("question_id")
                    if identifier:
                        with lock: ask_durations[(owner, identifier)] = ask_durations.get((owner, identifier), 0.)+duration
                def audited(question, outcome, owner=arm):
                    if question.get("question_id"):
                        recorder.record_event(owner, "note", phase=options.phase, round_number=options.round_number,
                            source_identity=question.get("source_identity"), note_type="voice_turn_finished",
                            question_id=question["question_id"], **outcome)
                voice.worker.recognizer = AskAuditProxy(voice.worker.recognizer, voice.worker, started, finished,
                                                        on_outcome=audited)
            if arm == "C":
                reason = _guard_cloud_runtime(runtimes[arm], recorder, phase=options.phase, round_number=options.round_number)
                if reason: cloud_disabled[arm] = reason
        media = CameraTestMediaRecorder(directory/"media"/"comparison", record_video=options.record_video,
            snapshot_interval=0., fps=10., video_source="comparison")
        if not options.no_preview and ui is None:
            # Keep the bottom Chinese action instructions on a laptop screen.
            width, height = 1160, 760
            try:
                import ctypes
                screen = ctypes.windll.user32
                width = min(width, max(640, screen.GetSystemMetrics(0)-100))
                height = min(height, max(480, screen.GetSystemMetrics(1)-160))
            except (AttributeError, OSError):
                pass
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, width, height)
        began = time.monotonic(); ready_at = None

        def process():
            nonlocal ready_at
            last_reported_failures = 0;formal_started=False
            try:
                while not stop.is_set() and time.monotonic()-began < options.max_wall_seconds:
                    packet = reader.read(timeout=.05)
                    if packet is None:
                        continue
                    # An injected test reader without a subscriber reports here.
                    if not hasattr(reader, "set_publication_sink") and vision_factory is not None:
                        monitor.submit(packet)
                    frame = packet.get("frame")
                    reported_failures = packet.get("camera_failures_total", last_reported_failures)
                    if type(reported_failures) is int and reported_failures > last_reported_failures:
                        # The latest-slot reader may replace a short failed
                        # packet with a recovered frame before inference reads.
                        vision.reset("CAMERA_DISCONNECTED")
                        for runtime in runtimes.values(): runtime.reset("CAMERA_DISCONNECTED")
                        recorder.record_event("A", "note", phase=options.phase, round_number=options.round_number,
                            note_type="camera_cumulative_failure_observed", camera_failures_total=reported_failures,
                            missed_failure_packet_is_not_clean_continuity=True)
                        last_reported_failures = reported_failures
                    if frame is None:
                        vision.reset("CAMERA_DISCONNECTED")
                        for runtime in runtimes.values(): runtime.reset("CAMERA_DISCONNECTED")
                        if not participant_start.started.is_set():continue
                        recorder.record_event("A", "capture_unavailable", phase=options.phase, round_number=options.round_number,
                            camera_status="DISCONNECTED", failure_is_not_empty_detection=True)
                        _append(directory/"raw_observations.jsonl", {"session_id":session_id, "sample_id":uuid4().hex,
                            "frame_id":packet.get("source_frame_id"), "timestamp_utc":packet.get("timestamp_utc") or _stamp(),
                            "camera_status":"DISCONNECTED", "observation":{"full_frame":{
                                "A":{"inference_status":"NOT_RUN", "raw_detections":None}}},
                            "inference_ran":False, "failure_is_not_empty_detection":True})
                        continue
                    state = monitor.state(); elapsed = state["fresh_capture_seconds"] if ready_at is not None else 0.
                    if participant_start.started.is_set() and elapsed >= options.round_seconds:
                        voice_busy = any(voice is not None and _voice_worker_busy(voice)
                            for voice in (getattr(runtime, "voice_feedback", None) for runtime in runtimes.values()))
                        if voice_busy or assisted and assisted.busy:
                            with lock:
                                if shared.get("voice_finishing_started") is None:
                                    shared["voice_finishing_started"] = time.monotonic()
                            stop.wait(.02)
                            continue
                        with lock: shared["stop_reason"] = "TARGET_FRESH_DURATION_REACHED"
                        break
                    frame_id = packet.get("source_frame_id", packet.get("sequence"))
                    if type(frame_id) is not int or frame_id < 1:
                        raise ValueError("A positive actual camera frame sequence is required")
                    meta = {"session_id": session_id, "frame_id": frame_id,
                        "sample_id": uuid4().hex, "timestamp_utc": packet.get("timestamp_utc") or _stamp(),
                        "source_frame_sha256": _sha(frame), "received_monotonic": packet.get("received_monotonic", time.monotonic()),
                        "config": {**(packet.get("config") or {}),"camera_failures_total":last_reported_failures},
                        "frame_width": frame.shape[1], "frame_height": frame.shape[0], "camera_status": "CONNECTED"}
                    confirmation=participant_start.snapshot()["confirmation"]
                    # Equal clock ticks cannot prove reception after the key.
                    # Drop them conservatively as well as queued older pixels.
                    formal_frame=confirmation is not None and meta["received_monotonic"]>confirmation["confirmed_monotonic"]
                    if formal_frame and not formal_started:
                        # Reset RAM motion/reliability on the inference owner,
                        # so the formal interval does not inherit preview data.
                        vision.reset("PARTICIPANT_STARTED")
                        for runtime in runtimes.values():runtime.reset("PARTICIPANT_STARTED")
                        formal_started=True
                    observation = vision.infer(frame, meta)
                    if stop.is_set(): break
                    initializing = ready_at is None
                    if initializing:
                        ready_at = time.monotonic(); participant_start.mark_ready(); elapsed = 0.
                    outputs = {}; verifications = {}
                    for arm in ARMS:
                        full, hand = observation["full_frame"][arm], observation["hand_roi"][arm]
                        runtime = runtimes.get(arm)
                        verification = runtime.process(frame, meta, full, observation["common_pose"], observation["common_motion"], hand) if runtime and formal_frame else None
                        if verification is not None and arm in cloud_disabled:
                            verification.update(real_cloud_enabled=False, visual_verifier_enabled=False,
                                cloud_disabled_reason=cloud_disabled[arm])
                        if verification is not None: verifications[arm] = verification
                        unavailable = arm == "C" and not post and runtime is None
                        valid = full.get("inference_status") == "OK"
                        voice_enabled = runtime is not None and options.local_voice_feedback and options.voice_arm in ("both", arm)
                        predictions = [] if unavailable or not valid else (_effective_predictions(frame, full, hand, meta, verification)
                            if verification is not None else _local_predictions(frame, full, hand, meta))
                        outputs[arm] = {"source_identity": _source(meta), "model_sha256": contexts[arm]["current_model_sha256"],
                            "status": "UNAVAILABLE" if unavailable else "OK" if valid else "ERROR", "predictions": predictions,
                            "execution_status": "NOT_EXECUTED" if unavailable else "EXECUTED",
                            "status_reason": c_not_executed_reason if unavailable else ""if formal_frame else "PREVIEW ONLY: awaiting explicit start",
                            "is_mock": plan["simulation"], "cloud_vision_enabled": formal_frame and arm == "C" and runtime is not None and arm not in cloud_disabled,
                            "memory_enabled": runtime is not None and not final and formal_frame,
                            "voice_feedback_enabled": voice_enabled and formal_frame,
                            "preview_only_not_participant_evidence":not formal_frame,
                            "decision_latency_ms": max(0., (time.monotonic()-meta["received_monotonic"])*1000),
                            "initialization_sample": initializing,
                            "latency_scope": "shared_trial_source_receive_to_arm_decision_including_prior_combined_work_not_standalone",
                            "inference_ms": full.get("inference_ms"), "memory_root": plan["arms"][arm]["memory_root"],
                            "training_root": plan["arms"][arm]["training_root"]}
                        if "development_checkpoint" in contexts[arm]:
                            outputs[arm]["development_checkpoint"] = contexts[arm]["development_checkpoint"]
                        if verification is not None:
                            if voice_enabled:
                                outputs[arm]["question_diagnostic"]=_question_diagnostic(verification,observation["common_pose"],hand)
                            from .verification_comparison import budget_notice_line
                            warning, _ = budget_notice_line(verification)
                            if arm in cloud_disabled: warning = "AI BLOCKED: accounting unavailable | local continues"
                            if warning:
                                outputs[arm].update(status_reason=warning, budget_warning=True)
                        if runtime is not None and formal_frame:
                            for request in list(getattr(runtime.engine, "_futures", {}).values()):
                                identifier = request["request_id"]
                                if identifier not in seen_requests:
                                    seen_requests.add(identifier)
                                    recorder.record_event(arm, "api_request", source_identity=_source(request), phase=options.phase,
                                        round_number=options.round_number, request_id=identifier,
                                        reserved_usd=runtime.engine.config.max_request_cost_usd, admitted_to_worker=True)
                            for event in verification.get("events") or []:
                                if event.get("event_type") == "verification_result":
                                    recorder.record_event(arm, "api_result", source_identity=_source(event), phase=options.phase,
                                        round_number=options.round_number, request_id=event["request_id"],
                                        reserved_usd=runtime.engine.config.max_request_cost_usd,
                                        **{key: (event.get("result") or {}).get(key) for key in
                                           ("status", "estimated_cost_usd", "latency_ms", "usage", "network_request_attempted")})
                                elif str(event.get("event_type", "")).startswith("budget_"):
                                    notice = str(event.get("reason", event["event_type"]))
                                    if notice not in seen_budget_messages:
                                        seen_budget_messages.add(notice); print("AI BUDGET: "+notice, flush=True)
                    event_index = min(3, int(4*elapsed/options.round_seconds))
                    if formal_frame:
                        recorder.append_frame(meta, outputs, environment_id=options.environment, capture_group=options.capture_group,
                            event_id=f"action_{event_index+1}", elapsed_seconds=elapsed, phase=options.phase, round_number=options.round_number,
                            development_checkpoints=trial_checkpoints)
                        _append(directory/"raw_observations.jsonl", {**meta, "observation": observation, "verification": verifications,
                            "configuration": {"conf": options.conf, "iou": options.iou, "imgsz": options.imgsz, "device": options.device,
                                **({"model_provenance":model_provenance} if trial_checkpoints else {})}})
                    with lock:
                        shared.update(latest={"frame": frame, "meta": meta, "outputs": outputs, "observation": observation,
                            "verification": verifications, "elapsed": elapsed, "event_index": event_index,
                            "preview_only":not formal_frame}, frames=shared["frames"]+int(formal_frame))
                        if formal_frame:
                            shared["first_source_timestamp_utc"] = shared["first_source_timestamp_utc"] or meta["timestamp_utc"]
                            shared["last_source_timestamp_utc"] = meta["timestamp_utc"]
                            if shared["first_formal_source_received_monotonic"]is None:
                                shared["first_formal_source_received_monotonic"]=meta["received_monotonic"]
                            shared["last_formal_source_received_monotonic"]=meta["received_monotonic"]
                        if formal_frame and not initializing:
                            shared["processed_action_counts"][f"action_{event_index+1}"] += 1
                            if outputs["A"]["status"] == "OK": shared["successful_action_counts"][f"action_{event_index+1}"] += 1
            except Exception as error:
                with lock:
                    shared["error"] = type(error).__name__+": "+str(error)[:160]
                    shared["stop_reason"] = "ERROR"
            finally:
                with lock:
                    if shared["stop_reason"] is None:
                        shared["stop_reason"] = "MAX_WALL_TIME_REACHED" if time.monotonic()-began >= options.max_wall_seconds else "CAPTURE_LOOP_ENDED"
                stop.set()

        thread = threading.Thread(target=process, name="ABCSharedInference", daemon=True); thread.start()
        last_written = None; active_owner = None
        native_window = NativeTrialWindow(cv2, np) if not options.no_preview and ui is None else None
        participant_exit_source = None
        while not stop.is_set():
            if time.monotonic()-began >= options.max_wall_seconds:
                with lock: shared["stop_reason"] = "MAX_WALL_TIME_REACHED"
                stop.set(); break
            if participant_start.started.is_set():
                resources = resource_sampler.sample()
                if resources.get("sampled") is True:
                    _append(directory/"runtime_resources.jsonl", resources)
            with lock: latest = shared["latest"]
            if latest is None:
                if native_window is not None:
                    blank = np.zeros((240, 960, 3), np.uint8)
                    from .verification_comparison import _place_chinese_action_prompt
                    blank=_place_chinese_action_prompt(blank,"模型预热中，尚未开始。\n看到实时预览后点击「开始」，也可以按 Enter／空格。",240,cv2,np)
                    _, _, participant_exit_source = native_window.show(blank, started=False, ready=False)
                    if participant_exit_source:
                        with lock: shared["stop_reason"] = "USER_STOPPED"
                        stop.set()
                else: stop.wait(.02)
                continue
            frame, meta = latest["frame"], latest["meta"]; state = monitor.state()
            state["automatic_feedback_only"] = automatic_feedback_only
            state["heldout_evaluation"] = final
            state["cloud_authorized"] = recorder.cloud_allowed and not post
            state["participant_start"]=participant_start.snapshot()
            actions_finished = (participant_start.started.is_set() and
                                state["fresh_capture_seconds"] >= options.round_seconds)
            state["finishing_voice"] = actions_finished
            state["voice_result_notice"] = voice_result_notice
            if options.action_profile in ("local-question-object", "local-question-steady", "camera-training-views") and not state["participant_start"]["trial_started"]:
                state["ready_wrist_status"] = {
                    side: item.get("status")
                    for side, item in (latest["observation"]["hand_roi"]["A"].get("hand_status") or {}).items()
                }
            if options.assisted_voice_check:
                drain_assisted_voice()
                state["assisted_voice_prompt"] = assisted_prompt
                if assisted and assisted.busy:
                    state["assisted_voice_prompt"] = "语音检查正在进行。听完后只说一个词：camera、phone、bottle 或 speaker。"
                elif assisted_events and assisted_events[-1].get("event") == "answer_result":
                    label = assisted_events[-1].get("object_class")
                    state["assisted_voice_prompt"] = (f"语音已收到，识别单词为 {label}。请继续保持物品入镜。" if label else
                        "本次语音检查已结束。窗口继续采集云端与本地结果。")
            live_frame = (state["latest"] or {}).get("frame")
            annotated = {}; question_reference = None
            for arm, runtime in runtimes.items() if not latest["preview_only"] else ():
                voice = runtime.voice_feedback
                if voice is None: continue
                visual = {"sample_id": meta["sample_id"], "pose": latest["observation"]["common_pose"],
                    "hand_roi": latest["observation"]["hand_roi"][arm], "verification": latest["verification"][arm]}
                packet = {"original": frame, "outputs": {"single": latest["observation"]["full_frame"][arm]},
                    "meta": {**meta, "visual_observation": visual}}
                runtime.present_feedback(packet, cv2, current_packet=packet, current_frame_displayed=False)
                annotated[arm] = voice.annotate_live(frame, meta, cv2)
                if anchored_questions and question_reference is None:
                    reference_image = voice.question_reference_image(cv2)
                    if reference_image is not None:
                        question_reference = (arm, reference_image)
            view = _view(frame, latest["outputs"], meta, state, state["fresh_capture_seconds"], options.round_seconds, cv2, np,
                live_frame=live_frame, live_meta=state["latest"], annotated_frames=annotated,
                actions=_action_instructions(options.action_profile),
                pose=latest["observation"]["common_pose"] if options.action_profile!="standard" else None,
                question_reference=question_reference)
            key = -1; start_clicked = False
            if ui is not None:
                response=ui(view, {**latest,"participant_start":participant_start.snapshot(),
                    "capture_state": {k:v for k,v in state.items() if k != "latest"}})
                participant_start.mark_displayed(meta)
                if isinstance(response,dict) and response.get("start") is True:key=13
                if response is False:
                    participant_exit_source = "simulated_ui"
                    with lock: shared["stop_reason"] = "USER_STOPPED"
                    stop.set()
            elif native_window is not None:
                key, start_clicked, participant_exit_source = native_window.show(view,
                    started=participant_start.started.is_set(), ready=state["participant_start"]["model_ready"])
                if participant_exit_source:
                    with lock: shared["stop_reason"] = "USER_STOPPED"
                    stop.set()
                else:
                    participant_start.mark_displayed(meta)
            else: stop.wait(.02)
            acknowledged=not stop.is_set()and participant_start.acknowledge(key,synthetic=plan["simulation"],clicked=start_clicked)
            unattended=(not stop.is_set()and not options.participant_start_confirmation and
                participant_start.begin_unattended(meta,synthetic=plan["simulation"]))
            if acknowledged or unattended:
                monitor.begin_actions()
                if options.record_video:
                    capture=CaptureVideoRecorder(directory/"media",session_id,fps=10,queue_size=32)
                    with monitor.lock:monitor.recorder=capture
                if options.collect_pc_idle:
                    from data_fusion.pc_idle_sampler import PCIdleSampler
                    pc_sampler=PCIdleSampler(directory/"synchronised_pc_idle",enabled=True).start()
                confirmation=participant_start.snapshot()
                recorder.record_event("A","note",source_identity=_source(meta),phase=options.phase,
                    round_number=options.round_number,note_type="participant_start_confirmed"if acknowledged else
                        "unattended_engineering_started",participant_start=confirmation)
                _write_new(directory/"participant_start.json",confirmation)
                _print_start_message(acknowledged)
            if stop.is_set() or not participant_start.started.is_set() or latest["preview_only"]:
                stop.wait(.01);continue
            if key == ord("v") and not actions_finished and options.assisted_voice_check and not assisted_events and not assisted_leases:
                voice = getattr(runtimes.get("B"), "voice_feedback", None)
                age = time.monotonic() - meta["received_monotonic"]
                if voice and 0 <= age <= 2. and state["camera_status"] == "CONNECTED" and not state.get("actions_clock_paused_content"):
                    from .camera_assisted_voice_check import AssistedVoiceCheck
                    for runtime in runtimes.values():
                        if runtime.voice_feedback is None:
                            continue
                        worker = runtime.voice_feedback.worker
                        token = worker.acquire_audio_lease()
                        if token is None:
                            break
                        assisted_leases.append((worker, token))
                    all_leased = len(assisted_leases) == sum(r.voice_feedback is not None for r in runtimes.values())
                    if all_leased and assisted is None:
                        recognizer = voice.worker.recognizer
                        if isinstance(recognizer, AskAuditProxy):
                            recognizer = recognizer.recognizer
                        assisted = AssistedVoiceCheck(recognizer, voice_language=options.voice_language)
                    if not all_leased or not assisted.start(meta):
                        while assisted_leases:
                            worker, token = assisted_leases.pop()
                            worker.release_audio_lease(token)
                        assisted_prompt = "麦克风正忙或画面已更新。请在几秒后再按 V。"
                else:
                    assisted_prompt = "正在等待新鲜画面。请在画面更新后再按 V。"
            # A single microphone/speaker owner; branch answers remain private.
            if options.local_voice_feedback and not stop.is_set():
                now = time.monotonic(); wall_now = time.time()
                with lock:
                    history = {arm: tuple(stamps) for arm, stamps in question_history.items()}
                active_owner = None if assisted_leases else _select_voice_owner(runtimes, latest["verification"],
                    meta, state, history, plan["questions_per_arm_per_hour"],
                    active_owner=active_owner, now=now, wall_now=wall_now, minimum_interval=minimum_dialogue_interval)
                dialogue_paced = not _dialogue_interval_available(history, wall_now, minimum_dialogue_interval)
                for arm, runtime in runtimes.items():
                    verification = deepcopy(latest["verification"][arm]); voice = runtime.voice_feedback
                    if voice is None: continue
                    keep_context,allow_new=_voice_ui_policy(voice,verification,meta,state,is_owner=arm==active_owner,
                        now=now,budget_available=(not actions_finished and not dialogue_paced and
                            sum(stamp>wall_now-3600 for stamp in history[arm])<plan["questions_per_arm_per_hour"]))
                    if not keep_context:
                        verification["question_targets"] = []
                        verification["ai_scene_discovery"] = {**(verification.get("ai_scene_discovery") or {}), "question_targets": []}
                    visual = {"sample_id": meta["sample_id"], "pose": latest["observation"]["common_pose"],
                        "hand_roi": latest["observation"]["hand_roi"][arm], "verification": verification}
                    packet = {"original": frame, "outputs": {"single": latest["observation"]["full_frame"][arm]},
                              "meta": {**meta, "visual_observation": visual,"voice_new_offers_allowed":allow_new}}
                    try:
                        present_result = runtime.present_feedback(packet, cv2, current_packet=packet,
                            current_frame_displayed=not options.no_preview)
                    except Exception as error:
                        present_result = {"status": "unavailable", "error_code": type(error).__name__}
                    _record_voice_ui_admission(recorder, seen_voice_ui_admissions, arm=arm, meta=meta,
                        original_verification=latest["verification"][arm], remaining_verification=verification,
                        active_owner=active_owner, now=now, content_paused=state.get("actions_clock_paused_content"),
                        frame_displayed=not options.no_preview, present_result=present_result,
                        phase=options.phase, round_number=options.round_number,
                        source_age_limit_seconds=_voice_offer_age(voice), dialogue_paced=dialogue_paced)
                    overlay = voice.live_question_overlay()
                    if overlay and overlay["question_id"] not in seen_questions:
                        identifier = overlay["question_id"]; seen_questions.add(identifier)
                        owner_started[identifier] = now
                        recorder.record_event(arm, "note", source_identity=_source(meta), phase=options.phase, round_number=options.round_number,
                            note_type="voice_question_target_presented", question_id=identifier,
                            audio_playback_or_user_hearing_not_yet_confirmed=True)
                    drain_question_feedback(arm, runtime)
            if last_written != meta["sample_id"]:
                media.observe(frame, view, meta, timestamp_seconds=time.monotonic()); last_written = meta["sample_id"]
            # A predeclared middle-of-action policy, independent of predictions.
            index = latest["event_index"]
            fraction = (latest["elapsed"]*4/options.round_seconds)-index
            save = options.save_review_frames and index not in snapshot_events and fraction >= .45
            if (save or key == ord("s")) and meta["sample_id"] not in saved_source_ids:
                # Manual S is itself explicit consent for this one local pair.
                if save: snapshot_events.add(index) # A failed write must not retry at the UI frame rate.
                media.enabled = True; media._ensure_directory()
                # Scientific comparison stills contain only their exact source
                # frame, never the distinct live-preview thumbnail.
                still_view = _view(frame, latest["outputs"], meta, state, latest["elapsed"], options.round_seconds,
                    cv2, np, annotated_frames=annotated,
                    actions=_action_instructions(options.action_profile),
                    pose=latest["observation"]["common_pose"] if options.action_profile!="standard" else None)
                snapshot = media._snapshot(frame, still_view, _source(meta), len(media._snapshot_pairs)+1)
                if snapshot["status"] == "OK":
                    relative = str((media.directory/snapshot["original"]["path"]).relative_to(directory))
                    raw_sources["sources"].append({**_source(meta), "image_path": relative,
                        "image_sha256": snapshot["original"]["png_sha256"], "used_for_training": False, "label_assistance": False,
                        "selection": "manual_S" if key == ord("s") else "predeclared_mid_action_first_completed_frame",
                        "environment_id": options.environment, "capture_group": options.capture_group, "event_id": f"action_{index+1}"})
                    snapshot_events.add(index)
                    saved_source_ids.add(meta["sample_id"])
                    media._manifest()
            if key == ord("m"):
                owner = runtimes.get(options.manual_review_arm)
                service = getattr(owner, "continuous_learning", None)
                if automatic_feedback_only:
                    print("Manual labels are evaluation only for this study; S saves an evaluation snapshot.", flush=True)
                elif final or post or not options.allow_training_images or service is None:
                    print("Manual training review unavailable: development capture and image consent required.", flush=True)
                else:
                    spoken = spoken_reviews.ready(options.manual_review_arm)
                    review_frame = spoken["frame"] if spoken else frame
                    review_meta = spoken["meta"] if spoken else meta
                    review = service.collector.store.create_user_review(review_frame, review_meta, user_initiated=True,
                        environment_id=options.environment)
                    if spoken:
                        # Class-only provenance, never boxes or accepted labels.
                        # This local sidecar is written only after explicit M.
                        _write_new(local_path(review["review_directory"])/"spoken_class_hint.json", spoken["hint"])
                        spoken_reviews.clear()
                    _append(directory/"manual_training_review_requests.jsonl", review)
                    recorder.record_event(options.manual_review_arm, "note", source_identity=_source(review_meta),
                        phase=options.phase, round_number=options.round_number, note_type="user_initiated_box_review_saved",
                        label_assistance_source_sha256=[review_meta["source_frame_sha256"]], review_directory=review["review_directory"],
                        training_started=False, annotation_complete=False)
                    print("Manual box review saved (live video continues): "+review["gui_command"], flush=True)
        if assisted is not None:
            assisted.close()
            drain_assisted_voice()
        if thread is not None: thread.join(timeout=15.)
        if thread is not None and thread.is_alive():
            shutdown_safe = False
            raise RuntimeError("Inference still running; capture requires explicit shutdown recovery")
        for arm, runtime in runtimes.items():
            if getattr(runtime, "voice_feedback", None) is not None:
                drain_question_feedback(arm, runtime)
        with lock:
            error = shared["error"]; frame_count = shared["frames"]
            source_times = {key:shared[key] for key in ("first_source_timestamp_utc", "last_source_timestamp_utc",
                "first_formal_source_received_monotonic","last_formal_source_received_monotonic")}
            stop_reason = shared["stop_reason"]
            finishing_started = shared.get("voice_finishing_started")
            finishing_wait = 0. if finishing_started is None else max(0., time.monotonic()-finishing_started)
            action_counts = deepcopy(shared["processed_action_counts"])
            successful_action_counts = deepcopy(shared["successful_action_counts"])
        reader_closed = reader.close()
        reader = None
        capture_state = capture.close(timeout=6.) if capture is not None else {"enabled": False}
        capture = None
        pc_state = pc_sampler.close() if pc_sampler is not None else {"enabled": False}
        pc_sampler = None
        if native_window is not None and not participant_exit_source and shared["latest"] is not None:
            from .verification_comparison import _place_chinese_action_prompt
            notice = _place_chinese_action_prompt(np.zeros((180,960,3),np.uint8),
                "本轮采集已结束，不需要继续动作。\n正在保存文件并收尾已启动的请求；迟到答案不会改写过去的实时记录。",180,cv2,np)
            cv2.imshow(WINDOW,notice);cv2.waitKey(1)
        # Retain late paid outcomes as events; never rewrite a live decision.
        for arm, runtime in runtimes.items():
            events = runtime.close() or []; close_events[arm] = _clean(events)
            for event in events:
                if event.get("event_type") == "verification_result" and arm == "C":
                    recorder.record_event(arm, "api_result", source_identity=_source(event), phase=options.phase,
                        round_number=options.round_number, request_id=event["request_id"], late_after_capture=True,
                        reserved_usd=runtime.engine.config.max_request_cost_usd,
                        **{key:(event.get("result") or {}).get(key) for key in
                           ("status", "estimated_cost_usd", "latency_ms", "usage", "network_request_attempted")})
        media_state = media.close(); media = None
        _write_new(directory/"saved_sources.json", raw_sources)
        fresh_goal_met = participant_start.started.is_set() and monitor.state()["fresh_capture_seconds"] >= options.round_seconds
        summary = {"status": "ERROR" if error else "NOT_STARTED" if not participant_start.started.is_set() else
                "CAPTURE_COMPLETED" if fresh_goal_met else "PARTIAL_CAPTURE",
            "error": error, "stop_reason":stop_reason, "participant_exit_source":participant_exit_source,
            "fresh_capture_duration_goal_met":fresh_goal_met, "directory": str(directory),
            "voice_finishing_wait_seconds": finishing_wait,
            "participant_start":participant_start.snapshot(),"participant_start_confirmed":participant_start.snapshot()["confirmed"],
            "unattended_engineering_no_participant_validation":not options.participant_start_confirmation,
            "action_time_clock":"host_receive_monotonic_after_explicit_trial_start",
            "formal_media_before_participant_start":False,
            "frames": frame_count, "camera_health": {k:v for k,v in monitor.state().items() if k != "latest"},
            **({"development_prior_round_checkpoints":True,"model_provenance":model_provenance} if trial_checkpoints else {}),
            "camera_health_scope":"whole_preview_and_formal_capture; action_counts_and_resources_are_post_start_only",
            "capture_video": capture_state, "sampled_comparison_media": media_state, "saved_sources": str(directory/"saved_sources.json"),
            "source_connections": 1, "c_executed":frame_count>0 and ("C" in runtimes or post), "training_started": False,
            "visual_key_loaded": key_loaded,
            "assisted_voice_check_events": assisted_events,
            "learning_at_boundaries_only": True, "participant_actions_verified": False, "accuracy": None,
            "runtime_close_events": close_events,
            "pc_idle_collection": pc_state, "resource_samples": str(directory/"runtime_resources.jsonl"),
            "camera_reader_joined": reader_closed is not False,
            "model_processed_action_counts": action_counts, "successful_baseline_action_counts":successful_action_counts,
            "actions_without_successful_baseline_observation":[key for key,count in successful_action_counts.items() if not count],
            "comparison_video_top_panels_same_source_with_separate_labelled_live_thumbnail":True,
            "comparison_still_images_use_exact_source_only":True,
            **source_times, "all_source_timestamps_are_host_receive_times_not_hardware_clock_synchronisation": True,
            "independent_human_review_pending": True, "wall_seconds": time.monotonic()-began}
        _write_new(directory/"capture_summary.json", summary)
        return summary
    finally:
        stop.set()
        spoken_reviews.close()
        if assisted is not None:
            assisted.close()
        if thread is not None and thread.is_alive(): thread.join(timeout=6.)
        if thread is not None and thread.is_alive(): shutdown_safe = False
        if shutdown_safe:
            for runtime in runtimes.values(): runtime.close()
            if vision is not None: vision.close()
        else:
            # Native detector execution cannot be safely destroyed concurrently.
            # Speech/microphone can still be stopped independently.
            for runtime in runtimes.values():
                voice = getattr(runtime, "voice_feedback", None)
                if voice is not None: voice.close()
            _write_new(directory/"shutdown_incomplete.json", {"created_at_utc":_stamp(), "status":"INFERENCE_OWNER_STILL_RUNNING",
                "speech_cancelled":True, "model_not_closed_concurrently":True, "requires_explicit_recovery":True})
        if reader is not None: reader.close()
        if pc_sampler is not None: pc_sampler.close()
        if capture is not None: capture.close(timeout=6.)
        if media is not None: media.close()
        if not options.no_preview and ui is None:
            try: cv2.destroyWindow(WINDOW)
            except cv2.error: pass
        if owned_recorder: recorder.close()
