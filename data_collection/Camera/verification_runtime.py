"""Small opt-in bridge from the existing camera loop to independent evidence."""
from __future__ import annotations

from copy import deepcopy
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path


def project_categories(value, version):
    """Add fixed application labels without rewriting raw recognition evidence."""
    if version is None:
        return deepcopy(value)
    if __package__:
        from .camera_object_taxonomy import canonical_class, label_zh
    else:
        from camera_object_taxonomy import canonical_class, label_zh
    if isinstance(value, list):
        return [project_categories(item, version) for item in value]
    if not isinstance(value, dict):
        return deepcopy(value)
    output = {key: project_categories(item, version) for key, item in value.items()}
    if "object_class" in value or "candidate_class" in value:
        output["taxonomy_version"] = version
        for key in ("object_class", "candidate_class"):
            raw = value.get(key)
            if raw is None or isinstance(raw, str):
                output["canonical_" + key] = canonical_class(raw, version=version)
                output[key + "_zh"] = label_zh(raw, version=version)
    return output


def _taxonomy_version(args):
    if getattr(args, "camera_taxonomy", "legacy") == "legacy":
        return None
    if __package__:
        from .camera_object_taxonomy import TAXONOMY_VERSION
    else:
        from camera_object_taxonomy import TAXONOMY_VERSION
    return TAXONOMY_VERSION


def add_verification_arguments(parser):
    parser.add_argument("--ai-verification", choices=("off", "local", "mock", "openai"), default="off",
                        help="local enables real User-only feedback with no visual API; mock is simulation")
    parser.add_argument("--allow-cloud-vision", action="store_true",
                        help="Explicit consent to transmit selected complete unannotated camera frames to OpenAI")
    parser.add_argument("--ai-model", default="gpt-6.1-sol")
    parser.add_argument("--ai-response-style", choices=("standard", "concise", "compact"), default="compact",
                        help="Concise keeps the full object schema and uncertainty with shorter instructions/reasons")
    parser.add_argument("--camera-taxonomy", choices=("fixed_v1", "legacy"), default="fixed_v1",
                        help="Fixed application categories: displays/computers/TV merge; mobile devices, keyboards and mice stay separate")
    parser.add_argument("--ai-reasoning-effort", choices=("none", "low", "medium", "high", "xhigh", "max"), default="medium",
                        help="AI vision reasoning effort; medium by default for live object review")
    parser.add_argument("--ai-max-output-tokens", type=int, default=8192,
                        help="Bound includes visible output and reasoning tokens; changes required cost reservation")
    parser.add_argument("--ai-timeout-seconds", type=float, default=60.,
                        help="Bounded asynchronous API timeout; no automatic retries")
    parser.add_argument("--ai-input-usd-per-million", type=float, default=None)
    parser.add_argument("--ai-output-usd-per-million", type=float, default=None)
    parser.add_argument("--ai-context-crops", action="store_true",
                        help="Opt in to at most two same-frame detail views alongside the complete AI image; costs may increase")
    parser.add_argument("--ai-max-context-crops", type=int, default=2)
    parser.add_argument("--ai-context-view-policy", choices=("targeted", "target_and_scene"), default="targeted",
                        help="Optional full-image + target + rotating scene detail views; never changes resolution")
    parser.add_argument("--ai-context-crop-padding", type=float, default=.35,
                        help="Context margin around a detail target; never changes the camera resolution")
    parser.add_argument("--verification-threshold", type=float, default=.90,
                        help="YOLO confidence below which sustained local evidence is eligible for AI review; budgets and cache guards still apply")
    parser.add_argument("--verification-evidence-window", type=float, default=.7)
    parser.add_argument("--verification-best-frame-window", type=float, default=.3)
    parser.add_argument("--verification-track-gap", type=float, default=3.,
                        help="Maximum local tracking gap; 3s accommodates slow paired-model samples, with appearance and identity checks")
    parser.add_argument("--verification-operational-policy", choices=("conservative", "local_then_ai"),
                        default="conservative", help="local_then_ai adopts current local evidence until a valid AI/user result is available")
    import argparse
    parser.add_argument("--ai-scene-discovery", action=argparse.BooleanOptionalAction, default=False,
                        help="Allow validated AI-only object tracks without adding detections to raw YOLO")
    parser.add_argument("--ai-discovery-history-frames", type=int, default=128)
    parser.add_argument("--ai-discovery-history-mib", type=int, default=32)
    parser.add_argument("--ai-discovery-max-gap", type=float, default=3.)
    parser.add_argument("--ai-discovery-memory", action=argparse.BooleanOptionalAction, default=True,
                        help="Metadata-only PSEUDO_LABEL imports; never feeds the frozen local baseline or saves training pixels")
    parser.add_argument("--ai-discovery-memory-dir", "--enhanced-memory-dir", dest="ai_discovery_memory_dir", default=None,
                        help="Explicit persistent enhanced-branch memory root; never shared with the frozen baseline")
    parser.add_argument("--local-voice-feedback", action="store_true",
                        help="Opt in to conversational feedback about a validated current object in the continuing live preview")
    parser.add_argument("--voice-local-fallback", action=argparse.BooleanOptionalAction, default=True,
                        help="With voice opt-in, allow a distinct local question after a bounded cloud wait; interaction/display checks remain required")
    parser.add_argument("--voice-ai-wait-seconds",type=float,default=5.,
                        help="Wait before considering a current uncertain local object question, bounded 0..30 seconds")
    parser.add_argument("--voice-coarse-hand-context",action=argparse.BooleanOptionalAction,default=True,
                        help="Allow repeated existing Pose hand-point projections with reliable wrist/elbow; question context only, never holding truth")
    parser.add_argument("--immediate-hand-question", action="store_true",
                        help="Allow one uncertain raw detection at the current hand to start a question")
    parser.add_argument("--voice-require-hand-motion", action="store_true",
                        help="Require matched hand and object movement before asking automatically")
    parser.add_argument("--anchored-question-feedback", action="store_true",
                        help="Keep the exact displayed question reference during the answer")
    parser.add_argument("--voice-language", choices=("zh-CN","en-US"), default="en-US",
                        help="Select matching local speech/recognition language; this is not automatic language detection")
    parser.add_argument("--voice-backend",choices=("local","openai","whisper"),default="local")
    parser.add_argument("--voice-whisper-model",help="Existing local multilingual Faster Whisper model directory")
    parser.add_argument("--voice-profile",choices=("system","c-bright","cosyvoice-english","cosyvoice-native"),default=None,
                        help="Speaking voice; default follows the selected English warm/Chinese C Bright profile")
    parser.add_argument("--allow-cloud-audio",action="store_true",
                        help="Explicitly allow bounded answer audio uploads; independent of cloud image consent")
    parser.add_argument("--voice-daily-usd",type=float,default=.01)
    parser.add_argument("--voice-hourly-calls",type=int,default=10)
    parser.add_argument("--voice-daily-calls",type=int,default=20)
    parser.add_argument("--voice-energy-threshold",type=float,default=.012,
                        help="Opt-in cloud-answer microphone activity floor [.0005,.05]; calibrated override only, not proof of speech")
    parser.add_argument("--ai-auto-training-confidence",type=float,default=.9,
                        help="Object-level AI confidence for automatic pseudo-label collection; geometry/quality gates still apply")
    parser.add_argument("--allow-training-images",action="store_true",
                        help="Allow local tight object crops for separate pseudo/user-class training queues")
    parser.add_argument("--execute-adaptive-training",action="store_true",
                        help="Explicit local background batch training; requires frozen baseline and human replay selections")
    parser.add_argument("--learning-baseline-manifest")
    parser.add_argument("--learning-parent-candidate")
    parser.add_argument("--learning-seed-selections")
    parser.add_argument("--learning-min-samples",type=int,default=3)
    parser.add_argument("--learning-batch-seconds",type=float,default=60.)
    parser.add_argument("--learning-epochs",type=int,default=3)
    parser.add_argument("--verification-max-concurrent", type=int, default=1)
    parser.add_argument("--verification-max-pending", type=int, default=4)
    parser.add_argument("--verification-hourly-calls", type=int, default=12)
    parser.add_argument("--verification-daily-calls", type=int, default=60)
    parser.add_argument("--verification-hourly-usd", type=float, default=.5)
    parser.add_argument("--verification-daily-usd", type=float, default=2.)
    parser.add_argument("--verification-max-request-usd", type=float, default=.25)
    parser.add_argument("--verification-user", default="local")
    parser.add_argument("--verification-scene", default=None,
                        help="Optional environment ID for cross-session memory suggestions; new tracks still require revalidation")
    parser.add_argument("--verification-dir", default=None)
    import argparse
    parser.add_argument("--phone-missing-check", action=argparse.BooleanOptionalAction, default=True,
                        help="Prioritise event-based whole-scene and reliable hand-region phone checks when local evidence is insufficient")
    parser.add_argument("--hand-key-items-check", action=argparse.BooleanOptionalAction, default=True,
                        help="Review a reliable hand region without sufficiently confident key-item detections")
    parser.add_argument("--hand-key-object", action="append", default=None,
                        help="Repeat to configure key classes; default phone/computer, any missing class requests review")
    parser.add_argument("--recognition-memory", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recognition-retention-days", type=float, default=30.)


def validate_verification_arguments(args, parser):
    import math
    import re
    # Verified Standard prices (2026-12-09). Custom models still require their
    # own explicit prices instead of silently inheriting the selected default.
    default_rates={"gpt-6.1-sol":(2.,10.),"gpt-6.2-astra":(8.,40.)}
    if args.ai_model in default_rates:
        input_rate,output_rate=default_rates[args.ai_model]
        if args.ai_input_usd_per_million is None:args.ai_input_usd_per_million=input_rate
        if args.ai_output_usd_per_million is None:args.ai_output_usd_per_million=output_rate
    if not math.isfinite(args.ai_auto_training_confidence) or not .5<=args.ai_auto_training_confidence<=1:
        parser.error("ai-auto-training-confidence must be finite in [.5,1]")
    if not math.isfinite(args.voice_ai_wait_seconds) or not 0<=args.voice_ai_wait_seconds<=30:
        parser.error("voice-ai-wait-seconds must be finite in [0,30]")
    if (args.execute_adaptive_training and (not args.allow_training_images or not args.learning_baseline_manifest or
            not args.learning_seed_selections or args.recording_mode=="ephemeral")):
        parser.error("Adaptive training requires local image consent, frozen baseline, reviewed replay selections and persistence")
    if args.execute_adaptive_training and not (args.ai_verification=="local" or
            args.ai_verification=="openai" and args.allow_cloud_vision):
        parser.error("Real adaptive training cannot consume simulated verifier labels")
    if args.ai_verification=="local" and (args.allow_cloud_vision or args.ai_scene_discovery or args.ai_context_crops):
        parser.error("Local/User-only mode cannot enable cloud vision, AI discovery or API context crops")
    if args.execute_adaptive_training and getattr(args,"candidate_runtime_manifest",None):
        parser.error("A signed controlled candidate comparison cannot silently adopt background model changes")
    if args.learning_min_samples<1 or not math.isfinite(args.learning_batch_seconds) or args.learning_batch_seconds<10 or args.learning_epochs<1:
        parser.error("Invalid bounded learning batch parameters")
    if args.ai_verification != "off" and (args.mode != "single" or not args.visual_features):
        parser.error("AI verification is an optional Single visual-pipeline feature; Benchmark remains unchanged")
    if args.allow_cloud_vision and args.ai_verification != "openai":
        parser.error("allow-cloud-vision requires the explicit openai provider")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.verification_user):
        parser.error("verification-user must be a safe local identifier")
    if args.verification_scene is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", args.verification_scene):
        parser.error("verification-scene must be a safe environment identifier")
    numeric = ("verification_threshold", "verification_evidence_window", "verification_best_frame_window",
               "verification_track_gap", "verification_hourly_usd", "verification_daily_usd",
               "verification_max_request_usd", "recognition_retention_days")
    for field in numeric:
        if not math.isfinite(getattr(args, field)) or getattr(args, field) < 0:
            parser.error(field.replace("_", "-") + " must be finite and nonnegative")
    if not 0 < args.verification_threshold <= 1 or args.verification_track_gap <= 0:
        parser.error("Invalid verification confidence/track window")
    if not 128 <= args.ai_max_output_tokens <= 32768:
        parser.error("ai-max-output-tokens must be between 128 and 32768")
    if not math.isfinite(args.ai_timeout_seconds) or not 0 < args.ai_timeout_seconds <= 600:
        parser.error("ai-timeout-seconds must be finite in (0,600]")
    if not 1 <= args.ai_max_context_crops <= 2:
        parser.error("ai-max-context-crops must be between 1 and 2")
    if not math.isfinite(args.ai_context_crop_padding) or not 0 <= args.ai_context_crop_padding <= 1:
        parser.error("ai-context-crop-padding must be finite in [0,1]")
    if args.ai_context_crops and args.ai_verification == "off":
        parser.error("ai-context-crops requires the explicit mock or openai verifier")
    if args.ai_context_view_policy == "target_and_scene" and (not args.ai_context_crops or args.ai_max_context_crops < 2):
        parser.error("target_and_scene requires explicit context crops and room for both target and scene views")
    if args.ai_scene_discovery and (args.ai_verification == "off" or args.verification_operational_policy != "local_then_ai"):
        parser.error("AI scene discovery requires a verifier and local_then_ai operational policy")
    if args.local_voice_feedback and ((args.ai_verification!="local" and not args.ai_scene_discovery) or not args.ai_discovery_memory or
            args.recording_mode == "ephemeral" or args.no_preview or not args.verification_comparison):
        parser.error("Local voice feedback requires a preview, verification comparison, scene discovery and persistent candidate memory")
    if (args.voice_backend=="openai") != args.allow_cloud_audio or (args.allow_cloud_audio and not args.local_voice_feedback):
        parser.error("Cloud speech requires --local-voice-feedback --voice-backend openai --allow-cloud-audio")
    if args.voice_backend == "whisper" and not args.local_voice_feedback:
        parser.error("Local Whisper requires --local-voice-feedback")
    if not math.isfinite(args.voice_daily_usd) or not 0<args.voice_daily_usd<=.01 or not 0<=args.voice_hourly_calls<=10 or not 0<=args.voice_daily_calls<=20:
        parser.error("Invalid bounded voice transcription budget")
    if not math.isfinite(args.voice_energy_threshold) or not .0005<=args.voice_energy_threshold<=.05:
        parser.error("voice-energy-threshold must be finite in [.0005,.05]")
    if not 16 <= args.ai_discovery_history_frames <= 512 or not 4 <= args.ai_discovery_history_mib <= 128:
        parser.error("AI discovery history is bounded to 16..512 frames and 4..128 MiB")
    if not math.isfinite(args.ai_discovery_max_gap) or not 0 < args.ai_discovery_max_gap <= 10:
        parser.error("AI discovery max gap must be finite in (0,10]")
    if args.verification_best_frame_window > 1.2:
        parser.error("verification-best-frame-window must not exceed the bounded 1.2 second selection limit")
    if args.recognition_retention_days <= 0:
        parser.error("recognition-retention-days must be positive")
    if args.hand_key_object is not None:
        if len(args.hand_key_object) > 32 or any(not name.strip() or len(name) > 100 or any(ord(c) < 32 for c in name) for name in args.hand_key_object):
            parser.error("hand-key-object requires at most 32 bounded, nonempty class names")
    for field in ("verification_max_concurrent", "verification_max_pending", "verification_hourly_calls", "verification_daily_calls"):
        if getattr(args, field) < (1 if field == "verification_max_concurrent" else 0):
            parser.error(field.replace("_", "-") + " has an invalid bound")
    if args.ai_verification == "openai":
        if args.recording_mode == "ephemeral":
            parser.error("Cloud verification requires a persistent budget ledger; ephemeral supports off/mock only")
        try:
            provider = _provider(args)
            if args.verification_max_request_usd < provider.required_reservation_usd:
                raise ValueError("max-request-usd must cover the configured conservative token reservation")
        except (ValueError, PermissionError) as error:
            parser.error(str(error))


def _provider(args):
    if args.ai_verification=="local":
        return None
    if __package__:
        from .verification_provider import MockVisionProvider, OpenAIVisionProvider
    else:
        from verification_provider import MockVisionProvider, OpenAIVisionProvider
    if args.ai_verification == "mock":
        return MockVisionProvider(taxonomy_version=_taxonomy_version(args))
    return OpenAIVisionProvider(allow_cloud=args.allow_cloud_vision, model=args.ai_model,
        input_usd_per_million=args.ai_input_usd_per_million,
        output_usd_per_million=args.ai_output_usd_per_million,
        reasoning_effort=getattr(args, "ai_reasoning_effort", None),
        max_output_tokens=getattr(args, "ai_max_output_tokens", 2048),
        timeout=getattr(args, "ai_timeout_seconds", 20.),
        context_crops=getattr(args, "ai_context_crops", False),
        max_context_crops=getattr(args, "ai_max_context_crops", 2),
        context_crop_padding=getattr(args, "ai_context_crop_padding", .35),
        context_view_policy=getattr(args,"ai_context_view_policy","targeted"),
        response_style=getattr(args, "ai_response_style", "standard"),
        taxonomy_version=_taxonomy_version(args))


FIELDS = ["schema_version", "session_id", "frame_id", "sample_id", "timestamp_utc",
          "event_type", "status", "evidence_json"]


class VerificationEvidenceLogger:
    def __init__(self, directory, recording_mode="development"):
        self.directory, self.recording_mode = Path(directory), recording_mode
        self.candidate_binding = None

    def write(self, value, meta, event_type="observation"):
        if self.recording_mode == "ephemeral":
            return
        if __package__:
            from .yolo_benchmark_logging import append_tables
            from .ai_pose_paths import local_path
        else:
            from yolo_benchmark_logging import append_tables
            from ai_pose_paths import local_path
        stamp = value.get("timestamp_utc") or meta.get("timestamp_utc")
        parsed = datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("Verification timestamps must include a timezone")
        parsed = parsed.astimezone(timezone.utc)
        payload = deepcopy(value)
        if self.recording_mode == "minimal":
            payload = {key: value.get(key) for key in ("status", "stats", "request_id", "track_id", "generation")}
        if self.candidate_binding is not None:
            payload.update(self.candidate_binding)
        # An ndarray, raw image bytes, NaN or accidental unserialisable payload
        # fails closed before any partial CSV row is written.
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if "data:image/" in encoded:
            raise ValueError("Image payloads cannot be persisted in verification evidence")
        row = {"schema_version": "camera_verification_v1", "session_id": value.get("session_id", meta.get("session_id")),
            "frame_id": value.get("frame_id", meta.get("frame_id")),
            "sample_id": value.get("sample_id", meta.get("sample_id")),
            "timestamp_utc": parsed.isoformat(), "event_type": event_type,
            "status": value.get("status", "UNKNOWN"), "evidence_json": encoded}
        directory = local_path(self.directory)
        append_tables(directory, [(directory / f"camera_verification_v1_{parsed.date().isoformat()}.csv", FIELDS, [row])])


class VerificationRuntime:
    def __init__(self, args, output_dir, *, engine=None, provider=None):
        local_user=args.ai_verification=="local"
        if local_user and provider is not None:
            raise ValueError("Local/User-only mode cannot accept a visual AI provider")
        if local_user and engine is not None:
            from_config=getattr(engine,"config",None)
            if (getattr(from_config,"policy",None)!="local_only" or getattr(engine,"provider",None)is not None):
                raise ValueError("Local/User-only mode requires the no-provider local-only engine")
        self.candidate_binding = None
        if getattr(args, "verification_candidate_freeze", None):
            if __package__:
                from .candidate_runtime_binding import verify_runtime_binding
            else:
                from candidate_runtime_binding import verify_runtime_binding
            self.candidate_binding = verify_runtime_binding(args)
            if provider is not None:
                raise ValueError("Signed capture does not accept an injected provider")
            if engine is not None:
                if __package__:
                    from .verification_trial_live import ControlledVerificationRuntime, ControlledVerificationEngine
                else:
                    from verification_trial_live import ControlledVerificationRuntime, ControlledVerificationEngine
                if type(self) is not ControlledVerificationRuntime or type(engine) is not ControlledVerificationEngine:
                    raise ValueError("Signed capture does not accept a custom engine")
        self.args, self.last_meta = args, {}
        if __package__:
            from .verification_budget_notice import BudgetNoticeTracker
        else:
            import sys
            project_path=str(Path(__file__).resolve().parents[2])
            if project_path not in sys.path:sys.path.insert(0,project_path)
            from data_collection.Camera.verification_budget_notice import BudgetNoticeTracker
        self._budget_notice_tracker=BudgetNoticeTracker(args)
        self._closed = False
        self._user_feedback_events = deque(maxlen=64)
        self.logger = VerificationEvidenceLogger(Path(output_dir) / "verification", args.recording_mode)
        self.logger.candidate_binding = self.candidate_binding
        self.memory = None
        self.discovery = None
        self.discovery_memory_store = None
        self.discovery_memory = None
        self.voice_feedback = None
        self.continuous_learning = None
        self.verified_feedback = None
        self.interaction_gate = None
        self.local_question_fallback = None
        self.local_question_memory = None
        root = Path(args.verification_dir) if args.verification_dir else Path(output_dir) / "verification"
        self.logger.directory = root
        if getattr(args,"allow_training_images",False) and args.recording_mode!="ephemeral":
            if getattr(args,"execute_adaptive_training",False) and self.candidate_binding is not None:
                raise ValueError("A controlled bound candidate cannot adopt background training")
            if __package__:
                from .camera_continuous_learning import ContinuousLearningService
            else:
                # Keep the existing `py data_collection/Camera/live_yolo.py`
                # entry working while the new learning modules use package imports.
                import sys
                project_path=str(Path(__file__).resolve().parents[2])
                if project_path not in sys.path:sys.path.insert(0,project_path)
                from data_collection.Camera.camera_continuous_learning import ContinuousLearningService
            self.continuous_learning=ContinuousLearningService(
                getattr(args,"learning_collection_root",None) or root/"adaptive_learning",args)
        if getattr(args,"ai_scene_discovery",False) or local_user:
            if not local_user:
                if __package__:
                    from .ai_scene_discovery import AiSceneDiscoveryRegistry
                else:
                    from ai_scene_discovery import AiSceneDiscoveryRegistry
                self.discovery = AiSceneDiscoveryRegistry(
                    max_frames=args.ai_discovery_history_frames,
                    max_bytes=args.ai_discovery_history_mib*1024*1024,
                    max_gap_seconds=args.ai_discovery_max_gap,
                    taxonomy_version=_taxonomy_version(args),
                    track_question_candidates=getattr(args,"local_voice_feedback",False),
                    local_correction_threshold=args.verification_threshold,
                    question_min_uncertainty=1-getattr(args,"ai_auto_training_confidence",.9))
            if getattr(args,"ai_discovery_memory",True) and args.recording_mode != "ephemeral":
                if __package__:
                    from .recognition_memory import RecognitionMemory
                    from .ai_discovery_memory import AiDiscoveryMemoryAdapter
                else:
                    from recognition_memory import RecognitionMemory
                    from ai_discovery_memory import AiDiscoveryMemoryAdapter
                memory_root = (Path(args.ai_discovery_memory_dir) if getattr(args,"ai_discovery_memory_dir",None)
                               else root / ("local_user_memory" if local_user else "ai_discovery_memory"))
                # A write-only candidate sink. It is deliberately separate from
                # engine.memory: new AI labels cannot leak into the local arm
                # of a controlled comparison or silently become verified advice.
                self.discovery_memory_store = RecognitionMemory(memory_root,user_id=args.verification_user,
                    enabled=True,retention_days=args.recognition_retention_days,write_timeout_seconds=.05)
                if not local_user:
                    self.discovery_memory = AiDiscoveryMemoryAdapter(self.discovery_memory_store,enabled=True,
                        logging_mode=args.recording_mode,
                        include_locally_represented_uncertain=getattr(args,"local_voice_feedback",False),
                        question_min_uncertainty=1-getattr(args,"ai_auto_training_confidence",.9))
                if getattr(args,"local_voice_feedback",False):
                    immediate_hand_question = getattr(args, "immediate_hand_question", False)
                    if __package__:
                        from .recognition_voice_preview import LocalVoicePreviewFeedback
                    else:
                        from recognition_voice_preview import LocalVoicePreviewFeedback
                    self.voice_feedback = LocalVoicePreviewFeedback(self.discovery_memory_store,enabled=True,
                        voice_language=getattr(args,"voice_language","en-US"),
                        voice_backend=getattr(args,"voice_backend","local"),
                        local_transcriber=getattr(args,"local_voice_transcriber",None),
                        voice_whisper_model=getattr(args,"voice_whisper_model",None),
                        voice_profile=getattr(args,"voice_profile",None),
                        voice_energy_threshold=getattr(args,"voice_energy_threshold",.012),
                        min_ai_uncertainty=1-getattr(args,"ai_auto_training_confidence",.9),
                        new_offer_max_age_seconds=4. if immediate_hand_question else 2.,
                        live_max_age_seconds=5. if immediate_hand_question else 3.,
                        anchored_question_feedback=getattr(args,"anchored_question_feedback",False),
                        allow_cloud_audio=getattr(args,"allow_cloud_audio",False),
                        voice_daily_usd=args.voice_daily_usd,voice_hourly_calls=args.voice_hourly_calls,
                        voice_daily_calls=args.voice_daily_calls)
                    if __package__:from .voice_interaction_gate import InteractionQuestionGate
                    else:from voice_interaction_gate import InteractionQuestionGate
                    require_hand_motion = getattr(args, "voice_require_hand_motion", False)
                    self.interaction_gate=InteractionQuestionGate(min_ai_uncertainty=1-getattr(args,"ai_auto_training_confidence",.9),
                        use_coarse_hand_points=getattr(args,"voice_coarse_hand_context",True),
                        allow_immediate_hand_question=immediate_hand_question,
                        max_history_seconds=5. if require_hand_motion else 3.,
                        require_hand_motion=require_hand_motion)
                    if getattr(args,"voice_local_fallback",True):
                        if __package__:
                            from .local_question_fallback import LocalQuestionFallback
                            from .local_question_memory import LocalQuestionMemoryAdapter
                        else:
                            import sys
                            project_path=str(Path(__file__).resolve().parents[2])
                            if project_path not in sys.path:sys.path.insert(0,project_path)
                            from data_collection.Camera.local_question_fallback import LocalQuestionFallback
                            from data_collection.Camera.local_question_memory import LocalQuestionMemoryAdapter
                        self.local_question_fallback=LocalQuestionFallback(wait_seconds=getattr(args,"voice_ai_wait_seconds",5.),
                            low_confidence=args.verification_threshold,max_gap_seconds=min(5.,args.verification_track_gap))
                        self.local_question_memory=LocalQuestionMemoryAdapter(self.discovery_memory_store,enabled=True,
                            logging_mode=args.recording_mode)
                    if __package__:
                        from .verified_feedback_bridge import VerifiedFeedbackBridge
                    else:
                        from verified_feedback_bridge import VerifiedFeedbackBridge
                    self.verified_feedback = VerifiedFeedbackBridge(self.discovery_memory_store, enabled=True)
        if engine is not None:
            self.engine = engine
            return
        if __package__:
            from .verification_engine import AdaptiveVerificationEngine, VerificationConfig
            from .recognition_memory import RecognitionMemory
        else:
            from verification_engine import AdaptiveVerificationEngine, VerificationConfig
            from recognition_memory import RecognitionMemory
        ephemeral = args.recording_mode == "ephemeral"
        self.memory = RecognitionMemory(root / "recognition_memory", user_id=args.verification_user,
            enabled=args.recognition_memory and not ephemeral, retention_days=args.recognition_retention_days,
            write_timeout_seconds=.02)
        key_options = ({"hand_key_items": tuple(dict.fromkeys(name.strip().casefold() for name in args.hand_key_object))}
                       if args.hand_key_object is not None else {})
        config = VerificationConfig(enabled=True, policy="local_only" if local_user else "adaptive",
            image_scope="full_frame", low_confidence=args.verification_threshold,
            operational_policy=getattr(args,"verification_operational_policy","conservative"),
            taxonomy_version=_taxonomy_version(args),
            phone_absence_check=args.phone_missing_check,
            hand_key_items_check=args.hand_key_items_check,
            evidence_window_seconds=args.verification_evidence_window,
            best_frame_window_seconds=args.verification_best_frame_window,
            max_track_gap_seconds=args.verification_track_gap,
            max_concurrent=args.verification_max_concurrent, max_pending=args.verification_max_pending,
            hourly_call_limit=args.verification_hourly_calls, daily_call_limit=args.verification_daily_calls,
            hourly_cost_limit_usd=args.verification_hourly_usd, daily_cost_limit_usd=args.verification_daily_usd,
            max_request_cost_usd=args.verification_max_request_usd,
            input_cost_per_million=args.ai_input_usd_per_million or 0.,
            output_cost_per_million=args.ai_output_usd_per_million or 0.,
            budget_path=None if ephemeral or local_user else str(root / f"budget_{args.ai_verification}.sqlite3"), **key_options)
        self.engine = AdaptiveVerificationEngine(config, provider or _provider(args), memory=self.memory)

    def process(self, frame, meta, yolo, pose, motion, hand_roi):
        import math
        self.last_meta = deepcopy(meta)
        engine_meta = meta if self.args.verification_scene is None else {**meta, "scene_id": self.args.verification_scene}
        try:
            result = self.engine.process(frame, engine_meta, yolo, pose, motion, hand_roi)
        except Exception as error:
            # No exception bodies: vendor responses can contain private inputs.
            result = {"status": "ERROR", "objects": [], "events": [],
                      "reason": "verification_failed_" + type(error).__name__}
        reservation=getattr(getattr(self.engine,"provider",None),"required_reservation_usd",None)
        if type(reservation) not in (int,float) or not math.isfinite(reservation) or reservation<0:reservation=None
        result = {**result, "backend": self.args.ai_verification,
                  "real_cloud_enabled": self.args.ai_verification == "openai",
                  "operational_policy": getattr(self.args,"verification_operational_policy","conservative"),
                  "api_configuration": {"model": self.args.ai_model,
                      "reasoning_effort": getattr(self.args, "ai_reasoning_effort", None),
                      "required_reservation_usd":reservation,
                      "max_request_usd":self.args.verification_max_request_usd,
                      "response_style": getattr(self.args, "ai_response_style", "standard"),
                      "context_view_policy": getattr(self.args,"ai_context_view_policy","targeted"),
                      "timeout_seconds": self.args.ai_timeout_seconds,
                      "max_output_tokens": self.args.ai_max_output_tokens},
                  "taxonomy_version": _taxonomy_version(self.args)}
        if self.args.ai_verification=="local":
            result.update(is_mock=False,learning_source_policy="user_only",visual_verifier_enabled=False)
            result["api_configuration"]={"model":None,"reasoning_effort":None,"required_reservation_usd":0.,
                "max_request_usd":0.,"enabled":False,"reason":"local_user_only_no_visual_api"}
        for field in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256"):
            result.setdefault(field,meta.get(field))
        result = project_categories(result, _taxonomy_version(self.args))
        if self.candidate_binding is not None:
            result.update(self.candidate_binding)
        if meta.get("screen_roi") is not None:
            result["screen_roi"] = deepcopy(meta["screen_roi"])
        learning_detections=[{**item,"model_name":item.get("model_name") or yolo.get("model_name")}
            for item in yolo.get("raw_detections") or [] if yolo.get("inference_status")=="OK"]
        if self.discovery is not None or self.args.ai_verification=="local":
            try:
                detector_objects = deepcopy(result.get("objects") or [])
                detections = list(yolo.get("raw_detections") or []) if yolo.get("inference_status")=="OK" else []
                if (isinstance(hand_roi,dict) and all(hand_roi.get(k)==meta.get(k) for k in ("session_id","frame_id")) and
                        hand_roi.get("source_frame_sha256")==meta.get("source_frame_sha256")):
                    for region in hand_roi.get("rois") or []:
                        if region.get("inference_status")=="OK":
                            detections.extend(region.get("mapped_detections") or [])
                learning_detections=[{**item,"model_name":item.get("model_name") or yolo.get("model_name")}
                    for item in detections]
                discovery_meta={**engine_meta,"camera_motion_status":(motion or {}).get("camera_motion_status")}
                discovered=(self.discovery.observe(frame,discovery_meta,result,local_detections=detections)
                    if self.discovery is not None else {"status":"DISABLED","reason":"local_user_only_no_visual_api",
                        "objects":[],"question_targets":[],"source_proposals":[],"events":[]})
                discovered=project_categories(discovered,_taxonomy_version(self.args))
                if self.discovery_memory is not None:
                    discovered["recognition_memory"] = self.discovery_memory.observe(discovered)
                result["ai_scene_discovery"]=discovered
                if __package__:
                    from .ai_discovery_attachment import merge_discovery_objects
                else:
                    from ai_discovery_attachment import merge_discovery_objects
                result["objects"]=merge_discovery_objects(result.get("objects") or [],discovered,meta)
                question_targets=list(discovered.get("question_targets") or [])
                if self.local_question_fallback is not None:
                    try:
                        proximity = None
                        if getattr(self.interaction_gate, "allow_immediate_hand_question", False):
                            proximity = self.interaction_gate.current_hand_proximity(discovery_meta, pose, hand_roi)
                        fallback=self.local_question_fallback.observe(discovery_meta,result,pose,hand_roi,learning_detections,
                            immediate_hand_proximity=proximity)
                        self.local_question_memory.observe({"source_proposals":fallback.get("source_proposals") or []})
                        result["local_question_fallback"]=fallback
                        # Prefer an already grounded AI question for the same
                        # box, avoiding a second conversation about it.
                        if __package__:from .verification_engine import box_iou
                        else:from verification_engine import box_iou
                        proposed = fallback.get("question_targets") or []
                        question_targets = [target for target in question_targets if not any(
                            other.get("immediate_hand_question") is True and box_iou(target["bbox_xyxy"], other["bbox_xyxy"])>=.65
                            for other in proposed)]
                        local_targets=[target for target in proposed
                            if not any(box_iou(target["bbox_xyxy"],other["bbox_xyxy"])>=.65 for other in question_targets)]
                        question_targets=[*local_targets,*question_targets][:16]
                    except Exception as error:
                        # A voice fallback cannot discard valid independent AI
                        # evidence or interrupt local inference.
                        result["local_question_fallback"]={"status":"ERROR","error_code":type(error).__name__}
                result["question_targets"]=question_targets
                verified_events = []
                if self.verified_feedback is not None:
                    feedback = self.verified_feedback.observe(result["objects"], question_targets,
                        discovery_meta, detections, detector_objects=detector_objects)
                    result["objects"] = feedback["objects"]
                    result["verified_feedback"] = {key:value for key,value in feedback.items() if key not in ("objects","events")}
                    verified_events = feedback.get("events") or []
                if self.interaction_gate is not None:
                    result["question_interaction"]=self.interaction_gate.observe(discovery_meta,pose,hand_roi,
                        question_targets)
                result["events"]=[*(result.get("events") or []),*(discovered.get("events") or []),*verified_events]
            except Exception as error:
                result["ai_scene_discovery"]={"status":"ERROR","objects":[],"events":[],
                    "error_code":"discovery_failed_"+type(error).__name__}
        if getattr(self.args,"verification_operational_policy","conservative") == "local_then_ai":
            # Persist what the running system actually chose on THIS frame,
            # including local adoption while AI is pending/unavailable. The
            # same pure selector drives the live overlay and later evaluation.
            # Never retroactively copy a late source-frame answer into here.
            try:
                if __package__:
                    from .verification_comparison import current_effective_predictions
                else:
                    from verification_comparison import current_effective_predictions
                current_meta = {**meta, "visual_observation":{"verification":result,"hand_roi":hand_roi}}
                result["current_predictions"] = current_effective_predictions(frame,yolo,current_meta)
                if self.candidate_binding is not None:
                    result["current_predictions"].update(self.candidate_binding)
            except Exception as error:
                result["operational_output_error"] = type(error).__name__
        self._apply_budget_notice(result)
        try:
            if self.continuous_learning is not None:
                self.continuous_learning.observe(frame,meta,result,learning_detections)
                result["learning_events"]=self.continuous_learning.drain_events()
            self.logger.write(result, meta)
            for event in result.get("events", []):
                event_type=event.get("event_type", "verification_result")
                self.logger.write(event, meta, event_type if str(event_type).startswith(("ai_scene_","ai_discovery_","budget_")) else "verification_result")
        except Exception as error:
            result = {**result, "logging_error": type(error).__name__}
        return result

    def _apply_budget_notice(self,result):
        """Visible metadata and one console notice per budget state change."""
        if getattr(self.args,"ai_verification",None)=="local":
            result["budget_notice"]={"state":"not_applicable","status":"disabled","notify":False,
                "reason":"local_user_only_no_visual_api","visual_api_calls":0}
            return
        tracker=getattr(self,"_budget_notice_tracker",None)
        if tracker is None:return
        notice=tracker.update(result)
        result["budget_notice"]=notice
        if not notice.get("notify"):return
        result.setdefault("events",[]).append({"event_type":"budget_notification",
            "status":notice["state"],"reason":notice["reason"],"notice":deepcopy(notice)})
        try:
            print("[AI budget] "+notice["message_zh"],flush=True)
        except (UnicodeError,OSError):
            try:print("[AI budget] "+notice["message_en"],flush=True)
            except (UnicodeError,OSError):pass

    def reset(self, reason):
        self.engine.reset(reason)
        if self.discovery is not None:
            self.discovery.reset(reason)
        if self.interaction_gate is not None:self.interaction_gate.reset()
        if self.verified_feedback is not None:self.verified_feedback.reset()
        if self.local_question_fallback is not None:self.local_question_fallback.reset(reason)

    def present_feedback(self, packet, cv2, current_packet=None,*,current_frame_displayed=False):
        """Main/UI thread hook; no database reads or speech waits here."""
        if self.voice_feedback is None:
            return
        try:
            stats=self.discovery_memory.stats() if self.discovery_memory is not None else {}
            local_stats=self.local_question_memory.stats() if self.local_question_memory is not None else {}
            refs=[*(local_stats.get("recent_record_refs") or []),*(stats.get("recent_record_refs") or [])][:16]
            identifiers=[item["record_id"] for item in refs]
            current_meta=(current_packet or {}).get("meta") or {}
            visual=current_meta.get("visual_observation") or {}
            current_meta={**current_meta,"sample_id":current_meta.get("sample_id") or visual.get("sample_id")}
            verification=visual.get("verification") or {}
            source_output=((packet.get("outputs") or {}).get("single") or {})
            current_output=(((current_packet or {}).get("outputs") or {}).get("single") or {})
            self.voice_feedback.present(packet.get("original"),packet.get("meta") or {},
                identifiers,cv2,record_refs=refs,
                question_targets=verification.get("question_targets",(verification.get("ai_scene_discovery") or {}).get("question_targets",[])),
                interaction_assessment=verification.get("question_interaction") or {},current_meta=current_meta,
                current_image=(current_packet or {}).get("original"),current_frame_displayed=current_frame_displayed,
                source_detections=source_output.get("raw_detections") if source_output.get("inference_status")=="OK" else None,
                current_detections=current_output.get("raw_detections") if current_output.get("inference_status")=="OK" else None)
            if self.continuous_learning is not None and getattr(self.voice_feedback,"anchored_question_feedback",False):
                self.continuous_learning.collector.pin_question_reference(self.voice_feedback.question_reference_receipt())
            active=(self.voice_feedback.worker.active_question()
                if self.local_question_fallback is not None else None)
            if active and active.get("question_id") in self.voice_feedback._asked_questions:
                context=active.get("interaction_context") or {}
                if context.get("source_kind")=="local_detection":
                    self.local_question_fallback.mark_asked(context.get("target_id"),context.get("target_generation"))
            for feedback in self.voice_feedback.poll():
                if feedback.get("applied") is True and self.local_question_fallback is not None:
                    receipt=feedback.get("current_target_presentation") or {}
                    self.local_question_fallback.mark_confirmed(receipt.get("target_id"),receipt.get("target_generation"))
                if self.continuous_learning is not None:self.continuous_learning.record_feedback(feedback)
                if (self.verified_feedback is not None and feedback.get("applied") is True and
                        feedback.get("answer_scope") != "presented_source_only"):
                    self.verified_feedback.submit(feedback.get("record_id"))
                self.logger.write({**feedback,"status":feedback.get("status","unknown"),
                    "event_type":"user_class_feedback"},self.last_meta,"user_class_feedback")
                # A development learning coordinator may consume this event.
                # Class confirmation still certifies neither boxes nor a whole
                # training image. Keep the existing voice/memory contract intact.
                self._user_feedback_events.append(deepcopy(feedback))
            return {"status":"updated","voice_pipeline":self.voice_feedback.diagnostics()}
        except Exception as error:
            # Preview failure cannot turn a fallible label into a confirmation.
            return {"status":"unavailable","error_code":type(error).__name__}

    def drain_user_feedback(self):
        """Drain bounded metadata only; does not read SQLite or open audio."""
        events = list(self._user_feedback_events)
        self._user_feedback_events.clear()
        return events

    def take_validated_learning_candidate(self):
        return self.continuous_learning.take_validated_candidate() if self.continuous_learning is not None else None

    def confirm_learning_candidate(self,manifest_path):
        confirm=getattr(self.continuous_learning,"mark_candidate_adopted",None)
        return confirm(manifest_path) if callable(confirm) else False

    def reject_learning_candidate(self,reason):
        reject=getattr(self.continuous_learning,"reject_candidate",None)
        if callable(reject):reject(reason)

    def close(self):
        if self._closed:
            return []
        self._closed = True
        events = []
        try:
            # Stop our training child before waiting for in-flight cloud/audio
            # workers. Camera cancellation must not leave a training job alive
            # for the duration of a potentially slow API shutdown.
            if self.continuous_learning is not None:self.continuous_learning.close()
            if self.voice_feedback is not None:
                self.voice_feedback.close()
            events = self.engine.close() or []
            if any(event.get("event_type")=="budget_blocked" for event in events if isinstance(event,dict)):
                final={"backend":getattr(self.args,"ai_verification","off"),"events":events}
                self._apply_budget_notice(final)
                events=final["events"]
            for event in events:
                self.logger.write(project_categories(event, _taxonomy_version(self.args)), self.last_meta,
                    event.get("event_type") if str(event.get("event_type","")).startswith("budget_") else "verification_result")
            if self.discovery is not None and events:
                final=self.discovery.record_completed(events)
                if self.discovery_memory is not None:
                    final["recognition_memory"]=self.discovery_memory.observe(final)
                if self.last_meta.get("timestamp_utc"):
                    self.logger.write(project_categories(final,_taxonomy_version(self.args)),self.last_meta,"ai_discovery_final_source")
        finally:
            if self.continuous_learning is not None:self.continuous_learning.close()
            if self.verified_feedback is not None:
                self.verified_feedback.close()
            if self.discovery is not None:
                self.discovery.close()
            if self.discovery_memory is not None:
                status = self.discovery_memory.close(timeout=2,flush=True)
                if self.last_meta.get("timestamp_utc") and (status.get("admitted") or status.get("rejected_metadata")):
                    event = {"event_type":"ai_discovery_memory_status","status":"CLOSED",
                             "stats":status,"timestamp_utc":self.last_meta["timestamp_utc"]}
                    events.append(event)
                    self.logger.write(event,self.last_meta,"ai_discovery_memory_status")
            if self.local_question_memory is not None:
                status=self.local_question_memory.close(timeout=2,flush=True)
                if self.last_meta.get("timestamp_utc") and status.get("admitted"):
                    self.logger.write({"event_type":"local_question_memory_status","stats":status},self.last_meta,"local_question_memory_status")
            if self.discovery_memory_store is not None and hasattr(self.discovery_memory_store,"close"):
                self.discovery_memory_store.close()
            if self.memory is not None and hasattr(self.memory, "close"):
                self.memory.close()
        return events
