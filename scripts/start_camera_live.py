"""Normal adaptive Camera entry; cloud/media remain explicit opt-ins."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def configured_args(backend="off", *, camera_url=None, max_seconds=0., record_video=False, profile="live",model="yolo26m.pt",verification_threshold=.90,verification_track_gap=3.):
    from data_collection.Camera.verification_profiles import profile_arguments
    result = ["--mode", "single", "--model", model, "--ai-verification", backend,
        "--output-dir", str(ROOT/"data/Camera/cameraActivityDataCollection"),
        "--max-seconds", str(max_seconds), "--close-preview-on-finish",
        "--verification-threshold", str(verification_threshold)]
    if camera_url:
        result += ["--camera-url", camera_url]
    if backend != "off":
        result += ([] if backend=="local" else profile_arguments(profile)) + ["--verification-comparison", "--verification-source-view", "live",
            "--verification-dir", str(ROOT/("data/Camera/cameraActivityDataCollection/verification/user_only" if backend=="local"
                else "data/Camera/cameraActivityDataCollection/verification")),
            "--verification-max-concurrent", "1", "--verification-max-pending", "2",
            # YOLO + Heavy + Hand ROI measured at about 1 Hz on this PC. The
            # generic 0.8s gap would reset a valid track before its next sample.
            # Appearance, generation and class-conflict guards still apply.
            "--verification-track-gap", str(verification_track_gap),
            "--verification-operational-policy", "local_then_ai",
            "--verification-hourly-calls", "4", "--verification-daily-calls", "12",
            "--verification-hourly-usd", "2", "--verification-daily-usd", "2"]
        if backend!="local":result += ["--ai-scene-discovery"]
    if backend == "openai":
        result += ["--allow-cloud-vision"]
    if record_video:
        result += ["--record-test-video", "--record-source-video", "--source-video-mode", "capture"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ai-verification", choices=("off", "local", "mock", "openai"), default="off")
    parser.add_argument("--allow-cloud-vision", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--local-voice-feedback",action="store_true",
                        help="Opt in to local speech/microphone and source-bound user class confirmation")
    parser.add_argument("--voice-language",choices=("zh-CN","en-US"),default="en-US")
    parser.add_argument("--voice-backend",choices=("local","openai","whisper"),default="local")
    parser.add_argument("--voice-whisper-model", help="Existing local Faster Whisper model directory")
    parser.add_argument("--voice-require-hand-motion", action=argparse.BooleanOptionalAction, default=True,
                        help="Require matched hand and object movement before asking automatically")
    parser.add_argument("--voice-profile",choices=("system","c-bright","cosyvoice-english","cosyvoice-native"),default=None)
    parser.add_argument("--allow-cloud-audio",action="store_true")
    parser.add_argument("--voice-daily-usd",type=float,default=.01)
    parser.add_argument("--voice-energy-threshold",type=float,default=.012)
    parser.add_argument("--voice-local-fallback",action=argparse.BooleanOptionalAction,default=True,
                        help="Allow an opted-in live voice question after its short AI wait; never enables voice by itself")
    parser.add_argument("--voice-ai-wait-seconds",type=float,default=5.)
    parser.add_argument("--ai-auto-training-confidence",type=float,default=.9)
    parser.add_argument("--verification-threshold",type=float,default=.90,
                        help="Local YOLO low-confidence review threshold; separate from AI automatic training confidence")
    parser.add_argument("--verification-track-gap",type=float,default=3.)
    parser.add_argument("--allow-training-images",action="store_true",
                        help="Explicitly allow local object training crops; does not enable cloud or training")
    parser.add_argument("--execute-adaptive-training",action="store_true",
                        help="Explicit local background training; all normal consent and validation gates still apply")
    parser.add_argument("--learning-baseline-manifest")
    parser.add_argument("--learning-parent-candidate")
    parser.add_argument("--learning-seed-selections")
    parser.add_argument("--learning-min-samples",type=int,default=3)
    parser.add_argument("--learning-batch-seconds",type=float,default=60.)
    parser.add_argument("--learning-epochs",type=int,default=3)
    parser.add_argument("--model",default="yolo26m.pt",help="Current local parent weights; immutable baseline remains separate")
    parser.add_argument("--enhanced-memory-dir", default=None,
                        help="Explicit stable enhanced memory root; local baseline memory stays separate")
    parser.add_argument("--recognition-memory",action=argparse.BooleanOptionalAction,default=None,
                        help="Explicit engine memory policy; omitted preserves the existing default")
    parser.add_argument("--profile", choices=("live", "live-compact", "live-terra", "live-luna", "live-fast", "live-scene", "sol61-max"), default="live")
    parser.add_argument("--camera-url")
    parser.add_argument("--max-seconds", type=float, default=0.)
    from scripts.camera_candidate_options import add_candidate_options,handle_candidate_options
    add_candidate_options(parser)
    options = parser.parse_args(argv)
    if (options.ai_verification == "openai") != options.allow_cloud_vision:
        parser.error("Cloud mode requires both --ai-verification openai and --allow-cloud-vision")
    os.chdir(ROOT)
    from data_collection.Camera import live_yolo
    args = live_yolo.get_args(configured_args(options.ai_verification, camera_url=options.camera_url,
        max_seconds=options.max_seconds, record_video=options.record_video, profile=options.profile,model=options.model,
        verification_threshold=options.verification_threshold,verification_track_gap=options.verification_track_gap)+
        ["--voice-language",options.voice_language,"--voice-backend",options.voice_backend,
         "--voice-daily-usd",str(options.voice_daily_usd),"--voice-energy-threshold",str(options.voice_energy_threshold),
         "--voice-ai-wait-seconds",str(options.voice_ai_wait_seconds),
         "--voice-local-fallback" if options.voice_local_fallback else "--no-voice-local-fallback",
         "--ai-auto-training-confidence",str(options.ai_auto_training_confidence),
         "--learning-min-samples",str(options.learning_min_samples),
         "--learning-batch-seconds",str(options.learning_batch_seconds),"--learning-epochs",str(options.learning_epochs)]+
        (["--allow-training-images"] if options.allow_training_images else [])+
        (["--execute-adaptive-training"] if options.execute_adaptive_training else [])+
        (["--learning-baseline-manifest",options.learning_baseline_manifest] if options.learning_baseline_manifest else [])+
        (["--learning-parent-candidate",options.learning_parent_candidate] if options.learning_parent_candidate else [])+
        (["--learning-seed-selections",options.learning_seed_selections] if options.learning_seed_selections else [])+
        (["--enhanced-memory-dir",options.enhanced_memory_dir] if options.enhanced_memory_dir else [])+
        (["--recognition-memory" if options.recognition_memory else "--no-recognition-memory"]
         if options.recognition_memory is not None else [])+
        (["--voice-profile",options.voice_profile] if options.voice_profile else [])+
        (["--voice-whisper-model",options.voice_whisper_model] if options.voice_whisper_model else [])+
        (["--voice-require-hand-motion"] if options.local_voice_feedback and options.voice_require_hand_motion else [])+
        (["--allow-cloud-audio"] if options.allow_cloud_audio else [])+
        (["--local-voice-feedback"] if options.local_voice_feedback else []))
    try:
        candidate=handle_candidate_options(options,args)
    except (ValueError,OSError) as error:
        parser.error(str(error))
    if candidate['export'] is not None:
        print(json.dumps(candidate['export']))
        return
    if options.prepare_only:
        print(json.dumps({"prepared_only": True, "backend": args.ai_verification,
            "policy": "local_only" if args.ai_verification=="local" else "adaptive",
            "model": None if args.ai_verification=="local" else args.ai_model,
            "reasoning":None if args.ai_verification=="local" else args.ai_reasoning_effort,
            "max_output_tokens": args.ai_max_output_tokens, "timeout_seconds": args.ai_timeout_seconds,
            "source_view": getattr(args, "verification_source_view", "live"),
            "profile": options.profile, "response_style": args.ai_response_style, "camera_opened": False, "api_calls": 0,
            "operational_policy": args.verification_operational_policy,
            "ai_scene_discovery":args.ai_scene_discovery,"context_view_policy":args.ai_context_view_policy,
            "local_voice_feedback":args.local_voice_feedback,
            "voice_language":args.voice_language,
            "voice_backend":args.voice_backend,"cloud_audio_enabled":args.allow_cloud_audio,
            "voice_require_hand_motion":args.voice_require_hand_motion,
            "voice_profile":args.voice_profile or "configured",
            "voice_daily_usd":args.voice_daily_usd,
            "voice_energy_threshold":args.voice_energy_threshold,
            "local_question_fallback_enabled":bool(args.local_voice_feedback and args.voice_local_fallback),
            "voice_ai_wait_seconds":args.voice_ai_wait_seconds,
            "local_model":args.model,"verification_threshold":args.verification_threshold,
            "verification_track_gap":args.verification_track_gap,
            "ai_auto_training_confidence":args.ai_auto_training_confidence,
            "allow_training_images":args.allow_training_images,"execute_adaptive_training":args.execute_adaptive_training,
            "learning_baseline_manifest":args.learning_baseline_manifest,"learning_parent_candidate":args.learning_parent_candidate,
            "learning_seed_selections":args.learning_seed_selections,"learning_min_samples":args.learning_min_samples,
            "learning_batch_seconds":args.learning_batch_seconds,"learning_epochs":args.learning_epochs,
            "training_started":False,"models_loaded":False,"key_loaded":False,
            "learning_source_policy":"user_only" if args.ai_verification=="local" else "ai_and_user",
            "visual_api_enabled":args.ai_verification=="openai",
            "enhanced_memory_dir":args.ai_discovery_memory_dir,
            "media_opt_in": options.record_video,
            "candidate_freeze_sha256":(candidate['binding'] or {}).get('candidate_freeze_sha256')}))
        return
    if options.ai_verification == "openai":
        from data_collection.Camera.ai_pose_client import load_api_key
        os.environ["OPENAI_API_KEY"] = load_api_key()
    print("Live camera + local User feedback; visual API disabled." if options.ai_verification=="local" else
        "Live camera + adaptive verification. Pending AI does not stop capture; L reviews matched source frames.")
    print("Backend: "+options.ai_verification+". Media recording: "+str(options.record_video))
    if options.ai_verification == "openai":
        print("Cloud bounds: 4 calls/hour, 12/day; estimated USD 2/hour, USD 2/day. No automatic model or budget escalation.")
    live_yolo.run(args)


if __name__ == "__main__":
    main()
