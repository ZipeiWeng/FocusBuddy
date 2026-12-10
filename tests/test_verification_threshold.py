"""Review-threshold entry-point wiring only; no models, devices, audio or API."""
from contextlib import redirect_stderr
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera import camera_closed_loop_benchmark as trial
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.live_yolo import get_args
from scripts.start_camera_live import configured_args


class VerificationThresholdEntryTests(unittest.TestCase):
    def test_closed_loop_sol_61_medium_reservation_fits_unchanged_experiment_total(self):
        from data_collection.Camera.verification_provider import OpenAIVisionProvider
        options=trial.get_args(["--baseline-manifest","not-opened.json",
            "--input-usd-per-million","2","--output-usd-per-million","10"])
        self.assertEqual((options.ai_model,options.reasoning),("gpt-6.1-sol","medium"))
        self.assertEqual((options.max_request_usd,options.vision_usd),(.25,3.))
        context={"round_number":1,"enhanced_model_path":"not-opened.pt",
            "verification_root":"not-opened-verification","memory_root":"not-opened-memory"}
        args=trial._runtime_args(options,context)
        provider=OpenAIVisionProvider(allow_cloud=True,model=args.ai_model,reasoning_effort=args.ai_reasoning_effort,
            max_output_tokens=args.ai_max_output_tokens,timeout=args.ai_timeout_seconds,response_style=args.ai_response_style,
            context_crops=args.ai_context_crops,max_context_crops=args.ai_max_context_crops,
            input_usd_per_million=args.ai_input_usd_per_million,output_usd_per_million=args.ai_output_usd_per_million)
        self.assertAlmostEqual(provider.required_reservation_usd,.212992)
        self.assertEqual((args.ai_max_output_tokens,args.ai_timeout_seconds,args.ai_response_style),(8192,60.,"compact"))
        self.assertLessEqual(provider.required_reservation_usd,args.verification_max_request_usd)
        self.assertLessEqual(args.verification_max_request_usd,args.verification_daily_usd)
        self.assertFalse(args.allow_cloud_vision)
        self.assertEqual(trial.get_args(["--baseline-manifest","unused.json","--max-request-usd","3"]).max_request_usd,3.)
        with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
            trial.get_args(["--baseline-manifest","unused.json","--max-request-usd","3.01"])

    def test_closed_loop_explicit_profiles_and_legacy_max_keep_requested_bounds(self):
        base=["--baseline-manifest","not-opened.json"]
        for flags,model,effort,tokens,timeout,reserve in (
                (["--profile","live-terra"],"gpt-6.1-terra","medium",8192,60.,.13),
                (["--profile","live-luna"],"gpt-6-luna","none",8192,60.,.02),
                (["--profile","sol61-max"],"gpt-6.1-sol","max",32768,180.,.5),
                (["--ai-model","gpt-6.1-sol","--reasoning","max"],"gpt-6.1-sol","max",32768,180.,.5),
                (["--profile","offline-max"],"gpt-6.2-sol","max",32768,600.,.5)):
            with self.subTest(flags=flags):
                options=trial.get_args(base+flags)
                self.assertEqual((options.ai_model,options.reasoning,options.ai_max_output_tokens,
                    options.ai_timeout_seconds,options.max_request_usd),(model,effort,tokens,timeout,reserve))
                self.assertEqual(options.vision_usd,3.)
        override=trial.get_args(base+["--profile","live-terra","--ai-model","custom-vision","--reasoning","high",
            "--ai-max-output-tokens","12000","--ai-timeout-seconds","90","--ai-response-style","concise","--max-request-usd",".4"])
        self.assertEqual((override.ai_model,override.reasoning,override.ai_max_output_tokens,
            override.ai_timeout_seconds,override.ai_response_style,override.max_request_usd),
            ("custom-vision","high",12000,90.,"concise",.4))
        no_reasoning=trial.get_args(base+["--profile","live-luna","--reasoning","none"])
        self.assertEqual(no_reasoning.reasoning,"none")

    def test_closed_loop_luna_passes_none_and_confirmed_rates_without_changing_total_cap(self):
        from data_collection.Camera.verification_provider import OpenAIVisionProvider
        options=trial.get_args(["--baseline-manifest","not-opened.json","--profile","live-luna",
            "--input-usd-per-million",".1","--output-usd-per-million",".5"])
        args=trial._runtime_args(options,{"round_number":1,"enhanced_model_path":"not-opened.pt",
            "verification_root":"not-opened-verification","memory_root":"not-opened-memory"})
        self.assertEqual((args.ai_model,args.ai_reasoning_effort,args.ai_max_output_tokens,args.ai_timeout_seconds,
            args.ai_response_style,args.verification_max_request_usd),("gpt-6-luna","none",8192,60.,"compact",.02))
        self.assertEqual((args.ai_input_usd_per_million,args.ai_output_usd_per_million),(.1,.5))
        self.assertEqual((options.vision_usd,args.verification_daily_usd),(3.,3.))
        provider=OpenAIVisionProvider(allow_cloud=True,model=args.ai_model,reasoning_effort=args.ai_reasoning_effort,
            max_output_tokens=args.ai_max_output_tokens,timeout=args.ai_timeout_seconds,response_style=args.ai_response_style,
            context_crops=args.ai_context_crops,max_context_crops=args.ai_max_context_crops,
            input_usd_per_million=args.ai_input_usd_per_million,output_usd_per_million=args.ai_output_usd_per_million)
        self.assertAlmostEqual(provider.required_reservation_usd,.0106496)
        self.assertLessEqual(provider.required_reservation_usd,args.verification_max_request_usd)

    def test_normal_and_controlled_entries_keep_review_distinct_from_training(self):
        from data_collection.Camera.verification_trial_live import get_args as controlled_args
        for args in (get_args([]),get_args(configured_args("mock")),controlled_args([])):
            self.assertEqual(args.verification_threshold,.9)
            self.assertEqual(args.ai_auto_training_confidence,.9)
        override=get_args(configured_args("mock",verification_threshold=.84)+["--ai-auto-training-confidence",".96"])
        self.assertEqual((override.verification_threshold,override.ai_auto_training_confidence),(.84,.96))

    def test_closed_loop_default_and_explicit_threshold_reach_runtime_and_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            model=root/"fixture.pt";model.write_bytes(b"SYNTHETIC_BYTES_NOT_A_REAL_MODEL")
            baseline=freeze_baseline(model,root/"models")
            defaults=trial.get_args(["--baseline-manifest",baseline["manifest_path"]])
            self.assertEqual(defaults.verification_threshold,.9)
            options=trial.get_args(["--baseline-manifest",baseline["manifest_path"],
                "--output-root",str(root/"experiments"),"--verification-threshold",".87",
                "--ai-auto-training-confidence",".95"])
            with patch.object(trial,"_default_reader",side_effect=AssertionError("No devices")), \
                    patch.object(trial,"_default_pair_factory",side_effect=AssertionError("No models")), \
                    patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("No credentials")):
                coordinator,plan=trial.prepare_experiment(options)
                context={"round_number":1,"enhanced_model_path":baseline["model_path"],
                    "verification_root":str(coordinator.verification_root),"memory_root":str(coordinator.memory_root)}
                runtime=trial._runtime_args(options,context)
            self.assertEqual(plan["verification_threshold"],.87)
            self.assertEqual(plan["automatic_training_confidence"],.95)
            self.assertEqual((runtime.verification_threshold,runtime.ai_auto_training_confidence),(.87,.95))
            self.assertEqual(plan["api_calls"],0)
            self.assertFalse(plan["camera_opened"]);self.assertFalse(plan["model_loaded"])

    def test_closed_loop_rejects_nonfinite_and_out_of_range_review_thresholds(self):
        for value in ("nan","inf","0","-.1","1.01"):
            with self.subTest(value=value),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                trial.get_args(["--baseline-manifest","unused.json","--verification-threshold",value])

    def test_closed_loop_voice_fallback_is_explicitly_bounded_and_recorded(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);model=root/"fixture.pt";model.write_bytes(b"SYNTHETIC_NOT_A_REAL_MODEL")
            baseline=freeze_baseline(model,root/"models")
            for flags,enabled,wait,gap in (([],False,5.,3.),(["--local-voice-feedback"],True,5.,3.),
                    (["--local-voice-feedback","--no-voice-local-fallback","--voice-ai-wait-seconds","4",
                      "--verification-track-gap","1.8"],False,4.,1.8)):
                options=trial.get_args(["--baseline-manifest",baseline["manifest_path"],
                    "--output-root",str(root/"experiments"),*flags])
                coordinator,plan=trial.prepare_experiment(options)
                args=trial._runtime_args(options,{"round_number":1,"enhanced_model_path":baseline["model_path"],
                    "verification_root":str(coordinator.verification_root),"memory_root":str(coordinator.memory_root)})
                self.assertEqual(plan["local_question_fallback_enabled"],enabled)
                self.assertEqual((plan["voice_ai_wait_seconds"],plan["verification_track_gap"]),(wait,gap))
                self.assertEqual((args.voice_ai_wait_seconds,args.verification_track_gap),(wait,gap))
                self.assertEqual(args.voice_local_fallback,options.voice_local_fallback)
                self.assertFalse(plan["camera_opened"]);self.assertEqual(plan["api_calls"],0)
        for flag,value in (("--voice-ai-wait-seconds","-1"),("--voice-ai-wait-seconds","30.1"),
                ("--voice-ai-wait-seconds","nan"),("--verification-track-gap","nan"),("--verification-track-gap","0")):
            with self.subTest(flag=flag,value=value),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                trial.get_args(["--baseline-manifest","unused.json",flag,value])


if __name__=="__main__":unittest.main()
