"""Online configuration/budget checks without camera, credentials or requests."""
import contextlib
import io
import json
import unittest
from unittest.mock import patch

from data_collection.Camera.live_yolo import get_args
from data_collection.Camera.verification_profiles import get_profile, profile_arguments
from data_collection.Camera.verification_provider import OpenAIVisionProvider
from data_collection.Camera.verification_trial_live import get_args as comparison_get_args
from scripts.start_camera_live import configured_args, main
from scripts.start_camera_learning_comparison import configured_args as comparison_args
from scripts.start_camera_learning_comparison import main as comparison_main


class VerificationProfileTests(unittest.TestCase):
    def test_live_has_separate_bounds_and_offline_max_stays_available(self):
        live, offline = get_profile(), get_profile("offline-max")
        self.assertEqual(live["model"],"gpt-6.1-sol")
        self.assertEqual(offline["model"],"gpt-6.2-sol")
        self.assertEqual((live["reasoning_effort"],live["response_style"]), ("medium","compact"))
        self.assertEqual((offline["reasoning_effort"],offline["max_output_tokens"],offline["timeout_seconds"]), ("max",32768,600))
        live["reasoning_effort"] = "low"
        self.assertEqual(get_profile()["reasoning_effort"], "medium")
        with self.assertRaises(ValueError): get_profile("auto_paid_escalation")

    def test_reservation_covers_whole_image_and_one_context_view(self):
        for name in ("live", "live-compact", "live-terra", "live-luna", "live-fast", "live-scene", "sol61-max", "offline-max"):
            p=get_profile(name)
            provider=OpenAIVisionProvider(allow_cloud=True,model=p["model"],reasoning_effort=p["reasoning_effort"],
                max_output_tokens=p["max_output_tokens"],timeout=p["timeout_seconds"],response_style=p["response_style"],
                context_crops=True,max_context_crops=p["max_context_crops"],
                context_view_policy=p["context_view_policy"],input_usd_per_million=p["input_usd_per_million"],
                output_usd_per_million=p["output_usd_per_million"])
            margin=(provider.max_input_tokens*p["input_usd_per_million"]*1.25+p["max_output_tokens"]*p["output_usd_per_million"])/1e6
            self.assertLessEqual(provider.required_reservation_usd, p["max_request_usd"])
            self.assertLessEqual(margin, p["max_request_usd"])
            self.assertLessEqual(p["max_request_usd"],p["default_total_cap_usd"])

    def test_scene_profile_is_explicit_three_view_configuration_with_separate_cap(self):
        default=get_profile();scene=get_profile("live-scene")
        self.assertEqual(scene["context_view_policy"],"target_and_scene")
        self.assertEqual(scene["max_context_crops"],2)
        self.assertEqual(scene["max_request_usd"],.35)
        self.assertFalse(scene["accuracy_verified"])
        self.assertEqual((default["context_view_policy"],default["max_context_crops"],default["max_request_usd"]),
            ("targeted",1,.25))
        for launcher in (lambda:get_args(configured_args("mock",profile="live-scene")),
                         lambda:comparison_get_args(comparison_args("live-scene",cost_cap_usd=.77,max_concurrent=2))):
            args=launcher()
            self.assertEqual(args.verification_operational_policy,"local_then_ai")
            self.assertTrue(args.ai_scene_discovery)
            self.assertEqual(args.ai_context_view_policy,"target_and_scene")
            self.assertEqual(args.ai_max_context_crops,2)
            self.assertEqual(args.verification_source_view,"live")

    def test_scene_comparison_prepare_reports_discovery_without_key_camera_or_request(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch("data_collection.Camera.verification_trial_live.run",side_effect=AssertionError("camera forbidden")))
            stack.enter_context(patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("key forbidden")))
            stack.enter_context(patch.object(OpenAIVisionProvider,"verify",side_effect=AssertionError("API forbidden")))
            import os
            if os.name=="nt":stack.enter_context(patch("winreg.OpenKey",side_effect=AssertionError("credential registry forbidden")))
            output=stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            comparison_main(["--allow-cloud-vision","--prepare-only","--profile","live-scene",
                "--max-concurrent","2","--cost-cap-usd",".77"])
        value=json.loads(output.getvalue())
        self.assertTrue(value["prepared_only"])
        self.assertFalse(value["camera_opened"])
        self.assertEqual(value["api_calls"],0)
        self.assertEqual(value["operational_policy"],"local_then_ai")
        self.assertTrue(value["ai_scene_discovery"])
        self.assertEqual(value["context_view_policy"],"target_and_scene")
        self.assertEqual(value["max_calls"],4)
        self.assertEqual(value["estimated_cost_cap_usd"],.77)
        self.assertEqual(value["source_view"],"live")
        self.assertEqual(value["source_video_mode"],"capture")

    def test_normal_scene_prepare_and_off_mode_do_not_open_memory_camera_or_api(self):
        with patch("data_collection.Camera.live_yolo.run",side_effect=AssertionError("camera forbidden")), \
             patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("key forbidden")), \
             patch.object(OpenAIVisionProvider,"verify",side_effect=AssertionError("API forbidden")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--ai-verification","mock","--prepare-only","--profile","live-scene"])
        value=json.loads(output.getvalue())
        self.assertEqual((value["api_calls"],value["camera_opened"],value["media_opt_in"]),(0,False,False))
        self.assertTrue(value["ai_scene_discovery"])
        self.assertEqual(value["context_view_policy"],"target_and_scene")
        local=get_args(configured_args("off",profile="live-scene"))
        self.assertFalse(local.ai_scene_discovery)
        self.assertFalse(local.allow_cloud_vision)
        self.assertFalse(local.record_test_video)
        self.assertFalse(local.record_source_video)

    def test_normal_launcher_defaults_off_and_adaptive_uses_live_preview(self):
        local=get_args(configured_args())
        self.assertEqual(local.ai_verification,"off")
        self.assertFalse(local.allow_cloud_vision)
        self.assertFalse(local.record_test_video)
        self.assertFalse(local.record_source_video)
        live=get_args(configured_args("mock"))
        self.assertEqual(live.ai_response_style,"compact")
        self.assertEqual(live.verification_source_view,"live")
        self.assertEqual(live.verification_max_concurrent,1)
        self.assertEqual(live.verification_max_pending,2)
        self.assertEqual(live.verification_threshold,.9)
        self.assertEqual(live.verification_track_gap,3.)
        self.assertEqual(live.verification_operational_policy,"local_then_ai")
        self.assertEqual((live.ai_model,live.ai_reasoning_effort),("gpt-6.1-sol","medium"))
        self.assertEqual((live.ai_input_usd_per_million,live.ai_output_usd_per_million),(2.,10.))
        self.assertEqual((live.verification_hourly_usd,live.verification_daily_usd),(2.,2.))

    def test_profile_model_rates_are_forwarded_and_reservation_fits_normal_total(self):
        for name in ("live","live-compact","live-terra","live-luna","live-fast","live-scene","sol61-max","offline-max"):
            with self.subTest(profile=name):
                p=get_profile(name)
                args=get_args(["--ai-verification","mock",*profile_arguments(name)])
                expected={"gpt-6.1-terra":(1.,5.),"gpt-6-luna":(.1,.5)}.get(p["model"],(2.,10.))
                self.assertEqual((p["input_usd_per_million"],p["output_usd_per_million"]),expected)
                self.assertEqual((args.ai_input_usd_per_million,args.ai_output_usd_per_million),expected)
        for name,expected_reservation in (("live",.212992),("live-compact",.212992),("live-scene",.278528),
                ("live-terra",.106496),("live-luna",.0106496),("sol61-max",.458752)):
            p=get_profile(name)
            args=get_args(configured_args("mock",profile=name))
            provider=OpenAIVisionProvider(allow_cloud=True,model=args.ai_model,reasoning_effort=args.ai_reasoning_effort,
                max_output_tokens=args.ai_max_output_tokens,timeout=args.ai_timeout_seconds,response_style=args.ai_response_style,
                context_crops=args.ai_context_crops,max_context_crops=args.ai_max_context_crops,
                context_view_policy=args.ai_context_view_policy,input_usd_per_million=args.ai_input_usd_per_million,
                output_usd_per_million=args.ai_output_usd_per_million)
            self.assertAlmostEqual(provider.required_reservation_usd,expected_reservation)
            self.assertLessEqual(provider.required_reservation_usd,args.verification_max_request_usd)
            self.assertLessEqual(args.verification_max_request_usd,args.verification_hourly_usd)
            self.assertLessEqual(args.verification_max_request_usd,args.verification_daily_usd)

    def test_latency_profiles_are_explicit_and_keep_scene_context_and_budgets(self):
        baseline, compact, fast = (get_profile(name) for name in ("live", "live-compact", "live-fast"))
        self.assertEqual(compact["model"], baseline["model"])
        self.assertEqual(compact["reasoning_effort"], baseline["reasoning_effort"])
        self.assertEqual(compact["response_style"], "compact")
        self.assertEqual(fast["reasoning_effort"], "low")
        self.assertEqual(fast["max_output_tokens"],4096)
        for name in ("live-compact", "live-fast"):
            p=get_profile(name)
            self.assertFalse(p["accuracy_verified"])
            self.assertTrue(p["context_crops"])
            self.assertEqual(p["max_context_crops"],1)
            self.assertEqual(p["max_request_usd"],.25)
            args=get_args(configured_args("mock",profile=name))
            self.assertEqual(args.ai_model,p["model"])
            self.assertEqual(args.ai_response_style,"compact")
            self.assertEqual(args.verification_source_view,"live")
            self.assertEqual(args.verification_daily_calls,12)
            self.assertEqual(args.verification_daily_usd,2.)
            self.assertEqual(args.verification_operational_policy,"local_then_ai")
            controlled=comparison_get_args(comparison_args(name))
            self.assertEqual(controlled.controlled_max_concurrent,1)
            self.assertEqual(controlled.verification_daily_usd,1.)
            self.assertEqual(controlled.verification_operational_policy,"local_then_ai")

    def test_prepare_cannot_read_key_or_open_camera(self):
        with patch("data_collection.Camera.live_yolo.run",side_effect=AssertionError("camera forbidden")), \
             patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("key forbidden")), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            main(["--ai-verification","openai","--allow-cloud-vision","--prepare-only"])
        value=json.loads(output.getvalue())
        self.assertTrue(value["prepared_only"])
        self.assertEqual(value["api_calls"],0)
        self.assertEqual(value["policy"],"adaptive")
        self.assertEqual(value["timeout_seconds"],60.)
        self.assertEqual(value["max_output_tokens"],8192)
        self.assertEqual((value["model"],value["reasoning"]),("gpt-6.1-sol","medium"))

    def test_luna_is_explicit_prepare_only_candidate_with_no_latency_or_accuracy_claim(self):
        settings=get_profile("live-luna")
        self.assertFalse(settings["accuracy_verified"]);self.assertIsNone(settings["measured_latency_seconds"])
        self.assertEqual(get_profile()["model"],"gpt-6.1-sol")
        for entry,flags in ((main,["--ai-verification","openai","--allow-cloud-vision"]),
                (comparison_main,["--allow-cloud-vision"])):
            with self.subTest(entry=entry.__module__),contextlib.redirect_stdout(io.StringIO()) as output, \
                    patch("data_collection.Camera.live_yolo.run",side_effect=AssertionError("No devices")), \
                    patch("data_collection.Camera.verification_trial_live.run",side_effect=AssertionError("No experiment")), \
                    patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("No credentials")):
                entry([*flags,"--prepare-only","--profile","live-luna"])
                report=json.loads(output.getvalue())
            self.assertEqual((report["model"],report["reasoning"],report["response_style"],
                report["max_output_tokens"],report["timeout_seconds"]),("gpt-6-luna","none","compact",8192,60.))
            self.assertFalse(report["camera_opened"]);self.assertEqual(report["api_calls"],0)

    def test_cloud_requires_explicit_opt_in_and_mock_does_not_transmit(self):
        for options in (["--ai-verification","openai","--prepare-only"], ["--allow-cloud-vision"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):main(options)
        with patch("data_collection.Camera.live_yolo.run") as run, \
             patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("no key for mock")), \
             contextlib.redirect_stdout(io.StringIO()):
            main(["--ai-verification","mock","--max-seconds","1"])
        self.assertEqual(run.call_args.args[0].ai_verification,"mock")

    def test_comparison_defaults_live_but_supports_explicit_max(self):
        live=comparison_get_args(comparison_args())
        offline=comparison_get_args(comparison_args("offline-max",reviewed_source=True))
        self.assertEqual((live.ai_model,live.ai_reasoning_effort,live.ai_max_output_tokens,live.ai_timeout_seconds),("gpt-6.1-sol","medium",8192,60.))
        self.assertNotIn("--controlled-reviewed-source",comparison_args())
        self.assertIn("--controlled-reviewed-source",comparison_args("offline-max",reviewed_source=True))
        self.assertEqual((offline.ai_reasoning_effort,offline.ai_response_style),("max","standard"))
        self.assertLessEqual(live.verification_max_request_usd,live.verification_daily_usd)
        self.assertLessEqual(offline.verification_max_request_usd,offline.verification_daily_usd)
        self.assertEqual((live.verification_hourly_usd, live.verification_daily_usd), (1., 1.))
        self.assertEqual((offline.verification_hourly_usd, offline.verification_daily_usd), (2., 2.))

    def test_controlled_parallel_requests_do_not_increase_call_or_cost_caps(self):
        args=comparison_get_args(comparison_args('live',reviewed_source=True,max_concurrent=4))
        self.assertEqual(args.controlled_max_concurrent,4)
        self.assertEqual(args.verification_daily_calls,4)
        self.assertEqual(args.verification_daily_usd,1.)
        self.assertEqual(args.verification_max_request_usd,.25)
        self.assertTrue(args.controlled_reviewed_source)
        self.assertTrue(args.hand_roi)
        self.assertEqual(args.source_video_mode,'capture')
        self.assertEqual(args.controlled_selection,'best')
        self.assertEqual(args.verification_track_gap,3.)

    def test_terra_and_same_sol_max_are_explicit_choices_with_no_total_budget_increase(self):
        for name,model,effort,reserve in (("live-terra","gpt-6.1-terra","medium",.13),
                ("live-luna","gpt-6-luna","none",.02),
                ("sol61-max","gpt-6.1-sol","max",.5)):
            with self.subTest(profile=name):
                normal=get_args(configured_args("mock",profile=name))
                controlled=comparison_get_args(comparison_args(name))
                self.assertEqual((normal.ai_model,normal.ai_reasoning_effort,normal.verification_max_request_usd),(model,effort,reserve))
                self.assertEqual(normal.verification_daily_usd,2.)
                self.assertEqual(controlled.verification_daily_usd,1.)
                self.assertEqual(controlled.verification_max_request_usd,reserve)

    def test_controlled_launcher_forwards_optional_local_voice_fallback_without_starting(self):
        for flags,expected,wait,gap in (([],False,5.,3.),
                (["--local-voice-feedback"],True,5.,3.),
                (["--local-voice-feedback","--no-voice-local-fallback","--voice-ai-wait-seconds","3",
                  "--verification-track-gap","1.5"],False,3.,1.5)):
            with self.subTest(flags=flags),contextlib.redirect_stdout(io.StringIO()) as output, \
                    patch("data_collection.Camera.verification_trial_live.run",side_effect=AssertionError("No devices")):
                comparison_main(["--allow-cloud-vision","--prepare-only",*flags])
                report=json.loads(output.getvalue())
            self.assertEqual(report["local_question_fallback_enabled"],expected)
            self.assertEqual((report["voice_ai_wait_seconds"],report["verification_track_gap"]),(wait,gap))

    def test_retest_cap_can_only_be_lowered(self):
        args=comparison_get_args(comparison_args(cost_cap_usd=.937264))
        self.assertEqual(args.verification_daily_usd,.937264)
        self.assertEqual(args.verification_hourly_usd,.937264)
        self.assertEqual(args.verification_daily_calls,4)
        self.assertEqual(args.verification_source_view,'live')
        for cap in (1.01,0.,-1.,float('nan'),True):
            with self.assertRaises(ValueError):comparison_args(cost_cap_usd=cap)


if __name__ == "__main__":
    unittest.main()
