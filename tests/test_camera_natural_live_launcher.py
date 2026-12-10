"""Normal launcher parsing only; no camera, audio, API key or training."""
from contextlib import ExitStack,redirect_stderr,redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

from scripts import start_camera_live as launcher
from data_collection.Camera.live_yolo import get_args


class NaturalLiveLauncherTests(unittest.TestCase):
    def prepare(self,arguments=()):
        with ExitStack() as stack:
            run=stack.enter_context(patch("data_collection.Camera.live_yolo.run",side_effect=AssertionError("No devices")))
            key=stack.enter_context(patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("No keys")))
            train=stack.enter_context(patch("data_collection.Camera.camera_learning_batch.execute_training",side_effect=AssertionError("No training")))
            service=stack.enter_context(patch("data_collection.Camera.camera_continuous_learning.ContinuousLearningService",side_effect=AssertionError("No service")))
            output=stack.enter_context(redirect_stdout(io.StringIO()))
            launcher.main(["--prepare-only",*arguments])
            value=json.loads(output.getvalue())
            for forbidden in (run,key,train,service):forbidden.assert_not_called()
        return value

    def test_default_is_english_with_cloud_images_audio_and_learning_off(self):
        value=self.prepare()
        self.assertEqual(value["voice_language"],"en-US")
        self.assertEqual(value["backend"],"off")
        self.assertEqual(value["local_model"],"yolo26m.pt")
        self.assertEqual(value["voice_energy_threshold"],.012)
        self.assertEqual(value["ai_auto_training_confidence"],.9)
        self.assertEqual(value["verification_threshold"],.9)
        self.assertFalse(value["local_question_fallback_enabled"])
        self.assertEqual(value["voice_ai_wait_seconds"],5.)
        for field in ("allow_training_images","execute_adaptive_training","local_voice_feedback",
                      "cloud_audio_enabled","camera_opened","training_started","models_loaded","key_loaded","media_opt_in"):
            self.assertIs(value[field],False,field)
        self.assertEqual(value["api_calls"],0)
        self.assertEqual((value["learning_min_samples"],value["learning_batch_seconds"],value["learning_epochs"]),(3,60.,3))

    def test_all_explicit_natural_learning_options_are_reported_without_opening_their_paths(self):
        # Deliberately nonexistent private-style paths: preparation only resolves
        # arguments; it must not read training images, manifests or credentials.
        value=self.prepare(["--ai-verification","openai","--allow-cloud-vision","--local-voice-feedback",
            "--voice-backend","openai","--allow-cloud-audio","--voice-profile","cosyvoice-native",
            "--voice-energy-threshold",".002","--ai-auto-training-confidence",".92","--verification-threshold",".86",
            "--allow-training-images","--execute-adaptive-training","--model","C:/not opened/parent.pt",
            "--learning-baseline-manifest","C:/not opened/baseline.json",
            "--learning-parent-candidate","C:/not opened/parent.json",
            "--learning-seed-selections","C:/not opened/seeds.json",
            "--learning-min-samples","5","--learning-batch-seconds","75","--learning-epochs","4"])
        self.assertEqual(value["local_model"],"C:/not opened/parent.pt")
        self.assertEqual(value["learning_baseline_manifest"],"C:/not opened/baseline.json")
        self.assertEqual(value["learning_parent_candidate"],"C:/not opened/parent.json")
        self.assertEqual(value["learning_seed_selections"],"C:/not opened/seeds.json")
        self.assertEqual((value["learning_min_samples"],value["learning_batch_seconds"],value["learning_epochs"]),(5,75.,4))
        self.assertTrue(value["allow_training_images"]);self.assertTrue(value["execute_adaptive_training"])
        self.assertEqual(value["voice_profile"],"cosyvoice-native")
        self.assertEqual(value["voice_energy_threshold"],.002)
        self.assertEqual(value["ai_auto_training_confidence"],.92)
        self.assertEqual(value["verification_threshold"],.86)
        self.assertFalse(value["training_started"])

    def test_normal_run_forwards_learning_and_voice_values_without_enabling_execution(self):
        with patch("data_collection.Camera.live_yolo.run") as run,redirect_stdout(io.StringIO()):
            launcher.main(["--ai-verification","mock","--local-voice-feedback","--allow-training-images",
                "--model","local parent.pt","--voice-language","zh-CN","--voice-energy-threshold",".003",
                "--ai-auto-training-confidence",".85","--verification-threshold",".93","--learning-parent-candidate","parent.json",
                "--learning-baseline-manifest","baseline.json","--learning-seed-selections","seeds.json",
                "--learning-min-samples","7","--learning-batch-seconds","90","--learning-epochs","2"])
        args=run.call_args.args[0]
        self.assertEqual(args.model,"local parent.pt")
        self.assertEqual(args.voice_language,"zh-CN")
        self.assertEqual(args.voice_energy_threshold,.003)
        self.assertEqual(args.ai_auto_training_confidence,.85)
        self.assertEqual(args.verification_threshold,.93)
        self.assertTrue(args.allow_training_images);self.assertFalse(args.execute_adaptive_training)
        self.assertFalse(args.allow_cloud_vision);self.assertFalse(args.allow_cloud_audio)
        self.assertEqual((args.learning_baseline_manifest,args.learning_parent_candidate,args.learning_seed_selections),
            ("baseline.json","parent.json","seeds.json"))
        self.assertEqual((args.learning_min_samples,args.learning_batch_seconds,args.learning_epochs),(7,90.,2))

    def test_training_and_cloud_consents_are_still_independent_and_validated(self):
        cases=[ ["--ai-verification","openai"], ["--allow-cloud-vision"],
            ["--ai-verification","mock","--allow-training-images","--execute-adaptive-training",
             "--learning-baseline-manifest","baseline.json","--learning-seed-selections","seeds.json"],
            ["--ai-verification","openai","--allow-cloud-vision","--execute-adaptive-training",
             "--learning-baseline-manifest","baseline.json","--learning-seed-selections","seeds.json"] ]
        for arguments in cases:
            with self.subTest(arguments=arguments),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):self.prepare(arguments)

    def test_invalid_new_values_retain_production_argument_bounds(self):
        for flag,value in (("--voice-energy-threshold",".1"),("--ai-auto-training-confidence","nan"),
                           ("--verification-threshold","nan"),("--verification-threshold","0"),("--verification-threshold","1.01"),
                           ("--learning-min-samples","0"),("--learning-batch-seconds","2"),("--learning-epochs","0")):
            with self.subTest(flag=flag),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):self.prepare([flag,value])

    def test_configured_model_can_be_overridden_without_changing_default_baseline_choice(self):
        self.assertEqual(get_args(launcher.configured_args()).model,"yolo26m.pt")
        self.assertEqual(get_args(launcher.configured_args(model="candidate local.pt")).model,"candidate local.pt")

    def test_local_question_fallback_requires_voice_opt_in_and_values_are_forwarded(self):
        enabled=self.prepare(["--ai-verification","mock","--local-voice-feedback"])
        self.assertTrue(enabled["local_question_fallback_enabled"])
        self.assertEqual((enabled["voice_ai_wait_seconds"],enabled["verification_track_gap"]),(5.,3.))
        disabled=self.prepare(["--ai-verification","mock","--local-voice-feedback",
            "--no-voice-local-fallback","--voice-ai-wait-seconds","2.5","--verification-track-gap","1.5"])
        self.assertFalse(disabled["local_question_fallback_enabled"])
        self.assertEqual((disabled["voice_ai_wait_seconds"],disabled["verification_track_gap"]),(2.5,1.5))
        for wait in ("-1","30.01","nan"):
            with self.subTest(wait=wait),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                self.prepare(["--voice-ai-wait-seconds",wait])


if __name__=="__main__":unittest.main()
