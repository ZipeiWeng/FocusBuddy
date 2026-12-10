"""Single-source latency probe, synthetic images/credentials/provider only."""
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import probe_camera_live_profile as probe
from tests.test_learning_frame_recheck import four_sources


class FakeProvider:
    required_reservation_usd = .212992

    def __init__(self, *, fail=False, usage=True, malformed=False):
        self.requests = []
        self.fail, self.usage, self.malformed = fail, usage, malformed

    def verify(self, request):
        self.requests.append(request)
        if self.fail:
            raise TimeoutError("synthetic secret should never be persisted")
        return {"status": "unknown", "object_class": None, "uncertainty": .8,
            "schema_validated": not self.malformed, "response_status": "completed",
            "annotation_transport_status": "valid", "network_request_attempted": False,
            "observed_objects": [{"object_class": "camera", "bbox_xyxy": [2, 2, 12, 18],
                "visibility": "visible", "uncertainty": .08}],
            "usage": {"input_tokens": 20, "output_tokens": 30} if self.usage else None,
            "estimated_cost_usd": 0.}


class CameraLiveProfileProbeTests(unittest.TestCase):
    def args(self, trial, output, *extra):
        # The lifetime/locking fixtures explicitly select the inexpensive
        # profile that fits this old US$.25 tool. The explicit Sol61 Max
        # option is separately required to fail closed below.
        return probe.get_args(["--trial", str(trial), "--output", str(output), "--profile", "live-fast", *extra])

    def test_explicit_sol_max_rejects_prepare_and_execution_before_source_key_provider_or_request(self):
        for execute in (False,True):
            with self.subTest(execute=execute),tempfile.TemporaryDirectory() as tmp:
                output=Path(tmp)/"not-created"
                arguments=["--trial",str(Path(tmp)/"not-read"),"--output",str(output),"--profile","sol61-max"]
                if execute:arguments += ["--run","--allow-cloud-vision"]
                with patch.object(probe,"load_sources",side_effect=AssertionError("No source reads")), \
                        patch.object(probe,"load_api_key",side_effect=AssertionError("No credentials")), \
                        patch.object(probe,"OpenAIVisionProvider",side_effect=AssertionError("No provider or transport")) as factory, \
                        patch.object(probe,"BudgetLedger",side_effect=AssertionError("No budget write")):
                    with self.assertRaisesRegex(ValueError,"fixed authorised US\\$0.25"):
                        probe.run(probe.get_args(arguments))
                    factory.assert_not_called()
                self.assertFalse(output.exists())

    def test_default_sol_medium_and_optional_candidates_prepare_within_fixed_budget(self):
        for profile in ("live","live-terra","live-luna"):
            with self.subTest(profile=profile),tempfile.TemporaryDirectory() as tmp:
                prior,output=Path(tmp)/"prior",Path(tmp)/"probe";four_sources(prior)
                with patch.object(probe,"load_api_key",side_effect=AssertionError("No credentials")), \
                        patch.object(probe,"OpenAIVisionProvider",side_effect=AssertionError("No request")):
                    result=probe.run(probe.get_args(["--trial",str(prior),"--output",str(output),"--profile",profile]))
                self.assertEqual(result["api_calls"],0)
                plan=json.loads((output/"run_plan.json").read_bytes())
                self.assertEqual(plan["max_lifetime_usd"],.25)
                self.assertEqual((plan["settings"]["reasoning_effort"],plan["settings"]["response_style"]),
                    ("none" if profile=="live-luna" else "medium","compact"))

    def execute(self, args, provider):
        with patch.object(probe, "load_api_key", return_value="synthetic-only"), \
                patch.object(probe, "OpenAIVisionProvider", return_value=provider), \
                patch.dict(os.environ, {}, clear=True):
            return probe.run(args)

    def test_explicit_saved_source_does_not_change_request_or_cost_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            provider=FakeProvider()
            report=self.execute(self.args(prior,output,'--source-id','3','--run','--allow-cloud-vision'),provider)
            self.assertEqual(report['source_id'],'3')
            self.assertEqual(len(provider.requests),1)
            plan=json.loads((output/'run_plan.json').read_text(encoding='utf-8'))
            self.assertEqual(plan['max_lifetime_calls'],1)
            self.assertEqual(plan['max_lifetime_usd'],.25)

    def test_unknown_source_refuses_before_directory_or_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            with patch.object(probe,'load_api_key',side_effect=AssertionError('no credentials')):
                with self.assertRaises(ValueError):
                    probe.run(self.args(prior,output,'--source-id','missing'))
            self.assertFalse(output.exists())

    def test_explicit_fast_probe_keeps_source_and_single_lifetime_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            provider=FakeProvider()
            with patch.object(probe,"load_api_key",return_value="synthetic-only"), \
                    patch.object(probe,"OpenAIVisionProvider",return_value=provider) as factory, \
                    patch.dict(os.environ,{},clear=True):
                report=probe.run(self.args(prior,output,"--profile","live-fast","--run","--allow-cloud-vision"))
            self.assertEqual(factory.call_args.kwargs["response_style"],"compact")
            self.assertEqual(factory.call_args.kwargs["reasoning_effort"],"low")
            self.assertEqual(report["profile"]["max_context_crops"],1)
            self.assertEqual(report["new_started_calls"],1)
            self.assertEqual(report["budget"]["day_calls"],1)
            # The plan is immutable: selecting another profile cannot retry.
            with self.assertRaises(ValueError):
                self.execute(self.args(prior,output,"--profile","live-compact","--run","--allow-cloud-vision"),provider)

    def test_explicit_fast_prepare_does_not_read_key_create_provider_sqlite_or_copy_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            originals = {p.name: p.read_bytes() for p in prior.iterdir()}
            with patch.object(probe, "load_api_key", side_effect=AssertionError("no key read")), \
                    patch.object(probe, "OpenAIVisionProvider", side_effect=AssertionError("no provider")), \
                    patch.object(probe, "BudgetLedger", side_effect=AssertionError("no ledger")):
                result = probe.run(self.args(prior, output))
            self.assertEqual(result["api_calls"], 0)
            self.assertEqual(result["source_id"], "1")
            plan = json.loads((output/"run_plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["available_sources"], 4)
            self.assertEqual(plan["max_lifetime_calls"], 1)
            self.assertEqual(plan["max_lifetime_usd"], .25)
            self.assertEqual(plan["settings"]["response_style"], "compact")
            self.assertFalse(plan["ai_is_ground_truth"])
            self.assertFalse(list(output.glob("*.sqlite3")))
            self.assertFalse(list(output.glob("*.png")))
            self.assertEqual(originals, {p.name: p.read_bytes() for p in prior.iterdir()})

    def test_run_requires_both_execution_and_cloud_consent(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)/"new"
            with self.assertRaises(PermissionError):
                probe.run(self.args(Path(tmp)/"no-source", output, "--run"))
            self.assertFalse(output.exists())

    def test_first_source_same_pixels_and_explicit_fast_profile_no_local_predictions_or_gt(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            pixels = four_sources(prior)
            provider = FakeProvider()
            with patch.object(probe, "load_api_key", return_value="synthetic-only"), \
                    patch.object(probe, "OpenAIVisionProvider", return_value=provider) as factory, \
                    patch.dict(os.environ, {}, clear=True):
                result = probe.run(self.args(prior, output, "--run", "--allow-cloud-vision"))
            self.assertEqual(len(provider.requests), 1)
            request = provider.requests[0]
            self.assertEqual(request["source_id"], "1")
            self.assertEqual(request["frame_id"], 1)
            np.testing.assert_array_equal(request["image"], pixels[1])
            self.assertFalse(request["image"].flags.writeable)
            self.assertEqual(request["image_scope"], "full_frame")
            metadata = json.dumps({k: v for k, v in request.items() if k != "image"})
            self.assertNotIn("bottle", metadata)
            self.assertNotIn("never-send-human-GT", metadata)
            settings = factory.call_args.kwargs
            self.assertEqual(settings["model"], "gpt-6.2-sol")
            self.assertEqual(settings["reasoning_effort"], "low")
            self.assertEqual(settings["max_output_tokens"], 4096)
            self.assertEqual(settings["timeout"], 60.)
            self.assertEqual(settings["response_style"], "compact")
            self.assertTrue(settings["context_crops"])
            self.assertEqual(settings["max_context_crops"], 1)
            self.assertTrue(result["structured_result_usable"])
            self.assertFalse(result["accuracy_computed"])
            self.assertFalse(result["ai_is_ground_truth"])
            self.assertGreaterEqual(result["latency_seconds"], 0.)
            self.assertEqual(result["result"]["observed_objects"][0]["object_class"], "camera")
            self.assertEqual(result["new_started_calls"], 1)
            self.assertEqual(result["budget"]["day_calls"], 1)
            self.assertTrue(result["actual_cost_known"])
            self.assertAlmostEqual(result["budget_charge_or_reservation_usd"], .00034)

    def test_missing_key_preflight_before_any_sqlite_or_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            with patch.object(probe, "load_api_key", side_effect=RuntimeError("key_not_configured")), \
                    patch.object(probe, "BudgetLedger", side_effect=AssertionError("no ledger")), \
                    patch.object(probe, "OpenAIVisionProvider", side_effect=AssertionError("no provider")):
                with self.assertRaisesRegex(RuntimeError, "key_not_configured"):
                    probe.run(self.args(prior, output, "--run", "--allow-cloud-vision"))
            self.assertFalse(list(output.glob("*.sqlite3")))
            self.assertFalse((output/"attempt.json").exists())

    def test_windows_user_key_loader_precedes_ledger_no_key_persisted(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            order, token = [], "synthetic-test-token-do-not-persist"
            real_ledger = probe.BudgetLedger
            def loader():
                order.append("key")
                return token
            def ledger(*args, **kwargs):
                self.assertEqual(os.environ["OPENAI_API_KEY"], token)
                order.append("ledger")
                return real_ledger(*args, **kwargs)
            with patch.object(probe, "load_api_key", side_effect=loader), \
                    patch.object(probe, "BudgetLedger", side_effect=ledger), \
                    patch.object(probe, "OpenAIVisionProvider", return_value=FakeProvider()), \
                    patch.dict(os.environ, {}, clear=True):
                probe.run(self.args(prior, output, "--run", "--allow-cloud-vision"))
            self.assertLess(order.index("key"), order.index("ledger"))
            for path in output.glob("*.json"):
                self.assertNotIn(token, path.read_text(encoding="utf-8"))

    def test_failed_attempt_preserves_quarter_dollar_and_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            args = self.args(prior, output, "--run", "--allow-cloud-vision")
            provider = FakeProvider(fail=True)
            result = self.execute(args, provider)
            self.assertEqual(result["budget_charge_or_reservation_usd"], .25)
            self.assertFalse(result["actual_cost_known"])
            self.assertEqual(result["result"]["error_type"], "TimeoutError")
            self.assertNotIn("synthetic secret", (output/"probe_result.json").read_text(encoding="utf-8"))
            with patch.object(probe, "load_api_key", side_effect=AssertionError("already spent")):
                with self.assertRaisesRegex(ValueError, "lifetime attempt"):
                    probe.run(args)
            self.assertEqual(len(provider.requests), 1)

    def test_unknown_usage_ignores_unsubstantiated_zero_cost(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            result = self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), FakeProvider(usage=False))
            self.assertIsNone(result["estimated_cost_usd"])
            self.assertEqual(result["budget_charge_or_reservation_usd"], .25)
            self.assertFalse(result["actual_cost_known"])
            self.assertEqual(result["result"]["estimated_cost_usd"], 0.)  # raw provider retained

    def test_malformed_usage_preserves_reservation_and_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            class InvalidUsageProvider(FakeProvider):
                def verify(self, request):
                    return {**super().verify(request), "usage": ["invalid usage"]}
            result = self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), InvalidUsageProvider())
            self.assertEqual(result["budget_charge_or_reservation_usd"], .25)
            self.assertFalse(result["actual_cost_known"])
            self.assertEqual(result["result"]["usage"], ["invalid usage"])

    def test_lifetime_sqlite_guard_survives_old_reservation_or_missing_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            args = self.args(prior, output, "--run", "--allow-cloud-vision")
            self.execute(args, FakeProvider())
            (output/"attempt.json").unlink()
            db = sqlite3.connect(str(output/"lifetime_budget.sqlite3"))
            try:
                db.execute("UPDATE requests SET stamp=0")
                db.commit()
            finally:
                db.close()
            provider = FakeProvider()
            with self.assertRaisesRegex(ValueError, "lifetime attempt"):
                self.execute(args, provider)
            self.assertFalse(provider.requests)

    def test_same_output_concurrent_lock_fails_before_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            probe.run(self.args(prior, output))
            lock = sqlite3.connect(str(output/"execution_lock.sqlite3"), timeout=0.)
            try:
                lock.execute("BEGIN EXCLUSIVE")
                provider = FakeProvider()
                with self.assertRaisesRegex(ValueError, "already active"):
                    self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), provider)
                self.assertFalse(provider.requests)
            finally:
                lock.close()

    def test_source_or_prepared_profile_change_refuses_request(self):
        for change in ("source", "profile"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
                four_sources(prior)
                probe.run(self.args(prior, output))
                if change == "source":
                    (prior/"original_1.png").write_bytes(b"tampered")
                else:
                    path = output/"run_plan.json"
                    data = json.loads(path.read_text(encoding="utf-8"))
                    data["settings"]["reasoning_effort"] = "max"
                    path.write_text(json.dumps(data), encoding="utf-8")
                provider = FakeProvider()
                with self.assertRaises(ValueError):
                    self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), provider)
                self.assertFalse(provider.requests)

    def test_schema_failure_recorded_without_retry_or_accuracy_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            result = self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), FakeProvider(malformed=True))
            self.assertFalse(result["schema_validated"])
            self.assertFalse(result["structured_result_usable"])
            self.assertEqual(result["new_started_calls"], 1)
            self.assertFalse(result["accuracy_computed"])

    def test_expensive_provider_fails_before_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior, output = Path(tmp)/"prior", Path(tmp)/"probe"
            four_sources(prior)
            provider = FakeProvider()
            provider.required_reservation_usd = .26
            with self.assertRaisesRegex(ValueError, "exceeds"):
                self.execute(self.args(prior, output, "--run", "--allow-cloud-vision"), provider)
            self.assertFalse(provider.requests)
            self.assertFalse((output/"lifetime_budget.sqlite3").exists())


if __name__ == "__main__":
    unittest.main()
