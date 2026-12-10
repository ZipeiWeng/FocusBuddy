"""New saved sources, synthetic API/money only; no real cloud calls."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import learning_frame_recheck as recheck
from tests.test_verification_saved_frame_trial import fixture


def four_sources(root):
    pixels=fixture(root)
    path=Path(root)/"manifest.json"; data=json.loads(path.read_text(encoding="utf-8"))
    data["records"]=data["records"][:4]
    path.write_text(json.dumps(data),encoding="utf-8")
    return pixels


class FakeProvider:
    is_mock=True
    required_reservation_usd=0.
    def __init__(self, *, fail=False, usage=True):
        self.requests=[]; self.first_complete=False; self.fail=fail; self.usage=usage
    def verify(self, request):
        if request["source_id"] != "1" and not self.first_complete:
            raise AssertionError("A later source started before first success")
        self.requests.append(request)
        if self.fail:
            return {"status":"unavailable","error_code":"network_error","usage":None,"observed_objects":[]}
        self.first_complete=True
        return {"status":"unknown","object_class":None,"uncertainty":.8,"schema_validated":True,
            "response_status":"completed","annotation_transport_status":"valid",
            "observed_objects":[{"object_class":"laptop","candidate_class":"laptop","uncertainty":.1,
                "visibility":"visible","bbox_xyxy":[2,2,12,18]}],
            "usage":{"input_tokens":20,"output_tokens":30} if self.usage else None,
            "estimated_cost_usd":0.,"is_mock":self.is_mock}


class LearningFrameRecheckTests(unittest.TestCase):
    def args(self, prior, output, *extra):
        return recheck.get_args(["--trial",str(prior),"--output",str(output),*extra])

    def test_prepare_four_actual_sources_no_credentials_no_image_copy_and_immutable_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"
            original={p.name:p.read_bytes() for p in prior.iterdir()}
            with patch.object(recheck,"OpenAIVisionProvider",side_effect=AssertionError("prepare cannot create API provider")):
                result=recheck.run(self.args(prior,output))
            self.assertEqual(result["source_count"],4); self.assertEqual(result["api_calls"],0)
            plan=json.loads((output/"run_plan.json").read_text(encoding="utf-8"))
            self.assertEqual([s["source_id"] for s in plan["sources"]],list("1234"))
            self.assertEqual(plan["settings"]["max_request_usd"],.50)
            self.assertAlmostEqual(plan["conservative_provider_reservation_usd"],.49152)
            self.assertEqual(plan["settings"]["taxonomy_version"],"focusbuddy_camera_objects_v1")
            self.assertFalse(list(output.glob("*.png"))); self.assertFalse(list(output.glob("*.sqlite3")))
            self.assertEqual(original,{p.name:p.read_bytes() for p in prior.iterdir()})

    def test_mock_first_success_gate_all_sources_same_pixels_and_separate_paid_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; pixels=four_sources(prior); output=Path(tmp)/"new"; provider=FakeProvider()
            result=recheck.run(self.args(prior,output,"--mode","run"),provider=provider)
            self.assertEqual(result["new_started_calls"],4)
            self.assertEqual(len(provider.requests),4)
            self.assertTrue(Path(result["directory"]).name.startswith("mock_"))
            self.assertFalse((output/"lifetime_budget.sqlite3").exists())
            trial=Path(result["trial"]["directory"])
            data=json.loads((trial/"manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(data["source_frames_saved"],4)
            self.assertTrue(all("comparison" in r for r in data["records"]))
            self.assertFalse(data["human_ground_truth_available"])
            for request in provider.requests:
                np.testing.assert_array_equal(request["image"],pixels[request["frame_id"]])
                self.assertEqual(request["image_scope"],"full_frame")
                self.assertNotIn("bottle",json.dumps({k:v for k,v in request.items() if k!="image"}))

    def test_cloud_needs_explicit_consent_before_any_provider_or_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"
            with self.assertRaises(PermissionError):
                recheck.run(self.args(prior,output,"--mode","run","--ai-verification","openai"),provider=FakeProvider())
            self.assertFalse(output.exists())

    def test_failed_first_keeps_full_reservation_and_no_retry_across_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"; provider=FakeProvider(fail=True)
            args=self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision")
            result=recheck.run(args,provider=provider)
            self.assertEqual(len(provider.requests),1)
            self.assertEqual(result["new_started_calls"],1)
            self.assertEqual(result["lifetime_cost_or_reservations_usd"],.5)
            self.assertFalse(result["attempts"][0]["actual_cost_known"])
            args.resume=True; replacement=FakeProvider()
            with self.assertRaisesRegex(ValueError,"previous attempt failed"):
                recheck.run(args,provider=replacement)
            self.assertFalse(replacement.requests)

    def test_missing_usage_is_not_released_by_provider_claim_and_four_call_limit_survives_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"; provider=FakeProvider(usage=False)
            args=self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision")
            result=recheck.run(args,provider=provider)
            self.assertEqual(result["new_started_calls"],4)
            self.assertEqual(result["lifetime_cost_or_reservations_usd"],2.)
            self.assertTrue(all(r["budget_charge_usd"]==.5 for r in result["attempts"]))
            args.resume=True; replacement=FakeProvider()
            resumed=recheck.run(args,provider=replacement)
            self.assertEqual(resumed["new_started_calls"],0)
            self.assertFalse(replacement.requests)

    def test_source_change_after_prepare_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"
            recheck.run(self.args(prior,output))
            path=prior/"original_1.png"; path.write_bytes(b"changed")
            provider=FakeProvider()
            with self.assertRaises(ValueError):
                recheck.run(self.args(prior,output,"--mode","run"),provider=provider)
            self.assertFalse(provider.requests)

    def test_prepare_and_mock_do_not_read_any_credentials(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"
            with patch.object(recheck,"load_api_key",side_effect=AssertionError("No credential read for prepare/mock")):
                recheck.run(self.args(prior,output))
                result=recheck.run(self.args(prior,output,"--mode","run"))
            self.assertEqual(result["new_started_calls"],1)
            self.assertTrue(result["stopped_on_unusable_result"])

    def test_missing_key_fails_before_paid_ledger_or_provider_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"
            with patch.object(recheck,"load_api_key",side_effect=RuntimeError("key_not_configured")), \
                    patch.object(recheck,"BudgetLedger",side_effect=AssertionError("No budget without credentials")), \
                    patch.object(recheck,"OpenAIVisionProvider",side_effect=AssertionError("No provider without credentials")):
                with self.assertRaisesRegex(RuntimeError,"key_not_configured"):
                    recheck.run(self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision"))
            self.assertFalse(list(output.glob("*.sqlite3")))
            self.assertFalse((output/"provider_results").exists())

    def test_user_environment_loader_sets_process_before_budget_and_verify_without_exposure(self):
        with tempfile.TemporaryDirectory() as tmp:
            prior=Path(tmp)/"prior"; four_sources(prior); output=Path(tmp)/"new"; order=[]
            expected="synthetic-test-environment-token"
            class CheckingProvider(FakeProvider):
                def verify(self,request):
                    self_outer.assertEqual(os.environ.get("OPENAI_API_KEY"),expected)
                    order.append("verify")
                    return super().verify(request)
            self_outer=self; provider=CheckingProvider()
            real_ledger=recheck.BudgetLedger
            def load():
                order.append("key"); return expected
            def ledger(*args,**kwargs):
                self.assertEqual(os.environ.get("OPENAI_API_KEY"),expected)
                order.append("ledger"); return real_ledger(*args,**kwargs)
            def factory(**kwargs):
                self.assertEqual(os.environ.get("OPENAI_API_KEY"),expected)
                order.append("provider"); return provider
            with patch.dict(os.environ,{},clear=True), patch.object(recheck,"load_api_key",side_effect=load), \
                    patch.object(recheck,"BudgetLedger",side_effect=ledger), \
                    patch.object(recheck,"OpenAIVisionProvider",side_effect=factory):
                result=recheck.run(self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision"))
            self.assertEqual(result["new_started_calls"],4)
            self.assertLess(order.index("key"),order.index("ledger"))
            self.assertLess(order.index("key"),order.index("provider"))
            self.assertLess(order.index("key"),order.index("verify"))
            for path in output.rglob("*.json"):
                self.assertNotIn(expected,path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
