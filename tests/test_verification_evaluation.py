"""Synthetic scorer/replay tests, no human-label claims or network calls."""
from copy import deepcopy
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from data_collection.Camera import evaluate_verification as E


def reference(identifier="r1", label="cell phone", instance="physical-a", *, synthetic=False):
    return {"observation_id": identifier, "event_id": "event-"+identifier, "session_id": "session-a",
        "frame_id": int(identifier[1:]) if identifier[1:].isdigit() else 1,
        "ground_truth": {"object_class": label, "object_instance_id": instance,
            "no_object": label is None, "source": "synthetic" if synthetic else "human",
            "label_status": "SYNTHETIC" if synthetic else "HUMAN_VERIFIED", "reviewer": "reviewer-a",
            "annotation_id": "annotation-"+identifier}}


def prediction(identifier="r1", label="cell phone", state=None, **extra):
    return {"observation_id": identifier, "prediction_state": state or ("identified" if label else "unknown"),
            "predicted_class": label, **extra}


class VerificationEvaluationTests(unittest.TestCase):
    def test_class_aware_wrong_class_counts_fp_and_fn_unknown_is_not_absence(self):
        refs = [reference("r1"), reference("r2", "bottle", "physical-b"), reference("r3", None, None),
                reference("r4", None, None), reference("r5", "keyboard", "physical-c")]
        preds = [prediction("r1"), prediction("r2", "cell phone"), prediction("r3", None),
                 prediction("r4", None, "no_object"), prediction("r5", None)]
        before = deepcopy((refs, preds))
        result = E.evaluate_predictions(refs, preds, duration_seconds=60)
        self.assertEqual((refs, preds), before)
        metrics = result["metrics"]
        self.assertEqual((metrics["true_positive"],metrics["false_positive"],metrics["false_negative"]), (1,1,2))
        self.assertEqual(metrics["true_negative"],1)
        self.assertEqual(metrics["unknown_count"],2)
        self.assertEqual(metrics["precision"],.5)
        self.assertAlmostEqual(metrics["recall"],1/3)
        self.assertEqual(result["cloud_requests"],0)

    def test_ai_and_unverified_labels_cannot_be_human_references(self):
        for change in ({"label_status":"PSEUDO_LABEL"}, {"source":"AI"}, {"reviewer":""}, {"annotation_id":""}):
            ref = reference()
            ref["ground_truth"].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                E.evaluate_predictions([ref],[prediction()],duration_seconds=1)

    def test_missing_reference_is_not_silently_dropped_and_synthetic_is_explicit(self):
        with self.assertRaises(ValueError):
            E.evaluate_predictions([reference()],[],duration_seconds=1)
        with self.assertRaises(ValueError):
            E.evaluate_predictions([reference(synthetic=True)],[prediction()],duration_seconds=1)
        result = E.evaluate_predictions([reference(synthetic=True)],[prediction()],duration_seconds=1,synthetic=True)
        self.assertEqual(result["metrics"]["sample_origin"],"synthetic_mock")

    def test_false_cache_reuse_uses_physical_instance_not_class_name(self):
        refs=[reference("r1"),reference("r2",instance="physical-b"),reference("r3",instance="physical-b")]
        preds=[prediction("r1"),prediction("r2",cache_reused=True,cache_origin_observation_id="r1"),
               prediction("r3",cache_reused=True,cache_origin_observation_id="not-in-manifest")]
        result=E.evaluate_predictions(refs,preds,duration_seconds=60)
        self.assertEqual(result["metrics"]["false_cache_reuse_count"],1)
        self.assertEqual(result["metrics"]["cache_reuse_unverifiable_count"],1)
        self.assertEqual(result["metrics"]["cache_reuse_count"],2)

    def test_true_same_instance_cache_reuse_is_separately_counted(self):
        result=E.evaluate_predictions([reference("r1"),reference("r2")],
            [prediction("r1"),prediction("r2",cache_reused=True,cache_origin_observation_id="r1")],duration_seconds=60)
        self.assertEqual(result["metrics"]["cache_reuse_count"],1)
        self.assertEqual(result["metrics"]["false_cache_reuse_count"],0)

    def test_per_hour_rates_require_declared_positive_duration_and_missing_local_is_separate(self):
        for duration in (0,-1,float("nan"),float("inf"),True):
            with self.subTest(duration=duration), self.assertRaises(ValueError):
                E.evaluate_predictions([reference()],[prediction()],duration_seconds=duration)
        result=E.evaluate_predictions([reference()],[prediction(local_detection_missing=True,api_calls=2,
            estimated_cost_usd=.02,latency_ms=100)],duration_seconds=120)
        self.assertEqual(result["metrics"]["api_calls_per_hour"],60)
        self.assertEqual(result["metrics"]["local_detection_missing_count"],1)
        self.assertEqual(result["metrics"]["estimated_cost_usd"],.02)

    def test_unknown_result_cannot_smuggle_confirmed_label(self):
        with self.assertRaises(ValueError):
            E.evaluate_predictions([reference()],[prediction(state="unknown")],duration_seconds=1)
        ref=reference(label=None,instance=None)
        ref["ground_truth"].pop("no_object")
        with self.assertRaises(ValueError):
            E.evaluate_predictions([ref],[prediction(label=None)],duration_seconds=1)

    def test_policies_report_tradeoff_not_only_call_savings(self):
        refs=[reference()]
        results=[E.evaluate_predictions(refs,[prediction(api_calls=0)],duration_seconds=1,policy="local_only"),
            E.evaluate_predictions(refs,[prediction(api_calls=1)],duration_seconds=1,policy="always_per_event"),
            E.evaluate_predictions(refs,[prediction(label=None)],duration_seconds=1,policy="adaptive")]
        compare=E.compare_policies(results)
        self.assertEqual(compare["api_call_reduction_fraction"],1)
        self.assertTrue(compare["quality_decline_in_this_replay"])
        self.assertTrue(compare["not_evidence_of_real_api_savings_or_accuracy"])

    def test_outputs_new_unique_runs_preserve_existing_csv(self):
        results=[E.evaluate_predictions([reference(synthetic=True)],[prediction()],duration_seconds=1,
            synthetic=True,policy=policy) for policy in E.POLICIES]
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/"metrics.csv"
            old.write_bytes(b"historical,data\n1,2\n")
            first=E.write_results(results,directory)
            second=E.write_results(results,directory)
            self.assertNotEqual(first,second)
            self.assertEqual(old.read_bytes(),b"historical,data\n1,2\n")
            report=(first/"report.md").read_text(encoding="utf-8")
            self.assertIn("SYNTHETIC",report)
            result=json.loads((first/"evaluation.json").read_text(encoding="utf-8"))
            self.assertEqual(result["cloud_requests"],0)
            self.assertTrue((first/"predictions.csv").exists())

    def test_real_engine_three_policy_replay_is_offline_and_reports_early_abstention(self):
        manifest=E.demo_manifest()
        with patch("socket.socket.connect",side_effect=AssertionError("No network allowed")):
            results=E.replay_manifest(manifest)
        self.assertEqual({result["metrics"]["policy"] for result in results},set(E.POLICIES))
        by_policy={result["metrics"]["policy"]:result for result in results}
        self.assertEqual(by_policy["local_only"]["metrics"]["api_calls"],0)
        self.assertGreater(by_policy["always_per_event"]["metrics"]["api_calls"],0)
        self.assertTrue(all(result["cloud_requests"]==0 for result in results))
        self.assertTrue(all(result["metrics"]["sample_origin"]=="synthetic_mock" for result in results))
        self.assertEqual(by_policy["adaptive"]["event_final_evaluation"]["unit"],"final_observation_of_each_nominated_event")
        self.assertGreaterEqual(by_policy["adaptive"]["metrics"]["unknown_count"],
                                by_policy["adaptive"]["event_final_evaluation"]["metrics"]["unknown_count"])

    def test_reference_classes_and_physical_ids_are_hidden_from_actual_policy_and_provider(self):
        original=E.demo_manifest()
        changed=deepcopy(original)
        for row in changed["observations"]:
            if row["ground_truth"]["object_class"] is not None:
                row["ground_truth"]["object_class"]="unseen-reference-only-class"
                row["ground_truth"]["object_instance_id"]="reference-only-"+row["observation_id"]
        first=E.replay_manifest(original,policies=("adaptive",))[0]
        second=E.replay_manifest(changed,policies=("adaptive",))[0]
        self.assertEqual([(r["prediction_state"],r["predicted_class"],r["api_calls"]) for r in first["predictions"]],
                         [(r["prediction_state"],r["predicted_class"],r["api_calls"]) for r in second["predictions"]])

    def test_manifest_rejects_ai_reference_missing_image_and_bad_hash(self):
        manifest=E.demo_manifest()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"manifest.json"
            path.write_text(json.dumps(manifest),encoding="utf-8")
            with self.assertRaises(ValueError):
                E.load_manifest(path)
            self.assertEqual(E.load_manifest(path,allow_synthetic=True)["sample_origin"],"synthetic")
            manifest["sample_origin"]="human_verified"
            for row in manifest["observations"]:
                row["ground_truth"].update(label_status="HUMAN_VERIFIED",source="human",reviewer="test-reviewer")
            path.write_text(json.dumps(manifest),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"image_path"):
                E.load_manifest(path)
            import cv2
            import numpy as np
            _,pixels=cv2.imencode(".png",np.full((10,10,3),128,dtype=np.uint8))
            image=Path(directory)/"original.png"
            image.write_bytes(pixels.tobytes())
            for row in manifest["observations"]:
                row.update(image_path="original.png",image_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
            path.write_text(json.dumps(manifest),encoding="utf-8")
            loaded=E.load_manifest(path)
            self.assertEqual(loaded["sample_origin"],"human_verified")
            manifest["observations"][0]["image_sha256"]="0"*64
            path.write_text(json.dumps(manifest),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"hash"):
                E.load_manifest(path)

    def test_event_final_keeps_full_reference_pool_for_cache_origin(self):
        refs=[reference("r1"),reference("r2")]
        refs[0].update(timestamp_seconds=0,event_id="one-event")
        refs[1].update(timestamp_seconds=1,event_id="one-event")
        preds=[prediction("r1",api_calls=1,latency_ms=10),
               prediction("r2",cache_reused=True,cache_origin_observation_id="r1")]
        result=E.event_final_evaluation(refs,preds,duration_seconds=2,synthetic=False,policy="adaptive")
        self.assertEqual(result["metrics"]["observation_count"],1)
        self.assertEqual(result["metrics"]["api_calls"],1)
        self.assertEqual(result["metrics"]["cache_reuse_unverifiable_count"],0)
        self.assertEqual(result["metrics"]["mean_latency_ms"],10)


if __name__ == "__main__":
    unittest.main()
