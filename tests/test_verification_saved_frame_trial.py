"""Saved-frame benchmark preparation/replay; synthetic PNGs and fake providers."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import verification_saved_frame_trial as saved


def fixture(root):
    root=Path(root);root.mkdir()
    records=[];pixels={}
    for number in range(1,9):
        image=np.random.default_rng(number).integers(0,256,(30,40,3),dtype=np.uint8);pixels[number]=image
        ok,encoded=cv2.imencode(".png",image);assert ok
        data=encoded.tobytes();name=f"original_{number}.png";(root/name).write_bytes(data)
        source={"session_id":"original-session","frame_id":number,"sample_id":f"original-sample-{number}",
            "timestamp_utc":"2026-12-08T00:00:00Z","image_path":name,
            "image_sha256":hashlib.sha256(data).hexdigest(),"source_frame_sha256":hashlib.sha256(image.tobytes()).hexdigest(),
            "frame_width":40,"frame_height":30,"raw_yolo":{"model_name":"yolo26m.pt","inference_status":"OK",
                "raw_detections":[{"class_name":"bottle","confidence":.99,"bbox_xyxy":[2,2,12,18]}]}}
        source["all_local_detections"]=deepcopy(source["raw_yolo"]["raw_detections"])
        event={**{key:source[key] for key in ("session_id","frame_id","sample_id","timestamp_utc")},
            "request_id":f"original-request-{number}","event_id":f"controlled-slot-{number}","scope":"object",
            "target_bbox_xyxy":[2,2,12,18],"result":{"status":"unknown"}}
        records.append({"source_status":"AVAILABLE","source":source,"event":event,"human_label":"never-send-human-GT"})
    (root/"manifest.json").write_text(json.dumps({"schema_version":"verification_trial_v1","records":records}),encoding="utf-8")
    return pixels


class FakeProvider:
    is_mock=True
    required_reservation_usd=0.
    def __init__(self):self.requests=[]
    def verify(self,request):
        self.requests.append(request)
        return {"status":"unknown","object_class":None,"uncertainty":.8,"model":"synthetic-strong-model",
            "annotation_transport_status":"valid","response_status":"completed","schema_validated":True,
            "observed_objects":[{"object_class":"camera","candidate_class":"camera","uncertainty":.08,
                "visibility":"visible","bbox_xyxy":[2,2,12,18]}],"usage":{"input_tokens":0,"output_tokens":0},
            "is_mock":True,"network_request_attempted":False}


class SavedFrameTrialTests(unittest.TestCase):
    def args(self,prior,output,*options):
        return saved.get_args(["--trial",str(prior),"--output",str(output),*options])

    def test_prepare_validates_eight_sources_without_provider_and_keeps_originals_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"prepared"
            original={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in prior.iterdir()}
            with patch.object(saved,"OpenAIVisionProvider",side_effect=AssertionError("No provider during preparation")):
                result=saved.run(self.args(prior,output))
            plan=json.loads((output/"run_plan.json").read_text())
            self.assertEqual(result["network_requests"],0)
            self.assertEqual(len(plan["sources"]),8)
            self.assertEqual(plan["settings"]["model"],"gpt-6.1-terra")
            self.assertEqual(plan["settings"]["reasoning_effort"],"max")
            self.assertEqual(plan["settings"]["max_output_tokens"],16384)
            self.assertEqual(plan["settings"]["timeout_seconds"],120.)
            self.assertEqual(plan["conservative_provider_reservation_usd"],.114688)
            self.assertEqual(plan["request_cap_usd"],.12)
            self.assertEqual(plan["settings"]["daily_usd"],1.)
            self.assertEqual(original,{path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in prior.iterdir()})
            self.assertEqual(list(output.glob("*.sqlite3")),[])

    def test_mock_replay_uses_same_full_pixels_new_requests_and_unlocalized_offline_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";pixels=fixture(prior);output=Path(temporary)/"experiment"
            original_manifest=(prior/"manifest.json").read_bytes();provider=FakeProvider()
            result=saved.run(self.args(prior,output,"--mode","run"),provider=provider)
            self.assertEqual(len(provider.requests),8)
            self.assertEqual(result["budget"]["day_calls"],8)
            self.assertEqual(result["budget"]["day_cost_usd"],0.)
            trial=Path(result["trial"]["directory"])
            manifest=json.loads((trial/"manifest.json").read_text())
            self.assertEqual(manifest["request_results"],8)
            self.assertEqual(manifest["source_frames_saved"],8)
            for request,record in zip(provider.requests,manifest["records"]):
                number=request["frame_id"]
                np.testing.assert_array_equal(request["image"],pixels[number])
                self.assertEqual(request["image_crop_bbox_xyxy"],[0,0,40,30])
                self.assertEqual(request["sample_id"],f"original-sample-{number}")
                self.assertNotEqual(request["request_id"],f"original-request-{number}")
                transmitted_metadata=json.dumps({key:value for key,value in request.items() if key!="image"})
                self.assertNotIn("bottle",transmitted_metadata)
                self.assertNotIn("never-send-human-GT",transmitted_metadata)
                self.assertEqual(record["event"]["scope"],"whole_frame_offline")
                self.assertFalse(record["event"]["applied_to_current_track"])
                self.assertFalse(record["scope_is_localized_object"])
                self.assertEqual(record["event"]["result"]["observed_objects"][0]["source_bbox_xyxy"],[2.,2.,12.,18.])
                self.assertIn("comparison",record)
            self.assertEqual((prior/"manifest.json").read_bytes(),original_manifest)
            with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--mode","run"),provider=provider)
            self.assertEqual(len(provider.requests),8)

    def test_corrupted_hash_or_path_escape_is_rejected_before_preparation(self):
        for escape in (False,True):
            with self.subTest(escape=escape),tempfile.TemporaryDirectory() as temporary:
                prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"experiment"
                if escape:
                    manifest=json.loads((prior/"manifest.json").read_text())
                    manifest["records"][0]["source"]["image_path"]="../elsewhere.png"
                    (prior/"manifest.json").write_text(json.dumps(manifest))
                else:(prior/"original_1.png").write_bytes(b"tampered")
                with self.assertRaises(ValueError):saved.prepare(prior,output)
                self.assertFalse(output.exists())

    def test_real_run_needs_consent_and_reservation_cannot_exceed_cap(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"experiment";provider=FakeProvider()
            with self.assertRaises(PermissionError):saved.run(self.args(prior,output,"--mode","run","--ai-verification","openai"),provider=provider)
            self.assertFalse(output.exists())
            provider.required_reservation_usd=.114688
            with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--mode","run","--max-request-usd",".10"),provider=provider)
            self.assertEqual(provider.requests,[])
            self.assertEqual(list(output.glob("*.sqlite3")),[])

    def test_astra_legacy_prepared_plan_requires_explicit_profile_and_is_never_rewritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"legacy-astra"
            plan=saved.prepare(prior,output,profile="astra")
            self.assertEqual(plan["settings"]["reasoning_effort"],"high")
            self.assertEqual(plan["settings"]["max_output_tokens"],8192)
            self.assertEqual(plan["conservative_provider_reservation_usd"],.589824)
            plan.pop("profile");plan.pop("request_cap_usd")  # The previously prepared v1 shape.
            path=output/"run_plan.json";path.write_text(json.dumps(plan));original=path.read_bytes()
            with self.assertRaises(ValueError):saved.run(self.args(prior,output))
            result=saved.run(self.args(prior,output,"--profile","astra"))
            self.assertEqual(result["network_requests"],0)
            self.assertEqual(path.read_bytes(),original)

    def test_profile_prices_are_used_and_prepared_cap_cannot_increase(self):
        class TokenUsage(FakeProvider):
            def verify(self,request):
                result=super().verify(request);result["usage"]={"input_tokens":1000,"output_tokens":100};return result
        for profile,expected in (("terra",.0015),("astra",.012)):
            with self.subTest(profile=profile),tempfile.TemporaryDirectory() as temporary:
                prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"experiment"
                saved.run(self.args(prior,output,"--profile",profile,"--mode","run"),provider=TokenUsage())
                metadata=json.loads((output/"run_metadata.json").read_text())
                self.assertEqual(metadata["profile"],profile)
                self.assertEqual(metadata["results"][0]["estimated_cost_usd"],expected)
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"lower-cap"
            saved.prepare(prior,output,profile="terra",max_request_usd=.115)
            with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--max-request-usd",".12"))
            self.assertFalse((output/"provider_results").exists())
        with self.assertRaises(TypeError):saved.PROFILES["terra"]["daily_usd"]=5.
        settings=saved.settings_for_profile("terra");settings["daily_usd"]=5.
        self.assertEqual(saved.settings_for_profile("terra")["daily_usd"],1.)

    def interrupted(self,prior,output,*,age=0):
        saved.prepare(prior,output)
        (output/"provider_results").mkdir()
        cfg=saved.VerificationConfig(max_request_cost_usd=.12,hourly_call_limit=8,daily_call_limit=8,
            hourly_cost_limit_usd=1.,daily_cost_limit_usd=1.,budget_path=str(output/"budget_openai.sqlite3"))
        ledger=saved.BudgetLedger(cfg,is_mock=False)
        stamp=time.time()-age
        self.assertTrue(ledger.reserve("old-timeout",stamp)[0])
        ledger.settle("old-timeout",{"status":"unavailable","usage":None})
        self.assertTrue(ledger.reserve("old-in-flight",stamp+.001)[0]);ledger.close()
        (output/"provider_results"/"old-timeout_provider_result.json").write_text(json.dumps({
            "status":"unavailable","error_code":"network_error","usage":None}))
        archive=output/"verification_trial_previous";archive.mkdir()
        (archive/"manifest.json").write_text('{"closed":false,"records":[]}')

    def test_explicit_resume_preserves_two_unknown_reservations_and_calls_only_six_unattempted_sources(self):
        class Recover(FakeProvider):
            is_mock=False
            required_reservation_usd=.114688
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"interrupted"
            self.interrupted(prior,output,age=90000)  # Lifetime cap survives rolling-window expiry.
            plan=(output/"run_plan.json").read_bytes()
            old_result=(output/"provider_results"/"old-timeout_provider_result.json").read_bytes()
            old_manifest=(output/"verification_trial_previous"/"manifest.json").read_bytes()
            provider=Recover()
            args=self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision","--resume","--offline-timeout","600")
            result=saved.run(args,provider=provider)
            self.assertEqual([request["frame_id"] for request in provider.requests],[3,4,5,6,7,8])
            self.assertEqual(result["lifetime_started_calls"],8)
            self.assertAlmostEqual(result["lifetime_cost_or_reservations_usd"],.24)
            metadata=json.loads(Path(result["metadata_path"]).read_text())
            self.assertEqual(len(metadata["results"]),8)
            self.assertEqual(metadata["results"][0]["ledger_cost_or_reservation_usd"],.12)
            self.assertFalse(metadata["results"][0]["actual_cost_known"])
            self.assertEqual(metadata["results"][1]["status"],"RESULT_MISSING")
            self.assertEqual(metadata["results"][1]["ledger_status"],"reserved")
            self.assertEqual(metadata["effective_offline_timeout_seconds"],600.)
            self.assertEqual(metadata["remaining_authorized_calls"],0)
            self.assertEqual((output/"run_plan.json").read_bytes(),plan)
            self.assertEqual((output/"provider_results"/"old-timeout_provider_result.json").read_bytes(),old_result)
            self.assertEqual((output/"verification_trial_previous"/"manifest.json").read_bytes(),old_manifest)

    def test_recovery_stops_after_first_new_timeout_and_preserves_metadata_on_later_resume(self):
        class Timeout(FakeProvider):
            is_mock=False
            required_reservation_usd=.114688
            def verify(self,request):
                self.requests.append(request)
                return {"status":"unavailable","error_code":"request_timeout","usage":None}
        class Recover(FakeProvider):
            is_mock=False
            required_reservation_usd=.114688
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"interrupted"
            self.interrupted(prior,output)
            args=self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision","--resume")
            provider=Timeout();first=saved.run(args,provider=provider)
            self.assertEqual([request["frame_id"] for request in provider.requests],[3])
            self.assertEqual(first["lifetime_started_calls"],3)
            self.assertAlmostEqual(first["lifetime_cost_or_reservations_usd"],.36)
            metadata=Path(first["metadata_path"]);original=metadata.read_bytes()
            provider=Recover();second=saved.run(args,provider=provider)
            self.assertEqual([request["frame_id"] for request in provider.requests],[4,5,6,7,8])
            self.assertEqual(second["lifetime_started_calls"],8)
            self.assertNotEqual(first["metadata_path"],second["metadata_path"])
            self.assertEqual(metadata.read_bytes(),original)

    def test_explicit_bounded_reallocation_preserves_plan_budget_and_skips_three_attempted_sources(self):
        class Recover(FakeProvider):
            is_mock=False
            required_reservation_usd=.2048
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"interrupted"
            self.interrupted(prior,output)
            cfg=saved.VerificationConfig(max_request_cost_usd=.12,budget_path=str(output/"budget_openai.sqlite3"))
            ledger=saved.BudgetLedger(cfg,is_mock=False)
            self.assertTrue(ledger.reserve("old-reasoning-exhausted",time.time()+.01)[0])
            ledger.settle("old-reasoning-exhausted",{"status":"unknown","estimated_cost_usd":.083095});ledger.close()
            source=json.loads((output/"run_plan.json").read_text())["sources"][2]
            (output/"provider_results"/"old-reasoning-exhausted_source_provenance.json").write_text(json.dumps(source))
            (output/"provider_results"/"old-reasoning-exhausted_provider_result.json").write_text(json.dumps({
                "status":"unknown","reason":"incomplete_response","usage":{"input_tokens":1175,"output_tokens":16384,
                    "input_tokens_details":{"cache_write_tokens":1172}}}))
            original_plan=(output/"run_plan.json").read_bytes();provider=Recover()
            args=self.args(prior,output,"--mode","run","--ai-verification","openai","--allow-cloud-vision","--resume",
                "--offline-timeout","600","--offline-max-output-tokens","32768","--reallocate-within-total-cap","--max-new-calls","1")
            with patch.object(saved,"OpenAIVisionProvider",return_value=provider) as factory:
                result=saved.run(args)
            self.assertEqual([request["frame_id"] for request in provider.requests],[4])
            self.assertEqual(factory.call_args.kwargs["max_output_tokens"],32768)
            self.assertEqual(factory.call_args.kwargs["reasoning_effort"],"max")
            self.assertEqual(factory.call_args.kwargs["timeout"],600.)
            metadata=json.loads(Path(result["metadata_path"]).read_text())
            self.assertTrue(metadata["bounded_token_reallocation"])
            self.assertEqual(metadata["effective_settings"]["max_output_tokens"],32768)
            self.assertEqual(metadata["effective_settings"]["max_request_usd"],.21)
            self.assertEqual(metadata["effective_settings"]["input_reservation_factor"],1.25)
            self.assertEqual(metadata["conservative_provider_reservation_usd"],.2048)
            self.assertEqual(metadata["effective_settings"]["max_calls"],8)
            self.assertEqual(metadata["effective_settings"]["daily_usd"],1.)
            self.assertEqual(metadata["settings"]["max_output_tokens"],16384)
            self.assertEqual(metadata["lifetime_started_calls"],4)
            self.assertAlmostEqual(metadata["lifetime_cost_or_reservations_usd"],.323388)
            self.assertAlmostEqual(metadata["results"][2]["ledger_cost_or_reservation_usd"],.083095)
            self.assertAlmostEqual(metadata["results"][2]["budget_charge_usd"],.083388)
            self.assertEqual((output/"run_plan.json").read_bytes(),original_plan)

    def test_token_reallocation_requires_pairing_terra_and_bounded_cap(self):
        cases=(("--offline-max-output-tokens","32768"),
               ("--reallocate-within-total-cap",),
               ("--offline-max-output-tokens","32769","--reallocate-within-total-cap"),
               ("--offline-max-output-tokens","32768","--reallocate-within-total-cap","--max-request-usd",".22"),
               ("--offline-max-output-tokens","32768","--reallocate-within-total-cap","--profile","astra"))
        for options in cases:
            with self.subTest(options=options),tempfile.TemporaryDirectory() as temporary:
                prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"experiment"
                saved.prepare(prior,output,profile="astra" if "astra" in options else "terra")
                provider=FakeProvider()
                with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--mode","run",*options),provider=provider)
                self.assertEqual(provider.requests,[])
                self.assertFalse((output/"provider_results").exists())

    def test_sol_max_prepares_same_four_sources_and_validates_all_eight_without_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"sol-plan"
            original=(prior/"manifest.json").read_bytes()
            with patch.object(saved,"OpenAIVisionProvider",side_effect=AssertionError("Preparation cannot instantiate cloud provider")):
                result=saved.run(self.args(prior,output,"--profile","sol","--source-ids","D","E","F","G"))
            plan=json.loads((output/"run_plan.json").read_text())
            self.assertEqual(result["network_requests"],0)
            self.assertEqual(len(plan["sources"]),8)
            self.assertEqual(plan["selected_source_ids"],["D","E","F","G"])
            self.assertEqual([item["frame_id"] for item in plan["selected_sources"]],[4,5,6,7])
            self.assertEqual(plan["settings"]["model"],"gpt-6.2-sol")
            self.assertEqual(plan["settings"]["reasoning_effort"],"max")
            self.assertEqual(plan["settings"]["max_output_tokens"],32768)
            self.assertEqual(plan["settings"]["timeout_seconds"],600.)
            self.assertEqual(plan["settings"]["max_calls"],4)
            self.assertEqual(plan["settings"]["daily_usd"],2.)
            self.assertEqual(plan["request_cap_usd"],.42)
            self.assertEqual(plan["conservative_provider_reservation_usd"],.4096)
            self.assertEqual((prior/"manifest.json").read_bytes(),original)
            (prior/"original_1.png").write_bytes(b"tampered non-selected image")
            with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--profile","sol"))

    def test_sol_replay_only_planned_four_same_pixels_with_provenance_and_no_implicit_cloud(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";pixels=fixture(prior);output=Path(temporary)/"sol-run";provider=FakeProvider()
            args=self.args(prior,output,"--profile","sol","--mode","run","--source-ids","D","E","F","G")
            result=saved.run(args,provider=provider)
            self.assertEqual([request["frame_id"] for request in provider.requests],[4,5,6,7])
            self.assertEqual([request["source_id"] for request in provider.requests],["D","E","F","G"])
            self.assertEqual(result["lifetime_started_calls"],4)
            self.assertEqual(result["budget"]["day_calls"],4)
            for request in provider.requests:
                np.testing.assert_array_equal(request["image"],pixels[request["frame_id"]])
                provenance=json.loads((output/"provider_results"/(request["request_id"]+"_source_provenance.json")).read_text())
                self.assertEqual(provenance["source_id"],request["source_id"])
                self.assertEqual(provenance["selected_source_ids"],["D","E","F","G"])
            self.assertAlmostEqual(saved._usage_cost({"input_tokens":1000,"output_tokens":100,
                "input_tokens_details":{"cache_write_tokens":500}},saved.settings_for_profile("sol")),.00325)
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"sol-locked"
            with self.assertRaises(PermissionError):saved.run(self.args(prior,output,"--profile","sol","--mode","run","--ai-verification","openai"),provider=FakeProvider())
            self.assertFalse(output.exists())

    def test_sol_recovery_fallback_uses_selected_origins_and_profile_bounds_cannot_expand(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"sol-resume"
            saved.prepare(prior,output,profile="sol")
            (output/"provider_results").mkdir()
            cfg=saved.VerificationConfig(max_request_cost_usd=.42,budget_path=str(output/"budget_mock.sqlite3"))
            ledger=saved.BudgetLedger(cfg,is_mock=True);ledger.reserve("old-sol-D",time.time());ledger.close()
            provider=FakeProvider()
            result=saved.run(self.args(prior,output,"--profile","sol","--mode","run","--resume"),provider=provider)
            self.assertEqual([request["frame_id"] for request in provider.requests],[5,6,7])
            metadata=json.loads(Path(result["metadata_path"]).read_text())
            self.assertEqual(metadata["results"][0]["source_id"],"D")
            self.assertEqual(metadata["results"][0]["frame_id"],4)
            self.assertEqual(metadata["lifetime_started_calls"],4)
        for options in (("--max-request-usd",".43"),("--max-new-calls","5"),
                        ("--source-ids","A","B","C","D"),
                        ("--offline-max-output-tokens","32768","--reallocate-within-total-cap")):
            with self.subTest(options=options),tempfile.TemporaryDirectory() as temporary:
                prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"sol-invalid";provider=FakeProvider()
                with self.assertRaises(ValueError):saved.run(self.args(prior,output,"--profile","sol","--mode","run",*options),provider=provider)
                self.assertEqual(provider.requests,[])

    def test_parallel_remaining_sol_sources_keep_transport_files_and_origins_correct_when_reordered(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";pixels=fixture(prior);output=Path(temporary)/"parallel-sol"
            first=self.args(prior,output,"--profile","sol","--mode","run","--ai-verification","openai","--allow-cloud-vision","--max-new-calls","1")
            saved.run(first,provider=FakeProvider())  # D is complete before E/F/G admission.
            barrier=threading.Barrier(3);finished=[]
            def post(payload,key,*,timeout):
                letter=payload["input"][0]["content"][0]["text"]
                db=sqlite3.connect(str(output/"budget_openai.sqlite3"))
                try:self.assertEqual(db.execute("SELECT COUNT(*) FROM requests").fetchone()[0],4)
                finally:db.close()
                barrier.wait(timeout=2)
                time.sleep({"E":.08,"F":.04,"G":0}[letter])
                finished.append(letter)
                return {"echo_source":letter,"status":"completed"}
            class TransportProvider(FakeProvider):
                def __init__(self,transport):super().__init__();self.transport=transport
                def verify(self,request):
                    result=super().verify(request)
                    self_outer.assertFalse(request["image"].flags.writeable)
                    self.transport({"input":[{"content":[{"type":"input_text","text":request["source_id"]},
                        {"type":"input_image","image_url":"data:image/png;base64,fixture-private"}]}]},"fixture-not-real",timeout=600)
                    return result
            self_outer=self;created=[]
            def factory(**kwargs):
                provider=TransportProvider(kwargs["transport"]);created.append(provider);return provider
            args=self.args(prior,output,"--profile","sol","--mode","run","--ai-verification","openai","--allow-cloud-vision",
                "--resume","--max-new-calls","3","--max-concurrent","3")
            with patch.object(saved,"OpenAIVisionProvider",side_effect=factory),patch("data_collection.Camera.ai_pose_client.post_response",side_effect=post):
                result=saved.run(args)
            self.assertEqual(finished,["G","F","E"])
            self.assertEqual({request["source_id"] for request in created[0].requests},{"E","F","G"})
            self.assertEqual(result["lifetime_started_calls"],4)
            manifest=json.loads((Path(result["trial"]["directory"])/"manifest.json").read_text())
            self.assertEqual([record["event"]["source_id"] for record in manifest["records"]],["G","F","E"])
            for request in created[0].requests:
                np.testing.assert_array_equal(request["image"],pixels[request["frame_id"]])
                name=request["request_id"]
                source=json.loads((output/"provider_results"/(name+"_source_provenance.json")).read_text())
                metadata=json.loads((output/"provider_results"/(name+"_request_metadata.json")).read_text())
                raw=json.loads((output/"provider_results"/(name+"_raw_api_response.json")).read_text())
                self.assertEqual(metadata["input"][0]["content"][0]["text"],source["source_id"])
                self.assertEqual(raw["echo_source"],source["source_id"])
                self.assertNotIn("fixture-private",json.dumps(metadata))

    def test_parallel_batch_failure_is_fully_collected_then_prevents_next_batch(self):
        barrier=threading.Barrier(3);lock=threading.Lock()
        class BatchFailure(FakeProvider):
            active=0
            def verify(self,request):
                with lock:self.active+=1
                try:
                    result=super().verify(request);barrier.wait(timeout=2)
                    if request["source_id"]=="A":return {"status":"unavailable","error_code":"request_timeout","usage":None}
                    time.sleep(.03);return result
                finally:
                    with lock:self.active-=1
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"parallel-failure";provider=BatchFailure()
            result=saved.run(self.args(prior,output,"--mode","run","--max-concurrent","3"),provider=provider)
            self.assertEqual(len(provider.requests),3)
            self.assertEqual(provider.active,0)
            self.assertEqual(result["lifetime_started_calls"],3)
            metadata=json.loads(Path(result["metadata_path"]).read_text())
            self.assertEqual(len(metadata["new_results"]),3)
            self.assertEqual(metadata["max_concurrent"],3)
            db=sqlite3.connect(str(output/"execution_lock.sqlite3"),timeout=0)
            try:db.execute("BEGIN EXCLUSIVE")
            finally:db.close()

    def test_parallel_dispatch_cannot_exceed_budget_and_default_stays_serial(self):
        with tempfile.TemporaryDirectory() as temporary:
            prior=Path(temporary)/"prior";fixture(prior);output=Path(temporary)/"spent-sol"
            saved.prepare(prior,output,profile="sol");(output/"provider_results").mkdir()
            cfg=saved.VerificationConfig(max_request_cost_usd=.42,budget_path=str(output/"budget_mock.sqlite3"))
            ledger=saved.BudgetLedger(cfg,is_mock=False);ledger.reserve("spent-D",time.time())
            ledger.settle("spent-D",{"status":"unknown","estimated_cost_usd":1.95});ledger.close()
            provider=FakeProvider()
            args=self.args(prior,output,"--profile","sol","--mode","run","--resume","--max-concurrent","3")
            result=saved.run(args,provider=provider)
            self.assertEqual(provider.requests,[])
            self.assertEqual(result["lifetime_started_calls"],1)
            self.assertAlmostEqual(result["lifetime_cost_or_reservations_usd"],1.95)
            self.assertEqual(self.args(prior,output).max_concurrent,1)


if __name__=="__main__":unittest.main()
