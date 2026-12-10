"""Isolated three-round wiring: synthetic pixels, no model/API/mic/camera."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import camera_closed_loop_benchmark as trial
from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.verification_engine import VerificationConfig


class Reader(trial._SyntheticReader):
    def __init__(self,fail_first=False):super().__init__();self.fail_first=fail_first
    def read(self,timeout=.05):
        if self.fail_first:
            self.fail_first=False
            return {"frame":None,"timestamp_utc":trial._stamp(),"error":"simulated_disconnect"}
        packet=super().read(timeout);packet["sequence"]=self.index
        return packet


class LazyRealEngineBudgetTests(unittest.TestCase):
    def test_absolute_ledger_installs_before_real_engine_lazy_initialisation(self):
        from data_collection.Camera.verification_engine import AdaptiveVerificationEngine
        with tempfile.TemporaryDirectory() as directory:
            provider=SimpleNamespace(is_mock=False)
            engine=AdaptiveVerificationEngine(VerificationConfig(budget_path=str(Path(directory)/"budget.sqlite3")),provider)
            self.assertIsNone(engine._ledger)
            trial._absolute_budget(SimpleNamespace(engine=engine),"openai")
            self.assertIsInstance(engine._ledger,trial.AbsoluteExperimentBudgetLedger)
            self.assertIsNone(engine._executor)
            self.assertEqual(engine._ledger.snapshot(time.time())["total_calls"],0)
            engine.close()


class Runtime:
    def __init__(self,args,context):
        self.args=args;self.context=context;self.calls=[];self.closed=False;self.resets=[]
    def process(self,frame,meta,full,pose,motion,hand):
        self.calls.append({"meta":deepcopy(meta),"frame":frame.copy(),"full":deepcopy(full),"hand":deepcopy(hand)})
        if len(self.calls)==1:
            return {"status":"PENDING","events":[],"operational_policy":"local_then_ai","objects":[]}
        # The injected verifier adopts a new label only for the CURRENT source;
        # its eventual close event intentionally refers to the older frame.
        return {"status":"OK","events":[],"objects":[],"current_predictions":{
            **{key:meta[key] for key in ("session_id","frame_id","sample_id","source_frame_sha256")},
            "effective_predictions":[{"class_name":"camera","bbox_xyxy":[20,20,50,65],"source":"ai_cache","accepted":True}]}}
    def reset(self,reason):self.resets.append(reason)
    def close(self):
        self.closed=True
        return [{"event_type":"SIMULATED_late_ai_answer","frame_id":self.calls[0]["meta"]["frame_id"]}] if self.calls else []


class Broker(trial._SyntheticBroker):
    def __init__(self,runtime,*,quiescent=True):
        self.runtime=runtime;self.quiescent=quiescent;self.waited=False;self.closed=False;self._events=[]
    def observe(self,frame,meta,*args):
        self._events.append({"event_type":"SIMULATED_class_feedback_only","frame_id":meta["frame_id"],
            "label_verified":True,"bbox_verified":False,"training_eligible":False})
    def drain_events(self):values=self._events;self._events=[];return values
    def close(self):self.closed=True;return self.drain_events()
    def wait_for_idle(self,timeout=45.):
        self.waited=True
        return {"quiescent":self.quiescent,"worker_jobs":0 if self.quiescent else 1,"audio_reserved":not self.quiescent}


class Pair(trial._SyntheticPair):
    def __init__(self,context):super().__init__(context);self.calls=[];self.resets=[];self.closed=False
    def infer(self,frame,meta):
        self.calls.append((frame.copy(),deepcopy(meta)))
        result=super().infer(frame,meta)
        if self.context["enhanced_sha256"]!=self.context["baseline_sha256"]:
            result["full_frame"]["candidate"]["raw_detections"][0]["class_name"]="camera"
        result["same_source_frame_sha256"]=trial._sha(frame)
        return result
    def reset(self,reason):self.resets.append(reason)
    def close(self):self.closed=True


class Learner:
    def __init__(self,root,baseline,*,adopt=False,delay=0.):
        self.root=root;self.baseline=baseline;self.adopt=adopt;self.delay=delay;self.calls=[]
    def run_boundary(self,record,reviews,**kwargs):
        self.calls.append((deepcopy(record),list(reviews),kwargs))
        if self.delay:time.sleep(self.delay)
        if not self.adopt or len(self.calls)!=1:return trial._skip_learning("SIMULATED_no_new_full_human_box_reviews")
        directory=self.root/"simulated_candidate";directory.mkdir()
        weights=directory/"fixture.pt";weights.write_bytes(b"SIMULATED_WEIGHT_BYTES_NOT_A_REAL_MODEL")
        manifest=directory/"candidate_manifest.json"
        manifest.write_text(json.dumps({"schema_version":"camera_simulated_candidate_v1","simulation":True,
            "training_started":True,"training_completed":True,"baseline_manifest":self.baseline["manifest_path"],
            "baseline_weights_modified":False,"parent_model_sha256":self.baseline["sha256"],
            "candidate_model_path":str(weights),"candidate_model_sha256":hashlib.sha256(weights.read_bytes()).hexdigest()}),encoding="utf-8")
        return {"status":"ACCEPTED","accepted":True,"candidate_manifest":str(manifest),
            "training_started":True,"training_completed":True,"reason":"SIMULATED_TEST_FIXTURE_NOT_REAL_TRAINING"}


class ClosedLoopTests(unittest.TestCase):
    def options(self,root,*extra):
        source=root/"synthetic_source.pt";source.write_bytes(b"SYNTHETIC_BASELINE_NOT_REAL_MODEL")
        baseline=freeze_baseline(source,root/"versions")
        opts=trial.get_args(["--baseline-manifest",baseline["manifest_path"],"--output-root",str(root/"rounds"),
            "--mock-smoke","--frames-per-round","2",*extra])
        return opts,baseline

    def run_fixture(self,root,*,adopt=False,fail_first=False,quiescent=True,ui=None,delay=0.):
        opts,baseline=self.options(root);coordinator,_=trial.prepare_experiment(opts)
        reader=Reader(fail_first);pairs=[];runtimes=[];brokers=[]
        def pair(ctx):value=Pair(ctx);pairs.append(value);return value
        def runtime(args,ctx):value=Runtime(args,ctx);runtimes.append(value);return value
        def broker(args,ctx,runtime):value=Broker(runtime,quiescent=quiescent);brokers.append(value);return value
        learner=Learner(root,baseline,adopt=adopt,delay=delay)
        result=trial.run_closed_loop(opts,coordinator=coordinator,reader=reader,pair_factory=pair,
            runtime_factory=runtime,broker_factory=broker,learner=learner,ui=ui)
        return result,coordinator,reader,pairs,runtimes,brokers,learner,baseline

    def test_preparation_does_not_open_devices_load_models_read_keys_or_train(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);opts,baseline=self.options(root);opts.mock_smoke=False
            with patch.object(trial,"_default_reader",side_effect=AssertionError("camera")), \
                    patch.object(trial,"_default_pair_factory",side_effect=AssertionError("model")), \
                    patch("data_collection.Camera.ai_pose_client.load_api_key",side_effect=AssertionError("credential")):
                coordinator,plan=trial.prepare_experiment(opts)
            self.assertEqual(coordinator.state,"READY");self.assertEqual(plan["api_calls"],0)
            self.assertFalse(plan["camera_opened"]);self.assertFalse(plan["model_loaded"])
            self.assertFalse(plan["training_images_separate_opt_in"]);self.assertIsNone(plan["accuracy"])
            self.assertFalse(list(coordinator.directory.rglob("*.avi")))
            self.assertFalse(list(coordinator.directory.rglob("*.png")))

    def test_three_rounds_share_pixels_ledger_memory_and_v0_update_only_at_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,coordinator,reader,pairs,runtimes,brokers,learner,baseline=self.run_fixture(Path(tmp),adopt=True)
            self.assertEqual(result["state"],"FINISHED");self.assertEqual(len(pairs),3);self.assertTrue(reader.closed)
            self.assertEqual({pair.context["baseline_sha256"] for pair in pairs},{baseline["sha256"]})
            self.assertEqual(pairs[0].context["enhanced_sha256"],baseline["sha256"])
            self.assertNotEqual(pairs[1].context["enhanced_sha256"],baseline["sha256"])
            self.assertEqual(pairs[1].context["enhanced_sha256"],pairs[2].context["enhanced_sha256"])
            self.assertEqual(len({run.args.verification_dir for run in runtimes}),1)
            self.assertEqual(len({run.args.ai_discovery_memory_dir for run in runtimes}),1)
            self.assertTrue(all(pair.closed for pair in pairs));self.assertTrue(all(run.closed for run in runtimes))
            self.assertTrue(all(broker.waited and broker.closed for broker in brokers))
            for pair,run in zip(pairs,runtimes):
                for (pixels,meta),seen in zip(pair.calls,run.calls):
                    np.testing.assert_array_equal(pixels,seen["frame"])
                    self.assertEqual(meta,seen["meta"])
                    self.assertEqual(trial._sha(pixels),meta["source_frame_sha256"])
            self.assertTrue(all(not call[2]["execute"] for call in learner.calls))
            self.assertIsNone(result["accuracy"])
            self.assertFalse(list(coordinator.directory.rglob("*.avi")))
            self.assertFalse(list(coordinator.directory.rglob("*.png")))

    def test_pending_adopts_current_local_late_answers_never_rewrite_prior_rows_and_feedback_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,coordinator,reader,pairs,runtimes,brokers,learner,baseline=self.run_fixture(Path(tmp))
            for run in runtimes:
                directory=Path(run.context["directory"])
                rows=[json.loads(line) for line in (directory/"raw_closed_loop_observations.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows),2)
                self.assertEqual(rows[0]["enhanced_predictions"][0]["source"],"local")
                self.assertEqual(rows[0]["enhanced_predictions"][0]["class_name"],"bottle")
                self.assertEqual(rows[1]["enhanced_predictions"][0]["source"],"ai_cache")
                self.assertEqual(rows[1]["enhanced_predictions"][0]["class_name"],"camera")
                self.assertTrue(all(row["baseline_predictions"][0]["class_name"]=="bottle" for row in rows))
                self.assertEqual(rows[0]["feedback_events"][0]["event_type"],"SIMULATED_class_feedback_only")
                self.assertFalse(rows[0]["feedback_events"][0]["training_eligible"])
                self.assertIn("source_frame_age_ms",rows[0]);self.assertIn("actual_processed_fps",rows[0])
                late=json.loads((directory/"late_verification_events.json").read_text(encoding="utf-8"))
                self.assertFalse(late["applied_to_past_observations"])
                self.assertEqual(late["events"][0]["frame_id"],rows[0]["frame_id"])
                self.assertEqual((directory/"closed_loop_observations.csv").read_text(encoding="utf-8-sig").count("session_id,frame_id,sample_id"),1)
            self.assertTrue(all(not call[1] for call in learner.calls))
            self.assertTrue(all(not row["accepted"] for row in result["round_table"]))

    def test_camera_failure_resets_pair_and_runtime_and_is_not_saved_as_empty_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,coordinator,reader,pairs,runtimes,brokers,learner,baseline=self.run_fixture(Path(tmp),fail_first=True)
            self.assertEqual(pairs[0].resets,["CAMERA_DISCONNECTED"])
            self.assertEqual(runtimes[0].resets,["CAMERA_DISCONNECTED"])
            event=json.loads((Path(runtimes[0].context["directory"])/"capture_events.jsonl").read_text(encoding="utf-8"))
            self.assertTrue(event["failure_is_not_empty_detection"]);self.assertFalse(event["inference_ran"])
            self.assertEqual(len(runtimes[0].calls),2)

    def test_unresolved_voice_shutdown_aborts_without_training_or_starting_next_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            result,coordinator,reader,pairs,runtimes,brokers,learner,baseline=self.run_fixture(Path(tmp),quiescent=False)
            self.assertEqual(result["state"],"CANCELLED");self.assertEqual(len(runtimes),1)
            self.assertFalse(learner.calls);self.assertTrue(reader.closed);self.assertTrue(runtimes[0].closed)
            state=json.loads((Path(runtimes[0].context["directory"])/"feedback_shutdown_unavailable.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"],"ABORTED_NO_NEXT_ROUND_OR_TRAINING")

    def test_learning_worker_does_not_block_preview_and_user_stop_prevents_next_round(self):
        phases=[]
        def ui(view,status):
            phases.append(status["phase"])
            return status["phase"]!="LEARNING"
        with tempfile.TemporaryDirectory() as tmp,patch.object(trial,"_view",return_value=np.zeros((4,4,3),np.uint8)):
            result,coordinator,reader,pairs,runtimes,brokers,learner,baseline=self.run_fixture(Path(tmp),ui=ui,delay=.12,adopt=True)
            self.assertIn("RECORDING",phases);self.assertIn("LEARNING",phases)
            self.assertEqual(result["state"],"CANCELLED");self.assertEqual(len(pairs),1)
            self.assertTrue(reader.closed);self.assertEqual(coordinator.current_enhanced["sha256"],baseline["sha256"])

    def test_total_call_and_cost_reservations_survive_round_reopen_and_24_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=VerificationConfig(budget_path=str(Path(tmp)/"shared.sqlite3"),hourly_call_limit=2,daily_call_limit=2,
                hourly_cost_limit_usd=.25,daily_cost_limit_usd=.25,max_request_cost_usd=.10)
            ledger=trial.AbsoluteExperimentBudgetLedger(config,is_mock=False)
            self.assertTrue(ledger.reserve("one",100.)[0]);ledger.settle("one",{"status":"timeout"})
            ledger.close()
            ledger=trial.AbsoluteExperimentBudgetLedger(config,is_mock=False)
            self.assertTrue(ledger.reserve("two",100.+172800)[0])
            accepted,reason=ledger.reserve("three",100.+259200)
            self.assertFalse(accepted);self.assertIn("call_limit",reason)
            state=ledger.snapshot(100.+259200)
            self.assertEqual(state["total_calls"],2);self.assertAlmostEqual(state["total_cost_usd"],.20)
            self.assertEqual(state["window_policy"],"entire_experiment_no_time_reset");ledger.close()
            config.hourly_call_limit=config.daily_call_limit=5
            ledger=trial.AbsoluteExperimentBudgetLedger(config,is_mock=False)
            self.assertEqual(ledger.reserve("cost",100.+345600),(False,"hourly_cost_limit"));ledger.close()

    def test_shared_budget_has_no_four_call_round_quota_and_never_resets_total(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);options,baseline=self.options(root)
            contexts=[];arguments=[];ledger_path=root/"shared_budget.sqlite3"
            for number in (1,2,3):
                context={"round_number":number,"round_id":str(number),"enhanced_model_path":baseline["model_path"],
                    "verification_root":str(root/"verification"),"memory_root":str(root/"memory"),"budget_config":{}}
                arguments.append(trial._runtime_args(options,context));contexts.append(context)
            self.assertEqual([value.verification_hourly_calls for value in arguments],[12,12,12])
            self.assertEqual([value.verification_daily_calls for value in arguments],[12,12,12])
            self.assertEqual([value.verification_hourly_usd for value in arguments],[3.,3.,3.])
            self.assertEqual([value.verification_daily_usd for value in arguments],[3.,3.,3.])
            self.assertEqual(len({value.verification_dir for value in arguments}),1)
            self.assertTrue(all(not context["round_admission_caps"]["ledger_reset"] for context in contexts))
            self.assertEqual(contexts[1]["budget_config"]["round_cumulative_admission"]["cumulative_call_limit"],12)
            self.assertTrue(all(context['round_admission_caps']['per_round_call_limit'] is None for context in contexts))
            count=0
            for number,value in enumerate(arguments,1):
                config=VerificationConfig(budget_path=str(ledger_path),hourly_call_limit=value.verification_hourly_calls,
                    daily_call_limit=value.verification_daily_calls,hourly_cost_limit_usd=value.verification_hourly_usd,
                    daily_cost_limit_usd=value.verification_daily_usd,max_request_cost_usd=.25)
                ledger=trial.AbsoluteExperimentBudgetLedger(config,is_mock=False)
                # R1 may use a fifth/sixth event, R2 a different number; only
                # the experiment-total count/cost constrains the third round.
                allowed=(6,5,1)[number-1]
                for offset in range(allowed):
                    self.assertTrue(ledger.reserve(f"r{number}-{offset}",100.+number*172800)[0]);count+=1
                state=ledger.snapshot(100.+number*172800)
                self.assertEqual(state["total_calls"],count)
                self.assertAlmostEqual(state["total_cost_usd"],count*.25)
                if number==3:self.assertFalse(ledger.reserve(f"blocked-{number}",100.+number*172800)[0])
                ledger.close()
            self.assertEqual(count,12)
            coordinator,plan=trial.prepare_experiment(options)
            self.assertEqual([caps["cumulative_call_limit"] for caps in plan["round_cumulative_admission_caps"]],[12,12,12])
            self.assertEqual([caps["cumulative_cost_limit_usd"] for caps in plan["round_cumulative_admission_caps"]],[3.,3.,3.])

    def test_shared_budget_is_configurable_instead_of_hard_coded_four_per_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            options,_=self.options(Path(tmp),'--vision-calls','31','--vision-usd','2.5')
            for number in range(1,4):
                caps=trial._round_admission_caps(options,number)
                self.assertEqual(caps['cumulative_call_limit'],31)
                self.assertEqual(caps['cumulative_cost_limit_usd'],2.5)
                self.assertFalse(caps['ledger_reset'])

    def test_voice_energy_calibration_is_explicit_bounded_and_reaches_existing_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);options,baseline=self.options(root)
            self.assertEqual(options.voice_energy_threshold,.012)
            options.voice_energy_threshold=.002
            context={"round_number":1,"round_id":"one","enhanced_model_path":baseline["model_path"],
                "verification_root":str(root/"verification"),"memory_root":str(root/"memory")}
            runtime=trial._runtime_args(options,context)
            self.assertEqual(runtime.voice_energy_threshold,.002)
            coordinator,plan=trial.prepare_experiment(options)
            self.assertEqual(plan["voice_energy_threshold"],.002)
            for value in ("0","0.0001","0.1","nan","inf"):
                with self.subTest(value=value),patch("sys.stderr",new=io.StringIO()),self.assertRaises(SystemExit):
                    trial.get_args(["--baseline-manifest",baseline["manifest_path"],"--voice-energy-threshold",value])

    def test_paid_opt_in_audio_training_and_price_gates_are_independent(self):
        base=["--baseline-manifest","unused.json"]
        invalid=(["--execute","--backend","openai"],
            ["--execute","--backend","openai","--allow-cloud-vision"],
            ["--allow-cloud-audio"],["--execute-training"],["--record-capture-video"],
            ["--vision-calls","1001"],["--vision-calls","-1"],["--vision-usd","3.01"])
        for extra in invalid:
            with self.subTest(flags=extra),patch("sys.stderr",new=io.StringIO()),self.assertRaises(SystemExit):
                trial.get_args(base+extra)
        valid=trial.get_args(base+["--execute","--backend","openai","--allow-cloud-vision",
            "--input-usd-per-million","1.25","--output-usd-per-million","5"])
        self.assertFalse(valid.allow_cloud_audio);self.assertFalse(valid.allow_training_images)
        self.assertFalse(valid.execute_training);self.assertFalse(valid.local_voice_feedback)

    def test_capture_router_records_publications_not_only_inference_and_detaches_between_rounds(self):
        made=[]
        class Recorder:
            def __init__(self,path,session,**kwargs):self.session=session;self.packets=[];self.closed=False;made.append(self)
            def submit(self,packet):self.packets.append(deepcopy(packet));return True
            def close(self,timeout):self.closed=True;return {"enabled":True,"received_packets":len(self.packets),"queue_dropped_frames":0}
        router=trial._CaptureVideoRouter(Recorder)
        self.assertFalse(router.submit({"sequence":0}))
        router.begin("unused","one")
        for number in range(5):router.submit({"sequence":number})
        self.assertEqual(router.stop()["received_packets"],5)
        self.assertFalse(router.submit({"sequence":6}))
        router.begin("unused","two");router.submit({"sequence":7});router.stop()
        self.assertEqual([len(recorder.packets) for recorder in made],[5,1])
        self.assertTrue(all(recorder.closed for recorder in made))

    def test_both_media_sources_reuse_existing_recorder_and_share_exact_observation(self):
        made=[]
        class Recorder:
            def __init__(self,path,**kwargs):self.kwargs=kwargs;self.calls=[];made.append(self)
            def observe(self,*args,**kwargs):self.calls.append((args,kwargs))
            def close(self):return {"observed":len(self.calls)}
        options=SimpleNamespace(video_source="both",record_video=True,snapshot_interval=5.)
        with patch("data_collection.Camera.camera_test_media.CameraTestMediaRecorder",Recorder):
            media=trial._RoundMedia("unused",options)
            frame=np.zeros((4,6,3),np.uint8);view=np.zeros((8,12,3),np.uint8)
            meta={"frame_id":3};media.observe(frame,view,meta,timestamp_seconds=1.);result=media.close()
        self.assertEqual([recorder.kwargs["video_source"] for recorder in made],["comparison","original"])
        self.assertEqual([recorder.kwargs["snapshot_interval"] for recorder in made],[5.,0.])
        self.assertIs(made[0].calls[0][0][0],made[1].calls[0][0][0])
        self.assertEqual(result["sources"]["comparison"]["observed"],1)

    def test_validation_does_not_compare_changed_test_pixels_even_if_candidate_scores_increase(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);summaries=[]
            for name,marker in (("current","a"),("parent","b")):
                file=root/(name+".json")
                file.write_text(json.dumps({"frame_rows":[{"source_frame_sha256":marker*64,
                    "image_sha256":"c"*64,"truth_classes":["bottle"]}]}),encoding="utf-8");summaries.append(file)
            values=[{"summary":str(summaries[0]),"metrics":{"candidate":{"precision":1.,"recall":1.,"f1":1.}},"report":"candidate"},
                {"summary":str(summaries[1]),"metrics":{"candidate":{"precision":.5,"recall":.5,"f1":.5}},"report":"parent"}]
            with patch("data_collection.Camera.camera_candidate_evaluation.evaluate_candidate",side_effect=values):
                result=trial._default_validation("parent.json",root)("candidate.json",{})
            self.assertFalse(result["accepted"])
            self.assertEqual(result["reason"],"validation_test_pixels_or_reference_classes_changed")

    def test_explicit_inter_round_review_is_offered_once_without_live_targets_and_never_confirms_boxes(self):
        class NoInteractionRuntime(Runtime):
            def process(self,*args):
                result=super().process(*args)
                result["question_interaction"]={"eligible_targets":[],"eligible_target_count":0}
                return result
        class ReviewBroker(Broker):
            def __init__(self,runtime):super().__init__(runtime);self.offers=0;self.presentations=0
            def offer_round_review(self):
                self.offers+=1
                source=self.runtime.calls[-1]["meta"]
                return {"offered":True,"status":"awaiting_presentation","scope":"historical_not_live",
                    "source_identity":{key:source[key] for key in ("frame_id","sample_id","source_frame_sha256")},
                    "training_started":False}
            def present(self,cv2):self.presentations+=1;return False
            def pending_status(self):return {"question_pending":False,"worker_jobs":0,"audio_reserved":False}
            def wait_for_idle(self,timeout=45.):
                self._events.append({"event_type":"SIMULATED_late_memory_import_receipt",
                    "status":"NOT_REQUESTED_NO_HUMAN_BOX_CONFIRMATION"})
                return super().wait_for_idle(timeout)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);options,baseline=self.options(root)
            options.rounds=1;options.local_voice_feedback=True;options.allow_training_images=True;options.no_preview=False
            options.legacy_whole_image_review=True
            coordinator,_=trial.prepare_experiment(options);runtimes=[];brokers=[]
            def runtime(args,context):value=NoInteractionRuntime(args,context);runtimes.append(value);return value
            def broker(args,context,value):value=ReviewBroker(value);brokers.append(value);return value
            learner=Learner(root,baseline)
            with patch.object(trial,"_view",return_value=np.zeros((4,4,3),np.uint8)), \
                    patch("cv2.imshow"),patch("cv2.waitKey",return_value=0),patch("cv2.destroyAllWindows"):
                result=trial.run_closed_loop(options,coordinator=coordinator,reader=Reader(),pair_factory=Pair,
                    runtime_factory=runtime,broker_factory=broker,learner=learner,ui=lambda *args:True)
            self.assertEqual(result["state"],"FINISHED");self.assertEqual(brokers[0].offers,1)
            self.assertEqual(brokers[0].presentations,1);self.assertEqual(len(learner.calls),1)
            self.assertEqual(learner.calls[0][1],[])
            directory=Path(runtimes[0].context["directory"])
            offer=json.loads((directory/"inter_round_training_review_offer.json").read_text(encoding="utf-8"))
            self.assertFalse(offer["automatic_confirmation"])
            self.assertEqual(offer["offer"]["scope"],"historical_not_live")
            history=(directory/"raw_closed_loop_observations.jsonl").read_text(encoding="utf-8")
            raw=[json.loads(line) for line in history.splitlines()]
            self.assertEqual(len(raw),2)
            self.assertTrue(all(row["verification"]["question_interaction"]["eligible_target_count"]==0 for row in raw))
            self.assertNotIn('inter_round_training_review_offer',history)
            late=json.loads((directory/"late_verification_events.json").read_text(encoding="utf-8"))
            self.assertFalse(late["applied_to_past_observations"])
            self.assertEqual(sum(e["event_type"]=="inter_round_training_review_offer" for e in late["feedback_events"]),1)
            self.assertIn('SIMULATED_late_memory_import_receipt',[e["event_type"] for e in late["feedback_events"]])


if __name__=="__main__":unittest.main()
