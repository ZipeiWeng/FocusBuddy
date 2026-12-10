"""Controlled source-slot tests: synthetic images only; no camera or API."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import verification_trial_live as trial
from data_collection.Camera.verification_engine import VerificationConfig
from data_collection.Camera.verification_provider import MockVisionProvider
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION


class ControlledTrialTests(unittest.TestCase):
    def test_constructor_propagates_operational_policy_to_actual_controlled_engine(self):
        # Regression: the CLI/report could say local_then_ai while this custom
        # constructor accidentally retained VerificationConfig's conservative
        # default. Inspect the actual engine, not just the parsed namespace.
        for policy in ("local_then_ai","conservative"):
            with self.subTest(policy=policy),tempfile.TemporaryDirectory() as tmp:
                args=trial.get_args(["--controlled-samples-per-stage","1",
                    "--verification-operational-policy",policy])
                args.verification_dir=str(Path(tmp)/"verification")
                provider=MockVisionProvider()
                schedule=trial.ControlledSchedule(samples_per_stage=1)
                with patch.object(trial.verification_runtime,"_provider",return_value=provider):
                    runtime=trial.ControlledVerificationRuntime(args,tmp,schedule=schedule)
                try:
                    self.assertEqual(runtime.engine.config.operational_policy,policy)
                    self.assertIs(runtime.engine.schedule,schedule)
                    self.assertEqual(runtime.engine.config.policy,"always_per_event")
                    self.assertFalse(args.recognition_memory)
                    self.assertEqual(provider.calls,[])
                    self.assertIsNone(runtime.engine._ledger)
                finally:runtime.close()
                self.assertEqual(list(Path(tmp).rglob("*")),[])

    def test_constructor_keeps_legacy_policy_when_namespace_field_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=trial.get_args(["--controlled-samples-per-stage","1"])
            del args.verification_operational_policy
            args.verification_dir=str(Path(tmp)/"verification")
            provider=MockVisionProvider()
            with patch.object(trial.verification_runtime,"_provider",return_value=provider):
                runtime=trial.ControlledVerificationRuntime(args,tmp,
                    schedule=trial.ControlledSchedule(samples_per_stage=1))
            try:self.assertEqual(runtime.engine.config.operational_policy,"conservative")
            finally:runtime.close()
            self.assertEqual(provider.calls,[])
            self.assertFalse(list(Path(tmp).rglob("*.sqlite3")))

    def best_engine(self, *, quality=None, track_gap=3.):
        schedule=trial.ControlledSchedule(samples_per_stage=1,selection="best")
        clock=[100.]
        seen=[]
        def response(request):
            seen.append({key:deepcopy(request.get(key)) for key in
                ("session_id","frame_id","sample_id","source_frame_sha256","targets")})
            seen[-1]["image_sha256"]=hashlib.sha256(request["image"].tobytes()).hexdigest()
            return {"status":"unknown","object_class":None,"uncertainty":1.,"reason":"synthetic test, not a visual oracle"}
        provider=MockVisionProvider(response)
        engine=trial.ControlledVerificationEngine(VerificationConfig(enabled=True,policy="always_per_event",
            evidence_window_seconds=0,best_frame_window_seconds=0,min_observations=1,
            max_track_gap_seconds=track_gap,hand_key_items_check=False),provider,schedule=schedule,clock=lambda:clock[0])
        self.addCleanup(engine.close)
        base=np.random.default_rng(42).integers(35,220,(80,100,3),dtype=np.uint8)
        def feed(elapsed,number,*,objects=(),image=None,camera_status="CONNECTED",motion=None,hand_roi=None):
            frame=base.copy() if image is None else image.copy()
            frame[0,0,0]=number%255
            clock[0]=100.+elapsed
            meta={"session_id":"best-session","frame_id":number,"sample_id":f"best-{number}",
                "timestamp_utc":"2099-01-01T00:00:00Z","received_monotonic":clock[0],"camera_status":camera_status}
            schedule.register(frame,meta)
            result=engine.process(frame,meta,{"inference_status":"OK","raw_detections":list(objects)},
                                  motion=motion,hand_roi=hand_roi)
            return frame,meta,result
        return schedule,engine,provider,clock,seen,feed

    def test_best_cli_is_explicit_legacy_first_stays_default_and_requires_single_sample(self):
        self.assertEqual(trial.get_args([]).controlled_selection,"first")
        args=trial.get_args(["--controlled-selection","best","--controlled-samples-per-stage","1"])
        self.assertEqual(args.controlled_selection,"best")
        with self.assertRaises(SystemExit),patch("sys.stderr"):
            trial.get_args(["--controlled-selection","best"])
        with self.assertRaises(ValueError):trial.ControlledSchedule(selection="best")

    def test_best_prepare_hold_and_class_blind_pool_wait_until_deadline(self):
        schedule,engine,provider,clock,seen,feed=self.best_engine()
        _,_,result=feed(0,1)
        self.assertEqual(schedule.latest_label["controlled_phase"],"PREP")
        self.assertEqual(schedule.latest_label["phase_remaining_seconds"],8)
        feed(8,2);self.assertEqual(schedule.latest_label["controlled_phase"],"HOLD")
        feed(10,3);feed(18.9,4)
        self.assertEqual(len(engine._selection_pool),0)
        def quality(frame,*args,**kwargs):
            score={5:.45,6:.9,7:.65}.get(int(frame[0,0,0]),.4)
            return {"score":score,"eligible":True,"uses_object_classes":False,"uses_action_prompt":False,
                    "basis":"synthetic_quality_fixture"}
        with patch.object(trial,"score_frame",side_effect=quality):
            feed(19,5);selected_frame,selected_meta,_=feed(20,6);feed(21,7)
            self.assertEqual(provider.calls,[])
            self.assertIsNone(engine._ledger)
            self.assertEqual(len(engine._selection_pool),3)
            _,_,result=feed(22,8)
        events=engine.wait_until_idle();schedule.record_events(events)
        self.assertEqual(engine.stats()["api_calls"],1)
        self.assertEqual(seen[0]["frame_id"],6)
        self.assertEqual(seen[0]["source_frame_sha256"],selected_meta["source_frame_sha256"])
        self.assertEqual(seen[0]["image_sha256"],hashlib.sha256(selected_frame.tobytes()).hexdigest())
        self.assertEqual(schedule.slots[0]["selection_evidence"]["quality"]["score"],.9)
        self.assertFalse(schedule.slots[0]["selection_evidence"]["prompts_are_ground_truth"])
        self.assertEqual(schedule.report()["experiment"],"controlled_full_frame_comparison_v3_best")
        self.assertEqual(len(engine._selection_pool),0)
        feed(23,9);feed(29,10);engine.wait_until_idle()
        self.assertEqual(engine.stats()["api_calls"],1)

    def test_best_pool_keeps_at_most_six_images_and_latest_equal_quality_wins(self):
        schedule,engine,provider,clock,seen,feed=self.best_engine()
        feed(0,1)
        with patch.object(trial,"score_frame",return_value={"score":.8,"eligible":True}):
            for number in range(2,32):
                feed(19+(number-2)*.1,number)
                self.assertLessEqual(len(engine._selection_pool),6)
                self.assertLessEqual(len(schedule.selection_candidate_identities),6)
                for entry in engine._selection_pool.values():
                    self.assertTrue(all(request["image"] is entry["image"] for request in entry["requests"]))
            feed(22,40)
        engine.wait_until_idle()
        self.assertEqual(seen[0]["frame_id"],31)
        self.assertLessEqual(schedule.slots[0]["selection_pool_peak_frames"],6)

    def test_best_low_quality_missing_and_stale_frames_skip_without_api(self):
        for mode in ("poor","missing","stale","disconnect"):
            with self.subTest(mode=mode):
                schedule,engine,provider,clock,seen,feed=self.best_engine(track_gap=.8 if mode=="stale" else 3.)
                feed(0,1)
                if mode!="missing":
                    quality={"score":.01 if mode=="poor" else .8,"eligible":mode!="poor","reason":"image_quality_insufficient"}
                    with patch.object(trial,"score_frame",return_value=quality):
                        feed(19,2);feed(20,3)
                        if mode=="disconnect":feed(21,4,camera_status="DISCONNECTED")
                        else:feed(21,4)
                feed(22,5)
                self.assertEqual(provider.calls,[])
                self.assertEqual(engine.stats().get("api_calls",0),0)
                self.assertEqual(schedule.slots[0]["status"],"SKIPPED")
                self.assertTrue(schedule.slots[0]["reason"])
                self.assertEqual(len(engine._selection_pool),0)

    def test_best_four_stages_keep_four_request_bound_without_target_class_assumptions(self):
        schedule,engine,provider,clock,seen,feed=self.best_engine()
        feed(0,1)
        for stage in range(4):
            start=stage*30
            with patch.object(trial,"score_frame",return_value={"score":.8,"eligible":True}):
                feed(start+19,10+stage*10);feed(start+21.5,11+stage*10);feed(start+22,12+stage*10)
            events=engine.wait_until_idle();schedule.record_events(events)
        self.assertEqual(len(provider.calls),4)
        self.assertEqual([item["frame_id"] for item in seen],[11,21,31,41])
        self.assertTrue(all(slot["status"]=="COMPLETED" for slot in schedule.slots))

    def test_best_quality_uses_only_image_and_validated_roi_geometry(self):
        frame=np.random.default_rng(11).integers(20,235,(80,100,3),dtype=np.uint8)
        no_hands=trial.score_frame(frame)
        self.assertTrue(no_hands["eligible"])
        self.assertEqual(no_hands["fallback_reason"],"no_current_reliable_wrist_roi")
        region={"hand":"left","bbox":[10,10,60,70]}
        single=trial.score_frame(frame,[region])
        clipped=trial.score_frame(frame,[region],clipped_hands={"left"})
        self.assertTrue(single["single_wrist_is_sufficient"])
        self.assertGreater(single["score"],clipped["score"])
        self.assertFalse(single["uses_object_classes"])
        self.assertFalse(single["uses_action_prompt"])

    def test_best_quality_is_independent_of_local_object_names_and_prompt_text(self):
        selected=[]
        for name in ("keyboard","cell phone","camera"):
            schedule,engine,provider,clock,seen,feed=self.best_engine()
            feed(0,1)
            schedule.prompts=tuple("arbitrary prompt" for _ in range(4))
            objects=[{"class_name":name,"confidence":.99,"bbox_xyxy":[10,10,45,55]}]
            with patch.object(trial,"score_frame",return_value={"score":.8,"eligible":True}):
                feed(19,2,objects=objects);feed(21.5,3,objects=objects)
                self.assertEqual(provider.calls,[])
                feed(22,4,objects=objects)
            engine.wait_until_idle()
            selected.append(seen[0]["frame_id"])
        self.assertEqual(selected,[3,3,3])

    def test_best_urgent_class_conflict_still_waits_and_same_source_targets_coalesce(self):
        schedule,engine,provider,clock,seen,feed=self.best_engine()
        feed(0,1)
        def objects(first):
            return [{"class_name":first,"confidence":.99,"bbox_xyxy":[5,5,40,40]},
                    {"class_name":"cup","confidence":.99,"bbox_xyxy":[55,20,95,70]}]
        with patch.object(trial,"score_frame",return_value={"score":.8,"eligible":True}):
            feed(19,2,objects=objects("keyboard"))
            feed(20.5,3,objects=objects("bottle"))
            feed(21.5,4,objects=objects("bottle"))
            self.assertEqual(provider.calls,[])
            feed(22,5,objects=objects("bottle"))
        engine.wait_until_idle()
        self.assertEqual(engine.stats()["api_calls"],1)
        self.assertGreaterEqual(len(seen[0]["targets"]),2)
        self.assertTrue(all(item["frame_id"]==4 for item in seen[0]["targets"]))

    def test_explicit_slower_track_gap_does_not_override_object_replacement_checks(self):
        schedule,engine,provider,clock,seen,feed=self.best_engine(track_gap=3.)
        feed(0,1)
        with patch.object(trial,"score_frame",return_value={"score":.8,"eligible":True}):
            feed(19,2);feed(21,3)
            engine._tracks.clear()  # A scene/object replacement invalidated all identities.
            feed(22,4)
        self.assertEqual(provider.calls,[])
        self.assertEqual(schedule.slots[0]["status"],"SKIPPED")
        self.assertEqual(schedule.slots[0]["reason"],"all_best_frame_targets_stale")

    def test_finish_ready_is_opt_in_and_preserves_initial_bound_and_budgets(self):
        self.assertFalse(trial.get_args([]).controlled_finish_when_results_ready)
        args=trial.get_args(["--controlled-samples-per-stage","1","--controlled-finish-when-results-ready",
            "--ai-timeout-seconds","600","--verification-hourly-usd","2","--verification-daily-usd","2",
            "--verification-max-request-usd",".50"])
        self.assertTrue(args.controlled_finish_when_results_ready)
        self.assertEqual(args.max_seconds,720.)
        self.assertEqual(args.verification_hourly_calls,4)
        self.assertEqual(args.verification_daily_calls,4)
        self.assertEqual(args.verification_hourly_usd,2.)
        self.assertEqual(args.verification_daily_usd,2.)
        self.assertEqual(args.verification_max_request_usd,.50)

    def test_finish_ready_waits_for_actions_and_every_pending_request_then_reports_elapsed(self):
        schedule=trial.ControlledSchedule(720.,samples_per_stage=1,finish_when_results_ready=True)
        self.source(schedule,0.,0)
        self.source(schedule,119.9,1)
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":0}))
        self.source(schedule,455.25,2)
        self.assertFalse(schedule.finish_ready({"in_flight":1,"queued":0}))
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":1}))
        self.assertFalse(schedule.finish_ready({}))
        schedule.slots[0]["status"]="CLAIMED"
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":0}))
        schedule.slots[0]["status"]="COMPLETED"
        schedule.slots[1]["status"]="BUDGET_BLOCKED"
        self.assertTrue(schedule.finish_ready({"in_flight":0,"queued":0}))
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":0}))
        report=schedule.report()
        self.assertTrue(report["early_stop_triggered"])
        self.assertEqual(report["initial_max_seconds"],720.)
        self.assertEqual(report["actual_elapsed_seconds"],455.25)
        self.assertEqual(report["early_stop"]["reason"],"all_source_windows_closed_and_ai_results_drained")
        self.assertEqual([s["status"] for s in report["slots"]],["COMPLETED","BUDGET_BLOCKED","SKIPPED","SKIPPED"])

    def test_runtime_ready_shortens_shared_loop_bound_without_blocking_or_changing_budget(self):
        args=SimpleNamespace(max_seconds=720.,verification_daily_calls=4,verification_daily_usd=2.)
        schedule=trial.ControlledSchedule(720.,samples_per_stage=1,finish_when_results_ready=True)
        frame,_,_=self.source(schedule,0.,0)
        runtime=object.__new__(trial.ControlledVerificationRuntime)
        runtime.args=args; runtime.schedule=schedule
        runtime.engine=SimpleNamespace(stats=lambda:{"in_flight":0,"queued":0})
        meta={"session_id":"controlled-test","frame_id":1,"sample_id":"sample-1", "received_monotonic":455.25}
        response={"status":"enabled","events":[]}
        with patch.object(trial._BaseRuntime,"process",return_value=response) as process:
            self.assertIs(runtime.process(frame,meta,{}, {}, {}, {}),response)
            process.assert_called_once()
        self.assertEqual(args.max_seconds,120.)
        self.assertEqual(args.verification_daily_calls,4)
        self.assertEqual(args.verification_daily_usd,2.)
        self.assertEqual(schedule.report()["initial_max_seconds"],720.)

    def test_legacy_schedule_does_not_finish_early_and_future_windows_are_not_skipped(self):
        schedule=trial.ControlledSchedule(720.,samples_per_stage=1)
        self.source(schedule,0.,0); self.source(schedule,455.,1)
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":0}))
        self.assertFalse(schedule.report()["early_stop_triggered"])
        schedule.finish_when_results_ready=True
        schedule.slots[-1]["target_seconds"]=456.
        self.assertFalse(schedule.finish_ready({"in_flight":0,"queued":0}))

    def source(self, schedule, received, number):
        frame=np.random.default_rng(23).integers(0,256,(80,100,3),dtype=np.uint8)
        meta={"session_id":"controlled-test","frame_id":number,"sample_id":f"sample-{number}",
            "timestamp_utc":"2026-12-08T00:00:00Z","received_monotonic":received,"camera_status":"CONNECTED"}
        label=schedule.register(frame,meta)
        return frame,meta,label

    def test_only_eight_source_slots_and_same_frame_targets_are_admitted(self):
        schedule=trial.ControlledSchedule()
        self.source(schedule,100.,0)
        for number,elapsed in enumerate((6,20,36,50,66,80,96,110),1):
            frame,meta,label=self.source(schedule,100+elapsed,number)
            request={**meta,"source_frame_sha256":hashlib.sha256(frame.tobytes()).hexdigest()}
            self.assertTrue(schedule.admit(request))
            self.assertTrue(schedule.admit({**request,"track_id":"another-target"}))
            _,other,_=self.source(schedule,100+elapsed+.1,number+100)
            self.assertFalse(schedule.admit(other))
            self.assertEqual(label["test_action_stage"],(number-1)//2+1)
        _,outside,_=self.source(schedule,221.,999)
        self.assertFalse(schedule.admit(outside))
        self.assertEqual(len(schedule.slots),8)
        self.assertTrue(all(slot["status"]=="CLAIMED" for slot in schedule.slots))

    def test_source_gate_coalesces_actual_engine_targets_and_rejects_other_frames(self):
        schedule=trial.ControlledSchedule()
        frame,meta,_=self.source(schedule,100.,0)
        provider=MockVisionProvider()
        engine=trial.ControlledVerificationEngine(VerificationConfig(enabled=True,policy="always_per_event",
            evidence_window_seconds=0,best_frame_window_seconds=0,min_observations=1,
            phone_absence_check=False,hand_key_items_check=False),provider,schedule=schedule)
        self.addCleanup(engine.close)
        yolo={"inference_status":"OK","raw_detections":[
            {"class_name":"keyboard","confidence":.99,"bbox_xyxy":[5,5,25,25]},
            {"class_name":"bottle","confidence":.99,"bbox_xyxy":[60,35,85,70]}]}
        before=deepcopy(yolo)
        engine.process(frame,meta,yolo)
        self.assertIsNone(engine._ledger)
        frame,meta,_=self.source(schedule,106.,1)
        engine.process(frame,meta,yolo)
        events=engine.wait_until_idle()
        schedule.record_events(events)
        self.assertEqual(engine.stats()["api_calls"],1)
        self.assertEqual(len(events[0]["target_results"]),2)
        frame,meta,_=self.source(schedule,106.1,2)
        engine.process(frame,meta,yolo);engine.wait_until_idle()
        self.assertEqual(engine.stats()["api_calls"],1)
        self.assertEqual(yolo,before)
        self.assertEqual(schedule.slots[0]["status"],"COMPLETED")

    def test_missing_candidates_are_honestly_skipped_and_media_opt_in_is_preserved(self):
        schedule=trial.ControlledSchedule()
        self.source(schedule,0.,0)
        self.source(schedule,140.,1)
        report=schedule.report()
        self.assertTrue(all(slot["status"]=="SKIPPED" for slot in report["slots"]))
        args=trial.get_args([])
        self.assertEqual(args.ai_verification,"mock")
        self.assertFalse(args.allow_cloud_vision)
        self.assertFalse(args.record_test_video)
        self.assertFalse(args.verification_trial)
        self.assertFalse(args.recognition_memory)
        self.assertEqual(args.max_seconds,140.)
        self.assertEqual(args.verification_daily_calls,8)
        self.assertEqual(args.verification_hourly_calls,8)
        self.assertEqual(args.verification_hourly_usd,1.)
        self.assertEqual(args.verification_daily_usd,1.)
        self.assertEqual(args.verification_max_request_usd,.12)
        self.assertEqual(args.ai_max_output_tokens,2048)
        self.assertEqual(args.ai_timeout_seconds,20.)
        self.assertEqual(args.controlled_samples_per_stage,2)
        self.assertFalse(args.controlled_reviewed_source)
        self.assertEqual(args.verification_source_view,"live")
        self.assertEqual(args.controlled_max_concurrent,1)

    def test_initial_source_view_can_be_set_without_legacy_switch(self):
        self.assertEqual(trial.get_args(["--verification-source-view","reviewed"]).verification_source_view,"reviewed")
        self.assertEqual(trial.get_args(["--verification-source-view=live"]).verification_source_view,"live")
        self.assertEqual(trial.get_args(["--controlled-reviewed-source"]).verification_source_view,"reviewed")

    def test_four_opportunity_schedule_uses_one_exact_source_per_stage(self):
        schedule=trial.ControlledSchedule(samples_per_stage=1)
        self.source(schedule,100.,0)
        self.assertEqual([s["target_seconds"] for s in schedule.slots],[10,40,70,100])
        self.assertEqual([s["slot_id"] for s in schedule.slots],[f"controlled-slot-{i}" for i in range(1,5)])
        for number,elapsed in enumerate((10,40,70,100),1):
            _,meta,label=self.source(schedule,100.+elapsed,number)
            self.assertTrue(schedule.admit(meta))
            self.assertEqual(label["test_action_stage"],number)
            self.assertEqual(label["test_action_prompt"],trial.SINGLE_SAMPLE_PROMPTS[number-1])
            _,other,_=self.source(schedule,100.+elapsed+.2,number+100)
            self.assertFalse(schedule.admit(other))
        _,outside,_=self.source(schedule,230.,200)
        self.assertFalse(schedule.admit(outside))
        report=schedule.report()
        self.assertEqual(report["maximum_source_requests"],4)
        self.assertEqual(report["samples_per_stage"],1)
        self.assertFalse(report["prompts_are_ground_truth"])
        self.assertEqual(len(report["slots"]),4)
        events=[{"event_id":f"controlled-slot-{i}","event_type":"verification_result",
                 "request_id":f"request-{i}","result":{"status":"unknown"}} for i in range(1,5)]
        schedule.record_events(events)
        self.assertEqual([event["test_action_stage"] for event in events],[1,2,3,4])
        self.assertTrue(all(event["test_prompt_is_ground_truth"] is False for event in events))

    def test_four_sample_cli_caps_calls_and_pending_without_increasing_lower_budgets(self):
        args=trial.get_args(["--controlled-samples-per-stage","1","--verification-hourly-calls","99",
            "--verification-daily-calls","99","--verification-hourly-usd","2","--verification-daily-usd","2"])
        self.assertEqual(args.controlled_samples_per_stage,1)
        self.assertEqual(args.verification_hourly_calls,4)
        self.assertEqual(args.verification_daily_calls,4)
        self.assertEqual(args.verification_max_pending,4)
        self.assertEqual(args.verification_hourly_usd,2.)
        self.assertEqual(args.verification_daily_usd,2.)
        lower=trial.get_args(["--controlled-samples-per-stage=1","--verification-daily-calls","2",
            "--verification-hourly-calls","3","--verification-max-pending","1","--verification-daily-usd",".1"])
        self.assertEqual(lower.verification_daily_calls,2)
        self.assertEqual(lower.verification_hourly_calls,3)
        self.assertEqual(lower.verification_max_pending,1)
        self.assertEqual(lower.verification_daily_usd,.1)

    def test_four_sample_runtime_keeps_fixed_taxonomy_and_legacy_opt_out(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--controlled-samples-per-stage","1","--verification-dir",root])
            schedule=trial.ControlledSchedule(samples_per_stage=1)
            runtime=trial.ControlledVerificationRuntime(args,root,schedule=schedule)
            try:
                self.assertEqual(runtime.engine.config.hourly_call_limit,4)
                self.assertEqual(runtime.engine.config.daily_call_limit,4)
                self.assertEqual(runtime.engine.config.taxonomy_version,TAXONOMY_VERSION)
            finally:runtime.close()
            legacy=trial.get_args(["--controlled-samples-per-stage","1","--verification-dir",root,"--camera-taxonomy","legacy"])
            runtime=trial.ControlledVerificationRuntime(legacy,root,schedule=schedule)
            try:self.assertIsNone(runtime.engine.config.taxonomy_version)
            finally:runtime.close()

    def test_four_sample_runner_records_matching_four_slot_plan(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--controlled-samples-per-stage","1","--verification-dir",root])
            with patch.object(trial.live_yolo,"run",return_value=None):trial.run(args)
            directory=next(Path(root).glob("controlled_*"))
            plan=json.loads((directory/"control_plan.json").read_text())
            result=json.loads((directory/"control_schedule.json").read_text())
            self.assertEqual(len(plan["slots"]),4)
            self.assertEqual(len(result["slots"]),4)
            self.assertEqual(result["maximum_source_requests"],4)
            self.assertEqual(list(directory.glob("*.png")),[])
            self.assertEqual(list(directory.glob("*.avi")),[])

    def test_invalid_controlled_sample_counts_are_rejected(self):
        for value in (0,3,True,None,1.0):
            with self.subTest(value=value),self.assertRaises(ValueError):trial.ControlledSchedule(samples_per_stage=value)
        with self.assertRaises(SystemExit):trial.get_args(["--controlled-samples-per-stage","3"])

    def test_explicit_concurrency_does_not_raise_total_call_caps(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--controlled-samples-per-stage","1","--controlled-max-concurrent","4",
                "--controlled-reviewed-source","--verification-dir",root])
            self.assertTrue(args.controlled_reviewed_source)
            self.assertEqual(args.verification_max_concurrent,4)
            self.assertEqual(args.verification_daily_calls,4)
            self.assertEqual(args.verification_hourly_calls,4)
            self.assertEqual(trial._experiment_request_config(args)["max_concurrent"],4)
            runtime=trial.ControlledVerificationRuntime(args,root,schedule=trial.ControlledSchedule(samples_per_stage=1))
            try:
                self.assertEqual(runtime.engine.config.max_concurrent,4)
                self.assertEqual(runtime.engine.config.daily_call_limit,4)
                self.assertEqual(runtime.engine.config.hourly_call_limit,4)
            finally:runtime.close()

    def buffer_packet(self,schedule,received,number):
        frame,meta,_=self.source(schedule,received,number)
        meta["visual_observation"]={"sample_id":meta["sample_id"],"verification":{"events":[]}}
        return {"original":frame,"meta":meta,"outputs":{"single":{"raw_detections":[],"inference_status":"OK"}},"comparison":None}

    @staticmethod
    def buffer_annotation(packet):
        meta=packet["meta"]
        return {**{key:meta[key] for key in ("session_id","frame_id","sample_id","timestamp_utc","source_frame_sha256")},
            "image_scope":"full_frame","request_id":"late-request","result":{"status":"confirmed_candidate",
                "object_class":"bottle","uncertainty":.1}}

    def test_controlled_review_pin_survives_delayed_result_without_increasing_memory(self):
        schedule=trial.ControlledSchedule(samples_per_stage=1)
        initial=self.buffer_packet(schedule,100.,0)
        byte_cap=initial["original"].nbytes*5
        buffer=trial.ControlledReviewedFrameBuffer(schedule=schedule,reviewed_source=True,max_frames=5,max_bytes=byte_cap)
        buffer.observe(initial)
        source=self.buffer_packet(schedule,110.,1)
        self.assertTrue(schedule.admit(source["meta"]))
        buffer.observe(source)
        key=buffer._identity(source["meta"])
        for number in range(2,35):
            current=self.buffer_packet(schedule,111.+number,number)
            buffer.observe(current)
            self.assertIn(key,buffer._frames)
            self.assertLessEqual(len(buffer._frames),5)
            self.assertLessEqual(buffer._bytes,byte_cap)
            self.assertEqual(buffer._bytes,sum(item["original"].nbytes for item in buffer._frames.values()))
        buffer.record_annotations([self.buffer_annotation(source)])
        selected=buffer.select(current)
        self.assertEqual(selected["meta"]["frame_id"],1)
        self.assertEqual(selected["meta"]["live_frame_id"],34)
        self.assertTrue(selected["meta"]["reviewed_source_frame"])
        np.testing.assert_array_equal(selected["original"],source["original"])

    def test_controlled_review_remains_live_by_default_and_never_pins_wrong_hash(self):
        schedule=trial.ControlledSchedule(samples_per_stage=1)
        initial=self.buffer_packet(schedule,100.,0)
        source=self.buffer_packet(schedule,110.,1)
        self.assertTrue(schedule.admit(source["meta"]))
        buffer=trial.ControlledReviewedFrameBuffer(schedule=schedule,max_frames=2)
        buffer.observe(source);buffer.record_annotations([self.buffer_annotation(source)])
        self.assertIs(buffer.select(initial),initial)
        enabled=trial.ControlledReviewedFrameBuffer(schedule=schedule,reviewed_source=True,max_frames=2)
        enabled.observe(source)
        schedule.slots[0]["source_identity"][-1]="0"*64
        enabled.observe(self.buffer_packet(schedule,111.,2))
        enabled.observe(self.buffer_packet(schedule,112.,3))
        self.assertNotIn(enabled._identity(source["meta"]),enabled._frames)

    def test_initially_live_buffer_keeps_admitted_source_for_later_same_frame_review(self):
        schedule=trial.ControlledSchedule(samples_per_stage=1)
        initial=self.buffer_packet(schedule,100.,0)
        source=self.buffer_packet(schedule,110.,1)
        self.assertTrue(schedule.admit(source["meta"]))
        byte_cap=initial["original"].nbytes*4
        buffer=trial.ControlledReviewedFrameBuffer(schedule=schedule,reviewed_source=False,
                                                   max_frames=4,max_bytes=byte_cap)
        buffer.observe(source)
        for number in range(2,25):
            current=self.buffer_packet(schedule,111.+number,number)
            buffer.observe(current)
            self.assertLessEqual(len(buffer._frames),4)
            self.assertLessEqual(buffer._bytes,byte_cap)
        buffer.record_annotations([self.buffer_annotation(source)])
        self.assertIs(buffer.select(current),current)
        self.assertIs(buffer.select(current,reviewed=False),current)
        reviewed=buffer.select(current,reviewed=True)
        self.assertEqual(reviewed["meta"]["frame_id"],source["meta"]["frame_id"])
        self.assertEqual(reviewed["meta"]["source_frame_sha256"],source["meta"]["source_frame_sha256"])
        np.testing.assert_array_equal(reviewed["original"],source["original"])

    def test_reviewed_preview_prompts_use_latest_live_stage_not_old_reviewed_frame(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--controlled-samples-per-stage","1","--controlled-reviewed-source","--verification-dir",root])
            original_buffer=trial.verification_review.ReviewedFrameBuffer
            def fake_compose(original,outputs,meta,state,cv2,np):return dict(state)
            def fake_run(received_args):
                buffer=trial.verification_review.ReviewedFrameBuffer()
                self.assertIsInstance(buffer,trial.ControlledReviewedFrameBuffer)
                self.assertTrue(buffer.reviewed_source)
                schedule=buffer.schedule
                self.buffer_packet(schedule,100.,0)
                source=self.buffer_packet(schedule,110.,1)
                self.assertTrue(schedule.admit(source["meta"]))
                buffer.observe(source)
                current=self.buffer_packet(schedule,140.,2)
                buffer.observe(current);buffer.record_annotations([self.buffer_annotation(source)])
                selected=buffer.select(current)
                state=trial.live_yolo.compose_display(selected["original"],selected["outputs"],selected["meta"],{},None,None)
                self.assertEqual(selected["meta"]["frame_id"],1)
                self.assertIn("STAGE 2/4",state["test_action_prompt"])
                self.assertIn("BOTTLE",state["test_action_prompt"])
                self.assertTrue(state["verification_source_view"])
                toggled=trial.live_yolo.compose_display(current["original"],current["outputs"],current["meta"],
                    {"verification_source_view":False},None,None)
                self.assertFalse(toggled["verification_source_view"])
            with patch.object(trial.live_yolo,"compose_display",fake_compose),patch.object(trial.live_yolo,"run",fake_run):
                trial.run(args)
            self.assertIs(trial.verification_review.ReviewedFrameBuffer,original_buffer)
            result=json.loads(next(Path(root).glob("controlled_*/control_schedule.json")).read_text())
            self.assertTrue(result["reviewed_source_preview"])

    def test_runner_restores_injected_runtime_and_writes_distinct_plan_and_result(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--verification-dir",root])
            original_runtime=trial.verification_runtime.VerificationRuntime
            original_recorder=trial.verification_trial.VerificationTrialRecorder
            def fake_run(received_args):
                self.assertIsNot(trial.verification_runtime.VerificationRuntime,original_runtime)
                self.assertIsNot(trial.verification_trial.VerificationTrialRecorder,original_recorder)
                self.assertEqual(received_args.max_seconds,140.)
            with patch.object(trial.live_yolo,"run",fake_run):trial.run(args)
            self.assertIs(trial.verification_runtime.VerificationRuntime,original_runtime)
            self.assertIs(trial.verification_trial.VerificationTrialRecorder,original_recorder)
            directory=next(Path(root).glob("controlled_*"))
            plan=json.loads((directory/"control_plan.json").read_text())
            result=json.loads((directory/"control_schedule.json").read_text())
            self.assertEqual(plan["slots"][0]["status"],"PENDING")
            self.assertEqual(result["slots"][0]["status"],"SKIPPED")
            self.assertEqual(list(directory.glob("*.png")),[])
            self.assertEqual(list(directory.glob("*.avi")),[])

    def test_explicit_stronger_configuration_and_dynamic_drain_are_preserved_without_api(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--verification-dir",root,"--ai-verification","openai","--allow-cloud-vision",
                "--ai-model","fixture-strong-vision","--ai-reasoning-effort","high",
                "--ai-max-output-tokens","8192","--ai-timeout-seconds","60",
                "--ai-input-usd-per-million","8","--ai-output-usd-per-million","40",
                "--verification-hourly-calls","8","--verification-daily-calls","8",
                "--verification-hourly-usd","5","--verification-daily-usd","5",
                "--verification-max-request-usd",".60"])
            self.assertEqual(args.max_seconds,180.)
            self.assertEqual(args.verification_max_request_usd,.60)
            self.assertEqual(args.verification_hourly_usd,5.)
            self.assertEqual(args.verification_daily_usd,5.)
            request_config=trial._experiment_request_config(args)
            schedule=trial.ControlledSchedule(args.max_seconds,request_config=request_config)
            self.source(schedule,0.,0)
            _,meta,label=self.source(schedule,130.,1)
            self.assertEqual(label["stage_remaining_seconds"],50)
            self.assertEqual(meta["capture_config"]["ai_request_config"]["reasoning_effort"],"high")
            self.assertEqual(schedule.report()["result_drain_seconds"],60.)
            with patch.object(trial.verification_runtime,"_provider",return_value=MockVisionProvider()):
                runtime=trial.ControlledVerificationRuntime(args,root,schedule=schedule)
                try:
                    config=runtime.engine.config
                    self.assertEqual(config.hourly_cost_limit_usd,5.)
                    self.assertEqual(config.daily_cost_limit_usd,5.)
                    self.assertEqual(config.max_request_cost_usd,.60)
                    self.assertEqual(config.input_cost_per_million,8.)
                    self.assertEqual(config.output_cost_per_million,40.)
                    self.assertEqual(config.max_concurrent,1)
                finally:runtime.close()
            with patch.object(trial.live_yolo,"run",return_value=None):trial.run(args)
            directory=next(Path(root).glob("controlled_*"))
            plan=json.loads((directory/"control_plan.json").read_text())
            self.assertEqual(plan["total_seconds"],180.)
            self.assertEqual(plan["request_config"]["model"],"fixture-strong-vision")
            self.assertEqual(plan["request_config"]["max_output_tokens"],8192)
            self.assertEqual(plan["request_config"]["timeout_seconds"],60.)
            self.assertEqual(plan["request_config"]["max_request_cost_usd"],.60)
            self.assertNotIn("api_key",json.dumps(plan))
            self.assertEqual(list(directory.glob("*.png")),[])

    def test_explicit_lower_caps_are_not_raised_and_mock_missing_prices_are_zero(self):
        with tempfile.TemporaryDirectory() as root:
            args=trial.get_args(["--verification-dir",root,"--verification-hourly-calls","2",
                "--verification-daily-calls","3","--verification-hourly-usd",".25",
                "--verification-daily-usd",".3","--verification-max-request-usd",".01"])
            self.assertEqual(args.verification_hourly_calls,2)
            self.assertEqual(args.verification_daily_calls,3)
            self.assertEqual(args.verification_hourly_usd,.25)
            self.assertEqual(args.verification_daily_usd,.3)
            self.assertEqual(args.verification_max_request_usd,.01)
            runtime=trial.ControlledVerificationRuntime(args,root,schedule=trial.ControlledSchedule())
            try:
                config=runtime.engine.config
                self.assertEqual(config.hourly_call_limit,2)
                self.assertEqual(config.daily_call_limit,3)
                self.assertEqual(config.hourly_cost_limit_usd,.25)
                self.assertEqual(config.daily_cost_limit_usd,.3)
                self.assertEqual(config.max_request_cost_usd,.01)
                self.assertEqual(config.input_cost_per_million,0.)
                self.assertEqual(config.output_cost_per_million,0.)
            finally:runtime.close()
            capped=trial.get_args(["--verification-hourly-calls","99","--verification-daily-calls","99"])
            self.assertEqual(capped.verification_hourly_calls,8)
            self.assertEqual(capped.verification_daily_calls,8)

    def test_controlled_admitted_source_survives_long_reply_with_original_ram_bounds(self):
        schedule = trial.ControlledSchedule(total_seconds=240)
        frame, meta, _ = self.source(schedule, 0., 0)
        yolo = {"model_name": "synthetic", "inference_status": "OK", "raw_detections": []}
        visual = {"verification": {"events": []}}
        with tempfile.TemporaryDirectory() as root:
            # Deliberately tiny limits exercise ordinary eviction in a few
            # frames; real controlled runs retain the normal 300/64 MiB caps.
            cap = frame.nbytes * 5
            recorder = trial.ControlledTrialRecorder(root, "controlled-test", schedule=schedule,
                buffer_frames=5, max_buffer_bytes=cap)
            recorder.observe(frame, meta, yolo, visual)
            frame, admitted, _ = self.source(schedule, 6., 1)
            self.assertTrue(schedule.admit(admitted))
            recorder.observe(frame, admitted, yolo, visual)
            pinned = tuple(schedule.slots[0]["source_identity"][:3])
            for number in range(2, 25):
                incoming, ordinary, _ = self.source(schedule, 7. + number, number)
                recorder.observe(incoming, ordinary, yolo, visual)
                self.assertIn(pinned, recorder._frames)
                self.assertLessEqual(len(recorder._frames), 5)
                self.assertLessEqual(recorder._bytes, cap)
                self.assertEqual(recorder._bytes, sum(source["image"].nbytes for source in recorder._frames.values()))
            self.assertNotIn(("controlled-test", 0, "sample-0"), recorder._frames)
            self.assertNotIn(("controlled-test", 2, "sample-2"), recorder._frames)
            source = recorder._frames[pinned]
            self.assertEqual(source["pixel_sha256"], admitted["source_frame_sha256"])
            np.testing.assert_array_equal(source["image"], frame)
            self.assertIsNone(recorder.directory)
            self.assertEqual(list(Path(root).iterdir()), [])
            recorder.close()
            self.assertFalse(recorder._frames)
            self.assertEqual(recorder._bytes, 0)


if __name__=="__main__":unittest.main()
