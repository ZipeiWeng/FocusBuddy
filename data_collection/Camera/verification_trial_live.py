"""Explicit controlled live comparison; normal adaptive collection is unchanged.

Four or eight source-frame opportunities across four 30-second action stages, followed
by a configurable result drain (20 seconds by default). Prompts are instructions,
never ground truth. Larger budgets require explicit caller arguments.
Cloud/media still require their existing explicit opt-in command-line flags.
"""
from __future__ import annotations

from collections import OrderedDict
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4

if __package__:
    from . import live_yolo, verification_runtime, verification_review, verification_trial
    from .ai_pose_paths import local_path
    from .verification_engine import AdaptiveVerificationEngine, VerificationConfig
    from .controlled_frame_selection import score_frame
else:
    import live_yolo, verification_runtime, verification_review, verification_trial
    from ai_pose_paths import local_path
    from verification_engine import AdaptiveVerificationEngine, VerificationConfig
    from controlled_frame_selection import score_frame


PROMPTS = ("ONE HAND: phone, hold steady and change angle",
           "BOTTLE: hold near hand, move slowly",
           "CAMERA or PHONE: show a different orientation",
           "EMPTY HANDS, then show phone")
SINGLE_SAMPLE_PROMPTS = ("PHONE: hold in one hand, keep visible",
                         "BOTTLE: hold near hand, move slowly",
                         "CAMERA or PHONE: show a different orientation",
                         "EMPTY HANDS: then work at computer")
CHINESE_PROMPTS = (
    "正常打字或使用鼠标，让双手与桌面物品入镜",
    "靠近镜头的手拿起水瓶或相机，放在胸前，别挡住物品",
    "换另一件不同物品，用双手拿稳，保持手与物品可见",
    "放下物品，双手放在桌面，再短暂遮挡一只手腕",
)


def format_action_prompt(label, *, selection="first", language="en"):
    """Translate participant instructions only; admission timing is unchanged."""
    if language == "zh":
        if label.get("test_action_stage") is None:
            return "动作已完成，请等待 AI 返回结果\n不用继续摆动作，请保持摄像头开启"
        phase = {"PREP": "准备动作（现在可以拿起或换物品）",
                 "HOLD": "保持这个动作，让双手和物品清楚入镜",
                 "SELECTED/WAIT": "本组画面已采集，可以放松，等待下一组"}.get(
                     label.get("controlled_phase"), "请按提示完成动作")
        remaining = label.get("phase_remaining_seconds", label["stage_remaining_seconds"])
        return (f"第 {label['test_action_stage']}/4 组：{label['test_action_prompt']}\n"
                f"{phase}｜倒计时 {remaining} 秒")
    phase = (f"{label['controlled_phase']} {label['phase_remaining_seconds']}s | "
             if selection == "best" else "")
    return f"STAGE {label['test_action_stage'] or 'DRAIN'}/4 | {phase}{label['test_action_prompt']} | {label['stage_remaining_seconds']}s"


TOTAL_SECONDS = 140.
_BaseRuntime = verification_runtime.VerificationRuntime
_BaseTrialRecorder = verification_trial.VerificationTrialRecorder
_BaseReviewedFrameBuffer = verification_review.ReviewedFrameBuffer


class ControlledSchedule:
    """Admission is attached to original source time and exact pixel identity."""
    def __init__(self, total_seconds=TOTAL_SECONDS, *, request_config=None, samples_per_stage=2,
                 finish_when_results_ready=False, selection="first", prompt_language="en"):
        if (isinstance(total_seconds, bool) or not isinstance(total_seconds, (int, float)) or
                not math.isfinite(total_seconds) or total_seconds < 120):
            raise ValueError("Controlled duration must be finite and cover all four stages")
        if isinstance(samples_per_stage, bool) or not isinstance(samples_per_stage, int) or samples_per_stage not in (1, 2):
            raise ValueError("Controlled samples per stage must be 1 or 2")
        if selection not in ("first","best") or selection=="best" and samples_per_stage!=1:
            raise ValueError("Best selection requires one source per stage")
        if prompt_language not in ("en", "zh"):
            raise ValueError("Prompt language must be en or zh")
        self.prompt_language = prompt_language
        self.selection=selection
        self.selection_candidate_identities=[]
        self.total_seconds = float(total_seconds)
        self.finish_when_results_ready = bool(finish_when_results_ready)
        self.actual_elapsed_seconds = None
        self.early_stop = None
        self.samples_per_stage = int(samples_per_stage)
        self.prompts = CHINESE_PROMPTS if prompt_language == "zh" else (SINGLE_SAMPLE_PROMPTS if self.samples_per_stage == 1 else PROMPTS)
        self.request_config = deepcopy(request_config or {})
        self.started = None
        self.latest_label = None
        self.sources = OrderedDict()
        offsets = (19,) if self.selection=="best" else (10,) if self.samples_per_stage == 1 else (6, 20)
        self.slots = [{"slot_id":f"controlled-slot-{stage*self.samples_per_stage+index+1}", "stage":stage+1,
            "target_seconds":stage*30+offset, "window_seconds":3., "action_prompt":self.prompts[stage],
            "prompt_is_ground_truth":False, "status":"PENDING"}
            for stage in range(4) for index,offset in enumerate(offsets)]

    @staticmethod
    def identity(meta):
        return tuple(meta.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256"))

    def register(self, frame, meta):
        received = float(meta["received_monotonic"])
        if self.started is None:
            self.started = received
        elapsed = max(0., received-self.started)
        self.actual_elapsed_seconds = elapsed
        stage = min(3, int(elapsed//30))
        slot = next((slot for slot in self.slots if slot["target_seconds"] <= elapsed < slot["target_seconds"]+slot["window_seconds"]), None)
        label = {"controlled_experiment":True, "source_elapsed_seconds":round(elapsed,4),
            "test_action_stage":stage+1 if elapsed < 120 else None,
            "test_action_prompt":self.prompts[stage] if elapsed < 120 else (
                "动作已完成，请保持摄像头开启，等待 AI 结果" if self.prompt_language == "zh" else
                "DRAIN: keep camera running for pending AI replies"),
            "prompt_language":self.prompt_language,
            "test_prompt_is_ground_truth":False, "controlled_slot_id":slot["slot_id"] if slot else None,
            "stage_remaining_seconds":max(0,30-int(elapsed%30)) if elapsed < 120 else max(0,int(self.total_seconds-elapsed))}
        if self.selection=="best":
            within=elapsed%30
            phase="DRAIN" if elapsed>=120 else "PREP" if within<8 else "HOLD" if within<22 else "SELECTED/WAIT"
            deadline=8 if within<8 else 22 if within<22 else 30
            label.update(controlled_selection="best",controlled_phase=phase,
                phase_remaining_seconds=max(0,math.ceil(deadline-within)) if elapsed<120 else label["stage_remaining_seconds"],
                selection_candidate_window_seconds=[stage*30+19,stage*30+22],selection_pool_max_frames=6)
        if self.request_config:
            label["ai_request_config"] = deepcopy(self.request_config)
        meta["source_frame_sha256"] = hashlib.sha256(frame.tobytes()).hexdigest()
        meta["event_id"] = slot["slot_id"] if slot else "controlled-outside-window"
        meta.setdefault("config",{}).update(label)
        meta.setdefault("capture_config",{}).update(label)
        key=self.identity(meta)
        self.sources[key]=label
        self.latest_label=deepcopy(label)
        while len(self.sources)>800:self.sources.popitem(last=False)
        return label

    def admit(self, request):
        key=self.identity(request)
        label=self.sources.get(key) or {}
        slot=next((slot for slot in self.slots if slot["slot_id"]==label.get("controlled_slot_id")),None)
        if slot is None or request.get("event_id") != slot["slot_id"]:
            return False
        claimed=slot.get("source_identity")
        if claimed is not None:
            return tuple(claimed)==key
        slot.update(status="CLAIMED",source_identity=list(key),timestamp_utc=request.get("timestamp_utc"))
        return True

    def record_events(self, events):
        for event in events or []:
            slot=next((slot for slot in self.slots if slot["slot_id"]==event.get("event_id")),None)
            if slot and event.get("event_type") in ("verification_result","budget_blocked"):
                # Persist explicit stage metadata so offline review does not
                # infer the old two-slots-per-stage mapping from event_id.
                event.update(test_action_stage=slot["stage"], test_action_prompt=slot["action_prompt"],
                             test_prompt_is_ground_truth=False)
                if self.selection=="best":
                    event["controlled_selection"]=deepcopy(slot.get("selection_evidence") or {})
                slot.update(status="COMPLETED" if event.get("event_type")=="verification_result" else "BUDGET_BLOCKED",
                    request_id=event.get("request_id"),ai_status=(event.get("result") or {}).get("status",event.get("status")),
                    network_request_attempted=(event.get("result") or {}).get("network_request_attempted"))

    def finish_ready(self, stats):
        """Nonblocking, opt-in drain completion; no request/cost limits change."""
        elapsed = self.actual_elapsed_seconds
        if (not self.finish_when_results_ready or self.early_stop is not None or elapsed is None or elapsed < 120. or
                any(elapsed < slot["target_seconds"]+slot["window_seconds"] for slot in self.slots)):
            return False
        if (not isinstance(stats, dict) or any(type(stats.get(key)) is not int or stats[key] != 0
                                             for key in ("in_flight", "queued"))):
            return False
        if any(slot["status"] not in ("COMPLETED", "BUDGET_BLOCKED", "PENDING", "SKIPPED") for slot in self.slots):
            return False
        self.early_stop = {"reason":"all_source_windows_closed_and_ai_results_drained",
            "actual_elapsed_seconds":elapsed, "initial_max_seconds":self.total_seconds,
            "effective_loop_max_seconds":120., "in_flight":0, "queued":0}
        return True

    def report(self):
        slots=deepcopy(self.slots)
        for slot in slots:
            if slot["status"]=="PENDING":
                slot.update(status="SKIPPED",reason=slot.get("selection_rejection_reason",
                    "no_admitted_visual_candidate_in_source_window"))
        return {"experiment":"controlled_full_frame_comparison_v3_best" if self.selection=="best" else "controlled_full_frame_comparison_v2", "total_seconds":self.total_seconds,
            "selection":self.selection,"prompt_language":self.prompt_language,
            "preparation_seconds":8 if self.selection=="best" else None,
            "candidate_pool_max_frames":6 if self.selection=="best" else None,
            "finish_when_results_ready":self.finish_when_results_ready,
            "initial_max_seconds":self.total_seconds,"actual_elapsed_seconds":self.actual_elapsed_seconds,
            "elapsed_time_basis":"source_frame_received_monotonic_since_first_processed_frame",
            "early_stop_triggered":self.early_stop is not None,"early_stop":deepcopy(self.early_stop),
            "stage_seconds":30,"result_drain_seconds":self.total_seconds-120,"image_scope":"full_frame",
            "samples_per_stage":self.samples_per_stage,"maximum_source_requests":len(self.slots),
            "prompts_are_ground_truth":False,"request_config":deepcopy(self.request_config),"slots":slots}


class ControlledVerificationEngine(AdaptiveVerificationEngine):
    def __init__(self, config, provider, *, schedule, **kwargs):
        super().__init__(config,provider,**kwargs)
        self.schedule=schedule
        self._selection_pool=OrderedDict()
        self._selection_context=None

    def _refresh_selection_pins(self):
        self.schedule.selection_candidate_identities=[list(key) for key in self._selection_pool]

    def _collect_best(self, track, request):
        context=self._selection_context or {}
        label=self.schedule.sources.get(self.schedule.identity(request)) or {}
        slot=next((item for item in self.schedule.slots if item["slot_id"]==label.get("controlled_slot_id")),None)
        if slot is None or slot["status"]!="PENDING":
            track.last_decision.update(action="controlled_wait",reason="prepare_or_outside_best_frame_window")
            return
        key=self.schedule.identity(request)
        quality=context.get("quality") or {}
        if context.get("counted_identity")!=key:
            slot["quality_candidates_seen"]=slot.get("quality_candidates_seen",0)+1
            context["counted_identity"]=key
        if not quality.get("eligible"):
            slot["selection_rejection_reason"]=quality.get("reason","image_quality_unavailable")
            return
        if key not in self._selection_pool:
            self._selection_pool[key]={"slot_id":slot["slot_id"],"quality":deepcopy(quality),
                "source_elapsed_seconds":label["source_elapsed_seconds"],"requests":[],"image":request["image"]}
        entry=self._selection_pool[key]
        target_key=(request["track_id"],request["generation"],request.get("scope"))
        if not any((item["track_id"],item["generation"],item.get("scope"))==target_key for item in entry["requests"]):
            entry["requests"].append({**{name:deepcopy(value) for name,value in request.items() if name!="image"},
                                      "image":entry["image"]})
        if len(self._selection_pool)>6:
            worst=min(self._selection_pool,key=lambda item:(self._selection_pool[item]["quality"]["score"],
                self._selection_pool[item]["source_elapsed_seconds"]))
            self._selection_pool.pop(worst)
        slot["selection_pool_peak_frames"]=max(slot.get("selection_pool_peak_frames",0),len(self._selection_pool))
        self._refresh_selection_pins()
        track.last_decision.update(action="controlled_selecting",reason="bounded_class_blind_best_frame_pool")

    def _finish_best_windows(self, now):
        elapsed=self.schedule.actual_elapsed_seconds
        if elapsed is None:return
        for slot in self.schedule.slots:
            if slot["status"]!="PENDING" or elapsed<slot["target_seconds"]+slot["window_seconds"]:
                continue
            entries=[(key,value) for key,value in self._selection_pool.items() if value["slot_id"]==slot["slot_id"]]
            selected=None
            for key,entry in sorted(entries,key=lambda item:(item[1]["quality"]["score"],item[1]["source_elapsed_seconds"]),reverse=True):
                valid=[request for request in entry["requests"] if self._valid_target(request) is not None]
                if valid:
                    selected=(key,entry,valid);break
            if selected is None:
                slot.update(status="SKIPPED",reason="all_best_frame_targets_stale" if entries else
                    slot.get("selection_rejection_reason","no_quality_candidate_in_selection_window"))
            else:
                key,entry,requests=selected
                slot.update(selection_evidence={"quality":deepcopy(entry["quality"]),"candidate_frames_retained":len(entries),
                    "selected_source_identity":list(key),"selected_source_elapsed_seconds":entry["source_elapsed_seconds"],
                    "selection_elapsed_seconds":elapsed,"tie_break":"latest_source_at_equal_quality","prompts_are_ground_truth":False})
                if self.schedule.admit(requests[0]):
                    for request in requests:
                        track=self._valid_target(request)
                        if track is not None:super()._enqueue(track,request,now)
                    if not any(self.schedule.identity(batch)==key for batch in [*self._pending,*self._futures.values()]):
                        slot.update(status="SKIPPED",reason="selected_source_not_queued")
            for key,_ in entries:self._selection_pool.pop(key,None)
        self._refresh_selection_pins()

    def _enqueue(self, track, request, now):
        if self.schedule.selection=="best":
            self._collect_best(track,request)
            return
        if not self.schedule.admit(request):
            track.last_decision.update(action="controlled_no_admission",reason="outside_slot_or_other_source_frame")
            return
        super()._enqueue(track,request,now)

    def process(self, frame, meta, yolo, pose=None, motion=None, hand_roi=None):
        if self.schedule.selection=="best":
            connected=frame is not None and meta.get("camera_status","CONNECTED")=="CONNECTED"
            regions=self._regions(hand_roi,frame,meta) if connected else []
            clipped={roi.get("hand") for roi in (hand_roi or {}).get("rois",[]) if roi.get("clipped_sides")}
            self._selection_context={"quality":score_frame(frame,regions,clipped_hands=clipped,
                min_quality=self.config.min_image_quality) if connected else {"eligible":False,"reason":"camera_unavailable"}}
            if not self._selection_context["quality"].get("eligible"):
                label=self.schedule.latest_label or {}
                for slot in self.schedule.slots:
                    if slot["slot_id"]==label.get("controlled_slot_id") and slot["status"]=="PENDING":
                        slot["selection_rejection_reason"]=self._selection_context["quality"].get("reason","image_quality_unavailable")
        result=super().process(frame,meta,yolo,pose,motion,hand_roi)
        if self.schedule.selection=="best":
            self._finish_best_windows(float(self.clock()))
            result["events"]=(result.get("events") or [])+self.poll()
            result.update(stats=self.stats(),active_requests=self._public_active_requests(),
                scene_annotation=self._public_scene_annotation(),
                objects=[self._public_track(track) for track in self._tracks.values() if track.visible])
        self.schedule.record_events(result.get("events"))
        if self.schedule.selection=="best":
            active_keys={self.schedule.identity(request) for request in [*self._pending,*self._futures.values()]}
            for slot in self.schedule.slots:
                if slot["status"]=="CLAIMED" and tuple(slot["source_identity"]) not in active_keys:
                    slot.update(status="SKIPPED",reason="selected_source_invalidated_before_send")
        result["controlled_trial"]={"policy":"always_per_event_with_source_slots","not_normal_adaptive_policy":True,
            "selection":self.schedule.selection,"retained_candidate_frames":len(self._selection_pool),
            "slots":deepcopy(self.schedule.slots) if self.schedule.selection=="best" else []}
        return result

    def reset(self, reason="scene_reset"):
        if self.schedule.selection=="best":
            for entry in self._selection_pool.values():
                slot=next(item for item in self.schedule.slots if item["slot_id"]==entry["slot_id"])
                slot["selection_rejection_reason"]="camera_or_scene_reset_"+str(reason)
            self._selection_pool.clear()
            self._refresh_selection_pins()
        return super().reset(reason)

    def close(self):
        if self.schedule.selection=="best":
            for slot in self.schedule.slots:
                if slot["status"]=="PENDING":
                    slot["selection_rejection_reason"]="sampling_ended_before_selection_completed"
        self._selection_pool.clear()
        self._refresh_selection_pins()
        return super().close()


class ControlledVerificationRuntime(_BaseRuntime):
    def __init__(self,args,output_dir,*,schedule):
        if getattr(args, "verification_candidate_freeze", None):
            if __package__:
                from .candidate_runtime_binding import verify_runtime_binding
            else:
                from candidate_runtime_binding import verify_runtime_binding
            verify_runtime_binding(args)
        self.schedule=schedule
        root=Path(args.verification_dir)
        request_cap = len(schedule.slots)
        config=VerificationConfig(enabled=True,image_scope="full_frame",policy="always_per_event",
            operational_policy=getattr(args,"verification_operational_policy","conservative"),
            low_confidence=args.verification_threshold,evidence_window_seconds=0,best_frame_window_seconds=0,
            min_observations=1,max_concurrent=getattr(args,"controlled_max_concurrent",1),max_pending=args.verification_max_pending,
            hourly_call_limit=min(request_cap,args.verification_hourly_calls),daily_call_limit=min(request_cap,args.verification_daily_calls),
            hourly_cost_limit_usd=args.verification_hourly_usd,daily_cost_limit_usd=args.verification_daily_usd,
            max_request_cost_usd=args.verification_max_request_usd,
            max_track_gap_seconds=args.verification_track_gap,
            phone_absence_check=args.phone_missing_check,hand_key_items_check=args.hand_key_items_check,
            hand_key_items=tuple(args.hand_key_object or ("cell phone","computer")),
            input_cost_per_million=args.ai_input_usd_per_million or 0.,
            output_cost_per_million=args.ai_output_usd_per_million or 0.,
            budget_path=str(root/"controlled_budget.sqlite3"),taxonomy_version=verification_runtime._taxonomy_version(args))
        engine=ControlledVerificationEngine(config,verification_runtime._provider(args),schedule=schedule)
        super().__init__(args,output_dir,engine=engine)
        self.logger.directory=root

    def process(self,frame,meta,yolo,pose,motion,hand_roi):
        self.schedule.register(frame,meta)
        result = super().process(frame,meta,yolo,pose,motion,hand_roi)
        if self.schedule.finish_when_results_ready and self.schedule.finish_ready(self.engine.stats()):
            # The shared loop checks this on its next iteration and performs
            # its normal recorder/provider/camera cleanup. Never interrupt a
            # request, sleep on the frame loop or extend the initial bound.
            self.args.max_seconds = 120.
        return result

    def close(self):
        events=super().close()
        self.schedule.record_events(events)
        return events


class ControlledTrialRecorder(_BaseTrialRecorder):
    """Keep admitted source frames recent within existing RAM caps.

    Only this opt-in controlled experiment uses the pinning. The ordinary
    recorder's image validation, result matching, persistence and eviction
    limits remain unchanged; no extra image copies or files are created here.
    """
    def __init__(self, *args, schedule, **kwargs):
        self.schedule = schedule
        super().__init__(*args, **kwargs)

    def observe(self, original, meta, raw_yolo, visual):
        if self.enabled and not self._closed:
            identities=[slot.get("source_identity") for slot in self.schedule.slots]
            identities+=self.schedule.selection_candidate_identities
            for identity in identities:
                if not isinstance(identity, (tuple, list)) or len(identity) != 4:
                    continue
                key = tuple(identity[:3])
                source = self._frames.get(key)
                if source is not None and source.get("pixel_sha256") == identity[3]:
                    self._frames.move_to_end(key)
        return super().observe(original, meta, raw_yolo, visual)


class ControlledReviewedFrameBuffer(_BaseReviewedFrameBuffer):
    """Optional exact-source result display, retaining ordinary RAM limits."""
    def __init__(self, *args, schedule, reviewed_source=False, **kwargs):
        self.schedule=schedule
        self.reviewed_source=bool(reviewed_source)
        super().__init__(*args,**kwargs)

    def _remember(self, packet):
        # Keep admitted sources available for a later L-key review even when
        # acquisition starts in live view. The base class still enforces caps.
        identities=[slot.get("source_identity") for slot in self.schedule.slots]
        identities+=self.schedule.selection_candidate_identities
        for identity in identities:
            if not isinstance(identity,(tuple,list)) or len(identity)!=4:
                continue
            key=tuple(identity[:3])
            source=self._frames.get(key)
            if source is not None and source["meta"].get("source_frame_sha256")==identity[3]:
                self._frames.move_to_end(key)
        return super()._remember(packet)

    def select(self,current,*,reviewed=None):
        return super().select(current,reviewed=self.reviewed_source if reviewed is None else reviewed)


def get_args(argv=None):
    argv=list(sys.argv[1:] if argv is None else argv)
    controlled_parser=argparse.ArgumentParser(add_help=False)
    controlled_parser.add_argument("--prompt-language", choices=("en", "zh"), default="en",
                                   help="Participant action/countdown language; no effect on inference or request windows")
    controlled_parser.add_argument("--controlled-samples-per-stage",type=int,choices=(1,2),default=2,
        help="Source opportunities per 30-second stage: 1 caps this experiment at four requests")
    controlled_parser.add_argument("--controlled-selection",choices=("first","best"),default="first",
        help="Opt-in class-blind best source in 19-22s, after 8s preparation; requires one source per stage")
    controlled_parser.add_argument("--controlled-reviewed-source",action="store_true",
        help="Display completed AI annotations on their exact original source frame")
    controlled_parser.add_argument("--controlled-max-concurrent",type=int,choices=(1,2,3,4),default=1,
        help="Explicit controlled-experiment concurrency; does not increase total call or cost caps")
    controlled_parser.add_argument("--controlled-finish-when-results-ready",action="store_true",
        help="After the 120-second actions, finish when all admitted AI replies have drained")
    controlled,argv=controlled_parser.parse_known_args(argv)
    # Parsing itself never sends images. Cloud still needs both explicit flags.
    for option,value in (("--ai-verification","mock"),("--verification-max-request-usd",".12"),
            ("--verification-hourly-calls","8"),("--verification-daily-calls","8"),
            ("--verification-hourly-usd","1"),("--verification-daily-usd","1"),
            ("--verification-max-pending","8")):
        if not any(item==option or item.startswith(option+"=") for item in argv):argv.extend((option,value))
    args=live_yolo.get_args(argv)
    args.controlled_samples_per_stage=controlled.controlled_samples_per_stage
    args.controlled_prompt_language=controlled.prompt_language
    args.controlled_selection=controlled.controlled_selection
    if args.controlled_selection=="best" and args.controlled_samples_per_stage!=1:
        controlled_parser.error("--controlled-selection best requires --controlled-samples-per-stage 1")
    args.controlled_reviewed_source=controlled.controlled_reviewed_source
    args.controlled_max_concurrent=controlled.controlled_max_concurrent
    args.controlled_finish_when_results_ready=controlled.controlled_finish_when_results_ready
    if controlled.controlled_reviewed_source:
        args.verification_source_view="reviewed"
    elif not any(option=="--verification-source-view" or option.startswith("--verification-source-view=") for option in argv):
        args.verification_source_view="live"
    if args.ai_verification=="off" or args.mode!="single" or not args.visual_features:
        raise ValueError("Controlled comparison requires Single visual features and explicit mock/openai verification")
    if args.recording_mode=="ephemeral":
        raise ValueError("Controlled comparison keeps its budget and structured experiment records locally")
    args.verification_comparison=True
    args.max_seconds=max(TOTAL_SECONDS,120.+getattr(args,"ai_timeout_seconds",20.))
    args.test_action_prompts=False
    args.recognition_memory=False
    # Source slots are a hard experiment bound. Explicitly LOWER caller
    # limits remain lower; USD limits never increase without explicit flags.
    request_cap=4*args.controlled_samples_per_stage
    args.verification_hourly_calls=min(request_cap,args.verification_hourly_calls)
    args.verification_daily_calls=min(request_cap,args.verification_daily_calls)
    args.verification_max_pending=min(request_cap,args.verification_max_pending)
    args.verification_max_concurrent=args.controlled_max_concurrent
    return args


def _experiment_request_config(args):
    """Safe reproducibility metadata only: no key, payload, or image bytes."""
    return {"provider":args.ai_verification,"model":args.ai_model,
        "operational_policy":getattr(args,"verification_operational_policy","conservative"),
        "ai_scene_discovery":getattr(args,"ai_scene_discovery",False),
        "context_view_policy":getattr(args,"ai_context_view_policy","targeted"),
        "reasoning_effort":getattr(args,"ai_reasoning_effort",None),
        "response_style":getattr(args,"ai_response_style","standard"),
        "max_output_tokens":getattr(args,"ai_max_output_tokens",2048),
        "timeout_seconds":getattr(args,"ai_timeout_seconds",20.),
        "track_gap_seconds":getattr(args,"verification_track_gap",.8),
        "max_concurrent":getattr(args,"controlled_max_concurrent",1),"max_pending":args.verification_max_pending,
        "hourly_call_limit":args.verification_hourly_calls,"daily_call_limit":args.verification_daily_calls,
        "hourly_cost_limit_usd":args.verification_hourly_usd,"daily_cost_limit_usd":args.verification_daily_usd,
        "max_request_cost_usd":args.verification_max_request_usd,
        "input_usd_per_million":args.ai_input_usd_per_million or 0.,
        "output_usd_per_million":args.ai_output_usd_per_million or 0.}


def run(args):
    if getattr(args, "verification_candidate_freeze", None):
        if __package__:
            from .candidate_runtime_binding import verify_runtime_binding
        else:
            from candidate_runtime_binding import verify_runtime_binding
        verify_runtime_binding(args)
    schedule=ControlledSchedule(total_seconds=args.max_seconds,request_config=_experiment_request_config(args),
        samples_per_stage=getattr(args,"controlled_samples_per_stage",2),
        finish_when_results_ready=getattr(args,"controlled_finish_when_results_ready",False),
        selection=getattr(args,"controlled_selection","first"),
        prompt_language=getattr(args,"controlled_prompt_language","en"))
    base=Path(args.verification_dir) if args.verification_dir else (
        Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parents[2]/"data"/"Camera"/"cameraActivityDataCollection")/"verification"/"controlled_trials"
    directory=local_path(base/(datetime.now(timezone.utc).strftime("controlled_%Y%m%dT%H%M%SZ_")+uuid4().hex[:10]))
    directory.mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    args.verification_dir=str(directory)
    reviewed_source=getattr(args,"verification_source_view","live")=="reviewed"
    plan={**schedule.report(),"slots":deepcopy(schedule.slots),"reviewed_source_preview":reviewed_source}
    (directory/"control_plan.json").write_text(json.dumps(plan,indent=2),encoding="utf-8")
    original_compose=live_yolo.compose_display
    def compose(original,outputs,meta,state,cv2,np):
        label=schedule.latest_label
        if label:
            state["test_action_prompt"] = format_action_prompt(label, selection=schedule.selection,
                                                               language=schedule.prompt_language)
        # Initialize once for standalone compose callers; then respect L.
        state.setdefault("verification_source_view",reviewed_source)
        return original_compose(original,outputs,meta,state,cv2,np)
    def runtime_factory(runtime_args,output_dir):
        return ControlledVerificationRuntime(runtime_args,output_dir,schedule=schedule)
    def recorder_factory(*recorder_args, **recorder_kwargs):
        return ControlledTrialRecorder(*recorder_args, schedule=schedule, **recorder_kwargs)
    def review_buffer_factory(*buffer_args,**buffer_kwargs):
        return ControlledReviewedFrameBuffer(*buffer_args,schedule=schedule,
            reviewed_source=reviewed_source,**buffer_kwargs)
    try:
        with patch.object(verification_runtime,"VerificationRuntime",runtime_factory),patch.object(live_yolo,"compose_display",compose),patch.object(verification_review,"ReviewedFrameBuffer",review_buffer_factory),patch.object(verification_trial,"VerificationTrialRecorder",recorder_factory):
            live_yolo.run(args)
    finally:
        (directory/"control_schedule.json").write_text(json.dumps({**schedule.report(),"reviewed_source_preview":reviewed_source},indent=2,allow_nan=False),encoding="utf-8")
        print("Controlled experiment schedule: "+str(directory))


if __name__=="__main__":
    run(get_args())
