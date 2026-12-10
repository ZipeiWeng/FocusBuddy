"""Monitor current FocusBuddy metadata and optionally play one short alert."""

from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import time
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_collection.Camera.ai_pose_paths import local_path
from data_fusion.focus_decision import FusionConfig, RULE_VERSION, TaskProfile
from data_fusion.focus_learning import classify_activity
from data_fusion.focus_live import EvidencePoller, LiveFocus
from data_fusion.focus_live_review import LiveReview
from data_fusion.focus_review import FusionReviewer, MockReviewProvider, OpenAIReviewProvider


RELATIONS = {
    "work_related": "工作相关",
    "possibly_unrelated": "可能与任务无关",
    "insufficient_evidence": "证据不足",
    "break_or_away": "休息或离开",
}


class ContextQuestions:
    """Request a task-context label only for sustained observed interaction."""

    def __init__(self):
        self.evidence = {}
        self.asked = set()
        self.previous = None
        self.streak = 0
        self.idle_question_asked = False

    def observe(self, incoming, now):
        self.evidence.update((item.evidence_id, item) for item in incoming if item.source in {"pc", "browser"})
        limit = now - timedelta(seconds=30)
        self.evidence = {key: item for key, item in self.evidence.items() if item.observed_at >= limit}

    def question(self, row):
        if row["activity"] == "present_after_inactivity":
            self.previous = None
            self.streak = 0
            if self.idle_question_asked:
                return None
            self.idle_question_asked = True
            return {"event": "ask_idle_activity", "source": "camera", "window_end_utc": row["window_end_utc"]}
        if row["activity"] in {"computer_interaction", "possible_phone_use", "mixed_device_activity", "scheduled_break"}:
            self.idle_question_asked = False
        context = None
        if row["relation"] == "insufficient_evidence" and row["activity"] == "computer_interaction":
            items = [self.evidence.get(reference["evidence_id"]) for reference in row["evidence"]]
            browser = next((item for item in items if item is not None and item.source == "browser"), None)
            pc = next((item for item in items if item is not None and item.source == "pc"), None)
            if browser is not None:
                context = ("browser", browser.values.get("domain"), browser.values.get("title"))
            elif pc is not None and pc.values.get("surface") != "browser_window":
                context = ("pc", pc.values.get("process"), pc.values.get("title"))
        self.streak = self.streak + 1 if context is not None and context == self.previous else int(context is not None)
        self.previous = context
        if self.streak < 3 or context in self.asked or not context[1]:
            return None
        self.asked.add(context)
        source, name, title = context
        fields = {"source": source, "context": name, "title": title or ""}
        return {"event": "ask_if_work_related", "window_end_utc": row["window_end_utc"], **fields}


def _utc_now():
    return datetime.now(timezone.utc)


def _beep():
    import winsound

    try:
        winsound.Beep(880, 200)
    except RuntimeError:
        winsound.PlaySound("SystemExclamation", winsound.SND_ALIAS | winsound.SND_ASYNC)


def _test_beep(kind):
    import winsound

    if kind == "single_window":
        winsound.Beep(1250, 100)
    else:
        winsound.Beep(520, 160)
        time.sleep(.09)
        winsound.Beep(520, 160)


def _alert_types(row, testing):
    alerts = {}
    active_distraction = row.get("unrelated_streak_windows", 0) > 0
    if testing and (active_distraction or row.get("test_workstation_status") == "workstation_empty"):
        alerts["single_window"] = "task_unrelated" if active_distraction else "workstation_empty"
    if row["alert"] or (testing and row.get("test_workstation_sustained")):
        alerts["sustained"] = "task_unrelated" if row["alert"] else "workstation_empty"
    return alerts


def _alert_is_current(row, now, config):
    end = datetime.fromisoformat(row["window_end_utc"].replace("Z", "+00:00"))
    return bool(_alert_types(row, False)) and 0 <= (now - end).total_seconds() < config.window_seconds


def _sound_events(row, *, is_latest, config, sound, testing):
    events = []
    for kind, reason in _alert_types(row, testing).items():
        at = _utc_now()
        end = datetime.fromisoformat(row["window_end_utc"].replace("Z", "+00:00"))
        if not is_latest or not 0 <= (at - end).total_seconds() < config.window_seconds:
            state = "skipped_expired"
        elif not sound:
            state = "sound_disabled"
        else:
            try:
                if testing:
                    if kind == "sustained" and events and events[-1]["status"] == "played":
                        time.sleep(.18)
                    _test_beep(kind)
                else:
                    _beep()
                state = "played"
            except (OSError, RuntimeError):
                state = "audio_unavailable"
        events.append({"kind": kind, "reason": reason, "status": state, "attempt_utc": at.isoformat()})
    return events


def _parse_args(argv):
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--timeline", type=Path, action="append", default=[], help="Live PC/Browser file or daily directory")
    parser.add_argument("--phone", type=Path, action="append", default=[], help="Live Phone file or daily directory")
    parser.add_argument("--camera", type=Path, help="Live C verification file or daily directory")
    parser.add_argument("--camera-observations", type=Path, help="Matching Camera observation file or daily directory")
    parser.add_argument("--output-parent", type=Path, default=Path("data/Fusion/live_monitor"))
    parser.add_argument("--duration-seconds", type=int, default=0, help="0 keeps running until Ctrl+C or the stop file")
    parser.add_argument("--stop-file", type=Path, help="Stop when this optional file exists")
    parser.add_argument("--sound", action="store_true", help="Play a short local system alert when a live rule triggers")
    parser.add_argument("--test-alerts", action="store_true", help="Test short high single-window and double low sustained cues separately")
    parser.add_argument("--review-unknown", action="store_true", help="Emit a local question for sustained active unknown contexts")
    parser.add_argument("--watch-profile", action="store_true", help="Load task context corrections from the same profile file")
    parser.add_argument("--local-model", type=Path, help="Evaluate a task-specific candidate model alongside the live rule")
    parser.add_argument("--ai", choices=("off", "mock", "cloud"), default="off")
    parser.add_argument("--allow-cloud", action="store_true", help="Send only enumerated focus evidence to OpenAI")
    parser.add_argument("--model", help="OpenAI model ID for cloud review")
    parser.add_argument("--input-usd-per-million", help="Current input rate for the chosen model")
    parser.add_argument("--output-usd-per-million", help="Current output rate for the chosen model")
    parser.add_argument("--max-usd", help="Positive estimated cost cap for this run")
    parser.add_argument("--max-review-calls", type=int, default=4)
    args = parser.parse_args(argv)
    if not (args.timeline or args.phone or args.camera):
        parser.error("supply at least one live evidence source")
    if args.camera_observations is not None and args.camera is None:
        parser.error("--camera-observations requires --camera")
    if args.duration_seconds < 0:
        parser.error("--duration-seconds must be nonnegative")
    if args.sound and sys.platform != "win32":
        parser.error("--sound requires Windows")
    if args.ai == "cloud" and not all((args.allow_cloud, args.model, args.input_usd_per_million,
                                       args.output_usd_per_million, args.max_usd)):
        parser.error("cloud review requires consent, model, both token rates and a cost cap")
    return args


def _reviewer(args):
    if args.ai == "off":
        return None
    if args.ai == "mock":
        return FusionReviewer(MockReviewProvider(), mode="mock", max_calls=args.max_review_calls)
    from data_collection.Camera.ai_pose_client import AnnotationServiceError, load_api_key, post_response

    try:
        key = load_api_key()
    except AnnotationServiceError:
        print("云端复核密钥不可用，本轮继续使用本地判断。", flush=True)
        return None
    provider = OpenAIReviewProvider(
        lambda payload, deadline: post_response(payload, key, timeout=deadline),
        allow_cloud=args.allow_cloud, model=args.model, input_usd_per_million=args.input_usd_per_million,
        output_usd_per_million=args.output_usd_per_million,
    )
    reviewer = FusionReviewer(provider, mode="cloud", authorize_cloud=args.allow_cloud, timeout_seconds=8,
                              max_calls=args.max_review_calls, max_usd=args.max_usd,
                              reservation_usd=provider.required_reservation_usd)
    if reviewer.max_usd < reviewer.reservation_usd:
        raise ValueError("review budget must cover the required reservation for one request")
    return reviewer


def main(argv=None):
    args = _parse_args(argv)
    profile_path = local_path(args.profile)
    profile_text = profile_path.read_text(encoding="utf-8-sig")
    profile = TaskProfile.from_dict(json.loads(profile_text))
    config = FusionConfig(idle_reading_max_seconds=FusionConfig.away_idle_seconds)
    model = json.loads(local_path(args.local_model).read_text(encoding="utf-8")) if args.local_model else None
    reviewer = _reviewer(args)
    poller = EvidencePoller(timeline=args.timeline, phone=args.phone, camera=args.camera,
                            observations=args.camera_observations)
    folder = local_path(args.output_parent) / ("focus_live_" + uuid4().hex[:16])
    folder.mkdir(parents=True, exist_ok=False)
    (folder / ".gitignore").write_text("*\n", encoding="utf-8")
    stop_file = local_path(args.stop_file) if args.stop_file else folder / "stop"
    start = _utc_now()
    monitor = LiveFocus(profile, start_utc=start, config=config, include_review_context=reviewer is not None,
                        include_workstation=args.test_alerts)
    fallback = LiveReview(reviewer) if reviewer else None
    review_statuses = Counter()
    cloud_calls = 0
    started_monotonic = time.monotonic()
    relations = Counter()
    sounds = Counter()
    test_sounds = Counter()
    alerts = 0
    reviews = 0
    questions = ContextQuestions() if args.review_unknown else None
    stop_reason = "completed"
    print(f"FocusBuddy · {profile.task_id} · Ctrl+C 停止", flush=True)
    print(json.dumps({"directory": str(folder), "stop_file": str(stop_file),
                      "window_seconds": config.window_seconds, "sound_enabled": args.sound,
                      "test_alerts": args.test_alerts}), flush=True)

    def record_review(result):
        nonlocal cloud_calls
        if result is None:
            return
        review_statuses[result["status"]] += 1
        cloud_calls += int(result["cloud_provider_attempted"])
        with (folder / "semantic_reviews.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
        if result["status"] == "budget_exhausted" and review_statuses["budget_exhausted"] == 1:
            print("云端复核已达到本次运行的预算或次数上限。", flush=True)

    try:
        with (folder / "decisions.jsonl").open("x", encoding="utf-8") as stream:
            while not stop_file.exists():
                if args.duration_seconds and time.monotonic() - started_monotonic >= args.duration_seconds:
                    stop_reason = "duration_elapsed"
                    break
                if args.watch_profile:
                    try:
                        replacement = profile_path.read_text(encoding="utf-8-sig")
                        if replacement != profile_text:
                            candidate = TaskProfile.from_dict(json.loads(replacement))
                            profile_text = replacement
                            if candidate != profile:
                                profile = candidate
                                monitor = LiveFocus(profile, start_utc=_utc_now(), config=config,
                                                    include_review_context=fallback is not None,
                                                    include_workstation=args.test_alerts)
                                if questions is not None:
                                    questions = ContextQuestions()
                                print(json.dumps({"event": "profile_updated", "task_id": profile.task_id}), flush=True)
                    except (OSError, ValueError):
                        # A partial write or invalid edit leaves the last valid task active.
                        pass
                incoming = tuple(poller.read())
                now = _utc_now()
                if questions is not None:
                    questions.observe(incoming, now)
                monitor.ingest(incoming, received_utc=now)
                batch = monitor.advance(now)
                if fallback is not None:
                    record_review(fallback.take())
                for index, row in enumerate(batch):
                    context = row.pop("_review_context", None)
                    alerts += int(row["alert"])
                    events = _sound_events(row, is_latest=index == len(batch) - 1, config=config,
                                           sound=args.sound, testing=args.test_alerts)
                    state = next((event["status"] for event in events if event["kind"] == "sustained"), "not_requested")
                    test_sounds.update((event["kind"], event["status"]) for event in events)
                    sounds[state] += 1
                    relations[row["relation"]] += 1
                    result = {**row, "delivery_utc": _utc_now().isoformat(), "sound_status": state,
                              "source_read_errors": dict(poller.source_errors)}
                    if args.test_alerts:
                        result["test_sound_events"] = events
                    if model is not None:
                        result["local_model"] = classify_activity(model, row)
                    if fallback is not None and index == len(batch) - 1:
                        result["semantic_review_dispatch"] = fallback.submit(result, context)
                    if questions is not None and index == len(batch) - 1:
                        question = questions.question(row)
                        if question is not None:
                            print(json.dumps(question, ensure_ascii=False), flush=True)
                            result["context_review_requested"] = {"source": question["source"]}
                            reviews += 1
                    stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    alert_text = " · 提醒" if row["alert"] else ""
                    print(f"{row['window_end_utc']}  {RELATIONS[row['relation']]}{alert_text}", flush=True)
                time.sleep(.5)
            else:
                stop_reason = "stop_file"
    except KeyboardInterrupt:
        stop_reason = "keyboard_interrupt"
    except Exception:
        stop_reason = "monitor_error"
        raise
    finally:
        if fallback is not None:
            record_review(fallback.close())
        summary = {
            "task_id": profile.task_id, "rule_version": RULE_VERSION, "start_utc": start.isoformat(),
            "end_utc": _utc_now().isoformat(), "stop_reason": stop_reason, "decisions": sum(relations.values()),
            "relation_counts": dict(relations), "alerts": alerts, "sound_statuses": dict(sounds),
            "sound_enabled": args.sound, "context_review_requests": reviews, "real_api_requests": cloud_calls,
            "semantic_review_mode": args.ai if reviewer is not None else "off",
            "semantic_review_statuses": dict(review_statuses),
            "test_alerts": args.test_alerts,
            "test_cue_counts": {f"{kind}/{state}": count for (kind, state), count in test_sounds.items()} if args.test_alerts else {},
        }
        (folder / "run.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    main()
