"""Four-source focus checks using synthetic data and an in-process reviewer."""

from contextlib import redirect_stdout
import csv
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from data_collection.PC.unified_activity import FIELDS, make_browser_record, make_pc_record


BASE = datetime(2026, 12, 10, 10, tzinfo=timezone.utc)


def at(seconds):
    return BASE + timedelta(seconds=seconds)


def stamp(seconds):
    return at(seconds).isoformat()


def csv_file(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class AdapterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_timeline_keeps_pc_and_browser_distinct_and_marks_unfocused(self):
        from data_fusion.focus_evidence import read_timeline

        path = self.folder / "activity_timeline.csv"
        event = {"browser": "chrome", "event_type": "page_focused", "domain": "docs.example",
                 "page_title": "Draft report", "event_at_utc": stamp(0), "received_at_utc": stamp(0)}
        tab = make_browser_record(event)
        csv_file(path, FIELDS, [make_pc_record(stamp(0), "chrome.exe", 0), tab, tab,
                             make_browser_record({**event, "event_type": "page_unfocused", "event_at_utc": stamp(5)})])
        observations = list(read_timeline(path))
        self.assertEqual([item.source for item in observations], ["pc", "browser", "browser"])
        self.assertEqual(observations[0].values["surface"], "browser_window")
        self.assertEqual(observations[1].values["domain"], "docs.example")
        self.assertEqual(observations[2].values["event"], "page_unfocused")
        self.assertFalse(observations[2].values["domain"])

    def test_phone_ignores_rejected_observation_and_uses_receipt_timestamp(self):
        from data_fusion.focus_evidence import read_phone

        path = self.folder / "phone_activity.csv"
        rows = [
            (0, "iphone_shortcuts", "ChatWork", "opened"),
            (5, "iphone_shortcuts", "unknown", "device_locked"),
            (8, "iphone_shortcuts_observation_ignored", "AnotherApp", "foreground_observed"),
            (8, "iphone_shortcuts_observation_ignored", "unknown", "device_unlocked"),
            (10, "iphone_shortcuts_observation", "ChatWork", "foreground_observed"),
            (10, "iphone_shortcuts_observation", "unknown", "device_unlocked"),
        ]
        csv_file(path, ("received_at_utc", "source", "app", "event"), [
            {"received_at_utc": stamp(offset), "source": source, "app": app, "event": event}
            for offset, source, app, event in rows
        ])
        observations = list(read_phone(path))
        self.assertFalse(any(item.available_at == at(8) for item in observations))
        self.assertTrue(any(item.values["status"] == "locked" and item.available_at == at(5)
                            for item in observations))
        resumed = [item for item in observations if item.available_at == at(10) and item.values["status"] == "active"]
        self.assertEqual(len(resumed), 1)
        self.assertEqual(resumed[0].values["app"].casefold(), "chatwork")
        self.assertIs(resumed[0].values["unlocked_at_report"], True)
        self.assertNotIn("unlocked_at_report", observations[0].values)
        self.assertEqual(resumed[0].observed_at, resumed[0].available_at)

    def test_late_close_of_old_app_neither_clears_nor_refreshes_new_foreground(self):
        from data_fusion.focus_evidence import read_phone

        path = self.folder / "phone_activity.csv"
        fields = ("received_at_utc", "source", "app", "event")
        for opened in ("opened", "foreground_observed"):
            with self.subTest(opened=opened):
                rows = [(0, "Mail", "opened"), (2, "Video App", opened),
                        (3, "Mail", "closed"), (3, "unknown", "device_unlocked"),
                        (21, "Mail", "closed"), (22, "video%20app", "closed")]
                csv_file(path, fields, [dict(zip(fields, (stamp(t), "iphone_shortcuts", name, kind)))
                                       for t, name, kind in rows])
                items = list(read_phone(path))
                self.assertEqual([(item.observed_at, item.available_at, item.values["status"], item.values["app"])
                                  for item in items], [
                    (at(0), at(0), "active", "Mail"), (at(2), at(2), "active", "Video App"),
                    (at(22), at(22), "inactive", None)])

    def test_unrelated_close_cannot_mask_phone_stop_events(self):
        from data_fusion.focus_evidence import read_phone

        path = self.folder / "phone_activity.csv"
        fields = ("received_at_utc", "source", "app", "event")
        for event, name, expected in (("closed", "unknown", "inactive"), ("closed", "Video", "inactive"),
                                      ("device_locked", "unknown", "locked"),
                                      ("disconnected", "unknown", "disconnected"),
                                      ("device_unlocked", "unknown", "unknown")):
            with self.subTest(event=event, name=name):
                rows = [(0, "Video", "opened"), (1, "Mail", "closed"), (2, name, event)]
                if event != "device_unlocked":
                    rows.append((2, "Mail", "closed"))
                csv_file(path, fields, [dict(zip(fields, (stamp(t), "iphone_shortcuts", app, kind)))
                                       for t, app, kind in rows])
                items = list(read_phone(path))
                self.assertEqual([(item.observed_at, item.values["status"]) for item in items],
                                 [(at(0), "active"), (at(2), expected)])
                self.assertIsNone(items[-1].values["app"])

    def test_older_device_lock_arriving_after_measured_unlock_cannot_regress_state(self):
        from data_fusion.focus_evidence import read_phone

        path = self.folder / "phone_measured_test.csv"
        values = [(0, 1, "unknown", "device_locked"), (8, 9, "unknown", "device_unlocked"),
                  (3, 10, "unknown", "device_locked"), (11, 12, "Reference", "opened")]
        csv_file(path, ("received_at_utc", "event_at_utc", "source", "app", "event"), [
            {"received_at_utc": stamp(received), "event_at_utc": stamp(observed),
             "source": "iphone_shortcuts", "app": app, "event": event}
            for observed, received, app, event in values
        ])
        last = list(read_phone(path))[-1]
        self.assertEqual(last.available_at, at(12))
        self.assertEqual(last.values["status"], "active")

    def test_explicit_phone_lock_carries_across_adjacent_utc_logs(self):
        from data_fusion.focus_evidence import read_phone

        earlier = self.folder / "phone_activity_2026-12-10.csv"
        later = self.folder / "phone_activity_2026-12-11.csv"
        fields = ("received_at_utc", "source", "app", "event")
        csv_file(earlier, fields, [dict(zip(fields, ("2026-12-10T23:59:59Z", "iphone_shortcuts", "unknown", "device_locked")))])
        csv_file(later, fields, [dict(zip(fields, row)) for row in (
            ("2026-12-11T00:00:01Z", "iphone_shortcuts", "Reference", "opened"),
            ("2026-12-11T00:00:02Z", "iphone_shortcuts_observation", "Reference", "foreground_observed"),
            ("2026-12-11T00:00:02Z", "iphone_shortcuts_observation", "unknown", "device_unlocked"),
        )])
        self.assertEqual([item.values["status"] for item in read_phone(earlier, later)],
                         ["locked", "locked", "active"])

    def test_study_record_uses_only_executed_c_and_accepted_labels(self):
        from data_fusion.focus_evidence import read_camera

        path = self.folder / "observations.jsonl"

        def row(frame, execution):
            source = {"session_id": "synthetic", "frame_id": frame, "sample_id": f"s{frame}",
                      "timestamp_utc": stamp(frame), "source_frame_sha256": "a" * 64}
            arm = {"source_identity": source, "execution_status": execution,
                   "status": "OK" if execution == "EXECUTED" else "UNAVAILABLE", "model_sha256": "b" * 64,
                   "predictions": [{"canonical_class": "cell phone", "class_name": "cell phone",
                                    "source": "ai", "accepted": True, "bbox_xyxy": [5, 5, 12, 12]},
                                   {"canonical_class": "bottle", "class_name": "bottle", "source": "ai",
                                    "accepted": False, "bbox_xyxy": [1, 1, 3, 3]}]}
            a = {**arm, "execution_status": "EXECUTED", "status": "OK", "predictions": [
                {"class_name": "person", "canonical_class": "person", "source": "local",
                 "accepted": True, "bbox_xyxy": [1, 1, 13, 13]}]}
            return {"kind": "frame", "source_identity": source, "phase": "runtime", "arms": {"A": a, "C": arm}}

        jsonl(path, [row(1, "EXECUTED"), row(2, "NOT_EXECUTED")])
        active, skipped = read_camera(path, format="study_records")
        self.assertIn("cell phone", active.values["adopted_labels"])
        self.assertNotIn("bottle", active.values["adopted_labels"])
        self.assertNotIn("person", active.values["adopted_labels"])
        self.assertEqual(skipped.values["status"], "unavailable")
        self.assertFalse(skipped.values["adopted_labels"])

    def test_formal_camera_pairs_matching_geometry_and_retains_disconnection(self):
        from data_fusion.focus_evidence import read_camera

        verification = self.folder / "camera_verification_v1.csv"
        visual = self.folder / "camera_observations_v4.csv"

        def identity(frame):
            return {"session_id": "synthetic", "frame_id": frame, "sample_id": f"s{frame}",
                    "timestamp_utc": stamp(frame)}

        def adopted(frame, *, bundle_hash="a" * 64):
            source = {**identity(frame), "source_frame_sha256": "a" * 64}
            bundle = {**source, "contract": "local_then_ai_current_frame_v1", "operational_policy": "local_then_ai",
                      "source_frame_sha256": bundle_hash, "verification_snapshot_current": True,
                      "effective_predictions": [{"class_name": "cell phone", "accepted": True,
                        "bbox_xyxy": [10, 10, 25, 25], "source": "ai_cache", "model_name": "image-review"}]}
            return {**identity(frame), "event_type": "observation", "schema_version": "camera_verification_v1",
                    "status": "OK", "evidence_json": json.dumps({**source, "current_predictions": bundle})}

        def observed(frame, *, hand_frame=None, disconnected=False):
            hand = {**identity(frame if hand_frame is None else hand_frame), "source_frame_sha256": "a" * 64,
                    "hand_status": {"left": {"status": "RELIABLE", "reasons": []}},
                    "rois": [{"hand": "left", "wrist_xy": [15, 15]}]}
            return {**identity(frame), "camera_status": "DISCONNECTED" if disconnected else "CONNECTED",
                    "yolo_inference_status": "NOT_RUN" if disconnected else "OK", "pose_status": "OK",
                    "frame_width": 320, "frame_height": 240, "yolo_model_name": "yolo26m.pt",
                    "camera_motion_status": "STABLE", "yolo_detections_json": "[]", "hand_roi_json": json.dumps(hand)}

        first = adopted(1)
        csv_file(verification, first, [first, {**first, "event_type": "verification_result"}, adopted(2),
                                       adopted(3, bundle_hash="b" * 64)])
        visual_rows = [observed(1), observed(2, hand_frame=1), observed(3), observed(4, disconnected=True)]
        csv_file(visual, visual_rows[0], visual_rows)
        valid, stale_wrist, conflict, disconnected = read_camera(verification, observations=visual)
        self.assertEqual((valid.values["status"], valid.values["interaction"], valid.values["interaction_source"]),
                         ("ok", "phone_near_hand", "ai_cache"))
        self.assertIn("cell phone", stale_wrist.values["adopted_labels"])
        self.assertEqual(stale_wrist.values["interaction"], "unknown")
        self.assertFalse(conflict.values["adopted_labels"])
        self.assertEqual(conflict.values["interaction"], "unknown")
        self.assertEqual(disconnected.values["status"], "disconnected")
        self.assertIsNone(disconnected.values["present"])


class ReviewerTests(unittest.TestCase):
    def setUp(self):
        from data_fusion.focus_review import ReviewEvidence

        self.evidence = [ReviewEvidence("LOCAL_PRIVATE_PROCESS_LABEL", "pc", "unmatched_context", "unmatched"),
                         ReviewEvidence("LOCAL_PRIVATE_DOMAIN_LABEL", "browser", "foreground_browser", "unknown")]

    def test_mock_transmits_only_enum_fields_and_remaps_citations(self):
        from data_fusion.focus_review import FusionReviewer

        calls = []

        def provider(payload, timeout):
            calls.append((payload, timeout))
            return {"advice": "work_related", "evidence_ids": ["e2"], "estimated_cost_usd": 0}

        provider.is_mock = True
        result = FusionReviewer(provider, mode="mock").review("browser_reading", self.evidence)
        self.assertEqual(result["status"], "advised")
        self.assertEqual(result["evidence_ids"], [self.evidence[1].evidence_id])
        self.assertEqual(len(calls), 1)
        payload, _ = calls[0]
        self.assertEqual(set(payload), {"schema_version", "activity", "evidence"})
        self.assertEqual(set(payload["evidence"][0]), {"id", "source", "kind", "task_match"})
        self.assertNotIn("LOCAL_PRIVATE", json.dumps(payload))

    def test_invalid_citations_fail_closed(self):
        from data_fusion.focus_review import FusionReviewer

        def provider(payload, timeout):
            return {"advice": "possibly_unrelated", "evidence_ids": ["e99"], "estimated_cost_usd": 0}

        provider.is_mock = True
        result = FusionReviewer(provider, mode="mock").review("browser_reading", self.evidence)
        self.assertEqual((result["status"], result["advice"]), ("invalid_response", "unknown"))
        self.assertFalse(result["evidence_ids"])

    def test_server_timeout_does_not_adopt_or_retry_response(self):
        from data_fusion.focus_review import FusionReviewer

        release = Event()
        self.addCleanup(release.set)

        def provider(payload, timeout):
            release.wait(2)
            return {"advice": "possibly_unrelated", "evidence_ids": ["e1"]}

        provider.is_mock = True
        reviewer = FusionReviewer(provider, mode="mock", timeout_seconds=.05, max_calls=1)
        timed_out = reviewer.review("browser_reading", self.evidence)
        self.assertEqual((timed_out["status"], timed_out["advice"]), ("timeout", "unknown"))
        self.assertFalse(timed_out["evidence_ids"])
        release.set()
        exhausted = reviewer.review("browser_reading", self.evidence)
        self.assertEqual(exhausted["status"], "budget_exhausted")
        self.assertFalse(exhausted["request_attempted"])

    def test_cloud_protected_by_consent_and_pre_request_cost_reservation(self):
        from data_fusion.focus_review import FusionReviewer

        calls = []

        def provider(payload, timeout):
            calls.append(payload)
            return {"advice": "unknown", "evidence_ids": []}

        # The mock transport below exercises the cloud guard without network access.
        provider.is_mock = False
        provider.required_reservation_usd = ".01"
        self.assertEqual(FusionReviewer(provider).review("browser_reading", self.evidence)["status"], "disabled")
        self.assertEqual(FusionReviewer(provider, mode="cloud").review("browser_reading", self.evidence)["status"],
                         "unauthorized")
        self.assertFalse(calls)
        reviewer = FusionReviewer(provider, mode="cloud", authorize_cloud=True, max_calls=2,
                                  max_usd=".015", reservation_usd=".01")
        self.assertEqual(reviewer.review("browser_reading", self.evidence)["status"], "ambiguous")
        second = reviewer.review("browser_reading", self.evidence)
        self.assertEqual(second["status"], "budget_exhausted")
        self.assertFalse(second["request_attempted"])
        self.assertEqual(len(calls), 1)


def evidence(source, seconds, values, *, available=None, evidence_id=None):
    from data_fusion.focus_evidence import Evidence

    kinds = {"camera": "camera_sample", "pc": "pc_sample", "browser": "browser_event", "phone": "phone_event"}
    return Evidence(evidence_id or f"{source}-{seconds}", source, at(seconds),
                    at(seconds if available is None else available), kinds[source], values)


def pc(seconds, *, process="editor.exe", title="Project report", idle=0, browser=False):
    return evidence("pc", seconds, {"status": "ok", "process": process, "title": title,
                    "surface": "browser_window" if browser else "application", "idle_seconds": idle})


def browser_page(seconds, *, title="Course notes", process="chrome.exe", domain="docs.example",
                 event="page_focused", status="ok"):
    return evidence("browser", seconds, {"status": status, "process": process, "title": title,
                    "surface": "main_tab", "domain": domain, "event": event})


def camera(seconds, *, near=False, status="ok", present=True):
    return evidence("camera", seconds, {"status": status, "present": present, "model_version": "yolo26m",
                    "pose_status": "ok", "interaction": "phone_near_hand" if near else "unknown",
                    "interaction_source": "ai_cache" if near else None})


def phone(seconds, *, app="TeamChat", status="active", available=None):
    return evidence("phone", seconds, {"status": status, "app": app, "event": "opened",
                    "receipt_basis": "receipt_only" if available is None else "device_event_time",
                    "delay_seconds": None if available is None else available-seconds}, available=available)


class FocusDecisionTests(unittest.TestCase):
    def setUp(self):
        from data_fusion.focus_decision import TaskProfile

        self.profile = TaskProfile.from_dict({"task_id": "write-project-report",
            "work_pc": [{"process": "editor.exe", "title_contains": "Project report"}],
            "unrelated_pc": [{"process": "editor.exe", "title_contains": "Personal draft"}],
            "work_browser": [{"domain": "docs.example", "title_contains": "Course notes"}],
            "unrelated_browser": [{"domain": "docs.example", "title_contains": "Personal diary"}],
            "work_phone": [{"app": "TeamChat"}], "unrelated_phone": [{"app": "Videos"}],
        })

    def decide(self, observations, *, end=5, reviewer=None, profile=None, config=None):
        from data_fusion.focus_decision import FusionConfig, infer_focus

        return infer_focus(observations, profile=profile or self.profile, start_utc=stamp(0), end_utc=stamp(end),
                           reviewer=reviewer, config=config or FusionConfig())

    def test_same_browser_and_domain_change_relevance_with_task_context(self):
        observations = [pc(4, process="chrome.exe", title="unused PC title", browser=True), browser_page(4),
                        pc(9, process="chrome.exe", title="unused PC title", browser=True),
                        browser_page(9, title="Personal diary")]
        course, personal = self.decide(observations, end=10)
        self.assertEqual((course["local_relation"], personal["local_relation"]),
                         ("work_related", "possibly_unrelated"))
        self.assertEqual(course["activity"], personal["activity"])
        self.assertFalse(personal["alert"])
        self.assertEqual({item["source"] for item in course["evidence"]}, {"pc", "browser"})
        self.assertNotIn("Course notes", json.dumps(course))

    def test_short_switch_cannot_carry_over_to_unrelated_alert(self):
        observations = [pc(4), camera(4), pc(9, title="Personal draft"), camera(9), pc(14), camera(14)]
        observations.extend(item for time in (19, 24, 29, 34) for item in
                            (pc(time, title="Personal draft"), camera(time)))
        decision = self.decide(observations, end=35)
        self.assertEqual([row["local_relation"] for row in decision[:3]],
                         ["work_related", "possibly_unrelated", "work_related"])
        self.assertEqual([row["alert"] for row in decision], [False, False, False, False, False, True, False])
        self.assertEqual(decision[5]["unrelated_streak_windows"], 3)

    def test_repeated_short_switches_inside_windows_do_not_look_continuous(self):
        observations = [item for time in (1, 6, 11) for item in (
            pc(time), camera(time), pc(time + 3, title="Personal draft"), camera(time + 3))]
        decisions = self.decide(observations, end=15)
        self.assertEqual([row["relation"] for row in decisions], ["possibly_unrelated"] * 3)
        self.assertFalse(any(row["alert"] for row in decisions))

    def test_work_reading_without_input_is_neither_away_nor_unrelated(self):
        decision, = self.decide([pc(4, process="chrome.exe", browser=True, idle=90),
                                 browser_page(3), camera(4)])
        self.assertEqual((decision["activity"], decision["relation"]), ("browser_reading", "work_related"))
        self.assertFalse(decision["alert"])

    def test_live_idle_limit_keeps_short_reading_then_stays_uncertain(self):
        from data_fusion.focus_decision import FusionConfig

        config = FusionConfig(idle_reading_max_seconds=45.)
        short, = self.decide([pc(4, process="chrome.exe", browser=True, idle=20), browser_page(3), camera(4)],
                             config=config)
        long, = self.decide([pc(4, process="chrome.exe", browser=True, idle=44), browser_page(3), camera(4)],
                            config=config)
        self.assertEqual((short["activity"], short["relation"]), ("browser_reading", "work_related"))
        self.assertEqual((long["activity"], long["relation"]), ("present_after_inactivity", "insufficient_evidence"))
        self.assertEqual({(item["source"], item["reason"]) for item in long["evidence"]},
                         {("pc", "idle_pc"), ("camera", "person_present"), ("browser", "foreground_browser")})
        self.assertFalse(long["alert"])

    def test_live_idle_limit_keeps_away_evidence_and_does_not_guess_from_camera_failure(self):
        from data_fusion.focus_decision import FusionConfig

        config = FusionConfig(idle_reading_max_seconds=45.)
        away, = self.decide([pc(4, idle=60), camera(3, present=False), camera(4, present=False)], config=config)
        self.assertEqual((away["activity"], away["relation"]), ("away_or_idle", "break_or_away"))
        for evidence_rows in ([], [camera(4, status="disconnected")], [camera(4, status="error")]):
            with self.subTest(rows=evidence_rows):
                uncertain, = self.decide([pc(4, idle=60), *evidence_rows], config=config)
                self.assertEqual((uncertain["activity"], uncertain["relation"]), ("unobserved", "insufficient_evidence"))
                self.assertFalse(uncertain["alert"])

    def test_live_idle_limit_respects_phone_evidence_without_guesses(self):
        from data_fusion.focus_decision import FusionConfig

        config = FusionConfig(idle_reading_max_seconds=45.)
        known_phone, = self.decide([pc(4, idle=60), camera(4, near=True), phone(4, app="Videos")], config=config)
        old_phone, = self.decide([pc(4, idle=60), camera(4), phone(-20, app="Videos")], config=config)
        glimpsed_phone, = self.decide([pc(4, idle=60), camera(4, near=True)], config=config)
        app_only, = self.decide([pc(4, idle=60), camera(4), phone(4, app="Videos")], config=config)
        self.assertEqual((known_phone["activity"], known_phone["relation"]), ("possible_phone_use", "possibly_unrelated"))
        self.assertEqual((old_phone["activity"], old_phone["relation"]), ("present_after_inactivity", "insufficient_evidence"))
        self.assertEqual((glimpsed_phone["activity"], glimpsed_phone["relation"]),
                         ("possible_phone_use", "insufficient_evidence"))
        self.assertEqual((app_only["activity"], app_only["relation"]), ("phone_activity", "insufficient_evidence"))
        self.assertFalse(any(row["alert"] for row in (old_phone, glimpsed_phone, app_only)))

    def test_phone_app_event_can_be_work_but_expires_and_requires_camera_interaction(self):
        decisions = self.decide([phone(1), camera(4, near=True), camera(9, near=True), camera(14, near=True)], end=15)
        fresh, _, stale = decisions
        self.assertEqual((fresh["activity"], fresh["relation"]), ("possible_phone_use", "work_related"))
        self.assertEqual(fresh["source_health"]["phone"]["status"], "fresh")
        self.assertEqual(stale["source_health"]["phone"]["status"], "stale")
        self.assertEqual(stale["relation"], "insufficient_evidence")
        event_only, = self.decide([phone(4, app="Videos"), camera(4)])
        self.assertEqual(event_only["activity"], "phone_activity")
        self.assertEqual(event_only["relation"], "insufficient_evidence")
        self.assertFalse(event_only["alert"])

    def test_phone_event_received_late_is_neither_backfilled_nor_accepted(self):
        early, late = self.decide([phone(2, available=9, app="Videos"), camera(4, near=True),
                                   camera(9, near=True)], end=10)
        self.assertEqual(early["source_health"]["phone"]["status"], "missing")
        self.assertEqual(late["source_health"]["phone"]["reason"], "delayed_phone_event")
        self.assertEqual([early["relation"], late["relation"]], ["insufficient_evidence"] * 2)

    def test_continued_wrist_detection_cannot_rearm_a_stale_phone_report(self):
        old_event = phone(1, app="Videos")
        decisions = self.decide([old_event, old_event, *(camera(time, near=True) for time in (4, 9, 14, 19))], end=20)
        self.assertEqual([row["source_health"]["phone"]["status"] for row in decisions],
                         ["fresh", "fresh", "stale", "stale"])
        self.assertEqual([row["unrelated_streak_windows"] for row in decisions], [1, 0, 0, 0])
        self.assertFalse(any(row["alert"] for row in decisions))

    def test_browser_context_from_prior_foreground_episode_is_not_reused(self):
        current, _, returned = self.decide([
            browser_page(4), pc(4, process="chrome.exe", browser=True), pc(9),
            pc(14, process="chrome.exe", browser=True), camera(14)], end=15)
        self.assertEqual(current["relation"], "work_related")
        self.assertEqual(returned["relation"], "insufficient_evidence")

    def test_source_conflict_keeps_local_unknown_even_with_mock_advice(self):
        from data_fusion.focus_review import FusionReviewer, MockReviewProvider

        observations = [pc(4), phone(4, app="Videos"), camera(4, near=True)]
        reviewer = FusionReviewer(MockReviewProvider("possibly_unrelated"), mode="mock")
        decision, = self.decide(observations, reviewer=reviewer)
        self.assertEqual((decision["activity"], decision["local_relation"], decision["relation"]),
                         ("mixed_device_activity", "insufficient_evidence", "insufficient_evidence"))
        self.assertEqual(decision["review"]["status"], "advised")
        self.assertTrue(set(decision["review"]["evidence_ids"]) <= {item["evidence_id"] for item in decision["evidence"]})
        self.assertFalse(decision["alert"])

    def test_failed_cloud_retains_unknown_unavailable_status_and_no_alert(self):
        from data_fusion.focus_review import FusionReviewer

        def no_network(payload, timeout):
            raise ConnectionError("PRIVATE ERROR BODY")

        no_network.is_mock = True
        observations = [pc(4), phone(4, app="Videos"), camera(4, near=True)]
        review = FusionReviewer(no_network, mode="mock")
        decision, = self.decide(observations, reviewer=review)
        self.assertEqual(decision["review"]["status"], "unavailable")
        self.assertEqual(decision["relation"], "insufficient_evidence")
        self.assertFalse(decision["alert"])
        self.assertNotIn("PRIVATE ERROR BODY", json.dumps(decision))

    def test_camera_failure_is_not_person_absence_and_break_is_explicit(self):
        from data_fusion.focus_decision import TaskProfile

        profile = TaskProfile.from_dict({"task_id": "scheduled", "breaks": [{"start_utc": stamp(5), "end_utc": stamp(10)}]})
        unresolved, scheduled = self.decide([pc(4, idle=90),
            camera(3, status="disconnected", present=False), camera(4, status="error", present=False)],
            end=10, profile=profile)
        self.assertEqual(unresolved["relation"], "insufficient_evidence")
        self.assertEqual(unresolved["source_health"]["camera"]["status"], "unavailable")
        self.assertEqual(scheduled["activity"], "scheduled_break")
        self.assertEqual(scheduled["relation"], "break_or_away")


class CommandTests(unittest.TestCase):
    def test_demo_writes_auditable_mock_unavailable_results(self):
        from scripts.run_focus_fusion import main

        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as stdout:
            summary = main(["demo", "--ai", "mock-unavailable", "--output-parent", temp])
            output = Path(json.loads(stdout.getvalue())["directory"])
            entries = [json.loads(line) for line in (output / "decisions.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(json.loads((output / "run.json").read_text(encoding="utf-8")), summary)
        self.assertEqual((summary["data_kind"], summary["real_api_requests"]), ("synthetic", 0))
        self.assertEqual(set(summary["source_event_counts"]), {"camera", "pc", "browser", "phone"})
        self.assertEqual(len(entries), summary["windows"])
        self.assertTrue(any(row["alert"] for row in entries))
        conflict, = [row for row in entries if row["activity"] == "mixed_device_activity"]
        self.assertEqual((conflict["relation"], conflict["review"]["status"]), ("insufficient_evidence", "unavailable"))
        self.assertFalse(conflict["alert"])


if __name__ == "__main__":
    unittest.main()
