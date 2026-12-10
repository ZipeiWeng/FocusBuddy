"""Independently specified FocusBuddy C behavior and replay acceptance."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from threading import Event
import unittest

from data_fusion.focus_decision import RULE_VERSION, FusionConfig, TaskProfile, infer_focus
from data_fusion.focus_evidence import Evidence, read_camera, read_phone, read_timeline
from data_fusion.focus_review import FusionReviewer, MockReviewProvider, OpenAIReviewProvider


FIXTURES = Path(__file__).resolve().parent / "fixtures"
FROZEN = {
    "matrix": ("focus_acceptance_matrix.json", "b23d0c9d6c6ab1e4374bc304004480c9002f4c017c2e2fe9368438d4f1bd6ea5"),
    "challenge": ("focus_acceptance_blind.json", "ba76cead95762c629e432b3f172571bfb5befd8a424f895b1c99ce2baf507d6f"),
    "polarity": ("focus_acceptance_polarity.json", "8a9be0472da862c33d7efb9c916dc787d66d48c976f267e60bbe01472910223e"),
    "final_challenge": ("focus_acceptance_blind_final.json", "f604152bd60f22107e1ba4e168e0671e4082b1cce13ff7610df194a5c3993fa8"),
    "stress": ("focus_acceptance_stress.json", "ea404d1071782088c2c7e6487450ca1a80cb31b023e07ad88d5128aadf25c83f"),
    "recovery": ("focus_acceptance_recovery.json", "7e8cd433f5ac57eb2fe469d6702661fc87e4a9df4bf0e051b08f18fb9153ff1e"),
}
ORIGIN = datetime.fromisoformat("2026-12-10T23:59:50+00:00")
WINDOW = 5
UNKNOWN = "insufficient_evidence"
WORK = "work_related"
KINDS = {"camera": "camera_sample", "pc": "pc_sample", "browser": "browser_event", "phone": "phone_event"}
PROFILES = {
    "task_id": "finish-atlas-report",
    "work_pc": [
        {"process": "editor.exe", "title_contains": "Atlas"},
        {"process": "layout.exe", "title_contains": "Atlas"},
        {"process": "drawing.exe", "title_contains": "Atlas"},
        {"process": "word.exe", "title_contains": "Atlas"},
        {"process": "chat.exe", "title_contains": "Atlas"},
    ],
    "unrelated_pc": [{"process": "chat.exe", "title_contains": "Personal"}],
    "work_browser": [
        {"domain": "media.example", "title_contains": "Atlas tutorial"},
        {"domain": "media.example", "title_contains": "Atlas project"},
    ],
    "unrelated_browser": [{"domain": "media.example", "title_contains": "Comedy"}],
    "work_phone": [{"app": "Atlas Research"}, {"app": "Team Messages"}],
    "unrelated_phone": [{"app": "Personal Games"}],
}


def at(seconds):
    return ORIGIN + timedelta(seconds=seconds)


def reference(which):
    name, expected = FROZEN[which]
    data = (FIXTURES / name).read_bytes()
    if sha256(data).hexdigest() != expected:
        raise AssertionError(f"Independently frozen {which} reference hash changed")
    document = json.loads(data)
    if datetime.fromisoformat(document["start_utc"]) != ORIGIN or document["window_seconds"] != WINDOW:
        raise AssertionError("Fixture clock disagrees with the frozen oracle")
    return document


def evidence(source, seconds, values, *, available=None, suffix=""):
    return Evidence(f"test-{source}-{seconds}{suffix}", source, at(seconds),
                    at(seconds if available is None else available), KINDS[source], values)


def camera(seconds, mode="person", *, status="ok"):
    labels = {
        "paper": ("person", "pen", "paper"),
        "worksample": ("person", "bottle"),
        "drink": ("person", "water bottle"),
        "meal": ("person", "plate"),
        "misdetect": ("person", "cell phone"),
        "occluded": ("person", "cell phone"),
        "phone": ("person", "cell phone"),
    }
    absent = mode in ("absence", "one_absence")
    return evidence("camera", seconds, {
        "status": status, "present": not absent if status == "ok" else None,
        "interaction": "phone_near_hand" if mode == "phone" else "unknown",
        "interaction_source": "local" if mode == "phone" else None,
        "model_version": "yolo26m-frozen", "pose_status": "NO_POSE" if absent else "OK",
        "adopted_labels": labels.get(mode, () if absent else ("person",)),
    })


def desktop(seconds, mode="code", *, status="ok"):
    process, title, idle, surface = {
        "code": ("editor.exe", "Atlas source", 0, "application"),
        "layout": ("layout.exe", "Atlas report layout", 0, "application"),
        "drawing": ("drawing.exe", "Atlas wireframe", 0, "application"),
        "docidle": ("word.exe", "Atlas report", 110, "application"),
        "idle": ("word.exe", "", 110, "application"),
        "chrome": ("chrome.exe", "", 0, "browser_window"),
        "chromeidle": ("chrome.exe", "", 110, "browser_window"),
        "personal": ("chat.exe", "Personal channel", 0, "application"),
        "teamdesk": ("chat.exe", "Atlas channel", 0, "application"),
    }[mode]
    return evidence("pc", seconds, {
        "status": status, "process": process, "title": title,
        "surface": surface, "idle_seconds": idle,
    })


def tab(seconds, mode="tutorial", *, process="chrome.exe", status="ok", available=None):
    title = {"tutorial": "Atlas tutorial", "project": "Atlas project topic",
             "sidebar": "Atlas project notes", "comedy": "Comedy channel"}[mode]
    return evidence("browser", seconds, {
        "status": status, "process": process, "title": title, "domain": "media.example",
        "surface": "sidebar" if mode == "sidebar" else "main_tab", "event": "page_focused",
    }, available=available, suffix=f"-{process}")


def phone(seconds, mode="team", *, status="active", available=None):
    app = {"research": "Atlas Research", "team": "Team Messages", "games": "Personal Games"}[mode]
    receipt = "device_event_time" if available is not None else "receipt_only"
    return evidence("phone", seconds, {
        "status": status, "app": app if status == "active" else "",
        "receipt_basis": receipt, "delay_seconds": available - seconds if available is not None else None,
        "event": "opened" if status == "active" else status,
    }, available=available)


BUILDERS = {"camera": camera, "pc": desktop, "browser": tab, "phone": phone}


def observations(pattern, seconds):
    modes = pattern.split()
    if len(modes) != len(BUILDERS):
        raise AssertionError("Every synthetic pattern must name all four source slots")
    events = [BUILDERS[source](seconds, mode) for source, mode in zip(BUILDERS, modes) if mode != "-"]
    if modes[0] == "absence":
        events.append(camera(seconds - 1, "absence"))
    return events


def simulate(events, windows, *, breaks=(), reviewer=None, config=None):
    profile = TaskProfile.from_dict({**PROFILES, "breaks": [
        {"start_utc": at(left).isoformat(), "end_utc": at(right).isoformat()} for left, right in breaks
    ]})
    return infer_focus(events, profile=profile, start_utc=at(0).isoformat(),
                       end_utc=at(windows * WINDOW).isoformat(), config=config or FusionConfig(),
                       reviewer=reviewer)


def window_offset(row, bound="end"):
    return int((datetime.fromisoformat(row[f"window_{bound}_utc"]) - ORIGIN).total_seconds())


def evaluate(identifier, relations, alerts, rows, *, activities=(), health=None, onsets=(), check=None):
    actual_relations = [row["relation"] for row in rows]
    actual_alerts = [window_offset(row) for row in rows if row["alert"]]
    errors = []
    if actual_relations != relations:
        errors.append(f"window relations expected {relations!r}; got {actual_relations!r}")
    if actual_alerts != alerts:
        errors.append(f"prompt UTC offsets expected {alerts!r}; got {actual_alerts!r}")
    if activities:
        observed = [row["activity"] for row in rows]
        if observed != activities:
            errors.append(f"activity families expected {activities!r}; got {observed!r}")
    if health is not None:
        observed = {source: state["status"] for source, state in rows[0]["source_health"].items()}
        if observed != health:
            errors.append(f"source health expected {health!r}; got {observed!r}")
    if check is not None:
        errors.extend(check(rows))
    return {
        "id": identifier, "passed": not errors, "errors": errors, "windows": len(rows),
        "expected_relations": relations, "actual_relations": actual_relations,
        "expected_alert_offsets": alerts, "actual_alert_offsets": actual_alerts,
        "false_alerts": len(set(actual_alerts) - set(alerts)),
        "missed_alerts": len(set(alerts) - set(actual_alerts)),
        "decidable_windows": sum(expected != UNKNOWN for expected in relations),
        "decidable_unknown_windows": sum(expected != UNKNOWN and observed == UNKNOWN
                                          for expected, observed in zip(relations, actual_relations)),
        "legitimate_unknown_windows": sum(expected == UNKNOWN for expected in relations),
        "matched_unknown_windows": sum(expected == UNKNOWN == observed
                                         for expected, observed in zip(relations, actual_relations)),
        "alert_delays_seconds": [offset - onset for offset, onset in zip(alerts, onsets) if offset in actual_alerts],
    }


def matrix_cases():
    document = reference("matrix")
    matrix = document["quality_matrix"]
    pairs = list(product(matrix["states"], repeat=len(matrix["sources"])))
    Random(document["seed"]).shuffle(pairs)
    expected_health = {"fresh": "fresh", "missing": "missing", "stale": "stale", "failed": "unavailable"}
    presets = {"camera": "person", "pc": "code", "browser": "comedy", "phone": "games"}
    for states in pairs:
        events, health = [], {}
        for source, state in zip(matrix["sources"], states):
            health[source] = expected_health[state]
            if state == "missing":
                continue
            event_status = "active" if source == "phone" else "ok"
            if state == "failed":
                event_status = "disconnected" if source in ("camera", "phone") else "unknown"
            events.append(BUILDERS[source](-30 if state == "stale" else 4,
                                           presets[source], status=event_status))
        relation = matrix["relation_when_pc_fresh" if states[1] == "fresh" else "relation_when_pc_not_fresh"]
        yield evaluate("quality_" + "_".join(states), [relation], matrix["alerts"],
                       simulate(events, 1), health=health)

    for case in document["actions"]:
        events = [event for index, pattern in enumerate(case["patterns"])
                  for event in observations(pattern, index * WINDOW + 4)]
        events.extend(event for index, pattern in enumerate(case.get("early_patterns", ()))
                      for event in observations(pattern, index * WINDOW + 1))
        rows = simulate(events, len(case["patterns"]), breaks=case.get("breaks", ()))
        yield evaluate(case["id"], case["relations"], case["alerts"], rows,
                       activities=case.get("activities", ()), onsets=case.get("onsets", ()))


def challenge_cases():
    cases = reference("challenge")["cases"]
    Random(reference("challenge")["seed"]).shuffle(cases)
    for case in cases:
        identifier = case["id"]
        check = None
        reviewer = None
        breaks = ()
        if identifier == "late_disk_browser_tab":
            events = [desktop(4, "chrome"), tab(4), desktop(9), desktop(14, "chrome"),
                      tab(3, mode="comedy", available=14)]
        elif identifier == "conflicting_context_never_alerts_with_mock_answer":
            events = [event for second in (4, 9, 14) for event in observations("phone chrome tutorial games", second)]
            reviewer = FusionReviewer(MockReviewProvider("possibly_unrelated"), mode="mock")
            def check(rows):
                return [] if rows[0]["review"]["status"] == "advised" else ["a Mock proposal did not run"]
        elif identifier == "split_break_masks_threshold":
            events = [event for second in (4, 9, 14, 19) for event in observations("person chrome comedy -", second)]
            breaks = ((2, 3),)
        elif identifier == "same_desktop_tail_different_episodes":
            events = [event for second in (4, 9, 14) for event in
                      [desktop(second - 2, "teamdesk"), desktop(second, "personal"), camera(second)]]
        elif identifier == "very_short_real_disconnection":
            events = [event for second in (4, 9, 14) for event in
                      [camera(second - 1, status="disconnected"), desktop(second, "personal"), camera(second)]]
        elif identifier == "future_browser_timestamp":
            events = [desktop(second, "chrome") for second in (4, 9, 14)]
            with TemporaryDirectory() as temp:
                path = Path(temp) / "browser.csv"
                cols = ("timestamp_utc", "received_at_utc", "source", "event_type", "app_process",
                        "activity_title", "domain", "activity_surface", "idle_seconds")
                with path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(cols)
                    writer.writerow((at(9).isoformat(), at(3).isoformat(), "browser", "page_focused",
                                     "chrome.exe", "Atlas tutorial", "media.example", "main_tab", ""))
                events.extend(read_timeline(path))
        elif identifier == "late_ai_opinion_abstains":
            release = Event()
            returned = Event()
            def reply_late(payload, timeout):
                if not release.wait(2):
                    raise TimeoutError("synthetic test synchronization failed")
                returned.set()
                return {"advice":"possibly_unrelated","evidence_ids":[payload["evidence"][0]["id"]]}
            reply_late.is_mock = True
            reviewer = FusionReviewer(reply_late, mode="mock", timeout_seconds=.025)
            events = observations("phone code - games", 4)
            def check(rows):
                release.set()
                if not returned.wait(1):
                    return ["delayed Mock reply did not return"]
                return [] if rows[0]["review"]["status"] == "timeout" else ["late Mock opinion was consumed"]
        elif identifier == "repeated_background_site_overlaps_work":
            events = [desktop(4, "chrome"), tab(3), desktop(9, "chrome"), tab(8, "comedy", process="firefox.exe")]
        else:
            raise AssertionError(f"No synthetic replay for frozen case {identifier}")
        rows = simulate(events, len(case["relations"]), breaks=breaks, reviewer=reviewer)
        yield evaluate(identifier, case["relations"], case["alerts"], rows, check=check,
                       onsets=(3,) if identifier == "split_break_masks_threshold" else ())


def polarity_cases():
    frozen = reference("polarity")
    combinations = list(product(frozen["desktop"], frozen["phone"], frozen["visual"]))
    Random(frozen["seed"]).shuffle(combinations)
    native_patterns = {"work": "code", "unrelated": "personal", "unlisted": "idle"}
    browser_patterns = {"work": "tutorial", "unrelated": "comedy", "unlisted": None}
    phone_patterns = {"work": "team", "unrelated": "games", "unlisted": "unlisted"}
    relations = {"work": WORK, "unrelated": "possibly_unrelated", "unlisted": UNKNOWN}
    for desktop_mode, phone_mode, visual_mode in combinations:
        current_phone = visual_mode == "current_wrist_relation" and phone_mode != "missing"
        events = [camera(4, "phone" if visual_mode == "current_wrist_relation" else "person")]
        desktop_scope = "unlisted"
        if desktop_mode != "missing":
            location, desktop_scope = desktop_mode.split("_")
            if location == "native":
                item = desktop(4, native_patterns[desktop_scope])
                if desktop_scope == "unlisted":
                    item = evidence("pc", 4, {**item.values, "idle_seconds": 0})
                events.append(item)
            else:
                events.append(desktop(4, "chrome"))
                mode = browser_patterns[desktop_scope]
                if mode:
                    events.append(tab(4, mode))
                else:
                    tab_event = tab(4)
                    events.append(evidence("browser", 4, {**tab_event.values, "title": "Unscoped channel"}))
        if phone_mode in ("work", "unrelated"):
            events.append(phone(4, phone_patterns[phone_mode]))
        elif phone_mode == "unlisted":
            signal = phone(4)
            events.append(evidence("phone", 4, {**signal.values, "app": "Unclassified App"}))
        if desktop_mode == "missing":
            relation = relations[phone_mode] if current_phone else UNKNOWN
        elif not current_phone or desktop_scope == phone_mode:
            relation = relations[desktop_scope]
        else:
            relation = UNKNOWN
        yield evaluate("polarity_" + "_".join((desktop_mode, phone_mode, visual_mode)), [relation], [],
                       simulate(events, 1))


def _midnight_csv():
    columns = ("timestamp_utc", "received_at_utc", "source", "event_type", "app_process",
               "activity_title", "domain", "activity_surface", "idle_seconds")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "activity.csv"
        records = []
        for second, title in ((4, "Atlas tutorial"), (9, "Atlas tutorial"), (14, "Comedy channel")):
            utc = at(second).isoformat()
            records.extend([
                (utc, utc, "pc", "pc_sample", "chrome.exe", "", "", "browser_window", 0),
                (utc, utc, "browser", "page_focused", "chrome.exe", title, "media.example", "main_tab", ""),
            ])
        records.extend((records[1], records[-1]))
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(reversed(records))
        return list(read_timeline(path))


def _camera_association_missing_csv():
    columns = ("session_id", "frame_id", "sample_id", "timestamp_utc", "event_type", "status", "evidence_json")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "camera_verification_v1.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for index, second in enumerate((4, 9, 14)):
                identity = {"session_id":"synthetic","frame_id":index,"sample_id":f"sample-{index}",
                            "timestamp_utc":at(second).isoformat()}
                source = {**identity, "source_frame_sha256": "b" * 64}
                bundle = {**source, "contract":"local_then_ai_current_frame_v1",
                          "operational_policy":"local_then_ai", "effective_predictions":[
                              {"class_name":"person","accepted":True,"source":"local"},
                              {"class_name":"cell phone","accepted":True,"source":"local"}]}
                writer.writerow({**identity, "event_type":"observation", "status":"OK",
                    "evidence_json":json.dumps({**source, "current_predictions":bundle})})
        return list(read_camera(path))


def final_challenge_cases():
    frozen = reference("final_challenge")
    cases = frozen["cases"]
    Random(frozen["seed"]).shuffle(cases)
    for case in cases:
        identifier = case["id"]
        check, reviewer = None, None
        if identifier == "same_app_brief_unscoped_context":
            events = []
            for second in (4, 9, 14):
                prior = desktop(second - 2, "personal")
                events.extend([evidence("pc", second - 2, {**prior.values, "title": ""}),
                               desktop(second, "personal"), camera(second)])
        elif identifier == "explicit_pc_health_break_same_process":
            events = [desktop(4, "chrome"), tab(4), desktop(9, "chrome", status="unavailable"),
                      desktop(14, "chrome")]
        elif identifier == "phone_geometry_not_restored_without_new_measurement":
            events = [event for second in (4, 9, 14, 19, 24) for event in
                      (camera(second, "occluded" if second == 9 else "phone"), phone(second, "games"))]
        elif identifier == "phone_measured_delay_exact_boundary":
            events = [phone(3, "research", available=8), phone(7, "research", available=12.001),
                      *(camera(second, "phone") for second in (4, 9, 14))]
        elif identifier == "per_window_ai_refusal_and_cost_cap":
            attempts = []
            def refuse(payload, timeout):
                attempts.append(payload)
                return {"status":"completed","usage":{"input_tokens":8192,"output_tokens":512},
                        "output":[{"type":"message","content":[{"type":"refusal","refusal":"Fixture refusal"}]}]}
            provider = OpenAIReviewProvider(refuse, allow_cloud=True, model="fixture-model",
                                input_usd_per_million="1", output_usd_per_million="1")
            reviewer = FusionReviewer(provider, mode="cloud", authorize_cloud=True, max_calls=5,
                                      max_usd=provider.required_reservation_usd,
                                      reservation_usd=provider.required_reservation_usd)
            events = [desktop(9), *(event for second in (4, 14) for event in
                                    observations("phone code - games", second))]
            def check(rows):
                expected = ["ambiguous", "not_needed", "budget_exhausted"]
                actual = [row["review"]["status"] for row in rows]
                return [] if actual == expected and len(attempts) == 1 else [
                    f"expected {expected!r} and one fake transport call; got {actual!r} and {len(attempts)}"
                ]
        elif identifier == "duplicate_and_reversed_midnight_extension_events":
            events = _midnight_csv()
            def check(rows):
                if len(events) != 6 or not (window_offset(rows[1]) == 10 and window_offset(rows[2], "start") == 10):
                    return ["incorrect duplicate coalescing or UTC midnight boundary"]
                return []
        elif identifier == "camera_c_no_companion_observations":
            events = _camera_association_missing_csv() + [phone(second, "games") for second in (4, 9, 14)]
            def check(rows):
                adopted = [event for event in events if event.source == "camera"]
                if len(adopted) != 3 or not all(event.values["status"] == "ok" and
                       event.values["interaction"] == "unknown" and
                       "cell phone" in event.values["adopted_labels"] for event in adopted):
                    return ["formal C adoption must remain auditable while missing geometry stays unknown"]
                return []
        else:
            raise AssertionError(f"No synthetic replay for frozen case {identifier}")
        rows = simulate(events, len(case["relations"]), reviewer=reviewer)
        yield evaluate(identifier, case["relations"], case["alerts"], rows, check=check, onsets=case.get("onsets", ()))


def _phone_lock_csv():
    columns = ("received_at_utc", "source", "app", "event")
    with TemporaryDirectory() as temp:
        path = Path(temp) / "phone.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows([
                (at(4).isoformat(), "iphone_shortcuts_observation", "unknown", "device_locked"),
                (at(4).isoformat(), "iphone_shortcuts_observation", "Personal Games", "foreground_observed"),
                (at(9).isoformat(), "iphone_shortcuts", "unknown", "device_unlocked"),
            ])
        return list(read_phone(path))


def stress_cases():
    frozen = reference("stress")
    cases = frozen["cases"]
    Random(frozen["seed"]).shuffle(cases)
    for case in cases:
        identifier = case["id"]
        check, reviewer = None, None
        if identifier == "browser_simultaneous_contradictory_titles_no_order_proof":
            work = tab(4)
            other = evidence("browser", 4, {**work.values, "title": "Comedy channel"}, suffix="-contradiction")
            events = [desktop(4, "chrome"), work, other]
            def check(rows):
                reversed_rows = simulate(list(reversed(events)), 1)
                return [] if reversed_rows[0]["relation"] == UNKNOWN else [
                    "same-clock contradiction depends on row arrival order"]
        elif identifier == "camera_late_publication_not_available_period":
            delayed = camera(4, "phone")
            events = [evidence("camera", 4, delayed.values, available=8), phone(4,"games"), phone(9,"games")]
            def check(rows):
                statuses = [row["source_health"]["camera"]["status"] for row in rows]
                return [] if statuses == ["missing", "stale"] else [f"late Camera health: {statuses!r}"]
        elif identifier == "exact_boundary_binding_next_window_only":
            events = [desktop(4,"chrome"), desktop(9,"chrome"), tab(4, available=5)]
        elif identifier == "late_refusal_cannot_rearm_fresh_unrelated":
            release, complete = Event(), Event()
            def late_refusal(payload, timeout):
                if not release.wait(2):
                    raise TimeoutError("synthetic fixture synchronization failed")
                complete.set()
                return {"advice":"unknown","evidence_ids":[]}
            late_refusal.is_mock = True
            reviewer = FusionReviewer(late_refusal, mode="mock", timeout_seconds=.025)
            events = observations("phone code - games", 4) + observations("person code - -", 9) + [
                event for second in (14, 19, 24) for event in observations("person personal - -", second)]
            def check(rows):
                release.set()
                if not complete.wait(1):
                    return ["Mock refusal did not return after the deadline"]
                return [] if rows[0]["review"]["status"] == "timeout" else ["late refusal was consumed"]
        elif identifier == "phone_batch_locked_neutralizes_same_receipt_foreground":
            events = _phone_lock_csv() + [camera(4,"phone"), camera(9,"phone")]
            def check(rows):
                status = [row["source_health"]["phone"]["signal_status"] for row in rows]
                return [] if status == ["locked", "unknown"] else [f"lock and unlock states: {status!r}"]
        else:
            raise AssertionError(f"No synthetic replay for frozen case {identifier}")
        rows = simulate(events, len(case["relations"]), reviewer=reviewer)
        yield evaluate(identifier, case["relations"], case["alerts"], rows, check=check, onsets=case.get("onsets", ()))


def recovery_cases():
    frozen = reference("recovery")
    cases = frozen["cases"]
    Random(frozen["seed"]).shuffle(cases)
    for case in cases:
        identifier = case["id"]
        tab_work = tab(4)
        if identifier == "contested_desktop_does_not_discard_fresh_phone":
            events = [desktop(4, "teamdesk"), evidence("pc", 4, desktop(4,"personal").values, suffix="-conflict"),
                      phone(4, "team"), camera(4, "phone")]
        elif identifier == "equivalent_tab_notifications_different_event_names":
            events = [desktop(4,"chrome"), tab_work, evidence("browser",4,
                      {**tab_work.values, "event":"heartbeat"}, suffix="-equivalent")]
        elif identifier == "scoped_tab_recovery_after_tied_conflict":
            events = [desktop(4,"chrome"), tab_work, evidence("browser",4,
                      {**tab_work.values, "title":"Comedy channel"}, suffix="-contradiction"),
                      desktop(9,"chrome"), tab(9)]
        elif identifier == "two_absences_with_an_exact_duplicate":
            first = camera(3,"one_absence")
            events = [first, evidence("camera",3,first.values,suffix="-duplicate"),
                      camera(4,"one_absence"), desktop(4,"idle")]
        else:
            raise AssertionError(f"No synthetic replay for frozen case {identifier}")
        rows = simulate(events, len(case["relations"]))
        reversed_rows = simulate(list(reversed(events)), len(case["relations"]))
        def check(observed):
            fields = ("relation", "alert")
            actual = [tuple(row[key] for key in fields) for row in observed]
            reordered = [tuple(row[key] for key in fields) for row in reversed_rows]
            return [] if actual == reordered else [f"reversed input changed outcome: {reordered!r}"]
        yield evaluate(identifier, case["relations"], case["alerts"], rows, check=check)


def summary(results):
    counts = Counter()
    for result in results:
        for field in ("windows", "false_alerts", "missed_alerts", "decidable_windows", "decidable_unknown_windows",
                      "legitimate_unknown_windows", "matched_unknown_windows"):
            counts[field] += result[field]
    failures = [result for result in results if not result["passed"]]
    return {
        "cases_executed": len(results), "cases_passed": len(results) - len(failures), "cases_failed": len(failures),
        "pass_rate": (len(results) - len(failures)) / len(results),
        "decidable_unknown_rate": counts["decidable_unknown_windows"] / counts["decidable_windows"],
        **counts, "prompt_delays_seconds": [delay for result in results for delay in result["alert_delays_seconds"]],
        "failures": failures,
    }


class IndependentAcceptance(unittest.TestCase):
    def test_frozen_matrix_and_narratives(self):
        for case in matrix_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_frozen_challenge_trajectories(self):
        for case in challenge_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_joint_polarity(self):
        for case in polarity_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_frozen_final_challenge_trajectories(self):
        for case in final_challenge_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_independent_fresh_stress_challenge(self):
        for case in stress_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_independent_recovery_permutations(self):
        for case in recovery_cases():
            with self.subTest(identifier=case["id"]):
                self.assertTrue(case["passed"], case["errors"])

    def test_disclosed_pc_silent_gap_requires_fresh_browser_binding(self):
        rows = simulate([desktop(4,"chrome"),tab(4),desktop(14,"chrome")], 3)
        self.assertEqual([row["relation"] for row in rows], [WORK, UNKNOWN, UNKNOWN])

    def test_disclosed_pc_same_clock_conflict_is_order_independent(self):
        work = desktop(4, "teamdesk")
        personal = evidence("pc", 4, desktop(4, "personal").values, suffix="-contradiction")
        for current in ([work, personal], [personal, work]):
            with self.subTest(events=[item.evidence_id for item in current]):
                row, = simulate(current + [camera(4)], 1)
                self.assertEqual(row["relation"], UNKNOWN)
                self.assertEqual(row["source_health"]["pc"]["status"], "unavailable")
                self.assertFalse(row["alert"])

    def test_disclosed_duplicate_absence_same_clock_does_not_count_twice(self):
        absence = camera(4, "one_absence")
        duplicate = evidence("camera", 4, absence.values, suffix="-same-measurement")
        row, = simulate([absence, duplicate, desktop(4, "idle")], 1)
        self.assertEqual(row["relation"], UNKNOWN)
        self.assertFalse(row["alert"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=tuple(FROZEN) + ("all",), default="all")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    tests = {"matrix": matrix_cases, "challenge": challenge_cases,
             "polarity": polarity_cases, "final_challenge": final_challenge_cases, "stress": stress_cases,
             "recovery": recovery_cases}
    stages = tests if args.stage == "all" else [args.stage]
    report = {stage: {"rule_version": RULE_VERSION, "fixture_sha256": FROZEN[stage][1],
                      "seed": reference(stage)["seed"], **summary(list(tests[stage]()))} for stage in stages}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return 1 if any(item["cases_failed"] for item in report.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
