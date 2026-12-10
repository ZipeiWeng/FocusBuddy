"""Local task-context decisions over time-aligned FocusBuddy observations."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
import math
import re
import unicodedata

from .sensing_alignment import BIN_SECONDS, _iso, _number, _time

RULE_VERSION = "focus-task-context-v5"
SOURCES = ("camera", "pc", "browser", "phone")
WORK = "work_related"
UNRELATED = "possibly_unrelated"
BREAK = "break_or_away"
UNKNOWN = "insufficient_evidence"
PHONE_INTERACTION_ORIGINS = {"local", "ai", "ai_cache", "user"}


def _normal(value):
    return unicodedata.normalize("NFKC", value).strip().casefold() if isinstance(value, str) else ""


def _domain(value):
    host = _normal(value).rstrip(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        return ""
    labels = host.split(".")
    return host if len(labels) >= 2 and len(host) <= 253 and all(
        re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label) for label in labels
    ) else ""


@dataclass(frozen=True)
class ContextRule:
    key: str
    title_contains: str
    relation: str


@dataclass(frozen=True)
class TaskProfile:
    task_id: str
    goal: str = ""
    pc: tuple = ()
    browser: tuple = ()
    phone: tuple = ()
    breaks: tuple = ()

    @classmethod
    def from_dict(cls, value):
        source_keys = {"pc": "process", "browser": "domain", "phone": "app"}
        rule_keys = {f"{prefix}_{source}" for prefix in ("work", "unrelated") for source in source_keys}
        if not isinstance(value, dict) or set(value) - (rule_keys | {"task_id", "goal", "breaks"}):
            raise ValueError("invalid_task_profile_fields")
        task_id = value.get("task_id")
        if not isinstance(task_id, str) or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,64}", task_id):
            raise ValueError("task_id_must_be_a_non_private_identifier")
        goal = value.get("goal", "")
        if not isinstance(goal, str) or len(goal) > 500:
            raise ValueError("invalid_task_goal")
        rules = {}
        for source, key in source_keys.items():
            group = []
            for prefix, relation in (("work", WORK), ("unrelated", UNRELATED)):
                items = value.get(f"{prefix}_{source}", [])
                if not isinstance(items, list) or len(items) > 128:
                    raise ValueError("invalid_context_rule_list")
                for item in items:
                    allowed = {key} if source == "phone" else {key, "title_contains"}
                    if not isinstance(item, dict) or set(item) - allowed:
                        raise ValueError("invalid_context_rule")
                    identifier = (_domain if source == "browser" else _normal)(item.get(key))
                    title = _normal(item.get("title_contains"))
                    if (identifier in ("", "unknown") or len(identifier) > 253 or len(title) > 160
                            or ("title_contains" in item and not title)):
                        raise ValueError("invalid_context_rule")
                    group.append(ContextRule(identifier, title, relation))
            rules[source] = tuple(group)
        breaks = value.get("breaks", [])
        if not isinstance(breaks, list) or len(breaks) > 128:
            raise ValueError("invalid_break_list")
        intervals = []
        for item in breaks:
            if not isinstance(item, dict) or set(item) != {"start_utc", "end_utc"}:
                raise ValueError("invalid_break_interval")
            start, end = _time(item["start_utc"]), _time(item["end_utc"])
            if end <= start:
                raise ValueError("invalid_break_interval")
            intervals.append((start, end))
        return cls(task_id, goal=goal.strip(), **rules, breaks=tuple(intervals))

    def match(self, source, key, title=""):
        key = (_domain if source == "browser" else _normal)(key)
        title = _normal(title)
        matches = []
        for rule in getattr(self, source):
            same_key = key == rule.key or (source == "browser" and key.endswith("." + rule.key))
            if same_key and rule.title_contains in title:
                specificity = (bool(rule.title_contains), len(rule.key), len(rule.title_contains))
                matches.append((specificity, rule.relation))
        if not matches:
            return UNKNOWN
        best = max(rank for rank, _ in matches)
        relations = {relation for rank, relation in matches if rank == best}
        return next(iter(relations)) if len(relations) == 1 else UNKNOWN


@dataclass(frozen=True)
class FusionConfig:
    window_seconds: int = 5
    camera_max_age: float = 4.
    pc_max_age: float = 5.
    browser_max_age: float = 12.
    phone_receipt_max_age: float = 12.
    phone_max_age: float = 20.
    phone_max_delay: float = 5.
    recent_input_seconds: float = BIN_SECONDS + .5
    away_idle_seconds: float = 45.
    prompt_after_windows: int = 3
    idle_reading_max_seconds: float | None = None

    def __post_init__(self):
        if type(self.window_seconds) is not int or not 1 <= self.window_seconds <= 60:
            raise ValueError("window_seconds_out_of_range")
        if type(self.prompt_after_windows) is not int or not 2 <= self.prompt_after_windows <= 120:
            raise ValueError("prompt_window_count_out_of_range")
        for name in ("camera_max_age", "pc_max_age", "browser_max_age", "phone_receipt_max_age",
                     "phone_max_age", "phone_max_delay", "recent_input_seconds", "away_idle_seconds",
                     "idle_reading_max_seconds"):
            value = getattr(self, name)
            if name == "idle_reading_max_seconds" and value is None:
                continue
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or
                    not math.isfinite(value) or not 0 < value <= 3600):
                raise ValueError("invalid_evidence_age_configuration")


def _fresh(source, item, end, config):
    if item is None:
        return {"status": "missing"}
    age = (end - item.observed_at).total_seconds()
    signal = item.values.get("status", "unknown")
    health = {"evidence_id": item.evidence_id, "age_seconds": round(age, 3), "signal_status": signal}
    if item.values.get("signal_reason") == "producer_timestamp_after_receipt":
        health["reason"] = "producer_timestamp_after_receipt"
    if source == "camera":
        health["model_version"] = item.values.get("model_version")
        health["pose_model_version"] = item.values.get("pose_model_version")
        health["availability_basis"] = item.values.get("availability_basis")
    max_age = getattr(config, f"{source}_max_age")
    if source == "phone":
        receipt_only = item.values.get("receipt_basis") != "device_event_time"
        if receipt_only:
            max_age = min(max_age, config.phone_receipt_max_age)
        health["receipt_basis"] = "receipt_only" if receipt_only else "device_event_time"
        delay_seconds = _number(item.values.get("delay_seconds"))
        if not receipt_only:
            delay_seconds = (item.available_at - item.observed_at).total_seconds() if delay_seconds is None else delay_seconds
            health["delay_seconds"] = round(delay_seconds, 3)
            if delay_seconds > config.phone_max_delay:
                return {**health, "status": "stale", "reason": "delayed_phone_event"}
    if signal in ("error", "disconnected", "unavailable", "unknown"):
        return {**health, "status": "unavailable"}
    if age > max_age:
        return {**health, "status": "stale"}
    return {**health, "status": "fresh"}


def _computer(profile, pc, browser, idle, present, config):
    if pc is None:
        return None, UNKNOWN, (), False
    process = pc.values.get("process")
    browser_front = pc.values.get("surface") == "browser_window"
    if browser_front:
        if (browser is None or browser.values.get("status") != "ok"
                or browser.values.get("surface") not in ("main_tab", "sidebar")
                or not _normal(process) or _normal(process) == "unknown"
                or _normal(browser.values.get("process")) != _normal(process)
                or not _domain(browser.values.get("domain"))):
            return ("computer_interaction" if idle is not None and idle <= config.recent_input_seconds
                    else None), UNKNOWN, (pc,), False
        contextual = profile.match("browser", browser.values.get("domain"), browser.values.get("title"))
        references = (pc, browser)
    else:
        contextual = profile.match("pc", process, pc.values.get("title"))
        references = (pc,)
    if idle is not None and idle <= config.recent_input_seconds:
        return "computer_interaction", contextual, references, browser_front or present is True
    # Presence and a foreground title can support tentative work reading.
    # An unrelated page may just be left open on an unattended screen.
    if present is True and contextual == WORK:
        return ("browser_reading" if browser_front else "document_reading"), contextual, references, False
    return None, UNKNOWN, (), False


def _audit(item, detail):
    value = {
        "evidence_id": item.evidence_id, "source": item.source, "kind": item.kind,
        "observed_utc": _iso(item.observed_at), "available_utc": _iso(item.available_at),
        "reason": detail,
    }
    if item.source == "camera":
        value["interaction_source"] = item.values.get("interaction_source")
        value["model_version"] = item.values.get("model_version")
        value["pose_status"] = item.values.get("pose_status")
        value["pose_model_version"] = item.values.get("pose_model_version")
        value["camera_motion_status"] = item.values.get("camera_motion_status")
    return value


def _local(profile, fresh, camera_history, start, end, config):
    camera, pc, browser, phone = (fresh.get(source) for source in SOURCES)
    present = camera.values.get("present") if camera else None
    pc_idle = _number(pc.values.get("idle_seconds")) if pc else None
    if pc_idle is not None:
        # A carried-forward sample cannot claim fresh input repeatedly.
        pc_idle += (end - pc.observed_at).total_seconds()
    if any(left <= start and end <= right for left, right in profile.breaks):
        return "scheduled_break", BREAK, "high", [], None

    phone_signal = phone is not None and phone.values.get("status") == "active"
    near_hand = bool(camera and present is True and camera.values.get("interaction") == "phone_near_hand"
                     and camera.values.get("interaction_source") in PHONE_INTERACTION_ORIGINS)
    phone_context = profile.match("phone", phone.values.get("app")) if phone_signal else UNKNOWN
    computer_activity, computer_context, refs, corroborated = _computer(
        profile, pc, browser, pc_idle, present, config)
    phone_refs = [(camera, "reliable_phone_interaction"), (phone, "fresh_app_event")] if near_hand and phone_signal else []
    computer_refs = [(item, "foreground_browser" if item.source == "browser" else
                      "recent_input" if computer_activity == "computer_interaction" else "foreground_context") for item in refs]
    if camera and present is True and refs:
        computer_refs.append((camera, "person_present"))
    if phone_refs and computer_activity == "computer_interaction":
        conflict = WORK in (computer_context, phone_context) and UNRELATED in (computer_context, phone_context)
        if conflict or computer_context == UNKNOWN or phone_context == UNKNOWN:
            return "mixed_device_activity", UNKNOWN, "uncertain", computer_refs + phone_refs, None
        voting = pc if corroborated else None
        return "mixed_device_activity", computer_context, "high" if voting else "moderate", computer_refs + phone_refs, voting
    if phone_refs:
        # Receipt-only rows cannot prove when the user touched the phone. They
        # need a fresh app report in each voting window, plus current visual evidence.
        voter = camera if phone.values.get("receipt_basis") == "device_event_time" else phone
        return "possible_phone_use", phone_context, "moderate" if phone_context == UNKNOWN else "high", phone_refs, voter
    idle_reading_limit = config.idle_reading_max_seconds
    if (idle_reading_limit is not None and pc_idle is not None and pc_idle >= idle_reading_limit
            and present is True and computer_activity != "computer_interaction"):
        # A visible person and a relevant foreground page support short,
        # tentative reading. The same evidence cannot resolve a long pause.
        if near_hand:
            return "possible_phone_use", UNKNOWN, "uncertain", [(camera, "reliable_phone_interaction")], None
        if phone_signal:
            return "phone_activity", UNKNOWN, "uncertain", [(phone, "fresh_app_event")], None
        idle_refs = [(pc, "idle_pc"), (camera, "person_present")]
        if browser in refs and computer_context == WORK:
            idle_refs.append((browser, "foreground_browser"))
        return "present_after_inactivity", UNKNOWN, "uncertain", idle_refs, None
    if computer_activity:
        voting = pc if corroborated else None
        return computer_activity, computer_context, "high" if voting and computer_context != UNKNOWN else "moderate", computer_refs, voting
    if near_hand:
        return "possible_phone_use", UNKNOWN, "uncertain", [(camera, "reliable_phone_interaction")], None
    if present is False and pc_idle is not None and pc_idle >= config.away_idle_seconds:
        recent_absences = [item for item in camera_history if item.values.get("status") == "ok"
                           and item.values.get("present") is False]
        if len(recent_absences) >= 2 and len(recent_absences) == len(camera_history):
            return "away_or_idle", BREAK, "moderate", [(pc, "idle_pc"),
                *[(item, "person_absent") for item in recent_absences[-2:]]], None
    if phone_signal:
        return "phone_activity", UNKNOWN, "uncertain", [(phone, "fresh_app_event")], None
    return "unobserved", UNKNOWN, "uncertain", [], None


def _review_evidence(references, profile):
    from .focus_review import ReviewEvidence

    seen = set()
    browser_context = any(item.source == "browser" for item, _ in references)
    for item, reason in sorted(references, key=lambda entry: entry[1] != "reliable_phone_interaction"):
        if item.evidence_id in seen:
            continue
        seen.add(item.evidence_id)
        if item.source == "pc":
            relevance = (UNKNOWN if browser_context else
                         profile.match("pc", item.values.get("process"), item.values.get("title")))
            reason = "task_process_match" if relevance != UNKNOWN else "recent_input"
        elif item.source == "browser":
            relevance = profile.match("browser", item.values.get("domain"), item.values.get("title"))
            reason = "task_domain_match" if relevance != UNKNOWN else reason
        elif item.source == "phone":
            relevance = profile.match("phone", item.values.get("app"))
            reason = "task_app_match" if relevance != UNKNOWN else reason
        else:
            relevance = UNKNOWN
        yield ReviewEvidence(item.evidence_id, item.source, reason,
                             {WORK: "match", UNRELATED: "unmatched"}.get(relevance, "unknown"))


def _interrupted(records, references, profile):
    """Do not count a window as continuous if it contains a contrary observation."""
    accepted = {item.source: item for item, _ in references}
    for item in records:
        current = accepted.get(item.source)
        if current is None:
            continue
        values, expected = item.values, current.values
        if item.source == "pc":
            if (values.get("status") != "ok" or values.get("process") != expected.get("process")
                    or (values.get("surface") != "browser_window"
                        and profile.match("pc", values.get("process"), values.get("title")) != UNRELATED)):
                return True
        elif item.source == "browser":
            if (_normal(values.get("process")) == _normal(expected.get("process"))
                    and (values.get("status") != "ok"
                         or profile.match("browser", values.get("domain"), values.get("title")) != UNRELATED)):
                return True
        elif item.source == "phone":
            if values.get("status") != "active" or values.get("app") != expected.get("app"):
                return True
        elif ("phone" in accepted or "browser" not in accepted) and (
                values.get("status") != "ok" or values.get("present") is not True
                or ("phone" in accepted and values.get("interaction") != "phone_near_hand")):
            return True
    return False


def _channel(item):
    return item.source, _normal(item.values.get("process")) if item.source == "browser" else None


def _signal(item):
    """Compare task evidence, independent of equivalent event metadata or IDs."""
    values = item.values
    status = values.get("status")
    if item.source == "camera":
        return status, values.get("present"), (values.get("interaction") == "phone_near_hand"
                  and values.get("interaction_source") in PHONE_INTERACTION_ORIGINS)
    if item.source == "phone":
        return status, _normal(values.get("app")), values.get("receipt_basis"), values.get("delay_seconds")
    context = (status, _normal(values.get("process")), _normal(values.get("title")), values.get("surface"))
    if item.source == "browser":
        return (*context, _domain(values.get("domain")))
    return (*context, values.get("idle_seconds"))


def infer_focus(evidence, *, profile, start_utc, end_utc, config=FusionConfig(), reviewer=None,
                include_review_context=False, include_workstation=False):
    """Decide each UTC window from evidence available before its exclusive end."""
    start, end = _time(start_utc), _time(end_utc)
    if not 0 < (end - start).total_seconds() <= 7 * 86400:
        raise ValueError("focus_range_must_be_positive_and_at_most_seven_days")
    if not isinstance(profile, TaskProfile) or not isinstance(config, FusionConfig):
        raise ValueError("invalid_focus_configuration")
    unique = {}
    for item in evidence:
        if item.source not in SOURCES or item.observed_at > item.available_at:
            raise ValueError("invalid_focus_evidence")
        key = item.evidence_id
        if key in unique and unique[key] != item:
            raise ValueError("conflicting_evidence_ids")
        unique[key] = item
    pending = iter(sorted(unique.values(), key=lambda item: (item.available_at, item.observed_at, item.evidence_id)))
    arriving = next(pending, None)
    latest, browser_latest, camera_history = {}, {}, deque()
    contested = {}
    cursor, step = start, timedelta(seconds=config.window_seconds)
    output = []
    streak, alerted = 0, False
    last_alert_reason = None
    last_review_signature = None
    browser_episode_floor = None
    station = None
    if include_workstation:
        from .focus_workstation_presence import WorkstationPresence
        station = WorkstationPresence()
    empty_windows = 0
    while cursor < end:
        cutoff = min(cursor + step, end)
        window_records = []
        while arriving is not None and arriving.available_at < cutoff:
            channel = _channel(arriving)
            source, browser_process = channel
            prior = (browser_latest.get(browser_process) if browser_process is not None
                     else latest.get(source))
            if prior is not None and arriving.observed_at == prior.observed_at:
                if _signal(arriving) != _signal(prior) or channel in contested:
                    contested.setdefault(channel, {prior.evidence_id}).add(arriving.evidence_id)
                    if arriving.observed_at >= cursor:
                        window_records.append(arriving)
                    if source == "pc":
                        browser_episode_floor = max(browser_episode_floor or prior.observed_at, prior.observed_at)
                    if source == "camera":
                        camera_history.clear()
            elif prior is None or arriving.observed_at > prior.observed_at:
                contested.pop(channel, None)
                if source == "pc" and prior is not None:
                    desktop_context = (arriving.values.get("status") == "ok",
                                       _normal(arriving.values.get("process")), arriving.values.get("surface"))
                    old_context = (prior.values.get("status") == "ok",
                                   _normal(prior.values.get("process")), prior.values.get("surface"))
                    if desktop_context != old_context:
                        # The transition occurred after the incompatible PC
                        # snapshot. A still older browser event belongs to an old episode.
                        browser_episode_floor = max(browser_episode_floor or prior.observed_at, prior.observed_at)
                if browser_process is not None:
                    browser_latest[browser_process] = arriving
                else:
                    latest[source] = arriving
                if arriving.observed_at >= cursor:
                    window_records.append(arriving)
                if source == "camera":
                    camera_history.append(arriving)
            arriving = next(pending, None)
        oldest_camera = cutoff - timedelta(seconds=config.camera_max_age)
        while camera_history and camera_history[0].observed_at < oldest_camera:
            camera_history.popleft()
        selected = dict(latest)
        pc = latest.get("pc")
        pc_health = _fresh("pc", pc, cutoff, config)
        foreground_process = (_normal(pc.values.get("process")) if pc and pc.values.get("surface") == "browser_window"
                              and pc_health["status"] == "fresh" and ("pc", None) not in contested else None)
        selected["browser"] = browser_latest.get(foreground_process) or max(
            browser_latest.values(), key=lambda item: (item.observed_at, item.available_at, item.evidence_id), default=None)
        health = {source: _fresh(source, selected.get(source), cutoff, config) for source in SOURCES}
        for source, item in selected.items():
            if item is not None and _channel(item) in contested:
                health[source].update(status="unavailable", signal_status="contested",
                                      reason="simultaneous_conflicting_observations",
                                      competing_evidence_ids=sorted(contested[_channel(item)]))
        if health["pc"]["status"] == "stale":
            # An observed outage ends the last foreground episode even if
            # the next healthy row returns to the same browser process.
            browser_episode_floor = cutoff
        fresh = {source: selected[source] for source in SOURCES if health[source]["status"] == "fresh"}
        browser = fresh.get("browser")
        if browser and foreground_process is not None:
            if _normal(browser.values.get("process")) != foreground_process:
                del fresh["browser"]
                health["browser"].update(status="unavailable", reason="foreground_process_mismatch")
            elif browser_episode_floor is not None and browser.observed_at <= browser_episode_floor:
                del fresh["browser"]
                health["browser"].update(status="unavailable", reason="previous_foreground_episode")
        activity, relation, confidence, refs, voter = _local(profile, fresh, camera_history, cursor, cutoff, config)
        alert_reason = (activity, tuple(item.source for item, _ in refs))
        break_overlap = any(left < cutoff and cursor < right for left, right in profile.breaks)
        eligible = (relation == UNRELATED and confidence == "high" and voter is not None and
                    voter.observed_at >= cursor and cutoff - cursor == step and
                    not break_overlap and not _interrupted(window_records, refs, profile))
        if not eligible or last_alert_reason != alert_reason:
            streak, alerted = 0, False
        if eligible:
            streak += 1
        alert = streak >= config.prompt_after_windows and not alerted
        alerted = alerted or alert
        last_alert_reason = alert_reason if eligible else None
        review = {"status": "not_needed", "advice": "unknown"}
        review_context = None
        if (relation == UNKNOWN and activity in ("mixed_device_activity", "computer_interaction", "possible_phone_use")
                and len({item.source for item, _ in refs}) >= 2):
            projected = tuple(_review_evidence(refs, profile))
            signature = (activity, tuple(sorted((v.source, v.kind, v.task_match) for v in projected)))
            if not any(value.task_match != "unknown" for value in projected):
                review = {"status": "insufficient_context", "advice": "unknown"}
            elif reviewer is None:
                review = {"status": "disabled", "advice": "unknown"}
                review_context = projected
            elif signature == last_review_signature:
                review = {"status": "deduplicated", "advice": "unknown"}
            else:
                review = reviewer.review(activity, projected)
            last_review_signature = signature
        else:
            last_review_signature = None
        output.append({
            "task_id": profile.task_id, "window_start_utc": _iso(cursor), "window_end_utc": _iso(cutoff),
            "rule_version": RULE_VERSION, "activity": activity, "local_relation": relation, "relation": relation,
            "confidence": confidence, "evidence": [_audit(item, reason) for item, reason in refs],
            "source_health": health, "missing_sources": sorted(k for k, v in health.items() if v["status"] != "fresh"),
            "alert": alert, "unrelated_streak_windows": streak, "review": review,
        })
        if include_review_context and review_context:
            output[-1]["_review_context"] = review_context
        if station is not None:
            camera_fresh = health["camera"]["status"] == "fresh"
            # Calibrate the location from actual recent input and one consistent
            # person, even when the current foreground content is still unknown.
            active_pc = fresh.get("pc")
            idle = _number(active_pc.values.get("idle_seconds")) if active_pc else None
            at_controls = (activity == "computer_interaction" and idle is not None and idle <= 4 and
                           (cutoff - active_pc.observed_at).total_seconds() <= config.window_seconds)
            for sample in window_records:
                if sample.source != "camera":
                    continue
                station.observe(sample.evidence_id, sample.observed_at, sample.values.get("person_boxes"),
                                work_active=at_controls,
                                camera_status=sample.values.get("status"),
                                camera_moved=sample.values.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED")
            if health["camera"].get("signal_status") in ("disconnected", "reconnecting"):
                station.reset()
            workstation = station.status(cutoff) if camera_fresh else "unknown"
            empty_windows = empty_windows + 1 if workstation == "workstation_empty" else 0
            output[-1].update(test_workstation_status=workstation, test_workstation_empty_windows=empty_windows,
                              test_workstation_sustained=empty_windows == config.prompt_after_windows)
        cursor = cutoff
    return output
