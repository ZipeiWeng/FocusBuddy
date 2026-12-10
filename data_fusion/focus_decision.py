"""Local task-context decisions over time-aligned FocusBuddy observations."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from hashlib import sha256
import math
import re
from typing import TYPE_CHECKING
import unicodedata
from urllib.parse import unquote

from .sensing_alignment import BIN_SECONDS, _iso, _number, _time

if TYPE_CHECKING:
    from .focus_evidence import Evidence

RULE_VERSION = "focus-task-context-v14"
SOURCES = ("camera", "pc", "browser", "phone")
WORK = "work_related"
UNRELATED = "possibly_unrelated"
BREAK = "break_or_away"
UNKNOWN = "insufficient_evidence"
PHONE_INTERACTION_ORIGINS = {"local", "ai", "ai_cache", "user"}
_CHAT_GRACE_SECONDS = 120
_PHONE_PC_PAUSE = timedelta(seconds=60)
_PICKUP_PAIR_WINDOW = timedelta(seconds=8)
_PHONE_SWITCH_GRACE = timedelta(seconds=5)
_HAND_OCCLUSION = timedelta(seconds=5)
_PHONE_CHAT = {
    "小红书", "rednote", "xiaohongshu", "微信", "wechat", "weixin", "whatsapp", "whatsapp messenger",
}
_PHONE_LEISURE = {
    "youtube", "youtube shorts", "哔哩哔哩", "哔哩哔哩hd", "bilibili", "b站", "抖音", "抖音极速版",
    "抖音短视频", "douyin", "tiktok", "tik tok", "快手", "快手极速版", "西瓜视频", "腾讯视频", "优酷",
    "优酷视频", "爱奇艺", "iqiyi", "芒果tv", "netflix", "disney+", "disney plus", "prime video", "amazon prime video",
    "twitch", "虎牙直播", "斗鱼", "爱壹帆", "instagram", "facebook", "snapchat", "threads", "twitter",
    "x", "reddit", "微博", "新浪微博", "weibo", "pinterest", "tumblr", "games", "游戏", "王者荣耀",
    "和平精英", "原神", "genshin impact", "崩坏:星穹铁道", "金铲铲之战", "英雄联盟手游",
    "honor of kings", "pubg mobile", "roblox", "minecraft", "candy crush saga", "clash royale", "brawl stars",
}


def _normal(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split()) if isinstance(value, str) else ""


def _phone_name(value):
    # A few Shortcuts versions leave one level of URL escaping in the App field.
    return _normal(unquote(value)) if isinstance(value, str) else ""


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


_NORMALIZE_KEY = {"pc": _normal, "browser": _domain, "phone": _phone_name}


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
    content_resolver: Callable[[Evidence, str], str] | None = field(default=None, repr=False, compare=False)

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
                    identifier = _NORMALIZE_KEY[source](item.get(key))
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
        return self._match(source, key, title)[0]

    def _match(self, source, key, title):
        key = _NORMALIZE_KEY[source](key)
        title = _normal(title)
        matches = []
        for rule in getattr(self, source):
            same_key = key == rule.key or (source == "browser" and key.endswith("." + rule.key))
            if same_key and rule.title_contains in title:
                specificity = (bool(rule.title_contains), len(rule.key), len(rule.title_contains))
                matches.append((specificity, rule.relation))
        if not matches:
            return UNKNOWN, False
        best = max(rank for rank, _ in matches)
        relations = {relation for rank, relation in matches if rank == best}
        return (next(iter(relations)) if len(relations) == 1 else UNKNOWN), best[0]

    def desktop_relation(self, item):
        """Only an eligible foreground observation may reach the local content resolver."""
        key = "domain" if item.source == "browser" else "process"
        baseline, specific = self._match(item.source, item.values.get(key), item.values.get("title"))
        if specific or self.content_resolver is None:
            return baseline
        resolved = self.content_resolver(item, baseline)
        return resolved if resolved in (WORK, UNRELATED, UNKNOWN) else baseline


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
    hold_phone_while_corroborated: bool = False
    allow_device_activity_without_camera: bool = False
    confirmed_desktop_idle_seconds: float | None = None
    adaptive_devices: bool = False

    def __post_init__(self):
        if type(self.window_seconds) is not int or not 1 <= self.window_seconds <= 60:
            raise ValueError("window_seconds_out_of_range")
        if type(self.prompt_after_windows) is not int or not 2 <= self.prompt_after_windows <= 120:
            raise ValueError("prompt_window_count_out_of_range")
        if type(self.hold_phone_while_corroborated) is not bool:
            raise ValueError("invalid_phone_hold_configuration")
        if type(self.allow_device_activity_without_camera) is not bool:
            raise ValueError("invalid_device_activity_configuration")
        if type(self.adaptive_devices) is not bool:
            raise ValueError("invalid_adaptive_device_configuration")
        for name in ("camera_max_age", "pc_max_age", "browser_max_age", "phone_receipt_max_age",
                     "phone_max_age", "phone_max_delay", "recent_input_seconds", "away_idle_seconds",
                     "idle_reading_max_seconds", "confirmed_desktop_idle_seconds"):
            value = getattr(self, name)
            if name in ("idle_reading_max_seconds", "confirmed_desktop_idle_seconds") and value is None:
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


def _desktop_key(fresh):
    pc = fresh.get("pc")
    if not pc:
        return None
    browser = fresh.get("browser") if pc.values.get("surface") == "browser_window" else None
    return (_normal(pc.values.get("process")), pc.values.get("surface"),
            _domain(browser.values.get("domain")) if browser else "")


def _foreground_tab(pc, browser):
    process = _normal(pc.values.get("process"))
    return (browser is not None and browser.values.get("status") == "ok"
            and browser.values.get("surface") in ("main_tab", "sidebar")
            and process not in ("", "unknown") and _normal(browser.values.get("process")) == process
            and bool(_domain(browser.values.get("domain"))))


def _computer(profile, pc, browser, idle, present, config, continuing=False):
    if pc is None:
        return None, UNKNOWN, (), False
    browser_front = pc.values.get("surface") == "browser_window"
    if browser_front:
        if not _foreground_tab(pc, browser):
            return ("computer_interaction" if idle is not None and idle <= config.recent_input_seconds
                    else None), UNKNOWN, (pc,), False
        contextual = profile.desktop_relation(browser)
        references = (pc, browser)
    else:
        contextual = profile.desktop_relation(pc)
        references = (pc,)
    if idle is not None and idle <= config.recent_input_seconds:
        return "computer_interaction", contextual, references, browser_front or present is True
    # Finish a running warning while the person watches the same foreground
    # surface. A background tab or an old idle snapshot cannot start a timer.
    if (continuing and present is True and contextual == UNRELATED and idle is not None
            and config.confirmed_desktop_idle_seconds is not None and idle <= config.confirmed_desktop_idle_seconds):
        return "computer_interaction", contextual, references, True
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


@dataclass(frozen=True)
class _PhoneSession:
    report: Evidence
    # A sparse visual observation may support an existing switch, but never
    # establishes the app name or moves the time of the original report.
    visual: Evidence | None
    paused_at: datetime | None = None
    pickup: Evidence | None = None
    # First independent contact after a long pause, never a vote by itself.
    pending_contact: Evidence | None = None
    last_contact: datetime | None = None
    last_grip: tuple | None = None
    # Latest independent phone exposure, never a wrist or an app event.
    lift: Evidence | None = None
    missing_person_at: datetime | None = None
    # Last confirmed raised projection, retained only for matching a new
    # sequence. It cannot vote, extend foreground freshness or add use time.
    raised: Evidence | None = None
    disappeared_at: datetime | None = None


@dataclass(frozen=True)
class _ChatSession:
    report: Evidence
    started: datetime
    last_pc: datetime | None


def _hand_phone(camera):
    return bool(camera and camera.values.get("status") == "ok" and camera.values.get("present") is True
                and camera.values.get("interaction") == "phone_near_hand"
                and camera.values.get("interaction_source") in PHONE_INTERACTION_ORIGINS)


def _unreliable_camera(frame):
    return (frame.values.get("status") != "ok" or frame.values.get("present") is not True
            or frame.values.get("camera_motion_status") in ("CAMERA_MOTION_SUSPECTED", "ERROR"))


def _isolated_person_miss(history, frame):
    """Tolerate one empty detector frame only between healthy, close observations."""
    v = frame.values
    if not (v.get("status") == "ok" and v.get("present") is False and v.get("person_boxes") == ()
            and v.get("camera_motion_status") == "STABLE" and v.get("pose_status") == "NO_POSE"):
        return False
    prior = next((f for f in reversed(history) if f.observed_at < frame.observed_at), None)
    return bool(prior and not _unreliable_camera(prior)
                and frame.observed_at - prior.observed_at <= timedelta(seconds=1.5))


def _phone_occlusion(history, frame, now):
    """One lost silhouette with the phone still visible, never an absent run."""
    if ("cell phone" not in frame.values.get("adopted_labels", ())
            or not _isolated_person_miss(history, frame)):
        return False
    after = next((f for f in history if f.observed_at > frame.observed_at), None)
    if after:
        return (not _unreliable_camera(after)
                and after.observed_at - frame.observed_at <= timedelta(seconds=1.5))
    prior = next(f for f in reversed(history) if f.observed_at < frame.observed_at)
    return now - prior.observed_at <= timedelta(seconds=1.5)


def _same_phone_extent(previous, current):
    """A partly occluded screen can grow without its visible edge moving."""
    if .55 <= current.height / previous.height <= 1.75:
        return True
    if not .4 <= current.height / previous.height <= 2.5:
        return False
    # Check actual intersection over the smaller extent, not just center distance.
    w = min(previous.width, current.width, (previous.width + current.width) / 2
            - abs(previous.center[0] - current.center[0]))
    h = min(previous.height, current.height, (previous.height + current.height) / 2
            - abs(previous.center[1] - current.center[1]))
    return max(0., w) * max(0., h) >= .55 * min(previous.width * previous.height, current.width * current.height)


def _disappearance(history, session):
    """Keep a measured gap across polling boundaries, not a guessed release."""
    if not session.raised:
        return None
    first = None
    gap = session.disappeared_at
    for frame in history:
        t, v = frame.observed_at, frame.values
        if t <= session.raised.observed_at or (gap and t <= gap):
            continue
        if v.get("phone_view") != "not_seen" or _unreliable_camera(frame):
            first = None
            continue
        first = first or t
        if t - first >= timedelta(seconds=1):
            gap = t
    return gap


def _visual_lift(history, session, floor, end, changed_at):
    """Infer a new pickup from motion, or follow a previously observed lift.

    All lengths are fractions of the image short side. Seeing a static phone,
    receiving another copy of a frame or losing a wrist cannot start use.
    """
    last = session.lift
    anchor = session.pickup if last else None
    if last and anchor.observed_at <= floor:
        return None
    track = []
    cleared = False
    flat = None
    body_motion = False
    gap = timedelta(seconds=1.8)
    hold_gap = timedelta(seconds=2.6)
    reference = session.raised
    if reference and end - reference.observed_at > timedelta(seconds=45):
        reference = None
    lost_at = session.disappeared_at
    for frame in history:
        t, v = frame.observed_at, frame.values
        if t <= changed_at or (last and t <= last.observed_at):
            continue
        box = v.get("phone_box")
        if _unreliable_camera(frame) or v.get("phone_view") in ("apart", "one_far"):
            if last:
                return None
            track.clear()
            cleared = body_motion = False
            flat = None
            if v.get("phone_view") in ("apart", "one_far"):
                lost_at = None
            continue
        # One weak, ambiguous or missing exposure does not establish a release.
        # It cannot renew the last good observation either.
        if v.get("camera_motion_status") != "STABLE":
            continue
        if v.get("phone_view") == "not_seen":
            if track and t - track[-1][0] > gap:
                track.clear()
                body_motion = False
            if not track:
                cleared = True
            continue
        if not box:
            continue
        # A tilted handset is often projected as an almost square box.
        # Only a distinctly flat orientation is a desk baseline.
        if not (.06 <= box.height <= .55 and .32 <= box.width / box.height <= 1.30):
            if last:
                return None
            track.clear()
            body_motion = False
            cleared = box.width >= 1.5 * box.height
            flat = box if cleared and box.confidence >= .40 else None
            lost_at = None
            continue
        if t <= floor:
            # Pre-input frames can only describe the desk, never vote for use.
            flat = None
            cleared = False
            continue
        if last:
            prev, origin = last.values["phone_box"], anchor.values["phone_box"]
            if box.confidence < .30 and (prev.confidence < .40 or math.dist(prev.center, box.center) > .06):
                continue
            if (t - last.observed_at > hold_gap or math.dist(prev.center, box.center) > .14
                    or box.center[1] - origin.center[1] > .12
                    or not _same_phone_extent(prev, box)):
                return None
            if box.pixels != prev.pixels:
                last = frame
            continue
        if box.confidence < .35 or any(b.pixels == box.pixels for _, b in track):
            continue
        if track and (t - track[-1][0] > gap or math.dist(track[-1][1].center, box.center) > .16
                      or not .6 <= box.height / track[-1][1].height <= 1.65):
            track.clear()
            cleared = body_motion = False
            flat = None
        track.append((t, box))
        body_motion |= bool(box.near_upper_body and v.get("phone_body_motion"))
        first, origin = track[0]
        # The camera can skip the upward movement entirely. A visible
        # change from a flat phone to the raised position is also motion.
        from_desk = (flat and flat.center[1] - box.center[1] >= .15 and flat.pixels != box.pixels
                     and abs(flat.center[0] - box.center[0]) <= .30
                     and .5 <= box.height / flat.width <= 2.)
        moved = (math.dist(origin.center, box.center) >= max(.04, .30 * box.height)
                 and (cleared or origin.center[1] - box.center[1] >= .06))
        # Do not require the phone to keep moving once the user has picked it
        # up. Switching apps or a real grip can seed continuity. After release
        # only fresh pickup evidence can rearm, not the old switch.
        recent_use = (not session.paused_at and
                      first - (session.last_contact or changed_at) <= _PHONE_SWITCH_GRACE)
        # A fast second lift can fall between camera samples. Require an
        # actual disappearance followed by independent, matching exposures
        # close to a previously confirmed raised phone in this visit.
        returned = False
        if (reference and lost_at and timedelta(0) < first - lost_at <= timedelta(seconds=8)
                and first > reference.observed_at and first - reference.observed_at >= hold_gap):
            prior = reference.values["phone_box"]
            returned = (math.dist(prior.center, box.center) <= .12
                        and _same_phone_extent(prior, box) and box.pixels != prior.pixels)
        reappeared = cleared and body_motion and box.near_upper_body
        near_count = sum(b.near_upper_body for _, b in track)
        if ((from_desk or moved or recent_use or reappeared or returned)
                and len(track) >= 3 and t - first >= timedelta(seconds=.6)
                and sum(b.confidence >= .40 for _, b in track) >= 2
                and near_count >= (1 if recent_use or returned else 2)
                and max(b.confidence for _, b in track) >= .50):
            last = anchor = frame
    return last if last and end - last.observed_at <= hold_gap else None


def _confirmed_grips(history, floor, *, support_for=None, previous=None):
    """Two distinct exposures with the same visible hand and phone, after any handoff."""
    confirmed = set()
    recent = deque()
    if previous and previous[0] > floor and history and previous[0] < history[0].observed_at:
        # The first exposure of a pair can expire from the 4s camera buffer
        # between preview and commit. Preserve only the last proven contact.
        recent.append(previous)
    missing = None
    absent_since = None
    for frame in history:
        stamp = frame.observed_at
        view = frame.values.get("phone_view")
        if stamp <= floor or _unreliable_camera(frame) or view in ("apart", "one_far"):
            recent.clear()
            missing = absent_since = None
            continue
        while recent and stamp - recent[0][0] > timedelta(seconds=2.5):
            recent.popleft()
        if view == "not_seen":
            # A missed YOLO frame alone is not evidence that the hand moved.
            missing = stamp
            absent_since = absent_since or stamp
            if stamp - absent_since >= timedelta(seconds=2):
                recent.clear()
            continue
        absent_since = None
        candidate = frame.values.get("phone_grip_support" if support_for else "phone_grip_candidate")
        if not candidate:
            continue
        if previous == (stamp, candidate):
            confirmed.add(frame.evidence_id)
        if recent and recent[-1][1][0] != candidate[0]:
            recent.clear()
        if support_for and (candidate[0] != support_for[0] or candidate[3] == support_for[3]
                            or math.dist(candidate[1:3], support_for[1:3]) > .08):
            recent.clear()
            continue
        # At high FPS the immediately preceding frame may always be too close.
        for prior, other in reversed(recent):
            limit = .08 if support_for or (missing and missing > prior) else .18
            if ((stamp - prior).total_seconds() >= .15 and candidate[3] != other[3]
                    and math.dist(candidate[1:3], other[1:3]) <= limit):
                confirmed.add(frame.evidence_id)
                break
        recent.append((stamp, candidate))
    return confirmed


def _recent_hand(camera, history, grips):
    """A missed object detection may bridge only the existing short camera TTL."""
    if camera is None:
        return None
    for frame in reversed(history):
        if _unreliable_camera(frame):
            break
        if _hand_phone(frame) or frame.evidence_id in grips:
            return frame
    return None


def _resume_contact(session, history, last_input, end, grips, *, paired):
    """Return (confirmed, pending) from distinct camera observations after PC use."""
    paused = session.paused_at
    floor = max(paused, last_input or paused)
    first = session.pending_contact
    if first and first.observed_at <= floor:
        first = None
    for frame in history:
        if frame.observed_at <= floor or not (_hand_phone(frame) or frame.evidence_id in grips):
            continue
        if (frame.observed_at <= paused + _PHONE_PC_PAUSE or
                (frame.evidence_id in grips and paired)):
            return frame, None
        # Beyond a minute only an app reported together with an unlock can
        # be resumed. One stale frame seen by many previews is still one frame.
        if not paired:
            continue
        if first and frame.observed_at <= first.observed_at:
            continue
        if first and frame.observed_at - first.observed_at <= _PICKUP_PAIR_WINDOW:
            return frame, None
        first = frame
    if first and end - first.observed_at > _PICKUP_PAIR_WINDOW:
        first = None
    return None, first


def _phone_put_down(history, changed_at, contact):
    """Suspend use, not app identity. Do not turn a missed pose into a release."""
    first = None
    for frame in reversed(history):
        stamp = frame.observed_at
        if stamp <= changed_at or (contact and stamp <= contact) or _unreliable_camera(frame) or _hand_phone(frame):
            break
        # Give a newly reported foreground change priority over a contradictory
        # camera until a hand has actually been seen, or the short grace expires.
        if contact is None and stamp < changed_at + _PHONE_SWITCH_GRACE:
            break
        view = frame.values.get("phone_view")
        if view == "apart":
            return stamp
        if view not in ("one_far", "not_seen"):
            # A missing pose breaks a run of weak evidence. It cannot undo
            # an unambiguous release earlier in this window.
            first = None
            continue
        if first is None:
            first = stamp
        elif first - stamp >= timedelta(seconds=2 if view == "not_seen" else 1):
            return first
    return None


def _chat_progress(profile, pc, browser, last_input, since):
    # A heartbeat or an unchanged editor title doesn't establish progress.
    # The PC logger only supplies aggregate idle time. When an input cannot be
    # attributed, err on the side of allowing work rather than warning.
    if not pc:
        return None
    progress = last_input if last_input is not None and last_input > since else None
    if pc.values.get("surface") == "browser_window":
        if not _foreground_tab(pc, browser):
            return progress
        if (browser.observed_at > since and browser.values.get("event") in
                ("page_interaction", "sidebar_click", "sidebar_scroll", "sidebar_drag")):
            progress = max(progress or since, browser.observed_at)
        target = browser
    else:
        target = pc
    if progress and profile.desktop_relation(target) != UNRELATED:
        return progress
    return None


def _new_contact_arrival(frame, start):
    """A late hand frame may vote once, on receipt, never in a completed bin."""
    return (frame.source == "camera" and frame.available_at >= start > frame.observed_at
            and start - frame.observed_at <= timedelta(seconds=1))


def _adaptive_phone(profile, state, records, fresh, pc_idle, start, end, config):
    """Choose a corroborated phone over the foreground desktop, or defer to that desktop."""
    previous, state.chat = state.chat, None
    session, state.phone_session = state.phone_session, None
    camera, pc, browser, phone = (fresh.get(source) for source in SOURCES)
    last_input = end - timedelta(seconds=pc_idle) if pc_idle is not None else None
    # A receipt alone expires normally. The Shortcuts paired app + unlock
    # report can also establish an ongoing foreground visit. A PC action
    # after the switch requires a new hand observation or a new app report.
    history = (*state.lift_prefix, *state.camera_history)
    gaps = [item for item in records if item.source == "camera" and _unreliable_camera(item)]
    # Match the live preview and closed-window paths. A single empty
    # silhouette with a visible phone cannot add a vote or cancel a grip.
    report = state.latest.get("phone")
    if (state.phone_paired and report and report.values.get("status") == "active"
            and ("phone", None) not in state.contested and camera):
        skipped = {f.evidence_id for f in history if f.values.get("present") is False
                   and _phone_occlusion(history, f, end)}
        if skipped:
            history = tuple(f for f in history if f.evidence_id not in skipped)
            gaps = [f for f in gaps if f.evidence_id not in skipped]
            if camera.evidence_id in skipped:
                camera = history[-1] if history else None
    if session and session.raised and state.phone_paired and report is session.report:
        session = replace(session, disappeared_at=_disappearance(history, session))
    interrupted = bool(gaps)
    held = phone is None
    # A head can briefly disappear behind a raised phone. Pause immediately,
    # retaining only the paired app identity, never its accumulated use.
    if (session and state.phone_paired
            and state.latest.get("phone") is session.report and ("phone", None) not in state.contested
            and (session.missing_person_at or gaps)):
        missing = session.missing_person_at
        if gaps:
            if missing or len(gaps) != 1 or not _isolated_person_miss(state.camera_history, gaps[0]):
                return None
            missing = gaps[0].observed_at
        seen = next((f for f in state.camera_history if f.observed_at > missing), None)
        if not seen:
            if end - missing <= timedelta(seconds=1.5):
                state.phone_session = _PhoneSession(session.report, None, missing, missing_person_at=missing,
                                                    raised=session.raised, disappeared_at=session.disappeared_at)
            return None
        if _unreliable_camera(seen) or seen.observed_at - missing > timedelta(seconds=1.5):
            return None
        session = _PhoneSession(session.report, None, missing, raised=session.raised,
                                disappeared_at=session.disappeared_at)
        interrupted = False
    # A delayed camera sample can just miss a bin while remaining fresh.
    # Only a newly delivered contact can bridge a capture just before the
    # boundary. A stale frame repeatedly read from disk cannot vote again.
    continuous = (session is not None and not interrupted
                  and camera is not None and not _unreliable_camera(camera)
                  and state.latest.get("phone") is session.report and ("phone", None) not in state.contested)
    if held:
        if not continuous:
            return None
        phone = session.report
    if phone.values.get("status") != "active" or phone.values.get("event") not in ("opened", "foreground_observed"):
        return None
    app = _phone_name(phone.values.get("app"))
    if not app:
        return None
    interrupted |= any(item.source == "phone" and (item.values.get("status") != "active"
                        or _phone_name(item.values.get("app")) != app) for item in records)
    paired = phone.values.get("unlocked_at_report") is True
    # Re-reading an unchanged foreground is not an app switch. A new
    # opened event or a foreground report paired with unlock is actionable.
    changed_at = state.phone_changed_at or phone.observed_at
    if (session and phone is not session.report and not interrupted
            and phone.values.get("event") == "foreground_observed" and not paired
            and _phone_name(session.report.values.get("app")) == app
            and camera and not _unreliable_camera(camera)):
        session = replace(session, report=phone)
        continuous = True
    same_visit = continuous and not interrupted and session.report is phone
    paired = paired or (same_visit and state.phone_paired)
    # A paired switch received while typing may be too old to vote by the
    # time typing stops. Retain it as dormant, requiring a fresh pickup.
    if (not same_visit and paired and not gaps and camera and not _unreliable_camera(camera)
            and last_input and last_input >= changed_at and phone in records):
        session = _PhoneSession(phone, None, last_input)
        same_visit = True
    pickup = session.pickup if same_visit else None
    contact = session.last_contact if same_visit else None
    last_grip = session.last_grip if same_visit else None
    raised = session.raised if same_visit else None
    disappeared = session.disappeared_at if same_visit else None
    already_paused = session.paused_at if same_visit else None
    floor = max(changed_at, last_input or changed_at, already_paused or changed_at)
    previous_grip = (contact, last_grip) if contact and last_grip and not already_paused else None
    grips = _confirmed_grips(state.camera_history, floor, previous=previous_grip)
    hand = _recent_hand(camera, state.camera_history, grips)
    anchor = pickup.observed_at if pickup else changed_at
    if hand and hand.observed_at < anchor:
        hand = None
    # iOS does not reopen the app when the display stays on. Keep identity
    # separate from active use. No warning or chat time accrues while paused.
    missed_window = (end - start).total_seconds() >= config.window_seconds and (
        camera is None or (camera.observed_at < start and not
                           (hand is camera and _new_contact_arrival(camera, start))))
    if missed_window and same_visit and held:
        if paired:
            paused = session.paused_at or (last_input if last_input and last_input > anchor else start)
            state.phone_session = _PhoneSession(phone, session.visual, paused, pickup, session.pending_contact,
                                                contact, raised=raised, disappeared_at=disappeared)
        return None
    # Without a reliable hand require an already established, unlocked app,
    # a new motion sequence after PC activity, and continuing visual support.
    lift = None
    if same_visit and paired:
        if hand and hand.observed_at <= floor:
            hand = None
        if not hand and pc_idle is not None and (already_paused or last_input < anchor):
            lift = _visual_lift(history, session, floor, end, changed_at)
        if lift:
            if not session.lift:
                pickup = lift
            anchor = pickup.observed_at
        elif session.lift and not hand:
            state.put_down_at = max(floor, disappeared or camera.observed_at)
            state.phone_session = _PhoneSession(phone, None, state.put_down_at, raised=raised,
                                                disappeared_at=disappeared)
            return None
    if hand and (contact is None or hand.observed_at > contact):
        contact = hand.observed_at
        last_grip = hand.values.get("phone_grip_candidate")
    if not lift and state.put_down_at is not None and (not contact or contact <= state.put_down_at):
        # A presence gap can clear the visit object while the old app report
        # still looks fresh. Do not let it veto the last confirmed release.
        if not same_visit or not session.paused_at:
            return None
    # A foreground report describes what is on screen. Once a hand has
    # released it, neither an idle PC nor the same illuminated phone is input.
    if (not lift and camera and not _unreliable_camera(camera)
            and (not already_paused or (contact and contact > already_paused))):
        release = _phone_put_down(state.camera_history, changed_at, contact)
        # Only a frame with actual model output can age out a contact.
        # Presence-only telemetry carries no evidence about visible objects.
        # At the timeout boundary allow one further exposure to corroborate
        # a grip already in progress. This never starts or revives a visit.
        patience = _HAND_OCCLUSION
        if contact and camera.values.get("phone_grip_candidate"):
            patience += timedelta(seconds=1.5)
        # A tightly matched weak pair only bridges an established grip.
        # It cannot move the original contact timestamp or start a new visit.
        if (not release and contact and last_grip and not already_paused
                and (last_input is None or last_input < contact)
                and camera.observed_at - contact > _HAND_OCCLUSION):
            support = _confirmed_grips(state.camera_history, contact, support_for=last_grip)
            if any(f.evidence_id in support and camera.observed_at - f.observed_at <= timedelta(seconds=2)
                   for f in state.camera_history):
                patience = _HAND_OCCLUSION + timedelta(seconds=2)
        if (not release and camera.values.get("person_boxes") is not None
                and camera.observed_at - (contact or changed_at) > patience):
            release = camera.observed_at
        if release:
            state.put_down_at = release
            state.phone_session = _PhoneSession(phone, session.visual if same_visit else None, release, pickup,
                                                raised=raised, disappeared_at=disappeared)
            return None
    if not lift and same_visit and (session.visual or paired or session.paused_at):
        paused = session.paused_at
        if paused is None and last_input is not None and last_input > anchor:
            if hand and hand.observed_at > last_input:
                pickup = hand
            elif not hand or hand.observed_at < last_input:
                paused = last_input
        if paused is not None:
            pending = None
            if session.paused_at is not None:
                hand, pending = _resume_contact(session, state.camera_history, last_input, end, grips, paired=paired)
            else:
                hand = None
            if not hand:
                if paired or end <= paused + _PHONE_PC_PAUSE:
                    state.phone_session = _PhoneSession(phone, session.visual, paused, pickup, pending, raised=raised,
                                                        disappeared_at=disappeared)
                return None
            pickup = hand
            contact = hand.observed_at
            last_grip = hand.values.get("phone_grip_candidate")
        anchor = pickup.observed_at if pickup else changed_at
    if hand and last_input is not None and last_input > hand.observed_at:
        # New keyboard/mouse activity supersedes an older wrist observation.
        return None
    if not hand and not lift:
        # Without a hand detection, require a switch after the last actual
        # input, verified by a subsequent idle PC sample and (if present)
        # a subsequent camera sample. Neither a passive tab nor a notification
        # while typing is enough.
        if (pc_idle is None or (pc_idle < 4 and (held or end - changed_at > _PHONE_SWITCH_GRACE))
                or not last_input < anchor <= pc.observed_at
                or (camera is None and not config.allow_device_activity_without_camera)
                or (camera and (_unreliable_camera(camera) or camera.observed_at < anchor))):
            return None
    visual = session.visual if session and session.report is phone and not interrupted else None
    if camera and not _unreliable_camera(camera):
        for frame in reversed(state.camera_history):
            if frame.observed_at < anchor or _unreliable_camera(frame):
                break
            if _hand_phone(frame) or "cell phone" in frame.values.get("adopted_labels", ()):
                visual = frame
                break
    recent_visual = visual and (end - visual.observed_at).total_seconds() <= config.phone_max_age
    if held and not (recent_visual or paired):
        return None
    state.put_down_at = None
    if lift and lift is not raised:
        raised = lift
        disappeared = None
    elif hand and hand is not raised and hand.values.get("phone_box"):
        raised = hand
        disappeared = None
    state.phone_session = _PhoneSession(phone, visual, pickup=pickup, last_contact=contact, last_grip=last_grip,
                                        lift=lift, raised=raised, disappeared_at=disappeared)
    refs = [(phone, "phone_session_start" if held else "fresh_app_event")]
    if hand:
        refs.append((hand, "reliable_phone_interaction"))
    if camera and camera is not hand:
        refs.append((camera, "person_present"))
    if not hand:
        refs.append((pc, "idle_pc"))
        if pickup:
            refs.append((pickup, "phone_pickup_after_input"))
        if held and recent_visual and visual is not pickup:
            refs.append((visual, "phone_visual_support"))
    voter = camera if camera else pc
    if not hand and pc.observed_at < start and not ((recent_visual or paired) and camera and camera.observed_at >= start):
        voter = None
    relation = profile.match("phone", app)
    state.device_reason = "phone_in_hand" if hand else "phone_switch_after_input"
    if hand and hand.evidence_id in grips:
        state.device_reason = "phone_grip_confirmed"
    if lift:
        state.device_reason = "phone_visual_pickup"
    elif pickup and not hand:
        state.device_reason = "phone_pickup_after_input"
    elif held and not recent_visual:
        state.device_reason = "phone_unlocked_and_pc_idle"
    if relation == UNKNOWN and app not in _PHONE_CHAT and app not in _PHONE_LEISURE:
        classify_app = getattr(profile.content_resolver, "phone_category", None)
        if callable(classify_app):
            category = classify_app(app)
            if category in (WORK, UNRELATED):
                relation = category
    if app in _PHONE_CHAT:
        # Preserve neither a timer across an intervening close/switch nor
        # time before the report and its first independent corroboration.
        if (previous and _phone_name(previous.report.values.get("app")) == app and not interrupted
                and pc_idle is not None and previous.last_pc is not None):
            started = previous.started
        else:
            started = max(start, phone.available_at, voter.available_at if voter else start)
        # A sample just after the window boundary may report an input just
        # before it. Compare with the previous PC observation, not the bin.
        since = max(started, previous.last_pc) if previous and previous.last_pc else started
        progress = _chat_progress(profile, pc, browser, last_input, since)
        if progress:
            started = max(started, progress)
        state.chat = _ChatSession(phone, started, pc.observed_at) if pc_idle is not None else None
        if state.chat and (end - started).total_seconds() >= _CHAT_GRACE_SECONDS:
            relation = UNRELATED
            state.device_reason = "phone_chat_timeout"
            if hand:
                refs.append((pc, "pc_no_work_progress"))
        else:
            relation = UNKNOWN
            state.device_reason = "phone_chat_grace"
    elif app in _PHONE_LEISURE and relation != WORK:
        relation = UNRELATED
    confidence = "uncertain" if relation == UNKNOWN else "high" if voter else "moderate"
    return ("possible_phone_use" if camera else "phone_activity"), relation, confidence, refs, voter


def _local(profile, fresh, camera_history, start, end, config, continuing=False, *, state=None, records=()):
    camera, pc, browser, phone = (fresh.get(source) for source in SOURCES)
    present = camera.values.get("present") if camera else None
    pc_idle = _number(pc.values.get("idle_seconds")) if pc else None
    if pc_idle is not None:
        # A carried-forward sample cannot claim fresh input repeatedly.
        pc_idle += (end - pc.observed_at).total_seconds()
    if any((left < end and start < right) if config.adaptive_devices else (left <= start and end <= right)
           for left, right in profile.breaks):
        if config.adaptive_devices:
            state.chat, state.phone_session, state.device_reason = None, None, "scheduled_break"
        return "scheduled_break", BREAK, "high", [], None

    phone_signal = (phone is not None and phone.values.get("status") == "active" and
                    phone.values.get("event") in ("opened", "foreground_observed"))
    near_hand = _hand_phone(camera)
    if config.adaptive_devices:
        selected = _adaptive_phone(profile, state, records, fresh, pc_idle, start, end, config)
        if selected:
            return selected
        # An uncorroborated app must not be re-selected by the legacy handoff.
        phone_signal = False
    phone_context = profile.match("phone", phone.values.get("app")) if phone_signal else UNKNOWN
    computer_activity, computer_context, refs, corroborated = _computer(
        profile, pc, browser, pc_idle, present, config, continuing)
    phone_refs = [(camera, "reliable_phone_interaction"), (phone, "fresh_app_event")] if near_hand and phone_signal else []
    computer_refs = [(item, "foreground_browser" if item.source == "browser" else
                      "continued_foreground" if computer_activity == "computer_interaction" and pc_idle > config.recent_input_seconds else
                      "recent_input" if computer_activity == "computer_interaction" else "foreground_context") for item in refs]
    if camera and present is True and refs:
        computer_refs.append((camera, "person_present"))
    # The ordinary desktop grace period can outlast the entire phone report.
    # A switch to a known phone app can supersede it when the user is present
    # and a subsequent PC sample confirms there was no further input.
    phone_after_pc = (config.hold_phone_while_corroborated and phone_signal and pc_idle is not None and
                      pc_idle >= 4 and pc_idle > (end - phone.observed_at).total_seconds() and
                      phone.observed_at <= pc.observed_at)
    # A receipt-only open cannot establish when the phone took over. Retain
    # both signals if recent desktop input was followed by a fresh, specifically
    # task-matched page. An idle app or a generic domain match is insufficient.
    if (phone_after_pc and phone_context == UNRELATED and not near_hand
            and phone.values.get("event") == "opened" and phone.values.get("receipt_basis") != "device_event_time"
            and ((camera is None and config.allow_device_activity_without_camera)
                 or (present is True and camera.observed_at >= phone.observed_at))
            and computer_activity == "computer_interaction" and computer_context == WORK
            and browser in refs and browser.values.get("surface") == "main_tab"
            and (end - browser.observed_at).total_seconds() <= pc_idle
            and profile.match("browser", browser.values.get("domain")) != WORK):
        return "mixed_device_activity", UNKNOWN, "uncertain", computer_refs + [(phone, "fresh_app_event")], None
    if config.allow_device_activity_without_camera and camera is None and phone_after_pc:
        # An authenticated foreground switch plus a later idle desktop sample
        # supports digital use only. It says nothing about a hand or posture.
        references = [(phone, "fresh_app_event"), (pc, "idle_pc")]
        if phone_context == UNKNOWN:
            return "phone_activity", UNKNOWN, "uncertain", references, None
        return "phone_activity", phone_context, "high", references, pc
    if phone_after_pc and present is True and camera.observed_at >= phone.observed_at:
        refs = [(phone, "fresh_app_event"), (pc, "idle_pc"),
                (camera, "reliable_phone_interaction" if near_hand else "person_present")]
        if phone_context == UNKNOWN:
            return "phone_activity", UNKNOWN, "uncertain", refs, None
        # Require a new presence sample and an independently sampled idle PC
        # in every voting window. A held app report alone cannot start a timer.
        voter = camera if min(pc.observed_at, camera.observed_at) >= start else None
        return "possible_phone_use", phone_context, "high" if voter else "moderate", refs, voter
    if phone_refs and computer_activity == "computer_interaction":
        conflict = WORK in (computer_context, phone_context) and UNRELATED in (computer_context, phone_context)
        if conflict or computer_context == UNKNOWN or phone_context == UNKNOWN:
            return "mixed_device_activity", UNKNOWN, "uncertain", computer_refs + phone_refs, None
        voting = pc if corroborated else None
        return "mixed_device_activity", computer_context, "high" if voting else "moderate", computer_refs + phone_refs, voting
    if phone_refs:
        # Live hold uses a new hand observation in each window while the app
        # report is fresh; it never votes using the carried app report alone.
        voter = (camera if config.hold_phone_while_corroborated or
                 phone.values.get("receipt_basis") == "device_event_time" else phone)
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
        if config.allow_device_activity_without_camera and camera is not None and present is not True:
            return computer_activity, UNKNOWN, "uncertain", computer_refs + [(camera, "presence_not_confirmed")], None
        direct_input = (config.allow_device_activity_without_camera and camera is None
                        and computer_activity == "computer_interaction" and pc.values.get("status") == "ok")
        if config.adaptive_devices:
            state.device_reason = ("desktop_input" if pc_idle is not None and pc_idle <= config.recent_input_seconds
                                   else "desktop_context")
        voting = pc if corroborated or direct_input else None
        if (continuing and config.confirmed_desktop_idle_seconds and voting and voting.observed_at < start
                and present is True and camera.observed_at >= start):
            # A fresh camera sample can bridge one PC sampling boundary.
            voting = camera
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
            relevance = UNKNOWN if browser_context else profile.desktop_relation(item)
            reason = "task_process_match" if relevance != UNKNOWN else "recent_input"
        elif item.source == "browser":
            relevance = profile.desktop_relation(item)
            reason = "task_domain_match" if relevance != UNKNOWN else reason
        elif item.source == "phone":
            relevance = profile.match("phone", item.values.get("app"))
            reason = "task_app_match" if relevance != UNKNOWN else reason
        else:
            relevance = UNKNOWN
        yield ReviewEvidence(item.evidence_id, item.source, reason,
                             {WORK: "match", UNRELATED: "unmatched"}.get(relevance, "unknown"))


def _interrupted(records, references, profile, *, chat=None, adaptive=False):
    """Do not count a window as continuous if it contains a contrary observation."""
    accepted = {item.source: item for item, _ in references}
    idle_phone = "phone" in accepted and any(reason in ("idle_pc", "pc_no_work_progress") for _, reason in references)
    if idle_phone:
        idle_since = next((item.observed_at for item, reason in references if reason == "phone_pickup_after_input"),
                          accepted["phone"].observed_at)
    recent_hand = adaptive and any(reason == "reliable_phone_interaction" for _, reason in references)
    for item in records:
        current = accepted.get(item.source)
        if current is None:
            continue
        values, expected = item.values, current.values
        if item.source == "pc":
            if idle_phone:
                idle = _number(values.get("idle_seconds"))
                if (values.get("status") != "ok" or idle is None or
                        (not chat and idle <= (item.observed_at - idle_since).total_seconds())):
                    return True
                continue
            if (values.get("status") != "ok" or values.get("process") != expected.get("process")
                    or (item is not current and values.get("surface") != "browser_window"
                        and profile.desktop_relation(item) != UNRELATED)):
                return True
        elif item.source == "browser":
            if (_normal(values.get("process")) == _normal(expected.get("process"))
                    and (values.get("status") != "ok"
                         or (item is not current and profile.desktop_relation(item) != UNRELATED))):
                return True
        elif item.source == "phone":
            if values.get("status") != "active" or _phone_name(values.get("app")) != _phone_name(expected.get("app")):
                return True
        elif ("phone" in accepted or "browser" not in accepted) and (
                values.get("status") != "ok" or values.get("present") is not True
                or (adaptive and _unreliable_camera(item))
                or ("phone" in accepted and not idle_phone and not recent_hand
                    and values.get("interaction") != "phone_near_hand")):
            return True
    return False


def _channel(item):
    return item.source, _normal(item.values.get("process")) if item.source == "browser" else None


def _signal(item):
    """Compare task evidence, independent of equivalent event metadata or IDs."""
    values = item.values
    status = values.get("status")
    if item.source == "camera":
        return (status, values.get("present"), _hand_phone(item), values.get("phone_view"),
                values.get("phone_grip_candidate"), values.get("phone_grip_support"), values.get("phone_box"))
    if item.source == "phone":
        return status, _phone_name(values.get("app")), values.get("receipt_basis"), values.get("delay_seconds")
    context = (status, _normal(values.get("process")), _normal(values.get("title")), values.get("surface"))
    if item.source == "browser":
        return (*context, _domain(values.get("domain")))
    return (*context, values.get("idle_seconds"))


def _confirmed_tab_switch(anchor, fresh, records, start):
    """An explicit foreground switch plus current visual presence can bridge one PC gap."""
    pc, browser = fresh.get("pc"), fresh.get("browser")
    camera, phone = fresh.get("camera"), fresh.get("phone")
    if (not anchor or not pc or not browser or pc.evidence_id != anchor[0]
            or not _foreground_tab(pc, browser) or browser.values.get("surface") != "main_tab"
            or browser.observed_at < start or not _normal(browser.values.get("title"))
            or anchor[1][-1] == _domain(browser.values.get("domain"))
            or not camera or camera.observed_at < start or camera.values.get("present") is not True
            or _unreliable_camera(camera) or camera.values.get("interaction") == "phone_near_hand"
            or (phone and phone.values.get("status") == "active")):
        return False
    # Never carry a timer on heartbeats alone. The caller still checks every
    # intervening page for contrary evidence and verifies the new relation.
    return (any(item.source == "browser" and item.values.get("event") == "activated"
                and _signal(item) == _signal(browser) for item in records)
            and not any(item.source == "phone" and item.values.get("status") == "active"
                        for item in records))


def _same_page_update(anchor, fresh, records, start):
    """One current tab observation may bridge the gap after a real PC vote."""
    pc, browser = fresh.get("pc"), fresh.get("browser")
    if (not anchor or not pc or not browser or browser.observed_at < start
            or anchor != (pc.evidence_id, _signal(browser))):
        return False
    phone, camera = fresh.get("phone"), fresh.get("camera")
    if ((phone and phone.values.get("status") == "active") or
            (camera and camera.values.get("interaction") == "phone_near_hand")):
        return False
    # A tab activation, a focus transition, or even a brief switch to another
    # page and back invalidates the old foreground observation.
    for item in records:
        if item.source == "browser" and (item.values.get("event") not in ("heartbeat", "page_interaction")
                                         or _signal(item) != anchor[1]):
            return False
        if item.source == "phone" and item.values.get("status") == "active":
            return False
    return True


@dataclass
class _FocusState:
    """Evidence and counters carried from the preceding complete live window."""
    latest: dict = field(default_factory=dict)
    browser_latest: dict = field(default_factory=dict)
    camera_history: deque = field(default_factory=deque)
    lift_prefix: tuple = ()
    phone_changed_at: datetime | None = None
    phone_paired: bool = False
    put_down_at: datetime | None = None
    contested: dict = field(default_factory=dict)
    browser_episode_floor: datetime | None = None
    confirmed_desktop: tuple | None = None
    browser_anchor: tuple | None = None
    streak: int = 0
    alerted: bool = False
    last_alert_reason: tuple | None = None
    last_review_signature: tuple | None = None
    station: object | None = None
    empty_windows: int = 0
    chat: _ChatSession | None = None
    phone_session: _PhoneSession | None = None
    device_reason: str = "unconfirmed"

    def precedes_latest(self, item):
        source, process = _channel(item)
        previous = self.browser_latest.get(process) if process is not None else self.latest.get(source)
        return previous is not None and item.observed_at < previous.observed_at


def infer_focus(evidence, *, profile, start_utc, end_utc, config=FusionConfig(), reviewer=None,
                include_review_context=False, include_workstation=False, _state=None):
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
    state = _state if _state is not None else _FocusState()
    latest, browser_latest = state.latest, state.browser_latest
    camera_history, contested = state.camera_history, state.contested
    cursor, step = start, timedelta(seconds=config.window_seconds)
    output = []
    streak, alerted = state.streak, state.alerted
    last_alert_reason = state.last_alert_reason
    last_review_signature = state.last_review_signature
    browser_episode_floor = state.browser_episode_floor
    station = state.station
    if include_workstation and station is None:
        from .focus_workstation_presence import WorkstationPresence
        station = WorkstationPresence()
    empty_windows = state.empty_windows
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
                        state.lift_prefix = ()
            elif prior is None or arriving.observed_at > prior.observed_at:
                contested.pop(channel, None)
                if source == "phone" and (prior is None or
                        arriving.values.get("event") != "foreground_observed" or
                        arriving.values.get("unlocked_at_report") is True or
                        _phone_name(arriving.values.get("app")) != _phone_name(prior.values.get("app"))):
                    state.phone_changed_at = arriving.observed_at
                    state.phone_paired = arriving.values.get("unlocked_at_report") is True
                    state.put_down_at = None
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
        # A partial preview may have already seen the start of a lift. Keep
        # the same lookback from this bin's start through commit. The prefix
        # supplies trajectory only; no expired frame can cast a new vote.
        prefix = []
        while camera_history and camera_history[0].observed_at < oldest_camera:
            expired = camera_history.popleft()
            if config.adaptive_devices and expired.observed_at >= cursor - timedelta(seconds=config.camera_max_age):
                prefix.append(expired)
        state.lift_prefix = tuple(prefix)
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
        desktop = _desktop_key(fresh) if config.confirmed_desktop_idle_seconds else None
        continuing = desktop is not None and desktop == state.confirmed_desktop
        state.device_reason = "unconfirmed"
        activity, relation, confidence, refs, voter = _local(profile, fresh, camera_history, cursor, cutoff,
                                                            config, continuing, state=state, records=window_records)
        alert_reason = (activity, tuple(item.source for item, _ in refs))
        phone_ref = next((item for item, _ in refs if item.source == "phone"), None)
        if config.adaptive_devices and phone_ref:
            # An older wrist frame and a newer presence frame still describe
            # one camera. Detector cadence must not change the episode ID.
            alert_reason = (activity, ("phone",))
        if (config.hold_phone_while_corroborated or config.adaptive_devices) and phone_ref:
            alert_reason += (_phone_name(phone_ref.values.get("app")),)
        if (config.allow_device_activity_without_camera
                and activity == "computer_interaction" and relation == UNRELATED
                and alert_reason == last_alert_reason and voter is pc and pc.observed_at < cursor
                and not any(info.get("signal_status") == "contested" for info in health.values())
                and ((continuing and _same_page_update(state.browser_anchor, fresh, window_records, cursor))
                     or (not continuing and _confirmed_tab_switch(state.browser_anchor, fresh, window_records, cursor)))):
            voter = fresh["browser"]
            refs = [(item, "continued_foreground_browser" if item is voter else reason) for item, reason in refs]
        break_overlap = any(left < cutoff and cursor < right for left, right in profile.breaks)
        voting_records = window_records
        if config.adaptive_devices and phone_ref and state.phone_paired:
            history = (*state.lift_prefix, *camera_history)
            voting_records = [r for r in window_records if not (
                r.source == "camera" and _phone_occlusion(history, r, cutoff))]
        eligible = (relation == UNRELATED and confidence == "high" and voter is not None and
                    (voter.observed_at >= cursor or
                     (config.adaptive_devices and phone_ref and _new_contact_arrival(voter, cursor)
                      and any(item is voter and reason == "reliable_phone_interaction" for item, reason in refs)))
                    and cutoff - cursor == step and
                    not break_overlap and not _interrupted(voting_records, refs, profile,
                                                           chat=state.chat, adaptive=config.adaptive_devices))
        state.confirmed_desktop = desktop if eligible and activity == "computer_interaction" else None
        # Consume the anchor even when the bridge failed. A series of
        # heartbeats alone cannot sustain a warning after PC samples stop.
        state.browser_anchor = None
        if (state.confirmed_desktop and config.allow_device_activity_without_camera and voter is pc
                and pc.values.get("surface") == "browser_window" and browser
                and browser.values.get("surface") == "main_tab" and _normal(browser.values.get("title"))):
            state.browser_anchor = (pc.evidence_id, _signal(browser))
        if not eligible or last_alert_reason != alert_reason:
            streak, alerted = 0, False
        if eligible:
            streak += 1
        alert = streak >= config.prompt_after_windows and not alerted
        alerted = alerted or alert
        last_alert_reason = alert_reason if eligible else None
        review = {"status": "not_needed", "advice": "unknown"}
        review_context = None
        if (not state.chat and relation == UNKNOWN and activity in ("mixed_device_activity", "computer_interaction", "possible_phone_use")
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
        if config.adaptive_devices:
            seconds = round((cutoff - state.chat.started).total_seconds(), 3) if state.chat else 0.
            output[-1].update(device_reason=state.device_reason, chat_seconds=seconds,
                              phone_policy_version=11, chat_grace_seconds=_CHAT_GRACE_SECONDS)
            if phone_ref:
                name = _phone_name(phone_ref.values.get("app"))
                output[-1]["phone_context"] = "phone_" + sha256(name.encode()).hexdigest()[:24]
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
    state.streak, state.alerted = streak, alerted
    state.last_alert_reason = last_alert_reason
    state.last_review_signature = last_review_signature
    state.browser_episode_floor = browser_episode_floor
    state.station, state.empty_windows = station, empty_windows
    return output
