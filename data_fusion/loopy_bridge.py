"""Join live FocusBuddy evidence to the firmware's task revision and event stream."""

from collections import deque
from dataclasses import dataclass, replace
from datetime import timedelta
from hashlib import sha256
import json
import math
import random
import re
import sqlite3
import time

from .focus_content import IYIFAN_DOMAINS as _IYIFAN_DOMAINS, STREAMING_DOMAINS, streaming_goal
from .focus_decision import TaskProfile, UNKNOWN, UNRELATED, WORK, _fresh, _normal, _phone_name, _phone_occlusion
from .focus_workstation_presence import WorkstationPresence
from .sensing_alignment import _time


def _fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _normalized(value):
    return " ".join(_normal(str(value or "")).split())


def _spoken_goal(task):
    """Strip leading speech hesitations only. Preserve the actual task and exceptions."""
    task = _normalized(task).strip("。.!！?？ ")
    return re.sub(r"^(?:(?:[呃额嗯啊]+|(?:u+h+|u+m+|e+r+m*|h+m+)\b)[\s、,，.。…]*)+", "", task)


_WRITING_GOAL = re.compile(r"(?:写|做|修改|完成|编辑|撰写)(?:一篇|一份|我的)?(?:课程|实验|毕业)?(?:报告|论文|文案|文章|作业)|写作|"
                           r"\b(?:writ(?:e|ing)|edit(?:ing)?|draft(?:ing)?|revis(?:e|ing))\b.*"
                           r"\b(?:report|essay|thesis|paper|notes|document|copy)\b")
_CODING_GOAL = re.compile(r"写代码|编程|调试(?:程序|代码|固件|机器人)|开发(?:程序|软件|学习机器人)|"
                          r"\b(?:coding|programming|debugging)\b|"
                          r"\b(?:build|develop|debug)(?:ing)?\b.*\b(?:robot|software|app|firmware)\b")
_SLIDES_GOAL = re.compile(r"(?:做|准备|编辑|制作)(?:演示文稿|幻灯片|ppt)|"
                          r"\b(?:prepar(?:e|ing)|mak(?:e|ing)|(?:design|edit|build)(?:ing)?)\b.*\b(?:slides|presentation)\b")
_STUDY_GOAL = re.compile(r"复习|备考|做题|学(?:习)?(?:数学|物理|英语|编程)|上课|学习$|"
                         r"\b(?:study|studying|revision|homework|coursework|exam prep)\b")
_MEDIA_GOAL = re.compile(r"影视|电影|纪录片|剧集|游戏|视频|拍摄|剪辑|抖音|小红书|社交媒体|爱壹帆|一帆|iyifan|iyf\.tv|kubb\.tv|"
                         r"\b(?:netflix|youtube|tiktok|film|movies?|documentar(?:y|ies)|games?|gaming|streaming|videos?|social media)\b")
_MEDIA_BROWSER = (*STREAMING_DOMAINS, "twitch.tv", "tiktok.com", "douyin.com")
_MEDIA_PHONE = ("netflix", "disney+", "twitch", "tiktok", "抖音", "抖音极速版", "小红书", "rednote")
_MEDIA_PC = ("netflix.exe", "disneyplus.exe", "robloxplayerbeta.exe")
FOCUS_FEEDBACK_PHRASES = {
    "related": {"zh-CN": "收到，算工作。", "en-US": "Got it. That counts as work."},
    "unrelated": {"zh-CN": "收到，这和任务无关。", "en-US": "Got it. That is outside your task."},
}


def _task_surface_rules(goal):
    """Give recognizable goals a small set of local app and site matches."""
    goal = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", goal)
    if _WRITING_GOAL.search(goal):
        pc = ("winword.exe", "wps.exe", "soffice.bin", "wordpad.exe", "onenote.exe")
        browser = ("docs.google.com", "overleaf.com")
        phone = ("word", "microsoft word", "wps office", "google docs", "pages 文稿", "pages")
    elif _SLIDES_GOAL.search(goal):
        pc = ("powerpnt.exe", "wpp.exe")
        browser = ("slides.google.com",)
        phone = ("powerpoint", "microsoft powerpoint", "keynote 讲演", "keynote")
    elif _is_study_robot_task(goal) or _CODING_GOAL.search(goal):
        pc = ("code.exe", "code - insiders.exe", "devenv.exe", "arduino ide.exe", "pycharm64.exe")
        browser = ("github.com", "stackoverflow.com", "docs.python.org", "docs.arduino.cc")
        phone = ("github",)
    elif _STUDY_GOAL.search(goal):
        pc = ("onenote.exe", "anki.exe")
        browser = ("blackboard.com", "blackboard.ic.ac.uk", "moodle.org", "coursera.org", "khanacademy.org")
        phone = ("ankimobile", "anki", "onenote")
    else:
        return {}
    rules = {
        "work_pc": [{"process": key} for key in pc],
        "work_browser": [{"domain": key} for key in browser],
        "work_phone": [{"app": key} for key in phone],
    }
    if not _MEDIA_GOAL.search(goal):
        media_research = streaming_goal(goal)
        rules.update(
            unrelated_pc=[{"process": key} for key in _MEDIA_PC],
            unrelated_browser=[{"domain": key} for key in _MEDIA_BROWSER
                               if not media_research or key not in STREAMING_DOMAINS],
            unrelated_phone=[{"app": key} for key in _MEDIA_PHONE],
        )
        rules["unrelated_browser"].extend([
            {"domain": "youtube.com", "title_contains": "gameplay walkthrough"},
            {"domain": "bilibili.com", "title_contains": "游戏实况"},
            {"domain": "bilibili.com", "title_contains": "综艺"},
        ])
    return rules


def live_task_defaults(profile):
    """Fill gaps for known goals, keeping all rules for explicitly configured surfaces."""
    goal = _normalized(profile.goal)
    rules = _task_surface_rules(goal)
    # The configured robot project can have a more detailed goal than the spoken aliases.
    if not rules and profile.task_id == 'study_robot_development' and not _MEDIA_GOAL.search(goal) and not streaming_goal(goal):
        rules = _task_surface_rules('develop a study robot')
    if not rules:
        return profile
    defaults = TaskProfile.from_dict({'task_id': profile.task_id, **rules})
    groups = {}
    for source in ("pc", "browser", "phone"):
        existing = getattr(profile, source)
        if existing and profile.task_id != 'study_robot_development':
            continue
        known = {rule.key for rule in existing}
        groups[source] = existing + tuple(rule for rule in getattr(defaults, source) if rule.key not in known)
    return replace(profile, **groups)


def profile_for_task(configured, task):
    normalized = _spoken_goal(task)
    if _spoken_goal(configured.goal) == normalized:
        return configured
    if configured.task_id == 'study_robot_development' and _is_study_robot_task(normalized):
        return configured
    return TaskProfile.from_dict({"task_id": "loopy_" + _fingerprint(_normalized(task))[:20], "goal": task,
                                  **_task_surface_rules(normalized)})


def _is_study_robot_task(task):
    # A complete spoken alias can select the configured project. Mentioning it
    # in a longer, potentially unrelated task does not inherit these rules.
    chinese = task.replace(' ', '')
    if re.fullmatch(
        r'(?:我的任务是|我想|我要|我在|我正在|正在)?'
        r'(?:测试(?:(?:focusbuddy|loopy)的?)?专注模式|'
        r'(?:开发|制作|设计|调试|测试|搭建|做)(?:一台|一个|一款|个|这个)?'
        r'(?:(?:监督我?学习(?:的)?|(?:辅助我?学习(?:的)?)|学习监督|专注陪伴|学习|专注)?机器人|'
        r'(?:focusbuddy|loopy)(?:的?(?:原型|机器人|项目))?))', chinese,
    ):
        return True
    return re.fullmatch(
        r'(?:(?:my task is to|i am|i[’\']m|i want to) )?'
        r'(?:(?:test|testing) (?:loopy[’\']s |focusbuddy[’\']s )?focus mode|'
        r'(?:build(?:ing)?|develop(?:ing)?|design(?:ing)?|test(?:ing)?|work(?:ing)? on) '
        r'(?:(?:a|the|my) )?(?:robot|study robot|focus robot|(?:focusbuddy|loopy)(?: prototype| robot| project)?))', task,
    ) is not None


class ContextMemory:
    """Task-scoped exact matches. Contradictory feedback stays unresolved."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS responses ("
                        "stream TEXT, seq INTEGER, task TEXT, context TEXT, label TEXT, response TEXT, "
                        "PRIMARY KEY (stream, seq))")
        self.db.execute("CREATE TABLE IF NOT EXISTS activity_feedback ("
                        "session_id TEXT NOT NULL, decision_end_utc TEXT NOT NULL, decision_json TEXT NOT NULL, "
                        "activity_text TEXT NOT NULL, label TEXT, label_source TEXT, "
                        "PRIMARY KEY (session_id, decision_end_utc))")

    def remember(self, stream, sequence, task, context, label, text):
        if label not in (WORK, UNRELATED):
            return False
        with self.db:
            cursor = self.db.execute("INSERT OR IGNORE INTO responses VALUES (?, ?, ?, ?, ?, ?)",
                                     (str(stream), sequence, _fingerprint(_normalized(task)), context, label, text[:383]))
        return cursor.rowcount == 1

    def match(self, task, context):
        rows = self.db.execute("SELECT DISTINCT label FROM responses WHERE task = ? AND context = ?",
                               (_fingerprint(_normalized(task)), context)).fetchall()
        return rows[0][0] if len(rows) == 1 else UNKNOWN

    def record_activity(self, session, decision, text, label=None, source=None):
        with self.db:
            return self.db.execute(
                "INSERT OR IGNORE INTO activity_feedback VALUES (?, ?, ?, ?, ?, ?)",
                (session, decision["window_end_utc"], json.dumps(decision, ensure_ascii=False),
                 text, label, source)).rowcount == 1

    def confirm_activity(self, session, decision, label):
        if label not in (WORK, UNRELATED):
            return False
        with self.db:
            return self.db.execute(
                "UPDATE activity_feedback SET label = ?, label_source = 'user' "
                "WHERE session_id = ? AND decision_end_utc = ? AND label_source IS NULL",
                (label, session, decision["window_end_utc"])).rowcount == 1

    def match_activity(self, task_id, text):
        rows = self.db.execute(
            "SELECT DISTINCT label FROM activity_feedback WHERE activity_text = ? COLLATE NOCASE "
            "AND label_source = 'user' AND json_extract(decision_json, '$.task_id') = ?",
            (text, task_id)).fetchall()
        return rows[0][0] if len(rows) == 1 else UNKNOWN

    def close(self):
        self.db.close()


class DailyNudge:
    """Schedule rare, user-directed openings during an available daily session."""

    def __init__(self, rng=None):
        self.rng = rng or random.Random()
        self.due_at = None
        self.last_kind = None

    def pause(self):
        self.due_at = None

    def take(self, now, *, hour, last_task, language):
        if self.due_at is None:
            self.due_at = now + self.rng.uniform(5 * 60, 12 * 60)
            return None
        if now < self.due_at:
            return None
        self.due_at = now + self.rng.uniform(8 * 60, 18 * 60)
        zh = language == 'zh-CN'
        options = {
            'wellbeing': '你今天过得怎么样呀？' if zh else 'How’s your day going so far?',
            'curiosity': '今天有没有什么好玩的发现呀？' if zh else 'Found anything fun or surprising today?',
        }
        task = ' '.join((last_task or '').split()).strip('.。!?！？')
        if task:
            # Use the task itself only when it fits comfortably in a short utterance.
            task = task if len(task) <= 30 and any('\u3400' <= c <= '\u9fff' for c in task) == zh else None
            options['previous_task'] = (
                (f'你上次说要{task}，后来顺利吗？' if task else '你上次做的事，后来顺利吗？') if zh
                else (f'How did your task go, “{task}”?' if task else 'How did that task you were working on go?')
            )
        if hour >= 23 or hour < 5:
            options['late'] = '已经很晚啦，你想休息一下吗？' if zh else 'It’s getting late. Fancy a little break?'
        self.last_kind = self.rng.choice([kind for kind in options if kind != self.last_kind])
        return options[self.last_kind]


def assess_activity_description(text, task, configured, decision, memory):
    from .loopy_voice import parse_focus_reply

    description = " ".join(text.split()).strip(" .!?。！？")
    if not description or not any(char.isalnum() for char in description):
        return "", None, None
    label = parse_focus_reply(description, allow_relative_answers=False)
    if label:
        return description, label, "user"
    if _normalized(description) in {
        "yes", "yeah", "no", "yep", "nope", "i don't know", "not sure", "我不知道", "不知道", "不确定",
        "是", "是的", "对", "不是", "不对", "没有", "没干什么", "nothing",
        "嗯", "呃", "那个", "就是", "我在", "我正在", "我在看", "这个", "嗯嗯", "啊",
        "uh", "um", "i", "i am", "i'm", "i was", "well",
    }:
        return "", None, None
    known = memory.match_activity(decision["task_id"], description)
    if known in (WORK, UNRELATED):
        return description, known, "inferred"
    action = re.sub(r"^(?:i'm\s+|i am\s+|我正在|我现在在|我在|正在|在)", "", _normalized(description))
    action = re.sub(r"^developing\s+", "develop ", action)
    action = re.sub(r"^building\s+", "build ", action)
    profile = profile_for_task(configured, task)
    described = profile_for_task(configured, action)
    goal = re.sub(r"^(?:我要|我打算|准备|打算)", "", _normalized(task).strip(" .!?。！？"))
    if (action and action == goal) or (described is configured and profile is configured):
        return description, WORK, "inferred"
    return description, None, None


@dataclass
class ActivityCheck:
    context: str
    decision: dict
    session: str
    expires_at: float
    stage: str = "activity"
    phase: str = "ready"
    expected_speech: str = ""
    finished_ms: int | None = None
    sequence: int | None = None
    retries: int = 0
    label: str | None = None
    label_source: str | None = None
    board_evidence: str = "pending"
    evidence_until: float = 0.
    desktop_token: str | None = None
    invalidated: bool = False
    relation_anchor: tuple | None = None
    detached: bool = False
    continuation_until: float | None = None
    language: str = "en-US"

    def matches(self, state, now):
        if (self.invalidated or state.get("run_mode") != "focus" or state.get("awaiting_task")
                or state.get("presence") != "present" or state.get("alarm_active") or now >= self.expires_at):
            return False
        if self.stage == "relation" and self.relation_anchor is not None:
            # The user already described a specific saved activity. Subsequent
            # navigation cannot change which decision the yes/no answer labels.
            return self.relation_anchor == (state.get("stream_id"), state.get("task_revision"))
        fresh = now < self.evidence_until if self.board_evidence == "unknown" else state.get("evidence_fresh")
        return bool(fresh and state.get("evidence") == self.board_evidence and state.get("context") == self.context)

    def continue_listening(self, now):
        """Retire the completed clip, not the question. Never extend its hard deadline."""
        self.phase, self.sequence, self.desktop_token = "listening", None, None
        self.continuation_until = min(self.expires_at, now + 10.)

    def owns_answer(self, sequence, desktop_token):
        if desktop_token is not None:
            return self.phase in ("listening", "answered") and desktop_token == self.desktop_token
        return sequence is not None and self.phase == "answered" and self.sequence == sequence

    def update_evidence(self, context, ambiguous, row, work, fresh_until):
        if self.invalidated or self.detached:
            return
        if context == self.context and ambiguous:
            self.evidence_until = fresh_until
        elif (row["activity"] in ("unobserved", "present_after_inactivity") and
              row["relation"] == UNKNOWN and work.same_surface(self.context, row)):
            # Allow the user to stop typing while answering the question.
            self.evidence_until = fresh_until
        elif self.stage == "relation" and self.relation_anchor is not None:
            self.detached = True
        else:
            self.invalidated = True
            if self.phase == "ready":
                self.phase = "closed"

    def queue(self, expected_speech, now):
        self.expected_speech, self.expires_at = expected_speech, now + 45.
        self.continuation_until = None
        self.desktop_token = None
        self.phase, self.finished_ms, self.sequence = "queued", None, None

    def observe(self, kind, event):
        if kind == "recording_cancelled" and self.desktop_token and self.phase in ("listening", "answered"):
            # The two microphones are independent. A discarded board clip must
            # not invalidate the corresponding PC speech window.
            self.phase, self.sequence = "listening", None
        elif (kind in ("physical_touch", "wake_event", "recording_cancelled", "timer_fired") or
                (kind == "robot_speech_started" and self.phase in ("listening", "answered"))):
            self.phase = "closed"
        elif self.phase == "queued" and kind == "robot_speech_started" and event.get("text", "") == self.expected_speech:
            self.phase = "speaking"
        elif self.phase == "speaking" and kind == "robot_speech_finished":
            self.phase, self.finished_ms = "listening", event["at_ms"]
        elif self.phase in ("queued", "speaking") and kind in (
                "robot_speech_cancelled", "stale_speech_cancelled", "speech_start_timeout", "audio_error"):
            self.phase = "closed"
        elif self.phase == "listening" and kind == "voice_started":
            text = event.get("text", "")
            in_window = (self.finished_ms is not None and (event["at_ms"] - self.finished_ms) % (2 ** 32) <= 10000)
            if (in_window or (self.continuation_until is not None and time.monotonic() < self.continuation_until)) and text.isascii() and text.isdigit():
                self.phase, self.sequence = "answered", int(text)
            elif not self.desktop_token:
                self.phase = "closed"


class InteractionEvidence:
    """Require recent evidence for presence, questions, and audible interruptions."""

    def __init__(self, *, focus_demo=False, pages=None):
        self.focus_demo = focus_demo
        self.pages = pages
        self.recent = {}
        self.camera = deque(maxlen=2)
        self.last_occupied = None
        self.phone_report_at = None
        self.paired_foreground = False
        self.workstation = WorkstationPresence()
        self.previous = None
        self.streak = 0
        self.episode_context = None
        self.episode_at = None
        self.last_unrelated = None
        self.warning_level = 0
        self.current_confirmation = None
        self.last_question = None
        self.asked_contexts = set()
        self.uncertain_since = None
        self.last_ambiguous = None
        self.early_squint = None

    def sustained_question(self, context, now):
        """Require continuous uncertainty before interrupting; leave manual checks available."""
        return (self.uncertain_since is not None and self.uncertain_since[0] == context and
                (now - self.uncertain_since[1]).total_seconds() >= 10.)

    def question_due(self, context, now):
        if context == "inactive_present" or context.startswith("activity_") or context in self.asked_contexts:
            return False
        return self.last_question is None or now - self.last_question[1] >= 180.

    def mark_question(self, context, now):
        self.last_question = (context, now)
        self.asked_contexts.add(context)

    def confirm_current_activity(self, question, now):
        if (self.focus_demo and not question.detached and not question.invalidated and
                question.label_source == "user" and question.label == UNRELATED and
                not question.context.startswith("activity_") and question.context != "inactive_present"):
            self.current_confirmation = (question.context, now + timedelta(seconds=18))

    def ingest(self, observations, now, *, include_camera=False):
        lower = now - timedelta(seconds=20)
        admitted = []
        for item in observations:
            if not lower <= item.observed_at <= now or item.available_at > now or item.evidence_id in self.recent:
                continue
            self.recent[item.evidence_id] = item
            admitted.append(item)
        self.recent = {key: item for key, item in self.recent.items() if item.observed_at >= lower}
        for item in admitted:
            if item.source != "phone" or (self.phone_report_at and item.observed_at < self.phone_report_at):
                continue
            # The same unlocked app may not send another report for minutes.
            # Hold only its pairing flag, not its name or any elapsed use.
            self.paired_foreground = (item.observed_at != self.phone_report_at
                                      and item.values.get("status") == "active"
                                      and item.values.get("unlocked_at_report") is True)
            self.phone_report_at = item.observed_at
        latest = sorted((r for r in self.recent.values() if r.source == "camera"),
                        key=lambda r: (r.observed_at, r.available_at, r.evidence_id))
        self.camera = deque(latest[-2:], maxlen=2)
        pc = [item for item in self.recent.values() if item.source == "pc" and item.values.get("status") == "ok"]
        for item in sorted((item for item in admitted if item.source == "camera"), key=lambda r: r.observed_at):
            pc_at_capture = max((sample for sample in pc if sample.observed_at <= item.observed_at),
                                key=lambda sample: sample.observed_at, default=None)
            idle = pc_at_capture.values.get("idle_seconds") if pc_at_capture else None
            active = (type(idle) in (float, int) and 0 <= idle <= 4 and
                      (item.observed_at - pc_at_capture.observed_at).total_seconds() <= 4)
            self.workstation.observe(item.evidence_id, item.observed_at, item.values.get("person_boxes"),
                                     work_active=active, camera_status=item.values.get("status"),
                                     camera_moved=item.values.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED")
        return {item.evidence_id for item in admitted if (item.source in ("browser", "pc", "phone")
                or include_camera and item.source == "camera")
                and (now - item.observed_at).total_seconds() <= 2.}

    def focus_change(self, row, fresh_ids, presence, active_context, *, reviewed=False):
        """Send just the edges of a live episode. Complete windows still own all scoring."""
        if not self.focus_demo or row is None:
            return None
        context = self.context(row)
        if presence == "present" and row["relation"] == UNRELATED:
            if active_context == context:
                return None
            if (row["confidence"] == "high" and not context.startswith("activity_") and
                    (reviewed or any(item["evidence_id"] in fresh_ids for item in row["evidence"]))):
                self.early_squint = (context, row["window_start_utc"])
                return "unrelated", context
        if not active_context:
            return None
        if (presence == "present" and row["relation"] == UNKNOWN and
                self.current_confirmation and self.current_confirmation[0] == active_context == context):
            return None
        self.early_squint = None
        return ("related" if row["relation"] == WORK else "unknown"), context

    def presence(self, now):
        seat = self.workstation.status(now)
        if self.workstation.calibrated:
            return {"workstation_empty": "absent", "at_workstation": "present"}.get(seat, "unknown")
        valid = [item for item in self.camera if 0 <= (now - item.observed_at).total_seconds() <= 4
                 and item.values.get("status") == "ok"]
        if len(valid) == 2 and all(item.values.get("present") is True for item in valid):
            return "present"
        if len(valid) == 2 and all(item.values.get("present") is False for item in valid):
            return "absent"
        return "unknown"

    def focus_presence(self, now, config):
        visual = self.presence(now)
        if visual == "present" and self.camera:
            self.last_occupied = self.camera[-1].observed_at
        elif (visual == "unknown" and self.focus_demo and config.adaptive_devices and self.paired_foreground
              and self.last_occupied and timedelta(0) <= now - self.last_occupied <= timedelta(seconds=1.5)
              and any(item.values.get("present") is False for item in self.camera)):
            # The two-frame display gate must not clear a paired phone episode
            # on an isolated missed silhouette. Never prolong actual absence.
            history = sorted((r for r in self.recent.values() if r.source == "camera"
                              and r.observed_at >= self.last_occupied), key=lambda r: r.observed_at)
            if any(_phone_occlusion(history, f, now) for f in self.camera):
                # Inferred continuity may retain the display timer, but it
                # must never serve as a fresh camera clearance for motion.
                return "present", "phone_occlusion"
        if visual != "unknown" or not config.allow_device_activity_without_camera:
            return visual, "camera"
        if any(_fresh("camera", item, now, config)["status"] == "fresh" for item in self.camera):
            return "unknown", "camera"
        # Require a current, unambiguous desktop sample even for a phone handoff.
        def latest(source):
            rows = [r for r in self.recent.values() if r.source == source and r.observed_at <= now]
            item = max(rows, key=lambda r: r.observed_at, default=None)
            if item is None or _fresh(source, item, now, config)["status"] != "fresh":
                return None
            if any(r.observed_at == item.observed_at and r.values != item.values for r in rows):
                return None
            return item

        pc = latest("pc")
        if not pc or pc.values.get("status") != "ok":
            return "unknown", "missing"
        idle = pc.values.get("idle_seconds")
        if type(idle) not in (int, float) or not math.isfinite(idle) or idle < 0:
            return "unknown", "missing"
        if idle + (now - pc.observed_at).total_seconds() <= config.recent_input_seconds:
            return "present", "recent_pc_input"
        phone = latest("phone")
        if (config.hold_phone_while_corroborated and phone and phone.values.get("status") == "active" and phone.values.get("app")
                and phone.values.get("event") in ("opened", "foreground_observed")
                and pc.observed_at >= phone.observed_at and idle > (pc.observed_at - phone.observed_at).total_seconds()):
            return "present", "phone_switch_and_idle_pc"
        return "unknown", "missing"

    def recent_work(self, profile, now):
        pc = max((item for item in self.recent.values() if item.source == 'pc'),
                 key=lambda item: item.observed_at, default=None)
        if pc is None or not 0 <= (now - pc.observed_at).total_seconds() < 5:
            return False
        idle = pc.values.get('idle_seconds')
        if type(idle) not in (int, float) or not 0 <= idle < 10:
            return False
        if profile.match('pc', pc.values.get('process'), pc.values.get('title')) == WORK:
            return True
        latest = max((item for item in self.recent.values() if item.source == 'browser'),
                     key=lambda item: item.observed_at, default=None)
        return bool(latest and 0 <= (now - latest.observed_at).total_seconds() < 10 and
                    _normalized(latest.values.get('process')) == _normalized(pc.values.get('process')) and
                    profile.match('browser', latest.values.get('domain'), latest.values.get('title')) == WORK)

    def context(self, row, *, precise=False):
        items = [self.recent.get(item["evidence_id"]) for item in row["evidence"]]
        keys = {"browser": "domain", "phone": "app", "pc": "process"}
        if row["activity"] == "mixed_device_activity":
            # An answer about one device must never label the other, or a different pair.
            phone = self.context(dict(row, activity="phone_activity"))
            computer = self.context(dict(row, activity="computer_interaction", evidence=[
                {"evidence_id": item.evidence_id} for item in items if item and item.source in ("pc", "browser")]))
            if phone.startswith("phone_") and computer.startswith(("pc_", "browser_")):
                return "mixed_" + _fingerprint([computer, phone])[:24]
            return "activity_mixed_device_activity"
        if row["activity"] in ("phone_activity", "possible_phone_use"):
            if row.get("phone_context"):
                return row["phone_context"]
            keys = {"phone": "app"}
        if row["activity"] == "present_after_inactivity":
            return "inactive_present"
        for source, key in keys.items():
            matching = next((item for item in items if item and item.source == source), None)
            if not matching or not _normalized(matching.values.get(key)):
                continue
            if source == "pc" and matching.values.get("surface") == "browser_window":
                continue
            title = _normalized(matching.values.get("title"))
            if precise and source == "browser" and self.pages is not None:
                # Feedback on a single document must not license a different
                # document with the same title. Keep the board timer coarser.
                identity = self.pages.snapshot(matching).identity()
                if identity:
                    title = [title, identity]
            if self.focus_demo and not precise and row["relation"] == UNRELATED:
                # Changing a title within an already unrelated surface does not end the episode.
                title = ""
            name = _phone_name(matching.values.get(key)) if source == "phone" else _normalized(matching.values.get(key))
            if (source == "browser" and self.focus_demo and row["relation"] == UNRELATED and
                    any(name == root or name.endswith("." + root) for root in _IYIFAN_DOMAINS)):
                # Landing page and streaming host represent one uninterrupted session.
                name = "iyf.tv"
            return source + "_" + _fingerprint([name, title])[:24]
        return "activity_" + row["activity"]

    def same_surface(self, context, row):
        """A pause to answer may change activity while the same foreground stays open."""
        source = context.partition("_")[0]
        if source not in ("pc", "browser", "phone"):
            return False
        health = row.get("source_health", {}).get(source, {})
        item = self.recent.get(health.get("evidence_id"))
        if health.get("status") != "fresh" or item is None or item.source != source:
            return False
        if source == "phone" and item.values.get("status") != "active":
            return False
        if source == "browser":
            pc_health = row["source_health"].get("pc", {})
            pc = self.recent.get(pc_health.get("evidence_id"))
            if (pc_health.get("status") != "fresh" or not pc or pc.values.get("surface") != "browser_window"
                    or _normalized(pc.values.get("process")) != _normalized(item.values.get("process"))):
                return False
        return self.context({"activity": "foreground", "relation": UNKNOWN,
                             "evidence": [{"evidence_id": item.evidence_id}]}) == context

    def classify(self, row, *, now, memory, task, firmware_warns, presence=None):
        """Return firmware evidence and, if needed, a sound-only phrase ID."""
        early, self.early_squint = self.early_squint, None
        age = (now - _time(row["window_end_utc"])).total_seconds()
        if not 0 <= age < 10:
            self.current_confirmation = None
            self.uncertain_since = self.last_ambiguous = None
            return "unknown", "stale", None
        kind = row["activity"]
        context = self.context(row)
        signature = (kind, context, row["relation"])
        self.streak = self.streak + 1 if signature == self.previous else 1
        self.previous = signature
        relation = row["relation"]
        present = (self.presence(now) if presence is None else presence) == "present"
        named = not context.startswith("activity_") and context != "inactive_present"
        # An old "unrelated" answer describes one activity. It may not veto a
        # fresh positive project match every time the editor returns to the foreground.
        remembered = (memory.match(task, context) if named and present and relation == UNKNOWN
                      else UNKNOWN)
        if (present and named and relation == UNKNOWN and remembered != WORK and
                kind in ("computer_interaction", "possible_phone_use", "phone_activity", "mixed_device_activity")):
            if (self.uncertain_since is None or context != self.uncertain_since[0] or
                    not 0 <= (now - self.last_ambiguous).total_seconds() <= (3.5 if self.focus_demo else 7.5)):
                self.uncertain_since = (context, now)
            self.last_ambiguous = now
        else:
            self.uncertain_since = self.last_ambiguous = None
        if self.current_confirmation is not None:
            confirmed_context, expires = self.current_confirmation
            if now >= expires or not present or relation not in (UNKNOWN, UNRELATED):
                self.current_confirmation = None
            elif context != confirmed_context:
                # Speaking often pauses keyboard input. Keep the short-lived answer
                # only for a fresh matching foreground; don't vote while inactive.
                if not (kind in ("unobserved", "present_after_inactivity") and
                        self.same_surface(confirmed_context, row)):
                    self.current_confirmation = None
            elif relation == UNKNOWN:
                return "unrelated", context, None
        if relation != UNRELATED:
            self.episode_context = self.episode_at = None
        if relation == WORK:
            return "related", context, None
        if relation == UNRELATED and present:
            if self.focus_demo:
                # Earlier work in the opening window can veto a full-window vote.
                # Do not reset a live timer started later in that same window.
                opening = (early == (context, row.get("window_start_utc")) and row.get("confidence") == "high")
                value = "unrelated" if opening or row.get("unrelated_streak_windows", 0) > 0 else "pending"
                return value, context, None
            # Only the existing sustained-distraction gate may start an episode.
            if self.episode_context != context:
                self.episode_context = self.episode_at = None
                if row["alert"]:
                    if not self.last_unrelated or now - self.last_unrelated >= timedelta(hours=1):
                        self.warning_level = 0
                    self.episode_context, self.episode_at = context, now
                    self.last_unrelated = now
                    if firmware_warns:
                        return "unrelated", context, None
                    self.warning_level = 1 if self.warning_level < 2 else 2
                    return "pending", context, 8 if self.warning_level == 1 else 11
            if self.episode_context:
                self.last_unrelated = now
                if firmware_warns:
                    return "unrelated", context, None
                if self.warning_level == 1 and now - self.episode_at >= timedelta(minutes=10):
                    self.warning_level = 2
                    return "pending", context, 11
            return "pending", context, None
        if (relation == UNKNOWN and present and
                kind in {"computer_interaction", "possible_phone_use", "phone_activity", "mixed_device_activity", "present_after_inactivity"}):
            if remembered == WORK:
                return "related", context, None
            if remembered == UNRELATED:
                # A past reply cannot establish today's distraction.
                return "unverified", context, None
            if kind == "present_after_inactivity" or self.streak >= 3:
                return "uncertain", context, None
            return "pending", context, None
        return "unknown", context, None
