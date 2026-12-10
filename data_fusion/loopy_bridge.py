"""Join live FocusBuddy evidence to the firmware's task revision and event stream."""

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
import json
import random
import re
import sqlite3

from .focus_decision import TaskProfile, UNKNOWN, UNRELATED, WORK
from .focus_workstation_presence import WorkstationPresence
from .sensing_alignment import _time


def _fingerprint(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def _normalized(value):
    return " ".join(str(value or "").casefold().split())


def profile_for_task(configured, task):
    normalized = _normalized(task).strip('。.!！?？')
    if _normalized(configured.goal).strip('。.!！?？') == normalized:
        return configured
    if configured.task_id == 'study_robot_development' and _is_study_robot_task(normalized):
        return configured
    return TaskProfile.from_dict({"task_id": "loopy_" + _fingerprint(_normalized(task))[:20], "goal": task})


def _is_study_robot_task(task):
    # A complete spoken alias can select the configured project. Mentioning it
    # in a longer, potentially unrelated task does not inherit these rules.
    chinese = task.replace(' ', '')
    if chinese == '开发机器人' or re.fullmatch(
        r'(?:我的任务是|我想|我要|我在|我正在|正在)?'
        r'(?:测试(?:(?:focusbuddy|loopy)的?)?专注模式|'
        r'(?:开发|制作|设计|调试|测试|搭建|做)(?:一台|一个|一款|个|这个)?'
        r'(?:(?:监督我?学习(?:的)?|(?:辅助我?学习(?:的)?)|学习监督|专注陪伴|学习|专注)机器人|'
        r'(?:focusbuddy|loopy)(?:的?(?:原型|机器人|项目))?))', chinese,
    ):
        return True
    return re.fullmatch(
        r'(?:(?:my task is to|i am|i[’\']m|i want to) )?'
        r'(?:(?:test|testing) (?:loopy[’\']s |focusbuddy[’\']s )?focus mode|'
        r'(?:build(?:ing)?|develop(?:ing)?|design(?:ing)?|test(?:ing)?|work(?:ing)? on) '
        r'(?:(?:a|the|my) )?(?:study robot|focus robot|(?:focusbuddy|loopy)(?: prototype| robot| project)?))', task,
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
    }:
        return "", None, None
    known = memory.match_activity(decision["task_id"], description)
    if known in (WORK, UNRELATED):
        return description, known, "inferred"
    action = re.sub(r"^(?:i'm\s+|i am\s+|我正在|我现在在|我在|正在)", "", _normalized(description))
    action = re.sub(r"^developing\s+", "develop ", action)
    action = re.sub(r"^building\s+", "build ", action)
    profile = profile_for_task(configured, task)
    described = profile_for_task(configured, action)
    if action == _normalized(task).strip(" .!?。！？") or (described is configured and profile is configured):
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

    def matches(self, state, now):
        fresh = now < self.evidence_until if self.board_evidence == "unknown" else state.get("evidence_fresh")
        return (fresh and state.get("run_mode") == "focus" and state.get("evidence") == self.board_evidence and
                state.get("context") == self.context and state.get("presence") == "present" and
                not state.get("alarm_active") and now < self.expires_at)

    def queue(self, expected_speech, now):
        self.expected_speech, self.expires_at = expected_speech, now + 45.
        self.phase, self.finished_ms, self.sequence = "queued", None, None

    def observe(self, kind, event):
        if (kind in ("physical_touch", "wake_event", "recording_cancelled", "timer_fired") or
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
            if (event["at_ms"] - self.finished_ms) % (2 ** 32) <= 10000 and text.isascii() and text.isdigit():
                self.phase, self.sequence = "answered", int(text)
            else:
                self.phase = "closed"


class InteractionEvidence:
    """Require recent evidence for presence, questions, and audible interruptions."""

    def __init__(self, *, focus_demo=False):
        self.focus_demo = focus_demo
        self.recent = {}
        self.camera = deque(maxlen=2)
        self.workstation = WorkstationPresence()
        self.previous = None
        self.streak = 0
        self.episode_context = None
        self.episode_at = None
        self.last_unrelated = None
        self.warning_level = 0
        self.current_confirmation = None
        self.last_question = None

    def question_due(self, context, now):
        if self.last_question is None:
            return True
        previous_context, asked_at = self.last_question
        return now - asked_at >= (180. if context == previous_context else 60.)

    def confirm_current_activity(self, question, now):
        if (self.focus_demo and question.label_source == "user" and question.label == UNRELATED and
                not question.context.startswith("activity_") and question.context != "inactive_present"):
            self.current_confirmation = (question.context, now + timedelta(seconds=18))

    def ingest(self, observations, now):
        lower = now - timedelta(seconds=20)
        admitted = []
        for item in observations:
            if item.observed_at < lower or item.evidence_id in self.recent:
                continue
            self.recent[item.evidence_id] = item
            admitted.append(item)
        self.recent = {key: item for key, item in self.recent.items() if item.observed_at >= lower}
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

    def context(self, row):
        items = [self.recent.get(item["evidence_id"]) for item in row["evidence"]]
        keys = {"browser": "domain", "phone": "app", "pc": "process"}
        if row["activity"] == "present_after_inactivity":
            return "inactive_present"
        for source, key in keys.items():
            matching = next((item for item in items if item and item.source == source), None)
            if not matching or not _normalized(matching.values.get(key)):
                continue
            if source == "pc" and matching.values.get("surface") == "browser_window":
                continue
            title = _normalized(matching.values.get("title"))
            if self.focus_demo and row["relation"] == UNRELATED:
                # Changing a title within an already unrelated surface does not end the episode.
                title = ""
            return source + "_" + _fingerprint([_normalized(matching.values.get(key)), title])[:24]
        return "activity_" + row["activity"]

    def classify(self, row, *, now, memory, task, firmware_warns):
        """Return firmware evidence and, if needed, a sound-only phrase ID."""
        age = (now - _time(row["window_end_utc"])).total_seconds()
        if not 0 <= age < 10:
            self.current_confirmation = None
            return "unknown", "stale", None
        kind = row["activity"]
        context = self.context(row)
        signature = (kind, context, row["relation"])
        self.streak = self.streak + 1 if signature == self.previous else 1
        self.previous = signature
        relation = row["relation"]
        present = self.presence(now) == "present"
        if self.current_confirmation is not None:
            confirmed_context, expires = self.current_confirmation
            if (context != confirmed_context or now >= expires or not present or relation not in (UNKNOWN, UNRELATED)):
                self.current_confirmation = None
            elif relation == UNKNOWN:
                return "unrelated", context, None
        if relation != UNRELATED:
            self.episode_context = self.episode_at = None
        if relation == WORK:
            return "related", context, None
        if relation == UNRELATED and present:
            if self.focus_demo:
                value = "unrelated" if row.get("unrelated_streak_windows", 0) > 0 else "pending"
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
                kind in {"computer_interaction", "possible_phone_use", "mixed_device_activity", "present_after_inactivity"}):
            remembered = memory.match(task, context) if not context.startswith("activity_") and context != "inactive_present" else UNKNOWN
            if remembered == WORK:
                return "related", context, None
            if remembered == UNRELATED:
                # A past reply cannot establish today's distraction.
                return "unverified", context, None
            if kind == "present_after_inactivity" or self.streak >= 3:
                return "uncertain", context, None
            return "pending", context, None
        return "unknown", context, None
