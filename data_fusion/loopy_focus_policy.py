"""Local, non-blocking content review and feedback on actual spoken warnings."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import time
from uuid import uuid4

from .focus_decision import WORK, UNRELATED, UNKNOWN
from .focus_topic_review import foreground, topic_key


class LocalReview:
    """One outstanding local judgement. A late answer only matches its original input."""

    def __init__(self, review, clock=time.monotonic):
        self.review, self.clock = review, clock
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="page-topic")
        self.pending = None
        self.cache = {}
        self.paused = False
        self.cloud = None

    def topic(self, goal, topic):
        # Different domains, applications, documents and permitted excerpts must
        # not inherit a previous decision just because their titles are identical.
        key = topic_key(goal, topic)
        if self.cloud:
            cached = self.cloud.cached(key)
            if cached in (WORK, UNRELATED):
                return cached
        label = topic.name + (' — ' + topic.title if topic.title else '')
        answer = self(goal, topic.source, label, topic.page.text, key=key)
        if not self.cloud:
            return answer
        # A guess based solely on a service's name, or an ungrounded claim
        # that a topic is work, is weak. Only review within the opted-in scope.
        weak = (topic.source in ('browser', 'pc') and
                (topic.purpose_only or answer == WORK))
        if cached is not None:
            return UNKNOWN if weak else answer
        if answer != UNKNOWN and not (weak and self.cloud.can_check(goal, topic)):
            return answer
        # A queued/paused local classification is not an abstention.
        if callable(self.review) and self.cache.get(key, (0,))[0] <= self.clock():
            return UNKNOWN
        self.cloud.candidate = key
        return UNKNOWN

    def poll(self):
        """Release a local result without waiting for the next input event."""
        if self.pending and self.pending[1].done():
            old, job, previous_source = self.pending
            self.pending = None
            try:
                result = job.result()
            except (RuntimeError, OSError, ValueError, TypeError):
                result = UNKNOWN
            result = result if result in (WORK, UNRELATED) else UNKNOWN
            # Reuse an app-purpose decision only for the same task and app.
            ttl = 25 if result == UNKNOWN else (3600 if previous_source == "phone" else 90)
            self.cache[old] = (self.clock() + ttl, result)
            if len(self.cache) > 96:
                del self.cache[next(iter(self.cache))]
            return old

    def ready_for(self, keys, goal, row, work, pages):
        if not any(keys):
            return False
        topic = foreground(row, work, pages, relation=UNRELATED)
        return topic is not None and topic_key(goal, topic) in keys

    def __call__(self, goal, source, title, body, *, key=None):
        if not callable(self.review) or not title:
            return UNKNOWN
        if key is None:
            key = sha256(json.dumps([goal, source, title, body], ensure_ascii=False).encode()).digest()
        self.poll()
        now = self.clock()
        expires, result = self.cache.get(key, (0, UNKNOWN))
        if now < expires:
            return result
        if not self.pending and not self.paused:
            self.pending = key, self.pool.submit(self.review, goal, source, title, body), source
        return UNKNOWN

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        if self.cloud:
            self.cloud.close()
        self.cache.clear()


# Exact phrase IDs are reported as phraseText() by the firmware, in either language.
_WARNINGS = {"喂，你在干嘛呀", "好好工作啦", "不可以分心哦", "快去工作", "分心是不可以的",
             "喂，回到任务啦", "Go to work!"}


@dataclass(frozen=True)
class Alert:
    task: str
    context: str       # board episode, may span several titles on one site
    detail: str        # narrower, includes the foreground title for learning
    episode: str
    revision: int


class WarningPolicy:
    def __init__(self, learning):
        self.learning = learning
        self.reset()

    def reset(self):
        self.active = self.speaking = self.dismissed = None
        self.last_reply = None
        self.answering = None
        self.hold_until = self.last_observed = 0.

    def evaluate(self, work, row, state, presence, now):
        """Apply exactly the same veto to immediate and full-window decisions."""
        if row is None:
            return None
        if presence != "present" or row["relation"] != UNRELATED:
            self.active = self.answering = None
            if (presence == "absent" or row["relation"] == WORK or
                    (self.dismissed and self.dismissed[0].startswith("phone_")
                     and row.get("phone_context") != self.dismissed[0])):
                self.dismissed = None
            return row
        task = state["task"]
        detail = work.context(row, precise=True)
        context = work.context(row)
        # On a phone the OS only reports an app name. A correction is useful
        # within this visit but cannot license every subsequent visit to that app.
        if self.dismissed and (detail != self.dismissed[0] or now >= self.dismissed[1]):
            self.dismissed = None
        titled = any(item and item.source in ("browser", "pc") and item.values.get("title")
                     for item in (work.recent.get(e["evidence_id"]) for e in row["evidence"]))
        learned = (detail.startswith(("browser_", "pc_")) and titled and
                   self.learning.suppresses(task, detail, now))
        if self.dismissed or learned:
            self.active = self.answering = None
            return dict(row, relation=WORK if self.dismissed else UNKNOWN,
                        warning_override="user_correction" if self.dismissed else "recent_feedback",
                        raw_relation=UNRELATED, alert=False, unrelated_streak_windows=0)
        if not self.active or self.active.detail != detail:
            self.answering = None
            self.active = Alert(task, context, detail, uuid4().hex, state["task_revision"])
        self.last_observed = now
        return row

    def speech_event(self, event, state):
        """Bind only to a real warning that finished for this task, never a random reply."""
        kind = event["type"]
        if kind == "robot_speech_started":
            self.speaking = None
            active = self.active
            if (active and state.get("run_mode") == "focus" and not state.get("alarm_active")
                    and not any(state.get(k, {}).get("active") for k in ("mic_test", "reaction_test", "noise_calibration"))
                    and active.revision == event.get("task_revision") == state.get("task_revision")
                    and active.context == state.get("context") and event.get("text") in _WARNINGS
                    and state.get("warning_level") and state.get("evidence") == "unrelated"):
                self.speaking = active
        elif kind == "robot_speech_finished":
            alert, self.speaking = self.speaking, None
            if (alert and alert == self.active and alert.revision == state.get("task_revision")
                    and not state.get("alarm_active") and state.get("run_mode") == "focus"):
                self.last_reply = alert.episode
                return alert
        elif kind in ("robot_speech_cancelled", "speech_error", "audio_error", "speech_start_timeout", "stale_speech_cancelled",
                      "physical_touch", "timer_fired", "alarm_stopped", "reminder_due",
                      "reaction_test_started", "mic_test_started"):
            self.speaking = self.answering = None
            self.last_reply = None
        return None

    def _owns_reply(self, alert, state):
        return (alert is not None and alert == self.active and alert.episode == self.last_reply
                and state.get("run_mode") == "focus" and state.get("context") == alert.context
                and state.get("presence") == "present" and not state.get("alarm_active")
                and alert.revision == state.get("task_revision") and state.get("task") == alert.task)

    def start_answer(self, alert, state, now):
        """Pause escalation once per utterance, without inferring a label from voice activity."""
        if (self.answering or not self._owns_reply(alert, state) or state.get("warning_level") != 1
                or state.get("evidence") != "unrelated" or not state.get("evidence_fresh")):
            return False
        self.answering = alert
        self.hold_until = now + 12.
        return True

    def holding(self, alert, state, now):
        # The board forgets its freshness flag on an explicit unknown. Keep the
        # precise PC evidence independently, never transfer a hold to another page.
        if (alert != self.answering or not self._owns_reply(alert, state)
                or now >= self.hold_until or not 0 <= now - self.last_observed < 10):
            self.answering = None
            return False
        return True

    def record(self, alert, state, label, now):
        if (not self._owns_reply(alert, state) or label not in ("related", "unrelated")
                or not ((state.get("evidence") == "unrelated" and state.get("evidence_fresh"))
                        or (state.get("evidence") == "unknown" and self.holding(alert, state, now)))):
            return False
        self.answering = None
        self.last_reply = None
        # Count an episode once, even if the user responds to both warning levels.
        # A later correction can still silence this visit.
        self.learning.record(alert.task, alert.detail, label, now, alert.episode)
        if label == "related":
            self.dismissed = (alert.detail, now + 600)
            self.active = None
            return True
        return False
