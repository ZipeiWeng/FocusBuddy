"""Interpret direct replies to distraction warnings and remember repeated corrections locally."""

from hashlib import sha256
import math
import re
import sqlite3

from .focus_decision import _normal
from .loopy_voice import split_wake_word


# A warning is different from the question "Is this part of your work?".
# Only the speaker's explicit description determines the label here.
_ZH_TRADITIONAL = str.maketrans("還沒剛確實專學習開魚這與係項務當現關屬誤認", "还没刚确实专学习开鱼这与系项务当现关属误认")
_ZH_SELF = r"我?(?:刚才|刚刚|现在|一直|其实|确实|真的|还|刚){0,3}"
_ZH_TASK = r"(?:我的?)?(?:当前的?|现在的?|本次的?|这次的?|这个)?(?:工作|任务|项目)"
_ZH_DISTRACTED = r"(?:分心|走神|开小差|摸鱼)"
_ZH_WORKING = rf"(?:认真|专心|专注)?(?:工作|学习|干活|做{_ZH_TASK})"
_ZH_RELATION = rf"(?:这(?:个|件事)?也?)?(?:跟|和|与){_ZH_TASK}(?:是|很|完全)?"
_EN_SELF = r"i (?:am|was) (?:(?:still|really|actually|just) )?"
_EN_TASK = r"(?:(?:this|the|my|our) )?(?:current )?(?:work|task|project)"
_EN_DISTRACTED = r"(?:distracted|off[- ]task|slacking off)"
_EN_WORKING = rf"(?:(?:working|focused|focusing)(?: on {_EN_TASK})?|doing {_EN_TASK}|studying|on[- ]task)"
_EN_RELATION = rf"(?:(?:part of|related to|for) {_EN_TASK}|work[- ]related|my (?:work|task))"

_RELATED = re.compile(
    rf"{_ZH_SELF}(?:并?没(?:有)?|并?不是|并非)(?:正在|在)?{_ZH_DISTRACTED}了?"
    rf"|{_ZH_SELF}(?:正在|是在|在)(?:{_ZH_WORKING}|专心|专注)|我(?:很|还很)(?:专心|专注)"
    rf"|{_ZH_RELATION}(?:有关(?:系)?|相关)的?"
    rf"|这(?:个)?(?:是|属于){_ZH_TASK}(?:的一部分)?"
    r"|(?:你)?误判了|误报"
    rf"|(?:{_EN_SELF})?not {_EN_DISTRACTED}|i (?:did not|didn't) get distracted"
    rf"|{_EN_SELF}{_EN_WORKING}"
    rf"|(?:this|that|it) (?:is|was) {_EN_RELATION}"
    r"|(?:(?:this|that|it) (?:is|was) a )?false alarm")
_UNRELATED = re.compile(
    rf"{_ZH_SELF}(?:(?:正在|在){_ZH_DISTRACTED}了?|{_ZH_DISTRACTED}了)"
    rf"|{_ZH_SELF}(?:没(?:有)?|不(?:是)?)(?:正在|在){_ZH_WORKING}"
    rf"|{_ZH_RELATION}(?:无关|不相关|没(?:有)?(?:什么|啥)?关系)的?"
    rf"|这(?:个)?(?:不是|不属于){_ZH_TASK}(?:的一部分)?"
    rf"|{_EN_SELF}(?:{_EN_DISTRACTED}|not {_EN_WORKING})|i (?:just )?got distracted"
    rf"|(?:this|that|it) (?:is|was) (?:not {_EN_RELATION}|unrelated to {_EN_TASK})"
    rf"|(?:this|that|it) has nothing to do with {_EN_TASK}")


def parse_focus_feedback(text):
    """Return related/unrelated only for a clear, consistent warning response."""
    if not isinstance(text, str) or not text or len(text) > 512:
        return None
    _, spoken = split_wake_word(text)
    spoken = spoken.casefold().translate(_ZH_TRADITIONAL)
    spoken = re.sub(r"(?<=[\u3400-\u9fff])\s+(?=[\u3400-\u9fff])", "", spoken)
    # SenseVoice can decode the spoken denial as "我没有再分新".
    # Restrict homophone repair to an explicit first-person denial during a warning.
    spoken = re.sub(r"^(我(?:刚才|现在|真的)?(?:并)?没(?:有)?)(?:再|在|正在)?分[心新欣芯馨辛]"
                    r"(?=[了啊呀啦呢哦，,。.!！ ]|$)", r"\1在分心", spoken)
    spoken = spoken.replace("，", ",").replace("！", "!")
    spoken = re.sub(r"\s*['’]\s*", "'", spoken)
    spoken = re.sub(r"\bi'm\b", "i am", spoken)
    spoken = re.sub(r"\b(it|that)'s\b", r"\1 is", spoken)
    spoken = re.sub(r"\b(is|was)n't\b", r"\1 not", spoken)
    spoken = re.sub(r"^(?:yes|yeah|no|nope)\b[ ,.!]+|^(?:嗯+|是的|对啊?|不是的?|不对)[,。! ]+", "", spoken)
    label = None
    for clause in re.split(r"[,。.!;]+", spoken.strip(" ,。.!;")):
        clause = clause.strip().rstrip("啊呀啦呢哦")
        if _RELATED.fullmatch(clause):
            value = "related"
        elif _UNRELATED.fullmatch(clause):
            value = "unrelated"
        else:
            return None
        if label and label != value:
            return None
        label = value
    return label


def _digest(value):
    return sha256(value.encode("utf-8")).digest()


def _warning_key(task, context, now):
    if type(now) not in (int, float) or not math.isfinite(now) or now < 0:
        return None
    task = _normal(task)
    context = context.strip() if isinstance(context, str) else ""
    if (not task or task == "unknown" or context.casefold() in ("", "unknown", "stale", "inactive_present")
            or context.casefold().startswith("activity_")):
        return None
    return _digest(task), _digest(context)


class WarningLearning:
    """Local, task-specific warning votes. Times are UTC epoch seconds."""

    WINDOW = 24 * 60 * 60

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS warning_feedback ("
                        "episode BLOB PRIMARY KEY, task BLOB NOT NULL, context BLOB NOT NULL, "
                        "vote INTEGER NOT NULL CHECK(vote IN (-1, 1)), recorded REAL NOT NULL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS warning_by_context "
                        "ON warning_feedback(task, context, recorded)")

    def record(self, task, context, label, now, episode):
        """Accept at most one explicit vote per warning, even across restarts."""
        key = _warning_key(task, context, now)
        if (not key or label not in ("related", "unrelated")
                or not isinstance(episode, str) or not episode.strip()):
            return False
        with self.db:
            row = self.db.execute("INSERT OR IGNORE INTO warning_feedback VALUES (?, ?, ?, ?, ?)",
                                  (_digest(episode.strip()), *key, 1 if label == "related" else -1, now))
            self.db.execute("DELETE FROM warning_feedback WHERE recorded <= ?", (now - self.WINDOW,))
        return row.rowcount == 1

    def suppresses(self, task, context, now):
        """Two fresh consecutive corrections are required. A confirmed warning resets the score."""
        key = _warning_key(task, context, now)
        if not key:
            return False
        # The last two votes bound the score to [-2, 2]. No older history
        # can outweigh a contradiction or extend the first vote's lifetime.
        rows = self.db.execute("SELECT vote, recorded FROM warning_feedback WHERE task = ? AND context = ? "
                               "ORDER BY recorded DESC, rowid DESC LIMIT 2", key).fetchall()
        return sum(vote for vote, at in rows if 0 <= now - at < self.WINDOW) == 2

    def close(self):
        self.db.close()
