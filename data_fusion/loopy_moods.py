"""Local policy for Loopy's conversational expressions in daily mode."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import time
import unicodedata


_EN = {
    "neutral": "neutral|calm|normal",
    "happy": "happy|cheerful|excited",
    "sad": "sad|upset|gloomy",
    "sleepy": "sleepy|drowsy|tired",
    "grumpy": "grumpy|grouchy|pouty",
    "angry": "angry|mad|furious",
}
_ZH = {
    "neutral": "平静|平靜|正常|放松|放鬆",
    "happy": "开心|開心|高兴|高興|快乐|快樂|兴奋|興奮",
    "sad": "难过|難過|伤心|傷心|委屈|沮丧|沮喪",
    "sleepy": "困困|犯困|困|想睡觉|想睡覺|打瞌睡",
    "grumpy": "闹别扭|鬧彆扭|闹脾气|鬧脾氣|不高兴|不高興|气鼓鼓|氣鼓鼓|不爽",
    "angry": "生气|生氣|很生气|很生氣|愤怒|憤怒|很凶",
}
_SPACE = re.compile(r"\s+")
_PUNCTUATION = re.compile(r"[.,!?;:，。！？；：、]+")
_NAME = r"(?:loopy|loopie|loupy|lupi|露比|露皮|路皮|噜皮)"
_ADDRESSED = re.compile(rf"^(?:(?:hey|hi|okay|ok)\s+|(?:嘿|嗨|你好)\s*)?{_NAME}(?=\s|[\u3400-\u9fff]|$)\s*")
_GREETING = re.compile(rf"(?:hello|hi|hey|good morning|good afternoon|good evening|你好|嗨|哈喽|哈囉|早上好|晚上好)(?:\s*{_NAME})?")
_WAVE_EN = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?"
    r"(?:wave your arm|act (?:(?:a little|a bit) )?angry)(?: please)?"
)
_WAVE_ZH = re.compile(
    r"(?:请|請|你可以|你能不能|你能|可以|能不能|能|你)?"
    r"(?:生[气氣](?:一下|一點|一点)|生[个個][气氣]|揮揮手|挥挥手|[挥揮](?:一下)?手)"
    r"(?:吗|嗎|嘛|吧|好嗎|好吗|好不好)?"
)


def _aliases(per_mood):
    return {word: name for name, words in per_mood.items() for word in words.split("|")}


def _command_patterns(aliases, short_phrases, *, chinese):
    names = "|".join(sorted(aliases, key=len, reverse=True))
    mood = rf"(?P<mood>{names})"
    if chinese:
        first = r"(?:请|請|你可以|你能不能|你能|可以|能不能|能)?"
        last = r"(?:吗|嗎|好吗|好嗎|好不好|吧)?"
        bodies = (
            rf"(?:给我看看|給我看看|展示|露出|做出|做|换成|換成|换|換|摆出|擺出)(?:一个|一個|个|個)?{mood}(?:的)?(?:脸|臉|表情|样子|樣子|眼睛|情绪|情緒)",
            rf"(?:假装|假裝|装作|裝作|装成|裝成|表现得|表現得|看起来|看起來){mood}",
            rf"{mood}(?:一点|一點|点|點|一下)",
        )
    else:
        first = r"(?:(?:can|could|would|will) you )?(?:please )?"
        last = r"(?: please)?"
        bodies = (
            rf"(?:look|act|be|pretend to be) (?:a (?:little|bit) )?{mood}",
            rf"(?:give me|show(?: me)?|make|put on) (?:an? |your )?{mood} (?:face|expression|eyes)",
            rf"switch to (?:an? )?{mood} (?:face|expression|mood)",
        )
    shorter = "|".join(map(re.escape, short_phrases))
    return tuple(re.compile(first + body + last) for body in (*bodies, rf"(?P<mood>{shorter})"))


_EN_WORDS = _aliases(_EN)
_ZH_WORDS = _aliases(_ZH)
_EN_SHORT = {"take a nap": "sleepy"}
_ZH_SHORT = {"哭一下": "sad", "打个瞌睡": "sleepy", "打個瞌睡": "sleepy", "打我一下": "angry"}
_COMMANDS = (
    (_EN_WORDS | _EN_SHORT, _command_patterns(_EN_WORDS, _EN_SHORT, chinese=False), "en-US"),
    (_ZH_WORDS | _ZH_SHORT, _command_patterns(_ZH_WORDS, _ZH_SHORT, chinese=True), "zh-CN"),
)

# Anchored first-person statements and clear standalone news keep questions,
# hypothetical scenarios and reported speech from driving an expression.
_SOCIAL_CUES = tuple((mood, re.compile(pattern)) for mood, pattern in (
    ("sad", r"(?:i(?:'m| am| feel) (?:just |a bit |really |so |very )?(?:sad|upset|heartbroken|down)\b|i (?:failed|didn't pass) (?:my|the) (?:exam|test)\b|我(?:今天|现在|現在)?(?:很|有点|有點|好|真的)?(?:难过|難過|伤心|傷心|失落|委屈)|我(?:没考过|沒考過))"),
    ("angry", r"(?:i(?:'m| am| feel) (?:really |so |very )?(?:furious|absolutely livid)\b|that(?:'s| is) outrageous\b|我(?:现在|現在)?(?:气死了|氣死了|特别生气|特別生氣))"),
    ("grumpy", r"(?:i(?:'m| am| feel) (?:really |so |very )?(?:frustrated|annoyed|grumpy)\b|that(?:'s| is) so frustrating\b|我(?:现在|現在)?(?:好烦|好煩|烦死了|煩死了|有点烦|有點煩))"),
    ("sleepy", r"(?:i(?:'m| am| feel) (?:really |so |very )?(?:exhausted|sleepy)\b|我(?:好困|太困了|困死了))"),
    ("happy", r"(?:good news\b|great news\b|i(?:'m| am| feel) (?:really |so |very )?(?:happy|excited|delighted)\b|(?:i|we) (?:just |finally )?passed (?:my|our|the) (?:exam|test)\b|(?:i|we) finally fixed (?:it|the \w+)\b|好消息|我(?:很开心|很開心|好开心|好開心|成功了|终于做完了|終於做完了))"),
))


@dataclass(frozen=True)
class MoodCommand:
    mood: str
    language: str


@dataclass(frozen=True)
class MoodUpdate:
    mood: str
    reason: str
    language: str | None = None
    explicit: bool = False


def _normalized(text):
    if not isinstance(text, str) or len(text) > 383:
        return ""
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    return _SPACE.sub(" ", _PUNCTUATION.sub(" ", text)).strip()


def _wave_language(command):
    if _WAVE_EN.fullmatch(command):
        return "en-US"
    if _WAVE_ZH.fullmatch(command.replace(" ", "")):
        return "zh-CN"
    return None


def parse_mood_command(text):
    """Recognize a direct request to show a face, in either language."""
    text = _ADDRESSED.sub("", _normalized(text), count=1)
    wave_language = _wave_language(text)
    if wave_language is not None:
        return MoodCommand("angry", wave_language)
    for aliases, patterns, locale in _COMMANDS:
        candidate = text.replace(" ", "") if locale == "zh-CN" else text
        for pattern in patterns:
            match = pattern.fullmatch(candidate)
            if match is not None:
                return MoodCommand(aliases[match.group("mood")], locale)
    return None


def requests_playful_arm_wave(text):
    command = _ADDRESSED.sub("", _normalized(text), count=1)
    return _wave_language(command) is not None


class LoopyMoods:
    """Turn authorized user speech and fresh presence into quiet mood updates."""

    def __init__(self, *, idle_after=90.):
        if type(idle_after) not in (int, float) or not math.isfinite(idle_after) or idle_after <= 0.:
            raise ValueError("Mood inactivity threshold must be positive")
        self._idle_after = idle_after
        self._last_engaged = -math.inf
        self._hold_until = -math.inf
        self._seen_absent = False
        self.mood = "neutral"

    def _change(self, mood, reason, now, *, hold_seconds=0., language=None, explicit=False):
        if mood == self.mood and not explicit:
            return None
        self.mood = mood
        self._hold_until = now + hold_seconds
        return MoodUpdate(mood, reason, language, explicit)

    def on_user_text(self, text, *, language=None, now=None):
        """Check a user utterance already accepted by the normal voice path."""
        now = time.monotonic() if now is None else now
        normalized = _normalized(text)
        if not normalized:
            return None
        self._last_engaged = now
        command = parse_mood_command(normalized)
        if command is not None:
            return self._change(command.mood, "user_requested", now, hold_seconds=10.,
                                language=command.language, explicit=True)
        candidate = _ADDRESSED.sub("", normalized, count=1)
        locale = language if language in ("en-US", "zh-CN") else (
            "zh-CN" if any("\u3400" <= char <= "\u9fff" for char in normalized) else "en-US")
        # A genuine greeting normally follows the wake flow. Keep the display
        # reaction separate from any answer the conversational model generates.
        if _GREETING.fullmatch(normalized) or _GREETING.fullmatch(candidate):
            return self._change("happy", "greeting", now, hold_seconds=5., language=locale)
        if not candidate:
            return None
        for mood, pattern in _SOCIAL_CUES:
            if pattern.match(candidate):
                return self._change(mood, "user_shared_feeling", now, hold_seconds=7., language=locale)
        if self.mood == "sleepy":
            return self._change("neutral", "user_engaged", now, language=locale)
        return None

    def observe(self, presence, *, idle_seconds=None, now=None):
        """Update from established presence; missing sensor data never implies absence."""
        now = time.monotonic() if now is None else now
        if presence == "absent":
            self._seen_absent = True
        if now < self._hold_until:
            return None
        if presence == "absent":
            return self._change("sleepy", "absence", now)
        if presence == "present":
            if self._seen_absent:
                self._seen_absent = False
                self._last_engaged = now
                return self._change("happy", "returned", now, hold_seconds=5.)
            if (type(idle_seconds) in (int, float) and math.isfinite(idle_seconds) and
                    idle_seconds >= self._idle_after and now - self._last_engaged >= self._idle_after):
                return self._change("sleepy", "inactivity", now)
        if presence == "present" or (presence == "unknown" and self.mood != "sleepy"):
            return self._change("neutral", "settled", now)
        return None
