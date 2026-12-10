"""Local speech decoding and bounded command interpretation for Loopy."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
import re
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
import time
import unicodedata
from zoneinfo import ZoneInfo


_MAX_TIMER_SECONDS = 7 * 24 * 3600
_WAKE_WORD = re.compile(r"^(?:(?:hey|hi|okay|ok)[\s,!?]+|(?:嘿|你好)[\s,，]*)?(?:loopy|loopie|loupy|lupi|露皮|路皮|噜皮)"
                        r"(?=$|[\s,.:!?;，。！？，：；、\u3400-\u9fff])", re.I)
_TRADITIONAL = str.maketrans("計時鐘點鬧設開會個兩幫關無擾聲這沒", "计时钟点闹设开会个两帮关无扰声这没")
_ZH_NUMBER = {char: value for value, char in enumerate("零一二三四五六七八九")}
_ZH_NUMBER.update({"两": 2, "〇": 0, "十": 10, "百": 100, "千": 1000})
_EN_NUMBER = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split())}
_EN_NUMBER.update({word: number for number, word in zip(range(20, 100, 10),
                  "twenty thirty forty fifty sixty seventy eighty ninety".split())})
_EN_TENS = "twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
_EN_ONES = "one|two|three|four|five|six|seven|eight|nine"
_NUMBER = (rf"(?:\d{{1,6}}(?:\.\d{{1,3}})?|[零〇一二两三四五六七八九十百千]+|"
           rf"(?:{_EN_TENS})(?:[- ](?:{_EN_ONES}))?|{'|'.join(_EN_NUMBER)}|半|half|an?)")
_UNIT = (r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b|"
         r"小时|钟头|分钟|秒钟?|分|天")
_DURATION = re.compile(rf"(?P<count>{_NUMBER})\s*(?:个\s*|an?\s+)?(?P<unit>{_UNIT})", re.I)
_ZH_CLOCK = re.compile(rf"(?P<period>早上|早晨|上午|下午|傍晚|晚上|夜里|中午|凌晨)?\s*"
                       rf"(?P<hour>\d{{1,2}}|[一二两三四五六七八九十]+)点"
                       rf"(?:(?P<minute>半|{_NUMBER})(?:分(?:钟)?)?)?(?:钟)?")
_EN_CLOCK = re.compile(r"(?<![\d:])(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<period>[ap])\.?m\.?(?!\w)", re.I)
_CLOCK_24 = re.compile(r"(?<![\d:])(?P<hour>\d{1,2}):(?P<minute>\d{2})(?![\d:])")
_ZH_DAY = re.compile(r"(?:(?P<year>\d{4})年)?(?:(?P<month>\d{1,2})月)?(?P<day>\d{1,2})\s*[日号]")
_ISO_DAY = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_EN_DAY = re.compile(r"\b(?:on\s+(?:the\s+)?|the\s+)(\d{1,2})(?:st|nd|rd|th)\b", re.I)
_MONTHS = {name: index for index, name in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
_MONTH_PATTERN = "|".join(_MONTHS)
_EN_MONTH_DAY = re.compile(rf"\b(?P<month>{_MONTH_PATTERN})\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
                           r"(?:[, ]+\s*(?P<year>\d{4}))?\b", re.I)
_EN_DAY_MONTH = re.compile(rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<month>{_MONTH_PATTERN})"
                           r"(?:[, ]+\s*(?P<year>\d{4}))?\b", re.I)
_TIMER_COMMAND = re.compile(
    r"^(?:(?:请\s*)?(?:(?:帮我|给我)\s*)?(?:计(?:个)?时|倒计时|(?:设置?|定)(?:个|一个)?(?:闹钟|计时器))"
    r"|(?:please\s+)?(?:can you\s+)?(?:start|set|create)\s+(?:me\s+)?(?:a\s+|an\s+|my\s+|the\s+)?(?:timer|alarm)\b)", re.I)
_TIMER_INFIX = re.compile(rf"^(?:please\s+)?(?:can you\s+)?(?:start|set|create)\s+(?:an?\s+)?"
                          rf"(?P<length>{_NUMBER}(?:\s+|-)(?:{_UNIT}))\s+timer\b", re.I)
_REMINDER_WORDS = re.compile(r"提醒我|叫(?:醒)?我|\b(?:remind me|wake me(?: up)?)\b", re.I)
_NEGATED_COMMAND = re.compile(r"^(?:请\s*)?(?:不要|不用|别|取消)|^(?:please\s+)?(?:don't|do not|no need to|cancel)\b", re.I)
_LEAD = re.compile(rf"提前\s*(?P<zh>{_NUMBER}\s*(?:个\s*)?(?:{_UNIT}))|"
                   rf"(?P<en>{_NUMBER}\s*(?:{_UNIT}))\s+(?:before(?:hand)?|early|prior)\b", re.I)
_ZH_RELATIVE = re.compile(rf"(?:{_NUMBER}\s*(?:个\s*)?(?:{_UNIT})\s*)+(?:之?后|以后)")
_EN_RELATIVE = re.compile(rf"\bin\s+(?={_NUMBER}\s*(?:an?\s+)?{_UNIT})", re.I)
_ZH_AND_HALF = re.compile(rf"(?P<count>{_NUMBER})(?:个)?半\s*(?P<unit>小时|钟头|分钟)")
_EN_HALF_BEFORE_UNIT = re.compile(
    rf"(?<!\w)(?P<count>{_NUMBER})\s+and\s+(?:(?:a|one)\s+)?half\s+(?P<unit>{_UNIT})", re.I)
_EN_HALF_AFTER_UNIT = re.compile(
    rf"(?<!\w)(?P<count>{_NUMBER})\s+(?P<unit>{_UNIT})\s+and\s+(?:(?:a|one)\s+)?half\b"
    rf"(?!\s*(?:an?\s+)?{_UNIT})", re.I)
_VALUE_TAIL = rf"(?:\s*(?:个\s*|an?\s+)?{_UNIT}|\s*(?:点|[ap]\.?m\.?))"
_TIMER_ALTERNATIVE = re.compile(
    rf"{_NUMBER}(?::\d{{2}})?(?:{_VALUE_TAIL})?\s*(?:\bor\b|或者?|还是)\s*"
    rf"{_NUMBER}(?::\d{{2}}(?:{_VALUE_TAIL})?|{_VALUE_TAIL})", re.I)
_DURATION_GLUE = re.compile(r"[\s,、，]*(?:and\s+|又)?[\s,、，]*", re.I)
_DIRECT_REPLY = {
    "work_related": {"yes", "yes it is", "yes it is work related", "it is work related", "work related",
                     "是", "是的", "对", "有关", "有关系", "相关", "和工作有关", "跟工作有关"},
    "possibly_unrelated": {"no", "no it isn't", "no it is not", "not work related", "it's not work related",
                            "不是", "不是的", "无关", "没关系", "不相关", "我分心了", "我在摸鱼", "和工作无关"},
}
_OFF_TASK = re.compile(r"(?:分心了|摸鱼|(?:和|跟)(?:现在的)?工作(?:没关系|无关|不相关)|与工作无关|"
                       r"(?:并)?不(?:是)?(?:和|跟|与)(?:现在的)?工作(?:有关系|有关|相关)|"
                       r"\b(?:not\s+(?:(?:related to|part of)\s+(?:my )?work|work[- ]related)|(?:not|un)related to (?:my )?(?:task|work)|"
                       r"(?:am|'m)\s+off task|(?:am|'m)\s+distracted)\b)", re.I)
_ON_TASK = re.compile(r"(?:(?:和|跟|与)(?:现在的)?工作(?:有关系|有关|相关)|属于工作|是工作的一部分|"
                      r"\b(?:is|it's)\s+(?:(?:related to|part of)\s+(?:my )?work|work[- ]related)\b)", re.I)
_QUALIFIED = re.compile(r"(?:不确定|说不准|不一定|可能|也许|好像|\b(?:maybe|perhaps|probably|i (?:think|guess)|not sure)\b)", re.I)
_NEGATED_DISTRACTION = re.compile(
    r"(?:并?没有|并?没|并?不是|并非|不曾|未)\s*(?:再\s*|在\s*)?(?:摸鱼|分心)|"
    r"\b(?:not|never)\s+(?:been\s+)?(?:off[- ]task|distracted)\b", re.I)
_ALTERNATIVE_REPLY = re.compile(
    r"\b(?:yes\s+(?:or|and)\s+no|no\s+(?:or|and)\s+yes|work[- ]related\s+or\s+not)\b|"
    r"\b(?:yes\s*,\s*no|no\s*,\s*yes)\s*$|"
    r"(?:是|对|有关|相关|有关系)\s*(?:还是|或者|或)\s*(?:不是|不对|无关|不相关|没关系)", re.I)
_POSITIVE_START = re.compile(r"^(?:yes|是的|对)[ ,，。.]+", re.I)
_NEGATIVE_START = re.compile(r"^(?:no|不是的?)[ ,，。.]+", re.I)
_ROBOT_COMMANDS = {
    "我要工作了": {"我要工作了", "我要学习了", "我准备工作了", "开启专注模式", "开始专注模式", "监督我学习吧", "开启专注", "开始专注",
                  "打开专注模式", "start focus mode", "enable focus mode", "open focus mode", "start working", "i'm going to work",
                  "i want to focus", "help me focus", "i'm going to study", "help me study",
                  "turn on focus mode", "let's focus", "切换到专注模式"},
    "结束专注": {"结束专注", "结束专注模式", "退出专注", "退出专注模式", "请退出专注模式",
                 "停止专注", "停止专注模式", "停止监督", "回到日常模式", "工作做完了", "关闭专注模式",
                 "end focus mode", "exit focus mode", "stop focus mode", "leave focus mode", "i'm done working",
                 "turn off focus mode", "return to daily mode"},
    "唤醒模式": {"唤醒模式", "开启唤醒模式", "切换到唤醒模式", "切换唤醒模式",
                 "wake mode", "switch to wake mode", "enable wake mode", "wake word mode"},
    "停止闹钟": {"停止闹钟", "关闭闹钟", "关掉闹钟", "停止响铃", "stop the alarm", "stop alarm", "turn off the alarm",
                "silence the alarm"},
}
_FOCUS_GOAL = re.compile(
    r"^(?:(?:please )?(?:start|enable|turn on) focus mode(?:\s+(?:to|for)\s+|[,，]\s*)"
    r"|(?:请\s*)?(?:开启|开始|切换到)专注模式\s*[,，:：]\s*)(?P<goal>.+)$", re.I)
_REMINDER_QUERY = re.compile(
    r"(?:how (?:long|much time) (?:is )?(?:left|remaining)(?: (?:on|for) (?:my |the )?(?:timer|alarm))?"
    r"|how long until (?:my |the )?(?:timer|alarm)(?: (?:ends|rings|goes off))?"
    r"|(?:show|list|check) (?:all |my |the )?(?:timers?|alarms?|reminders?)"
    r"|(?:what|when) (?:are|is) (?:my |the )?(?:next )?(?:timers?|alarms?|reminders?)"
    r"|what's (?:my |the )?(?:next )?(?:timer|alarm|reminder)"
    r"|do i have any (?:timers|alarms|reminders)"
    r"|(?:闹钟|计时器|倒计时|提醒)?(?:还剩|还有)多久|(?:查看|列出)(?:我的|所有)?(?:闹钟|计时器|提醒)"
    r"|(?:下个|下一个)(?:闹钟|提醒)是什么时候|(?:我)?(?:还有|有)(?:什么|没有)(?:闹钟|计时器|提醒))"
)
_REMINDER_CANCEL = re.compile(
    rf"(?:cancel (?:the |my )?(?:(?P<all_en>all) )?(?:timers?|alarms?|reminders?)"
    rf"(?: (?:number |#)?(?P<id_en>{_NUMBER}))?"
    rf"|取消(?P<all_zh>所有|全部)?(?:(?P<id_zh>{_NUMBER})号)?(?:闹钟|计时器|提醒|倒计时))"
)


def _clean(text):
    if not isinstance(text, str) or len(text) > 512:
        raise ValueError("invalid_transcript")
    return " ".join(unicodedata.normalize("NFKC", text).translate(_TRADITIONAL).split())


def split_wake_word(text):
    """Recognize the explicit salutation at the beginning of a decoded phrase."""
    text = _clean(text)
    match = _WAKE_WORD.match(text)
    if not match:
        return False, text
    return True, text[match.end():].lstrip(" ,.:!?;，。！？，：；、")


def is_conversation_end(text):
    """Match a direct request to close the listening window in either language."""
    _, spoken = split_wake_word(text)
    key = spoken.casefold().strip(" ,.:!?;，。！？，：；、")
    return key in {
        "bye", "bye bye", "bye-bye", "goodbye", "stop chatting", "end the conversation",
        "拜拜", "拜拜了", "不聊了", "不和你聊了", "不跟你聊了", "结束对话",
    }


def canonical_robot_command(text):
    """Map exact stock controls into the firmware's accepted text vocabulary."""
    matched, spoken = split_wake_word(text)
    separators = " ,.:!?;，。！？，：；、"
    key = spoken.casefold().strip(separators).replace("’", "'")
    key = key.removeprefix("please ").removesuffix(" please").strip(separators)
    for action, aliases in _ROBOT_COMMANDS.items():
        if key in aliases:
            return action
    return spoken if matched else text.strip()


def parse_focus_start_goal(text):
    """Use a goal supplied with an explicit start command, preserving its wording."""
    _, spoken = split_wake_word(text)
    matched = _FOCUS_GOAL.fullmatch(spoken)
    if not matched:
        return None
    goal = matched["goal"].strip(" ,.:!?;，。！？，：；、")
    return goal if not is_focus_goal_filler(goal) and len(goal.encode("utf-8")) <= 383 else None


def is_focus_goal_filler(text):
    key = _clean(text).casefold().strip(" ,.:!?;，。！？，：；、…")
    parts = re.split(r"[ ,，、]+", key) if key else ()
    return all(re.fullmatch(r"[嗯唔呃额啊哦]+|u+h+|u+m+|e+r+m*|h+m+", part) for part in parts)


def parse_reminder_control(text):
    """Identify an explicit spoken reminder control, with no fuzzy cancellations."""
    _, spoken = split_wake_word(text)
    key = spoken.casefold().strip(" ,.:!?;，。！？，：；、").replace("’", "'")
    key = key.removeprefix("please ").removeprefix("请").removesuffix(" please").strip()
    if key in _ROBOT_COMMANDS["停止闹钟"]:
        return "stop", None
    if _REMINDER_QUERY.fullmatch(key):
        return "query", None
    cancelled = _REMINDER_CANCEL.fullmatch(key)
    if cancelled:
        groups = cancelled.groupdict()
        identifier = groups["id_en"] or groups["id_zh"]
        if groups["all_en"] or groups["all_zh"]:
            return None if identifier else ("cancel_all", None)
        if identifier:
            try:
                amount = _amount(identifier)
            except ValueError:
                return None
            if amount != int(amount) or not 1 <= amount <= 0xFFFFFFFF:
                return None
            return "cancel", int(amount)
        return "cancel", None
    return None


def spoken_reminder_plan(control, reminders, *, language):
    """Return the exact reminders to cancel and a short spoken status."""
    action, identifier = control
    zh = language == "zh-CN"
    pending = [row for row in reminders if row.get("status") == "pending" and
               type(row.get("id")) is int and row["id"] > 0]
    if action == "query":
        timed = [r for r in pending if type(r.get("remaining_seconds")) is int and r["remaining_seconds"] >= 0]
        if not timed:
            if pending:
                return (), "有提醒，但暂时读不到时间。" if zh else "There are reminders, but I can't read their times yet."
            return (), "目前没有待响的提醒。" if zh else "There are no upcoming reminders."
        reminder = min(timed, key=lambda r: r["remaining_seconds"])
        remaining = reminder["remaining_seconds"]
        units = ((3600, "小时", "hour"), (60, "分钟", "minute"), (1, "秒", "second"))
        if remaining == 0:
            return (), "下一个提醒就要响了。" if zh else "The next reminder is due now."
        for seconds, chinese, english in units:
            if remaining >= seconds:
                count = (remaining + seconds - 1) // seconds
                if zh:
                    return (), f"下一个提醒是{reminder['id']}号，大约{count}{chinese}后响。"
                unit = english if count == 1 else english + "s"
                return (), f"Reminder {reminder['id']} is next, in about {count} {unit}."
    if action == "cancel_all" and pending:
        return tuple(row["id"] for row in pending), "待响的提醒都取消啦。" if zh else "I've cancelled all upcoming reminders."
    if identifier is not None:
        if any(row["id"] == identifier for row in pending):
            return (identifier,), "那条提醒取消啦。" if zh else "I've cancelled that reminder."
        return (), "没找到这个编号的待响提醒。" if zh else "I couldn't find an upcoming reminder with that number."
    if len(pending) == 1:
        return (pending[0]["id"],), "提醒取消啦。" if zh else "I've cancelled the reminder."
    if pending:
        identifiers = ", ".join(str(row["id"]) for row in pending)
        return (), (f"还有{identifiers}号提醒。请说取消几号提醒。" if zh else
                    f"I have reminders {identifiers}. Say cancel reminder number, followed by its number.")
    return (), "目前没有待响的提醒。" if zh else "There are no upcoming reminders."


class LoopyTranscriber:
    """Adapt Loopy's canonical PCM clip to the existing no-network ASR."""

    def __init__(self, transcriber, *, sensevoice=None):
        self._transcriber = transcriber
        self._sensevoice = sensevoice

    @property
    def sensevoice_available(self):
        return self._sensevoice is not None

    @staticmethod
    def _clear_intent(text):
        wake, command = split_wake_word(text)
        if wake or canonical_robot_command(command) in _ROBOT_COMMANDS or is_conversation_end(command):
            return True
        if parse_reminder_control(command) or parse_focus_start_goal(command) or is_focus_check_request(command):
            return True
        try:
            return parse_timer(command, now=datetime.now(UTC)) is not None
        except ValueError:
            return False

    def transcribe(self, wav_bytes, *, language="auto"):
        language = "en-US" if language == "en-GB" else language
        if self._sensevoice is not None:
            sensed = self._sensevoice.transcribe(wav_bytes, language=language)
            if (sensed.get("status") == "local_ai_transcribed"
                    or sensed.get("capture_status") == "no_speech"
                    or sensed.get("error_code") == "invalid_local_audio"):
                return sensed
            whisper = self._transcribe_whisper(wav_bytes, language)
            return {**whisper, "local_asr_fallback_reason": sensed.get("reason") or sensed.get("error_code")}
        return self._transcribe_whisper(wav_bytes, language)

    def _transcribe_whisper(self, wav_bytes, language):
        first = self._transcriber.transcribe(wav_bytes, speech_detected=True, language=language)
        if language != "auto" or first.get("speech_detected") is not True:
            return first
        duration = first.get("quality", {}).get("audio_duration_seconds")
        if (not isinstance(duration, (int, float)) or duration > 4.25 or
                self._clear_intent(first.get("text", ""))):
            return first
        detected = first.get("detected_language")
        alternate = "en-US" if detected == "zh-CN" else "zh-CN"
        checked = self._transcriber.transcribe(wav_bytes, speech_detected=True, language=alternate)
        score = checked.get("quality", {}).get("min_avg_logprob")
        if (checked.get("status") == "local_ai_transcribed" and isinstance(score, (int, float)) and
                score >= -.55 and self._clear_intent(checked.get("text", ""))):
            return {**checked, "detected_language": alternate, "local_bilingual_intent_check": True}
        return first

    def transcribe_wake(self, wav_bytes, *, language="auto", duration=None):
        if isinstance(duration, (int, float)) and duration <= 1.6:
            english = self._transcriber.transcribe(wav_bytes, speech_detected=True, language="en-US", fast=True)
            if english.get("status") == "local_ai_transcribed" and split_wake_word(english.get("text", "")) == (True, ""):
                return {**english, "detected_language": "en-US"}
            if english.get("error_code") == "local_decoder_busy" or english.get("reason") == "local_vad_no_speech":
                return english
        # Standby audio uses a single multilingual pass after the quick name
        # check. Unknown ambient speech must not trigger repeated decoding.
        return self._transcriber.transcribe(wav_bytes, speech_detected=True, language=language, fast=True)

    def transcribe_interruption(self, wav_bytes):
        # A competing utterance needs one prompt local pass with the model's
        # own human speech VAD. The echo filter adds further validation.
        return self._transcriber.transcribe(wav_bytes, speech_detected=True, language="auto", fast=True)


def configured_loopy_transcriber(model_path=None, *, sensevoice_model=None, sherpa_runtime=None):
    from data_collection.Camera.voice_local_transcription import configured_local_transcriber

    whisper = configured_local_transcriber(model_path)
    sensevoice = None
    if sensevoice_model is not None and sherpa_runtime is not None:
        from .loopy_sensevoice import LoopySenseVoiceTranscriber

        try:
            sensevoice = LoopySenseVoiceTranscriber(sensevoice_model, sherpa_runtime)
        except (OSError, ValueError, RuntimeError, ImportError):
            # The caller can report the missing optional backend at startup.
            pass
    return LoopyTranscriber(whisper, sensevoice=sensevoice)


class PCWakeListener:
    """Optional PC-mic wake detection with one bounded, local clip at a time.

    Arming is controlled by the caller using current robot input/output state.
    Other decoded speech is dropped without being logged or sent to the robot.
    """

    def __init__(self, transcriber, *, language="auto", device=None, capture=None, microphone_lock=None,
                 keyword_spotter=None):
        self._transcriber = transcriber
        self._language = language
        self._device = device
        self._capture = capture
        self._keyword_spotter = keyword_spotter
        self._use_keyword = keyword_spotter is not None
        self._microphone_lock = microphone_lock if microphone_lock is not None else Lock()
        self._stop = Event()
        self._can_listen = Event()
        self._lock = Lock()
        self._messages = Queue(maxsize=1)
        self._message_ready = Event()
        self._worker = None
        self._generation = 0
        self._ready = False

    def start(self, *, enabled=False):
        if enabled is not True or self._worker is not None or self._stop.is_set():
            return
        self._worker = Thread(target=self._run, name="loopy-pc-wake", daemon=True)
        self._worker.start()

    def set_armed(self, armed, *, keyword_only=True):
        with self._lock:
            use_keyword = self._keyword_spotter is not None and keyword_only
            if self._stop.is_set() or (armed == self._can_listen.is_set() and use_keyword == self._use_keyword):
                return
            self._use_keyword = use_keyword
            self._generation += 1
            if armed:
                self._can_listen.set()
            else:
                self._can_listen.clear()

    @property
    def ready(self):
        with self._lock:
            return self._ready and not self._stop.is_set()

    def poll(self):
        """Return the matched command, which may be empty, or None."""
        event = self.poll_event()
        return event["text"] if event is not None else None

    def poll_event(self):
        """Return a matched command with the local decoder's language metadata."""
        with self._lock:
            try:
                generation, heard_at, event = self._messages.get_nowait()
            except Empty:
                return None
            self._message_ready.clear()
            if generation == self._generation and time.monotonic() - heard_at < 5:
                return event
            return None

    def wait(self, timeout):
        self._message_ready.wait(timeout)

    def close(self):
        self._stop.set()
        self._can_listen.set()
        with self._lock:
            self._generation += 1
        # The local capture exits when its listening generation changes.
        if self._worker is not None:
            self._worker.join(timeout=.2)

    def _current(self, generation):
        with self._lock:
            return generation == self._generation and not self._stop.is_set() and self._can_listen.is_set()

    def _listen_for_keyword(self, generation):
        import sounddevice

        from data_collection.Camera.voice_audio_capture import _SoundDeviceFrames
        from data_fusion.loopy_wake_word import SAMPLE_RATE, WAKE_WORDS

        stream = self._keyword_spotter.new_stream()
        try:
            with _SoundDeviceFrames(sample_rate=SAMPLE_RATE, block_frames=640, device=self._device) as source:
                last_audio = time.monotonic()
                while self._current(generation):
                    samples = source.read(.1)
                    if samples is None:
                        if time.monotonic() - last_audio > 1.:
                            raise RuntimeError("No keyword microphone frames")
                        continue
                    last_audio = time.monotonic()
                    with self._lock:
                        if generation != self._generation or self._stop.is_set():
                            return False
                        self._ready = True
                    keyword = self._keyword_spotter.feed(stream, samples)
                    if keyword:
                        self._publish(generation, {"text": "", "detected_language": WAKE_WORDS[keyword],
                                                   "wake_detector": "sherpa-onnx"})
                        return True
        except sounddevice.PortAudioError as error:
            raise RuntimeError("The keyword microphone is unavailable") from error
        return False

    def _run(self):
        while not self._stop.is_set():
            if not self._can_listen.wait(.2):
                continue
            with self._lock:
                if self._stop.is_set() or not self._can_listen.is_set():
                    continue
                generation, use_keyword = self._generation, self._use_keyword
            try:
                if not self._microphone_lock.acquire(timeout=.15):
                    continue
                try:
                    if not self._current(generation):
                        continue
                    if use_keyword:
                        detected = self._listen_for_keyword(generation)
                    else:
                        capture_options = dict(enable=True, max_seconds=4.5, start_wait_seconds=5.,
                                               silence_after_seconds=.3, energy_threshold=.003, ready_tone=False,
                                               device=self._device, local_only=True)
                        if self._capture is None:
                            from .loopy_bargein import capture_local_pc
                            capture = capture_local_pc(lambda: self._current(generation), **capture_options)
                        else:
                            capture = self._capture(**capture_options)
                finally:
                    self._microphone_lock.release()
                if use_keyword:
                    if detected:
                        self._stop.wait(.7)
                    continue
                status = capture.get("status")
                with self._lock:
                    current = generation == self._generation and not self._stop.is_set()
                    if current:
                        self._ready = status in {"captured", "no_speech", "clipped", "too_short"}
                if status == "captured" and current:
                    if isinstance(self._transcriber, LoopyTranscriber):
                        decoded = self._transcriber.transcribe_wake(
                            capture["wav_bytes"], language=self._language, duration=capture.get("duration_seconds"))
                    else:
                        decoded = self._transcriber.transcribe(capture["wav_bytes"], language=self._language)
                    if decoded.get("status") == "local_ai_transcribed":
                        matched, command = split_wake_word(decoded["text"])
                        if matched:
                            event = {"text": command, "detected_language": decoded.get("detected_language"),
                                     "language_confidence": decoded.get("language_confidence")}
                            if isinstance(decoded.get("latency_ms"), (int, float)):
                                event["wake_decode_ms"] = round(decoded["latency_ms"])
                            self._publish(generation, event)
                            self._stop.wait(1.)
                if not self.ready:
                    self._stop.wait(1.5)
                else:
                    self._stop.wait(.1)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, ImportError):
                with self._lock:
                    self._ready = False
                self._stop.wait(1.5)

    def _publish(self, generation, event):
        with self._lock:
            if generation == self._generation and not self._stop.is_set():
                try:
                    self._messages.put_nowait((generation, time.monotonic(), event))
                    self._message_ready.set()
                except Full:
                    # Preserve the command already waiting for the UI loop.
                    pass


def parse_focus_reply(text, *, allow_relative_answers=True):
    """Treat explicit confirmations as labels only when the caller has bound a question."""
    _, spoken = split_wake_word(text)
    if not spoken or _QUALIFIED.search(spoken):
        return None
    simplified = spoken.casefold().strip(" ,.?!;:。！？；：").replace("’", "'")
    if _NEGATED_DISTRACTION.search(simplified) or _ALTERNATIVE_REPLY.search(simplified):
        return None
    if allow_relative_answers:
        for label, phrases in _DIRECT_REPLY.items():
            if simplified in phrases:
                return label
    no = bool(_OFF_TASK.search(simplified) or (allow_relative_answers and _NEGATIVE_START.match(simplified)))
    yes = bool(_ON_TASK.search(simplified) or (allow_relative_answers and _POSITIVE_START.match(simplified)))
    if no == yes:
        return None
    return "work_related" if yes else "possibly_unrelated"


def is_focus_check_request(text):
    _, command = split_wake_word(text)
    prompt = command.casefold().strip(" ,.?!，。！？").replace("’", "'")
    return prompt in {
        "check my focus", "am i distracted", "am i on task", "what am i doing",
        "我分心了吗", "我在分心吗", "检查一下我有没有分心", "看看我有没有分心", "我在干什么",
    }


def _amount(token):
    token = token.casefold()
    if token in ("half", "半"):
        return Decimal("0.5")
    if token in ("a", "an"):
        return Decimal(1)
    if token[0].isdecimal():
        return Decimal(token)
    if token[0] in _ZH_NUMBER:
        if all(_ZH_NUMBER[char] < 10 for char in token):
            return Decimal("".join(str(_ZH_NUMBER[char]) for char in token))
        result = 0
        digit = 0
        for char in token:
            value = _ZH_NUMBER[char]
            if value < 10:
                digit = value
            else:
                result += (digit or 1) * value
                digit = 0
        return Decimal(result + digit)
    return Decimal(sum(_EN_NUMBER[word] for word in re.split(r"[- ]", token)))


def _normalize_halves(text):
    def amount_with_half(match):
        return f'{_amount(match["count"]) + Decimal("0.5")} {match["unit"]}'

    for pattern in (_ZH_AND_HALF, _EN_HALF_BEFORE_UNIT, _EN_HALF_AFTER_UNIT):
        text = pattern.sub(amount_with_half, text)
    return text


def _duration(text):
    if re.search(r"(?<!\w)-\s*\d", text):
        raise ValueError("timer_duration_out_of_range")
    text = _normalize_halves(text)
    result = Decimal(0)
    previous = None
    for match in _DURATION.finditer(text):
        if previous is not None and not _DURATION_GLUE.fullmatch(text[previous:match.start()]):
            break
        previous = match.end()
        unit = match["unit"].casefold()
        multiplier = 1
        if unit.startswith(("day", "天")):
            multiplier = 86400
        elif unit.startswith(("h", "小时", "钟头")):
            multiplier = 3600
        elif unit.startswith(("m", "分")):
            multiplier = 60
        result += _amount(match["count"]) * multiplier
    if not 1 <= result <= _MAX_TIMER_SECONDS or result != result.to_integral_value():
        raise ValueError("timer_duration_out_of_range")
    return int(result)


def _clock_time(text):
    match = _ZH_CLOCK.search(text)
    if match:
        period = match["period"]
        hour = int(_amount(match["hour"]))
        minute = 30 if match["minute"] == "半" else int(_amount(match["minute"])) if match["minute"] else 0
        if period in {"下午", "晚上", "傍晚", "夜里", "中午"} and (hour < 12 and (period != "中午" or hour != 11)):
            hour += 12
        elif period == "凌晨" and hour == 12:
            hour = 0
        return hour, minute
    match = _EN_CLOCK.search(text)
    if match:
        hour = int(match["hour"])
        if not 1 <= hour <= 12:
            raise ValueError("invalid_reminder_time")
        return hour % 12 + (12 if match["period"].casefold() == "p" else 0), int(match["minute"] or 0)
    match = _CLOCK_24.search(text)
    return (int(match["hour"]), int(match["minute"])) if match else None


def _local_datetime(day, clock, zone):
    tentative = datetime(day.year, day.month, day.day, *clock)
    candidates = set()
    for fold in (0, 1):
        instant = tentative.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == tentative:
            candidates.add(instant)
    if len(candidates) != 1:
        raise ValueError("ambiguous_or_nonexistent_local_time")
    return candidates.pop()


def _reminder_target(text, clock, now, zone):
    today = now.astimezone(zone).date()
    if match := _ISO_DAY.search(text):
        return _local_datetime(date(*(int(value) for value in match.groups())), clock, zone)
    if re.search(r"后天|\bday after tomorrow\b", text, re.I):
        return _local_datetime(today + timedelta(days=2), clock, zone)
    if re.search(r"明天|\btomorrow\b", text, re.I):
        return _local_datetime(today + timedelta(days=1), clock, zone)
    if re.search(r"今天|今晚|\btoday\b|\btonight\b", text, re.I):
        return _local_datetime(today, clock, zone)
    chinese_date = _ZH_DAY.search(text)
    english_date = _EN_MONTH_DAY.search(text) or _EN_DAY_MONTH.search(text)
    ordinal = _EN_DAY.search(text) if not (chinese_date or english_date) else None
    match = chinese_date or english_date
    if match or ordinal:
        day = int(match["day"] if match else ordinal[1])
        month = _MONTHS[match["month"].casefold()] if english_date else None
        if chinese_date and chinese_date["month"]:
            month = int(chinese_date["month"])
        year = int(match["year"]) if match and match["year"] else None
        if year and month:
            return _local_datetime(date(year, month, day), clock, zone)
        # A month or day named without a year refers to its next occurrence.
        choices = ((today.year + offset, month) for offset in range(8)) if month else (
            (today.year + (today.month - 1 + offset) // 12, (today.month - 1 + offset) % 12 + 1)
            for offset in range(12))
        for current_year, current_month in choices:
            try:
                candidate = date(current_year, current_month, day)
            except ValueError:
                continue
            if candidate >= today:
                target = _local_datetime(candidate, clock, zone)
                if target > now:
                    return target
        raise ValueError("invalid_reminder_date")
    target = _local_datetime(today, clock, zone)
    return target if target > now else _local_datetime(today + timedelta(days=1), clock, zone)


def _reminder_label(text, *, absolute):
    chinese = bool(re.search(r"[\u3400-\u9fff]", text))
    if re.search(r"开会|会议|\bmeeting\b", text, re.I):
        return "meeting", "开会" if chinese else "Meeting"
    if re.search(r"叫醒|起床|\bwake me\b", text, re.I) or absolute and "叫我" in text:
        return "wake", "起床" if chinese else "Wake up"
    label = re.search(r"提醒我\s*(?P<zh>[^,。!?]{1,50})$|\bremind me to\s+(?P<en>.+?)(?:\s+(?:at|in|on)\b|$)", text, re.I)
    if label:
        text = (label["zh"] or label["en"]).strip().encode("utf-8")[:127].decode("utf-8", errors="ignore")
        return "generic", text
    names = {True: ("计时", "提醒"), False: ("Timer", "Reminder")}
    return "generic", names[chinese][int(absolute)]


def parse_timer(text, *, now, zone="Europe/London"):
    """Return Loopy firmware timer fields or reject a recognized ambiguous request."""
    _, spoken = split_wake_word(text)
    spoken = _normalize_halves(spoken)
    timer = _TIMER_COMMAND.match(spoken)
    infix = _TIMER_INFIX.match(spoken)
    if _NEGATED_COMMAND.match(spoken) or not (timer or infix or _REMINDER_WORDS.search(spoken)):
        return None
    if _TIMER_ALTERNATIVE.search(spoken):
        raise ValueError("ambiguous_reminder_time")
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("reminder_requires_timezone_aware_now")
    now = now.astimezone(UTC)
    zone = ZoneInfo(zone) if isinstance(zone, str) else zone
    lead = _LEAD.search(spoken)
    if "提前" in spoken and lead is None:
        raise ValueError("missing_reminder_lead_time")
    clock = _clock_time(spoken)
    kind, label = _reminder_label(spoken, absolute=clock is not None)
    if clock is not None:
        target = _reminder_target(spoken, clock, now, zone)
        due = target - timedelta(seconds=_duration(lead["zh"] or lead["en"])) if lead else target
        if due <= now or not 1700000000 <= int(due.timestamp()) <= int(target.timestamp()) < 4102444800:
            raise ValueError("reminder_must_be_in_future")
        return {"kind": kind, "label": label, "due_utc": int(due.timestamp()), "target_utc": int(target.timestamp())}
    if lead or re.search(r"\b(?:today|tonight|tomorrow)\b|今天|今晚|明天|后天", spoken, re.I):
        raise ValueError("missing_reminder_time")
    if infix:
        length = infix["length"].replace("-", " ")
    elif timer:
        length = spoken[timer.end():]
    elif relative := _ZH_RELATIVE.search(spoken):
        length = relative[0]
    elif relative := _EN_RELATIVE.search(spoken):
        length = spoken[relative.end():]
    else:
        raise ValueError("missing_reminder_duration")
    return {"kind": kind, "label": label, "seconds": _duration(length)}
