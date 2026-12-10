"""Bilingual spoken time controls. Only the PC's clock determines wall time."""

from datetime import datetime, timedelta
import re
from zoneinfo import ZoneInfo

from . import loopy_voice as voice
from .loopy_reminder_text import event_label
from .loopy_schedule_context import as_reminder, conversational_schedule, has_clock
from .loopy_spoken_clock import normalize_clock


def _spoken(text):
    _, spoken = voice.split_wake_word(text)
    spoken = spoken.casefold().strip(" ,.:!?;，。！？，：；、").replace("’", "'")
    spoken = re.sub(r"(?<=[\u3400-\u9fff])\s+|\s+(?=[\u3400-\u9fff])", "", spoken)
    # A standalone 可以 is an answer. Only strip it as a polite prefix
    # when the person actually added a command.
    if re.fullmatch(r"可以[的呀啊啦]?", spoken):
        return "可以"
    spoken = re.sub(r"^(?:please[, ]+)?(?:(?:can|could|would|will) you (?:please )?|please )", "", spoken)
    spoken = re.sub(r"^(?:麻烦你?|你?能不能|你?可以|你?能|请问|请你?)(?:帮我|给我)?", "", spoken)
    return re.sub(r"[, ]+please$|(?:好吗|可以吗|好不好|一下吧|呀|吧|啊|呢|啦|吗|(?<!什)么)$", "", spoken)


_TIME = re.compile(
    r"(?:告诉我|报一下|报个|报)?(?:现在(?:的|是)?)?(?:几点(?:钟|几分)?了?|时间(?:是?几点|是多少)?|什么时候了)"
    r"|(?:tell me )?(?:what(?:'s| is) (?:the )?(?:current )?time|what time (?:is it|it is)|the time)(?: now| right now)?")
_DATE = re.compile(
    r"(?:今天是?)?(?:几月几[日号]|几号|星期几|周几|日期)|今天的日期是什么"
    r"|what(?:'s| is) (?:today's date|the date(?: today)?)|what day is (?:it|today)")


def clock_reply(text, *, now, zone="Europe/London", language="en-US"):
    """Answer clock/date questions locally, with the same timezone as reminders."""
    key = _spoken(text)
    show_date = _DATE.fullmatch(key)
    if not (show_date or _TIME.fullmatch(key)):
        return None
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("clock_requires_timezone_aware_now")
    local = now.astimezone(ZoneInfo(zone) if isinstance(zone, str) else zone)
    zh = language.startswith("zh")
    if show_date:
        if zh:
            return f"今天是{local.month}月{local.day}号，星期{'一二三四五六日'[local.weekday()]}。"
        return f"Today is {local:%A}, {local.day} {local:%B}."
    if zh:
        return f"现在是{local.hour}点{local.minute:02d}分。"
    return f"It's {local.hour % 12 or 12}:{local.minute:02d} {'am' if local.hour < 12 else 'pm'}."


_REMINDER = r"(?:闹钟|提醒|倒计时|计时器|定时器)"


def parse_reminder_control(text):
    """Preserve the firmware's unambiguous single/id/all cancellation rules."""
    key = _spoken(text)
    key = re.sub(r"^(?:帮我|给我)", "", key).replace("定时器", "计时器")
    key = re.sub(r"^cancel all (?:of )?my ", "cancel all ", key)
    key = re.sub(r"^取消(?:掉)?(?:我的|这个|那个)?", "取消", key)
    key = re.sub(rf"^把(所有|全部)?(?:我的|这个|那个)?({_REMINDER})取消掉?了?$", r"取消\1\2", key)
    if re.fullmatch(rf"(?:我的)?{_REMINDER}(?:还剩|还有)(?:多少时间|几分钟|多少秒|多长时间)|"
                    rf"(?:我的|下一个)?{_REMINDER}(?:是)?(?:几点|什么时候)(?:响)?|"
                    r"(?:when|what time) (?:is|will) (?:my |the )?(?:next )?(?:alarm|timer|reminder)(?: go off| ring)?", key):
        return "query", None
    if key in {"别响了", "关掉铃声", "停一下闹钟", "把闹钟关掉", "停止计时器响铃", "stop ringing", "dismiss the alarm"}:
        return "stop", None
    return voice.parse_reminder_control(key)


_INDIRECT = re.compile(
    r"不要|(?<!分)别(?:给|帮|设|定|叫|提醒)|不用|取消|不需要|不想|不打算|不是要|不提醒|为什么|"
    r"没(?:有)?让|(?:朋友|同学|同事|老师|家人|老板|我|你|他|她|它)(?:刚刚|刚才|之前)?(?:说|问|告诉|提到)|如果|假如|怎么|如何|翻译|举例|"
    r"\b(?:not|never|don't|cancel|instead|if|how to|say|said|asked|says|example|translate|should i|why|told)\b|[“”‘「」\"]")
_ZH_SET = re.compile(r"(?:设定|设置|设|定|订|开|加|调|来|启动)(?:一个|个)?(?P<when>.{0,32}?)闹钟")
_DATE_DIGITS = re.compile(r"([〇零一二两三四五六七八九十]+)(?=年|月|日|号)")
_DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_WEEKDAY = re.compile(
    rf"\b(?:(?P<week>this|next) )?(?P<day>{'|'.join(_DAYS)})\b|"
    r"(?P<zh_week>这|本|下)?(?:个)?(?:周|星期|礼拜)(?P<zh_day>[一二三四五六日天1-7])")
_REPEAT = re.compile(r"每(?:个)?(?:天|日|早|晚|周|星期|礼拜|月|年|隔|小时|分钟)|下个?月|工作日|周末|隔天|"
                     r"\b(?:every|daily|weekly|weekdays?|weekends?|(?:mon|tues|wednes|thurs|fri|satur|sun)days)\b")
_ZH_DECIMAL = re.compile(r"([零〇一二两三四五六七八九十\d]+)点([零〇一二两三四五六七八九\d]{1,3})(?=个?小时|分钟|秒)")
_ALARM_NOUN = re.compile(r"闹钟|闹铃|\balarm\b", re.I)
_TIME_DEVICE = re.compile(r"闹钟|闹铃|计时|定时器|倒数|\b(?:alarm|timer|countdown|count (?:down|from|backwards?))\b", re.I)
_NOT_SETTING = re.compile(
    r"不(?:设|定|订|用|要|必|需要)|没(?:有)?(?:设|定|订)|取消|关闭|关掉|删除|停止|停掉|"
    r"几点|什么时候|还剩|多久|有没有|是否|已经|设(?:置)?好|定好|设(?:置)?了|定了|订了|是什么意思|是什么|功能|用法|"
    r"有什么区别|有什么用|(?:倒计时|计时器|闹钟)还有|^你会(?:不会)?(?:设置?|定|开|计时|倒计时)|"
    r"^(?:他|她|朋友|老师|同事|同学|老板|我朋友)(?:们)?(?:想|要|打算|准备|需要|让|请|希望)|"
    r"\b(?:what|when|how|which|did|already|cancel|delete|dismiss|stop|disable|without|turn off|"
    r"do i have|is (?:my|the|there)|have (?:i|you)|haven't|didn't|should|explain|he|she|they)\b")
_ASR_ALARM = re.compile(
    r"((?:设置|设定|设|定|订|调)(?:一下|下)?(?:一个|个)?"
    r"(?:[今明后天早晚上下午晨中凌半点分零〇一二两三四五六七八九十\d:]{1,20}的?)?)"
    r"(?:脑中|脑钟|闹中|脑种|闹种|脑铃)(?=$|[，,。！？!?吗啊吧呀明今后早晚上下在定设调到\d])")


def _schedule_text(text):
    """Ignore conversational preambles, not quoted examples or third-party plans."""
    text = voice.split_wake_word(text)[1].strip()
    text = text.translate(str.maketrans("請嗎說來鈴", "请吗说来铃"))
    text = re.sub(r"^(?:(?:我(?:跟|和)你说|对了|哦对了|那个|嗯|好的?|哦|那就|那你|那)[,，。 ]*|"
                  r"(?:ok(?:ay)?|hey|um|well|actually|by the way)\b[, .]+)+", "", text, flags=re.I)
    # A self-correction is direct only when followed by a first-person request.
    text = re.sub(r"^我说(?:了|的是)?[,，。.!！ ]*(?=我(?:要|想|需要)|请你?|帮我|给我)", "", text)
    # ASR may put a full stop at a pause inside a command. Don't merge
    # unrelated sentences or strip time information from a preceding clause.
    text = re.sub(r"\b(set|start|an?)[.,] +(?=(?:an? )?(?:timer|countdown|alarm)\b)", r"\1 ", text, flags=re.I)
    text = re.sub(r"(帮我|给我|我想|我要|设置|设定|设个|一个)[，,。]+(?=设置?|定|倒计时|计时|闹钟|闹铃)", r"\1", text)
    text = _ASR_ALARM.sub(r"\1闹钟", text)
    # In "I'm tired, can you set a timer?" only discard a time-free preface.
    # Retain the whole utterance for negations, quoted speech or appointments.
    parts = re.split(r"[,，。!！]\s*(?=(?:请|帮我|给我|我想|我要|你能|你可以|"
                     r"(?:can|could|would) you |please |set |start ))", text, maxsplit=1, flags=re.I)
    if len(parts) == 2 and _TIME_DEVICE.search(parts[1]):
        before = parts[0].casefold().replace("’", "'")
        if not (_INDIRECT.search(before) or _NOT_SETTING.search(before) or _TIME_DEVICE.search(before)
                or has_clock(before) or voice._DURATION.search(before) or _NAMED_DAY.search(before)
                or _WEEKDAY.search(before) or _REPEAT.search(before)):
            text = parts[1]
    if re.search(r"[,，。](?:你|请|帮我|记得|给我)*(?:提前[^，,。]{1,10})?提醒(?:一下|下)?我", text):
        text = re.sub(r"^(?:老师|同学|同事|老板)说[,， ]*", "", text)
    return re.sub(r"(?:(?:给我|帮我)提个醒|提醒(?:一下|下)我)", "提醒我", text)


def _duration_answer(key):
    """Read a complete duration only. Never guess a unit for an isolated number."""
    value = re.sub(r"^(?:for |in )|(?:以后|之后|后|就好|就行)$", "", key)
    value = re.sub(r"分(?:钟)?半$", "分钟三十秒", value)
    value = re.sub(r"小时半$", "小时三十分钟", value)
    value = voice._normalize_halves(value)
    if re.fullmatch(voice._COMPOUND_DURATION, value):
        return ("计时" if re.search(r"[\u3400-\u9fff]", value) else "set a timer for ") + value
    return None


def _countdown(key):
    """Canonicalise direct countdown requests, including those missing a duration."""
    # In a countdown an unsuffixed starting number means seconds. Restrict
    # this to complete requests, never e.g. "count from five to ten".
    number = rf"(?!(?:a|an|half)\b|半){voice._NUMBER}"
    counted = re.fullmatch(
        rf"(?:(?:start|begin|set) (?:a )?)?(?:count (?:down|backwards?)(?: from)?|countdown(?: from)?|count from) "
        rf"({number})(?: (?:to|down to) (?:zero|0))?(?: for me)?", key)
    if counted:
        return "set a timer for " + counted[1] + " seconds"
    counted = re.fullmatch(rf"(?:(?:开始|给我)?(?:倒数|倒计时)(?:从)?({number})(?:个数|秒钟?|开始)?"
                           rf"|从({number})(?:开始)?(?:倒数|倒计时))", key)
    if counted:
        return "计时" + (counted[1] or counted[2]) + "秒"
    if match := re.fullmatch(r"(?:count(?: down)?(?: from| for)?|countdown(?: from| for)?|timer) (.{1,70}?)(?: for me)?", key):
        duration = _duration_answer(match[1])
        if duration:
            return duration
    if key in ("倒数", "开始倒数"):
        return "计时"
    zh_timer = r"(?:倒数?计时(?:器)?|计时器?|定时器|计个时|记时)"
    prefix = r"(?:设定|设置|设|定|订|调|开|来|加|开始|启动|开启|做)(?:一下|下)?"
    if match := re.fullmatch(rf"(?:{prefix})?(?:一个|个)?(.{{1,48}}?)的?{zh_timer}", key):
        duration = _duration_answer(match[1])
        if duration:
            return duration
    key = re.sub(rf"^(?:{prefix})?(?:一个|个)?{zh_timer}(?:一下)?(?:为|设为|设成)?", "计时", key)
    key = re.sub(r"^(?:设置?)?定个?时(?!器)", "计时", key)
    if not re.search(r"\b(?:timer|countdown|count down)\b", key):
        return key
    key = re.sub(r"\b(?:countdown(?: timer)?|count down)\b", "timer", key)
    key = re.sub(r"^(?:set(?: up)?|start|create|begin|make|give|get)(?: me)? (?:up )?", "set ", key)
    key = re.sub(r"^(?:set )?(?:an? |the |my )?(?:new )?timer(?: for me)?(?=$| (?:for |of |in |\d))",
                 "set a timer", key)
    if match := re.fullmatch(r"(?:(?:set|i want|i need|i'd like|i would like) )?(?:a )?(.{1,80}) timer(?: for me)?", key):
        duration = _duration_answer(re.sub(r"-(?=seconds?|minutes?|hours?)", " ", match[1]))
        if duration:
            return duration
    return key


def _command(key):
    """Map spoken variants to explicit control verbs. Never act on a time alone."""
    key = re.sub(r"^(?:帮我|给我|我想要?|我要|我需要|记得|记住|请你?|麻烦你?|你帮我|你给我)+", "", key)
    key = key.replace("闹铃", "闹钟").replace("提醒一下我", "提醒我").replace("通知我", "提醒我")
    key = re.sub(r"^(?:你?可不可以|能不能|可以|让你|你帮我|你给我)(?:帮我|给我)?(?=设|定|订|调|开始|倒计时|计时|添加|新建)", "", key)
    key = re.sub(r"^(?:添加|新增|新建|创建|安排)(?=.{0,32}(?:闹钟|倒计时|计时器|定时器))", "设", key)
    key = re.sub(r"^(?:设置|设定|设|定|订|调)(?:一下|下)(?=.{0,32}闹钟)", "设", key)
    key = re.sub(r"^(?:来)?(?:一个|个)(?=闹钟)", "设个", key)
    key = re.sub(r"^(?:把)?闹钟(?:设置?|定|调)(?:到|在|成|为)?", "设置闹钟", key)
    key = re.sub(r"^(?:设置?|定)(?:一个|个)?(?:叫醒|起床)(?:的)?闹钟", "叫醒我", key)
    key = re.sub(r"^(?:给我)?(?:设定|设置|设|定|订|加)(?:一个|个)?(.*?)的?提醒$", r"提醒我\1", key)
    key = re.sub(r"^闹钟(?=$|定在|设在|在|明|今|后天|早|晚|上|下|中|周|星期|[零一二三四五六七八九十\d])", "设置闹钟", key)
    if not _ZH_SET.search(key) and key.endswith("闹钟") and re.search(r"点|\d:\d", key):
        key = "设置闹钟" + key[:-2].removesuffix("的")
    key = re.sub(r"^(?:help me |i (?:need|want|would like) (?:you )?(?:to )?|i'd like (?:to )?)"
                 r"(?=(?:an? |my )?(?:alarm|reminder|timer|countdown)\b)", "set ", key)
    key = re.sub(r"^(?:can|could|may) i (?:have|get|set) ", "set ", key)
    key = re.sub(r"^an? (?=alarm\b)", "set an ", key)
    key = re.sub(r"^(?:help me |i (?:want|need|would like) (?:you )?to |i'd like to )(?=set |create |start |begin |count )", "", key)
    key = re.sub(r"^(?:give me|get me|set up|set)(?: me)? (?:an? |my |the )?(?:new )?(?=alarm\b)", "set an ", key)
    key = _countdown(key)
    key = re.sub(r"^(?:set|create|schedule) (?:me )?(?:an? )?(.{1,54}) alarm(?=$| (?:on |tomorrow|today))",
                 lambda m: "set an alarm for " + m[1] if voice._LOOSE_AMOUNT.search(m[1]) else m[0], key)
    key = re.sub(r"^(?:(?:set|create|make|add|schedule)(?: me)?(?: up)? (?:an? |my |the )?)?"
                 r"(alarm(?: clock)?|reminder)(?: for me)?(?: to go off)?(?=$|[ ,])",
                 lambda m: "remind me" if m[1] == "reminder" else "set an alarm", key)
    key = re.sub(r"\b(?:notify me|give me a reminder|let me know(?=.{0,40}\b(?:early|before|beforehand|in advance)\b))\b",
                 "remind me", key)
    return key


def _chat_schedule(text):
    key = _spoken(text)
    return (not _INDIRECT.search(key) and conversational_schedule(
        key, question=text.rstrip().endswith(("?", "？"))))


def _direct_alarm_key(key):
    if re.match(r"^(?:叫醒我|wake me(?: up)?\b)", key):
        return True
    return bool(_ALARM_NOUN.search(key) and (
        re.search(r"^(?:设置?|设定|定|订|开|加|调|启动|创建|安排|来|把闹钟)|^set an alarm\b", key)
        or re.search(r"(?:设定|设置|设|定|订|调)(?:一下|下)?(?:一个|个)?闹钟", key)
        or re.search(r"\b(?:set|create|schedule|add|make) (?:up )?(?:me )?(?:an? |the |my )?alarm\b", key)))


def is_direct_alarm(text):
    """Recognize a request to set an alarm, including requests without a time."""
    key = _spoken(_schedule_text(text))
    return bool(not _INDIRECT.search(key) and not _NOT_SETTING.search(key)
                and not parse_reminder_control(key) and _direct_alarm_key(_command(key)))


def is_alarm_request(text):
    key = _spoken(_schedule_text(text))
    if _INDIRECT.search(key) or (_TIME_DEVICE.search(key) and _NOT_SETTING.search(key)):
        return False
    key = _command(key)
    return bool(_direct_alarm_key(key) or voice._TIMER_COMMAND.match(key)
                or voice._TIMER_INFIX.match(voice._normalize_halves(key))
                or voice._REMINDER_WORDS.search(key) or _ZH_SET.search(key) or _chat_schedule(text))


def _calendar_day(key, now, zone):
    matches = list(_WEEKDAY.finditer(key))
    rest = _WEEKDAY.sub(" ", key)
    if _REPEAT.search(key) or re.search(r"上(?:个)?(?:周|星期|礼拜)|上个?月|昨天|前天|\byesterday\b", key) or re.search(
            r"星期|礼拜|下周|\b(?:last|next)\b", rest):
        raise ValueError("unsupported_reminder_date_or_repeat")
    if not matches:
        return key
    if (len(matches) != 1 or re.search(r"今天|明天|后天|\b(?:today|tomorrow)\b", rest)
            or any(p.search(rest) for p in (voice._ISO_DAY, voice._ZH_DAY, voice._EN_MONTH_DAY,
                                            voice._EN_DAY_MONTH, voice._EN_DAY))):
        raise ValueError("ambiguous_reminder_date")
    match = matches[0]
    clock = voice._clock_time(rest)
    if not clock:
        raise ValueError("missing_reminder_time")
    if not isinstance(now, datetime) or now.utcoffset() is None:
        raise ValueError("reminder_requires_timezone_aware_now")
    tz = ZoneInfo(zone) if isinstance(zone, str) else zone
    today = now.astimezone(tz).date()
    if match["day"]:
        day = _DAYS.index(match["day"])
    else:
        token = match["zh_day"].replace("天", "日")
        day = int(token) - 1 if token.isdigit() else "一二三四五六日".index(token)
    delta = day - today.weekday()
    week = match["week"] or match["zh_week"]
    if week in ("下", "next"):
        delta += 7
    elif not week:
        delta %= 7
        if not delta and voice._reminder_target(f"{rest} {today}", clock, now, tz) <= now:
            delta = 7
    return f"{rest} {today + timedelta(days=delta)}"


def _normalise_time(key, duration_request):
    # A foreground countdown and a wall clock are different commands. Ask for
    # explicit units rather than interpreting "timer 1:30" as tomorrow at 01:30.
    if ((duration_request and re.search(r"\d:\d", key)) or re.search(r"\d:\d{2}:\d|\bin \d+:\d", key)
            or re.search(r"\b(?:hundred|thousand|past|quarter to)\b|北京时间|纽约时间|美东时间|\b(?:beijing|new york) time\b", key)):
        raise ValueError("ambiguous_reminder_time")
    key = re.sub(r"(?<=\d)\.(\d\d)(?=\s*[ap]\.? ?m\b)", r":\1", key)
    key = re.sub(r"(?<=[点分时钟头])[零〇](?=\d)", "0", key)
    key = re.sub(r"(?<![今明早上])晚(?=[零一二两三四五六七八九十\d]+点)", "晚上", key)
    if _ZH_DECIMAL.search(key):
        if (not duration_request and not re.search(r"(?:分钟|小时|秒钟?)[以之]?后", key)
                or re.search(r"早|晚|午|凌晨|明天|今天|后天", key)):
            raise ValueError("ambiguous_reminder_time")
        key = _ZH_DECIMAL.sub(lambda m: str(voice._amount(m[1])) + "." +
                              "".join(str(voice._amount(c)) for c in m[2]), key)
    if re.search(r"\b[ap]\.? ?m\b", key) and re.search(r"\b(?:morning|evening|afternoon)\b", key):
        raise ValueError("ambiguous_reminder_time")
    return key


def _mixed_clock(match):
    hour, minute = voice._clock_time(match["clock"])
    if not 1 <= hour <= 12 or minute >= 60 or match["period"]:
        raise ValueError("ambiguous_reminder_time")
    return f" {hour}:{minute:02d} {match['ampm']}m "


def parse_timer(text, *, now, zone="Europe/London"):
    """Normalize ASR phrasing before the existing calendar, DST and duration parser."""
    text = _schedule_text(text)
    key = _spoken(text)
    if _INDIRECT.search(key) or parse_reminder_control(key) or (_TIME_DEVICE.search(key) and _NOT_SETTING.search(key)):
        return None
    key = _command(key)
    direct_alarm = _direct_alarm_key(key)
    if key in ("计时", "set a timer"):
        raise ValueError("missing_reminder_duration")
    duration_request = bool(re.search(r"计时|定时器|\b(?:timer|countdown)\b", key))
    if match := _ZH_SET.search(key):
        # Keep both “明早六点设闹钟” and “设个明早六点的闹钟”.
        before = key[:match.start()]
        if before and not direct_alarm and not re.search(r"点|\d:\d|分|秒|小时|早|晚|天|星期|周", before):
            return None
        key = "设置闹钟" + before + match["when"].removesuffix("的") + key[match.end():]
    conversational = not (voice._TIMER_COMMAND.match(key) or voice._TIMER_INFIX.match(voice._normalize_halves(key))
                          or voice._REMINDER_WORDS.search(key))
    if conversational:
        if not direct_alarm and not _chat_schedule(text):
            return None
        key = as_reminder(key if direct_alarm else _spoken(text))
    if re.search(r"大概|左右|差不多|不确定|也许|看情况|\b(?:roughly|perhaps|around|maybe)\b", key):
        raise ValueError("ambiguous_reminder_time")
    if _REPEAT.search(key):
        raise ValueError("unsupported_reminder_date_or_repeat")
    # "开会前十分钟提醒我" and "提前十分钟提醒我" denote the same lead.
    key = re.sub(rf"(?<!提)(?:之)?前(?={voice._COMPOUND_DURATION}(?:提醒|叫|喊|$))", "提前", key)
    key = re.sub(rf"({voice._COMPOUND_DURATION}) (?:in advance|earlier|ahead of(?: time)?)\b", r"\1 early", key)
    key = re.sub(r"(?<=\d)\s*([ap])\.? *m\.?(?=[\u3400-\u9fff])", r" \1m ", key)
    if not duration_request:
        key = re.sub(rf"(?P<clock>{voice._ZH_CLOCK.pattern})\s*(?P<ampm>[ap])\.? *m\.?", _mixed_clock, key)
        key = normalize_clock(key)
    key = _normalise_time(key, duration_request)
    key = _DATE_DIGITS.sub(lambda m: str(int(voice._amount(m[1]))), key)
    key = key.replace("明早", "明天早上").replace("明晚", "明天晚上").replace("今晚", "今天晚上")
    key = re.sub(r"(早上|上午|下午|傍晚|晚上|早晨|中午|凌晨)(\d{1,2}):(\d{2})", r"\1\2点\3分", key)
    key = key.replace("点一刻", "点十五分").replace("点三刻", "点四十五分")
    key = re.sub(r"([\d一二两三四五六七八九十]+)分(?:钟)?半", r"\1分钟三十秒", key)
    key = re.sub(r"([\d一二两三四五六七八九十]+)小时半", r"\1小时三十分钟", key)
    key = _calendar_day(key, now, zone)
    if re.search(r"(?:或者?|还是|\bor\b)", key) and re.search(r"\d|点|分钟|小时|秒|\b(?:minutes?|hours?|seconds?)\b", key):
        raise ValueError("ambiguous_reminder_time")
    # 6:30 pm matches both the twelve-hour and twenty-four-hour expressions.
    starts = {m.start() for pat in (voice._EN_CLOCK, voice._CLOCK_24, voice._ZH_CLOCK) for m in pat.finditer(key)}
    if len(starts) > 1:
        raise ValueError("ambiguous_reminder_time")
    if direct_alarm and not starts and not voice._DURATION.search(voice._normalize_halves(key)):
        raise ValueError("missing_reminder_time")
    correction = None
    try:
        timer = voice.parse_timer(key, now=now, zone=zone)
    except voice.ReminderNeedsCorrection as exc:
        # Extract the event exactly as for a valid time, but keep it unschedulable.
        correction, timer = str(exc), exc.draft
    if timer and not duration_request:
        zh = bool(re.search(r"[\u3400-\u9fff]", text))
        language = "zh-CN" if zh else "en-US"
        if conversational:
            from .loopy_reminder_text import chat_event_label
            event = chat_event_label(text, language)
            if not event and not re.search(r"提醒|闹钟|叫我|通知我|\b(?:alarm|remind|notify)\b", text, re.I):
                return None
        else:
            event = event_label(text, language=language)
        if event:
            timer = _with_event(timer, event)
        elif timer["kind"] == "generic":
            timer["label"] = ("提醒" if zh else "Reminder") if "due_utc" in timer else ("计时" if zh else "Timer")
    if correction:
        raise voice.ReminderNeedsCorrection(correction, timer)
    return timer


def _with_event(timer, label):
    kind = "generic"
    if re.search(r"会议|组会|早会|例会|开会|\bmeeting\b", label, re.I):
        kind = "meeting"
    elif label.casefold() in ("起床", "get up", "wake up"):
        kind = "wake"
    return dict(timer, kind=kind, label=label)


def _spoken_clock(dt, zh, date=True):
    if zh:
        day = f"{dt.year}年{dt.month}月{dt.day}日" if date else ""
        return day + f"{dt.hour}点" + (f"{dt.minute}分" if dt.minute else "整")
    day = f"{dt.day} {dt:%B} {dt.year} at " if date else ""
    return day + f"{dt.hour % 12 or 12}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"


def alarm_query(text, reminders, *, language, zone):
    """For 'when' questions, answer the time it rings, not the meeting start."""
    if not re.search(r"几点|什么时候|\b(?:when|what time)\b", _spoken(text)):
        return None
    times = [r["due_utc"] for r in reminders if r.get("status") == "pending" and
             type(r.get("due_utc")) is int and 1700000000 <= r["due_utc"] < 4102444800]
    if not times:
        return None
    zh = language.startswith("zh")
    ring = _spoken_clock(datetime.fromtimestamp(min(times), ZoneInfo(zone)), zh)
    return f"下一个定点提醒在{ring}响。" if zh else f"Your next alarm rings on {ring}."


def reminder_readback(timer, *, language, zone="Europe/London"):
    """Render the exact payload awaiting approval, including any earlier ring time."""
    zh = language.startswith("zh")
    label = timer.get("label", "")
    if label.casefold() in ("timer", "reminder", "alarm", "计时", "提醒", "闹钟"):
        label = ""
    if "seconds" in timer:
        length = voice.spoken_duration(timer["seconds"], language)
        if label:
            return (f"确认后{length}提醒你{label}，好吗？" if zh else
                    f"Remind you in {length} to {label}. Shall I start it?")
        return (f"确认后倒计时{length}，可以吗？" if zh else
                f"A timer for {length}, starting when you confirm. Shall I start it?")
    tz = ZoneInfo(zone) if isinstance(zone, str) else zone
    due = datetime.fromtimestamp(timer["due_utc"], tz)
    target = datetime.fromtimestamp(timer["target_utc"], tz)

    event_at = _spoken_clock(target, zh)
    if due == target:
        zh_label = "开会" if label == "会议" else label
        return (f"{event_at}提醒你{zh_label}，确认吗？" if zh else
                f"{label or 'An alarm'} on {event_at}. Shall I set it?")
    lead = voice.spoken_duration(timer["target_utc"] - timer["due_utc"], language)
    ring = _spoken_clock(due, zh, due.date() != target.date())
    join = "有" if re.search(r"会议|面试|预约|讲座|组会|考试", label) else ""
    return (f"{event_at}{join}{label}，提前{lead}，{ring}提醒你，确认吗？" if zh else
            f"{label or 'Event'} on {event_at}. Remind you {lead} early, at {ring}. Okay?")


_CONFIRM = re.compile(
    r"(?:(?:嗯|好|好的|对)[，,]?)?(?:确认|确定|对的?|是的?|没错|没问题|好[的啊呀]?|可以|行|开始|开始计时|确认设置|就这样|就这个)"
    r"|(?:yes|yeah|yep|ok|okay|correct|confirm|sure|that's right|go ahead|set it|start it)(?:,? (?:please|do it|set it|start it|that's right))?")
_DECLINE = re.compile(
    r"不(?:是|要|对|用了?|需要了?|设置了?|设了?|行)?|错了|取消(?:这个|这次)?(?:闹钟|提醒|定时器|倒计时|计时器)?|算了|别设了"
    r"|no(?:,? thanks)?|nope|cancel(?: (?:it|that|the (?:timer|alarm|reminder)))?|never mind|don't|that's wrong")
_CHANGE = re.compile(r"^(?:(?:不对|不是|错了|不|no)[，,。 ]*)?(?:那就|那|改成|改为|改到|换到|换成|是|应该是|make it |change (?:it )?to |i meant )+")
_NAMED_DAY = re.compile(r"明天|今天|后天|明早|明晚|今晚|[月号]|\b(?:today|tomorrow|tonight)\b|\d{4}-\d{2}-\d{2}")


def _clock_answer(key):
    """Only accept a clock and an optional day as an answer or correction."""
    if _INDIRECT.search(key):
        return False
    try:
        normalized = normalize_clock(key)
    except ValueError:
        return False
    tail = _WEEKDAY.sub(" ", normalized)
    tail = re.sub(r"明天|今天|后天|明早|明晚|今晚|\b(?:today|tomorrow|tonight|at|on|for|please)\b", " ", tail)
    return bool(re.fullmatch(
        r"(?:就|定|在|设在|就定在|就设在)?(?:早上|早晨|早|上午|下午|傍晚|晚上|晚|中午|凌晨)?"
        r"(?:[零〇一二两三四五六七八九十\d]+点(?:半|钟|一刻|三刻|[零〇一二两三四五六七八九十\d]+分?)?|\d{1,2}:\d\d)"
        r"(?:[ap]\.?m\.?)?(?:就行|好了)?", re.sub(r"[\s,，]", "", tail)))


CLOCK_PROMPTS = {"zh-CN": "想让我几点提醒你？", "en-US": "What time, including A M or P M?"}
DURATION_PROMPTS = {"zh-CN": "要计时多久呀？", "en-US": "How long shall I set it for?"}
PAST_PROMPTS = {"zh-CN": "这个时间已经过了。改到明天同一时间，还是另选一个时间？",
                "en-US": "That's already passed. Same time tomorrow, or another time?"}
LEAD_PROMPTS = {"zh-CN": "提前多久？也可以说准点。", "en-US": "How early? You can also say on time."}
RETRY_PROMPTS = {"zh-CN": "只说几点就好，比如晚上八点。", "en-US": "Just the time, like eight P M."}
CLOCK_REPAIR_PROMPTS = (DURATION_PROMPTS, PAST_PROMPTS, LEAD_PROMPTS, RETRY_PROMPTS)


def _time_reply(text):
    key = _spoken(text)
    key = re.sub(r"(?<=\d)：(?=\d)", ":", key)
    key = re.sub(r"^(?:就是|我刚才说的是|我的意思是|我说的是|我说|定到|请定在|请设在)[,， ]*", "", key)
    return re.sub(r"^(?:(?:我说的是|我说|就|帮我|给我|(?:设置?|定|设定)(?:在|到|为|成)|时间是|那就|嗯|是|"
                  r"it's |make it |i meant |set it (?:for |at )?)[,， ]*)+", "", key)


class TimeQuestion:
    """One clarification or one unscheduled proposal, scoped to the current voice turn."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.request = None
        self.retries = 0
        self.context = ""
        self.draft = None
        self.issue = None
        self.language = None
        self.proposal = self.prompt = self.control_id = self.ready_at = None
        self.phase = None

    def propose(self, timer, language, zone):
        self.clear()
        self.proposal = dict(timer)
        self.language = language
        self.prompt = reminder_readback(timer, language=language, zone=zone)
        self.phase = "rendering"
        return self.prompt

    def bind_control(self, phrase, control_id):
        if self.proposal is not None or self.request is not None:
            if self.phase == "rendering" and phrase == self.prompt:
                self.control_id = control_id
            else:
                self.clear()

    def queued(self, control_id):
        if self.phase == "rendering" and control_id and control_id == self.control_id:
            self.phase = "queued"
            return True
        return False

    def observe(self, kind, now):
        """Wait for the device to finish the readback, not just the TTS job."""
        if self.proposal is None and self.request is None:
            return False
        if kind in ("robot_speech_cancelled", "speech_start_timeout", "audio_error", "speech_error",
                    "stale_speech_cancelled", "reminder_due", "alarm_stopped", "double_tap", "wake_event"):
            self.clear()
        elif kind == "robot_speech_started":
            if self.phase == "queued":
                self.phase = "speaking"
            elif self.phase == "ready":
                self.clear()
        elif kind == "robot_speech_finished" and self.phase == "speaking":
            self.phase = "ready"
            self.ready_at = now
            if self.request:
                self.request = (self.request[0], now)
            return True
        return False

    def respond(self, text, now):
        """Consume at most once, before any write. Another duration needs its own approval."""
        timer = self.proposal
        key = _spoken(text)
        if self.is_echo(text):
            return "wait", None
        if timer is None:
            if self.request and _DECLINE.fullmatch(key):
                self.clear()
                return "decline", None
            if self.draft and self.waiting_clock(now):
                corrected = self._repair(key)
                if corrected:
                    return corrected
            return "parse", text
        if _DECLINE.fullmatch(key):
            self.clear()
            return "decline", None
        if _CONFIRM.fullmatch(key) and not re.search(r"[吗么]\s*[。！!]?\s*$|[?？]\s*$", text):
            if self.phase != "ready":
                return "wait", None
            ready_at = self.ready_at
            self.clear()
            # The normal 10 s microphone timeout closes the turn. Allow a
            # final utterance that has already been captured to finish decoding.
            if (not 0 <= (now-ready_at).total_seconds() <= 25 or
                    ("due_utc" in timer and timer["due_utc"] <= now.timestamp())):
                return "expired", None
            return "confirm", timer
        updated = _CHANGE.sub("", key, count=1)
        # The ASR may split "set an alarm at 5" and "remind me to call Mum".
        # A changed event always needs its own fresh readback and confirmation.
        if (re.match(r"^(?:(?:请|帮我|记得|到时候)*(?:提醒(?:一下|下)?我|通知我)|remind me (?:to|about) )", updated)
                and not (_INDIRECT.search(updated) or _REPEAT.search(updated) or has_clock(updated)
                         or _NAMED_DAY.search(updated) or _WEEKDAY.search(updated)
                         or voice._DURATION.search(voice._normalize_halves(updated))
                         or re.search(r"提前|之前|之后|过会|稍后|\b(?:before|later|after)\b", updated))):
            label = event_label(updated, language=self.language)
            if label:
                self.clear()
                return "amend_event", _with_event(timer, label)
        if "target_utc" in timer:
            # A pause can split a plan, its lead and the request to remind into
            # separate ASR turns. A request alone must not cancel a queued readback.
            polite = r"(?:请|你|帮我|给我|记得|别忘了|到时候)*"
            request = (rf"(?:{polite}(?:提醒|通知|叫|喊)(?:一下|下)?我?(?:一下|下)?"
                       r"|(?:please )?(?:remind me|notify me|let me know)\b)")
            fragment = voice._normalize_halves(updated)
            amount = re.sub(rf"^{request}[，, ]*|[，, ]*{request}$", "", fragment)
            has_request = amount != fragment
            lead = re.fullmatch(rf"(?P<early>{polite}提前\s*)?(?P<amount>{voice._COMPOUND_DURATION})"
                                r"(?P<before>\s*(?:之?前|before(?:hand)?|early|earlier|in advance|ahead of time))?", amount)
            if (has_request and not amount) or (lead and (has_request or lead["early"] or lead["before"])):
                if self.ready_at is not None and not 0 <= (now - self.ready_at).total_seconds() <= 25:
                    self.clear()
                    return "expired", None
                try:
                    due = timer["target_utc"] - voice._duration(lead["amount"]) if lead else timer["due_utc"]
                except ValueError:
                    self.clear()
                    return "expired", None
                if due <= now.timestamp():
                    self.clear()
                    return "expired", None
                if due == timer["due_utc"]:
                    return "wait", None
                self.clear()
                return "amend_lead", dict(timer, due_utc=due)
        self.clear()
        self.request = ("due_utc" in timer, now)
        corrected = self.take(updated, now)
        if corrected != updated:
            if "due_utc" in timer:
                return "amend_clock", (corrected, timer)
            return "parse", corrected
        return "parse", text

    def is_echo(self, text):
        if not self.prompt:
            return False
        def compact(value):
            return re.sub(r"[\W_]", "", value.casefold())
        heard = compact(text)
        return bool(heard and (heard == compact(self.prompt) or (
            self.proposal and has_clock(text.casefold()) and
            re.search(r"提醒你.*确认吗$|shallisetit$|shallistartit$", heard))))

    def _repair(self, key):
        """A correction can only produce a new readback, never a confirmation."""
        changed = _CHANGE.sub("", key, count=1).strip("，, ")
        if self.issue == "missing_reminder_lead_time":
            answer = voice._normalize_halves(changed)
            if re.fullmatch(r"(?:不用提前|不提前|准点|按时|到时候|正点)(?:提醒我)?|on time|at the time", answer):
                return "amend_lead", dict(self.draft)
            lead = re.fullmatch(rf"(?:提前)?\s*({voice._COMPOUND_DURATION})\s*(?:提醒我(?:一下)?|early|before)?", answer)
            if lead:
                try:
                    due = self.draft["target_utc"] - voice._duration(lead[1])
                except ValueError:
                    return None
                return "amend_lead", dict(self.draft, due_utc=due)
        if re.fullmatch(r"(?:明天|后天)(?:同一时间|这个时间|这个点|同样的时间)?|(?:same time )?tomorrow(?: at the same time)?", changed):
            return "amend_day", (2 if changed.startswith("后天") else 1, self.draft)
        if _clock_answer(_time_reply(changed)):
            return "amend_clock", (as_reminder(_time_reply(changed)), self.draft)
        return None

    def ask(self, text, now, language):
        key = _command(_spoken(_schedule_text(text)))
        self.clear()
        if (_chat_schedule(text) and not has_clock(_spoken(text)) and
                not re.search(r"或者?|还是|\bor\b|每天|\bevery\b", key)):
            context = voice.split_wake_word(text)[1].strip(" ,.!?，。！？")
            return self.ask_clock(now, language, context)
        # An ambiguous date, recurring request or invalid clock needs a full
        # restatement. Never silently change it into today's one-off reminder.
        plain = re.fullmatch(
            r"(?:设置?|设定|定|开|启动)?(?:一个|个)?(?:闹钟|计时器|倒计时|计时|定时器|定时|提醒我?)|叫醒?我|"
            r"(?:set|start|create) (?:me )?(?:an? |my |the )?(?:alarm|timer|countdown|reminder)|wake me(?: up)?|remind me", key)
        bare_hour = re.fullmatch(rf"(?:set an alarm|wake me(?: up)?|remind me) (?:at |for )?"
                                 rf"(?:{voice._NUMBER})(?:[ -]{voice._NUMBER})?(?: o'clock)?", key)
        direct = is_direct_alarm(text) and not _REPEAT.search(key)
        if not plain and not bare_hour and not direct and not (
                is_alarm_request(text) and not _REPEAT.search(key) and
                not re.search(r"[\d点]|提前|分钟|小时|闹钟.{1,}|\b(?:before|in|early|or|every|at|for)\b", key)
                and (voice._REMINDER_WORDS.search(key) or _WEEKDAY.search(key))):
            return None
        alarm = direct or bool(re.search(r"闹钟|提醒|叫我|叫醒我|alarm|remind|wake me", key))
        if alarm:
            context = key if not plain and not bare_hour and not has_clock(key) else ""
            return self.ask_clock(now, language, context)
        self.request = (False, now)
        self.phase = "rendering"
        self.language = "zh-CN" if language.startswith("zh") else "en-US"
        self.prompt = DURATION_PROMPTS[self.language]
        return self.prompt

    def ask_clock(self, now, language, context, retries=0, *, draft=None, issue=None):
        self.clear()
        self.context, self.retries = context, retries
        self.draft, self.issue = draft, issue
        self.request = (True, now)
        self.phase = "rendering"
        self.language = "zh-CN" if language.startswith("zh") else "en-US"
        prompts = (RETRY_PROMPTS if retries else CLOCK_PROMPTS)
        if issue == "reminder_must_be_in_future" and not retries:
            prompts = PAST_PROMPTS
        if issue == "missing_reminder_lead_time":
            prompts = LEAD_PROMPTS
        self.prompt = prompts[self.language]
        return self.prompt

    def waiting_clock(self, now):
        if self.request and self.request[0] and 0 <= (now-self.request[1]).total_seconds() <= 60:
            return self.context, self.language, self.retries, self.draft, self.issue
        return None

    def take(self, text, now):
        request, context, draft = self.request, self.context, self.draft
        if not request:
            return text
        self.clear()
        if not 0 <= (now-request[1]).total_seconds() <= 60:
            return text
        key = _time_reply(text)
        if not request[0] or (not context and not draft and
                              re.search(r"^(?:in )|(?:以后|之后|后)$", key)):
            duration = _duration_answer(key)
            if duration:
                return duration
        if request[0]:
            if _clock_answer(key):
                if context:
                    if _NAMED_DAY.search(key) or _WEEKDAY.search(key):
                        context = _WEEKDAY.sub(" ", re.sub(r"明天|今天|后天|明早|明晚|今晚|\b(?:today|tomorrow|tonight)\b", "", context))
                    return context + " " + key
                return "设置闹钟" + key if re.search(r"[\u3400-\u9fff]", key) else "set an alarm for " + key
            if (has_clock(key) and not (_INDIRECT.search(key) or _REPEAT.search(key)
                    or is_alarm_request(key) or parse_reminder_control(key)) and
                    re.match(r"^(?:明|今|后天|下周|周|早|上|下|中|晚|凌晨|\d|[一二两三四五六七八九十]|at |for )", key)):
                return as_reminder(key)
        return text


def amend_clock(text, previous, *, now, zone):
    """For a bare correction like 'make it 9 am', keep the appointment day and lead."""
    if not (_NAMED_DAY.search(text) or _WEEKDAY.search(text)):
        previous_day = datetime.fromtimestamp(previous["target_utc"], ZoneInfo(zone)).date()
        # _spoken strips spaces after Chinese. Keep the year out of the minute field.
        text += f", {previous_day.isoformat()}"
    changed = parse_timer(text, now=now, zone=zone)
    if not changed or "target_utc" not in changed:
        raise ValueError("missing_reminder_time")
    target = changed["target_utc"]
    due = target - (previous["target_utc"] - previous["due_utc"])
    if due <= now.timestamp():
        raise ValueError("reminder_must_be_in_future")
    return dict(previous, target_utc=target, due_utc=due)


def amend_day(days, previous, *, now, zone):
    tz = ZoneInfo(zone) if isinstance(zone, str) else zone
    clock = datetime.fromtimestamp(previous["target_utc"], tz)
    day = now.astimezone(tz).date() + timedelta(days=days)
    return amend_clock(f"set an alarm for {clock:%H:%M}, {day.isoformat()}", previous, now=now, zone=tz)
