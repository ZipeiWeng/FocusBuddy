"""Extract a short event from an already parsed reminder, without scheduling it."""
import re

from . import loopy_voice as voice
from .loopy_spoken_clock import normalize_clock


_PUNCT = " ,.!?;:，。！？，：；、"
_ZH_DAY = re.compile(
    r"今天|明天|后天|明晚|明早|今晚|今早|(?:本|这|下)?(?:星期|礼拜|周)[一二三四五六日天1-7]"
    r"|(?:[零〇一二两三四五六七八九十\d]+[年月]){0,2}[零〇一二两三四五六七八九十\d]+[日号]")
_ZH_PERIOD = r"(?:早上|早晨|上午|下午|傍晚|晚上|夜里|中午|凌晨|晚|早)"
_ZH_CLOCK = re.compile(
    rf"{_ZH_PERIOD}?(?:[零〇一二两三四五六七八九十\d]+点(?:半|一刻|三刻|钟|[零〇一二两三四五六七八九十\d]+(?:分钟?)?)?(?:[ap]\.?m\.?)?"
    r"|\d{1,2}(?::\d{2})?[ap]\.?m\.?|\d{1,2}:\d{2})", re.I)
_ZH_SET_REMINDER = re.compile(
    r"^(?:请你?|麻烦你?|帮我|给我|我想要?|我要|我需要|记得|记住|你能不能|你可以)*"
    r"(?:设置|设定|设|定|订|添加|加|创建|安排)(?:一个|个)?(.*?)的?提醒(?:好吗|可以吗|吧)?$")
_ZH_TRAILING_REQUEST = re.compile(
    r"[,，。]?(?:请|麻烦|你|帮我|给我|(?:别|不要)忘记?了?|记得|记住|到时(?:候)?|提前)*"
    r"(?:(?:设置?|定|加)(?:一个|个)?)?(?:提醒|提个醒|通知|叫|喊)(?:一下|下)?我?(?:一下|下)?(?:好吗|可以吗|吧|哦|啊)?$")
_ZH_ALARM = re.compile(
    r"(^|[，,。])(?:请你?|麻烦你?|帮我|给我|我想要?|我要|我需要|你?能不能|你?可以|你能|把|在|到|记得)*"
    r"(?:设置|设定|设|定|订|添加|加|创建|安排|开|调|来)?(?:一下|下)?(?:一个|个)?(?:在|到)?的?闹[钟铃]"
    r"[，,。]*(?:(?:设置?|设定|定|调)?(?:到|在|成|为))?[，,。]*(?:记得|到时(?:候)?)?(?:(?:提醒|通知)(?:一下|下)?我)?")
_DURATION = re.compile(voice._COMPOUND_DURATION, re.I)
_EN_DAY = re.compile(
    r"\b(?:(?:on|this|next) )?(?:today|tonight|(?:the )?day after tomorrow|tomorrow|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I)
_EN_CLOCK = re.compile(
    rf"\b(?:at |for )?{voice._NUMBER}(?:[: ]{voice._NUMBER})? *(?:[ap]\.? *m\b\.?|o['’]clock\b)"
    rf"|\b(?:at |for )?\d{{1,2}}:\d{{2}}\b|\bat {voice._NUMBER}(?: {voice._NUMBER})?\b", re.I)
_EN_EVENT = re.compile(r"\b(?:meeting|appointment|interview|class|exam|lecture|call|flight|conference|deadline|lesson|session)\b$", re.I)
_EN_REQUEST = re.compile(
    r"\b(?:remind me|notify me|(?:(?:set|create|make|add|schedule|give)(?: me)?(?: up)? )?"
    r"(?:an? |my |the )?(?:reminder|alarm(?: clock)?)(?: for me)?(?: to go off)?)\b", re.I)
_EN_PREFIX = re.compile(
    r"^(?:(?:(?:can|could|would|will) you|(?:can|could|may) i(?: (?:have|get))?|please|help me|i have|i['’]ve got|"
    r"(?:i (?:want|need|would like)|i['’]d like)(?: you)?|to|before|ahead of|about|at|for|my|the|an?)\b[ ,]*)+", re.I)


def _without_zh_times(text):
    text = re.sub(r"\s+", "", text)
    text = _ZH_CLOCK.sub("", _ZH_DAY.sub("", text))
    text = _DURATION.sub("", voice._ZH_RELATIVE.sub("", text))
    text = re.sub(r"(?:开始)?(?:之|以)?前(?=提醒|叫我|通知我)|提前", "", text)
    return re.sub(r"[,，。](?:请)?(?:在)?(?:开会|会议|活动)(?=提醒|叫我|通知我)", "", text).strip(_PUNCT)


def _zh_event(text):
    text = _without_zh_times(text)
    # Keep the purpose on either side of an alarm after removing its clock.
    text = _ZH_ALARM.sub(r"\1提醒我", text, count=1)
    text = re.sub(r"闹[钟铃]$", "提醒", text)
    named = _ZH_SET_REMINDER.fullmatch(text)
    if named:
        parts = [named[1]]
    else:
        text = _ZH_TRAILING_REQUEST.sub("提醒我", text)
        parts = re.split(r"(?:提醒|通知)(?:一下|下)?我|叫醒我|叫我", text, maxsplit=1)
        if len(parts) < 2:
            return ""
    for part in reversed(parts):
        part = part.strip(_PUNCT)
        part = re.sub(r"^(?:请你?|麻烦你?|你?能不能|你?可以|你能|帮我|给我|记得|到时(?:候)?|在|我有|我要|我得|我|有|一个|一场|个|的|去|要|一下)+", "", part)
        part = re.sub(r"(?:一下|好吗|可以吗|好不好|吗|吧|哦|呀|啊|[,，](?:请|帮我|记得|我想)|在)$", "", part).strip(_PUNCT)
        if not part or re.search(r"闹钟|计时|定时|叫醒|起床|提醒", part):
            continue
        if re.fullmatch(r"(?:早上|下午|晚上|之后|以后|之前|以前|钟|到时|到时候|一下|能不能|可以吗|这件事|那个)", part):
            continue
        return "会议" if part == "会" else part
    return ""


def _without_en_times(text):
    try:
        text = normalize_clock(text)
    except ValueError:
        # Scheduling handles invalid/ambiguous clocks. Never use them as labels.
        return ""
    for pattern in (voice._EN_MONTH_DAY, voice._EN_DAY_MONTH, voice._EN_DAY, _EN_DAY, _EN_CLOCK):
        text = pattern.sub(" ", text)
    text = re.sub(r"\b(?:in the |this )?(?:morning|afternoon|evening|noon|midnight)\b", " ", text, flags=re.I)
    text = _DURATION.sub(" ", voice._EN_RELATIVE.sub(" ", text))
    return re.sub(r"\s+", " ", text)


def _en_event(text):
    text = _without_en_times(text)
    parts = _EN_REQUEST.split(re.sub(r"\blet me know\b", "remind me", text, flags=re.I))
    if len(parts) < 2:
        return ""
    for part in reversed(parts):
        part = part.strip(_PUNCT)
        part = _EN_PREFIX.sub("", part)
        part = re.sub(r"(?:[ ,]+(?:please|before|beforehand|earlier|early|in advance|in|on|at|and|can you|could you))+$", "", part, flags=re.I)
        if not part or re.search(r"\b(?:alarm|timer|countdown|wake me|reminder)\b", part, re.I):
            continue
        if re.fullmatch(r"beforehand|earlier|early|in advance|in|on(?: the)?|at|it(?: starts| begins)?|that|then|me|wake up|go off", part, re.I):
            continue
        return part.strip(_PUNCT)
    return ""


def _label_source(text):
    _, text = voice.split_wake_word(text)
    text = text.replace("：", ":")
    return voice._ISO_DAY.sub(" ", voice._normalize_halves(text))


def _firmware_label(label):
    return label.encode("utf-8")[:127].decode("utf-8", errors="ignore").strip(_PUNCT)


def event_label(text: str, *, language: str) -> str:
    """Return the event alone, within the ESP32's 127-byte UTF-8 label limit."""
    text = _label_source(text)
    return _firmware_label(_zh_event(text) if language.startswith("zh") else _en_event(text))


def _zh_chat_label(text):
    if re.search(r"[?？]", text):
        return ""
    text = _without_zh_times(text)
    text = re.sub(r"^(?:(?:对了|哦对了?|哦|嗯|顺便说一下|差点忘了|我突然想起来|我[跟和]你说)[,，。]*)+", "", text)
    # A trailing lead-time request describes when to notify, not what to say.
    text = _ZH_TRAILING_REQUEST.sub("", text).strip(_PUNCT)
    if re.search(r"不(?:用|要|确定|想|会|去|开)|没有|取消|可能|也许|如果|假如|闹钟|计时|吗", text):
        return ""
    label = re.sub(r"^(?:(?:我们?|的|还(?=要|有|得)|就|在|是|有(?:一?[个场节门次])?|得|要|必须|需要|"
                   r"准备|打算|计划|安排了?|预约了?|约了|一[个场节门次])[，,]*)+", "", text)
    label = re.sub(r"(?:开始|就开始|提前|在|了|啦|呢|啊|哦)+$", "", label).strip(_PUNCT)
    if label in ("会", "课"):
        return "会议" if label == "会" else "上课"
    if (len(label) < 2 or re.search(r"[，,。；;]|什么|怎么|几点|某个|那个|这件事", label)
            or re.fullmatch(r"(?:去|做|处理)?(?:一?[点件些]|重要的?)?(?:事(?:情|儿)?|活动|安排|计划|空|东西|任务)(?:要做|要处理)?|"
                            r"(?:去|做)?一下|到时候|时间|早上|上午|下午|晚上|明天|之前|之后", label)):
        return ""
    return label


def _en_chat_label(text):
    if "?" in text:
        return ""
    text = _without_en_times(text).strip(_PUNCT)
    text = re.sub(r"^(?:(?:by the way|oh|actually|well|just remembered)[, ]+)+", "", text, flags=re.I)
    text = re.sub(r"[, ]*(?:(?:please|could you|can you|and) )?(?:remind me|notify me|let me know)\b.*$", "", text, flags=re.I)
    if re.search(r"\b(?:not|don't|cancel|maybe|might|if|what|when|alarm|timer|no plans)\b", text, re.I):
        return ""
    label = re.sub(r"^(?:(?:i|we) (?:have(?: to)?|need to|must|should|will|plan to)|"
                   r"(?:i|we)(?:['’](?:m|re)| am| are) (?:going|planning|due) to|"
                   r"(?:i|we)['’](?:ve got(?: to)?|ll)|my|our|the)\b[ ,]*", "", text, flags=re.I)
    label = re.sub(r"^(?:an?|the|my)\s+", "", label, flags=re.I)
    label = re.sub(r"(?:[ ,]+(?:starts?|begins?|is(?: scheduled| due)?|early|beforehand|in advance|at|for|on))+$", "", label, flags=re.I)
    label = label.strip(_PUNCT)
    if (len(label) < 2 or re.search(r"[,;]|\b(?:something|anything|stuff|things?|busy|free|plans?)\b", label, re.I)
            or re.fullmatch(r"(?:do |go to )?(?:it|this|that)|then|there|here|somewhere|an?|to|the|my|event", label, re.I)):
        return ""
    return label


def chat_event_label(text: str, language: str) -> str:
    """Name a possible event in a schedule statement. The caller validates the time and intent."""
    text = _label_source(text)
    return _firmware_label(_zh_chat_label(text) if language.startswith("zh") else _en_chat_label(text))


def event_message(label: str, lead_seconds: int, language: str) -> str:
    """Read an event in the user's perspective, with the actual lead time."""
    label = label.strip(_PUNCT)
    if not label:
        return ""
    ahead = voice.spoken_duration(lead_seconds, language) if lead_seconds > 0 else ""
    if language.startswith("zh"):
        if re.search(r"会议|组会|例会|面试|考试|讲座|课程|预约", label):
            return f"{ahead}后有{label}，别忘了哦！" if ahead else f"{label}的时间到了！"
        return f"{ahead}后记得{label}哦！" if ahead else f"该{label}啦！"
    spoken = re.sub(r"\bmy\b", "your", label, flags=re.I)
    if _EN_EVENT.search(spoken):
        return f"Your {spoken} is in {ahead}." if ahead else f"It's time for your {spoken}."
    return f"In {ahead}, remember to {spoken}." if ahead else f"It's time to {spoken}."
