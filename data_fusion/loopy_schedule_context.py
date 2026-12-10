"""Recognize personal plans spoken in conversation, without creating reminders."""

import re

from .loopy_spoken_clock import normalize_clock


_EXCLUDE = re.compile(
    r"昨天|前天|上(?:个)?(?:周|星期|礼拜|月)|上次|过去|原来|之前有|结束了|开完|开过|错过|已经|刚刚|刚才|"
    r"取消|不去|不参加|不开|没有|没了|别提醒|不必|不想|不打算|不是|假设|听说|比如|举例|也许|要是|可能|"
    r"你觉得|是不是|知不知道|什么是|为什么|几点[钟吗呢]?|有没有|[他她你它]|(?:朋友|同事|同学|老师|老板)(?:周|明|今|早|晚|有|要)|"
    r"\b(?:yesterday|last|was|were|had|missed|finished|already|ago|used to|might|maybe|might not|"
    r"possibly|probably|perhaps|could be|suppose|imagine|would|example|cancelled|canceled|won't|can't|"
    r"he|she|their|his|her|they|someone|my friend|my colleague|you|do i|did i|can i|should i|what|when|why)\b")
_EVENT = re.compile(
    r"会议|开(?:个)?会|有(?:个|一[个场])?会|组会|早会|例会|面试|见面|约会|预约|出发|航班|火车|上课|有课|"
    r"考试|演讲|课题汇报|答辩|讲座|交作业|交报告|截止|吃药|喝水|起床|叫醒|看医生|打电话|"
    r"\b(?:meeting|appointment|class|lecture|call|exam|interview|deadline|flight|train|presentation|"
    r"conference|reservation|catch up|standup|workshop|session|wake up|get up|take my medication)\b")
_PLAN = re.compile(
    r"我(?:们)?[^，。！？,!?]{0,30}(?:得|要|需要|打算|计划|准备|约了|有个|有一[场个节次]|去|出门)|"
    r"(?:点(?:半|钟|[零一二两三四五六七八九十\d]+分?)?|:\d\d)(?:我|我们)?(?:要|得|需要|准备|想)?去|"
    r"\b(?:i(?:'ve got| have| need to| must| should| will|'ll|'m going to|'m planning to|'m due to| am going to)"
    r"|we (?:have|need to|must|will)|my .{1,35}(?:starts|is due|begins|is at))\b")
_DATE = re.compile(
    r"明天|今天|后天|明早|明晚|今晚|今早|(?:周|星期|礼拜)[一二三四五六日天1-7]|"
    r"[一二三四五六七八九十\d]+[月号日]|\b(?:today|tomorrow|tonight|(?:mon|tues|wednes|thurs|fri|satur|sun)day)\b")
_CLOCK = re.compile(
    r"(?<![有差一])(?:[零〇一二两三四五六七八九十\d]+点)|\d{1,2}:\d\d|"
    r"\d\s*[ap]\.?\s*m\b|\b(?:noon|midnight|midday|[ap]\.?\s*m|o'clock|"
    r"at (?:half |quarter |a quarter )?(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve))\b")
_LATER = re.compile(r"(?:分钟|小时|秒钟?)[以之]?后|\bin .{1,30} (?:minutes?|hours?|seconds?)\b")
_PROMPT = re.compile(r"提醒|叫一下我|叫我|喊我|通知我|叫醒我|到时叫|闹钟|闹铃|"
                     r"\b(?:alarm|reminder|remind|notify|alert me|let me know|wake me)\b")


def has_clock(key):
    if _CLOCK.search(key):
        return True
    if not re.search(r"\b(?:past|quarter|morning|afternoon|evening|tonight|night)\b", key):
        return False
    try:
        return bool(_CLOCK.search(normalize_clock(key)))
    except ValueError:
        return False


def conversational_schedule(key, *, question=False):
    """Only hands candidates to the usual calendar + explicit confirmation path."""
    if not key or _EXCLUDE.search(key):
        return False
    cue = _PROMPT.search(key)
    if question and not cue:
        return False
    event = _EVENT.search(key)
    planned = event or _PLAN.search(key)
    timed = has_clock(key) or _LATER.search(key)
    if cue:
        return bool(timed or _DATE.search(key) or planned)
    if not planned:
        return False
    if timed:
        return True
    return bool(_DATE.search(key) and event)


def as_reminder(key):
    """Keep the original time/lead tokens for the common deterministic parser."""
    zh = bool(re.search(r"[\u3400-\u9fff]", key))
    if zh:
        return "提醒我" + key
    return "remind me " + key
