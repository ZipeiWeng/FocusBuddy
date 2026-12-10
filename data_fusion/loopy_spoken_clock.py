"""Normalize English clock expressions after intent recognition, before calendar parsing."""

import re

from . import loopy_voice as voice


_WORDS = "|".join(voice._EN_NUMBER)
_ATOM = rf"(?:{_WORDS}|oh|o(?![’' ]?clock)|\d+)"
_CLOCK = re.compile(
    rf"(?<![\w:.])(?:(?P<offset>half|(?:a )?quarter)\s+(?P<direction>past|to)\s+)?"
    rf"(?P<number>noon|midnight|midday|\d+\s*[:.]\s*\d+|{_ATOM}(?:[ -]+{_ATOM})*)"
    r"(?P<oclock>\s+o[’' ]?clock)?(?:\s*(?P<period>[ap]\.?\s*m\.?))?(?!\w)", re.I)
_PART = r"(?P<part>morning|afternoon|evening|tonight|night)"
_BEFORE = re.compile(rf"\b(?P<this>this\s+)?{_PART}[ ,]*(?:at\s+)?$", re.I)
_AFTER = re.compile(rf"^\s+(?:(?:in the|at)\s+)?(?P<day>tomorrow\s+|this\s+)?{_PART}\b", re.I)
_UNIT = re.compile(r"^\s*[- ]?(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?)\b", re.I)
_DATE = re.compile(rf"\b(?:{voice._MONTH_PATTERN}|on the|the)\s+$", re.I)
_MONTH_AFTER = re.compile(rf"^\s+(?:of\s+)?(?:{voice._MONTH_PATTERN})\b", re.I)
_ISO = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def _clock_parts(raw, marked):
    """Consume the entire numeric phrase, never just the last word before AM/PM."""
    if raw in ("noon", "midday", "midnight"):
        return 12, 0, "am" if raw == "midnight" else "pm"
    if ":" in raw or "." in raw:
        hour, minute = re.split(r"\s*[:.]\s*", raw)
        if len(hour) > 2 or len(minute) != 2:
            raise ValueError("invalid_reminder_time")
        return int(hour), int(minute), None
    words = re.split("[ -]+", raw)
    first = words.pop(0)
    if first in {"o", "oh"}:
        raise ValueError("ambiguous_reminder_time")
    if first.isdigit() and len(first) in (3, 4) and not words:
        if not marked:
            return None
        return int(first[:-2]), int(first[-2:]), None
    hour = int(voice._amount(first))
    if first == "twenty" and words and words[0] in ("one", "two", "three"):
        hour += int(voice._amount(words.pop(0)))
    if len(words) == 2 and words[0] in ("o", "oh", "zero", "0"):
        minute = int(voice._amount(words[1])) if words[1] not in ("o", "oh") else 0
        if minute > 9:
            raise ValueError("invalid_reminder_time")
    elif len(words) == 2 and words[0] in voice._EN_TENS.split("|") and words[1] in voice._EN_ONES.split("|"):
        minute = int(voice._amount(" ".join(words)))
    elif len(words) == 1 and words[0] not in ("oh", "o"):
        minute = int(voice._amount(words[0]))
    elif words:
        raise ValueError("ambiguous_reminder_time")
    else:
        minute = 0
    if not marked and 1 <= hour <= 12:
        return None
    return hour, minute, None


def normalize_clock(key: str) -> str:
    """Preserve dates, lead times and durations. Leave a bare 12-hour time for clarification."""
    # Keep the weekday intact when moving a separated day part next to its time.
    key = re.sub(r"\b(at [\w:.' -]{1,28}?) (on (?:this |next )?(?:mon|tues|wednes|thurs|fri|satur|sun)day) "
                 r"(morning|afternoon|evening)\b", r"\1 \3 \2", key, flags=re.I)
    # Mask ISO dates so a calendar number cannot become a clock or swallow one.
    masked = _ISO.sub(lambda m: "#" * len(m[0]), key)
    replacement = None
    for match in _CLOCK.finditer(masked):
        left, right = masked[:match.start()], masked[match.end():]
        if _UNIT.match(right) or _DATE.search(left) or _MONTH_AFTER.match(right):
            continue
        before = _BEFORE.search(left)
        after = _AFTER.match(right)
        periods = set()
        if match["period"]:
            periods.add(match["period"][0].lower() + "m")
        for side in (before, after):
            if side:
                periods.add("am" if side["part"].lower() == "morning" else "pm")
        raw = match["number"].lower()
        if not (periods or match["oclock"] or match["offset"] or ":" in raw or not left.strip() or
                raw in ("noon", "midday", "midnight") or
                re.search(r"\b(?:at|for|alarm|wake me(?: up)?|remind me|tomorrow|today)\s+$", left, re.I)):
            continue
        parsed = _clock_parts(raw, bool(periods))
        if parsed is None:
            continue
        hour, minute, implied = parsed
        if implied:
            periods.add(implied)
        if len(periods) > 1 or replacement:
            raise ValueError("ambiguous_reminder_time")
        if not match["period"] and 13 <= hour <= 23 and periods == {"pm"}:
            hour -= 12
        if hour > 23 or minute > 59 or (periods and not 1 <= hour <= 12):
            raise ValueError("invalid_reminder_time")
        if match["offset"] or match["oclock"]:
            if minute:
                raise ValueError("ambiguous_reminder_time")
            if match["offset"]:
                minute = 30 if match["offset"].lower() == "half" else 15
                if match["direction"].lower() == "to":
                    hour = ((hour - 1) % 12 or 12) if periods else (hour - 1) % 24
                    minute = 60 - minute
                    if hour == 11 and periods:
                        periods = {"pm" if "am" in periods else "am"}
        start, end = match.span()
        day = ""
        if before:
            start = before.start()
            if before["this"] or before["part"].lower() == "tonight":
                day = "today "
        if after:
            end += after.end()
            if after["day"] or after["part"].lower() == "tonight":
                day = "tomorrow " if (after["day"] or "").lower().startswith("tomorrow") else "today "
        time = f"{hour}:{minute:02d} {next(iter(periods))}" if periods else f"{hour:02d}:{minute:02d}"
        replacement = (start, end, day + time)
    if not replacement:
        return key
    start, end, time = replacement
    return key[:start] + time + key[end:]
