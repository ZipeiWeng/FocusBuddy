"""Filter transient absence before sending Loopy a sleep or return transition."""

from collections import deque
import math
import time


class PresenceDebouncer:
    """Only consecutive fresh absence can put Loopy to sleep.

    During the grace period the result is unknown, so a person who stepped
    out briefly cannot receive a warning, a question, or a return greeting.
    Pass the camera evidence ID when polling more often than new frames arrive.
    """

    def __init__(self, *, delay_seconds=5., max_gap_seconds=4.):
        if not all(type(v) in (int, float) and math.isfinite(v) and v > 0
                   for v in (delay_seconds, max_gap_seconds)):
            raise ValueError("invalid presence timing")
        self._delay = delay_seconds
        self._max_gap = max_gap_seconds
        self.reset()

    def reset(self):
        self._first_absent = self._last_sample = None
        self._frames = deque(maxlen=64)

    def observe(self, presence, *, now=None, sample_id=None):
        """Use monotonic seconds. Missing evidence or a sampling gap breaks the run."""
        if presence != "absent":
            self.reset()
            return "present" if presence == "present" else "unknown"
        now = time.monotonic() if now is None else now
        if type(now) not in (int, float) or not math.isfinite(now):
            self.reset()
            return "unknown"
        if self._last_sample is not None and not 0 <= now - self._last_sample <= self._max_gap:
            self._first_absent = self._last_sample = None
        if sample_id is None or sample_id not in self._frames:
            if sample_id is not None:
                self._frames.append(sample_id)
            if self._first_absent is None:
                self._first_absent = now
            self._last_sample = now
        if self._first_absent is not None and self._last_sample - self._first_absent > self._delay:
            return "absent"
        return "unknown"
