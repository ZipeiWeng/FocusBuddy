"""One camera-owning reader with a single replaceable latest-frame slot.

Capture/decode runs independently of inference. Skipped source frames are
shared by every model; models never get separate camera readers or queues.
Nothing in this module writes media, logs, or behavior history to disk. An
optional publication subscriber may enqueue explicitly enabled local recording.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable


class LatestFrameReader:
    """A single consumer receives each newest publication at most once.

    The worker exclusively owns opening, reading, reconnecting and releasing
    VideoCapture. Its latest slot holds only one packet. Every publication has
    a new dictionary and an owned frame copy; previously delivered packets are
    never modified. Cumulative failures and the latest failure metadata survive
    replacement by a recovered frame, so short disconnects remain observable.
    """

    def __init__(self, open_capture: Callable[[], Any], *, timestamp: Callable[[], str],
                 retry_seconds: float = 2.0, clock: Callable[[], float] = time.monotonic,
                 publication_sink: Callable[[dict[str, Any]], Any] | None = None):
        if not math.isfinite(retry_seconds) or retry_seconds <= 0:
            raise ValueError("retry_seconds must be positive and finite")
        if publication_sink is not None and not callable(publication_sink):
            raise ValueError("publication_sink must be callable or None")
        self._open_capture = open_capture
        self._timestamp = timestamp
        self._clock = clock
        self._retry_seconds = retry_seconds
        self._publication_sink = publication_sink
        self._sink_errors = 0
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._thread: threading.Thread | None = None
        self._done = False
        self._latest: dict[str, Any] | None = None
        self._sequence = 0
        self._source_frame_id = 0
        self._last_delivered = 0
        self._failures = 0
        self._last_failure: dict[str, Any] = {}

    def start(self) -> LatestFrameReader:
        with self._condition:
            if self._stop.is_set():
                raise RuntimeError("A closed camera reader cannot be restarted")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="FocusBuddyCameraReader", daemon=True)
                self._thread.start()
        return self

    def read(self, timeout: float = 0.1) -> dict[str, Any] | None:
        """Wait for a newer packet, returning None rather than replaying old data."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be nonnegative and finite")
        with self._condition:
            self._condition.wait_for(
                lambda: self._stop.is_set() or self._done or
                (self._latest is not None and self._latest["sequence"] > self._last_delivered),
                timeout=timeout,
            )
            if self._stop.is_set() or self._latest is None or self._latest["sequence"] <= self._last_delivered:
                return None
            self._last_delivered = self._latest["sequence"]
            return dict(self._latest)

    def close(self, timeout: float = 6.0) -> bool:
        """Signal stop and join boundedly; only the worker releases its capture.

        A backend stuck in read() may outlive this timeout. The caller receives
        False instead of racing a cross-thread release against a native read.
        Configure the capture backend's own read timeout to bound that case.
        """
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be nonnegative and finite")
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
            thread = self._thread
        if thread is None:
            return True
        if thread is threading.current_thread():
            return False
        thread.join(timeout)
        return not thread.is_alive()

    def _publish(self, frame: Any, error: str = "") -> None:
        stamp, received = self._timestamp(), self._clock()
        # A backend may reuse its buffer on its next read. Own these pixels
        # before publishing or returning to capture/decode.
        owned = frame.copy() if frame is not None else None
        with self._condition:
            if self._stop.is_set():
                return
            self._sequence += 1
            if owned is None:
                self._failures += 1
                self._last_failure = {
                    "last_failure_sequence": self._sequence,
                    "last_failure_timestamp_utc": stamp,
                    "last_failure_error": error,
                }
            else:
                self._source_frame_id += 1
            self._latest = {
                "frame": owned, "sequence": self._sequence,
                "source_frame_id": self._source_frame_id,
                "timestamp_utc": stamp, "received_monotonic": received,
                "camera_status": "CONNECTED" if owned is not None else "DISCONNECTED",
                "error": error, "camera_failures_total": self._failures,
                "publication_sink_errors": self._sink_errors,
                **self._last_failure,
            }
            packet = dict(self._latest)
            self._condition.notify_all()
        # Optional local recording subscribers only enqueue owned pixels. Never
        # invoke user code under the publication lock, and never treat storage
        # failures as camera failures/reconnects. None preserves no-media I/O.
        if self._publication_sink is not None:
            try:
                self._publication_sink(packet)
            except Exception:
                with self._condition:
                    self._sink_errors += 1
                    if self._latest is not None:
                        self._latest["publication_sink_errors"] = self._sink_errors

    @staticmethod
    def _release(capture: Any) -> None:
        if capture is not None:
            try:
                capture.release()
            except Exception:
                # A release exception must not prevent shutdown notification.
                pass

    def _run(self) -> None:
        capture = None
        try:
            while not self._stop.is_set():
                stage = "camera_open_failed" if capture is None else "camera_read_failed"
                try:
                    if capture is None:
                        capture = self._open_capture()
                        if capture is None or not capture.isOpened():
                            raise RuntimeError("camera_not_open")
                    # close() may have arrived while native open/isOpened was
                    # blocked. Do not begin another potentially blocking read.
                    if self._stop.is_set():
                        break
                    stage = "camera_read_failed"
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        self._publish(None, stage)
                    else:
                        self._publish(frame)
                        continue
                except Exception as error:
                    self._publish(None, f"{stage}: {type(error).__name__}: {str(error)[:120]}")
                self._release(capture)
                capture = None
                self._stop.wait(self._retry_seconds)
        finally:
            self._release(capture)
            with self._condition:
                self._done = True
                self._condition.notify_all()
