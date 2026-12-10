"""Deterministic camera-reader tests; no real camera or persisted images."""
from __future__ import annotations

import queue
import threading
import time
import unittest

from data_collection.Camera.live_camera import LatestFrameReader


class Frame:
    def __init__(self, value):
        self.value = value

    def copy(self):
        return Frame(self.value)


class Capture:
    def __init__(self, frames=(), *, opened=True):
        self.frames = queue.Queue()
        for frame in frames:
            self.frames.put(frame)
        self.opened = opened
        self.releases = 0
        self.calls = 0
        self.threads = []
        self.condition = threading.Condition()

    def isOpened(self):
        self.threads.append(threading.get_ident())
        return self.opened

    def read(self):
        with self.condition:
            self.calls += 1
            self.threads.append(threading.get_ident())
            self.condition.notify_all()
        try:
            frame = self.frames.get(timeout=0.3)
        except queue.Empty:
            return False, None
        if isinstance(frame, BaseException):
            raise frame
        return frame is not None, frame

    def release(self):
        self.threads.append(threading.get_ident())
        self.releases += 1
        self.opened = False

    def wait_calls(self, count):
        with self.condition:
            return self.condition.wait_for(lambda: self.calls >= count, timeout=1)


class LatestFrameReaderTests(unittest.TestCase):
    def start(self, factory, **kwargs):
        reader = LatestFrameReader(factory, timestamp=lambda: "2099-01-01T12:00:00Z", **kwargs).start()
        self.addCleanup(reader.close, 1)
        return reader

    def test_slow_consumer_gets_latest_not_a_queue_and_old_packet_is_not_replayed(self):
        capture = Capture([Frame(1), Frame(2), Frame(3)])
        opens = []

        def factory():
            opens.append(threading.get_ident())
            return capture

        reader = self.start(factory)
        self.assertTrue(capture.wait_calls(4))
        packet = reader.read(0.1)
        self.assertEqual(packet["sequence"], 3)
        self.assertEqual(packet["source_frame_id"], 3)
        self.assertEqual(packet["frame"].value, 3)
        self.assertEqual(packet["camera_status"], "CONNECTED")
        self.assertIsNone(reader.read(0.01))
        self.assertEqual(len(opens), 1)
        capture.frames.put(None)
        self.assertTrue(reader.close(1))
        self.assertEqual(capture.releases, 1)
        self.assertEqual(set(opens + capture.threads), {opens[0]})
        self.assertNotEqual(opens[0], threading.get_ident())

    def test_publication_sink_receives_all_reads_before_slow_consumer_drops_them(self):
        capture = Capture([Frame(1),Frame(2),Frame(3)])
        seen,lock_owned = [],[]
        reader = None
        def sink(packet):
            lock_owned.append(reader._condition._is_owned())
            seen.append(packet)
        reader = LatestFrameReader(lambda:capture,timestamp=lambda:"2099-01-01T00:00:00Z",publication_sink=sink)
        self.addCleanup(reader.close,1)
        reader.start()
        self.assertTrue(capture.wait_calls(4))
        self.assertEqual([p["source_frame_id"] for p in seen],[1,2,3])
        self.assertEqual([p["frame"].value for p in seen],[1,2,3])
        self.assertFalse(any(lock_owned))
        latest=reader.read(.1)
        self.assertEqual(latest["source_frame_id"],3)
        self.assertEqual(len(seen),3)
        capture.frames.put(None)

    def test_publication_sink_failure_does_not_trigger_camera_reconnect(self):
        capture=Capture([Frame(1),Frame(2)])
        calls=[]
        def sink(packet):
            calls.append(packet["sequence"])
            raise OSError("synthetic recorder failure")
        reader=self.start(lambda:capture,publication_sink=sink)
        self.assertTrue(capture.wait_calls(3))
        packet=reader.read(.1)
        self.assertEqual(packet["frame"].value,2)
        self.assertEqual(packet["camera_failures_total"],0)
        self.assertEqual(packet["publication_sink_errors"],2)
        self.assertEqual(calls,[1,2])
        self.assertEqual(capture.releases,0)
        capture.frames.put(None)

    def test_publication_sink_is_explicit_and_must_be_callable(self):
        with self.assertRaises(ValueError):
            LatestFrameReader(lambda:None,timestamp=lambda:"",publication_sink=True)
        reader=LatestFrameReader(lambda:None,timestamp=lambda:"")
        self.assertIsNone(reader._publication_sink)
        reader.close(0)

    def test_backend_reused_pixels_and_later_packets_do_not_mutate_delivered_packet(self):
        original = Frame(11)
        capture = Capture([original])
        reader = self.start(lambda: capture)
        first = reader.read(1)
        original.value = 99
        capture.frames.put(Frame(22))
        second = reader.read(1)
        self.assertEqual(first["frame"].value, 11)
        self.assertEqual(first["sequence"], 1)
        self.assertEqual(second["frame"].value, 22)
        self.assertEqual(second["sequence"], 2)
        capture.frames.put(None)

    def test_disconnect_packet_then_recovery_preserves_failure_evidence(self):
        first, second = Capture([None]), Capture([Frame(42)])
        allow_reconnect = threading.Event()
        self.addCleanup(allow_reconnect.set)
        opens = []

        def factory():
            opens.append(threading.get_ident())
            if len(opens) == 1:
                return first
            self.assertEqual(first.releases, 1)
            allow_reconnect.wait(1)
            return second

        reader = self.start(factory, retry_seconds=0.001)
        failure = reader.read(1)
        self.assertIsNone(failure["frame"])
        self.assertEqual(failure["camera_status"], "DISCONNECTED")
        self.assertEqual(failure["error"], "camera_read_failed")
        self.assertEqual(failure["camera_failures_total"], 1)
        allow_reconnect.set()
        recovered = reader.read(1)
        self.assertEqual(recovered["camera_status"], "CONNECTED")
        self.assertEqual(recovered["frame"].value, 42)
        self.assertEqual(recovered["camera_failures_total"], 1)
        self.assertEqual(recovered["last_failure_sequence"], failure["sequence"])
        self.assertEqual(recovered["last_failure_timestamp_utc"], failure["timestamp_utc"])
        self.assertEqual(recovered["last_failure_error"], "camera_read_failed")
        second.frames.put(None)
        self.assertTrue(reader.close(1))
        self.assertEqual(second.releases, 1)
        self.assertEqual(len(set(opens + first.threads + second.threads)), 1)

    def test_short_disconnect_is_not_lost_if_recovery_overwrites_it_before_consumer_reads(self):
        first, second = Capture([RuntimeError("synthetic read failure")]), Capture([Frame(8)])
        captures = iter((first, second))
        reader = self.start(lambda: next(captures), retry_seconds=0.001)
        self.assertTrue(second.wait_calls(2))
        recovered = reader.read(0.1)
        self.assertEqual(recovered["camera_status"], "CONNECTED")
        self.assertEqual(recovered["sequence"], 2)
        self.assertEqual(recovered["source_frame_id"], 1)
        self.assertEqual(recovered["camera_failures_total"], 1)
        self.assertIn("synthetic read failure", recovered["last_failure_error"])
        second.frames.put(None)

    def test_close_interrupts_long_reconnect_wait(self):
        capture = Capture(opened=False)
        reader = self.start(lambda: capture, retry_seconds=30)
        packet = reader.read(1)
        self.assertEqual(packet["camera_status"], "DISCONNECTED")
        started = time.monotonic()
        self.assertTrue(reader.close(0.5))
        self.assertLess(time.monotonic() - started, 0.5)
        self.assertEqual(capture.releases, 1)
        self.assertIsNone(reader.read(0))

    def test_bounded_close_does_not_release_capture_from_consumer_thread(self):
        entered, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)
        capture = Capture()

        def blocked_read():
            entered.set()
            unblock.wait(1)
            return False, None

        capture.read = blocked_read
        reader = self.start(lambda: capture)
        self.assertTrue(entered.wait(1))
        self.assertFalse(reader.close(0.01))
        self.assertEqual(capture.releases, 0)
        unblock.set()
        self.assertTrue(reader.close(1))
        self.assertEqual(capture.releases, 1)
        self.assertNotIn(threading.get_ident(), capture.threads)

    def test_close_during_open_does_not_start_a_read_after_open_returns(self):
        entered, unblock = threading.Event(), threading.Event()
        self.addCleanup(unblock.set)
        capture = Capture()
        open_threads = []

        def blocked_open():
            open_threads.append(threading.get_ident())
            entered.set()
            unblock.wait(1)
            return capture

        reader = self.start(blocked_open)
        self.assertTrue(entered.wait(1))
        self.assertFalse(reader.close(0.01))
        self.assertEqual(capture.calls, 0)
        self.assertEqual(capture.releases, 0)
        unblock.set()
        self.assertTrue(reader.close(1))
        self.assertEqual(capture.calls, 0)
        self.assertEqual(capture.releases, 1)
        self.assertEqual(set(open_threads + capture.threads), {open_threads[0]})
        self.assertNotEqual(open_threads[0], threading.get_ident())

    def test_invalid_waits_and_restart_after_close_are_rejected(self):
        with self.assertRaises(ValueError):
            LatestFrameReader(lambda: None, timestamp=lambda: "", retry_seconds=0)
        reader = LatestFrameReader(lambda: None, timestamp=lambda: "")
        self.assertTrue(reader.close())
        with self.assertRaises(RuntimeError):
            reader.start()
        for timeout in (-1, float("inf")):
            with self.assertRaises(ValueError):
                reader.read(timeout)
            with self.assertRaises(ValueError):
                reader.close(timeout)


if __name__ == "__main__":
    unittest.main()
