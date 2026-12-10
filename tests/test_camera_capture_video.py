"""Independent reception recording with synthetic pixels, never a camera/API."""
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import camera_capture_video as CAPTURE
from data_collection.Camera import camera_test_media as MEDIA
from tests.test_camera_test_media import FakeCV


def packet(index, *, stamp=None, frame=None, disconnected=False):
    return {"sequence":index, "source_frame_id":index,
        "frame":None if disconnected else np.full((16,24,3),index,dtype=np.uint8) if frame is None else frame,
        "timestamp_utc":"2026-12-08T10:00:00Z", "received_monotonic":(index-1)*.1 if stamp is None else stamp,
        "camera_status":"DISCONNECTED" if disconnected else "CONNECTED",
        "not_recorded_private_config":{"access_key":"must-not-persist"}}


class CaptureVideoTests(unittest.TestCase):
    def test_constructor_is_lazy_and_unused_close_has_no_disk_or_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent=Path(tmp)/"not-created"
            recorder=CAPTURE.CaptureVideoRecorder(parent,"session")
            self.assertIsNone(recorder._thread)
            self.assertFalse(parent.exists())
            self.assertEqual(recorder.close()["status"],"CLOSED")
            self.assertFalse(recorder.submit(packet(1)))
            self.assertFalse(parent.exists())

    def test_all_received_frames_have_owned_pixels_capture_ids_hashes_and_no_images(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"camera-session",fps=10)
            original=packet(1)
            expected=hashlib.sha256(original["frame"].tobytes()).hexdigest()
            self.assertTrue(recorder.submit(original))
            original["frame"][:]=99
            for index in (2,3,4):self.assertTrue(recorder.submit(packet(index)))
            state=recorder.close()
            self.assertEqual(state["received_frames"],4)
            self.assertEqual(state["processed_source_frames"],4)
            self.assertEqual(state["encoded_source_frames"],4)
            self.assertEqual(state["encoded_video_frames"],4)
            self.assertEqual(state["queue_dropped_frames"],0)
            self.assertEqual(state["resampled_out_frames"],0)
            self.assertTrue(state["video_ready"])
            folder=CAPTURE.local_path(state["directory"])
            events=[json.loads(line) for line in (folder/"capture_frames.jsonl").read_text().splitlines()]
            self.assertEqual(events[0]["pixels_sha256"],expected)
            self.assertEqual(len({row["capture_id"] for row in events}),4)
            self.assertEqual([row["camera_packet_sequence"] for row in events],[1,2,3,4])
            self.assertEqual([row["camera_source_frame_id"] for row in events],[1,2,3,4])
            self.assertEqual([int(pixels[0,0,0]) for pixels in fake.writers[0].frames],[1,2,3,4])
            self.assertFalse(list(folder.rglob("*.png")))
            self.assertFalse(list(folder.rglob("*.jpg")))
            self.assertEqual((folder/".gitignore").read_text(),"*\n")
            self.assertNotIn("must-not-persist",(folder/"capture_frames.jsonl").read_text())
            manifest=json.loads((folder/"capture_manifest.json").read_text())
            self.assertFalse(manifest["all_hardware_frames_preserved"])
            self.assertFalse(manifest["resampling_count_provisional"])
            self.assertEqual(manifest["status"],"CLOSED")

    def test_fast_inputs_report_resampling_instead_of_claiming_all_frames_saved(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session",fps=10)
            for index,stamp in enumerate((0.,.01,.1),1):self.assertTrue(recorder.submit(packet(index,stamp=stamp)))
            state=recorder.close()
            self.assertEqual(state["received_frames"],3)
            self.assertEqual(state["encoded_source_frames"],2)
            self.assertEqual(state["resampled_out_frames"],1)
            self.assertEqual(state["queue_dropped_frames"],0)

    def test_slow_inputs_report_held_repeats_separately_from_received_frames(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session",fps=10)
            recorder.submit(packet(1,stamp=0.));recorder.submit(packet(2,stamp=.5))
            state=recorder.close()
            self.assertEqual(state["encoded_source_frames"],2)
            self.assertEqual(state["encoded_video_frames"],6)
            self.assertEqual(state["held_repeats"],4)
            self.assertEqual(state["resampled_out_frames"],0)

    def test_slow_writer_bounded_queue_status_and_close_do_not_block_capture(self):
        started,release=threading.Event(),threading.Event()
        base=CAPTURE.CameraTestMediaRecorder
        class SlowMedia(base):
            def observe(self,*args,**kwargs):
                started.set();release.wait(3)
                return super().observe(*args,**kwargs)
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()), \
                patch.object(CAPTURE,"CameraTestMediaRecorder",SlowMedia):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session",queue_size=1)
            try:
                self.assertTrue(recorder.submit(packet(1)))
                self.assertTrue(started.wait(1))
                self.assertTrue(recorder.submit(packet(2)))
                before=time.perf_counter()
                self.assertFalse(recorder.submit(packet(3)))
                self.assertLess(time.perf_counter()-before,.1)
                self.assertEqual(recorder.status()["queue_dropped_frames"],1)
                before=time.perf_counter();state=recorder.close(timeout=.02)
                self.assertLess(time.perf_counter()-before,.2)
                self.assertTrue(state["writer_alive"])
                self.assertEqual(state["close_timeouts"],1)
                self.assertFalse(recorder.submit(packet(4)))
            finally:
                release.set();state=recorder.close(timeout=2)
            self.assertFalse(state["writer_alive"])
            self.assertEqual(state["processed_source_frames"],2)
            self.assertLessEqual(state["max_queue_depth"],1)

    def test_camera_failure_sequence_gap_and_reordered_packet_are_explicit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=FakeCV()):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session")
            for item in (packet(1,stamp=0.),packet(2,stamp=.1,disconnected=True),
                    packet(4,stamp=1.),packet(3,stamp=1.1)):
                self.assertTrue(recorder.submit(item))
            state=recorder.close()
            self.assertEqual(state["camera_failure_packets"],1)
            self.assertEqual(state["sequence_gap_packets"],1)
            self.assertEqual(state["duplicate_or_reordered_packets"],1)
            self.assertEqual(state["processed_source_frames"],2)
            self.assertEqual(state["gap_events"],1)
            folder=CAPTURE.local_path(state["directory"])
            events=[json.loads(line) for line in (folder/"capture_frames.jsonl").read_text().splitlines()]
            self.assertEqual(events[1]["status"],"CAMERA_READ_UNAVAILABLE")
            self.assertEqual(events[-1]["status"],"REJECTED_DUPLICATE_OR_REORDERED")

    def test_writer_error_is_reported_and_does_not_escape_submit(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(MEDIA,"_load_cv2",return_value=FakeCV(opened=False)):
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session")
            self.assertTrue(recorder.submit(packet(1)))
            state=recorder.close()
            self.assertGreater(state["error_count"],0)
            self.assertFalse(state["video_ready"])
            self.assertEqual(state["processed_source_frames"],1)

    def test_invalid_packet_and_arguments_never_start_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kwargs in ({"fps":0},{"fps":float("nan")},{"queue_size":0},{"queue_size":True}):
                with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                    CAPTURE.CaptureVideoRecorder(tmp,"session",**kwargs)
            recorder=CAPTURE.CaptureVideoRecorder(tmp,"session")
            for item in (None,{},packet(1,stamp=float("nan")),{**packet(1),"sequence":True}):
                self.assertFalse(recorder.submit(item))
            state=recorder.close()
            self.assertEqual(state["invalid_packets"],4)
            self.assertFalse(Path(tmp,"capture_video").exists())


if __name__=="__main__":unittest.main()
