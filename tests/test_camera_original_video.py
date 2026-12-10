"""Opt-in sampled original video; synthetic frames, no camera/API."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import camera_test_media as MEDIA
from tests.test_camera_test_media import FakeCV, events, image, manifest, meta


class CameraOriginalVideoTests(unittest.TestCase):
    def test_original_source_writes_no_comparison_overlay_and_maps_repeats(self):
        fake = FakeCV()
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA, "_load_cv2", return_value=fake):
            recorder = MEDIA.CameraTestMediaRecorder(directory, record_video=True, video_source="original", fps=4)
            for index, timestamp in enumerate((0., .5, 1.)):
                original = image(20+index*20)
                metadata = meta(index, original); metadata["camera_status"] = "CONNECTED"
                recorder.observe(original, image(200, width=100, height=60), metadata, timestamp_seconds=timestamp)
            state = recorder.close()
            self.assertEqual(state["error_count"], 0, state["errors"])
            self.assertEqual(Path(state["video_path"]).name, "original.avi")
            self.assertEqual([int(f[0,0,0]) for f in fake.writers[0].frames], [20,20,40,40,60])
            data = manifest(state)
            self.assertEqual(data["video_content"], "unannotated_sampled_source_frames")
            self.assertTrue(data["sampled_original_video_saved"])
            self.assertFalse(data["continuous_raw_video_saved"])
            self.assertFalse(data["video_is_lossless"])
            self.assertEqual(data["original_source_size"], [24,16])
            self.assertIsNone(data["comparison_source_size"])
            self.assertIn("not every hardware", data["sampling_limitations"])
            rows = events(state)
            for row in rows:
                self.assertEqual(row["video_source"], "original")
                self.assertEqual(row["video_input_pixels_sha256"], row["original_pixels_sha256"])
                self.assertEqual(row["camera_status"], "CONNECTED")
            ranges = [e for r in rows for e in r["video_emissions"]]
            self.assertEqual({e["source_record_index"] for e in ranges}, {0,1,2})
            self.assertFalse(list(MEDIA.local_path(state["directory"]).glob("*.png")))

    def test_snapshot_pairs_keep_original_and_comparison_in_original_video_mode(self):
        fake = FakeCV()
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA, "_load_cv2", return_value=fake):
            recorder = MEDIA.CameraTestMediaRecorder(directory, record_video=True, video_source="original", snapshot_interval=5)
            original, comparison = image(30), image(190, width=100, height=60)
            recorder.observe(original, comparison, meta(0, original), timestamp_seconds=0.)
            state = recorder.close(); data = manifest(state)
            pair = data["snapshots"][0]
            self.assertEqual(pair["original"]["pixels_sha256"], hashlib.sha256(original.tobytes()).hexdigest())
            self.assertEqual(pair["comparison"]["pixels_sha256"], hashlib.sha256(comparison.tobytes()).hexdigest())
            self.assertEqual(state["snapshot_pairs"], 1)

    def test_comparison_dimensions_can_change_but_original_dimensions_cannot(self):
        fake = FakeCV()
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA, "_load_cv2", return_value=fake):
            recorder = MEDIA.CameraTestMediaRecorder(directory, record_video=True, video_source="original")
            recorder.observe(image(), image(180), meta(), timestamp_seconds=0.)
            state = recorder.observe(image(), image(180,width=100), meta(1), timestamp_seconds=.5)
            self.assertFalse(state["video_failed"])
            changed = image(width=26)
            state = recorder.observe(changed, image(180), meta(2, changed), timestamp_seconds=1.)
            self.assertTrue(state["video_failed"])
            recorder.close()

    def test_real_original_mjpg_is_source_pixels_not_comparison(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = MEDIA.CameraTestMediaRecorder(directory, record_video=True, video_source="original", fps=4)
            for index, timestamp in enumerate((0.,.5,1.)):
                original = image((index+1)*40)
                recorder.observe(original, image(210,width=100,height=60), meta(index,original), timestamp_seconds=timestamp)
            state = recorder.close()
            self.assertEqual(state["error_count"], 0, state["errors"])
            capture = cv2.VideoCapture(str(MEDIA.local_path(state["video_path"])))
            try:
                values=[]
                self.assertTrue(capture.isOpened())
                while True:
                    ok,frame = capture.read()
                    if not ok: break
                    self.assertEqual(frame.shape[:2], (16,24))
                    values.append(float(frame.mean()))
                np.testing.assert_allclose(values,[40,40,80,80,120],atol=8)
            finally:
                capture.release()

    def test_opt_in_validation_and_disabled_original_create_nothing(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                MEDIA.CameraTestMediaRecorder(directory, video_source="raw_hardware_stream")
            recorder = MEDIA.CameraTestMediaRecorder(directory, video_source="original")
            self.assertEqual(recorder.observe(None,None,{})["status"], "DISABLED")
            recorder.close()
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_failed_original_is_error_without_writing_comparison_as_a_substitute(self):
        fake=FakeCV()
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA,"_load_cv2",return_value=fake):
            recorder=MEDIA.CameraTestMediaRecorder(directory,record_video=True,video_source="original")
            original=image(20)
            recorder.observe(original,image(210),meta(0,original),timestamp_seconds=0.)
            state=recorder.observe(None,image(220),meta(1,original),timestamp_seconds=.5)
            self.assertEqual(state["status"],"ERROR")
            self.assertEqual(len(fake.writers[0].frames),1)
            self.assertEqual(events(state)[-1]["status"],"ERROR")
            recorder.close()


if __name__ == "__main__":
    unittest.main()
