"""Live source-video opt-in wiring with one synthetic capture; no device/API."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import camera_test_media as MEDIA
from data_collection.Camera import live_yolo as LIVE
from tests import test_yolo_live as harness


class SourceVideoLiveTests(unittest.TestCase):
    def test_capture_video_taps_all_received_frames_before_model_selection(self):
        from data_collection.Camera import camera_capture_video as CAPTURE
        instances, readers = [], []
        sources = [np.full((240,320,3), value, dtype=np.uint8) for value in (11,22,33,44)]

        class Recorder:
            def __init__(self, directory, session_id, **kwargs):
                self.calls, self.closed = [], False
                instances.append(self)
            def submit(self, packet):
                self.calls.append((packet['source_frame_id'],packet['frame'].copy()))
                return True
            def status(self):
                return {'processed_source_frames':len(self.calls),'queue_dropped_frames':0}
            def close(self, **kwargs):
                self.closed = True
                self.reader_stopped_first = readers[0].closed
                return {'status':'COMPLETED','received_frames':len(self.calls)}

        class Reader:
            def __init__(self, factory, *, publication_sink=None, **kwargs):
                self.factory, self.sink, self.closed = factory, publication_sink, False
                self.packets = []
                readers.append(self)
            def start(self):
                self.capture=self.factory()
                for sequence, image in enumerate(sources,1):
                    packet={'frame':image,'sequence':sequence,'source_frame_id':sequence,
                        'timestamp_utc':'2099-01-01T12:00:00.000Z',
                        'received_monotonic':sequence*.1,'camera_status':'CONNECTED','error':''}
                    self.sink(packet)
                    self.packets.append(packet)
                self.selected=iter((self.packets[0],self.packets[-1]))
                return self
            def read(self, **kwargs):return next(self.selected)
            def close(self, **kwargs):
                self.capture.release()
                self.closed=True
                return True

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(CAPTURE,'CaptureVideoRecorder',Recorder), \
                patch.object(harness,'ActualLatestFrameReader',Reader):
            result=harness.LiveYOLOTests().collect(directory,mode='single',frames=[sources[0],sources[-1]],
                reader_packets=[],use_real_reader=True,
                extra_args=['--record-source-video','--source-video-mode','capture'])
        self.assertEqual(sum(event[0]=='open' for event in result.events),1)
        self.assertEqual(len(result.calls),2)
        self.assertEqual([item[0] for item in instances[0].calls],[1,2,3,4])
        self.assertEqual([int(item[1][0,0,0]) for item in instances[0].calls],[11,22,33,44])
        self.assertTrue(instances[0].closed)
        self.assertTrue(instances[0].reader_stopped_first)

    def test_capture_video_requires_latest_reader_and_bounded_queue(self):
        for options in (['--capture-mode','sequential','--record-source-video','--source-video-mode','capture'],
                        ['--source-video-queue','0'],['--source-video-queue','65']):
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):LIVE.get_args(options)

    def test_source_and_comparison_recorders_share_one_capture_and_keep_current_original(self):
        recorders = []

        class FakeRecorder:
            def __init__(self, directory, *, video_source="comparison", **options):
                self.directory = Path(directory)
                self.source = video_source
                self.options = options
                self.calls = []
                self.closed = False
                recorders.append(self)

            def state(self):
                return {"status": "COMPLETED" if self.closed else "ACTIVE",
                    "directory": str(self.directory), "video_path": "synthetic.avi",
                    "manifest_path": "synthetic.json", "snapshot_count": 0,
                    "video_frame_count": len(self.calls), "errors": []}

            def observe(self, original, comparison, meta, **kwargs):
                self.calls.append((original.copy(), comparison.copy(), dict(meta)))
                return self.state()

            def close(self, **kwargs):
                self.closed = True
                return self.state()

        frames = [np.full((240,320,3), value, dtype=np.uint8) for value in (11,22)]
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA, "CameraTestMediaRecorder", FakeRecorder):
            result = harness.LiveYOLOTests().collect(directory, mode="single", frames=frames,
                mutate_slots=("single",), extra_args=["--record-source-video", "--record-test-video"])
            self.assertEqual(sum(e[0] == "open" for e in result.events), 1)
            self.assertEqual(sum(e[0] == "read" for e in result.events), 2)
            self.assertEqual(len(recorders), 2)
            source = next(r for r in recorders if r.source == "original")
            comparison = next(r for r in recorders if r.source == "comparison")
            self.assertTrue(source.options["record_video"])
            self.assertEqual(source.directory.name, "source_video")
            self.assertEqual([int(c[0][0,0,0]) for c in source.calls], [11,22])
            for index, (original, video_input, meta) in enumerate(source.calls):
                np.testing.assert_array_equal(original, frames[index])
                np.testing.assert_array_equal(video_input, frames[index])
                self.assertEqual(meta["frame_id"], index+1)
                self.assertTrue(meta["sample_id"])
                self.assertEqual(original.shape, (240,320,3))
            self.assertEqual([int(c[1][0,0,0]) for c in comparison.calls], [1,2])
            self.assertTrue(all(c[1].shape == (240,960,3) for c in comparison.calls))
            self.assertTrue(all(r.closed for r in recorders))

    def test_default_flag_is_off_and_does_not_create_an_extra_recorder_or_video(self):
        self.assertFalse(LIVE.get_args([]).record_source_video)
        with tempfile.TemporaryDirectory() as directory, patch.object(MEDIA, "CameraTestMediaRecorder") as factory:
            result = harness.LiveYOLOTests().collect(directory, mode="single")
            factory.assert_not_called()
            self.assertEqual(sum(e[0] == "open" for e in result.events), 1)
            self.assertFalse((Path(directory)/"source_video").exists())
            self.assertFalse(list(Path(directory).rglob("*.avi")))
            self.assertFalse(list(Path(directory).rglob("*.png")))

    def test_ephemeral_rejects_source_recording_flag(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            LIVE.get_args(["--recording-mode", "ephemeral", "--record-source-video"])


if __name__ == "__main__":
    unittest.main()
