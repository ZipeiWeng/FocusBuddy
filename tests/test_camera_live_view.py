"""Preview controls and shutdown order, using synthetic models and pixels only."""
import sys
import tempfile
import unittest
from unittest.mock import patch

import test_camera_phase2_live as phase2
from data_collection.Camera import live_yolo as LIVE
from data_collection.Camera import single_camera_observation as PIPELINE


class LiveVerificationViewTests(unittest.TestCase):
    def test_normal_default_remains_reviewed_and_live_key_can_toggle_both_ways(self):
        self.assertEqual(LIVE.get_args([]).verification_source_view,"reviewed")
        with tempfile.TemporaryDirectory() as directory:
            result=phase2.CameraPhase2LiveTests().collect(directory,
                frames=phase2.CameraPhase2LiveTests.pixels(11,22,33),preview=True,
                keys=[ord("l"),ord("l"),ord("q")],
                extra_args=["--ai-verification","mock","--verification-comparison",
                            "--verification-source-view","live"])
            states=[item["state"]["verification_source_view"] for item in result.output.composites]
            self.assertFalse(states[0])
            self.assertIn(True,states)
            self.assertFalse(states[-1])

    def test_window_is_destroyed_before_waiting_for_provider_close(self):
        original_close=PIPELINE.SingleObservationPipeline.close
        def close_after_window(instance):
            cv2=sys.modules["cv2"]
            cv2.events.append(("pipeline_close",))
            self.assertFalse(cv2.visible)
            self.assertIn(("destroy",),cv2.events)
            self.assertFalse(cv2.capture.opened)
            return original_close(instance)
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PIPELINE.SingleObservationPipeline,"close",close_after_window):
            result=phase2.CameraPhase2LiveTests().collect(directory,preview=True,keys=[ord("q")],
                extra_args=["--ai-verification","mock"])
        kinds=[event[0] for event in result.output.events]
        self.assertLess(kinds.index("release"),kinds.index("destroy"))
        self.assertLess(kinds.index("destroy"),kinds.index("pipeline_close"))
        self.assertIn("Finishing already-started AI requests",result.output.console)

    def test_latest_reader_stops_before_window_and_provider_shutdown(self):
        original_close=PIPELINE.SingleObservationPipeline.close
        def close_after_reader(instance):
            cv2=sys.modules["cv2"]
            kinds=[event[0] for event in cv2.events]
            self.assertIn("reader_close",kinds)
            self.assertIn("destroy",kinds)
            self.assertLess(kinds.index("reader_close"),kinds.index("destroy"))
            cv2.events.append(("pipeline_close",))
            return original_close(instance)
        frame=phase2.CameraPhase2LiveTests.pixels(11)[0]
        packet={"frame":frame,"sequence":1,"source_frame_id":1,
                "timestamp_utc":"2099-01-01T12:00:00.000Z","received_monotonic":0.,
                "camera_status":"CONNECTED","error":""}
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PIPELINE.SingleObservationPipeline,"close",close_after_reader):
            result=phase2.CameraPhase2LiveTests().collect(directory,frames=[frame],
                reader_packets=[packet],preview=True,keys=[ord("q")],
                extra_args=["--ai-verification","mock"])
        kinds=[event[0] for event in result.output.events]
        self.assertLess(kinds.index("destroy"),kinds.index("pipeline_close"))


if __name__=="__main__":
    unittest.main()
