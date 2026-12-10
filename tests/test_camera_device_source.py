"""Capture-source routing with fake OpenCV; never open an actual camera."""
import argparse
import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from data_collection.Camera import live_yolo


class CameraDeviceSourceTests(unittest.TestCase):
    def args(self, source):
        return argparse.Namespace(camera_url=source, camera_timeout=5.)

    def backend(self):
        result = Mock(spec=("VideoCapture", "CAP_DSHOW", "CAP_MSMF", "CAP_FFMPEG",
                            "CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC"))
        result.CAP_DSHOW = 700
        result.CAP_MSMF = 1400
        result.CAP_FFMPEG = 1900
        result.CAP_PROP_OPEN_TIMEOUT_MSEC = 53
        result.CAP_PROP_READ_TIMEOUT_MSEC = 54
        return result

    def test_windows_virtual_device_is_integer_dshow_without_network_timeouts(self):
        for source, expected in (("camera:0", 0), ("camera:3", 3), ("0", 0), ("12", 12), ("Camera:2", 2), (4, 4)):
            with self.subTest(source=source), patch.object(live_yolo.sys, "platform", "win32"):
                cv = self.backend()
                result = live_yolo._open_capture(cv, self.args(source))
                cv.VideoCapture.assert_called_once_with(expected, cv.CAP_DSHOW)
                self.assertIs(result, cv.VideoCapture.return_value)

    def test_other_platform_and_missing_dshow_use_plain_integer(self):
        for platform, dshow in (("linux", True), ("darwin", True), ("win32", False)):
            with self.subTest(platform=platform, dshow=dshow), patch.object(live_yolo.sys, "platform", platform):
                cv = self.backend()
                if not dshow:
                    del cv.CAP_DSHOW
                live_yolo._open_capture(cv, self.args("camera:5"))
                cv.VideoCapture.assert_called_once_with(5)

    def test_explicit_windows_msmf_device_keeps_its_own_backend(self):
        with patch.object(live_yolo.sys, "platform", "win32"):
            cv = self.backend()
            live_yolo._open_capture(cv, self.args("msmf:1"))
            cv.VideoCapture.assert_called_once_with(1, cv.CAP_MSMF)

    def test_explicit_msmf_does_not_silently_use_different_platform_backend(self):
        for platform, supported in (("linux", True), ("win32", False)):
            with self.subTest(platform=platform), patch.object(live_yolo.sys, "platform", platform):
                cv = self.backend()
                if not supported:
                    del cv.CAP_MSMF
                with self.assertRaisesRegex(ValueError, "Media Foundation"):
                    live_yolo._open_capture(cv, self.args("msmf:1"))
                cv.VideoCapture.assert_not_called()

    def test_network_and_file_sources_keep_ffmpeg_timeout_arguments(self):
        for source in ("http://192.168.1.190:81/stream", "http://192.168.1.230:4747/video", "recordings/test.avi"):
            with self.subTest(source=source), patch.object(live_yolo.sys, "platform", "win32"):
                cv = self.backend()
                live_yolo._open_capture(cv, self.args(source))
                cv.VideoCapture.assert_called_once_with(source, cv.CAP_FFMPEG, [53, 5000, 54, 5000])

    def test_missing_ffmpeg_timeout_support_keeps_original_plain_source_fallback(self):
        cv = Mock(spec=("VideoCapture",))
        live_yolo._open_capture(cv, self.args("recordings/test.avi"))
        cv.VideoCapture.assert_called_once_with("recordings/test.avi")

    def test_invalid_explicit_device_does_not_open_a_capture(self):
        for source in ("camera:-1", "camera:", "camera:one", "camera:1.5", "msmf:-1", -1):
            with self.subTest(source=source):
                cv = self.backend()
                with self.assertRaises(ValueError):
                    live_yolo._open_capture(cv, self.args(source))
                cv.VideoCapture.assert_not_called()

    def test_existing_default_and_device_argument_survive_cli_parsing(self):
        self.assertEqual(live_yolo.get_args([]).camera_url, "http://192.168.1.190:81/stream")
        self.assertEqual(live_yolo.get_args(["--camera-url", "camera:1"]).camera_url, "camera:1")

    def test_local_model_comparison_uses_the_same_capture_function(self):
        from data_collection.Camera import paired_yolo_comparison
        self.assertIs(paired_yolo_comparison._open_capture, live_yolo._open_capture)

    def test_normal_and_cloud_comparison_wrappers_forward_source_in_prepare_only(self):
        from scripts import start_camera_live, start_camera_learning_comparison
        original = live_yolo.get_args
        captured = []
        def parse(argv=None):
            result = original(argv)
            captured.append(result.camera_url)
            return result
        with contextlib.redirect_stdout(io.StringIO()), patch.object(live_yolo, "get_args", side_effect=parse), \
                patch.object(live_yolo, "run", side_effect=AssertionError("prepare-only must not start capture")):
            start_camera_live.main(["--camera-url", "camera:1", "--ai-verification", "off", "--prepare-only"])
            start_camera_learning_comparison.main(["--camera-url", "camera:2", "--allow-cloud-vision", "--prepare-only"])
        self.assertEqual(captured, ["camera:1", "camera:2"])


if __name__ == "__main__":
    unittest.main()
