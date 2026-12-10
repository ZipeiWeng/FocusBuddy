"""Exercise screenshot controls without a camera, model download, or real CSV."""
from __future__ import annotations

from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


from data_collection.Camera import camera_motion_logger as LOGGER


class Frame:
    shape = (240, 320, 3)

    def __init__(self, label):
        self.label = label

    def copy(self):
        return Frame(self.label)


class Camera:
    def __init__(self, frames, frame_times, events, clock):
        self.frames = iter(zip(frames, frame_times))
        self.events = events
        self.clock = clock
        self.opened = True

    def isOpened(self):
        return self.opened

    def read(self):
        try:
            frame, frame_time = next(self.frames)
        except StopIteration:
            raise AssertionError('Collector read beyond the planned finite camera stream')
        self.events.append(('read', frame.label))
        self.clock[0] = frame_time
        return True, frame

    def release(self):
        self.events.append(('release',))
        self.opened = False


class Result:
    names = {0: 'person'}
    boxes = None

    def __init__(self, frame, events):
        self.frame, self.events = frame, events

    def plot(self):
        self.events.append(('plot', self.frame.label))
        return Frame('annotated-' + self.frame.label)


class FakeCV2(ModuleType):
    WND_PROP_VISIBLE = 1
    COLOR_BGR2GRAY = 6
    error = RuntimeError

    def __init__(self, camera, keys, events, saved_rows, close_on_key=False):
        super().__init__('cv2')
        self.camera = camera
        self.keys = iter(keys)
        self.events = events
        self.saved_rows = saved_rows
        self.visible = True
        self.close_on_key = close_on_key

    def VideoCapture(self, url):
        self.events.append(('open', url))
        return self.camera

    def resize(self, frame, size):
        return frame

    def cvtColor(self, frame, conversion):
        return frame

    def getWindowProperty(self, name, prop):
        return float(self.visible)

    def imshow(self, name, frame):
        self.visible = True
        self.events.append(('show', frame.label, len(self.saved_rows)))

    def setWindowTitle(self, name, title):
        self.events.append(('title', title))

    def waitKey(self, delay):
        try:
            key = next(self.keys)
        except StopIteration:
            raise AssertionError('Preview requested an unexpected extra key wait')
        self.events.append(('wait', delay, key))
        if self.close_on_key:
            self.visible = False
        return key

    def destroyAllWindows(self):
        self.events.append(('destroy',))
        self.visible = False


class CameraPreviewTests(unittest.TestCase):
    def collect(self, *, frame_times, keys=(), max_samples=2, extra_args=(),
                close_on_key=False, close_during_second_inference=False):
        events, rows = [], []
        frames = [Frame(f'f{index + 1}') for index in range(len(frame_times))]
        clock = [0.0]
        camera = Camera(frames, frame_times, events, clock)
        cv2 = FakeCV2(camera, keys, events, rows, close_on_key)
        model = ModuleType('fake_model')
        prediction_count = 0

        def predict(frame, **options):
            nonlocal prediction_count
            prediction_count += 1
            events.append(('predict', frame.label))
            if close_during_second_inference and prediction_count == 2:
                cv2.visible = False
            return [Result(frame, events)]

        model.predict = predict
        ultralytics = ModuleType('ultralytics')
        ultralytics.YOLO = lambda name: model

        def save_sample(observation, detections, activity):
            rows.append(dict(observation))
            events.append(('save', len(rows)))
            return {'samples': Path('unused-test-output.csv')}

        args = LOGGER.get_args([
            '--camera-url', 'http://camera.invalid/unused',
            '--model', 'fake-local-model.pt', '--interval', '1',
            '--max-samples', str(max_samples), *extra_args,
        ])
        with patch.dict(sys.modules, {'cv2': cv2, 'ultralytics': ultralytics}), \
                patch.object(LOGGER.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(LOGGER, 'mean_motion', return_value=0.01), \
                patch.object(LOGGER, 'person_region_motion', return_value=None), \
                patch.object(LOGGER.CameraDataLogger, 'write_sample', side_effect=save_sample), \
                patch('builtins.print'):
            LOGGER.run(args)
        return events, rows, camera

    def test_inter_sample_camera_frames_do_not_erase_detection_boxes(self):
        events, rows, _ = self.collect(frame_times=[0, 0.2, 1.1], keys=[-1, -1, -1, ord('q')])
        shown = [event[1] for event in events if event[0] == 'show']
        self.assertEqual(shown[:3], ['annotated-f1', 'annotated-f1', 'annotated-f3'])
        self.assertEqual([event[1] for event in events if event[0] == 'predict'], ['f1', 'f3'])
        self.assertEqual(len(rows), 2)

    def test_freezing_keeps_recording_and_resume_immediately_shows_latest_detection(self):
        events, rows, _ = self.collect(
            frame_times=[0, 1.1, 2.2], max_samples=3,
            keys=[ord(' '), -1, ord(' '), ord('q')],
        )
        shown = [event for event in events if event[0] == 'show']
        self.assertIn(('show', 'annotated-f1', 2), shown)
        self.assertIn(('show', 'annotated-f1', 3), shown)
        self.assertIn(('show', 'annotated-f3', 3), shown)
        self.assertEqual(len(rows), 3)
        self.assertEqual(sum(event[0] == 'predict' for event in events), 3)
        self.assertTrue(all(row['camera_status'] == 'CONNECTED' for row in rows))

    def test_sample_limit_releases_stream_before_waiting_for_screenshot(self):
        events, rows, camera = self.collect(frame_times=[0], max_samples=1, keys=[-1, -1, 27])
        release_index = events.index(('release',))
        hold_indices = [index for index, event in enumerate(events) if event[:2] == ('wait', 50)]
        self.assertTrue(hold_indices)
        self.assertTrue(all(index > release_index for index in hold_indices))
        self.assertEqual(sum(event[0] == 'release' for event in events), 1)
        self.assertEqual(len(rows), 1)
        self.assertFalse(camera.isOpened())
        self.assertEqual(events[-1], ('destroy',))

    def test_finished_preview_preserves_the_frame_selected_by_freezing(self):
        events, rows, _ = self.collect(
            frame_times=[0, 1.1], keys=[ord(' '), -1, ord(' '), ord('q')],
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual({event[1] for event in events if event[0] == 'show'}, {'annotated-f1'})
        self.assertIn(('wait', 50, ord(' ')), events)

    def test_no_preview_and_auto_close_modes_do_not_wait_after_recording(self):
        for option in ('--no-preview', '--close-preview-on-finish'):
            with self.subTest(option=option):
                keys = [] if option == '--no-preview' else [-1]
                events, rows, camera = self.collect(
                    frame_times=[0], keys=keys, max_samples=1, extra_args=[option],
                )
                self.assertEqual(len(rows), 1)
                self.assertFalse(camera.isOpened())
                self.assertFalse(any(event[:2] == ('wait', 50) for event in events))
                if option == '--no-preview':
                    self.assertFalse(any(event[0] in ('show', 'wait', 'plot', 'destroy') for event in events))

    def test_manual_q_escape_or_window_close_does_not_reopen_or_hold_window(self):
        for key, close in ((ord('q'), False), (27, False), (-1, True)):
            with self.subTest(key=key, close=close):
                events, rows, camera = self.collect(
                    frame_times=[0], keys=[key], max_samples=1, close_on_key=close,
                )
                self.assertEqual(len(rows), 1)
                self.assertFalse(camera.isOpened())
                self.assertEqual(sum(event[0] == 'show' for event in events), 1)
                self.assertFalse(any(event[:2] == ('wait', 50) for event in events))

    def test_window_closed_during_inference_is_not_recreated_by_next_imshow(self):
        events, rows, camera = self.collect(
            frame_times=[0, 1.1], keys=[-1], close_during_second_inference=True,
        )
        self.assertEqual(len(rows), 2)
        self.assertFalse(camera.isOpened())
        self.assertEqual(sum(event[0] == 'show' for event in events), 1)
        self.assertFalse(any(event[:2] == ('wait', 50) for event in events))

    def test_exit_between_samples_records_trailing_skipped_frames_as_unknown(self):
        events, rows, camera = self.collect(frame_times=[0, 0.2], keys=[-1, ord('q')])
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]['sampling_status'], 'OBSERVED')
        self.assertEqual(rows[1]['sampling_status'], 'SKIPPED')
        self.assertEqual(rows[1]['frames_skipped'], 1)
        self.assertIsNone(rows[1]['person_detected'])
        self.assertIsNone(rows[1]['phone_detected'])
        self.assertFalse(camera.isOpened())


if __name__ == '__main__':
    unittest.main()
