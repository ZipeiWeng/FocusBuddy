"""Camera logging contracts, using fake model output and isolated temporary CSVs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
from uuid import UUID

from data_collection.Camera import camera_data_logging as STORAGE
from data_collection.Camera import camera_motion_logger as LOGGER


class Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Boxes:
    def __init__(self, objects):
        self.cls = Tensor([item[0] for item in objects])
        self.conf = Tensor([item[1] for item in objects])
        self.xyxy = Tensor([item[2] for item in objects])
        self.id = None
        self.is_track = False


class Result:
    names = {0: 'person', 39: 'bottle', 67: 'cell phone'}

    def __init__(self, objects=()):
        self.boxes = Boxes(objects)


OBJECTS = [
    (0, 0.853726, [11.25, 12.5, 178.75, 237.0]),
    (0, 0.543212, [180.0, 20.0, 310.5, 230.25]),
    (39, 0.563456, [30.0, 60.25, 70.5, 175.75]),
]


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def observation(sample_id=None, **updates):
    row = {
        'sample_id': sample_id or STORAGE.CameraDataLogger.new_sample_id(),
        'timestamp_utc': '2026-12-07T23:59:59.999Z',
        'source': 'test_camera', 'camera_status': 'CONNECTED',
        'sampling_status': 'OBSERVED', 'inference_status': 'OK',
        'person_detected': 1, 'phone_detected': 0, 'detection_count': 3,
        'frame_width': 320, 'frame_height': 240, 'model_name': 'fake-yolo26m.pt',
        'confidence_threshold': 0.25, 'iou_threshold': 0.7,
        'interval_seconds': 1.0, 'detection_stage': 'full_frame',
    }
    row.update(updates)
    return row


def activity(**updates):
    row = {
        'activity_type': 'PERSON_VISIBLE', 'motion_state': 'UNKNOWN',
        'evidence_source': 'full_frame_yolo', 'confidence_status': 'MODEL_EVIDENCE_ONLY',
        'processing_version': 'test_v1', 'person_detected': 1, 'phone_detected': 0,
    }
    row.update(updates)
    return row


class CameraDataLoggingTests(unittest.TestCase):
    def test_all_returned_boxes_and_wrong_bottle_class_are_preserved(self):
        raw = LOGGER.raw_model_detections(Result(OBJECTS), 'fake-yolo26m.pt')
        self.assertEqual([item['class_name'] for item in raw], ['person', 'person', 'bottle'])
        self.assertEqual([item['class_id'] for item in raw], [0, 0, 39])
        self.assertAlmostEqual(raw[2]['confidence'], 0.563456)
        self.assertEqual([raw[2][key] for key in ('bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2')], OBJECTS[2][2])
        self.assertEqual(raw[2]['detection_stage'], 'full_frame')
        processed = LOGGER.extract_detections(Result(OBJECTS), 320, 240)
        self.assertEqual(processed['person_count'], 2)
        self.assertEqual(processed['phone_detected'], 0)
        with tempfile.TemporaryDirectory() as directory:
            saved = STORAGE.CameraDataLogger(directory).write_sample(observation(), raw, activity())
            rows = read_rows(saved['samples'])
            self.assertEqual(len(rows), 1)
            detections = json.loads(rows[0]['detections_json'])
            self.assertEqual(len(detections), 3)
            self.assertEqual(detections[2]['class_name'], 'bottle')
            self.assertAlmostEqual(detections[2]['confidence'], 0.563456)
            self.assertEqual(rows[0]['activity_type'], 'PERSON_VISIBLE')
            self.assertTrue(all(item['sample_id'] == rows[0]['sample_id'] for item in detections))

    def test_raw_boxes_do_not_receive_application_clipping_or_class_filtering(self):
        result = Result([(39, 0.9, [-2.25, 0.5, 325.75, 245.0])])
        result.boxes.id = Tensor([17])
        result.boxes.is_track = True
        raw = LOGGER.raw_model_detections(result, 'fake.pt', detection_stage='test_roi')
        self.assertEqual(raw[0]['bbox_x1'], -2.25)
        self.assertEqual(raw[0]['bbox_x2'], 325.75)
        self.assertEqual(raw[0]['tracking_id'], 17)
        self.assertEqual(raw[0]['detection_stage'], 'test_roi')

    def test_zero_detections_still_create_one_sample_with_an_empty_json_list(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = STORAGE.CameraDataLogger(directory).write_sample(
                observation(detection_count=0, person_detected=0), [],
                activity(activity_type='NO_PERSON_DETECTED', person_detected=0),
            )
            rows = read_rows(saved['samples'])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['detection_count'], '0')
            self.assertEqual(rows[0]['inference_status'], 'OK')
            self.assertEqual(json.loads(rows[0]['detections_json']), [])
            self.assertEqual({path.name for path in Path(directory).glob('*.csv')}, {'camera_samples_2026-12-07.csv'})

    def test_modes_write_only_one_sample_file_or_nothing_and_no_images_or_video(self):
        for mode in ('development', 'minimal', 'ephemeral'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / 'not-created-yet'
                writer = STORAGE.CameraDataLogger(target, mode=mode)
                self.assertFalse(target.exists())
                result = writer.write_sample(observation(detection_count=0), [], activity())
                if mode == 'ephemeral':
                    self.assertEqual(result, {})
                    self.assertFalse(target.exists())
                    self.assertEqual(writer.latest_sample['activity']['activity_type'], 'PERSON_VISIBLE')
                    continue
                files = {file.name for file in target.glob('*.csv')}
                self.assertEqual(files, {'camera_samples_2026-12-07.csv'})
                rows = read_rows(result['samples'])
                self.assertEqual(rows[0]['recording_mode'], mode)
                self.assertEqual(rows[0]['activity_type'], 'PERSON_VISIBLE')
                if mode == 'minimal':
                    for private_field in ('detections_json', 'raw_person_detected', 'raw_phone_detected',
                                          'model_name', 'detection_count', 'frame_width', 'confidence_threshold'):
                        self.assertEqual(rows[0][private_field], '')
                self.assertFalse(any(file.suffix.lower() in ('.jpg', '.jpeg', '.png', '.mp4', '.avi', '.mkv') for file in target.rglob('*')))

    def test_sample_identity_links_nested_detections_and_survives_new_writer_instances(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = STORAGE.CameraDataLogger(directory), STORAGE.CameraDataLogger(directory)
            ids = [first.new_sample_id(), second.new_sample_id()]
            self.assertNotEqual(*ids)
            for sample_id in ids:
                self.assertEqual(UUID(hex=sample_id).version, 4)
            for writer, sample_id in zip((first, second), ids):
                writer.write_sample(observation(sample_id), LOGGER.raw_model_detections(Result(OBJECTS), 'fake.pt'), activity())
            rows = read_rows(Path(directory) / 'camera_samples_2026-12-07.csv')
            self.assertEqual(len(rows), 2)
            self.assertEqual({row['sample_id'] for row in rows}, set(ids))
            self.assertEqual({row['timestamp_utc'] for row in rows}, {'2026-12-07T23:59:59.999Z'})
            for row in rows:
                detections = json.loads(row['detections_json'])
                self.assertEqual(len(detections), 3)
                self.assertTrue(all(item['sample_id'] == row['sample_id'] for item in detections))
                self.assertTrue(all(item['timestamp_utc'] == row['timestamp_utc'] for item in detections))
                self.assertTrue(all(item['schema_version'] == STORAGE.SCHEMA_VERSION for item in detections))

    def test_independent_process_starts_do_not_reuse_sample_ids(self):
        code = ('from data_collection.Camera.camera_data_logging import CameraDataLogger; '
                'print(CameraDataLogger.new_sample_id())')
        ids = [subprocess.check_output(
            [sys.executable, '-B', '-c', code], cwd=Path(__file__).resolve().parents[1],
            text=True, timeout=10,
        ).strip() for _ in range(2)]
        self.assertNotEqual(*ids)
        self.assertTrue(all(UUID(hex=value).version == 4 for value in ids))

    def test_utc_midnight_partitions_new_files_without_changing_previous_day(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = STORAGE.CameraDataLogger(directory)
            first = writer.write_sample(observation(detection_count=0), [], activity())
            before = {name: Path(file).read_bytes() for name, file in first.items()}
            second = writer.write_sample(observation(timestamp_utc='2026-12-08T00:00:00.001Z', detection_count=0), [], activity())
            self.assertTrue(all('2026-12-08' in Path(file).name for file in second.values()))
            for name, file in first.items():
                self.assertEqual(Path(file).read_bytes(), before[name])

    def test_all_legacy_csvs_are_untouched_and_wrong_unified_header_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old_bytes = b'old,header\r\nprivate,existing-record\r\n'
            legacy = [root / f'camera_{kind}_2026-12-07.csv'
                      for kind in ('motion', 'observations', 'detections', 'activity')]
            for old in legacy:
                old.write_bytes(old_bytes)
            writer = STORAGE.CameraDataLogger(root)
            writer.write_sample(observation(detection_count=0), [], activity())
            self.assertTrue(all(old.read_bytes() == old_bytes for old in legacy))
            wrong = root / 'camera_samples_2026-12-07.csv'
            wrong.write_text('another,schema\nuntouched,data\n', encoding='utf-8')
            baseline = {file.name: file.read_bytes() for file in root.glob('*.csv')}
            with self.assertRaises(ValueError):
                writer.write_sample(observation(detection_count=0), [], activity())
            self.assertEqual({file.name: file.read_bytes() for file in root.glob('*.csv')}, baseline)

    def test_development_and_minimal_share_one_header_and_preserve_prior_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = LOGGER.raw_model_detections(Result(OBJECTS), 'fake.pt')
            first = STORAGE.CameraDataLogger(directory, mode='development').write_sample(observation(), raw, activity())
            before = Path(first['samples']).read_bytes()
            STORAGE.CameraDataLogger(directory, mode='minimal').write_sample(observation(), raw, activity())
            STORAGE.CameraDataLogger(directory, mode='development').write_sample(observation(), raw, activity())
            path = Path(first['samples'])
            self.assertTrue(path.read_bytes().startswith(before))
            self.assertEqual({file.name for file in Path(directory).glob('*.csv')}, {path.name})
            with path.open(encoding='utf-8', newline='') as stream:
                self.assertEqual(next(csv.reader(stream)), STORAGE.SAMPLE_FIELDS)
            rows = read_rows(path)
            self.assertEqual([row['recording_mode'] for row in rows], ['development', 'minimal', 'development'])
            self.assertEqual([row['activity_type'] for row in rows], ['PERSON_VISIBLE'] * 3)
            self.assertEqual(rows[1]['detections_json'], '')
            self.assertEqual(rows[1]['raw_person_detected'], '')
            self.assertEqual(rows[1]['person_detected'], '1')
            self.assertEqual(len(json.loads(rows[0]['detections_json'])), 3)
            self.assertEqual(len(json.loads(rows[2]['detections_json'])), 3)

    def test_json_in_csv_round_trips_unicode_quotes_commas_and_coordinates(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = LOGGER.raw_model_detections(Result(OBJECTS[:1]), 'fake.pt')
            raw[0]['class_name'] = '瓶子, "bottle"'
            saved = STORAGE.CameraDataLogger(directory).write_sample(observation(detection_count=1), raw, activity())
            rows = read_rows(saved['samples'])
            self.assertEqual(len(rows), 1)
            decoded = json.loads(rows[0]['detections_json'])
            self.assertEqual(decoded[0]['class_name'], '瓶子, "bottle"')
            self.assertEqual(decoded[0]['confidence'], OBJECTS[0][1])
            self.assertEqual([decoded[0][key] for key in ('bbox_x1', 'bbox_y1', 'bbox_x2', 'bbox_y2')], OBJECTS[0][2])

    def test_unknown_model_output_is_distinct_from_successful_zero_detections(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = STORAGE.CameraDataLogger(directory)
            writer.write_sample(observation(detection_count=None, person_detected=None, phone_detected=None,
                                            sampling_status='INFERENCE_ERROR', inference_status='ERROR'), [],
                                activity(activity_type='UNKNOWN', person_detected=None, phone_detected=None))
            writer.write_sample(observation(detection_count=0, person_detected=0), [],
                                activity(activity_type='NO_PERSON_DETECTED', person_detected=0))
            rows = read_rows(Path(directory) / 'camera_samples_2026-12-07.csv')
            self.assertEqual(rows[0]['detections_json'], '')
            self.assertEqual(rows[0]['raw_person_detected'], '')
            self.assertEqual(rows[0]['activity_type'], 'UNKNOWN')
            self.assertEqual(rows[1]['detections_json'], '[]')
            self.assertEqual(rows[1]['raw_person_detected'], '0')

    def test_raw_flags_and_processed_flags_are_not_overwritten_by_each_other(self):
        with tempfile.TemporaryDirectory() as directory:
            raw = LOGGER.raw_model_detections(Result(OBJECTS), 'fake.pt')
            saved = STORAGE.CameraDataLogger(directory).write_sample(
                observation(person_motion_score=0.021), raw,
                activity(activity_type='UNKNOWN', person_detected=None, phone_detected=None, person_motion_score=None),
            )
            row = read_rows(saved['samples'])[0]
            self.assertEqual(row['raw_person_detected'], '1')
            self.assertEqual(row['raw_phone_detected'], '0')
            self.assertEqual(row['person_detected'], '')
            self.assertEqual(row['phone_detected'], '')
            self.assertEqual(float(row['person_motion_score']), 0.021)
            self.assertEqual(len(json.loads(row['detections_json'])), 3)

    def test_conflicting_sample_ids_are_rejected_without_creating_output(self):
        for conflict in ('detection', 'activity'):
            with self.subTest(conflict=conflict), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / 'unwritten'
                raw = LOGGER.raw_model_detections(Result(OBJECTS), 'fake.pt')
                processed = activity()
                if conflict == 'detection':
                    raw[0]['sample_id'] = 'different-sample'
                else:
                    processed['sample_id'] = 'different-sample'
                with self.assertRaises(ValueError):
                    STORAGE.CameraDataLogger(target).write_sample(observation(), raw, processed)
                self.assertFalse(target.exists())

    def test_concurrent_writers_do_not_duplicate_headers_or_corrupt_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            def save(index):
                row = observation()
                STORAGE.CameraDataLogger(directory).write_sample(row, LOGGER.raw_model_detections(Result(OBJECTS), 'fake.pt'), activity())
                return row['sample_id']
            with ThreadPoolExecutor(max_workers=4) as workers:
                ids = set(workers.map(save, range(12)))
            rows = read_rows(Path(directory) / 'camera_samples_2026-12-07.csv')
            self.assertEqual(len(rows), 12)
            self.assertEqual({row['sample_id'] for row in rows}, ids)
            self.assertTrue(all(None not in row for row in rows))
            self.assertTrue(all(len(json.loads(row['detections_json'])) == 3 for row in rows))


class Frame:
    shape = (240, 320, 3)

    def copy(self):
        return Frame()


class Camera(ModuleType):
    """Finite fake OpenCV capture, with every read advancing a controllable clock."""
    WND_PROP_VISIBLE = 1
    COLOR_BGR2GRAY = 6
    error = RuntimeError

    def __init__(self, frames, clock):
        super().__init__('cv2')
        self.frames, self.clock = iter(frames), clock
        self.opened = True
        self.released = False

    def VideoCapture(self, url):
        self.opened = True
        return self

    def isOpened(self):
        return self.opened

    def read(self):
        try:
            frame = next(self.frames)
        except StopIteration:
            raise KeyboardInterrupt
        self.clock[0] += 1.1
        return (frame is not None), frame

    def release(self):
        self.opened = False
        self.released = True

    def resize(self, frame, size):
        return frame

    def cvtColor(self, frame, conversion):
        return frame


class CameraLoggingEndToEndTests(unittest.TestCase):
    def collect(self, target, *, mode='development', frames=None, predict_error=False,
                preprocessing_error=False, processing_error=False, objects=OBJECTS):
        clock = [0.0]
        camera = Camera([Frame()] if frames is None else frames, clock)
        ultralytics = ModuleType('ultralytics')
        ultralytics.__version__ = 'fake-test-version'
        model = ModuleType('fake_yolo')
        prediction_options = []

        def predict(frame, **options):
            prediction_options.append(options)
            if predict_error:
                raise RuntimeError('PRIVATE_BEHAVIOR_MARKER')
            return [Result(objects)]
        model.predict = predict
        ultralytics.YOLO = lambda path: model
        args = LOGGER.get_args(['--recording-mode', mode, '--data-dir', str(target), '--no-preview',
                                '--model', 'fake-yolo26m.pt', '--max-samples', '1'])
        console = io.StringIO()
        processing_patch = (patch.object(LOGGER, 'extract_detections', side_effect=RuntimeError('PRIVATE_BEHAVIOR_MARKER'))
                            if processing_error else contextlib.nullcontext())
        with patch.dict(sys.modules, {'cv2': camera, 'ultralytics': ultralytics}), \
                patch.object(LOGGER.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(LOGGER.time, 'sleep'), \
                patch.object(LOGGER, 'mean_motion', return_value=0.0123), \
                patch.object(LOGGER, 'person_region_motion', return_value=None), \
                contextlib.redirect_stdout(console), processing_patch:
            if preprocessing_error:
                camera.resize = lambda *args: (_ for _ in ()).throw(RuntimeError('PRIVATE_BEHAVIOR_MARKER'))
            LOGGER.run(args)
        return camera, console.getvalue(), prediction_options

    def test_development_pipeline_preserves_full_results_and_old_file(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            old = target / 'camera_motion_2026-12-07.csv'
            old.write_bytes(b'legacy,header\r\nhistorical,record\r\n')
            original = old.read_bytes()
            camera, _, options = self.collect(target)
            samples = read_rows(next(target.glob('camera_samples_*.csv')))
            self.assertEqual(len(samples), 1)
            sample = samples[0]
            detections = json.loads(sample['detections_json'])
            self.assertEqual(len(detections), 3)
            self.assertEqual({row['class_name'] for row in detections}, {'person', 'bottle'})
            self.assertEqual(sample['phone_detected'], '0')
            self.assertEqual(sample['raw_phone_detected'], '0')
            self.assertEqual(sample['raw_person_detected'], '1')
            ids = {row['sample_id'] for row in samples + detections}
            self.assertEqual(len(ids), 1)
            self.assertEqual({file.name for file in target.glob('*.csv')}, {old.name, 'camera_samples_' + sample['timestamp_utc'][:10] + '.csv'})
            self.assertEqual(old.read_bytes(), original)
            self.assertTrue(camera.released)
            self.assertTrue(options)
            self.assertNotIn('iou', options[0])
            for config in options:
                for flag in ('save', 'save_txt', 'save_crop', 'show', 'visualize', 'verbose'):
                    self.assertIs(config[flag], False)
            self.assertFalse(any(file.suffix.lower() in ('.jpg', '.png', '.mp4', '.avi') for file in target.rglob('*')))

    def test_zero_detection_pipeline_stores_observation_and_activity_in_one_row(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            self.collect(target, objects=())
            rows = read_rows(next(target.glob('camera_samples_*.csv')))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['detection_count'], '0')
            self.assertEqual(rows[0]['person_detected'], '0')
            self.assertEqual(rows[0]['raw_person_detected'], '0')
            self.assertEqual(rows[0]['sampling_status'], 'OBSERVED')
            self.assertEqual(rows[0]['activity_type'], 'NO_PERSON_DETECTED')
            self.assertEqual(json.loads(rows[0]['detections_json']), [])

    def test_processing_error_does_not_discard_successful_raw_model_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            self.collect(target, processing_error=True)
            rows = read_rows(next(target.glob('camera_samples_*.csv')))
            self.assertEqual(len(rows), 1)
            detections = json.loads(rows[0]['detections_json'])
            self.assertEqual(rows[0]['sampling_status'], 'PROCESSING_ERROR')
            self.assertEqual(rows[0]['inference_status'], 'OK')
            self.assertEqual(rows[0]['detection_count'], '3')
            self.assertEqual(len(detections), 3)
            self.assertIn('bottle', {row['class_name'] for row in detections})
            self.assertEqual(rows[0]['activity_type'], 'UNKNOWN')
            self.assertEqual(rows[0]['raw_person_detected'], '1')
            self.assertEqual(rows[0]['person_detected'], '')

    def test_error_samples_are_unknown_instead_of_absence(self):
        for stage in ('inference', 'preprocess', 'capture'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                self.collect(target, predict_error=stage == 'inference', preprocessing_error=stage == 'preprocess',
                             frames=[None] if stage == 'capture' else None)
                sample_rows = read_rows(next(target.glob('camera_samples_*.csv')))
                self.assertEqual(len(sample_rows), 1)
                row = sample_rows[0]
                self.assertEqual(row['sampling_status'], {'inference': 'INFERENCE_ERROR', 'preprocess': 'PREPROCESS_ERROR', 'capture': 'CAPTURE_ERROR'}[stage])
                self.assertEqual(row['person_detected'], '')
                self.assertEqual(row['phone_detected'], '')
                self.assertEqual(row['raw_person_detected'], '')
                self.assertEqual(row['raw_phone_detected'], '')
                self.assertEqual(row['detection_count'], '')
                self.assertEqual(row['activity_type'], 'UNKNOWN')
                self.assertEqual(row['detections_json'], '')

    def test_ephemeral_pipeline_never_creates_data_or_leaks_activity_to_console(self):
        for predict_error in (False, True):
            with self.subTest(predict_error=predict_error), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / 'must-not-exist'
                _, output, _ = self.collect(target, mode='ephemeral', predict_error=predict_error)
                self.assertFalse(target.exists())
                for private in ('PERSON_VISIBLE', 'person=', 'phone=', 'motion=', 'bottle', 'PRIVATE_BEHAVIOR_MARKER'):
                    self.assertNotIn(private, output)

    def test_minimal_pipeline_uses_one_sample_file_without_raw_details(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            self.collect(target, mode='minimal')
            paths = list(target.glob('*.csv'))
            self.assertEqual(len(paths), 1)
            self.assertTrue(paths[0].name.startswith('camera_samples_'))
            rows = read_rows(paths[0])
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['recording_mode'], 'minimal')
            self.assertEqual(rows[0]['activity_type'], 'PERSON_VISIBLE')
            self.assertEqual(rows[0]['person_detected'], '1')
            for field in ('detections_json', 'model_name', 'raw_person_detected', 'raw_phone_detected',
                          'detection_count', 'frame_width', 'confidence_threshold', 'error'):
                self.assertEqual(rows[0][field], '')


if __name__ == '__main__':
    unittest.main()
