"""Live pipeline checks with synthetic pixels, fake models, and temporary output."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import live_yolo as LIVE
from data_collection.Camera import camera_motion_logger as OLD_LOGGER
from data_collection.Camera.yolo_disagreement import SnapshotCapture
from data_collection.Camera.live_camera import LatestFrameReader as ActualLatestFrameReader


PHONE = (67, 0.83, [20, 30, 60, 110])
BOTTLE = (39, 0.54, [20, 30, 60, 110])
PERSON = (0, 0.92, [80, 0, 270, 235])
NAMES = {0: 'person', 39: 'bottle', 41: 'cup', 67: 'cell phone'}


class Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class Result:
    names = NAMES

    def __init__(self, pixels, objects):
        self.pixels = pixels.copy()
        self.boxes = SimpleNamespace(
            cls=Tensor([item[0] for item in objects]),
            conf=Tensor([item[1] for item in objects]),
            xyxy=Tensor([list(item[2]) for item in objects]), id=None,
        )

    def plot(self):
        return self.pixels.copy()


class Capture:
    def __init__(self, frames, events, clock):
        self.frames = iter(frames)
        self.events, self.clock = events, clock
        self.opened = True

    def isOpened(self):
        return self.opened

    def read(self):
        try:
            frame = next(self.frames)
        except StopIteration:
            raise AssertionError('Read beyond planned synthetic camera frames')
        self.clock[0] += 0.01
        self.events.append(('read', None if frame is None else int(frame[0, 0, 0])))
        return frame is not None, frame

    def release(self):
        self.events.append(('release',))
        self.opened = False


class FakeCV2(ModuleType):
    WND_PROP_VISIBLE = 1
    error = RuntimeError

    def __init__(self, capture, keys, events):
        super().__init__('cv2')
        self.capture, self.keys, self.events = capture, iter(keys), events
        self.visible = True

    def VideoCapture(self, url, *options):
        self.events.append(('open',))
        self.capture.opened = True
        return self.capture

    def imshow(self, name, image):
        self.visible = True
        self.events.append(('show', int(image[0, 0, 0])))

    def getWindowProperty(self, name, prop):
        return int(self.visible)

    def setWindowTitle(self, name, title):
        self.events.append(('title', title))

    def waitKey(self, delay):
        key = next(self.keys, -1)
        if key == 'close':
            self.visible = False
            return -1
        return key

    def destroyAllWindows(self):
        self.events.append(('destroy',))
        self.visible = False


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


class LiveYOLOTests(unittest.TestCase):
    def collect(self, directory, *, mode='benchmark', frames=None, keys=(),
                preview=False, recording_mode='development', warmup=0,
                fail_slots=(), zero_slots=(), mutate_slots=(), auto=False,
                close_preview_on_finish=True, cfg_defaults=None,
                timestamp_values=None, extra_args=(), reader_packets=None, snapshot_failure=False,
                use_real_reader=False, objects_by_slot=None):
        frames = ([np.full((240, 320, 3), 11, dtype=np.uint8)] if frames is None else frames)
        clock, events, calls, composites, media = [0.0], [], [], [], []
        capture = Capture(frames, events, clock)
        cv2 = FakeCV2(capture, keys, events)
        ultralytics = ModuleType('ultralytics')
        ultralytics.__version__ = 'synthetic-test-version'
        config_module = ModuleType('ultralytics.cfg')
        config_module.DEFAULT_CFG_DICT = {} if cfg_defaults is None else cfg_defaults
        loaded = []

        def yolo(path):
            name = Path(path).name
            slot = ('single' if mode == 'single' else
                    next(key for key in ('n', 's', 'm') if name == f'yolo26{key}.pt'))
            loaded.append(name)
            model = SimpleNamespace(predictor=SimpleNamespace(
                device=SimpleNamespace(type='cpu'), model=SimpleNamespace(end2end=False)))

            def predict(pixels, **options):
                before = pixels.copy()
                calls.append({'slot': slot, 'pixels': before, 'options': dict(options),
                              'warmup': not np.any(before)})
                clock[0] += 0.02
                if slot in fail_slots:
                    raise RuntimeError('PRIVATE_BEHAVIOR_MARKER')
                if slot in mutate_slots:
                    pixels[:] = 199
                objects = [] if slot in zero_slots else [PERSON, BOTTLE if slot == 'm' else PHONE]
                if objects_by_slot is not None and slot in objects_by_slot:
                    objects = objects_by_slot[slot]
                return [Result(pixels, objects)]

            model.predict = predict
            return model

        ultralytics.YOLO = yolo

        def compose(original, outputs, meta, state, cv2_module, numpy_module):
            composites.append({'original': original.copy(), 'meta': dict(meta),
                               'slots': list(outputs), 'state': dict(state)})
            return np.full((240, 960, 3), meta['frame_id'] % 255, dtype=np.uint8)

        def image_writer(path, image):
            if snapshot_failure:
                raise OSError('SYNTHETIC_DISK_FAILURE')
            # This is a deliberately synthetic test fixture, not camera media.
            media.append((Path(path).name, image.copy()))
            Path(path).write_bytes(b'synthetic-test-image')
            return True

        def snapshots(path, *, enabled=True):
            return SnapshotCapture(path, enabled=enabled, image_writer=image_writer)

        class FakeLatestReader:
            def __init__(self, factory, **kwargs):
                self.packets = iter(reader_packets or ())

            def start(self):
                events.append(('reader_start',))
                return self

            def read(self, timeout):
                events.append(('reader_read',))
                packet = next(self.packets)
                if packet is not None:
                    clock[0] += 0.01
                return packet

            def close(self, timeout):
                events.append(('reader_close',))
                return True

        cli = ['--mode', mode, '--output-dir', str(directory), '--warmup', str(warmup),
               '--no-visual-features',
               '--max-frames', str(len(frames)), '--display-scale', '1',
               '--auto-capture-policy', 'broad',
               '--capture-mode', 'latest' if reader_packets is not None else 'sequential']
        if close_preview_on_finish:
            cli.append('--close-preview-on-finish')
        if not preview:
            cli.append('--no-preview')
        if auto:
            cli.append('--auto-screenshots')
        cli += ['--recording-mode', recording_mode, *extra_args]
        args = LIVE.get_args(cli)
        console = io.StringIO()
        timestamps = (iter(timestamp_values) if timestamp_values is not None else
                      lambda: '2099-01-01T12:00:00.000Z')
        with patch.dict(sys.modules, {'cv2': cv2, 'ultralytics': ultralytics,
                                     'ultralytics.cfg': config_module}), \
                patch.object(LIVE.time, 'monotonic', side_effect=lambda: clock[0]), \
                patch.object(LIVE.time, 'perf_counter', side_effect=lambda: clock[0]), \
                patch.object(LIVE.time, 'sleep'), \
                patch.object(LIVE, 'timestamp_utc', side_effect=timestamps), \
                patch.object(LIVE, 'compose_display', side_effect=compose), \
                patch.object(LIVE, 'SnapshotCapture', side_effect=snapshots), \
                patch.object(LIVE, 'LatestFrameReader', ActualLatestFrameReader if use_real_reader else FakeLatestReader), \
                patch.object(OLD_LOGGER, 'activity_observation', side_effect=AssertionError('Activity classification called')), \
                patch.object(OLD_LOGGER, 'extract_detections', side_effect=AssertionError('Filtered detection summary called')), \
                contextlib.redirect_stdout(console):
            LIVE.run(args)
        return SimpleNamespace(events=events, calls=calls, composites=composites, media=media,
                               loaded=loaded, console=console.getvalue(), capture=capture)

    def test_benchmark_uses_one_capture_and_identical_pixels_with_common_options(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, preview=True,
                                  extra_args=['--conf', '0.31', '--iou', '0.47', '--imgsz', '320', '--max-det', '42'])
            self.assertEqual(output.loaded, ['yolo26n.pt', 'yolo26s.pt', 'yolo26m.pt'])
            self.assertEqual(sum(event[0] == 'open' for event in output.events), 1)
            self.assertEqual(sum(event[0] == 'read' for event in output.events), 1)
            self.assertEqual([call['slot'] for call in output.calls], ['n', 's', 'm'])
            self.assertTrue(all(np.array_equal(call['pixels'], output.calls[0]['pixels']) for call in output.calls))
            self.assertTrue(all(call['options'] == output.calls[0]['options'] for call in output.calls))
            self.assertEqual(output.composites[-1]['slots'], ['n', 's', 'm'])
            options = output.calls[0]['options']
            self.assertEqual((options['conf'], options['iou'], options['imgsz'], options['max_det']), (0.31, 0.47, 320, 42))
            for flag in ('save', 'save_txt', 'save_conf', 'save_crop', 'show', 'visualize', 'verbose', 'rect', 'half', 'augment'):
                self.assertIs(options[flag], False)
            self.assertIsNone(options['classes'])
            self.assertFalse(output.capture.opened)

    def test_latest_capture_uses_shared_new_frames_and_records_skips(self):
        def packet(value, source):
            return {'frame': np.full((240, 320, 3), value, dtype=np.uint8),
                    'sequence': source, 'source_frame_id': source,
                    'timestamp_utc': '2099-01-01T12:00:00.000Z',
                    'received_monotonic': 0.0, 'camera_status': 'CONNECTED', 'error': ''}
        with tempfile.TemporaryDirectory() as directory:
            packets = [packet(11, 1), packet(42, 41), None, packet(99, 98)]
            output = self.collect(directory, frames=[None, None], warmup=1, reader_packets=packets)
            real_calls = [call for call in output.calls if not call['warmup']]
            self.assertEqual([int(call['pixels'][0, 0, 0]) for call in real_calls], [42] * 3 + [99] * 3)
            self.assertEqual([call['slot'] for call in real_calls], ['n', 's', 'm'] * 2)
            self.assertFalse(any(event[0] == 'open' for event in output.events))
            self.assertEqual(sum(event[0] == 'reader_start' for event in output.events), 1)
            self.assertEqual(sum(event[0] == 'reader_close' for event in output.events), 1)
            rows = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual(len(rows), 2)
            configs = [json.loads(row['frame_config_json']) for row in rows]
            self.assertEqual([config['camera_frame_sequence'] for config in configs], [41, 98])
            self.assertEqual([config['skipped_camera_frames'] for config in configs], [40, 56])
            self.assertTrue(all(config['capture_policy'] == 'latest' for config in configs))
            self.assertTrue(all('capture_age_at_write_ms' in config for config in configs))
            self.assertEqual(LIVE.get_args([]).capture_mode, 'latest')

    def test_latest_capture_failure_and_recovery_keep_failure_evidence(self):
        failure = {'frame': None, 'sequence': 1, 'source_frame_id': 0,
                   'timestamp_utc': '2099-01-01T12:00:00.000Z', 'received_monotonic': 0.0,
                   'camera_status': 'DISCONNECTED', 'error': 'camera_read_failed',
                   'camera_failures_total': 1, 'last_failure_sequence': 1,
                   'last_failure_error': 'camera_read_failed',
                   'last_failure_timestamp_utc': '2099-01-01T12:00:00.000Z'}
        recovery = {**failure, 'frame': np.full((240, 320, 3), 33, dtype=np.uint8),
                    'sequence': 8, 'source_frame_id': 7, 'camera_status': 'CONNECTED', 'error': ''}
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, frames=[None, None], reader_packets=[failure, recovery])
            rows = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual([row['camera_status'] for row in rows], ['DISCONNECTED', 'CONNECTED'])
            self.assertEqual(rows[0]['n_inference_status'], 'NOT_RUN')
            self.assertEqual(rows[0]['n_raw_detections'], '')
            self.assertEqual(len(output.calls), 3)
            config = json.loads(rows[1]['frame_config_json'])
            self.assertEqual(config['camera_failures_total'], 1)
            self.assertEqual(config['last_capture_error'], 'camera_read_failed')

    def test_latest_capture_frozen_snapshot_survives_waiting_and_skipped_frames(self):
        def packet(value, source):
            return {'frame': np.full((240, 320, 3), value, dtype=np.uint8),
                    'sequence': source, 'source_frame_id': source,
                    'timestamp_utc': '2099-01-01T12:00:00.000Z',
                    'received_monotonic': 0.0, 'camera_status': 'CONNECTED', 'error': ''}
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, frames=[None, None], preview=True,
                                  reader_packets=[packet(11, 1), None, packet(22, 20)],
                                  keys=[ord(' '), ord('s'), ord('q')])
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual([row['frame_id'] for row in records], ['1'])
            original = next(image for name, image in output.media if name.endswith('_original.png'))
            self.assertTrue(np.all(original == 11))
            rows = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual(len(rows), 2)
            self.assertEqual(json.loads(rows[1]['frame_config_json'])['camera_frame_sequence'], 20)

    def test_actual_latest_reader_releases_camera_when_csv_write_fails(self):
        class BlockingCapture:
            def __init__(self):
                self.reads = 0
                self.releases = 0
                self.threads = []

            def isOpened(self):
                self.threads.append(threading.get_ident())
                return True

            def read(self):
                self.threads.append(threading.get_ident())
                self.reads += 1
                if self.reads == 1:
                    return True, np.full((240, 320, 3), 11, dtype=np.uint8)
                threading.Event().wait(0.05)
                return False, None

            def release(self):
                self.threads.append(threading.get_ident())
                self.releases += 1

        capture = BlockingCapture()
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(LIVE, '_open_capture', return_value=capture) as opened, \
                patch.object(LIVE.BenchmarkDataLogger, 'write_frame', side_effect=ValueError('incompatible CSV')):
            with self.assertRaisesRegex(ValueError, 'incompatible CSV'):
                self.collect(directory, reader_packets=[], use_real_reader=True)
        self.assertEqual(opened.call_count, 1)
        self.assertEqual(capture.releases, 1)
        self.assertEqual(len(set(capture.threads)), 1)
        self.assertNotEqual(capture.threads[0], threading.get_ident())

    def test_snapshot_failure_explains_cause_and_does_not_retry_every_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(directory, frames=frames, auto=True, snapshot_failure=True)
            self.assertEqual(output.console.count('Snapshot failed:'), 1)
            self.assertIn('SYNTHETIC_DISK_FAILURE', output.console)
            self.assertFalse(list(Path(directory).rglob('*.png')))
            self.assertEqual(len(read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')), 3)

    def test_strict_policy_suppresses_two_agreeing_models_but_keeps_full_raw_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory, auto=True, extra_args=['--auto-capture-policy', 'strict'],
                         objects_by_slot={'n': [PHONE], 's': [PHONE],
                                          'm': [(39, 0.92, [20, 30, 60, 110])]})
            self.assertFalse((Path(directory) / 'screenshots').exists())
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            self.assertEqual(json.loads(row['m_raw_detections'])[0]['class_name'], 'bottle')
            self.assertEqual(json.loads(row['frame_config_json'])['automatic_capture_policy'], 'strict')
            self.assertEqual(LIVE.get_args([]).auto_capture_policy, 'balanced')

    def test_strict_policy_saves_one_pair_for_three_high_confidence_different_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, auto=True, extra_args=['--auto-capture-policy', 'strict'],
                                  objects_by_slot={'n': [PHONE],
                                                   's': [(39, 0.82, [20, 30, 60, 110])],
                                                   'm': [(41, 0.85, [20, 30, 60, 110])]})
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual(len(output.media), 2)
            self.assertEqual(len({row['capture_id'] for row in records}), 1)
            self.assertTrue(all(row['disagreement_type'].startswith('MAJOR_') for row in records))
            config = json.loads(read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]['frame_config_json'])
            self.assertEqual(config['screenshot_region_cooldown_seconds'], 30)
            self.assertEqual(config['screenshot_min_interval_seconds'], 15)

    def test_balanced_policy_saves_clear_two_vs_one_and_still_obeys_cooldown(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(directory, frames=frames, preview=True, auto=True,
                                  extra_args=['--auto-capture-policy', 'balanced'],
                                  objects_by_slot={'n': [PHONE], 's': [PHONE],
                                                   'm': [(39, 0.54, [20, 30, 60, 110])]})
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual(len(output.media), 2)
            self.assertEqual(len({row['capture_id'] for row in records}), 1)
            self.assertTrue(all(row['disagreement_type'].startswith('SIGNIFICANT_') for row in records))
            self.assertIn('cooldown', output.composites[-1]['state']['snapshot_status'])
            rows = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(json.loads(row['m_raw_detections'])[0]['class_name'] == 'bottle' for row in rows))
            config = json.loads(rows[0]['frame_config_json'])
            self.assertEqual(config['automatic_capture_policy'], 'balanced')
            self.assertIs(config['automatic_capture_enabled'], True)
            self.assertEqual(config['disagreement_min_confidence'], 0.5)
            self.assertEqual(config['disagreement_match_iou'], 0.4)

    def test_balanced_agreement_shows_why_auto_capture_is_waiting(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, preview=True, auto=True,
                                  extra_args=['--auto-capture-policy', 'balanced'],
                                  objects_by_slot={slot: [PHONE] for slot in ('n', 's', 'm')})
            self.assertFalse(output.media)
            self.assertEqual(output.composites[-1]['state']['snapshot_status'],
                             'No qualifying disagreement (balanced)')

    def test_modern_sdk_uses_shared_fp32_quantize_option_without_deprecated_half(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, cfg_defaults={'quantize': None}, warmup=1)
            for call in output.calls:
                self.assertIsNone(call['options']['quantize'])
                self.assertNotIn('half', call['options'])
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            for slot in ('n', 's', 'm'):
                config = json.loads(row[slot + '_config_json'])
                self.assertIn('quantize', config)
                self.assertIsNone(config['quantize'])
                self.assertNotIn('half', config)

    def test_legacy_sdk_keeps_shared_fp32_half_option(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, cfg_defaults={'half': False}, warmup=1)
            for call in output.calls:
                self.assertIs(call['options']['half'], False)
                self.assertNotIn('quantize', call['options'])

    def test_received_frame_timestamp_replaces_attempt_time_but_failure_keeps_attempt(self):
        attempt, received = '2099-01-01T12:00:00.000Z', '2099-01-01T12:00:01.000Z'
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory, timestamp_values=[attempt, received])
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            self.assertEqual(row['timestamp_utc'], received)
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory, frames=[None], timestamp_values=[attempt])
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            self.assertEqual(row['timestamp_utc'], attempt)

    def test_model_config_preserves_requested_and_effective_postprocess_settings(self):
        args = LIVE.get_args(['--conf', '0.31', '--iou', '0.47', '--imgsz', '320', '--max-det', '42'])
        model = SimpleNamespace(predictor=SimpleNamespace(
            model=SimpleNamespace(end2end=True), device='cpu', imgsz=[320, 320],
            args=SimpleNamespace(conf=0.32, iou=0.46, max_det=41),
        ))
        config_module = ModuleType('ultralytics.cfg')
        config_module.DEFAULT_CFG_DICT = {'quantize': None}
        with patch.dict(sys.modules, {'ultralytics.cfg': config_module}):
            config = LIVE.model_config(model, args, warmed=True)
        self.assertEqual((config['conf'], config['iou'], config['imgsz'], config['max_det']),
                         (0.31, 0.47, 320, 42))
        self.assertEqual(config['effective_imgsz'], [320, 320])
        self.assertEqual(config['effective_confidence_threshold'], 0.32)
        self.assertEqual(config['effective_iou_threshold'], 0.46)
        self.assertEqual(config['effective_max_det'], 41)
        self.assertEqual(config['postprocess_mode'], 'ultralytics_end2end')

    def test_raw_labels_and_frame_identity_are_preserved_in_wide_and_long(self):
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory)
            root = Path(directory)
            wide = read_csv(root / 'yolo_comparison_2099-01-01.csv')
            long = read_csv(root / 'yolo_benchmark_detections_2099-01-01.csv')
            self.assertEqual(len(wide), 1)
            self.assertEqual(len(long), 6)
            self.assertEqual(json.loads(wide[0]['m_raw_detections'])[1]['class_name'], 'bottle')
            self.assertEqual(json.loads(wide[0]['n_raw_detections'])[1]['class_name'], 'cell phone')
            self.assertEqual({row['frame_id'] for row in long}, {wide[0]['frame_id']})
            self.assertEqual({row['session_id'] for row in long}, {wide[0]['session_id']})
            self.assertEqual({row['timestamp_utc'] for row in long}, {wide[0]['timestamp_utc']})
            source = np.full((240, 320, 3), 11, dtype=np.uint8)
            self.assertEqual(wide[0]['source_frame_sha256'], hashlib.sha256(source.tobytes()).hexdigest())
            self.assertAlmostEqual(float(wide[0]['inference_total_ms']), 60.0)
            self.assertEqual(json.loads(wide[0]['frame_config_json'])['classes'], None)
            self.assertFalse((root / 'screenshots').exists())

    def test_synthetic_warmup_is_not_recorded_as_camera_frames(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, warmup=1)
            self.assertEqual(len(output.calls), 6)
            self.assertEqual(sum(call['warmup'] for call in output.calls), 3)
            self.assertEqual(sum(event[0] == 'read' for event in output.events), 1)
            wide = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual(len(wide), 1)
            self.assertTrue(all(json.loads(wide[0][slot + '_config_json'])['warmup_succeeded'] for slot in ('n', 's', 'm')))

    def test_model_input_mutation_does_not_change_other_models_or_source(self):
        with tempfile.TemporaryDirectory() as directory:
            original = np.full((240, 320, 3), 11, dtype=np.uint8)
            output = self.collect(directory, frames=[original], mutate_slots=('n',))
            self.assertTrue(np.all(original == 11))
            self.assertTrue(all(np.all(call['pixels'] == 11) for call in output.calls))

    def test_failed_model_is_unknown_while_successful_zero_is_an_empty_list(self):
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory, fail_slots=('m',), zero_slots=('n',))
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            self.assertEqual(row['n_inference_status'], 'OK')
            self.assertEqual(json.loads(row['n_raw_detections']), [])
            self.assertNotEqual(row['m_inference_status'], 'OK')
            self.assertEqual(row['m_raw_detections'], '')
            self.assertTrue(json.loads(row['s_raw_detections']))
            self.assertAlmostEqual(float(row['inference_total_ms']), 60.0)

    def test_disconnected_attempt_does_not_run_models_or_report_zero_detections(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, frames=[None])
            self.assertFalse(output.calls)
            row = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')[0]
            self.assertEqual(row['camera_status'], 'DISCONNECTED')
            for slot in ('n', 's', 'm'):
                self.assertEqual(row[slot + '_inference_status'], 'NOT_RUN')
                self.assertEqual(row[slot + '_raw_detections'], '')

    def test_single_defaults_to_m_and_saves_no_activity_classification(self):
        self.assertEqual(LIVE.get_args([]).mode, 'single')
        self.assertEqual(LIVE.get_args([]).model, 'yolo26m.pt')
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, mode='single')
            self.assertEqual(output.loaded, ['yolo26m.pt'])
            paths = list(Path(directory).glob('*.csv'))
            self.assertEqual({path.name for path in paths}, {'camera_yolo_samples_2099-01-01.csv'})
            row = read_csv(paths[0])[0]
            self.assertNotIn('activity_type', row)
            self.assertEqual(len(json.loads(row['raw_detections'])), 2)

    def test_manual_snapshot_while_frozen_uses_the_shown_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(directory, frames=frames, preview=True, keys=[ord(' '), ord('s'), ord('q')])
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['frame_id'], '1')
            self.assertEqual(records[0]['disagreement_type'], 'MANUAL')
            self.assertEqual(len(output.media), 2)
            comparison = next(image for name, image in output.media if name.endswith('_comparison.png'))
            original = next(image for name, image in output.media if name.endswith('_original.png'))
            self.assertTrue(np.all(comparison == 1))
            self.assertTrue(np.all(original == 11))
            wide = read_csv(Path(directory) / 'yolo_comparison_2099-01-01.csv')
            self.assertEqual(len(wide), 3)
            self.assertEqual(records[0]['session_id'], wide[0]['session_id'])

    def test_finished_preview_keeps_same_frame_available_for_manual_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, preview=True, close_preview_on_finish=False,
                                  keys=[-1, ord('s'), ord('q')])
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual(sum(event[0] == 'read' for event in output.events), 1)
            self.assertEqual({row['frame_id'] for row in records}, {'1'})
            self.assertTrue(any('FINISHED' in item['state']['camera_status'] for item in output.composites))
            self.assertEqual(len(output.media), 2)
            self.assertFalse(output.capture.opened)

    def test_window_close_stops_before_another_camera_read(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22)]
            output = self.collect(directory, preview=True, frames=frames, keys=['close'])
            self.assertEqual(sum(event[0] == 'read' for event in output.events), 1)
            self.assertFalse(output.capture.opened)
            self.assertIn(('destroy',), output.events)

    def test_zero_auto_limit_keeps_raw_data_without_images(self):
        with tempfile.TemporaryDirectory() as directory:
            output = self.collect(directory, auto=True, extra_args=['--max-auto-screenshots', '0'])
            self.assertFalse(output.media)
            self.assertTrue((Path(directory) / 'yolo_comparison_2099-01-01.csv').exists())
            self.assertFalse((Path(directory) / 'screenshots').exists())

    def test_minimal_keeps_complete_wide_raw_output_without_duplicate_long_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            self.collect(directory, recording_mode='minimal')
            csv_paths = list(Path(directory).glob('*.csv'))
            self.assertEqual([path.name for path in csv_paths], ['yolo_comparison_2099-01-01.csv'])
            row = read_csv(csv_paths[0])[0]
            self.assertEqual([item['class_name'] for item in json.loads(row['m_raw_detections'])],
                             ['person', 'bottle'])

    def test_auto_capture_is_opt_in_and_default_cooldown_limits_repetition(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(directory, frames=frames, auto=True)
            self.assertEqual(len(output.media), 2)
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertTrue(records)
            self.assertEqual(len({row['capture_id'] for row in records}), 1)
            self.assertEqual({row['frame_id'] for row in records}, {'1'})
            self.assertTrue(all(row['disagreement_type'] != 'MANUAL' for row in records))

    def test_a_key_enables_capture_for_later_frames_and_q_stops_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(directory, frames=frames, preview=True, keys=[ord('a'), ord('q')])
            records = read_csv(Path(directory) / 'yolo_disagreements_2099-01-01.csv')
            self.assertEqual({row['frame_id'] for row in records}, {'2'})
            self.assertEqual(sum(event[0] == 'read' for event in output.events), 2)
            self.assertEqual(len(output.media), 2)

    def test_ephemeral_blocks_manual_and_automatic_media_and_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'must-not-be-created'
            frames = [np.full((240, 320, 3), value, dtype=np.uint8) for value in (11, 22, 33)]
            output = self.collect(target, frames=frames, preview=True, auto=True,
                                  recording_mode='ephemeral', fail_slots=('m',),
                                  keys=[ord('s'), ord('a'), ord('q')])
            self.assertFalse(target.exists())
            self.assertFalse(output.media)
            self.assertNotIn('bottle', output.console)
            self.assertNotIn('PRIVATE_BEHAVIOR_MARKER', output.console)

    def test_real_opencv_compositor_renders_three_panels_and_all_raw_boxes(self):
        try:
            import cv2
        except ImportError:
            self.skipTest('OpenCV is not installed; fake pipeline tests still run')
        labels, rectangles = [], []

        class DrawRecorder:
            def __getattr__(self, name):
                return getattr(cv2, name)

            def putText(self, image, text, *args, **kwargs):
                labels.append(text)
                return cv2.putText(image, text, *args, **kwargs)

            def rectangle(self, image, *args, **kwargs):
                rectangles.append(args)
                return cv2.rectangle(image, *args, **kwargs)

        original = np.full((240, 320, 3), 11, dtype=np.uint8)
        outputs = {}
        for slot in ('n', 's', 'm'):
            objects = [PERSON, BOTTLE if slot == 'm' else PHONE]
            outputs[slot] = {
                'model_name': f'yolo26{slot}.pt', 'annotated_frame': None,
                'inference_ms': 20.0, 'inference_status': 'OK',
                'raw_detections': [
                    {'class_name': NAMES[class_id], 'confidence': confidence, 'bbox_xyxy': bbox}
                    for class_id, confidence, bbox in objects
                ],
            }
        meta = {'frame_id': 7, 'camera_status': 'CONNECTED', 'overall_fps': 12.5}
        state = {'auto': True, 'auto_count': 1, 'max_auto': 100, 'paused': True,
                 'scale': 1, 'snapshot_status': 'Saved synthetic comparison'}
        result = LIVE.compose_display(original, outputs, meta, state, DrawRecorder(), np)
        self.assertEqual(result.shape, (414, 960, 3))
        self.assertEqual(len(rectangles), 6)
        self.assertTrue(all(f'{slot.upper()} | yolo26{slot}.pt' in labels for slot in ('n', 's', 'm')))
        self.assertEqual(labels.count('Frame 7 | 20.0 ms'), 3)
        self.assertEqual(labels.count('cell phone 0.83'), 2)
        self.assertIn('bottle 0.54', labels)
        self.assertIn('FROZEN VIEW - collection continues', labels)
        self.assertTrue(np.all(original == 11))


if __name__ == '__main__':
    unittest.main()
