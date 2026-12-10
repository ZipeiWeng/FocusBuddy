"""Same-frame Pose experiments and append-only human landmark evaluation.

Live defaults to RAM only. Development explicitly records predictions; S saves
an unmodified source frame only with --allow-snapshots. No activity labels,
smoothing, hand ROI, media recording, or accuracy claim without human truth.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from uuid import uuid4

if __package__:
    from .camera_data_logging import _directory_lock, _row_text, _timestamp
    from .yolo_benchmark_logging import append_tables
else:
    from camera_data_logging import _directory_lock, _row_text, _timestamp
    from yolo_benchmark_logging import append_tables


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / 'data/Camera/cameraActivityDataCollection/pose_accuracy'
LANDMARKS = {11: 'left_shoulder', 12: 'right_shoulder', 13: 'left_elbow',
             14: 'right_elbow', 15: 'left_wrist', 16: 'right_wrist'}
VISIBILITIES = ('visible', 'occluded', 'out_of_frame', 'uncertain')
FRAME_FIELDS = ['schema_version', 'record_id', 'session_id', 'frame_id', 'timestamp_utc', 'camera_status',
                'frame_width', 'frame_height', 'processing_fps', 'frame_age_ms',
                'processing_ms', 'variants_json', 'yolo_json', 'config_json', 'error']
GT_FIELDS = ['schema_version', 'annotated_at_utc', 'revision', 'session_id', 'frame_id',
             'landmark_id', 'landmark_name', 'visibility', 'x_px', 'y_px',
             'frame_width', 'frame_height', 'source', 'note']
METRIC_FIELDS = ['schema_version', 'computed_at_utc', 'variant', 'policy', 'landmark_id',
                 'landmark_name', 'visible_gt_count', 'accepted_visible_predictions',
                 'coverage', 'mean_pixel_error', 'median_pixel_error', 'p95_pixel_error',
                 'invisible_gt_count', 'accepted_invisible_predictions',
                 'invisible_output_rate', 'inference_failures', 'ground_truth_sha256']


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _integer(value, name, minimum=0):
    number = _finite(value)
    if number is None or int(number) != number or number < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return int(number)


def _read(path, fields=None):
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if fields is not None and reader.fieldnames != fields:
            raise ValueError(f'Incompatible CSV header: {path.name}')
        return list(reader)


def write_frame(directory, frame, *, recording_mode='ephemeral'):
    """Record all variants in one UTC-dated row; ephemeral never creates files."""
    if recording_mode not in ('ephemeral', 'development'):
        raise ValueError('Pose benchmark mode must be ephemeral or development')
    row = deepcopy(frame)
    row['schema_version'] = 'pose_accuracy_frames_v1'
    row.setdefault('record_id', uuid4().hex)
    _, row['timestamp_utc'] = _timestamp(row['timestamp_utc'])
    has_frame = row.get('frame_id') is not None
    if not row.get('session_id'):
        raise ValueError('A session_id and nonnegative frame_id are required')
    if has_frame:
        row['frame_id'] = _integer(row['frame_id'], 'frame_id')
    if not has_frame and row.get('camera_status') == 'CONNECTED':
        raise ValueError('A connected source image requires its frame_id')
    # Check serializability even in ephemeral mode; never silently lose raw fields.
    json.dumps(row, ensure_ascii=False, allow_nan=False)
    if recording_mode == 'ephemeral':
        return None
    directory = Path(directory)
    path = directory / f"pose_accuracy_frames_{row['timestamp_utc'][:10]}.csv"
    append_tables(directory, [(path, FRAME_FIELDS, [row])])
    return path


def save_selected_frame(directory, image, frame, *, recording_mode, allow_snapshots=False, cv2_module=None):
    """Explicit S-key snapshot: same source pixels plus all predictions, no overlays."""
    if recording_mode != 'development' or not allow_snapshots:
        raise ValueError('Snapshots require development and --allow-snapshots')
    if cv2_module is None:
        import cv2 as cv2_module
    ok, encoded = cv2_module.imencode('.png', image)
    if not ok:
        raise RuntimeError('Source frame PNG encoding failed')
    directory = Path(directory) / 'selected_frames'
    identifier = uuid4().hex[:12]
    image_path = directory / f'pose_{identifier}.png'
    metadata_path = directory / f'pose_{identifier}.json'
    metadata = deepcopy(frame)
    metadata.update(image_path=image_path.name, image_sha256=hashlib.sha256(encoded.tobytes()).hexdigest(),
                    source='explicit_manual_source_frame_not_ai_edited')
    payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2)
    directory.mkdir(parents=True, exist_ok=True)
    with image_path.open('xb') as stream:
        stream.write(encoded.tobytes())
    with metadata_path.open('x', encoding='utf-8') as stream:
        stream.write(payload)
    return metadata_path


def append_ground_truth(directory, *, session_id, frame_id, frame_width, frame_height,
                        labels, source='', note='', annotated_at_utc=None):
    """Append revisions for this frame's anatomical joint IDs; never replace GT."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError('session_id is required')
    frame_id = _integer(frame_id, 'frame_id')
    frame_width = _integer(frame_width, 'frame_width', 1)
    frame_height = _integer(frame_height, 'frame_height', 1)
    prepared, identifiers = [], set()
    _, now = _timestamp(annotated_at_utc or _now())
    for label in labels:
        identifier = _integer(label['landmark_id'], 'landmark_id')
        visibility = label['visibility']
        if identifier not in LANDMARKS or identifier in identifiers or visibility not in VISIBILITIES:
            raise ValueError('Unique shoulder/elbow/wrist IDs and valid visibility are required')
        identifiers.add(identifier)
        x, y = _finite(label.get('x_px')), _finite(label.get('y_px'))
        if visibility == 'visible':
            if x is None or y is None or not 0 <= x < frame_width or not 0 <= y < frame_height:
                raise ValueError('Visible ground truth requires in-frame pixel coordinates')
        elif x is not None or y is not None:
            raise ValueError('Invisible/uncertain ground truth must not invent coordinates')
        prepared.append({'schema_version': 'pose_accuracy_gt_v1', 'annotated_at_utc': now,
                         'session_id': session_id, 'frame_id': frame_id, 'landmark_id': identifier,
                         'landmark_name': LANDMARKS[identifier], 'visibility': visibility,
                         'x_px': x, 'y_px': y, 'frame_width': frame_width, 'frame_height': frame_height,
                         'source': source, 'note': note})
    directory = Path(directory)
    path = directory / 'pose_ground_truth_v1.csv'
    with _directory_lock(directory):
        existing = _read(path, GT_FIELDS)
        for row in prepared:
            revisions = [int(old['revision']) for old in existing if
                         (old['session_id'], int(old['frame_id']), int(old['landmark_id'])) ==
                         (session_id, frame_id, row['landmark_id'])]
            row['revision'] = max(revisions, default=0) + 1
        header = not path.exists() or path.stat().st_size == 0
        with path.open('a', encoding='utf-8', newline='') as stream:
            stream.write(_row_text(GT_FIELDS, prepared, header))
            stream.flush()
            os.fsync(stream.fileno())
    return prepared


def latest_ground_truth(rows):
    latest = {}
    for value in rows:
        row = dict(value)
        key = (str(row['session_id']), int(row['frame_id']), int(row['landmark_id']))
        if key not in latest or int(row['revision']) > int(latest[key]['revision']):
            latest[key] = row
        elif int(row['revision']) == int(latest[key]['revision']) and row != latest[key]:
            raise ValueError('Conflicting duplicate ground truth revision')
    return list(latest.values())


def _variants(frame):
    value = frame.get('variants_json', {})
    return json.loads(value) if isinstance(value, str) else value


def _planned_variants(frame):
    """None means legacy metadata; an explicit empty plan remains empty."""
    configuration = frame.get('config_json') or {}
    if isinstance(configuration, str):
        configuration = json.loads(configuration)
    if 'expected_variants' not in configuration:
        return None
    names = configuration['expected_variants']
    if not isinstance(names, (list, tuple)) or any(not isinstance(name,str) or not name for name in names):
        raise ValueError('expected_variants must be a list of nonempty variant names')
    return set(names)


def evaluate_predictions(frames, annotations):
    """Pixel error only for explicitly visible GT; report acceptance separately.

    Raw means model-returned finite in-frame coordinates irrespective of model
    visibility; reliable additionally requires the pipeline's usability flag.
    Invisible output rates are hypothesis/acceptance counts, not a claim that
    every inferred hidden model coordinate is an implementation error.
    """
    truth = latest_ground_truth(annotations)
    by_frame = {}
    session_variants = {}
    for frame in frames:
        if frame.get('camera_status', 'CONNECTED') != 'CONNECTED' or frame.get('frame_id') in (None, ''):
            continue
        key = (str(frame['session_id']), int(frame['frame_id']))
        planned = _planned_variants(frame)
        prior_plan = _planned_variants(by_frame[key]) if key in by_frame else None
        if key in by_frame and (_variants(by_frame[key]) != _variants(frame) or
                                int(by_frame[key]['frame_width']) != int(frame['frame_width']) or
                                int(by_frame[key]['frame_height']) != int(frame['frame_height']) or
                                (planned is not None and prior_plan is not None and planned != prior_plan)):
            raise ValueError('Conflicting predictions for the same session/frame')
        # Prefer explicit metadata if a CSV/sidecar pair repeats the same frame.
        if key not in by_frame or planned is not None or prior_plan is None:
            by_frame[key] = frame
        names = session_variants.setdefault(key[0],set())
        names.update(_variants(frame))
        names.update(planned or ())
    groups = {}
    for gt in truth:
        if gt['visibility'] not in VISIBILITIES:
            raise ValueError('Unknown human ground truth visibility label')
        if int(gt['landmark_id']) not in LANDMARKS:
            raise ValueError('Human ground truth landmark is not a supported joint')
        frame = by_frame.get((str(gt['session_id']), int(gt['frame_id'])))
        if frame is None or gt['visibility'] == 'uncertain':
            continue
        width, height = int(frame['frame_width']), int(frame['frame_height'])
        if (width, height) != (int(gt['frame_width']), int(gt['frame_height'])):
            raise ValueError('GT and prediction frame dimensions differ')
        identifier = int(gt['landmark_id'])
        # A Full-only session must never acquire Heavy failures from a different
        # session. Explicit per-frame plans also support enabling/disabling a
        # variant during one run; a planned missing result is still a failure.
        planned = _planned_variants(frame)
        variants_for_frame = planned if planned is not None else session_variants[str(gt['session_id'])]
        for variant in sorted(variants_for_frame):
            observation = _variants(frame).get(variant, {'status': 'NOT_RUN', 'landmarks': []})
            point = next((item for item in observation.get('landmarks') or [] if
                          int(item.get('pose_index', 0)) == 0 and int(item['landmark_id']) == identifier), None)
            x = _finite(point.get('x')) if point else None
            y = _finite(point.get('y')) if point else None
            finite = observation.get('status') == 'OK' and x is not None and y is not None
            inside = finite and 0 <= x <= 1 and 0 <= y <= 1
            for policy in ('raw', 'reliable'):
                accepted = bool(inside and (policy == 'raw' or point.get('reliable', False)))
                for joint in (identifier, -1):
                    key = (variant, policy, joint)
                    current = groups.setdefault(key, {'visible_gt_count': 0, 'accepted_visible_predictions': 0,
                        'invisible_gt_count': 0, 'accepted_invisible_predictions': 0,
                        'inference_failures': 0, '_errors': []})
                    current['inference_failures'] += observation.get('status') not in ('OK', 'NO_POSE')
                    if gt['visibility'] == 'visible':
                        current['visible_gt_count'] += 1
                        if accepted:
                            current['accepted_visible_predictions'] += 1
                            current['_errors'].append(math.hypot(x * width - float(gt['x_px']),
                                                                  y * height - float(gt['y_px'])))
                    else:
                        current['invisible_gt_count'] += 1
                        current['accepted_invisible_predictions'] += accepted
    result = []
    for (variant, policy, identifier), values in sorted(groups.items()):
        errors = sorted(values.pop('_errors'))
        visible, invisible = values['visible_gt_count'], values['invisible_gt_count']
        result.append({'variant': variant, 'policy': policy, 'landmark_id': identifier,
            'landmark_name': 'all_labelled_joints' if identifier == -1 else LANDMARKS[identifier], **values,
            'coverage': values['accepted_visible_predictions'] / visible if visible else None,
            'mean_pixel_error': statistics.mean(errors) if errors else None,
            'median_pixel_error': statistics.median(errors) if errors else None,
            'p95_pixel_error': errors[max(0, math.ceil(len(errors) * .95) - 1)] if errors else None,
            'invisible_output_rate': values['accepted_invisible_predictions'] / invisible if invisible else None})
    return result


def read_predictions(path):
    path = Path(path)
    if path.suffix.lower() == '.json':
        return [json.loads(path.read_text(encoding='utf-8'))]
    return _read(path, FRAME_FIELDS)


def annotate_selected(path, directory):
    """Interactive original-frame GT; no model overlay biases the click target."""
    import cv2
    import numpy as np
    path = Path(path)
    frame = json.loads(path.read_text(encoding='utf-8'))
    image_path = path.parent / frame['image_path']
    data = image_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != frame.get('image_sha256'):
        raise ValueError('Selected source frame hash changed; do not label edited comparison images')
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (int(frame['frame_height']), int(frame['frame_width'])):
        raise ValueError('Selected source image dimensions do not match predictions')
    height, width = image.shape[:2]
    scale = min(3.0, 1200 / width, 650 / height)
    display_width, display_height = round(width * scale), round(height * scale)
    labels, clicked = [], []
    title = 'FocusBuddy Ground Truth - anatomical LEFT/RIGHT'
    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    def click(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and 84 <= y < 84 + display_height:
            clicked[:] = [(min(width - 1, x * width / display_width),
                           min(height - 1, (y - 84) * height / display_height))]
    cv2.setMouseCallback(title, click)
    try:
        while len(labels) < len(LANDMARKS):
            identifier = tuple(LANDMARKS)[len(labels)]
            canvas = np.zeros((84 + display_height, display_width, 3), np.uint8)
            canvas[84:] = cv2.resize(image, (display_width, display_height))
            cv2.putText(canvas, f'{len(labels)+1}/6: {LANDMARKS[identifier]} (person\'s own side)',
                        (8, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1)
            cv2.putText(canvas, 'Click visible joint | O occluded | F outside | U uncertain | B back | Q abort',
                        (8, 58), cv2.FONT_HERSHEY_SIMPLEX, .42, (255,255,255), 1)
            cv2.imshow(title, canvas)
            key = cv2.waitKey(30) & 255
            if key in (ord('q'), 27) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return []
            if key == ord('b') and labels:
                labels.pop()
                clicked.clear()
                continue
            visibility = {ord('o'): 'occluded', ord('f'): 'out_of_frame', ord('u'): 'uncertain'}.get(key)
            if clicked:
                x, y = clicked.pop()
                labels.append({'landmark_id': identifier, 'visibility': 'visible', 'x_px': x, 'y_px': y})
            elif visibility:
                labels.append({'landmark_id': identifier, 'visibility': visibility})
        return append_ground_truth(directory, session_id=frame['session_id'], frame_id=int(frame['frame_id']),
            frame_width=width, frame_height=height, labels=labels, source=str(path),
            note='Manual original-frame pixel annotation; left/right are anatomical')
    finally:
        cv2.destroyWindow(title)


def infer_variants(frame, *, timestamp_ms, timestamp_seconds, yolo, observers, evaluator, padding=.35):
    """One owned camera frame is passed to every independent VIDEO observer."""
    if __package__:
        from .pose_input import prepare_pose_input, map_pose_to_frame
    else:
        from pose_input import prepare_pose_input, map_pose_to_frame
    results = {}
    for variant in ('full_raw', 'heavy_raw', 'full_person_crop'):
        if variant not in observers:
            continue
        started = time.perf_counter()
        mode = 'person_crop' if variant == 'full_person_crop' else 'full_frame'
        try:
            pixels, metadata = prepare_pose_input(frame, yolo, mode=mode, padding=padding)
            observed = observers[variant].observe(pixels.copy(), timestamp_ms)
            results[variant] = map_pose_to_frame(observed, metadata)
        except Exception as error:
            results[variant] = {'status': 'ERROR', 'landmarks': [], 'inference_ms': None,
                'model_name': str(getattr(observers[variant], 'model_name', variant)), 'config': {},
                'error': f'{type(error).__name__}: {str(error)[:200]}'}
        results[variant]['variant_processing_ms'] = round((time.perf_counter()-started)*1000, 3)
    started = time.perf_counter()
    people = [item for item in yolo.get('raw_detections') or () if isinstance(item,dict) and
              (str(item.get('class_name','')).casefold() == 'person' or
               (not item.get('class_name') and item.get('class_id') == 0))]
    ambiguity = 'MULTIPLE_PERSONS' if yolo.get('inference_status') == 'OK' and len(people)>1 else None
    results['full_reliability'] = evaluator.evaluate(results['full_raw'], timestamp_seconds=timestamp_seconds,
        frame_size=(frame.shape[1], frame.shape[0]),scene_ambiguity=ambiguity)
    results['full_reliability']['variant_processing_ms'] = round((time.perf_counter()-started)*1000, 3)
    results['full_reliability'].setdefault('config', {})['base_full_inference_shared'] = True
    return results


def _preview(image, variants, metadata):
    import cv2
    import numpy as np
    if __package__:
        from .pose_observation import draw_pose_overlay
    else:
        from pose_observation import draw_pose_overlay
    panels = []
    for name, observation in variants.items():
        rendered = deepcopy(observation)
        if name != 'full_reliability':
            for point in rendered.get('landmarks') or []:
                point['reliable'] = point.get('score_qualified', point.get('reliable', False))
        picture = draw_pose_overlay(image, rendered, cv2)
        if name == 'full_reliability':
            for point in rendered.get('landmarks') or []:
                if point.get('reliable') or int(point.get('landmark_id', -1)) not in LANDMARKS:
                    continue
                x, y = _finite(point.get('x')), _finite(point.get('y'))
                if x is not None and y is not None and 0 <= x <= 1 and 0 <= y <= 1:
                    cv2.circle(picture, (min(image.shape[1]-1, round(x*image.shape[1])),
                                        min(image.shape[0]-1, round(y*image.shape[0]))),
                               4, (40,40,230), 1, cv2.LINE_AA)
        picture = cv2.resize(picture, (480, round(image.shape[0] * 480/image.shape[1])))
        panel = np.zeros((picture.shape[0]+72, 480, 3), np.uint8)
        panel[72:] = picture
        cv2.putText(panel, name, (8,25), cv2.FONT_HERSHEY_SIMPLEX,.57,(255,255,255),1)
        text = f"{observation['status']} | {observation.get('inference_ms')} ms | frame {metadata['frame_id']}"
        cv2.putText(panel,text,(8,51),cv2.FONT_HERSHEY_SIMPLEX,.42,(220,220,220),1)
        panels.append(panel)
    while len(panels) < 4:
        panels.append(np.zeros_like(panels[0]))
    output = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:4])))
    footer = np.zeros((48, output.shape[1], 3), np.uint8)
    cv2.putText(footer, f"FPS {metadata.get('processing_fps',0):.2f} | Frame age {metadata.get('frame_age_ms',0):.0f} ms | S: opt-in source frame | Q: quit",
                (8,20), cv2.FONT_HERSHEY_SIMPLEX,.45,(235,235,235),1)
    cv2.putText(footer, 'Filtered red rings: rejected/unknown positions; no skeleton links. No quantitative accuracy without GT.',
                (8,40), cv2.FONT_HERSHEY_SIMPLEX,.4,(200,200,200),1)
    return np.vstack((output,footer))


def run_live(args):
    import cv2
    import numpy as np
    from ultralytics import YOLO
    if __package__:
        from .live_camera import LatestFrameReader
        from .live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models
        from .pose_observation import PoseObserver
        from .pose_reliability import PoseReliabilityEvaluator
    else:
        from live_camera import LatestFrameReader
        from live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models
        from pose_observation import PoseObserver
        from pose_reliability import PoseReliabilityEvaluator
    common = yolo_args(['--camera-url',args.camera_url,'--camera-timeout',str(args.camera_timeout),
                        '--imgsz',str(args.imgsz),'--recording-mode','ephemeral','--no-preview'])
    model = YOLO(args.yolo_model)
    model_dir = Path(__file__).resolve().parent / 'models'
    observers = {'full_raw': PoseObserver(args.full_model or model_dir / 'pose_landmarker_full.task',
                                         running_mode='IMAGE'),
                 'full_person_crop': PoseObserver(args.full_model or model_dir / 'pose_landmarker_full.task',
                                                 running_mode='IMAGE')}
    if args.heavy:
        observers['heavy_raw'] = PoseObserver(args.heavy_model or model_dir / 'pose_landmarker_heavy.task',
                                              running_mode='IMAGE')
    evaluator = PoseReliabilityEvaluator()
    reader = LatestFrameReader(lambda: _open_capture(cv2,common), timestamp=_now).start()
    session_id, title = uuid4().hex, 'FocusBuddy Pose Accuracy - same source frame'
    first = time.monotonic()
    count, warmed, duration_sums, duration_counts = 0, False, {}, {}
    variant_sums, statuses, reliable_counts, crop_modes, crop_fallbacks = {}, {}, {}, {}, {}
    seen_failures, processing_start = 0, None
    frozen, displayed_image, displayed_values, displayed_canvas = False, None, None, None
    try:
        while not args.max_seconds or time.monotonic()-first < args.max_seconds:
            packet = reader.read(timeout=.1)
            if packet is None:
                if not args.no_preview and cv2.waitKey(1) & 255 in (ord('q'),27):
                    break
                continue
            now = time.monotonic()
            if packet.get('camera_failures_total',0) > seen_failures:
                evaluator.reset('CAMERA_DISCONNECTED')
            seen_failures = packet.get('camera_failures_total',0)
            image = packet.get('frame')
            if image is None:
                evaluator.reset('CAMERA_DISCONNECTED')
                values = {'schema_version':'pose_accuracy_frames_v1','session_id':session_id,
                    'record_id':uuid4().hex,'frame_id':None,'timestamp_utc':packet['timestamp_utc'],
                    'camera_status':'DISCONNECTED','frame_width':0,'frame_height':0,'variants_json':{},
                    'yolo_json':{},'config_json':{'camera_sequence':packet['sequence'],
                    'last_good_source_frame_id':packet['source_frame_id']},'error':packet.get('error','')}
                write_frame(args.output_dir,values,recording_mode=args.recording_mode)
                if not args.no_preview:
                    unavailable = np.zeros((220,960,3),np.uint8)
                    cv2.putText(unavailable,'Camera DISCONNECTED - no current pose',(20,90),
                                cv2.FONT_HERSHEY_SIMPLEX,.8,(80,80,255),2)
                    cv2.imshow(title,unavailable)
                    if cv2.waitKey(1)&255 in (ord('q'),27):
                        break
                    frozen = False
                    displayed_image = displayed_values = displayed_canvas = None
                continue
            if not warmed:
                warmup_models({'single':model},image,common)
                blank = np.zeros_like(image)
                for observer in observers.values():
                    for stamp in (0,1,2):
                        observer.observe(blank,stamp)
                warmed = True
            started = time.perf_counter()
            if processing_start is None:
                processing_start = time.monotonic()
            yolo = infer_frame(model,args.yolo_model,image,common,warmed=warmed)
            ts = packet['received_monotonic']
            variants = infer_variants(image,timestamp_ms=int(ts*1000),timestamp_seconds=ts,yolo=yolo,
                observers=observers,evaluator=evaluator,padding=args.crop_padding)
            count += 1
            elapsed = time.monotonic()-processing_start
            values = {'schema_version':'pose_accuracy_frames_v1','record_id':uuid4().hex,
                'session_id':session_id,'frame_id':packet['source_frame_id'],
                'timestamp_utc':packet['timestamp_utc'],'camera_status':'CONNECTED',
                'frame_width':image.shape[1],'frame_height':image.shape[0],
                'processing_fps':count/max(.001,elapsed),'frame_age_ms':(time.monotonic()-ts)*1000,
                'processing_ms':(time.perf_counter()-started)*1000,'variants_json':variants,
                'yolo_json':{k:v for k,v in yolo.items() if k != 'annotated_frame'},
                'config_json':{'input':'same_frame_unmirrored','crop_padding':args.crop_padding,
                               'heavy_requested':args.heavy,'smoothing_enabled':False,
                               'pose_running_mode':'IMAGE','camera_sequence':packet['sequence'],
                               'expected_variants':list(variants)},'error':''}
            write_frame(args.output_dir,values,recording_mode=args.recording_mode)
            for name, result in variants.items():
                status = result.get('status','UNKNOWN')
                statuses.setdefault(name,{})[status] = statuses.get(name,{}).get(status,0)+1
                counts = reliable_counts.setdefault(name,{joint:0 for joint in LANDMARKS.values()})
                for point in result.get('landmarks') or []:
                    identifier = int(point.get('landmark_id',-1))
                    if identifier in LANDMARKS and point.get('reliable'):
                        counts[LANDMARKS[identifier]] += 1
                variant_sums[name] = variant_sums.get(name,0) + (result.get('variant_processing_ms') or 0)
                duration = result.get('inference_ms') if name != 'full_reliability' else result.get('variant_processing_ms')
                if duration is not None:
                    duration_sums[name] = duration_sums.get(name,0) + duration
                    duration_counts[name] = duration_counts.get(name,0) + 1
            crop_info = variants['full_person_crop'].get('config',{}).get('pose_input',{})
            mode, reason = str(crop_info.get('actual_mode','unknown')), str(crop_info.get('fallback_reason') or 'none')
            crop_modes[mode] = crop_modes.get(mode,0)+1
            crop_fallbacks[reason] = crop_fallbacks.get(reason,0)+1
            if not args.no_preview:
                if not frozen or displayed_canvas is None:
                    displayed_image, displayed_values = image.copy(),deepcopy(values)
                    displayed_canvas = _preview(image,variants,values)
                canvas = displayed_canvas.copy()
                if frozen:
                    cv2.putText(canvas,'FROZEN DISPLAY - Space resumes',(10,canvas.shape[0]-4),
                                cv2.FONT_HERSHEY_SIMPLEX,.45,(40,220,255),1)
                cv2.imshow(title,canvas)
                key = cv2.waitKey(1)&255
                if key == ord(' '):
                    frozen = not frozen
                if key == ord('s'):
                    if args.recording_mode == 'development' and args.allow_snapshots:
                        print('Selected source frame:',save_selected_frame(args.output_dir,displayed_image,displayed_values,
                              recording_mode=args.recording_mode,allow_snapshots=True,cv2_module=cv2))
                    else:
                        print('S disabled: use development plus --allow-snapshots for explicit test frames')
                if key in (ord('q'),27) or cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)<1:
                    break
            if args.max_frames and count >= args.max_frames:
                break
    finally:
        reader.close(timeout=args.camera_timeout+1)
        for observer in observers.values():
            observer.close()
        if not args.no_preview:
            cv2.destroyAllWindows()
    print(json.dumps({'processed_frames':count,'elapsed_seconds':round(time.monotonic()-first,3),
          'mean_ms':{name:round(value/duration_counts[name],3) for name,value in duration_sums.items()},
          'mean_variant_processing_ms':{name:round(value/max(count,1),3) for name,value in variant_sums.items()},
          'processing_fps':count/max(.001,time.monotonic()-(processing_start or first)),
          'pose_status_counts':statuses,'target_joint_reliable_counts':reliable_counts,
          'crop_actual_mode_counts':crop_modes,'crop_fallback_counts':crop_fallbacks,
          'timing_note':'full_reliability mean_ms is additional evaluator time; its Full inference is shared',
          'accuracy':'not_measured_without_human_ground_truth','recording_mode':args.recording_mode},ensure_ascii=False))


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    live = sub.add_parser('live',help='Same-frame Full / optional Heavy / person crop / reliability')
    live.add_argument('--camera-url',default='http://192.168.1.190:81/stream')
    live.add_argument('--camera-timeout',type=float,default=5)
    live.add_argument('--full-model')
    live.add_argument('--heavy',action='store_true')
    live.add_argument('--heavy-model')
    live.add_argument('--yolo-model',default='yolo26m.pt')
    live.add_argument('--imgsz',type=int,default=320)
    live.add_argument('--crop-padding',type=float,default=.35)
    live.add_argument('--max-frames',type=int,default=0)
    live.add_argument('--max-seconds',type=float,default=0)
    live.add_argument('--no-preview',action='store_true')
    live.add_argument('--recording-mode',choices=('ephemeral','development'),default='ephemeral')
    live.add_argument('--allow-snapshots',action='store_true')
    live.add_argument('--output-dir',type=Path,default=DEFAULT_DIRECTORY)
    annotate = sub.add_parser('annotate',help='Click anatomical shoulders/elbows/wrists on a selected original frame')
    annotate.add_argument('selected_frame',type=Path,help='JSON sidecar saved by live S')
    annotate.add_argument('--output-dir',type=Path,default=DEFAULT_DIRECTORY)
    evaluate = sub.add_parser('evaluate',help='Visible-joint pixel errors and coverage; invisible output counts')
    evaluate.add_argument('predictions',type=Path,nargs='+',help='Live CSVs or selected-frame JSONs')
    evaluate.add_argument('--ground-truth',type=Path,default=DEFAULT_DIRECTORY/'pose_ground_truth_v1.csv')
    evaluate.add_argument('--output-dir',type=Path,default=DEFAULT_DIRECTORY)
    args = parser.parse_args(argv)
    if args.command == 'live':
        if args.max_frames < 0 or not math.isfinite(args.max_seconds) or args.max_seconds < 0:
            parser.error('Frame/second limits must be nonnegative and finite')
        if not math.isfinite(args.camera_timeout) or args.camera_timeout <= 0 or args.imgsz <= 0:
            parser.error('Camera timeout and imgsz must be positive')
        if not math.isfinite(args.crop_padding) or args.crop_padding < 0:
            parser.error('Crop padding must be nonnegative and finite')
        if args.allow_snapshots and args.recording_mode != 'development':
            parser.error('--allow-snapshots requires explicit development mode')
    return args


def main(argv=None):
    args = get_args(argv)
    if args.command == 'live':
        run_live(args)
    elif args.command == 'annotate':
        rows = annotate_selected(args.selected_frame,args.output_dir)
        print(f'Saved {len(rows)} human labels; existing revisions retained')
    else:
        frames = [frame for path in args.predictions for frame in read_predictions(path)]
        annotations = _read(args.ground_truth,GT_FIELDS)
        results = evaluate_predictions(frames,annotations)
        if not results:
            print('No matching human ground truth; pixel accuracy and coverage were not measured')
            return
        now = _now()
        snapshot = hashlib.sha256(args.ground_truth.read_bytes()).hexdigest()
        rows = [dict(item,schema_version='pose_accuracy_metrics_v1',computed_at_utc=now,
                     ground_truth_sha256=snapshot) for item in results]
        path = args.output_dir / f'pose_accuracy_metrics_{now[:10]}.csv'
        append_tables(args.output_dir,[(path,METRIC_FIELDS,rows)])
        print(json.dumps(rows,ensure_ascii=False,indent=2))
        print('Metrics saved:',path)


if __name__ == '__main__':
    main()
