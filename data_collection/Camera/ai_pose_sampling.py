"""Explicit local sampling of unannotated frames for AI-reference evaluation.

This module never calls a cloud service. Images remain local; model predictions
are kept in a separate sidecar and must not be supplied to an AI annotator.
Scenario names are operator prompts, not verified activity ground truth.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from types import SimpleNamespace
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .live_camera import LatestFrameReader
    from .live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models, timestamp_utc
    from .pose_observation import PoseObserver
    from .pose_pair_core import PairedPoseProcessor
    from .pose_pair_benchmark import compose_pair
else:
    from ai_pose_paths import local_path
    from live_camera import LatestFrameReader
    from live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models, timestamp_utc
    from pose_observation import PoseObserver
    from pose_pair_core import PairedPoseProcessor
    from pose_pair_benchmark import compose_pair


SCENARIOS = ('typing', 'single_hand_phone', 'two_hand_phone', 'raised_wrist',
             'head_down', 'one_hand_occluded', 'arms_crossed')
DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / 'data/Camera/cameraActivityDataCollection/pose_accuracy/ai_reference'
MANIFEST_SCHEMA = 'ai_pose_samples_v1'
WINDOW = 'FocusBuddy AI-reference sampling - images stay local'


def default_args(**overrides):
    values = dict(output_dir=DEFAULT_DIRECTORY, target_count=25, max_seconds=180., stage_seconds=18.,
                  min_interval=2., dhash_distance=6, thumbnail_mean_difference=.008,
                  camera_url='http://192.168.1.190:81/stream', camera_timeout=5., imgsz=320,
                  min_visibility=.5, min_presence=.5, crop_padding=.35, person_confidence=.5,
                  no_preview=False)
    values.update(overrides)
    return SimpleNamespace(**values)


def balanced_quotas(target_count):
    if isinstance(target_count, bool) or not isinstance(target_count, int) or target_count < 1:
        raise ValueError('target_count must be a positive integer')
    base, remainder = divmod(target_count, len(SCENARIOS))
    return {scenario: base + (index < remainder) for index, scenario in enumerate(SCENARIOS)}


def _fingerprint(image):
    import cv2
    import numpy as np
    pixels = np.asarray(image)
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3 or min(pixels.shape[:2]) < 1:
        raise ValueError('A nonempty uint8 BGR image is required')
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    tiny = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (tiny[:, 1:] > tiny[:, :-1]).reshape(-1)
    dhash = sum(int(value) << index for index, value in enumerate(bits))
    # Spatial averaging/blur reduces JPEG noise. Mean centering prevents global
    # auto-exposure changes from masquerading as a new pose/action.
    thumb = cv2.GaussianBlur(cv2.resize(gray, (64, 48), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
    centered = (thumb - float(thumb.mean())) / 255.
    return hashlib.sha256(pixels.tobytes()).hexdigest(), dhash, centered


class RepresentativeSelector:
    """Balanced prompt quotas plus global visual deduplication, never pose scores."""
    def __init__(self, target_count=25, *, min_interval=2., dhash_distance=6,
                 thumbnail_mean_difference=.008):
        self.quotas = balanced_quotas(target_count)
        if not math.isfinite(min_interval) or min_interval < 0:
            raise ValueError('min_interval must be nonnegative and finite')
        if isinstance(dhash_distance, bool) or not isinstance(dhash_distance, int) or not 0 <= dhash_distance <= 64:
            raise ValueError('dhash_distance must be an integer in [0,64]')
        if not math.isfinite(thumbnail_mean_difference) or not 0 <= thumbnail_mean_difference <= 1:
            raise ValueError('thumbnail_mean_difference must be in [0,1]')
        self.target_count, self.min_interval = target_count, float(min_interval)
        self.dhash_distance, self.thumbnail_mean_difference = dhash_distance, float(thumbnail_mean_difference)
        self.counts, self.rejections = Counter(), Counter()
        self._selected = []
        self._selected_times = []
        self._last_time = None

    @property
    def selected_count(self):
        return len(self._selected)

    def consider(self, image, *, timestamp_seconds, scenario):
        import numpy as np
        if scenario not in self.quotas:
            raise ValueError('Unknown scenario prompt')
        if isinstance(timestamp_seconds, bool) or not math.isfinite(timestamp_seconds):
            raise ValueError('A finite monotonic timestamp is required')
        result = {'accepted': False, 'scenario_prompt': scenario, 'scenario_quota': self.quotas[scenario]}
        def reject(reason):
            self.rejections[reason] += 1
            return {**result, 'reason': reason}
        if self.selected_count >= self.target_count:
            return reject('target_reached')
        if self.counts[scenario] >= self.quotas[scenario]:
            return reject('scenario_quota_full')
        if self._last_time is not None and timestamp_seconds - self._last_time < self.min_interval:
            return reject('minimum_interval')
        digest, dhash, thumb = _fingerprint(image)
        nearest_hash, nearest_mae = None, None
        for old_digest, old_dhash, old_thumb in self._selected:
            if digest == old_digest:
                return reject('exact_duplicate')
            distance = (dhash ^ old_dhash).bit_count()
            difference = float(np.abs(thumb - old_thumb).mean())
            nearest_hash = distance if nearest_hash is None else min(nearest_hash, distance)
            nearest_mae = difference if nearest_mae is None else min(nearest_mae, difference)
            if distance < self.dhash_distance and difference < self.thumbnail_mean_difference:
                return reject('near_duplicate')
        self._selected.append((digest, dhash, thumb.copy()))
        self._selected_times.append(float(timestamp_seconds))
        self._last_time = float(timestamp_seconds)
        self.counts[scenario] += 1
        return {**result, 'accepted': True, 'reason': 'selected_by_time_quota_and_visual_novelty',
                'source_frame_sha256': digest, 'dhash_hex': f'{dhash:016x}',
                'nearest_selected_dhash_distance': nearest_hash,
                'nearest_selected_centered_gray_mae': nearest_mae}

    def rollback_last(self, decision):
        """A failed local write is not a successfully retained sample."""
        if not decision.get('accepted') or not self._selected or self._selected[-1][0] != decision.get('source_frame_sha256'):
            raise ValueError('Only the most recently accepted selection may be rolled back')
        scenario=decision['scenario_prompt']
        self._selected.pop()
        self._selected_times.pop()
        self._last_time=self._selected_times[-1] if self._selected_times else None
        self.counts[scenario]-=1
        self.rejections['persistence_failed']+=1

    def summary(self):
        return {'requested_count': self.target_count, 'selected_count': self.selected_count,
                'shortfall': max(0, self.target_count - self.selected_count),
                'scenario_quotas': dict(self.quotas),
                'scenario_selected_counts': {name: self.counts[name] for name in SCENARIOS},
                'rejection_counts': dict(self.rejections),
                'scenario_coverage_is_operator_prompt_not_verified_activity': True,
                'selection_uses_model_coordinates_or_acceptance': False}


def _write_json_new(path, data):
    with local_path(path).open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, allow_nan=False, indent=2)


def write_selected_sample(run_directory, original, pair_frame, decision):
    """Persist exact source pixels separately from local model-prediction JSON."""
    import cv2
    root = local_path(run_directory)
    height, width = original.shape[:2]
    digest = hashlib.sha256(original.tobytes()).hexdigest()
    if digest != pair_frame.get('source_frame_sha256') or digest != decision.get('source_frame_sha256'):
        raise ValueError('Selected pixels and paired prediction source hashes differ')
    if (pair_frame.get('frame_width'), pair_frame.get('frame_height')) != (width, height):
        raise ValueError('Selected pixels and paired prediction dimensions differ')
    ok, encoded = cv2.imencode('.png', original)
    if not ok:
        raise RuntimeError('Original PNG encoding failed')
    identifier = uuid4().hex
    image_path = Path('originals') / f'original_{identifier[:12]}.png'
    pair_path = Path('paired') / f'pair_{identifier[:12]}.json'
    (root / 'originals').mkdir(parents=True, exist_ok=True)
    (root / 'paired').mkdir(parents=True, exist_ok=True)
    with (root / image_path).open('xb') as stream:
        stream.write(encoded.tobytes())
    _write_json_new(root / pair_path, {'schema_version': 'ai_pose_pair_sample_v1',
        'sample_id': identifier, 'pair_frame': pair_frame})
    return {'sample_id': identifier, 'session_id': pair_frame['session_id'],
            'frame_id': pair_frame['frame_id'], 'timestamp_utc': pair_frame['timestamp_utc'],
            'frame_width': width, 'frame_height': height,
            'image_path': image_path.as_posix(), 'image_role': 'unannotated_original',
            'image_sha256': hashlib.sha256(encoded.tobytes()).hexdigest(),
            'source_frame_sha256': digest, 'pair_path': pair_path.as_posix(),
            'pair_sha256': hashlib.sha256((root / pair_path).read_bytes()).hexdigest(),
            'scenario_prompt': decision['scenario_prompt'], 'selection': deepcopy(decision)}


def _contained_path(root, name):
    if not isinstance(name, str) or not name:
        raise ValueError('Manifest file path must be a nonempty relative path')
    candidate = (root / name).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError('Manifest paths must remain inside their run directory') from error
    if not candidate.is_file():
        raise ValueError('Manifest file is missing: ' + Path(name).name)
    return candidate


def load_verified_samples(manifest_path):
    """Verify local sources and return metadata paths, never upload predictions."""
    import cv2
    import numpy as np
    path = local_path(manifest_path)
    root = path.parent
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != MANIFEST_SCHEMA:
        raise ValueError('Unsupported AI sample manifest schema')
    records, seen_ids, seen_frames, seen_hashes = [], set(), set(), set()
    for sample in manifest.get('samples', []):
        if any(not isinstance(sample.get(key), str) or not sample[key].strip() for key in ('sample_id', 'session_id')):
            raise ValueError('Each selected sample requires nonempty sample/session IDs')
        for name, minimum in (('frame_id', 0), ('frame_width', 1), ('frame_height', 1)):
            if isinstance(sample.get(name), bool) or not isinstance(sample.get(name), int) or sample[name] < minimum:
                raise ValueError('Selected sample ' + name + ' must be an integer in range')
        if sample.get('image_role') != 'unannotated_original':
            raise ValueError('AI reference inputs must be unannotated original frames')
        image_path = _contained_path(root, sample.get('image_path'))
        pair_path = _contained_path(root, sample.get('pair_path'))
        if hashlib.sha256(pair_path.read_bytes()).hexdigest() != sample.get('pair_sha256'):
            raise ValueError('Paired prediction sidecar hash changed')
        data = image_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sample.get('image_sha256'):
            raise ValueError('Original image hash changed')
        pixels = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if pixels is None or pixels.shape != (sample.get('frame_height'), sample.get('frame_width'), 3):
            raise ValueError('Original image dimensions do not match the manifest')
        pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
        if pixel_hash != sample.get('source_frame_sha256'):
            raise ValueError('Decoded original pixels differ from the selected camera frame')
        paired = json.loads(pair_path.read_text(encoding='utf-8'))
        source = paired.get('pair_frame', {})
        if (paired.get('schema_version') != 'ai_pose_pair_sample_v1' or
            paired.get('sample_id') != sample.get('sample_id') or
            any(source.get(key) != sample.get(key) for key in
                ('session_id', 'frame_id', 'timestamp_utc', 'frame_width', 'frame_height', 'source_frame_sha256'))):
            raise ValueError('Local predictions are not linked to this selected original')
        identity = (sample.get('session_id'), sample.get('frame_id'))
        if sample.get('sample_id') in seen_ids or identity in seen_frames or pixel_hash in seen_hashes:
            raise ValueError('Duplicate selected sample identity or source pixels')
        seen_ids.add(sample.get('sample_id')); seen_frames.add(identity); seen_hashes.add(pixel_hash)
        # Only explicit metadata/path fields are exposed. The sidecar itself is
        # intentionally NOT loaded into the returned cloud-input candidate.
        record = {key: deepcopy(sample.get(key)) for key in (
            'sample_id', 'session_id', 'frame_id', 'timestamp_utc', 'frame_width', 'frame_height',
            'image_role', 'image_sha256', 'source_frame_sha256', 'scenario_prompt', 'selection')}
        record.update(image_path=str(image_path), pair_path=str(pair_path), pair_sha256=sample['pair_sha256'])
        records.append(record)
    return records


def capture_run(args):
    """Explicit local capture; no network requests except the selected camera."""
    import cv2
    import numpy as np
    from ultralytics import YOLO

    selector = RepresentativeSelector(args.target_count, min_interval=args.min_interval,
        dhash_distance=args.dhash_distance, thumbnail_mean_difference=args.thumbnail_mean_difference)
    for name in ('max_seconds', 'stage_seconds', 'camera_timeout'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(name + ' must be positive and finite')
    root = local_path(args.output_dir) / uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    # Protect explicitly selected custom output directories too. Never rely on
    # the project's default data path being the caller's destination.
    with (root / '.gitignore').open('x', encoding='utf-8') as stream:
        stream.write('*\n')
    run_id = root.name
    manifest_path = root / 'manifest.json'
    manifest = {'schema_version': MANIFEST_SCHEMA, 'run_id': run_id,
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'reference_type': 'ai_reference_not_human_ground_truth',
        'cloud_requests_made_by_capture': 0, 'samples': [], 'capture_status': 'running',
        'selection_config': {'target_count': args.target_count, 'min_interval': args.min_interval,
            'dhash_distance': args.dhash_distance, 'thumbnail_mean_difference': args.thumbnail_mean_difference,
            'stage_seconds': args.stage_seconds, 'max_seconds': args.max_seconds},
        'scenario_prompts': list(SCENARIOS)}
    common = yolo_args(['--camera-url', args.camera_url, '--camera-timeout', str(args.camera_timeout),
                       '--imgsz', str(args.imgsz), '--recording-mode', 'ephemeral', '--no-preview'])
    observers, reader, opened, processor = {}, None, False, None
    processed, failures, warmed, stopped, error_text = 0, 0, False, False, None
    try:
        local_weights = Path(__file__).resolve().parents[2] / 'yolo26m.pt'
        if not local_weights.is_file():
            raise ValueError('Missing local yolo26m.pt; prepare weights explicitly before capture')
        model = YOLO(str(local_weights))
        assets = Path(__file__).resolve().parent / 'models'
        # Populate incrementally so Full is still closed if Heavy cannot load.
        for key in ('full', 'heavy'):
            observers[key] = PoseObserver(assets / f'pose_landmarker_{key}.task', running_mode='IMAGE',
                min_visibility=args.min_visibility, min_presence=args.min_presence)
        processor = PairedPoseProcessor(observers=observers, crop_padding=args.crop_padding,
            person_confidence=args.person_confidence,
            reliability_config={'min_visibility':args.min_visibility, 'min_presence':args.min_presence})
        reader = LatestFrameReader(lambda: _open_capture(cv2, common), timestamp=timestamp_utc).start()
        began, measurement_started = time.monotonic(), None
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            opened = True
        print(f'Local representative sampling: target {args.target_count}; no cloud calls.', flush=True)
        while time.monotonic() - began < args.max_seconds and selector.selected_count < selector.target_count:
            packet = reader.read(timeout=.1)
            if packet is None:
                if opened and (cv2.waitKey(1) & 255 in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1):
                    stopped = True; break
                continue
            new_failures = packet.get('camera_failures_total', 0)
            if new_failures > failures:
                processor.reset('CAMERA_DISCONNECTED')
            failures = new_failures
            image = packet.get('frame')
            if image is None:
                processor.reset('CAMERA_DISCONNECTED')
                if opened:
                    blank=np.zeros((300,1120,3),np.uint8)
                    cv2.putText(blank,'Camera disconnected - no sample saved',(20,150),cv2.FONT_HERSHEY_SIMPLEX,.7,(80,80,255),1)
                    cv2.imshow(WINDOW,blank)
                    if cv2.waitKey(1) & 255 in (ord('q'),27): stopped=True; break
                continue
            if not warmed:
                warmup_models({'single': model}, image, common)
                for observer in observers.values():
                    for stamp in range(2): observer.observe(np.zeros_like(image),stamp)
                processor.reset('WARMUP_COMPLETE')
                warmed, measurement_started = True, time.monotonic()
                continue
            elapsed = time.monotonic() - measurement_started
            stage = int(elapsed / args.stage_seconds)
            pending = [name for name in SCENARIOS if selector.counts[name] < selector.quotas[name]]
            scenario = SCENARIOS[stage] if stage < len(SCENARIOS) else pending[0]
            started = time.perf_counter()
            yolo_started = time.perf_counter()
            yolo = infer_frame(model,'yolo26m.pt',image,common,warmed=True)
            yolo_ms = (time.perf_counter()-yolo_started)*1000
            pair = processor.process(image,yolo=yolo,timestamp_seconds=packet['received_monotonic'],
                timestamp_ms=int(packet['received_monotonic']*1000),frame_id=packet['source_frame_id'])
            shared = yolo_ms + pair.get('shared_processing_ms',pair.get('crop_ms',0))
            for branch in pair['branches'].values(): branch['complete_ms']=shared+branch['processing_ms']
            processed += 1
            pair.update(session_id=run_id,frame_id=packet['source_frame_id'],timestamp_utc=packet['timestamp_utc'],
                camera_status='CONNECTED',frame_width=image.shape[1],frame_height=image.shape[0],
                shared_preprocess_ms=shared,yolo_ms=yolo_ms,pair_processing_ms=(time.perf_counter()-started)*1000,
                processing_fps=processed/max(.001,elapsed),
                frame_age_ms=max(0,time.monotonic()-packet['received_monotonic'])*1000,
                config={'experiment':'ai_reference_sampling_shared_pose_pair_v1','scenario':scenario,
                        'scenario_is_operator_prompt':True,'continuous_media':False},error='')
            decision = selector.consider(image,timestamp_seconds=packet['received_monotonic'],scenario=scenario)
            if decision['accepted']:
                try:
                    selected=write_selected_sample(root,image,pair,decision)
                except Exception:
                    selector.rollback_last(decision)
                    raise
                manifest['samples'].append(selected)
                print(f'Selected {selector.selected_count}/{selector.target_count}: {scenario}',flush=True)
            if opened:
                preview=compose_pair(image,pair,snapshot_status=f'Local selected originals {selector.selected_count}/{selector.target_count}')
                preview[-128:]=0
                messages=(f'Stage {min(stage+1,7)}/7: {scenario} | selected {selector.counts[scenario]}/{selector.quotas[scenario]}',
                    f'Total {selector.selected_count}/{selector.target_count} | vary pose slightly; near-duplicates are rejected',
                    'Q/Esc: stop | all images and predictions stay local during this capture',
                    'Scenario names are prompts, not verified activity labels. No AI coordinate input is prepared here.')
                for index,message in enumerate(messages):
                    cv2.putText(preview,message,(8,preview.shape[0]-104+index*27),cv2.FONT_HERSHEY_SIMPLEX,.46,(235,235,235),1,cv2.LINE_AA)
                cv2.imshow(WINDOW,preview)
                if cv2.waitKey(1) & 255 in (ord('q'),27) or cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1:
                    stopped=True; break
    except KeyboardInterrupt:
        stopped=True
    except Exception as error:
        error_text=f'{type(error).__name__}: {str(error)[:300]}'
        raise
    finally:
        cleanup_errors=[]
        if reader is not None:
            try:
                if reader.close(timeout=args.camera_timeout+1) is False:
                    cleanup_errors.append('camera_reader_still_closing')
            except Exception as error:
                cleanup_errors.append('camera_close:' + type(error).__name__)
        closing = (processor,) if processor is not None else observers.values()
        for resource in closing:
            try: resource.close()
            except Exception as error: cleanup_errors.append('model_close:' + type(error).__name__)
        if opened:
            try: cv2.destroyWindow(WINDOW)
            except Exception as error: cleanup_errors.append('preview_close:' + type(error).__name__)
        selection_summary=selector.summary()
        manifest.update(selection_summary,selection_summary=deepcopy(selection_summary),
            processed_source_frames=processed,camera_failures=failures,cleanup_errors=cleanup_errors,
            capture_status='error' if error_text else 'stopped' if stopped else
                           'complete' if selector.selected_count == selector.target_count else 'insufficient_distinct_frames',
            error=error_text)
        _write_json_new(manifest_path,manifest)
    print(json.dumps({'manifest':str(manifest_path),'selected_count':selector.selected_count,
                      'shortfall':selector.summary()['shortfall'],'status':manifest['capture_status']}),flush=True)
    return manifest_path
