"""Controlled Full/Heavy + one shared dynamic person crop + identical quality rules.

Independent experiment entry; the production Camera Logger and older benchmarks
are unchanged. Default development records structured CSV, never continuous media.
"""
from __future__ import annotations

import argparse
import hashlib
from copy import deepcopy
import json
import math
from pathlib import Path
import time
from uuid import uuid4

if __package__:
    from .pose_pair_core import PairedPoseProcessor
    from .pose_pair_analysis import CaptureGate, PairSummary, disagreement_metrics, render_report, evaluate_pair_ground_truth
    from .pose_pair_logging import PairLogger, read_pair_frames, to_gt_frame
    from .pose_accuracy_benchmark import annotate_selected, evaluate_predictions, GT_FIELDS, _read
    from .pose_observation import PoseObserver, draw_pose_overlay
    from .live_camera import LatestFrameReader
    from .live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models, timestamp_utc
else:
    from pose_pair_core import PairedPoseProcessor
    from pose_pair_analysis import CaptureGate, PairSummary, disagreement_metrics, render_report, evaluate_pair_ground_truth
    from pose_pair_logging import PairLogger, read_pair_frames, to_gt_frame
    from pose_accuracy_benchmark import annotate_selected, evaluate_predictions, GT_FIELDS, _read
    from pose_observation import PoseObserver, draw_pose_overlay
    from live_camera import LatestFrameReader
    from live_yolo import get_args as yolo_args, _open_capture, infer_frame, warmup_models, timestamp_utc


DEFAULT_DIRECTORY = Path(__file__).resolve().parents[2] / 'data/Camera/cameraActivityDataCollection/pose_accuracy/full_heavy_crop_reliability'
TARGET_IDS = frozenset((11, 12, 13, 14, 15, 16))
SCENARIOS = ('typing', 'single_hand_phone', 'two_hand_phone', 'raised_wrist',
             'head_down', 'one_hand_occluded', 'arms_crossed')
WINDOW = 'FocusBuddy Controlled Pose Pair - Full LEFT / Heavy RIGHT'


def frame_for_report(frame):
    """Recover older shared bookkeeping timings without rewriting source CSVs."""
    if 'shared_processing_ms' in frame or frame.get('camera_status') != 'CONNECTED':
        return frame
    # The first version logged core total and both exclusive branch times but
    # allocated only crop_ms. Their difference retains the common hash/control
    # work; include it equally for the two hypothetical complete pipelines.
    if frame.get('processing_ms') is None or frame.get('yolo_ms') is None:
        return frame
    branches = frame.get('branches', {})
    if not branches or any(branch.get('processing_ms') is None for branch in branches.values()):
        return frame
    output = dict(frame)
    output['branches'] = {key: dict(branch) for key, branch in branches.items()}
    common = max(0, frame['processing_ms'] - sum(branch['processing_ms'] for branch in branches.values()))
    output['shared_processing_ms'] = common
    output['shared_preprocess_ms'] = frame['yolo_ms'] + common
    for branch in output['branches'].values():
        branch['complete_ms'] = output['shared_preprocess_ms'] + branch['processing_ms']
    output['config'] = {**(frame.get('config') or {}),
        'report_timing_reconstruction': 'logged_core_total_minus_exclusive_branches_plus_logged_yolo'}
    return output


def compose_pair(original, frame, *, auto=False, auto_count=0, auto_max=20,
                 snapshot_status='No images saved', frozen=False):
    import cv2
    import numpy as np

    width = 560
    height = round(original.shape[0] * width / original.shape[1])
    panels = []
    for key, title in (('full', 'A: Full + Crop + Reliability'), ('heavy', 'B: Heavy + Crop + Reliability')):
        branch = frame['branches'][key]
        observed = deepcopy(branch['filtered'])
        observed['landmarks'] = [p for p in observed.get('landmarks') or () if p.get('landmark_id') in TARGET_IDS]
        picture = draw_pose_overlay(original, observed, cv2, show_unreliable=True)
        box = frame.get('shared_crop', {}).get('roi_xyxy')
        if box and frame.get('comparison_eligible'):
            cv2.rectangle(picture, tuple(map(int, box[:2])),
                          (int(box[2])-1, int(box[3])-1), (220, 100, 220), 1)
        picture = cv2.resize(picture, (width, height))
        panel = np.zeros((height + 100, width, 3), np.uint8)
        panel[100:] = picture
        accepted = sum(bool(p.get('reliable')) for p in observed['landmarks'])
        lines = (title, f"{branch['raw'].get('model_name', key)} | frame {frame.get('frame_id')}",
                 f"Pose {branch.get('inference_ms')} ms | complete {branch.get('complete_ms')} ms",
                 f"{observed.get('status')} | usable joints {accepted}/6 | rings = rejected/unknown")
        for index, line in enumerate(lines):
            cv2.putText(panel, line, (9, 23 + index * 23), cv2.FONT_HERSHEY_SIMPLEX,
                        .55 if index == 0 else .43, (235, 235, 235), 1, cv2.LINE_AA)
        panels.append(panel)
    body = np.hstack(panels)
    footer = np.zeros((128, body.shape[1], 3), np.uint8)
    config = frame.get('config', {})
    lines = (
        f"UTC {frame.get('timestamp_utc')} | paired output FPS {frame.get('processing_fps', 0):.2f} | age {frame.get('frame_age_ms', 0):.0f} ms",
        f"Camera {frame.get('camera_status')} | shared ROI {frame.get('shared_crop', {}).get('roi_xyxy')} | eligible {frame.get('comparison_eligible')}",
        f"{'FROZEN' if frozen else 'LIVE'} | Auto capture {'ON' if auto else 'OFF'} {auto_count}/{auto_max} | {snapshot_status}",
        f"Scenario prompt: {config.get('scenario', 'unlabelled')} | 1-7: label | SPACE: freeze | S: save | A: auto | Q/Esc: quit",
        'Same input / same rules / separate histories. Differences are disagreement, not ground-truth accuracy.',
    )
    for index, line in enumerate(lines):
        cv2.putText(footer, line[:155], (9, 22 + index * 24), cv2.FONT_HERSHEY_SIMPLEX,
                    .44, (220, 220, 220), 1, cv2.LINE_AA)
    return np.vstack((body, footer))


def run_live(args):
    import cv2
    import numpy as np
    from ultralytics import YOLO

    common = yolo_args(['--camera-url', args.camera_url, '--camera-timeout', str(args.camera_timeout),
                        '--imgsz', str(args.imgsz), '--recording-mode', 'ephemeral', '--no-preview'])
    model = YOLO('yolo26m.pt')
    model_directory = Path(__file__).resolve().parent / 'models'
    model_paths = {'full': args.full_model or model_directory / 'pose_landmarker_full.task',
                   'heavy': args.heavy_model or model_directory / 'pose_landmarker_heavy.task'}
    quality = json.loads(args.reliability_config.read_text(encoding='utf-8')) if args.reliability_config else {}
    if not isinstance(quality, dict):
        raise ValueError('Reliability config must be a JSON object used identically by both models')
    quality.update(min_visibility=args.min_visibility, min_presence=args.min_presence)
    observers = {}
    reader = None
    opened = False
    try:
        for key, path in model_paths.items():
            observers[key] = PoseObserver(path, min_visibility=args.min_visibility,
                min_presence=args.min_presence, running_mode='IMAGE')
        processor = PairedPoseProcessor(observers=observers, reliability_config=quality,
            crop_padding=args.crop_padding, person_confidence=args.person_confidence)
        logger = PairLogger(args.output_dir, recording_mode=args.recording_mode)
        gate = CaptureGate(interval_seconds=args.screenshot_interval, max_captures=args.max_screenshots)
        summary = PairSummary()
        session_id = uuid4().hex
        config = {'experiment': 'full_heavy_shared_crop_reliability_v1',
            'pose_running_mode': 'IMAGE', 'yolo_model': 'yolo26m.pt', 'yolo_imgsz': args.imgsz,
            'yolo_conf': common.conf, 'yolo_iou': common.iou, 'yolo_max_det': common.max_det,
            'crop_padding': args.crop_padding, 'person_confidence': args.person_confidence,
            'reliability_config': quality, 'position_threshold_px': args.disagreement_px,
            'execution_order_policy': 'alternate_full_heavy', 'continuous_media': False,
            'automatic_capture_interval_seconds': args.screenshot_interval,
            'automatic_capture_maximum': args.max_screenshots,
            'timing_scope': 'shared_yolo_roi_controls_plus_one_branch_excludes_display_and_disk',
            'guided': args.guided, 'stage_seconds': args.stage_seconds}
        reader = LatestFrameReader(lambda: _open_capture(cv2, common), timestamp=timestamp_utc).start()
        started = time.monotonic()
        measurement_started = None
        warmed = False
        count, previous_failures = 0, 0
        frozen = False
        displayed = None
        auto = args.auto_screenshots and args.recording_mode == 'development'
        auto_retry_at = 0.0
        snapshot_status = 'Images disabled in ephemeral' if args.recording_mode == 'ephemeral' else 'No images saved'
        manual_scenario = 'unlabelled'
        csv_path = None
        if not args.no_preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            opened = True
        print('Controlled pair: Full + shared Crop + Reliability / Heavy + shared Crop + Reliability', flush=True)
        print('One camera; one ROI per frame; model order alternates; no accuracy claim without human GT.', flush=True)

        def save(packet, trigger, reason):
            nonlocal snapshot_status
            if args.recording_mode != 'development':
                snapshot_status = 'Images disabled in ephemeral'
                return False
            try:
                paths = logger.write_snapshot(packet[0], packet[2], packet[1], trigger=trigger, reason=reason)
                snapshot_status = 'Saved ' + Path(paths['metadata']).name
                print(snapshot_status, flush=True)
                return True
            except Exception as error:
                snapshot_status = 'Snapshot failed: ' + type(error).__name__
                print(snapshot_status + ': ' + str(error)[:180], flush=True)
                return False

        while not args.max_seconds or time.monotonic() - started < args.max_seconds:
            packet = reader.read(timeout=.1)
            if packet is None:
                # Pump GUI even while no new camera packet is available.
                if opened:
                    key = cv2.waitKey(1) & 255
                    if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break
                continue
            frame_image = packet['frame']
            failures = packet.get('camera_failures_total', 0)
            if failures > previous_failures:
                processor.reset('CAMERA_DISCONNECTED')
            previous_failures = failures
            if frame_image is None:
                processor.reset('CAMERA_DISCONNECTED')
                disconnected = {'session_id': session_id, 'frame_id': None, 'timestamp_utc': packet['timestamp_utc'],
                    'camera_status': 'DISCONNECTED', 'frame_width': None, 'frame_height': None,
                    'comparison_eligible': False, 'branches': {}, 'shared_crop': {},
                    'config': {**config, 'capture_sequence': packet['sequence']}, 'error': packet.get('error', '')}
                logger.write_frame(disconnected)
                summary.add(disconnected)
                displayed = None
                if opened:
                    empty = np.zeros((300, 1120, 3), np.uint8)
                    cv2.putText(empty, 'DISCONNECTED - no current pose; reconnecting', (25, 130),
                                cv2.FONT_HERSHEY_SIMPLEX, .8, (100, 100, 255), 2, cv2.LINE_AA)
                    cv2.imshow(WINDOW, empty)
                    if cv2.waitKey(1) & 255 in (ord('q'), 27):
                        break
                continue
            if not warmed:
                warmup_models({'single': model}, frame_image, common)
                for observer in observers.values():
                    for stamp in range(3):
                        observer.observe(np.zeros_like(frame_image), stamp)
                processor.reset('WARMUP_COMPLETE')
                warmed = True
                measurement_started = time.monotonic()
                continue  # select a fresh source frame after initialization
            began = time.perf_counter()
            yolo_started = time.perf_counter()
            yolo = infer_frame(model, 'yolo26m.pt', frame_image, common, warmed=True)
            yolo_ms = (time.perf_counter() - yolo_started) * 1000
            result = processor.process(frame_image, yolo=yolo, timestamp_seconds=packet['received_monotonic'],
                timestamp_ms=int(packet['received_monotonic'] * 1000), frame_id=packet['source_frame_id'])
            shared_ms = yolo_ms + result.get('shared_processing_ms', result.get('crop_ms', 0))
            for branch in result['branches'].values():
                branch['complete_ms'] = round(shared_ms + (branch.get('processing_ms') or 0), 4)
            metrics = disagreement_metrics(result['branches'], frame_image.shape[1], frame_image.shape[0],
                                           position_threshold_px=args.disagreement_px) if result['comparison_eligible'] else {}
            count += 1
            elapsed = time.monotonic() - measurement_started
            scenario = SCENARIOS[min(len(SCENARIOS)-1, int(elapsed / args.stage_seconds))] if args.guided else manual_scenario
            values = {**result, 'session_id': session_id, 'frame_id': packet['source_frame_id'],
                'timestamp_utc': packet['timestamp_utc'], 'camera_status': 'CONNECTED',
                'frame_width': frame_image.shape[1], 'frame_height': frame_image.shape[0],
                'shared_preprocess_ms': round(shared_ms, 4), 'yolo_ms': round(yolo_ms, 4),
                'shared_yolo_config': deepcopy(yolo.get('config') or {}),
                'pair_processing_ms': round((time.perf_counter() - began) * 1000, 4),
                'processing_fps': count / max(.001, elapsed),
                'frame_age_ms': max(0, time.monotonic() - packet['received_monotonic']) * 1000,
                'disagreement': metrics, 'config': {**config, 'scenario': scenario,
                    'capture_sequence': packet['sequence'], 'camera_failures_total': failures,
                    'automatic_capture_enabled': auto}, 'error': ''}
            csv_path = logger.write_frame(values) or csv_path
            summary.add(values)
            candidate = auto and metrics.get('trigger') and gate.allowed() and time.monotonic() >= auto_retry_at
            need_picture = opened or candidate
            picture = compose_pair(frame_image, values, auto=auto, auto_count=gate.saved_count,
                auto_max=args.max_screenshots, snapshot_status=snapshot_status, frozen=frozen) if need_picture else None
            current = (frame_image.copy(), deepcopy(values), picture)
            if candidate:
                # Failed disk writes must not retry on every camera frame.
                auto_retry_at = time.monotonic() + max(1, args.screenshot_interval)
                if save(current, 'automatic', metrics.get('reasons', [])):
                    gate.mark_saved()
            if not frozen or displayed is None:
                displayed = current
            if opened:
                # Refresh controls/status without replacing the selected source frame.
                displayed = (displayed[0], displayed[1], compose_pair(displayed[0], displayed[1],
                    auto=auto, auto_count=gate.saved_count, auto_max=args.max_screenshots,
                    snapshot_status=snapshot_status, frozen=frozen))
                cv2.imshow(WINDOW, displayed[2])
                key = cv2.waitKey(1) & 255
                if key in (ord('q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(' '):
                    frozen = not frozen
                elif key == ord('s'):
                    save(displayed, 'manual', 'S key selected displayed same-frame pair')
                elif key == ord('a'):
                    auto = not auto if args.recording_mode == 'development' else False
                elif ord('1') <= key <= ord('7'):
                    manual_scenario = SCENARIOS[key - ord('1')]
            if args.max_frames and count >= args.max_frames:
                break
        elapsed = max(.001, time.monotonic() - (measurement_started or started))
        statistics = summary.to_dict(elapsed_seconds=elapsed)
        statistics.update(session_id=session_id, experiment_config=config, recording_mode=args.recording_mode)
        paths = logger.write_report(statistics, render_report(statistics))
        print(json.dumps({'session_id': session_id, 'csv': str(csv_path) if csv_path else None,
                          'reports': {k: str(v) for k, v in paths.items()},
                          'source_frames': statistics.get('source_frames'),
                          'eligible_frames': statistics.get('eligible_frames'),
                          'paired_output_fps': count / elapsed}, ensure_ascii=False), flush=True)
        return statistics
    finally:
        if reader is not None:
            reader.close(timeout=args.camera_timeout + 1)
        for observer in observers.values():
            observer.close()
        if opened:
            cv2.destroyWindow(WINDOW)


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    live = sub.add_parser('live', help='Only Full/Heavy + shared dynamic Crop + identical Reliability')
    live.add_argument('--camera-url', default='http://192.168.1.190:81/stream')
    live.add_argument('--camera-timeout', type=float, default=5)
    live.add_argument('--imgsz', type=int, default=320)
    live.add_argument('--full-model', type=Path)
    live.add_argument('--heavy-model', type=Path)
    live.add_argument('--crop-padding', type=float, default=.35)
    live.add_argument('--person-confidence', type=float, default=.5)
    live.add_argument('--min-visibility', type=float, default=.5)
    live.add_argument('--min-presence', type=float, default=.5)
    live.add_argument('--reliability-config', type=Path, help='One shared JSON config; never separate per-model thresholds')
    live.add_argument('--disagreement-px', type=float, default=20)
    live.add_argument('--auto-screenshots', action='store_true')
    live.add_argument('--screenshot-interval', type=float, default=5)
    live.add_argument('--max-screenshots', type=int, default=20)
    live.add_argument('--recording-mode', choices=('development', 'ephemeral'), default='development')
    live.add_argument('--output-dir', type=Path, default=DEFAULT_DIRECTORY)
    live.add_argument('--max-frames', type=int, default=0)
    live.add_argument('--max-seconds', type=float, default=0)
    live.add_argument('--no-preview', action='store_true')
    live.add_argument('--guided', action='store_true', help='Timed scenario prompts, not automatic activity labels')
    live.add_argument('--stage-seconds', type=float, default=12)
    annotate = sub.add_parser('annotate', help='Reuse original-frame shoulder/elbow/wrist GT annotation')
    annotate.add_argument('selected_frame', type=Path)
    annotate.add_argument('--output-dir', type=Path, default=DEFAULT_DIRECTORY)
    report = sub.add_parser('report', help='Regenerate comparison report with optional human GT')
    report.add_argument('csv', nargs='+', type=Path)
    report.add_argument('--ground-truth', type=Path)
    report.add_argument('--session-id', help='Restrict a UTC daily CSV to one experiment session')
    report.add_argument('--gt-error-px', type=float, default=20,
                        help='Accepted visible errors above this pixel distance count as false acceptances')
    report.add_argument('--output-dir', type=Path, default=DEFAULT_DIRECTORY)
    args = parser.parse_args(argv)
    if args.command == 'report' and (not math.isfinite(args.gt_error_px) or args.gt_error_px < 0):
        parser.error('gt-error-px must be nonnegative and finite')
    if args.command == 'live':
        for name in ('camera_timeout', 'stage_seconds', 'screenshot_interval'):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
                parser.error(name + ' must be positive and finite')
        for name in ('crop_padding', 'disagreement_px', 'max_seconds'):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
                parser.error(name + ' must be nonnegative and finite')
        for name in ('person_confidence', 'min_visibility', 'min_presence'):
            if not math.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 1:
                parser.error(name + ' must be in [0,1]')
        if args.imgsz <= 0 or args.max_frames < 0 or args.max_screenshots < 0:
            parser.error('Sizes and frame/capture limits are invalid')
        if args.auto_screenshots and args.recording_mode == 'ephemeral':
            parser.error('Automatic screenshots require development recording')
    return args


def main(argv=None):
    args = get_args(argv)
    if args.command == 'live':
        run_live(args)
    elif args.command == 'annotate':
        labels = annotate_selected(args.selected_frame, args.output_dir)
        print(f'Saved {len(labels)} labels; original GT revisions retained')
    else:
        frames = [frame_for_report(frame) for path in args.csv for frame in read_pair_frames(path)]
        if args.session_id:
            frames = [frame for frame in frames if frame['session_id'] == args.session_id]
            if not frames:
                raise ValueError('No frames match the requested session')
        summary = PairSummary()
        for frame in frames:
            summary.add(frame)
        if args.ground_truth and not args.ground_truth.is_file():
            raise ValueError('Requested ground truth file does not exist')
        results = evaluate_pair_ground_truth(frames, _read(args.ground_truth, GT_FIELDS),
                    error_threshold_px=args.gt_error_px) if args.ground_truth else None
        values = summary.to_dict()
        values['session_filter'] = args.session_id
        values['source_csvs'] = [str(path) for path in args.csv]
        exemplar = next((frame for frame in frames if frame.get('comparison_eligible')), frames[0] if frames else {})
        runtime = exemplar.get('config') or {}
        controls = exemplar.get('controls') or {}
        values['experiment_config'] = {key: runtime.get(key) for key in
            ('experiment', 'pose_running_mode', 'yolo_model', 'yolo_imgsz', 'crop_padding',
             'person_confidence', 'reliability_config', 'position_threshold_px', 'execution_order_policy')}
        values['controlled_parameters'] = controls
        values['ground_truth_metrics'] = results
        if args.ground_truth:
            values['ground_truth_source_sha256'] = hashlib.sha256(args.ground_truth.read_bytes()).hexdigest()
            values['false_acceptance_error_threshold_px'] = args.gt_error_px
        if results:
            values['ground_truth_accuracy'] = 'measured_for_annotated_frames_only'
        paths = PairLogger(args.output_dir).write_report(values, render_report(values, gt_results=results))
        print(json.dumps({k: str(v) for k, v in paths.items()}))


if __name__ == '__main__':
    main()
