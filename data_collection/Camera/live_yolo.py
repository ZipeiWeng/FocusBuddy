"""Live single-model visual observations and a synchronized raw YOLO benchmark.

The existing camera_motion_logger remains a separate, unchanged application.
Single mode adds Pose, motion and optional reliability-gated hand crops.
Optional event-driven object verification is separate from raw model outputs;
activity recognition and task judgement remain outside this application.
"""
from __future__ import annotations

import argparse
from copy import copy
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import time
from typing import Any
from uuid import uuid4

if __package__:
    from .camera_motion_logger import DEFAULT_CAMERA_URL, raw_model_detections
    from .yolo_benchmark_logging import BenchmarkDataLogger, SingleModelDataLogger
    from .yolo_disagreement import AutoCaptureGate, SnapshotCapture, find_disagreements
    from .live_camera import LatestFrameReader
else:
    from camera_motion_logger import DEFAULT_CAMERA_URL, raw_model_detections
    from yolo_benchmark_logging import BenchmarkDataLogger, SingleModelDataLogger
    from yolo_disagreement import AutoCaptureGate, SnapshotCapture, find_disagreements
    from live_camera import LatestFrameReader


WINDOW = "FocusBuddy Live YOLO"
BENCHMARK_MODELS = {"n": "yolo26n.pt", "s": "yolo26s.pt", "m": "yolo26m.pt"}


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def predict_options(args: argparse.Namespace) -> dict[str, Any]:
    options = {
        "conf": args.conf, "iou": args.iou, "imgsz": args.imgsz, "max_det": args.max_det,
        "rect": False, "augment": False, "agnostic_nms": False, "classes": None,
        "verbose": False, "save": False, "save_txt": False, "save_conf": False,
        "save_crop": False, "visualize": False, "show": False,
    }
    # Newer SDKs replaced half with quantize; explicitly select FP32 without
    # emitting a deprecation warning for every model on every camera frame.
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
    except ImportError:
        DEFAULT_CFG_DICT = {}
    options.update({"quantize": None} if "quantize" in DEFAULT_CFG_DICT else {"half": False})
    if args.device is not None:
        options["device"] = args.device
    return options


def sync_model_device(model: Any) -> None:
    """Include completion of asynchronous CUDA work in wall-clock timings."""
    device = getattr(getattr(model, "predictor", None), "device", None)
    if device is not None and (getattr(device, "type", None) == "cuda" or str(device).startswith("cuda")):
        import torch
        torch.cuda.synchronize(device)


def _quiet(ephemeral: bool):
    return redirect_stdout(io.StringIO()) if ephemeral else nullcontext()


def _quiet_errors(ephemeral: bool):
    return redirect_stderr(io.StringIO()) if ephemeral else nullcontext()


def warmup_models(models: dict[str, Any], frame: Any, args: argparse.Namespace) -> dict[str, bool]:
    """Warm each model on identical synthetic pixels, without recording them."""
    import numpy as np
    warmup_frame = np.zeros(frame.shape, dtype=np.uint8)
    ready = {}
    for slot, model in models.items():
        try:
            for _ in range(args.warmup):
                with _quiet(args.recording_mode == "ephemeral"), _quiet_errors(args.recording_mode == "ephemeral"):
                    model.predict(warmup_frame.copy(), **predict_options(args))
                sync_model_device(model)
            ready[slot] = args.warmup > 0
        except Exception as error:
            ready[slot] = False
            print(f"Warmup failed for {slot}: {type(error).__name__}; real frame failures will be recorded.")
    return ready


def model_config(model: Any, args: argparse.Namespace, warmed: bool) -> dict[str, Any]:
    predictor = getattr(model, "predictor", None)
    resolved = getattr(predictor, "args", None)
    backend = getattr(predictor, "model", None)
    end2end = getattr(backend, "end2end", None)
    config = dict(predict_options(args))
    config.update(warmup_passes=args.warmup, warmup_succeeded=warmed,
                  timing_scope="predict_wall_cuda_synchronized", end2end=end2end,
                  effective_imgsz=getattr(predictor, "imgsz", None),
                  effective_confidence_threshold=getattr(resolved, "conf", args.conf),
                  effective_iou_threshold=getattr(resolved, "iou", args.iou),
                  effective_max_det=getattr(resolved, "max_det", args.max_det),
                  postprocess_mode="ultralytics_end2end" if end2end is True else
                  "ultralytics_nms" if end2end is False else "ultralytics_results_unknown",
                  effective_device=str(getattr(predictor, "device", "unknown")))
    return config


def infer_frame(model: Any, model_name: str, frame: Any, args: argparse.Namespace,
                *, warmed: bool = False) -> dict[str, Any]:
    output = {"model_name": model_name, "raw_detections": None, "inference_ms": None,
              "inference_status": "ERROR", "error": "", "annotated_frame": None}
    started = None
    try:
        # One model must not mutate the image used by another model or by the
        # unannotated screenshot. The pixels, not the Python identity, are shared.
        pixels = frame.copy()
        sync_model_device(model)
        started = time.perf_counter()
        with _quiet(args.recording_mode == "ephemeral"), _quiet_errors(args.recording_mode == "ephemeral"):
            result = model.predict(pixels, **predict_options(args))[0]
        sync_model_device(model)
        output["inference_ms"] = round((time.perf_counter() - started) * 1000, 3)
        detections = raw_model_detections(result, model_name)
        for detection in detections:
            detection["bbox_xyxy"] = [detection[key] for key in ("bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2")]
        output.update(raw_detections=detections, inference_status="OK")
        if not args.no_preview or args.auto_screenshots:
            try:
                output["annotated_frame"] = result.plot()
            except Exception:
                # Rendering can be reconstructed from the recorded boxes.
                pass
    except Exception as error:
        if started is not None:
            output["inference_ms"] = round((time.perf_counter() - started) * 1000, 3)
        output["error"] = f"{type(error).__name__}: {str(error)[:150]}"
    output["config"] = model_config(model, args, warmed)
    return output


def _text(cv2: Any, image: Any, text: str, xy: tuple[int, int],
          *, color=(235, 235, 235), scale=0.5) -> None:
    cv2.putText(image, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def compose_display(original: Any, outputs: dict[str, dict[str, Any]], meta: dict[str, Any],
                    state: dict[str, Any], cv2: Any, np: Any) -> Any:
    """Render all panels only after every model has completed the same frame."""
    if state.get("verification_comparison"):
        if __package__:
            from .verification_comparison import compose_verification_comparison
        else:
            from verification_comparison import compose_verification_comparison
        return compose_verification_comparison(original, outputs["single"], meta, state, cv2, np)
    height, width = original.shape[:2]
    visual = meta.get("visual_observation")
    view_width = max(width, 480) if visual is not None else width
    view_height = round(height * view_width / width)
    panels = []
    for slot, output in outputs.items():
        image = output.get("annotated_frame")
        if image is not None and image.shape[:2] != original.shape[:2]:
            # Never put source-normalized joints onto an independently resized plot.
            image = None
        if image is None:
            image = original.copy()
            for box in output.get("raw_detections") or []:
                x1, y1, x2, y2 = (int(round(value)) for value in box["bbox_xyxy"])
                cv2.rectangle(image, (x1, y1), (x2, y2), (70, 220, 80), 1)
                _text(cv2, image, f"{box['class_name']} {box['confidence']:.2f}",
                      (max(0, x1), max(13, y1 - 3)), color=(70, 220, 80), scale=0.4)
        else:
            image = image.copy()
        if visual is not None and state.get("pose_overlay", True):
            if __package__:
                from .pose_observation import draw_pose_overlay
            else:
                from pose_observation import draw_pose_overlay
            image = draw_pose_overlay(image, visual["pose"], cv2, show_unreliable=True)
        hand = visual.get("hand_roi") if visual is not None else None
        if hand is not None:
            for roi in hand.get("rois", []):
                left, top, right, bottom = map(int, roi["roi_xyxy"])
                color = (0, 180, 255) if roi["hand"] == "left" else (255, 160, 30)
                cv2.rectangle(image, (left, top), (max(left, right-1), max(top, bottom-1)), color, 1)
                _text(cv2, image, roi["hand"] + " hand ROI", (left, max(12, top-4)), color=color, scale=.35)
                for detection in roi.get("mapped_detections") or []:
                    x1, y1, x2, y2 = (int(round(value)) for value in detection["bbox_xyxy"])
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 1)
                    _text(cv2, image, f"ROI {detection['class_name']} {detection['confidence']:.2f}",
                          (max(0, x1), max(13, y1-3)), color=color, scale=.35)
        if visual is not None and visual.get("screen_roi") is not None:
            if __package__:
                from .verification_comparison import draw_context_regions
            else:
                from verification_comparison import draw_context_regions
            draw_context_regions(image, visual["screen_roi"], meta,
                                 hashlib.sha256(original.tobytes()).hexdigest(), cv2, np)
        if view_width != width:
            image = cv2.resize(image, (view_width, view_height))
        panel = np.zeros((view_height + 62, view_width, 3), dtype=np.uint8)
        panel[62:, :] = image
        model_label = Path(output["model_name"]).name
        _text(cv2, panel, f"{slot.upper()} | {model_label}", (8, 20))
        elapsed = output["inference_ms"]
        _text(cv2, panel, f"Frame {meta['frame_id']} | {elapsed if elapsed is not None else '-'} ms", (8, 40))
        status = output["inference_status"]
        _text(cv2, panel, status, (8, 57), color=(80, 220, 80) if status == "OK" else (70, 70, 255), scale=0.4)
        panels.append(panel)
    combined = np.hstack(panels)
    hand = visual.get("hand_roi") if visual is not None else None
    footer_height = 252 if hand is not None else 192 if visual is not None else 112
    verification = visual.get("verification") if visual is not None else None
    footer = np.zeros((footer_height + (24 if verification is not None else 0) + (20 if state.get("test_media_status") else 0) +
                       (24 if state.get("test_action_prompt") else 0),
                       combined.shape[1], 3), dtype=np.uint8)
    auto = "ON" if state["auto"] else "OFF"
    camera_status = state.get("camera_status", meta["camera_status"])
    _text(cv2, footer, f"Camera: {camera_status} | Overall FPS: {meta.get('overall_fps', 0):.2f}", (8, 20))
    _text(cv2, footer, f"Auto screenshots: {auto} ({state.get('capture_policy', 'balanced')}) | Saved: {state['auto_count']}/{state['max_auto']}", (8, 42))
    # Last snapshot name/status contains no access keys or raw detection text.
    _text(cv2, footer, str(state["snapshot_status"])[:max(35, combined.shape[1] // 8)], (8, 64), scale=0.43)
    _text(cv2, footer, "Space: freeze view | S: snapshot | A: auto | Q/Esc: quit", (8, 87), scale=0.43)
    received = meta.get("received_monotonic")
    age = "" if received is None else f" | frame age: {max(0, time.monotonic() - received) * 1000:.0f} ms"
    _text(cv2, footer, ("FROZEN VIEW - collection continues" if state["paused"] else "LIVE") + age, (8, 105), scale=0.4)
    if visual is not None:
        pose, motion = visual["pose"], visual["motion"]
        _text(cv2, footer, f"Pose inference: {pose['status']} | {pose.get('inference_ms')} ms | P: skeleton {'ON' if state.get('pose_overlay', True) else 'OFF'}", (8, 125), scale=0.43)
        _text(cv2, footer, f"Y/P: {visual['yolo_fps']:.1f}/{visual['pose_fps']:.1f} Hz | Camera motion: {motion.get('camera_motion_status', '-')}", (8, 145), scale=0.43)
        _text(cv2, footer, f"Wrist L/R: {motion.get('left_wrist_status', '-')}/{motion.get('right_wrist_status', '-')}", (8, 165), scale=0.4)
        _text(cv2, footer, "Joints: solid=usable, ring=uncertain | L/R=body side", (8, 185), scale=0.4)
        if hand is not None:
            added = hand.get("additional_inference_ms")
            _text(cv2, footer, f"Hand ROI: {hand['status']} | extra YOLO {added if added is not None else '-'} ms",
                  (8, 205), scale=.4)
            comparison = hand.get("comparison") or {}
            _text(cv2, footer, f"Phone candidates FF/ROI: {comparison.get('full_frame_phone_count', '-')}/"
                  f"{comparison.get('roi_phone_count', '-')} | NOT verified accuracy", (8, 225), scale=.38)
            detail = hand.get("fallback_reason") or "; ".join(
                f"{side}: {info.get('status', 'UNKNOWN')}" for side, info in hand.get("hand_status", {}).items())
            _text(cv2, footer, detail[:92], (8, 245), scale=.36)
    if verification is not None:
        if __package__:from .verification_comparison import budget_notice_line
        else:from verification_comparison import budget_notice_line
        budget_line,budget_color=budget_notice_line(verification)
        _text(cv2, footer, budget_line or f"AI evidence: {verification.get('backend', 'mock')} | "
              f"{verification.get('status', 'UNKNOWN')} | tracks: {len(verification.get('objects', []))}",
              (8, footer_height+18), scale=.38,color=budget_color)
        footer_height += 24
    if state.get("test_media_status"):
        _text(cv2, footer, state["test_media_status"][:100], (8, footer_height+15), scale=.37)
    if state.get("test_action_prompt"):
        if __package__:
            from .verification_comparison import _needs_unicode_prompt, _place_chinese_action_prompt
        else:
            from verification_comparison import _needs_unicode_prompt, _place_chinese_action_prompt
        if _needs_unicode_prompt(state["test_action_prompt"]):
            footer = _place_chinese_action_prompt(footer,state["test_action_prompt"],
                footer_height+(24 if state.get("test_media_status") else 4),cv2,np)
        else:
            _text(cv2, footer, state["test_action_prompt"],
                  (8, footer_height+(38 if state.get("test_media_status") else 19)),
                  scale=.43, color=(0, 230, 255))
    image = np.vstack((combined, footer))
    if state["scale"] != 1:
        image = cv2.resize(image, (int(image.shape[1] * state["scale"]), int(image.shape[0] * state["scale"])))
    return image


def _metadata_outputs(outputs: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {slot: {key: value for key, value in output.items() if key != "annotated_frame"}
            for slot, output in outputs.items()}


def _open_capture(cv2: Any, args: argparse.Namespace):
    # Device sources must be integer indices. Passing "0" through FFmpeg opens
    # a file/URL named 0, not a Windows DroidCam/USB virtual camera.
    source = args.camera_url
    device = None
    device_backend = "camera"
    if type(source) is int:
        if source < 0:
            raise ValueError("Camera device index must be nonnegative")
        device = source
    elif isinstance(source, str):
        text = source.strip()
        if re.fullmatch(r"[0-9]+", text):
            device = int(text)
        elif text.casefold().startswith(("camera:", "msmf:")):
            match = re.fullmatch(r"(camera|msmf):([0-9]+)", text, flags=re.IGNORECASE)
            if match is None:
                raise ValueError("Use camera:<nonnegative device index> or msmf:<index>")
            device_backend, device = match.group(1).casefold(), int(match.group(2))
    if device is not None:
        # Network open/read timeout properties are not device backend options.
        if device_backend == "msmf":
            if sys.platform != "win32" or not hasattr(cv2, "CAP_MSMF"):
                raise ValueError("msmf:<index> requires Windows Media Foundation support")
            return cv2.VideoCapture(device, cv2.CAP_MSMF)
        if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
            return cv2.VideoCapture(device, cv2.CAP_DSHOW)
        return cv2.VideoCapture(device)
    if all(hasattr(cv2, name) for name in ("CAP_FFMPEG", "CAP_PROP_OPEN_TIMEOUT_MSEC", "CAP_PROP_READ_TIMEOUT_MSEC")):
        timeout = int(args.camera_timeout * 1000)
        return cv2.VideoCapture(args.camera_url, cv2.CAP_FFMPEG,
                                [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, timeout, cv2.CAP_PROP_READ_TIMEOUT_MSEC, timeout])
    return cv2.VideoCapture(args.camera_url)


def run(args: argparse.Namespace) -> None:
    if getattr(args, "verification_candidate_freeze", None):
        if __package__:
            from .candidate_runtime_binding import verify_runtime_binding
        else:
            from candidate_runtime_binding import verify_runtime_binding
        verify_runtime_binding(args)
    import cv2
    import numpy as np
    import ultralytics

    root = Path(__file__).resolve().parents[2]
    benchmark = args.mode == "benchmark"
    camera_data_dir = root / "data" / "Camera" / "cameraActivityDataCollection"
    output_dir = Path(args.output_dir).expanduser() if args.output_dir else (
        camera_data_dir / "benchmarks" if benchmark else camera_data_dir)
    logger = None if args.visual_features else (BenchmarkDataLogger if benchmark else SingleModelDataLogger)(output_dir, recording_mode=args.recording_mode)
    snapshots = SnapshotCapture(output_dir, enabled=args.recording_mode != "ephemeral")
    gate = AutoCaptureGate(cooldown_seconds=args.screenshot_cooldown, max_captures=args.max_auto_screenshots,
                           min_interval_seconds=args.screenshot_min_interval)
    names = ({"n": args.n_model, "s": args.s_model, "m": args.m_model} if benchmark else {"single": args.model})
    ephemeral = args.recording_mode == "ephemeral"
    with _quiet(ephemeral), _quiet_errors(ephemeral):
        models = {slot: ultralytics.YOLO(name) for slot, name in names.items()}
    warmup_ready = {slot: False for slot in names}
    session_id = uuid4().hex
    test_media = None
    source_media = None
    capture_media = None
    if getattr(args, "record_source_video", False):
        if getattr(args, "source_video_mode", "sampled") == "capture":
            if __package__:
                from .camera_capture_video import CaptureVideoRecorder
            else:
                from camera_capture_video import CaptureVideoRecorder
            capture_media = CaptureVideoRecorder(output_dir, session_id,
                fps=args.test_media_fps, queue_size=args.source_video_queue)
        else:
            if __package__:
                from .camera_test_media import CameraTestMediaRecorder
            else:
                from camera_test_media import CameraTestMediaRecorder
            source_media = CameraTestMediaRecorder(output_dir / "source_video", record_video=True,
                video_source="original", fps=args.test_media_fps)
    if args.record_test_video or args.test_snapshot_interval:
        if __package__:
            from .camera_test_media import CameraTestMediaRecorder
        else:
            from camera_test_media import CameraTestMediaRecorder
        media_dir = Path(args.test_media_dir).expanduser() if args.test_media_dir else (
            output_dir / "camera_test_media")
        test_media = CameraTestMediaRecorder(media_dir, record_video=args.record_test_video,
            snapshot_interval=args.test_snapshot_interval, fps=args.test_media_fps)
    visual_pipeline = None
    if args.visual_features:
        if __package__:
            from .single_camera_observation import SingleObservationPipeline
        else:
            from single_camera_observation import SingleObservationPipeline
        roi_args = copy(args)
        roi_args.no_preview, roi_args.auto_screenshots = True, False
        def infer_roi(pixels):
            return infer_frame(models["single"], names["single"], pixels, roi_args,
                               warmed=warmup_ready["single"])
        with _quiet(ephemeral), _quiet_errors(ephemeral):
            visual_pipeline = SingleObservationPipeline(args, output_dir, session_id,
                **({"roi_infer": infer_roi} if args.hand_roi else {}))
    state = {"auto": benchmark and args.auto_screenshots and not ephemeral, "auto_count": 0,
             "verification_comparison": getattr(args, "verification_comparison", False),
             "verification_source_view": getattr(args, "verification_source_view", "reviewed") == "reviewed",
             "capture_policy": args.auto_capture_policy,
             "pose_overlay": True, "pose_error": "",
             "max_auto": args.max_auto_screenshots, "paused": False, "scale": args.display_scale,
             "snapshot_status": "Snapshots disabled in ephemeral mode" if ephemeral else "No screenshots saved",
             "camera_status": "CONNECTING"}
    review_buffer = None
    if state["verification_comparison"]:
        if __package__:
            from .verification_review import ReviewedFrameBuffer
        else:
            from verification_review import ReviewedFrameBuffer
        review_buffer = ReviewedFrameBuffer()
    if test_media is not None:
        state["test_media_status"] = "Test recording enabled (local only)"
    trial = None
    if getattr(args, "verification_trial", False):
        if __package__:
            from .verification_trial import VerificationTrialRecorder
        else:
            from verification_trial import VerificationTrialRecorder
        def trial_comparison(original, output, source_meta, visual):
            source_meta = {**source_meta, "visual_observation": visual}
            return compose_display(original, {"single": output}, source_meta,
                                   {**state, "paused": False, "scale": 1.}, cv2, np)
        trial = VerificationTrialRecorder(output_dir / "verification" / "live_trials", session_id,
            max_samples=8, comparison_renderer=trial_comparison)
    print(f"FocusBuddy {'YOLO + Pose + Motion' if args.visual_features else 'raw YOLO'} | {args.mode} | {args.recording_mode}")
    if not ephemeral:
        print(f"Session: {session_id}\nOutput: {output_dir}")
        if args.visual_features:
            print(f"Camera CSV layout: {args.camera_csv_layout}")
    print("One camera connection; all models use identical source pixels. No activity recognition.")
    if not args.no_preview:
        print("Click preview: Space freezes view; S saves shown frame; A toggles auto; Q/Esc exits.")
        if review_buffer is not None:
            print("AI annotations use their original source frame. L toggles reviewed source / current live frame.")
    cap, reader, latest, shown = None, None, None, None
    opened, quit_requested, warmed_once = False, False, False
    frame_id, valid_frames = 0, 0
    previous_source_frame = 0
    snapshot_retry_at = 0.0
    fps_started = time.monotonic()
    capture_started, measurement_started = time.monotonic(), None

    def window_closed() -> bool:
        if not opened:
            return False
        try:
            return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
        except cv2.error:
            return True

    def capture_packet(packet, events=(), *, manual=False):
        nonlocal snapshot_retry_at
        if ephemeral:
            state["snapshot_status"] = "Snapshots disabled in ephemeral mode"
            return
        try:
            saved = snapshots.save(session_id=packet["meta"]["session_id"], frame_id=packet["meta"]["frame_id"],
                                   timestamp_utc=packet["meta"]["timestamp_utc"],
                                   comparison=packet["comparison"], original=packet["original"],
                                   events=events, manual=manual)
            if saved:
                snapshot_retry_at = 0.0
                if not manual:
                    gate.mark_saved(events)
                    state["auto_count"] += 1
                state["snapshot_status"] = "Saved " + Path(saved["comparison_path"]).name
                print("Snapshot saved." if ephemeral else state["snapshot_status"])
        except Exception as error:
            snapshot_retry_at = time.monotonic() + max(1.0, args.screenshot_cooldown)
            detail = str(error).replace("\n", " ").replace("\r", " ")
            state["snapshot_status"] = f"Snapshot failed: {type(error).__name__}: {detail[:220]}"
            print(state["snapshot_status"])

    def present(packet, *, delay=1, finished=False):
        nonlocal shown, opened, quit_requested
        if args.no_preview:
            return
        if window_closed():
            quit_requested = True
            return
        if not state["paused"] or shown is None:
            shown = (review_buffer.select(packet, reviewed=state["verification_source_view"])
                     if review_buffer is not None else packet)
        if shown is None:
            return
        shown["comparison"] = compose_display(shown["original"], shown["outputs"], shown["meta"], state, cv2, np)
        cv2.imshow(WINDOW, shown["comparison"])
        opened = True
        verification_runtime = getattr(visual_pipeline,"verification",None)
        if getattr(args,"local_voice_feedback",False) and verification_runtime is not None and review_buffer is not None:
            same_display=all((shown.get("meta") or {}).get(field)==(packet.get("meta") or {}).get(field)
                for field in ("session_id","frame_id","sample_id","source_frame_sha256"))
            verification_runtime.present_feedback(review_buffer.select(packet,reviewed=True),cv2,current_packet=packet,
                current_frame_displayed=bool(same_display and not state["paused"] and not finished))
            voice=getattr(verification_runtime,"voice_feedback",None)
            if same_display and not state["paused"] and not finished and voice is not None and voice.live_question_overlay():
                overlay=voice.annotate_live(shown["original"],shown["meta"],cv2)
                shown["comparison"]=compose_display(overlay,shown["outputs"],shown["meta"],state,cv2,np)
                cv2.imshow(WINDOW,shown["comparison"])
        cv2.setWindowTitle(WINDOW, "FocusBuddy | " + ("FINISHED - S: screenshot, Q/Esc: close" if finished else args.mode))
        key = cv2.waitKey(delay) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or window_closed():
            quit_requested = True
        elif key == ord(" "):
            state["paused"] = not state["paused"]
        elif key in (ord("a"), ord("A")):
            if benchmark and not ephemeral:
                state["auto"] = not state["auto"]
            else:
                state["snapshot_status"] = "Auto screenshots require benchmark development/minimal mode"
        elif key in (ord("s"), ord("S")):
            capture_packet(shown, manual=True)
        elif key in (ord("p"), ord("P")) and visual_pipeline is not None:
            state["pose_overlay"] = not state["pose_overlay"]
        elif key in (ord("l"), ord("L")) and review_buffer is not None:
            state["verification_source_view"] = not state["verification_source_view"]

    def stop_reader():
        nonlocal reader
        if reader is not None:
            if not reader.close(timeout=args.camera_timeout + 1.0):
                print("Camera read is still finishing after its timeout; collection has stopped.")
            reader = None

    try:
        if args.capture_mode == "latest":
            reader = LatestFrameReader(lambda: _open_capture(cv2, args), timestamp=timestamp_utc,
                                       retry_seconds=args.retry_seconds,
                                       **({"publication_sink": capture_media.submit} if capture_media else {})).start()
        while not quit_requested:
            if args.max_seconds and time.monotonic() - (
                    measurement_started if measurement_started is not None else capture_started) >= args.max_seconds:
                break
            incoming = None
            if reader is not None:
                incoming = reader.read(timeout=0.05)
                if incoming is None:
                    if latest is not None:
                        state["camera_status"] = "WAITING (last captured image shown)"
                        present(latest)
                    continue
                # Keep draining the camera during synthetic warmup, then select
                # a fresh frame for the first recorded three-model comparison.
                if incoming["frame"] is not None and not warmed_once:
                    warmup_ready = warmup_models(models, incoming["frame"], args)
                    warmed_once = True
                    fps_started = time.monotonic()
                    if args.warmup:
                        continue
            frame_id += 1
            meta = {"session_id": session_id, "frame_id": frame_id,
                    "timestamp_utc": incoming["timestamp_utc"] if incoming is not None else timestamp_utc(),
                    "camera_status": "DISCONNECTED", "frame_width": None, "frame_height": None,
                    "overall_fps": 0.0, "source_frame_sha256": "",
                    "config": {**predict_options(args), "warmup_passes": args.warmup,
                               "capture_policy": args.capture_mode,
                               "source_video_mode": args.source_video_mode if args.record_source_video else "disabled",
                               "automatic_capture_policy": args.auto_capture_policy,
                               "automatic_capture_enabled": state["auto"],
                               "disagreement_min_confidence": args.disagreement_min_conf,
                               "disagreement_match_iou": max(args.match_iou, 0.5 if args.auto_capture_policy == "strict" else 0.4)
                               if args.auto_capture_policy in ("strict", "balanced") else args.match_iou,
                               "screenshot_min_interval_seconds": args.screenshot_min_interval,
                               "screenshot_region_cooldown_seconds": args.screenshot_cooldown,
                               "ultralytics_version": getattr(ultralytics, "__version__", "")}}
            frame = None
            if incoming is not None:
                frame = incoming["frame"]
                meta["received_monotonic"] = incoming["received_monotonic"]
                source_frame = incoming["source_frame_id"]
                meta["config"].update(
                    camera_frame_sequence=source_frame,
                    capture_packet_sequence=incoming["sequence"],
                    skipped_camera_frames=max(0, source_frame - previous_source_frame - 1) if frame is not None else 0,
                    camera_failures_total=incoming.get("camera_failures_total", 0),
                    last_capture_error=incoming.get("last_failure_error", ""),
                    last_capture_error_at=incoming.get("last_failure_timestamp_utc", ""),
                    last_capture_failure_sequence=incoming.get("last_failure_sequence"),
                    publication_sink_errors=incoming.get("publication_sink_errors", 0),
                    capture_age_at_inference_ms=round(max(0, time.monotonic() - incoming["received_monotonic"]) * 1000, 3),
                )
                if frame is None:
                    meta["error"] = incoming["error"] or "camera_read_failed"
                else:
                    previous_source_frame = source_frame
            else:
                try:
                    if cap is None or not cap.isOpened():
                        if cap is not None:
                            cap.release()
                        cap = _open_capture(cv2, args)
                    if cap.isOpened():
                        ok, frame = cap.read()
                        if not ok:
                            frame = None
                        else:
                            # Sequential capture is retained for replay/tests.
                            meta["timestamp_utc"] = timestamp_utc()
                            meta["received_monotonic"] = time.monotonic()
                except Exception as error:
                    meta["error"] = type(error).__name__
            if frame is None:
                state["camera_status"] = "DISCONNECTED (last captured image shown)"
                if review_buffer is not None:
                    review_buffer.clear()
                outputs = {slot: {"model_name": name, "raw_detections": None,
                                  "inference_ms": None, "inference_status": "NOT_RUN",
                                  "error": meta.get("error", "camera_read_failed"),
                                  "config": dict(meta["config"])} for slot, name in names.items()}
                if visual_pipeline is not None:
                    visual_pipeline.disconnected(meta, outputs["single"])
                else:
                    logger.write_frame(meta, outputs if benchmark else outputs["single"])
                print("Camera disconnected; retrying.")
                if cap is not None:
                    cap.release()
                cap = None
                if latest is not None:
                    present(latest)
                if args.max_frames and frame_id >= args.max_frames:
                    break
                if reader is None:
                    time.sleep(args.retry_seconds)
                continue
            state["camera_status"] = "CONNECTED"
            verifier=getattr(visual_pipeline,"verification",None)
            if not benchmark and verifier is not None and callable(getattr(verifier,"take_validated_learning_candidate",None)):
                candidate=verifier.take_validated_learning_candidate()
                if candidate:
                    try:
                        if __package__:
                            from .camera_model_versions import file_hash
                            from .camera_candidate_training import resolve_training_parent
                            from .ai_pose_paths import local_path
                        else:
                            from data_collection.Camera.camera_model_versions import file_hash
                            from data_collection.Camera.camera_candidate_training import resolve_training_parent
                            from data_collection.Camera.ai_pose_paths import local_path
                        manifest=local_path(candidate["candidate_manifest"])
                        value=json.loads(manifest.read_text(encoding="utf-8"))
                        resolved=resolve_training_parent(value["baseline_manifest"],manifest)
                        if ((candidate.get("validation") or {}).get("accepted") is not True or
                                value.get("parent_model_sha256")!=file_hash(names["single"]) or
                                resolved["parent_model_sha256"]!=candidate.get("sha256")):
                            raise ValueError("Background candidate does not extend the currently running model")
                        replacement=ultralytics.YOLO(str(local_path(value["candidate_model_path"])))
                        if verifier.confirm_learning_candidate(str(manifest)) is not True:
                            raise ValueError("Candidate adoption was no longer current")
                        models["single"]=replacement;names["single"]=value["candidate_model_path"];args.model=names["single"]
                        verifier.reset("VALIDATED_MODEL_UPDATED")
                        warmed_once=False
                        meta["config"]["adopted_learning_candidate"]=str(manifest)
                    except Exception as error:
                        verifier.reject_learning_candidate(type(error).__name__)
                        meta["config"]["learning_candidate_adoption_error"]=type(error).__name__
            if not warmed_once:
                warmup_ready = warmup_models(models, frame, args)
                warmed_once = True
                fps_started = time.monotonic()
            meta.update(camera_status="CONNECTED", frame_width=frame.shape[1], frame_height=frame.shape[0],
                        source_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest())
            if measurement_started is None:
                measurement_started = time.monotonic()
            if args.test_action_prompts:
                prompt_elapsed = time.monotonic() - measurement_started
                stage = min(3, int(prompt_elapsed // 20))
                prompts = ("ONE HAND: phone, hold steady", "BOTTLE: hold near hand",
                           "CAMERA or PHONE: show another angle", "EMPTY HANDS: then show phone") if getattr(args, "verification_comparison", False) else (
                           "ONE HAND: phone, move slowly", "TWO HANDS: phone in view",
                           "PUT PHONE DOWN: cover wrists", "LEAVE VIEW: hands unavailable")
                remaining = max(0, 20-int(prompt_elapsed % 20))
                state["test_action_prompt"] = f"TEST {stage+1}/4 | {prompts[stage]} | {remaining}s"
                meta["config"].update(test_action_prompt=prompts[stage], test_action_stage=stage+1,
                                     test_prompt_is_ground_truth=False)
            # The complete original is retained before any model or plot sees it.
            original = frame.copy()
            if visual_pipeline is not None and not visual_pipeline.yolo_due(meta["received_monotonic"]):
                outputs = {"single": {"model_name": args.model, "raw_detections": None,
                                      "inference_ms": None, "inference_status": "SKIPPED", "error": "",
                                      "annotated_frame": None, "config": model_config(models["single"], args, warmup_ready["single"])}}
            else:
                outputs = {slot: infer_frame(model, names[slot], original, args, warmed=warmup_ready[slot])
                           for slot, model in models.items()}
            valid_frames += 1
            meta["overall_fps"] = round(valid_frames / max(0.000001, time.monotonic() - fps_started), 3)
            meta["inference_total_ms"] = round(sum(output["inference_ms"] or 0 for output in outputs.values()), 3)
            if "received_monotonic" in meta:
                meta["config"]["capture_age_at_write_ms"] = round(
                    max(0, time.monotonic() - meta["received_monotonic"]) * 1000, 3)
            serial_outputs = _metadata_outputs(outputs)
            if visual_pipeline is not None:
                meta["visual_observation"] = visual_pipeline.process(original, meta, serial_outputs["single"])
                if trial is not None:
                    try:
                        trial.observe(original, {**meta, "sample_id": meta["visual_observation"]["sample_id"]},
                                      serial_outputs["single"], meta["visual_observation"])
                    except Exception as error:
                        print("Trial recording error: " + type(error).__name__)
                pose_error = meta["visual_observation"]["pose"].get("error", "")
                if pose_error and pose_error != state["pose_error"]:
                    print("Pose unavailable/error; YOLO continues: " + str(pose_error)[:220])
                if pose_error or meta["visual_observation"]["pose"]["status"] in ("OK", "NO_POSE"):
                    state["pose_error"] = pose_error
            else:
                logger.write_frame(meta, serial_outputs if benchmark else serial_outputs["single"])
            packet = {"meta": meta, "original": original, "outputs": outputs, "comparison": None}
            if source_media is not None:
                source_meta = {**meta, "sample_id": meta.get("visual_observation", {}).get("sample_id") or uuid4().hex}
                source_media.observe(original, original, source_meta, timestamp_seconds=time.monotonic())
            if capture_media is not None:
                state["capture_video_status"] = capture_media.status()
            if review_buffer is not None:
                review_buffer.observe(packet)
            display_packet = (review_buffer.select(packet, reviewed=state["verification_source_view"])
                              if review_buffer is not None else packet)
            if not args.no_preview or state["auto"] or test_media is not None:
                display_packet["comparison"] = compose_display(display_packet["original"], display_packet["outputs"],
                                                               display_packet["meta"], state, cv2, np)
            if test_media is not None:
                try:
                    media_meta = dict(display_packet["meta"])
                    media_meta["sample_id"] = media_meta.get("visual_observation", {}).get("sample_id")
                    media_state = test_media.observe(display_packet["original"], display_packet["comparison"], media_meta,
                                                   timestamp_seconds=time.monotonic())
                    state["test_media_status"] = str(media_state.get("status", "Recording"))
                except Exception as error:
                    message = "Test media error: " + type(error).__name__ + ": " + str(error)[:140]
                    if state.get("test_media_status") != message:
                        print(message)
                    state["test_media_status"] = message
            if benchmark and state["auto"]:
                events = find_disagreements(serial_outputs, match_iou=args.match_iou,
                                            confidence_gap=args.confidence_gap, policy=args.auto_capture_policy,
                                            min_confidence=args.disagreement_min_conf)
                eligible = gate.eligible(events)
                if eligible and time.monotonic() >= snapshot_retry_at:
                    capture_packet(packet, eligible)
                elif events and time.monotonic() >= snapshot_retry_at:
                    state["snapshot_status"] = ("Automatic screenshot limit reached" if gate.saved_count >= gate.max_captures
                                                else "Candidate found; waiting for screenshot cooldown")
                elif not events and time.monotonic() >= snapshot_retry_at:
                    state["snapshot_status"] = ("Auto capture skipped: a model did not finish successfully"
                                                if any(output["inference_status"] != "OK" for output in outputs.values())
                                                else f"No qualifying disagreement ({args.auto_capture_policy})")
            latest = packet
            present(packet)
            if args.max_frames and frame_id >= args.max_frames:
                break
        stop_reader()
        if cap is not None:
            cap.release()
            cap = None
        state["camera_status"] = "FINISHED (stream released)"
        if opened and not quit_requested and not args.close_preview_on_finish and latest is not None:
            while not quit_requested:
                present(latest, delay=50, finished=True)
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        stop_reader()
        if cap is not None:
            cap.release()
            cap = None
        # Release the GUI before a bounded provider shutdown waits for already
        # submitted work. A closed window is not a promise that HTTP has ended.
        if opened:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            opened = False
        if visual_pipeline is not None and getattr(args, "ai_verification", "off") == "openai":
            print("Camera/preview stopped. Finishing already-started AI requests; no new requests will be sent.")
        if capture_media is not None:
            try:
                print("Independent camera-receive video: " + json.dumps(
                    capture_media.close(timeout=10.), ensure_ascii=False, default=str))
            except Exception as error:
                print("Capture video cleanup error: " + type(error).__name__)
        if source_media is not None:
            try:
                source_state = source_media.close(timestamp_seconds=time.monotonic())
                print("Unannotated sampled source video: " + json.dumps(source_state, ensure_ascii=False, default=str))
            except Exception as error:
                print("Source video cleanup error: " + type(error).__name__)
        if test_media is not None:
            try:
                media_result = test_media.close(timestamp_seconds=time.monotonic())
                print("Test media: " + json.dumps({key: media_result[key] for key in
                    ("status", "directory", "video_path", "manifest_path", "snapshot_count", "video_frame_count", "errors")
                    if key in media_result}, ensure_ascii=False, default=str))
            except Exception as error:
                print("Test media cleanup error: " + type(error).__name__)
        if visual_pipeline is not None:
            try:
                final_events = visual_pipeline.close() or []
                if trial is not None:
                    trial_result = trial.close(final_events)
                    print("Verification trial: " + json.dumps(trial_result, ensure_ascii=False, default=str))
            except Exception as error:
                print("Pose cleanup failed: " + type(error).__name__)
        if review_buffer is not None:
            review_buffer.clear()
        print("Live YOLO session ended.")


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "benchmark"), default="single")
    parser.add_argument("--camera-url", default=DEFAULT_CAMERA_URL,
                        help="Network/file source, camera:<index> / numeric local device, or Windows msmf:<index>")
    parser.add_argument("--visual-features", action=argparse.BooleanOptionalAction, default=None,
                        help="Single mode defaults to YOLO/Pose/Motion observation logging; --no-visual-features retains raw Phase 1")
    parser.add_argument("--pose", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--camera-csv-layout", choices=("single", "split"), default="single",
                        help="Phase 2 defaults to one CSV containing full detection/landmark JSON; split is an optional development export")
    parser.add_argument("--pose-model", default=str(Path(__file__).resolve().parent / "models" / "pose_landmarker_heavy.task"))
    parser.add_argument("--pose-input", choices=("full_frame", "person_crop"), default=None,
                        help="Optional dynamic person-box input experiment; cropped mode uses stateless IMAGE inference")
    parser.add_argument("--safe-person-crop", action=argparse.BooleanOptionalAction, default=None,
                        help="Single mode falls back to full-frame Pose when crop margins or extremities are uncertain")
    parser.add_argument("--hand-roi", action=argparse.BooleanOptionalAction, default=None,
                        help="Single defaults to same-frame reliable-wrist ROI YOLO; --no-hand-roi retains Phase 2 logging")
    parser.add_argument("--hand-roi-size-multiplier", type=float, default=2.4)
    parser.add_argument("--hand-roi-min-fraction", type=float, default=.20)
    parser.add_argument("--hand-roi-max-fraction", type=float, default=.65)
    parser.add_argument("--pose-crop-padding", type=float, default=0.35,
                        help="Dynamic person box margin on each side, as a fraction of box width/height")
    parser.add_argument("--pose-person-confidence", type=float, default=0.5)
    parser.add_argument("--screen-roi", action=argparse.BooleanOptionalAction, default=None,
                        help="Single-mode dynamic screen candidates and approximate head-direction context; not eye tracking")
    parser.add_argument("--head-context-angle", type=float, default=35., help="Heuristic 2-D head-context half-angle in degrees, not measured eye field of view")
    parser.add_argument("--head-context-extent", type=float, default=.6, help="Head-context extent as a fraction of image diagonal")
    parser.add_argument("--pose-reliability", action=argparse.BooleanOptionalAction, default=True,
                        help="Evaluate landmark scores, temporal/geometry anomalies without changing raw coordinates")
    parser.add_argument("--yolo-fps", type=float, default=0.0, help="Single-mode maximum YOLO rate; 0 runs every selected frame")
    parser.add_argument("--pose-fps", type=float, default=5.0, help="Maximum Pose processing rate; 0 runs every selected frame")
    parser.add_argument("--pose-min-visibility", type=float, default=0.5)
    parser.add_argument("--pose-min-presence", type=float, default=0.5)
    parser.add_argument("--motion-max-gap", type=float, default=2.0)
    parser.add_argument("--capture-mode", choices=("latest", "sequential"), default="latest",
                        help="latest drains the live stream to one shared newest frame; sequential retains each read")
    parser.add_argument("--model", default="yolo26m.pt", help="Single-mode YOLO model")
    for slot, name in BENCHMARK_MODELS.items():
        parser.add_argument(f"--{slot}-model", default=name, help=f"Benchmark {slot} model path")
    parser.add_argument("--recording-mode", choices=("development", "minimal", "ephemeral"), default="development")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--max-det", type=int, default=1000)
    parser.add_argument("--device", default=None, help="Shared device, e.g. cpu or 0")
    parser.add_argument("--warmup", type=int, default=1, help="Synthetic warmup passes per model, excluded from CSV")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Selected frame/disconnect records, excluding warmup; 0 is unlimited")
    parser.add_argument("--max-seconds", type=float, default=0., help="Maximum acquisition seconds; 0 is unlimited")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--record-test-video", action="store_true",
                        help="Explicitly save annotated preview AVI locally; never enabled by default")
    parser.add_argument("--record-source-video", action="store_true",
                        help="Opt in to a separate unannotated sampled-source AVI, using the same camera reader")
    parser.add_argument("--source-video-mode", choices=("sampled", "capture"), default="sampled",
                        help="sampled records model-selected frames; capture records received frames independently of inference")
    parser.add_argument("--source-video-queue", type=int, default=32,
                        help="Bounded nonblocking capture-video writer queue; dropped frames are explicitly counted")
    parser.add_argument("--test-snapshot-interval", type=float, default=0.,
                        help="Explicit interval in seconds for original+annotated PNG pairs; 0 disables")
    parser.add_argument("--test-media-fps", type=float, default=10., help="Encoded preview FPS with wall-time frame holds")
    parser.add_argument("--test-media-dir", default=None, help="Base directory for a new unique local media session")
    parser.add_argument("--test-action-prompts", action="store_true",
                        help="Show four 20-second local test prompts; these are not recognized activity labels")
    parser.add_argument("--close-preview-on-finish", action="store_true")
    parser.add_argument("--display-scale", type=float, default=1.5)
    parser.add_argument("--auto-screenshots", action="store_true", help="Opt in to local disagreement images (benchmark only)")
    parser.add_argument("--auto-capture-policy", choices=("balanced", "strict", "broad"), default="balanced",
                        help="balanced allows clear two-vs-one differences; strict requires three distinct outcomes; broad retains legacy triggers")
    parser.add_argument("--disagreement-min-conf", type=float, default=0.5,
                        help="Minimum returned-box confidence for balanced/strict screenshots; does not filter raw CSV")
    parser.add_argument("--screenshot-cooldown", type=float, default=30.0,
                        help="Cooldown for the same disagreement type and overlapping object region")
    parser.add_argument("--screenshot-min-interval", type=float, default=15.0,
                        help="Minimum seconds between any two successful automatic captures; 0 disables the global interval")
    parser.add_argument("--max-auto-screenshots", type=int, default=100,
                        help="Maximum automatic image pairs per session; 0 disables automatic captures")
    parser.add_argument("--match-iou", type=float, default=0.3)
    parser.add_argument("--confidence-gap", type=float, default=None, help="Optional score difference trigger for broad policy")
    parser.add_argument("--retry-seconds", type=float, default=2.0)
    parser.add_argument("--camera-timeout", type=float, default=5.0)
    parser.add_argument("--verification-comparison", action="store_true", help="Same-frame Local versus Adaptive AI preview")
    parser.add_argument("--verification-source-view", choices=("live", "reviewed"), default="reviewed",
                        help="Initial comparison view: live keeps current camera frames; L toggles exact-source AI review")
    parser.add_argument("--verification-trial", action="store_true", help="Opt in to selected source-frame screenshots and independent human-review records")
    parser.add_argument("--verification-candidate-freeze", default=None,
                        help="Optional frozen candidate; checked before any model/camera/API startup")
    parser.add_argument("--test-environment-id", default=None,
                        help="Explicit physical environment declared in the frozen sampling plan")
    if __package__:
        from .verification_runtime import add_verification_arguments, validate_verification_arguments
    else:
        from verification_runtime import add_verification_arguments, validate_verification_arguments
    add_verification_arguments(parser)
    args = parser.parse_args(argv)
    if args.visual_features is None:
        args.visual_features = args.mode == "single"
    if args.pose_input is None:
        args.pose_input = "person_crop" if args.mode == "single" else "full_frame"
    if args.safe_person_crop is None:
        args.safe_person_crop = args.mode == "single" and args.visual_features
    if args.hand_roi is None:
        args.hand_roi = args.mode == "single" and args.visual_features and args.pose and args.pose_reliability
    if args.screen_roi is None:
        args.screen_roi = args.mode == "single" and args.visual_features
    if args.screen_roi and (args.mode != "single" or not args.visual_features):
        parser.error("screen-roi requires Single visual features; Benchmark remains unchanged")
    if args.verification_trial:
        args.verification_comparison = True
    if args.verification_comparison and (args.mode != "single" or not args.visual_features or args.ai_verification == "off"):
        parser.error("verification comparison requires Single visual features and an explicit mock/openai verifier")
    if args.verification_trial and args.recording_mode == "ephemeral":
        parser.error("verification-trial saves selected images; use development/minimal recording")
    validate_verification_arguments(args, parser)
    if args.visual_features and args.camera_csv_layout == "split" and args.recording_mode != "development":
        parser.error("camera-csv-layout split is only available with development recording")
    if args.mode == "benchmark" and (args.visual_features or args.yolo_fps or args.pose_input != "full_frame"
                                     or args.hand_roi or args.safe_person_crop):
        parser.error("Pose/Motion and YOLO rate limits are Single-mode options; Benchmark retains all three models per frame")
    if args.hand_roi and (not args.visual_features or not args.pose or not args.pose_reliability):
        parser.error("Hand ROI requires Single visual features, Pose and reliability filtering")
    if args.hand_roi and args.camera_csv_layout != "single":
        parser.error("Hand ROI uses one v4 CSV; use --no-hand-roi for the legacy split layout")
    if args.hand_roi and args.yolo_fps != 0:
        parser.error("Hand ROI keeps current full-frame YOLO as baseline/fallback; use --yolo-fps 0 or --no-hand-roi")
    if args.hand_roi and args.pose_input == "person_crop" and not args.safe_person_crop:
        parser.error("Hand ROI requires safe-person-crop; historical crop experiments can use --no-hand-roi")
    if (not math.isfinite(args.hand_roi_size_multiplier) or args.hand_roi_size_multiplier <= 0 or
        not math.isfinite(args.hand_roi_min_fraction) or not math.isfinite(args.hand_roi_max_fraction) or
        not 0 < args.hand_roi_min_fraction <= args.hand_roi_max_fraction <= 1):
        parser.error("Invalid hand ROI scale/fractions")
    if (not math.isfinite(args.test_snapshot_interval) or args.test_snapshot_interval < 0 or
            not math.isfinite(args.test_media_fps) or not 0 < args.test_media_fps <= 60):
        parser.error("Test snapshots require a nonnegative interval and media FPS in (0,60]")
    if isinstance(args.source_video_queue,bool) or not 1 <= args.source_video_queue <= 64:
        parser.error("source-video-queue must be in [1,64]")
    if args.record_source_video and args.source_video_mode == "capture" and args.capture_mode != "latest":
        parser.error("capture source video requires the single latest camera reader")
    if args.recording_mode == "ephemeral" and (args.record_test_video or args.record_source_video or args.test_snapshot_interval):
        parser.error("ephemeral does not save media; use development/minimal with explicit recording flags")
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        parser.error("max-seconds must be nonnegative and finite")
    for name in ("yolo_fps", "pose_fps"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(name.replace('_', '-') + " must be nonnegative and finite")
    for name in ("pose_min_visibility", "pose_min_presence"):
        if not math.isfinite(getattr(args, name)) or not 0 <= getattr(args, name) <= 1:
            parser.error(name.replace('_', '-') + " must be in [0,1]")
    if not math.isfinite(args.pose_crop_padding) or args.pose_crop_padding < 0:
        parser.error("pose-crop-padding must be nonnegative and finite")
    if not math.isfinite(args.pose_person_confidence) or not 0 <= args.pose_person_confidence <= 1:
        parser.error("pose-person-confidence must be in [0,1]")
    if not math.isfinite(args.head_context_angle) or not 0 < args.head_context_angle < 85:
        parser.error("head-context-angle must be in (0,85) degrees")
    if not math.isfinite(args.head_context_extent) or not 0 < args.head_context_extent <= 2:
        parser.error("head-context-extent must be in (0,2] image diagonals")
    if not math.isfinite(args.motion_max_gap) or args.motion_max_gap <= 0:
        parser.error("motion-max-gap must be positive and finite")
    if not 0 < args.conf < 1 or not 0 <= args.iou <= 1 or not 0 < args.match_iou <= 1:
        parser.error("conf must be in (0,1), iou in [0,1], match-iou in (0,1]")
    if args.imgsz <= 0 or args.max_det <= 0 or args.warmup < 0 or args.max_frames < 0 or args.max_auto_screenshots < 0:
        parser.error("Invalid nonpositive size/count or negative limit")
    for name in ("display_scale", "retry_seconds", "camera_timeout", "screenshot_cooldown"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(name.replace('_', '-') + " must be positive and finite")
    if args.confidence_gap is not None and (not math.isfinite(args.confidence_gap) or not 0 < args.confidence_gap <= 1):
        parser.error("confidence-gap must be in (0,1]")
    if args.confidence_gap is not None and args.auto_capture_policy != "broad":
        parser.error("confidence-gap requires --auto-capture-policy broad")
    if not math.isfinite(args.disagreement_min_conf) or not 0 < args.disagreement_min_conf <= 1:
        parser.error("disagreement-min-conf must be in (0,1]")
    if not math.isfinite(args.screenshot_min_interval) or args.screenshot_min_interval < 0:
        parser.error("screenshot-min-interval must be nonnegative and finite")
    if args.auto_screenshots and args.mode != "benchmark":
        parser.error("--auto-screenshots requires --mode benchmark")
    return args


if __name__ == "__main__":
    run(get_args())
