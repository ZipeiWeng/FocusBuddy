"""FocusBuddy: local camera + coarse person motion observations from 320x240 MJPEG stream.

No external AI API calls. Does not save frames or face video.
Run from the FocusBuddy repository root:
    py "data_collection/Camera/camera_motion_logger.py"

Dependencies: opencv-python, ultralytics, numpy.
Preview: click the camera window, then press Space to freeze/resume the image;
sampling continues while the preview is frozen. Q/Esc or closing the window exits.
After --max-samples, the current image stays open for screenshots; use
--close-preview-on-finish to close it automatically instead.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import csv
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__:
    from .camera_data_logging import CameraDataLogger
else:
    try:
        from camera_data_logging import CameraDataLogger
    except ModuleNotFoundError as exc:
        if exc.name != "camera_data_logging":
            raise
        from data_collection.Camera.camera_data_logging import CameraDataLogger

# Input uses the user's already-tested camera stream. Change via --camera-url if needed.
DEFAULT_CAMERA_URL = "http://192.168.1.190:81/stream"
MODEL_NAME = "yolo26m.pt"
TARGET_CLASSES = {"person", "cell phone", "keyboard", "laptop", "mouse", "book"}
PROCESSING_VERSION = "camera_cues_v1"
CSV_FIELDS = [
    "observed_at_utc", "source", "camera_status", "person_detected",
    "person_count", "person_confidence", "person_bbox_norm",
    "phone_detected", "phone_count", "phone_confidence", "phone_bbox_norm",
    "keyboard_detected", "laptop_detected", "mouse_detected", "book_detected",
    "motion_score", "person_motion_score", "motion_state", "activity_observation", "frame_width", "frame_height",
    "inference_ms", "capture_fps_observed", "model_name", "error",
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_iso(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def activity_observation(person_detected: bool, phone_detected: bool, camera_ok: bool = True) -> str:
    """Only report visible cues. No inference of work / distraction."""
    if not camera_ok:
        return "UNKNOWN"
    if person_detected and phone_detected:
        return "PERSON_AND_PHONE_VISIBLE"
    if person_detected:
        return "PERSON_VISIBLE"
    if phone_detected:
        return "PHONE_VISIBLE_ONLY"
    return "NO_PERSON_DETECTED"  # A model result, NOT a ground-truth absence.


def extract_detections(result: Any, frame_width: int, frame_height: int) -> dict[str, Any]:
    """Summarise YOLO result without depending on any particular class number."""
    names = result.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    found: dict[str, list[tuple[float, list[float]]]] = {k: [] for k in TARGET_CLASSES}
    if result.boxes is not None:
        classes = result.boxes.cls.cpu().tolist()
        scores = result.boxes.conf.cpu().tolist()
        coords = result.boxes.xyxy.cpu().tolist()
        for cls, conf, xyxy in zip(classes, scores, coords):
            name = names.get(int(cls), "")
            if name not in found:
                continue
            x1, y1, x2, y2 = xyxy
            normalized = [
                round(max(0.0, min(1.0, x1 / frame_width)), 4),
                round(max(0.0, min(1.0, y1 / frame_height)), 4),
                round(max(0.0, min(1.0, x2 / frame_width)), 4),
                round(max(0.0, min(1.0, y2 / frame_height)), 4),
            ]
            found[name].append((float(conf), normalized))

    def best(name: str) -> tuple[str, str]:
        if not found[name]:
            return "", ""
        score, rect = max(found[name], key=lambda x: x[0])
        return str(round(score, 4)), json.dumps(rect, separators=(",", ":"))

    p_conf, p_bbox = best("person")
    f_conf, f_bbox = best("cell phone")
    person = bool(found["person"])
    phone = bool(found["cell phone"])
    return {
        "person_detected": int(person),
        "person_count": len(found["person"]),
        "person_confidence": p_conf,
        "person_bbox_norm": p_bbox,
        "phone_detected": int(phone),
        "phone_count": len(found["cell phone"]),
        "phone_confidence": f_conf,
        "phone_bbox_norm": f_bbox,
        "keyboard_detected": int(bool(found["keyboard"])),
        "laptop_detected": int(bool(found["laptop"])),
        "mouse_detected": int(bool(found["mouse"])),
        "book_detected": int(bool(found["book"])),
        "activity_observation": activity_observation(person, phone),
    }


def raw_model_detections(result: Any, model_name: str,
                         detection_stage: str = "full_frame") -> list[dict[str, Any]]:
    """Serialize all returned boxes, before FocusBuddy's class filtering.

    These are Ultralytics Results after the framework/model postprocessing,
    not neural-network tensors. Coordinates/confidences are not clipped,
    rounded, renamed, or filtered here. No pixels are passed to the writer.
    """
    if result.boxes is None:
        return []
    names = result.names
    if isinstance(names, list):
        names = dict(enumerate(names))
    classes = result.boxes.cls.cpu().tolist()
    scores = result.boxes.conf.cpu().tolist()
    coords = result.boxes.xyxy.cpu().tolist()
    ids = getattr(result.boxes, "id", None)
    tracks = [None] * len(classes) if ids is None else ids.cpu().tolist()
    if not (len(classes) == len(scores) == len(coords) == len(tracks)):
        raise ValueError("Model box arrays have inconsistent lengths")
    detections = []
    for index, (class_id, score, box, track_id) in enumerate(zip(classes, scores, coords, tracks)):
        if len(box) != 4:
            raise ValueError("Model box must have four xyxy coordinates")
        detections.append({
            "detection_index": index, "class_id": int(class_id),
            "class_name": names.get(int(class_id), ""), "confidence": float(score),
            "bbox_x1": float(box[0]), "bbox_y1": float(box[1]),
            "bbox_x2": float(box[2]), "bbox_y2": float(box[3]),
            "model_name": model_name,
            "tracking_id": None if track_id is None else int(track_id),
            "detection_stage": detection_stage,
        })
    return detections


def effective_inference_config(model: Any, args: argparse.Namespace,
                               version: str) -> dict[str, Any]:
    """Read resolved SDK configuration without overriding its defaults."""
    predictor = getattr(model, "predictor", None)
    predictor_args = getattr(predictor, "args", None)

    def value(name: str) -> Any:
        configured = getattr(predictor_args, name, None)
        return configured if configured is not None else getattr(predictor, "default_" + name, None)

    end2end = getattr(getattr(predictor, "model", None), "end2end", None)
    postprocess = "ultralytics_results"
    if end2end is True:
        postprocess = "ultralytics_end2end"
    elif end2end is False:
        postprocess = "ultralytics_nms"
    return {
        "interval_seconds": args.interval, "motion_threshold": args.motion_threshold,
        "confidence_threshold": args.conf,
        "iou_threshold": value("iou") if args.iou is None else args.iou,
        "imgsz": args.imgsz, "max_det": value("max_det"),
        "postprocess_mode": postprocess, "detection_stage": "full_frame",
        "ultralytics_version": version,
    }


def record_camera_sample(recorder: CameraDataLogger, args: argparse.Namespace,
                         row: dict[str, Any], detections: list[dict[str, Any]] | None,
                         *, sampling_status: str, inference_status: str,
                         config: dict[str, Any], frames_skipped: int = 0,
                         sample_id: str | None = None) -> dict[str, Path]:
    """Write model observations and coarse activity evidence in one sample row."""
    raw_ok = detections is not None
    observation = {
        "timestamp_utc": row["observed_at_utc"],
        "sample_id": sample_id or recorder.new_sample_id(),
        "source": row.get("source", "yahboom_esp32s3_camera"),
        "camera_status": row["camera_status"], "sampling_status": sampling_status,
        "inference_status": inference_status,
        "person_detected": int(any(d["class_name"] == "person" for d in detections)) if raw_ok else None,
        "phone_detected": int(any(d["class_name"] == "cell phone" for d in detections)) if raw_ok else None,
        "detection_count": len(detections) if raw_ok else None,
        "motion_score": row.get("motion_score"), "person_motion_score": row.get("person_motion_score"),
        "frame_width": row.get("frame_width"), "frame_height": row.get("frame_height"),
        "model_name": args.model, "inference_ms": row.get("inference_ms"),
        "capture_fps_observed": row.get("capture_fps_observed"),
        "frames_skipped": frames_skipped, "error": row.get("error", ""), **config,
    }
    activity_type = row.get("activity_observation", "UNKNOWN") if sampling_status == "OBSERVED" else "UNKNOWN"
    motion_label = row.get("motion_state", "UNKNOWN") if sampling_status == "OBSERVED" else "UNKNOWN"
    if sampling_status == "SKIPPED":
        uncertainty = "stopped_before_next_observation"
    elif sampling_status != "OBSERVED":
        uncertainty = sampling_status.lower()
    elif activity_type == "NO_PERSON_DETECTED":
        uncertainty = "no_person_returned_by_detector"
    else:
        uncertainty = "motion_unavailable" if motion_label == "UNKNOWN" else ""
    evidence = ["yolo_full_frame"] if raw_ok else ["camera_status"]
    if row.get("motion_score") not in (None, ""):
        evidence.append("frame_difference")
    if row.get("person_motion_score") not in (None, ""):
        evidence.append("person_bbox_frame_difference")
    activity = {
        "activity_type": activity_type, "motion_state": motion_label,
        "evidence_source": ";".join(evidence),
        "confidence_status": "UNKNOWN" if activity_type == "UNKNOWN" else "UNVALIDATED_HEURISTIC",
        "processing_version": PROCESSING_VERSION, "uncertainty_reason": uncertainty,
        "camera_status": row["camera_status"],
        "person_detected": row.get("person_detected") if sampling_status == "OBSERVED" else None,
        "phone_detected": row.get("phone_detected") if sampling_status == "OBSERVED" else None,
        "person_motion_score": row.get("person_motion_score") if sampling_status == "OBSERVED" else None,
    }
    return recorder.write_sample(observation, detections or [], activity)


def write_csv_row(data_dir: Path, row: dict[str, Any]) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    # UTC partitioning matches the timestamp, no local/UTC midnight mismatch.
    day = str(row["observed_at_utc"])[:10]
    file = data_dir / f"camera_motion_{day}.csv"
    new = not file.exists() or file.stat().st_size == 0
    with file.open("a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow(row)
    return file


def mean_motion(prev_gray: Any, current_gray: Any) -> float | None:
    if prev_gray is None:
        return None
    import cv2
    return round(float(cv2.absdiff(prev_gray, current_gray).mean()) / 255.0, 5)


def person_region_motion(prev_gray: Any, cur_gray: Any, person_bbox_json: str) -> float | None:
    """Measure mean frame difference over the current detected person's region.

    This is a simple image-change proxy, not a validated action classifier.
    Cropping uses the current detection on both frames to avoid resize mismatch.
    """
    if prev_gray is None or not person_bbox_json:
        return None
    import cv2
    try:
        x1, y1, x2, y2 = json.loads(person_bbox_json)
    except (ValueError, TypeError):
        return None
    h, w = cur_gray.shape[:2]
    xa = max(0, min(w - 1, int(float(x1) * w)))
    xb = max(0, min(w, int(float(x2) * w)))
    ya = max(0, min(h - 1, int(float(y1) * h)))
    yb = max(0, min(h, int(float(y2) * h)))
    if xb - xa < 8 or yb - ya < 8:
        return None
    return round(float(cv2.absdiff(prev_gray[ya:yb, xa:xb], cur_gray[ya:yb, xa:xb]).mean()) / 255.0, 5)


def motion_state(person_detected: bool | None, score: float | None, threshold: float) -> str:
    """Label only crude image movement; no mental state claims."""
    if not person_detected or score is None:
        return "UNKNOWN"
    return "MOVEMENT_LIKELY" if score >= threshold else "STILL_LIKELY"


class CameraPreview:
    """Keep annotations visible and freeze only the view, not data collection."""

    NAME = "FocusBuddy Camera Activity Logger"

    def __init__(self, cv2: Any) -> None:
        self.cv2 = cv2
        self.latest_frame = None
        self.shown_frame = None
        self.frozen = False
        self.opened = False

    def closed(self) -> bool:
        if not self.opened:
            return False
        try:
            return self.cv2.getWindowProperty(self.NAME, self.cv2.WND_PROP_VISIBLE) < 1
        except self.cv2.error:
            return True

    def show(self, frame: Any = None, *, wait_ms: int = 1, allow_freeze: bool = True) -> bool:
        """Display the last detection; return True when the user requests exit."""
        if self.closed():
            return True
        if frame is not None:
            self.latest_frame = frame
        if not self.frozen or self.shown_frame is None:
            self.shown_frame = self.latest_frame
        if self.shown_frame is None:
            return False
        self.cv2.imshow(self.NAME, self.shown_frame)
        if not self.opened:
            self.cv2.setWindowTitle(self.NAME, self.NAME + " | Space: freeze preview | Q/Esc: quit")
            self.opened = True
        key = self.cv2.waitKey(wait_ms) & 0xFF
        if key in (ord("q"), ord("Q"), 27) or self.closed():
            return True
        if key == ord(" ") and allow_freeze:
            self.frozen = not self.frozen
            if self.frozen:
                self.shown_frame = self.shown_frame.copy()
                title = "FROZEN PREVIEW (sampling continues) | Space: resume | Q/Esc: quit"
            else:
                self.shown_frame = self.latest_frame
                self.cv2.imshow(self.NAME, self.shown_frame)
                title = "Space: freeze preview | Q/Esc: quit"
            self.cv2.setWindowTitle(self.NAME, self.NAME + " | " + title)
            print("Preview frozen; data collection continues." if self.frozen else "Preview resumed.")
        return False

    def hold_for_screenshot(self) -> None:
        if self.shown_frame is None or self.closed():
            return
        self.cv2.setWindowTitle(self.NAME, self.NAME + " | FINISHED - screenshot ready | Q/Esc: close")
        print("Sampling finished. Preview kept open for screenshots; press Q/Esc or close the window.")
        while not self.show(wait_ms=50, allow_freeze=False):
            pass


def run(args: argparse.Namespace) -> None:
    import cv2
    import ultralytics

    root = Path(__file__).resolve().parents[2]
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else root / "data" / "Camera" / "cameraActivityDataCollection"
    recorder = CameraDataLogger(data_dir, mode=args.recording_mode)
    ephemeral = args.recording_mode == "ephemeral"
    print(f"Camera recording mode: {args.recording_mode}")
    if ephemeral:
        print("In-memory analysis only; camera observations and activity are not saved or printed.")
    else:
        print(f"CSV output: {data_dir}")
    print("Loading local YOLO model (weights may download on first run)...")
    # Suppress SDK Python diagnostics in ephemeral mode as they can otherwise
    # be captured by an external terminal logger. No frame-save flags are used.
    with redirect_stdout(io.StringIO()) if ephemeral else nullcontext():
        with redirect_stderr(io.StringIO()) if ephemeral else nullcontext():
            model = ultralytics.YOLO(args.model)
    print("Local model ready. No cloud image analysis is used.")
    config = effective_inference_config(model, args, getattr(ultralytics, "__version__", ""))
    predict_options = {
        "conf": args.conf, "imgsz": args.imgsz, "verbose": False,
        "save": False, "save_txt": False, "save_conf": False,
        "save_crop": False, "visualize": False, "show": False,
    }
    if args.iou is not None:
        predict_options["iou"] = args.iou

    preview = not args.no_preview
    preview_window = CameraPreview(cv2) if preview else None
    if preview:
        print("Preview: click the camera window; Space freezes/resumes the image, Q/Esc exits.")
    cap = None
    prev_gray = None
    last_frame_time = time.monotonic()
    frames_since_sample = 0
    next_sample = time.monotonic()
    saved_count = 0
    frame = None

    try:
        while True:
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                print("Connecting to camera." if ephemeral else f"Connecting to camera: {args.camera_url}")
                last_frame_time = time.monotonic()
                frames_since_sample = 0
                prev_gray = None
                open_error = "open_failed"
                try:
                    cap = cv2.VideoCapture(args.camera_url)
                except Exception as exc:
                    cap = None
                    open_error = f"{type(exc).__name__}: {str(exc)[:100]}"
                if cap is None or not cap.isOpened():
                    stamp = utc_iso(utc_now())
                    record_camera_sample(recorder, args, {
                        "observed_at_utc": stamp, "source": "yahboom_esp32s3_camera",
                        "camera_status": "DISCONNECTED", "activity_observation": "UNKNOWN",
                        "model_name": args.model, "error": open_error,
                    }, None, sampling_status="CAPTURE_ERROR", inference_status="NOT_RUN", config=config)
                    print("Camera not reachable; will retry.")
                    time.sleep(args.retry_seconds)
                    continue

            read_error = "read_failed"
            try:
                ret, frame = cap.read()
            except Exception as exc:
                ret, frame = False, None
                read_error = f"{type(exc).__name__}: {str(exc)[:100]}"
            if not ret or frame is None:
                skipped = frames_since_sample
                frames_since_sample = 0
                record_camera_sample(recorder, args, {
                    "observed_at_utc": utc_iso(utc_now()),
                    "source": "yahboom_esp32s3_camera",
                    "camera_status": "DISCONNECTED", "activity_observation": "UNKNOWN",
                    "model_name": args.model, "error": read_error,
                }, None, sampling_status="CAPTURE_ERROR", inference_status="NOT_RUN",
                    config=config, frames_skipped=skipped)
                print("Frame read failed; reconnecting.")
                cap.release()
                cap = None
                time.sleep(args.retry_seconds)
                continue

            frames_since_sample += 1
            now = time.monotonic()
            if now < next_sample:
                # Keep the last annotated observation instead of immediately
                # replacing its boxes with an unannotated camera frame.
                if preview_window is not None and preview_window.show():
                    break
                continue

            interval_elapsed = max(0.001, now - last_frame_time)
            capture_fps = round(frames_since_sample / interval_elapsed, 2)
            skipped = frames_since_sample - 1
            frames_since_sample = 0
            last_frame_time = now
            next_sample = now + args.interval
            stamp = utc_iso(utc_now())
            row: dict[str, Any] = {
                "observed_at_utc": stamp,
                "source": "yahboom_esp32s3_camera",
                "camera_status": "CONNECTED",
                "capture_fps_observed": capture_fps,
                "model_name": args.model,
                "error": "",
            }
            sample_id = recorder.new_sample_id()
            detections = None
            small = None
            result = None
            display = frame if preview else None
            stage = "preprocess"
            sampling_status, inference_status = "OBSERVED", "NOT_RUN"
            interrupted = False
            try:
                h, w = frame.shape[:2]
                row.update(frame_width=w, frame_height=h)
                small = cv2.cvtColor(cv2.resize(frame, (160, 120)), cv2.COLOR_BGR2GRAY)
                motion = mean_motion(prev_gray, small)
                row["motion_score"] = motion if motion is not None else ""
                stage = "inference"
                start_infer = time.perf_counter()
                with redirect_stdout(io.StringIO()) if ephemeral else nullcontext():
                    with redirect_stderr(io.StringIO()) if ephemeral else nullcontext():
                        result = model.predict(frame, **predict_options)[0]
                row["inference_ms"] = round((time.perf_counter() - start_infer) * 1000, 1)
                inference_status = "OK"
                stage = "output"
                config = effective_inference_config(model, args, getattr(ultralytics, "__version__", ""))
                detections = raw_model_detections(result, args.model)
                stage = "processing"
                row.update(extract_detections(result, w, h))
                person_motion = person_region_motion(prev_gray, small, row.get("person_bbox_norm", ""))
                row["person_motion_score"] = "" if person_motion is None else person_motion
                row["motion_state"] = motion_state(
                    bool(row.get("person_detected")), person_motion, args.motion_threshold
                )
            except KeyboardInterrupt:
                interrupted = True
                sampling_status = "INTERRUPTED"
                inference_status = "ERROR" if stage == "inference" else inference_status
                row.update(activity_observation="UNKNOWN", motion_state="UNKNOWN", error="interrupted")
            except Exception as exc:
                # Preserve model boxes if only later activity processing failed.
                sampling_status = {"preprocess": "PREPROCESS_ERROR", "inference": "INFERENCE_ERROR",
                                   "output": "OUTPUT_ERROR", "processing": "PROCESSING_ERROR"}[stage]
                if stage == "inference":
                    inference_status = "ERROR"
                    row["inference_ms"] = round((time.perf_counter() - start_infer) * 1000, 1)
                row["activity_observation"] = "UNKNOWN"
                row["error"] = f"{type(exc).__name__}: {str(exc)[:100]}"
                row["motion_state"] = "UNKNOWN"
                print("Camera analysis failed." if ephemeral else f"{sampling_status}: {row['error']}")
            if preview and result is not None:
                try:
                    display = result.plot()
                except Exception:
                    print("Preview drawing failed; showing the camera frame.")

            if small is not None:
                prev_gray = small
            destinations = record_camera_sample(
                recorder, args, row, detections, sampling_status=sampling_status,
                inference_status=inference_status, config=config, frames_skipped=skipped, sample_id=sample_id,
            )
            saved_count += 1
            if not ephemeral:
                print(f"{stamp} | {row.get('activity_observation', 'UNKNOWN')}"
                  f" | person={row.get('person_detected', '?')}"
                  f" | phone={row.get('phone_detected', '?')}"
                  f" | motion={row.get('motion_score', '')}"
                  f" | person_motion={row.get('person_motion_score', '')}"
                  f" | state={row.get('motion_state', 'UNKNOWN')}"
                  f" | inference_ms={row.get('inference_ms', '')}")
            if interrupted:
                raise KeyboardInterrupt

            if preview_window is not None and preview_window.show(display if display is not None else frame):
                break
            if args.max_samples and saved_count >= args.max_samples:
                print(f"Stopped after {saved_count} observations."
                      if ephemeral else f"Stopped after {saved_count} observations: {destinations.get('samples', data_dir)}")
                if preview_window is not None and not args.close_preview_on_finish:
                    # Recording is complete; release the stream before keeping
                    # the current display available for a manual screenshot.
                    cap.release()
                    cap = None
                    preview_window.hold_for_screenshot()
                break
    except KeyboardInterrupt:
        print("Stopped by keyboard interrupt.")
    finally:
        if cap is not None:
            cap.release()
        if preview:
            cv2.destroyAllWindows()
        if frames_since_sample:
            # Account for capture frames discarded by the interval when the
            # run stops before its next planned model observation.
            skipped_row = {
                "observed_at_utc": utc_iso(utc_now()), "source": "yahboom_esp32s3_camera",
                "camera_status": "CONNECTED", "error": "stopped_before_next_observation",
            }
            record_camera_sample(recorder, args, skipped_row, None, sampling_status="SKIPPED",
                                 inference_status="NOT_RUN", config=config, frames_skipped=frames_since_sample)
        print(f"Done; observations analysed this run: {saved_count}")


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FocusBuddy local camera data logger",
        epilog="Preview controls: Space freezes/resumes the image; Q/Esc or closing the window exits.",
    )
    parser.add_argument("--camera-url", default=DEFAULT_CAMERA_URL,
                        help="MJPEG URL, e.g. http://192.168.1.190:81/stream")
    parser.add_argument("--interval", type=float, default=1.0,
                        help="Seconds between observations; default 1.0")
    parser.add_argument("--model", default=MODEL_NAME,
                        help=f"Local YOLO model name/path; default {MODEL_NAME}")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="YOLO inference image size; default 640")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Minimum object confidence; default 0.25")
    parser.add_argument("--iou", type=float, default=None,
                        help="Optional IoU override; omitted by default to preserve the installed SDK's postprocessing")
    parser.add_argument("--recording-mode", choices=("development", "minimal", "ephemeral"), default="development",
                        help="development: one CSV with all detections; minimal: same CSV, activity only; ephemeral: memory only")
    parser.add_argument("--data-dir", default=None,
                        help="Optional CSV directory; default data/Camera/cameraActivityDataCollection")
    parser.add_argument("--no-preview", action="store_true", help="Do not show camera window")
    parser.add_argument("--close-preview-on-finish", action="store_true",
                        help="Close preview automatically after --max-samples instead of keeping it for screenshots")
    parser.add_argument("--max-samples", type=int, default=0,
                        help="Stop recording after N frame observations (0 = unlimited); preview stays open for screenshots")
    parser.add_argument("--motion-threshold", type=float, default=0.02,
                        help="Preliminary person-region frame difference threshold (default 0.02); must calibrate")
    parser.add_argument("--retry-seconds", type=float, default=2.0)
    args = parser.parse_args(argv)
    if args.interval <= 0 or args.retry_seconds <= 0 or args.motion_threshold <= 0 or not (0 < args.conf < 1):
        parser.error("--interval, --retry-seconds and --motion-threshold must be >0, and --conf must be 0..1")
    if args.iou is not None and (not math.isfinite(args.iou) or not 0 <= args.iou <= 1):
        parser.error("--iou must be a finite number between 0 and 1")
    return args


if __name__ == "__main__":
    run(get_args())
