"""Explicit local test media, separate from model CSVs and ground truth.

By default video contains the annotated comparison preview. An explicit
``video_source='original'`` selects the unannotated sampled camera observations
instead; neither option records every hardware frame or a lossless raw stream.
Encoded video frames repeat held inputs to represent elapsed wall time; those
repetitions are not new camera samples or model inferences. No camera/API opens.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_data_logging import _timestamp
else:
    from ai_pose_paths import local_path
    from camera_data_logging import _timestamp


MAX_CATCHUP_SECONDS = 30.0
MAX_FRAMES_PER_OBSERVE = 600
SCHEMA_VERSION = "camera_test_media_v1"


def _replace_manifest(temporary, destination):
    """Bounded retry for short Windows/OneDrive metadata sharing locks.

    Only the already-written metadata temporary is retried; camera frames,
    codecs and paid requests are never repeated. The previous manifest stays
    intact if replacement ultimately fails.
    """
    delays = (0., .01, .03, .06)
    try:
        for index, delay in enumerate(delays):
            if delay:
                time.sleep(delay)
            try:
                os.replace(temporary, destination)
                return
            except PermissionError:
                if index == len(delays)-1:
                    raise
    finally:
        # This is this invocation's UUID temporary, never a history/media file.
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _load_cv2():
    import cv2
    return cv2


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _check_image(image):
    shape = getattr(image, "shape", ())
    if (len(shape) != 3 or shape[2] != 3 or min(shape[:2]) < 1 or
            str(getattr(image, "dtype", "")) != "uint8"):
        raise ValueError("Test media requires nonempty uint8 BGR images")
    return [int(shape[1]), int(shape[0])]


def _source_metadata(meta):
    for name in ("session_id", "sample_id"):
        if not isinstance(meta.get(name), str) or not meta[name]:
            raise ValueError(name + " is required for media association")
    frame_id = meta.get("frame_id")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("frame_id must be a nonnegative integer")
    _, stamp = _timestamp(meta.get("timestamp_utc"))
    return {"session_id": meta["session_id"], "sample_id": meta["sample_id"],
            "frame_id": frame_id, "timestamp_utc": stamp}


class CameraTestMediaRecorder:
    """Best-effort opt-in local recording; errors are returned, not propagated.

    A unique child directory is created on the first enabled observation.
    ``fps`` is the encoded presentation rate, not inference throughput. Video
    slots at/before an observation time use the previous held comparison until
    the new comparison is available. Duration is quantized to one video period.
    Close without an explicit timestamp stops at the last observation timestamp.
    """

    def __init__(self, directory, *, record_video=False, snapshot_interval=0.0, fps=10.0,
                 video_source="comparison"):
        interval, rate = _finite(snapshot_interval), _finite(fps)
        if interval is None or interval < 0:
            raise ValueError("snapshot_interval must be nonnegative and finite")
        if rate is None or not 0 < rate <= 120:
            raise ValueError("fps must be finite in (0,120]")
        if video_source not in ("comparison", "original"):
            raise ValueError("video_source must be comparison or original")
        self.parent_directory = local_path(directory)
        self.record_video, self.snapshot_interval, self.fps = bool(record_video), interval, rate
        self.video_source = video_source
        self.video_filename = "original.avi" if video_source == "original" else "preview.avi"
        self.enabled = self.record_video or interval > 0
        self.directory = None
        self._writer = None
        self._events = None
        self._temp_directory = self._temp_video = None
        self._video_size = None
        self._video_source_size = None
        self._origin = self._last_time = self._last_snapshot_time = None
        self._held_frame = None
        self._held_source = None
        self._held_written = 0
        self._video_failed = False
        self._closed = False
        self._observed = self._video_frames = self._repeated_frames = 0
        self._snapshot_pairs = []
        self._errors = []
        self._error_count = 0
        self._generated = datetime.now(timezone.utc).isoformat()
        self._video_published = False

    def _error(self, code, error="", *, source_record=None):
        self._error_count += 1
        item = {"code": code, "message": str(error).replace("\n", " ")[:300],
                "source_record_index": source_record}
        if len(self._errors) < 100:
            self._errors.append(item)

    def _ensure_directory(self):
        if self.directory is not None:
            return
        name = datetime.now(timezone.utc).strftime("camera_test_media_%Y%m%dT%H%M%SZ_") + uuid4().hex[:10]
        candidate = self.parent_directory / name
        candidate.mkdir(parents=True, exist_ok=False)
        self.directory = candidate
        (candidate / ".gitignore").write_text("*\n", encoding="utf-8")
        self._events = (candidate / "frames.jsonl").open("x", encoding="utf-8")
        self._manifest()

    def _ensure_writer(self, size):
        if self._writer is not None or self._video_failed:
            return
        # OpenCV Windows backends may reject Win32 extended-length paths. Only
        # the codec writes here; the complete AVI is later published atomically
        # into the unique long-path-capable final experiment directory.
        self._temp_directory = Path(tempfile.mkdtemp(prefix="FocusBuddyMedia_"))
        (self._temp_directory / ".gitignore").write_text("*\n", encoding="utf-8")
        self._temp_video = self._temp_directory / self.video_filename
        cv2 = _load_cv2()
        writer = cv2.VideoWriter(str(self._temp_video), cv2.VideoWriter_fourcc(*"MJPG"), self.fps, tuple(size))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("MJPG VideoWriter could not open the local short-path output")
        self._writer, self._video_size = writer, list(size)

    def _write(self, frame, source_record, *, repeated, ranges):
        result = self._writer.write(frame)
        if result is False:
            raise RuntimeError("VideoWriter refused a video frame")
        index = self._video_frames
        self._video_frames += 1
        self._repeated_frames += repeated
        if (ranges and ranges[-1]["source_record_index"] == source_record and
                ranges[-1]["repeated_preview"] == repeated):
            ranges[-1]["last_video_frame_index"] = index
        else:
            ranges.append({"source_record_index": source_record, "first_video_frame_index": index,
                           "last_video_frame_index": index, "repeated_preview": repeated})

    def _fill_video(self, timestamp, frame, source_record):
        ranges = []
        if not self.record_video or self._video_failed:
            return ranges
        source_size = _check_image(frame)
        if self._video_source_size is not None and source_size != self._video_source_size:
            raise ValueError("Video source dimensions changed during one video; recording halted")
        self._video_source_size = source_size
        width, height = source_size
        # MJPG backends can silently truncate odd dimensions. Pad video only;
        # snapshots and their hashes retain the exact input pixels.
        if width % 2 or height % 2:
            import numpy as np
            padded = np.zeros((height + height % 2, width + width % 2, 3), dtype=frame.dtype)
            padded[:height, :width] = frame
            frame = padded
        self._ensure_writer(_check_image(frame))
        if self._origin is None:
            self._origin = timestamp
        delta = max(0., timestamp - self._origin)
        target_index = math.floor(delta * self.fps + 1e-7)
        pending = target_index + 1 - self._video_frames
        if pending > MAX_FRAMES_PER_OBSERVE:
            raise ValueError("Video catch-up exceeds the per-observation frame limit")
        # Slots strictly before a newly received frame belong to its predecessor.
        while self._video_frames / self.fps < delta - 1e-7:
            if self._held_frame is None:
                break
            self._write(self._held_frame, self._held_source,
                        repeated=self._held_written > 0, ranges=ranges)
            self._held_written += 1
        if abs(self._video_frames / self.fps - delta) <= 1e-7:
            self._write(frame, source_record, repeated=False, ranges=ranges)
            current_writes = 1
        else:
            current_writes = 0
        self._held_frame, self._held_source = frame.copy(), source_record
        self._held_written = current_writes
        return ranges

    def _png(self, name, image):
        success, encoded = _load_cv2().imencode(".png", image)
        if not success:
            raise RuntimeError("PNG encoder did not return a test image")
        data = encoded.tobytes()
        path = self.directory / name
        with path.open("xb") as stream:
            stream.write(data)
        return {"path": name, "png_sha256": hashlib.sha256(data).hexdigest(),
                "pixels_sha256": hashlib.sha256(image.tobytes()).hexdigest(), "size": _check_image(image)}

    def _snapshot(self, original, comparison, identity, record_index):
        stem = f"capture_{record_index:06d}_frame_{identity['frame_id']}"
        record = {**identity, "source_record_index": record_index, "status": "ERROR",
                  "original": None, "comparison": None}
        self._snapshot_pairs.append(record)
        try:
            record["original"] = self._png(stem + "_original.png", original)
            record["comparison"] = self._png(stem + "_comparison.png", comparison)
            record["status"] = "OK"
        except Exception as error:
            record["error"] = type(error).__name__ + ": " + str(error)[:200]
            self._error("snapshot_write_failed", record["error"], source_record=record_index)
        return deepcopy(record)

    def _event(self, record):
        if self._events is not None:
            self._events.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            self._events.flush()

    def _manifest(self):
        if self.directory is None:
            return
        payload = {"schema_version": SCHEMA_VERSION, "created_at_utc": self._generated,
            "not_ground_truth": True, "media_source": "same_frame_local_camera_test",
            "continuous_raw_video_saved": False,
            "video_source": self.video_source,
            "video_content": ("unannotated_sampled_source_frames" if self.video_source == "original"
                              else "annotated_comparison_preview_only"),
            "sampled_original_video_saved": self.video_source == "original" and self._video_published,
            "video_codec": "MJPG", "video_is_lossless": False,
            "record_video_requested": self.record_video, "snapshot_interval_seconds": self.snapshot_interval,
            "encoded_fps": self.fps, "video_size": self._video_size,
            "comparison_source_size": self._video_source_size if self.video_source == "comparison" else None,
            "original_source_size": self._video_source_size if self.video_source == "original" else None,
            "selected_video_source_size": self._video_source_size,
            "video_padding": "black_right_bottom_to_even_dimensions_only; PNGs_unchanged",
            "video_frame_count": self._video_frames, "repeated_video_frame_count": self._repeated_frames,
            "observed_source_frame_count": self._observed,
            "inference_count_note": "Repeated video frames are held inputs, not additional camera samples or model inferences.",
            "sampling_limitations": "Only observations supplied to observe() are recorded, not every hardware camera frame. Missing/failed observations are not recovered; elapsed slots can repeat the last valid input. See source-record mappings and errors in frames.jsonl.",
            "source_associations": "frames.jsonl", "video_path": self.video_filename if self._video_published else None,
            "video_temporary_path": str(self._temp_video) if self._temp_video and not self._video_published else None,
            "video_timestamp_origin_seconds": self._origin, "last_observation_timestamp_seconds": self._last_time,
            "video_wall_time_span_seconds": None if self._origin is None or self._last_time is None else self._last_time-self._origin,
            "encoded_duration_seconds": self._video_frames/self.fps,
            "duration_quantization_note": "Video duration differs by at most one encoding period after normal close.",
            "max_catchup_seconds": MAX_CATCHUP_SECONDS, "max_fill_frames_per_observe": MAX_FRAMES_PER_OBSERVE,
            "video_failed": self._video_failed, "closed": self._closed,
            "snapshots": self._snapshot_pairs, "error_count": self._error_count, "errors": self._errors}
        temporary = self.directory / (".manifest_" + uuid4().hex + ".tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        _replace_manifest(temporary, self.directory / "manifest.json")

    def _state(self):
        status = ("DISABLED" if not self.enabled else "ERROR" if self._error_count else
                  "COMPLETED" if self._closed else "ACTIVE" if self.directory else "NOT_STARTED")
        return {"status": status, "enabled": self.enabled, "record_video": self.record_video,
            "video_source": self.video_source,
            "directory": str(self.directory) if self.directory else None,
            "video_path": str(self.directory / self.video_filename) if self.directory and self.record_video else None,
            "video_ready": self._video_published, "video_failed": self._video_failed,
            "manifest_path": str(self.directory / "manifest.json") if self.directory else None,
            "events_path": str(self.directory / "frames.jsonl") if self.directory else None,
            "video_frames": self._video_frames, "repeated_video_frames": self._repeated_frames,
            "video_frame_count": self._video_frames,
            "source_frames": self._observed,
            "snapshot_pairs": sum(item["status"] == "OK" for item in self._snapshot_pairs),
            "snapshot_count": sum(item["status"] == "OK" for item in self._snapshot_pairs),
            "snapshot_attempts": len(self._snapshot_pairs), "error_count": self._error_count,
            "errors": deepcopy(self._errors), "last_error": deepcopy(self._errors[-1]) if self._errors else None}

    def observe(self, original, comparison, meta, *, timestamp_seconds=None):
        if not self.enabled:
            return self._state()
        if self._closed:
            return self._state()
        index = self._observed
        self._observed += 1
        try:
            self._ensure_directory()
            identity = _source_metadata(meta)
            original_size, comparison_size = _check_image(original), _check_image(comparison)
            for name, value in (("frame_width", original_size[0]), ("frame_height", original_size[1])):
                if meta.get(name) not in (None, value):
                    raise ValueError("Original dimensions do not match " + name)
            timestamp = _finite(time.monotonic() if timestamp_seconds is None else timestamp_seconds)
            if timestamp is None:
                raise ValueError("Media timestamp must be finite")
            if self._last_time is not None and timestamp < self._last_time:
                self._video_failed = self.record_video
                raise ValueError("Media clock moved backwards; no out-of-order frame was written")
            if self._last_time is not None and timestamp-self._last_time > MAX_CATCHUP_SECONDS:
                self._video_failed = self.record_video
                raise ValueError("Media clock gap exceeds catch-up limit; no large silent fill was performed")
            source_hash = hashlib.sha256(original.tobytes()).hexdigest()
            if meta.get("source_frame_sha256") not in (None, source_hash):
                raise ValueError("Original frame SHA does not match its claimed source")
            record = {"record_index": index, **identity, "timestamp_seconds": timestamp,
                "original_size": original_size, "comparison_size": comparison_size,
                "original_pixels_sha256": source_hash,
                "comparison_pixels_sha256": hashlib.sha256(comparison.tobytes()).hexdigest(),
                "video_source": self.video_source,
                "video_input_pixels_sha256": (source_hash if self.video_source == "original"
                                              else hashlib.sha256(comparison.tobytes()).hexdigest()),
                "camera_status": meta.get("camera_status"),
                "video_emissions": [], "snapshot": None}
            if self.record_video and not self._video_failed:
                try:
                    selected = original if self.video_source == "original" else comparison
                    record["video_emissions"] = self._fill_video(timestamp, selected, index)
                except Exception as error:
                    self._video_failed = True
                    self._error("video_write_failed", type(error).__name__ + ": " + str(error), source_record=index)
                    record["video_error"] = str(error)[:200]
            if self.snapshot_interval > 0 and (self._last_snapshot_time is None or
                    timestamp-self._last_snapshot_time >= self.snapshot_interval-1e-7):
                record["snapshot"] = self._snapshot(original, comparison, identity, index)
                self._last_snapshot_time = timestamp
            self._last_time = timestamp
            self._event(record)
        except Exception as error:
            self._error("media_observation_failed", type(error).__name__ + ": " + str(error), source_record=index)
            try:
                self._event({"record_index": index, "status": "ERROR", "error": self._errors[-1]})
            except Exception as nested:
                self._error("media_event_write_failed", type(nested).__name__)
        try:
            self._manifest()
        except Exception as error:
            self._error("manifest_write_failed", type(error).__name__ + ": " + str(error), source_record=index)
        return self._state()

    def _publish_video(self):
        if self._video_frames == 0:
            return
        if self._temp_video is None or not self._temp_video.is_file() or self._temp_video.stat().st_size == 0:
            raise RuntimeError("VideoWriter did not produce a nonempty AVI")
        final = self.directory / self.video_filename
        part = self.directory / ("." + self.video_filename.removesuffix(".avi") + "_" + uuid4().hex + ".avi.part")
        with self._temp_video.open("rb") as source, part.open("xb") as destination:
            shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        # Both names are inside the same new directory: no cross-device move,
        # no replacement of pre-existing video. Windows rename refuses targets
        # that exist; POSIX uses an atomic, exclusive hard-link publication.
        if os.name == "nt":
            os.rename(part, final)
        else:
            os.link(part, final)
            part.unlink()
        self._video_published = True
        # Delete only the two exact files created in this private temp folder.
        # No recursive filesystem deletion or computed directory traversal.
        self._temp_video.unlink()
        (self._temp_directory / ".gitignore").unlink()
        self._temp_directory.rmdir()

    def close(self, *, timestamp_seconds=None):
        if self._closed or not self.enabled:
            return self._state()
        try:
            timestamp = self._last_time if timestamp_seconds is None else _finite(timestamp_seconds)
            if timestamp_seconds is not None and timestamp is None:
                raise ValueError("Closing media timestamp must be finite")
            if timestamp is not None and self._last_time is not None:
                if timestamp < self._last_time or timestamp-self._last_time > MAX_CATCHUP_SECONDS:
                    self._video_failed = self.record_video
                    raise ValueError("Closing timestamp is backwards or exceeds catch-up limit")
                if self._writer is not None and not self._video_failed:
                    delta = timestamp-self._origin
                    pending = math.floor(delta*self.fps+1e-7)+1-self._video_frames
                    if pending > MAX_FRAMES_PER_OBSERVE:
                        self._video_failed = True
                        raise ValueError("Close catch-up exceeds frame limit")
                    emissions=[]
                    while self._video_frames/self.fps <= delta+1e-7:
                        self._write(self._held_frame,self._held_source,
                                    repeated=self._held_written>0,ranges=emissions)
                        self._held_written+=1
                    if emissions:
                        self._event({"kind":"video_close_fill", "timestamp_seconds":timestamp,
                                     "video_emissions":emissions,"not_additional_inferences":True})
                self._last_time=timestamp
        except Exception as error:
            self._error("media_close_timing_failed",type(error).__name__+": "+str(error))
        finally:
            if self._writer is not None:
                try: self._writer.release()
                except Exception as error: self._error("video_release_failed",type(error).__name__)
                self._writer=None
            try: self._publish_video()
            except Exception as error: self._error("video_publish_failed",type(error).__name__+": "+str(error))
            self._closed=True
            try: self._manifest()
            except Exception as error: self._error("manifest_write_failed",type(error).__name__)
            if self._events is not None:
                try: self._events.close()
                except Exception as error: self._error("media_event_close_failed",type(error).__name__)
                self._events=None
            self._held_frame=None
        return self._state()
