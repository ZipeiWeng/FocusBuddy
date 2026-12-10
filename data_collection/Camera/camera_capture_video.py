"""Opt-in local camera-reception video, independent of model throughput.

One bounded queue subscribes to the existing camera reader; it never opens a
camera or calls AI. Fixed-rate MJPG can resample received frames and repeat held
frames. This is not lossless video or a claim to preserve every hardware frame.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import queue
import threading
import time
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_test_media import CameraTestMediaRecorder, _replace_manifest
else:
    from ai_pose_paths import local_path
    from camera_test_media import CameraTestMediaRecorder, _replace_manifest


class CaptureVideoRecorder:
    """Explicitly construct and attach ``submit`` to LatestFrameReader.

    submit() copies pixels into an owned read-only frame and never waits for
    disk or a queue slot. close() stops admission, drains accepted packets on
    the worker, and joins for at most timeout seconds. A timed-out worker stays
    daemonized; status reports that the video is not yet finalized.
    """
    def __init__(self, parent_dir, session_id, fps=10, queue_size=32):
        if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
            raise ValueError("session_id must be a bounded nonempty string")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(fps) or not 0 < fps <= 120:
            raise ValueError("fps must be finite in (0,120]")
        if isinstance(queue_size, bool) or not isinstance(queue_size, int) or not 1 <= queue_size <= 256:
            raise ValueError("queue_size must be in [1,256]")
        self.session_id, self.fps = session_id, float(fps)
        self.run_id = uuid4().hex
        self.directory = local_path(parent_dir)/"capture_video"/(
            "capture_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+self.run_id[:10])
        self._queue = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._stop, self._done = threading.Event(), threading.Event()
        self._admission_closed = False
        self._created = False
        self._events = self._emissions = self._media = None
        self._last_sequence = self._last_received = None
        self._last_encoded_source = None
        self._eligible_frames = self._own_errors = self._media_errors = 0
        self._media_state = {}
        self._stats = {"received_packets":0, "received_frames":0, "queued_packets":0,
            "queue_dropped_packets":0, "queue_dropped_frames":0, "rejected_after_close":0,
            "processed_source_frames":0, "encoded_source_frames":0, "resampled_out_frames":0,
            "unencoded_source_frames":0, "encoded_video_frames":0, "held_repeats":0,
            "camera_failure_packets":0, "gap_events":0, "sequence_gap_packets":0,
            "invalid_packets":0, "duplicate_or_reordered_packets":0, "max_queue_depth":0,
            "close_timeouts":0, "error_count":0, "last_error":None}
        self._thread = None

    def submit(self, packet):
        """Return False on full/closed/invalid admission; never block on media I/O."""
        frame = packet.get("frame") if isinstance(packet, dict) else None
        with self._lock:
            if self._admission_closed:
                self._stats["rejected_after_close"] += 1
                return False
            self._stats["received_packets"] += 1
            self._stats["received_frames"] += frame is not None
        try:
            if not isinstance(packet, dict):
                raise ValueError("invalid packet")
            sequence, source_id = packet.get("sequence"), packet.get("source_frame_id")
            received = packet.get("received_monotonic")
            if (type(sequence) is not int or sequence < 1 or type(source_id) is not int or source_id < 0 or
                    isinstance(received, bool) or not isinstance(received, (int, float)) or
                    not math.isfinite(received) or not isinstance(packet.get("timestamp_utc"), str)):
                raise ValueError("invalid capture identity")
            if frame is not None and (len(getattr(frame,"shape",())) != 3 or frame.shape[2] != 3 or
                    min(frame.shape[:2]) < 1 or str(getattr(frame,"dtype",None)) != "uint8"):
                raise ValueError("invalid capture pixels")
            # Early check avoids unnecessary copies during sustained overload.
            if self._queue.full():
                with self._lock:
                    self._stats["queue_dropped_packets"] += 1
                    self._stats["queue_dropped_frames"] += frame is not None
                return False
            owned = frame.copy() if frame is not None else None
            if owned is not None:
                owned.setflags(write=False)
            item = {"frame":owned, "sequence":sequence, "source_frame_id":source_id,
                "timestamp_utc":packet["timestamp_utc"], "received_monotonic":float(received),
                "camera_status":"CONNECTED" if owned is not None else "DISCONNECTED"}
            with self._lock:
                if self._admission_closed:
                    self._stats["rejected_after_close"] += 1
                    return False
                try:
                    self._queue.put_nowait(item)
                except queue.Full:
                    self._stats["queue_dropped_packets"] += 1
                    self._stats["queue_dropped_frames"] += owned is not None
                    return False
                self._stats["queued_packets"] += 1
                self._stats["max_queue_depth"] = max(self._stats["max_queue_depth"], self._queue.qsize())
                if self._thread is None:
                    self._thread = threading.Thread(target=self._run, name="FocusBuddyCaptureVideo", daemon=True)
                    self._thread.start()
            return True
        except Exception:
            with self._lock:
                self._stats["invalid_packets"] += 1
            return False

    def status(self):
        """Small counters/paths only: no filesystem, codec, join or queue wait."""
        with self._lock:
            state = dict(self._stats)
            media = dict(self._media_state)
            state.update(status=("CLOSED" if self._done.is_set() else "CLOSING" if self._admission_closed
                else "ACTIVE" if self._created else "NOT_STARTED"),
                enabled=True, session_id=self.session_id, capture_run_id=self.run_id,
                directory=str(self.directory) if self._created else None, queued=self._queue.qsize(),
                writer_alive=self._thread is not None and self._thread.is_alive(), video_ready=media.get("video_ready",False),
                video_path=media.get("video_path"), media_manifest_path=media.get("manifest_path"),
                manifest_path=str(self.directory/"capture_manifest.json") if self._created else None)
            return state

    def _ensure(self):
        if self._created:
            return
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory/".gitignore").write_text("*\n", encoding="utf-8")
        self._events = (self.directory/"capture_frames.jsonl").open("x", encoding="utf-8")
        self._media = CameraTestMediaRecorder(self.directory/"media", record_video=True,
            video_source="original", fps=self.fps)
        with self._lock:
            self._created = True

    def _event(self, value):
        self._events.write(json.dumps(value, ensure_ascii=True, allow_nan=False)+"\n")
        self._events.flush()

    def _error(self, code, error):
        self._own_errors += 1
        with self._lock:
            self._stats.update(error_count=self._own_errors+self._media_errors,
                last_error=code+":"+type(error).__name__)

    def _update_media(self, state):
        path = state.get("events_path")
        if self._emissions is None and path and local_path(path).is_file():
            self._emissions = local_path(path).open(encoding="utf-8")
        newly_encoded = 0
        if self._emissions is not None:
            while True:
                line = self._emissions.readline()
                if not line:
                    break
                for emission in json.loads(line).get("video_emissions",[]):
                    index = emission["source_record_index"]
                    if index != self._last_encoded_source:
                        newly_encoded += 1
                        self._last_encoded_source = index
        self._media_errors = state.get("error_count",0)
        with self._lock:
            self._media_state = {k:state.get(k) for k in
                ("video_ready","video_path","manifest_path","video_failed")}
            self._stats["encoded_source_frames"] += newly_encoded
            self._stats.update(encoded_video_frames=state.get("video_frames",0),
                held_repeats=state.get("repeated_video_frames",0),
                error_count=self._own_errors+self._media_errors)
            encoded = self._stats["encoded_source_frames"]
            self._stats["resampled_out_frames"] = max(0,self._eligible_frames-encoded)
            self._stats["unencoded_source_frames"] = max(0,self._stats["processed_source_frames"]-encoded)
            if state.get("last_error"):
                self._stats["last_error"] = "media:"+str(state["last_error"].get("code","media_error"))

    def _manifest(self, *, final=False):
        if not self._created:
            return
        state = self.status()
        if final:
            state.update(status="CLOSED", writer_alive=False)
        value = {"schema_version":"camera_capture_video_v1", **state,
            "encoded_fps":self.fps, "queue_capacity":self._queue.maxsize,
            "source":"same_existing_camera_reader_before_latest_frame_replacement",
            "model_inference_independent":True, "capture_associations":"capture_frames.jsonl",
            "video_is_lossless":False, "all_hardware_frames_preserved":False,
            "resampling_count_provisional":not final,
            "limitations":"Only received decoded frames are eligible. A bounded queue may drop frames; fixed FPS may resample inputs or repeat held frames across gaps. No additional camera connection or AI request."}
        temporary = self.directory/(".capture_manifest_"+uuid4().hex+".tmp")
        with temporary.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=True, indent=2, allow_nan=False)
        _replace_manifest(temporary,self.directory/"capture_manifest.json")

    def _consume(self, packet):
        self._ensure()
        sequence, received = packet["sequence"], packet["received_monotonic"]
        identity = {"capture_id":self.run_id+":"+str(sequence), "session_id":self.session_id,
            "camera_packet_sequence":sequence, "camera_source_frame_id":packet["source_frame_id"],
            "timestamp_utc":packet["timestamp_utc"], "received_monotonic":received,
            "camera_status":packet["camera_status"]}
        if self._last_sequence is not None and sequence <= self._last_sequence:
            with self._lock:self._stats["duplicate_or_reordered_packets"] += 1
            self._event({**identity,"status":"REJECTED_DUPLICATE_OR_REORDERED"})
            return
        sequence_gap = max(0,sequence-self._last_sequence-1) if self._last_sequence is not None else 0
        interval = received-self._last_received if self._last_received is not None else None
        gap = bool(sequence_gap or (interval is not None and interval > max(.5,3/self.fps)))
        with self._lock:
            self._stats["sequence_gap_packets"] += sequence_gap
            self._stats["gap_events"] += gap
        self._last_sequence, self._last_received = sequence, received
        identity.update(previous_packet_interval_seconds=interval, skipped_packet_sequences=sequence_gap,
            gap_observed=gap)
        frame = packet["frame"]
        if frame is None:
            with self._lock:self._stats["camera_failure_packets"] += 1
            self._event({**identity,"status":"CAMERA_READ_UNAVAILABLE","pixels_sha256":None})
            return
        digest = hashlib.sha256(frame.tobytes()).hexdigest()
        with self._lock:
            media_index = self._stats["processed_source_frames"]
            self._stats["processed_source_frames"] += 1
        meta = {"session_id":self.session_id,"sample_id":identity["capture_id"],
            "frame_id":packet["source_frame_id"],"timestamp_utc":packet["timestamp_utc"],
            "camera_status":"CONNECTED","source_frame_sha256":digest,
            "frame_width":frame.shape[1],"frame_height":frame.shape[0]}
        state = self._media.observe(frame,frame,meta,timestamp_seconds=received)
        if not state.get("video_failed"):
            self._eligible_frames += 1
        self._update_media(state)
        self._event({**identity,"status":"VIDEO_FAILED" if state.get("video_failed") else "OBSERVED",
            "pixels_sha256":digest,"frame_width":frame.shape[1],"frame_height":frame.shape[0],
            "media_source_record_index":media_index})

    def _run(self):
        last_manifest = 0.
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    packet = self._queue.get(timeout=.05)
                except queue.Empty:
                    continue
                try:
                    self._consume(packet)
                    if time.monotonic()-last_manifest >= 1.:
                        self._manifest()
                        last_manifest = time.monotonic()
                except Exception as error:
                    self._error("capture_writer_error",error)
                finally:
                    self._queue.task_done()
        finally:
            if self._media is not None:
                try:self._update_media(self._media.close())
                except Exception as error:self._error("capture_close_error",error)
            for stream in (self._events,self._emissions):
                if stream is not None:
                    try:stream.close()
                    except Exception as error:self._error("capture_metadata_close_error",error)
            with self._lock:self._admission_closed = True
            try:self._manifest(final=True)
            except Exception as error:self._error("capture_manifest_error",error)
            self._done.set()

    def close(self, timeout=10):
        if isinstance(timeout,bool) or not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout must be nonnegative and finite")
        with self._lock:
            self._admission_closed = True
        self._stop.set()
        if self._thread is None:
            self._done.set()
        elif threading.current_thread() is not self._thread:
            self._thread.join(timeout)
        if self._thread is not None and self._thread.is_alive():
            with self._lock:self._stats["close_timeouts"] += 1
        return self.status()
