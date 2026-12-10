"""Single-mode scheduling and linked visual observations; no activity labels."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import time
from uuid import uuid4

if __package__:
    from .camera_observation_logging import CameraObservationLogger
    from .motion_features import MotionFeatureExtractor
    from .pose_observation import PoseObserver
    from .pose_input import prepare_pose_input, prepare_safe_pose_input, pose_needs_full_frame_retry, map_pose_to_frame
    from .pose_reliability import PoseReliabilityEvaluator
else:
    from camera_observation_logging import CameraObservationLogger
    from motion_features import MotionFeatureExtractor
    from pose_observation import PoseObserver
    from pose_input import prepare_pose_input, prepare_safe_pose_input, pose_needs_full_frame_retry, map_pose_to_frame
    from pose_reliability import PoseReliabilityEvaluator


class SingleObservationPipeline:
    def __init__(self, args, output_dir, session_id, *, pose_observer=None,
                 motion_extractor=None, logger=None, roi_infer=None, verification=None):
        self.args, self.session_id = args, session_id
        self.screen_roi = None
        if getattr(args, "screen_roi", False):
            if __package__:
                from .screen_roi import ScreenROISelector
            else:
                from screen_roi import ScreenROISelector
            self.screen_roi = ScreenROISelector(min_confidence=getattr(args, "verification_threshold", .90),
                head_cone_half_angle_degrees=getattr(args, "head_context_angle", 35.),
                head_extent_fraction=getattr(args, "head_context_extent", .6))
        self.pose_input_mode = getattr(args, "pose_input", "full_frame")
        self.safe_person_crop = getattr(args, "safe_person_crop", False)
        self.hand_roi_enabled = getattr(args, "hand_roi", False)
        self.hand_roi = None
        if self.hand_roi_enabled:
            if roi_infer is None:
                raise ValueError("Hand ROI requires the existing YOLO inference callback")
            if args.yolo_fps != 0:
                raise ValueError("Hand ROI requires current-frame full-frame YOLO (--yolo-fps 0)")
            if __package__:
                from .hand_roi import HandROIProcessor
            else:
                from hand_roi import HandROIProcessor
            self.hand_roi = HandROIProcessor(roi_infer, getattr(args, "model", "yolo26m.pt"),
                size_multiplier=getattr(args, "hand_roi_size_multiplier", 2.4),
                min_fraction=getattr(args, "hand_roi_min_fraction", .20),
                max_fraction=getattr(args, "hand_roi_max_fraction", .65))
        self.pose = pose_observer if pose_observer is not None else PoseObserver(
            args.pose_model, min_visibility=args.pose_min_visibility,
            min_presence=args.pose_min_presence, enabled=args.pose,
            running_mode="IMAGE" if self.pose_input_mode == "person_crop" else "VIDEO")
        self.reliability = PoseReliabilityEvaluator(
            min_visibility=args.pose_min_visibility, min_presence=args.pose_min_presence,
            max_gap_seconds=args.motion_max_gap)
        self.motion = motion_extractor if motion_extractor is not None else MotionFeatureExtractor(
            max_gap_seconds=args.motion_max_gap, landmark_min_visibility=args.pose_min_visibility,
            landmark_min_presence=args.pose_min_presence)
        logger_type = CameraObservationLogger
        if self.hand_roi_enabled:
            if __package__:
                from .hand_roi_logging import HandROIObservationLogger
            else:
                from hand_roi_logging import HandROIObservationLogger
            logger_type = HandROIObservationLogger
        self.logger = logger if logger is not None else logger_type(
            output_dir, recording_mode=args.recording_mode,
            csv_layout=getattr(args, "camera_csv_layout", "single"))
        self.verification = verification
        if self.verification is None and getattr(args, "ai_verification", "off") != "off":
            if __package__:
                from .verification_runtime import VerificationRuntime
            else:
                from verification_runtime import VerificationRuntime
            self.verification = VerificationRuntime(args, output_dir)
        self._last_yolo = self._last_pose = self._previous_sample = None
        self._first_sample = None
        self._yolo_count = self._pose_count = self._samples = 0
        self._failures = 0

    @staticmethod
    def _due(now, previous, fps):
        return previous is None or fps == 0 or now - previous >= 1.0 / fps - 1e-9

    def yolo_due(self, timestamp_seconds):
        if self._due(timestamp_seconds, self._last_yolo, self.args.yolo_fps):
            self._last_yolo = timestamp_seconds
            return True
        return False

    def _metadata(self, meta, now):
        copied = deepcopy(meta)
        copied.update(session_id=self.session_id, sample_id=uuid4().hex,
                      actual_fps=meta.get("overall_fps", 0),
                      sample_dt_seconds=None if self._previous_sample is None else now - self._previous_sample,
                      capture_config=deepcopy(meta.get("config", {})))
        return copied

    def _pose_placeholder(self, status):
        return {"status": status, "landmarks": None, "model_name": Path(self.args.pose_model).name,
                "inference_ms": None, "timestamp_ms": None, "config": {}, "error": ""}

    def _observe_pose(self, frame, yolo, timestamp_ms):
        prepare = prepare_safe_pose_input if self.safe_person_crop else prepare_pose_input
        pixels, transform = prepare(frame, yolo, mode=self.pose_input_mode,
            padding=getattr(self.args, "pose_crop_padding", .35),
            min_person_confidence=getattr(self.args, "pose_person_confidence", .5))
        pose = map_pose_to_frame(self.pose.observe(pixels, timestamp_ms), transform)
        attempts = [deepcopy(pose)]
        retry_reason = pose_needs_full_frame_retry(pose, transform) if self.safe_person_crop else None
        if retry_reason:
            # Keep the first model output before evaluating a fresh full-frame
            # result; no coordinates from the incomplete crop guide Hand ROI.
            pixels, retry_transform = prepare_pose_input(frame, yolo, mode="full_frame")
            retry_transform.update(requested_mode=self.pose_input_mode,
                                   fallback_reason=retry_reason,
                                   safe_crop_policy="full_frame_retry_on_incomplete_extremities")
            pose = map_pose_to_frame(self.pose.observe(pixels, timestamp_ms), retry_transform)
            attempts.append(deepcopy(pose))
        pose.setdefault("config", {}).update(
            total_inference_ms=round(sum(item.get("inference_ms") or 0 for item in attempts), 3),
            pose_input_attempt_count=len(attempts),
            full_frame_retry_reason=retry_reason or "")
        if len(attempts) > 1:
            pose["config"]["pose_input_attempts"] = attempts
        return pose

    @staticmethod
    def _hand_placeholder(status, reason):
        return {"status": status, "fallback_reason": reason,
                "hand_status": {side: {"status": "UNKNOWN", "reasons": [reason]}
                                for side in ("left", "right")},
                "rois": [], "detection_count": None, "additional_inference_ms": None,
                "total_ms": None, "comparison": {}, "config": {}}

    def process(self, frame, meta, yolo):
        pipeline_started = time.perf_counter()
        now = meta.get("received_monotonic", time.monotonic())
        failures = meta.get("config", {}).get("camera_failures_total", 0)
        if failures > self._failures:
            self.motion.reset("CAMERA_DISCONNECTED")
            self.reliability.reset("CAMERA_DISCONNECTED")
            self._last_pose = self._previous_sample = None
            if self.verification is not None:
                self.verification.reset("CAMERA_DISCONNECTED")
        self._failures = failures
        if self._first_sample is None:
            self._first_sample = now
        if not self.args.pose:
            pose = self._pose_placeholder("DISABLED")
        elif self._due(now, self._last_pose, self.args.pose_fps):
            self._last_pose = now
            try:
                pose_started = time.perf_counter()
                pose = self._observe_pose(frame, yolo, int(round((now - self._first_sample) * 1000)))
                if getattr(self.args, "pose_reliability", True):
                    try:
                        pose = self.reliability.evaluate(pose, timestamp_seconds=now,
                                                        frame_size=(frame.shape[1], frame.shape[0]))
                    except Exception as error:
                        # Quality processing must not erase successful raw model output.
                        self.reliability.reset("RELIABILITY_ERROR")
                        pose.setdefault("config", {})["reliability_error"] = (
                            f"{type(error).__name__}: {str(error)[:200]}")
                        for point in pose.get("landmarks") or ():
                            point.update(reliable=False, reliability_status="UNKNOWN",
                                         reliability_reasons=["reliability_processing_failed"],
                                         analysis_x=None, analysis_y=None)
                people = [item for item in yolo.get("raw_detections") or ()
                          if item.get("class_name", "").casefold() == "person"]
                if len(people) > 1:
                    self.reliability.reset("MULTIPLE_PEOPLE")
                    pose["reliability_status"] = "UNKNOWN"
                    pose.setdefault("config", {})["scene_ambiguity"] = "multiple_people"
                    for point in pose.get("landmarks") or ():
                        point.update(reliable=False, reliability_status="UNKNOWN",
                                     reliability_reasons=["multiple_people_ambiguous"],
                                     analysis_x=None, analysis_y=None)
                    if "reliability" in pose["config"]:
                        pose["config"]["reliability"]["status_counts"] = {"UNKNOWN": len(pose.get("landmarks") or ())}
                pose.setdefault("config", {}).update(
                    source_frame_id=meta["frame_id"], source_session_id=self.session_id,
                    source_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                    reliability_enabled=getattr(self.args, "pose_reliability", True),
                    input_and_quality_ms=round((time.perf_counter() - pose_started) * 1000, 3),
                    smoothing_enabled=False)
            except Exception as error:
                pose = self._pose_placeholder("ERROR")
                pose["error"] = f"{type(error).__name__}: {str(error)[:200]}"
            if pose["status"] in ("OK", "NO_POSE", "ERROR"):
                self._pose_count += 1
        else:
            pose = self._pose_placeholder("SKIPPED")
        self._yolo_count += yolo["inference_status"] in ("OK", "ERROR")
        self._samples += 1
        elapsed = max(0.001, now - self._first_sample)
        yolo_fps = max(0, self._yolo_count - 1) / elapsed
        pose_fps = max(0, self._pose_count - 1) / elapsed
        pose.setdefault("config", {}).update(target_fps=self.args.pose_fps, observed_fps=round(pose_fps, 3))
        if "requested_timestamp_ms" in pose:
            pose["config"].update(requested_timestamp_ms=pose["requested_timestamp_ms"],
                                  timestamp_adjusted=pose.get("timestamp_adjusted", False))
        try:
            motion = self.motion.observe(frame, timestamp_seconds=now, yolo=yolo, pose=pose)
        except Exception as error:
            self.motion.reset("ERROR")
            motion = {"error": f"{type(error).__name__}: {str(error)[:200]}", "camera_motion_status": "ERROR"}
            for key in ("overall_motion", "person_motion", "left_wrist", "right_wrist", "head", "upper_body"):
                motion[key + "_status"] = "ERROR"
        if motion.get("camera_motion_status") == "CAMERA_MOTION_SUSPECTED":
            self.reliability.reset("CAMERA_MOTION_SUSPECTED")
        linked = self._metadata(meta, now)
        linked["capture_config"]["capture_age_at_write_ms"] = round(max(0, time.monotonic() - now) * 1000, 3)
        linked["capture_config"].update(target_yolo_fps=self.args.yolo_fps, target_pose_fps=self.args.pose_fps,
                                         observed_yolo_fps=round(yolo_fps, 3), observed_pose_fps=round(pose_fps, 3))
        hand_roi = None
        if self.hand_roi_enabled:
            linked["camera_motion_status"] = motion.get("camera_motion_status")
            try:
                hand_roi = self.hand_roi.process(frame, pose=pose, full_frame=yolo, meta=linked)
            except Exception as error:
                hand_roi = self._hand_placeholder("FULL_FRAME_FALLBACK", "hand_roi_processing_failed")
                hand_roi["error"] = f"{type(error).__name__}: {str(error)[:150]}"
            linked["capture_config"].update(hand_roi_enabled=True,
                full_frame_baseline_retained=True,
                hand_roi_processing_ms=hand_roi.get("total_ms"))
        linked["inference_ms"] = round((yolo.get("inference_ms") or 0) +
            (pose.get("config", {}).get("total_inference_ms") or pose.get("inference_ms") or 0) +
            ((hand_roi or {}).get("additional_inference_ms") or 0), 3)
        verification = None
        screen_roi = None
        if self.screen_roi is not None:
            try:
                screen_roi = self.screen_roi.observe(frame, linked, yolo, pose)
            except Exception as error:
                screen_roi = {"status": "UNKNOWN", "rois": [], "head_roi": None,
                              "reason": "screen_roi_error_" + type(error).__name__}
            linked["screen_roi"] = screen_roi
            linked["capture_config"]["screen_roi"] = screen_roi
        if self.verification is not None:
            verification = self.verification.process(frame, linked, yolo, pose, motion, hand_roi)
            linked["capture_config"]["independent_verification_enabled"] = True
        linked["capture_config"].update(
            capture_age_at_write_ms=round(max(0, time.monotonic() - now) * 1000, 3),
            pipeline_processing_ms=round((time.perf_counter() - pipeline_started) * 1000, 3))
        if self.hand_roi_enabled:
            self.logger.write_sample(linked, yolo, pose, motion, hand_roi)
        else:
            self.logger.write_sample(linked, yolo, pose, motion)
        self._previous_sample = now
        result = {"sample_id": linked["sample_id"], "pose": pose, "motion": motion,
                  "yolo_fps": yolo_fps, "pose_fps": pose_fps, "hand_roi": hand_roi}
        if verification is not None:
            result["verification"] = verification
        if screen_roi is not None:
            result["screen_roi"] = screen_roi
        return result

    def disconnected(self, meta, yolo):
        self.motion.reset("CAMERA_DISCONNECTED")
        self.reliability.reset("CAMERA_DISCONNECTED")
        self._last_yolo = self._last_pose = self._previous_sample = None
        if self.verification is not None:
            self.verification.reset("CAMERA_DISCONNECTED")
        pose = self._pose_placeholder("NOT_RUN")
        motion = {"error": "camera_disconnected", "camera_motion_status": "NOT_RUN", "config": {}}
        for name in ("overall_motion", "person_motion", "left_wrist", "right_wrist", "head", "upper_body"):
            motion[name + "_status"] = "CAMERA_DISCONNECTED"
        motion.update(overall_motion_score=None, person_motion_score=None,
                      left_wrist_movement=None, right_wrist_movement=None,
                      head_movement=None, upper_body_movement=None,
                      motion_dt_seconds=None, pose_dt_seconds=None)
        linked = self._metadata(meta, meta.get("received_monotonic", time.monotonic()))
        if self.hand_roi_enabled:
            self.logger.write_sample(linked, yolo, pose, motion,
                                    self._hand_placeholder("NOT_RUN", "camera_disconnected"))
        else:
            self.logger.write_sample(linked, yolo, pose, motion)

    def close(self):
        try:
            if self.verification is not None:
                return self.verification.close()
        finally:
            self.pose.close()
