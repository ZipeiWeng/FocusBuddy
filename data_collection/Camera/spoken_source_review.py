"""Bounded RAM handoff from a real local ask to an explicit M box review.

This is not label admission. A spoken class is only an unaccepted hint; the
existing manual review still requires user-drawn boxes and explicit completion.
No image, audio or transcript is written here.
"""
from copy import deepcopy
import hashlib
import json
import threading
import time


FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
BINDING = ("question_id", "record_id", "record_revision", "record_fingerprint", "source_identity")


def presentation_sha256(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(",", ":"),
        allow_nan=False).encode("utf-8")).hexdigest()


class SpokenSourceReviewBuffer:
    """One exact displayed anchor per selected arm, at most 8 MiB / 120 s."""
    def __init__(self, *, enabled=False, arm="B", clock=time.monotonic):
        self.enabled = enabled
        self.arm = arm
        self.clock = clock
        self._anchors = {}
        self._lock = threading.RLock()

    def _purge(self):
        now = self.clock()
        for arm, item in list(self._anchors.items()):
            if now-item["created"] > 120.:
                del self._anchors[arm]

    def anchor_actual_ask(self, arm, question, frame, meta):
        """Call only at the actual recognizer.ask boundary, never on READY/ACK."""
        if not self.enabled or arm != self.arm:
            return False
        try:
            receipt = question["current_target_presentation"]
            identity = receipt["current_identity"]
            context = question["interaction_context"]
            valid = (question.get("evidence_source") == "local_detection" and
                question.get("live_context_verified") is True and
                receipt.get("presentation_kind") == "live_current_target" and
                context.get("trusted") is True and context.get("eligible") is True and
                context.get("current_target_reliable") is True and
                (receipt["target_id"], receipt["target_generation"]) ==
                    (context["target_id"], context["target_generation"]) and
                all(meta.get(key) == identity[key] for key in FIELDS) and
                frame.dtype.name == "uint8" and len(frame.shape) == 3 and frame.shape[2] == 3 and
                0 < frame.nbytes <= 8*1024*1024 and
                hashlib.sha256(frame.tobytes()).hexdigest() == identity["source_frame_sha256"])
            if not valid or any(question.get(key) is None for key in BINDING):
                return False
            copied = frame.copy()
            # Recheck copied bytes: a caller must not mutate the capture buffer
            # between validation and the bounded copy.
            if hashlib.sha256(copied.tobytes()).hexdigest() != identity["source_frame_sha256"]:
                return False
            item = {"created": self.clock(), "frame": copied, "meta": deepcopy(meta),
                "binding": {key: deepcopy(question[key]) for key in BINDING},
                "presentation": deepcopy(receipt), "presentation_sha256": presentation_sha256(receipt),
                "candidate": None}
        except (KeyError, TypeError, ValueError, AttributeError):
            return False
        with self._lock:
            if not self.enabled:
                return False
            self._purge()
            self._anchors[arm] = item
        return True

    def observe_feedback(self, arm, feedback):
        """A returned context-lost candidate can make M review available only."""
        with self._lock:
            self._purge()
            item = self._anchors.get(arm)
            candidate = feedback.get("source_answer_candidate") or {}
            outcome = feedback.get("post_ask_asr_outcome") or {}
            if (not item or feedback.get("status") != "context_unavailable" or feedback.get("applied") is not False or
                    candidate.get("contract") != "post_ask_source_answer_audit_v1" or
                    candidate.get("verification_status") != "UNACCEPTED_AUDIT_ONLY" or
                    outcome.get("actual_local_ask_returned") is not True or
                    any(candidate.get(key) != value for key, value in item["binding"].items()) or
                    candidate.get("current_target_presentation") != item["presentation"] or
                    candidate.get("presentation_sha256") != item["presentation_sha256"] or
                    any(candidate.get(key) is not False for key in ("accepted", "applied", "live_reuse_authorized",
                        "training_eligible", "training_authorization", "training_sample_saved", "is_ground_truth"))):
                return False
            label = candidate.get("object_class_candidate")
            if not isinstance(label, str) or not label.strip() or len(label) > 120:
                return False
            item["candidate"] = deepcopy(candidate)
            return True

    def ready(self, arm):
        with self._lock:
            self._purge()
            item = self._anchors.get(arm)
            if not item or item["candidate"] is None:
                return None
            return {"frame": item["frame"].copy(), "meta": deepcopy(item["meta"]),
                "hint": deepcopy(item["candidate"])}

    def clear(self):
        with self._lock:
            self._anchors.clear()

    def close(self):
        with self._lock:
            self.enabled = False
            self._anchors.clear()
