"""Bridge class dialogue to explicit whole-image training review.

Source pixels are bounded RAM until separate training-image consent AND human
confirmation of the displayed frozen labels, boxes and completeness. With that
separate consent, presentation writes immutable metadata (not pixels) before
opening audio, so an oral-parser failure can be audited against the exact card.
A normal
"yes, a phone" response only updates the existing recognition memory. Nothing
here trains, opens a camera, calls visual AI or replaces a model.
"""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import threading
import time
import unicodedata
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_object_taxonomy import TAXONOMY_VERSION, canonical_class
from .verification_scene_review import _box, _iou


FIELDS = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
WINDOW = "FocusBuddy - Training source review (not live)"
WHOLE_IMAGE_CONFIRMATIONS = frozenset({"是", "是的", "对", "对的", "都对", "都正确", "没有遗漏", "标记都对", "框和名称都对",
    "全部正确", "正确", "没错", "yes", "correct", "allcorrect", "yesallcorrect", "everythingiscorrect"})
META_QUESTION_AMBIGUOUS_YES = frozenset({"是", "是的", "对", "对的", "正确", "没错", "yes", "correct"})


def _stamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
        sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _identity(meta):
    result = {field: meta.get(field) for field in FIELDS}
    if (not all(result.get(field) is not None for field in FIELDS) or
            not isinstance(result["session_id"], str) or not result["session_id"] or
            not isinstance(result["sample_id"], str) or not result["sample_id"] or
            not isinstance(result["source_frame_sha256"], str) or
            re.fullmatch("[0-9a-f]{64}", result["source_frame_sha256"]) is None):
        raise ValueError("Exact original frame/session/sample/hash identity is required")
    parsed = datetime.fromisoformat(str(result["timestamp_utc"]).replace("Z", "+00:00"))
    if parsed.tzinfo is None: raise ValueError("Source time must include its timezone")
    return result


def _key(meta):
    # Timestamps may have equivalent ISO spellings; source identity is pixels
    # plus frame/session/sample, never merely a nearby screen position.
    return tuple(meta.get(field) for field in FIELDS if field != "timestamp_utc")


def _valid_voice_transcript(response, *, allow_cloud=False):
    if not isinstance(response, dict): return False
    status, confidence = response.get("status"), response.get("confidence")
    cloud_marked = (status == "transcribed" or response.get("source") == "openai_transcription" or
                    response.get("provider_contract") is not None)
    if cloud_marked:
        languages = response.get("languages")
        valid = (allow_cloud and status == "transcribed" and
            response.get("source") == "openai_transcription" and
            response.get("provider_contract") == "bounded_openai_audio_v1" and
            confidence is None and response.get("speech_detected") is True and
            isinstance(languages, list) and 1 <= len(languages) <= 2 and
            all(isinstance(item, dict) and item.get("code") in ("zh", "en") for item in languages))
    else:
        valid = (status == "recognized" and type(confidence) in (int, float) and
            math.isfinite(confidence) and .75 <= confidence <= 1)
    return bool(valid and response.get("speech_detected") is not False and
        response.get("capture_status") not in ("no_speech", "too_short", "clipped", "capture_error"))


def _answer_text(response):
    """Parse a copy of oral replies; retain the untouched ASR text in audit.

    Remove at most two leading interjections. Chinese 呃/嗯/啊 are single
    interjection units even when ASR omits their separator. English uh/um
    require a word/punctuation boundary, so an ordinary word is never trimmed.
    Only 1--3 repetitions of the SAME strict confirmation collapse; mixed
    labels, hedges, corrections, contrasts and longer repetitions do not.
    """
    text = unicodedata.normalize("NFKC", str(response.get("text") or "")).strip()
    separators = " \t\r\n。.!！?？,，:：;；"
    filler = re.compile(r"^(?:[呃嗯啊]|(?:uh|um)(?=$|[\s。.!！?？,，:：;；]))", re.IGNORECASE)
    for _ in range(2):
        match = filler.match(text)
        if match is None: break
        text = text[match.end():].lstrip(separators)
    compact = re.sub(r"[\s。.!！?？,，]", "", text).casefold()
    for positive in WHOLE_IMAGE_CONFIRMATIONS:
        if any(compact == positive * repetitions for repetitions in range(1, 4)):
            return positive
    return compact


def _explicit_yes(response, *, allow_cloud=False):
    if not _valid_voice_transcript(response, allow_cloud=allow_cloud): return False
    text = _answer_text(response)
    # This question is about the ENTIRE displayed image. Object names or
    # hedged/corrective answers are deliberately insufficient.
    return text in WHOLE_IMAGE_CONFIRMATIONS


def _training_response_kind(response, *, allow_cloud=False):
    """No-speech and unclear speech are distinct; declines never cause retries."""
    if not isinstance(response, dict): return "unclear"
    text = _answer_text(response)
    # Match exact positive phrases before looking for negative substrings:
    # e.g. "没有遗漏" contains "有遗漏", but explicitly means nothing missing.
    if _explicit_yes(response, allow_cloud=allow_cloud): return "whole_image_yes"
    # A negative, correction, hedge or opt-out stays unconfirmed even when the
    # recognizer was uncertain. Never pester the user until an answer becomes yes.
    if (text in {"否", "不是", "不对", "错误", "取消", "跳过", "不知道", "不确定", "看不清", "no", "incorrect",
            "cancel", "skip", "idon'tknow", "idontknow", "notsure", "uncertain"} or
            re.search(r"不对|不是|没圈全|有遗漏|有漏|漏了|不确定|不知道|看不清|可能|也许|好像", text) or
            re.search(r"\b(?:no|not|incorrect|wrong|cancel|skip|uncertain|unsure|maybe|perhaps|probably|missing)\b",
                str(response.get("text") or ""), re.IGNORECASE)):
        return "declined"
    diagnostics = response.get("diagnostics")
    diagnostics = diagnostics if isinstance(diagnostics, dict) else {}
    if (response.get("capture_status") == "no_speech" or response.get("status") == "no_speech" or
            response.get("status") == "timeout" and diagnostics.get("stage") == "recognize"):
        return "no_speech"
    if (response.get("status") in ("unavailable", "error", "cancelled", "timeout", "budget_exceeded", "rate_limited") or
            response.get("capture_status") == "capture_error"):
        return "unavailable"
    return "unclear"


def _voice_metadata(response):
    """Bounded diagnostic metadata only, never raw audio or provider secrets."""
    fields = {"status", "text", "confidence", "source", "provider_contract", "speech_detected", "languages",
        "reason", "error_code", "usage", "estimated_cost_usd", "capture_status", "capture_quality",
        "network_request_attempted", "diagnostics", "model", "request_id", "response_type"}
    forbidden = {"wav_bytes", "audio_base64", "pcm", "pcm_bytes", "audio", "audio_data", "raw_audio",
        "api_key", "access_key", "secret", "authorization", "headers", "credentials"}
    def allowed_key(key):
        normalized = re.sub(r"[^a-z0-9]", "", key.casefold())
        return (key.casefold() not in forbidden and not any(fragment in normalized for fragment in
            ("apikey", "accesskey", "secret", "authorization", "credential", "password", "audiobase64", "wavbytes", "pcm", "rawaudio")))
    def safe(value, depth=0):
        if value is None or type(value) is bool: return value
        if type(value) in (int, float): return value if math.isfinite(value) else None
        if isinstance(value, str): return value[:512]
        if depth >= 4: return None
        if isinstance(value, list): return [safe(item, depth+1) for item in value[:32]]
        if isinstance(value, dict):
            return {key: safe(item, depth+1) for key, item in list(value.items())[:64]
                if isinstance(key, str) and len(key) <= 80 and allowed_key(key)}
        return None
    result = {key: safe(value) for key, value in response.items() if key in fields}
    if "text" in result: result["text"] = str(result["text"] or "")[:160]
    return result


def conduct_training_review_dialogue(question, worker, *, context_current, stop_event=None,
        allow_cloud=False, retry_wait_seconds=6., clock=None, wait_for=None, prepare_audio=None):
    """One frozen-image answer and at most one neutral reminder, no I/O of its own.

    The recognizer already applies its answer-start wait before reporting
    silence; do not add a second wait there. Unclear speech gets a bounded
    pause before a repeat request. ask() retains the same recognizer, voice,
    audio-consent and ASR budget. Its prepared capture starts immediately after
    each spoken question. Only the caller may apply an answer to the saved card.

    A bare yes to 'Did you say something?' is NOT a whole-image confirmation.
    That turn requires an explicit 'all correct' / '标记都对' equivalent.
    Clock/preparation/wait injection is for device-free synthetic tests.
    """
    if type(retry_wait_seconds) not in (int, float) or not math.isfinite(retry_wait_seconds) or not 2 <= retry_wait_seconds <= 10:
        raise ValueError("Unclear-speech reminder wait must be bounded to two to ten seconds")
    timeout = getattr(worker, "timeout", None)
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 45:
        raise ValueError("A bounded existing voice-worker timeout is required")
    if not callable(context_current): raise ValueError("The exact presented source validator is required")
    if prepare_audio is None:
        from .recognition_voice_feedback import prepare_question_audio
        prepare_audio = prepare_question_audio
    clock = time.monotonic if clock is None else clock
    wait_for = (stop_event.wait if stop_event is not None else time.sleep) if wait_for is None else wait_for
    deadline = clock() + 120.
    attempts = []; response = None; initial = question["question_text"]
    language = question.get("language", "en-US")
    text, purpose = initial, "whole_image_review"

    def current():
        if stop_event is not None and stop_event.is_set(): return False
        try: return context_current() is True
        except Exception: return False

    def result(status, *, applicable=False, reason=None):
        return {"schema_version": "training_review_dialogue_v1", "status": status,
            "reason": reason or status, "answer_applicable": applicable,
            "response": deepcopy(response), "attempts": deepcopy(attempts),
            "retry_count": max(0, len(attempts)-1), "training_started": False}

    for turn in range(2):
        if not current(): return result("context_unavailable")
        remaining = deadline - clock()
        if remaining <= 0: return result("deadline_exceeded")
        attempt = {"turn_index": turn, "purpose": purpose, "question_text": text}
        attempts.append(attempt)
        try:
            prepared = prepare_audio(worker.recognizer, text, timeout_seconds=min(60., remaining),
                stop_event=stop_event, context_current=current)
        except Exception as error:
            prepared = {"status": "unavailable", "reason": "voice_preparation_failed", "error_code": type(error).__name__}
        prepared_metadata = _voice_metadata(prepared) if isinstance(prepared, dict) else {"status": "unavailable"}
        attempt["preparation"] = {key: prepared_metadata[key] for key in ("status", "reason", "error_code")
            if key in prepared_metadata}
        if not current(): return result("context_unavailable")
        if not isinstance(prepared, dict) or prepared.get("status") != "ready":
            return result("voice_unavailable", reason="voice_preparation_unavailable")
        remaining = deadline - clock()
        if remaining <= 0: return result("deadline_exceeded")
        # Check after preparation and immediately before opening a capture.
        if not current(): return result("context_unavailable")
        try:
            response = worker.recognizer.ask(text, timeout_seconds=min(float(timeout), remaining))
        except Exception as error:
            response = {"status": "unavailable", "reason": "voice_ask_failed", "error_code": type(error).__name__}
        if not isinstance(response, dict):
            response = {"status": "invalid_transcript", "reason": "voice_response_must_be_an_object",
                "response_type": type(response).__name__}
        response = _voice_metadata(response)
        attempt["response"] = deepcopy(response)
        if not current(): return result("context_unavailable")
        if clock() > deadline: return result("deadline_exceeded")
        kind = _training_response_kind(response, allow_cloud=allow_cloud)
        attempt["response_kind"] = kind
        if kind == "whole_image_yes":
            if turn and _answer_text(response) in META_QUESTION_AMBIGUOUS_YES:
                return result("not_confirmed", reason="bare_yes_to_meta_question_is_not_image_confirmation")
            return result("answered", applicable=True)
        if kind == "declined": return result("not_confirmed", reason="user_declined_corrected_or_uncertain")
        if kind == "unavailable": return result("voice_unavailable", reason="voice_capture_or_service_unavailable")
        if turn: return result("not_confirmed", reason="retry_exhausted_" + kind)
        if kind == "no_speech":
            # no_speech is returned AFTER the capture's existing start wait.
            text = "你说话了吗？" if language.startswith("zh") else "Did you say something?"
            purpose = "silence_reminder"
        else:
            text = "可以再说一遍吗？" if language.startswith("zh") else "Sorry, could you repeat that?"
            purpose = "unclear_retry"
            pause_end = min(deadline, clock() + retry_wait_seconds)
            while clock() < pause_end:
                if not current(): return result("context_unavailable")
                wait_for(min(.05, pause_end-clock()))
            attempt["retry_wait_seconds"] = retry_wait_seconds
        # Recheck before even preparing the follow-up. Never reuse a stale card.
        if not current(): return result("context_unavailable")
    return result("not_confirmed", reason="retry_exhausted")


class LearningFeedbackBroker:
    def __init__(self, root, runtime=None, round_context=None, args=None,
                 allow_training_images=False, max_buffer_mib=64):
        if type(max_buffer_mib) is not int or not 1 <= max_buffer_mib <= 512:
            raise ValueError("A bounded source image buffer is required")
        self.root, self.runtime = local_path(root), runtime
        self.context, self.args = deepcopy(round_context or {}), args
        self.allow_training_images = allow_training_images is True
        self.max_bytes = max_buffer_mib * 1024 * 1024
        self._lock = threading.RLock(); self._frames = OrderedDict()
        self._seen_proposals = OrderedDict()
        self._events = deque(maxlen=256); self._questions = {}; self._ready = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="LearningFeedback")
        self._futures = set(); self._closed = False; self._offered = False
        self._round_review_attempted = False
        self._active = None; self._opened = False; self._stop = threading.Event()
        self._voice_token = None; self._cv2 = None
        self.natural_learning=not getattr(self.args,"legacy_whole_image_review",False)
        self.live_learning=None
        if self.natural_learning and self.allow_training_images:
            from .camera_live_learning import LiveLearningCollector
            self.live_learning=LiveLearningCollector(self.root/"object_admissions",
                user_id=getattr(self.args,"verification_user","local"),allow_training_images=True,
                logging_mode=getattr(self.args,"recording_mode","development"),
                automatic_confidence=getattr(self.args,"ai_auto_training_confidence",.9))

    def _event(self, kind, **details):
        with self._lock:
            self._events.append({"event_type": kind, "timestamp_utc": _stamp(),
                "round_id": self.context.get("round_id"), "training_started": False, **details})

    def stage_frame(self, frame, meta, proposed_annotations):
        import numpy as np
        identity = _identity(meta)
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim != 3 or frame.shape[2] != 3 or
                hashlib.sha256(frame.tobytes()).hexdigest() != identity["source_frame_sha256"]):
            raise ValueError("Training source must be the exact unannotated BGR frame")
        if frame.nbytes > self.max_bytes: return None
        height, width = frame.shape[:2]; annotations = []
        if not isinstance(proposed_annotations, list) or len(proposed_annotations) > 256:
            raise ValueError("Bounded proposed annotation list required")
        for index, proposal in enumerate(proposed_annotations):
            if not isinstance(proposal, dict): raise ValueError("Annotation proposals must be objects")
            raw_name = proposal.get("class_name") or proposal.get("object_class") or proposal.get("candidate_class")
            name = canonical_class(raw_name) if isinstance(raw_name, str) else None
            if name in ("uncertain", "no_object", "other"): name = None
            raw_box = proposal.get("bbox_xyxy", proposal.get("bbox", proposal.get("source_bbox_xyxy")))
            box = _box(raw_box, (width, height))
            visibility = proposal.get("visibility", "visible")
            item = {"object_id": "proposal_" + str(index), "class_name": name,
                "bbox_xyxy": box, "visibility": visibility if name and box else "uncertain",
                "bbox_reviewed": False, "reviewer": "pending_human_training_review",
                "updated_at_utc": _stamp(), "unlocalized_pending": box is None}
            # Only exact identical proposals are duplicates. Never delete
            # overlapping conflicting labels to manufacture complete labels.
            if any(all(old.get(key) == item.get(key) for key in
                ("class_name", "bbox_xyxy", "visibility")) for old in annotations): continue
            annotations.append(item)
        key = _key(identity)
        with self._lock:
            if self._closed: return None
            if key in self._frames: return self._frames[key]["stage_id"]
            record = {"stage_id": uuid4().hex, "source_identity": identity,
                "image": frame.copy(), "annotations": annotations,
                "frame_width": width, "frame_height": height, "revision": 1}
            self._frames[key] = record
            while (len(self._frames) > 64 or
                    sum(item["image"].nbytes for item in self._frames.values()) > self.max_bytes):
                pinned = (self._active or {}).get("stage_id")
                evict = next((old_key for old_key, item in self._frames.items()
                    if item["stage_id"] != pinned), None)
                if evict is None: break
                del self._frames[evict]
            return record["stage_id"]

    def _stage(self, identifier):
        return next((item for item in self._frames.values() if item["stage_id"] == identifier), None)

    def create_training_question(self, stage_id, language="en-US"):
        with self._lock:
            if self._closed or not self.allow_training_images: return None
            record = self._stage(stage_id)
            if record is None: return None
            annotations = record["annotations"]
            blocker = self._review_blocker(annotations)
            if blocker:
                self._event("training_review_pending", reason=blocker)
                return None
            question = {"question_id": uuid4().hex, "stage_id": stage_id,
                "source_identity": deepcopy(record["source_identity"]),
                "annotation_digest": _digest(annotations), "revision": record["revision"],
                "question_text": ("名称和框都对，也没遗漏吗？" if language.startswith("zh") else
                    "Are all labels and boxes correct, with nothing missing?"),
                "language": language, "status": "awaiting_presentation", "scope": "whole_training_image"}
            self._questions[question["question_id"]] = question
            return deepcopy(question)

    @staticmethod
    def _review_blocker(annotations):
        """Match the existing box audit; never remove labels to pass its gate."""
        if not annotations or any(obj["class_name"] is None or obj["bbox_xyxy"] is None or
                obj["visibility"] != "visible" for obj in annotations):
            return "unresolved_or_unlocalized_proposals"
        for index, first in enumerate(annotations):
            for second in annotations[index+1:]:
                if first["class_name"] != second["class_name"]: continue
                a, b = first["bbox_xyxy"], second["bbox_xyxy"]
                intersection = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
                smaller = min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1]))
                if _iou(a, b) >= .5 or intersection / smaller >= .85:
                    return "overlapping_proposals_need_box_review"
        return None

    def offer_round_review(self):
        """Explicit experiment boundary hook, separate from live object dialogue.

        Call once after capture ends. A lost live track does not invalidate the
        retained, hash-checked source. Eligibility is annotation integrity, not
        agreement, confidence or an apparent model improvement. This schedules
        a question only: present() must display it and the user must separately
        confirm every label, box and completeness before any image is saved.
        """
        with self._lock:
            outcome = {"offered": False, "status": "pending", "training_started": False,
                "round_id": self.context.get("round_id"), "scope": "whole_training_image",
                "historical_source": True, "selection_policy": "oldest_retained_qualifying_source_no_outcome_selection",
                "candidates_considered": 0}
            if self.natural_learning:
                return {**outcome,"status":"disabled","reason":"natural_live_dialogue_no_historical_image_question"}
            if self._closed: return {**outcome, "status": "disabled", "reason": "broker_closed"}
            if self.context.get("round_id") is None:
                return {**outcome, "status": "disabled", "reason": "experiment_round_required"}
            if not self.allow_training_images:
                return {**outcome, "status": "disabled", "reason": "training_image_consent_missing"}
            worker = getattr(getattr(self.runtime, "voice_feedback", None), "worker", None)
            if getattr(self.args, "local_voice_feedback", False) is not True or worker is None:
                return {**outcome, "status": "disabled", "reason": "explicit_voice_configuration_required"}
            if getattr(self.args, "no_preview", False) is True:
                return {**outcome, "status": "disabled", "reason": "source_preview_required"}
            if self._round_review_attempted or self._offered:
                return {**outcome, "status": "already_offered", "reason": "one_training_review_offer_per_round"}
            self._round_review_attempted = True
            pending = []
            language = getattr(self.args, "voice_language", "en-US")
            for record in self._frames.values():
                outcome["candidates_considered"] += 1
                blocker = self._review_blocker(record["annotations"])
                if blocker:
                    pending.append({"source_identity": deepcopy(record["source_identity"]), "reason": blocker})
                    continue
                question = self.create_training_question(record["stage_id"], language)
                if question is None: continue
                question.update(review_origin="scheduled_experiment_round_boundary", historical_source=True,
                    question_text=("名称和框都对，也没遗漏吗？"
                        if language.startswith("zh") else
                        "Are all labels and boxes correct, with nothing missing?"))
                self._questions[question["question_id"]] = deepcopy(question)
                self._active = question; self._offered = True
                result = {**outcome, "offered": True, "status": "offered", "reason": "explicit_whole_image_review_required",
                    "question_id": question["question_id"], "source_identity": deepcopy(question["source_identity"]),
                    "annotation_digest": question["annotation_digest"], "pending_sources": pending}
                self._event("round_training_review_offered", **result)
                return result
            result = {**outcome, "reason": "no_eligible_retained_source" if pending else "no_retained_source",
                "pending_sources": pending}
            self._event("round_training_review_pending", **result)
            return result

    def acknowledge_training_presentation(self, question_id, source_identity, annotation_digest):
        with self._lock:
            question = self._questions.get(question_id)
            if (not question or self._closed or not self.allow_training_images or
                    question["status"] != "awaiting_presentation"): return False
            record = self._stage(question["stage_id"])
            if (record is None or source_identity != question["source_identity"] or
                annotation_digest != question["annotation_digest"] or
                _digest(record["annotations"]) != annotation_digest or record["revision"] != question["revision"]):
                return False
            stamp = _stamp()
            try:
                receipt = self._save_presentation_receipt(record, question, stamp)
            except (OSError, TypeError, ValueError) as error:
                question["status"] = "presentation_unavailable"
                self._event("training_review_presentation_persistence_failed", question_id=question_id,
                    error_code=type(error).__name__, presentation_acknowledged=False)
                return False
            question.update(status="presented", presented_at_utc=stamp, **receipt)
            self._event("training_review_source_presented", question_id=question_id,
                source_identity=deepcopy(record["source_identity"]), annotation_digest=annotation_digest,
                presentation_acknowledged=True, pixel_data_saved=False, **receipt)
            return True

    def _save_presentation_receipt(self, record, question, stamp):
        """Append-only proof of the displayed proposal, never a human label."""
        value = {"schema_version": "training_review_presentation_v1", "question_id": question["question_id"],
            "stage_id": record["stage_id"], "round_id": self.context.get("round_id"),
            "source_identity": deepcopy(record["source_identity"]), "annotations": deepcopy(record["annotations"]),
            "annotation_digest": question["annotation_digest"], "revision": record["revision"],
            "frame_width": record["frame_width"], "frame_height": record["frame_height"],
            "question_text": question["question_text"], "language": question.get("language"),
            "scope": question["scope"], "historical_source": question.get("historical_source", False),
            "review_origin": question.get("review_origin", "class_feedback_whole_image_review"),
            "presented_at_utc": stamp, "presentation_acknowledged": True,
            "training_image_consent": True, "pixel_data_saved": False, "human_answer_received": False,
            "is_ground_truth": False, "training_export_eligible": False, "training_started": False}
        encoded = (json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
        directory = self.root / "presentation_receipts"
        directory.mkdir(parents=True, exist_ok=True)
        try:
            with (directory / ".gitignore").open("x", encoding="utf-8") as stream: stream.write("*\n")
        except FileExistsError: pass
        path = directory / (question["question_id"] + ".json")
        with path.open("xb") as stream: stream.write(encoded)
        return {"presentation_receipt_path": str(path), "presentation_receipt_sha256": hashlib.sha256(encoded).hexdigest()}

    def submit_training_response(self, question_id, response):
        with self._lock:
            question = self._questions.get(question_id)
            outcome = {"question_id": question_id, "training_started": False, "applied": False}
            if not question or question["status"] != "presented" or self._closed:
                return {**outcome, "status": "not_presented_or_expired"}
            record = self._stage(question["stage_id"])
            if (record is None or record["revision"] != question["revision"] or
                    _digest(record["annotations"]) != question["annotation_digest"]):
                question["status"] = "source_changed"
                return {**outcome, "status": "source_changed"}
            if not _explicit_yes(response, allow_cloud=getattr(self.args, "allow_cloud_audio", False)):
                question["status"] = "not_confirmed"
                self._event("training_review_not_confirmed", question_id=question_id,
                    reason="explicit_whole_image_confirmation_not_received")
                return {**outcome, "status": "not_confirmed"}
            if not self.allow_training_images: return {**outcome, "status": "image_consent_missing"}
            # Pin RAM state while making a NEW, explicit training sample. No
            # old predictions, evaluation answers or files are rewritten.
            directory = self._save_review(record, question, response)
            question["status"] = "confirmed"; self._ready.append(str(directory))
            self._event("training_frame_human_confirmed", question_id=question_id,
                source_identity=record["source_identity"], review_directory=str(directory))
            importer = getattr(getattr(self.runtime, "discovery_memory_store", None), "import_box_review", None)
            memory_status = "unavailable"
            if callable(importer):
                queued = self._submit(self._import_confirmed_review, importer, directory, question_id,
                    len(record["annotations"]), on_cancel=lambda: self._event("training_review_memory_import_cancelled",
                        question_id=question_id, review_directory=str(directory), memory_persisted=False))
                memory_status = "queued" if queued else "queue_rejected"
                self._event("training_review_memory_import_" + memory_status, question_id=question_id,
                    review_directory=str(directory), memory_persisted=False)
            return {**outcome, "status": "confirmed", "applied": True,
                "review_directory": str(directory), "bbox_verified": True, "annotation_complete": True,
                "memory_import_status": memory_status, "memory_persisted": False}

    def _import_confirmed_review(self, importer, directory, question_id, expected_count):
        """Import only the completed audited review, off the UI/audio caller."""
        result = {"schema_version": "learning_feedback_memory_import_v1", "question_id": question_id,
            "review_directory": str(directory), "timestamp_utc": _stamp(), "training_started": False,
            "model_weights_modified": False, "memory_persisted": False}
        try:
            report = importer(directory)
            if (not isinstance(report, dict) or report.get("schema_version") != "box_review_memory_import_v1" or
                    type(report.get("imported_count")) is not int or type(report.get("duplicate_count")) is not int):
                raise ValueError("Recognition memory did not return its audited import contract")
            complete = (report["imported_count"] + report["duplicate_count"] == expected_count and
                not report.get("skipped"))
            result.update(status="imported" if complete else "incomplete", memory_persisted=complete,
                imported_count=report["imported_count"], duplicate_count=report["duplicate_count"], import_report=report)
        except Exception as error:
            result.update(status="failed", error_code=type(error).__name__)
        # A separate NEW receipt never rewrites the source labels or raw logs.
        try:
            with (directory / "recognition_memory_import.json").open("x", encoding="utf-8") as stream:
                json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
        except Exception as error:
            self._event("training_review_memory_receipt_failed", question_id=question_id,
                error_code=type(error).__name__, memory_persisted=result["memory_persisted"])
        self._event("training_review_memory_import_" + result["status"], **result)

    def _save_review(self, record, question, response):
        import cv2
        from .verification_independent_review import VERSION, mark_complete
        from .verification_box_audit import audit_box_review
        encoded_ok, encoded = cv2.imencode(".png", record["image"])
        if not encoded_ok: raise ValueError("Could not encode approved source frame")
        data = encoded.tobytes(); directory = self.root / ("voice_training_" + uuid4().hex)
        (directory / "originals").mkdir(parents=True, exist_ok=False)
        (directory / ".gitignore").write_text("*\n", encoding="utf-8")
        with (directory / "originals/frame.png").open("xb") as stream: stream.write(data)
        stamp = _stamp(); objects = deepcopy(record["annotations"])
        for obj in objects: obj.update(reviewer="user_whole_image_voice_review", updated_at_utc=stamp)
        source = {**record["source_identity"], "source_id": "F01", "image_path": "originals/frame.png",
            "image_sha256": hashlib.sha256(data).hexdigest(), "frame_width": record["frame_width"],
            "frame_height": record["frame_height"], "objects": objects, "complete": False}
        review = {"schema_version": VERSION, "purpose": "training_box_review", "taxonomy_version": TAXONOMY_VERSION,
            "created_at_utc": stamp, "class_scope": None, "sources": [source], "audit": [],
            "annotation_method": "human_confirmation_of_frozen_full_image_labels_boxes_and_completeness",
            "eligible_for_independent_test_evaluation": False, "training_image_consent": True,
            "human_confirmation": {**deepcopy(question), "answer_text": str(response.get("text") or "")[:160],
                "answer_source": response.get("source", "local_voice"),
                "class_only_confirmation": False, "training_started": False}}
        path = directory / "independent_ground_truth.json"
        with path.open("x", encoding="utf-8") as stream:
            json.dump(review, stream, ensure_ascii=False, allow_nan=False, indent=2)
        mark_complete(directory, "F01", confirmed=True, reviewer="user_whole_image_voice_review")
        audit = audit_box_review(directory)
        if audit["summary"]["training_export_eligible_frames"] != 1:
            raise ValueError("Approved frame did not pass the existing training-box audit")
        return directory

    def observe(self, frame, meta, enhanced_local_output, pose=None, motion=None, hand_roi=None, verification=None):
        if self._closed: return
        detections = list((enhanced_local_output or {}).get("raw_detections") or [])
        for roi in (hand_roi or {}).get("rois") or []:
            if roi.get("inference_status") == "OK": detections.extend(roi.get("mapped_detections") or [])
        self.stage_frame(frame, meta, detections)
        # AI proposals retain THEIR old source identity. They never borrow the
        # currently displayed frame to turn a late answer into a new label.
        for proposal in ((verification or {}).get("ai_scene_discovery") or {}).get("source_proposals") or []:
            origin = proposal.get("origin_source") or {}
            with self._lock:
                record = self._frames.get(_key(origin))
                if record is None: continue
                box = proposal.get("source_bbox_xyxy") or proposal.get("review_bbox_xyxy")
                proposal_key = _digest({"source": {field: origin.get(field) for field in FIELDS},
                    "request_id": origin.get("request_id"), "proposal": proposal})
                if proposal_key in self._seen_proposals: continue
                self._seen_proposals[proposal_key] = True
                while len(self._seen_proposals) > 1024: self._seen_proposals.popitem(last=False)
                name = proposal.get("object_class") or proposal.get("candidate_class")
                name = canonical_class(name) if isinstance(name, str) else None
                if name in ("uncertain", "no_object", "other"): name = None
                candidate = {"object_id": "ai_" + uuid4().hex[:12], "class_name": name,
                    "bbox_xyxy": _box(box, (record["frame_width"], record["frame_height"])),
                    "visibility": proposal.get("visibility", "uncertain"), "bbox_reviewed": False,
                    "reviewer": "pending_human_training_review", "updated_at_utc": _stamp()}
                if not any(old["bbox_xyxy"] == candidate["bbox_xyxy"] and old["class_name"] == name
                    for old in record["annotations"]):
                    record["annotations"].append(candidate); record["revision"] += 1
        drain = getattr(self.runtime, "drain_user_feedback", None)
        for feedback in (drain() if callable(drain) else []):
            self._event("user_class_memory_feedback", feedback=feedback, bbox_verified=False)
            if self.live_learning is not None:self.live_learning.record_feedback(feedback)
            if feedback.get("applied") is True:
                self._submit(self._class_feedback, deepcopy(feedback))
        if self.live_learning is not None:
            self.live_learning.observe(frame,meta,verification,detections)

    def _submit(self, function, *args, on_cancel=None):
        with self._lock:
            if self._closed or len(self._futures) >= 16: return False
            future = self._executor.submit(function, *args); self._futures.add(future)
            if on_cancel is not None:
                future.add_done_callback(lambda done: on_cancel() if done.cancelled() else None)
            future.add_done_callback(self._finished)
            return True

    def _finished(self, future):
        with self._lock: self._futures.discard(future)
        try: future.result()
        except Exception as error: self._event("learning_feedback_error", error_code=type(error).__name__)

    def pending_status(self):
        """RAM-only status for a responsive, bounded between-round drain UI."""
        with self._lock:
            question = self._questions.get((self._active or {}).get("question_id")) or {}
            worker = getattr(getattr(self.runtime, "voice_feedback", None), "worker", None)
            voice = worker.pending_status() if callable(getattr(worker, "pending_status", None)) else {}
            learning=self.live_learning.pending_status() if self.live_learning is not None else {}
            return {"worker_jobs": len(self._futures)+learning.get("worker_jobs",0), "question_status": question.get("status"),
                "question_pending": question.get("status") in ("awaiting_presentation", "presented") or
                    bool(voice.get("pending_questions")),
                "object_voice_pending_questions": voice.get("pending_questions", 0),
                "ready_frames": len(self._ready), "audio_reserved": self._voice_token is not None}

    def _question_current(self, identifier):
        with self._lock:
            question = self._questions.get(identifier)
            record = self._stage(question["stage_id"]) if question else None
            return bool(not self._closed and question and question["status"] == "presented" and
                record is not None and record["revision"] == question["revision"] and
                _digest(record["annotations"]) == question["annotation_digest"])

    def _class_feedback(self, feedback):
        store = getattr(self.runtime, "discovery_memory_store", None)
        record = store.get(feedback.get("record_id")) if store is not None else None
        if not record or record.get("revision") != feedback.get("record_revision"):
            self._event("training_review_pending", reason="memory_revision_changed"); return
        origin = record.get("source") or record
        with self._lock:
            staged = self._frames.get(_key(origin))
            if staged is None:
                self._event("training_review_pending", reason="original_pixels_evicted_from_ram"); return
            box = record.get("source_bbox_xyxy") or record.get("review_bbox_xyxy")
            matches = [obj for obj in staged["annotations"] if obj["bbox_xyxy"] == box]
            if not matches:
                self._event("training_review_pending", reason="unique_source_box_not_available"); return
            name = canonical_class(record.get("object_class"))
            if name in ("uncertain", "no_object", "other"): name = None
            # Alternate labels on the exact same question box are proposals,
            # not multiple ground-truth objects. The human's class correction
            # resolves those labels; it still does not verify the box itself.
            for obj in matches: obj["class_name"] = name
            unique = []
            for obj in staged["annotations"]:
                if not any(all(old.get(key) == obj.get(key) for key in
                    ("class_name", "bbox_xyxy", "visibility")) for old in unique): unique.append(obj)
            staged["annotations"] = unique
            staged["revision"] += 1
            if not self.natural_learning and not self._offered and self.allow_training_images:
                question = self.create_training_question(staged["stage_id"], getattr(self.args, "voice_language", "en-US"))
                if question:
                    self._active = question; self._offered = True

    def present(self, cv2):
        if self.natural_learning:return False
        import numpy as np
        with self._lock:
            question = deepcopy(self._active)
            if not question or self._closed: return False
            current = self._questions.get(question["question_id"])
            record = self._stage(question["stage_id"])
            if current and (record is None or record["revision"] != question["revision"] or
                    _digest(record["annotations"]) != question["annotation_digest"]):
                current["status"] = "source_changed"
            if not current or current["status"] in ("confirmed", "not_confirmed", "source_changed", "presentation_unavailable") or record is None:
                self._active = None
                if self._opened: cv2.destroyWindow(WINDOW); self._opened = False
                return False
            frame = record["image"].copy(); annotations = deepcopy(record["annotations"])
        worker = getattr(getattr(self.runtime, "voice_feedback", None), "worker", None)
        if worker is None: return False
        if self._voice_token is None:
            self._voice_token = worker.acquire_audio_lease()
            if self._voice_token is None: return False
        for index, obj in enumerate(annotations, 1):
            box = [int(value) for value in obj["bbox_xyxy"]]
            cv2.rectangle(frame, tuple(box[:2]), tuple(box[2:]), (0, 220, 255), 2)
            cv2.putText(frame, str(index) + ": " + str(obj["class_name"]), (box[0], max(16, box[1]-5)),
                cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 230, 255), 1)
        from .verification_comparison import _chinese_action_prompt_block
        instruction = ("请针对整图回答：标记都对，或说具体哪里不对。" if question.get("language", "en-US").startswith("zh") else
            "Answer about this image: all correct, or explain what is wrong.")
        block, _ = _chinese_action_prompt_block(question["question_text"] + "\n" + instruction +
            "\nNOT LIVE | No = keep pending", frame.shape[1], cv2, np)
        cv2.imshow(WINDOW, np.concatenate((frame, block), axis=0)); self._opened = True; self._cv2 = cv2
        if current["status"] == "awaiting_presentation":
            if self.acknowledge_training_presentation(question["question_id"], question["source_identity"], question["annotation_digest"]):
                token = self._voice_token
                if not self._submit(self._ask_training, question, worker, token,
                        on_cancel=lambda: self._release_voice(worker, token)):
                    self._release_voice(worker, token)
                    with self._lock: self._questions[question["question_id"]]["status"] = "not_confirmed"
            else:
                self._release_voice(worker, self._voice_token)
        return True

    def _release_voice(self, worker, token):
        worker.release_audio_lease(token)
        with self._lock:
            if self._voice_token == token: self._voice_token = None

    def _ask_training(self, question, worker, token):
        try:
            dialogue = conduct_training_review_dialogue(question, worker, stop_event=self._stop,
                allow_cloud=getattr(self.args, "allow_cloud_audio", False),
                retry_wait_seconds=getattr(self.args, "training_review_retry_wait_seconds", 6.),
                context_current=lambda: self._question_current(question["question_id"]))
            response = dialogue.get("response") or {}
            prepared = ((dialogue.get("attempts") or [{}])[-1].get("preparation") or {})
            self._event("training_review_voice_result", question_id=question["question_id"],
                preparation={key: prepared.get(key) for key in ("status", "reason")},
                response={key: deepcopy(response.get(key)) for key in ("status", "text", "confidence", "source",
                    "provider_contract", "speech_detected", "languages", "reason", "error_code", "usage", "estimated_cost_usd",
                    "capture_status", "capture_quality", "network_request_attempted")
                    if key in response}, dialogue=dialogue)
            with self._lock:
                stored = self._questions.get(question["question_id"])
                if stored is not None: stored["voice_dialogue"] = deepcopy(dialogue)
            if dialogue.get("answer_applicable") is True and self._question_current(question["question_id"]):
                self.submit_training_response(question["question_id"], response)
            else:
                with self._lock:
                    stored = self._questions.get(question["question_id"])
                    if stored is not None and stored["status"] == "presented":
                        stored["status"] = "not_confirmed" if self._question_current(question["question_id"]) else "source_changed"
                self._event("training_review_not_confirmed", question_id=question["question_id"],
                    reason=dialogue.get("reason", "no_valid_whole_image_answer"))
        finally:
            self._release_voice(worker, token)

    def drain_events(self):
        with self._lock:
            events = list(self._events); self._events.clear()
        if self.live_learning is not None:events.extend(self.live_learning.drain_events())
        return events

    def export_ready_reviews(self):
        with self._lock: return list(self._ready)

    def export_training_admissions(self):
        return self.live_learning.export_manifests() if self.live_learning is not None else []

    def wait_for_idle(self, timeout=45.):
        """Background boundary hook; never call on the preview/UI thread.

        Closing cannot interrupt an ASR implementation already inside ask().
        Its bounded request must finish before another round or offline
        training changes sockets or closes the recognizer's shared speaker.
        """
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 <= timeout <= 60:
            raise ValueError("Feedback shutdown wait must be bounded to 60 seconds")
        deadline = time.monotonic() + timeout
        while True:
            state = self.pending_status()
            quiet = (state["worker_jobs"] == 0 and not state["audio_reserved"] and
                state["object_voice_pending_questions"] == 0)
            remaining = deadline - time.monotonic()
            if quiet or remaining <= 0: return {**state, "quiescent": quiet}
            with self._lock: pending = list(self._futures)
            if pending: wait(pending, timeout=min(.1, remaining))
            else: time.sleep(min(.05, remaining))

    def close(self):
        with self._lock:
            pending = self.pending_status()
            self._closed = True; self._stop.set()
            if pending["worker_jobs"] or pending["question_pending"]:
                self._event("learning_feedback_closed_pending", **pending,
                    incomplete_answers_are_not_confirmations=True)
        self._executor.shutdown(wait=False, cancel_futures=True)
        if self.live_learning is not None:self.live_learning.close(timeout=0.)
        if self._opened and self._cv2 is not None:
            self._cv2.destroyWindow(WINDOW); self._opened = False
        return self.drain_events()
