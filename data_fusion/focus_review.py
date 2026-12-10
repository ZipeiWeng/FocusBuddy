"""Bounded, optional semantic review of privacy-minimized fusion evidence."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json
import math
from queue import Empty, Queue
import re
from threading import Lock, Thread
import time


REVIEW_VERSION = "focus_semantic_review_v1"
SOURCES = frozenset({"camera", "pc", "browser", "phone"})
ACTIVITIES = frozenset({
    "computer_interaction", "browser_reading", "document_reading", "possible_phone_use",
    "phone_activity", "away_or_idle", "mixed_device_activity", "unobserved",
})
EVIDENCE_KINDS = frozenset({
    "task_process_match", "task_title_match", "task_domain_match", "task_app_match",
    "unmatched_context", "other_context", "recent_input", "foreground_browser",
    "reliable_phone_interaction", "fresh_app_event", "person_present", "person_absent",
    "context_conflict",
})
TASK_MATCHES = frozenset({"match", "unmatched", "unknown"})
ADVICE = frozenset({"work_related", "possibly_unrelated", "unknown"})
MAX_REVIEW_EVIDENCE = 24
_VERSION_ID = re.compile(r"[A-Za-z0-9_.-]{1,120}\Z")
_MAX_INPUT_TOKENS = 8192


@dataclass(frozen=True)
class ReviewEvidence:
    evidence_id: str
    source: str
    kind: str
    task_match: str = "unknown"


def _money(value) -> Decimal:
    if type(value) not in (int, float, str, Decimal):
        raise ValueError("An explicit nonnegative finite USD amount is required")
    try:
        amount = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("An explicit nonnegative finite USD amount is required") from None
    if not amount.is_finite() or amount < 0 or amount > 1_000_000:
        raise ValueError("An explicit, bounded, nonnegative USD amount is required")
    return amount


def _usage(value):
    if not isinstance(value, dict):
        return None
    fields = ("input_tokens", "output_tokens")
    if any(type(value.get(field)) is not int or not 0 <= value[field] <= 1_000_000 for field in fields):
        return None
    return {**{field: value[field] for field in fields}, "total_tokens": sum(value[field] for field in fields)}


def _version(provider):
    value = getattr(provider, "model_version", None)
    return value if isinstance(value, str) and _VERSION_ID.fullmatch(value) else None


def _project(activity, evidence):
    if not isinstance(activity, str) or activity not in ACTIVITIES:
        raise ValueError("The activity must use the fixed review vocabulary")
    if not isinstance(evidence, (tuple, list)) or not 1 <= len(evidence) <= MAX_REVIEW_EVIDENCE:
        raise ValueError("Review requires a bounded sequence of current evidence")
    items = []
    references = {}
    identities = set()
    for index, item in enumerate(evidence, start=1):
        if (not isinstance(item, ReviewEvidence) or not isinstance(item.evidence_id, str) or
                not item.evidence_id.strip() or len(item.evidence_id) > 200 or
                item.evidence_id in identities or not isinstance(item.source, str) or item.source not in SOURCES or
                not isinstance(item.kind, str) or item.kind not in EVIDENCE_KINDS or
                not isinstance(item.task_match, str) or item.task_match not in TASK_MATCHES):
            raise ValueError("Invalid review evidence")
        alias = f"e{index}"
        identities.add(item.evidence_id)
        references[alias] = item.evidence_id
        items.append({"id": alias, "source": item.source, "kind": item.kind, "task_match": item.task_match})
    return {"schema_version": REVIEW_VERSION, "activity": activity, "evidence": items}, references


class FusionReviewer:
    """Allow one in-flight request and reserve the worst case before sending.

    The limits are total for this instance. Timeout and unpriced calls retain
    their entire reservation. A timed-out response is never consumed later.
    """

    def __init__(self, provider=None, *, mode="off", authorize_cloud=False,
                 timeout_seconds=2.0, max_calls=4, max_usd="0.00", reservation_usd="0.00"):
        if mode not in ("off", "mock", "cloud") or type(authorize_cloud) is not bool:
            raise ValueError("Invalid semantic review mode or authorization")
        if (type(timeout_seconds) not in (float, int) or not math.isfinite(timeout_seconds) or
                not 0 < timeout_seconds <= 60 or type(max_calls) is not int or not 0 <= max_calls <= 100_000):
            raise ValueError("Invalid semantic review request or deadline limit")
        self.provider = provider
        self.mode = mode
        self.authorize_cloud = authorize_cloud
        self.timeout_seconds = float(timeout_seconds)
        self.max_calls = max_calls
        self.max_usd = _money(max_usd)
        self.reservation_usd = _money(reservation_usd)
        self._spent_or_reserved = Decimal(0)
        self._calls = 0
        self._inflight = False
        self._budget_failed = False
        self._lock = Lock()

    def _result(self, status, *, advice="unknown", evidence_ids=(), started=None, cost=None, usage=None):
        with self._lock:
            return {
                "schema_version": REVIEW_VERSION,
                "mode": self.mode,
                "status": status,
                "advice": advice,
                "evidence_ids": list(evidence_ids),
                "model_version": _version(self.provider),
                "request_attempted": started is not None,
                "cloud_provider_attempted": self.mode == "cloud" and started is not None,
                "latency_ms": None if started is None else round((time.perf_counter() - started) * 1000, 3),
                "usage": usage,
                "estimated_cost_usd": None if cost is None else float(cost),
                "budget_calls": self._calls,
                "budget_spent_or_reserved_usd": float(self._spent_or_reserved),
            }

    def review(self, activity, evidence):
        if self.mode == "off":
            return self._result("disabled")
        if self.mode == "cloud" and not self.authorize_cloud:
            return self._result("unauthorized")
        expected_mock = self.mode == "mock"
        if not callable(self.provider) or getattr(self.provider, "is_mock", None) is not expected_mock:
            return self._result("unavailable")
        reserve = self.reservation_usd
        if self.mode == "cloud":
            try:
                required = _money(getattr(self.provider, "required_reservation_usd", None))
            except ValueError:
                return self._result("unavailable")
            if required <= 0 or reserve < required:
                return self._result("unavailable")
        try:
            payload, references = _project(activity, evidence)
        except ValueError:
            return self._result("insufficient_evidence")
        blocked = None
        with self._lock:
            if self._budget_failed or self._calls >= self.max_calls or self._spent_or_reserved + reserve > self.max_usd:
                blocked = "budget_exhausted"
            elif self._inflight:
                blocked = "busy"
            else:
                self._inflight = True
                self._spent_or_reserved += reserve
                self._calls += 1
        if blocked:
            return self._result(blocked)
        return self._request(payload, references, reserve)

    def _request(self, payload, references, reserve):
        started = time.perf_counter()
        outcome = Queue(maxsize=1)

        def send():
            try:
                completed = ("ok", self.provider(payload, self.timeout_seconds))
            except TimeoutError:
                completed = ("timeout", None)
            except Exception:
                completed = ("unavailable", None)
            finally:
                with self._lock:
                    self._inflight = False
            outcome.put(completed)

        try:
            Thread(target=send, name="focus-semantic-review", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._inflight = False
                self._spent_or_reserved -= reserve
                self._calls -= 1
            return self._result("unavailable")
        try:
            result_status, answer = outcome.get(timeout=max(0.0, self.timeout_seconds - (time.perf_counter() - started)))
        except Empty:
            return self._result("timeout", started=started)
        if time.perf_counter() - started > self.timeout_seconds:
            return self._result("timeout", started=started)
        if result_status != "ok":
            return self._result(result_status, started=started)
        return self._validate(answer, references, reserve, started)

    def _validate(self, answer, references, reserve, started):
        if not isinstance(answer, dict):
            return self._result("invalid_response", started=started)
        usage = _usage(answer.get("usage"))
        try:
            cost = _money(answer["estimated_cost_usd"]) if answer.get("estimated_cost_usd") is not None else None
        except ValueError:
            cost = None
        if cost is not None:
            with self._lock:
                self._spent_or_reserved += cost - reserve
                self._budget_failed |= cost > reserve
            if cost > reserve:
                return self._result("budget_inconsistent", started=started, cost=cost, usage=usage)
        advice, ids = answer.get("advice"), answer.get("evidence_ids")
        if (not isinstance(advice, str) or advice not in ADVICE or not isinstance(ids, list) or
                not all(isinstance(key, str) and key in references for key in ids) or
                len(ids) != len(set(ids)) or (advice != "unknown" and not ids)):
            return self._result("invalid_response", started=started, cost=cost, usage=usage)
        status = "ambiguous" if advice == "unknown" else "advised"
        return self._result(status, advice=advice, evidence_ids=[references[key] for key in ids],
                            started=started, cost=cost, usage=usage)


class MockReviewProvider:
    """Predictable provider for exercising the review without network access."""

    is_mock = True
    model_version = "focus-semantic-mock-v1"

    def __init__(self, advice="unknown"):
        if advice not in ADVICE:
            raise ValueError("Invalid mock semantic advice")
        self.advice = advice

    def __call__(self, payload, timeout_seconds):
        references = [item["id"] for item in payload["evidence"]]
        return {"advice": self.advice, "evidence_ids": references[:2] if self.advice != "unknown" else [],
                "estimated_cost_usd": 0, "usage": {"input_tokens": 0, "output_tokens": 0}}


class OpenAIReviewProvider:
    """Responses wire adapter with an explicitly supplied transport.

    The transport must honor the given timeout and make one attempt without
    automatic retries. The adapter does not load credentials or install a client.
    """

    is_mock = False

    def __init__(self, transport, *, allow_cloud=False, model, input_usd_per_million,
                 output_usd_per_million, max_output_tokens=512):
        if allow_cloud is not True:
            raise PermissionError("Explicit semantic cloud review authorization is required")
        if not callable(transport) or not isinstance(model, str) or not _VERSION_ID.fullmatch(model):
            raise ValueError("An existing Responses transport and explicit model are required")
        if type(max_output_tokens) is not int or not 128 <= max_output_tokens <= 4096:
            raise ValueError("An explicit, bounded output token limit is required")
        self.transport = transport
        self.model_version = model
        self.input_price = _money(input_usd_per_million)
        self.output_price = _money(output_usd_per_million)
        if min(self.input_price, self.output_price) <= 0:
            raise ValueError("Current positive input and output rates are required")
        self.max_output_tokens = max_output_tokens
        self.required_reservation_usd = self._cost(_MAX_INPUT_TOKENS, max_output_tokens)

    def _cost(self, input_tokens, output_tokens):
        return (input_tokens * self.input_price + output_tokens * self.output_price) / 1_000_000

    def __call__(self, payload, timeout_seconds):
        evidence = payload["evidence"]
        reconstructed, _ = _project(payload["activity"], [
            ReviewEvidence(item["id"], item["source"], item["kind"], item["task_match"]) for item in evidence
        ])
        if payload != reconstructed:
            raise ValueError("Only projected semantic evidence can be transmitted")
        wire = {
            "model": self.model_version,
            "store": False,
            "instructions": (
                "Review whether the observed activity relates to the user's preset work. Only categorical "
                "local signals are available. Match means expected for this work. Unmatched means the "
                "task profile explicitly marks that context possibly unrelated. Unknown indicates missing "
                "or conflicting context. No single signal establishes distraction. Do not infer intent from "
                "a device, a single object, inactivity, missing context, or conflicting evidence. Return "
                "unknown when evidence is insufficient; otherwise cite the supplied evidence IDs."
            ),
            "input": json.dumps(reconstructed, ensure_ascii=True),
            "max_output_tokens": self.max_output_tokens,
            "text": {"format": {"type": "json_schema", "name": "focus_semantic_advice", "strict": True,
                "schema": {"type": "object", "properties": {
                    "advice": {"type": "string", "enum": sorted(ADVICE)},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                }, "required": ["advice", "evidence_ids"], "additionalProperties": False}}},
        }
        # The serialized bytes plus a protocol allowance bound this small ASCII
        # request conservatively against the priced input token reservation.
        if len(json.dumps(wire, ensure_ascii=True).encode("ascii")) + 1024 > _MAX_INPUT_TOKENS:
            raise ValueError("Projected request exceeds its input allocation")
        result = self.transport(wire, timeout_seconds)
        if not isinstance(result, dict):
            return None
        usage = _usage(result.get("usage"))
        metadata = {"usage": usage, "estimated_cost_usd": None if usage is None else
                    self._cost(usage["input_tokens"], usage["output_tokens"])}
        if result.get("status") != "completed":
            return {**metadata, "advice": "unknown", "evidence_ids": []}
        outputs = result.get("output")
        if not isinstance(outputs, list):
            return metadata
        messages = [item for item in outputs if isinstance(item, dict) and item.get("type") == "message"]
        if any(not isinstance(item.get("content"), list) for item in messages):
            return metadata
        content = [part for item in messages for part in item["content"] if isinstance(part, dict)]
        if any(part.get("type") == "refusal" for part in content):
            return {**metadata, "advice": "unknown", "evidence_ids": []}
        texts = [part.get("text") for part in content if part.get("type") == "output_text"]
        try:
            parsed = json.loads("".join(texts))
        except (TypeError, ValueError):
            return metadata
        if not isinstance(parsed, dict) or set(parsed) != {"advice", "evidence_ids"}:
            return metadata
        return {**parsed, **metadata}
