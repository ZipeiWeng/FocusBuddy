"""Bounded semantic fallback for newly delivered live windows."""

from concurrent.futures import ThreadPoolExecutor


class LiveReview:
    def __init__(self, reviewer):
        self.reviewer = reviewer
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="focus-live-review")
        self._pending = None
        self._signatures = set()

    def submit(self, row, context):
        if not context or row["relation"] != "insufficient_evidence":
            return "not_eligible"
        if row.get("local_model", {}).get("status") == "candidate":
            return "local_candidate"
        if self._pending is not None:
            return "busy"
        signature = (row["task_id"], row["activity"], tuple(sorted(
            (v.source, v.kind, v.task_match) for v in context
        )))
        if signature in self._signatures:
            return "deduplicated"
        self._signatures.add(signature)
        future = self._worker.submit(self.reviewer.review, row["activity"], context)
        self._pending = (row["task_id"], row["window_end_utc"], future, signature)
        return "requested"

    def take(self):
        if self._pending is None or not self._pending[2].done():
            return None
        task_id, window_end, future, signature = self._pending
        self._pending = None
        result = future.result()
        if result["status"] == "busy":
            # The transport of a timed-out request may still be winding down.
            self._signatures.discard(signature)
        return {"task_id": task_id, "window_end_utc": window_end, **result}

    def close(self):
        self._worker.shutdown(wait=True)
        return self.take()
