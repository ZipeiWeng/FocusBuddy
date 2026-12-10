"""Asynchronous metadata-only local questions, separate from AI pseudo-labels."""
import hashlib
import json

from .ai_discovery_memory import AiDiscoveryMemoryAdapter, _safe_metadata
from .recognition_memory import validate_local_question_candidate


class LocalQuestionMemoryAdapter(AiDiscoveryMemoryAdapter):
    def submit(self, proposal):
        if not self.enabled:return False
        try:
            validate_local_question_candidate(proposal)
            record,size=_safe_metadata(proposal,max_bytes=self.max_record_bytes)
            identity={key:record.get(key) for key in ("session_id","frame_id","sample_id","source_frame_sha256","track_id","generation")}
            identity["source_bbox_xyxy"]=record["source_bbox_xyxy"]
            key="local_question_"+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        except Exception as error:
            with self._condition:self._counts["rejected_metadata"]+=1;self._last_error=type(error).__name__
            return False
        return self._enqueue_record(key,record,size)

    def _write_candidate(self,record,key):
        return self._store.add_local_candidate(record,import_key=key)

    @staticmethod
    def _record_reference(record,identifier):
        return {"record_id":identifier,"origin_source":dict(record["source"]),
            "source_bbox_xyxy":list(record["source_bbox_xyxy"]),"source_box_kind":"source",
            "candidate_class":None,"uncertainty":None,"source_kind":"local_detection"}

    def stats(self):
        return {**super().stats(),"schema_version":"local_question_memory_v1","local_candidates_are_ai_results":False}
