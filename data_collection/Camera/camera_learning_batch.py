"""Round-boundary local learning batches; imports do not train or use devices.

Complete human-reviewed originals and separately authorized admitted object
crops remain distinct in the cumulative training set. Seed validation/test
groups remain locked. Training and runtime adoption are
different actions: an unvalidated or regressing candidate is never accepted.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import threading
from uuid import uuid4

from .ai_pose_paths import local_path
from .camera_model_versions import file_hash, verify_baseline
from .camera_candidate_training import COCO_NAMES, prepare_training, execute_training, resolve_training_parent
from .camera_reviewed_training_export import export_reviewed_dataset, _load_selected, _aliases
from .camera_adaptive_training_export import export_adaptive_dataset, _read_admissions

VERSION = "camera_round_learning_batch_v1"


def _stamp():
    return datetime.now(timezone.utc).isoformat()


def _time(value):
    if not isinstance(value, str):
        raise ValueError("A timezone-aware boundary/source timestamp is required")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("Boundary/source timestamps must include timezone")
    return parsed


def _read(path):
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Learning metadata exceeds its size bound")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, value, *, exclusive=True):
    raw = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if exclusive:
        with path.open("xb") as stream:
            stream.write(raw)
    else:
        temporary = path.with_name(path.name + ".tmp_" + uuid4().hex)
        with temporary.open("xb") as stream:
            stream.write(raw)
        os.replace(temporary, path)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def _annotation_signature(item):
    return _sha(sorted((annotation["class_name"], tuple(annotation["bbox_xyxy"]))
                       for annotation in item["annotations"]))


def _source_signature(source):
    return _sha({key: source.get(key) for key in ("session_id", "frame_id", "sample_id", "timestamp_utc",
        "source_frame_sha256", "image_sha256", "frame_width", "frame_height", "objects", "complete",
        "completeness_reviewer", "completeness_at_utc", "unlocalized_pending")})


class RoundBatchTrainer:
    """One serial worker invoked after a round; never called per API response.

    ``frame_reviews`` accepts local review-directory paths or dictionaries with
    review_directory/source_ids/environment_id. The caller is the authorized
    local learning workflow; no cloud or training-image authorization is inferred
    from a yes/no category answer here. Reviewed boxes are revalidated by the
    existing exporter before any pixels are copied.
    """
    def __init__(self, seed_selections, baseline_manifest, output_root, *, epochs=10, min_new_frames=1, class_aliases=None,adaptive_only_training=False):
        if (isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1 or
                isinstance(min_new_frames, bool) or not isinstance(min_new_frames, int) or min_new_frames < 1):
            raise ValueError("Positive epochs and min_new_frames are required")
        self.baseline_manifest = str(local_path(baseline_manifest))
        self.baseline = verify_baseline(self.baseline_manifest)
        self.root = local_path(output_root)
        if self.root.is_relative_to(local_path(self.baseline_manifest).parent):
            raise ValueError("Learning batches cannot be stored inside frozen V0")
        self.epochs, self.min_new_frames = epochs, min_new_frames
        if type(adaptive_only_training)is not bool:raise ValueError("Adaptive-only training must be explicit boolean")
        self.adaptive_only_training=adaptive_only_training
        self.class_aliases = _aliases(class_aliases)
        self.seeds = deepcopy(seed_selections)
        if not isinstance(self.seeds, list) or not self.seeds:
            raise ValueError("Explicit verified train/val/test replay selections are required")
        self.seed_items, snapshots = [], []
        for selection in self.seeds:
            prepared, (path, raw) = _load_selected(selection, self.class_aliases)
            self.seed_items.extend(prepared)
            snapshots.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "selection": selection})
        expected_splits={"val","test"}if adaptive_only_training else{"train","val","test"}
        if set(item["split"] for item in self.seed_items) != expected_splits:
            raise ValueError("Seed replay must contain nonempty fixed train, validation and test selections")
        sessions, groups, pixels = {}, {}, {}
        for item in self.seed_items:
            for owners, token in ((sessions, item["source"]["session_id"]), (groups, item["group_id"]),
                                  (pixels, item["source"]["source_frame_sha256"])):
                if token in owners and owners[token] != item["split"]:
                    raise ValueError("Seed replay has cross-split source/session/group leakage")
                owners[token] = item["split"]
        self.seed_snapshots = snapshots
        # Preserve the old empty-alias fingerprint for existing batch states;
        # any explicit alias becomes an immutable part of the new configuration.
        self.seed_sha = _sha({"seed_snapshots": snapshots, "class_aliases": self.class_aliases}) if self.class_aliases else _sha(snapshots)
        if adaptive_only_training:self.seed_sha=_sha({'seed_sha':self.seed_sha,'adaptive_only_training':True})
        self.locked_sessions = {key for key, split in sessions.items() if split != "train"}
        self.locked_groups = {key for key, split in groups.items() if split != "train"}
        self.locked_pixels = {key for key, split in pixels.items() if split != "train"}
        self.seed_training_pixels = {key for key, split in pixels.items() if split == "train"}
        self._mutex = threading.Lock()

    def _state(self):
        path = self.root / "batch_state.json"
        if path.exists():
            state = _read(path)
            if (state.get("schema_version") != VERSION or state.get("baseline_sha256") != self.baseline["sha256"]
                    or state.get("seed_configuration_sha256") != self.seed_sha
                    or state.get("class_aliases", {}) != self.class_aliases):
                raise ValueError("Learning state belongs to different V0 or replay selections")
            state.setdefault("adaptive_samples", {})
            state.setdefault("trained_adaptive_signatures", [])
            if self.adaptive_only_training and state.get('training_frames'):
                raise ValueError("Adaptive-only batches cannot replay manual training frames")
            return state
        return {"schema_version": VERSION, "baseline_sha256": self.baseline["sha256"],
            "seed_configuration_sha256": self.seed_sha, "seed_snapshots": self.seed_snapshots,
            "class_aliases": deepcopy(self.class_aliases),
            "training_frames": {}, "trained_annotation_signatures": [], "known_sessions": [],
            "adaptive_samples": {}, "trained_adaptive_signatures": [],
            "rounds": [], "outcomes": {}, "accepted_candidate_manifest": None}

    def _save_state(self, state):
        _write(self.root / "batch_state.json", state, exclusive=False)

    def _check_seed_integrity(self):
        verify_baseline(self.baseline_manifest)
        for item in self.seed_snapshots:
            if file_hash(item["path"]) != item["sha256"]:
                raise ValueError("Frozen seed training/validation/test review changed")

    def _standalone_skip(self, identifier, reason):
        directory = self.root / ("boundary_" + identifier + "_skipped_" + uuid4().hex[:10])
        directory.mkdir(exist_ok=False)
        (directory / ".gitignore").write_text("*\n", encoding="utf-8")
        result = {"schema_version": VERSION, "round_id": identifier, "status": "SKIPPED", "accepted": False,
            "training_started": False, "training_completed": False, "candidate_manifest": None,
            "reason": reason, "baseline_sha256": self.baseline["sha256"], "parent_sha256": None,
            "api_calls": 0, "finished_at_utc": _stamp(), "audit_path": str(directory / "outcome.json")}
        _write(directory / "outcome.json", result)
        return result

    @staticmethod
    def _capture_round(source, rounds):
        captured = _time(source["timestamp_utc"])
        found = []
        for record in rounds:
            start, end = record.get("timestamp_start_utc"), record.get("timestamp_end_utc")
            if start and end and source["session_id"] in record.get("session_ids", []) and _time(start) <= captured <= _time(end):
                found.append(record["round_id"])
        return found[0] if len(found) == 1 else None

    @staticmethod
    def _adaptive_capture_history(state, record):
        """Distinguish a continuous batch job from an observed capture session.

        A continuous supervisor reports cumulative session intervals. Several
        jobs may cover the same old source, so those jobs are not additional
        captures. Stable per-session receipts may extend their end timestamp;
        their identity, session and first observation must remain unchanged.
        Ordinary experimental rounds retain their strict unique attribution.
        """
        jobs=list(state["rounds"])
        if not any(value.get("round_id")==record.get("round_id") for value in jobs):jobs.append(record)
        history={};continuous_sessions={}
        for job in jobs:
            if job.get("continuous_live_capture") is not True:
                candidates=[job,*list(job.get("capture_history") or [])]
                for previous in candidates:
                    key=previous.get("round_id")
                    if key in history and any(history[key].get(field)!=previous.get(field) for field in
                            ("timestamp_start_utc","timestamp_end_utc","session_ids")):
                        raise ValueError("Capture history contains conflicting round intervals")
                    history[key]=previous
                continue
            receipts=job.get("capture_history")
            if not isinstance(receipts,list) or not receipts:
                raise ValueError("Continuous capture requires observed session receipts")
            observed=set(job.get("session_ids") or [])
            start,end=_time(job.get("timestamp_start_utc")),_time(job.get("timestamp_end_utc"))
            if start>end:raise ValueError("Continuous job capture interval is reversed")
            seen=set()
            for receipt in receipts:
                key=receipt.get("round_id");sessions=receipt.get("session_ids")
                if (not isinstance(key,str) or not key or not isinstance(sessions,list) or len(sessions)!=1
                        or sessions[0] not in observed or sessions[0] in seen):
                    raise ValueError("Continuous receipts require unique observed session identities")
                session=sessions[0];seen.add(session)
                first,last=_time(receipt.get("timestamp_start_utc")),_time(receipt.get("timestamp_end_utc"))
                if not start<=first<=last<=end:
                    raise ValueError("Continuous receipt falls outside actual observed job interval")
                if session in continuous_sessions and continuous_sessions[session]!=key:
                    raise ValueError("Continuous source session changed its capture identity")
                previous=history.get(key)
                if previous is not None:
                    if (previous.get("session_ids")!=sessions
                            or _time(previous.get("timestamp_start_utc"))!=first
                            or _time(previous.get("timestamp_end_utc"))>last
                            or previous.get("capture_attribution")!="continuous_observed_session"):
                        raise ValueError("Continuous observed session receipt changed its identity or regressed")
                continuous_sessions[session]=key
                history[key]={**deepcopy(receipt),"capture_attribution":"continuous_observed_session"}
            if seen!=observed:
                raise ValueError("Continuous job omitted an observed session receipt")
        return list(history.values())

    def _collect(self, state, record, reviews):
        cutoff = _time(record.get("review_cutoff_utc") or record.get("finished_at_utc"))
        capture_end = _time(record.get("timestamp_end_utc") or record.get("finished_at_utc"))
        known = (set(state["known_sessions"]) | set(record.get("session_ids") or []) |
                 set(record.get("eligible_capture_session_ids") or []))
        ignored, ingested, revisions = [], [], []
        if not isinstance(reviews, (list, tuple)):
            raise ValueError("Frame reviews must be a list of full-image human-box review paths")
        for input_review in reviews:
            supplied = input_review if isinstance(input_review, dict) else {"review_directory": str(input_review)}
            directory = local_path(supplied.get("review_directory") or supplied.get("directory") or "")
            try:
                metadata = _read(directory / "independent_ground_truth.json")
                if metadata.get("schema_version") != "independent_object_ground_truth_v1":
                    raise ValueError("Category-only feedback is not a full-image human-box review")
                indexed = {source["source_id"]: source for source in metadata.get("sources", [])}
                identifiers = supplied.get("source_ids") or list(indexed)
                if not isinstance(identifiers, list) or len(set(identifiers)) != len(identifiers):
                    raise ValueError("Select unique source frame IDs")
            except (OSError, ValueError, KeyError, TypeError) as error:
                ignored.append({"review_directory": str(directory), "reason": str(error)[:500]})
                continue
            for identifier in identifiers:
                try:
                    source = indexed[identifier]
                    if source["session_id"] not in known:
                        raise ValueError("Source session was not observed by the round coordinator")
                    if _time(source["timestamp_utc"]) > capture_end:
                        raise ValueError("Future capture cannot enter this learning boundary")
                    if _time(source["completeness_at_utc"]) > cutoff:
                        raise ValueError("Human confirmation arrived after the frozen review cutoff")
                    selection = {"review_directory": str(directory), "source_ids": [identifier], "split": "train",
                        "environment_id": supplied.get("environment_id") or source.get("environment_id") or "unverified_local_capture",
                        "group_id": str(source.get("group_id") or source["session_id"])}
                    if "exclude_unresolved_around_class" in supplied:
                        selection["exclude_unresolved_around_class"] = supplied["exclude_unresolved_around_class"]
                    prepared, _ = _load_selected(selection, self.class_aliases)
                    item = prepared[0]
                    pixel = source["source_frame_sha256"]
                    if source["session_id"] in self.locked_sessions or item["group_id"] in self.locked_groups or pixel in self.locked_pixels:
                        raise ValueError("Reserved validation/test session/group/pixels cannot become training replay")
                    if pixel in self.seed_training_pixels:
                        ignored.append({"source_id": identifier, "reason": "already_in_seed_training_replay"})
                        continue
                    signature = _annotation_signature(item)
                    previous = state["training_frames"].get(pixel)
                    if previous and _time(source["completeness_at_utc"]) < _time(previous["confirmed_at_utc"]):
                        raise ValueError("Older human labels cannot overwrite a later reviewed revision")
                    if (previous and source["completeness_at_utc"] == previous["confirmed_at_utc"] and
                            previous["annotation_signature"] != signature):
                        raise ValueError("Conflicting human annotations have the same revision time")
                    entry = {"selection": selection, "source_id": identifier, "session_id": source["session_id"],
                        "frame_id": source["frame_id"], "sample_id": source["sample_id"],
                        "source_frame_sha256": pixel, "image_sha256": source["image_sha256"],
                        "timestamp_utc": source["timestamp_utc"], "confirmed_at_utc": source["completeness_at_utc"],
                        "source_signature": _source_signature(source), "annotation_signature": signature,
                        "review_sha256": item["review_sha256"], "ingested_round_id": record["round_id"],
                        "capture_round_id": self._capture_round(source, record.get("capture_history") or state["rounds"]),
                        "review_cutoff_utc": cutoff.isoformat()}
                    if previous and previous["annotation_signature"] != signature:
                        revisions.append({"previous": previous, "updated": entry})
                    state["training_frames"][pixel] = entry
                    if previous is None or previous["annotation_signature"] != signature:
                        ingested.append(entry)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    ignored.append({"review_directory": str(directory), "source_id": identifier,
                                    "reason": str(error)[:500]})
        return ingested, ignored, revisions

    def _replay_selections(self, state):
        selected = deepcopy(self.seeds)
        for entry in state["training_frames"].values():
            item, _ = _load_selected(entry["selection"], self.class_aliases)
            source = item[0]["source"]
            if _source_signature(source) != entry["source_signature"]:
                raise ValueError("Previously accumulated human frame changed outside this boundary snapshot")
            selected.append(deepcopy(entry["selection"]))
        return selected

    @staticmethod
    def _adaptive_signature(value):
        return _sha({key:value[key] for key in ("admission_key","label_state","class_name","exact_crop_pixel_hash")})

    @staticmethod
    def _adaptive_inputs(supplied):
        if supplied is None:return []
        if isinstance(supplied,(str,Path)):supplied=[supplied]
        if not isinstance(supplied,(list,tuple)):raise ValueError("Adaptive samples require local admission/snapshot paths")
        paths=[]
        for item in supplied:
            if isinstance(item,dict):
                path=item.get("manifest_path") or item.get("admission_manifest")
                if not path:raise ValueError("Adaptive input needs an explicit manifest path")
                if item.get("manifest_sha256") and file_hash(path)!=item["manifest_sha256"]:
                    raise ValueError("Supplied adaptive snapshot/manifest hash changed")
            else:path=item
            if not isinstance(path,(str,Path)):raise ValueError("Adaptive input must be a local manifest path")
            paths.append(str(local_path(path)))
        return list(dict.fromkeys(paths))

    def _collect_adaptive(self,state,record,adaptive_samples):
        """Validate admitted crops, coordinator time bounds and held-out locks.

        A class-only user answer never becomes human box ground truth. Source
        and admission hashes are retained, while exact object/label revisions
        deduplicate across snapshots and worker restarts.
        """
        cutoff=_time(record.get("review_cutoff_utc") or record.get("finished_at_utc"))
        capture_end=_time(record.get("timestamp_end_utc") or record.get("finished_at_utc"))
        known=set(state["known_sessions"])|set(record.get("session_ids") or [])|set(record.get("eligible_capture_session_ids") or [])
        history=self._adaptive_capture_history(state,record)
        ingested=[];ignored=[];revisions=[]
        for input_path in self._adaptive_inputs(adaptive_samples):
            try:admissions,watched=_read_admissions([input_path])
            except (OSError,ValueError,KeyError,TypeError) as error:
                ignored.append({"manifest_path":input_path,"reason":str(error)[:500]});continue
            for value,data,path in admissions:
                try:
                    source=value["source_identity"]
                    if source["session_id"] not in known:raise ValueError("Adaptive source session was not observed by the coordinator")
                    if _time(source["timestamp_utc"])>capture_end:raise ValueError("Future adaptive capture cannot enter this boundary")
                    if _time(value["created_at_utc"])>cutoff:raise ValueError("Adaptive admission arrived after the frozen cutoff")
                    capture_round=self._capture_round(source,history)
                    if capture_round is None:raise ValueError("Adaptive source has no unique known capture interval")
                    if (source["session_id"] in self.locked_sessions or value["scene_id"] in self.locked_groups
                            or source["source_frame_sha256"] in self.locked_pixels):
                        raise ValueError("Reserved validation/test source/session/group cannot become adaptive training")
                    if any(p.read_bytes()!=raw for p,raw in watched.items()):raise ValueError("Adaptive admission changed during collection")
                    signature=self._adaptive_signature(value);key=value["object_key"]
                    previous=state["adaptive_samples"].get(key)
                    if previous:
                        if previous["label_state"]=="USER_CLASS_CONFIRMED" and value["label_state"]!="USER_CLASS_CONFIRMED":
                            ignored.append({"manifest_path":str(path),"reason":"user_class_revision_not_downgraded_to_pseudo"});continue
                        if previous["annotation_signature"]==signature:
                            ignored.append({"manifest_path":str(path),"reason":"duplicate_adaptive_object_label"});continue
                        user_upgrade=value["label_state"]=="USER_CLASS_CONFIRMED" and previous["label_state"]!="USER_CLASS_CONFIRMED"
                        if not user_upgrade and _time(value["created_at_utc"])<=_time(previous["created_at_utc"]):
                            raise ValueError("Older or conflicting adaptive revision cannot overwrite a later label")
                    entry={"manifest_path":str(path),"manifest_sha256":file_hash(path),"object_key":key,
                        "admission_key":value["admission_key"],"admission_sample_id":value["sample_id"],
                        "annotation_signature":signature,"label_state":value["label_state"],"class_name":value["class_name"],
                        "label_source":value["label_source"],"verification_status":value["verification_status"],
                        "source_identity":deepcopy(source),"source_frame_sha256":source["source_frame_sha256"],
                        "source_bbox_xyxy":deepcopy(value["source_bbox_xyxy"]),"scene_id":value["scene_id"],
                        "exact_crop_pixel_hash":value["exact_crop_pixel_hash"],"image_sha256":value["image_sha256"],
                        "created_at_utc":value["created_at_utc"],"ingested_round_id":record["round_id"],
                        "capture_round_id":capture_round,"review_cutoff_utc":cutoff.isoformat(),
                        "capture_attribution":next((h.get("capture_attribution","experimental_round") for h in history
                            if h.get("round_id")==capture_round),"experimental_round"),
                        "is_ground_truth":False,"human_bbox_verified":False}
                    if previous:revisions.append({"previous":previous,"updated":entry})
                    state["adaptive_samples"][key]=entry;ingested.append(entry)
                except (OSError,ValueError,KeyError,TypeError) as error:
                    ignored.append({"manifest_path":str(path),"reason":str(error)[:500]})
        return ingested,ignored,revisions

    def _adaptive_replay_paths(self,state):
        paths=[]
        for entry in state["adaptive_samples"].values():
            path=local_path(entry["manifest_path"])
            if file_hash(path)!=entry["manifest_sha256"]:raise ValueError("Previously accumulated adaptive admission changed")
            records,watched=_read_admissions([path])
            if (len(records)!=1 or records[0][0]["object_key"]!=entry["object_key"]
                    or self._adaptive_signature(records[0][0])!=entry["annotation_signature"]
                    or any(p.read_bytes()!=raw for p,raw in watched.items())):
                raise ValueError("Previously accumulated adaptive evidence changed")
            paths.append(str(path))
        return paths

    def run_boundary(self, round_record, frame_reviews, previous_candidate_manifest=None, *, execute=False,
                     validation_callback=None,adaptive_samples=None):
        """Prepare/train at most one isolated batch, then explicitly validate it.

        Validation callback contract: callback(candidate_manifest_path,
        round_record) -> {accepted: bool, reason: str, ...}. Missing/failed or
        regressing validation never updates the accepted runtime candidate.
        """
        if type(execute) is not bool or not isinstance(round_record, dict):
            raise ValueError("Supply a round record and explicit execution boolean")
        if self.adaptive_only_training and frame_reviews:
            raise ValueError("Adaptive-only batches cannot consume manual training frame reviews")
        identifier = round_record.get("round_id")
        if (not isinstance(identifier, str) or not identifier or len(identifier) > 140 or
                any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in identifier)):
            raise ValueError("A stable safe round ID is required")
        record = deepcopy(round_record)
        json.dumps(record, allow_nan=False)
        self.root.mkdir(parents=True, exist_ok=True)
        if not self._mutex.acquire(blocking=False):
            return self._standalone_skip(identifier, "batch_worker_busy")
        lock = self.root / ".batch_worker.lock"
        token = uuid4().hex
        owned = False
        try:
            try:
                _write(lock, {"token": token, "round_id": identifier})
                owned = True
            except FileExistsError:
                return self._standalone_skip(identifier, "another_batch_worker_owns_output")
            state = self._state()
            if identifier in state["outcomes"]:
                result = _read(local_path(state["outcomes"][identifier]))
                return {**result, "idempotent_replay": True}
            self._check_seed_integrity()
            current_sessions = record.get("session_ids") or []
            if not isinstance(current_sessions, list) or any(not isinstance(v, str) or not v for v in current_sessions):
                raise ValueError("Round source-session identities must be strings")
            eligible_sessions = record.get("eligible_capture_session_ids") or []
            if not isinstance(eligible_sessions, list) or any(not isinstance(v, str) or not v for v in eligible_sessions):
                raise ValueError("Known capture sessions must be explicit coordinator metadata")
            state["known_sessions"] = sorted(set(state["known_sessions"]) | set(current_sessions) | set(eligible_sessions))
            state["rounds"].append(record)
            directory = self.root / ("boundary_" + identifier + "_" + uuid4().hex[:10])
            directory.mkdir(exist_ok=False)
            (directory / ".gitignore").write_text("*\n", encoding="utf-8")
            outcome = {"schema_version": VERSION, "round_id": identifier, "started_at_utc": _stamp(),
                "round_record": record, "status": "SKIPPED", "accepted": False, "reason": "no_new_qualified_human_frames",
                "training_started": False, "training_completed": False, "candidate_manifest": None,
                "dataset_directory": None, "prepared_plan": None, "baseline_sha256": self.baseline["sha256"],
                "class_aliases": deepcopy(self.class_aliases),
                "parent_sha256": None, "api_calls": 0, "audit_path": str(directory / "outcome.json")}
            previously_accepted = state["accepted_candidate_manifest"]
            try:
                parent = resolve_training_parent(self.baseline_manifest, previous_candidate_manifest)
                outcome["parent_sha256"] = parent["parent_model_sha256"]
                if record.get("enhanced_sha256") != parent["parent_model_sha256"]:
                    raise ValueError("Training parent must be the enhanced model actually used in this round")
                ingested, ignored, revisions = self._collect(state, record, frame_reviews)
                adaptive_ingested,adaptive_ignored,adaptive_revisions=self._collect_adaptive(state,record,adaptive_samples)
                consumed = set(state["trained_annotation_signatures"])
                adaptive_consumed=set(state["trained_adaptive_signatures"])
                untrained = [entry for entry in state["training_frames"].values()
                             if entry["source_frame_sha256"] + ":" + entry["annotation_signature"] not in consumed]
                adaptive_untrained=[entry for key,entry in state["adaptive_samples"].items()
                    if key+":"+entry["annotation_signature"] not in adaptive_consumed]
                unique_untrained={entry["source_frame_sha256"] for entry in untrained+adaptive_untrained}
                unique_all={entry["source_frame_sha256"] for entry in list(state["training_frames"].values())+list(state["adaptive_samples"].values())}
                outcome.update(newly_confirmed_frames=len(ingested),newly_confirmed_human_frames=len(ingested),
                    new_adaptive_samples=len(adaptive_ingested),new_adaptive_source_frames=len({e["source_frame_sha256"] for e in adaptive_ingested}),
                    untrained_qualified_frames=len(unique_untrained),untrained_human_frames=len(untrained),
                    untrained_adaptive_samples=len(adaptive_untrained),cumulative_training_frames=len(unique_all),
                    cumulative_human_training_frames=len(state["training_frames"]),cumulative_adaptive_samples=len(state["adaptive_samples"]),
                    adaptive_label_counts=dict(Counter(e["label_state"] for e in state["adaptive_samples"].values())),
                    ignored_frames=ignored,revisions=revisions,ignored_adaptive_samples=adaptive_ignored,adaptive_revisions=adaptive_revisions)
                if len(unique_untrained) < self.min_new_frames:
                    legacy=adaptive_samples is None and not state["adaptive_samples"]
                    outcome["reason"] = (("no_new_qualified_human_frames" if not untrained else "insufficient_new_qualified_human_frames") if legacy
                        else "no_new_qualified_training_samples" if not unique_untrained else "insufficient_new_qualified_source_frames")
                else:
                    if state["adaptive_samples"]:
                        export=export_adaptive_dataset(self._replay_selections(state),parent["parent_class_names"],
                            self._adaptive_replay_paths(state),directory/"datasets",consent=True,class_aliases=self.class_aliases,
                            **({'adaptive_only_training':True}if self.adaptive_only_training else{}))
                    else:
                        export = export_reviewed_dataset(self._replay_selections(state), parent["parent_class_names"],
                            output_parent=directory / "datasets", consent=True, class_aliases=self.class_aliases)
                    outcome["dataset_directory"] = export["directory"]
                    prepared = prepare_training(self.baseline_manifest, export["dataset_yaml"], directory / "models",
                        pilot=True, epochs=self.epochs, parent_candidate_manifest=previous_candidate_manifest)
                    outcome.update(status="PREPARED", reason="prepared_only_no_training_executed", prepared_plan=prepared["plan"],
                        model_output_dir=prepared["directory"], split_counts=prepared["split_counts"])
                    if execute:
                        outcome["training_started"] = True
                        trained = execute_training(prepared["directory"])
                        candidate_path = local_path(prepared["directory"]) / "candidate_manifest.json"
                        candidate = _read(candidate_path)
                        resolved = resolve_training_parent(self.baseline_manifest, candidate_path)
                        if (trained.get("training_completed") is not True or candidate.get("training_completed") is not True or
                                candidate.get("parent_model_sha256") != parent["parent_model_sha256"] or
                                resolved["parent_model_sha256"] != candidate.get("candidate_model_sha256")):
                            raise ValueError("Training did not register a valid completed candidate")
                        state["trained_annotation_signatures"] = sorted(consumed | {
                            entry["source_frame_sha256"] + ":" + entry["annotation_signature"] for entry in untrained})
                        state["trained_adaptive_signatures"]=sorted(adaptive_consumed|{
                            entry["object_key"]+":"+entry["annotation_signature"] for entry in adaptive_untrained})
                        outcome.update(status="TRAINED_PENDING_VALIDATION", reason="no_validation_decision_runtime_unchanged",
                            training_completed=True, candidate_manifest=str(candidate_path),
                            candidate_sha256=candidate["candidate_model_sha256"])
                        if validation_callback is not None:
                            try:
                                validation = validation_callback(str(candidate_path), deepcopy(record))
                                if (not isinstance(validation, dict) or type(validation.get("accepted")) is not bool or
                                        not isinstance(validation.get("reason"), str) or not validation["reason"].strip()):
                                    raise ValueError("Validation must provide an explicit accepted boolean and reason")
                                json.dumps(validation, allow_nan=False)
                                outcome["validation"] = validation
                                accepted = validation["accepted"] and validation.get("regression_detected") is not True
                                if accepted and resolve_training_parent(self.baseline_manifest, candidate_path)["parent_model_sha256"] != outcome["candidate_sha256"]:
                                    raise ValueError("Validated candidate changed before acceptance")
                                outcome.update(status="ACCEPTED" if accepted else "REJECTED", accepted=accepted,
                                    reason="validation_reports_regression" if validation.get("regression_detected") is True else validation["reason"])
                                if accepted:
                                    state["accepted_candidate_manifest"] = str(candidate_path)
                            except Exception as error:
                                outcome.update(reason="validation_failed_runtime_unchanged", validation_error=str(error)[:600])
            except Exception as error:
                outcome.update(status="FAILED", accepted=False, reason=type(error).__name__ + ": " + str(error)[:800])
            finally:
                try:
                    verify_baseline(self.baseline_manifest)
                    outcome["baseline_weights_modified"] = False
                except (OSError, ValueError) as error:
                    outcome.update(status="FAILED", accepted=False, baseline_weights_modified=True,
                        reason="immutable_baseline_integrity_failure: " + str(error)[:400])
                    state["accepted_candidate_manifest"] = previously_accepted
                outcome["finished_at_utc"] = _stamp()
                _write(directory / "outcome.json", outcome)
                state["outcomes"][identifier] = str(directory / "outcome.json")
                self._save_state(state)
            return outcome
        except Exception as error:
            # Preflight/state failures are also retained, rather than being
            # mistaken for an empty successful training batch by the runner.
            directory = self.root / ("boundary_" + identifier + "_failed_" + uuid4().hex[:10])
            directory.mkdir(exist_ok=False)
            (directory / ".gitignore").write_text("*\n", encoding="utf-8")
            outcome = {"schema_version": VERSION, "round_id": identifier, "status": "FAILED", "accepted": False,
                "training_started": False, "training_completed": False, "candidate_manifest": None,
                "baseline_sha256": self.baseline["sha256"], "parent_sha256": None, "api_calls": 0,
                "reason": type(error).__name__ + ": " + str(error)[:800], "finished_at_utc": _stamp(),
                "audit_path": str(directory / "outcome.json")}
            _write(directory / "outcome.json", outcome)
            return outcome
        finally:
            if owned and lock.exists() and _read(lock).get("token") == token:
                lock.unlink()
            self._mutex.release()
