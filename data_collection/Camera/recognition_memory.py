"""Private, metadata-first recognition memory and explicitly consented datasets.

AI labels remain fallible PSEUDO_LABEL records.  Human correction is versioned,
and similarity retrieval is a suggestion rather than proof of object identity.
No network, model loading, image persistence, or training happens on import.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import threading
from urllib.parse import quote
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
else:
    from ai_pose_paths import local_path


SCHEMA_VERSION = "recognition_memory_v1"
VERIFIED_STATUSES = frozenset(("USER_CONFIRMED", "HUMAN_VERIFIED"))
LOCAL_QUESTION_CONTRACT = "local_question_fallback_v1"
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")


def _utc(value=None):
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("Timestamps must include their UTC offset")
    return value.astimezone(timezone.utc)


def _iso(value=None):
    return _utc(value).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _name(value, kind="identifier"):
    if not isinstance(value, str) or not _SAFE_NAME.fullmatch(value) or value in (".", ".."):
        raise ValueError(f"Invalid {kind}; use 1-80 letters, digits, dot, dash or underscore")
    return value


def _json(value):
    """Reject arrays/bytes and NaN: memory must never accidentally contain pixels."""
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Memory metadata must be finite JSON; images/bytes are not metadata") from error


def _copy(value):
    return json.loads(_json(value))


def _label(value):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 120:
        raise ValueError("A corrected class must contain 1-120 characters")
    return value.strip()


def _inside(path, directory):
    raw, root = Path(path), local_path(directory)
    # Refuse symlink/junction indirection within the owned subtree, even when
    # it happens to point to another file inside that same subtree.
    cursor = raw
    while cursor != root and root in cursor.parents:
        if cursor.is_symlink() or (hasattr(cursor, "is_junction") and cursor.is_junction()):
            raise ValueError("Symlinked private storage paths are not supported")
        cursor = cursor.parent
    resolved = local_path(raw)
    if resolved == root or root not in resolved.parents:
        raise ValueError("Path must stay inside the intended private directory")
    return resolved


def _vector(values):
    if not isinstance(values, (list, tuple)) or not values:
        return None
    if any(isinstance(value, bool) or not isinstance(value, (float, int)) or
           not math.isfinite(value) for value in values):
        return None
    return tuple(float(value) for value in values)


def _similarity(first, second):
    """Require the same descriptor version and all available descriptor parts."""
    if not isinstance(first, dict) or not isinstance(second, dict):
        return None
    version = first.get("version") or first.get("descriptor_version")
    if not version or version != (second.get("version") or second.get("descriptor_version")):
        return None
    scores = []
    for key in ("histogram", "thumbnail", "mean_bgr", "vector", "embedding"):
        a, b = _vector(first.get(key)), _vector(second.get(key))
        if a is None and b is None:
            continue
        if a is None or b is None or len(a) != len(b):
            return None
        if key == "histogram":
            norm = math.sqrt(sum(v*v for v in a) * sum(v*v for v in b))
            score = sum(x*y for x, y in zip(a, b)) / norm if norm else (1. if a == b else 0.)
        else:
            score = 1. - math.sqrt(sum((x-y)**2 for x, y in zip(a, b)) / len(a))
        scores.append(max(0., min(1., score)))
    return min(scores) if scores else None


def validate_local_question_candidate(raw):
    """Validate a local object question without inventing any AI evidence."""
    if (not isinstance(raw, dict) or raw.get("origin") != "local_question_fallback"
            or raw.get("local_question_contract") != LOCAL_QUESTION_CONTRACT
            or raw.get("source_kind") != "local_detection" or raw.get("scope") != "object"
            or raw.get("ai_result") is not None or raw.get("ai") is not None
            or raw.get("object_class") is not None):
        raise ValueError("A distinct unconfirmed local object contract is required")
    source = raw.get("source") or {}
    for name in ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256"):
        if source.get(name) != raw.get(name):raise ValueError("Local source identity mismatch")
    if (type(source.get("frame_id")) is not int or source["frame_id"] < 0
            or not all(isinstance(source.get(k), str) and 0 < len(source[k]) <= 160 for k in ("session_id", "sample_id", "request_id"))
            or not isinstance(source.get("model"),str) or not 0 < len(source["model"]) <= 4096
            or not source["request_id"].startswith("local_question_")
            or not isinstance(source.get("source_frame_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", source["source_frame_sha256"]) is None
            or not all(isinstance(raw.get(k), str) and raw[k] for k in ("track_id", "generation"))):
        raise ValueError("Complete local track and source identity required")
    _utc(source.get("timestamp_utc"))
    box = raw.get("source_bbox_xyxy")
    if (not isinstance(box, list) or len(box) != 4
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in box)
            or not 0 <= box[0] < box[2] or not 0 <= box[1] < box[3]
            or raw.get("target_bbox_xyxy") != box):
        raise ValueError("An exact unverified local source box is required")
    local = raw.get("local_result") or {}
    if (local.get("status") != "detected" or not isinstance(local.get("class_name"), str)
            or not local["class_name"].strip() or len(local["class_name"]) > 100
            or type(local.get("confidence")) not in (int, float)
            or not math.isfinite(local["confidence"]) or not 0 <= local["confidence"] <= 1
            or local.get("bbox_xyxy") != box or not isinstance(local.get("model_name"), str)
            or not local["model_name"]):
        raise ValueError("The original local detection must be retained")
    return True


class RecognitionMemory:
    """A SQLite store scoped to one user. Opening a disabled store creates nothing.

    `root` is the parent directory, not a shared database: each user receives
    `root/users/<user_id>/recognition_memory.sqlite3`.  Images are created only by
    `save_training_sample(..., consent=True)`; cloud consent is unrelated.
    """
    def __init__(self, root, user_id="local", enabled=True, retention_days=30, *,
                 write_timeout_seconds=30.):
        if isinstance(retention_days, bool) or not math.isfinite(float(retention_days)) or retention_days <= 0:
            raise ValueError("retention_days must be finite and positive")
        self.root = local_path(root)
        self.user_id = _name(user_id, "user ID")
        self.enabled = bool(enabled)
        self.retention_days = float(retention_days)
        if (isinstance(write_timeout_seconds, bool) or not isinstance(write_timeout_seconds, (float, int)) or
                not math.isfinite(write_timeout_seconds) or write_timeout_seconds < 0):
            raise ValueError("write_timeout_seconds must be finite and nonnegative")
        self.write_timeout_seconds = float(write_timeout_seconds)
        self.directory = _inside(self.root / "users" / self.user_id, self.root)
        self.database_path = self.directory / "recognition_memory.sqlite3"
        self.samples_directory = self.directory / "training_samples"
        self._lock = threading.RLock()

    @contextmanager
    def _db(self):
        if not self.enabled:
            raise RuntimeError("Recognition memory is disabled")
        with self._lock:
            # Resolve again so an externally introduced symlink cannot redirect
            # an already-created store or its image directory on later writes.
            _inside(self.directory, self.root)
            _inside(self.database_path, self.directory)
            self.directory.mkdir(parents=True, exist_ok=True)
            ignored = self.directory / ".gitignore"
            if not ignored.exists():
                try:
                    with ignored.open("x", encoding="utf-8") as stream:
                        stream.write("*\n")
                except FileExistsError:
                    pass
            db = sqlite3.connect(str(self.database_path), timeout=self.write_timeout_seconds)
            db.row_factory = sqlite3.Row
            try:
                db.execute(f"PRAGMA busy_timeout={int(self.write_timeout_seconds*1000)}")
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS records (
                        id TEXT PRIMARY KEY, created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL, status TEXT NOT NULL,
                        object_class TEXT, scene_id TEXT, session_id TEXT,
                        track_id TEXT, revision INTEGER NOT NULL,
                        payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS records_status ON records(status, updated_at);
                    CREATE TABLE IF NOT EXISTS corrections (
                        id INTEGER PRIMARY KEY AUTOINCREMENT, record_id TEXT NOT NULL,
                        timestamp_utc TEXT NOT NULL, revision INTEGER NOT NULL,
                        payload TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS corrections_record ON corrections(record_id,id);
                    CREATE TABLE IF NOT EXISTS training_samples (
                        id TEXT PRIMARY KEY, record_id TEXT NOT NULL,
                        created_at TEXT NOT NULL, valid INTEGER NOT NULL,
                        payload TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS scene_review_imports (
                        import_key TEXT PRIMARY KEY, record_id TEXT NOT NULL,
                        source_key TEXT NOT NULL, imported_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS box_review_imports (
                        import_key TEXT PRIMARY KEY, record_id TEXT NOT NULL,
                        source_key TEXT NOT NULL, imported_at TEXT NOT NULL
                    );
                """)
                with db:
                    # Serialize read-modify-write revisions across processes as
                    # well as instances; no lost concurrent corrections.
                    db.execute("BEGIN IMMEDIATE")
                    yield db
            finally:
                db.close()

    @staticmethod
    def _decode(row):
        return json.loads(row["payload"]) if row else None

    def add_candidate(self, record, *, import_key=None):
        """Store an AI pseudo-label; optional import_key makes replay atomic.

        Import idempotence lives in the same existing records transaction, so
        retries/restarts do not duplicate or overwrite a user-corrected label.
        No image/training permission is implied by an import key.
        """
        return self._add_candidate(record, import_key=import_key)

    def add_local_candidate(self, record, *, import_key=None):
        """Metadata-only LOCAL_CANDIDATE; never a pseudo AI label or training consent."""
        validate_local_question_candidate(record)
        return self._add_candidate(record, import_key=import_key, local_candidate=True)

    def _add_candidate(self, record, *, import_key=None, local_candidate=False):
        if not self.enabled:
            return None
        if import_key is not None and (not isinstance(import_key,str) or
                not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}",import_key)):
            raise ValueError("Candidate import key must be a bounded safe identifier")
        raw = _copy(record)
        if not isinstance(raw, dict):
            raise ValueError("A memory record must be an object")
        ai = raw.get("ai_result") or raw.get("ai") or {}
        if not isinstance(ai, dict):
            ai = {}
        now, identifier = _iso(), uuid4().hex
        value = deepcopy(raw)
        value.update(schema_version=SCHEMA_VERSION, record_id=identifier, id=identifier,
                     user_id=self.user_id, created_at=now, updated_at=now,
                     label_source="AI", verification_status="PSEUDO_LABEL",
                     status="PSEUDO_LABEL", revision=1, valid=True,
                     object_class=ai.get("object_class") or raw.get("object_class"),
                     original_evidence=raw, bbox_verified=False)
        if local_candidate:
            value.update(label_source="Local", verification_status="LOCAL_CANDIDATE", status="LOCAL_CANDIDATE",
                         object_class=None, ai_result=None, training_eligible=False,
                         training_image_consent=False, training_sample_saved=False, training_started=False)
        value["visual_features"] = raw.get("visual_features") or raw.get("features") or {}
        if import_key is not None:
            value["candidate_import_key"] = import_key
        if raw.get("taxonomy_version"):
            if __package__:
                from .camera_object_taxonomy import normalize_evidence
            else:
                from camera_object_taxonomy import normalize_evidence
            projection = normalize_evidence(value.get("object_class"), version=raw["taxonomy_version"])
            value.update(raw_ai_object_class=value.get("object_class"), object_class=projection["canonical_class"],
                         canonical_class=projection["canonical_class"], label_zh=projection["label_zh"],
                         taxonomy_mapping=projection)
        with self._db() as db:
            if import_key is not None:
                existing=db.execute("SELECT id FROM records WHERE json_extract(payload,'$.candidate_import_key')=? LIMIT 1",
                                    (import_key,)).fetchone()
                if existing is not None:
                    return existing["id"]
            db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)",
                       (identifier, now, now, value["verification_status"], value.get("object_class"),
                        str(value.get("scene_id") or ""), str(value.get("session_id") or ""),
                        str(value.get("track_id") or ""), 1, _json(value)))
        return identifier

    def get(self, record_id):
        if not self.enabled:
            return None
        _name(record_id, "record ID")
        with self._db() as db:
            value = self._decode(db.execute("SELECT payload FROM records WHERE id=?", (record_id,)).fetchone())
            if value is not None:
                value["corrections"] = [json.loads(row[0]) for row in db.execute(
                    "SELECT payload FROM corrections WHERE record_id=? ORDER BY revision", (record_id,))]
            return value

    def import_scene_review(self, directory, taxonomy=None):
        """Import explicit human class answers as metadata, never AI ground truth.

        Model-union candidate boxes remain unverified. No training images are
        copied and no model is trained. Source pixels are read only to validate
        provenance and calculate the existing local appearance descriptor.
        """
        if not self.enabled:
            raise RuntimeError("Recognition memory is disabled")
        if __package__:
            from . import camera_object_taxonomy as default_taxonomy
            from .verification_scene_review import _read_review, _source_pixels
            from .verification_engine import extract_visual_features
        else:
            import camera_object_taxonomy as default_taxonomy
            from verification_scene_review import _read_review, _source_pixels
            from verification_engine import extract_visual_features
        mapper = default_taxonomy if taxonomy is None or isinstance(taxonomy,str) else taxonomy
        version = taxonomy if isinstance(taxonomy,str) else mapper.TAXONOMY_VERSION
        directory, review = _read_review(directory)
        label_bytes = (directory / "human_labels.json").read_bytes()
        labels = json.loads(label_bytes)
        if (review.get("schema_version") != "verification_scene_review_v1" or
                labels.get("schema_version") != "verification_scene_review_v1" or
                not isinstance(labels.get("labels"),dict)):
            raise ValueError("A supported, explicitly human-labelled scene review is required")
        sources = {item["source_id"]:item for item in review.get("sources",[])}
        candidates = {item["candidate_id"]:item for item in review.get("candidates",[])}
        if len(sources) != len(review.get("sources",[])) or len(candidates) != len(review.get("candidates",[])):
            raise ValueError("Scene review identities must be unique")
        prepared, skipped, pixels = [], [], {}
        for candidate_id, label in labels["labels"].items():
            candidate = candidates.get(candidate_id)
            source = sources.get(candidate.get("source_id")) if isinstance(candidate,dict) else None
            if not isinstance(label,dict) or source is None or label.get("source") != "human":
                raise ValueError("Only explicit human answers for existing source candidates may be imported")
            reviewer = label.get("reviewer")
            if not isinstance(reviewer,str) or not reviewer.strip() or len(reviewer) > 120:
                raise ValueError("Imported labels must identify their human reviewer")
            reviewed_at = _iso(label.get("reviewed_at_utc"))
            if (not label.get("reviewed_at_utc") or
                    label.get("source_image_sha256") != source.get("image_sha256") or
                    label.get("source_frame_sha256") != source.get("source_frame_sha256") or
                    label.get("bbox_xyxy") != candidate.get("bbox_xyxy")):
                raise ValueError("Human label provenance does not match the frozen source candidate")
            source_id = source["source_id"]
            if source_id not in pixels:
                image = _source_pixels(directory,source)
                if (image.shape[1],image.shape[0]) != (source.get("frame_width"),source.get("frame_height")):
                    raise ValueError("Source image dimensions do not match the review")
                pixels[source_id] = image
            image = pixels[source_id]
            box = self._box(label["bbox_xyxy"],image.shape[1],image.shape[0])
            original_name = _label(label.get("object_name") or label.get("label"))
            evidence = mapper.normalize_evidence(original_name,version=version)
            canonical = evidence.get("canonical_class")
            if canonical in (None,"uncertain","unknown","no_object"):
                skipped.append({"candidate_id":candidate_id,"reason":"uncertain_or_negative_answer",
                                "original_user_name":original_name})
                continue
            canonical = _label(canonical)
            session = str(source.get("session_id") or "").strip()
            if not session:
                raise ValueError("Imported corrections require the original source session")
            source_key = hashlib.sha256(_json({"source_frame_sha256":source["source_frame_sha256"],
                "session_id":session,"candidate_id":candidate_id,"bbox_xyxy":box}).encode()).hexdigest()
            label_hash = hashlib.sha256(_json(label).encode()).hexdigest()
            import_key = hashlib.sha256(_json({"source_key":source_key,"label_hash":label_hash,
                "canonical_class":canonical,"taxonomy_version":version}).encode()).hexdigest()
            # Class answers alone never certify a model-generated box or all
            # visible objects. Only the explicit manual-box workflow can do so.
            manually_reviewed = (candidate.get("origin") == "human_added_object" and
                source.get("manual_ground_truth_complete") is True and bool(source.get("completeness_reviewer")) and
                bool(source.get("completeness_confirmed_at_utc")) and any(
                    item.get("source") == "human_drawn" and bool(item.get("reviewer")) and
                    item.get("bbox_xyxy") == box and
                    mapper.canonical_class(item.get("class_name"),version=version) == canonical
                    for item in source.get("ground_truth_objects",[]) if isinstance(item,dict)))
            x1,y1,x2,y2 = box
            features = extract_visual_features(image[math.floor(y1):math.ceil(y2),math.floor(x1):math.ceil(x2)])
            now, identifier = _iso(),uuid4().hex
            provenance = {key:deepcopy(source.get(key)) for key in ("source_id","session_id","frame_id","sample_id",
                "timestamp_utc","source_frame_sha256","image_sha256","frame_width","frame_height")}
            record = {"schema_version":SCHEMA_VERSION,"record_id":identifier,"id":identifier,"user_id":self.user_id,
                "created_at":now,"updated_at":now,"label_source":"User","verification_status":"USER_CONFIRMED",
                "status":"USER_CONFIRMED","revision":1,"valid":True,"object_class":canonical,
                "canonical_class":canonical,"original_user_name":original_name,"label_zh":evidence.get("label_zh"),
                "taxonomy_version":version,"taxonomy_mapping":evidence,"bbox_verified":bool(manually_reviewed),
                "annotation_complete":bool(manually_reviewed),"training_sample_saved":False,"training_started":False,
                "session_id":session,"scene_id":str(source.get("scene_id") or session),
                "track_id":"review_"+source_key[:40],"track_identity_source":"review_candidate_not_live_physical_track",
                "frame_id":source.get("frame_id"),"sample_id":source.get("sample_id"),"timestamp_utc":source.get("timestamp_utc"),
                "source_frame_sha256":source["source_frame_sha256"],"target_bbox_xyxy":box,"visual_features":features,
                "human_reviewed_at_utc":reviewed_at,"candidate_id":candidate_id,"source_id":source_id,
                "import_key":import_key,"source_key":source_key,"source_label_sha256":label_hash,
                "source_review_directory":str(directory),"source_human_labels_sha256":hashlib.sha256(label_bytes).hexdigest(),
                "original_evidence":{"human_label":deepcopy(label),"candidate":deepcopy(candidate),"source":provenance},
                "inference_reason":"explicit_human_scene_class_answer","is_ai_pseudo_label":False}
            prepared.append((import_key,source_key,record,reviewer))
        imported,duplicates = [],[]
        if prepared:
            with self._db() as db:
                for import_key,source_key,record,reviewer in prepared:
                    existing = db.execute("SELECT i.record_id FROM scene_review_imports i JOIN records r ON r.id=i.record_id WHERE import_key=?",(import_key,)).fetchone()
                    if existing:
                        duplicates.append({"candidate_id":record["candidate_id"],"record_id":existing["record_id"]})
                        continue
                    db.execute("DELETE FROM scene_review_imports WHERE import_key=?",(import_key,))
                    db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)",(record["id"],record["created_at"],record["updated_at"],
                        record["status"],record["object_class"],record["scene_id"],record["session_id"],record["track_id"],1,_json(record)))
                    audit = {"timestamp_utc":record["created_at"],"reviewer":reviewer,"revision":1,"object_class":record["object_class"],
                        "original_user_name":record["original_user_name"],"verification_status":"USER_CONFIRMED",
                        "kind":"human_scene_review_import","bbox_verified":record["bbox_verified"],"taxonomy_version":version}
                    db.execute("INSERT INTO corrections(record_id,timestamp_utc,revision,payload) VALUES(?,?,?,?)",
                        (record["id"],record["created_at"],1,_json(audit)))
                    db.execute("INSERT INTO scene_review_imports VALUES(?,?,?,?)",(import_key,record["id"],source_key,record["created_at"]))
                    imported.append({"candidate_id":record["candidate_id"],"record_id":record["id"],"canonical_class":record["object_class"],
                        "label_zh":record["label_zh"],"bbox_verified":record["bbox_verified"]})
        return {"schema_version":"scene_review_memory_import_v1","user_id":self.user_id,"taxonomy_version":version,
            "database_path":str(self.database_path),"imported":imported,"duplicates":duplicates,"skipped":skipped,
            "imported_count":len(imported),"duplicate_count":len(duplicates),"source_frame_count":len(pixels),
            "images_saved":False,"training_started":False,"model_weights_modified":False,
            "reuse_policy":"same_session_and_live_track_continuity_only; appearance matches are suggestions"}

    def import_box_review(self, directory, taxonomy=None):
        """Import explicitly reviewed boxes as private metadata, never training.

        Only complete, integrity-checked sources with individually human-reviewed
        visible boxes qualify. Unresolved regions remain in provenance and block
        training eligibility. Suspicious duplicate boxes quarantine their source.
        Edited annotations append new evidence rather than overwriting history.
        """
        if not self.enabled:
            raise RuntimeError("Recognition memory is disabled")
        if __package__:
            from . import camera_object_taxonomy as default_taxonomy
            from .verification_box_audit import audit_box_review
            from .verification_scene_review import _source_pixels
            from .verification_engine import extract_visual_features
        else:
            import camera_object_taxonomy as default_taxonomy
            from verification_box_audit import audit_box_review
            from verification_scene_review import _source_pixels
            from verification_engine import extract_visual_features
        mapper = default_taxonomy if taxonomy is None or isinstance(taxonomy, str) else taxonomy
        version = taxonomy if isinstance(taxonomy, str) else mapper.TAXONOMY_VERSION
        mapper.taxonomy_definition(version=version)  # Validate before opening storage.
        directory = local_path(directory)
        raw = (directory / "independent_ground_truth.json").read_bytes()
        review = json.loads(raw)
        if (review.get("schema_version") != "independent_object_ground_truth_v1" or
                review.get("purpose") != "training_box_review" or
                review.get("taxonomy_version") != version or
                review.get("eligible_for_independent_test_evaluation") is not False):
            raise ValueError("A supported training-box review with the matching taxonomy is required")
        sources = review.get("sources")
        if not isinstance(sources, list) or not sources or any(not isinstance(s, dict) for s in sources):
            raise ValueError("Box review sources must be nonempty objects")
        ids = [s.get("source_id") for s in sources]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Box review source IDs must be distinct")
        if any(not isinstance(s.get("objects"), list) or
               any(not isinstance(o, dict) for o in s["objects"]) for s in sources):
            raise ValueError("Box review objects must be lists of annotation objects")
        review_sha = hashlib.sha256(raw).hexdigest()
        audit = audit_box_review(directory)
        if audit.get("schema_version") != "verification_box_audit_v1" or audit.get("review_sha256") != review_sha:
            raise ValueError("Box audit does not match this exact annotation revision")
        by_source = {s["source_id"]: s for s in audit.get("sources", [])}
        if set(by_source) != set(ids):
            raise ValueError("Box audit omitted source identities")
        prepared, skipped, source_reports, reconciled_sources = [], [], [], []
        for source in sources:
            source_id = source["source_id"]
            checked = by_source[source_id]
            source_reports.append(deepcopy(checked))
            if checked.get("metadata_import_eligible") is not True:
                skipped.append({"source_id": source_id, "reason": "source_quality_gate",
                                "issues": deepcopy(checked.get("issues", []))})
                continue
            if source.get("complete") is not True:
                raise ValueError("An eligible frame must have explicit human completeness confirmation")
            reviewer = source.get("completeness_reviewer")
            if not isinstance(reviewer, str) or not reviewer.strip() or reviewer == "pending_human_box_review":
                raise ValueError("Completeness confirmation must identify a human reviewer")
            completed_at = _utc(source.get("completeness_at_utc")) if source.get("completeness_at_utc") else None
            if completed_at is None:
                raise ValueError("Completeness confirmation requires a timestamp")
            image = _source_pixels(directory, source)
            if (image.shape[1], image.shape[0]) != (source.get("frame_width"), source.get("frame_height")):
                raise ValueError("Source dimensions disagree with the original image")
            session = source.get("session_id")
            if not isinstance(session, str) or not session.strip():
                raise ValueError("Reviewed boxes require their original source session")
            objects = source.get("objects")
            if not isinstance(objects, list) or any(not isinstance(o, dict) for o in objects):
                raise ValueError("Reviewed objects must be a list")
            object_ids = [o.get("object_id") for o in objects]
            if any(not isinstance(i, str) or not i for i in object_ids) or len(set(object_ids)) != len(object_ids):
                raise ValueError("Reviewed object IDs must be distinct within a source")
            reconciled_sources.append({"source_id": source_id, "session_id": session,
                "source_frame_sha256": source["source_frame_sha256"], "object_ids": set(object_ids),
                "completed_at": completed_at, "reviewer": reviewer})
            unresolved = [deepcopy(o) for o in objects if o.get("visibility") in ("uncertain", "occluded")]
            annotation_complete = checked.get("training_export_eligible") is True and not unresolved
            for obj in objects:
                if obj.get("visibility") != "visible":
                    skipped.append({"source_id": source_id, "object_id": obj["object_id"],
                                    "reason": "nonvisible_or_negative_annotation", "visibility": obj.get("visibility")})
                    continue
                obj_reviewer = obj.get("reviewer")
                reviewed_at = _utc(obj["bbox_reviewed_at_utc"]) if obj.get("bbox_reviewed_at_utc") else None
                updated_at = _utc(obj["updated_at_utc"]) if obj.get("updated_at_utc") else None
                # Older GUI versions stamped frame confirmation immediately
                # before stamping each box in the same human action. Accept
                # only that subsecond ordering, never an edit after completion.
                review_order_valid = (reviewed_at is not None and (reviewed_at <= completed_at or
                    (obj_reviewer == reviewer and 0 < (reviewed_at-completed_at).total_seconds() <= 1)))
                if (obj.get("bbox_reviewed") is not True or not isinstance(obj_reviewer, str) or
                        not obj_reviewer.strip() or obj_reviewer == "pending_human_box_review" or
                        updated_at is None or not review_order_valid or updated_at > reviewed_at or updated_at > completed_at):
                    raise ValueError("Visible boxes need final human review after editing and before frame confirmation")
                if obj.get("taxonomy_version", version) != version:
                    raise ValueError("Mixed object taxonomy revisions are not supported")
                original_name = _label(obj.get("class_name"))
                projection = mapper.normalize_evidence(original_name, version=version)
                canonical = projection.get("canonical_class")
                if canonical in (None, "unknown", "uncertain", "no_object"):
                    raise ValueError("Visible boxes require a real human-specified object class")
                box = self._box(obj.get("bbox_xyxy"), image.shape[1], image.shape[0])
                source_key = hashlib.sha256(_json({"session_id": session, "source_id": source_id,
                    "source_frame_sha256": source["source_frame_sha256"], "object_id": obj["object_id"]}).encode()).hexdigest()
                evidence = {"object": deepcopy(obj), "source": {k: deepcopy(source.get(k)) for k in
                    ("source_id", "session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256",
                     "image_sha256", "frame_width", "frame_height", "complete", "completeness_reviewer", "completeness_at_utc")},
                    "unresolved_regions": unresolved, "source_training_export_eligible": annotation_complete}
                import_key = hashlib.sha256(_json({"source_key": source_key, "evidence": evidence,
                    "taxonomy_version": version, "canonical_class": canonical}).encode()).hexdigest()
                x1, y1, x2, y2 = box
                now, identifier = _iso(), uuid4().hex
                record = {"schema_version": SCHEMA_VERSION, "record_id": identifier, "id": identifier,
                    "user_id": self.user_id, "created_at": now, "updated_at": now, "label_source": "User",
                    "verification_status": "USER_CONFIRMED", "status": "USER_CONFIRMED", "revision": 1, "valid": True,
                    "object_class": _label(canonical), "canonical_class": canonical, "original_user_name": original_name,
                    "label_zh": projection.get("label_zh"), "taxonomy_version": version, "taxonomy_mapping": projection,
                    "bbox_verified": True, "annotation_complete": annotation_complete,
                    "training_export_eligible": annotation_complete, "training_sample_saved": False, "training_started": False,
                    "session_id": session, "scene_id": str(source.get("scene_id") or session),
                    "track_id": "box_review_" + source_key[:36], "track_identity_source": "review_box_not_live_physical_track",
                    "frame_id": source.get("frame_id"), "sample_id": source.get("sample_id"),
                    "timestamp_utc": source.get("timestamp_utc"), "source_frame_sha256": source["source_frame_sha256"],
                    "target_bbox_xyxy": box, "visual_features": extract_visual_features(image[math.floor(y1):math.ceil(y2), math.floor(x1):math.ceil(x2)]),
                    "human_reviewed_at_utc": _iso(reviewed_at), "source_id": source_id, "object_id": obj["object_id"],
                    "source_review_directory": str(directory), "source_review_sha256": review_sha,
                    "import_key": import_key, "source_key": source_key, "original_evidence": evidence,
                    "inference_reason": "explicit_human_training_box_review", "is_ai_pseudo_label": False}
                prepared.append(record)
        # Recheck after reading images/auditing, so concurrent GUI edits cannot be
        # imported under a different review hash. Nothing has been written yet.
        if (directory / "independent_ground_truth.json").read_bytes() != raw:
            raise ValueError("Annotation changed during import; finish editing before retrying")
        imported, duplicates, superseded, removed = [], [], [], []
        if prepared or (reconciled_sources and self.database_path.is_file()):
            with self._db() as db:
                for record in prepared:
                    existing = db.execute("SELECT i.record_id FROM box_review_imports i JOIN records r ON r.id=i.record_id WHERE import_key=?",
                                          (record["import_key"],)).fetchone()
                    if existing:
                        duplicates.append({"source_id": record["source_id"], "object_id": record["object_id"], "record_id": existing["record_id"]})
                        continue
                    previous = db.execute("SELECT r.id,r.payload FROM box_review_imports i JOIN records r ON r.id=i.record_id WHERE i.source_key=?",
                                          (record["source_key"],)).fetchall()
                    if any(_utc(json.loads(row["payload"])["original_evidence"]["source"]["completeness_at_utc"]) >
                           _utc(record["original_evidence"]["source"]["completeness_at_utc"]) for row in previous):
                        skipped.append({"source_id": record["source_id"], "object_id": record["object_id"],
                                        "reason": "older_annotation_than_existing_human_review"})
                        continue
                    record["supersedes_record_ids"] = [row["id"] for row in previous]
                    for row in previous:
                        old = json.loads(row["payload"])
                        if old.get("valid"):
                            old.update(valid=False, invalidation_reason="new_human_box_review_revision", superseded_by=record["id"])
                            db.execute("UPDATE records SET payload=? WHERE id=?", (_json(old), row["id"]))
                            self._invalidate_samples(db, row["id"], "new_human_box_review_revision")
                            superseded.append(row["id"])
                    db.execute("DELETE FROM box_review_imports WHERE import_key=?", (record["import_key"],))
                    db.execute("INSERT INTO records VALUES(?,?,?,?,?,?,?,?,?,?)", (record["id"], record["created_at"], record["updated_at"],
                        record["status"], record["object_class"], record["scene_id"], record["session_id"], record["track_id"], 1, _json(record)))
                    db.execute("INSERT INTO box_review_imports VALUES(?,?,?,?)", (record["import_key"], record["id"], record["source_key"], record["created_at"]))
                    db.execute("INSERT INTO corrections(record_id,timestamp_utc,revision,payload) VALUES(?,?,?,?)", (record["id"], record["created_at"], 1,
                        _json({"kind": "human_box_review_import", "reviewer": record["original_evidence"]["object"]["reviewer"],
                               "object_class": record["object_class"], "source_review_sha256": review_sha, "bbox_verified": True})))
                    imported.append({"source_id": record["source_id"], "object_id": record["object_id"], "record_id": record["id"],
                        "canonical_class": record["object_class"], "bbox_verified": True, "annotation_complete": record["annotation_complete"]})
                # An explicit deletion becomes meaningful only after this exact
                # source has been confirmed complete again. Never reconcile an
                # incomplete/corrupt review, another review directory, or the
                # older scene-class imports that did not verify geometry.
                for source in reconciled_sources:
                    rows = db.execute("SELECT DISTINCT r.id,r.payload FROM box_review_imports i JOIN records r ON r.id=i.record_id WHERE r.session_id=?",
                                      (source["session_id"],)).fetchall()
                    for row in rows:
                        old = json.loads(row["payload"])
                        if (not old.get("valid") or old.get("source_review_directory") != str(directory) or
                                old.get("source_id") != source["source_id"] or
                                old.get("source_frame_sha256") != source["source_frame_sha256"] or
                                old.get("object_id") in source["object_ids"] or
                                _utc(old["original_evidence"]["source"]["completeness_at_utc"]) > source["completed_at"]):
                            continue
                        now, revision = _iso(), old["revision"] + 1
                        change = {"kind": "human_box_review_object_deleted", "reviewer": source["reviewer"],
                            "timestamp_utc": now, "revision": revision, "source_review_sha256": review_sha,
                            "source_confirmed_at_utc": _iso(source["completed_at"]), "object_id": old["object_id"],
                            "previous_class": old.get("object_class"), "valid": False}
                        old.update(valid=False, revision=revision, updated_at=now,
                            invalidation_reason="object_deleted_from_complete_human_box_review")
                        old.setdefault("box_review_withdrawals", []).append(deepcopy(change))
                        db.execute("UPDATE records SET updated_at=?,revision=?,payload=? WHERE id=?",
                                   (now, revision, _json(old), row["id"]))
                        db.execute("INSERT INTO corrections(record_id,timestamp_utc,revision,payload) VALUES(?,?,?,?)",
                                   (row["id"], now, revision, _json(change)))
                        self._invalidate_samples(db, row["id"], "object_deleted_from_complete_human_box_review")
                        removed.append(row["id"])
        return {"schema_version": "box_review_memory_import_v1", "user_id": self.user_id, "taxonomy_version": version,
            "database_path": str(self.database_path), "source_review_sha256": review_sha, "source_reports": source_reports,
            "imported": imported, "duplicates": duplicates, "skipped": skipped, "superseded_record_ids": superseded,
            "removed_object_record_ids": removed,
            "imported_count": len(imported), "duplicate_count": len(duplicates), "images_saved": False,
            "training_started": False, "model_weights_modified": False,
            "reuse_policy": "same_session_and_live_track_continuity_only; appearance matches are suggestions"}

    def list_records(self, status=None, limit=100):
        if not self.enabled:
            return []
        if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        with self._db() as db:
            if status is None:
                rows = db.execute("SELECT payload FROM records ORDER BY updated_at DESC, "
                                  "(SELECT COALESCE(MAX(c.id),0) FROM corrections c WHERE c.record_id=records.id) DESC, "
                                  "rowid DESC LIMIT ?", (limit,))
            else:
                rows = db.execute("SELECT payload FROM records WHERE status=? ORDER BY updated_at DESC, "
                                  "(SELECT COALESCE(MAX(c.id),0) FROM corrections c WHERE c.record_id=records.id) DESC, "
                                  "rowid DESC LIMIT ?",
                                  (str(status), limit))
            return [self._decode(row) for row in rows]

    def correct(self, record_id, object_class, *, reviewer="user", human_verified=False,
                bbox_verified=False, taxonomy_version=None, expected_revision=None,
                expected_record_fingerprint=None, confirmation_context=None):
        _name(record_id, "record ID")
        label = _label(object_class)
        if not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer) > 120:
            raise ValueError("reviewer must identify the local reviewer")
        if expected_revision is not None and (type(expected_revision) is not int or expected_revision < 1):
            raise ValueError("expected_revision must be a positive integer")
        if expected_record_fingerprint is not None and (not isinstance(expected_record_fingerprint,str) or
                not re.fullmatch(r"[0-9a-f]{64}",expected_record_fingerprint)):
            raise ValueError("expected_record_fingerprint must be a SHA256 digest")
        context = _copy(confirmation_context) if confirmation_context is not None else None
        if context is not None and (not isinstance(context,dict) or len(_json(context)) > 8192):
            raise ValueError("confirmation_context must contain bounded metadata")
        with self._db() as db:
            value = self._decode(db.execute("SELECT payload FROM records WHERE id=?", (record_id,)).fetchone())
            if value is None:
                raise KeyError(record_id)
            # Check and write inside the SAME existing transaction. A delayed
            # answer must not revise a different or already-corrected record.
            if expected_revision is not None and value.get("revision") != expected_revision:
                raise ValueError("Memory record revision changed")
            if expected_record_fingerprint is not None:
                frozen = {key:item for key,item in value.items() if key != "corrections"}
                fingerprint = hashlib.sha256(json.dumps(frozen,ensure_ascii=False,allow_nan=False,
                    sort_keys=True,separators=(",",":")).encode("utf-8")).hexdigest()
                if fingerprint != expected_record_fingerprint:
                    raise ValueError("Memory record evidence changed")
            question_id = (context or {}).get("question_id")
            if isinstance(question_id,str) and db.execute(
                    "SELECT 1 FROM corrections WHERE json_extract(payload,'$.confirmation_context.question_id')=? LIMIT 1",
                    (question_id,)).fetchone() is not None:
                raise ValueError("This confirmation question was already answered")
            raw_user_name = label
            version = taxonomy_version or value.get("taxonomy_version")
            if version:
                if __package__:
                    from .camera_object_taxonomy import normalize_evidence
                else:
                    from camera_object_taxonomy import normalize_evidence
                projection = normalize_evidence(raw_user_name, version=version)
                label = _label(projection["canonical_class"])
                value.update(original_user_name=raw_user_name, canonical_class=label,
                             label_zh=projection["label_zh"], taxonomy_version=version, taxonomy_mapping=projection)
            # This method is an explicit local user/human action, never called
            # by the AI result path; original_evidence is immutable here.
            status = "HUMAN_VERIFIED" if human_verified else "USER_CONFIRMED"
            revision, now = value["revision"] + 1, _iso()
            audit = {"timestamp_utc": now, "reviewer": reviewer, "revision": revision,
                     "previous_class": value.get("object_class"), "object_class": label,
                     "raw_user_name": raw_user_name, "taxonomy_version": version,
                     "previous_verification_status": value["verification_status"],
                     "verification_status": status, "bbox_verified": bool(bbox_verified)}
            if context is not None:
                audit["confirmation_context"] = context
            value.update(object_class=label, label_source="Human Verified" if human_verified else "User",
                         verification_status=status, status=status, revision=revision,
                         updated_at=now, valid=True, bbox_verified=bool(bbox_verified))
            db.execute("UPDATE records SET updated_at=?,status=?,object_class=?,revision=?,payload=? WHERE id=?",
                       (now, status, label, revision, _json(value), record_id))
            db.execute("INSERT INTO corrections(record_id,timestamp_utc,revision,payload) VALUES(?,?,?,?)",
                       (record_id, now, revision, _json(audit)))
            # Old exported files cannot be recalled. Existing local samples are
            # quarantined so an earlier mistaken correction cannot train later.
            self._invalidate_samples(db, record_id, "recognition_label_changed")
        return self.get(record_id)

    @staticmethod
    def _invalidate_samples(db, record_id, reason):
        for row in db.execute("SELECT id,payload FROM training_samples WHERE record_id=? AND valid=1", (record_id,)).fetchall():
            sample = json.loads(row["payload"])
            sample.update(valid=False, invalidation_reason=reason)
            db.execute("UPDATE training_samples SET valid=0,payload=? WHERE id=?", (_json(sample), row["id"]))

    def invalidate(self, record_id, reason="visual_evidence_changed"):
        _name(record_id, "record ID")
        with self._db() as db:
            value = self._decode(db.execute("SELECT payload FROM records WHERE id=?", (record_id,)).fetchone())
            if value is None:
                raise KeyError(record_id)
            value.update(valid=False, invalidation_reason=str(reason)[:240], updated_at=_iso(),
                         revision=value["revision"] + 1)
            db.execute("UPDATE records SET updated_at=?,revision=?,payload=? WHERE id=?",
                       (value["updated_at"], value["revision"], _json(value), record_id))
            self._invalidate_samples(db, record_id, "memory_invalidated")
        return self.get(record_id)

    def find_verified(self, features, *, scene_id, track_id=None, session_id=None,
                      min_similarity=.97, limit=5):
        if not self.enabled:
            return []
        if not 0 < min_similarity <= 1 or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise ValueError("Invalid similarity threshold or result limit")
        if not scene_id:
            return []
        matches, cutoff = [], _utc() - timedelta(days=self.retention_days)
        # Live lookups never take a write transaction or wait behind a slow
        # CLI correction. Read-only URI mode also cannot create a missing DB.
        records = self._live_verified_records()
        for value in records:
            if value.get("verification_status") not in VERIFIED_STATUSES or not value.get("valid"):
                continue
            if str(value.get("scene_id") or "") != str(scene_id) or _utc(value["updated_at"]) < cutoff:
                continue
            similarity = _similarity(features, value.get("visual_features"))
            if similarity is None or similarity < min_similarity:
                continue
            continuity = bool(track_id is not None and session_id and
                              str(value.get("track_id")) == str(track_id) and
                              str(value.get("session_id")) == str(session_id))
            matches.append({"record_id": value["record_id"], "id": value["record_id"],
                            "object_class": value.get("object_class"), "label": value.get("object_class"),
                            "verification_status": value["verification_status"],
                            "label_source": value["label_source"], "revision": value["revision"],
                            "updated_at": value["updated_at"],
                            "correction_sequence": value.get("correction_sequence", 0),
                            "similarity": similarity, "continuity_match": continuity,
                            "suggestion_only": not continuity, "reuse_allowed": continuity,
                            "scene_id": str(scene_id), "session_id": value.get("session_id"),
                            "track_id": value.get("track_id")})
        # Per-record revisions are not comparable across candidate records.
        # The newest explicit correction of this same continuous object wins.
        return sorted(matches, key=lambda value: (value["continuity_match"], value["updated_at"],
                                                  value["correction_sequence"], value["similarity"]), reverse=True)[:limit]

    def _live_verified_records(self):
        """Bounded, fail-closed metadata lookup for the Camera frame loop."""
        path = _inside(self.database_path, self.directory)
        if not path.is_file():
            return []
        uri = "file:" + quote(str(path), safe="/:\\") + "?mode=ro"
        db = None
        try:
            db = sqlite3.connect(uri, uri=True, timeout=0.)
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA busy_timeout=0")
            rows = db.execute("SELECT payload, (SELECT COALESCE(MAX(c.id),0) FROM corrections c "
                              "WHERE c.record_id=records.id) AS correction_sequence "
                              "FROM records WHERE status IN ('USER_CONFIRMED','HUMAN_VERIFIED') "
                              "ORDER BY updated_at DESC, correction_sequence DESC, rowid DESC LIMIT 10000").fetchall()
            return [dict(self._decode(row), correction_sequence=row["correction_sequence"]) for row in rows]
        except (sqlite3.Error, ValueError, TypeError, json.JSONDecodeError):
            # Missing/busy/malformed storage cannot establish object identity.
            return []
        finally:
            if db is not None:
                db.close()

    def delete(self, record_id, delete_samples=False):
        if not self.enabled:
            return False
        _name(record_id, "record ID")
        if delete_samples:
            for sample in self.list_training_samples(record_id=record_id):
                self.delete_training_sample(sample["sample_id"])
        with self._db() as db:
            self._invalidate_samples(db, record_id, "recognition_memory_deleted")
            deleted = db.execute("DELETE FROM records WHERE id=?", (record_id,)).rowcount
            db.execute("DELETE FROM corrections WHERE record_id=?", (record_id,))
            db.execute("DELETE FROM scene_review_imports WHERE record_id=?", (record_id,))
        return bool(deleted)

    def cleanup(self, now=None, dry_run=True, include_training=False):
        if not self.enabled:
            return {"dry_run": bool(dry_run), "record_ids": [], "sample_ids": []}
        cutoff = _utc(now) - timedelta(days=self.retention_days)
        with self._db() as db:
            records = [row["id"] for row in db.execute("SELECT id,updated_at FROM records")
                       if _utc(row["updated_at"]) < cutoff]
        samples = [sample["sample_id"] for sample in self.list_training_samples()
                   if include_training and _utc(sample["created_at"]) < cutoff]
        if not dry_run:
            for sample_id in samples:
                self.delete_training_sample(sample_id)
            for record_id in records:
                self.delete(record_id)
        return {"dry_run": bool(dry_run), "cutoff_utc": _iso(cutoff),
                "record_ids": records, "sample_ids": samples}

    @staticmethod
    def _box(bbox, width, height):
        values = _vector(bbox)
        if values is None or len(values) != 4:
            raise ValueError("A reviewed bounding box must contain four finite xyxy coordinates")
        x1, y1, x2, y2 = values
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError("Reviewed bounding box must lie inside the exact saved image")
        return list(values)

    def save_training_sample(self, record_id, image, bbox, *, consent=False,
                             bbox_verified=False, annotation_complete=False,
                             group_id=None, environment_id=None, annotations=None):
        if not self.enabled:
            raise RuntimeError("Recognition memory is disabled")
        if consent is not True:
            raise PermissionError("Saving training pixels requires separate explicit consent")
        record = self.get(record_id)
        if record is None:
            raise KeyError(record_id)
        if record.get("verification_status") not in VERIFIED_STATUSES or not record.get("valid"):
            raise ValueError("Unverified AI pseudo-labels are not eligible training samples")
        if bbox_verified is not True:
            raise ValueError("Object label confirmation does not verify its bounding box")
        import numpy as np
        import cv2
        if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Training image must be an explicit uint8 BGR source image")
        height, width = image.shape[:2]
        if not width or not height:
            raise ValueError("Training image is empty")
        box = self._box(bbox, width, height)
        source_hash = hashlib.sha256(image.tobytes()).hexdigest()
        expected_hash = record.get("source_frame_sha256") or record.get("frame_sha256")
        if expected_hash and expected_hash != source_hash:
            raise ValueError("Image pixels do not match the recognition record's source frame")
        session = str(record.get("session_id") or "").strip()
        if not session:
            raise ValueError("A source session is required to prevent train/test video leakage")
        env = str(environment_id or record.get("environment_id") or record.get("scene_id") or "").strip()
        if not env:
            raise ValueError("An environment or scene identifier is required")
        # The main object is explicitly reviewed. Other visible objects must be
        # annotated too, or this image remains quarantined from training export.
        reviewed = [{"class_name": _label(record["object_class"]), "bbox_xyxy": box}]
        for extra in annotations or []:
            if not isinstance(extra, dict) or extra.get("human_verified") is not True:
                raise ValueError("Additional bounding boxes require explicit human verification")
            reviewed.append({"class_name": _label(extra.get("class_name")),
                             "bbox_xyxy": self._box(extra.get("bbox_xyxy"), width, height)})
        sample_id, now = uuid4().hex, _iso()
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("PNG encoding failed")
        data = encoded.tobytes()
        _inside(self.samples_directory, self.directory)
        self.samples_directory.mkdir(parents=True, exist_ok=True)
        path = _inside(self.samples_directory / (sample_id + ".png"), self.directory)
        sample = {"schema_version": "recognition_training_sample_v1", "sample_id": sample_id,
                  "record_id": record_id, "record_revision": record["revision"],
                  "created_at": now, "user_id": self.user_id, "session_id": session,
                  "environment_id": env, "group_id": str(group_id or session),
                  "frame_id": record.get("frame_id"), "timestamp_utc": record.get("timestamp_utc"),
                  "image_path": str(path.relative_to(self.directory)),
                  "image_sha256": hashlib.sha256(data).hexdigest(), "source_frame_sha256": source_hash,
                  "width": width, "height": height, "annotations": reviewed,
                  "label_source": record["label_source"], "verification_status": record["verification_status"],
                  "bbox_verified": True, "annotation_complete": annotation_complete is True,
                  "sample_consent": True, "valid": True,
                  "export_eligible": annotation_complete is True,
                  "original_yolo_model": record.get("model_name")}
        try:
            with path.open("xb") as stream:
                stream.write(data)
            with self._db() as db:
                db.execute("INSERT INTO training_samples VALUES(?,?,?,?,?)", (sample_id, record_id, now, 1, _json(sample)))
        except Exception:
            if path.exists():
                path.unlink()
            raise
        return _copy(sample)

    def list_training_samples(self, record_id=None):
        if not self.enabled:
            return []
        with self._db() as db:
            if record_id is not None:
                rows = db.execute("SELECT payload FROM training_samples WHERE record_id=? ORDER BY created_at", (record_id,))
            else:
                rows = db.execute("SELECT payload FROM training_samples ORDER BY created_at")
            return [self._decode(row) for row in rows]

    def delete_training_sample(self, sample_id):
        _name(sample_id, "sample ID")
        with self._db() as db:
            sample = self._decode(db.execute("SELECT payload FROM training_samples WHERE id=?", (sample_id,)).fetchone())
            if sample is None:
                return False
            # Validate resolved absolute path before touching any filesystem
            # object, and only unlink the one file owned by this sample.
            path = _inside(self.directory / sample["image_path"], self.samples_directory)
            if path.is_symlink():
                raise ValueError("Refusing to delete a symlinked training image")
            if path.exists():
                path.unlink()
            db.execute("DELETE FROM training_samples WHERE id=?", (sample_id,))
        return True

    def export_training(self, destination, *, class_map, split_ratios=(.8, .1, .1),
                        seed="focusbuddy", base_class_names=None):
        """Export reviewed YOLO labels; never start training or replace weights.

        Split groups include session/user/environment and group_id, with a
        union across either source session or explicit group. This prevents
        neighbouring video frames from leaking into different splits.
        """
        if not self.enabled:
            raise RuntimeError("Recognition memory is disabled")
        if not isinstance(class_map, dict) or not class_map:
            raise ValueError("Supply an explicit class_name -> class_id taxonomy")
        labels = {_label(name): value for name, value in class_map.items()}
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in labels.values()) or \
                sorted(labels.values()) != list(range(len(labels))):
            raise ValueError("Class IDs must be unique and contiguous from zero")
        if base_class_names is not None:
            for class_id, name in enumerate(base_class_names):
                if labels.get(name) != class_id:
                    raise ValueError("Original model classes must retain their existing class IDs")
        ratios = _vector(split_ratios)
        if ratios is None or len(ratios) != 3 or min(ratios) < 0 or abs(sum(ratios)-1.) > 1e-8:
            raise ValueError("Train/val/test ratios must be nonnegative and sum to one")
        all_samples = self.list_training_samples()
        accepted, skipped = [], []
        for sample in all_samples:
            record = self.get(sample["record_id"])
            reason = None
            if not sample.get("valid") or not sample.get("export_eligible") or not sample.get("annotation_complete"):
                reason = "invalid_or_incomplete_annotation"
            elif record is None or not record.get("valid") or record.get("verification_status") not in VERIFIED_STATUSES:
                reason = "memory_not_verified"
            elif sample["record_revision"] != record["revision"]:
                reason = "label_revision_changed"
            elif any(item["class_name"] not in labels for item in sample["annotations"]):
                reason = "class_missing_from_explicit_taxonomy"
            if reason:
                skipped.append({"sample_id": sample["sample_id"], "reason": reason})
                continue
            path = _inside(self.directory / sample["image_path"], self.samples_directory)
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != sample["image_sha256"]:
                raise ValueError("Training image missing or changed; human review is required")
            accepted.append(sample)
        destination = local_path(destination)
        if destination == self.directory or self.directory in destination.parents:
            raise ValueError("Export into a new directory outside the memory store")
        if destination.exists():
            raise FileExistsError("Training export destination must be new; existing exports are never overwritten")

        # Connect same-session and explicitly linked groups; a group cannot
        # escape its split by changing environment_id or video frame number.
        parents = list(range(len(accepted)))
        def find(i):
            while parents[i] != i:
                parents[i] = parents[parents[i]]
                i = parents[i]
            return i
        owners = {}
        for i, sample in enumerate(accepted):
            for key in ((sample["user_id"], "session", sample["session_id"]),
                        (sample["user_id"], "group", sample["group_id"])):
                if key in owners:
                    parents[find(i)] = find(owners[key])
                else:
                    owners[key] = i
        components = {}
        for i, sample in enumerate(accepted):
            components.setdefault(find(i), []).append(sample)
        assignments = {}
        for items in components.values():
            group_token = min(item["user_id"] + ":" + item["session_id"] for item in items)
            fraction = int(hashlib.sha256((str(seed) + ":" + group_token).encode()).hexdigest()[:16], 16) / 2**64
            split = "train" if fraction < ratios[0] else "val" if fraction < sum(ratios[:2]) else "test"
            for sample in items:
                assignments[sample["sample_id"]] = split
        destination.mkdir(parents=True, exist_ok=False)
        (destination / ".gitignore").write_text("*\n", encoding="utf-8")
        for split in ("train", "val", "test"):
            (destination / "images" / split).mkdir(parents=True)
            (destination / "labels" / split).mkdir(parents=True)
        exported = []
        for sample in accepted:
            identifier, split = sample["sample_id"], assignments[sample["sample_id"]]
            source = _inside(self.directory / sample["image_path"], self.samples_directory)
            pixels = source.read_bytes()
            if hashlib.sha256(pixels).hexdigest() != sample["image_sha256"]:
                raise ValueError("Training image changed during export; no training is started")
            with (destination / "images" / split / (identifier + ".png")).open("xb") as stream:
                stream.write(pixels)
            yolo_lines = []
            for item in sample["annotations"]:
                x1, y1, x2, y2 = self._box(item["bbox_xyxy"], sample["width"], sample["height"])
                yolo_lines.append(f"{labels[item['class_name']]} {(x1+x2)/2/sample['width']:.8f} "
                                  f"{(y1+y2)/2/sample['height']:.8f} {(x2-x1)/sample['width']:.8f} "
                                  f"{(y2-y1)/sample['height']:.8f}")
            with (destination / "labels" / split / (identifier + ".txt")).open("x", encoding="utf-8") as stream:
                stream.write("\n".join(yolo_lines) + "\n")
            exported.append(dict(sample, split=split))
        counts = {split: sum(item["split"] == split for item in exported) for split in ("train", "val", "test")}
        manifest = {"schema_version": "recognition_training_export_v1", "user_id": self.user_id,
                    "created_at": _iso(), "class_map": labels, "split_seed": str(seed),
                    "split_ratios": list(ratios), "grouping": "user plus connected source sessions and explicit groups",
                    "samples": exported, "skipped": skipped, "split_counts": counts,
                    "training_started": False, "model_weights_modified": False,
                    "cross_user_sharing_authorized": False,
                    "ready_for_training": bool(all(counts.values())),
                    "warnings": [] if all(counts.values()) else ["Insufficient independent groups for nonempty train/val/test; collect more reviewed sessions before training"]}
        (destination / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        # JSON syntax is valid YAML; names retain the explicitly supplied IDs.
        dataset = {"path": str(destination), "train": "images/train", "val": "images/val", "test": "images/test",
                   "names": {value: name for name, value in labels.items()}}
        (destination / "dataset.yaml").write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
        return manifest
