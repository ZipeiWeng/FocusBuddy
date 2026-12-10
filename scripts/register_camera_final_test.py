"""Freeze explicit candidate inputs and register new, complete held-out reviews.

No capture, inference, API, training or deployment. Original reviews and earlier
registries are read-only; every output is a separate private versioned bundle.
"""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import parse_qsl, urlsplit
from uuid import uuid4

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_model_versions import file_hash
from data_collection.Camera.recognition_improvement_protocol import (
    VERSION, canonical_protocol_sha256, canonical_candidate_sha256, _environment, _key)
from scripts.prepare_live_pipeline_review import export
from data_collection.Camera.evaluate_live_pipeline import _references


SCHEMA = "camera_candidate_freeze_v1"
KINDS = {"code", "model", "memory", "prompt"}
SECRET_FIELDS = {"apikey", "openaiapikey", "accesskey", "phoneaccesskey", "authorization",
                 "password", "secret", "clientsecret", "accesstoken", "refreshtoken", "credential"}
MEDIA = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".heic",
         ".mp4", ".avi", ".mov", ".wav", ".mp3"}


def _read(path):
    path = local_path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("JSON input exceeds its bound")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _utc(value):
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (TypeError, AttributeError, ValueError) as error:
        raise ValueError("A timezone-aware timestamp is required") from error
    if result.tzinfo is None:
        raise ValueError("A timezone-aware timestamp is required")
    return result.astimezone(timezone.utc)


def _configuration(value, depth=0):
    if depth > 16:
        raise ValueError("Configuration nesting exceeds its bound")
    if isinstance(value, dict):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).casefold())
            if normalized in SECRET_FIELDS and item not in (None, "", False):
                raise ValueError("Remove credentials from the frozen configuration; use environment-variable names")
            if normalized in {"image", "pixels", "imagebase64", "framebytes", "videobytes"} and item is not None:
                raise ValueError("Pixel or media payloads are not candidate configuration")
            _configuration(item, depth+1)
    elif isinstance(value, list):
        if len(value) > 10000:
            raise ValueError("Configuration list exceeds its bound")
        for item in value:
            _configuration(item, depth+1)
    elif isinstance(value, str):
        if len(value) > 32768 or value.casefold().startswith("data:image/") or re.match(r"sk-(?:proj-|svcacct-)", value):
            raise ValueError("Configuration contains an oversized, image or credential payload")
        if value.startswith(("http://", "https://")):
            parsed = urlsplit(value)
            if parsed.username or parsed.password or any(
                    re.sub(r"[^a-z0-9]", "", name.casefold()) in SECRET_FIELDS
                    for name, _ in parse_qsl(parsed.query)):
                raise ValueError("Credential-bearing URLs cannot be frozen")
    elif type(value) is float and not math.isfinite(value):
        raise ValueError("Configuration numbers must be finite")


def _plan(value):
    if not isinstance(value, dict):
        raise ValueError("configuration.selection_plan must be an explicit object")
    environments = value.get("environment_ids")
    if (not isinstance(environments, list) or len(environments) < 2
            or any(not isinstance(item, str) or len(item) > 120 or _environment(item) is None for item in environments)
            or len({_environment(item) for item in environments}) != len(environments)):
        raise ValueError("Predeclare at least two distinct known physical environment IDs")
    if type(value.get("frames_per_environment")) is not int or not 1 <= value["frames_per_environment"] <= 100000:
        raise ValueError("Predeclare a positive frames_per_environment")
    if (not isinstance(value.get("sampling_rule"), str) or not value["sampling_rule"].strip()
            or len(value["sampling_rule"]) > 2000 or value.get("outcome_independent") is not True):
        raise ValueError("Declare a fixed sampling rule independent of model success before collecting")
    if "target_elapsed_seconds" in value:
        times = value["target_elapsed_seconds"]
        if (not isinstance(times, list) or len(times) != value["frames_per_environment"]
                or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)
                or times != sorted(set(times))):
            raise ValueError("Predeclared sample offsets must be distinct, increasing and match the planned count")
    return value


def _file(path, kind=None):
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError("Candidate artifact path is required")
    path = local_path(path)
    if (path.suffix.casefold() in MEDIA or path.name.casefold() in (".env", ".phone_access_key")
            or path.suffix.casefold() in (".key", ".pem")):
        raise ValueError("Candidate artifacts must not be media or credential files")
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("Candidate artifacts must be existing nonempty files")
    with path.open("rb") as stream:
        sqlite_header = stream.read(16) == b"SQLite format 3\x00"
    def reject_sidecars():
        if (kind == "memory" or sqlite_header) and any(
                Path(str(path)+suffix).exists() for suffix in ("-wal", "-shm", "-journal")):
            raise ValueError("Memory artifact has live SQLite sidecars; supply a closed, checkpointed standalone snapshot")
    reject_sidecars()
    result = {"path": str(path), "sha256": file_hash(path), "bytes": path.stat().st_size}
    reject_sidecars()
    if kind is not None:
        result["kind"] = kind
    return result


def verify_candidate_freeze(snapshot, expected_protocol_sha256=None):
    """Verify current artifact/config files; never execute or load a model."""
    if not isinstance(snapshot, dict) or snapshot.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported candidate freeze")
    _utc(snapshot.get("frozen_at_utc"))
    digest = snapshot.get("protocol_sha256")
    if (not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or expected_protocol_sha256 is not None and digest != expected_protocol_sha256):
        raise ValueError("Candidate protocol digest differs")
    configuration = snapshot.get("configuration")
    if not isinstance(configuration, dict):
        raise ValueError("Resolved configuration must be a JSON object")
    _configuration(configuration); _plan(configuration.get("selection_plan"))
    if (snapshot.get("configuration_sha256") != canonical_candidate_sha256(configuration)
            or snapshot.get("selection_plan") != configuration["selection_plan"]):
        raise ValueError("Frozen configuration or selection plan changed")
    artifacts = snapshot.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("Explicit code and model artifacts are required")
    kinds = set(); seen = set()
    for artifact in artifacts:
        if (not isinstance(artifact, dict) or artifact.get("kind") not in KINDS
                or type(artifact.get("bytes")) is not int or artifact["bytes"] <= 0):
            raise ValueError("Unsupported candidate artifact kind")
        current = _file(artifact.get("path"), artifact["kind"])
        if current != artifact or current["path"] in seen:
            raise ValueError("Candidate artifact changed or is duplicated")
        kinds.add(artifact["kind"]);seen.add(current["path"])
    if not {"code", "model"}.issubset(kinds):
        raise ValueError("Freeze at least one code and one model artifact")
    config_source = snapshot.get("configuration_source")
    if (not isinstance(config_source, dict) or _file(config_source.get("path")) != config_source
            or _read(config_source["path"]) != configuration):
        raise ValueError("Resolved configuration file changed")
    return deepcopy(snapshot)


def _directory(root, prefix):
    name = prefix + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid4().hex[:10]
    path = local_path(root)/name;path.mkdir(parents=True, exist_ok=False)
    (path/".gitignore").write_text("*\n", encoding="utf-8")
    return path


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)


def freeze_candidate(configuration_path, artifacts, *, protocol_path, output_root):
    protocol = _read(protocol_path)
    if not isinstance(protocol, dict) or protocol.get("schema_version") != VERSION:
        raise ValueError("Use the existing acceptance protocol without changing its rules")
    configuration = _read(configuration_path)
    if not isinstance(configuration, dict):
        raise ValueError("Resolved configuration must be a JSON object")
    entries = []
    for kind, path in artifacts:
        if kind not in KINDS:
            raise ValueError("Artifact kind must be code, model, memory or prompt")
        entries.append(_file(path, kind))
    snapshot = {"schema_version": SCHEMA, "protocol_sha256": canonical_protocol_sha256(protocol),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "artifacts": entries,
        "configuration": configuration, "configuration_sha256": canonical_candidate_sha256(configuration),
        "configuration_source": _file(configuration_path), "selection_plan": deepcopy(configuration.get("selection_plan"))}
    verify_candidate_freeze(snapshot, canonical_protocol_sha256(protocol))
    directory = _directory(output_root, "candidate_")
    _write(directory/"candidate_freeze.json", snapshot)
    return {"directory": str(directory), "candidate_freeze": str(directory/"candidate_freeze.json"),
        "candidate_freeze_sha256": canonical_candidate_sha256(snapshot), "api_calls": 0,
        "camera_opened": False, "training_started": False, "artifacts_copied": False}


def _selection(review, value, plan):
    path = review/"selection_plan.json"
    if not path.is_file():
        raise ValueError("Use the existing deterministic review preparation to retain selection_plan.json")
    selection = _read(path)
    if selection.get("schema_version") != "live_pipeline_sparse_selection_v1":
        raise ValueError("Unsupported source selection manifest")
    chosen = selection.get("sources")
    sources = value["sources"]
    if (not isinstance(chosen, list) or any(not isinstance(item, dict) for item in chosen)
            or len(chosen) != plan["frames_per_environment"]
            or len(sources) != plan["frames_per_environment"]
            or len({item.get("source_id") for item in chosen}) != len(chosen)):
        raise ValueError("Include every predeclared sample; do not choose frames after seeing model results")
    expected = {source["source_id"]:source for source in sources}
    for item in chosen:
        if not isinstance(item, dict):
            raise ValueError("Invalid source selection entry")
        source = expected.get(item.get("source_id"))
        if (source is None or item.get("frame_id") != source["frame_id"]
                or item.get("source_frame_sha256") != source["source_frame_sha256"]
                or item.get("png_sha256") != source["image_sha256"]):
            raise ValueError("Human review source selection differs from its recorded manifest")
    if "target_elapsed_seconds" in plan:
        if (selection.get("predeclared_target_seconds") != plan["target_elapsed_seconds"]
                or [item.get("target_elapsed_seconds") for item in chosen] != plan["target_elapsed_seconds"]):
            raise ValueError("Review sample offsets differ from the frozen selection plan")
    if selection.get("selection_rule") != plan["sampling_rule"]:
        raise ValueError("Review sampling rule differs from the frozen predeclaration")
    return selection, hashlib.sha256(path.read_bytes()).hexdigest()


def intake(review, environment_id, declared_provenance, *, reviewer, freeze_path,
           registry_path, protocol_path, output_root):
    environment = _environment(environment_id)
    if environment is None or not isinstance(reviewer, str) or not reviewer.strip():
        raise ValueError("An explicit known environment ID and human provenance reviewer are required")
    if not isinstance(declared_provenance, str) or not 1 <= len(declared_provenance.strip()) <= 2000:
        raise ValueError("Declare the real environment and how the fixed sampling rule was followed")
    protocol = _read(protocol_path)
    if not isinstance(protocol, dict) or protocol.get("schema_version") != VERSION:
        raise ValueError("Use the existing acceptance protocol")
    protocol_sha = canonical_protocol_sha256(protocol)
    frozen = verify_candidate_freeze(_read(freeze_path), protocol_sha)
    candidate_sha = canonical_candidate_sha256(frozen)
    registry = _read(registry_path)
    if (registry.get("schema_version") != "camera_improvement_source_registry_v1"
            or not isinstance(registry.get("sources"), list) or registry.get("protocol_sha256") != protocol_sha):
        raise ValueError("Use the original source registry bound to this protocol")
    if registry.get("candidate_freeze_sha256") not in (None, candidate_sha):
        raise ValueError("Final-test environments must use the same frozen candidate")
    cutoff = max(_utc(registry.get("frozen_at_utc")), _utc(frozen["frozen_at_utc"]))
    known_hashes = set(); known_sessions = set(); known_environments = set(); known_keys = set()
    for source in registry["sources"]:
        key = _key(source); old_environment = _environment(source.get("environment_id"))
        if old_environment is None:
            raise ValueError("Old development/train environment provenance is unknown; supply a truthful derived declaration, never invent a held-out room")
        if source.get("role") not in ("train", "development", "final_test") or key in known_keys:
            raise ValueError("Invalid or duplicate prior source registration")
        known_keys.add(key);known_sessions.add(key[0]);known_hashes.add(key[3]);known_environments.add(old_environment)
    plan = frozen["selection_plan"]
    if environment not in {_environment(item) for item in plan["environment_ids"]}:
        raise ValueError("This environment was not predeclared before capture")
    if environment in known_environments:
        raise ValueError("Environment was already exposed or registered; cannot reuse it as a new held-out environment")
    previous_sources = {_key(source):source for source in registry["sources"] if source["role"] == "final_test"}
    previous_references = []; previous_exports = []
    prior_reference_path = local_path(registry_path).parent/"human_references.json"
    prior_reference_snapshot = None
    if previous_sources:
        if (registry.get("candidate_freeze") != frozen
                or registry.get("candidate_freeze_sha256") != candidate_sha
                or any(source.get("complete") is not True for source in previous_sources.values())):
            raise ValueError("Prior final-test sources lack the same complete frozen-candidate registration")
        if not prior_reference_path.is_file():
            raise ValueError("Prior final-test references are missing; cannot silently omit the earlier environment")
        prior_reference_snapshot = _read(prior_reference_path)
        previous_references = prior_reference_snapshot.get("references")
        if (prior_reference_snapshot.get("schema_version") != "live_pipeline_human_references_v1"
                or prior_reference_snapshot.get("protocol_sha256") != protocol_sha
                or prior_reference_snapshot.get("candidate_freeze_sha256") != candidate_sha
                or registry.get("human_references_sha256") != canonical_candidate_sha256(prior_reference_snapshot)
                or not isinstance(previous_references, list)):
            raise ValueError("Prior final-test reference provenance or frozen candidate differs")
        _references(prior_reference_snapshot)
        if len(previous_references) != len(previous_sources) or {_key(ref) for ref in previous_references} != set(previous_sources):
            raise ValueError("Prior final-test reference identities do not cover the registered sources exactly")
        for ref in previous_references:
            registered = previous_sources[_key(ref)]
            if (ref.get("frame_complete") is not True or ref.get("image_sha256") != registered.get("image_sha256")
                    or _utc(ref["timestamp_utc"]) != _utc(registered["timestamp_utc"])):
                raise ValueError("Prior final-test source metadata or completeness differs")
        previous_exports = prior_reference_snapshot.get("review_exports") or []
    directory = local_path(review); review_path = directory/"independent_ground_truth.json"
    review_raw = review_path.read_bytes(); value = _read(review_path)
    selection, selection_sha = _selection(directory, value, plan)
    added = []; batch_hashes = set(); batch_keys = set(); batch_frames = set()
    for source in value["sources"]:
        key = _key(source)
        if (key in known_keys or key in batch_keys or key[3] in known_hashes or key[3] in batch_hashes
                or key[0] in known_sessions or key[:2] in batch_frames):
            raise ValueError("Source pixels/session/frame overlap prior exposed or duplicate data")
        if _utc(source.get("timestamp_utc")) <= cutoff:
            raise ValueError("Capture must occur after both protocol and candidate freeze")
        if source.get("environment_id") is not None and _environment(source["environment_id"]) != environment:
            raise ValueError("Review environment contradicts the explicit provenance declaration")
        added.append({**{key:source[key] for key in (*("session_id", "frame_id", "sample_id", "source_frame_sha256"), "timestamp_utc")},
            "source_id": source["source_id"], "role": "final_test", "development_exposed": False,
            "environment_id": environment, "image_sha256": source["image_sha256"], "complete": True,
            "review_directory": str(directory), "review_sha256": hashlib.sha256(review_raw).hexdigest()})
        batch_keys.add(key);batch_hashes.add(key[3]);batch_frames.add(key[:2])
    with tempfile.TemporaryDirectory(prefix="focusbuddy_final_review_") as temporary:
        exported = Path(temporary)/"human_references.json"
        status = export(directory, exported)
        references = _read(exported)
    if status["excluded_count"] != 0 or status["reference_count"] != plan["frames_per_environment"]:
        raise ValueError("Every predeclared frame must have a complete human review; excluded frames are not silently dropped")
    if any(_utc(reference["annotated_at_utc"]) < _utc(reference["timestamp_utc"])
           for reference in references["references"]):
        raise ValueError("Human completeness confirmation cannot precede the recorded capture")
    current_export = {"review_directory": str(directory), "ground_truth_sha256": references["ground_truth_sha256"],
                      "environment_id": environment, "reference_count": len(references["references"])}
    references = {"schema_version": "live_pipeline_human_references_v1", "purpose": "live_pipeline_evaluation",
        "scope": "all predeclared independently human-completed samples from the registered held-out environments",
        "protocol_sha256": protocol_sha, "candidate_freeze_sha256": candidate_sha,
        "references": [*previous_references,*references["references"]], "excluded_sources": [],
        "review_exports": [*previous_exports,current_export]}
    _references(references)
    if review_path.read_bytes() != review_raw:
        raise ValueError("Human review changed during registration")
    if hashlib.sha256((directory/"selection_plan.json").read_bytes()).hexdigest() != selection_sha:
        raise ValueError("Source selection manifest changed during registration")
    verify_candidate_freeze(frozen, protocol_sha)
    if _read(registry_path) != registry or _read(protocol_path) != protocol:
        raise ValueError("Protocol or prior registry changed during registration")
    if prior_reference_snapshot is not None and _read(prior_reference_path) != prior_reference_snapshot:
        raise ValueError("Prior final-test references changed during registration")
    provenance = {"environment_id": environment, "declared_by": reviewer.strip(),
        "statement": declared_provenance.strip(), "declared_at_utc": datetime.now(timezone.utc).isoformat(),
        "review_sha256": hashlib.sha256(review_raw).hexdigest(), "selection_manifest_sha256": selection_sha,
        "candidate_freeze_sha256": candidate_sha, "declaration_is_not_independent_proof": True}
    result = deepcopy(registry)
    result.update(candidate_freeze=frozen, candidate_freeze_sha256=candidate_sha,
        sources=[*result["sources"],*added], final_test_intakes=[*result.get("final_test_intakes", []),provenance],
        human_references_sha256=canonical_candidate_sha256(references))
    output = _directory(output_root, "final_test_")
    for name, payload in (("source_registry.json", result), ("human_references.json", references),
                          ("candidate_freeze.json", frozen), ("intake_provenance.json", provenance)):
        _write(output/name, payload)
    return {"directory": str(output), "registry": str(output/"source_registry.json"),
        "human_references": str(output/"human_references.json"), "registered_final_test_frames": len(added),
        "environment_id": environment, "candidate_freeze_sha256": candidate_sha,
        "api_calls": 0, "camera_opened": False, "training_started": False, "achieved": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--configuration", required=True);frozen.add_argument("--protocol", required=True)
    frozen.add_argument("--artifact", action="append", required=True, metavar="KIND=PATH")
    frozen.add_argument("--output-root", required=True)
    imported = commands.add_parser("intake")
    for name in ("review", "environment-id", "declared-provenance", "reviewer", "freeze", "registry", "protocol", "output-root"):
        imported.add_argument("--"+name, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        artifacts = []
        for item in args.artifact:
            if "=" not in item:
                parser.error("--artifact must be KIND=PATH")
            artifacts.append(tuple(item.split("=", 1)))
        result = freeze_candidate(args.configuration, artifacts, protocol_path=args.protocol, output_root=args.output_root)
    else:
        result = intake(args.review, args.environment_id, args.declared_provenance, reviewer=args.reviewer,
            freeze_path=args.freeze, registry_path=args.registry, protocol_path=args.protocol, output_root=args.output_root)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
