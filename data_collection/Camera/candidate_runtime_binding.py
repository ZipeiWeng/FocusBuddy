"""Optional pre-capture binding of real resolved arguments to a frozen candidate.

No model import, image capture, credential access, API, inference or training.
Unbound runs return before any filesystem or package-metadata inspection.
"""
from copy import deepcopy
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

if __package__:
    from .camera_model_versions import file_hash
    from .ai_pose_paths import local_path
    from .recognition_improvement_protocol import canonical_candidate_sha256, _environment
else:
    from camera_model_versions import file_hash
    from ai_pose_paths import local_path
    from recognition_improvement_protocol import canonical_candidate_sha256, _environment


PROJECT = Path(__file__).resolve().parents[2]
VERSION = "camera_runtime_candidate_binding_v1"
CONFIG_VERSION = "camera_runtime_candidate_configuration_v1"
EXCLUDED_ARGUMENTS = {
    "verification_candidate_freeze": "signature pointer, not a recognition setting",
    "test_environment_id": "separately checked against the frozen environment plan",
    "output_dir": "output destination; implicit recognition-memory state checked separately",
    "verification_dir": "output/ledger destination; implicit recognition-memory state checked separately",
    "camera_url": "source address changes across declared environments; not a model parameter",
    "no_preview": "preview/UI only; may still affect scheduling and measured latency",
    "display_scale": "preview rendering only",
    "verification_comparison": "preview rendering only",
    "verification_source_view": "initial preview selection only",
    "close_preview_on_finish": "window lifecycle only",
    "record_test_video": "explicit media output only",
    "record_source_video": "explicit media output only",
    "source_video_mode": "media encoding path only",
    "source_video_queue": "media encoding queue only",
    "test_snapshot_interval": "explicit media output only",
    "test_media_fps": "media encoding rate only",
    "test_media_dir": "media output destination only",
    "test_action_prompts": "instructions shown to the participant, not a model output",
    "verification_trial": "source-review media recording only",
    "n_model": "unused Benchmark model in signed Single mode",
    "s_model": "unused Benchmark model in signed Single mode",
    "m_model": "unused Benchmark model in signed Single mode",
    "auto_screenshots": "Benchmark media only; signed Benchmark is unsupported",
    "auto_capture_policy": "Benchmark media only",
    "disagreement_min_conf": "Benchmark media only",
    "screenshot_cooldown": "Benchmark media only",
    "screenshot_min_interval": "Benchmark media only",
    "max_auto_screenshots": "Benchmark media only",
    "match_iou": "Benchmark screenshot matching; final evaluation IoU is frozen separately",
    "confidence_gap": "Benchmark screenshot matching only",
}
LIMITATIONS = [
    "The environment ID is a human declaration; this does not attest the physical room or camera source.",
    "Package versions are local metadata, not a hash of the full interpreter, external packages or hardware.",
    "A remote AI model name cannot freeze the provider's private weights or nondeterministic responses.",
    "UI/media exclusions can change scheduling/latency; this is not a deterministic pixel replay guarantee.",
    "Existing recognition-memory inputs and online user feedback are not yet supported by this signed path.",
    "Budget limits/strategy are bound; actual ledger usage remains live and is never reset or cloned here.",
]


def _loader_policy():
    try:
        distribution = importlib.metadata.distribution("ultralytics")
        source = Path(distribution.locate_file("ultralytics/models/yolo/model.py"))
        text = source.read_text(encoding="utf-8")
    except (OSError, importlib.metadata.PackageNotFoundError) as error:
        raise ValueError("Cannot inspect the installed local Ultralytics loader") from error
    # This installed constructor explicitly routes checkpoint files by model
    # type/head; only YAML builds choose families from the filename. If another
    # implementation is installed, bind the exact stem conservatively.
    metadata_routing = ('yaml and "-world" in path.stem' in text
        and 'yaml and "yoloe" in path.stem' in text
        and 'yaml and "rtdetr" in path.stem' in text
        and "route checkpoints by model, not filename" in text)
    return {"source_sha256":file_hash(source), "source_bytes":source.stat().st_size,
            "checkpoint_routing":"metadata" if metadata_routing else "exact_stem_conservative"}


def _model(path, *, kind="yolo", loader_policy=None):
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError("An active local model path is required")
    source = local_path(path)
    if not source.is_file() or source.stat().st_size <= 0:
        raise ValueError("Signed candidate requires existing local model files; no automatic downloads")
    suffix = source.suffix.casefold()
    if kind == "pose" and suffix != ".task" or kind == "yolo" and suffix != ".pt":
        raise ValueError("Signed capture currently supports local YOLO .pt checkpoints and Pose .task only")
    family = ("mediapipe_tasks_pose" if kind == "pose" else "ultralytics_checkpoint_metadata_dispatch"
              if loader_policy and loader_policy["checkpoint_routing"] == "metadata"
              else "ultralytics_filename_sensitive:"+source.stem)
    return {"sha256": file_hash(source), "bytes": source.stat().st_size,
            "backend_suffix": suffix, "loader_family":family}


def _knowledge_state(args):
    enabled = getattr(args, "recognition_memory", False) is True
    if not enabled:
        return {"engine_memory": "disabled", "online_user_feedback": bool(getattr(args, "local_voice_feedback", False)),
                "historical_discovery_memory": "write_only_without_voice_feedback"}
    output = local_path(getattr(args, "output_dir", None) or PROJECT/"data/Camera/cameraActivityDataCollection")
    root = local_path(getattr(args, "verification_dir", None) or output/"verification")
    database = root/"recognition_memory"/"users"/getattr(args, "verification_user", "local")/"recognition_memory.sqlite3"
    return {"engine_memory": "existing_unsupported" if database.exists() else "fresh_empty",
            "online_user_feedback": bool(getattr(args, "local_voice_feedback", False)),
            "historical_discovery_memory": "write_only_without_voice_feedback"}


def resolved_runtime_configuration(args, selection_plan):
    """Pure local inspection of the FINAL get_args namespace, never model load.

    New fields bind by default. A function/non-JSON argument fails closed rather
    than quietly dropping a potentially important injected runtime option.
    """
    if getattr(args, "mode", None) != "single":
        raise ValueError("Candidate binding currently supports Single mode only; Benchmark stays unchanged")
    if not isinstance(selection_plan, dict):
        raise ValueError("Supply the explicit predeclared selection plan")
    arguments = {key:deepcopy(value) for key,value in vars(args).items() if key not in EXCLUDED_ARGUMENTS}
    loader = _loader_policy()
    arguments["model"] = _model(getattr(args, "model", None), loader_policy=loader)
    arguments["pose_model"] = (_model(getattr(args, "pose_model", None), kind="pose") if getattr(args, "visual_features", False)
        and getattr(args, "pose", False) else {"status": "inactive"})
    try:
        json.dumps(arguments, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("Every recognition argument must be finite JSON metadata") from error
    camera = Path(__file__).resolve().parent
    code = {path.name:{"sha256":file_hash(path), "bytes":path.stat().st_size}
            for path in sorted(camera.glob("*.py"))}
    verifier = PROJECT/"scripts/register_camera_final_test.py"
    code["scripts/register_camera_final_test.py"] = {"sha256":file_hash(verifier), "bytes":verifier.stat().st_size}
    packages = {}
    for name in ("numpy", "opencv-python", "ultralytics", "mediapipe", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed_in_this_interpreter"
    return {"schema_version": CONFIG_VERSION, "runtime_arguments": arguments,
        "runtime_code": code, "runtime_packages": packages, "runtime_loader":loader,
        "runtime_python": {"implementation":platform.python_implementation(), "version":platform.python_version()},
        "recognition_memory_initial_state": _knowledge_state(args),
        "selection_plan": deepcopy(selection_plan), "excluded_runtime_arguments": deepcopy(EXCLUDED_ARGUMENTS),
        "binding_limitations": list(LIMITATIONS)}


def verify_runtime_binding(args):
    """Return immutable attribution, or None without ANY unbound-run I/O."""
    path = getattr(args, "verification_candidate_freeze", None)
    if not path:
        return None
    if (getattr(args, "mode", None) != "single" or not getattr(args, "visual_features", False)
            or getattr(args, "ai_verification", "off") == "off"
            or getattr(args, "verification_operational_policy", None) != "local_then_ai"):
        raise ValueError("Signed capture needs Single visual features and local_then_ai verification evidence")
    environment = _environment(getattr(args, "test_environment_id", None))
    if environment is None:
        raise ValueError("Signed capture requires an explicit known --test-environment-id")
    source = local_path(path)
    if source.stat().st_size > 32*1024*1024:
        raise ValueError("Candidate freeze exceeds its metadata bound")
    snapshot = json.loads(source.read_text(encoding="utf-8-sig"))
    # Support both package and direct-file Camera entry points. Importing this
    # local verifier does not import/load visual models or read API credentials.
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    from scripts.register_camera_final_test import verify_candidate_freeze
    snapshot = verify_candidate_freeze(snapshot)
    configuration = snapshot.get("configuration") or {}
    if configuration.get("schema_version") != CONFIG_VERSION:
        raise ValueError("Export the candidate configuration from the final real get_args values")
    plan = snapshot["selection_plan"]
    if environment not in {_environment(item) for item in plan["environment_ids"]}:
        raise ValueError("Test environment was not predeclared in the frozen candidate")
    actual = resolved_runtime_configuration(args, plan)
    if canonical_candidate_sha256(actual) != canonical_candidate_sha256(configuration):
        raise ValueError("Actual resolved recognition configuration/code/models differ from the frozen candidate")
    knowledge = actual["recognition_memory_initial_state"]
    if knowledge["engine_memory"] == "existing_unsupported" or knowledge["online_user_feedback"]:
        raise ValueError("Signed capture does not yet support existing recognition memory or online user feedback; use a fresh isolated test store or disable those inputs")
    for name in ("model", "pose_model"):
        selected = actual["runtime_arguments"][name]
        if selected.get("status") == "inactive":
            continue
        if not any(artifact["kind"] == "model" and artifact["sha256"] == selected["sha256"]
                   and artifact["bytes"] == selected["bytes"]
                   and Path(artifact["path"]).suffix.casefold() == selected["backend_suffix"]
                   for artifact in snapshot["artifacts"]):
            raise ValueError("Every active YOLO/Pose model must be declared in the frozen model artifacts")
    # The model loader receives the very same expanded, absolute file that was
    # inspected above, not an unresolved '~' or a separate downloader name.
    args.model = str(local_path(args.model))
    if actual["runtime_arguments"]["pose_model"].get("status") != "inactive":
        args.pose_model = str(local_path(args.pose_model))
    return {"candidate_binding_contract": VERSION, "candidate_binding_status": "verified_before_capture",
        "candidate_freeze_sha256": canonical_candidate_sha256(snapshot),
        "candidate_freeze_frozen_at_utc": snapshot["frozen_at_utc"],
        "candidate_configuration_sha256": snapshot["configuration_sha256"], "test_environment_id": environment}


def stamp_runtime_binding(value, binding):
    """Copy attribution only from a previously successful pre-capture check."""
    return {**value, **binding} if binding is not None else value
