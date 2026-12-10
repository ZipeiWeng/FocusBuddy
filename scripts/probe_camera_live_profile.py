"""Prepare a single saved-source latency probe; cloud execution is explicit.

One directory permits one attempt for its entire lifetime, including failed or
interrupted requests. This measures latency/schema, never recognition accuracy.
No camera connection, new images, automatic retries or profile escalation.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_collection.Camera.ai_pose_client import load_api_key
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.camera_object_taxonomy import TAXONOMY_VERSION
from data_collection.Camera.learning_frame_recheck import IDENTITY, load_sources, _usable
from data_collection.Camera.verification_engine import BudgetLedger, VerificationConfig
from data_collection.Camera.verification_profiles import get_profile
from data_collection.Camera.verification_provider import (OpenAIVisionProvider,
    CONTEXT_SELECTION_VERSION, RAW_OBSERVATION_CONTRACT, COMPACT_WIRE_VERSION, STANDARD_WIRE_VERSION)
from data_collection.Camera.verification_saved_frame_trial import _targets, _usage_cost


VERSION = "camera_live_profile_probe_v1"
CAP_USD = .25


def _write(path, value):
    with local_path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def _source_record(source, event):
    return {**{key: source.get(key) for key in
        (*IDENTITY, "image_path", "image_sha256", "frame_width", "frame_height")},
        "original_request_id": event.get("request_id")}


def _settings(profile="live"):
    return {**get_profile(profile), "context_crop_padding": .35, "taxonomy_version": TAXONOMY_VERSION,
            "wire_version": COMPACT_WIRE_VERSION if get_profile(profile)["response_style"] == "compact" else STANDARD_WIRE_VERSION,
            "context_selection_version": CONTEXT_SELECTION_VERSION,
            "raw_observation_contract": RAW_OBSERVATION_CONTRACT}


def _check_profile_budget(settings):
    # This historical probe has a separately fixed lifetime allowance. Reject
    # a newly selected expensive profile before sources, credentials or output
    # are touched; the provider-specific check below remains a second guard.
    conservative=(65536*settings["input_usd_per_million"]*1.25+
        settings["max_output_tokens"]*settings["output_usd_per_million"])/1e6
    if (not math.isfinite(conservative) or conservative<0 or
            max(conservative,settings["max_request_usd"])>CAP_USD):
        raise ValueError("Provider profile exceeds this probe's fixed authorised US$0.25 reservation; no request sent")


def run(args):
    if args.run and args.allow_cloud_vision is not True:
        raise PermissionError("--run also requires --allow-cloud-vision and a separately authorised US$0.25 budget")
    settings = _settings(getattr(args, "profile", "live"))
    _check_profile_budget(settings)
    trial, digest, sources = load_sources(args.trial)
    chosen = getattr(args, "source_id", None)
    selected_sources = [entry for entry in sources if str(entry[0].get("source_id")) == str(chosen)] if chosen is not None else sources[:1]
    if len(selected_sources) != 1:
        raise ValueError("Choose one existing source_id from the saved trial")
    source, image, event = selected_sources[0]
    selected = _source_record(source, event)
    output = local_path(args.output)
    if output.is_relative_to(trial):
        raise ValueError("Use a separate new output directory outside the historical trial")
    if not output.exists():
        output.mkdir(parents=True, exist_ok=False)
        (output/".gitignore").write_text("*\n", encoding="utf-8")
        _write(output/"run_plan.json", {"schema_version": VERSION, "probe_id": uuid4().hex,
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_trial": str(trial),
            "source_manifest_sha256": digest, "available_sources": len(sources),
            "selected_source": selected, "settings": settings, "max_lifetime_calls": 1,
            "max_lifetime_usd": CAP_USD, "unknown_usage_reservation_usd": CAP_USD,
            "api_default": "disabled", "images_copied": False, "accuracy_computed": False,
            "ai_is_ground_truth": False})
    plan = json.loads((output/"run_plan.json").read_text(encoding="utf-8"))
    if (plan.get("schema_version") != VERSION or plan.get("source_trial") != str(trial) or
            plan.get("source_manifest_sha256") != digest or plan.get("selected_source") != selected or
            plan.get("settings") != settings or plan.get("max_lifetime_calls") != 1 or
            plan.get("max_lifetime_usd") != CAP_USD or
            plan.get("unknown_usage_reservation_usd") != CAP_USD):
        raise ValueError("Prepared source/profile/budget changed; prepare a different directory")
    if not args.run:
        return {"plan": str(output/"run_plan.json"), "source_id": selected["source_id"],
            "frame_id": selected["frame_id"], "api_calls": 0, "images_copied": False}
    if (output/"attempt.json").exists():
        raise ValueError("This directory already has its lifetime attempt; retries are forbidden")
    # Reuse process/Windows User environment credentials, never arguments/files.
    # Credential failure occurs before any SQLite file or paid reservation.
    key = load_api_key()
    if not isinstance(key, str) or not key.strip():
        raise ValueError("OPENAI_API_KEY is not configured")
    os.environ["OPENAI_API_KEY"] = key.strip()
    lock = sqlite3.connect(str(output/"execution_lock.sqlite3"), timeout=0.)
    ledger = None
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.Error:
            raise ValueError("Another probe is already active in this directory") from None
        if (output/"attempt.json").exists():
            raise ValueError("This directory already has its lifetime attempt; retries are forbidden")
        provider = OpenAIVisionProvider(allow_cloud=True, model=settings["model"],
            reasoning_effort=settings["reasoning_effort"], response_style=settings["response_style"],
            max_output_tokens=settings["max_output_tokens"], timeout=settings["timeout_seconds"],
            input_usd_per_million=settings["input_usd_per_million"],
            output_usd_per_million=settings["output_usd_per_million"],
            context_crops=True, max_context_crops=1, context_crop_padding=.35,
            taxonomy_version=settings["taxonomy_version"])
        required = getattr(provider, "required_reservation_usd", None)
        # Include the conservative cache-write input premium used by rechecks.
        conservative = (65536*settings["input_usd_per_million"]*1.25 +
            settings["max_output_tokens"]*settings["output_usd_per_million"])/1e6
        if (isinstance(required, bool) or not isinstance(required, (int, float)) or
                not math.isfinite(required) or required < 0 or max(required, conservative) > CAP_USD or
                settings["max_request_usd"] > CAP_USD):
            raise ValueError("Provider profile exceeds the authorised US$0.25 reservation")
        config = VerificationConfig(hourly_call_limit=1, daily_call_limit=1,
            hourly_cost_limit_usd=CAP_USD, daily_cost_limit_usd=CAP_USD,
            max_request_cost_usd=CAP_USD, budget_path=str(output/"lifetime_budget.sqlite3"))
        ledger = BudgetLedger(config, is_mock=False)
        if ledger.db.execute("SELECT COUNT(*) FROM requests").fetchone()[0]:
            raise ValueError("This directory already has its lifetime attempt; retries are forbidden")
        request_id = uuid4().hex
        allowed, reason = ledger.reserve(request_id, time.time(), reservation=CAP_USD)
        if not allowed:
            raise ValueError("Probe reservation refused: " + reason)
        origin = {**{key: source.get(key) for key in IDENTITY}, "request_id": request_id,
            "probe_id": plan["probe_id"], "source_manifest_sha256": digest,
            "started_at_utc": datetime.now(timezone.utc).isoformat(), "profile": settings}
        _write(output/"attempt.json", origin)
        pixels = image.copy()
        pixels.setflags(write=False)
        width, height = pixels.shape[1], pixels.shape[0]
        request = {**origin, "image": pixels, "image_scope": "full_frame", "scope": "whole_frame_offline",
            "image_crop_bbox_xyxy": [0, 0, width, height], "source_image_size": [width, height],
            "target_bbox_xyxy": [0, 0, width, height], "targets": _targets(event, width, height)}
        started = time.monotonic()
        try:
            result = provider.verify(request)
            if not isinstance(result, dict):
                raise ValueError("Provider returned no structured result")
            result = deepcopy(result)
        except Exception as error:
            result = {"status": "error", "error_code": "probe_provider_error",
                "error_type": type(error).__name__, "usage": None, "observed_objects": []}
        elapsed = time.monotonic()-started
        usage = result.get("usage")
        cost = _usage_cost(usage if isinstance(usage, dict) else {}, settings)
        settlement = {"status": result.get("status", "error")}
        if cost is not None:
            settlement["estimated_cost_usd"] = cost
        ledger.settle(request_id, settlement)
        charge, known = ledger.db.execute("SELECT cost,actual_known FROM requests WHERE request_id=?",
            (request_id,)).fetchone()
        report = {"schema_version": VERSION, **origin, "latency_seconds": elapsed,
            "structured_result_usable": _usable(result), "schema_validated": result.get("schema_validated") is True,
            "usage": result.get("usage"), "estimated_cost_usd": cost,
            "budget_charge_or_reservation_usd": charge, "actual_cost_known": bool(known),
            "budget": ledger.snapshot(time.time()), "new_started_calls": 1,
            "accuracy_computed": False, "ai_is_ground_truth": False, "images_copied": False,
            "source_mode": "saved_source_latency_probe_not_live_video", "result": result}
        _write(output/"probe_result.json", report)
        return report
    finally:
        if ledger is not None:
            ledger.close()
        lock.close()


def get_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-id", help="One exact saved source ID; default is the first source")
    parser.add_argument("--profile", choices=("live", "live-compact", "live-terra", "live-luna", "live-fast", "sol61-max"), default="live",
                        help="Explicit latency experiment; no automatic profile change or paid escalation")
    parser.add_argument("--run", action="store_true", help="Make the single paid attempt; requires fresh authorisation")
    parser.add_argument("--allow-cloud-vision", action="store_true", help="Explicitly allow this saved image to be uploaded")
    return parser.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(run(get_args()), ensure_ascii=False, indent=2))
