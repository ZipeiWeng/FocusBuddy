"""Read-only summary of the approved live experiment; no devices or API."""
import json
from collections import Counter
from pathlib import Path
import sqlite3
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.recognition_training_readiness import _open_readonly_memory

plan=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/plan_20261209T085509Z_09f14d1e")
description=json.JSONDecoder().raw_decode((plan/"live_runtime_attempt2.log").read_text(encoding="utf-8"))[0]
experiment=local_path(description["experiment_directory"])
result={"experiment":str(experiment),"rounds":[],"finished":(experiment/"experiment_finished.json").is_file(),
    "aborted":(experiment/"experiment_aborted.json").is_file()}
for path in sorted(experiment.glob("round_*/raw_closed_loop_observations.jsonl")):
    rows=[]
    for line in path.read_text(encoding="utf-8").splitlines():
        try:rows.append(json.loads(line))
        except json.JSONDecodeError:pass
    sources=Counter();events=Counter();decisions=Counter()
    for row in rows:
        sources.update(pred.get("source","unknown") for pred in row.get("enhanced_predictions",[]))
        for event in row.get("verification",{}).get("events",[]):
            events.update([str(event.get("event_type"))+":"+str(event.get("status"))])
        for obj in row.get("verification",{}).get("objects",[]):
            decisions.update([(obj.get("decision") or {}).get("reason","unknown")])
    outcome=path.parent/"learning_outcome.json"
    learning=json.loads(outcome.read_text(encoding="utf-8")) if outcome.exists() else None
    if learning:
        detail=learning.get("outcome",{}).get("details",{})
        learning={"status":learning.get("status"),"accepted":learning.get("accepted"),
            "reason":detail.get("reason"),"newly_confirmed_frames":detail.get("newly_confirmed_frames"),
            "training_started":detail.get("training_started"),"training_completed":detail.get("training_completed")}
    result["rounds"].append({"directory":str(path.parent),"observations":len(rows),"last_timestamp":rows[-1]["timestamp_utc"] if rows else None,
        "adopted_sources":dict(sources),"events":dict(events),"decisions":dict(decisions),
        "learning_outcome":learning})
ledger=experiment/"shared_verification/budget_openai.sqlite3"
if ledger.is_file():
    with _open_readonly_memory(ledger) as db:
        rows=db.execute("SELECT cost FROM requests").fetchall()
        result["budget"]={"reserved_or_sent_requests":len(rows),"reserved_or_settled_usd":round(sum(row[0] for row in rows),6)}
print(json.dumps(result,ensure_ascii=False))
