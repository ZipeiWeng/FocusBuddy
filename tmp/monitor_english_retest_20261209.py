"""Read-only live progress; never opens devices, writes labels or sends API."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.ai_pose_paths import local_path
from data_collection.Camera.recognition_training_readiness import _open_readonly_memory

plan=local_path(ROOT/"data/Camera/cameraActivityDataCollection/verification/learning/closed_loop_plans/retest_en_6s_20261209T100137Z_d4e76bc7")
description=json.JSONDecoder().raw_decode((plan/"live_runtime.log").read_text(encoding="utf-8"))[0]
experiment=local_path(description["experiment_directory"])
result={"experiment":str(experiment),"finished":(experiment/"experiment_finished.json").exists(),
    "aborted":(experiment/"experiment_aborted.json").exists(),"rounds":[]}
for directory in sorted(experiment.glob("round_*")):
    if not directory.is_dir():continue
    rows=[];path=directory/"raw_closed_loop_observations.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
    adopted=Counter(p.get("source","unknown") for row in rows for p in row.get("enhanced_predictions",[]))
    entry={"directory":str(directory),"observations":len(rows),
        "last_timestamp":rows[-1]["timestamp_utc"] if rows else None,"adopted_sources":dict(adopted),
        "capture_finished":(directory/"round_finished.json").exists(),
        "presented_training_cards":len(list((directory/"feedback/presentation_receipts").glob("*.json"))),
        "human_training_reviews":len(list((directory/"feedback").glob("voice_training_*/independent_ground_truth.json")))}
    for name in ("inter_round_training_review_offer.json","learning_cycle_status.json","learning_outcome.json"):
        path=directory/name
        if path.exists():entry[name]=json.loads(path.read_text(encoding="utf-8"))
    late=directory/"late_verification_events.json"
    if late.exists():
        value=json.loads(late.read_text(encoding="utf-8"))
        entry["feedback_events"]=dict(Counter(event.get("event_type","unknown") for event in value.get("feedback_events",[])))
        entry["voice_responses"]=[{"status":event.get("dialogue",{}).get("status"),
            "reason":event.get("dialogue",{}).get("reason"),"retry_count":event.get("dialogue",{}).get("retry_count")}
            for event in value.get("feedback_events",[]) if event.get("event_type")=="training_review_voice_result"]
    result["rounds"].append(entry)
ledger=experiment/"shared_verification/budget_openai.sqlite3"
if ledger.exists():
    with _open_readonly_memory(ledger) as db:
        values=db.execute("SELECT cost FROM requests").fetchall()
        result["budget"]={"reserved_or_sent_calls":len(values),"reserved_or_settled_usd":round(sum(r[0] for r in values),6)}
print(json.dumps(result,ensure_ascii=False))
