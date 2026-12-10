"""Compare profiles on saved original PNGs; prepare/mock by default, never live capture."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_collection.Camera.camera_vision_latency import compare_profiles,prepare_new_budget,execute_new_budget


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment");parser.add_argument("--output-parent")
    parser.add_argument("--profiles",nargs="+",default=["live"])
    parser.add_argument("--ledger-path");parser.add_argument("--source-review");parser.add_argument("--max-images",type=int,default=3)
    mode=parser.add_mutually_exclusive_group();mode.add_argument("--prepare-only",action="store_true");mode.add_argument("--mock",action="store_true");mode.add_argument("--execute",action="store_true")
    parser.add_argument("--allow-cloud",action="store_true")
    parser.add_argument("--prepare-new-budget",action="store_true",
        help="Prepare a separate USD1.20/six-call plan only; never approves or executes it")
    parser.add_argument("--source-plan",help="Existing stopped comparison plan whose exact three originals are reused")
    parser.add_argument("--new-budget-plan",help="Review an existing new-budget plan; execution needs its separate approval receipt")
    parser.add_argument("--authorization-receipt",help="Existing explicit human approval bound to this exact new plan SHA")
    args=parser.parse_args(argv)
    if args.execute and not args.allow_cloud:parser.error("Real upload requires --execute --allow-cloud; no new budget is implied")
    if args.prepare_new_budget:
        if args.execute or args.mock or args.new_budget_plan or args.authorization_receipt:
            parser.error("New-budget preparation cannot execute, mock, or supply user approval")
        if not args.experiment or not args.source_plan:parser.error("New-budget preparation requires --experiment and --source-plan")
        result=prepare_new_budget(args.experiment,args.output_parent or str(Path(args.experiment)/"offline_latency"),
            source_plan=args.source_plan,ledger_path=args.ledger_path)
    elif args.new_budget_plan:
        if args.authorization_receipt and not args.execute:parser.error("A user receipt is used only for explicit execution")
        result=execute_new_budget(args.new_budget_plan,mode="execute" if args.execute else "mock" if args.mock else "prepare",
            authorization_receipt=args.authorization_receipt,allow_cloud=args.allow_cloud)
    else:
        if args.authorization_receipt or args.source_plan:parser.error("Source plans and approval receipts require the separate new-budget path")
        if not args.experiment:parser.error("--experiment is required for the inherited-budget comparison")
        result=compare_profiles(args.experiment,args.output_parent or str(Path(args.experiment)/"offline_latency"),profiles=args.profiles,
            ledger_path=args.ledger_path,maximum=args.max_images,source_review=args.source_review,
            mode="execute" if args.execute else "mock" if args.mock else "prepare",allow_cloud=args.allow_cloud)
    budget=result.get("additional_budget") or result.get("original_budget_after") or {}
    print(json.dumps({"status":result["status"],"directory":result["directory"],"plan":result["plan"],"results":result.get("results"),
        "plan_sha256":result.get("plan_sha256"),
        "records":len(result["records"]),"real_network_attempts":result["real_network_attempts"],"accuracy":result["accuracy"],
        "remaining_usd":budget.get("remaining_usd"),"additional_total_calls_cap":result.get("additional_total_calls_cap"),
        "additional_total_usd_cap":result.get("additional_total_usd_cap")},ensure_ascii=False))
    return result


if __name__=="__main__":main()
