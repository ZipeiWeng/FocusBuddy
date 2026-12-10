"""Source-hidden assisted human category review of actual recorded outputs.

Boxes are review pointers, never localization ground truth. Checking all model
candidates does not establish recall: a separate whole-frame check is required.
"""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

if __package__:
    from .ai_pose_paths import local_path
    from .camera_object_taxonomy import canonical_class, label_zh as _taxonomy_label_zh
    from .evaluate_live_pipeline import manifest_from_evidence_csv, _identity
    from .verification_scene_review import _source_pixels, _box, _write, _stamp
else:
    from ai_pose_paths import local_path
    from camera_object_taxonomy import canonical_class, label_zh as _taxonomy_label_zh
    from evaluate_live_pipeline import manifest_from_evidence_csv, _identity
    from verification_scene_review import _source_pixels, _box, _write, _stamp


VERSION = "camera_quick_category_review_v1"
REFERENCE_VERSION = "camera_class_presence_human_references_v1"
METHOD = "model_source_hidden_assisted_category_review"
IDENTITY = ("session_id", "frame_id", "sample_id", "timestamp_utc", "source_frame_sha256")
ALIASES = {"笔筒":"pen holder", "床":"bed", "纸板":"cardboard", "纸箱":"cardboard box",
           "书":"book", "书本":"book", "扬声器":"speaker", "音箱":"speaker", "喇叭":"speaker"}
DISPLAY_NAMES = {"pen holder":"笔筒", "bed":"床", "cardboard":"纸板", "cardboard box":"纸箱",
                 "book":"书", "speaker":"扬声器"}


def normalize_review_class(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("请输入具体类别名称")
    return canonical_class(ALIASES.get(value.strip(), value))


def label_zh(value):
    if value is None:
        return "未识别：请判断实际类别"
    name = normalize_review_class(value)
    return DISPLAY_NAMES.get(name, _taxonomy_label_zh(name))


def _classes(values):
    if not isinstance(values, list):
        raise ValueError("类别必须作为列表保存")
    result = set()
    for value in values:
        name = normalize_review_class(value)
        if name in ("uncertain", "no_object"):
            raise ValueError("可辨类别请填具体名称；没有补漏请留空列表")
        result.add(name)
    return sorted(result)


def _read(path):
    if path.stat().st_size > 32*1024*1024:
        raise ValueError("Review metadata exceeds its bound")
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def load_review(directory):
    directory = local_path(directory)
    manifest_path = directory/"review_manifest.json"
    manifest, state = _read(manifest_path), _read(directory/"answers.json")
    if manifest.get("schema_version") != VERSION or state.get("schema_version") != VERSION:
        raise ValueError("Unsupported quick category review")
    if state.get("review_manifest_sha256") != _sha(manifest_path.read_bytes()):
        raise ValueError("Frozen review targets changed")
    source_ids = [source["source_id"] for source in manifest["sources"]]
    candidates = {item["candidate_id"]:item for item in manifest["candidates"]}
    if len(source_ids) != len(set(source_ids)) or len(candidates) != len(manifest["candidates"]):
        raise ValueError("Review IDs must be unique")
    if (not isinstance(state.get("answers"),dict) or not isinstance(state.get("frames"),dict)
            or not isinstance(state.get("audit"),list) or set(state["answers"])-set(candidates)
            or set(state["frames"])-set(source_ids)):
        raise ValueError("Review state does not belong to these frozen sources")
    for source in manifest["sources"]:
        _identity(source)
    for item in candidates.values():
        if item["source_id"] not in source_ids:
            raise ValueError("Candidate has no original source")
    # Persisted answers must still match their own human action and source.
    # This catches accidental state edits; it is not a cryptographic proof of a human.
    for identifier,answer in state["answers"].items():
        candidate = candidates[identifier];source = _source(manifest,candidate["source_id"])
        events = [item for item in state["audit"] if item.get("action") == "record_answer"
                  and item.get("candidate_id") == identifier]
        if (not events or events[-1].get("updated") != answer
                or events[-1].get("source_id") != source["source_id"]
                or events[-1].get("reviewer") != answer.get("reviewer")
                or answer.get("source") != "human"
                or answer.get("source_identity") != {key:source[key] for key in IDENTITY}
                or answer.get("source_image_sha256") != source["image_sha256"]
                or answer.get("bbox_xyxy") != candidate["bbox_xyxy"]):
            raise ValueError("Human answer no longer matches its audited original target")
    for identifier,frame in state["frames"].items():
        if frame.get("complete") is True:
            events = [item for item in state["audit"] if item.get("source_id") == identifier]
            if (not events or events[-1].get("action") != "save_frame_review"
                    or events[-1].get("updated") != frame or frame.get("full_frame_review_confirmed") is not True):
                raise ValueError("Whole-frame completion requires its explicit matching human action")
    return directory, manifest, state


def prepare_review(run_dir, sampled_review_dir, output_parent=None):
    run, sampled = local_path(run_dir), local_path(sampled_review_dir)
    source_path = sampled/"independent_ground_truth.json"
    old = _read(source_path)
    if old.get("purpose") != "live_pipeline_evaluation" or old.get("class_scope") is not None:
        raise ValueError("Use the fixed all-class original-frame sampling review")
    evidence = sorted(run.glob("verification/controlled_trials/*/camera_verification_v1_*.csv"))
    if not evidence:
        raise ValueError("The source run has no actual operational evidence CSV")
    operational = manifest_from_evidence_csv(evidence)
    indexed = {}
    for observation in operational["observations"]:
        key = _identity(observation,legacy=observation.get("legacy_missing_operational_predictions") is True)
        if key in indexed:
            raise ValueError("Duplicate operational source identity")
        indexed[key] = observation
    prepared = []; candidates = []
    for source in old["sources"]:
        pixels = _source_pixels(sampled,source)
        observation = indexed.get(_identity(source))
        if observation is None or observation.get("legacy_missing_operational_predictions") is True:
            raise ValueError("Every sampled frame needs its own actual same-frame operational output")
        groups = []
        for policy,field in (("local_only","local_predictions"),("hybrid_actual","effective_predictions")):
            if not isinstance(observation.get(field),list):
                raise ValueError("Actual operational predictions are required")
            for index,prediction in enumerate(observation[field]):
                name = canonical_class(prediction.get("class_name",prediction.get("object_class")))
                box = _box(prediction.get("bbox_xyxy"),(source["frame_width"],source["frame_height"]))
                if prediction.get("alignment_only") is True or prediction.get("accepted") is False and name is not None:
                    continue
                if name in ("uncertain","no_object"):
                    name = None
                if name is None and box is None:
                    continue
                # Missing geometry cannot establish that two proposals target
                # the same object. Keep their independent human votes separate.
                existing = next((group for group in groups if box is not None
                    and group["proposed_class_name"] == name and box == group["bbox_xyxy"]),None)
                member = {"policy":policy,"prediction_index":index,"raw_prediction":deepcopy(prediction)}
                if existing is not None:
                    existing["members"].append(member)
                else:
                    groups.append({"candidate_id":source["source_id"]+"_C"+str(len(groups)+1).zfill(3),
                        "source_id":source["source_id"],"bbox_xyxy":box,"proposed_class_name":name,
                        "proposed_label_zh":label_zh(name),"members":[member]})
        candidates.extend(groups)
        data = (sampled/source["image_path"]).read_bytes()
        if _sha(data) != source["image_sha256"]:
            raise ValueError("Source image changed during preparation")
        prepared.append((source,data))
    parent = local_path(output_parent or run/"quick_category_reviews")
    directory = parent/("quick_review_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_")+uuid4().hex[:8])
    (directory/"originals").mkdir(parents=True,exist_ok=False)
    (directory/".gitignore").write_text("*\n",encoding="utf-8")
    sources = []
    for source,data in prepared:
        filename = "originals/"+source["source_id"]+".png"
        (directory/filename).write_bytes(data)
        sources.append({**{key:source[key] for key in (*IDENTITY,"source_id","image_sha256","frame_width","frame_height")},
                        "image_path":filename})
    manifest = {"schema_version":VERSION,"created_at_utc":_stamp(),"review_method":METHOD,
        "sources":sources,"candidates":candidates,"input_evidence_files":operational["input_evidence_files"],
        "sampled_review":str(sampled),"sampled_manifest_sha256":_sha(source_path.read_bytes()),
        "candidate_deduplication":"same canonical class + exact same non-null source box only, UI only; missing/different geometries retained",
        "labels_are_model_suggestions_not_ground_truth":True,"same_frame_outputs_only":True,
        "review_scope":"hidden model source assisted category review; not class-blind or localization ground truth"}
    _write(directory/"review_manifest.json",manifest)
    _write(directory/"answers.json",{"schema_version":VERSION,
        "review_manifest_sha256":_sha((directory/"review_manifest.json").read_bytes()),"answers":{},"frames":{},"audit":[]})
    return {"directory":str(directory),"frames":len(sources),"questions":len(candidates),
            "answers_copied":0,"new_api_calls":0,"training_started":False}


def _source(manifest,source_id):
    result = next((source for source in manifest["sources"] if source["source_id"] == source_id),None)
    if result is None:
        raise ValueError("Unknown frame source")
    return result


def _reviewer(value):
    if not isinstance(value,str) or not value.strip() or len(value)>120:
        raise ValueError("An explicit human reviewer is required")
    return value.strip()


def _summary(manifest,state,source_id):
    _source(manifest,source_id)
    candidates = [item for item in manifest["candidates"] if item["source_id"] == source_id]
    frame = state["frames"].get(source_id) or {}
    confirmed = set(frame.get("missing_classes") or []); uncertain = set(frame.get("uncertain_classes") or [])
    unanswered = []; unresolved = []; unknown = False
    for candidate in candidates:
        identifier = candidate["candidate_id"];answer = state["answers"].get(identifier)
        if answer is None:
            unanswered.append(identifier);continue
        if answer.get("confirmed_class"):
            confirmed.add(answer["confirmed_class"])
        if answer["verdict"] == "uncertain":
            if candidate["proposed_class_name"] is None:
                unknown = True
            else:
                uncertain.add(candidate["proposed_class_name"])
        if answer["verdict"] == "wrong" and not answer.get("corrected_class"):
            unresolved.append(identifier)
    uncertain -= confirmed
    return {"source_id":source_id,"confirmed_classes":sorted(confirmed),"uncertain_classes":sorted(uncertain),
        "missing_classes":list(frame.get("missing_classes") or []),"unanswered_candidate_ids":unanswered,
        "unresolved_wrong_candidate_ids":unresolved,"unknown_class_uncertainty":unknown,
        "complete":frame.get("complete") is True and not unanswered,
        "reviewer":frame.get("reviewer"),"updated_at_utc":frame.get("updated_at_utc")}


def frame_summary(directory,source_id):
    _,manifest,state = load_review(directory)
    return _summary(manifest,state,source_id)


def record_answer(directory,candidate_id,verdict,*,corrected_class=None,equivalent_class=None,reviewer="user_quick_gui"):
    directory,manifest,state = load_review(directory)
    reviewer = _reviewer(reviewer)
    candidate = next((item for item in manifest["candidates"] if item["candidate_id"] == candidate_id),None)
    if candidate is None or verdict not in ("correct","wrong","uncertain","no_object"):
        raise ValueError("A known candidate and explicit human verdict are required")
    source = _source(manifest,candidate["source_id"]);_source_pixels(directory,source)
    corrected = _classes([corrected_class])[0] if corrected_class is not None else None
    if corrected is not None and verdict != "wrong":
        raise ValueError("Use wrong + actual category for a correction")
    equivalent = _classes([equivalent_class])[0] if equivalent_class is not None else None
    if equivalent is not None and verdict != "correct":
        raise ValueError("Use correct + actual category when two names are equivalent")
    proposed = candidate["proposed_class_name"]
    if verdict == "correct" and proposed is None:
        raise ValueError("No category was proposed; provide the actual category instead")
    confirmed = equivalent or proposed if verdict == "correct" else corrected
    stamp = _stamp()
    answer = {"verdict":verdict,"corrected_class":corrected,"confirmed_class":confirmed,
        "source_id":source["source_id"],"source_identity":{key:source[key] for key in IDENTITY},
        "source_image_sha256":source["image_sha256"],"bbox_xyxy":deepcopy(candidate["bbox_xyxy"]),
        "source":"human","reviewer":reviewer,"reviewed_at_utc":stamp,"bbox_verified":False}
    if equivalent is not None:
        answer["accepted_equivalent_class"] = equivalent
    state["audit"].append({"action":"record_answer","source_id":source["source_id"],"candidate_id":candidate_id,
        "previous":deepcopy(state["answers"].get(candidate_id)),"updated":answer,"at_utc":stamp,"reviewer":reviewer})
    state["answers"][candidate_id] = answer
    frame = state["frames"].setdefault(source["source_id"],{})
    frame.update(complete=False,updated_at_utc=stamp)
    _write(directory/"answers.json",state)
    return {"candidate_id":candidate_id,"answer":answer,"frame":_summary(manifest,state,source["source_id"])}


def save_frame_review(directory,source_id,*,missing_classes,uncertain_classes,confirmed_complete,reviewer="user_quick_gui"):
    directory,manifest,state = load_review(directory);reviewer = _reviewer(reviewer)
    source = _source(manifest,source_id);_source_pixels(directory,source)
    if type(confirmed_complete) is not bool:
        raise ValueError("Whole-frame completion must be an explicit boolean")
    summary = _summary(manifest,state,source_id)
    if confirmed_complete and summary["unanswered_candidate_ids"]:
        raise ValueError("请先回答本帧全部候选，再确认整张原图没有漏掉的可辨类别")
    stamp = _stamp()
    frame = {"missing_classes":_classes(missing_classes),"uncertain_classes":_classes(uncertain_classes),
        "complete":confirmed_complete,"full_frame_review_confirmed":confirmed_complete,
        "reviewer":reviewer,"updated_at_utc":stamp,"bbox_verified":False,"training_started":False}
    state["audit"].append({"action":"save_frame_review","source_id":source_id,
        "previous":deepcopy(state["frames"].get(source_id)),"updated":frame,"at_utc":stamp,"reviewer":reviewer})
    state["frames"][source_id] = frame;_write(directory/"answers.json",state)
    return _summary(manifest,state,source_id)


def export_class_references(directory,output_path):
    directory,manifest,state = load_review(directory)
    raw = (directory/"answers.json").read_bytes();references = [];excluded = []
    for source in manifest["sources"]:
        _source_pixels(directory,source)
        identifier = source["source_id"];summary = _summary(manifest,state,identifier)
        audit = [item for item in state["audit"] if item.get("source_id") == identifier]
        if not audit:
            excluded.append({"source_id":identifier,"reason":"no_human_review_yet"});continue
        latest = audit[-1]
        if summary["complete"] and (latest.get("action") != "save_frame_review"
                or latest.get("updated",{}).get("full_frame_review_confirmed") is not True):
            raise ValueError("Complete class references require an explicit latest whole-frame human confirmation")
        references.append({**{key:source[key] for key in IDENTITY},
            "annotation_id":identifier+"_"+_sha(raw)[:16],"source":"human","label_status":"USER_CONFIRMED",
            "reviewer":latest["reviewer"],"annotated_at_utc":latest["at_utc"],
            "frame_complete":summary["complete"],"full_frame_review_confirmed":summary["complete"],
            "confirmed_classes":summary["confirmed_classes"],"uncertain_classes":summary["uncertain_classes"],
            "unknown_class_uncertainty":summary["unknown_class_uncertainty"],"review_method":METHOD,
            "source_image_sha256":source["image_sha256"],"human_audit":audit,
            "unanswered_candidate_ids":summary["unanswered_candidate_ids"],
            "unresolved_wrong_candidate_ids":summary["unresolved_wrong_candidate_ids"],"bbox_verified":False})
    result = {"schema_version":REFERENCE_VERSION,"review_method":METHOD,"review_directory":str(directory),
        "answers_sha256":_sha(raw),"review_manifest_sha256":state["review_manifest_sha256"],
        "references":references,"excluded_sources":excluded,"not_class_blind":True,
        "candidate_checks_alone_do_not_establish_recall":True}
    if (directory/"answers.json").read_bytes() != raw:
        raise ValueError("Human answers changed during export")
    path = local_path(output_path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return {"output":str(path),"reference_count":len(references),
        "complete_frames":sum(item["frame_complete"] for item in references),"excluded_count":len(excluded)}


def _review_policies(manifest):
    if "study_plan_sha256" not in manifest:
        return ("local_only", "hybrid_actual")
    policies = manifest.get("review_policies")
    if policies is None:
        # Compatibility with older study review manifests, which omit metadata
        # for branches that never supplied a prediction.
        has_c = any(member["policy"] == "C" for candidate in manifest["candidates"] for member in candidate["members"])
        return ("A", "B", "C") if has_c else ("A", "B")
    if policies not in (["A", "B"], ["A", "B", "C"]):
        raise ValueError("Study review requires the recorded A/B or A/B/C policies")
    return tuple(policies)


def _study_evidence(directory, manifest):
    if "study_plan_sha256" not in manifest:
        return None, set(), set()
    if __package__:
        from .camera_ai_value_experiment import load_plan, read_records, _participant_invalidations, _used_learning_hashes, _exposed_learning_hashes
    else:
        from camera_ai_value_experiment import load_plan, read_records, _participant_invalidations, _used_learning_hashes, _exposed_learning_hashes
    plan_path = local_path(manifest["study_plan_path"]) if manifest.get("study_plan_path") else directory.parent.parent/"plan.json"
    if load_plan(plan_path)["plan_sha256"] != manifest["study_plan_sha256"]:
        raise ValueError("Scoring review no longer matches the frozen study plan")
    records = read_records(plan_path)
    frames = {_identity(row["source_identity"]): row for row in records if row["kind"] == "frame"}
    training, assistance = _used_learning_hashes(records)
    return frames, training | assistance | _exposed_learning_hashes(records), set(_participant_invalidations(records))


def _candidate_totals(rows, policy):
    checks = [row["policies"][policy]["candidate_verdict_counts"] for row in rows
              if row["policies"][policy]["score_status"] not in ("not_executed", "excluded_from_scoring")]
    result = {name:sum(item[name] for item in checks) for name in ("correct", "wrong", "no_object", "uncertain", "pending")}
    decided = result["correct"] + result["wrong"] + result["no_object"]
    result["decisive_verdicts"] = decided
    result["correctness"] = result["correct"]/decided if decided else None
    return result


def evaluate_review(directory,output_parent=None):
    """Main quick-review score: the human must accept a policy's own proposal.

    A wrong bottle pointer does not become a TP because another bottle exists
    elsewhere. Corrected/missing categories establish human class presence,
    never retroactively repair the model's recorded category proposal.
    """
    if __package__:
        from .evaluate_camera_class_presence import _metric, _aggregate
        from .evaluate_live_pipeline import _source as evidence_source
    else:
        from evaluate_camera_class_presence import _metric, _aggregate
        from evaluate_live_pipeline import _source as evidence_source
    directory,manifest,state = load_review(directory)
    rows = []; policies = _review_policies(manifest)
    evidence, blocked_hashes, invalid_sessions = _study_evidence(directory, manifest)
    for source in manifest["sources"]:
        _source_pixels(directory,source)
        summary = _summary(manifest,state,source["source_id"])
        truth = set(summary["confirmed_classes"])
        row = {**{key:source[key] for key in (*IDENTITY,"source_id")},"human_review":summary,"policies":{}}
        recorded = evidence.get(_identity(source)) if evidence is not None else None
        if evidence is not None and recorded is None:
            raise ValueError("Scored source must correspond to an exact recorded study frame")
        excluded = (source["source_frame_sha256"] in blocked_hashes or source["session_id"] in invalid_sessions)
        if recorded is not None:
            row.update(round_number=recorded["round_number"], capture_group=recorded["capture_group"])
        for policy in policies:
            groups = {}
            counts = {key:0 for key in ("correct", "wrong", "no_object", "uncertain", "pending")}
            for candidate in manifest["candidates"]:
                if (candidate["source_id"] != source["source_id"] or
                        not any(member["policy"] == policy for member in candidate["members"])):
                    continue
                answer = state["answers"].get(candidate["candidate_id"]) or {}
                verdict = answer.get("verdict")
                proposed = candidate["proposed_class_name"]
                if proposed is None:
                    continue
                counts[verdict or "pending"] += 1
                scored_class = answer["confirmed_class"] if verdict == "correct" else proposed
                groups.setdefault(scored_class,[]).append(candidate)
            correct = set(); wrong = set(); uncertain = set(); pending = set()
            for name,candidates in groups.items():
                verdicts = [(state["answers"].get(item["candidate_id"]) or {}).get("verdict") for item in candidates]
                if "correct" in verdicts:
                    correct.add(name)
                elif None in verdicts:
                    pending.add(name)
                elif "uncertain" in verdicts:
                    uncertain.add(name)
                elif all(verdict in ("wrong","no_object") for verdict in verdicts):
                    wrong.add(name)
            fn = truth-correct
            executed = recorded is None or recorded["arms"][policy].get("execution_status", "EXECUTED") == "EXECUTED"
            formal = executed and not excluded and summary["complete"] and not summary["unknown_class_uncertainty"]
            metric = _metric(len(correct),len(wrong),len(fn)) if formal else None
            if metric is not None:
                exact = not wrong and not fn
                metric.update(exact_set_match=exact,
                    full_scene_exact_set_match=exact if not uncertain and not summary["uncertain_classes"] else None)
            attribution = {name:sorted({evidence_source(member["raw_prediction"].get("source"))
                for candidate in candidates for member in candidate["members"] if member["policy"] == policy})
                for name,candidates in groups.items()}
            row["policies"][policy] = {"correctly_recognized_classes":sorted(correct),
                "wrong_proposed_classes":sorted(wrong),"false_negative_classes":sorted(fn),
                "unassessed_classes":sorted(uncertain),"pending_classes":sorted(pending),"metrics":metric,
                "class_source_attribution":attribution,"candidate_verdict_counts":counts,
                "score_status":"not_executed" if not executed else "excluded_from_scoring" if excluded else
                    "scored_complete_human_review" if formal else "not_complete_or_unknown_reference"}
        rows.append(row)
    result = {"schema_version":"camera_quick_category_evaluation_v1","created_at_utc":_stamp(),
        "review_method":METHOD,"metric_scope":"per-frame per-policy category recognition validated by explicit target verdicts",
        "metrics":{policy:_aggregate([row["policies"][policy] for row in rows]) for policy in policies},
        "candidate_verdict_metrics":{policy:_candidate_totals(rows,policy) for policy in policies},
        "frame_rows":rows,"review_manifest_sha256":state["review_manifest_sha256"],
        "frame_count":len(rows),"complete_human_review_frames":sum(row["human_review"]["complete"] for row in rows),
        "unassessed_class_frame_counts":{policy:sum(len(row["policies"][policy]["unassessed_classes"]) for row in rows) for policy in policies},
        "pending_class_frame_counts":{policy:sum(len(row["policies"][policy]["pending_classes"]) for row in rows) for policy in policies},
        "answers_sha256":_sha((directory/"answers.json").read_bytes()),"spatial_matching_used":False,
        "correct_rule":"At least one correct verdict on this policy's own target for a category, including an explicitly accepted equivalent name. Category duplicates count once per frame.",
        "wrong_rule":"All this policy's same-category targets resolved wrong/no_object; that category is FP even if separately present.",
        "fn_rule":"Human confirmed/corrected/missing classes minus this policy's explicitly correct category set.",
        "uncertainty_rule":"No correct and an uncertain target: category unassessed, not FP. Pending/incomplete frames have null main metrics.",
        "limitations":["Suggestions are visible; model sources are hidden. This is assisted human review, not class-blind ground truth.",
            "Candidate checkmarks alone do not establish recall; explicit whole-frame completion and missed-class review are required.",
            "Class corrections are human answers, not new model detections or verified bounding boxes.",
            "Sparse development review cannot establish cross-environment 80% accuracy."],
        "new_api_calls":0,"training_started":False,"cross_environment_target_achieved":False}
    if evidence is not None:
        result["metrics_by_round"] = {}
        for round_number in sorted({row["round_number"] for row in rows}):
            selected = [row for row in rows if row["round_number"] == round_number]
            result["metrics_by_round"][round_number] = {policy:{
                **_aggregate([row["policies"][policy] for row in selected]),
                "candidate_verdicts":_candidate_totals(selected, policy),
            } for policy in policies}
    output = local_path(output_parent or directory/"evaluations")/("quick_evaluation_"+uuid4().hex[:12])
    output.mkdir(parents=True,exist_ok=False);(output/".gitignore").write_text("*\n",encoding="utf-8")
    with (output/"summary.json").open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    def pct(value):return "不可评" if value is None else f"{100*value:.2f}%"
    lines = ["# 人工逐候选类别核对", "", "人工结合白框和整幅画面判断，审核时隐藏模型来源。报告评价类别识别。", "",
        "候选正确率按明确选择正确、错误或没物品的候选计算。同帧同类的 Precision、Recall 和 F1 仅计一次，允许审核人确认等价叫法并补漏。", "",
        "| 方案 | 完整审核帧 | 候选正确率 | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|"]
    for policy in policies:
        values = result["metrics"][policy];micro = values["micro"] or {}
        lines.append("| "+" | ".join([policy,str(values["scored_frames"]),
            pct(result["candidate_verdict_metrics"][policy]["correctness"]),
            *(pct(micro.get(key)) for key in ("precision","recall","f1"))])+" |")
    if "metrics_by_round" in result:
        lines += ["", "| 轮次 | 方案 | 完整审核帧 | 候选正确率 | Precision | Recall | F1 |", "|---:|---|---:|---:|---:|---:|---:|"]
        for number, values in result["metrics_by_round"].items():
            for policy in policies:
                measures = values[policy]; micro = measures["micro"] or {}
                lines.append("| "+" | ".join([str(number), policy, str(measures["scored_frames"]),
                    pct(measures["candidate_verdicts"]["correctness"]), *(pct(micro.get(key)) for key in ("precision","recall","f1"))])+" |")
    lines += ["", "整帧确认后计算该帧 Precision、Recall 和 F1。看不清的候选单列，本批结果只适用于这些审核帧。", "",
              "审核和评分在本机进行，历史预测保持原样。"]
    (output/"report_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return {"directory":str(output),"summary":str(output/"summary.json"),
            "report":str(output/"report_zh.md"),"metrics":result["metrics"],"new_api_calls":0}
