"""Read-only acceptance checks for an independently evaluated Camera candidate.

Development scores are useful diagnostics, never a final cross-environment pass.
This module does not train, relabel, infer, call an API or deploy a model.
"""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
import math
import re


VERSION = 'camera_improvement_acceptance_v1'
REQUIRED_SCOPE = 'all_visible_human_labelled_objects_in_the_predeclared_test_scenes'
DEFAULT_PROTOCOL = {
    'schema_version': VERSION,
    'target_precision': .80,
    'target_recall': .80,
    'match_iou': .50,
    'minimum_heldout_environments': 2,
    'minimum_visible_objects_per_environment': 50,
    'scope': REQUIRED_SCOPE,
    'cloud_budget_without_new_authorization_usd': 0,
    # The user's request defines an 80% goal without a metric. Continue under
    # an explicit conservative working definition, not an invented approval
    # dependency or a claim that the user personally confirmed this definition.
    'proposal_pending_user_metric_confirmation': False,
    'metric_definition_source': 'assistant_explicit_working_assumption_not_user_confirmation',
}


def canonical_protocol_sha256(protocol):
    """Fingerprint declared rules; the digest does not prove their provenance."""
    encoded = json.dumps(protocol, sort_keys=True, ensure_ascii=False,
                         allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def canonical_candidate_sha256(value):
    """Hash a declared candidate/configuration; file verification is separate."""
    encoded=json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()


def _candidate_binding(registry, summary, protocol_sha256):
    """Validate declared identity without loading models or reading artifacts.

    The intake/assessment CLI separately checks actual file hashes. A matching
    declaration alone cannot prove which program produced external predictions.
    """
    reasons=set();snapshot=registry.get('candidate_freeze')
    if not isinstance(snapshot,dict):
        return {'CANDIDATE_NOT_FROZEN'},None
    if snapshot.get('schema_version')!='camera_candidate_freeze_v1':
        reasons.add('INVALID_CANDIDATE_FREEZE')
    try:
        digest=canonical_candidate_sha256(snapshot)
        configuration=snapshot.get('configuration')
        if (not isinstance(configuration,dict) or
                snapshot.get('configuration_sha256')!=canonical_candidate_sha256(configuration) or
                not isinstance(snapshot.get('selection_plan'),dict) or not snapshot['selection_plan'] or
                snapshot['selection_plan']!=configuration.get('selection_plan')):
            reasons.add('INVALID_CANDIDATE_CONFIGURATION')
        plan=snapshot.get('selection_plan')
        plan=plan if isinstance(plan,dict) else {}
        planned=plan.get('environment_ids')
        if (not isinstance(planned,list) or not planned or
                any(_environment(item) is None for item in planned) or
                len({_environment(item) for item in planned})!=len(planned) or
                type(plan.get('frames_per_environment')) is not int or plan['frames_per_environment']<1 or
                not isinstance(plan.get('sampling_rule'),str) or not plan['sampling_rule'].strip() or
                plan.get('outcome_independent') is not True):
            reasons.add('INVALID_PREDECLARED_SELECTION_PLAN')
    except (ValueError,TypeError):
        digest=None;reasons.add('INVALID_CANDIDATE_FREEZE')
    if digest is None or registry.get('candidate_freeze_sha256')!=digest:
        reasons.add('CANDIDATE_FREEZE_DIGEST_MISMATCH')
    if snapshot.get('protocol_sha256')!=protocol_sha256:
        reasons.add('CANDIDATE_PROTOCOL_MISMATCH')
    artifacts=snapshot.get('artifacts')
    if (not isinstance(artifacts,list) or not artifacts or
            any(not isinstance(item,dict) or item.get('kind') not in ('code','model','memory','prompt') or
                not isinstance(item.get('path'),str) or not item['path'] or
                type(item.get('bytes')) is not int or item['bytes']<=0 or
                not isinstance(item.get('sha256'),str) or re.fullmatch(r'[0-9a-f]{64}',item['sha256']) is None
                for item in artifacts) or
            not {'code','model'}.issubset({item.get('kind') for item in artifacts if isinstance(item,dict)})):
        reasons.add('INVALID_CANDIDATE_ARTIFACT_MANIFEST')
    frozen=_utc_instant(snapshot.get('frozen_at_utc'))
    if frozen is None:reasons.add('CANDIDATE_FREEZE_TIMESTAMP_MISSING_OR_INVALID')
    provenance=summary.get('comparison_provenance')
    provenance=provenance if isinstance(provenance,dict) else {}
    if (digest is None or provenance.get('candidate_freeze_sha256')!=digest or
            provenance.get('candidate_freeze_frozen_at_utc')!=snapshot.get('frozen_at_utc')):
        reasons.add('EVALUATED_OUTPUT_NOT_BOUND_TO_FROZEN_CANDIDATE')
    return reasons,frozen


def _utc_instant(value):
    if not isinstance(value, str):
        return None
    try:
        instant = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        return None
    return instant if instant.tzinfo is not None and instant.utcoffset() is not None else None


def _environment(value):
    if not isinstance(value, str):
        return None
    result = value.strip().casefold()
    return None if result in ('', 'unknown', 'unspecified', 'unverified', 'none', 'null', 'n/a', 'todo') else result


def _key(value):
    identity = tuple(value.get(k) for k in ('session_id', 'frame_id', 'sample_id', 'source_frame_sha256'))
    if (not all(isinstance(identity[i], str) and identity[i] for i in (0, 2, 3))
            or type(identity[1]) is not int or identity[1] < 0
            or not re.fullmatch(r'[0-9a-f]{64}', identity[3])):
        raise ValueError('A complete original source identity is required')
    return identity


def assess(summary, registry, protocol=None):
    """Assess one candidate using a separately frozen data-role registry.

    Each source registry entry names its original identity, role (train,
    development or final_test), real environment ID and whether it has already
    been exposed during improvement. Session and pixel overlap are forbidden
    across training/development and final testing. Unknown environments cannot
    establish cross-environment generalisation.
    """
    rules = deepcopy(DEFAULT_PROTOCOL if protocol is None else protocol)
    if rules.get('schema_version') != VERSION or summary.get('schema_version') != 'live_pipeline_evaluation_v1':
        raise ValueError('Unsupported acceptance protocol or evaluation')
    for name in ('target_precision', 'target_recall', 'match_iou'):
        v = rules.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 < v <= 1:
            raise ValueError('Invalid fixed acceptance threshold')
    for name in ('minimum_heldout_environments', 'minimum_visible_objects_per_environment'):
        if type(rules.get(name)) is not int or rules[name] < 1:
            raise ValueError('Invalid minimum independent evidence')
    if (rules['target_precision'] < .80 or rules['target_recall'] < .80
            or rules['minimum_heldout_environments'] < 2
            or rules['minimum_visible_objects_per_environment'] < 50
            or rules['match_iou'] != .50
            or rules.get('scope') != REQUIRED_SCOPE):
        raise ValueError('This goal requires P/R >= .80, two environments, 50 visible objects each, IoU .50 and the complete visible scope')
    if not isinstance(registry, dict) or not isinstance(registry.get('sources'), list):
        raise ValueError('A frozen source-role registry is required')
    sources = {}; hashes = defaultdict(set); sessions = defaultdict(set); environments = defaultdict(set)
    reasons = set()
    if rules.get('proposal_pending_user_metric_confirmation') is not False:
        reasons.add('METRIC_PROPOSAL_NOT_CONFIRMED')
    if registry.get('protocol_sha256') != canonical_protocol_sha256(rules):
        reasons.add('FROZEN_PROTOCOL_DIGEST_MISMATCH_OR_MISSING')
    frozen_at = _utc_instant(registry.get('frozen_at_utc'))
    if frozen_at is None:
        reasons.add('FROZEN_PROTOCOL_TIMESTAMP_MISSING_OR_INVALID')
    candidate_reasons,candidate_frozen_at=_candidate_binding(registry,summary,canonical_protocol_sha256(rules))
    reasons.update(candidate_reasons)
    final_hashes = set(); final_frames = set();final_environment_counts=Counter()
    for source in registry['sources']:
        key = _key(source)
        if key in sources:
            raise ValueError('Duplicate registered source identity')
        role = source.get('role')
        if role not in ('train', 'development', 'final_test'):
            raise ValueError('An explicit data role is required')
        sources[key] = source
        hashes[key[3]].add(role); sessions[key[0]].add(role)
        environment = _environment(source.get('environment_id'))
        if environment is None:
            reasons.add('UNKNOWN_ENVIRONMENT_PROVENANCE')
        else:
            environments[environment].add(role)
        if role == 'final_test':
            if source.get('complete') is not True:
                reasons.add('REGISTERED_HUMAN_REFERENCE_NOT_COMPLETE')
            if environment is not None:final_environment_counts[environment]+=1
            captured_at = _utc_instant(source.get('timestamp_utc'))
            if captured_at is None:
                reasons.add('FINAL_TEST_CAPTURE_TIMESTAMP_MISSING_OR_INVALID')
            elif frozen_at is not None and captured_at <= frozen_at:
                reasons.add('FINAL_TEST_CAPTURE_NOT_AFTER_PROTOCOL_FREEZE')
            if captured_at is not None and candidate_frozen_at is not None and captured_at<=candidate_frozen_at:
                reasons.add('FINAL_TEST_CAPTURE_NOT_AFTER_CANDIDATE_FREEZE')
            if key[3] in final_hashes:
                reasons.add('DUPLICATE_FINAL_TEST_PIXELS')
            if key[:2] in final_frames:
                reasons.add('DUPLICATE_FINAL_TEST_SESSION_FRAME')
            final_hashes.add(key[3]); final_frames.add(key[:2])
    for roles in hashes.values():
        if 'final_test' in roles and len(roles) > 1: reasons.add('PIXEL_HASH_LEAKAGE')
    for roles in sessions.values():
        if 'final_test' in roles and len(roles) > 1: reasons.add('SESSION_LEAKAGE')
    for roles in environments.values():
        if 'final_test' in roles and len(roles) > 1: reasons.add('ENVIRONMENT_NOT_HELD_OUT')
    candidate=registry.get('candidate_freeze')
    plan=candidate.get('selection_plan') if isinstance(candidate,dict) else None
    plan=plan if isinstance(plan,dict) else {}
    planned=plan.get('environment_ids')
    if isinstance(planned,list) and planned and all(_environment(item) is not None for item in planned):
        if set(final_environment_counts)!={_environment(item) for item in planned}:
            reasons.add('PREDECLARED_ENVIRONMENT_PLAN_INCOMPLETE_OR_CHANGED')
        expected_count=plan.get('frames_per_environment')
        if type(expected_count) is int and any(count!=expected_count for count in final_environment_counts.values()):
            reasons.add('PREDECLARED_FRAME_SELECTION_INCOMPLETE_OR_CHANGED')
    if summary.get('match_iou') != rules['match_iou']:
        reasons.add('EVALUATION_IOU_DIFFERS_FROM_FROZEN_PROTOCOL')
    if summary.get('unmatched_reference_count') != 0:
        reasons.add('UNMATCHED_HUMAN_REFERENCES')
    grouped = defaultdict(Counter); scored = set()
    for frame in summary.get('frame_rows', []):
        if frame.get('human_reference_available') is not True: continue
        key = _key(frame)
        if key in scored: raise ValueError('Duplicate evaluated reference')
        scored.add(key)
        source = sources.get(key)
        if source is None:
            reasons.add('UNREGISTERED_EVALUATED_SOURCE'); continue
        if source['role'] != 'final_test':
            reasons.add('DEVELOPMENT_DATA_IS_NOT_FINAL_TEST'); continue
        snapshot=registry.get('candidate_freeze')
        snapshot=snapshot if isinstance(snapshot,dict) else {}
        if (frame.get('candidate_freeze_sha256')!=registry.get('candidate_freeze_sha256') or
                frame.get('candidate_freeze_frozen_at_utc')!=snapshot.get('frozen_at_utc') or
                not registry.get('candidate_freeze_sha256')):
            reasons.add('OBSERVATION_NOT_BOUND_TO_FROZEN_CANDIDATE')
        if source.get('development_exposed') is not False:
            reasons.add('FINAL_TEST_ALREADY_EXPOSED')
        if frame.get('reference_frame_complete') is not True:
            reasons.add('INCOMPLETE_HUMAN_FRAME')
        metric = (frame.get('policies', {}).get('hybrid_actual') or {}).get('metrics')
        if not isinstance(metric, dict):
            reasons.add('MISSING_CURRENT_CANDIDATE_METRICS'); continue
        environment = _environment(source.get('environment_id'))
        if environment is None: continue
        if _environment(frame.get('test_environment_id'))!=environment:
            reasons.add('EVALUATED_ENVIRONMENT_DIFFERS_FROM_REGISTERED_SOURCE')
        for name in ('true_positive', 'false_positive', 'false_negative', 'visible_ground_truth'):
            if type(metric.get(name)) is not int or metric[name] < 0:
                raise ValueError('Metrics must be real nonnegative event counts')
        if metric['true_positive'] + metric['false_negative'] != metric['visible_ground_truth']:
            raise ValueError('True positives and misses must account for every visible reference object')
        if 'known_predictions' in metric:
            known = metric['known_predictions']
            if (type(known) is not int or known < 0
                    or metric['true_positive'] + metric['false_positive'] > known):
                raise ValueError('Accepted matches and false positives cannot exceed known predictions')
        for name in ('true_positive', 'false_positive', 'false_negative', 'visible_ground_truth'):
            grouped[environment][name] += metric[name]
        grouped[environment]['frames'] += 1
    expected = {key for key, value in sources.items() if value['role'] == 'final_test'}
    if expected != scored: reasons.add('FINAL_TEST_COVERAGE_INCOMPLETE_OR_WRONG_SPLIT')
    if len(grouped) < rules['minimum_heldout_environments']:
        reasons.add('INSUFFICIENT_INDEPENDENT_HELDOUT_ENVIRONMENTS')
    metrics = {}
    for environment, count in grouped.items():
        tp, fp, fn = (count[k] for k in ('true_positive','false_positive','false_negative'))
        precision = tp/(tp+fp) if tp+fp else None
        recall = tp/(tp+fn) if tp+fn else None
        metrics[environment] = {**count, 'precision':precision, 'recall':recall}
        if count['visible_ground_truth'] < rules['minimum_visible_objects_per_environment']:
            reasons.add('TOO_FEW_VISIBLE_OBJECTS_IN_A_HELDOUT_ENVIRONMENT')
        if precision is None or precision < rules['target_precision']:
            reasons.add('HELDOUT_PRECISION_BELOW_TARGET')
        if recall is None or recall < rules['target_recall']:
            reasons.add('HELDOUT_RECALL_BELOW_TARGET')
    return {'schema_version':VERSION, 'achieved':not reasons, 'status':'PASS' if not reasons else 'NOT_MET',
        'reasons':sorted(reasons), 'fixed_protocol':rules, 'heldout_environment_metrics':metrics,
        'registered_source_count':len(sources), 'scored_source_count':len(scored),
        'heldout_environment_count':len(grouped), 'new_api_calls':0, 'training_started':False,
        'candidate_freeze_sha256':registry.get('candidate_freeze_sha256'),
        'limitations':['Passing is evidence for the declared sampled environments and object scope, not every future environment or object.',
                      'This gate cannot establish correctness of human labels or whether dataset provenance declarations are truthful.',
                      'Protocol/candidate digests and declared timestamps detect inconsistent exports; they do not independently prove capture time or prevent dishonest declarations.',
                      'This pure check validates declared candidate bindings; the assessment CLI must additionally verify artifact files. Neither proves an untrusted external process actually used those files.']}
