"""Synthetic acceptance contracts, not real-world model accuracy evidence."""
from copy import deepcopy
import unittest
from data_collection.Camera.recognition_improvement_protocol import (
    DEFAULT_PROTOCOL, assess, canonical_protocol_sha256,canonical_candidate_sha256)


def confirmed_protocol():
    protocol = deepcopy(DEFAULT_PROTOCOL)
    protocol['proposal_pending_user_metric_confirmation'] = False
    return protocol


def example(protocol=None):
    rules=DEFAULT_PROTOCOL if protocol is None else protocol
    configuration={'model':'synthetic-only','selection_plan':{'environment_ids':['unseen_room_a','unseen_room_b'],
        'frames_per_environment':1,'sampling_rule':'fixed times before model outputs are known','outcome_independent':True}}
    candidate={'schema_version':'camera_candidate_freeze_v1','protocol_sha256':canonical_protocol_sha256(rules),
               'frozen_at_utc':'2026-12-08T10:01:00+00:00','configuration':configuration,
               'configuration_sha256':canonical_candidate_sha256(configuration),'selection_plan':deepcopy(configuration['selection_plan']),
               'artifacts':[{'kind':'code','path':'synthetic/app.py','sha256':'a'*64,'bytes':100},
                            {'kind':'model','path':'synthetic/model.pt','sha256':'b'*64,'bytes':100}]}
    digest=canonical_candidate_sha256(candidate)
    registry = {'sources':[], 'frozen_at_utc':'2026-12-08T10:00:00+00:00',
                'protocol_sha256':canonical_protocol_sha256(rules),'candidate_freeze':candidate,
                'candidate_freeze_sha256':digest}
    rows = []
    for index, environment in enumerate(('unseen_room_a','unseen_room_b')):
        identity = {'session_id':f'heldout_{index}','frame_id':index,'sample_id':f'sample{index}',
                    'source_frame_sha256':str(index+1)*64}
        registry['sources'].append({**identity,'role':'final_test','environment_id':environment,
            'development_exposed':False,'complete':True, 'timestamp_utc':'2026-12-08T11:00:00Z'})
        rows.append({**identity,'human_reference_available':True,'reference_frame_complete':True,
            'test_environment_id':environment,
            'candidate_freeze_sha256':digest,'candidate_freeze_frozen_at_utc':candidate['frozen_at_utc'],
            'policies':{'hybrid_actual':{'metrics':{'true_positive':80,'false_positive':20,
                'false_negative':20,'visible_ground_truth':100}}}})
    return {'schema_version':'live_pipeline_evaluation_v1','match_iou':.5,'unmatched_reference_count':0,'frame_rows':rows,
            'comparison_provenance':{'candidate_freeze_sha256':digest,'candidate_freeze_frozen_at_utc':candidate['frozen_at_utc']}}, registry


class ImprovementProtocolTests(unittest.TestCase):
    def test_recorded_environment_cannot_be_relabelled_as_another_test_environment(self):
        summary,registry=example();summary['frame_rows'][0]['test_environment_id']='a_different_room'
        self.assertIn('EVALUATED_ENVIRONMENT_DIFFERS_FROM_REGISTERED_SOURCE',assess(summary,registry)['reasons'])
        summary,registry=example();summary['frame_rows'][0]['candidate_freeze_sha256']='e'*64
        self.assertIn('OBSERVATION_NOT_BOUND_TO_FROZEN_CANDIDATE',assess(summary,registry)['reasons'])
    def test_summary_cannot_upgrade_an_incomplete_registered_human_review(self):
        for value in (False,None,1,'true'):
            summary,registry=example();registry['sources'][0]['complete']=value
            result=assess(summary,registry)
            self.assertFalse(result['achieved'])
            self.assertIn('REGISTERED_HUMAN_REFERENCE_NOT_COMPLETE',result['reasons'])

    def test_predeclared_environments_and_frame_counts_cannot_be_selected_afterwards(self):
        summary,registry=example();registry['sources'][1]['environment_id']='a_different_room'
        self.assertIn('PREDECLARED_ENVIRONMENT_PLAN_INCOMPLETE_OR_CHANGED',assess(summary,registry)['reasons'])
        summary,registry=example()
        extra=deepcopy(registry['sources'][0]);extra.update(frame_id=99,sample_id='extra',source_frame_sha256='e'*64)
        registry['sources'].append(extra)
        self.assertIn('PREDECLARED_FRAME_SELECTION_INCOMPLETE_OR_CHANGED',assess(summary,registry)['reasons'])

    def test_scores_cannot_pass_without_a_bound_frozen_candidate(self):
        summary,registry=example();registry.pop('candidate_freeze')
        self.assertIn('CANDIDATE_NOT_FROZEN',assess(summary,registry)['reasons'])
        summary,registry=example();registry['candidate_freeze_sha256']='e'*64
        self.assertIn('CANDIDATE_FREEZE_DIGEST_MISMATCH',assess(summary,registry)['reasons'])
        summary,registry=example();summary['comparison_provenance']['candidate_freeze_sha256']='e'*64
        self.assertIn('EVALUATED_OUTPUT_NOT_BOUND_TO_FROZEN_CANDIDATE',assess(summary,registry)['reasons'])
        for value in ('invalid',[],[1]):
            summary,registry=example();registry['candidate_freeze']=value
            self.assertFalse(assess(summary,registry)['achieved'])
        summary,registry=example();registry['candidate_freeze']['selection_plan']=[1]
        self.assertIn('INVALID_PREDECLARED_SELECTION_PLAN',assess(summary,registry)['reasons'])

    def test_candidate_must_precede_capture_and_match_protocol_and_config(self):
        summary,registry=example();registry['sources'][0]['timestamp_utc']='2026-12-08T10:00:30Z'
        self.assertIn('FINAL_TEST_CAPTURE_NOT_AFTER_CANDIDATE_FREEZE',assess(summary,registry)['reasons'])
        for key,value,reason in [('protocol_sha256','e'*64,'CANDIDATE_PROTOCOL_MISMATCH'),
                                 ('configuration_sha256','e'*64,'INVALID_CANDIDATE_CONFIGURATION'),
                                 ('artifacts',[],'INVALID_CANDIDATE_ARTIFACT_MANIFEST')]:
            summary,registry=example();registry['candidate_freeze'][key]=value
            self.assertIn(reason,assess(summary,registry)['reasons'])

    def test_synthetic_pass_requires_both_metrics_in_both_environments(self):
        protocol=confirmed_protocol(); summary, registry = example(protocol)
        self.assertTrue(assess(summary,registry,protocol)['achieved'])
        summary['frame_rows'][1]['policies']['hybrid_actual']['metrics']['false_negative']=21
        summary['frame_rows'][1]['policies']['hybrid_actual']['metrics']['visible_ground_truth']=101
        result=assess(summary,registry,protocol)
        self.assertFalse(result['achieved'])
        self.assertIn('HELDOUT_RECALL_BELOW_TARGET',result['reasons'])

    def test_development_scores_even_one_hundred_percent_do_not_pass(self):
        summary, registry=example()
        for s in registry['sources']:s['role']='development';s['development_exposed']=True
        self.assertIn('DEVELOPMENT_DATA_IS_NOT_FINAL_TEST',assess(summary,registry)['reasons'])

    def test_same_session_or_same_pixels_cannot_be_split_into_final_test(self):
        for field in ('session_id','source_frame_sha256'):
            summary, registry=example();extra=deepcopy(registry['sources'][0])
            extra.update(frame_id=99,sample_id='different',role='train',environment_id='training_room')
            if field=='session_id':extra['source_frame_sha256']='a'*64
            else:extra['session_id']='different_session'
            registry['sources'].append(extra)
            result=assess(summary,registry)
            self.assertFalse(result['achieved'])
            self.assertIn('SESSION_LEAKAGE' if field=='session_id' else 'PIXEL_HASH_LEAKAGE',result['reasons'])

    def test_unknown_or_reused_environments_cannot_establish_generalisation(self):
        summary, registry=example();registry['sources'][0]['environment_id']=None
        self.assertIn('UNKNOWN_ENVIRONMENT_PROVENANCE',assess(summary,registry)['reasons'])
        summary, registry=example();extra=deepcopy(registry['sources'][0])
        extra.update(session_id='train',sample_id='train',source_frame_sha256='c'*64,role='train')
        registry['sources'].append(extra)
        self.assertIn('ENVIRONMENT_NOT_HELD_OUT',assess(summary,registry)['reasons'])

    def test_exposure_small_sample_partial_frame_and_changed_iou_fail(self):
        summary, registry=example();registry['sources'][0]['development_exposed']=True
        summary['match_iou']=.3;summary['frame_rows'][0]['reference_frame_complete']=False
        summary['frame_rows'][1]['policies']['hybrid_actual']['metrics'].update(
            true_positive=8, false_negative=2, visible_ground_truth=10)
        result=assess(summary,registry)
        for reason in ('FINAL_TEST_ALREADY_EXPOSED','INCOMPLETE_HUMAN_FRAME',
                       'EVALUATION_IOU_DIFFERS_FROM_FROZEN_PROTOCOL','TOO_FEW_VISIBLE_OBJECTS_IN_A_HELDOUT_ENVIRONMENT'):
            self.assertIn(reason,result['reasons'])

    def test_unregistered_or_unscored_sources_and_duplicate_identities_fail(self):
        summary, registry=example();registry['sources'].pop()
        self.assertIn('UNREGISTERED_EVALUATED_SOURCE',assess(summary,registry)['reasons'])
        summary, registry=example();summary['frame_rows'].pop()
        self.assertIn('FINAL_TEST_COVERAGE_INCOMPLETE_OR_WRONG_SPLIT',assess(summary,registry)['reasons'])
        summary, registry=example();registry['sources'].append(deepcopy(registry['sources'][0]))
        with self.assertRaises(ValueError):assess(summary,registry)

    def test_pending_metric_proposal_cannot_claim_achievement(self):
        protocol=deepcopy(DEFAULT_PROTOCOL)
        protocol['proposal_pending_user_metric_confirmation']=True
        summary,registry=example(protocol)
        result=assess(summary,registry,protocol)
        self.assertFalse(result['achieved'])
        self.assertIn('METRIC_PROPOSAL_NOT_CONFIRMED',result['reasons'])

    def test_default_metric_is_explicit_working_assumption_not_user_confirmation(self):
        summary,registry=example()
        result=assess(summary,registry)
        self.assertNotIn('METRIC_PROPOSAL_NOT_CONFIRMED',result['reasons'])
        self.assertEqual(DEFAULT_PROTOCOL['metric_definition_source'],
                         'assistant_explicit_working_assumption_not_user_confirmation')

    def test_caller_cannot_weaken_goal_thresholds_scope_or_iou(self):
        for name,value in (('target_precision',.79),('target_recall',.79),
                           ('minimum_heldout_environments',1),
                           ('minimum_visible_objects_per_environment',49),
                           ('match_iou',.3),('scope','only_easy_bottles')):
            with self.subTest(name=name):
                protocol=confirmed_protocol();protocol[name]=value
                summary,registry=example(protocol)
                with self.assertRaises(ValueError):assess(summary,registry,protocol)

    def test_protocol_digest_binds_confirmation_and_thresholds(self):
        protocol=confirmed_protocol();summary,registry=example(protocol)
        for digest in (None,'0'*64):
            with self.subTest(digest=digest):
                registry['protocol_sha256']=digest
                self.assertIn('FROZEN_PROTOCOL_DIGEST_MISMATCH_OR_MISSING',
                              assess(summary,registry,protocol)['reasons'])
        registry['protocol_sha256']=canonical_protocol_sha256(protocol)
        protocol['target_precision']=.9
        self.assertIn('FROZEN_PROTOCOL_DIGEST_MISMATCH_OR_MISSING',
                      assess(summary,registry,protocol)['reasons'])

    def test_protocol_must_precede_capture_with_aware_timestamps(self):
        protocol=confirmed_protocol()
        for captured in (None,'2026-12-08T11:00:00','not-a-date',
                         '2026-12-08T10:00:00Z','2026-12-08T09:59:59Z'):
            with self.subTest(captured=captured):
                summary,registry=example(protocol)
                registry['sources'][0]['timestamp_utc']=captured
                self.assertFalse(assess(summary,registry,protocol)['achieved'])
        for frozen in (None,'2026-12-08T10:00:00','invalid'):
            with self.subTest(frozen=frozen):
                summary,registry=example(protocol);registry['frozen_at_utc']=frozen
                self.assertIn('FROZEN_PROTOCOL_TIMESTAMP_MISSING_OR_INVALID',
                              assess(summary,registry,protocol)['reasons'])
        summary,registry=example(protocol)
        registry['frozen_at_utc']='2026-12-08T11:00:00+01:00'
        self.assertTrue(assess(summary,registry,protocol)['achieved'])

    def test_counts_cannot_invent_true_positives_or_extra_predictions(self):
        for changes in ({'true_positive':1000}, {'false_negative':0},
                        {'known_predictions':99}, {'known_predictions':True}):
            with self.subTest(changes=changes):
                protocol=confirmed_protocol();summary,registry=example(protocol)
                summary['frame_rows'][0]['policies']['hybrid_actual']['metrics'].update(changes)
                with self.assertRaises(ValueError):assess(summary,registry,protocol)

    def test_copied_pixels_or_same_session_frame_cannot_inflate_evidence(self):
        for change,reason in (({'source_frame_sha256':'1'*64},'DUPLICATE_FINAL_TEST_PIXELS'),
                              ({'session_id':'heldout_0','frame_id':0},'DUPLICATE_FINAL_TEST_SESSION_FRAME')):
            with self.subTest(reason=reason):
                protocol=confirmed_protocol();summary,registry=example(protocol)
                registry['sources'][1].update(change);summary['frame_rows'][1].update(change)
                self.assertIn(reason,assess(summary,registry,protocol)['reasons'])

    def test_unknown_environment_literals_and_whitespace_aliases_fail(self):
        for environment in ('UNKNOWN',' unknown ','n/a','unverified'):
            with self.subTest(environment=environment):
                protocol=confirmed_protocol();summary,registry=example(protocol)
                registry['sources'][0]['environment_id']=environment
                self.assertIn('UNKNOWN_ENVIRONMENT_PROVENANCE',
                              assess(summary,registry,protocol)['reasons'])
        protocol=confirmed_protocol();summary,registry=example(protocol)
        extra=deepcopy(registry['sources'][0])
        extra.update(session_id='train',sample_id='train',source_frame_sha256='c'*64,
                     role='train',environment_id=' Unseen_Room_A ')
        registry['sources'].append(extra)
        self.assertIn('ENVIRONMENT_NOT_HELD_OUT',assess(summary,registry,protocol)['reasons'])

    def test_truthy_non_boolean_reference_flag_cannot_count_a_frame(self):
        protocol=confirmed_protocol();summary,registry=example(protocol)
        summary['frame_rows'][0]['human_reference_available']='true'
        self.assertIn('FINAL_TEST_COVERAGE_INCOMPLETE_OR_WRONG_SPLIT',
                      assess(summary,registry,protocol)['reasons'])


if __name__=='__main__':unittest.main()
