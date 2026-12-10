"""Synthetic independent AI references; no API, camera, image or human GT I/O."""
from copy import deepcopy
import csv
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

from data_collection.Camera import ai_pose_evaluation as EVAL


POSITIONS = {11:(100.,70.),12:(150.,70.),13:(85.,110.),14:(165.,110.),15:(70.,145.),16:(180.,145.)}


def observation(offset=0):
    return {'status':'OK','model_name':'synthetic_pose.task','landmarks':[
        {'pose_index':0,'landmark_id':identifier,'landmark_name':EVAL.JOINTS[identifier],
         'x':(x+offset)/320,'y':y/240,'z':-.1,'model_x':(x+offset)/320,
         'model_y':y/240,'model_z':-.1,'visibility':.99,'presence':.98,'reliable':True,
         'reliability_status':'RELIABLE','reliability_reasons':[],
         'analysis_x':(x+offset)/320,'analysis_y':y/240}
        for identifier,(x,y) in POSITIONS.items()]}


def sample(identifier='sample-1',frame_id=1):
    return {'sample_id':identifier,'session_id':'synthetic_session','frame_id':frame_id,
        'timestamp_utc':'2099-01-01T12:00:00Z','width':320,'height':240,
        'image_path':'original-not-opened.png','image_sha256':'synthetic-hash',
        'scenario_prompt':'typing','pair_frame':{'session_id':'synthetic_session','frame_id':frame_id,
        'frame_width':320,'frame_height':240,'comparison_eligible':True,'branches':{
            name:{'raw':observation(offset),'filtered':observation(offset)}
            for name,offset in (('full',0),('heavy',10))}}}


def annotation(identifier='sample-1'):
    return {'sample_id':identifier,'status':'ok','model':'synthetic_vision','response_id':'response-1',
        'prompt_version':'synthetic-v1','revision':1,'image_sha256':'synthetic-hash',
        'joints':[{'landmark_id':joint,'landmark_name':name,'visibility':'visible',
                   'x_px':POSITIONS[joint][0],'y_px':POSITIONS[joint][1],
                   'confidence':.95,'reason':'synthetic independent visible reference'}
                  for joint,name in EVAL.JOINTS.items()]}


def point(observation,identifier=15):
    return next(item for item in observation['landmarks'] if item['landmark_id']==identifier)


def metric(results,model='full',policy='filtered',identifier=15):
    return next(row for row in results['metrics'] if
                (row['model_key'],row['policy'],row['landmark_id'])==(model,policy,identifier))


def detail(results,model='full',policy='filtered',identifier=15):
    return next(row for row in results['per_joint'] if
                (row['model_key'],row['policy'],row['landmark_id'])==(model,policy,identifier))


class AIReferenceEvaluationTests(unittest.TestCase):
    def test_independent_visible_reference_errors_and_coverage_have_ai_provenance(self):
        selected,labels=sample(),annotation()
        before=deepcopy((selected,labels))
        results=EVAL.evaluate_samples([selected],[labels])
        self.assertEqual((selected,labels),before)
        self.assertEqual(results['reference_source'],'ai_unverified')
        self.assertTrue(results['not_human_ground_truth'])
        self.assertEqual(results['usable_ai_reference_joint_count'],6)
        self.assertEqual(len(results['metrics']),28)
        self.assertEqual(len(results['per_joint']),24)
        self.assertEqual(metric(results,identifier=-1)['mean_pixel_error'],0.)
        self.assertEqual(metric(results,'heavy','raw',-1)['mean_pixel_error'],10.)
        self.assertEqual(metric(results)['reference_coverage'],1.)
        self.assertEqual(results['annotation_provenance'][0]['response_id'],'response-1')
        self.assertEqual(results['annotation_provenance'][0]['prompt_version'],'synthetic-v1')

    def test_low_confidence_coordinates_are_null_and_do_not_enter_error_denominator(self):
        labels=annotation()
        point({'landmarks':labels['joints']})['confidence']=.6
        results=EVAL.evaluate_samples([sample()],[labels])
        for model in EVAL.MODELS:
            for policy in EVAL.POLICIES:
                row=detail(results,model,policy)
                self.assertFalse(row['ai_reference_usable'])
                self.assertIsNone(row['reference_x_px'])
                self.assertIsNone(row['reference_y_px'])
                self.assertIsNone(row['pixel_error'])
                self.assertIsNone(metric(results,model,policy)['reference_coverage'])
        self.assertEqual(results['usable_ai_reference_joint_count'],5)
        self.assertIn('ai_low_confidence',next(row for row in results['review'] if row['landmark_id']==15)['review_reasons_json'])

    def test_occluded_and_uncertain_have_no_coordinate_errors_and_are_not_true_error_claims(self):
        labels=annotation()
        point({'landmarks':labels['joints']},15).update(visibility='occluded',x_px=None,y_px=None)
        point({'landmarks':labels['joints']},16).update(visibility='uncertain',x_px=None,y_px=None)
        results=EVAL.evaluate_samples([sample()],[labels])
        self.assertEqual(results['usable_ai_reference_joint_count'],4)
        self.assertIsNone(detail(results)['pixel_error'])
        self.assertIsNone(detail(results,identifier=16)['pixel_error'])
        self.assertEqual(metric(results)['accepted_against_ai_nonvisible_count'],1)
        self.assertEqual(metric(results)['accepted_reference_disagreement_rate'],1.)
        self.assertIsNone(metric(results,identifier=16)['accepted_reference_disagreement_rate'])
        self.assertIn('full_accepted_ai_occluded_reference',next(row for row in results['review'] if row['landmark_id']==15)['review_reasons_json'])

    def test_nonvisible_ai_invented_coordinates_are_rejected_without_reusing_them(self):
        labels=annotation()
        point({'landmarks':labels['joints']}).update(visibility='occluded',x_px=12.,y_px=13.)
        results=EVAL.evaluate_samples([sample()],[labels])
        row=detail(results)
        self.assertIsNone(row['reference_x_px'])
        self.assertIsNone(row['pixel_error'])
        self.assertIn('ai_nonvisible_coordinates_rejected',row['ai_reference_reasons_json'])
        self.assertEqual(metric(results)['accepted_certain_ai_reference_count'],0)

    def test_model_missing_wrist_counts_missing_against_visible_reference(self):
        selected=sample()
        for policy in EVAL.POLICIES:
            obs=selected['pair_frame']['branches']['full'][policy]
            obs['landmarks']=[p for p in obs['landmarks'] if p['landmark_id']!=15]
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertEqual(metric(results)['reference_coverage'],0.)
        self.assertEqual(metric(results)['missing_reference_count'],1)
        self.assertEqual(metric(results)['model_missing_visible_count'],1)
        self.assertIsNone(metric(results)['mean_pixel_error'])
        self.assertEqual(metric(results,'heavy')['reference_coverage'],1.)

    def test_reasonable_raw_wrist_rejected_by_reliability_is_separate_from_missing_model(self):
        selected=sample()
        point(selected['pair_frame']['branches']['full']['filtered']).update(
            reliable=False,reliability_status='UNKNOWN',analysis_x=None,analysis_y=None,
            reliability_reasons=['synthetic_geometry_rejection'])
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertEqual(metric(results,'full','raw')['mean_pixel_error'],0.)
        self.assertEqual(metric(results,'full','raw')['reference_coverage'],1.)
        self.assertEqual(metric(results)['reference_coverage'],0.)
        self.assertEqual(metric(results)['possible_reasonable_rejection_count'],1)
        self.assertEqual(metric(results)['model_missing_visible_count'],0)
        self.assertIsNone(metric(results)['mean_pixel_error'])
        self.assertIn('full_possible_reasonable_joint_rejected',next(row for row in results['review'] if row['landmark_id']==15)['review_reasons_json'])

    def test_accepted_large_reference_distance_generates_review_for_each_policy(self):
        selected=sample()
        for policy in EVAL.POLICIES:
            point(selected['pair_frame']['branches']['full'][policy]).update(
                x=(POSITIONS[15][0]+50)/320,analysis_x=(POSITIONS[15][0]+50)/320)
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertEqual(metric(results)['mean_pixel_error'],50.)
        self.assertEqual(metric(results)['visible_large_reference_disagreement_count'],1)
        self.assertEqual(metric(results)['accepted_reference_disagreement_rate'],1.)
        reasons=next(row for row in results['review'] if row['landmark_id']==15)['review_reasons_json']
        self.assertIn('full_raw_far_from_ai_reference',reasons)
        self.assertIn('full_filtered_far_from_ai_reference',reasons)
        self.assertIn('full_heavy_raw_position_disagreement',reasons)

    def test_raw_out_of_frame_distance_is_not_clamped_or_hidden_as_a_good_error(self):
        selected=sample()
        point(selected['pair_frame']['branches']['full']['raw']).update(x=1.25)
        point(selected['pair_frame']['branches']['full']['filtered']).update(
            x=1.25,reliable=False,analysis_x=None,analysis_y=None)
        results=EVAL.evaluate_samples([selected],[annotation()])
        raw=metric(results,'full','raw')
        self.assertEqual(raw['mean_pixel_error'],330.)
        self.assertEqual(raw['reference_coverage'],0.)
        self.assertEqual(raw['out_of_frame_prediction_count'],1)
        self.assertIsNone(metric(results)['mean_pixel_error'])

    def test_explicit_null_analysis_does_not_fall_back_to_raw_even_if_flag_is_true(self):
        selected=sample()
        point(selected['pair_frame']['branches']['full']['filtered'])['analysis_x']=None
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertFalse(detail(results)['prediction_accepted'])
        self.assertIsNone(detail(results)['prediction_x_px'])
        self.assertEqual(metric(results)['reference_coverage'],0.)

    def test_normalized_upper_bound_is_outside_but_raw_pixel_evidence_is_preserved(self):
        for axis,dimension in (('x',320),('y',240)):
            with self.subTest(axis=axis):
                selected=sample()
                point(selected['pair_frame']['branches']['full']['raw'])[axis]=1.
                point(selected['pair_frame']['branches']['full']['filtered']).update(
                    {axis:1.,'analysis_'+axis:1.})
                results=EVAL.evaluate_samples([selected],[annotation()])
                self.assertEqual(metric(results,'full','raw')['reference_coverage'],0.)
                self.assertEqual(metric(results,'full','raw')['out_of_frame_prediction_count'],1)
                self.assertIsNotNone(detail(results,'full','raw')['pixel_error'])
                self.assertEqual(detail(results,'full','raw')['raw_'+axis+'_px'],dimension)
                self.assertFalse(detail(results)['prediction_accepted'])
                self.assertIsNone(detail(results)['pixel_error'])
                self.assertEqual(detail(results)['raw_'+axis+'_px'],dimension)

    def test_failed_raw_cannot_accept_stale_successful_filtered_coordinates(self):
        selected=sample()
        selected['pair_frame']['branches']['full']['raw']['status']='ERROR'
        results=EVAL.evaluate_samples([selected],[annotation()])
        row=detail(results)
        self.assertFalse(row['prediction_accepted'])
        self.assertFalse(row['prediction_returned'])
        self.assertIsNone(row['prediction_x_px'])
        self.assertIsNone(row['pixel_error'])
        self.assertEqual(row['raw_x_px'],POSITIONS[15][0])
        self.assertEqual(row['filtered_status'],'INVALID_SOURCE')
        self.assertIn('filtered_source_raw_not_successful',row['model_reasons_json'])
        self.assertIn('full_filtered_source_raw_not_successful',
            next(item for item in results['review'] if item['landmark_id']==15)['review_reasons_json'])
        self.assertEqual(metric(results)['reference_coverage'],0.)
        self.assertIsNone(metric(results)['mean_pixel_error'])
        self.assertIsNone(detail(results,'full','raw')['pixel_error'])
        self.assertEqual(metric(results,'heavy')['reference_coverage'],1.)

    def test_filtered_timestamp_must_match_raw_and_sample_utc_must_match_pair(self):
        selected=sample()
        selected['pair_frame']['branches']['full']['raw']['timestamp_ms']=100
        selected['pair_frame']['branches']['full']['filtered']['timestamp_ms']=99
        results=EVAL.evaluate_samples([selected],[annotation()])
        row=detail(results)
        self.assertFalse(row['prediction_accepted'])
        self.assertIsNone(row['pixel_error'])
        self.assertEqual(row['raw_x_px'],POSITIONS[15][0])
        self.assertEqual(row['raw_y_px'],POSITIONS[15][1])
        self.assertEqual(metric(results,'full','raw')['mean_pixel_error'],0.)
        self.assertEqual(metric(results,'full','raw')['reference_coverage'],1.)
        self.assertEqual(metric(results)['reference_coverage'],0.)
        self.assertEqual(metric(results)['possible_reasonable_rejection_count'],0)
        self.assertIn('filtered_source_timestamp_mismatch',row['model_reasons_json'])
        self.assertIn('full_filtered_source_timestamp_mismatch',
            next(item for item in results['review'] if item['landmark_id']==15)['review_reasons_json'])
        selected['pair_frame']['timestamp_utc']='2099-01-01T12:00:01Z'
        with self.assertRaisesRegex(ValueError,'timestamp_utc'):
            EVAL.evaluate_samples([selected],[annotation()])

    def test_ineligible_pair_keeps_raw_coordinates_but_never_enters_error_or_coverage(self):
        selected=sample()
        selected['pair_frame']['comparison_eligible']=False
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertEqual(results['evaluation_status'],'not_evaluated_no_eligible_paired_predictions')
        self.assertEqual(results['usable_ai_reference_joint_count'],6)
        self.assertEqual(results['eligible_ai_reference_joint_count'],0)
        self.assertEqual(results['ineligible_paired_sample_count'],1)
        for row in results['per_joint']:
            self.assertFalse(row['comparison_eligible'])
            self.assertIsNotNone(row['raw_x_px'])
            self.assertIsNotNone(row['raw_y_px'])
            self.assertIsNone(row['pixel_error'])
            self.assertFalse(row['missing_visible_reference'])
            self.assertFalse(row['possible_reasonable_rejection'])
        for row in results['metrics']:
            self.assertEqual(row['eligible_sample_joint_count'],0)
            self.assertEqual(row['usable_ai_reference_count'],0)
            self.assertEqual(row['pixel_error_count'],0)
            self.assertIsNone(row['reference_coverage'])
            self.assertIsNone(row['mean_pixel_error'])
        self.assertTrue(all('shared_person_roi_unavailable' in row['review_reasons_json'] for row in results['review']))
        # An unusable pair cannot inflate or penalize a different valid frame.
        mixed=EVAL.evaluate_samples([selected,sample('sample-2',2)],[annotation(),annotation('sample-2')])
        self.assertEqual(metric(mixed,identifier=-1)['sample_joint_count'],12)
        self.assertEqual(metric(mixed,identifier=-1)['eligible_sample_joint_count'],6)
        self.assertEqual(metric(mixed,identifier=-1)['ineligible_pair_joint_count'],6)
        self.assertEqual(metric(mixed,identifier=-1)['reference_coverage'],1.)
        self.assertEqual(metric(mixed,identifier=-1)['mean_pixel_error'],0.)

    def test_missing_ai_or_api_error_is_unevaluated_instead_of_zero_error(self):
        for labels in ([],[dict(sample_id='sample-1',status='error',model='synthetic',joints=[])]):
            with self.subTest(labels=labels):
                results=EVAL.evaluate_samples([sample()],labels)
                self.assertEqual(results['usable_ai_reference_joint_count'],0)
                self.assertEqual(results['unavailable_ai_reference_joint_count'],6)
                self.assertEqual(results['evaluation_status'],'not_evaluated_no_usable_ai_coordinates')
                self.assertIsNone(metric(results,identifier=-1)['mean_pixel_error'])
                self.assertIsNone(metric(results,identifier=-1)['reference_coverage'])
                self.assertEqual(results['review_sample_count'],1)

    def test_ai_duplicate_landmark_and_mismatched_anatomical_name_are_unusable(self):
        labels=annotation()
        labels['joints'].append(deepcopy(point({'landmarks':labels['joints']})))
        results=EVAL.evaluate_samples([sample()],[labels])
        self.assertEqual(results['usable_ai_reference_joint_count'],5)
        self.assertIn('ai_duplicate_joint_id',detail(results)['ai_reference_reasons_json'])
        labels=annotation()
        point({'landmarks':labels['joints']})['landmark_name']='right_wrist'
        results=EVAL.evaluate_samples([sample()],[labels])
        self.assertIn('ai_landmark_identity_mismatch',detail(results)['ai_reference_reasons_json'])
        self.assertIsNone(detail(results)['pixel_error'])

    def test_anatomical_side_uncertainty_excludes_all_coordinates(self):
        labels=annotation()
        labels['left_right_uncertain']=True
        results=EVAL.evaluate_samples([sample()],[labels])
        self.assertEqual(results['usable_ai_reference_joint_count'],0)
        self.assertTrue(all(row['reference_x_px'] is None for row in results['per_joint']))

    def test_client_false_anatomical_side_contract_vetoes_visible_and_occluded_references(self):
        for visibility in ('visible','occluded'):
            with self.subTest(visibility=visibility):
                labels=annotation()
                labels['anatomical_sides_unambiguous']=False
                if visibility=='occluded':
                    for joint in labels['joints']:
                        joint.update(visibility='occluded',x_px=None,y_px=None)
                results=EVAL.evaluate_samples([sample()],[labels])
                self.assertEqual(results['usable_ai_reference_joint_count'],0)
                self.assertEqual(results['unavailable_ai_reference_reason_counts']['ai_anatomical_identity_uncertain'],6)
                for row in results['per_joint']:
                    self.assertFalse(row['ai_reference_usable'])
                    self.assertIsNone(row['reference_x_px'])
                    self.assertIsNone(row['reference_y_px'])
                    self.assertIsNone(row['pixel_error'])
                    self.assertIn('ai_anatomical_identity_uncertain',row['ai_reference_reasons_json'])
                for row in results['metrics']:
                    self.assertIsNone(row['reference_coverage'])
                    self.assertEqual(row['accepted_certain_ai_reference_count'],0)
                    self.assertEqual(row['accepted_against_ai_nonvisible_count'],0)
                self.assertTrue(all('ai_anatomical_identity_uncertain' in row['review_reasons_json']
                                    for row in results['review']))

    def test_model_duplicate_joint_id_cannot_silently_choose_the_best_prediction(self):
        selected=sample()
        selected['pair_frame']['branches']['full']['raw']['landmarks'].append(
            deepcopy(point(selected['pair_frame']['branches']['full']['raw'])))
        results=EVAL.evaluate_samples([selected],[annotation()])
        self.assertEqual(metric(results,'full','raw')['model_missing_visible_count'],1)
        self.assertIn('full_duplicate_landmark_identity',next(row for row in results['review'] if row['landmark_id']==15)['review_reasons_json'])

    def test_wrong_hash_duplicate_sample_or_source_and_dimensions_are_rejected(self):
        cases=[]
        labels=annotation(); labels['image_sha256']='wrong'
        cases.append(([sample()],[labels]))
        cases.append(([sample(),sample()],[annotation()]))
        cases.append(([sample(),sample('sample-2')],[annotation()]))
        wrong=sample(); wrong['pair_frame']['frame_width']=640
        cases.append(([wrong],[annotation()]))
        wrong=sample(); wrong['pair_frame']['frame_id']=2
        cases.append(([wrong],[annotation()]))
        for selected,labels in cases:
            with self.subTest(selected=selected),self.assertRaises(ValueError):
                EVAL.evaluate_samples(selected,labels)

    def test_explicit_ai_revision_selects_latest_and_keeps_response_provenance(self):
        first=annotation()
        second=annotation()
        second.update(revision=2,response_id='response-2',prompt_version='synthetic-v2')
        point({'landmarks':second['joints']})['x_px']+=10
        results=EVAL.evaluate_samples([sample()],[second,first])
        self.assertEqual(metric(results)['mean_pixel_error'],10.)
        self.assertEqual(results['annotation_provenance'][0]['response_id'],'response-2')
        conflict=annotation(); conflict['response_id']='conflict'
        with self.assertRaises(ValueError): EVAL.evaluate_samples([sample()],[first,conflict])

    def test_nan_ai_values_do_not_leak_into_json_or_error_computations(self):
        labels=annotation()
        point({'landmarks':labels['joints']}).update(x_px=float('nan'),confidence=float('nan'))
        results=EVAL.evaluate_samples([sample()],[labels])
        self.assertIsNone(detail(results)['reference_x_px'])
        json.dumps(results,allow_nan=False)

    def test_empty_inputs_are_unmeasured_and_threshold_validation_is_strict(self):
        results=EVAL.evaluate_samples([],[])
        self.assertEqual(results['sample_count'],0)
        self.assertTrue(all(row['mean_pixel_error'] is None for row in results['metrics']))
        for options in ({'pixel_threshold':-1},{'min_ai_confidence':1.1},{'pixel_threshold':float('nan')}):
            with self.subTest(options=options),self.assertRaises(ValueError):
                EVAL.evaluate_samples([],[],**options)

    def test_writes_independent_unique_files_and_preserves_human_truth_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            historical=root/'pose_ground_truth_v1.csv'
            original=b'old,human,truth\nretain,all,records\n'
            historical.write_bytes(original)
            results=EVAL.evaluate_samples([sample()],[annotation()])
            first=EVAL.write_evaluation(root,results)
            second=EVAL.write_evaluation(root,results)
            self.assertEqual(set(first),{'metrics','per_joint','review','summary_json','report'})
            self.assertTrue(all(path.exists() for path in first.values()))
            self.assertFalse(set(first.values()) & set(second.values()))
            self.assertEqual(historical.read_bytes(),original)
            with first['metrics'].open(encoding='utf-8-sig',newline='') as stream:
                rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),28)
            self.assertTrue(all(row['reference_source']=='ai_unverified' and row['not_human_ground_truth']=='True' for row in rows))
            saved=json.loads(first['summary_json'].read_text(encoding='utf-8'))
            self.assertEqual(saved['annotation_provenance'][0]['model'],'synthetic_vision')
            report=first['report'].read_text(encoding='utf-8')
            self.assertIn('不是经过人工验证的 Ground Truth',report)
            self.assertNotIn('## 人工 Ground Truth',report)
            self.assertIn('少于要求',report)

    def test_writer_rejects_results_that_masquerade_as_human_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            results=EVAL.evaluate_samples([],[])
            results['reference_source']='human_ground_truth'
            with self.assertRaises(ValueError): EVAL.write_evaluation(directory,results)
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_report_csv_and_json_outputs_support_windows_paths_longer_than_260(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary_root=EVAL.local_path(directory)
            target=temporary_root/('segment_a_'+'a'*90)/('segment_b_'+'b'*90)
            try:
                results=EVAL.evaluate_samples([sample()],[annotation()])
                outputs=EVAL.write_evaluation(target,results)
                self.assertEqual(set(outputs),{'metrics','per_joint','review','summary_json','report'})
                self.assertTrue(all(len(str(path))>260 for path in outputs.values()))
                self.assertTrue(all(path.is_file() for path in outputs.values()))
                self.assertEqual(json.loads(outputs['summary_json'].read_text(encoding='utf-8'))['sample_count'],1)
                with outputs['metrics'].open(encoding='utf-8-sig',newline='') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))),28)
                if os.name=='nt': self.assertTrue(str(outputs['report']).startswith('\\\\?\\'))
            finally:
                # Verify this is the generated temporary descendant before
                # using its extended path for recursive Windows cleanup.
                cleanup=target.parent.resolve()
                cleanup.relative_to(temporary_root)
                if cleanup.exists(): shutil.rmtree(cleanup)


if __name__=='__main__': unittest.main()
