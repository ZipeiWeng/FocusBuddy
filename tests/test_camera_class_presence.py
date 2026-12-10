"""Category-set scoring contracts on synthetic recorded output, no vision/API."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from data_collection.Camera.evaluate_camera_class_presence import evaluate_manifest, write_evaluation, VERSION
from tests.test_live_pipeline_evaluation import prediction, observation, reference, manifest, write_csv, BOX, OTHER_BOX


def obj(name,visibility='visible',box=BOX):
    return {'class_name':name,'visibility':visibility,'bbox_xyxy':deepcopy(box)}


class ClassPresenceTests(unittest.TestCase):
    def score(self,predictions,objects,*,complete=True):
        frame=observation(1,predictions)
        return evaluate_manifest(manifest([frame]),[reference(frame,objects,complete=complete)])

    def test_two_bottles_and_many_duplicate_or_nested_boxes_count_one_class(self):
        result=self.score([prediction('bottle'),prediction('water bottle',box=OTHER_BOX),prediction('bottle',box=[11,21,12,22])],
                          [obj('bottle'),obj('water bottle',box=OTHER_BOX)])
        metric=result['metrics']['local_only']['micro']
        self.assertEqual((metric['true_positive'],metric['false_positive'],metric['false_negative']),(1,0,0))
        self.assertEqual(metric['precision'],1.)
        row=result['frame_rows'][0]['policies']['local_only']
        self.assertEqual(row['predicted_classes'],['bottle'])
        self.assertEqual(row['same_class_repeated_records_collapsed'],2)

    def test_box_location_and_missing_prediction_box_do_not_enter_presence_metric(self):
        prediction_without_box=prediction('phone');prediction_without_box.pop('bbox_xyxy')
        result=self.score([prediction_without_box],[obj('cell phone',box=OTHER_BOX)])
        self.assertEqual(result['metrics']['local_only']['micro']['true_positive'],1)
        self.assertFalse(result['spatial_matching_used']);self.assertIsNone(result['iou_threshold'])

    def test_taxonomy_applies_equally_to_predictions_and_human_classes(self):
        result=self.score([prediction('laptop'),prediction('tv'),prediction('dining table')],
                          [obj('monitor'),obj('desk')])
        metric=result['metrics']['local_only']['micro']
        self.assertEqual((metric['true_positive'],metric['false_positive'],metric['false_negative']),(2,0,0))
        self.assertEqual(result['frame_rows'][0]['policies']['local_only']['predicted_classes'],['desk','monitor'])

    def test_wrong_class_is_fp_and_fn_even_with_matching_box(self):
        result=self.score([prediction('camera'),prediction('camera')],[obj('bottle')])
        metric=result['metrics']['local_only']['micro']
        self.assertEqual((metric['true_positive'],metric['false_positive'],metric['false_negative']),(0,1,1))

    def test_known_occluded_or_uncertain_only_classes_are_not_negative_examples(self):
        result=self.score([prediction('bottle'),prediction('chair'),prediction('bed')],
            [obj('bottle'),obj('chair','occluded'),obj('bed','uncertain',None)])
        row=result['frame_rows'][0]['policies']['local_only']
        self.assertEqual(row['uncertain_classes'],['bed','chair'])
        self.assertEqual(row['unassessed_predictions'],['bed','chair'])
        self.assertEqual(row['metrics']['false_positive'],0)
        self.assertEqual(row['metrics']['precision'],1.)
        self.assertIsNone(row['metrics']['full_scene_exact_set_match'])

    def test_visible_instance_establishes_class_despite_other_occluded_instance(self):
        result=self.score([prediction('bottle')],[obj('bottle'),obj('water bottle','occluded',OTHER_BOX)])
        row=result['frame_rows'][0]['policies']['local_only']
        self.assertEqual(row['uncertain_classes'],[])
        self.assertEqual(row['metrics']['true_positive'],1)

    def test_unknown_class_uncertain_region_abstains_instead_of_inventing_false_positives(self):
        result=self.score([prediction('bottle'),prediction('speaker')],[obj('bottle'),obj(None,'uncertain',None)])
        row=result['frame_rows'][0]['policies']['local_only']
        self.assertIsNone(row['metrics'])
        self.assertEqual(row['unassessed_predictions'],['speaker'])
        self.assertEqual(row['diagnostic_visible_reference']['true_positive'],1)
        self.assertIsNone(row['diagnostic_visible_reference']['false_positive'])
        self.assertIsNone(result['metrics']['local_only']['micro'])

    def test_partial_frame_is_not_a_formal_score_and_extras_are_unassessed(self):
        result=self.score([prediction('bottle'),prediction('speaker')],[obj('bottle')],complete=False)
        row=result['frame_rows'][0]['policies']['local_only']
        self.assertEqual(row['score_status'],'partial_reference_not_in_main_metrics')
        self.assertIsNone(row['false_positive_classes'])
        self.assertEqual(row['unassessed_predictions'],['speaker'])
        self.assertEqual(result['metrics']['local_only']['scored_frames'],0)

    def test_unlabelled_and_legacy_frames_retain_null_metrics(self):
        frames=[observation(1,[prediction('bottle')]),observation(2,[prediction('speaker')]),
                observation(3,legacy_missing_operational_predictions=True)]
        result=evaluate_manifest(manifest(frames),[reference(frames[0],[obj('bottle')])])
        self.assertEqual(result['labelled_observation_count'],1)
        self.assertEqual(result['unlabelled_observation_count'],2)
        for row in result['frame_rows'][1:]:self.assertIsNone(row['policies']['local_only']['metrics'])
        self.assertEqual(result['metrics']['local_only']['scored_frames'],1)

    def test_empty_sets_and_unknown_predictions_have_explicit_undefined_denominators(self):
        result=self.score([prediction(None)],[])
        metric=result['metrics']['local_only']
        self.assertIsNone(metric['micro']['precision']);self.assertIsNone(metric['micro']['recall'])
        self.assertIsNone(metric['micro']['f1']);self.assertEqual(metric['micro']['jaccard'],1.)
        self.assertEqual(metric['exact_set_rate'],1.)
        self.assertEqual(result['frame_rows'][0]['policies']['local_only']['unknown_prediction_records'],1)

    def test_macro_frame_and_micro_class_occurrence_metrics_are_distinct(self):
        frames=[observation(1,[prediction('bottle')]),observation(2,[prediction('chair')])]
        refs=[reference(frames[0],[obj('bottle')]),reference(frames[1],[obj('phone'),obj('bottle'),obj('keyboard')])]
        result=evaluate_manifest(manifest(frames),refs)['metrics']['local_only']
        self.assertEqual(result['micro']['precision'],.5)
        self.assertEqual(result['micro']['recall'],.25)
        self.assertEqual(result['macro_frame']['recall'],.5)
        self.assertEqual(result['exact_set_rate'],.5)

    def test_attribution_keeps_user_local_and_cache_without_calling_cache_an_api_request(self):
        result=self.score([prediction('bottle',source='user'),prediction('bottle',source='ai_cache'),prediction('bottle')],
                          [obj('bottle')])
        attribution=result['frame_rows'][0]['policies']['local_only']['class_source_attribution']
        self.assertEqual(attribution,{'bottle':['cache','local','user']})
        self.assertEqual(result['metrics']['local_only']['micro']['true_positive'],1)
        self.assertEqual(result['new_api_calls'],0)

    def test_actual_old_output_is_not_rewritten_by_late_ai_event_and_new_files_are_separate(self):
        frames=[observation(1,[prediction('bottle')]),observation(2,[prediction('bottle')],[prediction('phone',source='ai_cache')])]
        refs=[reference(frame) for frame in frames]
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);evidence=root/'evidence.csv';refpath=root/'references.json'
            late={'schema_version':'camera_verification_v1','session_id':frames[0]['session_id'],
                'frame_id':1,'sample_id':frames[0]['sample_id'],'timestamp_utc':frames[0]['timestamp_utc'],
                'event_type':'verification_result','status':'confirmed_candidate',
                'evidence_json':json.dumps({'frame_id':1,'result':{'object_class':'phone'}})}
            write_csv(evidence,frames,event_rows=[late])
            refpath.write_text(json.dumps({'references':refs}),encoding='utf-8')
            strict=root/'old_strict_summary.json';strict.write_bytes(b'old strict data unchanged')
            before=evidence.read_bytes(),refpath.read_bytes(),strict.read_bytes()
            first=write_evaluation(output_parent=root/'presence',reference_path=refpath,evidence_csv=evidence)
            second=write_evaluation(output_parent=root/'presence',reference_path=refpath,evidence_csv=evidence)
            self.assertNotEqual(first['directory'],second['directory'])
            value=json.loads(Path(first['summary']).read_text(encoding='utf-8'))
            self.assertEqual(value['schema_version'],VERSION)
            self.assertEqual(value['frame_rows'][0]['policies']['hybrid_actual']['predicted_classes'],['bottle'])
            self.assertEqual(value['metrics']['hybrid_actual']['micro']['true_positive'],1)
            self.assertEqual((evidence.read_bytes(),refpath.read_bytes(),strict.read_bytes()),before)
            self.assertEqual(list((root/'presence').rglob('*.png')),[])
            self.assertFalse(value['cross_environment_target_achieved'])

    def test_duplicate_frames_and_ai_as_reference_are_rejected(self):
        frame=observation(1,[prediction('bottle')])
        with self.assertRaises(ValueError):evaluate_manifest(manifest([frame,frame]),[reference(frame)])
        bad=reference(frame);bad['source']='ai'
        with self.assertRaises(ValueError):evaluate_manifest(manifest([frame]),[bad])

    def class_reference(self,frame,*,complete=True):
        return {'schema_version':'camera_class_presence_human_references_v1','references':[
            {**{key:frame[key] for key in ('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')},
             'annotation_id':'new-human-categories','source':'human','label_status':'USER_CONFIRMED',
             'reviewer':'human','annotated_at_utc':'2026-12-09T06:00:00Z','frame_complete':complete,
             'full_frame_review_confirmed':complete,'confirmed_classes':['monitor','bottle'],
             'uncertain_classes':['bed'],'unknown_class_uncertainty':False,'unanswered_candidate_ids':[]}]}

    def test_class_only_reference_partial_frame_never_supplies_main_recall_or_fp(self):
        frame=observation(1,[prediction('laptop'),prediction('speaker')])
        result=evaluate_manifest(manifest([frame]),self.class_reference(frame,complete=False))
        value=result['frame_rows'][0]['policies']['local_only']
        self.assertIsNone(value['metrics']);self.assertIsNone(value['false_positive_classes'])
        self.assertEqual(value['diagnostic_visible_reference']['true_positive'],1)

    def test_class_only_reference_requires_human_and_explicit_whole_frame_confirmation(self):
        frame=observation(1,[prediction('bottle')]);original=self.class_reference(frame)
        for field,value in [('source','ai'),('label_status','PSEUDO_LABEL'),
                            ('full_frame_review_confirmed',False),('unanswered_candidate_ids',['C1'])]:
            bad=deepcopy(original);bad['references'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):evaluate_manifest(manifest([frame]),bad)


if __name__=='__main__':unittest.main()
