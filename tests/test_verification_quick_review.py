"""Synthetic quick category review; no GUI, camera, models or API requests."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.verification_quick_review import (
    prepare_review, load_review, record_answer, frame_summary, save_frame_review,
    export_class_references, evaluate_review, normalize_review_class, label_zh,
    REFERENCE_VERSION,
)
from data_collection.Camera.evaluate_camera_class_presence import evaluate_manifest
from tests.test_live_pipeline_evaluation import prediction, observation, manifest, write_csv, BOX, OTHER_BOX


class QuickReviewTests(unittest.TestCase):
    def make_review(self, root, local=None, effective=None, *, frames=1):
        local = [prediction('bottle')] if local is None else local
        run=root/'run';sampled=root/'sampled'
        evidence=run/'verification'/'controlled_trials'/'trial';evidence.mkdir(parents=True)
        (sampled/'originals').mkdir(parents=True)
        observations=[];sources=[]
        for index in range(1,frames+1):
            image=np.full((100,160,3),30*index,np.uint8)
            ok,encoded=cv2.imencode('.png',image);self.assertTrue(ok)
            data=encoded.tobytes();name=f'originals/F{index:02d}.png';(sampled/name).write_bytes(data)
            frame=observation(index,local,effective,
                source_frame_sha256=hashlib.sha256(image.tobytes()).hexdigest())
            observations.append(frame)
            sources.append({**{key:frame[key] for key in ('session_id','frame_id','sample_id','timestamp_utc','source_frame_sha256')},
                'source_id':f'F{index:02d}','image_path':name,'image_sha256':hashlib.sha256(data).hexdigest(),
                'frame_width':160,'frame_height':100,
                'objects':[{'class_name':'DO_NOT_COPY_OLD_HUMAN_ANSWER'}],'complete':True})
        csv=evidence/'camera_verification_v1_2026-12-08.csv'
        late={'schema_version':'camera_verification_v1','session_id':'session','frame_id':1,'sample_id':'sample-1',
            'timestamp_utc':observations[0]['timestamp_utc'],'event_type':'verification_result','status':'confirmed_candidate',
            'evidence_json':json.dumps({'result':{'object_class':'LATE_AI_MUST_NOT_BE_A_TARGET'}})}
        write_csv(csv,observations,event_rows=[late])
        ground=sampled/'independent_ground_truth.json'
        ground.write_text(json.dumps({'purpose':'live_pipeline_evaluation','class_scope':None,'sources':sources}),encoding='utf-8')
        before=(csv.read_bytes(),ground.read_bytes())
        result=prepare_review(run,sampled,root/'new_reviews')
        self.assertEqual((csv.read_bytes(),ground.read_bytes()),before)
        return Path(result['directory']),observations,result

    def complete(self,directory,source_id='F01',missing=None,uncertain=None):
        return save_frame_review(directory,source_id,missing_classes=missing or [],
            uncertain_classes=uncertain or [],confirmed_complete=True,reviewer='human')

    def test_prepare_uses_actual_same_frame_outputs_starts_blank_and_preserves_history(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,result=self.make_review(Path(temp))
            _,meta,state=load_review(directory)
            self.assertEqual((result['frames'],result['questions'],result['answers_copied'],result['new_api_calls']),(1,1,0,0))
            self.assertEqual((state['answers'],state['frames'],state['audit']),({},{},[]))
            self.assertNotIn('DO_NOT_COPY',json.dumps(meta));self.assertNotIn('LATE_AI',json.dumps(meta))
            self.assertEqual({member['policy'] for member in meta['candidates'][0]['members']},{'local_only','hybrid_actual'})

    def test_only_exact_same_class_and_geometry_deduplicate_not_overlap_or_different_class(self):
        local=[prediction('bottle'),prediction('water bottle'),prediction('bottle',box=[11,20,40,60]),prediction('cup')]
        with tempfile.TemporaryDirectory() as temp:
            directory,_,result=self.make_review(Path(temp),local,[prediction('water bottle')])
            _,meta,_=load_review(directory)
            self.assertEqual(result['questions'],3)
            self.assertEqual(len(meta['candidates'][0]['members']),3)
            self.assertEqual(meta['candidates'][1]['bbox_xyxy'],[11.,20.,40.,60.])

    def test_missing_geometry_does_not_share_vote_across_objects_or_policies(self):
        no_box=prediction('bottle');no_box.pop('bbox_xyxy')
        with tempfile.TemporaryDirectory() as temp:
            directory,_,result=self.make_review(Path(temp),[no_box,deepcopy(no_box)],[deepcopy(no_box)])
            _,meta,_=load_review(directory)
            self.assertEqual(result['questions'],3)
            self.assertTrue(all(candidate['bbox_xyxy'] is None for candidate in meta['candidates']))
            self.assertTrue(all(len(candidate['members'])==1 for candidate in meta['candidates']))
            record_answer(directory,'F01_C001','wrong');record_answer(directory,'F01_C002','wrong')
            record_answer(directory,'F01_C003','correct');self.complete(directory)
            metrics=evaluate_review(directory)['metrics']
            local=metrics['local_only']['micro'];hybrid=metrics['hybrid_actual']['micro']
            self.assertEqual((local['true_positive'],local['false_positive'],local['false_negative']),(0,1,1))
            self.assertEqual((hybrid['true_positive'],hybrid['false_positive'],hybrid['false_negative']),(1,0,0))

    def test_answer_edit_invalidates_completion_without_copying_to_other_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp),frames=2)
            record_answer(directory,'F01_C001','correct')
            self.complete(directory)
            self.assertTrue(frame_summary(directory,'F01')['complete'])
            record_answer(directory,'F01_C001','wrong',corrected_class='扬声器')
            value=frame_summary(directory,'F01')
            self.assertFalse(value['complete']);self.assertEqual(value['confirmed_classes'],['speaker'])
            self.assertEqual(frame_summary(directory,'F02')['unanswered_candidate_ids'],['F02_C001'])
            self.assertEqual(len(load_review(directory)[2]['audit']),3)

    def test_unanswered_blocks_completion_but_wrong_without_correction_can_be_finally_reviewed(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp))
            with self.assertRaises(ValueError):self.complete(directory)
            record_answer(directory,'F01_C001','wrong')
            value=self.complete(directory,missing=['水瓶','笔筒'])
            self.assertTrue(value['complete'])
            self.assertEqual(value['unresolved_wrong_candidate_ids'],['F01_C001'])
            self.assertEqual(value['confirmed_classes'],['bottle','pen holder'])

    def test_uncertain_is_answered_not_wrong_and_positive_class_wins_reference_presence(self):
        local=[prediction('bottle'),prediction('bottle',box=OTHER_BOX),prediction('chair')]
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp),local,[])
            record_answer(directory,'F01_C001','correct');record_answer(directory,'F01_C002','uncertain')
            record_answer(directory,'F01_C003','uncertain')
            value=self.complete(directory)
            self.assertEqual(value['confirmed_classes'],['bottle']);self.assertEqual(value['uncertain_classes'],['chair'])
            result=evaluate_review(directory);payload=json.loads(Path(result['summary']).read_text(encoding='utf-8'))
            local=payload['frame_rows'][0]['policies']['local_only']
            self.assertEqual(local['unassessed_classes'],['chair'])
            self.assertEqual((local['metrics']['true_positive'],local['metrics']['false_positive']),(1,0))

    def test_wrong_target_is_fp_and_missed_same_category_fn_not_global_presence_tp(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp),[prediction('bottle')],
                [prediction('bottle',box=OTHER_BOX,source='ai_cache')])
            record_answer(directory,'F01_C001','wrong');record_answer(directory,'F01_C002','correct')
            self.complete(directory)
            result=evaluate_review(directory);summary=json.loads(Path(result['summary']).read_text(encoding='utf-8'))
            local=result['metrics']['local_only']['micro'];hybrid=result['metrics']['hybrid_actual']['micro']
            self.assertEqual((local['true_positive'],local['false_positive'],local['false_negative']),(0,1,1))
            self.assertEqual((hybrid['true_positive'],hybrid['false_positive'],hybrid['false_negative']),(1,0,0))
            self.assertEqual(summary['frame_rows'][0]['policies']['hybrid_actual']['class_source_attribution'],{'bottle':['cache']})
            self.assertFalse(summary['spatial_matching_used']);self.assertEqual(summary['new_api_calls'],0)

    def test_one_correct_of_many_same_category_targets_counts_once(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp),[prediction('bottle'),prediction('bottle',box=OTHER_BOX)],[])
            record_answer(directory,'F01_C001','wrong');record_answer(directory,'F01_C002','correct')
            self.complete(directory)
            value=evaluate_review(directory)['metrics']['local_only']['micro']
            self.assertEqual((value['true_positive'],value['false_positive'],value['false_negative']),(1,0,0))

    def test_incomplete_and_unknown_class_uncertainty_have_null_main_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,_,_=self.make_review(root,[prediction(None)],[])
            before=evaluate_review(directory)
            self.assertIsNone(before['metrics']['local_only']['micro'])
            record_answer(directory,'F01_C001','uncertain');self.complete(directory)
            value=evaluate_review(directory)
            self.assertIsNone(value['metrics']['local_only']['micro'])
            self.assertTrue(frame_summary(directory,'F01')['unknown_class_uncertainty'])

    def test_missing_class_export_has_no_fake_box_and_presence_adapter_scores_class_only_refs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,observations,_=self.make_review(root)
            record_answer(directory,'F01_C001','wrong',corrected_class='键盘')
            self.complete(directory,missing=['扬声器','笔筒'],uncertain=['床'])
            output=root/'new_refs.json';result=export_class_references(directory,output)
            refs=json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(refs['schema_version'],REFERENCE_VERSION)
            self.assertEqual((result['complete_frames'],result['reference_count']),(1,1))
            item=refs['references'][0]
            self.assertEqual(item['confirmed_classes'],['keyboard','pen holder','speaker'])
            self.assertNotIn('objects',item);self.assertNotIn('bbox_xyxy',item)
            score=evaluate_manifest(manifest(observations),refs)['metrics']['local_only']['micro']
            self.assertEqual((score['true_positive'],score['false_positive'],score['false_negative']),(0,1,3))
            with self.assertRaises(FileExistsError):export_class_references(directory,output)

    def test_no_human_actions_do_not_become_reference_labels_or_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);directory,_,_=self.make_review(root)
            result=export_class_references(directory,root/'blank.json')
            self.assertEqual((result['reference_count'],result['excluded_count']),(0,1))
            self.assertIsNone(evaluate_review(directory)['metrics']['local_only']['micro'])

    def test_tampered_state_or_original_pixels_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as temp:
            directory,_,_=self.make_review(Path(temp))
            record_answer(directory,'F01_C001','correct');self.complete(directory)
            path=directory/'answers.json';raw=path.read_bytes();payload=json.loads(raw)
            payload['answers']['F01_C001']['confirmed_class']='camera'
            path.write_text(json.dumps(payload),encoding='utf-8')
            with self.assertRaises(ValueError):evaluate_review(directory)
            path.write_bytes(raw);(directory/'originals'/'F01.png').write_bytes(b'changed pixels')
            with self.assertRaises(ValueError):evaluate_review(directory)

    def test_aliases_input_is_bilingual_without_changing_historical_taxonomy(self):
        for value,expected in [('笔筒','pen holder'),('扬声器','speaker'),('床','bed'),('纸板','cardboard'),
                               ('书','book'),('laptop','monitor'),('水瓶','bottle')]:
            with self.subTest(value=value):self.assertEqual(normalize_review_class(value),expected)
        self.assertEqual(label_zh('pen holder'),'笔筒')
        with self.assertRaises(ValueError):normalize_review_class(' ')


if __name__=='__main__':unittest.main()
