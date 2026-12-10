"""Synthetic metadata/PNG reviews only: no devices, API, inference or training."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from data_collection.Camera.camera_closed_loop_review import prepare_round_reviews, compare_completed_reviews
from data_collection.Camera.verification_quick_review import load_review, record_answer, save_frame_review


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def digest(data): return hashlib.sha256(data).hexdigest()


class ClosedLoopReviewTests(unittest.TestCase):
    def experiment(self, root, rounds=3, frames=1):
        experiment=root/'experiment';experiment.mkdir()
        write(experiment/'experiment_manifest.json', {'round_count':rounds,'simulation':True})
        write(experiment/'experiment_finished.json', {'state':'FINISHED'})
        sources=[]
        for number in range(1,rounds+1):
            directory=experiment/f'round_{number:02d}';directory.mkdir()
            header={'round_number':number,'round_id':f'round-{number}',
                    'baseline_sha256':'a'*64,'enhanced_sha256':'b'*64}
            write(directory/'round_started.json',header)
            write(directory/'round_finished.json',{'state':'LEARNING'})
            write(directory/'learning_outcome.json',{'status':'SKIPPED','reason':'synthetic fixture'})
            media=directory/'media'/'comparison';media.mkdir(parents=True)
            records=[];snapshots=[]
            for index in range(1,frames+1):
                pixels=np.full((80,120,3),number*30+index,np.uint8)
                ok,encoded=cv2.imencode('.png',pixels);self.assertTrue(ok)
                raw=encoded.tobytes();sha=digest(pixels.tobytes())
                identity={'session_id':f'session-{number}','frame_id':index,'sample_id':f'sample-{number}-{index}',
                          'timestamp_utc':f'2026-12-09T08:{number:02d}:{index:02d}+00:00','source_frame_sha256':sha}
                prediction={'class_name':'bottle','bbox_xyxy':[10,10,40,50],'confidence':.8,'source':'local'}
                record={**identity,'baseline_predictions':[prediction],
                    'enhanced_local_predictions':[prediction],'enhanced_predictions':[{**prediction,'source':'ai_cache'}],
                    'late_ai_result':{'class_name':'DO_NOT_USE_LATE_RESULT'}}
                records.append(record);sources.append((number,index,identity))
                parts={}
                for role in ('original','comparison'):
                    name=f'{role}_{index}.png';(media/name).write_bytes(raw)
                    parts[role]={'path':name,'png_sha256':digest(raw),'pixels_sha256':sha}
                snapshots.append({**identity,'status':'OK',**parts})
            (directory/'raw_closed_loop_observations.jsonl').write_text(
                ''.join(json.dumps(record)+'\n' for record in records),encoding='utf-8')
            fields=(*records[0].keys(), 'baseline_sha256','enhanced_sha256')
            with (directory/'closed_loop_observations.csv').open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
                for record in records:
                    writer.writerow({key:json.dumps(value) if isinstance(value,(list,dict)) else value
                                     for key,value in {**record,'baseline_sha256':'a'*64,'enhanced_sha256':'b'*64}.items()})
            write(media/'manifest.json',{'schema_version':'camera_test_media_v1','closed':True,'snapshots':snapshots})
        return experiment,sources

    def test_blank_reviews_preserve_actual_outputs_and_inputs_without_late_ai(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,_=self.experiment(root)
            originals={str(path):path.read_bytes() for path in experiment.rglob('*') if path.is_file()}
            result=prepare_round_reviews(experiment,root/'reviews')
            self.assertEqual(len(result['rounds']),3);self.assertIsNone(result['accuracy'])
            for row in result['rounds']:
                _,manifest,state=load_review(row['review_directory'])
                self.assertEqual((state['answers'],state['frames'],state['audit']),({},{},[]))
                self.assertEqual(len(manifest['candidates']),1)
                self.assertEqual({member['policy'] for member in manifest['candidates'][0]['members']},
                                 {'local_only','hybrid_actual'})
                self.assertNotIn('DO_NOT_USE_LATE_RESULT',json.dumps(manifest))
                self.assertEqual(row['counts']['review_sources'],1)
            self.assertEqual(originals,{name:Path(name).read_bytes() for name in originals})
            comparison=compare_completed_reviews(result['directory'])
            self.assertFalse(comparison['all_rounds_scored'])
            self.assertTrue(all(row['baseline_metrics'] is None for row in comparison['rounds']))

    def test_training_feedback_and_referenced_dataset_sources_are_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,sources=self.experiment(root,rounds=1,frames=3)
            write(experiment/'round_01'/'feedback'/'independent_ground_truth.json',
                  {'purpose':'training_box_review','sources':[sources[0][2]]})
            dataset=root/'batch_dataset'
            write(dataset/'manifest.json',{'schema_version':'recognition_training_export_v1',
                  'samples':[{**sources[1][2],'split':'val'}]})
            write(experiment/'round_01'/'learning_outcome.json',{'status':'SKIPPED','dataset_directory':str(dataset)})
            result=prepare_round_reviews(experiment,root/'reviews')
            row=result['rounds'][0]
            self.assertEqual((row['counts']['training_excluded'],row['counts']['review_sources']),(2,1))
            _,manifest,state=load_review(row['review_directory'])
            self.assertEqual(manifest['sources'][0]['frame_id'],3)
            self.assertEqual(state['answers'],{})

    def test_human_confirmed_historical_training_reparse_excluded_even_when_not_training_eligible(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,sources=self.experiment(root,rounds=1,frames=2)
            previous=prepare_round_reviews(experiment,root/'previous_reviews')
            previous_directory=previous['rounds'][0]['review_directory']
            _,previous_manifest,_=load_review(previous_directory)
            for candidate in previous_manifest['candidates']:
                record_answer(previous_directory,candidate['candidate_id'],'correct',reviewer='synthetic')
            previous_files={str(path):path.read_bytes() for path in Path(previous['directory']).rglob('*') if path.is_file()}
            receipt=experiment/'supplemental_training_review'/'reparsed_reply_synthetic'/'receipt.json'
            write(receipt,{'schema_version':'historical_voice_reparse_receipt_v1',
                'evidence_status':'USER_CONFIRMED','evidence_scope':'reconstructed_source_semantics',
                'decision':'explicit_whole_image_confirmation','source_identity':sources[0][2],
                'training_eligible':False,'memory_imported':False,'independent_evaluation_ground_truth':False})
            originals={str(path):path.read_bytes() for path in experiment.rglob('*') if path.is_file()}
            result=prepare_round_reviews(experiment,root/'reviews');row=result['rounds'][0]
            self.assertEqual((row['counts']['training_excluded'],row['counts']['review_sources']),(1,1))
            provenance=next(item for item in row['exclusions'] if item['reason']=='training_or_learning_dataset_source_excluded')['provenance']
            self.assertEqual(provenance[0]['reason'],'post_test_training_review_human_confirmation_not_independent_evaluation_truth')
            self.assertEqual(provenance[0]['receipt_sha256'],digest(receipt.read_bytes()))
            self.assertEqual(provenance[0]['evidence_scope'],'reconstructed_source_semantics')
            _,manifest,state=load_review(row['review_directory'])
            self.assertEqual([source['frame_id'] for source in manifest['sources']],[2])
            self.assertEqual(state['answers'],{})
            self.assertEqual(originals,{name:Path(name).read_bytes() for name in originals})
            comparison=compare_completed_reviews(previous['directory'])['rounds'][0]
            self.assertEqual(comparison['status'],'training_exclusions_changed_reprepare_review')
            self.assertIsNone(comparison['baseline_metrics']);self.assertIsNone(comparison['enhanced_metrics'])
            self.assertEqual(previous_files,{name:Path(name).read_bytes() for name in previous_files})

    def test_reparse_exclusion_recognizes_only_dedicated_path_and_exact_confirmed_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,sources=self.experiment(root,rounds=1,frames=1)
            value={'schema_version':'historical_voice_reparse_receipt_v1','evidence_status':'USER_CONFIRMED',
                'evidence_scope':'reconstructed_source_semantics','decision':'explicit_whole_image_confirmation',
                'source_identity':sources[0][2],'training_eligible':False}
            write(experiment/'arbitrary'/'receipt.json',value)
            write(experiment/'supplemental_training_review'/'not_a_reparse'/'receipt.json',value)
            for index,changed in enumerate(({'schema_version':'fuzzy_user_confirmed_v1'},
                    {'evidence_status':'PENDING'},{'evidence_scope':'class_only'},
                    {'decision':'unclear'},{'schema_version':'historical_voice_reparse_receipt_v2'})):
                write(experiment/'supplemental_training_review'/f'reparsed_reply_{index}'/'receipt.json',{**value,**changed})
            result=prepare_round_reviews(experiment,root/'reviews')['rounds'][0]
            self.assertEqual((result['counts']['training_excluded'],result['counts']['review_sources']),(0,1))
            receipt=experiment/'supplemental_training_review'/'reparsed_reply_bad'/'receipt.json'
            for malformed in ('not-a-sha','z'*64,None):
                write(receipt,{**value,
                    'source_identity':{**sources[0][2],'source_frame_sha256':malformed}})
                with self.assertRaisesRegex(ValueError,'invalid source identity/hash'):
                    prepare_round_reviews(experiment,root/'reviews')

    def test_failed_unmatched_and_not_captured_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,_=self.experiment(root,rounds=1,frames=3)
            path=experiment/'round_01'/'media'/'comparison'/'manifest.json'
            media=json.loads(path.read_text())
            media['snapshots'][0]['original']['png_sha256']='f'*64
            media['snapshots'][1]['frame_id']=999
            media['snapshots'].pop()
            write(path,media)
            row=prepare_round_reviews(experiment,root/'reviews')['rounds'][0]
            self.assertEqual(row['status'],'no_eligible_saved_source_images')
            self.assertEqual((row['counts']['hash_failed'],row['counts']['unmatched_or_conflicting'],
                              row['counts']['observations_without_saved_review_snapshot']),(1,1,3))
            self.assertIsNone(row['review_directory'])

    def test_three_round_explicit_verdict_gaps_not_assumed_monotonic(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,_=self.experiment(root)
            # Round 2 baseline differs geometrically so the two human votes are independent.
            directory=experiment/'round_02'
            raw=json.loads((directory/'raw_closed_loop_observations.jsonl').read_text())
            raw['baseline_predictions'][0]['bbox_xyxy']=[50,10,80,50]
            (directory/'raw_closed_loop_observations.jsonl').write_text(json.dumps(raw)+'\n',encoding='utf-8')
            path=directory/'closed_loop_observations.csv'
            with path.open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream));fields=tuple(rows[0])
            rows[0]['baseline_predictions']=json.dumps(raw['baseline_predictions'])
            with path.open('w',encoding='utf-8-sig',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            result=prepare_round_reviews(experiment,root/'reviews')
            for row in result['rounds']:
                _,manifest,_=load_review(row['review_directory'])
                for candidate in manifest['candidates']:
                    wrong=row['round_number']==2 and candidate['members'][0]['policy']=='local_only'
                    record_answer(row['review_directory'],candidate['candidate_id'],'wrong' if wrong else 'correct',reviewer='synthetic_test')
                save_frame_review(row['review_directory'],'F01',missing_classes=[],uncertain_classes=[],
                                  confirmed_complete=True,reviewer='synthetic_test')
            score=compare_completed_reviews(result['directory'])
            self.assertTrue(score['all_rounds_scored']);self.assertIsNone(score['accuracy'])
            self.assertEqual([row['gap_percentage_points']['precision'] for row in score['rounds']],[0.,100.,0.])
            summary=json.loads(Path(score['summary']).read_text())
            self.assertFalse(summary['monotonic_improvement_assumed'])
            self.assertEqual(summary['new_api_calls'],0)

    def test_new_training_overlap_and_incomplete_frame_never_score(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,sources=self.experiment(root,rounds=1,frames=2)
            result=prepare_round_reviews(experiment,root/'reviews');directory=result['rounds'][0]['review_directory']
            _,manifest,_=load_review(directory)
            for candidate in manifest['candidates']:record_answer(directory,candidate['candidate_id'],'correct')
            save_frame_review(directory,'F01',missing_classes=[],uncertain_classes=[],confirmed_complete=True)
            row=compare_completed_reviews(result['directory'])['rounds'][0]
            self.assertIsNone(row['baseline_metrics']);self.assertEqual(row['complete_sources'],1)
            write(experiment/'round_01'/'feedback'/'independent_ground_truth.json',
                  {'purpose':'training_box_review','sources':[sources[0][2]]})
            row=compare_completed_reviews(result['directory'])['rounds'][0]
            self.assertEqual(row['status'],'training_exclusions_changed_reprepare_review')
            self.assertIsNone(row['enhanced_metrics'])

    def test_live_experiment_and_unclosed_media_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);experiment,_=self.experiment(root,rounds=1)
            (experiment/'experiment_finished.json').unlink()
            with self.assertRaisesRegex(ValueError,'finished'):prepare_round_reviews(experiment,root/'reviews')
            write(experiment/'experiment_finished.json',{'state':'FINISHED'})
            path=experiment/'round_01'/'media'/'comparison'/'manifest.json';media=json.loads(path.read_text());media['closed']=False;write(path,media)
            with self.assertRaisesRegex(ValueError,'not closed'):prepare_round_reviews(experiment,root/'reviews')


if __name__=='__main__':unittest.main()
