"""Synthetic same-frame data and manual-GT metrics, not human pose accuracy."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import pose_accuracy_benchmark as BENCH


class PoseAccuracyBenchmarkTests(unittest.TestCase):
    def frame(self, *, frame_id=1, reliable=True, status='OK', x=.25, y=.5):
        return {'session_id':'synthetic_session','frame_id':frame_id,
            'timestamp_utc':'2026-12-07T12:00:00Z','camera_status':'CONNECTED',
            'frame_width':320,'frame_height':240,'processing_fps':5.,'frame_age_ms':30.,
            'processing_ms':100.,'variants_json':{'full_raw':{
                'status':status,'model_name':'synthetic.task','inference_ms':12.,'config':{},
                'landmarks':[{'pose_index':0,'landmark_id':15,'x':x,'y':y,'z':-.2,
                              'visibility':.9,'presence':.9,'reliable':reliable}] if status=='OK' else []}},
            'yolo_json':{},'config_json':{},'error':''}

    def gt(self, *, frame_id=1, visibility='visible', x=83, y=124, revision=1):
        return {'session_id':'synthetic_session','frame_id':frame_id,'landmark_id':15,
            'visibility':visibility,'x_px':x if visibility=='visible' else None,
            'y_px':y if visibility=='visible' else None,'frame_width':320,'frame_height':240,
            'revision':revision}

    def aggregate(self, metrics, policy='raw'):
        return next(row for row in metrics if row['policy']==policy and row['landmark_id']==-1)

    def test_no_ground_truth_produces_no_accuracy_claim(self):
        self.assertEqual(BENCH.evaluate_predictions([self.frame()],[]),[])
        self.assertEqual(BENCH.evaluate_predictions([self.frame()],[self.gt(visibility='uncertain')]),[])

    def test_pixel_error_is_continuous_original_image_space_and_reliable_rejection_separate(self):
        metrics = BENCH.evaluate_predictions([self.frame(reliable=False)],[self.gt()])
        raw = self.aggregate(metrics)
        filtered = self.aggregate(metrics,'reliable')
        self.assertEqual(raw['mean_pixel_error'],5.)
        self.assertEqual(raw['coverage'],1.)
        self.assertEqual(filtered['coverage'],0.)
        self.assertIsNone(filtered['mean_pixel_error'])

    def test_no_pose_and_failed_inference_count_in_coverage_denominator(self):
        frames = [self.frame(frame_id=1,status='NO_POSE'),self.frame(frame_id=2,status='ERROR')]
        metrics = self.aggregate(BENCH.evaluate_predictions(frames,[self.gt(frame_id=1),self.gt(frame_id=2)]))
        self.assertEqual(metrics['visible_gt_count'],2)
        self.assertEqual(metrics['coverage'],0.)
        self.assertEqual(metrics['inference_failures'],1)

    def test_missing_variant_is_not_silently_excluded(self):
        first, second = self.frame(),self.frame(frame_id=2)
        second['variants_json']['heavy_raw'] = deepcopy(second['variants_json']['full_raw'])
        rows = BENCH.evaluate_predictions([first,second],[self.gt()])
        heavy = next(row for row in rows if row['variant']=='heavy_raw' and row['landmark_id']==-1 and row['policy']=='raw')
        self.assertEqual(heavy['coverage'],0.)

    def test_variant_denominators_follow_frame_plans_and_never_leak_across_sessions(self):
        heavy_session, full_session = self.frame(),self.frame()
        heavy_session['variants_json']['heavy_raw'] = deepcopy(heavy_session['variants_json']['full_raw'])
        heavy_session['config_json'] = {'expected_variants':['full_raw','heavy_raw']}
        full_session['session_id'] = 'full_only_session'
        full_session['config_json'] = {'expected_variants':['full_raw']}
        full_gt = self.gt()
        full_gt['session_id'] = 'full_only_session'
        rows = BENCH.evaluate_predictions([heavy_session,full_session],[self.gt(),full_gt])
        heavy = next(row for row in rows if row['variant']=='heavy_raw' and row['landmark_id']==-1 and row['policy']=='raw')
        full = next(row for row in rows if row['variant']=='full_raw' and row['landmark_id']==-1 and row['policy']=='raw')
        self.assertEqual((heavy['visible_gt_count'],heavy['coverage']),(1,1.))
        self.assertEqual((full['visible_gt_count'],full['coverage']),(2,1.))
        # Legacy rows without per-frame plans fall back to their own session only.
        heavy_session['config_json'] = full_session['config_json'] = {}
        rows = BENCH.evaluate_predictions([heavy_session,full_session],[self.gt(),full_gt])
        heavy = next(row for row in rows if row['variant']=='heavy_raw' and row['landmark_id']==-1 and row['policy']=='raw')
        self.assertEqual((heavy['visible_gt_count'],heavy['coverage']),(1,1.))

    def test_explicit_frame_plan_excludes_unplanned_variant_but_counts_planned_missing(self):
        first, second, third = self.frame(),self.frame(frame_id=2),self.frame(frame_id=3)
        first['config_json'] = {'expected_variants':['full_raw']}
        second['config_json'] = {'expected_variants':['full_raw','heavy_raw']}
        third['config_json'] = {'expected_variants':['full_raw','heavy_raw']}
        third['variants_json']['heavy_raw'] = deepcopy(third['variants_json']['full_raw'])
        rows = BENCH.evaluate_predictions([first,second,third],[self.gt(frame_id=i) for i in (1,2,3)])
        heavy = next(row for row in rows if row['variant']=='heavy_raw' and row['landmark_id']==-1 and row['policy']=='raw')
        self.assertEqual(heavy['visible_gt_count'],2)
        self.assertEqual(heavy['coverage'],.5)
        self.assertEqual(heavy['inference_failures'],1)

    def test_invisible_predictions_reported_without_inventing_error_coordinates(self):
        metrics = BENCH.evaluate_predictions([self.frame(reliable=False)], [self.gt(visibility='occluded')])
        self.assertEqual(self.aggregate(metrics)['invisible_output_rate'],1.)
        self.assertEqual(self.aggregate(metrics,'reliable')['invisible_output_rate'],0.)
        self.assertIsNone(self.aggregate(metrics)['mean_pixel_error'])

    def test_outside_prediction_is_not_clamped_into_a_valid_measurement(self):
        result = self.aggregate(BENCH.evaluate_predictions([self.frame(x=1.5)],[self.gt()]))
        self.assertEqual(result['coverage'],0.)
        self.assertIsNone(result['mean_pixel_error'])

    def test_malformed_gt_and_conflicting_predictions_are_not_scored(self):
        with self.assertRaises(ValueError):
            BENCH.evaluate_predictions([self.frame()],[self.gt(visibility='typo')])
        with self.assertRaises(ValueError):
            BENCH.evaluate_predictions([self.frame(),self.frame(x=.5)],[self.gt()])
        # CSV plus its source-frame sidecar may repeat the identical prediction.
        repeated = deepcopy(self.frame())
        repeated['image_path'] = 'extra_sidecar_metadata.png'
        self.assertEqual(self.aggregate(BENCH.evaluate_predictions([self.frame(),repeated],[self.gt()]))['visible_gt_count'],1)

    def test_noninteger_frame_dimensions_and_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                BENCH.append_ground_truth(directory,session_id='synthetic_session',frame_id=1,
                    frame_width=320.5,frame_height=240,labels=[])
            frame = self.frame()
            frame['frame_id'] = 1.25
            with self.assertRaises(ValueError):
                BENCH.write_frame(directory,frame)

    def test_latest_gt_revision_replaces_old_truth_without_losing_history(self):
        with tempfile.TemporaryDirectory() as directory:
            kwargs = dict(session_id='synthetic_session',frame_id=1,frame_width=320,frame_height=240)
            old = BENCH.append_ground_truth(directory,labels=[dict(landmark_id=15,visibility='visible',x_px=80,y_px=120)],**kwargs)
            new = BENCH.append_ground_truth(directory,labels=[dict(landmark_id=15,visibility='occluded')],**kwargs)
            self.assertEqual((old[0]['revision'],new[0]['revision']),(1,2))
            records = BENCH._read(Path(directory)/'pose_ground_truth_v1.csv',BENCH.GT_FIELDS)
            self.assertEqual(len(records),2)
            self.assertEqual(BENCH.latest_ground_truth(records)[0]['visibility'],'occluded')
            self.assertEqual(BENCH.latest_ground_truth(records)[0]['x_px'],'')

    def test_fractional_joint_id_cannot_silently_label_a_different_anatomical_joint(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            BENCH.append_ground_truth(directory,session_id='synthetic',frame_id=1,
                frame_width=320,frame_height=240,labels=[dict(landmark_id=11.9,visibility='occluded')])

    def test_invalid_invisible_coordinates_and_header_do_not_overwrite_history(self):
        with tempfile.TemporaryDirectory() as directory:
            kwargs = dict(session_id='synthetic_session',frame_id=1,frame_width=320,frame_height=240)
            with self.assertRaises(ValueError):
                BENCH.append_ground_truth(directory,labels=[dict(landmark_id=15,visibility='occluded',x_px=1)],**kwargs)
            path = Path(directory)/'pose_ground_truth_v1.csv'
            original = b'old,header\nretain,this\n'
            path.write_bytes(original)
            with self.assertRaises(ValueError):
                BENCH.append_ground_truth(directory,labels=[dict(landmark_id=15,visibility='occluded')],**kwargs)
            self.assertEqual(path.read_bytes(),original)

    def test_ephemeral_creates_nothing_and_development_appends_raw_fields(self):
        with tempfile.TemporaryDirectory() as parent:
            directory = Path(parent)/'ephemeral'
            self.assertIsNone(BENCH.write_frame(directory,self.frame()))
            self.assertFalse(directory.exists())
            path = BENCH.write_frame(directory,self.frame(),recording_mode='development')
            BENCH.write_frame(directory,self.frame(frame_id=2),recording_mode='development')
            rows = BENCH.read_predictions(path)
            self.assertEqual(len(rows),2)
            self.assertEqual(json.loads(rows[0]['variants_json'])['full_raw']['landmarks'][0]['z'],-.2)
            self.assertEqual(len(list(directory.glob('*.csv'))),1)
            self.assertFalse(list(directory.rglob('*.png')))
            self.assertFalse(list(directory.rglob('*.mp4')))

    def test_same_source_frame_variants_keep_input_pixels_and_matching_timestamps(self):
        class Observer:
            def __init__(self): self.calls=[]
            def observe(self,image,timestamp):
                self.calls.append((image.copy(),timestamp))
                return {'status':'OK','landmarks':[],'config':{},'inference_ms':1.}
        class Evaluator:
            def evaluate(self,value,**kwargs): return deepcopy(value)
        pixels = np.full((240,320,3),17,np.uint8)
        observers = {name:Observer() for name in ('full_raw','heavy_raw','full_person_crop')}
        result = BENCH.infer_variants(pixels,timestamp_ms=123,timestamp_seconds=.123,
            yolo={'inference_status':'OK','raw_detections':[]},observers=observers,evaluator=Evaluator())
        self.assertEqual(set(result),{'full_raw','heavy_raw','full_person_crop','full_reliability'})
        for observer in observers.values():
            self.assertEqual(observer.calls[0][1],123)
            self.assertTrue(np.all(observer.calls[0][0]==17))
        self.assertTrue(np.all(pixels==17))

    def test_multiple_persons_invalidates_derived_reliability_without_changing_raw_pose_count(self):
        from data_collection.Camera.pose_reliability import PoseReliabilityEvaluator
        class Observer:
            def observe(self,image,timestamp):
                return {'status':'OK','pose_count':1,'landmarks':[
                    {'pose_index':0,'landmark_id':15,'x':.4,'y':.5,'z':-.1,
                     'presence':.9,'visibility':.9,'reliable':True,'score_qualified':True}],
                    'config':{},'inference_ms':1.}
        pixels = np.zeros((240,320,3),np.uint8)
        result = BENCH.infer_variants(pixels,timestamp_ms=123,timestamp_seconds=.123,
            yolo={'inference_status':'OK','raw_detections':[{'class_name':'person'},{'class_name':'person'}]},
            observers={'full_raw':Observer(),'full_person_crop':Observer()},evaluator=PoseReliabilityEvaluator())
        self.assertEqual(result['full_raw']['pose_count'],1)
        self.assertEqual(result['full_reliability']['pose_count'],1)
        self.assertTrue(result['full_raw']['landmarks'][0]['reliable'])
        self.assertFalse(result['full_reliability']['landmarks'][0]['reliable'])
        self.assertEqual(result['full_reliability']['landmarks'][0]['reliability_status'],'UNKNOWN')

    def test_manual_snapshot_is_explicit_and_roundtrips_predictions_into_pixel_metrics(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            frame = self.frame()
            pixels = np.full((240,320,3),50,np.uint8)
            with self.assertRaises(ValueError):
                BENCH.save_selected_frame(directory,pixels,frame,recording_mode='ephemeral',allow_snapshots=True)
            self.assertEqual(list(Path(directory).iterdir()),[])
            selected = BENCH.save_selected_frame(directory,pixels,frame,recording_mode='development',allow_snapshots=True)
            predictions = BENCH.read_predictions(selected)
            metadata = predictions[0]
            image = cv2.imdecode(np.frombuffer((selected.parent/metadata['image_path']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            self.assertTrue(np.array_equal(image,pixels))
            truth = BENCH.append_ground_truth(directory,session_id='synthetic_session',frame_id=1,
                frame_width=320,frame_height=240,labels=[dict(landmark_id=15,visibility='visible',x_px=80,y_px=120)])
            metrics = BENCH.evaluate_predictions(predictions,truth)
            self.assertEqual(self.aggregate(metrics)['mean_pixel_error'],0.)
            self.assertEqual(len(list(Path(directory).rglob('*.png'))),1)
            self.assertFalse(list(Path(directory).rglob('*.mp4')))

    def test_cli_defaults_are_memory_only_and_rejects_accidental_snapshot_opt_in(self):
        args = BENCH.get_args(['live','--max-frames','3','--max-seconds','10','--no-preview'])
        self.assertEqual(args.recording_mode,'ephemeral')
        self.assertFalse(args.heavy)
        with patch('sys.stderr'):
            with self.assertRaises(SystemExit):
                BENCH.get_args(['live','--allow-snapshots'])


if __name__ == '__main__':
    unittest.main()
