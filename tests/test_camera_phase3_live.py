"""Phase 3 integration: synthetic pixels, real filtering/storage, injected models."""
from copy import deepcopy
import contextlib
import csv
import hashlib
import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import live_yolo as LIVE
from data_collection.Camera import single_camera_observation as PIPE
from tests import test_yolo_live as HARNESS


JOINTS=((11,'left_shoulder',.4,.25),(12,'right_shoulder',.6,.25),
        (13,'left_elbow',.3,.5),(14,'right_elbow',.7,.5),
        (15,'left_wrist',.2,.65),(16,'right_wrist',.8,.65))


class Pose:
    def __init__(self,model='',**kwargs):
        self.model,self.options,self.calls=model,kwargs,[]
        self.occluded=set()
        self.missing_first_wrist=False
        self.closed=False

    def observe(self,pixels,timestamp_ms):
        self.calls.append(pixels.copy())
        landmarks=[{'pose_index':0,'landmark_id':i,'landmark_name':name,'x':x,'y':y,'z':-.1,
            'visibility':.01 if i in self.occluded else .99,'presence':.99,
            'score_qualified':i not in self.occluded,'reliable':i not in self.occluded}
            for i,name,x,y in JOINTS]
        if self.missing_first_wrist and len(self.calls)==1:
            landmarks=[p for p in landmarks if p['landmark_id']!=16]
        return {'status':'OK','model_name':str(self.model),'pose_count':1,'timestamp_ms':timestamp_ms,
                'landmarks':landmarks,'inference_ms':4.,'config':{},'error':''}

    def close(self): self.closed=True


class Motion:
    def __init__(self,**kwargs): self.resets=[]
    def reset(self,reason='INITIAL'): self.resets.append(reason)
    def observe(self,frame,**kwargs):
        return {'camera_motion_status':'UNDETERMINED','config':{},'error':''}


def full_output():
    return {'inference_status':'OK','model_name':'yolo26m.pt','inference_ms':7.,'config':{},'error':'',
            'raw_detections':[{'class_id':0,'class_name':'person','confidence':.95,
                'bbox_xyxy':[70,20,280,220]},
                {'class_id':39,'class_name':'bottle','confidence':.8,'bbox_xyxy':[5,5,20,30]}]}


def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream: return list(csv.DictReader(stream))


class Phase3PipelineTests(unittest.TestCase):
    def pipeline(self,directory,*options,mode='development'):
        args=LIVE.get_args(['--recording-mode',mode,'--pose-input','full_frame','--pose-fps','0',*options])
        pose,calls=Pose(args.pose_model,enabled=args.pose),[]
        def infer(pixels):
            calls.append(pixels.copy())
            h,w=pixels.shape[:2]
            return {'model_name':'yolo26m.pt','inference_status':'OK','inference_ms':10.,'config':{},'error':'',
                    'raw_detections':[{'class_id':67,'class_name':'cell phone','confidence':.9,
                        'bbox_xyxy':[w*.3,h*.3,w*.7,h*.7]},
                        {'class_id':39,'class_name':'bottle','confidence':.7,'bbox_xyxy':[1,1,5,5]}]}
        pipeline=PIPE.SingleObservationPipeline(args,directory,'synthetic_phase3',pose_observer=pose,
                    motion_extractor=Motion(),roi_infer=infer)
        return pipeline,pose,calls

    def sample(self,pipeline,index=1,now=1.):
        pixels=np.full((240,320,3),index,np.uint8)
        meta={'frame_id':index,'timestamp_utc':f'2099-01-01T00:00:{index:02d}Z',
              'camera_status':'CONNECTED','frame_width':320,'frame_height':240,'received_monotonic':now,
              'source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),'config':{},'overall_fps':5.}
        full=full_output(); before=deepcopy(full)
        result=pipeline.process(pixels,meta,full)
        self.assertEqual(full,before)
        return result

    def test_defaults_and_full_option_benchmark_isolation(self):
        normal=LIVE.get_args([])
        self.assertEqual(Path(normal.pose_model).name,'pose_landmarker_heavy.task')
        self.assertEqual(normal.pose_input,'person_crop')
        self.assertTrue(normal.safe_person_crop and normal.hand_roi)
        self.assertEqual(LIVE.get_args(['--pose-model','pose_landmarker_full.task']).pose_model,'pose_landmarker_full.task')
        benchmark=LIVE.get_args(['--mode','benchmark'])
        self.assertFalse(benchmark.hand_roi or benchmark.safe_person_crop or benchmark.visual_features)
        self.assertEqual(benchmark.pose_input,'full_frame')

    def test_invalid_roi_and_ephemeral_media_configurations_are_rejected(self):
        for options in (['--mode','benchmark','--hand-roi'],['--hand-roi','--no-pose'],
                ['--hand-roi','--no-pose-reliability'],['--hand-roi','--camera-csv-layout','split'],
                ['--hand-roi','--yolo-fps','1'],['--hand-roi','--no-safe-person-crop'],
                ['--recording-mode','ephemeral','--record-test-video'],
                ['--recording-mode','ephemeral','--test-snapshot-interval','15']):
            with self.subTest(options=options),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                LIVE.get_args(options)

    def test_two_current_wrists_use_loaded_callback_and_single_v4_row_preserves_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            old=Path(directory)/'camera_observations_v3_2099-01-01.csv'; old.write_bytes(b'old,schema\nkeep,all\n')
            pipeline,pose,calls=self.pipeline(directory)
            result=self.sample(pipeline)
            self.assertEqual(result['hand_roi']['status'],'ROI_OK')
            self.assertEqual([r['hand'] for r in result['hand_roi']['rois']],['left','right'])
            self.assertEqual(len(calls),2)
            self.assertTrue(all(np.all(p==1) for p in calls))
            row=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')[0]
            self.assertEqual(row['hand_roi_count'],'2')
            self.assertEqual(row['inference_ms'],'31.0')
            self.assertEqual([d['class_name'] for d in json.loads(row['yolo_detections_json'])],['person','bottle'])
            detail=json.loads(row['hand_roi_json'])
            for roi in detail['rois']:
                self.assertEqual([d['class_name'] for d in roi['raw_detections']],['cell phone','bottle'])
                self.assertTrue(all(d['sample_id']==row['sample_id'] for d in roi['mapped_detections']))
                self.assertEqual(roi['mapped_detections'][0]['source'],roi['hand']+'_hand_roi')
            self.assertEqual(old.read_bytes(),b'old,schema\nkeep,all\n')
            self.assertFalse(list(Path(directory).rglob('*.png')))
            self.assertFalse(list(Path(directory).rglob('*.mp4')))

    def test_only_left_reliable_does_not_invent_right_roi(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory); pose.occluded={14,16}
            result=self.sample(pipeline)
            self.assertEqual([r['hand'] for r in result['hand_roi']['rois']],['left'])
            right=next(p for p in result['pose']['landmarks'] if p['landmark_id']==16)
            self.assertEqual(right['x'],.8)
            self.assertIsNone(right['analysis_x'])
            self.assertEqual(len(calls),1)

    def test_lost_wrists_keep_full_frame_and_do_not_reuse_previous_positions(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory)
            self.sample(pipeline)
            pose.occluded={13,14,15,16}
            result=self.sample(pipeline,index=2,now=1.2)
            self.assertEqual(result['hand_roi']['status'],'FULL_FRAME_FALLBACK')
            self.assertEqual(result['hand_roi']['rois'],[])
            self.assertEqual(len(calls),2)
            row=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')[-1]
            self.assertEqual(row['yolo_inference_status'],'OK')
            self.assertEqual(len(json.loads(row['yolo_detections_json'])),2)

    def test_pose_rate_skip_is_current_frame_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory,'--pose-fps','1')
            self.sample(pipeline)
            result=self.sample(pipeline,index=2,now=1.1)
            self.assertEqual(result['pose']['status'],'SKIPPED')
            self.assertEqual(result['hand_roi']['status'],'FULL_FRAME_FALLBACK')
            self.assertEqual(len(calls),2)

    def test_safe_clipped_crop_falls_back_before_pose(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory,'--pose-input','person_crop')
            result=self.sample(pipeline)
            self.assertEqual(pose.calls[0].shape,(240,320,3))
            transform=result['pose']['config']['pose_input']
            self.assertEqual(transform['actual_mode'],'full_frame')
            self.assertTrue(transform['fallback_reason'])

    def test_same_frame_crop_retry_keeps_both_raw_outputs_and_actual_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory,'--pose-input','person_crop','--pose-crop-padding','0')
            pose.missing_first_wrist=True
            result=self.sample(pipeline)
            self.assertEqual(len(pose.calls),2)
            self.assertEqual(pose.calls[0].shape,(200,210,3))
            self.assertEqual(pose.calls[1].shape,(240,320,3))
            config=result['pose']['config']
            self.assertEqual(config['pose_input_attempt_count'],2)
            self.assertEqual(config['total_inference_ms'],8.)
            self.assertEqual(len(config['pose_input_attempts'][0]['landmarks']),5)
            self.assertEqual(config['pose_input']['actual_mode'],'full_frame')

    def test_full_pose_retry_cost_is_retained_even_with_roi_disabled(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory,'--no-hand-roi','--pose-input','person_crop','--pose-crop-padding','0')
            pose.missing_first_wrist=True
            self.sample(pipeline)
            row=read(Path(directory)/'camera_observations_v3_2099-01-01.csv')[0]
            self.assertEqual(row['inference_ms'],'15.0')
            self.assertEqual(len(pose.calls),2)
            self.assertFalse(calls)

    def test_capture_age_at_write_includes_additional_roi_latency(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory)
            clock=[1.]
            original=pipeline.hand_roi.infer
            def advance(pixels):
                result=original(pixels)
                clock[0]=2.
                return result
            pipeline.hand_roi.infer=advance
            with patch.object(PIPE.time,'monotonic',side_effect=lambda:clock[0]):
                self.sample(pipeline)
            row=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')[0]
            self.assertEqual(json.loads(row['capture_config_json'])['capture_age_at_write_ms'],1000.)

    def test_roi_exception_preserves_full_frame_and_error_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            pipeline,pose,calls=self.pipeline(directory)
            def fail(pixels): raise RuntimeError('synthetic ROI failure')
            pipeline.hand_roi.infer=fail
            result=self.sample(pipeline)
            self.assertEqual(result['hand_roi']['status'],'ROI_ERROR')
            row=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')[0]
            self.assertEqual(row['yolo_inference_status'],'OK')
            self.assertEqual(row['hand_roi_count'],'2')
            self.assertTrue(all(r['raw_detections'] is None for r in json.loads(row['hand_roi_json'])['rois']))

    def test_ephemeral_no_history_and_disconnect_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            target=Path(directory)/'must_not_exist'
            pipeline,pose,calls=self.pipeline(target,mode='ephemeral')
            self.sample(pipeline)
            pipeline.disconnected({'frame_id':2,'timestamp_utc':'2099-01-01T00:00:02Z',
                'camera_status':'DISCONNECTED','config':{}},{'model_name':'yolo26m.pt',
                'inference_status':'NOT_RUN','raw_detections':None,'inference_ms':None,'config':{}})
            self.assertEqual(pipeline.logger.latest_sample['hand_roi']['status'],'NOT_RUN')
            self.assertFalse(target.exists())
            pipeline.close(); self.assertTrue(pose.closed)

    def test_live_entry_reuses_one_model_and_one_camera_for_full_plus_two_rois(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(PIPE,'PoseObserver',Pose),patch.object(PIPE,'MotionFeatureExtractor',Motion):
                out=HARNESS.LiveYOLOTests().collect(directory,mode='single',
                    frames=[np.full((240,320,3),11,np.uint8),np.full((240,320,3),22,np.uint8)],
                    objects_by_slot={'single':[(67,.8,[5,5,15,15])]},
                    extra_args=['--visual-features','--pose-input','full_frame','--pose-fps','0'])
            self.assertEqual(len(out.loaded),1)
            self.assertEqual(sum(e[0]=='open' for e in out.events),1)
            self.assertEqual(sum(e[0]=='read' for e in out.events),2)
            self.assertEqual(len(out.calls),6)
            rows=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')
            self.assertEqual(len(rows),2)
            self.assertEqual([r['hand_roi_count'] for r in rows],['2','2'])

    def test_live_duration_limit_stops_acquisition_and_marks_test_prompt_as_not_truth(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(PIPE,'PoseObserver',Pose),patch.object(PIPE,'MotionFeatureExtractor',Motion):
                out=HARNESS.LiveYOLOTests().collect(directory,mode='single',
                    frames=[np.full((240,320,3),i,np.uint8) for i in (11,22,33,44,55)],
                    extra_args=['--visual-features','--pose-input','full_frame','--pose-fps','0',
                                '--max-seconds','.1','--test-action-prompts'])
            # The fake camera takes .01s and each of three YOLO calls .02s.
            # The current frame finishes before checking the wall-time limit.
            self.assertEqual(sum(e[0]=='read' for e in out.events),2)
            rows=read(Path(directory)/'camera_observations_v4_2099-01-01.csv')
            self.assertEqual(len(rows),2)
            for row in rows:
                config=json.loads(row['capture_config_json'])
                self.assertEqual(config['test_action_stage'],1)
                self.assertFalse(config['test_prompt_is_ground_truth'])

    def test_live_recording_exports_readable_video_and_same_frame_png_pairs(self):
        import cv2
        from data_collection.Camera import camera_test_media as MEDIA
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(PIPE,'PoseObserver',Pose),patch.object(PIPE,'MotionFeatureExtractor',Motion), \
                    patch.object(MEDIA,'_load_cv2',return_value=cv2):
                HARNESS.LiveYOLOTests().collect(directory,mode='single',
                    frames=[np.full((240,320,3),i,np.uint8) for i in (11,22)],
                    extra_args=['--visual-features','--pose-input','full_frame','--pose-fps','0',
                                '--record-test-video','--test-snapshot-interval','.005'])
            manifests=list((Path(directory)/'camera_test_media').glob('*/manifest.json'))
            self.assertEqual(len(manifests),1)
            manifest=json.loads(manifests[0].read_text(encoding='utf-8'))
            self.assertTrue(manifest['closed'])
            self.assertEqual(manifest['error_count'],0)
            self.assertEqual(manifest['observed_source_frame_count'],2)
            self.assertEqual(len(manifest['snapshots']),2)
            video=cv2.VideoCapture(str(manifests[0].parent/'preview.avi'))
            try:
                self.assertTrue(video.isOpened())
                ok,pixels=video.read(); self.assertTrue(ok)
                self.assertEqual(pixels.shape,(240,960,3))
            finally: video.release()

    def test_media_failure_does_not_stop_yolo_or_csv(self):
        from data_collection.Camera import camera_test_media as MEDIA
        class BrokenMedia:
            def __init__(self,*args,**kwargs): pass
            def observe(self,*args,**kwargs): raise OSError('synthetic disk error')
            def close(self,**kwargs): return {'status':'ERROR','errors':['synthetic disk error']}
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(PIPE,'PoseObserver',Pose),patch.object(PIPE,'MotionFeatureExtractor',Motion), \
                    patch.object(MEDIA,'CameraTestMediaRecorder',BrokenMedia):
                out=HARNESS.LiveYOLOTests().collect(directory,mode='single',
                    frames=[np.full((240,320,3),11,np.uint8)],
                    extra_args=['--visual-features','--pose-input','full_frame','--pose-fps','0','--record-test-video'])
            self.assertEqual(len(read(Path(directory)/'camera_observations_v4_2099-01-01.csv')),1)
            self.assertEqual(len(out.calls),3)
            self.assertIn('synthetic disk error',out.console)


if __name__=='__main__': unittest.main()
