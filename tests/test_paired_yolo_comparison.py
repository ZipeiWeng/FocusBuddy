"""Two-model same-frame path, without real models/camera/API."""
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import paired_yolo_comparison as paired


def fake_output(name='display screen'):
    return {'model_name':'fake.pt','raw_detections':[{'class_name':name,'class_id':62,'confidence':.9,'bbox_xyxy':[1,2,20,30]}],
        'inference_ms':1.,'inference_status':'OK','annotated_frame':None,'error':'','config':{}}


def fake_shared(frame,meta,*,roi=True):
    digest=hashlib.sha256(frame.tobytes()).hexdigest();bounds=[10,10,40,40]
    full={role:fake_output(name) for role,name in (('baseline','phone'),('candidate','camera'))}
    hands={}
    for role,name in (('baseline','bottle'),('candidate','camera')):
        mapped={'class_name':name,'class_id':1,'confidence':.8,'bbox_xyxy':[11,12,30,39],
                'bbox_roi_xyxy':[1,2,20,29],**{key:meta[key] for key in ('session_id','frame_id','sample_id')}}
        hands[role]={'status':'ROI_OK' if roi else 'FULL_FRAME_FALLBACK',
            'fallback_reason':'' if roi else 'no_current_reliable_wrists','source_frame_sha256':digest,
            'additional_inference_ms':2. if roi else 0.,'rois':[
                {'hand':'left','roi_xyxy':bounds[:],'inference_status':'OK','mapping_status':'OK',
                 'raw_detections':[dict(mapped,bbox_xyxy=[1,2,20,29])],'mapped_detections':[mapped]}] if roi else []}
    return {'full_frame':full,'hand_roi':hands,'common_pose':{'status':'OK','inference_ms':np.float32(1.)},
        'common_motion':{'camera_motion_status':'STABLE'},'same_source_frame_sha256':digest,'pair_processing_ms':8.,
        'roi_signature':[{'hand':'left','roi_xyxy':bounds,
            'crop_pixel_sha256':hashlib.sha256(frame[10:40,10:40].copy().tobytes()).hexdigest()}] if roi else []}


class PairedComparisonTests(unittest.TestCase):
    def test_shared_pose_config_reuses_heavy_reliability_defaults_without_cloud_or_logger(self):
        args=paired.get_args(['--baseline','a.pt','--candidate','b.pt','--shared-hand-roi','--conf','.3','--imgsz','320'])
        configured=paired._shared_pose_args(args)
        self.assertEqual(configured.recording_mode,'ephemeral');self.assertEqual(configured.ai_verification,'off')
        self.assertTrue(configured.pose_model.endswith('pose_landmarker_heavy.task'))
        self.assertEqual(configured.pose_input,'person_crop');self.assertTrue(configured.safe_person_crop)
        self.assertTrue(configured.pose_reliability);self.assertEqual(configured.pose_fps,0)
        self.assertFalse(configured.hand_roi);self.assertFalse(configured.screen_roi)
        self.assertEqual((configured.conf,configured.imgsz),(.3,320))

    def test_shared_merge_retains_each_model_full_and_roi_raw_without_cross_side_contamination(self):
        frame=np.arange(80*100*3,dtype=np.uint8).reshape(80,100,3)
        meta={'session_id':'s','frame_id':3,'sample_id':'sample','source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()}
        pair=fake_shared(frame,meta);before=frame.copy();outputs=paired._shared_outputs(frame,meta,pair)
        self.assertEqual([item['class_name'] for item in outputs['baseline']['raw_detections']],['phone','bottle'])
        self.assertEqual([item['class_name'] for item in outputs['candidate']['raw_detections']],['camera','camera'])
        self.assertEqual(pair['full_frame']['baseline']['raw_detections'][0]['class_name'],'phone')
        np.testing.assert_array_equal(frame,before)
        args=SimpleNamespace(shared_hand_roi=True)
        with patch.object(paired,'predict_options',return_value={}):
            row=paired.csv_row(meta,outputs,{'baseline':{'sha256':'a'},'candidate':{'sha256':'b'}},args,pair=pair)
        self.assertEqual(json.loads(row['shared_roi_signature']),pair['roi_signature'])
        self.assertEqual(json.loads(row['baseline_hand_roi_output'])['rois'][0]['raw_detections'][0]['class_name'],'bottle')
        self.assertEqual(json.loads(row['shared_pose'])['inference_ms'],1.)

    def test_shared_missing_wrists_falls_back_to_each_full_frame_not_empty_or_other_model(self):
        frame=np.zeros((80,100,3),np.uint8)
        meta={'session_id':'s','frame_id':3,'sample_id':'sample','source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest()}
        pair=fake_shared(frame,meta,roi=False);outputs=paired._shared_outputs(frame,meta,pair)
        self.assertEqual([d['class_name'] for d in outputs['baseline']['raw_detections']],['phone'])
        self.assertEqual([d['class_name'] for d in outputs['candidate']['raw_detections']],['camera'])
        self.assertEqual(outputs['baseline']['inference_status'],'OK')
        for corrupt in ('source','crop','bounds','target_identity'):
            pair=fake_shared(frame,meta)
            if corrupt=='source':pair['same_source_frame_sha256']='0'*64
            elif corrupt=='crop':pair['roi_signature'][0]['crop_pixel_sha256']='0'*64
            elif corrupt=='bounds':pair['hand_roi']['candidate']['rois'][0]['roi_xyxy']=[11,10,40,40]
            else:pair['hand_roi']['candidate']['rois'][0]['mapped_detections'][0]['sample_id']='wrong-source'
            with self.subTest(corrupt=corrupt),self.assertRaises(ValueError):paired._shared_outputs(frame,meta,pair)

    def test_shared_mock_end_to_end_uses_one_reader_one_helper_and_resets_on_camera_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'base.pt';b=root/'candidate.pt';a.write_bytes(b'base');b.write_bytes(b'candidate')
            frame=np.zeros((80,100,3),np.uint8);readers=[];helpers=[];opened=[];shown=[]
            class Reader:
                def __init__(self,*args,**kwargs):readers.append(self);self.index=0
                def start(self):return self
                def read(self,**kwargs):
                    self.index+=1
                    return {'frame':None if self.index==2 else frame,'timestamp_utc':'2099-01-01T00:00:00Z',
                            'camera_status':'DISCONNECTED' if self.index==2 else 'CONNECTED','received_monotonic':0.}
                def close(self,**kwargs):return True
            class Shared:
                def __init__(self,models,names,args,session_id,**kwargs):
                    helpers.append(self);self.kwargs=kwargs;self.args=args;self.calls=0;self.resets=[];self.closed=False
                def infer(self,pixels,meta):
                    self.calls+=1;np.testing.assert_array_equal(pixels,frame)
                    return fake_shared(pixels,meta,roi=self.calls==1)
                def reset(self,reason):self.resets.append(reason)
                def close(self):self.closed=True
            def load(name):opened.append(name);return name
            args=paired.get_args(['--baseline',str(a),'--candidate',str(b),'--shared-hand-roi',
                '--output-parent',str(root/'out'),'--max-frames','3','--no-preview'])
            compose=paired.compose_display
            def inspect(frame,outputs,*args):shown.append(list(outputs));return compose(frame,outputs,*args)
            with patch.dict(sys.modules,{'ultralytics':SimpleNamespace(YOLO=load),
                    'data_collection.Camera.camera_candidate_evaluation':SimpleNamespace(SharedHandROIPair=Shared)}),\
                    patch.object(paired,'LatestFrameReader',Reader),patch.object(paired,'warmup_models',return_value={}),\
                    patch.object(paired,'compose_display',side_effect=inspect):
                directory=paired.run(args)
            self.assertEqual((len(opened),len(readers),len(helpers)),(2,1,1))
            self.assertFalse(helpers[0].kwargs['independent_stills']);self.assertTrue(helpers[0].closed)
            self.assertEqual(helpers[0].calls,2);self.assertEqual(helpers[0].resets,['CAMERA_DISCONNECTED'])
            self.assertTrue(all(labels==['V0 BASELINE','V1 TRAINED'] for labels in shown))
            with (directory/'paired_detections.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),3);self.assertEqual(rows[0]['shared_hand_roi'],'True')
            self.assertEqual(rows[1]['baseline_inference_status'],'NOT_RUN_CAMERA_UNAVAILABLE')
            self.assertEqual(json.loads(rows[2]['shared_roi_signature']),[])
            self.assertEqual(json.loads(rows[2]['baseline_hand_roi_output'])['status'],'FULL_FRAME_FALLBACK')
            self.assertFalse(list(directory.rglob('*.avi')));self.assertFalse(list(directory.rglob('*.png')))

    def test_weights_must_exist_and_differ_before_model_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);a=p/'base.pt';b=p/'candidate.pt';a.write_bytes(b'base')
            with self.assertRaisesRegex(ValueError,'existing local'):paired.validate_weights(a,b)
            b.write_bytes(b'base')
            with self.assertRaisesRegex(ValueError,'identical'):paired.validate_weights(a,b)
            b.write_bytes(b'candidate')
            self.assertNotEqual(paired.validate_weights(a,b)['baseline']['sha256'],paired.validate_weights(a,b)['candidate']['sha256'])

    def test_identical_input_pixels_raw_labels_retained_and_canonical_display_only(self):
        frame=np.arange(80*100*3,dtype=np.uint8).reshape(80,100,3);original=frame.copy();seen=[]
        def infer(model,name,pixels,args,**kwargs):
            seen.append(pixels.copy());pixels[:]=0;return fake_output('display screen' if model==1 else 'keyboard')
        args=SimpleNamespace(baseline='base.pt',candidate='candidate.pt')
        result=paired.infer_pair(frame,{'baseline':1,'candidate':2},args,inference=infer)
        for pixels in seen:np.testing.assert_array_equal(pixels,original)
        np.testing.assert_array_equal(frame,original)
        self.assertEqual(result['baseline']['raw_detections'][0]['class_name'],'display screen')
        self.assertEqual(result['baseline']['canonical_detections'][0]['canonical_class'],'monitor')
        self.assertEqual(result['candidate']['canonical_detections'][0]['canonical_class'],'keyboard')
        display=paired.display_outputs(result)
        self.assertEqual(display['baseline']['raw_detections'][0]['class_name'],'monitor')
        self.assertEqual(result['baseline']['raw_detections'][0]['class_name'],'display screen')

    def test_zero_detection_and_failure_remain_different(self):
        frame=np.zeros((40,60,3),np.uint8)
        def infer(model,*args,**kwargs):
            output=fake_output();output.update(raw_detections=[] if model==1 else None,inference_status='OK' if model==1 else 'ERROR');return output
        outputs=paired.infer_pair(frame,{'baseline':1,'candidate':2},SimpleNamespace(baseline='a',candidate='b'),inference=infer)
        with patch.object(paired,'predict_options',return_value={'conf':.25}):
            row=paired.csv_row({'frame_id':4},outputs,{'baseline':{'sha256':'a'},'candidate':{'sha256':'b'}},None)
        self.assertEqual(row['baseline_raw_detections'],'[]')
        self.assertEqual(row['candidate_raw_detections'],'null')
        self.assertEqual(row['candidate_inference_status'],'ERROR')

    def test_mock_end_to_end_opens_one_reader_and_two_explicit_models_no_media_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'base.pt';b=root/'candidate.pt';a.write_bytes(b'base');b.write_bytes(b'candidate')
            frame=np.zeros((80,100,3),np.uint8);opened=[];readers=[]
            class Reader:
                def __init__(self,*args,**kwargs):readers.append(self)
                def start(self):return self
                def read(self,**kwargs):return {'frame':frame,'timestamp_utc':'2099-01-01T00:00:00Z','camera_status':'CONNECTED','received_monotonic':0.}
                def close(self,**kwargs):return True
            def load(name):opened.append(name);return name
            args=paired.get_args(['--baseline',str(a),'--candidate',str(b),'--output-parent',str(root/'out'),'--max-frames','1','--no-preview'])
            before=(a.read_bytes(),b.read_bytes())
            with patch.dict(sys.modules,{'ultralytics':SimpleNamespace(YOLO=load)}),patch.object(paired,'LatestFrameReader',Reader),patch.object(paired,'warmup_models',return_value={}),patch.object(paired,'infer_frame',return_value=fake_output()),patch.object(paired,'predict_options',return_value={'conf':.25}):
                directory=paired.run(args)
            self.assertEqual(len(opened),2);self.assertEqual(len(readers),1)
            manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
            self.assertFalse(manifest['third_model_loaded']);self.assertFalse(manifest['training_started'])
            self.assertFalse(manifest['record_video_opt_in']);self.assertFalse(manifest['periodic_snapshots_opt_in'])
            with (directory/'paired_detections.csv').open(encoding='utf-8-sig',newline='') as stream:rows=list(csv.DictReader(stream))
            self.assertEqual(len(rows),1);self.assertEqual(rows[0]['frame_id'],'1')
            self.assertEqual(rows[0]['source_frame_sha256'],hashlib.sha256(frame.tobytes()).hexdigest())
            self.assertEqual(rows[0]['baseline_inference_status'],'OK');self.assertEqual(rows[0]['candidate_inference_status'],'OK')
            self.assertFalse(list(directory.rglob('*.avi')));self.assertFalse(list(directory.rglob('*.png')))
            self.assertEqual((a.read_bytes(),b.read_bytes()),before)

    def test_opt_in_media_saves_the_same_source_not_another_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'base.pt';b=root/'candidate.pt';a.write_bytes(b'base');b.write_bytes(b'candidate')
            frame=np.random.default_rng(17).integers(0,256,(80,100,3),np.uint8)
            class Reader:
                def __init__(self,*args,**kwargs):pass
                def start(self):return self
                def read(self,**kwargs):return {'frame':frame,'timestamp_utc':'2099-01-01T00:00:00Z','camera_status':'CONNECTED','received_monotonic':0.}
                def close(self,**kwargs):return True
            args=paired.get_args(['--baseline',str(a),'--candidate',str(b),'--output-parent',str(root/'out'),
                '--max-frames','1','--no-preview','--record-video','--snapshot-interval','1'])
            with patch.dict(sys.modules,{'ultralytics':SimpleNamespace(YOLO=lambda x:x)}),patch.object(paired,'LatestFrameReader',Reader),patch.object(paired,'warmup_models',return_value={}),patch.object(paired,'infer_frame',return_value=fake_output()),patch.object(paired,'predict_options',return_value={'conf':.25}):
                directory=paired.run(args)
            media=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))['media']
            self.assertTrue(media['video_ready']);self.assertEqual(media['snapshot_count'],1)
            media_directory=Path(media['directory'])
            records=[json.loads(line) for line in (media_directory/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(records[0]['original_pixels_sha256'],hashlib.sha256(frame.tobytes()).hexdigest())
            self.assertEqual(len(list(media_directory.glob('*_original.png'))),1)
            self.assertEqual(len(list(media_directory.glob('*_comparison.png'))),1)
            self.assertEqual(len(list(media_directory.glob('*.avi'))),1)


if __name__=='__main__':unittest.main()
