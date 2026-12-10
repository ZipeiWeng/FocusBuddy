"""Controlled pair entry: synthetic pixels/models, real isolated storage."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import pose_pair_benchmark as LIVE


class FakePose:
    instances = []

    def __init__(self, path, **options):
        self.model_name = Path(path).name
        self.config = {'running_mode': options['running_mode']}
        self.calls, self.closed = [], False
        FakePose.instances.append(self)

    def observe(self, pixels, timestamp):
        self.calls.append((pixels.copy(), timestamp))
        shift = .05 if 'heavy' in self.model_name else 0
        positions = {11:(.4,.3),12:(.6,.3),13:(.3,.5),14:(.7,.5),15:(.2,.7),16:(.8,.7)}
        return {'status':'OK','model_name':self.model_name,'timestamp_ms':timestamp,
                'pose_count':1,'inference_ms':2.,'config':deepcopy(self.config),'error':'',
                'landmarks':[{'pose_index':0,'landmark_id':i,'x':xy[0]+shift,'y':xy[1],
                    'z':-.1,'visibility':.99,'presence':.99,'score_qualified':True,
                    'reliable':True,'missing_reason':''} for i,xy in positions.items()]}

    def close(self):
        self.closed = True


class Reader:
    instances = []

    def __init__(self, *args, **kwargs):
        self.closed = False
        self.frame = np.zeros((240,320,3),np.uint8)
        self.frame[:,:,0] = np.arange(320,dtype=np.uint16).astype(np.uint8)[None,:]
        base = time.monotonic() - .5
        self.packets = iter([{'frame':self.frame.copy(),'source_frame_id':i,'sequence':i,
            'timestamp_utc':f'2099-01-01T12:00:0{i}Z','received_monotonic':base+i*.01,
            'camera_failures_total':0} for i in (1,2,3,4)])
        Reader.instances.append(self)

    def start(self): return self
    def read(self, **kwargs): return next(self.packets)
    def close(self, **kwargs): self.closed=True


class PairedLiveTests(unittest.TestCase):
    def test_legacy_report_recovers_shared_overhead_without_rewriting_raw_record(self):
        frame={'camera_status':'CONNECTED','processing_ms':20.,'yolo_ms':3.,
               'branches':{'full':{'processing_ms':6.,'complete_ms':9.},
                           'heavy':{'processing_ms':10.,'complete_ms':13.}},'config':{}}
        original=deepcopy(frame)
        result=LIVE.frame_for_report(frame)
        self.assertEqual(result['shared_preprocess_ms'],7.)
        self.assertEqual(result['branches']['full']['complete_ms'],13.)
        self.assertEqual(result['branches']['heavy']['complete_ms'],17.)
        self.assertEqual(frame,original)

    def collect(self, directory, *extra, preview=False):
        FakePose.instances, Reader.instances = [], []
        args = LIVE.get_args(['live','--output-dir',str(directory),'--max-frames','2','--no-preview',*extra])
        args.no_preview = not preview
        yolo = {'model_name':'yolo26m.pt','inference_status':'OK','inference_ms':3.,'config':{},
                'raw_detections':[{'class_name':'person','class_id':0,'confidence':.9,
                                   'bbox_xyxy':[80,20,240,220]}]}
        with patch.object(LIVE,'PoseObserver',FakePose), patch.object(LIVE,'LatestFrameReader',Reader), \
                patch.object(LIVE,'infer_frame',return_value=yolo), patch.object(LIVE,'warmup_models'), \
                patch('ultralytics.YOLO',return_value=object()), contextlib.redirect_stdout(io.StringIO()):
            summary = LIVE.run_live(args)
        self.assertEqual(len(Reader.instances),1)
        self.assertTrue(Reader.instances[0].closed)
        self.assertTrue(all(p.closed for p in FakePose.instances))
        return summary

    def test_failed_automatic_capture_is_backed_off_without_consuming_success_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(LIVE.PairLogger,'write_snapshot',side_effect=OSError('synthetic disk failure')) as save:
                self.collect(directory,'--auto-screenshots','--screenshot-interval','60','--disagreement-px','1')
            self.assertEqual(save.call_count,1)
            self.assertFalse(list(Path(directory).rglob('*.png')))

    def test_frozen_manual_snapshot_keeps_the_original_displayed_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('cv2.namedWindow'),patch('cv2.imshow'),patch('cv2.destroyWindow'), \
                    patch('cv2.getWindowProperty',return_value=1),patch('cv2.waitKey',side_effect=[ord(' '),ord('s')]):
                self.collect(directory,preview=True)
            sidecar=next(Path(directory).rglob('pair_*.json'))
            metadata=json.loads(sidecar.read_text(encoding='utf-8'))
            self.assertEqual(metadata['frame_id'],2)
            self.assertEqual(metadata['pair_frame']['frame_id'],2)

    def test_report_with_human_truth_records_measured_scope_and_truth_provenance(self):
        from data_collection.Camera.pose_accuracy_benchmark import append_ground_truth
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.collect(root)
            csv_path=next(root.glob('pose_pair_frames_v1_*.csv'))
            frame=LIVE.read_pair_frames(csv_path)[0]
            append_ground_truth(root,session_id=frame['session_id'],frame_id=frame['frame_id'],
                frame_width=320,frame_height=240,labels=[dict(landmark_id=15,visibility='visible',x_px=80,y_px=120)])
            truth=root/'pose_ground_truth_v1.csv'
            with contextlib.redirect_stdout(io.StringIO()):
                LIVE.main(['report',str(csv_path),'--ground-truth',str(truth),'--output-dir',directory,
                           '--session-id',frame['session_id']])
            reports=[json.loads(path.read_text(encoding='utf-8'))['summary'] for path in root.glob('pose_pair_report_*.json')]
            measured=[report for report in reports if report.get('ground_truth_metrics')]
            self.assertEqual(len(measured),1)
            self.assertEqual(measured[0]['ground_truth_accuracy'],'measured_for_annotated_frames_only')
            self.assertEqual(measured[0]['ground_truth_source_sha256'],hashlib.sha256(truth.read_bytes()).hexdigest())

    def test_defaults_record_only_independent_csv_and_report_same_frame_same_roi(self):
        args = LIVE.get_args(['live'])
        self.assertEqual(args.recording_mode,'development')
        self.assertFalse(args.auto_screenshots)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            old=root/'historical.csv'
            old.write_bytes(b'old,header\nretained,history\n')
            self.collect(root)
            frames=LIVE.read_pair_frames(next(root.glob('pose_pair_frames_v1_*.csv')))
            self.assertEqual([f['frame_id'] for f in frames],[2,3])
            for frame in frames:
                inputs=[frame['branches'][b]['raw']['config']['shared_input'] for b in ('full','heavy')]
                self.assertEqual(inputs[0],inputs[1])
                self.assertEqual(inputs[0]['source_frame_id'],frame['frame_id'])
                self.assertEqual(frame['source_frame_sha256'],hashlib.sha256(Reader.instances[0].frame.tobytes()).hexdigest())
                self.assertTrue(frame['comparison_eligible'])
            self.assertNotEqual(frames[0]['execution_order'],frames[1]['execution_order'])
            self.assertTrue(list(root.glob('*.md')) or list(root.rglob('*.md')))
            self.assertFalse(list(root.rglob('*.png')))
            self.assertEqual(old.read_bytes(),b'old,header\nretained,history\n')

    def test_ephemeral_creates_no_history_report_or_media(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)/'not-created'
            self.collect(root,'--recording-mode','ephemeral')
            self.assertFalse(root.exists())

    def test_opt_in_disagreement_images_obey_auto_count_limit_and_keep_original(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            self.collect(root,'--auto-screenshots','--max-screenshots','1','--disagreement-px','1')
            images=list(root.rglob('*.png'))
            self.assertEqual(len(images),2)
            originals=[p for p in images if 'original' in p.name]
            self.assertEqual(len(originals),1)
            decoded=cv2.imdecode(np.frombuffer(originals[0].read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded,Reader.instances[0].frame)
            self.assertFalse(list(root.rglob('*.mp4')))

    def test_invalid_shared_settings_and_ephemeral_auto_are_rejected(self):
        for flags in (['--min-presence','1.1'],['--crop-padding','-1'],
                      ['--max-screenshots','-1'],['--recording-mode','ephemeral','--auto-screenshots']):
            with self.subTest(flags=flags), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                LIVE.get_args(['live',*flags])


if __name__=='__main__': unittest.main()
