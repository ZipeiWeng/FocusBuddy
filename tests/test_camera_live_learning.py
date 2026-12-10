"""Real admission-store fixtures; synthetic pixels, no devices/API/training."""
from copy import deepcopy
import hashlib
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera.ai_scene_discovery import CONTRACT
from data_collection.Camera.camera_learning_admission import AdmissionStore
from data_collection.Camera.camera_live_learning import LiveLearningCollector


TRACK='ai_discovery_781256083a164950955682791d9ed118'
GENERATION='c4100f77f16b44a3ba27b6f45a4483fc'
OTHER_GENERATION='9753146219864e9baafe6e1bb9dd234a5'
BOX=[20.,20.,50.,55.]
ORIGIN={'session_id':'synthetic-live','frame_id':1,'sample_id':'original-ai-sample',
    'timestamp_utc':'2026-12-09T10:00:00Z','source_frame_sha256':'a'*64,
    'request_id':'historical-ai-request','model':'saved-synthetic-ai','object_class':'speaker','uncertainty':.05}


def fixture(number,*,uncertainty=.05,generation=GENERATION,scene='workspace',question=False):
    pixels=np.random.default_rng(number).integers(20,230,(80,100,3),dtype=np.uint8)
    source={'session_id':'synthetic-live','frame_id':number,'sample_id':f'live-{number}',
        'timestamp_utc':f'2026-12-09T10:00:{number-1:02d}Z','source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest()}
    origin={**ORIGIN,'uncertainty':uncertainty}
    if question:origin.update(object_class=None,candidate_class='speaker')
    obj={**source,'track_id':TRACK,'generation':generation,'scene_id':scene,'scope':'question_only' if question else 'object',
        'bbox_xyxy':deepcopy(BOX),'origin_source':origin,'source_bbox_xyxy':deepcopy(BOX),
        'tracking_validation':{'status':'VALIDATED','current_session_id':source['session_id'],'current_frame_id':number,
            'current_sample_id':source['sample_id'],'current_source_frame_sha256':source['source_frame_sha256'],
            'algorithm':'sparse_lk_fb_ransac_anchor_v1','observed_frame_steps':number,
            'anchor_appearance_similarity':.98,'adjacent_appearance_similarity':.97}}
    if not question:
        obj.update(object_identity={'status':'confirmed_candidate','object_class':'speaker','uncertainty':uncertainty,
            'label_verification':'PSEUDO_LABEL','is_ground_truth':False},
            last_ai_result={'status':'confirmed_candidate','object_class':'speaker','uncertainty':uncertainty})
    discovery={'contract':CONTRACT,'objects':[] if question else [obj],'question_targets':[obj] if question else []}
    return pixels,source,{'ai_scene_discovery':discovery},obj


class LiveLearningTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);self.collectors=[]

    def tearDown(self):
        for collector in self.collectors:collector.close()
        self.temp.cleanup()

    def collector(self,**options):
        collector=LiveLearningCollector(self.root/'admission',allow_training_images=True,**options)
        self.collectors.append(collector);return collector

    def flush(self,collector):
        deadline=time.monotonic()+3.;pause=threading.Event()
        while collector.pending_status()['worker_jobs'] and time.monotonic()<deadline:pause.wait(.003)
        self.assertEqual(collector.pending_status()['worker_jobs'],0)

    def observe(self,collector,number,*,local=(),**options):
        frame,source,verification,obj=fixture(number,**options);before=frame.copy()
        collector.observe(frame,source,verification,local_detections=local);self.flush(collector)
        np.testing.assert_array_equal(frame,before)
        return frame,source,verification,obj

    def answer(self,source,*,generation=GENERATION,original=None,kind='live_current_target'):
        return {'applied':True,'status':'corrected','object_class':'camera','question_id':'explicit-user-question',
            'source_identity':{**(original or ORIGIN),'bbox_xyxy':deepcopy(BOX)},
            'current_target_presentation':{'presentation_kind':kind,'current_identity':deepcopy(source),
                'bbox_xyxy':deepcopy(BOX),'target_id':TRACK,'target_generation':generation},
            'bbox_verified':False,'annotation_complete':False,'training_authorization':False}

    def test_two_real_current_frames_admit_high_confidence_as_pseudo_without_questions(self):
        collector=self.collector();caller=threading.get_ident();threads=[];candidates=[]
        original=collector.store.admit
        def admit(frame,source,candidate,confirmation):
            threads.append(threading.get_ident());candidates.append(deepcopy(candidate))
            return original(frame,source,candidate,confirmation)
        collector.store.admit=admit
        with patch('cv2.imshow',side_effect=AssertionError('No historical UI')):
            self.observe(collector,2)
            self.assertEqual(collector.store.list_samples(),[])
            self.observe(collector,3)
        samples=collector.store.list_samples();self.assertEqual(len(samples),1)
        sample=samples[0];self.assertEqual(sample['label_state'],'AI_PSEUDO_LABEL')
        self.assertEqual(sample['candidate_generation'],GENERATION)
        self.assertEqual(sample['ai_origin_source_identity']['frame_id'],1)
        self.assertEqual(sample['source_identity']['frame_id'],3)
        self.assertTrue(all(t!=caller for t in threads))
        self.assertTrue(all(v['class_name'] is None for v in candidates[0]['temporal_observations']))
        self.assertTrue(all(v['class_evidence']=='no_independent_local_class_observation' for v in sample['temporal_observations']))
        self.assertFalse(sample['bbox_verified']);self.assertFalse(sample['is_ground_truth']);self.assertFalse(sample['training_started'])
        self.assertFalse(sample['cloud_requests_enabled']);self.assertFalse(sample['full_image_complete'])
        self.assertEqual(len(list(self.root.rglob('crop.png'))),1)
        self.assertEqual(list(self.root.rglob('full_frame.png')),[])
        self.assertEqual(list(self.root.rglob('independent_ground_truth.json')),[])

    def test_low_confidence_current_question_target_stays_pending_without_user(self):
        collector=self.collector()
        self.observe(collector,2,uncertainty=.65,question=True)
        self.observe(collector,3,uncertainty=.65,question=True)
        events=collector.drain_events()
        self.assertEqual(events[-1]['status'],'PENDING_USER')
        self.assertEqual(collector.store.list_samples(),[])
        self.assertEqual(list(self.root.iterdir()),[])

    def test_explicit_current_user_class_is_queued_with_automatic_box_still_unverified(self):
        collector=self.collector()
        self.observe(collector,2,uncertainty=.65,question=True)
        _,source,_,_=self.observe(collector,3,uncertainty=.65,question=True)
        collector.record_feedback(self.answer(source))
        self.observe(collector,4,uncertainty=.65,question=True)
        samples=collector.store.list_samples();self.assertEqual(len(samples),1)
        sample=samples[0];self.assertEqual((sample['label_state'],sample['class_name']),('USER_CLASS_CONFIRMED','camera'))
        self.assertEqual(sample['source_identity']['frame_id'],4)
        self.assertEqual(sample['user_class_confirmation']['presentation_source_identity']['frame_id'],3)
        self.assertEqual(sample['user_class_confirmation']['generation'],GENERATION)
        self.assertFalse(sample['bbox_verified']);self.assertFalse(sample['full_image_complete'])

    def test_other_generation_or_non_live_card_cannot_reuse_user_class(self):
        for mode in ('generation','historical_card'):
            with self.subTest(mode=mode):
                collector=self.collector()
                self.observe(collector,2,uncertainty=.65)
                _,source,_,_=self.observe(collector,3,uncertainty=.65)
                answer=self.answer(source,kind='frozen_source_card' if mode=='historical_card' else 'live_current_target')
                collector.record_feedback(answer)
                gen=OTHER_GENERATION if mode=='generation' else GENERATION
                self.observe(collector,4,uncertainty=.65,generation=gen)
                self.observe(collector,5,uncertainty=.65,generation=gen)
                self.assertEqual(collector.store.list_samples(),[])

    def test_wrong_original_source_or_future_presentation_never_applies_user_class(self):
        for mode in ('origin','future'):
            with self.subTest(mode=mode):
                collector=self.collector();self.observe(collector,2,uncertainty=.65)
                _,source,_,_=self.observe(collector,3,uncertainty=.65)
                answer=self.answer(source,original={**ORIGIN,'source_frame_sha256':'f'*64} if mode=='origin' else None)
                if mode=='future':answer['current_target_presentation']['current_identity'].update(frame_id=8,timestamp_utc='2026-12-09T10:00:07Z')
                collector.record_feedback(answer);self.observe(collector,4,uncertainty=.65)
                self.assertEqual(collector.store.list_samples(),[])
                self.assertTrue(any(e.get('reason')=='original_source_or_current_presentation_mismatch' for e in collector.drain_events()))

    def test_repeated_source_pixels_or_unvalidated_mapping_are_not_two_real_frames(self):
        collector=self.collector();frame,source,verification,obj=fixture(2)
        collector.observe(frame,source,verification);collector.observe(frame,source,verification);self.flush(collector)
        self.assertEqual(collector.store.list_samples(),[])
        frame,source,verification,obj=fixture(3);obj['tracking_validation']['current_source_frame_sha256']='f'*64
        collector.observe(frame,source,verification);self.flush(collector)
        self.assertEqual(collector.store.list_samples(),[])

    def test_local_history_records_real_detector_class_not_repeated_ai_cache(self):
        collector=self.collector();local=[{'class_name':'speaker','bbox_xyxy':deepcopy(BOX)}]
        self.observe(collector,2,local=local);self.observe(collector,3,local=local)
        sample=collector.store.list_samples()[0]
        self.assertTrue(all(v['class_name']=='speaker' and v['class_evidence']=='local_detector' for v in sample['temporal_observations']))
        other=self.collector();conflict=[{'class_name':'bottle','bbox_xyxy':deepcopy(BOX)}]
        self.observe(other,4,local=conflict);self.observe(other,5,local=conflict)
        correction=next(s for s in other.store.list_samples() if s['source_identity']['frame_id']==5)
        self.assertEqual(correction['class_name'],'speaker')
        self.assertTrue(correction['ai_local_class_disagreement'])
        self.assertEqual(correction['local_model_classes'],['bottle'])
        self.assertFalse(correction['is_ground_truth'])

    def test_fluctuating_independent_local_classes_still_need_confirmation(self):
        collector=self.collector()
        self.observe(collector,2,local=[{'class_name':'bottle','bbox_xyxy':deepcopy(BOX)}])
        self.observe(collector,3,local=[{'class_name':'camera','bbox_xyxy':deepcopy(BOX)}])
        self.assertEqual(collector.store.list_samples(),[])
        self.assertTrue(any(e.get('status')=='PENDING_USER' for e in collector.drain_events()))

    def test_single_corresponding_local_box_is_not_a_competing_overlapping_object(self):
        collector=self.collector()
        local=[{'class_name':'speaker','bbox_xyxy':[19.5,20.5,50.5,54.5]}]
        self.observe(collector,2,local=local);self.observe(collector,3,local=local)
        samples=collector.store.list_samples()
        self.assertEqual(len(samples),1)
        self.assertEqual(samples[0]['label_state'],'AI_PSEUDO_LABEL')
        self.assertTrue(all(v['class_name']=='speaker' for v in samples[0]['temporal_observations']))

    def test_multiple_overlapping_local_boxes_are_not_assumed_to_be_one_target(self):
        collector=self.collector()
        local=[{'class_name':'speaker','bbox_xyxy':[19.5,20.5,50.5,54.5]},
            {'class_name':'speaker','bbox_xyxy':[20.5,19.5,49.5,55.5]}]
        self.observe(collector,2,local=local);self.observe(collector,3,local=local)
        self.assertEqual(collector.store.list_samples(),[])
        self.assertTrue(any(e.get('reason')=='other_or_unknown_object_intersects_tight_crop' for e in collector.drain_events()))

    def test_identical_boxes_from_multiple_detections_are_not_silently_ignored(self):
        collector=self.collector()
        local=[{'class_name':'speaker','bbox_xyxy':deepcopy(BOX)},
            {'class_name':'bottle','bbox_xyxy':deepcopy(BOX)}]
        self.observe(collector,2,local=local);self.observe(collector,3,local=local)
        self.assertEqual(collector.store.list_samples(),[])
        self.assertTrue(any(e.get('reason')=='other_or_unknown_object_intersects_tight_crop' for e in collector.drain_events()))

    def test_later_same_track_user_correction_excludes_wrong_pseudo_export_without_erasing_history(self):
        collector=self.collector();self.observe(collector,2);_,source,_,_=self.observe(collector,3)
        first=collector.store.list_samples()[0];original=Path(first['manifest_path']).read_bytes()
        collector.record_feedback(self.answer(source));self.observe(collector,4)
        self.assertEqual(len(collector.store.list_samples()),2)
        selected=collector.export_manifests()
        self.assertEqual(len(selected),1)
        self.assertEqual(Path(selected[0]).read_text(encoding='utf-8').count('USER_CLASS_CONFIRMED')>0,True)
        self.assertEqual(Path(first['manifest_path']).read_bytes(),original)
        self.assertEqual(collector.export_exclusions()[0]['manifest_path'],first['manifest_path'])

    def test_export_correction_does_not_cross_generation_or_scene(self):
        collector=self.collector();self.observe(collector,2);self.observe(collector,3)
        self.observe(collector,4,generation=OTHER_GENERATION,scene='new-workspace')
        _,source,_,_=self.observe(collector,5,generation=OTHER_GENERATION,scene='new-workspace')
        collector.record_feedback(self.answer(source,generation=OTHER_GENERATION))
        self.observe(collector,6,generation=OTHER_GENERATION,scene='new-workspace')
        selected=collector.export_manifests()
        self.assertEqual(len(selected),2)
        retained=[s for s in collector.store.list_samples() if s['manifest_path'] in selected]
        self.assertTrue(any(s['candidate_generation']==GENERATION and s['label_state']=='AI_PSEUDO_LABEL' for s in retained))
        self.assertTrue(all(e['generation']==OTHER_GENERATION for e in collector.export_exclusions()))

    def test_no_consent_or_ephemeral_opens_no_worker_and_writes_nothing(self):
        for kwargs in ({'allow_training_images':False},{'allow_training_images':True,'logging_mode':'ephemeral'}):
            collector=LiveLearningCollector(self.root/'disabled',**kwargs);self.collectors.append(collector)
            frame,source,verification,_=fixture(2)
            collector.observe(frame,source,verification);collector.record_feedback(self.answer(source))
            self.assertEqual(collector.pending_status()['worker_jobs'],0)
            self.assertEqual(collector.export_manifests(),[])
        self.assertEqual(list(self.root.iterdir()),[])


if __name__=='__main__':unittest.main()
