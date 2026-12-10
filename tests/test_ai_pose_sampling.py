"""Representative selection/local storage use synthetic pixels, no camera/cloud."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import ai_pose_sampling as SAMPLE


def image(seed=1):
    return np.random.default_rng(seed).integers(40,180,(240,320,3),dtype=np.uint8)


def pair_frame(pixels):
    return {'session_id':'synthetic_session','frame_id':12,'timestamp_utc':'2099-01-01T12:00:00Z',
            'frame_width':320,'frame_height':240,'source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),
            'branches':{'full':{'raw':{'landmarks':[{'x':.25,'y':.5}]}},
                        'heavy':{'raw':{'landmarks':[{'x':.75,'y':.5}]}}}}


class SelectionTests(unittest.TestCase):
    def test_balanced_25_quotas_cover_all_prompts_without_fabricated_semantics(self):
        quotas=SAMPLE.balanced_quotas(25)
        self.assertEqual(sum(quotas.values()),25)
        self.assertEqual(list(quotas.values()),[4,4,4,4,3,3,3])
        selector=SAMPLE.RepresentativeSelector(25)
        result=selector.summary()
        self.assertEqual(result['shortfall'],25)
        self.assertTrue(result['scenario_coverage_is_operator_prompt_not_verified_activity'])
        self.assertFalse(result['selection_uses_model_coordinates_or_acceptance'])

    def test_exact_duplicate_is_rejected_across_different_scenario_labels(self):
        selector=SAMPLE.RepresentativeSelector(25,min_interval=0)
        first=image()
        self.assertTrue(selector.consider(first,timestamp_seconds=0,scenario='typing')['accepted'])
        result=selector.consider(first.copy(),timestamp_seconds=10,scenario='arms_crossed')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'],'exact_duplicate')
        self.assertEqual(selector.selected_count,1)

    def test_global_exposure_change_is_not_a_representative_new_pose(self):
        selector=SAMPLE.RepresentativeSelector(25,min_interval=0)
        first=image()
        selector.consider(first,timestamp_seconds=0,scenario='typing')
        result=selector.consider(first+np.uint8(10),timestamp_seconds=10,scenario='single_hand_phone')
        self.assertFalse(result['accepted'])
        self.assertEqual(result['reason'],'near_duplicate')

    def test_novelty_and_time_quota_apply_without_discarding_a_failed_pose(self):
        selector=SAMPLE.RepresentativeSelector(7,min_interval=2)
        selector.consider(image(1),timestamp_seconds=0,scenario='typing')
        self.assertEqual(selector.consider(image(2),timestamp_seconds=.5,scenario='raised_wrist')['reason'],'minimum_interval')
        self.assertTrue(selector.consider(image(3),timestamp_seconds=3,scenario='raised_wrist')['accepted'])
        self.assertEqual(selector.consider(image(4),timestamp_seconds=6,scenario='typing')['reason'],'scenario_quota_full')
        self.assertEqual(selector.summary()['shortfall'],5)

    def test_invalid_frames_settings_and_prompt_are_rejected(self):
        for kwargs in ({'target_count':0},{'min_interval':-1},{'dhash_distance':65},
                       {'thumbnail_mean_difference':float('nan')}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                SAMPLE.RepresentativeSelector(**kwargs)
        selector=SAMPLE.RepresentativeSelector()
        with self.assertRaises(ValueError): selector.consider(image(),timestamp_seconds=0,scenario='guessed_action')
        with self.assertRaises(ValueError): selector.consider(np.zeros((1,1)),timestamp_seconds=0,scenario='typing')

    def test_failed_persistence_rolls_back_count_fingerprint_and_time(self):
        selector=SAMPLE.RepresentativeSelector(25,min_interval=2)
        selector.consider(image(1),timestamp_seconds=0,scenario='typing')
        failed=selector.consider(image(2),timestamp_seconds=5,scenario='raised_wrist')
        selector.rollback_last(failed)
        self.assertEqual(selector.selected_count,1)
        self.assertEqual(selector.counts['raised_wrist'],0)
        self.assertEqual(selector.summary()['rejection_counts']['persistence_failed'],1)
        # The failed image may be retained later; its timestamp never became a
        # successful sample and must not impose a new minimum interval.
        self.assertTrue(selector.consider(image(2),timestamp_seconds=5.1,scenario='raised_wrist')['accepted'])
        with self.assertRaises(ValueError): selector.rollback_last({'accepted':False})


class LocalStorageTests(unittest.TestCase):
    def build(self,root):
        root=SAMPLE.local_path(root)
        pixels=image()
        before=pixels.copy()
        pair=pair_frame(pixels)
        decision=SAMPLE.RepresentativeSelector(min_interval=0).consider(pixels,timestamp_seconds=0,scenario='typing')
        sample=SAMPLE.write_selected_sample(root,pixels,pair,decision)
        manifest=Path(root)/'manifest.json'
        manifest.write_text(json.dumps({'schema_version':SAMPLE.MANIFEST_SCHEMA,'samples':[sample]}),encoding='utf-8')
        np.testing.assert_array_equal(pixels,before)
        return manifest,sample,pixels,pair

    def test_original_pixels_have_no_overlay_and_predictions_are_separate_local_sidecar(self):
        import cv2
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest,sample,pixels,pair=self.build(root)
            decoded=cv2.imdecode(np.frombuffer((root/sample['image_path']).read_bytes(),np.uint8),cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(decoded,pixels)
            sidecar=json.loads((root/sample['pair_path']).read_text(encoding='utf-8'))
            self.assertEqual(sidecar['pair_frame'],pair)
            loaded=SAMPLE.load_verified_samples(manifest)
            self.assertEqual(loaded[0]['frame_id'],12)
            self.assertEqual(Path(loaded[0]['image_path']),SAMPLE.local_path(root/sample['image_path']))
            self.assertNotIn('pair_frame',loaded[0])
            self.assertNotIn('branches',loaded[0])
            self.assertNotIn('landmarks',loaded[0])
            self.assertEqual(len(list(root.rglob('*.png'))),1)
            self.assertFalse(list(root.rglob('*.mp4')))

    def test_modified_original_is_detected_before_any_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest,sample,_,_=self.build(root)
            (root/sample['image_path']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash'): SAMPLE.load_verified_samples(manifest)

    def test_path_escape_duplicate_identity_and_overlay_role_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest,sample,_,_=self.build(root)
            original=json.loads(manifest.read_text(encoding='utf-8'))
            for changes in ({'image_path':'../outside.png'},{'image_role':'comparison_with_skeleton'}):
                with self.subTest(changes=changes):
                    value=deepcopy(original); value['samples'][0].update(changes)
                    manifest.write_text(json.dumps(value),encoding='utf-8')
                    with self.assertRaises(ValueError): SAMPLE.load_verified_samples(manifest)
            value=deepcopy(original); value['samples'].append(deepcopy(sample))
            manifest.write_text(json.dumps(value),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'Duplicate'): SAMPLE.load_verified_samples(manifest)

    def test_pair_frame_or_dimensions_cannot_silently_change_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            manifest,sample,_,_=self.build(root)
            sidecar_path=root/sample['pair_path']
            value=json.loads(sidecar_path.read_text(encoding='utf-8'))
            value['pair_frame']['frame_id']=13
            sidecar_path.write_text(json.dumps(value),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'hash'): SAMPLE.load_verified_samples(manifest)
            # Even if an externally regenerated manifest updates the file hash,
            # the source frame association must still agree.
            data=json.loads(manifest.read_text(encoding='utf-8'))
            data['samples'][0]['pair_sha256']=hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(data),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'linked'): SAMPLE.load_verified_samples(manifest)

    def test_save_mismatched_raw_pixels_does_not_create_output_files(self):
        with tempfile.TemporaryDirectory() as directory:
            pixels=image()
            decision=SAMPLE.RepresentativeSelector(min_interval=0).consider(pixels,timestamp_seconds=0,scenario='typing')
            with self.assertRaisesRegex(ValueError,'hashes'):
                SAMPLE.write_selected_sample(directory,image(2),pair_frame(pixels),decision)
            self.assertEqual(list(Path(directory).iterdir()),[])

    def test_original_and_sidecar_round_trip_with_paths_longer_than_260_characters(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary_root=SAMPLE.local_path(directory)
            root=temporary_root/('segment_a_'+'a'*90)/('segment_b_'+'b'*90)
            root.mkdir(parents=True)
            try:
                manifest,sample,_,_=self.build(root)
                self.assertGreater(len(str((root/sample['image_path']).resolve())),260)
                loaded=SAMPLE.load_verified_samples(manifest)
                self.assertEqual(len(loaded),1)
                self.assertEqual(Path(loaded[0]['image_path']),root/sample['image_path'])
                if os.name == 'nt': self.assertTrue(str(root).startswith('\\\\?\\'))
            finally:
                # tempfile's unprefixed recursive cleanup cannot traverse long
                # Win32 paths; remove only this verified temporary descendant.
                cleanup=root.parent.resolve()
                cleanup.relative_to(temporary_root)
                shutil.rmtree(cleanup)


class CaptureIntegrationTests(unittest.TestCase):
    def run_fake_capture(self,directory,*,fail_write=False,fail_close=False,fail_heavy=False):
        pixels=image()
        opened_observers=[]
        class FakeObserver:
            def __init__(self,*args,**kwargs):
                if fail_heavy and opened_observers: raise RuntimeError('synthetic model load failure')
                self.closed=False
                opened_observers.append(self)
            def observe(self,*args,**kwargs): return {'status':'NO_POSE'}
            def close(self): self.closed=True
        class FakeProcessor:
            def __init__(self,observers,**kwargs): self.observers=observers
            def reset(self,*args): pass
            def process(self,frame,**kwargs):
                return {'source_frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest(),
                        'shared_crop':{},'crop_ms':1,'comparison_eligible':False,
                        'branches':{key:{'raw':{'status':'NO_POSE','landmarks':[]},
                                         'filtered':{'status':'NO_POSE','landmarks':[]},
                                         'processing_ms':1.,'inference_ms':1.} for key in ('full','heavy')}}
            def close(self):
                for value in self.observers.values(): value.close()
                if fail_close: raise RuntimeError('synthetic model close failure')
        class FakeReader:
            def __init__(self,*args,**kwargs):
                self.packets=iter([{'frame':pixels.copy(),'source_frame_id':index,'timestamp_utc':f'2099-01-01T00:00:0{index}Z',
                    'received_monotonic':time.monotonic()-1+index*.01,'camera_failures_total':0} for index in (1,2)])
            def start(self): return self
            def read(self,**kwargs):
                try: return next(self.packets)
                except StopIteration: raise KeyboardInterrupt
            def close(self,**kwargs):
                if fail_close: raise RuntimeError('synthetic reader close failure')
        config=SAMPLE.default_args(output_dir=Path(directory),target_count=25,no_preview=True,min_interval=0)
        self.opened_observers=opened_observers
        with contextlib.ExitStack() as stack:
            for name,value in (('PoseObserver',FakeObserver),('PairedPoseProcessor',FakeProcessor),
                               ('LatestFrameReader',FakeReader)):
                stack.enter_context(patch.object(SAMPLE,name,value))
            stack.enter_context(patch.object(SAMPLE,'warmup_models'))
            stack.enter_context(patch.object(SAMPLE,'infer_frame',return_value={}))
            stack.enter_context(patch('ultralytics.YOLO',return_value=object()))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if fail_write:
                stack.enter_context(patch.object(SAMPLE,'write_selected_sample',side_effect=OSError('synthetic write failure')))
            return SAMPLE.capture_run(config)

    def test_explicit_capture_keeps_missing_pose_and_reports_shortfall_without_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path=self.run_fake_capture(directory)
            data=json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(data['selected_count'],1)
            self.assertEqual(data['shortfall'],24)
            self.assertEqual(data['capture_status'],'stopped')
            self.assertEqual(data['cloud_requests_made_by_capture'],0)
            self.assertEqual((manifest_path.parent/'.gitignore').read_text(encoding='utf-8'),'*\n')
            self.assertEqual(data['selection_summary']['selected_count'],len(data['samples']))
            loaded=SAMPLE.load_verified_samples(manifest_path)
            sidecar=json.loads(Path(loaded[0]['pair_path']).read_text(encoding='utf-8'))
            self.assertEqual(sidecar['pair_frame']['branches']['full']['raw']['status'],'NO_POSE')

    def test_write_failure_does_not_overstate_saved_samples_or_suppress_error(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(OSError,'synthetic write failure'):
                self.run_fake_capture(directory,fail_write=True)
            manifest_path=next(Path(directory).glob('*/manifest.json'))
            data=json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(data['capture_status'],'error')
            self.assertEqual(data['selected_count'],0)
            self.assertEqual(data['shortfall'],25)
            self.assertEqual(data['samples'],[])
            self.assertEqual(data['rejection_counts']['persistence_failed'],1)

    def test_resource_close_failure_still_preserves_final_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path=self.run_fake_capture(directory,fail_close=True)
            data=json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(data['selected_count'],1)
            self.assertEqual(data['cleanup_errors'],['camera_close:RuntimeError','model_close:RuntimeError'])
            self.assertEqual(len(SAMPLE.load_verified_samples(manifest_path)),1)

    def test_second_model_load_failure_closes_first_and_records_failed_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'synthetic model load failure'):
                self.run_fake_capture(directory,fail_heavy=True)
            self.assertEqual(len(self.opened_observers),1)
            self.assertTrue(self.opened_observers[0].closed)
            manifest_path=next(Path(directory).glob('*/manifest.json'))
            data=json.loads(manifest_path.read_text(encoding='utf-8'))
            self.assertEqual(data['capture_status'],'error')
            self.assertEqual(data['selected_count'],0)


if __name__=='__main__': unittest.main()
