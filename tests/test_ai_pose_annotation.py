"""Offline orchestration and end-to-end tests: synthetic pixels and AI stubs."""
import contextlib
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_collection.Camera import ai_pose_annotation as APP
from data_collection.Camera import ai_pose_sampling as SAMPLE
from data_collection.Camera.ai_pose_client import JOINTS, PROMPT_SHA256, AnnotationServiceError
from data_collection.Camera.ai_pose_paths import local_path


def fixture(root, count=2):
    samples=[]
    for index in range(count):
        pixels=np.random.default_rng(index).integers(0,255,(240,320,3),dtype=np.uint8)
        observations={}
        for model,offset in (('full',0),('heavy',5)):
            points=[{'pose_index':0,'landmark_id':identifier,'landmark_name':name,
                     'x':(100+offset)/320,'y':90/240,'z':0.,'visibility':.99,'presence':.99,
                     'reliable':True,'reliability_status':'RELIABLE','reliability_reasons':[],
                     'analysis_x':(100+offset)/320,'analysis_y':90/240}
                    for identifier,name in JOINTS.items()]
            observation={'status':'OK','landmarks':points,'model_name':model+'.task'}
            observations[model]={'raw':deepcopy(observation),'filtered':deepcopy(observation)}
        pair={'session_id':'synthetic_session','frame_id':index,'timestamp_utc':f'2099-01-01T00:00:0{index}Z',
              'frame_width':320,'frame_height':240,'source_frame_sha256':hashlib.sha256(pixels.tobytes()).hexdigest(),
              'comparison_eligible':True,'branches':observations}
        decision=SAMPLE.RepresentativeSelector(min_interval=0).consider(pixels,timestamp_seconds=0,scenario='typing')
        samples.append(SAMPLE.write_selected_sample(root,pixels,pair,decision))
    path=root/'manifest.json'
    path.write_text(json.dumps({'schema_version':SAMPLE.MANIFEST_SCHEMA,'samples':samples}),encoding='utf-8')
    return path


class FakeAI:
    def __init__(self, error=None):
        self.calls=[]
        self.error=error

    def annotate_image(self, **kwargs):
        self.calls.append(kwargs)
        if self.error: raise self.error
        return {'status':'ok','image_sha256':kwargs['image_sha256'],'model':'synthetic_vision',
                'requested_model':'gpt-5.4','prompt_sha256':PROMPT_SHA256,
                'prompt_version':'synthetic_reference','response_id':'synthetic_response',
                'joints':[{'landmark_id':identifier,'landmark_name':name,'visibility':'visible',
                           'x_px':100.,'y_px':90.,'confidence':.99,'reason':'synthetic independent fixture'}
                          for identifier,name in JOINTS.items()]}


class AnnotationWorkflowTests(unittest.TestCase):
    def test_opt_in_checked_before_loading_files_or_calling_services(self):
        args=APP.get_args(['annotate','nonexistent.json'])
        with patch.object(APP,'load_samples') as loader, self.assertRaises(PermissionError):
            APP.annotate_manifest(args,client=FakeAI())
        loader.assert_not_called()

    def test_dry_run_verifies_local_sources_without_key_network_or_new_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=fixture(root)
            before={p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload','--dry-run'])
            with contextlib.redirect_stdout(io.StringIO()),patch.object(APP,'load_api_key') as key:
                result=APP.annotate_manifest(args)
            key.assert_not_called()
            self.assertEqual(result['image_annotation_attempts'],0)
            self.assertEqual(before,{p.relative_to(root):p.read_bytes() for p in root.rglob('*') if p.is_file()})

    def test_image_cap_rejects_before_any_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest=fixture(Path(directory)); client=FakeAI()
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload','--max-images','1'])
            with self.assertRaises(ValueError): APP.annotate_manifest(args,client=client)
            self.assertEqual(client.calls,[])

    def test_billing_failure_preflight_never_sends_an_image_or_creates_annotation_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=fixture(root)
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload'])
            def exhausted(): raise AnnotationServiceError('credit_balance_exhausted',http_status=429)
            with patch.object(APP,'load_api_key',return_value='synthetic-secret'), \
                 patch.object(APP,'CloudPoseAnnotator') as client,contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(AnnotationServiceError):
                APP.annotate_manifest(args,preflight=exhausted)
            client.assert_not_called()
            self.assertFalse((root/'ai_annotations_v1.jsonl').exists())

    def test_end_to_end_source_whitelist_cache_independent_metrics_and_pngs(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=fixture(root)
            old=root/'pose_ground_truth_v1.csv'; old.write_bytes(b'historical human labels unchanged')
            before={p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload'])
            client=FakeAI()
            with contextlib.redirect_stdout(io.StringIO()):
                result=APP.annotate_manifest(args,client=client)
                cached=APP.annotate_manifest(args,client=client)
                paths=APP.evaluate_manifest(APP.get_args(['evaluate',str(manifest),'--visualize']))
            self.assertEqual(result['image_annotation_attempts'],2)
            self.assertEqual(cached['image_annotation_attempts'],0)
            self.assertEqual(len(client.calls),2)
            for call in client.calls:
                self.assertEqual(set(call),{'image_path','image_sha256','width','height'})
            saved=APP.read_annotation_records(result['annotation_path'])
            self.assertEqual(len(saved),2)
            report=json.loads(paths['summary_json'].read_text(encoding='utf-8'))
            self.assertEqual(report['sample_count'],2)
            self.assertEqual(report['usable_ai_reference_joint_count'],12)
            self.assertTrue(report['not_human_ground_truth'])
            overall={row['model_key']:row for row in report['metrics'] if row['policy']=='raw' and row['landmark_id']==-1}
            self.assertEqual(overall['full']['mean_pixel_error'],0.)
            self.assertAlmostEqual(overall['heavy']['mean_pixel_error'],5.)
            self.assertEqual(len(list((root/'evaluation'/'visualizations').glob('*.png'))),2)
            self.assertFalse(list(root.rglob('*.mp4')))
            for path,data in before.items(): self.assertEqual(path.read_bytes(),data)

    def test_rate_limit_stops_new_submissions_and_saves_failure_for_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=fixture(root,3)
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload','--concurrency','1'])
            client=FakeAI(AnnotationServiceError('rate_limit_exceeded',http_status=429))
            with contextlib.redirect_stdout(io.StringIO()): result=APP.annotate_manifest(args,client=client)
            self.assertEqual(len(client.calls),1)
            self.assertTrue(result['stopped_on_service_error'])
            self.assertEqual(result['records'][0]['status'],'error')
            self.assertFalse((root/'pose_ground_truth_v1.csv').exists())

    def test_unexpected_transport_exception_is_redacted_and_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); manifest=fixture(root,1)
            args=APP.get_args(['annotate',str(manifest),'--allow-cloud-upload'])
            output=io.StringIO()
            with contextlib.redirect_stdout(output):
                result=APP.annotate_manifest(args,client=FakeAI(ValueError('private data sk-secret')))
            self.assertEqual(result['records'][0]['error_code'],'annotation_failed')
            self.assertNotIn('sk-secret',output.getvalue())
            self.assertNotIn('sk-secret',result['annotation_path'].read_text(encoding='utf-8'))

    def test_cache_requires_same_image_prompt_and_model(self):
        sample={'sample_id':'one','image_sha256':'sha'}
        record={'sample_id':'one','image_sha256':'sha','prompt_sha256':PROMPT_SHA256,'requested_model':'gpt-5.4'}
        self.assertEqual(APP.latest_annotations([record],[sample],'gpt-5.4'),[record])
        for changes in ({'image_sha256':'other'},{'prompt_sha256':'old'},{'requested_model':'different'}):
            value={**record,**changes}
            self.assertEqual(APP.latest_annotations([value],[sample],'gpt-5.4'),[])

    def test_corrupt_cache_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ai_annotations_v1.jsonl'; path.write_bytes(b'{interrupted')
            with self.assertRaises(ValueError): APP.read_annotation_records(path)
            self.assertEqual(path.read_bytes(),b'{interrupted')

    def test_full_local_workflow_supports_long_windows_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            base=local_path(directory)
            logical=Path(directory)/'private_workflow_test'
            while len(str(logical))<300:
                logical/='nested_synthetic_experiment_0123456789'
            root=local_path(logical)
            try:
                root.mkdir(parents=True)
                fixture(root,1)
                manifest=logical/'manifest.json'
                with contextlib.redirect_stdout(io.StringIO()):
                    result=APP.annotate_manifest(APP.get_args(['annotate',str(manifest),'--allow-cloud-upload']),client=FakeAI())
                    paths=APP.evaluate_manifest(APP.get_args(['evaluate',str(manifest),'--visualize']))
                self.assertEqual(len(APP.read_annotation_records(result['annotation_path'])),1)
                self.assertTrue(paths['report'].is_file())
                self.assertEqual(len(list((root/'evaluation'/'visualizations').glob('*.png'))),1)
            finally:
                target=(base/'private_workflow_test').resolve()
                target.relative_to(base)
                self.assertNotEqual(target,base)
                if target.exists(): shutil.rmtree(target)


if __name__=='__main__': unittest.main()
