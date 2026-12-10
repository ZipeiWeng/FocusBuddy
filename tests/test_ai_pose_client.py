"""Cloud annotation boundary tests use synthetic pixels and fake HTTP only."""
from copy import deepcopy
import base64
import contextlib
import hashlib
import io
import json
import socket
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError

import cv2
import numpy as np

from data_collection.Camera import ai_pose_client as CLIENT
from data_collection.Camera import ai_pose_annotation as APP


def reference():
    return {'image_width':320,'image_height':240,'anatomical_sides_unambiguous':True,
            'frame_notes':'synthetic reference only','joints':[
                {'landmark_id':identifier,'landmark_name':name,'visibility':'visible',
                 'x_px':80.0+index*8,'y_px':100.0+index*8,'confidence':.95,
                 'reason':'synthetic visible test joint'}
                for index,(identifier,name) in enumerate(CLIENT.JOINTS.items())]}


def api_response(result=None):
    return {'id':'synthetic_response_id','model':'synthetic_vision','status':'completed',
            'usage':{'input_tokens':1,'output_tokens':1},'output':[{
                'type':'message','content':[{'type':'output_text','text':json.dumps(result or reference())}]}]}


class AIClientTests(unittest.TestCase):
    def fixture(self,directory):
        pixels=np.full((240,320,3),44,np.uint8)
        ok,data=cv2.imencode('.png',pixels)
        self.assertTrue(ok)
        path=Path(directory)/'synthetic_original.png'
        path.write_bytes(data.tobytes())
        return {'image_path':path,'image_sha256':hashlib.sha256(data.tobytes()).hexdigest(),
                'width':320,'height':240}, data.tobytes()

    def test_no_opt_in_does_not_read_image_key_or_call_transport(self):
        transport,key=Mock(),Mock()
        client=CLIENT.CloudPoseAnnotator(transport=transport,key_provider=key)
        with patch.object(CLIENT,'_png_bytes') as read_image, self.assertRaises(PermissionError):
            client.annotate_image(image_path='not-read.png',image_sha256='0'*64,width=320,height=240)
        read_image.assert_not_called()
        key.assert_not_called()
        transport.assert_not_called()

    def test_payload_is_only_original_dimensions_fixed_instructions_and_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            image,png=self.fixture(directory)
            sent=[]
            client=CLIENT.CloudPoseAnnotator(model='synthetic_vision',allow_cloud_upload=True,
                transport=lambda payload,key,timeout:sent.append(deepcopy(payload)) or api_response(),
                key_provider=lambda:'synthetic_secret_not_a_real_key')
            result=client.annotate_image(**image)
            self.assertEqual(len(sent),1)
            payload=sent[0]
            self.assertFalse(payload['store'])
            self.assertEqual(payload['instructions'],CLIENT.INSTRUCTIONS)
            content=payload['input'][0]['content']
            self.assertEqual([item['type'] for item in content],['input_text','input_image'])
            self.assertIn('width=320',content[0]['text'])
            self.assertIn('height=240',content[0]['text'])
            self.assertEqual(base64.b64decode(content[1]['image_url'].split(',',1)[1]),png)
            self.assertNotIn(str(image['image_path']),json.dumps(payload))
            self.assertNotIn(image['image_sha256'],json.dumps(payload))
            self.assertNotIn('sample_id',payload)
            self.assertNotIn('scenario_prompt',payload)
            self.assertNotIn('pair_frame',payload)
            self.assertEqual(result['reference_source'],'ai_unverified')
            self.assertTrue(result['not_human_ground_truth'])
            self.assertEqual(result['prompt_sha256'],CLIENT.PROMPT_SHA256)
            self.assertEqual(result['response_id'],'synthetic_response_id')

    def test_original_hash_dimensions_and_edited_names_are_checked_before_cloud(self):
        with tempfile.TemporaryDirectory() as directory:
            image,_=self.fixture(directory)
            transport=Mock(return_value=api_response())
            key=Mock(return_value='synthetic')
            client=CLIENT.CloudPoseAnnotator(allow_cloud_upload=True,transport=transport,key_provider=key)
            bad=deepcopy(image);bad['image_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'SHA-256'):client.annotate_image(**bad)
            bad=deepcopy(image);bad['width']=321
            with self.assertRaisesRegex(ValueError,'dimensions'):client.annotate_image(**bad)
            edited=Path(directory)/'synthetic_comparison.png'
            edited.write_bytes(image['image_path'].read_bytes())
            bad=deepcopy(image);bad['image_path']=edited
            with self.assertRaisesRegex(ValueError,'original unannotated'):client.annotate_image(**bad)
            key.assert_not_called()
            transport.assert_not_called()

    def test_occluded_or_uncertain_joint_never_retains_supplied_coordinates(self):
        value=reference()
        value['joints'][0]['visibility']='occluded'
        value['joints'][1]['visibility']='uncertain'
        normalized=CLIENT.validate_reference(value,320,240)
        for point in normalized['joints'][:2]:
            self.assertIsNone(point['x_px'])
            self.assertIsNone(point['y_px'])
        self.assertTrue(normalized['validation_warnings'])

    def test_anatomical_ambiguity_makes_all_sides_uncertain_without_swapping(self):
        value=reference();value['anatomical_sides_unambiguous']=False
        normalized=CLIENT.validate_reference(value,320,240)
        self.assertEqual([p['landmark_id'] for p in normalized['joints']],list(CLIENT.JOINTS))
        self.assertTrue(all(p['visibility']=='uncertain' and p['x_px'] is None and p['y_px'] is None
                            for p in normalized['joints']))

    def test_low_or_unavailable_confidence_has_no_localizable_reference_coordinate(self):
        value=reference()
        value['joints'][0]['confidence']=.2
        value['joints'][1]['confidence']=None
        normalized=CLIENT.validate_reference(value,320,240)
        for point in normalized['joints'][:2]:
            self.assertEqual(point['visibility'],'uncertain')
            self.assertIsNone(point['x_px'])
            self.assertIsNone(point['y_px'])

    def test_outside_coordinates_are_uncertain_and_identity_name_mismatch_rejected(self):
        value=reference();value['joints'][0]['x_px']=321
        normalized=CLIENT.validate_reference(value,320,240)
        self.assertIsNone(normalized['joints'][0]['x_px'])
        self.assertEqual(normalized['joints'][0]['visibility'],'uncertain')
        value=reference();value['joints'][0]['landmark_name']='right_shoulder'
        with self.assertRaises(CLIENT.AnnotationServiceError):CLIENT.validate_reference(value,320,240)
        value=reference();value['joints'][1]=deepcopy(value['joints'][0])
        with self.assertRaises(CLIENT.AnnotationServiceError):CLIENT.validate_reference(value,320,240)

    def test_http429_produces_safe_error_without_key_or_embedded_image(self):
        secret='sk-synthetic-test-only'
        body=json.dumps({'error':{'code':'rate_limit_exceeded','message':
            'Failure '+secret+' data:image/png;base64,SECRET_TEST_PIXELS'}}).encode()
        error=HTTPError(CLIENT.API_URL,429,'rate limit',{},io.BytesIO(body))
        opener=Mock();opener.open.side_effect=error
        with patch.object(CLIENT,'build_opener',return_value=opener),self.assertRaises(CLIENT.AnnotationServiceError) as raised:
            CLIENT.post_response({'input':'synthetic'},secret)
        self.assertEqual(raised.exception.http_status,429)
        self.assertNotIn(secret,str(raised.exception))
        self.assertNotIn('SECRET_TEST_PIXELS',str(raised.exception))
        self.assertEqual(raised.exception.code,'rate_limit_exceeded')

    def test_untrusted_http_error_code_is_also_redacted(self):
        secret='sk-synthetic-code-only'
        body=json.dumps({'error':{'code':secret,'message':'test failure'}}).encode()
        opener=Mock();opener.open.side_effect=HTTPError(CLIENT.API_URL,400,'bad request',{},io.BytesIO(body))
        with patch.object(CLIENT,'build_opener',return_value=opener),self.assertRaises(CLIENT.AnnotationServiceError) as raised:
            CLIENT.post_response({},secret)
        self.assertNotIn(secret,str(raised.exception))
        self.assertNotIn(secret,raised.exception.code)

    def test_typed_transport_timeouts_preserve_timeout_code_without_retry_or_details(self):
        secret='sk-synthetic-private-timeout'
        for error in (TimeoutError(secret), socket.timeout(secret), URLError(TimeoutError(secret))):
            with self.subTest(error_type=type(error).__name__):
                opener=Mock();opener.open.side_effect=error
                with patch.object(CLIENT,'build_opener',return_value=opener), self.assertRaises(CLIENT.AnnotationServiceError) as raised:
                    CLIENT.post_response({'input':'synthetic'},secret,timeout=120)
                self.assertEqual(raised.exception.code,'request_timeout')
                self.assertIn('completion status is unknown',str(raised.exception))
                self.assertIsNone(raised.exception.http_status)
                self.assertNotIn(secret,str(raised.exception))
                opener.open.assert_called_once()
                self.assertEqual(opener.open.call_args.kwargs['timeout'],120)

    def test_response_read_timeout_is_not_misclassified_as_general_network_failure(self):
        response=Mock();response.read.side_effect=TimeoutError('private response detail')
        context=MagicMock();context.__enter__.return_value=response
        opener=Mock();opener.open.return_value=context
        with patch.object(CLIENT,'build_opener',return_value=opener), self.assertRaises(CLIENT.AnnotationServiceError) as raised:
            CLIENT.post_response({},'synthetic-key',timeout=120)
        self.assertEqual(raised.exception.code,'request_timeout')
        self.assertNotIn('private response detail',str(raised.exception))
        opener.open.assert_called_once()

    def test_other_network_errors_are_not_guessed_to_be_timeouts_from_text(self):
        for error in (URLError('timed out'),ConnectionResetError('private detail'),URLError(socket.gaierror('private DNS detail'))):
            with self.subTest(error_type=type(error).__name__):
                opener=Mock();opener.open.side_effect=error
                with patch.object(CLIENT,'build_opener',return_value=opener), self.assertRaises(CLIENT.AnnotationServiceError) as raised:
                    CLIENT.post_response({},'synthetic-key')
                self.assertEqual(raised.exception.code,'network_error')
                self.assertNotIn('private',str(raised.exception))
                opener.open.assert_called_once()

    def test_refusal_and_incomplete_output_are_not_successful_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            image,_=self.fixture(directory)
            responses=[{'status':'completed','output':[{'content':[{'type':'refusal','refusal':'synthetic'}]}]},
                       {'status':'incomplete','output':[]}]
            for response in responses:
                with self.subTest(response=response):
                    client=CLIENT.CloudPoseAnnotator(allow_cloud_upload=True,
                        transport=lambda *_:response,key_provider=lambda:'synthetic')
                    with self.assertRaises(CLIENT.AnnotationServiceError):client.annotate_image(**image)

    def test_nan_in_generated_json_is_rejected_instead_of_retained_in_raw_records(self):
        with tempfile.TemporaryDirectory() as directory:
            image,_=self.fixture(directory)
            value=reference();value['joints'][0]['x_px']=float('nan')
            client=CLIENT.CloudPoseAnnotator(allow_cloud_upload=True,
                transport=lambda *_:api_response(value),key_provider=lambda:'synthetic')
            with self.assertRaises(CLIENT.AnnotationServiceError):client.annotate_image(**image)

    def test_redirects_are_refused_instead_of_forwarding_credentials_or_images(self):
        with self.assertRaises(CLIENT.AnnotationServiceError):
            CLIENT._NoRedirect().redirect_request(None,None,None,None,None,None)


class AnnotationBatchTests(unittest.TestCase):
    def samples(self):
        return [{'sample_id':f'synthetic_{i}','session_id':'test_session','frame_id':i,
                 'image_sha256':str(i)*64,'image_path':f'original_{i}.png','width':320,'height':240,
                 'pair_frame':{'SECRET_MODEL_COORDINATE':999},'scenario_prompt':'SECRET_SCENARIO'} for i in (1,2,3)]

    def test_cli_no_opt_in_does_not_load_samples_or_call_provider(self):
        args=APP.get_args(['annotate','not_read.json'])
        with patch.object(APP,'load_samples') as samples,self.assertRaises(PermissionError):
            APP.annotate_manifest(args)
        samples.assert_not_called()

    def test_dry_run_is_text_plan_only_without_key_or_transport(self):
        args=APP.get_args(['annotate','synthetic.json','--allow-cloud-upload','--dry-run'])
        with patch.object(APP,'load_samples',return_value=self.samples()),patch.object(APP,'load_api_key') as key, \
                patch.object(APP,'post_response') as api,contextlib.redirect_stdout(io.StringIO()):
            result=APP.annotate_manifest(args)
        self.assertEqual(result['image_annotation_attempts'],0)
        self.assertEqual(result['plan']['images_to_send'],3)
        key.assert_not_called();api.assert_not_called()

    def test_cached_success_requires_same_image_model_and_prompt(self):
        samples=self.samples()
        records=[{'sample_id':s['sample_id'],'image_sha256':s['image_sha256'],'requested_model':'synthetic',
                  'prompt_sha256':CLIENT.PROMPT_SHA256,'status':'ok'} for s in samples]
        self.assertEqual(len(APP.latest_annotations(records,samples,'synthetic')),3)
        records[0]['image_sha256']='different'
        records[1]['prompt_sha256']='different'
        records[2]['requested_model']='different'
        self.assertEqual(APP.latest_annotations(records,samples,'synthetic'),[])

    def test_batch_only_passes_original_image_boundary_arguments_and_caches_successes(self):
        class Client:
            def __init__(self):self.calls=[]
            def annotate_image(self,**kwargs):
                self.calls.append(deepcopy(kwargs))
                return {'status':'ok','joints':[],'model':'synthetic','requested_model':'synthetic',
                    'prompt_version':CLIENT.PROMPT_VERSION,'prompt_sha256':CLIENT.PROMPT_SHA256,
                    'image_sha256':kwargs['image_sha256']}
        with tempfile.TemporaryDirectory() as directory:
            args=APP.get_args(['annotate',str(Path(directory)/'manifest.json'),'--model','synthetic',
                              '--allow-cloud-upload','--concurrency','1'])
            client=Client()
            with patch.object(APP,'load_samples',return_value=self.samples()),contextlib.redirect_stdout(io.StringIO()):
                first=APP.annotate_manifest(args,client=client)
                original=first['annotation_path'].read_bytes()
                second=APP.annotate_manifest(args,client=client)
            self.assertEqual(first['image_annotation_attempts'],3)
            self.assertEqual(second['image_annotation_attempts'],0)
            self.assertEqual(first['annotation_path'].read_bytes(),original)
            self.assertEqual(len(client.calls),3)
            for call in client.calls:
                self.assertEqual(set(call),{'image_path','image_sha256','width','height'})
                self.assertNotIn('SECRET_MODEL_COORDINATE',json.dumps(call))
                self.assertNotIn('SECRET_SCENARIO',json.dumps(call))

    def test_fatal_rate_limit_stops_later_submissions_and_retains_resumable_error(self):
        class RateLimited:
            def __init__(self):self.calls=0
            def annotate_image(self,**kwargs):
                self.calls+=1
                raise CLIENT.AnnotationServiceError('rate_limit_exceeded','synthetic limit',http_status=429)
        with tempfile.TemporaryDirectory() as directory:
            args=APP.get_args(['annotate',str(Path(directory)/'manifest.json'),'--model','synthetic',
                              '--allow-cloud-upload','--concurrency','1'])
            client=RateLimited()
            with patch.object(APP,'load_samples',return_value=self.samples()),contextlib.redirect_stdout(io.StringIO()):
                result=APP.annotate_manifest(args,client=client)
            self.assertEqual(client.calls,1)
            self.assertEqual(result['image_annotation_attempts'],1)
            self.assertTrue(result['stopped_on_service_error'])
            records=APP.read_annotation_records(result['annotation_path'])
            self.assertEqual(len(records),1)
            self.assertEqual(records[0]['status'],'error')
            self.assertEqual(records[0]['http_status'],429)
            self.assertEqual(records[0]['reference_source'],'ai_unverified')

    def test_explicit_upload_count_cap_prevents_provider_calls(self):
        args=APP.get_args(['annotate','synthetic.json','--allow-cloud-upload','--max-images','2'])
        client=Mock()
        with patch.object(APP,'load_samples',return_value=self.samples()),self.assertRaises(ValueError):
            APP.annotate_manifest(args,client=client)
        client.annotate_image.assert_not_called()

    def test_text_only_preflight_auth_failure_sends_no_image_and_creates_no_label_file(self):
        with tempfile.TemporaryDirectory() as directory:
            args=APP.get_args(['annotate',str(Path(directory)/'manifest.json'),'--allow-cloud-upload'])
            def fail_preflight():
                raise CLIENT.AnnotationServiceError('invalid_api_key','synthetic auth failure',http_status=401)
            with patch.object(APP,'load_samples',return_value=self.samples()), \
                    patch.object(APP,'load_api_key',return_value='synthetic'), \
                    patch.object(APP,'CloudPoseAnnotator') as client, \
                    contextlib.redirect_stdout(io.StringIO()),self.assertRaises(CLIENT.AnnotationServiceError):
                APP.annotate_manifest(args,preflight=fail_preflight)
            client.assert_not_called()
            self.assertFalse(list(Path(directory).glob('*.jsonl')))

    def test_unexpected_client_failure_is_generic_and_never_persists_exception_secrets(self):
        class Broken:
            def annotate_image(self,**kwargs):
                raise RuntimeError('synthetic-secret-must-not-be-written '+json.dumps(kwargs))
        with tempfile.TemporaryDirectory() as directory:
            args=APP.get_args(['annotate',str(Path(directory)/'manifest.json'),'--allow-cloud-upload','--concurrency','1'])
            with patch.object(APP,'load_samples',return_value=self.samples()[:1]),contextlib.redirect_stdout(io.StringIO()):
                result=APP.annotate_manifest(args,client=Broken())
            text=result['annotation_path'].read_text(encoding='utf-8')
            self.assertNotIn('synthetic-secret-must-not-be-written',text)
            self.assertEqual(json.loads(text)['error_code'],'annotation_failed')

    def test_malformed_cached_json_is_retained_and_stops_before_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ai_annotations_v1.jsonl'
            original=b'not valid json\n'
            path.write_bytes(original)
            args=APP.get_args(['annotate',str(Path(directory)/'manifest.json'),'--allow-cloud-upload'])
            client=Mock()
            with patch.object(APP,'load_samples',return_value=self.samples()),self.assertRaises(ValueError):
                APP.annotate_manifest(args,client=client)
            self.assertEqual(path.read_bytes(),original)
            client.annotate_image.assert_not_called()


if __name__=='__main__':unittest.main()
