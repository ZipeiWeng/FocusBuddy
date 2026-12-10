"""Synthetic saved-PNG/accounting tests; no API, camera, audio, models or training."""
import hashlib
from contextlib import redirect_stdout,redirect_stderr
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera import camera_vision_latency as latency
from data_collection.Camera.verification_profiles import get_profile
from tests.test_camera_reviewed_training_export import write_review


def digest(data):return hashlib.sha256(data).hexdigest()


def fixture(root, costs=None, *, nested=True):
    experiment=root/'experiment';experiment.mkdir()
    (experiment/'experiment_finished.json').write_text('{"state":"FINISHED"}',encoding='utf-8')
    media=experiment/'round_01'/'media'/'comparison'
    if nested:media=media/'synthetic_media'
    media.mkdir(parents=True);snapshots=[]
    for index in range(4):
        pixels=np.full((24,32,3),20+index*40,np.uint8)
        ok,encoded=cv2.imencode('.png',pixels);assert ok
        raw=encoded.tobytes();name=f'original_{index}.png';(media/name).write_bytes(raw)
        overlay=np.full_like(pixels,255);ok,data=cv2.imencode('.png',overlay);assert ok
        (media/f'comparison_{index}.png').write_bytes(data.tobytes())
        snapshots.append({'status':'OK','session_id':'synthetic-session','frame_id':index,
            'sample_id':f'synthetic-sample-{index}','timestamp_utc':f'2026-12-09T00:00:0{index}+00:00',
            'original':{'path':name,'png_sha256':digest(raw),'pixels_sha256':digest(pixels.tobytes())},
            'comparison':{'path':f'comparison_{index}.png','png_sha256':digest(data.tobytes()),'pixels_sha256':digest(overlay.tobytes())}})
    manifest=media/'manifest.json';manifest.write_text(json.dumps({'closed':True,'snapshots':snapshots}),encoding='utf-8')
    ledger=experiment/'shared_verification'/'budget_openai.sqlite3';ledger.parent.mkdir()
    db=sqlite3.connect(ledger)
    db.execute('CREATE TABLE requests (request_id TEXT PRIMARY KEY,stamp REAL NOT NULL,cost REAL NOT NULL,actual_known INTEGER NOT NULL DEFAULT 0,status TEXT NOT NULL)')
    if costs is None:costs=[(.412744,1)]+[(.5,0)]*5+[(0.,1)]*9
    for index,(cost,known) in enumerate(costs):db.execute('INSERT INTO requests VALUES (?,?,?,?,?)',(f'old-{index}',0.,cost,known,'existing'))
    db.commit();db.close()
    return experiment,ledger,manifest


class FakeProvider:
    """Test transport only: never sends a request, and has no image understanding."""
    required_reservation_usd=.1
    def __init__(self,result=None):self.calls=[];self.result=result
    def verify(self,request):
        self.calls.append(request)
        return self.result or {'status':'confirmed_candidate','schema_validated':True,'observed_objects':[],
            'estimated_cost_usd':.02,'usage':{'input_tokens':10,'output_tokens':5},'network_request_attempted':False}


class LatencyComparisonTests(unittest.TestCase):
    def test_originals_only_same_source_for_every_profile_and_deterministic_spread(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,_=fixture(root)
            selected=latency.select_sources(experiment)
            self.assertEqual(len(selected),3)
            self.assertEqual([v['source_identity'] for v in selected],[v['source_identity'] for v in latency.select_sources(experiment)])
            self.assertTrue(all('original_' in row['image_path'] for row in selected))
            self.assertTrue(all(not np.all(row['image']==255) for row in selected))
            provider=FakeProvider()
            result=latency.compare_profiles(experiment,root/'out',profiles=('live','live-terra'),mode='mock',provider_factory=lambda *_:provider)
            self.assertEqual(len(provider.calls),6)
            for index in range(0,6,2):
                self.assertEqual(provider.calls[index]['source_frame_sha256'],provider.calls[index+1]['source_frame_sha256'])
                np.testing.assert_array_equal(provider.calls[index]['image'],provider.calls[index+1]['image'])
                self.assertNotIn('human_classes',provider.calls[index]);self.assertNotIn('local_detections',provider.calls[index])
            self.assertEqual(result['real_network_attempts'],0);self.assertIsNone(result['accuracy'])

    def test_prepare_never_initializes_provider_or_changes_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root)
            before={p:p.read_bytes() for p in experiment.rglob('*') if p.is_file()}
            with patch.object(latency,'_provider',side_effect=AssertionError('provider not allowed')):
                result=latency.compare_profiles(experiment,root/'out',profiles=('live','live-terra'))
            self.assertEqual(result['status'],'PREPARED');self.assertEqual(result['real_network_attempts'],0)
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            self.assertTrue(all(not row['provider_called'] for row in result['records']))
            self.assertEqual(result['original_budget_before']['unknown_usage_reserved_usd'],2.5)
            self.assertAlmostEqual(result['original_budget_after']['remaining_usd'],.087256)
            self.assertEqual(latency.ledger_snapshot(ledger)['total_calls'],15)

    def test_mock_does_not_release_unknown_reservations_or_claim_accuracy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root);before=ledger.read_bytes()
            result=latency.compare_profiles(experiment,root/'out',profiles=('live','live-terra'),mode='mock')
            self.assertTrue(all(row['status']=='MOCK' and row['is_mock'] for row in result['records']))
            self.assertTrue(all(row['class_presence_metrics'] is None for row in result['records']))
            self.assertTrue(all(row['preflight']['status']=='BLOCKED' for row in result['records']))
            self.assertIsNone(result['accuracy']);self.assertEqual(result['real_network_attempts'],0)
            self.assertEqual(ledger.read_bytes(),before)

    def test_inherited_floor_never_lowered_to_new_profile_reservation(self):
        for name in ('live','live-terra','sol61-max'):
            reservation=latency.profile_reservation(get_profile(name))
            self.assertEqual(reservation['reservation_usd'],.5)
            self.assertEqual(reservation['inherited_reservation_floor_usd'],.5)
            self.assertLessEqual(reservation['provider_required_usd'],.5)

    def test_execute_budget_block_happens_before_key_provider_and_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root);before=ledger.read_bytes()
            with patch.object(latency.os.environ,'get',side_effect=AssertionError('must not read credentials')):
                result=latency.compare_profiles(experiment,root/'out',profiles=('live','live-terra'),mode='execute',allow_cloud=True,
                    provider_factory=lambda *_:self.fail('must not construct provider'))
            self.assertEqual(result['status'],'BLOCKED');self.assertEqual(result['real_network_attempts'],0)
            self.assertTrue(all(not row['provider_called'] for row in result['records']))
            self.assertTrue(all(row['preflight']['reason']=='insufficient_experiment_budget_for_reservation' for row in result['records']))
            self.assertEqual(ledger.read_bytes(),before)

    def test_explicit_consent_required_before_output_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,_=fixture(root)
            with self.assertRaises(PermissionError):latency.compare_profiles(experiment,root/'out',mode='execute')
            self.assertFalse((root/'out').exists())

    def test_ledger_missing_never_created_or_reset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'missing.sqlite3'
            with self.assertRaisesRegex(ValueError,'existing'):latency.ledger_snapshot(path)
            with self.assertRaisesRegex(ValueError,'disappeared'):latency._reserve(path,'synthetic',.5)
            self.assertFalse(path.exists())

    def test_absolute_call_limit_does_not_expire_old_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            experiment,ledger,_=fixture(Path(tmp),[(0.,1)]*36)
            value=latency.ledger_snapshot(ledger)
            self.assertEqual(value['total_calls'],36)
            self.assertEqual(latency.budget_preflight(value,.5)['reason'],'experiment_call_limit')
            self.assertEqual(value['window_policy'],'entire_experiment_no_time_reset')

    def test_atomic_budget_denial_changes_no_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,ledger,_=fixture(Path(tmp));before=ledger.read_bytes()
            decision=latency._reserve(ledger,'synthetic-blocked',.5)
            self.assertFalse(decision['allowed']);self.assertEqual(ledger.read_bytes(),before)

    def test_synthetic_known_usage_settles_only_new_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root,[(.5,0),(.1,1)])
            provider=FakeProvider()
            result=latency.compare_profiles(experiment,root/'out',maximum=1,mode='execute',allow_cloud=True,provider_factory=lambda *_:provider)
            self.assertEqual(len(provider.calls),1);self.assertEqual(result['real_network_attempts'],0)
            self.assertEqual(result['original_budget_after']['total_calls'],3)
            self.assertAlmostEqual(result['original_budget_after']['total_cost_usd'],.62)
            self.assertEqual(result['original_budget_after']['unknown_usage_reserved_usd'],.5)
            db=sqlite3.connect(ledger);old=db.execute("SELECT cost,actual_known,status FROM requests WHERE request_id='old-0'").fetchone();db.close()
            self.assertEqual(old,(.5,0,'existing'))

    def test_synthetic_unknown_usage_keeps_full_new_reservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root,[(.1,1)])
            provider=FakeProvider({'status':'error','estimated_cost_usd':None,'network_request_attempted':False})
            result=latency.compare_profiles(experiment,root/'out',maximum=1,mode='execute',allow_cloud=True,provider_factory=lambda *_:provider)
            self.assertEqual(result['original_budget_after']['unknown_usage_reserved_usd'],.5)
            self.assertAlmostEqual(result['original_budget_after']['total_cost_usd'],.6)

    def test_source_hash_failure_or_unclosed_media_prevents_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,manifest=fixture(root);value=json.loads(manifest.read_text())
            value['snapshots'][0]['original']['png_sha256']='f'*64;manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'hash mismatch'):latency.select_sources(experiment)
            value['closed']=False;manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'still recording'):latency.select_sources(experiment)

    def test_duplicate_and_nearly_identical_sources_not_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,manifest=fixture(root,nested=False);value=json.loads(manifest.read_text())
            first=value['snapshots'][0];value['snapshots']=[first,first];manifest.write_text(json.dumps(value))
            self.assertEqual(len(latency.select_sources(experiment)),1)

    def test_independent_labels_enable_only_scoped_metrics_never_AI_accuracy_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,_=fixture(root);selection=write_review(root,0,'bottle',training=False)
            provider=FakeProvider({'status':'confirmed_candidate','observed_objects':[{'object_class':'bottle'}],
                'estimated_cost_usd':0,'network_request_attempted':False})
            result=latency.compare_profiles(experiment,root/'out',maximum=1,mode='mock',source_review=selection['review_directory'],provider_factory=lambda *_:provider)
            self.assertIsNone(result['accuracy'])
            metrics=result['records'][0]['class_presence_metrics']
            self.assertEqual((metrics['tp'],metrics['fp'],metrics['fn']),(1,0,0))
            self.assertNotIn('objects',provider.calls[0]);self.assertNotIn('human_classes',provider.calls[0])
            path=Path(selection['review_directory'])/'independent_ground_truth.json';value=json.loads(path.read_text());value['purpose']='training_box_review';path.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError,'Independent'):latency.select_sources(experiment,source_review=selection['review_directory'])

    def test_uncertain_candidate_is_not_scored_as_confirmed_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,_=fixture(root);selection=write_review(root,0,'bottle',training=False)
            provider=FakeProvider({'status':'ambiguous','observed_objects':[{'object_class':None,'candidate_class':'bottle'}],
                'estimated_cost_usd':0,'network_request_attempted':False})
            result=latency.compare_profiles(experiment,root/'out',maximum=1,mode='mock',source_review=selection['review_directory'],provider_factory=lambda *_:provider)
            row=result['records'][0]
            self.assertEqual(row['unknown_object_count'],1)
            self.assertEqual(row['class_presence_metrics']['fn'],1);self.assertEqual(row['class_presence_metrics']['tp'],0)


class NewSavedImageBudgetTests(unittest.TestCase):
    def prepared(self,root):
        experiment,ledger,_=fixture(root)
        prior=latency.compare_profiles(experiment,root/'prior',profiles=('live','live-terra'))
        value=latency.prepare_new_budget(experiment,root/'new',source_plan=prior['plan'])
        return experiment,ledger,value

    def approval(self,root,value,**changes):
        receipt={'schema_version':latency.NEW_APPROVAL_SCHEMA,'explicit_user_approval':True,
            'plan_sha256':value['plan_sha256'],'approved_usd':1.20,'approved_calls':6,
            'source_upload_approved':True,'approval_chat_reference':'SIMULATED_TEST_ONLY_NOT_REAL_USER_APPROVAL'}
        receipt.update(changes);path=root/('receipt_'+str(len(list(root.glob('receipt*'))))+'.json')
        path.write_text(json.dumps(receipt),encoding='utf-8');return path

    def test_prepare_freezes_three_existing_pngs_full_profiles_and_plan_hash_without_key_or_new_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,ledger,_=fixture(root);old=ledger.read_bytes()
            prior=latency.compare_profiles(experiment,root/'prior',profiles=('live','live-terra'))
            with patch.object(latency,'_provider',side_effect=AssertionError('No provider')), \
                    patch.object(latency.os.environ,'get',side_effect=AssertionError('No credential')):
                value=latency.prepare_new_budget(experiment,root/'new',source_plan=prior['plan'])
                preview=latency.execute_new_budget(value['plan'])
            plan=json.loads(Path(value['plan']).read_bytes())
            self.assertEqual(plan['plan_sha256'],latency._canonical_sha({k:v for k,v in plan.items() if k!='plan_sha256'}))
            self.assertEqual([p['profile'] for p in plan['profiles']],['live','live-terra'])
            self.assertEqual([p['reservation_usd'] for p in plan['reservations']],[.25,.13])
            self.assertAlmostEqual(plan['planned_reservation_total_usd'],1.14)
            self.assertEqual((plan['additional_total_calls_cap'],plan['additional_total_usd_cap']),(6,1.2))
            self.assertEqual(plan['sources'],json.loads(Path(prior['plan']).read_bytes())['sources'])
            self.assertEqual(plan['original_budget']['ledger_sha256'],digest(old))
            self.assertFalse(plan['execution_authorized']);self.assertFalse(plan['key_loaded'])
            self.assertEqual(preview['real_network_attempts'],0)
            self.assertFalse((Path(value['directory'])/'new_budget_openai.sqlite3').exists())
            self.assertEqual(ledger.read_bytes(),old)

    def test_missing_or_mismatched_user_receipt_prevents_any_provider_key_or_new_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,ledger,value=self.prepared(root);old=ledger.read_bytes()
            invalid=[None,self.approval(root,value,explicit_user_approval=False),
                self.approval(root,value,plan_sha256='f'*64),self.approval(root,value,approved_usd=1.19),
                self.approval(root,value,approved_calls=5),self.approval(root,value,source_upload_approved=False),
                self.approval(root,value,approval_chat_reference=''),self.approval(root,value,approved_usd=True)]
            for receipt in invalid:
                with self.subTest(receipt=receipt),patch.object(latency,'_provider',side_effect=AssertionError('No provider')), \
                        patch.object(latency.os.environ,'get',side_effect=AssertionError('No credential')),self.assertRaises(PermissionError):
                    latency.execute_new_budget(value['plan'],mode='execute',allow_cloud=True,authorization_receipt=receipt)
            self.assertEqual(ledger.read_bytes(),old)
            self.assertFalse((Path(value['directory'])/'new_budget_openai.sqlite3').exists())

    def test_mock_is_six_same_image_jobs_but_never_creates_or_settles_a_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,ledger,value=self.prepared(root);old=ledger.read_bytes();provider=FakeProvider()
            with patch.object(latency.os.environ,'get',side_effect=AssertionError('No credential')):
                result=latency.execute_new_budget(value['plan'],mode='mock',provider_factory=lambda *_:provider)
            self.assertEqual(len(provider.calls),6);self.assertEqual(result['real_network_attempts'],0)
            self.assertIsNone(result['additional_budget']);self.assertIsNone(result['accuracy'])
            for first,second in zip(provider.calls[::2],provider.calls[1::2]):
                self.assertEqual(first['source_frame_sha256'],second['source_frame_sha256'])
                np.testing.assert_array_equal(first['image'],second['image'])
                self.assertNotIn('human_classes',first)
            self.assertFalse((Path(value['directory'])/'new_budget_openai.sqlite3').exists())
            self.assertEqual(ledger.read_bytes(),old)

    def test_synthetic_execute_uses_new_cap_unknown_reservations_never_reset_or_resent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,ledger,value=self.prepared(root);old=ledger.read_bytes();receipt=self.approval(root,value)
            provider=FakeProvider({'status':'unavailable','estimated_cost_usd':None,'network_request_attempted':False})
            first=latency.execute_new_budget(value['plan'],mode='execute',allow_cloud=True,authorization_receipt=receipt,
                provider_factory=lambda *_:provider)
            self.assertEqual(len(provider.calls),6)
            self.assertEqual(first['additional_budget']['total_calls'],6)
            self.assertAlmostEqual(first['additional_budget']['unknown_usage_reserved_usd'],1.14)
            self.assertAlmostEqual(first['additional_budget']['remaining_usd'],.06)
            self.assertEqual(first['real_network_attempts'],0);self.assertEqual(ledger.read_bytes(),old)
            second=latency.execute_new_budget(value['plan'],mode='execute',allow_cloud=True,authorization_receipt=receipt,
                provider_factory=lambda *_:self.fail('An existing request must not be resent'))
            self.assertEqual(second['status'],'BLOCKED')
            self.assertTrue(all(row['reason']=='request_already_recorded' for row in second['records']))
            self.assertEqual(first['additional_budget'],second['additional_budget'])
            # A removed ledger cannot be replaced, even with the same approved plan.
            new_path=Path(value['directory'])/'new_budget_openai.sqlite3';new_path.unlink()
            with self.assertRaisesRegex(ValueError,'never recreate'):
                latency.execute_new_budget(value['plan'],mode='execute',allow_cloud=True,authorization_receipt=receipt,
                    provider_factory=lambda *_:self.fail('No upload after ledger loss'))
            self.assertFalse(new_path.exists());self.assertEqual(ledger.read_bytes(),old)

    def test_actual_known_synthetic_usage_settles_only_new_rows_and_old_floor_remains(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,ledger,value=self.prepared(root);old=ledger.read_bytes();receipt=self.approval(root,value)
            provider=FakeProvider()
            result=latency.execute_new_budget(value['plan'],mode='execute',allow_cloud=True,authorization_receipt=receipt,
                provider_factory=lambda *_:provider)
            self.assertAlmostEqual(result['additional_budget']['total_cost_usd'],.12)
            self.assertEqual(result['additional_budget']['unknown_usage_requests'],0)
            self.assertEqual(ledger.read_bytes(),old)
            self.assertEqual(latency.profile_reservation(get_profile('live-terra'))['reservation_usd'],.5)
            self.assertEqual(latency.profile_reservation(get_profile('live-terra'),inherited=False)['reservation_usd'],.13)

    def test_plan_or_png_tampering_blocks_before_dispatch_and_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,_,value=self.prepared(root);receipt=self.approval(root,value)
            plan_path=Path(value['plan']);raw=plan_path.read_bytes();plan=json.loads(raw)
            plan['profiles'][0]['model']='different-model';plan_path.write_text(json.dumps(plan),encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'SHA mismatch'):
                latency.execute_new_budget(plan_path,mode='execute',allow_cloud=True,authorization_receipt=receipt)
            plan_path.write_bytes(raw);source=Path(plan['sources'][0]['image_path']);source.write_bytes(b'not original PNG')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                latency.execute_new_budget(plan_path,mode='execute',allow_cloud=True,authorization_receipt=receipt)
            self.assertFalse((Path(value['directory'])/'new_budget_openai.sqlite3').exists())

    def test_copying_or_renaming_an_approved_plan_cannot_create_a_second_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,ledger,value=self.prepared(root);receipt=self.approval(root,value);old=ledger.read_bytes()
            original=Path(value['plan']);copy_directory=root/'copied';copy_directory.mkdir()
            copied=copy_directory/'plan.json';copied.write_bytes(original.read_bytes())
            renamed=original.parent/'renamed_plan.json';renamed.write_bytes(original.read_bytes())
            for path in (copied,renamed):
                with self.subTest(path=path),patch.object(latency.os.environ,'get',side_effect=AssertionError('No credential')), \
                        self.assertRaisesRegex(ValueError,'fixed budget directory'):
                    latency.execute_new_budget(path,mode='execute',allow_cloud=True,authorization_receipt=receipt,
                        provider_factory=lambda *_:self.fail('No copied-plan provider'))
            self.assertFalse((copy_directory/'new_budget_openai.sqlite3').exists())
            self.assertFalse((original.parent/'new_budget_openai.sqlite3').exists())
            self.assertEqual(ledger.read_bytes(),old)

    def test_additional_atomic_caps_are_absolute_across_old_timestamps(self):
        with tempfile.TemporaryDirectory() as tmp:
            _,ledger,_=fixture(Path(tmp),[(.25,0)]*3+[(.13,0)]*2)
            value=latency._reserve(ledger,'sixth',.13,total_usd=1.2,total_calls=6,per_request_cap=.13)
            self.assertTrue(value['allowed'])
            before=ledger.read_bytes()
            denied=latency._reserve(ledger,'seventh',.01,total_usd=1.2,total_calls=6,per_request_cap=.13)
            self.assertFalse(denied['allowed']);self.assertEqual(denied['reason'],'experiment_call_limit')
            self.assertEqual(ledger.read_bytes(),before)

    def test_cli_new_prepare_is_not_execution_or_authorization(self):
        from scripts.compare_camera_vision_latency import main
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);experiment,_,_=fixture(root)
            prior=latency.compare_profiles(experiment,root/'prior')
            with redirect_stdout(io.StringIO()),patch.object(latency,'_provider',side_effect=AssertionError('No provider')):
                result=main(['--experiment',str(experiment),'--output-parent',str(root/'new'),
                    '--prepare-new-budget','--source-plan',prior['plan']])
            self.assertEqual(result['status'],'PREPARED_NEW_BUDGET')
            with redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                main(['--experiment',str(experiment),'--prepare-new-budget','--source-plan',prior['plan'],'--execute','--allow-cloud'])


if __name__=='__main__':unittest.main()
