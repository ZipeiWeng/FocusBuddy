"""Synthetic freeze/intake fixtures only; no real candidate, camera, API or training."""
from copy import deepcopy
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from data_collection.Camera.camera_model_versions import file_hash
from data_collection.Camera.recognition_improvement_protocol import (
    DEFAULT_PROTOCOL, canonical_protocol_sha256, canonical_candidate_sha256)
from data_collection.Camera.verification_independent_review import save_object, mark_complete, delete_object
from scripts.register_camera_final_test import freeze_candidate, verify_candidate_freeze, intake, main


RULE = "nearest distinct saved PNG in the same 30-second stage; never inspect AI success or object predictions"


class FinalTestIntakeTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.protocol_path=self.root/'protocol.json';self.write(self.protocol_path,deepcopy(DEFAULT_PROTOCOL))
        self.code=self.root/'pipeline.py';self.code.write_text('SYNTHETIC = True\n',encoding='utf-8')
        self.model=self.root/'synthetic.pt';self.model.write_bytes(b'synthetic weights; never loaded')
        self.configuration_path=self.root/'resolved.json'
        self.configuration={'mode':'single','api_key_env':'OPENAI_API_KEY','ai_verification':'off',
            'selection_plan':{'environment_ids':['new_room_b','new_room_c'],'frames_per_environment':1,
                'sampling_rule':RULE,'outcome_independent':True,'target_elapsed_seconds':[10]}}
        self.write(self.configuration_path,self.configuration)
        self.registry_path=self.root/'source_registry.json'
        self.registry={'schema_version':'camera_improvement_source_registry_v1',
            'protocol_sha256':canonical_protocol_sha256(DEFAULT_PROTOCOL),'frozen_at_utc':'2020-01-01T00:00:00Z',
            'sources':[{'session_id':'old_session','frame_id':1,'sample_id':'old_sample',
                'timestamp_utc':'2019-01-01T00:00:00Z','source_frame_sha256':'d'*64,
                'role':'development','development_exposed':True,'environment_id':'old_room'}]}
        self.write(self.registry_path,self.registry)
        result=self.freeze()
        self.freeze_path=Path(result['candidate_freeze'])
        self.snapshot=self.read(self.freeze_path)

    def write(self,path,value):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False),encoding='utf-8')

    def read(self,path):return json.loads(path.read_text(encoding='utf-8'))

    def freeze(self,artifacts=None):
        return freeze_candidate(self.configuration_path,artifacts or [('code',self.code),('model',self.model)],
            protocol_path=self.protocol_path,output_root=self.root/'freezes')

    def review(self,environment='new_room_b',*,frames=1,complete=True,same_pixels=False):
        directory=self.root/environment;(directory/'originals').mkdir(parents=True)
        sources=[];selected=[]
        for index in range(frames):
            identifier=f'F{index+1:02d}'
            color=(30 if environment=='new_room_b' else 70)+(0 if same_pixels else index)
            image=np.full((24,32,3),color,dtype=np.uint8)
            ok,encoded=cv2.imencode('.png',image);self.assertTrue(ok)
            path=directory/'originals'/(identifier+'.png');path.write_bytes(encoded.tobytes())
            source={'source_id':identifier,'session_id':'session_'+environment,'frame_id':index+1,
                'sample_id':'sample'+str(index),'timestamp_utc':f'2099-01-01T00:00:{10+index:02d}Z',
                'source_frame_sha256':hashlib.sha256(image.tobytes()).hexdigest(),
                'image_path':'originals/'+identifier+'.png','image_sha256':hashlib.sha256(encoded.tobytes()).hexdigest(),
                'frame_width':32,'frame_height':24,'objects':[],'complete':False}
            sources.append(source)
            selected.append({'source_id':identifier,'frame_id':source['frame_id'],
                'source_frame_sha256':source['source_frame_sha256'],'png_sha256':source['image_sha256'],
                'target_elapsed_seconds':10+index*10})
        self.write(directory/'independent_ground_truth.json',{'schema_version':'independent_object_ground_truth_v1',
            'purpose':'live_pipeline_evaluation','class_scope':None,'sources':sources,'audit':[]})
        self.write(directory/'selection_plan.json',{'schema_version':'live_pipeline_sparse_selection_v1',
            'predeclared_target_seconds':[10+index*10 for index in range(frames)],
            'selection_rule':RULE,'sources':selected})
        with patch('data_collection.Camera.verification_independent_review._stamp',return_value='2099-01-01T00:01:00Z'):
            for source in sources:
                save_object(directory,source['source_id'],[1,2,15,20],'speaker',reviewer='synthetic-human')
                if complete:mark_complete(directory,source['source_id'],confirmed=True,reviewer='synthetic-human')
        return directory

    def register(self,review,environment='new_room_b',registry=None):
        return intake(review,environment,'Synthetic fixture: independently sampled in the declared new environment.',
            reviewer='synthetic-human',freeze_path=self.freeze_path,registry_path=registry or self.registry_path,
            protocol_path=self.protocol_path,output_root=self.root/'intakes')

    def test_freeze_hashes_explicit_code_model_and_config_without_copying_weights(self):
        before=(self.code.read_bytes(),self.model.read_bytes())
        validated=verify_candidate_freeze(self.snapshot,canonical_protocol_sha256(DEFAULT_PROTOCOL))
        self.assertEqual(validated['configuration'],self.configuration)
        self.assertEqual(validated['configuration_sha256'],canonical_candidate_sha256(self.configuration))
        self.assertEqual({item['kind'] for item in validated['artifacts']},{'code','model'})
        self.assertEqual((self.code.read_bytes(),self.model.read_bytes()),before)
        self.assertEqual(list(self.freeze_path.parent.glob('*.pt')),[])
        self.assertFalse((self.freeze_path.parent/'api_key').exists())

    def test_model_code_configuration_and_protocol_mutations_are_rejected(self):
        for path in (self.code,self.model,self.configuration_path):
            with self.subTest(path=path.name):
                original=path.read_bytes();path.write_bytes(original+b' ')
                with self.assertRaises(ValueError):verify_candidate_freeze(self.snapshot)
                path.write_bytes(original)
        with self.assertRaises(ValueError):verify_candidate_freeze(self.snapshot,'0'*64)

    def test_missing_artifact_role_duplicate_or_media_and_credentials_reject(self):
        for artifacts in ([('code',self.code)],[('code',self.code),('model',self.code)]):
            with self.subTest(artifacts=artifacts),self.assertRaises(ValueError):self.freeze(artifacts)
        media=self.root/'private.png';media.write_bytes(b'not read')
        secret=self.root/'.env';secret.write_text('SYNTHETIC_ONLY=true',encoding='utf-8')
        for path in (media,secret):
            with self.subTest(path=path.name),self.assertRaises(ValueError):
                self.freeze([('code',self.code),('model',self.model),('prompt',path)])
        for bad in ({'api_key':'do-not-store'}, {'camera_url':'http://user:password@localhost/'},
                    {'image':'data:image/png;base64,AAAA'}):
            self.write(self.configuration_path,{**self.configuration,**bad})
            with self.subTest(bad=next(iter(bad))),self.assertRaises(ValueError):self.freeze()

    def test_selection_plan_must_be_predeclared_and_outcome_independent(self):
        for changes in ({'environment_ids':['unknown','new_room_c']},{'frames_per_environment':0},
                        {'sampling_rule':''},{'outcome_independent':False},{'target_elapsed_seconds':[20,10]}):
            value=deepcopy(self.configuration);value['selection_plan'].update(changes)
            self.write(self.configuration_path,value)
            with self.subTest(changes=changes),self.assertRaises(ValueError):self.freeze()

    def test_two_environment_intakes_accumulate_registry_references_and_preserve_every_prior_file(self):
        review_b=self.review();review_c=self.review('new_room_c')
        before={path:path.read_bytes() for directory in (review_b,review_c,self.freeze_path.parent)
                for path in directory.rglob('*') if path.is_file()}
        before[self.registry_path]=self.registry_path.read_bytes()
        first=self.register(review_b)
        first_dir=Path(first['directory'])
        before.update({path:path.read_bytes() for path in first_dir.rglob('*') if path.is_file()})
        second=self.register(review_c,'new_room_c',Path(first['registry']))
        registry=self.read(Path(second['registry']));references=self.read(Path(second['human_references']))
        self.assertEqual(len(registry['sources']),3)
        self.assertEqual(sum(source['role']=='final_test' for source in registry['sources']),2)
        self.assertEqual(len(references['references']),2)
        self.assertEqual({source['environment_id'] for source in registry['sources'] if source['role']=='final_test'},
                         {'new_room_b','new_room_c'})
        self.assertEqual(registry['candidate_freeze_sha256'],canonical_candidate_sha256(self.snapshot))
        self.assertEqual(registry['human_references_sha256'],canonical_candidate_sha256(references))
        self.assertFalse(second['achieved']);self.assertEqual(second['api_calls'],0)
        for path,raw in before.items():self.assertEqual(path.read_bytes(),raw)

    def test_unknown_old_environment_and_hash_session_environment_leakage_reject(self):
        review=self.review();new_source=self.read(review/'independent_ground_truth.json')['sources'][0]
        original=deepcopy(self.registry)
        for change in ({'environment_id':None},{'environment_id':'new_room_b'},
                       {'session_id':new_source['session_id']},
                       {'source_frame_sha256':new_source['source_frame_sha256']}):
            value=deepcopy(original);value['sources'][0].update(change);self.write(self.registry_path,value)
            with self.subTest(change=change),self.assertRaises(ValueError):self.register(review)
        self.assertFalse((self.root/'intakes').exists())

    def test_capture_must_follow_both_freezes_and_environment_must_be_planned(self):
        review=self.review();path=review/'independent_ground_truth.json';value=self.read(path)
        value['sources'][0]['timestamp_utc']='2020-01-01T00:00:00Z';self.write(path,value)
        with self.assertRaises(ValueError):self.register(review)
        with self.assertRaises(ValueError):self.register(review,'undeclared_room')
        self.assertFalse((self.root/'intakes').exists())

    def test_incomplete_tampered_pixels_or_changed_sampling_manifest_reject_without_output(self):
        for mode in ('incomplete','pixels','sampling'):
            with self.subTest(mode=mode):
                # Separate fixture environment directories avoid overwriting.
                directory=self.review('new_room_c' if mode=='pixels' else 'new_room_b_'+mode,
                                      complete=mode!='incomplete')
                if mode=='pixels':(directory/'originals/F01.png').write_bytes(b'corrupt')
                if mode=='sampling':
                    path=directory/'selection_plan.json';value=self.read(path);value['sources'][0]['frame_id']=99;self.write(path,value)
                with self.assertRaises(ValueError):self.register(directory)
        self.assertFalse((self.root/'intakes').exists())

    def test_wrong_planned_count_or_duplicate_pixels_cannot_be_silently_dropped(self):
        review=self.review(frames=2,same_pixels=True)
        with self.assertRaises(ValueError):self.register(review)
        self.configuration['selection_plan'].update(frames_per_environment=2,target_elapsed_seconds=[10,20])
        self.write(self.configuration_path,self.configuration)
        self.freeze_path=Path(self.freeze()['candidate_freeze'])
        with self.assertRaises(ValueError):self.register(review)
        self.assertFalse((self.root/'intakes').exists())

    def test_missing_or_modified_prior_final_references_reject_instead_of_forgetting_first_environment(self):
        first=self.register(self.review());second_review=self.review('new_room_c')
        path=Path(first['human_references']);raw=path.read_bytes()
        path.unlink()
        with self.assertRaises(ValueError):self.register(second_review,'new_room_c',Path(first['registry']))
        path.write_bytes(raw);value=self.read(path);value['references'][0]['sample_id']='wrong-key';self.write(path,value)
        with self.assertRaises(ValueError):self.register(second_review,'new_room_c',Path(first['registry']))

    def test_sqlite_wal_mutation_cannot_hide_behind_unchanged_main_file_hash(self):
        database=self.root/'memory.renamed'
        connection=sqlite3.connect(database)
        connection.execute('PRAGMA journal_mode=WAL')
        connection.execute('CREATE TABLE labels(name TEXT)');connection.execute("INSERT INTO labels VALUES('speaker')")
        connection.commit();connection.close()
        snapshot=self.read(Path(self.freeze([('code',self.code),('model',self.model),('memory',database)])['candidate_freeze']))
        before=file_hash(database)
        connection=sqlite3.connect(database);self.addCleanup(connection.close)
        connection.execute("UPDATE labels SET name='camera'");connection.commit()
        self.assertEqual(file_hash(database),before)
        self.assertEqual(connection.execute('SELECT name FROM labels').fetchone()[0],'camera')
        with self.assertRaises(ValueError):verify_candidate_freeze(snapshot)
        with self.assertRaises(ValueError):self.freeze([('code',self.code),('model',self.model),('memory',database)])

    def test_cli_freeze_reports_only_local_metadata_without_model_execution(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            main(['freeze','--configuration',str(self.configuration_path),'--protocol',str(self.protocol_path),
                  '--artifact','code='+str(self.code),'--artifact','model='+str(self.model),
                  '--output-root',str(self.root/'cli')])
        result=json.loads(output.getvalue())
        self.assertEqual(result['api_calls'],0);self.assertFalse(result['camera_opened'])
        self.assertFalse(result['training_started'])

    def test_explicitly_human_confirmed_empty_frame_is_kept_for_false_positive_scoring(self):
        review=self.review(complete=False)
        identifier=self.read(review/'independent_ground_truth.json')['sources'][0]['objects'][0]['object_id']
        with patch('data_collection.Camera.verification_independent_review._stamp',return_value='2099-01-01T00:01:00Z'):
            delete_object(review,'F01',identifier)
            mark_complete(review,'F01',confirmed=True,reviewer='synthetic-human')
        result=self.register(review)
        references=self.read(Path(result['human_references']))
        self.assertEqual(len(references['references']),1)
        self.assertEqual(references['references'][0]['objects'],[])
        self.assertTrue(references['references'][0]['frame_complete'])


if __name__=='__main__':unittest.main()
