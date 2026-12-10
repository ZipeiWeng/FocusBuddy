"""Round orchestration using isolated fixture bytes, no models/devices/API."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from data_collection.Camera.camera_model_versions import freeze_baseline
from data_collection.Camera.camera_learning_rounds import RoundCoordinator, SIMULATED


class LearningRoundsTests(unittest.TestCase):
    def baseline(self,root):
        original=root/'source.pt';original.write_bytes(b'ISOLATED_FAKE_BASELINE_NOT_REAL_MODEL')
        return freeze_baseline(original,root/'versions')

    def coordinator(self,root,**kwargs):
        baseline=self.baseline(root)
        return RoundCoordinator(root/'rounds',baseline['manifest_path'],simulation=True,**kwargs),baseline

    def candidate(self,root,baseline,marker,*,parent=None,simulation=True,complete=True):
        directory=root/'candidates'/marker;directory.mkdir(parents=True)
        path=directory/'fixture.pt';path.write_bytes(('SIMULATED_'+marker).encode())
        value={'schema_version':'camera_simulated_candidate_v1' if simulation else 'camera_trained_candidate_v1',
            'simulation':simulation,'training_started':True,'training_completed':complete,
            'baseline_manifest':baseline['manifest_path'],'baseline_weights_modified':False,
            'parent_model_sha256':parent['sha256'] if parent else baseline['sha256'],
            'candidate_model_path':str(path),'candidate_model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        if parent is not None:
            value['parent_candidate_manifest']=parent['candidate_manifest']
            value['parent_candidate_manifest_sha256']=hashlib.sha256(Path(parent['candidate_manifest']).read_bytes()).hexdigest()
        manifest=directory/'candidate_manifest.json';manifest.write_text(json.dumps(value),encoding='utf-8')
        return str(manifest),value

    def observation(self,coordinator,number,*,source='local',extra=None):
        meta={'session_id':'session-'+str(number),'frame_id':1,'sample_id':'sample-'+str(number),
            'timestamp_utc':f'2026-12-09T12:{number:02d}:00Z','source_frame_sha256':str(number)*64,
            'camera_status':'CONNECTED'}
        return coordinator.append_observation(meta,[{'class_name':'bottle','source':'local'}],
            [{'class_name':'camera','source':'local'}],[{'class_name':'camera','source':source}],extra)

    def test_three_rounds_fixed_v0_adopt_only_at_boundary_and_no_forced_improvement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator,baseline=self.coordinator(root)
            coordinator.configure_experiment_budget({'backend':'mock','real_api_enabled':False,
                'total_call_limit':12,'total_cost_limit_usd':0.,'explicit_cloud_consent':False})
            first=coordinator.begin_round(1);self.assertEqual(first['enhanced_sha256'],baseline['sha256'])
            self.assertEqual(first['memory_root'],str(coordinator.memory_root))
            record=self.observation(coordinator,1,source='ai_cache')
            self.assertEqual(record['enhanced_sha256'],baseline['sha256'])
            path=Path(first['observations_path']);raw_before=path.read_bytes()
            c1,_=self.candidate(root,baseline,'one')
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':c1,'accepted':True})
            finished=coordinator.finish_round({'accuracy':.99})
            self.assertEqual(finished['state'],'LEARNING');self.assertIsNone(finished['accuracy'])
            learned=coordinator.record_learning_outcome({'status':'completed','candidate_manifest':c1,'accepted':True})
            self.assertEqual(learned['state'],'COMPLETE')
            second=coordinator.begin_round(2)
            self.assertEqual(second['baseline_sha256'],baseline['sha256'])
            self.assertNotEqual(second['enhanced_sha256'],baseline['sha256'])
            self.assertEqual((second['memory_root'],second['verification_root'],second['budget_ledger_path']),
                             (first['memory_root'],first['verification_root'],first['budget_ledger_path']))
            self.observation(coordinator,2,source='user');coordinator.finish_round()
            c2,_=self.candidate(root,baseline,'two',parent=coordinator.current_enhanced)
            coordinator.record_learning_outcome({'status':'REJECTED','candidate_manifest':c2,'accepted':False,'reason':'Validation regressed'})
            third=coordinator.begin_round(3);self.assertEqual(third['enhanced_sha256'],second['enhanced_sha256'])
            self.observation(coordinator,3);coordinator.finish_round()
            coordinator.record_learning_outcome({'status':'skipped','reason':'No newly verified training boxes'})
            result=coordinator.finish_experiment()
            self.assertEqual(result['state'],'FINISHED');self.assertIsNone(result['accuracy'])
            self.assertEqual([r['accepted'] for r in result['round_table']],[True,False,False])
            self.assertEqual(path.read_bytes(),raw_before)
            report=json.loads(Path(result['report']).read_text(encoding='utf-8'))
            self.assertEqual(report['evidence_kind'],SIMULATED)
            self.assertFalse(report['monotonic_improvement_assumed'])
            self.assertTrue(all(row['accuracy'] is None for row in report['round_table']))
            self.assertEqual(report['this_module_api_calls'],0);self.assertEqual(report['this_module_training_calls'],0)

    def test_round_order_one_active_and_all_three_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            coordinator,_=self.coordinator(Path(tmp))
            with self.assertRaises(ValueError):coordinator.begin_round(2)
            coordinator.begin_round(1)
            with self.assertRaises(ValueError):coordinator.begin_round(2)
            with self.assertRaises(ValueError):coordinator.finish_experiment()
            coordinator.finish_round()
            with self.assertRaises(ValueError):coordinator.begin_round(2)
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'skipped'})
            coordinator.record_learning_outcome({'status':'skipped','reason':'No eligible labels'})
            with self.assertRaises(ValueError):coordinator.finish_experiment()

    def test_metadata_rejects_pixels_audio_credentials_and_nonfinite_values_without_appending(self):
        with tempfile.TemporaryDirectory() as tmp:
            coordinator,_=self.coordinator(Path(tmp));row=coordinator.begin_round(1)
            for value in (np.zeros((2,2,3),np.uint8),b'pixels',{'image':'data:image/png;base64,AAAA'},
                          {'api_key':'DO_NOT_RECORD'}, {'score':float('nan')}, {'raw_frame':[[1,2,3]]}):
                with self.subTest(kind=type(value).__name__),self.assertRaises(ValueError):
                    self.observation(coordinator,1,extra={'payload':value})
            self.assertEqual(Path(row['observations_path']).read_bytes(),b'')
            self.observation(coordinator,1,extra={'inference_ms':np.float32(1.2)})

    def test_async_later_ai_result_cannot_replace_an_old_frame_or_its_sample_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            coordinator,_=self.coordinator(Path(tmp));row=coordinator.begin_round(1)
            first=self.observation(coordinator,1);raw=Path(row['observations_path']).read_bytes()
            changed=deepcopy(first['meta']);changed['timestamp_utc']='2026-12-09T12:01:10Z';changed['sample_id']='later-result'
            with self.assertRaises(ValueError):coordinator.append_observation(changed,[],[],[{'class_name':'phone','source':'ai'}])
            self.assertEqual(Path(row['observations_path']).read_bytes(),raw)

    def test_mutated_history_or_frozen_weights_prevents_round_completion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator,baseline=self.coordinator(root);row=coordinator.begin_round(1)
            self.observation(coordinator,1);path=Path(row['observations_path']);raw=path.read_bytes()
            value=json.loads(raw);value['enhanced_predictions']=[];path.write_text(json.dumps(value)+'\n',encoding='utf-8')
            with self.assertRaises(ValueError):coordinator.finish_round()
            path.write_bytes(raw);model=Path(baseline['model_path']);model.write_bytes(b'changed')
            with self.assertRaises(ValueError):coordinator.finish_round()

    def test_candidate_requires_real_completion_chain_matching_actual_round_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator,baseline=self.coordinator(root);coordinator.begin_round(1);coordinator.finish_round()
            incomplete,_=self.candidate(root,baseline,'incomplete',complete=False)
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':incomplete,'accepted':True})
            c1,_=self.candidate(root,baseline,'one');coordinator.record_learning_outcome({'status':'completed','candidate_manifest':c1,'accepted':True})
            coordinator.begin_round(2);coordinator.finish_round()
            wrong_parent,_=self.candidate(root,baseline,'wrong')
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':wrong_parent,'accepted':True})
            c2,value=self.candidate(root,baseline,'two',parent=coordinator.current_enhanced)
            Path(value['candidate_model_path']).write_bytes(b'changed')
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':c2,'accepted':True})

    def test_initial_candidate_is_explicitly_verified_and_inherited(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);baseline=self.baseline(root);manifest,value=self.candidate(root,baseline,'initial')
            coordinator=RoundCoordinator(root/'rounds',baseline['manifest_path'],initial_candidate_manifest=manifest,simulation=True)
            row=coordinator.begin_round(1)
            self.assertEqual(row['enhanced_sha256'],value['candidate_model_sha256'])
            self.assertNotEqual(row['enhanced_sha256'],row['baseline_sha256'])

    def test_wrong_v0_ancestor_and_cyclic_candidate_chain_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator,baseline=self.coordinator(root)
            source=root/'other_source.pt';source.write_bytes(b'OTHER_SIMULATED_BASELINE')
            other=freeze_baseline(source,root/'other_versions')
            wrong,_=self.candidate(root,other,'wrong-root')
            coordinator.begin_round(1);coordinator.finish_round()
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':wrong,'accepted':True})
            first,_=self.candidate(root,baseline,'one');coordinator.record_learning_outcome({'status':'completed','candidate_manifest':first,'accepted':True})
            coordinator.begin_round(2);coordinator.finish_round()
            cycle,value=self.candidate(root,baseline,'cycle',parent=coordinator.current_enhanced)
            value['parent_candidate_manifest']=cycle
            Path(cycle).write_text(json.dumps(value),encoding='utf-8')
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'completed','candidate_manifest':cycle,'accepted':True})

    def test_adopted_manifest_mutation_and_pending_acceptance_do_not_change_next_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);coordinator,baseline=self.coordinator(root);coordinator.begin_round(1);coordinator.finish_round()
            first,_=self.candidate(root,baseline,'one')
            with self.assertRaises(ValueError):coordinator.record_learning_outcome({'status':'TRAINED_PENDING_VALIDATION','candidate_manifest':first,'accepted':True})
            coordinator.record_learning_outcome({'status':'completed','candidate_manifest':first,'accepted':True})
            value=json.loads(Path(first).read_text(encoding='utf-8'));value['changed_after_adoption']=True
            Path(first).write_text(json.dumps(value),encoding='utf-8')
            with self.assertRaises(ValueError):coordinator.begin_round(2)

    def test_simulation_and_real_candidates_cannot_cross_and_budget_is_not_implicit_permission(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);baseline=self.baseline(root);sim,_=self.candidate(root,baseline,'simulated')
            with self.assertRaises(ValueError):RoundCoordinator(root/'real',baseline['manifest_path'],initial_candidate_manifest=sim)
            real,_=self.candidate(root,baseline,'fake-real-schema-for-rejection-test',simulation=False)
            with self.assertRaises(ValueError):RoundCoordinator(root/'sim',baseline['manifest_path'],initial_candidate_manifest=real,simulation=True)
            coordinator=RoundCoordinator(root/'budget',baseline['manifest_path'],simulation=True)
            with self.assertRaises(ValueError):coordinator.configure_experiment_budget({'backend':'openai','real_api_enabled':True,'explicit_cloud_consent':True})
            coordinator.configure_experiment_budget({'backend':'mock','real_api_enabled':False,'planned_calls':12,'planned_usd':3.,'explicit_cloud_consent':False})
            self.assertTrue(str(coordinator.budget_ledger_path).endswith('budget_mock.sqlite3'))
            with self.assertRaises(ValueError):coordinator.configure_experiment_budget({'backend':'openai'})

    def test_real_budget_path_matches_runtime_backend_without_creating_a_database_or_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);baseline=self.baseline(root);coordinator=RoundCoordinator(root/'real',baseline['manifest_path'])
            coordinator.configure_experiment_budget({'backend':'openai','real_api_enabled':False,'planned_calls':12,'planned_usd':3.})
            row=coordinator.begin_round(1)
            self.assertTrue(row['budget_ledger_path'].endswith('budget_openai.sqlite3'))
            self.assertFalse(Path(row['budget_ledger_path']).exists())
            with self.assertRaises(ValueError):coordinator.configure_experiment_budget({'backend':'mock'})

    def test_learning_review_cutoff_is_separate_from_capture_finish_and_carries_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            coordinator,_=self.coordinator(Path(tmp));coordinator.begin_round(1);self.observation(coordinator,1)
            finished=coordinator.finish_round();snapshot=coordinator.learning_snapshot()
            self.assertEqual(snapshot['timestamp_start_utc'],'2026-12-09T12:01:00Z')
            self.assertEqual(snapshot['timestamp_end_utc'],'2026-12-09T12:01:00Z')
            self.assertGreaterEqual(snapshot['review_cutoff_utc'],finished['finished_at_utc'])
            self.assertEqual(snapshot['eligible_capture_session_ids'],['session-1'])
            self.assertEqual(snapshot['capture_history'][0]['round_id'],finished['round_id'])

    def test_abort_keeps_partial_round_and_never_manufactures_missing_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            coordinator,_=self.coordinator(Path(tmp));row=coordinator.begin_round(1);self.observation(coordinator,1)
            before=Path(row['observations_path']).read_bytes();result=coordinator.abort_experiment('User pressed Q')
            self.assertEqual(result['state'],'CANCELLED');self.assertEqual(result['completed_rounds'],0)
            self.assertEqual(Path(row['observations_path']).read_bytes(),before)
            with self.assertRaises(ValueError):coordinator.begin_round(2)
            with self.assertRaises(ValueError):coordinator.finish_experiment()


if __name__=='__main__':unittest.main()
