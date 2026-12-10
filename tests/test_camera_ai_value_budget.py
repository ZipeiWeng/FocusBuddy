"""Plan-bound spending guard tests: synthetic metadata only, never a provider."""
from copy import deepcopy
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data_collection.Camera.camera_ai_value_budget import StudyBudgetLedger,install_study_budget,study_budget_path
from data_collection.Camera.camera_ai_value_experiment import ABCStudyRecorder,CLOUD_BUDGET_AMENDMENT,read_records,prepare_study
from data_collection.Camera.camera_closed_loop_benchmark import AbsoluteExperimentBudgetLedger
from data_collection.Camera.verification_engine import BudgetLedger,VerificationConfig
from tests.test_camera_ai_value_experiment import fixture


class StudyBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tmp=TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def case(self,name='case',*,approved=True,cost_only=False):
        root=self.root/name;root.mkdir();plan,_=fixture(root,simulation=False,cloud=True)
        if cost_only:
            plan=prepare_study(root/'cost_only',plan['baseline_manifest'],classes=['camera'],
                environments={'development':'development'},cloud_profile={'model':'fake-cloud-test-only'},
                cloud_calls=None,cloud_usd=1.2)
        approval={'explicit_user_approval':True,'source_upload_approved':True,'plan_sha256':plan['plan_sha256'],
            'approved_calls':None if cost_only else 6,'approved_usd':1.2,'approval_verbatim':'SYNTHETIC UNIT TEST ONLY; NO REAL API IS CALLED'}
        recorder=ABCStudyRecorder(plan['plan'],cloud_authorization=approval if approved else None);self.addCleanup(recorder.close)
        config=VerificationConfig(budget_path=str(study_budget_path(plan)),hourly_call_limit=None if cost_only else 6,daily_call_limit=None if cost_only else 6,
            hourly_cost_limit_usd=1.2,daily_cost_limit_usd=1.2,max_request_cost_usd=.2)
        return plan,recorder,config

    def test_explicit_cost_only_has_no_call_count_cutoff_and_preserves_total_cost_across_restart(self):
        plan,recorder,config=self.case(cost_only=True);ledger=self.ledger(config,recorder)
        for n in range(4):
            self.assertEqual(ledger.reserve('synthetic_r1_'+str(n),n),(True,'reserved'))
            self.assertTrue(ledger.settle('synthetic_r1_'+str(n),{'status':'confirmed_candidate','estimated_cost_usd':.1}))
        ledger.close();ledger=self.ledger(config,recorder)
        for n in range(4):self.assertEqual(ledger.reserve('synthetic_r2_'+str(n),10**9+n),(True,'reserved'))
        self.assertTrue(ledger.settle('synthetic_r2_0',{'status':'unavailable','estimated_cost_usd':None}))
        self.assertEqual(ledger.reserve('synthetic_cost_blocked',10**12),(False,'study_total_cost_limit'))
        state=ledger.snapshot(10**12)
        self.assertEqual(state['total_calls'],8);self.assertAlmostEqual(state['total_cost_usd'],1.2)
        self.assertIsNone(state['study_total_caps']['max_calls']);self.assertEqual(state['integrity_guard'],'verified')
        self.assertIsNone(ledger.binding['max_calls']);self.assertEqual(plan['cloud_proposal']['call_limit_policy'],'cost_only_explicit_null_v1')

    def test_cost_only_cannot_change_caps_delete_guard_or_reuse_missing_approval(self):
        _,recorder,config=self.case(cost_only=True);ledger=self.ledger(config,recorder)
        self.assertTrue(ledger.reserve('synthetic_unknown',0)[0]);ledger.close()
        changed=deepcopy(config);changed.hourly_call_limit=1000000
        with self.assertRaises(ValueError):StudyBudgetLedger(changed,recorder)
        old=recorder._approval;recorder._approval={key:value for key,value in old.items()if key!='approved_calls'}
        with self.assertRaises(PermissionError):StudyBudgetLedger(config,recorder)
        recorder._approval=old;ledger.guard_path.unlink()
        with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)

    def test_round_amendment_reuses_original_binding_and_all_unresolved_reservations(self):
        plan,recorder,config=self.case(cost_only=True)
        first=self.ledger(config,recorder)
        for index in range(6):
            self.assertEqual(first.reserve(f"prior_{index}", index),(True,"reserved"))
        first.settle("prior_0",{"status":"unavailable","estimated_cost_usd":None})
        self.assertEqual(first.reserve("prior_blocked",6),(False,"study_total_cost_limit"))
        previous_state=first._state()
        previous_guard=first.guard_path.read_bytes()
        approval,binding=deepcopy(recorder._approval),deepcopy(first.binding)
        first.close();recorder.close()
        amendment={"schema_version":CLOUD_BUDGET_AMENDMENT,"plan_sha256":plan["plan_sha256"],"round_number":3,
            "base_approved_usd":1.2,"approved_calls":None,"effective_max_usd":2.8,
            "approved_cumulative_usd":3,"prior_study_estimated_usd":.2,"explicit_user_approval":True,
            "source_upload_approved":True,"approval_verbatim":"Synthetic approval only"}
        for changes in ({"round_number":2},{"approved_calls":99},{"effective_max_usd":2.9}):
            with self.assertRaises(PermissionError):
                ABCStudyRecorder(plan["plan"],cloud_authorization=approval,cloud_budget_round_number=3,
                    cloud_budget_amendment={**amendment,**changes})
        with ABCStudyRecorder(plan["plan"],cloud_authorization=approval,cloud_budget_amendment=amendment,
                              cloud_budget_round_number=3) as amended:
            with self.assertRaises(ValueError):
                StudyBudgetLedger(config,amended)
            raised=deepcopy(config)
            raised.hourly_cost_limit_usd=raised.daily_cost_limit_usd=2.8
            second=self.ledger(raised,amended)
            self.assertEqual(second.binding,binding)
            self.assertEqual(second._state(),previous_state)
            self.assertEqual(second.guard_path.read_bytes(),previous_guard)
            self.assertAlmostEqual(second.snapshot(10**9)["total_cost_usd"],1.2)
            self.assertEqual(second.reserve("amended_1",10**9),(True,"reserved"))
            self.assertEqual(second.snapshot(10**9)["study_total_caps"],{"max_calls":None,"max_usd":2.8})
            self.assertAlmostEqual(second.snapshot(10**9)["total_cost_usd"],1.4)
            second.close()
            reopened=self.ledger(raised,amended)
            self.assertEqual(reopened.binding,binding)
            self.assertEqual(reopened._state()["rows"][1:],previous_state["rows"])
            reopened.close()
        with ABCStudyRecorder(plan["plan"],cloud_authorization=approval) as original:
            strict=self.ledger(config,original)
            self.assertEqual(strict.reserve("back_to_base_cap",10**9),(False,"study_total_cost_limit"))
            self.assertEqual(strict.snapshot(0)["total_calls"],7)
            strict.close()
        self.assertEqual(sum(row.get("note_type")==CLOUD_BUDGET_AMENDMENT for row in read_records(plan["plan"])),1)

    def test_cost_only_large_guard_does_not_add_an_implicit_thousands_of_calls_limit(self):
        _,recorder,config=self.case(cost_only=True);ledger=self.ledger(config,recorder)
        # Materialize valid synthetic accounting rows directly to test guard
        # capacity, not 6000 real requests or 6000 quadratic/fsync operations.
        entries=[('synthetic_capacity_'+str(i)+'_'+'r'*170,0.,.000001,0,'reserved')for i in range(6000)]
        ledger.db.executemany('INSERT INTO requests VALUES (?,?,?,?,?)',entries)
        ledger.db.executemany('INSERT INTO study_budget_reservations VALUES (?,?)',[(row[0],row[2])for row in entries])
        ledger.db.commit();ledger._write_guard(ledger._state())
        self.assertGreater(ledger.guard_path.stat().st_size,1024*1024)
        self.assertEqual(ledger.snapshot(10**12)['integrity_guard'],'verified')
        self.assertEqual(ledger.reserve('synthetic_next_after_6000',10**12),(True,'reserved'))
        self.assertEqual(ledger.snapshot(10**12)['total_calls'],6001)

    def ledger(self,config,recorder):
        value=StudyBudgetLedger(config,recorder);self.addCleanup(value.close);return value

    def test_one_total_allowance_survives_reopen_rounds_hours_and_days(self):
        plan,recorder,config=self.case();first=self.ledger(config,recorder)
        self.assertIsInstance(first,AbsoluteExperimentBudgetLedger)
        for n in range(3):self.assertEqual(first.reserve('round1_'+str(n),n), (True,'reserved'))
        first.close();second=self.ledger(config,recorder)
        for n in range(3):self.assertEqual(second.reserve('round2_'+str(n),10**8+n),(True,'reserved'))
        self.assertEqual(second.reserve('round3',10**12),(False,'study_total_call_limit'))
        state=second.snapshot(10**12);self.assertEqual(state['total_calls'],6);self.assertAlmostEqual(state['total_cost_usd'],1.2)
        self.assertEqual(state['window_policy'],'entire_experiment_no_time_reset')
        self.assertEqual(state['integrity_guard'],'verified')
        self.assertEqual(sum(r.get('note_type')=='study_budget_initialized_v1'for r in read_records(plan['plan'])),1)

    def test_unknown_timeout_keeps_upper_reservation_and_known_cost_can_settle_once(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        self.assertTrue(ledger.reserve('timeout',10)[0]);self.assertTrue(ledger.settle('timeout',{'status':'unavailable','estimated_cost_usd':None}))
        self.assertAlmostEqual(ledger.snapshot(10**9)['total_cost_usd'],.2)
        self.assertTrue(ledger.settle('timeout',{'status':'confirmed_candidate','estimated_cost_usd':.03}))
        self.assertTrue(ledger.settle('timeout',{'status':'unavailable','estimated_cost_usd':None}))
        self.assertAlmostEqual(ledger.snapshot(10**9)['total_cost_usd'],.03)
        self.assertFalse(ledger.settle('timeout',{'status':'confirmed_candidate','estimated_cost_usd':0.}))
        self.assertEqual(ledger.snapshot(10**9)['status'],'unavailable')

    def test_total_cost_limit_and_duplicate_ids_do_not_start_another_request(self):
        _,recorder,config=self.case();config.max_request_cost_usd=.5;ledger=self.ledger(config,recorder)
        self.assertTrue(ledger.reserve('r1',0)[0]);self.assertFalse(ledger.reserve('r1',0)[0])
        self.assertTrue(ledger.reserve('r2',10**7)[0])
        self.assertEqual(ledger.reserve('r3',10**12),(False,'study_total_cost_limit'))
        self.assertFalse(ledger.reserve('bad',10**12,reservation=1.0)[0])
        self.assertEqual(ledger.snapshot(0)['total_calls'],2)

    def test_missing_database_guard_or_both_cannot_reset_initialized_allowance(self):
        for missing in('database','guard','both'):
            with self.subTest(missing=missing):
                _,recorder,config=self.case(missing);ledger=self.ledger(config,recorder)
                self.assertTrue(ledger.reserve('charged_or_unknown',0)[0]);database=ledger.path;guard=ledger.guard_path;ledger.close()
                if missing in('database','both'):database.unlink()
                if missing in('guard','both'):guard.unlink()
                with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)
                if missing in('database','both'):self.assertFalse(database.exists())

    def test_missing_guard_before_any_request_still_fails_closed_from_init_marker(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder);guard=ledger.guard_path;ledger.close();guard.unlink()
        with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)

    def test_rows_erased_or_sqlite_metadata_changed_are_detected(self):
        for operation in('clear','metadata'):
            _,recorder,config=self.case(operation);ledger=self.ledger(config,recorder)
            self.assertTrue(ledger.reserve('r1',1)[0]);ledger.close()
            connection=sqlite3.connect(config.budget_path)
            if operation=='clear':
                connection.execute('DELETE FROM requests');connection.execute('DELETE FROM study_budget_reservations')
            else:connection.execute('UPDATE study_budget_meta SET binding=?',('{}',))
            connection.commit();connection.close()
            with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)

    def test_even_joint_guard_row_rollback_cannot_erase_audited_request_ids(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        empty=ledger.guard_path.read_bytes();self.assertTrue(ledger.reserve('r1',1)[0]);ledger.close()
        connection=sqlite3.connect(config.budget_path);connection.execute('DELETE FROM requests');connection.execute('DELETE FROM study_budget_reservations');connection.commit();connection.close()
        ledger.guard_path.write_bytes(empty)
        with self.assertRaisesRegex(ValueError,'Recorded study API requests'):StudyBudgetLedger(config,recorder)

    def test_actual_api_history_must_be_covered_by_sqlite(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder);ledger.close()
        recorder.record_event('C','api_request',request_id='not_in_database',reserved_usd=.2)
        with self.assertRaisesRegex(ValueError,'Recorded study API requests'):StudyBudgetLedger(config,recorder)

    def test_plan_copy_foreign_guard_path_caps_and_configuration_changes_are_rejected(self):
        plan,recorder,config=self.case();ledger=self.ledger(config,recorder);ledger.close()
        copied=self.root/'copied';copied.mkdir();(copied/'plan.json').write_bytes(Path(plan['plan']).read_bytes())
        fake=SimpleNamespace(plan_path=copied/'plan.json',plan=recorder.plan,cloud_allowed=True,_approval=recorder._approval)
        with self.assertRaises(ValueError):StudyBudgetLedger(config,fake)
        altered=deepcopy(config);altered.budget_path=str(self.root/'other.sqlite3')
        with self.assertRaises(ValueError):StudyBudgetLedger(altered,recorder)
        changed=deepcopy(config);changed.hourly_call_limit=7
        with self.assertRaises(ValueError):StudyBudgetLedger(changed,recorder)
        plan2,recorder2,config2=self.case('another')
        Path(config2.budget_path).parent.mkdir(parents=True,exist_ok=True)
        Path(config2.budget_path).write_bytes(Path(config.budget_path).read_bytes())
        Path(config2.budget_path+'.guard.json').write_bytes(Path(config.budget_path+'.guard.json').read_bytes())
        with self.assertRaises(ValueError):StudyBudgetLedger(config2,recorder2)

    def test_guard_write_failure_cannot_return_charging_permission_or_reset_after_restart(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        with patch.object(ledger,'_write_guard',side_effect=OSError('synthetic disk failure')):
            self.assertEqual(ledger.reserve('never_permitted',0),(False,'study_budget_integrity_unavailable'))
        self.assertEqual(ledger.snapshot(0)['status'],'unavailable');ledger.close()
        with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)

    def test_original_guard_write_diagnostic_survives_later_wrappers_without_exception_text(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        with patch.object(ledger,'_write_guard',side_effect=PermissionError('PRIVATE_PAYLOAD_MUST_NOT_APPEAR')):
            self.assertFalse(ledger.reserve('not_permitted',0)[0])
        first=ledger.snapshot(0);self.assertFalse(ledger.reserve('still_not_permitted',1)[0]);second=ledger.snapshot(2)
        self.assertEqual(first['failure_operation'],'reserve');self.assertEqual(first['failure_stage'],'write_guard')
        self.assertEqual(first['failure_exception_type'],'PermissionError');self.assertEqual(first['failure_reason_code'],'permission_denied')
        self.assertEqual(second['error_code'],'PermissionError');self.assertFalse(second['automatic_retry_permitted'])
        self.assertEqual(first['failure_reason_code'],second['failure_reason_code'])
        events=[r for r in read_records(recorder.plan_path)if r.get('note_type')=='study_budget_integrity_failure_v1']
        self.assertEqual(len(events),1);self.assertNotIn('PRIVATE_PAYLOAD_MUST_NOT_APPEAR',json.dumps(events)+json.dumps(second))

    def test_file_identity_change_is_distinguished_from_guard_or_row_mismatch(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        with patch.object(ledger,'_identity',return_value=('different_device','different_file')):
            self.assertFalse(ledger.reserve('blocked_identity',0)[0])
        result=ledger.snapshot(0)
        self.assertEqual(result['failure_stage'],'verify')
        self.assertEqual(result['failure_verification_stage'],'database_file_identity')
        self.assertEqual(result['failure_reason_code'],'database_file_identity_changed')
        self.assertEqual(ledger.db.execute('select count(*) from requests').fetchone()[0],0)

    def test_guard_and_durable_state_mismatch_keeps_specific_reason_and_all_amounts(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        self.assertTrue(ledger.reserve('unknown_hold',0)[0]);ledger._write_guard({'rows':[],'high_water_request_count':0,'high_water_reserved_usd':0})
        self.assertFalse(ledger.reserve('blocked_guard',1)[0]);result=ledger.snapshot(1)
        self.assertEqual(result['failure_reason_code'],'guard_durable_state_mismatch')
        self.assertEqual(result['failure_verification_stage'],'guard_and_durable_rows_comparison')
        self.assertEqual(ledger.db.execute('select cost,actual_known from requests').fetchall(),[(.2,0)])

    def test_busy_before_reservation_stays_blocked_but_verified_explicit_reopen_preserves_hold(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder)
        self.assertTrue(ledger.reserve('prior_unknown',0)[0]);guard=ledger.guard_path.read_bytes()
        blocker=sqlite3.connect(config.budget_path,timeout=0)
        try:
            blocker.execute('BEGIN IMMEDIATE')
            self.assertFalse(ledger.reserve('never_reserved_or_sent',1)[0])
        finally:blocker.rollback();blocker.close()
        result=ledger.snapshot(2)
        self.assertEqual(result['failure_stage'],'begin_transaction')
        self.assertEqual(result['failure_reason_code'],'sqlite_busy_or_locked')
        self.assertEqual(result['failure_exception_type'],'OperationalError')
        self.assertFalse(ledger.reserve('no_automatic_retry',3)[0]);self.assertEqual(ledger.guard_path.read_bytes(),guard)
        ledger.close();reopened=self.ledger(config,recorder)
        self.assertEqual(reopened.snapshot(3)['total_calls'],1);self.assertAlmostEqual(reopened.snapshot(3)['total_cost_usd'],.2)
        self.assertTrue(reopened.reserve('explicit_verified_reopen',4)[0]);self.assertEqual(reopened.snapshot(4)['total_calls'],2)
        self.assertEqual(sum(r.get('note_type')=='study_budget_initialized_v1'for r in read_records(recorder.plan_path)),1)

    def test_audit_sync_failure_never_creates_permission_or_silently_reinitializes(self):
        _,recorder,config=self.case()
        with patch('data_collection.Camera.camera_ai_value_budget.os.fsync',side_effect=OSError('synthetic audit disk failure')):
            with self.assertRaises(OSError):StudyBudgetLedger(config,recorder)
        self.assertFalse(Path(config.budget_path).exists())
        with self.assertRaises(ValueError):StudyBudgetLedger(config,recorder)

    def test_guard_missing_during_runtime_blocks_before_another_reservation(self):
        _,recorder,config=self.case();ledger=self.ledger(config,recorder);ledger.guard_path.unlink()
        self.assertEqual(ledger.reserve('blocked',0),(False,'study_budget_integrity_unavailable'))
        self.assertEqual(ledger.db.execute('SELECT COUNT(*) FROM requests').fetchone()[0],0)

    def test_installer_checks_approval_before_touching_provider_or_keys(self):
        _,recorder,config=self.case(approved=False)
        class Forbidden:
            @property
            def engine(self):raise AssertionError('Provider must not be inspected')
        with patch('os.environ.get',side_effect=AssertionError('No credentials')):
            with self.assertRaises(PermissionError):install_study_budget(Forbidden(),recorder)
        self.assertFalse(Path(config.budget_path).exists())

    def test_installer_replaces_only_empty_ordinary_ledger_and_blocks_failed_install(self):
        _,recorder,config=self.case();ordinary=BudgetLedger(config,is_mock=False)
        engine=SimpleNamespace(config=config,provider=SimpleNamespace(is_mock=False),_futures={},_ledger=ordinary)
        runtime=SimpleNamespace(args=SimpleNamespace(ai_verification='openai',allow_cloud_vision=True),engine=engine)
        with patch('os.environ.get',side_effect=AssertionError('No key lookup')):ledger=install_study_budget(runtime,recorder)
        self.addCleanup(ledger.close);self.assertIs(engine._ledger,ledger);self.assertTrue(ledger.reserve('r1',0)[0])
        ledger.close();ledger.guard_path.unlink()
        with self.assertRaises(ValueError):install_study_budget(runtime,recorder)
        self.assertEqual(engine._ledger.reserve('forbidden',0),(False,'study_budget_installation_failed_closed'))


if __name__=='__main__':unittest.main()
