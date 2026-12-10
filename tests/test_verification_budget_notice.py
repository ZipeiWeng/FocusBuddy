"""Pure metadata budget notices: no ledger, API, disk writes or audio."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from data_collection.Camera.verification_budget_notice import BudgetNoticeTracker


LIMITS=dict(hourly_usd=.5,daily_usd=2.,hourly_calls=4,daily_calls=12,max_request_usd=.02)


def verification(**budget):
    return {"stats":{"budget":{"status":"available","is_mock":False,"hour_calls":1,"day_calls":1,
        "hour_cost_usd":.1,"day_cost_usd":.1,"costs_include_unknown_usage_reservations":True,**budget}},"events":[]}


class BudgetNoticeTests(unittest.TestCase):
    def test_proactively_reports_cost_without_waiting_for_rejection_and_deduplicates(self):
        tracker=BudgetNoticeTracker(LIMITS);item=verification(hour_cost_usd=.5)
        before=deepcopy(item);notice=tracker.update(item)
        self.assertEqual(notice["kind"],"cost_limit");self.assertEqual(notice["reason"],"hourly_cost_limit")
        self.assertTrue(notice["notify"]);self.assertTrue(notice["changed"])
        self.assertIn("估算及预留",notice["message_zh"]);self.assertNotIn("已花",notice["message_zh"])
        self.assertFalse(tracker.update(item)["notify"]);self.assertEqual(item,before)
    def test_call_limits_are_not_mislabelled_as_spent_money(self):
        notice=BudgetNoticeTracker(LIMITS).update(verification(hour_calls=4))
        self.assertEqual(notice["kind"],"call_limit");self.assertIn("调用次数",notice["message_zh"])
        self.assertNotIn("费用",notice["message_zh"])
        self.assertEqual(BudgetNoticeTracker(LIMITS).update(verification(day_calls=12))["reason"],"daily_call_limit")

    def test_cost_only_budget_counts_calls_without_blocking_on_count(self):
        tracker = BudgetNoticeTracker({
            **LIMITS, "hourly_calls": None, "daily_calls": None, "daily_usd": .5,
        })
        totals = {"hour_calls": 100, "day_calls": 100, "window_policy": "entire_experiment_no_time_reset"}
        ready = tracker.update(verification(**totals))
        self.assertEqual(ready["state"], "ready")
        self.assertEqual(ready["snapshot"]["day_calls"], 100)
        blocked = tracker.update(verification(**totals, hour_cost_usd=.49, day_cost_usd=.49))
        self.assertEqual(blocked["kind"], "reservation_insufficient")
        self.assertTrue(blocked["notify"])
        self.assertIn("剩余预算不足", blocked["message_zh"])
    def test_budget_remaining_but_reservation_will_not_fit_is_distinct(self):
        notice=BudgetNoticeTracker(LIMITS).update(verification(hour_cost_usd=.49))
        self.assertEqual(notice["kind"],"reservation_insufficient")
        self.assertIn("剩余预算不足以预留下一次请求",notice["message_zh"])
        self.assertNotIn("已达上限",notice["message_zh"])
    def test_rolling_or_settled_reservations_resume_once_then_clear(self):
        tracker=BudgetNoticeTracker(LIMITS);tracker.update(verification(hour_calls=4))
        notice=tracker.update(verification(hour_calls=0,hour_cost_usd=0))
        self.assertEqual(notice["state"],"recovered");self.assertTrue(notice["notify"])
        again=tracker.update(verification(hour_calls=0,hour_cost_usd=0))
        self.assertEqual(again["state"],"ready");self.assertFalse(again["notify"]);self.assertEqual(again["message_zh"],"")
        tracker.update(verification(hour_cost_usd=.49))
        self.assertEqual(tracker.update(verification(hour_cost_usd=.1))["state"],"recovered")
    def test_unknown_usage_is_labelled_reservation_not_actual_bill_and_payload_is_omitted(self):
        value=verification(hour_cost_usd=.5);value["stats"]["budget"]["private_payload"]="DO_NOT_RETURN"
        value["request"]={"api_key":"DO_NOT_RETURN","image":"DO_NOT_RETURN"}
        notice=BudgetNoticeTracker(LIMITS).update(value)
        self.assertTrue(notice["snapshot"]["costs_include_unknown_usage_reservations"])
        self.assertTrue(notice["snapshot"]["costs_are_estimates_and_reservations_not_billing_statement"])
        self.assertNotIn("DO_NOT_RETURN",str(notice))
    def test_mock_and_no_ledger_do_not_claim_real_cost_exhaustion(self):
        tracker=BudgetNoticeTracker(LIMITS)
        self.assertFalse(tracker.update({})["notify"])
        self.assertFalse(tracker.update(verification(is_mock=True,hour_cost_usd=.5))["notify"])
        notice=tracker.update(verification(is_mock=True,hour_calls=4))
        self.assertEqual(notice["kind"],"call_limit");self.assertIn("无实际收费",notice["message_zh"])
    def test_ledger_and_configuration_errors_are_separate(self):
        tracker=BudgetNoticeTracker(LIMITS)
        self.assertEqual(tracker.update(verification(status="unavailable"))["kind"],"ledger_error")
        self.assertFalse(tracker.update({})["notify"])
        self.assertEqual(tracker.update(verification())["state"],"recovered")
        tracker=BudgetNoticeTracker({**LIMITS,"required_reservation_usd":.03})
        notice=tracker.update(verification())
        self.assertEqual(notice["kind"],"configuration_error");self.assertIn("单次",notice["message_zh"])
        self.assertNotIn("费用预算",notice["message_zh"])
        value=verification();value["events"]=[{"event_type":"budget_blocked","reason":"request_cost_upper_bound_unavailable"}]
        self.assertEqual(BudgetNoticeTracker(LIMITS).update(value)["kind"],"configuration_error")
    def test_events_without_totals_do_not_falsely_say_money_was_all_spent(self):
        value={"events":[{"event_type":"budget_blocked","reason":"daily_cost_limit"}]}
        notice=BudgetNoticeTracker(LIMITS).update(value)
        self.assertEqual(notice["kind"],"reservation_insufficient");self.assertIn("不足以预留",notice["message_zh"])
        self.assertNotIn("已达",notice["message_zh"])
    def test_experiment_totals_never_claim_hourly_or_daily_window(self):
        notice=BudgetNoticeTracker(LIMITS).update(verification(hour_calls=4,window_policy="entire_experiment_no_time_reset"))
        self.assertIn("实验总",notice["message_zh"]);self.assertIn("Experiment total",notice["message_en"])
        self.assertNotIn("本小时",notice["message_zh"]);self.assertNotIn("Hourly",notice["message_en"])
        self.assertEqual(notice["snapshot"]["window_policy"],"entire_experiment_no_time_reset")
    def test_runtime_namespace_aliases_and_invalid_numbers(self):
        args=SimpleNamespace(verification_hourly_usd=.5,verification_daily_usd=2,verification_hourly_calls=4,
            verification_daily_calls=12,verification_max_request_usd=.02)
        self.assertEqual(BudgetNoticeTracker(args).update(verification(hour_calls=4))["reason"],"hourly_call_limit")
        for invalid in (-1,True,float("nan")):
            with self.assertRaises(ValueError):BudgetNoticeTracker({**LIMITS,"hourly_usd":invalid})
    def test_standard_api_configuration_reservation_precedes_legacy_provider_config_and_recovers(self):
        tracker=BudgetNoticeTracker(LIMITS);value=verification()
        value["api_configuration"]={"required_reservation_usd":.03,"max_request_usd":.02}
        value["provider_config"]={"required_reservation_usd":.01}
        notice=tracker.update(value)
        self.assertEqual(notice["kind"],"configuration_error")
        self.assertEqual(notice["snapshot"]["required_reservation_usd"],.03)
        value["api_configuration"]["required_reservation_usd"]=.01
        notice=tracker.update(value)
        self.assertEqual(notice["state"],"recovered");self.assertTrue(notice["notify"])
    def test_hourly_cost_exhaustion_precedes_daily_calls_for_rolling_and_experiment_totals(self):
        for policy in ("rolling_hour_day","entire_experiment_no_time_reset"):
            with self.subTest(policy=policy):
                notice=BudgetNoticeTracker(LIMITS).update(verification(hour_cost_usd=.5,day_cost_usd=.6,
                    day_calls=12,window_policy=policy))
                self.assertEqual(notice["kind"],"cost_limit")
                self.assertEqual(notice["reason"],"hourly_cost_limit")
                self.assertTrue(notice["notify"])
                self.assertIn("费用预算",notice["message_zh"])
                if policy=="entire_experiment_no_time_reset":
                    self.assertIn("实验总",notice["message_zh"]);self.assertNotIn("本小时",notice["message_zh"])


if __name__=="__main__":unittest.main()
