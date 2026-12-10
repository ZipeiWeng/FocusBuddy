"""Synthetic process objects only: no process scan, devices, network, files or training."""
import builtins
from datetime import datetime
import json
import math
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from data_collection.Camera.runtime_resource_metrics import RuntimeResourceSampler


class Process:
    def __init__(self,pid,*,created=10.,cpu=(0.,20.,30.),rss=100,threads=2):
        self.pid=pid;self.created=created;self.values=list(cpu);self.rss=rss;self.threads=threads;self.descendants=[]
        self.cpu_calls=0;self.children_calls=0;self.memory_calls=0;self.thread_calls=0
    def create_time(self):
        if isinstance(self.created,Exception):raise self.created
        return self.created
    def cpu_percent(self,interval=None):
        assert interval is None
        self.cpu_calls+=1
        value=self.values.pop(0)if len(self.values)>1 else self.values[0]
        if isinstance(value,Exception):raise value
        return value
    def memory_info(self):
        self.memory_calls+=1
        if isinstance(self.rss,Exception):raise self.rss
        return SimpleNamespace(rss=self.rss)
    def num_threads(self):
        self.thread_calls+=1
        if isinstance(self.threads,Exception):raise self.threads
        return self.threads
    def children(self,recursive=False):
        assert recursive is True
        self.children_calls+=1
        if isinstance(self.descendants,Exception):raise self.descendants
        return self.descendants
    def cmdline(self):raise AssertionError("Command lines are private")
    def name(self):raise AssertionError("Application names are private")
    def open_files(self):raise AssertionError("File inventory is private")


class ResourceSamplerTests(unittest.TestCase):
    def setUp(self):self.now=0.;self.root=Process(os.getpid());self.factory=Mock(return_value=self.root)
    def sampler(self,**options):
        return RuntimeResourceSampler(clock=lambda:self.now,process_factory=self.factory,**options)
    def strict_json(self,value):
        encoded=json.dumps(value,allow_nan=False);self.assertEqual(json.loads(encoded),value)
        self.assertTrue(value["timestamp_utc"].endswith("Z"));datetime.fromisoformat(value["timestamp_utc"].replace("Z","+00:00"))
        return encoded

    def test_constructor_is_lazy_and_first_cpu_is_warmup_not_measured_zero(self):
        sampler=self.sampler();self.factory.assert_not_called()
        with patch("builtins.open",side_effect=AssertionError("No persistence")):
            result=sampler.sample()
        self.factory.assert_called_once_with(os.getpid())
        self.assertEqual(result["status"],"WARMING_UP");self.assertTrue(result["sampled"])
        self.assertIsNone(result["cpu_percent"]);self.assertIsNone(result["cpu_percent_measured_sum"])
        self.assertIsNone(result["actual_interval_seconds"]);self.assertEqual(result["rss_bytes"],100)
        self.assertEqual(result["thread_count"],2);self.assertEqual(result["processes"][0]["cpu_status"],"WARMUP")
        self.assertFalse(result["persistent_data_written"]);self.strict_json(result)

    def test_rate_limit_makes_no_extra_process_calls_and_records_actual_interval(self):
        sampler=self.sampler(interval_seconds=2.);sampler.sample()
        for moment in(.1,.9,1.999):
            self.now=moment;result=sampler.sample();self.assertEqual(result["status"],"NOT_DUE")
            self.assertFalse(result["sampled"]);self.strict_json(result)
        self.assertEqual(self.root.cpu_calls,1);self.assertEqual(self.root.children_calls,1)
        self.now=2.75;result=sampler.sample()
        self.assertEqual(result["status"],"OK");self.assertEqual(result["actual_interval_seconds"],2.75)
        self.assertEqual(result["cpu_percent"],20.);self.assertEqual(result["processes"][0]["cpu_measurement_interval_seconds"],2.75)

    def test_cpu_can_exceed_100_and_rss_is_explicit_process_sum(self):
        self.root.values=[0.,220.];child=Process(70001,cpu=(0.,150.),rss=60,threads=3);self.root.descendants=[child]
        sampler=self.sampler();sampler.sample();self.now=1.;result=sampler.sample()
        self.assertEqual(result["cpu_percent"],370.);self.assertEqual(result["rss_bytes"],160)
        self.assertEqual(result["thread_count"],5);self.assertEqual(result["process_count_observed"],2)
        self.assertIn("100",result["cpu_scale"]);self.assertIn("shared_pages",result["rss_semantics"])
        self.assertTrue(result["cpu_complete"]);self.strict_json(result)

    def test_new_child_has_its_own_warmup_and_cached_process_cpu_baseline_is_preserved(self):
        sampler=self.sampler();sampler.sample();child=Process(70001,cpu=(999.,12.),rss=40)
        self.root.descendants=[child];self.now=1.;result=sampler.sample()
        self.assertEqual(result["status"],"PARTIAL");self.assertIsNone(result["cpu_percent"])
        self.assertEqual(result["cpu_percent_measured_sum"],20.);self.assertEqual(result["cpu_warmup_processes"],1)
        self.assertEqual(result["rss_bytes"],140)
        fresh_handle=Process(70001,created=10.,cpu=(888.,999.));self.root.descendants=[fresh_handle]
        self.now=2.;result=sampler.sample()
        self.assertEqual(result["cpu_percent"],42.);self.assertEqual(child.cpu_calls,2)
        self.assertEqual(fresh_handle.cpu_calls,0);self.assertEqual(result["processes"][1]["cpu_percent"],12.)

    def test_pid_reuse_cannot_reuse_the_prior_process_baseline(self):
        old=Process(70001,created=10.,cpu=(0.,45.));self.root.descendants=[old]
        sampler=self.sampler();sampler.sample();self.now=1.;sampler.sample()
        replacement=Process(70001,created=20.,cpu=(999.,15.));self.root.descendants=[replacement]
        self.now=2.;result=sampler.sample();self.assertIsNone(result["cpu_percent"])
        self.assertEqual(result["processes"][1]["cpu_status"],"WARMUP")
        self.assertEqual(old.cpu_calls,2);self.now=3.;result=sampler.sample()
        self.assertEqual(result["processes"][1]["cpu_percent"],15.)

    def test_departed_child_is_not_measured_or_kept_as_owned(self):
        child=Process(70001);self.root.descendants=[child];sampler=self.sampler();sampler.sample()
        self.root.descendants=[];self.now=1.;result=sampler.sample()
        self.assertEqual(result["process_count_observed"],1);self.assertEqual(child.cpu_calls,1)
        self.assertEqual(len(sampler._processes),1)
        self.root.descendants=[child];self.now=2.;result=sampler.sample()
        self.assertEqual(result["processes"][1]["cpu_status"],"WARMUP")

    def test_tree_discovery_denied_means_partial_not_zero_children_and_hides_exception_details(self):
        sampler=self.sampler();sampler.sample();self.now=1.
        self.root.descendants=PermissionError("PRIVATE command line and filename")
        result=sampler.sample();self.assertEqual(result["status"],"PARTIAL")
        self.assertFalse(result["process_tree_enumeration_complete"]);self.assertIsNone(result["rss_bytes"])
        self.assertIsNone(result["cpu_percent"]);self.assertEqual(result["rss_bytes_observed_sum"],100)
        encoded=self.strict_json(result);self.assertNotIn("PRIVATE",encoded);self.assertNotIn("filename",encoded)

    def test_child_access_denied_or_exit_never_becomes_measured_zero(self):
        child=Process(70001,cpu=(ProcessLookupError("terminated"),),rss=PermissionError("private"))
        self.root.descendants=[child];result=self.sampler().sample()
        self.assertEqual(result["status"],"PARTIAL");self.assertIsNone(result["rss_bytes"])
        self.assertIsNone(result["cpu_percent"]);self.assertEqual(result["cpu_unavailable_processes"],1)
        self.assertEqual(result["processes"][1]["cpu_status"],"UNAVAILABLE");self.strict_json(result)

    def test_transient_cpu_error_requires_new_warmup_before_valid_measurement(self):
        self.root.values=[0.,PermissionError("denied"),99.,35.];sampler=self.sampler();sampler.sample()
        self.now=1.;result=sampler.sample();self.assertEqual(result["processes"][0]["cpu_status"],"UNAVAILABLE")
        self.now=2.;result=sampler.sample();self.assertEqual(result["processes"][0]["cpu_status"],"WARMUP")
        self.now=3.;result=sampler.sample();self.assertEqual(result["cpu_percent"],35.)
        self.assertEqual(result["processes"][0]["cpu_measurement_interval_seconds"],1.)

    def test_missing_psutil_reports_unavailable_without_fake_metrics(self):
        original=builtins.__import__
        def import_without_psutil(name,*args,**options):
            if name=="psutil":raise ImportError("not installed")
            return original(name,*args,**options)
        with patch("builtins.__import__",side_effect=import_without_psutil):
            sampler=RuntimeResourceSampler(clock=lambda:self.now)
        result=sampler.sample();self.assertEqual(result["status"],"UNAVAILABLE")
        self.assertEqual(result["reason"],"psutil_not_installed");self.assertIsNone(result["rss_bytes"])
        self.assertIsNone(result["cpu_percent"]);self.strict_json(result)
        self.now=.5;self.assertEqual(sampler.sample()["status"],"NOT_DUE")

    def test_process_factory_failure_can_recover_and_does_not_reveal_error_message(self):
        self.factory.side_effect=[OSError("SECRET file path"),self.root];sampler=self.sampler()
        result=sampler.sample();self.assertEqual(result["status"],"UNAVAILABLE")
        self.assertNotIn("SECRET",self.strict_json(result));self.now=1.
        result=sampler.sample();self.assertEqual(result["status"],"WARMING_UP")

    def test_nonfinite_or_invalid_metrics_are_null_and_remain_strict_json_safe(self):
        self.root.created=float("nan");self.root.rss=-1;self.root.threads=float("inf")
        result=self.sampler().sample();self.assertEqual(result["status"],"PARTIAL");self.strict_json(result)
        self.assertIsNone(result["processes"][0]["process_create_time_epoch_seconds"])
        self.assertIsNone(result["rss_bytes"]);self.assertIsNone(result["thread_count"])
        self.root.created=10.;self.root.values=[0.,float("inf")];self.root.rss=100;self.root.threads=2
        sampler=self.sampler();sampler.sample();self.now=1.;result=sampler.sample();self.strict_json(result)
        self.assertIsNone(result["cpu_percent"])

    def test_cpu_sum_overflow_does_not_produce_json_infinity(self):
        self.root.values=[0.,1e308];self.root.descendants=[Process(70001,cpu=(0.,1e308))]
        sampler=self.sampler();sampler.sample();self.now=1.;result=sampler.sample()
        self.assertEqual(result["status"],"PARTIAL");self.assertIsNone(result["cpu_percent"]);self.strict_json(result)

    def test_sampling_frequency_bounds_and_invalid_clock_are_explicit(self):
        for interval in(.5,0,True,float("nan"),float("inf"),"1",3601):
            with self.assertRaises(ValueError):self.sampler(interval_seconds=interval)
        for bound in(0,True,5000):
            with self.assertRaises(ValueError):self.sampler(maximum_processes=bound)
        self.now=float("inf");result=self.sampler().sample()
        self.assertEqual(result["reason"],"invalid_monotonic_clock");self.assertFalse(result["sampled"]);self.strict_json(result)

    def test_clock_reset_discards_cpu_baselines_instead_of_reporting_negative_intervals(self):
        sampler=self.sampler();sampler.sample();self.now=2.;sampler.sample()
        self.now=1.;result=sampler.sample();self.assertTrue(result["clock_reset"])
        self.assertIsNone(result["actual_interval_seconds"]);self.assertEqual(result["status"],"WARMING_UP")
        self.assertIsNone(result["cpu_percent"])

    def test_bounded_tree_is_partial_and_does_not_query_unselected_child_metrics(self):
        first=Process(70001);second=Process(70002);self.root.descendants=[first,second]
        result=self.sampler(maximum_processes=2).sample()
        self.assertEqual(result["process_count_observed"],2);self.assertTrue(result["process_limit_reached"])
        self.assertFalse(result["process_tree_enumeration_complete"]);self.assertEqual(result["status"],"PARTIAL")
        self.assertEqual(second.cpu_calls,0);self.assertEqual(second.memory_calls,0)

    def test_duplicate_child_handles_are_not_counted_twice(self):
        child=Process(70001);self.root.descendants=[child,child,self.root]
        result=self.sampler().sample();self.assertEqual(result["process_count_observed"],2)
        self.assertEqual(result["rss_bytes"],200);self.assertEqual(child.cpu_calls,1);self.assertEqual(self.root.cpu_calls,1)


if __name__=="__main__":unittest.main()
