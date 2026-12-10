"""Read-only, rate-limited metrics for this Python process and its descendants.

No files, command lines, application names or system-wide process inventory are
read. No background thread, device, network or persistence is started here.
CPU is psutil's single-logical-core scale: multi-threaded work can exceed 100%.
Summed RSS may count shared memory pages once per process; it is not private RAM.
"""
from datetime import datetime,timezone
import math
import os
import threading
import time


VERSION="camera_runtime_resource_metrics_v1"


def _stamp():return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")
def _number(value):return type(value)in(int,float)and math.isfinite(value)


class RuntimeResourceSampler:
    """Call sample() in the existing loop; serialize only sampled=True records.

    process_factory(pid) is injectable for tests; the default is psutil.Process.
    Sampling intervals must be >=1 second. A first/new process gets CPU warmup,
    never a measured zero. Process identities include create_time to reject PID
    reuse; metrics for missing/denied children remain partial, not assumed zero.
    """
    def __init__(self,*,clock=time.monotonic,process_factory=None,interval_seconds=1.,maximum_processes=256):
        if not callable(clock):raise TypeError("A monotonic clock is required")
        if not _number(interval_seconds)or not 1<=interval_seconds<=3600:raise ValueError("Sampling interval must be between 1 and 3600 seconds")
        if type(maximum_processes)is not int or not 1<=maximum_processes<=4096:raise ValueError("Bounded process count required")
        self.clock=clock;self.interval_seconds=float(interval_seconds);self.maximum_processes=maximum_processes
        self._pid=os.getpid();self._last_sample=None;self._root=None;self._processes={};self._unavailable=None
        self._sample_lock=threading.Lock()
        if process_factory is None:
            try:
                import psutil
            except ImportError:self._unavailable="psutil_not_installed"
            else:process_factory=psutil.Process
        elif not callable(process_factory):raise TypeError("A process factory must be callable")
        self._factory=process_factory

    def _base(self,now,interval):
        return {"schema_version":VERSION,"timestamp_utc":_stamp(),"monotonic_seconds":now,
            "requested_interval_seconds":self.interval_seconds,"actual_interval_seconds":interval,
            "scope":"current_python_process_and_its_own_descendants","root_pid":self._pid,
            "cpu_scale":"one_logical_core_100_percent; multi_core_process_or_tree_may_exceed_100",
            "rss_semantics":"sum_of_process_RSS; shared_pages_may_be_counted_more_than_once",
            "persistent_data_written":False,"command_lines_read":False,"application_names_read":False}

    def _process(self,candidate,is_root,now):
        errors=[];identity=None
        pid=getattr(candidate,"pid",None)
        if type(pid)is not int or pid<=0:raise ValueError("Invalid process identity")
        created=None
        try:
            created=candidate.create_time()
            if not _number(created)or created<0:raise ValueError("Invalid process creation time")
            identity=(pid,float(created))
        except Exception as error:
            created=None;errors.append({"metric":"identity","error_type":type(error).__name__})
        state=self._processes.get(identity)if identity is not None else None
        if state is None:state={"process":candidate,"baseline_at":None}
        process=state["process"];previous=state["baseline_at"]
        cpu=None;cpu_interval=None;cpu_status="UNAVAILABLE"
        if identity is not None:
            try:
                value=process.cpu_percent(interval=None)
                if not _number(value)or value<0:raise ValueError("Invalid process CPU percentage")
                state["baseline_at"]=now
                if previous is None:cpu_status="WARMUP"
                elif now>previous:cpu=float(value);cpu_interval=now-previous;cpu_status="MEASURED"
                else:cpu_status="WARMUP"
            except Exception as error:
                state["baseline_at"]=None;errors.append({"metric":"cpu","error_type":type(error).__name__})
        rss=None;threads=None
        try:
            value=process.memory_info().rss
            if type(value)is not int or value<0:raise ValueError("Invalid process RSS")
            rss=value
        except Exception as error:errors.append({"metric":"rss","error_type":type(error).__name__})
        try:
            value=process.num_threads()
            if type(value)is not int or value<0:raise ValueError("Invalid process thread count")
            threads=value
        except Exception as error:errors.append({"metric":"threads","error_type":type(error).__name__})
        return {"pid":pid,"is_root":is_root,"process_create_time_epoch_seconds":created,
            "cpu_percent":cpu,"cpu_status":cpu_status,"cpu_measurement_interval_seconds":cpu_interval,
            "rss_bytes":rss,"thread_count":threads,"errors":errors},identity,state

    def sample(self):
        """Return JSON-safe metadata only; NOT_DUE records need not be persisted."""
        with self._sample_lock:return self._sample()

    def _sample(self):
        now=self.clock()
        if not _number(now):
            return {**self._base(None,None),"status":"UNAVAILABLE","reason":"invalid_monotonic_clock","sampled":False}
        now=float(now);interval=None if self._last_sample is None else now-self._last_sample
        reset=interval is not None and interval<0
        if reset:self._processes.clear();interval=None
        if interval is not None and interval<self.interval_seconds:
            return {**self._base(now,interval),"status":"NOT_DUE","sampled":False}
        self._last_sample=now;base={**self._base(now,interval),"sampled":True,"clock_reset":reset}
        if self._unavailable:
            return {**base,"status":"UNAVAILABLE","reason":self._unavailable,"cpu_percent":None,
                "rss_bytes":None,"thread_count":None,"processes":[]}
        if self._root is None:
            try:self._root=self._factory(self._pid)
            except Exception as error:
                return {**base,"status":"UNAVAILABLE","reason":"current_process_unavailable",
                    "error_type":type(error).__name__,"cpu_percent":None,"rss_bytes":None,"thread_count":None,"processes":[]}
        discovery_errors=[];complete=True
        try:children=list(self._root.children(recursive=True))
        except Exception as error:
            children=[];complete=False;discovery_errors.append({"metric":"children","error_type":type(error).__name__})
        truncated=len(children)+1>self.maximum_processes
        if truncated:complete=False
        candidates=[(self._root,True)]+[(child,False)for child in children[:self.maximum_processes-1]]
        rows=[];retained={};seen=set()
        for candidate,is_root in candidates:
            try:
                pid=getattr(candidate,"pid",None)
                if pid in seen:continue
                seen.add(pid)
                row,identity,state=self._process(candidate,is_root,now);rows.append(row)
                if identity is not None:retained[identity]=state
            except Exception as error:
                complete=False;discovery_errors.append({"metric":"process","error_type":type(error).__name__})
        self._processes=retained
        cpu_values=[row["cpu_percent"]for row in rows if row["cpu_percent"]is not None]
        rss_values=[row["rss_bytes"]for row in rows if row["rss_bytes"]is not None]
        thread_values=[row["thread_count"]for row in rows if row["thread_count"]is not None]
        measured_cpu=sum(cpu_values)if cpu_values else None
        if measured_cpu is not None and not _number(measured_cpu):measured_cpu=None
        cpu_complete=complete and bool(rows)and len(cpu_values)==len(rows)and measured_cpu is not None
        rss_complete=complete and bool(rows)and len(rss_values)==len(rows)
        thread_complete=complete and bool(rows)and len(thread_values)==len(rows)
        warmup=sum(row["cpu_status"]=="WARMUP"for row in rows)
        status="OK"if cpu_complete and rss_complete and thread_complete else"WARMING_UP"if (
            complete and bool(rows)and warmup==len(rows)and rss_complete and thread_complete)else"PARTIAL"
        return {**base,"status":status,"process_count_observed":len(rows),"process_tree_enumeration_complete":complete,
            "process_limit_reached":truncated,"discovery_errors":discovery_errors,"processes":rows,
            "cpu_percent":measured_cpu if cpu_complete else None,
            "cpu_percent_measured_sum":measured_cpu,"cpu_complete":cpu_complete,
            "cpu_warmup_processes":warmup,"cpu_unavailable_processes":sum(row["cpu_status"]=="UNAVAILABLE"for row in rows),
            "rss_bytes":sum(rss_values)if rss_complete else None,"rss_bytes_observed_sum":sum(rss_values)if rss_values else None,
            "rss_complete":rss_complete,"thread_count":sum(thread_values)if thread_complete else None,
            "thread_count_observed_sum":sum(thread_values)if thread_values else None,"thread_count_complete":thread_complete}
