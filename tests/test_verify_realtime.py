"""Small deterministic traces for independent delivery clocks, reset gaps and energy accounting."""
from copy import deepcopy
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from verify_realtime import verify


def fixed(n, value):
    return dict(n=n, mean=value, p50=value, p95=value, p99=value, max=value, overflow=0)


def fixture(gap=False):
    trace = []
    for i in range(100):
        release = i*10
        row = dict(run_id="demo", stream=1, epoch=3 if gap and i>45 else 2, i=i, sample=i*160,
                   valid=160, release_ms=release, offered_ms=release, enqueued_ms=release+1,
                   start_ms=release+11, ready_ms=release+15, deadline_ms=release+30,
                   read_begin_ms=release+31, consume_ms=release+31.5, accepted=True, discarded=False,
                   path="cpu-planned", worker=0, service_us=4000, backlog_us=1000, wait_us=1000,
                   exec_us=4000, queue=1, pool_bytes=512, status="enhanced", reason="on_time")
        if gap and 33 <= i <= 45:
            row.update(enqueued_ms=None, start_ms=None, ready_ms=None, path=None,
                       discarded=True, accepted=i!=45, status="fallback" if i<43 else "missing",
                       reason="queue_full" if i==45 else "reset_discard", queue=0, pool_bytes=0)
        trace.append(row)
    k = int(gap)
    observed = 100-13*k
    stats = dict(frames=100, accepted=100-k, enhanced=observed, fallback=10*k, missing=3*k,
                 enhanced_pct=observed, ready_by_deadline=observed, discarded=13*k,
                 read_after_deadline=100, consume_over_1ms=100, consume_over_10ms=0,
                 longest_fallback=10*k, longest_unenhanced=13*k, queue_depth_peak=1,
                 pool_peak_bytes=512, ready_ms=fixed(observed,15), consume_ms=fixed(100,31.5),
                 consume_late_ms=fixed(100,1.5), producer_lag_ms=fixed(100,0),
                 enqueue_to_start_ms=fixed(observed,10), scheduler_wait_ms=fixed(observed,1),
                 execution_ms=fixed(observed,4), resets=k, queue_full=k, max_queued_sampled=1+11*k)
    stream = dict(deepcopy(stats), id=1, epoch=2+k, first_gap_frame=45 if gap else None,
                  queue_peak=12 if gap else 6, trace_dropped=0, output_full=0, stale_discarded=k)
    if gap:
        stream.update(stall_ms=200, stall_observed=True, stall_frame=33, stall_start_ms=343,
                      stall_end_ms=543, first_stable_frame=52, recovery_ms=7)
    stats.update(worst_ready_stream=1, max_stream_p99_ms=15, worst_consume_stream=1,
                 max_stream_consume_p99_ms=31.5, lowest_enhanced_stream=1, min_stream_enhanced_pct=observed)
    report = dict(mode="realtime", backend="cpu-planned", run_id="demo", sessions=1, seconds=1,
                  scenario="gap" if gap else "steady", clock_model="independent_producer_consumer",
                  planned_ticks=100, rate=16000, hop=160, budget_ms=30, capacity=12, cpu_workers=1,
                  quantile_bucket_ms=.01, wall_ms=1025, user_ms=100, system_ms=20,
                  cpu_ms_per_audio_s=120, audio_s=1, trace_enabled=True, trace_rows=100,
                  ready_passed=not gap, gap_observed=gap, recovered=True if gap else None,
                  energy_status="unavailable", energy_scope="process_only", process_energy_nj=None,
                  process_energy_mj_per_audio_s=None, streams=[stream], summary=stats,
                  background=dict(interval_ms=100,planned=10,submitted=10,completed=10,
                                  by_last_deadline=10,steps=80,slices=20,longest_no_progress_ms=110),
                  memory=dict(units="bytes", after_warmup_footprint=1000, end_footprint=1010,
                              growth_after_warmup=10, sampled_peak_footprint=1100,
                              plan_workspace_bytes_per_stream=256, all_plan_workspace_bytes=256,
                              samples=[dict(t_ms=0,footprint=1100)]))
    return report, trace


class Realtime(unittest.TestCase):
    def test_precise_clock_and_fixed_worker_comparison(self):
        d,trace=fixture()
        d.update(precise_clock=True, adaptive_workers=False, timer="mach_wait_until",
                 cpu_workers=4, pacing={key:dict(wake_lag_ms=fixed(n,.05),thread_cpu_ms=1.5,
                                                fallbacks=0,interruptions=0)
                                        for key,n in (("producer",100),("consumer",100),("background",10))},
                 worker_control=dict(policy="fixed",requested_frames=100,ticks_by_active=[0,0,0,100],
                                     decision_count=0,decisions_omitted=0,decisions=[],changes=0,mean_active=4))
        self.assertTrue(verify(d,trace)["trace_checked"])
        d["pacing"]["consumer"]["fallbacks"]=1
        self.assertTrue(verify(d,trace)["ready_passed"])
        with self.assertRaisesRegex(ValueError,"clock mode"):
            verify(dict(d,timer="sleep_until"),trace)
        trace[10]["read_begin_ms"]=129.999999
        with self.assertRaisesRegex(ValueError,"before deadline"):
            verify(d,trace)

    def test_adaptive_cooldown_and_fixed_demand(self):
        d,trace=fixture()
        # One queue spike starts a three-window cooldown. Five consecutive
        # quieter windows then release one worker, independently of demand.
        active=[1,4,4,4,4,4,4,4,3,3]
        decisions=[dict(tick=i*10, active=a, recommended=a, admitted_estimate=1, queue=3 if i==1 else 0,
                        missed=False, forecast_us=600, p99_ms=15 if i else 0, observations=10 if i else 0)
                   for i,a in enumerate(active)]
        d.update(precise_clock=False,adaptive_workers=True,timer="sleep_until",cpu_workers=4,
                 pacing={key:dict(wake_lag_ms=fixed(n,.3),thread_cpu_ms=1,interruptions=0,fallbacks=0)
                         for key,n in (("producer",100),("consumer",100),("background",10))},
                 worker_control=dict(policy="voice_admission_fixed_demand",requested_frames=100,
                                     ticks_by_active=[10,0,20,70],decision_count=10,decisions_omitted=0,
                                     decisions=decisions,changes=2,mean_active=3.5))
        self.assertTrue(verify(d,trace)["ready_passed"])
        for key,value in (("requested_frames",99),("mean_active",3),("changes",1),("decision_count",9)):
            with self.subTest(key=key):
                broken=deepcopy(d)
                broken["worker_control"][key]=value
                with self.assertRaises(ValueError):
                    verify(broken)
        decisions[1]["active"]=1
        with self.assertRaisesRegex(ValueError,"worker choice"):
            verify(d,trace)

    def test_result_availability_and_consumer_jitter_are_separate(self):
        report, trace = fixture()
        self.assertTrue(verify(report,trace)["ready_passed"])
        self.assertFalse(verify(report)["trace_checked"])
        self.assertEqual(report["summary"]["consume_over_1ms"],100)

    def test_gap_resets_and_recovery(self):
        report, trace = fixture(True)
        result = verify(report,trace)
        self.assertTrue(result["recovered"])
        self.assertFalse(result["ready_passed"])
        for change in [dict(epoch=2),dict(status="missing"),dict(reason="reset_discard")]:
            with self.subTest(change=change):
                bad = deepcopy(trace)
                bad[46].update(change)
                with self.assertRaises(ValueError):
                    verify(report,bad)
        report["streams"][0].update(first_stable_frame=53,recovery_ms=17)
        with self.assertRaisesRegex(ValueError,"recovery"):
            verify(report,trace)

    def test_corrupt_trace_or_summary(self):
        for name, corrupt in [
            ("drop",lambda d,t:t.pop()),
            ("duplicate",lambda d,t:t.insert(5,t[4])),
            ("epoch",lambda d,t:t[4].update(epoch=9)),
            ("consumer clock",lambda d,t:t[5].update(read_begin_ms=79)),
            ("late replay",lambda d,t:t[5].update(ready_ms=81)),
            ("unreported loss",lambda d,t:t[6].update(ready_ms=None)),
            ("wrong pool",lambda d,t:t[6].update(pool_bytes=1024)),
            ("background",lambda d,t:d["background"].update(completed=9)),
            ("wrong memory",lambda d,t:d["memory"].update(growth_after_warmup=2)),
            ("wrong median",lambda d,t:d["summary"]["ready_ms"].update(p50=7)),
            ("false readiness",lambda d,t:d.update(ready_passed=False)),
            ("wrong CPU",lambda d,t:d.update(cpu_ms_per_audio_s=20)),
        ]:
            with self.subTest(name=name):
                report,trace=fixture()
                corrupt(report,trace)
                with self.assertRaises(ValueError):
                    verify(report,trace)

    def test_energy_scope_and_unavailability(self):
        report,trace=fixture()
        report.update(process_energy_nj=0)
        with self.assertRaises(ValueError):
            verify(report,trace)
        report.update(energy_status="ok",process_energy_nj=2300000,process_energy_mj_per_audio_s=2.3)
        self.assertEqual(verify(report,trace)["energy_status"],"ok")
        report.update(energy_scope="system")
        with self.assertRaises(ValueError):
            verify(report,trace)

    def test_gzip_report_and_trace(self):
        report,trace=fixture(True)
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp)/"report.json.gz"
            events=Path(tmp)/"frames.jsonl.gz"
            data.write_bytes(gzip.compress(json.dumps(report).encode()))
            events.write_bytes(gzip.compress("".join(json.dumps(x)+"\n" for x in trace).encode()))
            result=subprocess.check_output(
                [sys.executable,"-B",Path(__file__).with_name("verify_realtime.py"),data,events])
            self.assertTrue(json.loads(result)["trace_checked"])


if __name__=="__main__":
    unittest.main()
