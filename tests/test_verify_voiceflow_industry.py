"""Positive and negative controls for the offline industry comparison."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from verify_voiceflow_industry import verify


def fixture(coreml=True):
    engines = ["voiceflow", "ort_cpu", "ort_coreml"] if coreml else ["voiceflow", "ort_cpu"]
    samples, n = 19*160 + 65, 20
    data = dict(mode="industry", device="test", os="test", ort_version="1.0", rate=16000, hop=160,
                budget_ms=30, capacity=12, samples=samples, engines=engines, rounds=3, graphs=[], runs=[])
    for i in range(3):
        shift = i % len(engines)
        for engine in engines[shift:]+engines[:shift]:
            data["graphs"].append(dict(round=i+1, engine=engine, steps=n+1, features_sha256="f"*64,
                                       wall_ms=15, user_ms=10+i, system_ms=1, latency_us=[500+i]*(n+1),
                                       mask_error=1e-6, coefs_error=1e-6))
            for sessions in (1, 8):
                rows = []
                for j in range(sessions):
                    frames = [dict(stream=j+1, epoch=2, sample=k*160, valid=min(160, samples-k*160),
                                   ready_ms=k*10+15+i, consume_ms=k*10+30, status="enhanced", pcm_ok=True,
                                   path="cpu", cpu_us=1000, metal_us=2000, remaining_us=None, inject_ms=0)
                              for k in range(n)]
                    rows.append(dict(id=j+1, submitted_samples=samples, trace_dropped=0, dropped=0,
                                     high_water=2, enhanced=n, fallback=0, missing=0,
                                     model_max_error=1e-6, max_error=1e-6, input_db=17, delivered_db=18,
                                     model_db=2, enhanced_db=18, input_sha256=str(j+1)*64,
                                     model_sha256="a"*64, enhanced_sha256="b"*64, frames=frames))
                data["runs"].append(dict(round=i+1, policy=engine, scenario="paced", sessions=sessions,
                                         cpu_workers=4, user_ms=(28+i)*sessions, system_ms=sessions,
                                         wall_ms=n*10+25, setup_ms=10+i, warmup_ms=5,
                                         warmup_cpu_ms=6, streams=rows))
    return data


def candidate(data, repeat=1):
    return next(r for r in data["runs"] if r["round"] == repeat and r["policy"] == "ort_coreml"
                and r["sessions"] == 8)


def early_stop(row):
    for key in ("streams", "user_ms", "system_ms", "wall_ms", "setup_ms", "warmup_ms", "warmup_cpu_ms"):
        del row[key]
    row.update(reason="queue_full", accepted_ticks=14, planned_ticks=20)


class Industry(unittest.TestCase):
    def test_rotation_with_or_without_coreml(self):
        for coreml in (True, False):
            report = verify(fixture(coreml))
            aggregate = report["aggregate"]
            self.assertEqual("ort_coreml" in aggregate["graphs"], coreml)
            self.assertEqual(aggregate["graphs"]["voiceflow"]["p50_us"],
                             dict(min=500, median=501, max=502))
            for size in ("1", "8"):
                stats = aggregate["paced"][size]["ort_cpu"]
                self.assertTrue(stats["passed_all"])
                self.assertEqual(stats["p99_ms"], dict(min=15, median=16, max=17))
                self.assertEqual(stats["setup_ms"], dict(min=10, median=11, max=12))
                self.assertAlmostEqual(stats["cpu_ms_per_audio_s"]["median"], 30*16000/(19*160+65))

    def test_queue_limit_does_not_create_zero_values_or_a_three_round_median(self):
        data = fixture()
        early_stop(candidate(data))
        report = verify(data)
        self.assertNotIn("frames", candidate(report))
        stats = report["aggregate"]["paced"]["8"]["ort_coreml"]
        self.assertEqual((stats["completed"], stats["passed_rounds"], stats["passed_all"]), (2, 2, False))
        self.assertEqual(stats["p99_ms"], dict(min=16, max=17, median=None))
        early_stop(candidate(data, 2))
        early_stop(candidate(data, 3))
        stats = verify(data)["aggregate"]["paced"]["8"]["ort_coreml"]
        self.assertEqual(stats["cpu_ms_per_audio_s"], dict(min=None, median=None, max=None))
        candidate(data)["accepted_ticks"] = 20
        with self.assertRaisesRegex(ValueError, "early stop"):
            verify(data)

    def test_numerical_failures_are_reported_not_discarded(self):
        data = fixture()
        data["graphs"][0].update(mask_error=.000201, coefs_error=.0002)
        candidate(data)["streams"][0].update(model_max_error=.000051, max_error=.00005)
        report = verify(data)
        self.assertEqual(report["graphs"][0]["reasons"], ["mask_error"])
        self.assertEqual(candidate(report)["reasons"], ["model_accuracy", "stream_1_model_accuracy"])
        self.assertEqual(report["aggregate"]["graphs"]["voiceflow"]["passed_rounds"], 2)
        self.assertEqual(report["aggregate"]["paced"]["8"]["ort_coreml"]["completed"], 3)

    def test_pooled_latency_does_not_mask_a_slow_stream(self):
        data = fixture()
        candidate(data)["streams"][-1]["frames"][-1]["ready_ms"] = 216
        row = candidate(verify(data))
        self.assertEqual((row["p99_ms"], row["max_stream_p99_ms"]), (15, 26))
        self.assertFalse(row["passed"])
        self.assertIn("stream_8_p99", row["reasons"])
        stream = candidate(data)["streams"][0]
        stream.update(enhanced=19, missing=1)
        stream["frames"][-1].update(status="missing")
        self.assertIn("missing", candidate(verify(data))["reasons"])

    def test_rejects_inconsistent_evidence(self):
        for name, change in [
            ("graph order", lambda d, g, r, s: d["graphs"].reverse()),
            ("missing cell", lambda d, g, r, s: d["runs"].pop()),
            ("features", lambda d, g, r, s: g.update(features_sha256="a"*64)),
            ("missing mask steps", lambda d, g, r, s: g["latency_us"].pop()),
            ("excluded graph work", lambda d, g, r, s: g.update(wall_ms=5)),
            ("bad CPU time", lambda d, g, r, s: r.update(system_ms=float("inf"))),
            ("different input", lambda d, g, r, s: s.update(input_sha256="b"*64)),
            ("missing tail", lambda d, g, r, s: s["frames"].pop()),
            ("bad warmup", lambda d, g, r, s: r.update(warmup_ms=-1)),
            ("missing reset", lambda d, g, r, s: s["frames"][0].update(epoch=1)),
            ("wrong backend", lambda d, g, r, s: s["frames"][0].update(path="metal")),
            ("measurement cutoff", lambda d, g, r, s: r.update(wall_ms=210)),
            ("wrong concurrency", lambda d, g, r, s: r.update(cpu_workers=1)),
        ]:
            with self.subTest(name=name):
                data = fixture()
                row = candidate(data)
                change(data, data["graphs"][0], row, row["streams"][-1])
                with self.assertRaises(ValueError):
                    verify(data)

    def test_gzip_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            payload = json.dumps(fixture()).encode()
            path = Path(folder) / "test.json.gz"
            path.write_bytes(gzip.compress(payload))
            output = subprocess.check_output(
                [sys.executable, "-B", Path(__file__).with_name("verify_voiceflow_industry.py"), path])
        self.assertEqual(json.loads(output)["trace_sha256"], hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    unittest.main()
