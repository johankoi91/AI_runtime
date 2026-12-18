"""Check the current two-clock recording and its single offline presentation."""
import copy
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

import verify_dynamic_delivery as delivery

DOCS = Path(__file__).resolve().parents[1] / "docs"
REPORTS = DOCS / "heterogeneous"
EVIDENCE = REPORTS / "evidence"


def verify(data):
    # Reuse the same per-stream accounting as the independent fault captures.
    summary = delivery.verify(data, "regular")
    require = delivery.require
    require(data["backend"] == "cpu-planned+df-router" and data["fixed_workers"] is False
            and data["device"] == "Apple M5 Pro", "unexpected capture or backend")
    rows = data["timeline"]
    previous_active = joins = 0
    for p in rows + [data]:
        joins += max(0, p["admitted"] - previous_active)
        previous_active = p["admitted"]
        for key in ("p99_ms", "cpu_ms_per_audio_s", "projection_decision_us"):
            require(delivery.finite(p[key]), key)
        for key in ("forecast_us", "copy_probe_gb_s", "copy_baseline_gb_s"):
            require(delivery.finite(p[key]) and p[key] > 0, key)
        require(type(p["copy_pressure"]) is bool and p["projection_policy"] == "auto", "routing mode")
        require(delivery.count(p["queue"]), "queue depth")
        routes = sum(p["projection_routes"])
        require(p["ready_observations"] <= routes <= p["submitted"] + joins,
                "projection accounting")
    if not data["resets"]:
        # One extra Hush call per drained stream flushes its lookahead.
        require(sum(data["projection_routes"]) == data["planned"] + joins, "projection drain")
    for field, source in (("peak_admitted", "admitted"), ("peak_requested", "requested"),
                          ("peak_sampled_queue", "queue")):
        require(data[field] == max(p[source] for p in rows), field)
    for field in ("all_p99_ms", "warmup_ms", "cpu_ms_per_audio_s"):
        require(math.isfinite(data[field]) and data[field] > 0, field)
    require(0 <= data["preflight_max_error"] <= 5e-5, "accuracy")
    return summary


class ElasticEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.record = delivery.read(EVIDENCE / "gaps/regular.json.gz")

    def test_recording(self):
        summary = verify(self.record)
        self.assertEqual((summary["frames"], summary["enhanced"], summary["fallback"],
                          summary["missing"]), (41640, 41640, 0, 0))
        self.assertAlmostEqual(summary["all_p99_ms"], 19.168625)

    def test_generated_replay(self):
        generator = DOCS.parent / "apps/voiceflow_showcase.py"
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "showcase/index.html"
            subprocess.run([sys.executable, "-B", generator, "--output", output], check=True)
            page = output.read_text(encoding="utf-8")
        raw = re.search(r'<script [^>]*id="record"[^>]*>(.*?)</script>', page, re.S)
        self.assertIsNotNone(raw)
        bundle = json.loads(raw[1])
        self.assertEqual(bundle["elastic"], self.record)
        self.assertEqual(set(bundle["pages"]), {"routes", "industry", "diagnostics"})
        for name in ("routes", "industry", "diagnostics"):
            filename = "final.html" if name == "industry" else name + ".html"
            expected = (REPORTS / filename).read_text(encoding="utf-8")
            self.assertEqual(bundle["pages"][name].strip(), expected.strip())

    def test_reject_corruption(self):
        for i, key, value in [(0,"second",0), (20,"admitted",5), (90,"requested",32),
                              (101,"pressure",False), (150,"frames",1), (130,"workers",0),
                              (199,"background_due",319), (20,"p99_ms",float("nan")),
                              (90,"projection_policy","round_robin"), (90,"projection_routes",[0]*4),
                              (None,"projection_degraded",10**9), (None,"observed_frames",0),
                              (None,"dropped_input",10**9), (None,"planned",0), (None,"enhanced",10**9),
                              (None,"all_p99_ms",float("inf")), (None,"background_by_last_deadline",321),
                              (None,"peak_admitted",48), (None,"all_consume_p99_ms",0),
                              (None,"clock_model","same_thread")]:
            with self.subTest(index=i, field=key):
                broken = copy.deepcopy(self.record)
                (broken if i is None else broken["timeline"][i])[key] = value
                with self.assertRaises(ValueError):
                    verify(broken)


if __name__ == "__main__":
    unittest.main()
