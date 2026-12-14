"""Validate the saved M5 Pro records. No inference, downloads, or audio access."""
import json
import math
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / "docs/meeting-lab"


class MeetingRecords(unittest.TestCase):
    def test_consistency(self):
        hashes, asr = set(), set()
        for path in sorted(BASE.glob("*.json")):
            data = json.loads(path.read_text())
            self.assertEqual(data["device"], "Apple M5 Pro")
            self.assertEqual(data["asr_device"], "Device(gpu, 0)")
            asr.add(tuple(data["reference_sha256"]))
            ticks, peak = data["ticks"], data["peak_streams"]
            seen = set()
            for run in data["runs"]:
                policy = run["policy"]
                key = policy, run["round"]
                self.assertNotIn(key, seen)
                seen.add(key)
                rows = run["latency_us"]
                self.assertEqual(len(rows), 0 if policy == "background" else ticks)
                for i, row in enumerate(rows):
                    self.assertEqual(len(row), peak if ticks//3 <= i < 2*ticks//3 else 1)
                    self.assertEqual(sorted(row), row)
                    self.assertGreater(min(row), 0)
                times = sorted(v for row in rows for v in row)
                self.assertEqual(run["frames"], len(times))
                self.assertEqual(run["missed"], sum(v > 10000 for v in times))
                if times:
                    self.assertEqual(run["p99_ms"], times[math.ceil(.99*len(times))-1] / 1000)
                    hashes.add(run["hash"])
                completed = []
                last_end = 0
                for i, job in enumerate(run["jobs"]):
                    self.assertEqual(i, job["id"])
                    self.assertGreaterEqual(job["start_ms"], last_end)
                    last_end = job["end_ms"]
                    self.assertGreater(last_end, job["start_ms"])
                    self.assertTrue(job["valid"])
                    if last_end <= ticks * 10:
                        completed.append(last_end)
                self.assertEqual(run["completed"], len(completed))
                if policy != "alone":
                    ends = [0, *completed, ticks * 10]
                    self.assertAlmostEqual(run["stalls_ms"], max(b-a for a,b in zip(ends, ends[1:])), delta=.001)
                else:
                    self.assertEqual(run["jobs"], [])
            modes = {"fixed", "adaptive"} if path.name == "paired.json" else {
                "alone", "background", "unlimited", "fixed", "adaptive"}
            self.assertEqual(seen, {(m, r+1) for m in modes for r in range(data["rounds"])})
        self.assertEqual(len(hashes), 1)
        self.assertEqual(len(asr), 1)


if __name__ == "__main__":
    unittest.main()
