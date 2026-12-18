"""Check the three self-contained replays using only the distributed HTML and templates."""
import base64
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys
import unittest

from acceptance.routes import check_routes

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs/heterogeneous"
sys.path.insert(0, str(ROOT / "apps"))
import voiceflow_diagnostics as diagnostics
import voiceflow_industry_report as industry
import voiceflow_routes_report as routes

# Hash the JSON payload separately so layout edits do not change the recording.
# On replacing a recording, verify it against its original capture before updating.
DIGESTS = {
    "routes": "a43abc4a68cf616da5ab3e4f4f568d407a66c598339790f886e183012251df8f",
    "diagnostics": "293e935ed7c192328a88c5896e9a97dc9130b7c2fbaa17344c9128e65404061c",
    "industry": "7fb51192af8ab38bed541862ce7b355f3ea8ec6e43bdd13d5e229d9e4e99d006",
}


def recording(name, page):
    key = "data" if name == "industry" else "record"
    blocks = re.findall(r'<script\b([^>]*)>(.*?)</script>', page, re.S)
    records = [body for attrs, body in blocks if f'id="{key}"' in attrs and
               'type="application/json"' in attrs]
    if len(records) != 1:
        raise ValueError(f"{name} needs exactly one JSON recording")
    if hashlib.sha256(records[0].encode("utf-8")).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{name} recording checksum mismatch")
    return json.loads(records[0])


def check_industry(data):
    # The page retains per-round and per-stream measurements, plus their aggregates.
    engines = ["voiceflow", "ort_cpu", "ort_coreml"]
    if (data["engines"] != engines or data["rounds"] != 3 or
            data["voiceflow_backend"] != "PlannedCPU/HushPlan" or
            len(data["graphs"]) != 9 or len(data["runs"]) != 18):
        raise ValueError("incomplete engine comparison")

    def compare(rows, summary, metrics):
        if sorted(r["round"] for r in rows) != [1, 2, 3] or not all(r["complete"] for r in rows):
            raise ValueError("missing comparison round")
        for metric in metrics:
            values = [r[metric] for r in rows]
            if summary[metric] != dict(min=min(values), median=median(values), max=max(values)):
                raise ValueError(f"incorrect aggregate for {metric}")

    for engine in engines:
        graphs = [r for r in data["graphs"] if r["engine"] == engine]
        compare(graphs, data["aggregate"]["graphs"][engine], ("mean_us", "p99_us"))
        for size in (1, 8):
            runs = [r for r in data["runs"] if r["policy"] == engine and r["sessions"] == size]
            compare(runs, data["aggregate"]["paced"][str(size)][engine],
                    ("cpu_ms_per_audio_s", "p99_ms", "enhanced_pct"))
            for run in runs:
                if (len(run["streams"]) != size or
                        run["frames"] != run["enhanced"] + run["fallback"] + run["missing"] or
                        any(run[k] != sum(s[k] for s in run["streams"])
                            for k in ("frames", "enhanced", "fallback", "missing"))):
                    raise ValueError("inconsistent engine delivery counters")


class ReplayPages(unittest.TestCase):
    def load(self, name):
        page = (REPORTS / (name + ".html")).read_text(encoding="utf-8")
        data = recording(name, page)
        self.assertEqual(data["device"], "Apple M5 Pro")
        return page, data

    def test_routes(self):
        page, data = self.load("routes")
        check_routes(data)
        self.assertEqual(page.rstrip(), routes.render(data).rstrip())
        data["runs"][1]["routes"][0] += 1
        with self.assertRaises(ValueError):
            check_routes(data)

    def test_diagnostics(self):
        page, data = self.load("diagnostics")
        self.assertEqual((data["enhanced"], data["fallback"], data["missing"]), (787, 13, 0))
        self.assertEqual(page.rstrip(), diagnostics.render(data).rstrip())
        # Flip one sample while preserving PCM length and base64 encoding.
        pcm = bytearray(base64.b64decode(data["audio"]["delivery"]))
        pcm[0] ^= 1
        data["audio"]["delivery"] = base64.b64encode(pcm).decode("ascii")
        with self.assertRaisesRegex(ValueError, "PCM and delivery"):
            diagnostics.verify(data)

    def test_industry(self):
        page, data = self.load("industry")
        check_industry(data)
        # Exercise the production template with the embedded summary as its input.
        self.assertEqual(page.rstrip(), industry.render_summary(data).rstrip())
        data["aggregate"]["paced"]["1"]["voiceflow"]["p99_ms"]["median"] += 1
        with self.assertRaisesRegex(ValueError, "incorrect aggregate"):
            check_industry(data)

    def test_reject_changed_or_duplicate_recording(self):
        for name in DIGESTS:
            with self.subTest(page=name):
                page, _ = self.load(name)
                changed = page.replace('"Apple M5 Pro"', '"Apple M4 Pro"')
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    recording(name, changed)
                with self.assertRaisesRegex(ValueError, "exactly one"):
                    recording(name, page + page)


if __name__ == "__main__":
    unittest.main()
