"""Guard the presentation and source tree in both the checkout and the extracted ZIP."""
import json
import re
import unittest
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "docs/heterogeneous"
EVIDENCE = REPORTS / "evidence"
sys.path.insert(0, str(ROOT / "apps"))
import voiceflow_gap_report


def load(path):
    return json.loads((EVIDENCE / path).read_text())


class FinalHandoff(unittest.TestCase):
    def test_local_links(self):
        for src in ROOT.glob("docs/**/*.md"):
            for href in re.findall(r"\]\(([^)]+)\)", src.read_text()):
                link = urlsplit(href)
                if not link.scheme and link.path:
                    target = (src.parent / unquote(link.path)).resolve()
                    self.assertTrue(target.is_relative_to(ROOT) and target.exists(), f"{src} -> {href}")

    def test_thirty_claims_and_links(self):
        source = REPORTS / "studies/gaps.md"
        md = source.read_text()
        self.assertEqual([int(i) for i in re.findall(r'^\| (\d\d) \|',md,re.M)],list(range(1,31)))
        page = (REPORTS / "gaps.html").read_text()
        self.assertEqual(voiceflow_gap_report.render(md).strip(), page.strip())
        original = re.findall(r'\]\(([^)]+)\)', md)
        published = re.findall(r'<a href="([^"]+)"', page)
        self.assertEqual(len(original), len(published))
        for link, href in zip(original, published):
            if '://' not in link:
                target = (source.parent / link.split('#')[0]).resolve()
                self.assertTrue(target.exists(), link)
                self.assertEqual(target, (REPORTS / href.split('#')[0]).resolve())
        self.assertNotRegex(md,'@[A-Z]+@')

    def test_current_figures(self):
        page = (REPORTS / "final.html").read_text()
        summary = load("overload/summary.json")
        old, new = (summary["recovery-" + k]["median_ms"] for k in ("old","new"))
        peak = summary["capacity"]["1024"]
        self.assertEqual(peak["last_20_s_late"], 0)
        for token in (f"{old:,.0f}", f"{new:.0f}", f"{1-new/old:.1%}",
                      f"{peak['enhanced_pct']:.3f}%", f"{peak['fallback']:,}",
                      f"{peak['p99_ms']:.2f}"):
            self.assertIn(token, page)
        rows = load("apple-capacity/summary.json")["results"]
        for name in ("voice","coreml"):
            row, = [r for r in rows[name] if r["streams"] == 256]
            self.assertIn(f"{row['cpu_ms_per_audio_s']:.3f} ms", page)
        vllm = load("apple-capacity/vllm.json")
        self.assertEqual(vllm["current_platform"], "MetalPlatform")
        self.assertFalse(vllm["registered_hush"])
        self.assertIn(str(vllm["registered_architectures"]), page)
        self.assertNotRegex(page, r'<(?:script|img|link)\b[^>]*\b(?:src|href)=')
        guide = (REPORTS / "README.md").read_text()
        for label in ("计算路径", "过载恢复", "容量与对照"):
            self.assertIn(label, guide)
            self.assertIn(label, page)


if __name__ == "__main__":
    unittest.main()
