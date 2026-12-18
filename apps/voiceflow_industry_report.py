"""Bundle one three-round Hush comparison into a self-contained offline report."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def read(root):
    summary, trace = root / "industry.json", root / "industry.json.gz"
    report = json.loads(summary.read_text(encoding="utf-8"))
    if report["mode"] != "industry" or report["rounds"] != 3:
        raise ValueError("expected a three-round engine comparison")
    if (report.get("voiceflow_backend") != "PlannedCPU/HushPlan" or
                    report.get("dsp") != "common-hush-one-hop"):
        raise ValueError("expected a static HushPlan comparison with shared audio processing")
    engines = report["engines"]
    if engines not in (["voiceflow", "ort_cpu"], ["voiceflow", "ort_cpu", "ort_coreml"]):
        raise ValueError("unexpected engines")
    for rows, keys in ((report["graphs"], ("engine", "round")), (report["runs"], ("policy", "round", "sessions"))):
        expected = {(e, r) for e in engines for r in range(1, 4)}
        if len(keys) == 3:
            expected = {(*entry, n) for entry in expected for n in (1, 8)}
        if len(rows) != len(expected) or {tuple(row[k] for k in keys) for row in rows} != expected:
            raise ValueError("incomplete benchmark cells")
    if hashlib.sha256(gzip.decompress(trace.read_bytes())).hexdigest() != report["trace_sha256"]:
        raise ValueError("summary does not match industry.json.gz")
    return report


def render(directory):
    if (directory / "evidence").is_dir():
        directory = directory / "evidence"
    return render_summary(read(directory))


def render_summary(summary):
    data = json.dumps(summary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__INDUSTRY_DATA__") != 1:
        raise ValueError("missing or duplicate payload slot")
    return template.replace("__INDUSTRY_DATA__", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(render(args.directory))
