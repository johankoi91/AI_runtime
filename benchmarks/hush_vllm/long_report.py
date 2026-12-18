"""Create a self-contained report from the audited per-frame Hush measurements."""
import argparse
import json
import os
from pathlib import Path
from urllib.parse import quote
from verify_long import summarize


def report(root, output):
    data = summarize(root)
    if data != json.loads((root / "summary.json").read_text()):
        raise ValueError("unverified summary")
    if "onnx_batch" not in data["trials"]:
        raise ValueError("dynamic batch comparison missing")
    pre = summarize(root / "preopen", (32,64), True)
    if pre != json.loads((root / "preopen/summary.json").read_text()):
        raise ValueError("unverified prepared-stream summary")
    for key in ("device", "os", "versions", "input_sha256", "stage_ms", "deadline_ms"):
        if pre[key] != data[key]:
            raise ValueError("mismatched conditions")
    data["preopen"] = pre["trials"]
    here = Path(__file__).resolve().parent
    source = (here / "long_report.html").read_text()
    for token, directory in (("@@EVIDENCE@@", root), ("@@BENCHMARK@@", here)):
        source = source.replace(token, quote(os.path.relpath(directory.resolve(), output.parent.resolve())))
    output.write_text(source.replace("@@DATA@@", json.dumps(data, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).replace("<", "&lt;")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report(args.root, args.output)
