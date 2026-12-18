"""Build the offline report and the native VoiceFlowStage interface."""
import argparse
import gzip
import json
import math
from pathlib import Path


REPORTS = Path(__file__).resolve().parents[1] / "docs/heterogeneous"


def validate(record):
    timeline = record["timeline"]
    if (record["type"] != "done" or record["ok"] is not True or not record["device"]
            or record["duration_s"] != 20 or len(timeline) != 200
            or not math.isfinite(record["all_p99_ms"]) or record["all_p99_ms"] < 0):
        raise ValueError("expected a complete 20-second scheduling record")
    previous = None
    for i, point in enumerate([*timeline, record]):
        routes = point["projection_routes"]
        if (len(routes) != 4 or any(type(n) is not int or n < 0 for n in routes)
                or not 0 <= point["projection_degraded"] <= routes[0]
                or (previous is not None and any(a < b for a, b in zip(routes, previous)))):
            raise ValueError("invalid foreground projection counts")
        previous = routes
        if not (math.isclose(point["second"], min(i + 1, 200) / 10, abs_tol=.00001)
                and 0 <= point["admitted"] <= min(32, point["requested"])
                and point["requested"] - point["admitted"] == point["deferred"]
                and 1 <= point["workers"] <= point["max_workers"]
                and point["frames"] == point["enhanced"] + point["fallback"] + point["missing"]
                and 0 <= point["background_completed"] <= point["background_submitted"]
                <= point["background_due"]):
            raise ValueError("inconsistent scheduling timeline")
    if (record["frames"] < timeline[-1]["frames"]
            or not 0 <= record["background_by_last_deadline"] <= record["background_completed"]
            or record["peak_requested"] != max(p["requested"] for p in timeline)
            or record["peak_admitted"] != max(p["admitted"] for p in timeline)):
        raise ValueError("invalid final delivery or peak count")


def render():
    with gzip.open(REPORTS / "evidence/gaps/regular.json.gz", "rt", encoding="utf-8") as source:
        record = json.load(source)
    validate(record)
    pages = {key: (REPORTS / filename).read_text(encoding="utf-8")
             for key, filename in {"routes": "routes.html", "diagnostics": "diagnostics.html",
                                   "industry": "final.html"}.items()}
    payload = json.dumps(dict(elastic=record, pages=pages), ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if template.count("__SHOWCASE_DATA__") != 1:
        raise ValueError("missing or duplicate showcase placeholder")
    return template.replace("__SHOWCASE_DATA__", payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output", type=Path, help="Write the offline page to this file")
    output = parser.parse_args().output
    if output is None:
        print(render())
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(render() + "\n", encoding="utf-8")
