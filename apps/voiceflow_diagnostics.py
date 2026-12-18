"""Verify one paced diagnostic capture and embed its actual audio and decisions."""
import argparse
import base64
import gzip
import json
import math
from pathlib import Path

TRACKS = ("main", "other", "mix", "model", "guard", "delivery")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(d):
    require((d["schema"], d["rate"], d["hop"], d["budget_ms"], d["policy"]) ==
            (1, 16000, 160, 30, "round_robin"), "unsupported capture")
    n = d["frames"]
    require(n == len(d["rows"]) == 800 and d["run_id"] and len(d["profiles"]) == 4,
            "missing run identifier, rows or candidates")
    pcm = {name: base64.b64decode(d["audio"][name], validate=True) for name in TRACKS}
    require(all(len(x) == n * 320 for x in pcm.values()), "misaligned PCM")
    counts = dict(enhanced=0, fallback=0, missing=0)
    routes, changes, copied = [0]*4, 0, 0
    for i, r in enumerate(d["rows"]):
        require((r["frame"], r["sample"], r["release_ms"]) == (i, i*160, i*10), "frame gap")
        require(r["status"] in counts and len(r["forecast"]) == 4, "invalid row")
        counts[r["status"]] += 1
        for k in ("ready_ms", "consume_ms", "memory_ms", "wait_us", "execution_us",
                  "decision_us", "elapsed_us", "hardware_us", "handoff_us", "blocked_ms"):
            require(math.isfinite(r[k]) and r[k] >= 0, "bad time")
        require(0 <= r["enqueue_ms"] <= r["start_ms"] <= r["release_ms"]+r["ready_ms"]+1e-6
                and r["consume_ms"] >= d["budget_ms"] and r["footprint"] > 0
                and 1 <= r["queue"] <= d["capacity"], "invalid timeline")
        require(r["executed"] in range(4) and r["requested"] in range(4)
                and all(math.isfinite(x) for x in r["forecast"])
                and d["profiles"][r["executed"]]["eligible"], "unknown projection")
        changed = i > 0 and r["executed"] != d["rows"][i-1]["executed"]
        require(changed == r["switched"] and r["copy_bytes"] >= 0, "switch accounting")
        changes += changed
        routes[r["executed"]] += 1
        copied += r["copy_bytes"]
        if r["status"] == "enhanced":
            require(r["ready_ms"] <= d["budget_ms"]+1e-6, "late audio replayed")
        sl = slice(i*320, (i+1)*320)
        expected = (pcm["guard"][sl] if r["status"] == "enhanced" else
                    pcm["mix"][sl] if r["status"] == "fallback" else bytes(320))
        require(pcm["delivery"][sl] == expected, "PCM and delivery verdict differ")
    require(all(counts[k] == d[k] for k in counts) and routes == d["routes"]
            and changes == d["switches"] and copied == d["copy_bytes"], "summary mismatch")


def render(record):
    verify(record)
    data = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return Path(__file__).with_suffix(".html").read_text(encoding="utf-8").replace(
        "__DIAGNOSTIC__", data.replace("<", "\\u003c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    path = parser.parse_args().capture
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        print(render(json.load(f)))
