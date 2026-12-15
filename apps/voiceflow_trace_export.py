"""Join two xctrace XML exports from the same Metal System Trace recording.

Export the metal-gpu-counter-intervals and OSSignpostIntervals tables from the
same run with xctrace export --input RUN.trace --xpath
'/trace-toc/run[@number="1"]/data/table[@schema="SCHEMA"]' --output FILE.xml.
Then run python3 voiceflow_trace_export.py --counters GPU.xml --signposts POI.xml
--output summary.json. All input times use the raw trace-relative ns values.

Signal names follow Instruments GPUPlugin's GPUCounterGraph.plist. A device-wide
counter cannot by itself identify an individual process or a particular command.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET


GPU = "metal-gpu-counter-intervals"
POI = "os-signpost-interval"
# Fallback for XML exports without inline column mnemonics (Xcode 26.3).
COLUMNS = {
    GPU: "start duration counter-id name label value percent-value color gpu group-index is-percentage ring-buffer-index",
    POI: "start duration layout-qualifier name category subsystem identifier process end-process start-thread end-thread start-message end-message start-backtrace end-backtrace start-emit-location end-emit-location signature",
    "metal-gpu-intervals": "start duration channel-name frame-number start-latency event-depth event-label state connection-UUID color process gpu channel-subtitle iosurface-accesses bytes cmdbuffer-id encoder-id gpu-submission-id",
}
EMPTY = ("", "")
ALIASES = {
    "mxuutilization": "utilization",
    "neuralacceleratorutilization": "utilization",
    "csmxuinstructions": "instructions",
    "kernelgemminstructions": "instructions",
    "csmxuopsissued": "issued",
    "kernelgemmoperationsissued": "issued",
    "mxulimiter": "limiter",
    "neuralacceleratorlimiter": "limiter",
}
DIRECT = {"utilization", "instructions"}


def tag(el):
    return el.tag.rsplit("}", 1)[-1]


def text(cell):
    return cell[0] or cell[1]


def rows(path, expected, stats):
    # Preserve interned cells outside the current row. A reference may resolve to
    # a row discarded by a later filter, so decode all cells before filtering.
    refs = {}
    schema = None
    columns = COLUMNS[expected].split()
    stack = []
    for event, el in ET.iterparse(path, events=("start", "end")):
        name = tag(el)
        if event == "start":
            stack.append(el)
            if name == "node":
                schema = None
                columns = COLUMNS[expected].split()
                m = re.search(r"""(?:@number\s*=\s*['"]|/run\[)(\d+)(?:['"]|\])""", el.get("xpath", ""))
                if m:
                    stats["runs"].add(m.group(1))
            continue
        if name == "schema":
            schema = el.get("name")
            if schema == "OSSignpostIntervals":
                schema = POI
            if schema:
                stats["schemas"].add(schema)
            ordered = []
            for col in el:
                if tag(col) in ("col", "column"):
                    ordered.append(col.get("mnemonic") or next(
                        ((item.text or "").strip() for item in col if tag(item) == "mnemonic"), ""))
            if ordered and all(ordered):
                columns = ordered
        elif name == "row":
            cells = []
            for item in el.iter():
                if item is el:
                    continue
                key = item.get("ref")
                if key is not None:
                    value = refs.get((tag(item), key))
                    if value is None:
                        stats["unresolved_refs"] += 1
                        value = EMPTY
                else:
                    value = ((item.text or "").strip(), item.get("fmt", "").strip())
                if item.get("id") is not None:
                    refs[(tag(item), item.get("id"))] = value
                if item in el:
                    cells.append(value)
            if schema is None or schema == expected:
                stats["rows"] += 1
                yield dict(zip(columns, cells))
            if len(stack) >= 2:
                stack[-2].remove(el)
            el.clear()
        stack.pop()


def interval(row):
    try:
        start = int(row.get("start", EMPTY)[0])
        length = int(row.get("duration", EMPTY)[0])
    except ValueError:
        return None
    if start < 0 or length <= 0 or start + length >= 2**63:
        return None
    return start, start + length


def number(s):
    try:
        x = float(s)
    except ValueError:
        return None
    if math.isfinite(x) and 0 <= x < 2**63:
        return x
    return None


def metric_value(row, kind):
    regular = row.get("value", EMPTY)
    percent = row.get("percent-value", EMPTY)
    if kind in ("utilization", "limiter"):
        # Only explicitly formatted percentages have a known scale. Avoid a
        # silent factor of 100 when different Xcode versions emit raw ratios.
        flag = text(row.get("is-percentage", EMPTY)).lower()
        candidates = (regular,) if flag in ("0", "false", "no") else (percent, regular)
        for raw, fmt in candidates:
            for value in (fmt, raw):
                m = re.fullmatch(r"([0-9]+(?:[.,][0-9]+)?)\s*[%％]", value)
                if m:
                    x = number(m.group(1).replace(",", "."))
                    if x is not None and x <= 100:
                        # Rounded zeros can hide a small positive raw result.
                        if x == 0 and (number(raw) or 0) > 0:
                            return number(raw), "raw_unscaled"
                        return x, "percent"
        for cell in candidates:
            x = number(cell[0])
            if x is not None:
                return x, "raw_unscaled"
    else:
        x = number(regular[0])
        if x is not None:
            return x, "count"
    return None, None


def phase_windows(path, subsystem, stats):
    phases = []
    for row in rows(path, POI, stats):
        label = next((s for s in row.get("name", EMPTY) if s in ("Shader", "TensorOps")), None)
        if not label or subsystem not in row.get("subsystem", EMPTY):
            continue
        times = interval(row)
        if not times:
            stats["bad_intervals"] += 1
            continue
        phases.append(dict(path=label, start_ns=times[0], end_ns=times[1],
                           process=text(row.get("process", EMPTY))))
    return sorted(phases, key=lambda p: p["start_ns"])


def collect(path, phases, gpu, stats):
    tracks = defaultdict(lambda: [[] for _ in phases])
    names = Counter()
    for row in rows(path, GPU, stats):
        name = row.get("name", EMPTY)
        names[name[1] or name[0]] += 1
        kind = next((ALIASES[key] for s in name + row.get("label", EMPTY)
                     for key in [re.sub("[^a-z0-9]", "", s.lower())] if key in ALIASES), None)
        if not kind:
            continue
        device = row.get("gpu", EMPTY)
        if gpu and gpu not in device:
            continue
        times, (value, unit) = interval(row), metric_value(row, kind)
        if times is None:
            stats["bad_intervals"] += 1
            continue
        if value is None:
            stats["bad_values"] += 1
            continue
        key = (kind, device[1] or device[0], text(row.get("counter-id", EMPTY)),
               text(row.get("group-index", EMPTY)), text(row.get("ring-buffer-index", EMPTY)))
        per_phase = tracks[key]
        for idx, phase in enumerate(phases):
            left = max(phase["start_ns"], times[0])
            right = min(phase["end_ns"], times[1])
            if left < right:
                per_phase[idx].append((left, right, times[1] - times[0], value, unit))
    stats["counter_names"] = dict(names)
    return tracks


def summarize(samples, duration):
    covered = 0
    last = -1
    overlap = False
    positive = contained = 0
    by_unit = defaultdict(lambda: [0, 0.0, 0.0])
    for left, right, width, value, unit in sorted(samples):
        overlap |= left < last
        covered += max(0, right - max(last, left))
        last = max(last, right)
        clipped = right - left
        positive += int(value > 0)
        contained += int(value > 0 and width == clipped)
        totals = by_unit[unit]
        totals[0] += clipped
        totals[1] += clipped * value
        totals[2] += clipped * value / width
    result = dict(samples=len(samples), covered_ns=covered, coverage=covered / duration,
                  positive_samples=positive, interior_positive_samples=contained,
                  overlapping_samples=overlap)
    if not samples:
        result["signal"] = "no_samples"
    elif contained:
        result["signal"] = "positive"
    elif positive:
        result["signal"] = "boundary_only"
    else:
        result["signal"] = "measured_zero"
    # Simultaneous duplicate observations must not silently double the integral.
    if not overlap:
        for unit, (ns, weighted, prorated) in by_unit.items():
            result[unit] = {"coverage_ns": ns}
            if unit == "count":
                result[unit]["prorated_total"] = prorated
            else:
                result[unit]["time_weighted_mean"] = weighted / ns
    return result


def analyze(args):
    def stats():
        return dict(rows=0, runs=set(), schemas=set(), unresolved_refs=0, bad_intervals=0, bad_values=0)

    signs, counters, activity = stats(), stats(), None
    phases = phase_windows(args.signposts, args.subsystem, signs)
    if args.activity:
        activity = stats()
        for p in phases:
            p["labelled_gpu_intervals"] = 0
            p["labelled_gpu_duration_ns"] = 0
        for row in rows(args.activity, "metal-gpu-intervals", activity):
            t = interval(row)
            if not t:
                continue
            label = row.get("event-label", EMPTY)[1]
            for p in phases:
                if (not label.startswith("VoiceFlow." + p["path"] + ":") or
                        p["process"] != text(row.get("process", EMPTY)) or
                        t[0] < p["start_ns"] or t[1] > p["end_ns"]):
                    continue
                p["labelled_gpu_intervals"] += 1
                p["labelled_gpu_duration_ns"] += t[1] - t[0]
    tracks = collect(args.counters, phases, args.gpu, counters)
    warnings = []
    exports = [(signs, POI), (counters, GPU)]
    if activity is not None:
        exports.append((activity, "metal-gpu-intervals"))
        if any(not p["labelled_gpu_intervals"] for p in phases):
            warnings.append("Missing process-matched GPU intervals in at least one phase")
    for info, expected in exports:
        if info["schemas"] and expected not in info["schemas"]:
            warnings.append("Missing expected table " + expected)
        if info["unresolved_refs"] or info["bad_intervals"] or info["bad_values"]:
            warnings.append("Unresolved or invalid data in " + expected)
        info["runs"] = sorted(info["runs"])
        info["schemas"] = sorted(info["schemas"])
    if len({run for info, _ in exports for run in info["runs"]}) > 1:
        warnings.append("Mixed run numbers")
    if len({p["process"] for p in phases}) > 1:
        warnings.append("Mixed signpost processes")
    if {p["path"] for p in phases} != {"Shader", "TensorOps"}:
        warnings.append("Missing paired Shader and TensorOps signposts")
    if any(a["end_ns"] > b["start_ns"] for a, b in zip(phases, phases[1:])):
        warnings.append("Overlapping phase windows")
    if len({key[1] for key in tracks}) > 1:
        warnings.append("Multiple GPUs. Select one with --gpu")
    signals = set()
    matched = []
    result = []
    for key, groups in sorted(tracks.items()):
        kind, gpu, cid, group, ring = key
        observations = [summarize(samples, p["end_ns"] - p["start_ns"])
                        for samples, p in zip(groups, phases)]
        targets = [obs for obs, p in zip(observations, phases) if p["path"] == "TensorOps"]
        controls = [obs for obs, p in zip(observations, phases) if p["path"] == "Shader"]
        if any(o["signal"] == "positive" for o in targets):
            signals.add(kind)
        # Require a fully contained positive sample in every target phase and
        # observed zeros in each control. Missing windows remain unknown.
        contrast = bool(targets and controls and kind in DIRECT and
                        all(o["signal"] == "positive" for o in targets) and
                        all(o["signal"] == "measured_zero" for o in controls) and
                        not any(o["overlapping_samples"] for o in observations))
        if contrast:
            matched.append(len(result))
        result.append(dict(kind=kind, gpu=gpu, counter_id=cid, group_index=group,
                           ring_buffer_index=ring, matched_contrast=contrast, phases=observations))
    if matched and not warnings:
        verdict = "matched_direct_activity"
    elif signals & DIRECT:
        verdict = "direct_activity_inconclusive_contrast"
    elif "issued" in signals:
        verdict = "issued_without_confirmed_execution"
    elif "limiter" in signals:
        verdict = "limiter_only"
    elif not any(o["samples"] for t in result for o in t["phases"]):
        verdict = "no_signal"
    else:
        verdict = "no_confirmed_interior_activity"
    return dict(schema="voiceflow.trace.v1", verdict=verdict, warnings=warnings,
                matched_tracks=matched, counter_export=counters, signpost_export=signs,
                activity_export=activity, phases=phases, tracks=result, subsystem=args.subsystem,
                scope="Device-wide observations during signposts. No process-exclusive attribution.",
                method="Intervals are clipped in trace-relative ns. Means use covered time. Counts assume uniform work inside an interval. Gaps are unknown. Percent scale requires explicit formatting. A matched contrast requires a positive interior direct sample in every TensorOps phase and measured zeros in every Shader phase.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counters", type=Path, required=True)
    parser.add_argument("--signposts", type=Path, required=True)
    parser.add_argument("--activity", type=Path, help="same-run metal-gpu-intervals for GPU dispatch verification")
    parser.add_argument("--subsystem", default="org.airuntime.voiceflow")
    parser.add_argument("--gpu", help="exact device name when a trace contains multiple GPUs")
    parser.add_argument("--output", "-o", type=Path, help="write JSON to this file (default stdout)")
    args = parser.parse_args()
    try:
        if args.output and any(p and args.output.resolve() == p.resolve()
                               for p in (args.counters, args.signposts, args.activity)):
            parser.error("output would overwrite an input XML file")
        payload = json.dumps(analyze(args), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
    except (OSError, ET.ParseError, ValueError) as error:
        parser.exit(1, "Trace export failed: " + str(error) + "\n")


if __name__ == "__main__":
    main()
