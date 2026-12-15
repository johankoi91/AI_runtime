"""Summarize separate Instruments and power-rail recordings of voiceflow_ane_trace.

Trace-relative intervals are matched only to signposts in the same trace.
Rail timestamps mark the END of a sampling period, in Unix seconds. Only
the separate --loads recordings supply Unix intervals for the rail samples.
"""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re
from statistics import median
import xml.etree.ElementTree as ET

HW = "ane-hw-intervals"
POI = "os-signpost-interval"
SIGNATURE = "VoiceFlowCoreML"
SUBSYSTEM = "org.voiceflow.hardware"
PREDICTION = "Neural Engine Prediction"
GUARD_NS = 60_000_000
# The signpost opens just before the first uptime read and closes just after
# the last. Allow 1 ms for instrumenting either endpoint, not a clock offset.
TRACE_SLACK_NS = 1_000_000
CONFIGS = ("idle", "cpuOnly", "cpuAndNeuralEngine", "all")
FIELDS = {
    HW: "start duration channel-name event-depth event-label state color",
    POI: ("start duration layout-qualifier name category subsystem identifier process "
          "end-process start-thread end-thread start-message end-message start-backtrace "
          "end-backtrace start-emit-location end-emit-location signature"),
}


def tag(el):
    return el.tag.rsplit("}", 1)[-1]


def table(path, kind, stats):
    """Resolve typed XML id/ref cells before filtering, including nested metadata."""
    refs = {}
    stack = []
    cols = FIELDS[kind].split()
    for event, el in ET.iterparse(path, events=("start", "end")):
        name = tag(el)
        if event == "start":
            stack.append(el)
            if name == "node":
                cols = FIELDS[kind].split()
                match = re.search(r"""(?:@number\s*=\s*['"]|/run\[\s*)(\d+)""", el.get("xpath", ""))
                if match:
                    stats["runs"].add(match.group(1))
            continue
        if name == "schema":
            label = el.get("name")
            if label:
                stats["schemas"].add(label)
            names = [col.get("mnemonic") or next(
                ((c.text or "").strip() for c in col if tag(c) == "mnemonic"), "")
                     for col in el if tag(col) in ("col", "column")]
            if names and all(names):
                cols = names
        elif name == "row":
            stats["rows"] += 1
            values = defaultdict(list)
            for i, cell in enumerate(el):
                for item in cell.iter():
                    key = tag(item)
                    ref = item.get("ref")
                    if ref is None:
                        pair = ((item.text or "").strip(), item.get("fmt", ""))
                    else:
                        pair = refs.get((key, ref))
                        if pair is None:
                            stats["unresolved_refs"] += 1
                            pair = ("", "")
                    if item.get("id") is not None:
                        refs[key, item.get("id")] = pair
                    if item is cell:
                        if i < len(cols):
                            values[cols[i]].extend(pair)
                            if kind == POI:
                                values["direct_" + cols[i]] = pair
                        if i < 2:
                            values["raw_" + str(i)].append(pair[0])
                    if key in ("signpost-name", "subsystem", "os-log-subsystem",
                               "os-log-metadata", "formatted-label", "process"):
                        values[key].extend(pair)
            if len(stack) >= 2:
                stack[-2].remove(el)
            el.clear()
            yield values
        stack.pop()
    stats["schemas"] = sorted(stats["schemas"])
    stats["runs"] = sorted(stats["runs"])


def trace_span(row, stats, instant=False):
    try:
        start, duration = int(row["raw_0"][0]), int(row["raw_1"][0])
        if start < 0 or duration < (0 if instant else 1) or start + duration >= 2**63:
            raise ValueError()
        return start, duration
    except (IndexError, ValueError):
        stats["invalid_intervals"] += 1
        return None


def stats():
    return dict(runs=set(), schemas=set(), rows=0, unresolved_refs=0, invalid_intervals=0)


def phase_windows(path, info, pid):
    phases = []
    for row in table(path, POI, info):
        if SIGNATURE not in row["name"] + row["signpost-name"]:
            continue
        if SUBSYSTEM not in row["subsystem"] + row["os-log-subsystem"]:
            continue
        process = next((v for v in reversed(row["direct_process"]) if v), "")
        match = re.search(r"\((\d+)\)\s*$", process)
        if not match or int(match.group(1)) != pid:
            raise ValueError("Probe signpost process differs from metadata PID %d: %r" % (pid, process))
        end_process = next((v for v in reversed(row["direct_end-process"]) if v), "")
        end_pid = re.search(r"\((\d+)\)\s*$", end_process)
        if end_pid and int(end_pid.group(1)) != pid:
            raise ValueError("Probe signpost changed process during a phase")
        message = next((v for v in reversed(row["direct_start-message"]) if v), "")
        fields = {}
        for key, val in re.findall(r"\b(configuration|round|depth)=([\w]+)", message):
            fields.setdefault(key, val)
        if (fields.get("configuration") not in CONFIGS or not fields.get("round", "").isdigit()
                or not fields.get("depth", "").isdigit()):
            info["bad_metadata"] = info.get("bad_metadata", 0) + 1
            continue
        span = trace_span(row, info)
        if span:
            start, duration = span
            phases.append(dict(start_ns=start, end_ns=start + duration, duration_ns=duration,
                               process=process, pid=pid, start_message=message,
                               configuration=fields["configuration"], round=int(fields["round"]),
                               depth=int(fields["depth"]), prediction_count=0, boundary_count=0))
    phases.sort(key=lambda p: p["start_ns"])
    if not phases:
        raise ValueError("No VoiceFlowCoreML signposts with round/depth/configuration")
    if any(a["end_ns"] > b["start_ns"] for a, b in zip(phases, phases[1:])):
        raise ValueError("Overlapping VoiceFlowCoreML signposts in the same trace")
    return phases


def load_json(path):
    # xctrace can prepend launch diagnostics or append a recording summary
    # to the child process' stdout. Keep the complete JSON object intact.
    raw = path.read_text(encoding="utf-8-sig")
    decoder = json.JSONDecoder()
    reports = []
    pos = 0
    while True:
        start = raw.find("{", pos)
        if start < 0:
            break
        try:
            obj, pos = decoder.raw_decode(raw, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(obj, dict) and isinstance(obj.get("segments"), list) and "depth" in obj:
            reports.append(obj)
    if len(reports) != 1:
        raise ValueError("Expected one VoiceFlow probe report in %s, found %d" % (path, len(reports)))
    return reports[0]


def save_signposts(path, trace):
    """A self-contained, explicitly filtered export. No source ref IDs survive."""
    root = ET.Element("trace-query-result", extracted="true",
                      description="Filtered VoiceFlowCoreML signpost rows, selected columns, resolved references")
    runs = trace["signpost_export"]["runs"]
    xpath = "//trace-toc[1]/run[%s]/data[1]/table[@schema='OSSignpostIntervals']" % runs[0] if runs else ""
    node = ET.SubElement(root, "node", xpath=xpath)
    schema = ET.SubElement(node, "schema", name="OSSignpostIntervals")
    columns = [("start", "start-time"), ("duration", "duration"), ("name", "signpost-name"),
               ("subsystem", "subsystem"), ("process", "process"), ("start-message", "os-log-metadata")]
    for key, typ in columns:
        col = ET.SubElement(schema, "col")
        ET.SubElement(col, "mnemonic").text = key
        ET.SubElement(col, "engineering-type").text = typ
    for phase in trace["phases"]:
        row = ET.SubElement(node, "row")
        ET.SubElement(row, "start-time").text = str(phase["start_ns"])
        ET.SubElement(row, "duration").text = str(phase["duration_ns"])
        ET.SubElement(row, "signpost-name", fmt=SIGNATURE).text = SIGNATURE
        ET.SubElement(row, "subsystem", fmt=SUBSYSTEM).text = SUBSYSTEM
        process = ET.SubElement(row, "process", fmt=phase["process"])
        ET.SubElement(process, "pid").text = str(phase["pid"])
        ET.SubElement(row, "os-log-metadata", fmt=phase["start_message"])
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def trace_summary(args):
    si, hi = stats(), stats()
    metadata = load_json(args.metadata)
    phases = phase_windows(args.signposts, si, int(metadata["pid"]))
    events = []
    for row in table(args.intervals, HW, hi):
        if PREDICTION not in row["event-label"] + row["formatted-label"]:
            continue
        span = trace_span(row, hi, instant=True)
        if span:
            events.append(span)
    if len(set(si["runs"] + hi["runs"])) > 1:
        raise ValueError("Intervals and signposts refer to different or multiple trace runs")
    if hi["schemas"] and HW not in hi["schemas"]:
        raise ValueError("Missing ane-hw-intervals schema")
    events.sort()
    assigned = 0
    for start, duration in events:
        end = start + duration
        for phase in phases:
            if phase["start_ns"] <= start < phase["end_ns"] and end <= phase["end_ns"]:
                phase["prediction_count"] += 1
                assigned += 1
                break
            if start < phase["end_ns"] and end > phase["start_ns"]:
                phase["boundary_count"] += 1
    windows = metadata["segments"]
    keys = ("round", "configuration")
    sequence_ok = ([(p["depth"], *(p[k] for k in keys)) for p in phases] ==
                   [(metadata["depth"], *(p[k] for k in keys)) for p in windows])
    if not sequence_ok:
        raise ValueError("Metadata and signpost phase sequences differ")
    for phase, segment in zip(phases, windows):
        duration = segment["end_uptime_ns"] - segment["start_uptime_ns"]
        shift = ((phase["start_ns"] - phases[0]["start_ns"]) -
                 (segment["start_uptime_ns"] - windows[0]["start_uptime_ns"]))
        delta = phase["duration_ns"] - duration
        if duration <= 0 or max(abs(shift), abs(delta)) > TRACE_SLACK_NS:
            raise ValueError("Probe phase time mismatch for %s round %d: duration delta %d ns, start delta %d ns"
                             % (phase["configuration"], phase["round"], delta, shift))
        phase.update(submitted_predictions=segment["predictions"], metadata_duration_ns=duration,
                     duration_delta_ns=delta, relative_start_delta_ns=shift)
    counts = Counter()
    for phase in phases:
        counts[phase["configuration"]] += phase["prediction_count"]
    warnings = []
    if not si["runs"] or not hi["runs"]:
        warnings.append("Could not verify both XML run numbers")
    if not events:
        warnings.append("No matching hardware events. Missing evidence cannot show that ANE was idle.")
    if any(s["unresolved_refs"] or s["invalid_intervals"] or s.get("bad_metadata") for s in (si, hi)):
        warnings.append("Some export cells, intervals or probe metadata were unresolved.")
    return dict(clock="trace-relative ns", pid=metadata.get("pid"), workload=metadata.get("workload"),
                metadata_pid_matches=True, metadata_timing_matches=True, timing_tolerance_ns=TRACE_SLACK_NS,
                depth=metadata["depth"], metadata_sequence_matches=sequence_ok, phases=phases,
                by_configuration=dict(counts), prediction_count=len(events),
                unassigned_predictions=len(events) - assigned,
                interval_columns=["start_ns", "duration_ns"], prediction_intervals_ns=events,
                signpost_export=si, hardware_export=hi, warnings=warnings,
                scope="Device-wide ANE hardware events fully contained in each signpost. "
                      "Outside and straddling events are retained but excluded from phase counts.")


def rail_samples(path):
    samples = []
    with path.open(encoding="utf-8") as src:
        for lineno, raw in enumerate(src, 1):
            if not raw.strip():
                continue
            try:
                ts, period, cpu, gpu, ane = re.split(r"[,\s]+", raw.strip())
                end = int((Decimal(ts) * 1_000_000_000).to_integral_value())
                length = int((Decimal(period) * 1_000_000).to_integral_value())
                values = tuple(map(float, (cpu, gpu, ane)))
                if not 0 < length <= end < 2**64 or not all(math.isfinite(v) for v in values):
                    raise ValueError()
            except (InvalidOperation, ValueError, OverflowError) as exc:
                raise ValueError("Malformed rail sample on line " + str(lineno)) from exc
            samples.append((end - length, end, values))
    return samples


def rail_stats(values):
    out = {"count": len(values)}
    for i, name in enumerate(("cpu", "gpu", "ane")):
        out[name + "_median_mW"] = median(row[i] for row in values) if values else None
    return out


def power_run(path, samples):
    meta = load_json(path)
    phases, by_round = [], defaultdict(list)
    prev = 0
    for seg in meta["segments"]:
        start, end = seg["start_epoch_ns"], seg["end_epoch_ns"]
        if not (type(start) is int and type(end) is int and prev <= start < end < 2**64):
            raise ValueError("Expected ordered integer Unix ns in " + str(path))
        prev = end
        values = [v for left, right, v in samples
                  if start + GUARD_NS <= left and right <= end - GUARD_NS]
        key = (seg["round"], seg["configuration"])
        by_round[key].extend(values)
        phases.append(dict(round=key[0], configuration=key[1], start_epoch_ns=start,
                           end_epoch_ns=end, predictions=seg["predictions"], **rail_stats(values)))
    summary = [dict(round=r, configuration=config, **rail_stats(values))
               for (r, config), values in by_round.items()]
    return dict(source=path.name, pid=meta.get("pid"), depth=meta["depth"], workload=meta.get("workload"),
                phases=phases, by_round=summary, phases_without_samples=sum(p["count"] == 0 for p in phases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("intervals", "signposts", "metadata", "rail", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--loads", nargs="+", type=Path, required=True)
    parser.add_argument("--save-signposts", type=Path,
                        help="write self-contained VoiceFlowCoreML-only signpost XML")
    args = parser.parse_args()
    inputs = {p.resolve() for p in (args.intervals, args.signposts, args.metadata, args.rail, *args.loads)}
    outputs = [p.resolve() for p in (args.output, args.save_signposts) if p is not None]
    if inputs.intersection(outputs) or len(set(outputs)) != len(outputs):
        parser.error("Outputs must differ from one another and every input")
    try:
        trace = trace_summary(args)
        samples = rail_samples(args.rail)
        power = dict(clock="Unix ns", guard_ns=GUARD_NS, rail_samples=len(samples),
                     method="Timestamp is sample end. Period and both guard bands must fit inside the load phase. "
                            "Medians pool retained samples within each round and configuration. Empty groups are null.",
                     runs=[power_run(p, samples) for p in args.loads])
        report = dict(schema="voiceflow.ane-evidence.v1", xctrace=trace, power=power,
                      scope="Independent recordings. Trace-relative and Unix timestamps are never cross-aligned.")
        if args.save_signposts:
            save_signposts(args.save_signposts, trace)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False,
                                          separators=(",", ":")) + "\n", encoding="utf-8")
    except (OSError, ET.ParseError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, "ANE evidence export failed: " + str(error) + "\n")


if __name__ == "__main__":
    main()
